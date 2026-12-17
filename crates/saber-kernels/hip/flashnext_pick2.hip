// Flash-Next (FN-STACK2): the step's SEAM PICK, register-resident twin of FN57's `fn_pick_top64_bf16`
// (flashnext_pick.hip). Saber's own integer law; no floating-point arithmetic touches a logit.
//
// THE LAW is the parent's, bit for bit (== `worker::seam_top_k(row, 64)` + the frame's (id + base,
// value) pairs): key(b) = b & 0x8000 ? ~b : b | 0x8000 over the bf16 bit pattern; the 64 largest keys,
// value descending, the LOWER index first on an exact key tie. (key desc, index asc) is a total order, so
// the answer does not depend on how the row is cut across threads -- the twin's only freedom.
//
// What differs from the parent (byte-equal by the total-order law; the oracle is
// tools/capture/fnstack2/pick_oracle.py vs the parent on the card):
//   * 1,024 threads a row (32 waves) instead of 256; each thread owns 128 CONTIGUOUS elements
//     (16 x uint4) and keeps them in VGPRs: the row is read from memory ONCE (the parent reads it four
//     times), every later pass runs from registers. n <= 131,072 and n % 8 == 0 (the host checks).
//   * loads are branchless: a thread past the row's end loads a clamped in-range address and masks
//     the group out by its count (no predicated staging); all 16 issued before the first use.
//   * LDS-only barriers (release / acquire fences at workgroup scope on LDS, ISA: no global drain,
//     no `global_inv`) -- nothing in this kernel shares global memory between threads.
//   * the wave max is a DPP16 / v_permlanex16 xor butterfly; the block scans are wave DPP row_shr scans
//     + a 32-entry LDS pass (integer sums: exact in any order).
//
//   fn_pick_top64_bf16_r  grid (rows), block 1024, one row a workgroup, the parent's arguments.
//
// Built with -ffp-contract=off (saber-kbuild's EXTRA_FLAGS; nothing here contracts anyway).
#include <hip/hip_runtime.h>
#include <stdint.h>

#define FNQ_NT 1024
#define FNQ_NW (FNQ_NT / 32)
#define FNQ_K 64
#define FNQ_WIN 4096
#define FNQ_G 16                 // uint4 groups a thread
#define FNQ_PER (FNQ_G * 8)      // 128 contiguous elements a thread: 1,024 x 128 = 131,072

#define FNQ_BARRIER()                                                       \
  do {                                                                      \
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");         \
    __builtin_amdgcn_s_barrier();                                           \
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");         \
  } while (0)

__device__ __forceinline__ uint32_t fnq_key(uint32_t b) {
  return (b & 0x8000u) ? (~b & 0xffffu) : (b | 0x8000u);
}

// lane ^ o by DPP16 row_xmask (o < 16) or v_permlanex16 (o == 16): moe_route.hip's mf_dpp_xor form
__device__ __forceinline__ uint32_t fnq_xor(uint32_t x, int o) {
  int v = (int)x, y;
  switch (o) {
    case 16: y = __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false); break;
    case 8: y = __builtin_amdgcn_update_dpp(v, v, 0x168, 0xf, 0xf, false); break;
    case 4: y = __builtin_amdgcn_update_dpp(v, v, 0x164, 0xf, 0xf, false); break;
    case 2: y = __builtin_amdgcn_update_dpp(v, v, 0x162, 0xf, 0xf, false); break;
    default: y = __builtin_amdgcn_update_dpp(v, v, 0x161, 0xf, 0xf, false); break;
  }
  return (uint32_t)y;
}

__device__ __forceinline__ uint32_t fnq_wave_max(uint32_t v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const uint32_t w = fnq_xor(v, o);
    v = v > w ? v : w;
  }
  return v;
}

// the wave's inclusive prefix sum (lane order): DPP row_shr 1/2/4/8 inside each 16-lane row
// (out-of-row sources read 0), then row 1 adds row 0's total (lane 15)
__device__ __forceinline__ uint32_t fnq_wave_incl(uint32_t v) {
  int x = (int)v;
  x += __builtin_amdgcn_update_dpp(0, x, 0x111, 0xf, 0xf, false);
  x += __builtin_amdgcn_update_dpp(0, x, 0x112, 0xf, 0xf, false);
  x += __builtin_amdgcn_update_dpp(0, x, 0x114, 0xf, 0xf, false);
  x += __builtin_amdgcn_update_dpp(0, x, 0x118, 0xf, 0xf, false);
  const int r0 = __builtin_amdgcn_readlane(x, 15);
  if ((threadIdx.x & 31) >= 16) x += r0;
  return (uint32_t)x;
}

// the block's exclusive prefix of v (thread order) and the total; `ws` = FNQ_NW words of LDS
__device__ __forceinline__ uint32_t fnq_scan(uint32_t v, uint32_t* ws, uint32_t* total) {
  const int t = threadIdx.x, w = t >> 5, l = t & 31;
  const uint32_t incl = fnq_wave_incl(v);
  if (l == 31) ws[w] = incl;
  FNQ_BARRIER();
  if (w == 0) {
    const uint32_t a = ws[l];
    const uint32_t ia = fnq_wave_incl(a);
    ws[l] = ia - a;            // exclusive wave offsets
    if (l == 31) ws[FNQ_NW] = ia;
  }
  FNQ_BARRIER();
  const uint32_t r = ws[w] + incl - v;
  *total = ws[FNQ_NW];
  FNQ_BARRIER();
  return r;
}

// the key T whose suffix count (keys >= T) first reaches `need` over `nb` bins of `hist` (bin b =
// key lo + b), summed from the top; *above = the count of keys > T. The parent's fnp_find.
__device__ uint32_t fnq_find(const uint32_t* hist, int nb, uint32_t lo, uint32_t need, uint32_t* ws,
                             uint32_t* above, uint32_t* found) {
  const int t = threadIdx.x;
  const int per = (nb + FNQ_NT - 1) / FNQ_NT;
  const int hi = nb - t * per;
  const int lo_b = hi - per > 0 ? hi - per : 0;
  uint32_t s = 0;
  for (int b = lo_b; b < hi; ++b) s += hist[b];
  uint32_t total;
  const uint32_t before = fnq_scan(s, ws, &total);
  if (t == 0) *found = 0u;
  FNQ_BARRIER();
  if (before < need && before + s >= need) {
    uint32_t c = before;
    for (int b = hi - 1; b >= lo_b; --b) {
      if (c + hist[b] >= need) {
        *found = lo + (uint32_t)b;
        *above = c;
        break;
      }
      c += hist[b];
    }
  }
  FNQ_BARRIER();
  return *found;
}

#define FNQ_KEYS(q, k)                                    \
  const uint32_t k[8] = {fnq_key(raw[q].x & 0xffffu), fnq_key(raw[q].x >> 16), \
                         fnq_key(raw[q].y & 0xffffu), fnq_key(raw[q].y >> 16), \
                         fnq_key(raw[q].z & 0xffffu), fnq_key(raw[q].z >> 16), \
                         fnq_key(raw[q].w & 0xffffu), fnq_key(raw[q].w >> 16)}

extern "C" __global__ __launch_bounds__(1024) void fn_pick_top64_bf16_r(
    const uint16_t* __restrict__ lg, uint32_t* __restrict__ out, int rows, int n, int ld,
    int base) {
  __shared__ uint32_t hist[FNQ_WIN];
  __shared__ uint32_t ws[FNQ_NW + 1];
  __shared__ uint32_t wmax[FNQ_NW];
  __shared__ uint32_t sel_key[FNQ_K];
  __shared__ uint32_t sel_idx[FNQ_K];
  __shared__ uint32_t s_m, s_above, s_found, s_ngt, s_win;
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int t = threadIdx.x;
  const uint16_t* x = lg + (size_t)r * (size_t)ld;
  const int i0 = t * FNQ_PER;
  // valid uint4 groups of this thread (n % 8 == 0): 0..16
  const int rem = n - i0;
  const int g = rem <= 0 ? 0 : (rem >= FNQ_PER ? FNQ_G : rem >> 3);

  // 0. the thread's 128 elements into VGPRs: 16 loads issued back to back, clamped in range
  uint4 raw[FNQ_G];
#pragma unroll
  for (int q = 0; q < FNQ_G; ++q) {
    const int i = i0 + 8 * q;
    const int ic = i < n - 8 ? i : n - 8;
    raw[q] = *reinterpret_cast<const uint4*>(x + ic);
  }

  // 1. the maximum key
  uint32_t m = 0;
#pragma unroll
  for (int q = 0; q < FNQ_G; ++q) {
    FNQ_KEYS(q, k);
    uint32_t mq = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) mq = mq > k[j] ? mq : k[j];
    m = (q < g && mq > m) ? mq : m;
  }
  m = fnq_wave_max(m);
  if ((t & 31) == 0) wmax[t >> 5] = m;
  for (int b = t; b < FNQ_WIN; b += FNQ_NT) hist[b] = 0u;
  FNQ_BARRIER();
  if (t < 32) {
    const uint32_t a = fnq_wave_max(wmax[t]);
    if (t == 0) s_m = a;
  }
  FNQ_BARRIER();
  const uint32_t M = s_m;
  const uint32_t lo = M >= FNQ_WIN - 1 ? M - (FNQ_WIN - 1) : 0u;

  // 2. the window's histogram
#pragma unroll
  for (int q = 0; q < FNQ_G; ++q) {
    FNQ_KEYS(q, k);
    if (q < g) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (k[j] >= lo) atomicAdd(&hist[k[j] - lo], 1u);
    }
  }
  FNQ_BARRIER();
  const int nwin = (int)(M - lo) + 1;
  {
    uint32_t c = 0;
    for (int b = t; b < nwin; b += FNQ_NT) c += hist[b];
    uint32_t total;
    fnq_scan(c, ws, &total);
    if (t == 0) s_win = total;
    FNQ_BARRIER();
  }
  const uint32_t need = (uint32_t)(n < FNQ_K ? n : FNQ_K);
  uint32_t T, above;
  if (s_win >= need) {
    // 3. the threshold inside the window
    T = fnq_find(hist, nwin, lo, need, ws, &s_above, &s_found);
    above = s_above;
  } else {
    // 3'. the full radix select: the high byte, then the low byte within it
    for (int b = t; b < 256; b += FNQ_NT) hist[b] = 0u;
    FNQ_BARRIER();
#pragma unroll
    for (int q = 0; q < FNQ_G; ++q) {
      FNQ_KEYS(q, k);
      if (q < g) {
#pragma unroll
        for (int j = 0; j < 8; ++j) atomicAdd(&hist[k[j] >> 8], 1u);
      }
    }
    FNQ_BARRIER();
    const uint32_t hb = fnq_find(hist, 256, 0u, need, ws, &s_above, &s_found);
    const uint32_t above_hb = s_above;
    FNQ_BARRIER();
    for (int b = t; b < 256; b += FNQ_NT) hist[b] = 0u;
    FNQ_BARRIER();
#pragma unroll
    for (int q = 0; q < FNQ_G; ++q) {
      FNQ_KEYS(q, k);
      if (q < g) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
          if ((k[j] >> 8) == hb) atomicAdd(&hist[k[j] & 0xffu], 1u);
      }
    }
    FNQ_BARRIER();
    const uint32_t lb = fnq_find(hist, 256, 0u, need - above_hb, ws, &s_above, &s_found);
    T = (hb << 8) | lb;
    above = above_hb + s_above;
  }

  // 4. the keys above T (any order) and the lowest-index keys equal to T
  if (t == 0) s_ngt = 0u;
  uint32_t eq = 0;
#pragma unroll
  for (int q = 0; q < FNQ_G; ++q) {
    FNQ_KEYS(q, k);
    uint32_t e8 = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) e8 += k[j] == T ? 1u : 0u;
    eq += q < g ? e8 : 0u;
  }
  FNQ_BARRIER();
  uint32_t tot;
  const uint32_t before = fnq_scan(eq, ws, &tot);
  const uint32_t take = need - above;  // >= 1: how many ties at T make the cut
  uint32_t e = before;
#pragma unroll
  for (int q = 0; q < FNQ_G; ++q) {
    FNQ_KEYS(q, k);
    if (q < g) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (k[j] > T) {
          const uint32_t at = atomicAdd(&s_ngt, 1u);
          sel_key[at] = k[j];
          sel_idx[at] = (uint32_t)(i0 + 8 * q + j);
        } else if (k[j] == T) {
          if (e < take) {
            sel_key[above + e] = T;
            sel_idx[above + e] = (uint32_t)(i0 + 8 * q + j);
          }
          ++e;
        }
      }
    }
  }
  FNQ_BARRIER();

  // 5. the cut, sorted: rank = how many entries precede this one in (key desc, index asc)
  if (t < (int)need) {
    const uint32_t kt = sel_key[t], it = sel_idx[t];
    uint32_t rank = 0;
    for (int j = 0; j < (int)need; ++j) {
      const uint32_t kj = sel_key[j], ij = sel_idx[j];
      rank += (kj > kt || (kj == kt && ij < it)) ? 1u : 0u;
    }
    const uint32_t b = (kt & 0x8000u) ? (kt & 0x7fffu) : (~kt & 0xffffu);  // key -> bf16 bits
    uint32_t* o = out + (size_t)r * (2 * FNQ_K) + 2 * rank;
    o[0] = it + (uint32_t)base;
    o[1] = b << 16;
  }
}
