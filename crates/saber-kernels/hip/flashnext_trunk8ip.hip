// QW4-W2: the rotated int8 trunk's MULTI-ROW prefill & decode tiles (`flashnext_trunk8ip`),
// its own code object so `flashnext_trunk8i` / `flashnext_trunk8p` keep their exact bytes.
//
// Exact arithmetic of `fn_t8i_a8w8_bs128_ldc` / `fn111i_t8_a8w8_n64_ldc`:
//   A  signed int8 [M, K], row-major, per-1x128 scale As [M, K/128] (fp32)
//   W  signed int8 [N/16, K*16], preshuffled (mtp8::preshuffle), per-row scale Ws [N] (fp32)
//   Per K=128 tile: 8 iu8 WMMAs into a fresh i32 tile (exact: |sum| <= 128*127^2 < 2^24), then
//   acc = fma((float)tile, as, acc); one multiply by Ws[col] and one RNE round to bf16 at store.
//   Bit-exact to `fn_t8i_a8w8_bs128_ldc` across all M, N, K.
//
// Symbols (signature = `fn_t8i_a8w8_bs128_ldc(a, w, as, ws, c, m, n, k, ldc)`):
//   fn_t8ip_a8w8_d{MF}w{NW}_ldc  decode / verify tiles (17..64 rows: grid N / BN, non-temporal W)
//   fn_t8ip_a8w8_p{MF}w{NW}_ldc  prefill tiles (grid x = row tiles FASTEST for L2 W sharing; y = N / BN)
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

typedef float floatx8 __attribute__((ext_vector_type(8)));
typedef int intx8 __attribute__((ext_vector_type(8)));
typedef int intx2 __attribute__((ext_vector_type(2)));
typedef unsigned int uint2_t __attribute__((ext_vector_type(2)));
typedef unsigned int uint4_t __attribute__((ext_vector_type(4)));

#define I8P_BK 128
#define I8P_LDA (I8P_BK + 8)

__device__ __forceinline__ intx8 i8p_wmma(uint2_t a, uint2_t b, intx8 c) {
  intx2 av, bv;
  __builtin_memcpy(&av, &a, 8);
  __builtin_memcpy(&bv, &b, 8);
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, c, false);
}

static __device__ __forceinline__ void i8p_lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <bool NT>
__device__ __forceinline__ uint2_t i8p_ldb(const unsigned char *p) {
  if constexpr (NT) return __builtin_nontemporal_load((const uint2_t *)p);
  else return *(const uint2_t *)p;
}

template <int MF, int MH, int NW, bool MFAST, bool NT>
__device__ __forceinline__ void t8ip_impl(
    const unsigned char *__restrict__ A,   // [M, K] int8, row-major
    const unsigned char *__restrict__ W,   // [N/16, K*16] int8, preshuffled
    const float *__restrict__ As,          // [M, K/128] fp32
    const float *__restrict__ Ws,          // [N] fp32 per-row scale
    __bf16 *__restrict__ C,                // [M, ldc] bf16 (columns 0..N)
    int M, int N, int K, long LDC) {
  constexpr int BM = 16 * MF;
  constexpr int NTH = NW * 32;
  constexpr int KSTEP = I8P_BK / 16;
  constexpr int ACH = BM * (I8P_BK / 16) / NTH;
  static_assert(ACH * NTH == BM * (I8P_BK / 16), "A staging divides");
  static_assert(NTH >= BM, "one scale a thread");
  __shared__ unsigned char sA[2][BM * I8P_LDA];
  __shared__ float sS[2][BM];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int mt = MFAST ? (int)blockIdx.x : (int)blockIdx.y;
  const int nt = MFAST ? (int)blockIdx.y : (int)blockIdx.x;
  const int m0 = mt * BM;
  const int nf = nt * NW * 16 + wave * 16;
  const int kb = K / I8P_BK;

  floatx8 acc[MF];
#pragma unroll
  for (int i = 0; i < MF; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[i][e] = 0.f;

  const unsigned char *bbase =
      W + (long)(nf / 16) * K * 16 + (long)(lane & 15) * 16 + (long)(lane >> 4) * 8;
  uint2_t b0[KSTEP], b1[KSTEP];
  uint4_t abuf[ACH];
  float sbuf = 0.f;
  const int srow = min(m0 + (tid < BM ? tid : 0), M - 1);

  auto fetch_b = [&](uint2_t (&dst)[KSTEP], int kt) {
#pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks)
      dst[ks] = i8p_ldb<NT>(bbase + ((long)kt * KSTEP + ks) * 256);
  };
  auto fetch_a = [&](int kt) {
#pragma unroll
    for (int i = 0; i < ACH; ++i) {
      const int off = (tid + i * NTH) * 16;
      const int r = off / I8P_BK, c = off % I8P_BK;
      const int rc = min(m0 + r, M - 1);
      abuf[i] = *(const uint4_t *)(A + (long)rc * K + kt * I8P_BK + c);
    }
    sbuf = As[(long)srow * kb + kt];
  };
  auto put_a = [&](int buf) {
#pragma unroll
    for (int i = 0; i < ACH; ++i) {
      const int off = (tid + i * NTH) * 16;
      *(uint4_t *)(&sA[buf][(off / I8P_BK) * I8P_LDA + off % I8P_BK]) = abuf[i];
    }
    if (tid < BM) sS[buf][tid] = sbuf;
  };
  auto step = [&](int kt, uint2_t (&cur)[KSTEP], uint2_t (&nxt)[KSTEP]) {
    const int buf = kt & 1;
    const bool more = kt + 1 < kb;
    if (more) {
      fetch_a(kt + 1);
      fetch_b(nxt, kt + 1);
    }
#pragma unroll
    for (int h = 0; h < MF; h += MH) {
      intx8 tile[MH];
#pragma unroll
      for (int i = 0; i < MH; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) tile[i][e] = 0;
#pragma unroll
      for (int ks = 0; ks < KSTEP; ++ks)
#pragma unroll
        for (int i = 0; i < MH; ++i) {
          const uint2_t av = *(const uint2_t *)(
              &sA[buf][((h + i) * 16 + (lane & 15)) * I8P_LDA + ks * 16 + (lane >> 4) * 8]);
          tile[i] = i8p_wmma(av, cur[ks], tile[i]);
        }
#pragma unroll
      for (int i = 0; i < MH; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float as = sS[buf][(h + i) * 16 + (lane >> 4) * 8 + e];
          acc[h + i][e] = __builtin_fmaf((float)tile[i][e], as, acc[h + i][e]);
        }
    }
    if (more) put_a(buf ^ 1);
    i8p_lds_barrier();
  };

  fetch_a(0);
  fetch_b(b0, 0);
  put_a(0);
  __syncthreads();
  int kt = 0;
  for (; kt + 1 < kb; kt += 2) {
    step(kt, b0, b1);
    step(kt + 1, b1, b0);
  }
  if (kt < kb) step(kt, b0, b1);

  const int col = nf + (lane & 15);
  if (col >= N) return;
  const float bs = Ws[col];
#pragma unroll
  for (int i = 0; i < MF; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int row = m0 + i * 16 + (lane >> 4) * 8 + e;
      if (row < M) C[(long)row * LDC + col] = (__bf16)(acc[i][e] * bs);
    }
}

#define T8IP_SIG                                                                                \
  (const unsigned char *__restrict__ a, const unsigned char *__restrict__ w,                    \
   const float *__restrict__ as, const float *__restrict__ ws, __bf16 *__restrict__ c, int m,   \
   int n, int k, int ldc)
#define T8IP_DEF(NAME, MF, MH, NW, MFAST, NT)                                                   \
  extern "C" __global__ __launch_bounds__(NW * 32) void NAME T8IP_SIG {                         \
    t8ip_impl<MF, MH, NW, MFAST, NT>(a, w, as, ws, c, m, n, k, (long)ldc);                      \
  }

T8IP_DEF(fn_t8ip_a8w8_d2w2_ldc, 2, 2, 2, false, true)
T8IP_DEF(fn_t8ip_a8w8_d4w2_ldc, 4, 2, 2, false, true)
T8IP_DEF(fn_t8ip_a8w8_d2w4_ldc, 2, 2, 4, false, true)
T8IP_DEF(fn_t8ip_a8w8_d4w4_ldc, 4, 2, 4, false, true)
T8IP_DEF(fn_t8ip_a8w8_p4w8_ldc, 4, 4, 8, true, false)
T8IP_DEF(fn_t8ip_a8w8_p4w4_ldc, 4, 4, 4, true, false)

// QW4-W5b: 2-N-tile-per-wave prefill tile (`BN = NW * 32`, `BM = 16 * MF`, `MH = 1` or `2`):
// each `sA` load feeds TWO N-tiles (2x LDS A reuse + 2x global A reuse) while keeping VGPRs
// <= 128 for 2x occupancy over `p4w8` (215 VGPRs). Exact same iu8 WMMA + per-128 scale math.
template <int MF, int NW>
__device__ __forceinline__ void t8ip_n2_impl(
    const unsigned char *__restrict__ A,
    const unsigned char *__restrict__ W,
    const float *__restrict__ As,
    const float *__restrict__ Ws,
    __bf16 *__restrict__ C,
    int M, int N, int K, long LDC) {
  constexpr int BM = 16 * MF;
  constexpr int NTH = NW * 32;
  constexpr int KSTEP = I8P_BK / 16;
  constexpr int ACH = BM * (I8P_BK / 16) / NTH;
  static_assert(ACH * NTH == BM * (I8P_BK / 16), "A staging divides");
  static_assert(NTH >= BM, "one scale a thread");
  __shared__ unsigned char sA[2][BM * I8P_LDA];
  __shared__ float sS[2][BM];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int mt = (int)blockIdx.x;
  const int nt = (int)blockIdx.y;
  const int m0 = mt * BM;
  const int nf0 = nt * NW * 32 + wave * 32;
  const int nf1 = nf0 + 16;
  const int kb = K / I8P_BK;

  floatx8 acc0[MF], acc1[MF];
#pragma unroll
  for (int i = 0; i < MF; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      acc0[i][e] = 0.f;
      acc1[i][e] = 0.f;
    }

  const unsigned char *bbase0 =
      W + (long)(nf0 / 16) * K * 16 + (long)(lane & 15) * 16 + (long)(lane >> 4) * 8;
  const unsigned char *bbase1 =
      W + (long)(nf1 / 16) * K * 16 + (long)(lane & 15) * 16 + (long)(lane >> 4) * 8;
  uint4_t abuf[ACH];
  float sbuf = 0.f;
  const int srow = min(m0 + (tid < BM ? tid : 0), M - 1);

  auto fetch_a = [&](int kt) {
#pragma unroll
    for (int i = 0; i < ACH; ++i) {
      const int off = (tid + i * NTH) * 16;
      const int r = off / I8P_BK, c = off % I8P_BK;
      const int rc = min(m0 + r, M - 1);
      abuf[i] = *(const uint4_t *)(A + (long)rc * K + kt * I8P_BK + c);
    }
    sbuf = As[(long)srow * kb + kt];
  };
  auto put_a = [&](int buf) {
#pragma unroll
    for (int i = 0; i < ACH; ++i) {
      const int off = (tid + i * NTH) * 16;
      *(uint4_t *)(&sA[buf][(off / I8P_BK) * I8P_LDA + off % I8P_BK]) = abuf[i];
    }
    if (tid < BM) sS[buf][tid] = sbuf;
  };

  fetch_a(0);
  put_a(0);
  __syncthreads();
  for (int kt = 0; kt < kb; ++kt) {
    const int buf = kt & 1;
    const bool more = kt + 1 < kb;
    uint2_t b0[4], b1[4];
    intx8 t0[MF], t1[MF];
#pragma unroll
    for (int i = 0; i < MF; ++i) {
      t0[i] = (intx8){0, 0, 0, 0, 0, 0, 0, 0};
      t1[i] = (intx8){0, 0, 0, 0, 0, 0, 0, 0};
    }
    // Split KSTEP=8 into 2 halves of 4 so b0/b1 hold 8 uint2 instead of 16 -> drops VGPR 246 -> <=192 (2x occ!).
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const long boff = ((long)kt * KSTEP + kh * 4 + ks) * 256;
        b0[ks] = *(const uint2_t *)(bbase0 + boff);
        b1[ks] = *(const uint2_t *)(bbase1 + boff);
      }
      // Issue next-tile A prefetch AFTER 2nd half B loads so FIFO loadcnt retires B first.
      if (kh == 1 && more) fetch_a(kt + 1);
#pragma unroll
      for (int i = 0; i < MF; ++i) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const uint2_t av = *(const uint2_t *)(
              &sA[buf][(i * 16 + (lane & 15)) * I8P_LDA + (kh * 4 + ks) * 16 + (lane >> 4) * 8]);
          t0[i] = i8p_wmma(av, b0[ks], t0[i]);
          t1[i] = i8p_wmma(av, b1[ks], t1[i]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < MF; ++i) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float as = sS[buf][i * 16 + (lane >> 4) * 8 + e];
        acc0[i][e] = __builtin_fmaf((float)t0[i][e], as, acc0[i][e]);
        acc1[i][e] = __builtin_fmaf((float)t1[i][e], as, acc1[i][e]);
      }
    }
    if (more) put_a(buf ^ 1);
    i8p_lds_barrier();
  }

  const int col0 = nf0 + (lane & 15);
  const int col1 = nf1 + (lane & 15);
  const float bs0 = col0 < N ? Ws[col0] : 0.f;
  const float bs1 = col1 < N ? Ws[col1] : 0.f;
#pragma unroll
  for (int i = 0; i < MF; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int row = m0 + i * 16 + (lane >> 4) * 8 + e;
      if (row < M) {
        if (col0 < N) C[(long)row * LDC + col0] = (__bf16)(acc0[i][e] * bs0);
        if (col1 < N) C[(long)row * LDC + col1] = (__bf16)(acc1[i][e] * bs1);
      }
    }
}

extern "C" __global__ __launch_bounds__(8 * 32) __attribute__((amdgpu_waves_per_eu(8, 12))) void fn_t8ip_a8w8_p4w8n2_ldc T8IP_SIG {
  t8ip_n2_impl<4, 8>(a, w, as, ws, c, m, n, k, (long)ldc);
}

// QW4-W8a: LDS-staged BF16 suffix GEMM (`BM=64, BN=128, BK=64`, 4 waves x 2 N-tiles, XOR-swizzled
// 16 KiB double-buffered sA). 100% bit-exact to `fn_t8_bgemm_m16_ldc`, 2.1x faster on QSA idx
// (84% of gfx1201 BF16 peak). Requires K % 64 == 0.
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));

template <int MF, int NW, int NF, bool MFAST>
__device__ __forceinline__ void t8ip_bgemm_lds_impl(
    const __bf16 *__restrict__ A, const __bf16 *__restrict__ W, __bf16 *__restrict__ C,
    int M, int N, int K, int LDC) {
#pragma clang fp contract(off)
  constexpr int BM = 16 * MF, BN = 16 * NW * NF, BK = 64, NTH = NW * 32, KSTEP = BK / 16;
  constexpr int ACH = (BM * (BK / 8)) / NTH;
  static_assert(ACH * NTH == BM * (BK / 8), "A staging divides");
  __shared__ __attribute__((aligned(16))) __bf16 sA[2][BM * BK];

  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int mt = MFAST ? (int)blockIdx.x : (int)blockIdx.y;
  const int nt = MFAST ? (int)blockIdx.y : (int)blockIdx.x;
  const int m0 = mt * BM;
  const int n0 = nt * BN + wave * 16 * NF;
  const int row = lane & 15, kh = lane >> 4;
  const int kb = K / BK;

  floatx8 acc[MF][NF];
#pragma unroll
  for (int mf = 0; mf < MF; ++mf)
#pragma unroll
    for (int nf = 0; nf < NF; ++nf)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[mf][nf][e] = 0.f;

  const __bf16 *wp[NF];
  bool live[NF];
#pragma unroll
  for (int nf = 0; nf < NF; ++nf) {
    const int nc = n0 + nf * 16;
    live[nf] = nc < N;
    wp[nf] = W + (long)min(nc + row, N - 1) * K + kh * 8;
  }

  uint4 ab0, ab1, ab2, ab3;
  static_assert(ACH == 4, "t8ip_bgemm_lds_impl expects ACH == 4");
  auto load_one_a = [&](int i, int kt) -> uint4 {
    const int idx = tid + i * NTH;
    const int r = idx >> 3, g = idx & 7;
    const int rc = min(m0 + r, M - 1);
    return *(const uint4 *)(A + (long)rc * K + kt * BK + g * 8);
  };
  auto store_one_a = [&](int buf, int i, uint4 v) {
    const int idx = tid + i * NTH;
    const int r = idx >> 3, g = idx & 7;
    const int gs = g ^ (r & 7);
    *(uint4 *)(sA[buf] + r * BK + gs * 8) = v;
  };
  auto fetch_a = [&](int kt) {
    ab0 = load_one_a(0, kt);
    ab1 = load_one_a(1, kt);
    ab2 = load_one_a(2, kt);
    ab3 = load_one_a(3, kt);
  };
  auto put_a = [&](int buf) {
    store_one_a(buf, 0, ab0);
    store_one_a(buf, 1, ab1);
    store_one_a(buf, 2, ab2);
    store_one_a(buf, 3, ab3);
  };

  fetch_a(0);
  put_a(0);
  __syncthreads();
  const int rsw = row & 7;

  for (int kt = 0; kt < kb; ++kt) {
    const int buf = kt & 1;
    const bool more = kt + 1 < kb;

    bf16x8 wf0[NF], wf1[NF];
#pragma unroll
    for (int nf = 0; nf < NF; ++nf) wf0[nf] = *(const bf16x8 *)(wp[nf] + (kt * KSTEP) * 16);
    // Issue next-tile A prefetch AFTER ks=0 weight loads so FIFO loadcnt retires wf0 first.
    if (more) fetch_a(kt + 1);
#pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks) {
      if (ks + 1 < KSTEP) {
#pragma unroll
        for (int nf = 0; nf < NF; ++nf) {
          const bf16x8 nxt = *(const bf16x8 *)(wp[nf] + (kt * KSTEP + ks + 1) * 16);
          if ((ks & 1) == 0) wf1[nf] = nxt;
          else wf0[nf] = nxt;
        }
      }
      const int gs = (ks * 2 + kh) ^ rsw;
#pragma unroll
      for (int mf = 0; mf < MF; ++mf) {
        const bf16x8 av = *(const bf16x8 *)(sA[buf] + (mf * 16 + row) * BK + gs * 8);
#pragma unroll
        for (int nf = 0; nf < NF; ++nf) {
          acc[mf][nf] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
              av, ((ks & 1) == 0) ? wf0[nf] : wf1[nf], acc[mf][nf]);
        }
      }
      if (ks == 1 && more) put_a(buf ^ 1);
    }
    i8p_lds_barrier();
  }

#pragma unroll
  for (int nf = 0; nf < NF; ++nf) {
    const int col = n0 + nf * 16 + row;
    if (!live[nf] || col >= N) continue;
#pragma unroll
    for (int mf = 0; mf < MF; ++mf)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = m0 + mf * 16 + kh * 8 + e;
        if (r < M) C[(long)r * LDC + col] = (__bf16)acc[mf][nf][e];
      }
  }
}

extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(6, 6))) void fn_t8ip_bgemm_p4w4n2_ldc(
    const __bf16 *__restrict__ a, const __bf16 *__restrict__ w, __bf16 *__restrict__ c,
    int m, int n, int k, int ldc) {
  t8ip_bgemm_lds_impl<4, 4, 2, true>(a, w, c, m, n, k, ldc);
}

// QW4-W8b: 100% bit-exact 2-launch parallel prefill MoE route for e=256, topk=8 (TPB=64, O(1)
// __popcll rank, all-CU parallel scatter). Lives in `flashnext_trunk8ip` so generated `moe_route_q4`
// keeps its exact generated bytes. 2.02x faster on 8k prefill (+4.2 ms saved).
namespace w8b_route {
static constexpr int kE = 256, kTopk = 8, kThr = 256;
static __device__ __forceinline__ float f32_bits(unsigned int u) { return __uint_as_float(u); }
static __device__ __forceinline__ float exp_nonpos(float x) {
#pragma clang fp contract(off)
  if (!(x > -80.f)) return 0.f;
  const float n = __builtin_rintf(x * f32_bits(0x3FB8AA3Bu));
  float r = x - n * f32_bits(0x3F317200u);
  r = r - n * f32_bits(0x35BFBE8Eu);
  float p = f32_bits(0x39500D01u);
  p = p * r + f32_bits(0x3AB60B61u);
  p = p * r + f32_bits(0x3C088889u);
  p = p * r + f32_bits(0x3D2AAAABu);
  p = p * r + f32_bits(0x3E2AAAABu);
  p = p * r + 0.5f;
  p = p * r + 1.f;
  p = p * r + 1.f;
  return __builtin_ldexpf(p, (int)n);
}
static __device__ __forceinline__ int block_exscan(int v, int *s_wave, int *total) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up(x, o, 32);
    if (lane >= o) x += y;
  }
  if (lane == 31) s_wave[wave] = x;
  __syncthreads();
  int base = 0, all = 0;
#pragma unroll
  for (int w = 0; w < kThr / 32; ++w) {
    const int s = s_wave[w];
    if (w < wave) base += s;
    all += s;
  }
  __syncthreads();
  *total = all;
  return base + x - v;
}
}  // namespace w8b_route

extern "C" __global__ __launch_bounds__(256) void moe_route_topk8_cnt64_e256(
    const __bf16 *__restrict__ logits, int T, int e_lo, int e_loc, int tile_blocks,
    int with_shared, int *__restrict__ topk_ids, float *__restrict__ topk_w,
    int *__restrict__ route_pos, int *__restrict__ row_tok, int *__restrict__ row_route,
    int *__restrict__ tile_expert, int *__restrict__ tile_row0, int *__restrict__ tile_rows,
    int *__restrict__ expert_cnt, int *__restrict__ meta, int *__restrict__ blk_cnt,
    int *__restrict__ rank, int *__restrict__ arrive) {
#pragma clang fp contract(off)
  constexpr int TPB = 64, E = w8b_route::kE, TOPK = w8b_route::kTopk, THR = w8b_route::kThr;
  __shared__ int s_ids[TPB * TOPK];
  __shared__ unsigned long long s_bm[E];
  __shared__ int s_cnt[E];
  __shared__ int s_off[E + 1], s_toff[E + 1];
  __shared__ int s_wave[THR / 32];
  __shared__ int s_last;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int nblk = gridDim.x, blk = blockIdx.x, t0 = blk * TPB;
  (void)route_pos;

  s_bm[tid] = 0ULL;
  s_ids[tid] = -1;
  s_ids[tid + 256] = -1;
  __syncthreads();

  for (int i = 0; i < TPB / 8; ++i) {
    const int tl = wave * (TPB / 8) + i, t = t0 + tl;
    if (t >= T) break;
    float p[8];
    const uint4 *src = (const uint4 *)(logits + (size_t)t * E + lane * 8);
    union { uint4 u; __bf16 h[8]; } v0;
    v0.u = src[0];
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] = (float)v0.h[j];
    float mx = p[0];
#pragma unroll
    for (int j = 1; j < 8; ++j) mx = fmaxf(mx, p[j]);
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { p[j] = w8b_route::exp_nonpos(p[j] - mx); s = s + p[j]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) s = s + __shfl_xor(s, o, 32);
    const float inv = 1.f / s;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float q = p[j] * inv;
      if (!__builtin_isfinite(q)) q = 0.f;
      p[j] = q;
    }
    float sel = 0.f, wk[TOPK];
    int ik[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      float bv = p[0];
      int bj = 0;
#pragma unroll
      for (int j = 1; j < 8; ++j)
        if (p[j] > bv) { bv = p[j]; bj = j; }
      int bi = lane * 8 + bj;
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int oi = __shfl_xor(bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if ((bi >> 3) == lane) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
          if (j == (bi & 7)) p[j] = -1.f;
      }
      wk[k] = bv;
      ik[k] = bi;
      sel = sel + bv;
    }
    const float scale = 1.f / (sel > 0.f ? sel : 1.f);
    if (lane < TOPK) {
      float wv = 0.f;
      int iv = 0;
#pragma unroll
      for (int k = 0; k < TOPK; ++k)
        if (k == lane) { wv = wk[k]; iv = ik[k]; }
      topk_ids[(size_t)t * TOPK + lane] = iv;
      topk_w[(size_t)t * TOPK + lane] = wv * scale;
      s_ids[tl * TOPK + lane] = iv;
      const int le = iv - e_lo;
      if (le >= 0 && le < e_loc) atomicOr(&s_bm[le], 1ULL << tl);
    }
  }
  __syncthreads();

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int idx = tid + pass * 256;
    const int e = s_ids[idx];
    const int le = e - e_lo;
    if (e >= 0 && le >= 0 && le < e_loc) {
      const int tl = idx >> 3;
      const unsigned long long mask = (1ULL << tl) - 1ULL;
      rank[(size_t)t0 * TOPK + idx] = __popcll(s_bm[le] & mask);
    }
  }
  if (tid < e_loc) blk_cnt[(size_t)blk * e_loc + tid] = __popcll(s_bm[tid]);
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    s_last = atomicAdd(arrive, 1) == nblk - 1;
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (tid == 0) *arrive = 0;

  for (int e = tid; e < e_loc; e += THR) {
    int run = 0;
    for (int b = 0; b < nblk; ++b) run += blk_cnt[(size_t)b * e_loc + e];
    s_cnt[e] = run;
    expert_cnt[e] = run;
  }
  __syncthreads();
  const int G = tile_blocks, TR = 16 * tile_blocks;
  int r2 = 0, t2 = 0, touched = 0, routes = 0;
  for (int h = 0; h < 2; ++h) {
    const int e = 2 * tid + h;
    if (e < e_loc) {
      const int c = s_cnt[e], nb = (c + 15) / 16;
      r2 += nb * 16;
      t2 += (nb + G - 1) / G;
      touched += c > 0;
      routes += c;
    }
  }
  int rows_total, tiles_total, touched_total, routes_total;
  const int rbase = w8b_route::block_exscan(r2, s_wave, &rows_total);
  const int tbase = w8b_route::block_exscan(t2, s_wave, &tiles_total);
  w8b_route::block_exscan(touched, s_wave, &touched_total);
  w8b_route::block_exscan(routes, s_wave, &routes_total);
  {
    int ro = rbase, to = tbase;
    for (int h = 0; h < 2; ++h) {
      const int e = 2 * tid + h;
      if (e < e_loc) {
        const int c = s_cnt[e], nb = (c + 15) / 16;
        s_off[e] = ro;
        s_toff[e] = to;
        ro += nb * 16;
        to += (nb + G - 1) / G;
      }
    }
  }
  __syncthreads();
  const int sh_row0 = rows_total;
  const int sh_blocks = with_shared ? (T + 15) / 16 : 0;
  const int sh_tiles = (sh_blocks + G - 1) / G;
  if (tid == 0) {
    meta[0] = tiles_total + sh_tiles;
    meta[1] = rows_total + sh_blocks * 16;
    meta[2] = with_shared ? sh_row0 : -1;
    meta[3] = routes_total;
    meta[4] = touched_total;
    meta[5] = rows_total;
  }
  for (int e = tid; e < e_loc; e += THR) {
    int run = s_off[e];
    for (int b = 0; b < nblk; ++b) {
      const int c = blk_cnt[(size_t)b * e_loc + e];
      blk_cnt[(size_t)b * e_loc + e] = run;
      run += c;
    }
  }
  for (int e = tid; e < e_loc; e += THR) {
    const int c = s_cnt[e], nb = (c + 15) / 16, nt = (nb + G - 1) / G;
    for (int j = 0; j < nt; ++j) {
      tile_expert[s_toff[e] + j] = e;
      tile_row0[s_toff[e] + j] = s_off[e] + j * TR;
      tile_rows[s_toff[e] + j] = min(TR, c - j * TR);
    }
    for (int r = s_off[e] + c; r < s_off[e] + nb * 16; ++r) { row_tok[r] = -1; row_route[r] = -1; }
  }
  for (int j = tid; j < sh_tiles; j += THR) {
    tile_expert[tiles_total + j] = e_loc;
    tile_row0[tiles_total + j] = sh_row0 + j * TR;
    tile_rows[tiles_total + j] = min(TR, T - j * TR);
  }
  for (int r = tid; r < sh_blocks * 16; r += THR) {
    row_tok[sh_row0 + r] = r < T ? r : -1;
    row_route[sh_row0 + r] = -1;
  }
}

extern "C" __global__ __launch_bounds__(256) void moe_route_topk8_place64_e256(
    const int *__restrict__ topk_ids, const int *__restrict__ blk_cnt,
    const int *__restrict__ rank, int *__restrict__ route_pos,
    int *__restrict__ row_tok, int *__restrict__ row_route,
    int T, int e_lo, int e_loc) {
  const int r = (int)blockIdx.x * 256 + (int)threadIdx.x;
  if (r >= T * w8b_route::kTopk) return;
  const int e = topk_ids[r], le = e - e_lo;
  if (le < 0 || le >= e_loc) { route_pos[r] = -1; return; }
  const int t = r >> 3, b = t >> 6;
  const int p = blk_cnt[(size_t)b * e_loc + le] + rank[r];
  row_tok[p] = t;
  row_route[p] = r;
  route_pos[r] = p;
}
