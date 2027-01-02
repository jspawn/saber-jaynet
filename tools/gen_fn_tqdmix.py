#!/usr/bin/env python3
"""Generate Flash-Next (`qwen4_exp`, H=2560, I=640, EP=2 whole experts) mixed-bitrate FITQ kernels:
  - `crates/saber-kernels/hip/fn_tqdmix.hip`
  - `crates/saber-kernels/hip/fn_tqdmix_back.hip`

Derived from `tqdmix.hip` and `tqdmix_back.hip` with Flash-Next's exact EP=2 whole-expert geometry:
  - Record layout = `record_layout_tqdmix(2560, 640)`:
      gu WOFF = 0, gu SOFF = 2,457,600, META = 2,460,160,
      dn WOFF = 2,460,416, dn SOFF = 3,689,216, signs = 3,694,336 (stride = 3,698,688 = 903 pages)
  - `gate_up` [1280, 2560]: `rot_in = 512` (5 blocks of 512), `rot_out = 128` (10 blocks of 128)
  - `down`    [2560,  640]: `rot_in = 128` (5 blocks of 128), `rot_out = 128` (20 blocks of 128)
  - `signs` sub-record layout (whole expert, no TP split):
      words   0.. 40: `gate_up.out_signs` (1280 bits: gate 0..639, up 640..1279)
      words  40..120: `down.out_signs`    (2560 bits)
      words 120..140: `down.sign_in`      (640 bits)
  - Codes: `{t2, t2p5, t3, t3p5, t4, t5, t6, plain8}` (meta idx 0..7)
  - `MX_TOPK = 10`, `NBD = 20`, `NBG = 10`, shared-expert `m7_silu_row_wave` `MAXG = 3` (I = 640).

Usage:
  python3 tools/gen_fn_tqdmix.py          # write both files
  python3 tools/gen_fn_tqdmix.py --check  # exit 1 if stale
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HIP = os.path.join(os.path.dirname(HERE), "crates", "saber-kernels", "hip")

# Exact `record_layout_tqdmix(2560, 640)` offsets:
GU_WOFF = 0
GU_SOFF = 2457600   # 1280 * 2560 * 6 / 8
META_OFF = 2460160  # 2457600 + 1280 * 2
DN_WOFF = 2460416   # align256(2460160 + 32)
DN_SOFF = 3689216   # 2460416 + 2560 * 640 * 6 / 8

assert GU_SOFF == 1280 * 2560 * 6 // 8
assert META_OFF == GU_SOFF + 1280 * 2
assert DN_WOFF == ((META_OFF + 32 + 255) // 256) * 256
assert DN_SOFF == DN_WOFF + 2560 * 640 * 6 // 8


def replace_exact(src, old, new, count=1, label=""):
    n = src.count(old)
    assert n == count, f"{label}: expected {count} occurrences of {old[:80]!r}, found {n}"
    return src.replace(old, new)


# 5-wave register-only FWHT-512 token producer for H = 2560 (5 blocks of 512), 100% bit-exact
# between `fn_tqdmix.hip::tqd4_tok_t256` and `fn_tqdmix_back.hip::t4b_tok_row`.
FN_TOK_HELPERS = r'''
#define INV512 0.04419417382415922f

static __device__ __forceinline__ float fn_bfly(const float v, const int lane, const int m) {
  const float p = __shfl_xor(v, m, 32);
  return (lane & m) ? p - v : v + p;
}
static __device__ __forceinline__ void fn_bfly16(float (&v)[16]) {
#pragma unroll
  for (int h = 1; h < 16; h <<= 1)
#pragma unroll
    for (int j = 0; j < 16; ++j)
      if (!(j & h)) {
        const float a = v[j], c = v[j + h];
        v[j] = a + c;
        v[j + h] = a - c;
      }
}

// H = 2560 = 5 x 512: wave w in 0..4 owns block w ([512*w .. +512)), lane l owns 16 elems (16*l .. +16).
// In-lane FWHT-16 + cross-lane FWHT-32 = exact orthonormal FWHT-512 in registers (zero LDS, zero barriers).
static __device__ __forceinline__ void fn_tok_row_h2560_r512(
    const unsigned short* __restrict__ x, const u32* __restrict__ sig,
    signed char* __restrict__ X, float* __restrict__ sx, int* __restrict__ sa, const int row) {
#pragma clang fp contract(off)
  __shared__ float red[8];
  __shared__ int redi[8];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  float v[16];
  float am = 0.f;
  if (wave < 5) {
    const int base = wave * 512 + lane * 16;
    const uint4 r0 = *reinterpret_cast<const uint4*>(x + (size_t)row * 2560 + base);
    const uint4 r1 = *reinterpret_cast<const uint4*>(x + (size_t)row * 2560 + base + 8);
    const u32 w8[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float val = __uint_as_float((j & 1) ? (w8[j >> 1] & 0xFFFF0000u) : (w8[j >> 1] << 16));
      v[j] = sgnv(val, sig, base + j);
    }
    fn_bfly16(v);
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
      for (int j = 0; j < 16; ++j) v[j] = fn_bfly(v[j], lane, m);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      v[j] = v[j] * INV512;
      am = fmaxf(am, fabsf(v[j]));
    }
  }
  const float sc = fmaxf(__fdiv_rn(bmax256(am, red), 127.f), 1e-30f);
  int sum = 0;
  if (wave < 5) {
    const int base = wave * 512 + lane * 16;
    u32 q4[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int q = q8c(v[j], sc);
      sum += q;
      q4[j >> 2] |= ((u32)q & 0xFFu) << (8 * (j & 3));
    }
    *reinterpret_cast<uint4*>(X + (size_t)row * 2560 + base) = make_uint4(q4[0], q4[1], q4[2], q4[3]);
  }
  sum = bsum256(sum, redi);
  if (tid == 0) {
    sx[row] = sc;
    sa[row] = sum;
  }
}

// I = 640 = 5 x 128 whole-expert routed SiLU + down-input H_128 + int8 quant (one wave per row, zero LDS).
// signs layout: sig[0..40) = gate_up.out_signs (gate 0..639, up 640..1279), sig[40..120) = down.out_signs,
// sig[120..140) = down.sign_in (640 bits).
static __device__ __forceinline__ void fn_silu_row_wave_i640_r128(
    const int r, const unsigned short* __restrict__ G, const u32* __restrict__ sig,
    signed char* __restrict__ Q, float* __restrict__ sc, int* __restrict__ sa) {
#pragma clang fp contract(off)
  const int lane = threadIdx.x & 31;
  float w[5][4];
  float am = 0.f;
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    const int off = b * 128 + 4 * lane;
    const uint2 rg = *reinterpret_cast<const uint2*>(G + (size_t)r * 1280 + off);
    const uint2 ru = *reinterpret_cast<const uint2*>(G + (size_t)r * 1280 + 640 + off);
    float g[4] = {bf16f((unsigned short)(rg.x & 0xFFFFu)), bf16f((unsigned short)(rg.x >> 16)),
                  bf16f((unsigned short)(rg.y & 0xFFFFu)), bf16f((unsigned short)(rg.y >> 16))};
    float u[4] = {bf16f((unsigned short)(ru.x & 0xFFFFu)), bf16f((unsigned short)(ru.x >> 16)),
                  bf16f((unsigned short)(ru.y & 0xFFFFu)), bf16f((unsigned short)(ru.y >> 16))};
#pragma unroll
    for (int h = 1; h < 4; h <<= 1)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (!(j & h)) {
          const float ag = g[j], cg = g[j + h];
          g[j] = ag + cg; g[j + h] = ag - cg;
          const float au = u[j], cu = u[j + h];
          u[j] = au + cu; u[j + h] = au - cu;
        }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        g[j] = fn_bfly(g[j], lane, m);
        u[j] = fn_bfly(u[j], lane, m);
      }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float gv = sgnv(g[j] * INV128, sig, off + j);
      const float uv = sgnv(u[j] * INV128, sig, 640 + off + j);
      const float p = __fdiv_rn(gv, 1.f + expf(-gv)) * uv;
      w[b][j] = sgnv(p, sig + 120, off + j);
    }
#pragma unroll
    for (int h = 1; h < 4; h <<= 1)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (!(j & h)) {
          const float a = w[b][j], c = w[b][j + h];
          w[b][j] = a + c; w[b][j + h] = a - c;
        }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
      for (int j = 0; j < 4; ++j) w[b][j] = fn_bfly(w[b][j], lane, m);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      w[b][j] = w[b][j] * INV128;
      am = fmaxf(am, fabsf(w[b][j]));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
  const float scl = fmaxf(__fdiv_rn(am, 127.f), 1e-30f);
  int sum = 0;
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    u32 pk = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int q = q8c(w[b][j], scl);
      sum += q;
      pk |= ((u32)q & 0xFFu) << (8 * j);
    }
    *reinterpret_cast<u32*>(Q + (size_t)r * 640 + b * 128 + 4 * lane) = pk;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
  if (lane == 0) {
    sc[r] = scl;
    sa[r] = sum;
  }
}

static __device__ __forceinline__ void fn_epi_row_wave_h2560(unsigned short* __restrict__ y, const u32* __restrict__ sig) {
#pragma clang fp contract(off)
  const int lane = threadIdx.x & 31;
#pragma unroll 2
  for (int nb = 0; nb < 20; ++nb) {
    const int n0 = nb * 128 + 4 * lane;
    const uint2 r2 = *reinterpret_cast<const uint2*>(y + n0);
    float v[4] = {bf16f((unsigned short)(r2.x & 0xFFFFu)), bf16f((unsigned short)(r2.x >> 16)),
                  bf16f((unsigned short)(r2.y & 0xFFFFu)), bf16f((unsigned short)(r2.y >> 16))};
#pragma unroll
    for (int h = 1; h < 4; h <<= 1)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (!(j & h)) {
          const float a = v[j], c = v[j + h];
          v[j] = a + c;
          v[j + h] = a - c;
        }
#pragma unroll
    for (int k = 1; k < 32; k <<= 1)
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = fn_bfly(v[j], lane, k);
    u32 w[2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
      w[j] = (u32)bf16_rne(sgnv(v[2 * j] * INV128, sig, n0 + 2 * j)) |
             ((u32)bf16_rne(sgnv(v[2 * j + 1] * INV128, sig, n0 + 2 * j + 1)) << 16);
    *reinterpret_cast<uint2*>(y + n0) = make_uint2(w[0], w[1]);
  }
}
'''

FN_TQDM_GLUE = FN_TOK_HELPERS + r'''
extern "C" __global__ __launch_bounds__(256) void tqd4_tok_t256(
    const unsigned short* __restrict__ x, const u32* __restrict__ sig, signed char* __restrict__ X,
    float* __restrict__ sx, int* __restrict__ sa, const int* __restrict__ meta, const int* __restrict__ te,
    const int* __restrict__ t0, const int* __restrict__ tr, int* __restrict__ tab, int* __restrict__ dnrows, int tc,
    int pcap, int e_shared) {
  const int row = blockIdx.x, tid = threadIdx.x;
  if (row == 0) {
    const int nt = meta[0];
    for (int t = tid; t < tc; t += 256) {
      const int e = te[t];
      const bool live = t < nt && e != e_shared;
      tab[3 * t] = live ? 3 * e : 0;
      tab[3 * t + 1] = live ? tr[t] : 0;
      tab[3 * t + 2] = live ? t0[t] : 0;
    }
    for (int c = tid; c < pcap; c += 256) dnrows[c] = c;
  }
  fn_tok_row_h2560_r512(x, sig, X, sx, sa, row);
}

extern "C" __global__ __launch_bounds__(256) void tqd4_silu_t256(
    const unsigned short* __restrict__ G, const unsigned long long* __restrict__ xdn, const int* __restrict__ te,
    const int* __restrict__ t0, const int* __restrict__ tr, const int* __restrict__ meta, signed char* __restrict__ Q,
    float* __restrict__ sc, int* __restrict__ sa, int rank, int e_shared) {
  (void)rank;
  const int tile = blockIdx.x;
  if (tile >= meta[0]) return;
  const int e = te[tile];
  if (e == e_shared) return;
  const int row0 = t0[tile], M = tr[tile];
  const u32* __restrict__ sig = (const u32*)(uintptr_t)xdn[3 * (size_t)e + 2];
  for (int m = threadIdx.x >> 5; m < M; m += 8) fn_silu_row_wave_i640_r128(row0 + m, G, sig, Q, sc, sa);
}

extern "C" __global__ __launch_bounds__(256) void tqd4_epi_t256(
    unsigned short* __restrict__ Y, const unsigned long long* __restrict__ xdn, const int* __restrict__ te,
    const int* __restrict__ t0, const int* __restrict__ tr, const int* __restrict__ meta, int e_shared) {
  const int tile = blockIdx.x;
  if (tile >= meta[0]) return;
  const int e = te[tile];
  if (e == e_shared) return;
  const int row0 = t0[tile], M = tr[tile];
  const u32* __restrict__ sig = (const u32*)(uintptr_t)xdn[3 * (size_t)e + 2] + 40;
  for (int m = threadIdx.x >> 5; m < M; m += 8) fn_epi_row_wave_h2560(Y + (size_t)(row0 + m) * 2560, sig);
}
'''


# K-chunked (BK=8, 5 chunks = 40 tiles = K=640) 4-wave 2-N-tile/wave prefill down + folded H_128 epilogue.
# LDS = 8,704 B (4 WGs/CU), weight registers = a0[8] + a1[8] (32 VGPRs, zero spills across {t2..t6, plain8}).
FN_DN_PF_EPI_W4N2 = f'''
extern "C" __global__ __launch_bounds__(128) void tqd4i_dn_pf_epi_w4n2(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab,
    const int* __restrict__ rows, const signed char* __restrict__ X,
    const float* __restrict__ sx, const int* __restrict__ sa,
    unsigned short* __restrict__ Y, const unsigned long long* __restrict__ xdn) {{
  constexpr int K = 640, KT = 40, BK = 8, NCH = 5, SX_STR = 144;
  __shared__ __attribute__((aligned(16))) union {{
    unsigned short L16[32 * T4I_LS];
    signed char sX[32 * SX_STR];
  }} sh;
  const int nb = blockIdx.x, item = blockIdx.y;
  const int slot = tab[3 * item], cnt = tab[3 * item + 1], r0 = tab[3 * item + 2];
  if (cnt == 0) return;
  const int tid = threadIdx.x, lane = tid & 31, h = lane >> 4;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int ntt = (cnt + 15) >> 4;
  const int lr = tid >> 3, lc = (tid & 7) * 16;  // 16 rows x 128 B = 2048 B per pass
  const int lrow0 = lane & 15, lrow1 = 16 + lrow0;

  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* rec = (const char*)recs[us];
  const char* meta_ = (const char*)recs[us + 2];
  const u32 woff_ = mix_woff<false>(rec, meta_);
  const int nt0 = nb * 8 + wave * 2, nt1 = nt0 + 1;
  const int cd = mix_code<false>(meta_);
  const float ku_ = mix_ku<false>(meta_);
  const long long c256_ = mix_centre(cd);
  const _Float16* srow = (const _Float16*)(rec + mix_soff<false, 2560, 640>(rec, meta_));
  const uint4 sr0 = *reinterpret_cast<const uint4*>(srow + 16 * nt0 + 8 * h);
  const uint4 sr1 = *reinterpret_cast<const uint4*>(srow + 16 * nt1 + 8 * h);
  const u32* __restrict__ sig = (const u32*)(uintptr_t)xdn[us + 2] + 40;
  const int n0_sig = nb * 128 + 8 * (tid & 15);
  const u32 sig8 = (sig[n0_sig >> 5] >> (n0_sig & 31)) & 0xFFu;

  for (int tb = 0; tb < ntt; tb += 2) {{
    const bool has1 = (tb + 1) < ntt;
    v8i acc00 = {{0, 0, 0, 0, 0, 0, 0, 0}}, acc01 = {{0, 0, 0, 0, 0, 0, 0, 0}};
    v8i acc10 = {{0, 0, 0, 0, 0, 0, 0, 0}}, acc11 = {{0, 0, 0, 0, 0, 0, 0, 0}};
    auto run_chunks = [&](auto cdc_, int cd_v) {{
      constexpr int CD = decltype(cdc_)::value;
      const int tb_ = mix_tb<CD>(cd_v);
      const PlanM<CD> P(lane, cd_v);
      const __amdgpu_buffer_rsrc_t ws0 = RSRC(t4b_uni(rec + woff_ + (size_t)nt0 * KT * tb_));
      const __amdgpu_buffer_rsrc_t ws1 = RSRC(t4b_uni(rec + woff_ + (size_t)nt1 * KT * tb_));
      for (int ch = 0; ch < NCH; ++ch) {{
        const int k0_tile = ch * BK;
        const int k0_byte = ch * (BK * 16);
        {{
          const int tok_l0 = 16 * tb + lr;
          const int src_r0 = tok_l0 < cnt ? rows[r0 + tok_l0] : 0;
          *(uint4*)(sh.sX + lr * SX_STR + lc) = *(const uint4*)(X + (size_t)src_r0 * K + k0_byte + lc);
          if (has1) {{
            const int tok_l1 = 16 * tb + 16 + lr;
            const int src_r1 = tok_l1 < cnt ? rows[r0 + tok_l1] : 0;
            *(uint4*)(sh.sX + (16 + lr) * SX_STR + lc) = *(const uint4*)(X + (size_t)src_r1 * K + k0_byte + lc);
          }}
        }}
        v2i a0[BK], a1[BK];
        constexpr int CS_ = 4;
        for (int j0_ = 0; j0_ < BK; j0_ += CS_) {{
          u32 w[CS_][MixC<CD>::nl];
#pragma unroll
          for (int jj_ = 0; jj_ < CS_; jj_++) ldwm<CD>(ws0, (k0_tile + j0_ + jj_) * tb_, P, w[jj_]);
#pragma unroll
          for (int jj_ = 0; jj_ < CS_; jj_++) a0[j0_ + jj_] = fragm<CD>(w[jj_], P);
        }}
        for (int j0_ = 0; j0_ < BK; j0_ += CS_) {{
          u32 w[CS_][MixC<CD>::nl];
#pragma unroll
          for (int jj_ = 0; jj_ < CS_; jj_++) ldwm<CD>(ws1, (k0_tile + j0_ + jj_) * tb_, P, w[jj_]);
#pragma unroll
          for (int jj_ = 0; jj_ < CS_; jj_++) a1[j0_ + jj_] = fragm<CD>(w[jj_], P);
        }}
        m3_bar();
        const signed char* px0 = sh.sX + lrow0 * SX_STR + 8 * h;
        if (has1) {{
          const signed char* px1 = sh.sX + lrow1 * SX_STR + 8 * h;
#pragma unroll
          for (int j = 0; j < BK; ++j) {{
            const v2i x0 = *(const v2i*)(px0 + 16 * j);
            const v2i x1 = *(const v2i*)(px1 + 16 * j);
            acc00 = mmaq(a0[j], x0, acc00);
            acc01 = mmaq(a1[j], x0, acc01);
            acc10 = mmaq(a0[j], x1, acc10);
            acc11 = mmaq(a1[j], x1, acc11);
          }}
        }} else {{
#pragma unroll
          for (int j = 0; j < BK; ++j) {{
            const v2i x0 = *(const v2i*)(px0 + 16 * j);
            acc00 = mmaq(a0[j], x0, acc00);
            acc01 = mmaq(a1[j], x0, acc01);
          }}
        }}
        m3_bar();
      }}
    }};
    switch (cd) {{
      case 0: case 1: case 2: run_chunks(MixIC<2>{{}}, cd); break;
      case 3: run_chunks(MixIC<3>{{}}, 3); break;
      case 4: run_chunks(MixIC<4>{{}}, 4); break;
      case 5: run_chunks(MixIC<5>{{}}, 5); break;
      case 6: run_chunks(MixIC<6>{{}}, 6); break;
      case 7: run_chunks(MixIC<7>{{}}, 7); break;
      case 8: run_chunks(MixIC<8>{{}}, 8); break;
      case 9: run_chunks(MixIC<9>{{}}, 9); break;
      case 10: run_chunks(MixIC<10>{{}}, 10); break;
      case 11: run_chunks(MixIC<11>{{}}, 11); break;
      case 12: run_chunks(MixIC<12>{{}}, 12); break;
      case 13: run_chunks(MixIC<13>{{}}, 13); break;
      case 14: run_chunks(MixIC<14>{{}}, 14); break;
      default: __builtin_trap();
    }}
    const int tok0 = 16 * tb + lrow0;
    if (tok0 < cnt) {{
      const int xrow0 = rows[r0 + tok0];
      const float s0 = sx[xrow0];
      const long long z0 = c256_ * (long long)sa[xrow0];
      t4i_epi_l16_srow_mix(acc00, nt0, h, lrow0, s0, z0, sr0, sh.L16, ku_);
      t4i_epi_l16_srow_mix(acc01, nt1, h, lrow0, s0, z0, sr1, sh.L16, ku_);
    }}
    if (has1) {{
      const int tok1 = 16 * tb + lrow1;
      if (tok1 < cnt) {{
        const int xrow1 = rows[r0 + tok1];
        const float s1 = sx[xrow1];
        const long long z1 = c256_ * (long long)sa[xrow1];
        t4i_epi_l16_srow_mix(acc10, nt0, h, lrow1, s1, z1, sr0, sh.L16, ku_);
        t4i_epi_l16_srow_mix(acc11, nt1, h, lrow1, s1, z1, sr1, sh.L16, ku_);
      }}
    }}
    m3_bar();
    const int mr = cnt - 16 * tb < 32 ? cnt - 16 * tb : 32;
    t4i_epi_rows16_hw16_mix<4>(Y, sig8, r0 + 16 * tb, mr, nb, sh.L16);
    if (tb + 2 < ntt) m3_bar();
  }}
}}
'''


def build_fn_tqdmix():
    src = open(os.path.join(HIP, "tqdmix.hip")).read()
    src = replace_exact(src, "<512, 2048, 0u, 786432u,", f"<1280, 2560, {GU_WOFF}u, {GU_SOFF}u,", 6, "fn_tqdmix gu")
    src = replace_exact(src, "<2048, 256, 787712u, 1180928u,", f"<2560, 640, {DN_WOFF}u, {DN_SOFF}u,", 6, "fn_tqdmix dn")

    # Drop Qwen4 TP=1 `_i512` wrappers (not used by Flash-Next EP=2).
    i512_start = src.index("// TP=1 (IH=512: N_gu=1024, K_dn=512)")
    glue_sep = src.index("// ------------------------------------------------------------------------------------------------- the route glue")
    src = src[:i512_start] + src[glue_sep:]

    # Replace everything from `// The token rows a layer:` to EOF with Flash-Next glue.
    marker = '// The token rows a layer:'
    idx = src.index(marker)
    src = src[:idx] + FN_TQDM_GLUE

    first = src.index("\n") + 1
    header = (
        "// GENERATED by tools/gen_fn_tqdmix.py from tqdmix.hip -- do not edit.\n"
        "// Flash-Next (`qwen4_exp`, H=2560, I=640, EP=2 whole experts) mixed-bitrate {t2..t6, plain8} FITQ bodies.\n"
    )
    return header + src[first:]


def build_fn_tqdmix_back():
    src = open(os.path.join(HIP, "tqdmix_back.hip")).read()

    # 1. Shared-expert wave SiLU: I = 640 needs MAXG = 3 (3 * 32 * 8 = 768 >= 640).
    src = replace_exact(src, "constexpr int MAXG = 2;", "constexpr int MAXG = 3;", 1, "MAXG")

    # 2. Combine slice: MX_TOPK = 10, H = 2560.
    src = replace_exact(src, "#define MX_TOPK 8", "#define MX_TOPK 10", 1, "MX_TOPK")
    src = replace_exact(src, "  constexpr int H = 2048;\n  const int sh0 = meta[2];",
                        "  constexpr int H = 2560;\n  const int sh0 = meta[2];", 1, "combine H")

    # 3. far_exchange: W16 = 2560 / 8.
    src = replace_exact(src, "constexpr int W16 = 2048 / 8;", "constexpr int W16 = 2560 / 8;", 1, "far W16")

    # 4. Inject Flash-Next H=2560/I=640 wave helpers right after `q8c`.
    q8_end = "  return (int)fminf(fmaxf(rintf(__fdiv_rn(v, s)), -127.f), 127.f);\n}\n"
    src = replace_exact(src, q8_end, q8_end + FN_TOK_HELPERS, 1, "inject helpers")

    # 5. `t4b_epi_block`: stride 2560.
    src = replace_exact(
        src,
        "*reinterpret_cast<uint2*>(Y + (size_t)(row0 + m) * 2048 + n0) = make_uint2(w[0], w[1]);",
        "*reinterpret_cast<uint2*>(Y + (size_t)(row0 + m) * 2560 + n0) = make_uint2(w[0], w[1]);",
        2,
        "epi_block + t4i_epi_rows stride",
    )

    # 6. `tqd4_back_impl`: H=2560, IH=640, NBG=10, NBD=20, GUT in {20, 10}, EP=2 whole expert.
    src = replace_exact(
        src,
        "template <int FMODE, int IH = 256, bool R512 = false>\n__device__ __forceinline__ void tqd4_back_impl(",
        "template <int FMODE, int IH = 640, bool R512 = false>\n__device__ __forceinline__ void tqd4_back_impl(",
        1,
        "back template IH",
    )
    src = replace_exact(
        src,
        "  constexpr int NBG = 2 * IH / 128, NBD = 2048 / 128, K = 2048;",
        "  constexpr int NBG = 2 * IH / 128, NBD = 2560 / 128, K = 2560;",
        1,
        "back consts",
    )

    src = replace_exact(
        src,
        "    moe_x_bgemm_sk_body<16>(wsg, bi, nullptr, nullptr, sg, 1, T, 2048, 0, 0, 0, 1, 1, &s_sl,\n"
        "                            mx_nobar{});",
        "    if (wsg != nullptr && sg != nullptr)\n"
        "      moe_x_bgemm_sk_body<16>(wsg, bi, nullptr, nullptr, sg, 1, T, 2560, 0, 0, 0, 1, 1, &s_sl,\n"
        "                              mx_nobar{});",
        1,
        "back wsg",
    )

    src = replace_exact(
        src,
        "    if (u < T)\n"
        "      m7_tok_row(bi, tsh, A, As, K, u);\n"
        "    else\n"
        "      t4b_tok_row(reinterpret_cast<const unsigned short *>(bi), tqs, XT, XS, XA, u - T, t4l);",
        "    if (u < T) {\n"
        "      if (tsh != nullptr) m7_tok_row(bi, tsh, A, As, K, u);\n"
        "    } else {\n"
        "      fn_tok_row_h2560_r512(reinterpret_cast<const unsigned short *>(bi), tqs, XT, XS, XA, u - T);\n"
        "    }",
        1,
        "back tok",
    )

    src = replace_exact(
        src,
        "  const int GUT = __builtin_amdgcn_readfirstlane(((int)gridDim.x - 1 - 2 * T) / (tc > 0 ? tc : 1) - 16);",
        "  const int GUT = __builtin_amdgcn_readfirstlane(((int)gridDim.x - 1 - 2 * T) / (tc > 0 ? tc : 1) - NBD);",
        1,
        "back GUT",
    )

    old_back_gu = (
        "    } else if constexpr (IH == 256) {\n"
        "      if (GUT == 8)\n"
        "        t4b_body<512, 2048, 0u, 786432u, 2, 1, true, false>(xgu, row_tok, XT, XS, XA, GU16, 4 * j + (tid >> 6), 3 * e,\n"
        "                                                            M, row0, reinterpret_cast<int *>(t4l),\n"
        "                                                            reinterpret_cast<unsigned short *>(t4l), wait_tok);\n"
        "      else\n"
        "        t4b_body<512, 2048, 0u, 786432u, 1, 1, true, false>(xgu, row_tok, XT, XS, XA, GU16, 8 * j + (tid >> 5), 3 * e,\n"
        "                                                            M, row0, nullptr,\n"
        "                                                            reinterpret_cast<unsigned short *>(t4l), wait_tok);\n"
        "    } else {\n"
        "      if (GUT == 16)\n"
        "        t4b_body<2 * IH, 2048, 0u, 0u, 2, 1, true, false>(xgu, row_tok, XT, XS, XA, GU16, 4 * j + (tid >> 6), 3 * e,\n"
        "                                                          M, row0, reinterpret_cast<int *>(t4l),\n"
        "                                                          reinterpret_cast<unsigned short *>(t4l), wait_tok);\n"
        "      else\n"
        "        t4b_body<2 * IH, 2048, 0u, 0u, 1, 1, true, false>(xgu, row_tok, XT, XS, XA, GU16, 8 * j + (tid >> 5), 3 * e,\n"
        "                                                          M, row0, nullptr,\n"
        "                                                          reinterpret_cast<unsigned short *>(t4l), wait_tok);\n"
        "    }"
    )
    new_back_gu = (
        "    } else if (GUT == 20) {\n"
        f"      t4b_body<1280, 2560, {GU_WOFF}u, {GU_SOFF}u, 2, 1, true, false>(xgu, row_tok, XT, XS, XA, GU16, 4 * j + (tid >> 6), 3 * e,\n"
        "                                                          M, row0, reinterpret_cast<int *>(t4l),\n"
        "                                                          reinterpret_cast<unsigned short *>(t4l), wait_tok);\n"
        "    } else {\n"
        f"      t4b_body<1280, 2560, {GU_WOFF}u, {GU_SOFF}u, 1, 1, true, false>(xgu, row_tok, XT, XS, XA, GU16, 8 * j + (tid >> 5), 3 * e,\n"
        "                                                          M, row0, nullptr,\n"
        "                                                          reinterpret_cast<unsigned short *>(t4l), wait_tok);\n"
        "    }"
    )
    src = replace_exact(src, old_back_gu, new_back_gu, 1, "back gu")

    old_back_silu = (
        "      if constexpr (IH == 256) {\n"
        "        for (int m = tid >> 5; m < M; m += 8) t4b_silu_row_wave(row0 + m, GU16, sig, Q, QS, SAD, rank);\n"
        "      } else {\n"
        "        const char *meta_e = (const char *)(uintptr_t)xgu[3 * (size_t)e + 2];\n"
        "        const int rot_code = __builtin_amdgcn_readfirstlane((int)((*(const u32 *)(meta_e + 12u) >> 16) & 0xFFu));\n"
        "        for (int m = tid >> 5; m < M; m += 8) t4b_silu_row_wave_i512(row0 + m, GU16, sig, Q, QS, SAD, rot_code);\n"
        "      }"
    )
    new_back_silu = (
        "      for (int m = tid >> 5; m < M; m += 8) fn_silu_row_wave_i640_r128(row0 + m, GU16, sig, Q, QS, SAD);"
    )
    src = replace_exact(src, old_back_silu, new_back_silu, 1, "back silu")

    old_back_dn = (
        "  if (e == e_sh) {\n"
        "    m7_i4_impl<4, 1, 1, false, true, false>(Q, xdn, tile_expert, tile_row0, tile_rows, row_tok, meta, QS, Pdn, cdn,\n"
        "                                            Y, 2048, IH, Pmax, nb, tile, 0, NBD, wait_silu);\n"
        "  } else {\n"
        "    const int row0 = tile_row0[tile], M = tile_rows[tile];\n"
        "    unsigned short *const L16 = reinterpret_cast<unsigned short *>(t4l);\n"
        "    if constexpr (R512) {\n"
        "      if (nb == 0) {\n"
        "        if (tid == 0) {\n"
        "          int sv;\n"
        "          while ((sv = __hip_atomic_load(r512_ready, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) == 0)\n"
        "            __builtin_amdgcn_s_sleep(2);\n"
        "          s_sl = sv;\n"
        "        }\n"
        "        __syncthreads();\n"
        "        sar::acquire_opt(h512.acq);\n"
        "        const u32 s_got = (u32)__builtin_amdgcn_readfirstlane(s_sl);\n"
        "        const int4 *my_slot = h512.my_scr + (long)(s_got & 1u) * (long)h512.stride16;\n"
        "        for (int m = tid >> 5; m < M; m += 8) t4b_h512_bfly_quant_row_wave(row0 + m, GU16, my_slot, Q, QS, SAD, rank);\n"
        "        __syncthreads();\n"
        "        if (tid == 0) {\n"
        "          __threadfence();\n"
        "          __hip_atomic_store(&sready[tile], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);\n"
        "        }\n"
        "        t4b_body<2048, 256, 787712u, 1180928u, 1, 1, false, true>(xgu, nullptr, Q, QS, SAD, Y16, nb * 8 + (tid >> 5),\n"
        "                                                                  3 * e, M, row0, nullptr, L16, mx_nobar{});\n"
        "      } else {\n"
        "        t4b_body<2048, 256, 787712u, 1180928u, 1, 1, false, true>(xgu, nullptr, Q, QS, SAD, Y16, nb * 8 + (tid >> 5),\n"
        "                                                                  3 * e, M, row0, nullptr, L16, wait_silu);\n"
        "      }\n"
        "    } else if constexpr (IH == 256) {\n"
        "      t4b_body<2048, 256, 787712u, 1180928u, 1, 1, false, true>(xgu, nullptr, Q, QS, SAD, Y16, nb * 8 + (tid >> 5),\n"
        "                                                                3 * e, M, row0, nullptr, L16, wait_silu);\n"
        "    } else {\n"
        "      t4b_body<2048, IH, 1u, 0u, 1, 1, false, true>(xgu, nullptr, Q, QS, SAD, Y16, nb * 8 + (tid >> 5),\n"
        "                                                    3 * e, M, row0, nullptr, L16, wait_silu);\n"
        "    }\n"
        "    m3_bar();\n"
        "    t4b_epi_block_hw16(Y16, (const u32 *)(uintptr_t)xdn[3 * (size_t)e + 2] + 32, row0, M, nb, L16);\n"
        "  }"
    )
    new_back_dn = (
        "  if (e == e_sh) {\n"
        "    m7_i4_impl<4, 1, 1, false, true, false>(Q, xdn, tile_expert, tile_row0, tile_rows, row_tok, meta, QS, Pdn, cdn,\n"
        "                                            Y, 2560, IH, Pmax, nb, tile, 0, NBD, wait_silu);\n"
        "  } else {\n"
        "    const int row0 = tile_row0[tile], M = tile_rows[tile];\n"
        "    unsigned short *const L16 = reinterpret_cast<unsigned short *>(t4l);\n"
        f"    t4b_body<2560, 640, {DN_WOFF}u, {DN_SOFF}u, 1, 1, false, true>(xgu, nullptr, Q, QS, SAD, Y16, nb * 8 + (tid >> 5),\n"
        "                                                            3 * e, M, row0, nullptr, L16, wait_silu);\n"
        "    m3_bar();\n"
        "    t4b_epi_block_hw16(Y16, (const u32 *)(uintptr_t)xdn[3 * (size_t)e + 2] + 40, row0, M, nb, L16);\n"
        "  }"
    )
    src = replace_exact(src, old_back_dn, new_back_dn, 1, "back dn")

    # 7. Prefill wave glue: `tqd4_silu_w8_t256`, drop `tqd4_silu_w8_t256_i512`, update `tqd4_epi_w8_t256`.
    src = replace_exact(
        src,
        "  for (int m = threadIdx.x >> 5; m < M; m += 8) t4b_silu_row_wave(row0 + m, G, sig, Q, sc, sa, rank);",
        "  (void)rank;\n  for (int m = threadIdx.x >> 5; m < M; m += 8) fn_silu_row_wave_i640_r128(row0 + m, G, sig, Q, sc, sa);",
        1,
        "silu_w8",
    )
    silu_i512_start = src.index('extern "C" __global__ __launch_bounds__(256) void tqd4_silu_w8_t256_i512(')
    epi_w8_start = src.index('extern "C" __global__ __launch_bounds__(256) void tqd4_epi_w8_t256(')
    src = src[:silu_i512_start] + src[epi_w8_start:]
    src = replace_exact(
        src,
        "  const u32* __restrict__ sig = (const u32*)(uintptr_t)xdn[3 * (size_t)e + 2] + 32;\n"
        "  for (int m = threadIdx.x >> 5; m < M; m += 8) t4b_epi_row_wave(Y + (size_t)(row0 + m) * 2048, sig);",
        "  const u32* __restrict__ sig = (const u32*)(uintptr_t)xdn[3 * (size_t)e + 2] + 40;\n"
        "  for (int m = threadIdx.x >> 5; m < M; m += 8) fn_epi_row_wave_h2560(Y + (size_t)(row0 + m) * 2560, sig);",
        1,
        "epi_w8",
    )

    # 8. `tqd4h_gu_pf_g16`: N=1280, K=2560, KT=160, KW=20, KH=80, G=16 (45 KiB LDS).
    src = replace_exact(
        src,
        "  t4h_pf<512, 2048, 0u, 786432u, 16>(recs, tab, rows, X, sx, sa, Y);",
        f"  t4h_pf<1280, 2560, {GU_WOFF}u, {GU_SOFF}u, 16>(recs, tab, rows, X, sx, sa, Y);",
        1,
        "t4h_pf",
    )

    # 9. `t4b_epi_block_hw16` + `t4i_epi_rows16_hw16_mix`: stride 2560.
    src = replace_exact(
        src,
        "*reinterpret_cast<uint4*>(Y + (size_t)(row0 + m) * 2048 + n0) = make_uint4(w[0], w[1], w[2], w[3]);",
        "*reinterpret_cast<uint4*>(Y + (size_t)(row0 + m) * 2560 + n0) = make_uint4(w[0], w[1], w[2], w[3]);",
        2,
        "hw16_mix stride",
    )

    # 10. Replace `tqd4i_dn_pf_epi_w4n2` (+ `_i512`) with K-chunked K=640 version (8,704 B LDS, zero spills).
    dn_start = src.index('extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(8, 12))) void tqd4i_dn_pf_epi_w4n2(')
    dn_end = src.index('// 4-n-tile/WG (64 cols/WG)')
    src = src[:dn_start] + FN_DN_PF_EPI_W4N2 + "\n" + src[dn_end:]

    # 11. Update `t4i_gu_db8_n4_mix_impl` for N=1280, K=2560, KT=160, BK=8, NCH=20, KH=80.
    src = replace_exact(
        src,
        "template <int CD, int N = 512>",
        "template <int CD, int N = 1280>",
        1,
        "gu_n4 N default",
    )
    src = replace_exact(
        src,
        "  constexpr int K = 2048, KT = 128, BK = 8, NCH = KT / BK;",
        "  constexpr int K = 2560, KT = 160, BK = 8, NCH = KT / BK;",
        1,
        "gu_n4 consts",
    )
    src = replace_exact(
        src,
        "    constexpr int BKH = 4, NCHH = 64 / BKH;",
        "    constexpr int BKH = 4, NCHH = 80 / BKH;",
        1,
        "gu_n4 NCHH",
    )
    src = replace_exact(
        src,
        "    const int kw_off = kh * 64;",
        "    const int kw_off = kh * 80;",
        1,
        "gu_n4 kw_off",
    )

    # 12. Drop Qwen4-only `_i512` / `_r512` and old `t4i` wrappers, and use 8..12 waves/SIMD on Flash-Next
    #     (where I=640 `fn_silu_row_wave_i640_r128` + `fn_tok_row_h2560_r512` need ~176 VGPR -> 2 WGs/CU, 0 spills).
    gu_i512_start = src.index('extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 12))) void tqd4i_gu_pf_n4_g8_i512(')
    bk_start = src.index('extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 12))) void tqd4_back_h2_tk(')
    src = src[:gu_i512_start] + src[bk_start:]
    src = replace_exact(
        src,
        "__attribute__((amdgpu_waves_per_eu(12, 12)))",
        "__attribute__((amdgpu_waves_per_eu(8, 12)))",
        2,
        "fn back waves_per_eu",
    )
    src = replace_exact(
        src,
        "constexpr int D = (MixC<CD>::nl > 3 ? 4 : 8), J = KT / NW, NG = J / D;",
        "constexpr int D = 4, J = KT / NW, NG = J / D;",
        1,
        "fn back D=4 zero-spill",
    )

    # 13. Append whole-shared-expert prefill SiLU for I=640 (`macfn3_silu_hadi8_t64` has only 64
    # threads = 512 cols and leaves cols 512..639 unwritten; this calls `m7_silu_row_wave` with
    # MAXG=3 so prefill and decode shared-expert math are bit-identical).
    src += (
        "\n// Whole-shared-expert SiLU + Had32 + int8 quant for I = 640 (G = 80 groups > 64 threads of\n"
        "// macfn3_silu_hadi8_t64): 8 waves a block, one wave per route row via `m7_silu_row_wave` (MAXG = 3).\n"
        'extern "C" __global__ __launch_bounds__(256) void fn_sh_silu_hadi8_t256(\n'
        "    const __bf16 *__restrict__ C, const unsigned long long *__restrict__ xptr,\n"
        "    const int *__restrict__ tile_expert, const int *__restrict__ tile_row0,\n"
        "    const int *__restrict__ tile_rows, const int *__restrict__ meta,\n"
        "    signed char *__restrict__ q, float *__restrict__ sc, __bf16 *__restrict__ vdbg, int I) {\n"
        "  (void)vdbg;\n"
        "  const int tile = blockIdx.x;\n"
        "  if (tile >= meta[0]) return;\n"
        "  const int e = tile_expert[tile], row0 = tile_row0[tile], M = tile_rows[tile];\n"
        "  const float *__restrict__ tdn = (const float *)(uintptr_t)xptr[3 * (size_t)e + 2];\n"
        "  for (int m = threadIdx.x >> 5; m < M; m += 8) m7_silu_row_wave(row0 + m, C, tdn, q, sc, I);\n"
        "}\n"
    )

    first = src.index("\n") + 1
    header = (
        "// GENERATED by tools/gen_fn_tqdmix.py from tqdmix_back.hip -- do not edit.\n"
        "// Flash-Next (`qwen4_exp`, H=2560, I=640, EP=2 whole experts) fused back-half & prefill FITQ bodies ({t2..t6, plain8}).\n"
    )
    return header + src[first:]


def main():
    jobs = [
        ("fn_tqdmix.hip", build_fn_tqdmix()),
        ("fn_tqdmix_back.hip", build_fn_tqdmix_back()),
    ]
    bad = 0
    for name, out in jobs:
        p = os.path.join(HIP, name)
        if "--check" in sys.argv:
            cur = open(p).read() if os.path.exists(p) else ""
            if cur != out:
                print(f"STALE {name}")
                bad = 1
        else:
            with open(p, "w") as f:
                f.write(out)
            print(f"wrote {p} ({out.count(chr(10))} lines)")
    sys.exit(bad)


if __name__ == "__main__":
    main()
