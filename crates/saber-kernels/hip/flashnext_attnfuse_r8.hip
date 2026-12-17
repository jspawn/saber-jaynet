// I8-TRUNK-B5: family 7's rotated-int8 twin for `--fn-trunk w8i-hc8-head`, in its OWN object. B4 added it to
// `flashnext_attnfuse` and that RE-LOWERED the shipped `fn_attnfuse_front_h256_{bf16,fp8}` /
// `fn_attnfuse_combine_gate_q8_h256` (the FN86c shared-TU trap); here `flashnext_attnfuse` is main's source
// again, byte for byte. Built with -ffp-contract=off (kbuild's `flashnext_attn` prefix), as its parent.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include "sattn_prims.h"
#include "i8r_rot.h"

// I8-TRUNK-B6: I8R_B128 1 = `flashnext_attnfuse_r8b` (#includes this file): `fn_attnfuse_combine_gate_r8b_h256`,
// each head block rotates its own two had_128 blocks (i8r::rot8_b128 on wave 0 after one LDS hand-off) -- no
// per-token counter, no last arriver.
#ifndef I8R_B128
#define I8R_B128 0
#endif
#if I8R_B128
#define I8R_F7_NAME fn_attnfuse_combine_gate_r8b_h256
#else
#define I8R_F7_NAME fn_attnfuse_combine_gate_r8_h256
#endif

__device__ __forceinline__ float bf(float x) { return (float)(__bf16)x; }

// I8-TRUNK-B4 (`--fn-trunk w8i-hc8-head`): family 7 for the rotated int8 o_proj -- `fn_attnfuse_combine_gate_q8_h256`
// above, line for line, up to the gated bf16 store (no e4m3 quant); then the token's LAST arriving head block
// writes the row's rotated int8 codes + 1 x 128 scales into q / scales (i8r_rot.h, `fn_i8r_rot_q8_g2048`'s
// law; n == 2,048; i8ctr [tokens] zero at rest, self-resetting), which the plain iu8 o_proj cell reads.
extern "C" __global__ __launch_bounds__(256) void I8R_F7_NAME(
    sattn::Params a, int splits, int tile, const __bf16 *__restrict__ gate, __bf16 *__restrict__ gated,
    unsigned char *__restrict__ q, float *__restrict__ scales, int n, int hd, int gs, const float *__restrict__ i8sg,
    int *__restrict__ i8ctr) {
  using namespace sattn;
  extern __shared__ float wrow[];
  __shared__ float tree[256];
  __shared__ float gmaxs[8];
  const int d = threadIdx.x;
  const int job = blockIdx.x;
  const int tok = (int)((unsigned)job / (unsigned)a.nqh);
  const int qh = job - tok * a.nqh;
  uint16_t *out = (uint16_t *)a.dst + (long)job * kHead + d;
  const int seq = (int)((unsigned)tok / (unsigned)a.qrows);
  const int nctx = a.ctx_len[seq];
  uint32_t bits = 0;
  if (nctx > 0) {
    const int ntl = (int)((unsigned)(nctx + tile - 1) / (unsigned)tile);
    const int tps = (int)((unsigned)(ntl + splits - 1) / (unsigned)splits);
    const int used = (int)((unsigned)(ntl + tps - 1) / (unsigned)tps);
    const long nrow = (long)a.nseq * a.qrows * a.nqh * splits;
    const long base = (long)job * splits;
    const _Float16 *p16 = (const _Float16 *)a.work;
    const float *pm = (const float *)(p16 + nrow * kHead);
    const float *pl = pm + nrow;
    const int lane = d & 31;
    float gmax = kFloor;
    for (int s = lane; s < used; s += 32) gmax = fmaxf(gmax, pm[base + s]);
#pragma unroll
    for (int x = 16; x >= 1; x >>= 1)
      gmax = fmaxf(gmax, __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ x) << 2, __builtin_bit_cast(int, gmax))));
    float t = 0.0f;
    for (int s = d; s < used; s += 256) {
      const float m = pm[base + s];
      float w = (m <= kFloor) ? 0.0f : ex2(m - gmax);
      w = w * pl[base + s];
      t = t + w;
      wrow[s] = w;
    }
    tree[d] = t;
    lds_sync();
    if (d < 128) tree[d] = tree[d] + tree[d + 128];
    lds_sync();
    if (d < 64) tree[d] = tree[d] + tree[d + 64];
    lds_sync();
    float r32 = tree[lane] + tree[lane + 32];
#pragma unroll
    for (int step = 16; step >= 1; step >>= 1) {
      const int src = lane + step < 32 ? lane + step : lane;
      r32 = r32 + __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src << 2, __builtin_bit_cast(int, r32)));
    }
    const float tot = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, r32)));
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    int s = 0;
    const _Float16 *col = p16 + base * kHead + d;
    typedef float f32x4 __attribute__((ext_vector_type(4)));
    constexpr int kQuads = 3;
#pragma unroll 1
    for (; s + 4 * kQuads <= used; s += 4 * kQuads) {
      f16x2 h[2 * kQuads];
#pragma unroll
      for (int j = 0; j < 2 * kQuads; ++j) h[j] = (f16x2){col[(s + 2 * j) * kHead], col[(s + 2 * j + 1) * kHead]};
      sched_fence();
#pragma unroll
      for (int j = 0; j < kQuads; ++j) {
        const f32x4 w4 = *(const SATTN_LDS f32x4 *)lds_ptr(&wrow[s + 4 * j]);
        c0 = fmaf(w4.x, (float)h[2 * j].x, c0);
        c1 = fmaf(w4.y, (float)h[2 * j].y, c1);
        c2 = fmaf(w4.z, (float)h[2 * j + 1].x, c2);
        c3 = fmaf(w4.w, (float)h[2 * j + 1].y, c3);
        sched_fence();
      }
    }
    for (; s + 4 <= used; s += 4) {
      c0 = fmaf(wrow[s + 0], (float)col[(s + 0) * kHead], c0);
      c1 = fmaf(wrow[s + 1], (float)col[(s + 1) * kHead], c1);
      c2 = fmaf(wrow[s + 2], (float)col[(s + 2) * kHead], c2);
      c3 = fmaf(wrow[s + 3], (float)col[(s + 3) * kHead], c3);
    }
    for (; s < used; ++s) c0 = fmaf(wrow[s], (float)col[s * kHead], c0);
    float av = 0.0f;
    av = av + c0;
    av = av + c1;
    av = av + c2;
    av = av + c3;
    const int kvh = (int)((unsigned)qh / ((unsigned)a.nqh / (unsigned)a.nkvh));
    const float vd = a.vscale ? a.vscale[seq * a.nkvh + kvh] : 1.0f;
    const float r = tot > 0.0f ? (av * vd) / tot : 0.0f;
    bits = bf16_bits(r);
  }
  *out = (uint16_t)bits;
  // ---- fn_attn_gate_q8_t256 on this head's 256 values: sig = bf16(1 / (1 + expf(-g))), p = bf16(core sig),
  // the 128-group amax, sc = max(amax / 448, 1 / (448 x 512)), q = e4m3(clamp(p / sc, +-448))
  const float core = __builtin_bit_cast(float, bits << 16);
  const int e = qh * hd + d;
  const __bf16 g = gate[(long)tok * gs + (long)qh * 2 * hd + hd + d];
  const float sig = bf(1.f / (1.f + expf(-(float)g)));
  const __bf16 o = (__bf16)(core * sig);
  gated[(long)tok * n + e] = o;
#if I8R_B128
  // hd == 256 == the block: the head's 256 gated values x signs through LDS to wave 0, lane l = values l * 8..
  __shared__ float i8v[256];
  i8v[d] = (float)o * i8sg[e];
  __syncthreads();
  if (d < 32) {
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = i8v[d * 8 + j];
    const int c0 = qh * hd + d * 8;
    i8r::rot8_b128(v, (signed char *)q + (long)tok * n + c0, scales + (long)tok * (n >> 7) + (c0 >> 7));
  }
  (void)i8ctr;
#else
  __shared__ float i8lds[2048];
  __shared__ int i8last;
  if (!i8r::arrive_last(i8ctr + tok, a.nqh, i8last)) return;
  i8r::rot_row_t256(gated + (long)tok * n, i8sg, (signed char *)q + (long)tok * n, scales + (long)tok * (n >> 7), i8lds);
#endif
}
