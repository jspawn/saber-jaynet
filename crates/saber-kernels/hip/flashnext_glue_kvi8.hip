// Calibration-free online per-64-dim symmetric INT8 KV append (`--fn-kv-dtype int8`).
// Page layout (8,704 B = 17 x 512 B O_DIRECT-aligned):
//   [0..8192):    16 slots x (K[256] i8 | V[256] i8), page_stride = 512
//   [8192..8320): k_scale[16][4] f16 (4 per-64-dim scales per slot)
//   [8320..8448): v_scale[16][4] f16 (4 per-64-dim scales per slot)
//   [8448..8704): zero padding (256 B), head_stride = 8704, block_stride = nkv * 8704
// Built with -ffp-contract=off (`flashnext_glue` prefix).
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

typedef unsigned int u32;

__device__ __forceinline__ signed char i8_quant(float x, float inv) {
  float q = rintf(x * inv);
  q = fminf(fmaxf(q, -127.0f), 127.0f);
  return (signed char)(int)q;
}

// grid (m, nkv), 128 threads: 4 waves x 32 lanes; wave g owns 64-dim group g (2 elems per lane).
extern "C" __global__ __launch_bounds__(128) void fn_kv_append_ring_h256_i8(
    const __bf16 *__restrict__ key, long key_stride, const __bf16 *__restrict__ value,
    long value_stride, unsigned char *__restrict__ kv, const long *__restrict__ slot,
    long block_stride, long page_stride, long head_stride, const __bf16 *__restrict__ ikey,
    long ikey_stride, __bf16 *__restrict__ ring, long *__restrict__ ring_pos,
    const long *__restrict__ ring_slot, const long *__restrict__ pos, int m, float k_scale,
    float v_scale) {
  (void)k_scale;
  (void)v_scale;
  const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int g = tid >> 5, lane = tid & 31;
  const long s = slot[t];
  if (s >= 0) {
    const long blk = s / 16, off = s % 16;
    const __bf16 *kp = key + (long)t * key_stride + (long)h * 256;
    const __bf16 *vp = value + (long)t * value_stride + (long)h * 256;
    unsigned char *page_base = kv + blk * block_stride + (long)h * head_stride;
    unsigned char *base = page_base + off * page_stride;
    const int d = g * 64 + lane * 2;
    const float k0 = (float)kp[d], k1 = (float)kp[d + 1];
    const float v0 = (float)vp[d], v1 = (float)vp[d + 1];
    float kamax = fmaxf(fabsf(k0), fabsf(k1));
    float vamax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      kamax = fmaxf(kamax, __shfl_xor(kamax, o, 32));
      vamax = fmaxf(vamax, __shfl_xor(vamax, o, 32));
    }
    const _Float16 ks_h = (_Float16)fmaxf(kamax * (1.0f / 127.0f), 1e-7f);
    const _Float16 vs_h = (_Float16)fmaxf(vamax * (1.0f / 127.0f), 1e-7f);
    const float kinv = 1.0f / (float)ks_h;
    const float vinv = 1.0f / (float)vs_h;
    const unsigned short kq =
        (unsigned short)((unsigned char)i8_quant(k0, kinv)) |
        ((unsigned short)((unsigned char)i8_quant(k1, kinv)) << 8);
    const unsigned short vq =
        (unsigned short)((unsigned char)i8_quant(v0, vinv)) |
        ((unsigned short)((unsigned char)i8_quant(v1, vinv)) << 8);
    *(unsigned short *)(base + d) = kq;
    *(unsigned short *)(base + 256 + d) = vq;
    if (lane == 0) {
      *(_Float16 *)(page_base + 8192 + off * 8 + g * 2) = ks_h;
      *(_Float16 *)(page_base + 8320 + off * 8 + g * 2) = vs_h;
    }
  }
  if (h != 0) return;
  const long rs = ring_slot[t];
  if (rs < 0) return;
  if (tid < 64) ((u32 *)(ring + rs * 128))[tid] = ((const u32 *)(ikey + (long)t * ikey_stride))[tid];
  if (tid < 3) ring_pos[rs * 3 + tid] = pos[(long)tid * m + t];
}
