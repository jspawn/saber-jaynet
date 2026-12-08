// Flash-Next recurrent-depth looped adapter kernels (`alesha-pro/Looped-Qwen3.8-Flash-Next`).
// Self-contained code object so every existing Flash-Next HSACO keeps its exact bytes.
//
//   fn_loop_entry_norm_f32        4-stream GroupedRMSNorm of (s_prev, anchor) + per-stream anchor RMS
//   fn_loop_f32_gemm_nt           FP32 [m, K] @ [R, K]^T -> [m, R] (entry_a & mix_a)
//   fn_loop_entry_out_bf16        HCPreFoldedWorkspaceEntry residual combine -> BF16
//   fn_loop_mixer_norm_f32        4-stream GroupedRMSNorm of m_prev -> FP32
//   fn_loop_mixer_out_bf16        HCPreFoldedCrossPassMixer residual combine -> BF16
//   fn_lora_proj_a_bf16           BF16 [m, K] @ [R, K]^T -> [m, R] BF16
//   fn_lora_shared_down_proj_a_bf16  SiLU(gu_gate)*gu_up @ [R, inter]^T -> [m, R] BF16 (meta[2] gated)
//   fn_lora_add_b_bf16            out[(row0+t)*ld + col_off + j] += h @ B_t (optional meta[2] row0)
//   fn_loop_cd_hidden_bf16        FP32 LoopCD-Hidden extrapolation with optional RMS match
//
// Built with -ffp-contract=off (the `flashnext_loop` row of saber-kbuild's EXTRA_FLAGS).
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <math.h>

static constexpr int LOOP_HC_COUNT = 4;
static constexpr int LOOP_HC_GDIM = 2560;
static constexpr int LOOP_HC_DIM = LOOP_HC_COUNT * LOOP_HC_GDIM; // 10240

__device__ __forceinline__ float block_reduce_sum_256(float v, float *smem) {
  const int tid = threadIdx.x;
  smem[tid] = v;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) smem[tid] += smem[tid + stride];
    __syncthreads();
  }
  const float res = smem[0];
  __syncthreads();
  return res;
}

// Grid: (m, 4, 1), Block: 256.
// Writes cat_out[t, 0..10240] = GroupedRMSNorm(s_prev, norm_s)
//        cat_out[t, 10240..20480] = GroupedRMSNorm(anchor, norm_a)
//        a_rms_out[t, g] = sqrt(mean(anchor[t, g]^2) + eps)
extern "C" __global__ __launch_bounds__(256) void fn_loop_entry_norm_f32(
    const __bf16 *__restrict__ s_prev,
    const __bf16 *__restrict__ anchor,
    const float *__restrict__ norm_s,
    const float *__restrict__ norm_a,
    float *__restrict__ cat_out,
    float *__restrict__ a_rms_out,
    int m,
    float eps) {
  const int t = blockIdx.x;
  const int g = blockIdx.y;
  const int tid = threadIdx.x;
  if (t >= m || g >= LOOP_HC_COUNT) return;

  const size_t base = (size_t)t * LOOP_HC_DIM + (size_t)g * LOOP_HC_GDIM;
  const size_t wbase = (size_t)g * LOOP_HC_GDIM;

  float s_acc = 0.0f;
  float a_acc = 0.0f;
  for (int j = tid; j < LOOP_HC_GDIM; j += 256) {
    const float sv = (float)s_prev[base + j];
    const float av = (float)anchor[base + j];
    s_acc += sv * sv;
    a_acc += av * av;
  }

  __shared__ float smem[256];
  const float s_tot = block_reduce_sum_256(s_acc, smem);
  const float a_tot = block_reduce_sum_256(a_acc, smem);

  const float s_rsqrt = 1.0f / sqrtf(s_tot / (float)LOOP_HC_GDIM + eps);
  const float a_rms = sqrtf(a_tot / (float)LOOP_HC_GDIM + eps);
  const float a_rsqrt = 1.0f / a_rms;

  if (tid == 0) {
    a_rms_out[(size_t)t * LOOP_HC_COUNT + g] = a_rms;
  }

  float *ns_dst = cat_out + (size_t)t * (2 * LOOP_HC_DIM) + (size_t)g * LOOP_HC_GDIM;
  float *na_dst = cat_out + (size_t)t * (2 * LOOP_HC_DIM) + LOOP_HC_DIM + (size_t)g * LOOP_HC_GDIM;
  for (int j = tid; j < LOOP_HC_GDIM; j += 256) {
    const float sv = (float)s_prev[base + j];
    const float av = (float)anchor[base + j];
    ns_dst[j] = sv * s_rsqrt * norm_s[wbase + j];
    na_dst[j] = av * a_rsqrt * norm_a[wbase + j];
  }
}

// Grid: (r, m, 1), Block: 256.
// Computes out[t, ri] = sum_{j=0..k-1} x[t, j] * w[ri, j] in FP32.
extern "C" __global__ __launch_bounds__(256) void fn_loop_f32_gemm_nt(
    const float *__restrict__ x,
    const float *__restrict__ w,
    float *__restrict__ out,
    int m,
    int k,
    int r) {
  const int ri = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  if (ri >= r || t >= m) return;

  const float *xr = x + (size_t)t * k;
  const float *wr = w + (size_t)ri * k;
  float acc = 0.0f;
  for (int j = tid; j < k; j += 256) {
    acc += xr[j] * wr[j];
  }
  __shared__ float smem[256];
  const float tot = block_reduce_sum_256(acc, smem);
  if (tid == 0) {
    out[(size_t)t * r + ri] = tot;
  }
}

// Grid: (40, m, 1), Block: 256.
// entry_b_t has layout [rank, 10240] FP32 (coalesced across j).
// out[t, j] = bf16(anchor + tanh_gs * (ns * a_rms[g] - anchor) + gm * (h @ entry_b_t))
extern "C" __global__ __launch_bounds__(256) void fn_loop_entry_out_bf16(
    const __bf16 *__restrict__ anchor,
    const float *__restrict__ cat,
    const float *__restrict__ a_rms,
    const float *__restrict__ h,
    const float *__restrict__ entry_b_t,
    const float *__restrict__ tanh_gs,
    const float *__restrict__ gm,
    __bf16 *__restrict__ out,
    int m,
    int rank) {
  const int j = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (t >= m) return;

  __shared__ float sh[256];
  for (int ri = threadIdx.x; ri < rank; ri += 256) {
    sh[ri] = h[(size_t)t * rank + ri];
  }
  __syncthreads();
  if (j >= LOOP_HC_DIM) return;

  float delta = 0.0f;
  for (int ri = 0; ri < rank; ++ri) {
    delta += sh[ri] * entry_b_t[(size_t)ri * LOOP_HC_DIM + j];
  }
  const int g = j / LOOP_HC_GDIM;
  const float af = (float)anchor[(size_t)t * LOOP_HC_DIM + j];
  const float ns = cat[(size_t)t * (2 * LOOP_HC_DIM) + j];
  const float s_hat = ns * a_rms[(size_t)t * LOOP_HC_COUNT + g];
  const float y = af + tanh_gs[j] * (s_hat - af) + gm[j] * delta;
  out[(size_t)t * LOOP_HC_DIM + j] = (__bf16)y;
}

// Grid: (m, 4, 1), Block: 256.
// Writes u_out[t, 0..10240] = GroupedRMSNorm(m_prev, norm_w) in FP32.
extern "C" __global__ __launch_bounds__(256) void fn_loop_mixer_norm_f32(
    const __bf16 *__restrict__ m_prev,
    const float *__restrict__ norm_w,
    float *__restrict__ u_out,
    int m,
    float eps) {
  const int t = blockIdx.x;
  const int g = blockIdx.y;
  const int tid = threadIdx.x;
  if (t >= m || g >= LOOP_HC_COUNT) return;

  const size_t base = (size_t)t * LOOP_HC_DIM + (size_t)g * LOOP_HC_GDIM;
  const size_t wbase = (size_t)g * LOOP_HC_GDIM;
  float acc = 0.0f;
  for (int j = tid; j < LOOP_HC_GDIM; j += 256) {
    const float v = (float)m_prev[base + j];
    acc += v * v;
  }
  __shared__ float smem[256];
  const float tot = block_reduce_sum_256(acc, smem);
  const float rsqrt = 1.0f / sqrtf(tot / (float)LOOP_HC_GDIM + eps);
  for (int j = tid; j < LOOP_HC_GDIM; j += 256) {
    u_out[base + j] = (float)m_prev[base + j] * rsqrt * norm_w[wbase + j];
  }
}

// Grid: (40, m, 1), Block: 256.
// mix_b_t has layout [rank, 10240] FP32.
// out[t, j] = bf16(x + dk_eff * x + g_eff * (h @ mix_b_t))  (in-place x == out is safe).
extern "C" __global__ __launch_bounds__(256) void fn_loop_mixer_out_bf16(
    const __bf16 *__restrict__ x,
    const float *__restrict__ h,
    const float *__restrict__ mix_b_t,
    const float *__restrict__ g_eff,
    const float *__restrict__ dk_eff,
    __bf16 *__restrict__ out,
    int m,
    int rank) {
  const int j = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (t >= m) return;

  __shared__ float sh[256];
  for (int ri = threadIdx.x; ri < rank; ri += 256) {
    sh[ri] = h[(size_t)t * rank + ri];
  }
  __syncthreads();
  if (j >= LOOP_HC_DIM) return;

  float delta = 0.0f;
  for (int ri = 0; ri < rank; ++ri) {
    delta += sh[ri] * mix_b_t[(size_t)ri * LOOP_HC_DIM + j];
  }
  const float xf = (float)x[(size_t)t * LOOP_HC_DIM + j];
  const float y = xf + dk_eff[j] * xf + g_eff[j] * delta;
  out[(size_t)t * LOOP_HC_DIM + j] = (__bf16)y;
}

// Grid: (r, m, 1), Block: 256.
// Computes h_out[t, ri] = bf16(sum_{j=0..k-1} (float)x[t, j] * (float)a[ri, j]).
extern "C" __global__ __launch_bounds__(256) void fn_lora_proj_a_bf16(
    const __bf16 *__restrict__ x,
    const __bf16 *__restrict__ a,
    __bf16 *__restrict__ h_out,
    int m,
    int k,
    int r) {
  const int ri = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  if (ri >= r || t >= m) return;

  const __bf16 *xr = x + (size_t)t * k;
  const __bf16 *ar = a + (size_t)ri * k;
  float acc = 0.0f;
  for (int j = tid; j < k; j += 256) {
    acc += (float)xr[j] * (float)ar[j];
  }
  __shared__ float smem[256];
  const float tot = block_reduce_sum_256(acc, smem);
  if (tid == 0) {
    h_out[(size_t)t * r + ri] = (__bf16)tot;
  }
}

// Grid: (r, m, 1), Block: 256.
// Shared-expert down_proj LoRA A projection directly from packed `gu` at rows `meta[2] .. meta[2]+m`.
// No-ops when `meta[2] < 0` (rank without shared expert under EP).
extern "C" __global__ __launch_bounds__(256) void fn_lora_shared_down_proj_a_bf16(
    const __bf16 *__restrict__ gu,
    const int *__restrict__ meta,
    const __bf16 *__restrict__ a,
    __bf16 *__restrict__ h_out,
    int m,
    int inter,
    int r) {
  const int ri = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  if (ri >= r || t >= m) return;
  const int sh0 = meta[2];
  if (sh0 < 0) return;

  const __bf16 *grow = gu + (size_t)(sh0 + t) * (size_t)(2 * inter);
  const __bf16 *urow = grow + inter;
  const __bf16 *ar = a + (size_t)ri * inter;
  float acc = 0.0f;
  for (int j = tid; j < inter; j += 256) {
    const float g = (float)grow[j];
    const float u = (float)urow[j];
    const float act = (g / (1.0f + expf(-g))) * u;
    const float act_bf = (float)((__bf16)act);
    acc += act_bf * (float)ar[j];
  }
  __shared__ float smem[256];
  const float tot = block_reduce_sum_256(acc, smem);
  if (tid == 0) {
    h_out[(size_t)t * r + ri] = (__bf16)tot;
  }
}

// Grid: (ceil(n / 256), m, 1), Block: 256.
// Adds (h[t, :] @ b_t[:, j]) to out[(row0 + t) * ld_out + col_off + j].
// When `meta != nullptr`, uses `row0 = meta[2]` and no-ops if `meta[2] < 0`.
extern "C" __global__ __launch_bounds__(256) void fn_lora_add_b_bf16(
    const __bf16 *__restrict__ h,
    const __bf16 *__restrict__ b_t,
    __bf16 *__restrict__ out,
    const int *__restrict__ meta,
    int m,
    int r,
    int n,
    int col_off,
    int ld_out) {
  const int j = blockIdx.x * 256 + threadIdx.x;
  const int t = blockIdx.y;
  if (t >= m) return;
  int row = t;
  if (meta != nullptr) {
    const int sh0 = meta[2];
    if (sh0 < 0) return;
    row = sh0 + t;
  }

  __shared__ float sh[64];
  if (threadIdx.x < r) {
    sh[threadIdx.x] = (float)h[(size_t)t * r + threadIdx.x];
  }
  __syncthreads();
  if (j >= n) return;

  float delta = 0.0f;
  for (int ri = 0; ri < r; ++ri) {
    delta += sh[ri] * (float)b_t[(size_t)ri * n + j];
  }
  const size_t idx = (size_t)row * ld_out + (size_t)(col_off + j);
  out[idx] = (__bf16)((float)out[idx] + delta);
}

// Grid: (m, 1, 1), Block: 256.
// In-place FP32 LoopCD-Hidden across all 4 HC streams (W = 10240):
//   cand = m_curr + omega * (m_curr - m_ref)
//   if rms_match: cand *= rms(m_curr) / rms(cand)
extern "C" __global__ __launch_bounds__(256) void fn_loop_cd_hidden_bf16(
    __bf16 *__restrict__ m_curr,
    const __bf16 *__restrict__ m_ref,
    int m,
    float omega,
    int rms_match,
    float eps) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  if (t >= m) return;

  __bf16 *mc = m_curr + (size_t)t * LOOP_HC_DIM;
  const __bf16 *mr = m_ref + (size_t)t * LOOP_HC_DIM;

  float scale = 1.0f;
  if (rms_match != 0) {
    float c_sum = 0.0f;
    float d_sum = 0.0f;
    for (int j = tid; j < LOOP_HC_DIM; j += 256) {
      const float cf = (float)mc[j];
      const float rf = (float)mr[j];
      const float cand = cf + omega * (cf - rf);
      c_sum += cf * cf;
      d_sum += cand * cand;
    }
    __shared__ float smem[256];
    const float c_tot = block_reduce_sum_256(c_sum, smem);
    const float d_tot = block_reduce_sum_256(d_sum, smem);
    const float c_rms = sqrtf(c_tot / (float)LOOP_HC_DIM + eps);
    const float d_rms = sqrtf(d_tot / (float)LOOP_HC_DIM + eps);
    scale = c_rms / d_rms;
  }

  for (int j = tid; j < LOOP_HC_DIM; j += 256) {
    const float cf = (float)mc[j];
    const float rf = (float)mr[j];
    const float cand = cf + omega * (cf - rf);
    mc[j] = (__bf16)(cand * scale);
  }
}
