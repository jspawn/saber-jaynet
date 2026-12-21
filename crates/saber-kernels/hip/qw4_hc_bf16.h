// Resident BF16 decode. Use the reference's one-wave norm, ordered split-K
// sum and exact sigmoid. The two grid barriers require all 64 resident WGs.
typedef unsigned int qw4_u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ bf16x8 qw4_bf_nt_ld(const __bf16 *p) {
  qw4_u32x4 v = __builtin_nontemporal_load((const qw4_u32x4 *)p);
  return __builtin_bit_cast(bf16x8, v);
}

template<int MODE, bool INJECT, int MF, bool WIDTH1, bool TILED>
__device__ __forceinline__ void qw4_bf_mix(
    const __bf16 *src, const __bf16 *blk, const __bf16 *inj, __bf16 *hid,
    const __bf16 *nw, const __bf16 *wdn, const __bf16 *wij, const __bf16 *wup,
    __bf16 *activated, unsigned *bar, __bf16 *xn, __bf16 *inj_out, __bf16 *bi, int m, float eps) {
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32, wg = blockIdx.x;
  const int row = lane % 16, kh = (lane / 16) * 8;
  const int ks = (WIDTH1 || m == 1) ? 16 : 8;
  constexpr int tiles = INJECT ? 17 : 16;

  // For MF == 1, map norm waves strictly onto wg >= tiles (47 or 48 WGs x 2
  // waves >= 64) so down-projection groups never contend with Phase 1 norm.
  int nr;
  if constexpr (MF == 1) {
    nr = 1000;
    if (wg >= tiles) {
      const int slot = wg - tiles;
      if (wave == 0) nr = slot;
      else if (wave == 1) nr = (64 - tiles) + slot;
    }
  } else {
    nr = wave * 64 + wg;
  }

  // Batched one-wave norm: hoist all global loads before reduction while
  // keeping exact reference (c, j) FP32 sum order and BF16 roundings.
  if (nr < m * 4) {
    const int s = nr % 4, r = nr / 4;
    const float inj_v = MODE == 2 ? (float)inj[nr] * 0.25f : 0.f;
    FnVec8 x[8], b[8], w[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      int k = c * 256 + lane * 8;
      x[c].u4 = *(const uint4 *)(src + (MODE == 1 ? r : nr) * FN_H + k);
      if constexpr (MODE == 2) b[c].u4 = *(const uint4 *)(blk + r * FN_H + k);
      w[c].u4 = *(const uint4 *)(nw + s * FN_H + k);
    }
    const float gain = MODE == 2 ? 2.f * fn_sigmoid(inj_v) : 0.f;
    float sum = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      int k = c * 256 + lane * 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if constexpr (MODE == 2) x[c].h[j] = (__bf16)((float)x[c].h[j] + (float)b[c].h[j] * gain);
        float v = (float)x[c].h[j];
        sum += v * v;
      }
      if constexpr (MODE != 0) *(uint4 *)(hid + nr * FN_H + k) = x[c].u4;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += fn_dpp_xor(sum, o);
    const float f = 1.f / sqrtf(sum / (float)FN_H + eps);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      int k = c * 256 + lane * 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float t = (float)x[c].h[j] * f;
        x[c].h[j] = (__bf16)(t + t * (float)w[c].h[j]);
      }
      *(uint4 *)(xn + nr * FN_H + k) = x[c].u4;
    }
  }
  qw4_hc_grid_bar0(bar, 64u);

  const int s_up = wave % 4, ct = (wave / 4) * 16, col = wg * 32 + ct + row;
  const __bf16 *wp_up = wup + (TILED ?
      (s_up * FN_H + col - row) * FN_R + row * 16 : (s_up * FN_H + col) * FN_R) + kh;
  constexpr int up_stride = TILED ? 256 : 16;
  bf16x8 weights[16];
  const bool early_up = (MF == 1) && (wg >= tiles);
  // Groups idle during Phase 2 fetch their up weights nontemporally alongside
  // the 16 down-projection groups, saturating GDDR6 across all 64 CUs.
  if (early_up) {
#pragma unroll
    for (int u = 0; u < 16; ++u) weights[u] = qw4_bf_nt_ld(wp_up + up_stride * u);
  }

  // Share padded LDS between Phase 2 partials and Phase 3 activations/streams.
  __shared__ __align__(16) union {
    float partial[WIDTH1 ? 16 : 8][16][17];
    struct {
      __bf16 lora[16][FN_R + 8];
      float up[4][16][33];
    } p3;
  } sm;

  // One group per 16 columns. Its eight waves own the complete
  // reference K partition for verification batches.
  for (int t = wg; t < tiles * MF; t += 64) {
    const int tile = t % tiles, base = (t / tiles) * 16;
    if (base >= m) break;
    const int r = tid / 16, c = tile * 16 + row;
    float first = 0.f;
    for (int q = wave; q < ks; q += 8) {
      const int width = FN_W / ks, k = q * width + kh;
      const __bf16 *a = xn + min(base + row, m - 1) * FN_W + k;
      // In each 16-column panel store consecutive 16x16 WMMA tiles.
      // Injection stays row-major. No dot product changes its K order.
      const int stride = TILED && tile != 16 ? 256 : 16;
      const __bf16 *w = tile == 16 ? wij + min(row, 3) * FN_W + k :
          TILED ? wdn + tile * 16 * FN_W + (q * width + row) * 16 + kh :
                  wdn + (tile * 16 + row) * FN_W + k;
      floatx8 acc = {};
      bf16x8 av[8], wv[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        av[u] = *(const bf16x8 *)(a + 16 * u);
        wv[u] = qw4_bf_nt_ld(w + stride * u);
      }
#pragma unroll 1
      for (int b = 128; b < width; b += 128) {
        bf16x8 next_a[8], next_w[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          next_a[u] = *(const bf16x8 *)(a + b + 16 * u);
          next_w[u] = qw4_bf_nt_ld(w + stride * (b / 16 + u));
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          acc = vg_wmma(av[u], wv[u], acc);
          av[u] = next_a[u];
          wv[u] = next_w[u];
        }
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) acc = vg_wmma(av[u], wv[u], acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) sm.partial[WIDTH1 ? q : wave][kh + e][row] = acc[e];
      if constexpr (WIDTH1) continue;
      qw4_hc_lds_bar();
      if (ks == 16 && q < 8) {
        first = sm.partial[0][r][row];
#pragma unroll
        for (int u = 1; u < 8; ++u) first += sm.partial[u][r][row];
        qw4_hc_lds_bar();
      }
    }
    if constexpr (WIDTH1) qw4_hc_lds_bar();
    if (r + base < m && c < FN_R + FN_NI) {
      float v = !WIDTH1 && ks == 16 ? first + sm.partial[0][r][row] : sm.partial[0][r][row];
#pragma unroll
      for (int u = 1; u < (WIDTH1 ? 16 : 8); ++u) v += sm.partial[u][r][row];
      if (c < FN_R) activated[(base + r) * FN_R + c] = (__bf16)fn_silu(bf(v) * 0.25f);
      else inj_out[(base + r) * 4 + row] = (__bf16)v;
    }
    if constexpr (MF == 4) qw4_hc_lds_bar();
  }
  // Injection group (wg == 16, 4 rows) finishes well before the 16 down tiles
  // and can preload its up weights before the second grid barrier.
  if constexpr (MF == 1 && INJECT) {
    if (wg == 16) {
#pragma unroll
      for (int u = 0; u < 16; ++u) weights[u] = qw4_bf_nt_ld(wp_up + up_stride * u);
    }
  }
  qw4_hc_grid_bar0(bar + 1, 64u);

  const bool loaded_up = early_up || (MF == 1 && INJECT && wg == 16);
  if constexpr (MF == 1) {
    if (!loaded_up) {
#pragma unroll
      for (int u = 0; u < 8; ++u) weights[u] = qw4_bf_nt_ld(wp_up + up_stride * u);
    }
    for (int v = tid; v < m * 32; v += 256)
      *(uint4 *)&sm.p3.lora[v / 32][(v % 32) * 8] = *(const uint4 *)(activated + v * 8);
    qw4_hc_lds_bar();
    if (!loaded_up) {
#pragma unroll
      for (int u = 8; u < 16; ++u) weights[u] = qw4_bf_nt_ld(wp_up + up_stride * u);
    }
    float xnv[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      int r = min(kh + e, m - 1);
      xnv[e] = (float)xn[r * FN_W + s_up * FN_H + col];
    }
    __builtin_amdgcn_sched_barrier(0);
    floatx8 acc = {};
    const int r_cl = min(row, m - 1);
#pragma unroll
    for (int u = 0; u < 8; ++u)
      acc = vg_wmma(*(const bf16x8 *)&sm.p3.lora[r_cl][16 * u + kh], weights[u], acc);
#pragma unroll
    for (int u = 8; u < 16; ++u)
      acc = vg_wmma(*(const bf16x8 *)&sm.p3.lora[r_cl][16 * u + kh], weights[u], acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      int r = kh + e;
      if (r < m) sm.p3.up[s_up][kh + e][ct + row] = fn_sigmoid(bf(acc[e])) * xnv[e];
    }
    qw4_hc_lds_bar();
    for (int j = tid; j < m * 32; j += 256) {
      int r = j / 32, c = j % 32;
      float y = 0.f;
#pragma unroll
      for (int t = 0; t < 4; ++t) y += sm.p3.up[t][r][c];
      bi[r * FN_H + wg * 32 + c] = (__bf16)(y * 0.25f);
    }
  } else {
#pragma unroll
    for (int u = 0; u < 16; ++u) weights[u] = qw4_bf_nt_ld(wp_up + up_stride * u);
    // Reuse this wave's weight tile across all verification rows.
#pragma unroll 1
    for (int mf = 0; mf < MF; ++mf) {
      int base = mf * 16;
      if (base >= m) break;
      for (int v = tid; v < min(16, m - base) * 32; v += 256)
        *(uint4 *)&sm.p3.lora[v / 32][(v % 32) * 8] = *(const uint4 *)(activated + base * FN_R + v * 8);
      qw4_hc_lds_bar();
      float xnv[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        int r = min(base + kh + e, m - 1);
        xnv[e] = (float)xn[r * FN_W + s_up * FN_H + col];
      }
      floatx8 acc = {};
      const int r_cl = min(row, m - base - 1);
#pragma unroll
      for (int u = 0; u < 16; ++u)
        acc = vg_wmma(*(const bf16x8 *)&sm.p3.lora[r_cl][16 * u + kh], weights[u], acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        int r = base + kh + e;
        if (r < m) sm.p3.up[s_up][kh + e][ct + row] = fn_sigmoid(bf(acc[e])) * xnv[e];
      }
      qw4_hc_lds_bar();
      for (int j = tid; j < min(m - base, 16) * 32; j += 256) {
        int r = j / 32, c = j % 32;
        float y = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) y += sm.p3.up[t][r][c];
        bi[(base + r) * FN_H + wg * 32 + c] = (__bf16)(y * 0.25f);
      }
      qw4_hc_lds_bar();
    }
  }
}

#define QW4_BF_DU(NAME, MODE, INJECT, MF, WIDTH1, TILED) \
extern "C" __global__ __launch_bounds__(256) void NAME( \
    const __bf16 *src, const __bf16 *blk, const __bf16 *inj, __bf16 *hid, \
    const __bf16 *nw, const __bf16 *wdn, const __bf16 *wij, const __bf16 *wup, \
    __bf16 *activated, unsigned *bar, __bf16 *xnorm, __bf16 *inj_out, __bf16 *bi, int m, float eps) { \
  qw4_bf_mix<MODE, INJECT, MF, WIDTH1, TILED>(src, blk, inj, hid, nw, wdn, wij, wup, activated, bar, xnorm, inj_out, bi, m, eps); \
}
#define QW4_BF_BAND(P, MF, WIDTH1, TILED) \
  QW4_BF_DU(P##mix_bf16, 0, true, MF, WIDTH1, TILED) \
  QW4_BF_DU(P##expand_bf16, 1, true, MF, WIDTH1, TILED) \
  QW4_BF_DU(P##combine_bf16, 2, true, MF, WIDTH1, TILED) \
  QW4_BF_DU(P##final_bf16, 2, false, MF, WIDTH1, TILED)
QW4_BF_BAND(qw4_hc_du_, 1, false, false)
QW4_BF_BAND(qw4_hc_du_m32_, 2, false, false)
QW4_BF_BAND(qw4_hc_du_m64_, 4, false, false)
QW4_BF_BAND(qw4_hc_du_k16_, 1, true, false)
QW4_BF_BAND(qw4_hc_du_tile_, 1, false, true)
QW4_BF_BAND(qw4_hc_du_tile_k16_, 1, true, true)
#undef QW4_BF_BAND
#undef QW4_BF_DU
