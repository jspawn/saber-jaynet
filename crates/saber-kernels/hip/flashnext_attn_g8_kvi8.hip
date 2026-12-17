// Calibration-free online per-64-dim symmetric INT8 KV attention kernels at GQA 8 (Qwen4-35B-A3B).
// Separate code object so `flashnext_attn_g8` keeps its exact bytes. Built with -ffp-contract=off.
#define SATTN_OPT_QV_LDS 1
#include "sattn_prefill.h"
#include "sattn_decode.h"

namespace qw4_flashnext_attn_kvi8 {
namespace {
using namespace sattn;
using Prefill = PrefillSpec<8, true, false, false, false, Skip::None, false, true>;
using RaggedPrefillI8 = PrefillSpec<8, true, false, false, false, Skip::None, false, true, true>;
using RaggedPrefillFp8 = PrefillSpec<8, true, false, false, false, Skip::None, false, false, true>;
using RaggedPrefillBf16 = PrefillSpec<8, false, false, false, false, Skip::None, false, false, true>;
template <int NW>
using PairDecode = DecodeSpec<8, NW, true, KeyMap::Pages, RowSrc::Uniform, MaskBy::Causal, Tail::Partial, true>;
using GatherPrefill = PrefillSpec<8, true, false, false, true, Skip::None, false, true>;
using GatherDecode = DecodeSpec<8, 4, true, KeyMap::List, RowSrc::Uniform, MaskBy::Bits, Tail::Partial, true>;
template <Skip SK>
using SkipPrefill = PrefillSpec<8, true, false, false, true, SK, false, true>;
}  // namespace

extern "C" __global__ void __launch_bounds__(768)
fn_attn_prefill_h256_gqa8_i8kv(sattn::Params args) {
  prefill_body<Prefill>(args, UnionKeys{});
}

extern "C" __global__ void __launch_bounds__(768)
fn_attn_prefill_ragged_h256_gqa8_i8kv(sattn::Params args, const int* cu_q, const int* seq_slots) {
  prefill_body<RaggedPrefillI8>(args, UnionKeys{}, cu_q, seq_slots);
}

extern "C" __global__ void __launch_bounds__(768)
fn_attn_prefill_ragged_h256_gqa8_fp8kv(sattn::Params args, const int* cu_q, const int* seq_slots) {
  prefill_body<RaggedPrefillFp8>(args, UnionKeys{}, cu_q, seq_slots);
}

extern "C" __global__ void __launch_bounds__(768)
fn_attn_prefill_ragged_h256_gqa8_bf16kv(sattn::Params args, const int* cu_q, const int* seq_slots) {
  prefill_body<RaggedPrefillBf16>(args, UnionKeys{}, cu_q, seq_slots);
}

extern "C" __global__ void __launch_bounds__(32)
fn_attn_decode_h256_gqa8_i8kv_nw1(sattn::Params args, int splits) {
  decode_body<PairDecode<1>>(args, splits, nullptr, nullptr, UnionKeys{}, nullptr);
}

extern "C" __global__ void __launch_bounds__(64)
fn_attn_decode_h256_gqa8_i8kv_nw2(sattn::Params args, int splits) {
  decode_body<PairDecode<2>>(args, splits, nullptr, nullptr, UnionKeys{}, nullptr);
}

extern "C" __global__ void __launch_bounds__(96)
fn_attn_decode_h256_gqa8_i8kv_nw3(sattn::Params args, int splits) {
  decode_body<PairDecode<3>>(args, splits, nullptr, nullptr, UnionKeys{}, nullptr);
}

extern "C" __global__ void __launch_bounds__(128)
fn_attn_decode_h256_gqa8_i8kv_nw4(sattn::Params args, int splits) {
  decode_body<PairDecode<4>>(args, splits, nullptr, nullptr, UnionKeys{}, nullptr);
}

extern "C" __global__ void __launch_bounds__(768)
fn_qsa_attn_prefill_h256_gqa8_i8kv(sattn::Params args, sattn::UnionKeys qa) {
  prefill_body<GatherPrefill>(args, qa);
}

extern "C" __global__ void __launch_bounds__(128)
fn_qsa_attn_decode_h256_gqa8_i8kv_nw4(sattn::Params args, int splits, sattn::UnionKeys qa) {
  decode_body<GatherDecode>(args, splits, nullptr, nullptr, qa, nullptr);
}

// QW4-W8b: 100% bit-exact (`bad_bits=0`) optimized INT8-KV QSA gather prefill for GQA=8, H=256:
// single `slots[kc]` lookup + page base shared by data & inline f16 scale, concurrent K+V global
// loads (1 RTT instead of 2 serialized RTTs), SGPR-hoisted uniform pointers, and kf[2]/vf[2]
// register cadence (drops scratch spills 52 -> 24 B, 1.08x faster on 8k, ~+16 ms at 64k).
__device__ __forceinline__ void qsa_i8_prefill_skip_fast(const sattn::Params& a,
                                                         const sattn::UnionKeys& uk) {
  using namespace sattn;
  constexpr int GQA = 8, BQ = 48, KR = 264, VR = 56, kBitRows = 64;
  __shared__ __attribute__((aligned(16))) _Float16 sm_k[48 * KR];
  __shared__ __attribute__((aligned(16))) _Float16 sm_v[kHead * VR];

  const int qb = __builtin_amdgcn_readfirstlane((int)blockIdx.x);
  const int kvh = __builtin_amdgcn_readfirstlane((int)blockIdx.y);
  const int seq = __builtin_amdgcn_readfirstlane((int)blockIdx.z);
  const int tid = (int)threadIdx.x, lane = tid & 31;
  const int wv = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int c = lane & 15, hh = lane >> 4;
  const int ql = __builtin_amdgcn_readfirstlane(a.qrows);
  const int nctx = __builtin_amdgcn_readfirstlane(a.ctx_len[seq]);
  if (nctx <= 0) return;

  const int cta = __builtin_amdgcn_readfirstlane(seq * (int)gridDim.x + qb);
  const int nkeys = __builtin_amdgcn_readfirstlane(uk.nkeys[cta]);
  const int ntiles = __builtin_amdgcn_readfirstlane((nkeys + 47) / 48);
  const int last = __builtin_amdgcn_readfirstlane(nkeys - 1);
  const int* __restrict__ slots = uk.kslot + (long)cta * uk.kstride;

  const int qil = (wv * 16 + c) >> 3;
  const uint8_t* __restrict__ bits_base =
      uk.kbits + (long)cta * uk.kstride * (kBitRows / 8);

  const float kd = a.kscale ? a.kscale[seq * a.nkvh + kvh] : 1.0f;
  const float mul = (a.sm_scale * kd) * kLog2e;

  f16x8 qf[16];
  {
    const int r = wv * 16 + c;
    const int hi = r & 7;
    const int qpos = qb * BQ + qil;
    const int qrow = qpos < ql ? qpos : ql - 1;
    const int qhead = kvh * GQA + hi;
    const long tok = (long)seq * ql + qrow;
    const uint16_t* qp = (const uint16_t*)a.query + (tok * a.nqh + qhead) * kHead + 8 * hh;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      const u32x4 w = ld16(qp + 16 * t);
      u32x4 o;
      o.x = rtz_pair(bf_lo(w.x) * mul, bf_hi(w.x) * mul);
      o.y = rtz_pair(bf_lo(w.y) * mul, bf_hi(w.y) * mul);
      o.z = rtz_pair(bf_lo(w.z) * mul, bf_hi(w.z) * mul);
      o.w = rtz_pair(bf_lo(w.w) * mul, bf_hi(w.w) * mul);
      qf[t] = __builtin_bit_cast(f16x8, o);
    }
  }

  const uint8_t* __restrict__ hb = (const uint8_t*)a.cache + (long)kvh * a.head_stride;
  const long pstride = a.page_stride;
  const int vkg = __builtin_amdgcn_readfirstlane(wv % 6);
  const int vdb = __builtin_amdgcn_readfirstlane(wv / 6);
  const int vgrp_off = kVScaleOff + vdb * 2;

  f32x8 acc[16];
#pragma unroll
  for (int g = 0; g < 16; ++g) acc[g] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
  float m_ref = kFloor, off = 0.0f - kFloor, l = 0.0f;

  for (int tile = 0; tile < ntiles; ++tile) {
    lds_sync();
    // Track B3: derive staging coords inside tile loop + issue K load after V->LDS even half
    // to keep peak VGPRs <= 240 (0 scratch spills at 768 threads).
    const int vg = lane >> 3, vi = lane & 7;
    const int vd0 = 64 * vdb + 16 * vg;
    const int kv_kc = min(tile * 48 + 8 * vkg + vi, last);
    const int vs = slots[kv_kc];
    const uint8_t* vpb = hb + (long)(vs >> 4) * pstride;
    const int vsl = vs & 15;
    const u32x4 vreg = load_tr16(vpb + (uint32_t)(vsl * kSlotElems + kHead + vd0));
    const float vsc = (float)(*(const _Float16*)(vpb + vgrp_off + vsl * 8));
    sched_fence();

    {
      const int d = vd0 + 2 * vi;
      u32x2 ev, od;
      unzip_pairs(vreg, ev, od);
      const int base_lane = 8 * vg;
      auto store_i8x8 = [&](u32x2 raw, int row_d) {
        u32x2 lo, hi;
        lo.x = rtz_pair(i8_byte(raw.x, 0) * __shfl(vsc, base_lane + 0, 32),
                        i8_byte(raw.x, 8) * __shfl(vsc, base_lane + 1, 32));
        lo.y = rtz_pair(i8_byte(raw.x, 16) * __shfl(vsc, base_lane + 2, 32),
                        i8_byte(raw.x, 24) * __shfl(vsc, base_lane + 3, 32));
        *lds_ptr((u32x2*)&sm_v[row_d * VR + 8 * vkg]) = lo;
        sched_fence();
        hi.x = rtz_pair(i8_byte(raw.y, 0) * __shfl(vsc, base_lane + 4, 32),
                        i8_byte(raw.y, 8) * __shfl(vsc, base_lane + 5, 32));
        hi.y = rtz_pair(i8_byte(raw.y, 16) * __shfl(vsc, base_lane + 6, 32),
                        i8_byte(raw.y, 24) * __shfl(vsc, base_lane + 7, 32));
        *lds_ptr((u32x2*)&sm_v[row_d * VR + 8 * vkg + 4]) = hi;
      };
      store_i8x8(ev, d);
      sched_fence();
      store_i8x8(od, d + 1);
    }
    sched_fence();
    const int kk = 2 * wv + (tid & 1);
    const int kch = lane >> 1;
    const int kgrp_off = kKScaleOff + (kch >> 2) * 2;
    const int k_kc = min(tile * 48 + kk, last);
    const int ks = slots[k_kc];
    const uint8_t* kpb = hb + (long)(ks >> 4) * pstride;
    const int ksl = ks & 15;
    const u32x4 kraw0 = ld16(kpb + (uint32_t)(ksl * kSlotElems + 16 * kch));
    const float ksc = (float)(*(const _Float16*)(kpb + kgrp_off + ksl * 8));
    sched_fence();
    *lds_ptr((f16x8*)&sm_k[kk * KR + 16 * kch]) = i8x8_to_f16_s((u32x2){kraw0.x, kraw0.y}, ksc);
    sched_fence();
    *lds_ptr((f16x8*)&sm_k[kk * KR + 16 * kch + 8]) = i8x8_to_f16_s((u32x2){kraw0.z, kraw0.w}, ksc);
    lds_sync();

#pragma unroll 1
    for (int mt = 0; mt < 3; ++mt) {
      const int kb = tile * 48 + 16 * mt + 8 * hh;
      const uint32_t mbyte = bits_base[(kb >> 3) * kBitRows + qil];
      if (!wave_any(mbyte != 0u)) continue;

      f32x8 sc = {0, 0, 0, 0, 0, 0, 0, 0};
      const SATTN_LDS _Float16* krow = lds_ptr(&sm_k[(16 * mt + c) * KR + 8 * hh]);
#pragma unroll
      for (int t0 = 0; t0 < 16; t0 += 2) {
        const f16x8 kf0 = *(const SATTN_LDS f16x8*)(krow + 16 * t0);
        const f16x8 kf1 = *(const SATTN_LDS f16x8*)(krow + 16 * (t0 + 1));
        sched_fence();
        sc = mma16(kf0, qf[t0], sc);
        sc = mma16(kf1, qf[t0 + 1], sc);
        sched_fence();
      }

#pragma unroll
      for (int e = 0; e < 8; ++e)
        if (!((mbyte >> e) & 1u)) sc[e] = -__builtin_inff();

      float smax = sc[0];
#pragma unroll
      for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);
      if (wave_any(smax > m_ref + 14.0f)) {
        const float rmax = fmaxf(smax, other_half(smax));
        const float mnew = fmaxf(fmaxf(m_ref, rmax), kFloor);
        const float alpha = ex2(m_ref - mnew);
#pragma unroll
        for (int g = 0; g < 16; ++g) acc[g] *= alpha;
        l *= alpha;
        m_ref = mnew;
        off = 0.0f - mnew;
      }

      float p[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) p[e] = ex2(sc[e] + off);
      uint32_t pw[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) pw[i] = rtz_pair(p[2 * i], p[2 * i + 1]);
#pragma unroll
      for (int i = 0; i < 4; ++i) l = dot2_ones(pw[i], l);
      const f16x8 pb = __builtin_bit_cast(f16x8, (u32x4){pw[0], pw[1], pw[2], pw[3]});
      const SATTN_LDS _Float16* vrow = lds_ptr(&sm_v[c * VR + 16 * mt + 8 * hh]);
#pragma unroll
      for (int g0 = 0; g0 < 16; g0 += 2) {
        const f16x8 vf0 = *(const SATTN_LDS f16x8*)(vrow + g0 * 16 * VR);
        const f16x8 vf1 = *(const SATTN_LDS f16x8*)(vrow + (g0 + 1) * 16 * VR);
        sched_fence();
        acc[g0] = mma16(vf0, pb, acc[g0]);
        acc[g0 + 1] = mma16(vf1, pb, acc[g0 + 1]);
        sched_fence();
      }
    }
  }

  const float lt = l + other_half(l);
  const int ep_r = wv * 16 + c;
  const int ep_qpos = qb * BQ + (ep_r >> 3);
  if (ep_qpos >= ql) return;
  const int ep_qhead = kvh * GQA + (ep_r & 7);
  const long ep_tok = (long)seq * ql + ep_qpos;
  const float vd = a.vscale ? a.vscale[seq * a.nkvh + kvh] : 1.0f;
  const float inv = lt > 0.0f ? vd / lt : 0.0f;
  uint16_t* dst = (uint16_t*)a.dst + (ep_tok * a.nqh + ep_qhead) * kHead + 8 * hh;
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    const f32x8 v = acc[g];
    u32x4 o;
    o.x = bf16_pair(v[0] * inv, v[1] * inv);
    o.y = bf16_pair(v[2] * inv, v[3] * inv);
    o.z = bf16_pair(v[4] * inv, v[5] * inv);
    o.w = bf16_pair(v[6] * inv, v[7] * inv);
    *(u32x4*)(dst + 16 * g) = o;
  }
}

extern "C" __global__ void __launch_bounds__(768)
fn124_qsa_attn_prefill_h256_gqa8_i8kv_skip(sattn::Params args, sattn::UnionKeys qa) {
  qsa_i8_prefill_skip_fast(args, qa);
}

extern "C" __global__ void __launch_bounds__(768)
fn124_qsa_attn_prefill_h256_gqa8_i8kv_skipctl(sattn::Params args, sattn::UnionKeys qa) {
  prefill_body<SkipPrefill<Skip::HalfVote>>(args, qa);
}

}  // namespace qw4_flashnext_attn_kvi8
