// Saber two-rank all-reduce, global-parity forms (CLEANROOM-2, CR2-4c): the instantiation table of code object
// `flashnext_ar_gp` (Flash-Next's `--fn-ar gp`, the default). The one-shot bodies of sar_rot.h / sar_exact.h with
// the global-parity line: every one of the 96 counters (ar_seq / ar_flags words 128..223, shared by the two forms)
// advances once a call whatever the grid, so the slot is the call's parity. `_chk` = the race-check level + the
// sender's s in check-row piece 1; `_chkctl` = the checked body with the receiver's wait removed (a control the
// checker must catch). The wht6 body is placed first (code placement of the large body: spec 5.3).
#include "sar_rot.h"
#include "sar_exact.h"

extern "C" __global__ void __launch_bounds__(1024) saber_ar_oneshot_2rank_wht6_bf16_gp(SAR_ROT_PARAMS) {
  sar::rot_oneshot<6, sar::kBf16, sar::kGlobal, sar::kNoCheck>(SAR_ROT_ARGS);
}

extern "C" __global__ void __launch_bounds__(1024) saber_ar_oneshot_2rank_wht6_bf16_gp_chk(SAR_ROT_PARAMS) {
  sar::rot_oneshot<6, sar::kBf16, sar::kGlobal, sar::kChecked>(SAR_ROT_ARGS);
}

extern "C" __global__ void __launch_bounds__(1024) saber_ar_oneshot_2rank_exact_bf16_gp(SAR_EXACT_PARAMS) {
  sar::exact_oneshot<sar::kBf16, sar::kGlobal, sar::kNoCheck>(SAR_EXACT_ARGS);
}

extern "C" __global__ void __launch_bounds__(1024) saber_ar_oneshot_2rank_exact_bf16_gp_chk(SAR_EXACT_PARAMS) {
  sar::exact_oneshot<sar::kBf16, sar::kGlobal, sar::kChecked>(SAR_EXACT_ARGS);
}

extern "C" __global__ void __launch_bounds__(1024) saber_ar_oneshot_2rank_exact_bf16_gp_chkctl(SAR_EXACT_PARAMS) {
  sar::exact_oneshot<sar::kBf16, sar::kGlobal, sar::kCheckedNoWait>(SAR_EXACT_ARGS);
}

// QW4-W10c: Zero-CU hardware SDMA WHT6 prefill AllReduce overlap primitives.
// Reuses sar_rot.h's exact 6-bit Walsh-Hadamard quantisation/dequantisation math (bit-exact with
// saber_ar_oneshot_2rank_wht6_bf16_gp) while replacing the shader-WG PCIe push with contiguous
// local pack + hipMemcpyDeviceToDeviceNoCU on a side stream + per-slice unpack_add overlapped
// behind HC Down+Up (fn179 + p4s).

extern "C" __global__ void __launch_bounds__(256)
qw4_ar_sdma_wht6_pack(const unsigned short* in, char* loc, int n_groups, int n_chunks, long scale_off) {
  using G = sar::Rot<6>;
  const int tid = (int)threadIdx.x;
  const int wave = tid >> 5, nwaves = (int)blockDim.x >> 5;
  const int lane = tid & 31, j = lane & 7;
  const float nrm = sar::rsq(64.0f);
  const sar::ChunkRun cr = sar::block_chunks(n_chunks, (int)gridDim.x, (int)blockIdx.x);
  for (int c = cr.c0 + wave; c < cr.c1; c += nwaves) {
    sar::u32 w[G::NWORD];
#pragma unroll
    for (int i = 0; i < G::NWORD; ++i) w[i] = 0u;
    float x[G::ITERS][8];
#pragma unroll
    for (int t = 0; t < G::ITERS; ++t) {
      const long g = (long)c * G::CG + 4 * t + (lane >> 3);
      if (g < n_groups) {
        sar::load8<sar::kBf16>((const int4*)(in + g * 64 + 8 * j), x[t]);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) x[t][i] = 0.0f;
      }
    }
#pragma unroll
    for (int t = 0; t < G::ITERS; ++t) {
      const long g = (long)c * G::CG + 4 * t + (lane >> 3);
      sar::fwht(x[t], j, nrm);
      sar::u32 code[8];
      const float sc = sar::quantise<6>(x[t], code);
      if (j == 0 && g < n_groups) {
        sar::sc16(loc, scale_off)[g] = (sar::u16)(__float_as_uint(sc) >> 16);
      }
      switch (t) {
#define QW4_SDMA_PUT(T) \
  case T: sar::put_symbols<6, T>(w, code); break;
        QW4_SDMA_PUT(0) QW4_SDMA_PUT(1) QW4_SDMA_PUT(2) QW4_SDMA_PUT(3)
        QW4_SDMA_PUT(4) QW4_SDMA_PUT(5) QW4_SDMA_PUT(6) QW4_SDMA_PUT(7)
#undef QW4_SDMA_PUT
      }
    }
#pragma unroll
    for (int u = 0; u < G::NU4; ++u) {
      const long idx = (long)c * G::U4PC + u * 32 + lane;
      const uint4 v = make_uint4(w[4 * u], w[4 * u + 1], w[4 * u + 2], w[4 * u + 3]);
      *sar::u4_at(loc, idx) = v;
    }
  }
}

extern "C" __global__ void __launch_bounds__(64)
qw4_ar_sdma_wait_ack(const unsigned* my_ack, unsigned need_seq) {
  if (threadIdx.x == 0 && need_seq > 0u) {
    sar::u64 z = 0;
    while (sar::flag_acquire(my_ack) < need_seq) {
      __builtin_amdgcn_s_sleep(2);
      if (++z > SABER_AR_SPIN_MAX) __builtin_trap();
    }
  }
}

extern "C" __global__ void __launch_bounds__(64)
qw4_ar_sdma_signal(unsigned* peer_ready, unsigned seq) {
  if (threadIdx.x == 0) {
    sar::fence_sys();
    sar::flag_release(peer_ready, seq);
  }
}

extern "C" __global__ void __launch_bounds__(256)
qw4_ar_sdma_wht6_unpack_add(const char* my_scr, const char* loc, unsigned short* out, const unsigned* my_ready,
                            unsigned* peer_ack, unsigned* arr_cnt, int n_groups, int n_chunks, long scale_off,
                            unsigned seq) {
  using G = sar::Rot<6>;
  const int tid = (int)threadIdx.x;
  const int wave = tid >> 5, nwaves = (int)blockDim.x >> 5;
  const int lane = tid & 31, j = lane & 7;
  const float nrm = sar::rsq(64.0f);
  const sar::ChunkRun cr = sar::block_chunks(n_chunks, (int)gridDim.x, (int)blockIdx.x);
  if (tid == 0) {
    sar::u64 z = 0;
    while (sar::flag_acquire(my_ready) < seq) {
      __builtin_amdgcn_s_sleep(2);
      if (++z > SABER_AR_SPIN_MAX) __builtin_trap();
    }
  }
  __syncthreads();
  sar::acquire_opt(1);
  for (int c = cr.c0 + wave; c < cr.c1; c += nwaves) {
    sar::u32 pw[G::NWORD], mw[G::NWORD];
#pragma unroll
    for (int u = 0; u < G::NU4; ++u) {
      const long idx = (long)c * G::U4PC + u * 32 + lane;
      const uint4 a = *sar::u4_at(my_scr, idx);
      const uint4 b = *sar::u4_at(loc, idx);
      pw[4 * u] = a.x; pw[4 * u + 1] = a.y; pw[4 * u + 2] = a.z; pw[4 * u + 3] = a.w;
      mw[4 * u] = b.x; mw[4 * u + 1] = b.y; mw[4 * u + 2] = b.z; mw[4 * u + 3] = b.w;
    }
#pragma unroll
    for (int t = 0; t < G::ITERS; ++t) {
      const long g = (long)c * G::CG + 4 * t + (lane >> 3);
      const bool live = g < n_groups;
      float sp = 0.0f, sm = 0.0f;
      if (live) {
        sp = sar::bf(sar::sc16(my_scr, scale_off)[g]);
        sm = sar::bf(sar::sc16(loc, scale_off)[g]);
      }
      sar::u32 cp[8], cm[8];
      switch (t) {
#define QW4_SDMA_GET(T)                         \
  case T:                                       \
    sar::get_symbols_at<6, T>(pw, cp);          \
    sar::get_symbols_at<6, T>(mw, cm);          \
    break;
        QW4_SDMA_GET(0) QW4_SDMA_GET(1) QW4_SDMA_GET(2) QW4_SDMA_GET(3)
        QW4_SDMA_GET(4) QW4_SDMA_GET(5) QW4_SDMA_GET(6) QW4_SDMA_GET(7)
#undef QW4_SDMA_GET
      }
      float v[8];
      sar::dequant_add<6>(cp, sp, cm, sm, v);
      sar::fwht(v, j, nrm);
      if (live) *(int4*)(out + g * 64 + 8 * j) = sar::pack8<sar::kBf16>(v);
    }
  }
  __syncthreads();
  if (tid == 0) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    unsigned prev = __hip_atomic_fetch_add(arr_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (prev + 1u == (unsigned)gridDim.x) {
      __hip_atomic_store(arr_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      sar::flag_release(peer_ack, seq);
    }
  }
}

extern "C" __global__ void __launch_bounds__(64)
qw4_ar_sdma_wait_ack_all(const unsigned* my_ack_base, int n_slices, unsigned seq) {
  if (threadIdx.x == 0 && seq > 0u) {
    for (int k = 0; k < n_slices; ++k) {
      sar::u64 z = 0;
      while (sar::flag_acquire(my_ack_base + k) < seq) {
        __builtin_amdgcn_s_sleep(2);
        if (++z > SABER_AR_SPIN_MAX) __builtin_trap();
      }
    }
  }
}

// Same launch ABI as the packed path. Each group is 64 BF16 elements.
// No conversion of either operand before sar::add_word.
extern "C" __global__ void __launch_bounds__(256)
qw4_ar_sdma_bf16_pack(const int4* in, int4* dst, int groups, int, long) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < 8u * groups; i += gridDim.x * blockDim.x)
    dst[i] = in[i];
  sar::fence_sys();
}

extern "C" __global__ void __launch_bounds__(256)
qw4_ar_sdma_bf16_unpack_add(const int4* peer, const int4* local, int4* out, const unsigned* ready,
                            unsigned* ack, unsigned* ctr, int groups, int, long, unsigned seq) {
  if (threadIdx.x == 0) {
    sar::u64 spins = 0;
    while (sar::flag_acquire(ready) < seq) {
      if (++spins > SABER_AR_SPIN_MAX) __builtin_trap();
      __builtin_amdgcn_s_sleep(2);
    }
  }
  __syncthreads();
  sar::acquire_opt(1);
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < 8u * groups; i += gridDim.x * blockDim.x)
    out[i] = sar::add_word<sar::kBf16>(local[i], peer[i]);
  __syncthreads();
  if (threadIdx.x == 0) {
    if (__hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
      __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      sar::flag_release(ack, seq);
    }
  }
}
