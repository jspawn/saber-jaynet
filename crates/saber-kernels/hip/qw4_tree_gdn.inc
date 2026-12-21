// Included once per state precision. Commit accepted ancestors across every
// GDN layer in one launch. Grid (n_gdn_layers, H, nseq), block 256.
extern "C" __global__ __launch_bounds__(256) void GDN_NAME(qw4_gdn_tree16_advance_layers, k128_v128)(
    const unsigned long long *__restrict__ state_base,
    const unsigned long long *__restrict__ ts_base, long st_slot, long st_head,
    const int *__restrict__ slot, const int *__restrict__ slot_out, long ts_seq, long ts_head,
    const int *__restrict__ acc) {
  auto *state = (sgdn::StateElem<GDN_KIND>::type *)state_base[blockIdx.x];
  const float *ts = (const float *)ts_base[blockIdx.x];
  sgdn::tree_advance_kernel<16, GDN_KIND>(state, st_slot, st_head, slot, slot_out, ts, ts_seq, ts_head, acc,
                                blockIdx.z, blockIdx.y);
}

extern "C" __global__ __launch_bounds__(256) void GDN_NAME(qw4_gdn_tree16_nr8b, k128_v128_ab1_vs1_adv0)(
    sgdn::cbf q, sgdn::cbf k, sgdn::cbf v, sgdn::cbf av, sgdn::cbf bv, long ab_stride,
    sgdn::cf32 a_log, sgdn::cf32 dt_bias, sgdn::wbf state, long st_slot, long st_head,
    sgdn::ci32 slot, sgdn::wbf o, sgdn::ci32 cu, sgdn::cbf anc, sgdn::cf32 ts_in,
    sgdn::wf32 ts_out, long ts_seq, long ts_head, sgdn::ci32 acc, sgdn::cbf zg, sgdn::cf32 nw,
    float neps, int nact, int h, int hg, float scale, float sp_thr, sgdn::cbf nz, long nzs,
    sgdn::cbf nw8, sgdn::wbf nout, unsigned char *__restrict__ nq, sgdn::wf32 nsc, float neps8,
    sgdn::cf32 i8sg) {
  qw4_tc::tree_update_nplive<16, 1, false, false, GDN_KIND>(sgdn::TreeArgs{
      q, k, v, av, bv, ab_stride, a_log, dt_bias, state, st_slot, st_head, slot, o, cu, anc,
      ts_in, ts_out, ts_seq, ts_head, acc, zg, nw, neps, nact, h, hg, scale, sp_thr});
  __syncthreads();
  const int n = blockIdx.x, hv = blockIdx.y;
  const int bos = cu[n];
  const int T = min(cu[n + 1] - bos, 16);
  if (T <= 0) return;
  const sgdn::Nq8Args tail{nz, nzs, nw8, nout, nq, nsc, neps8};
  sgdn::nq8_tail<false, false, true>(o, h, tail, bos, T, hv, i8sg);
}

// Track B1: VS=2 (128t, grid=[1,16,2]) and VS=4 (64t, grid=[1,16,4]) twins of tree16_nr8b
// synchronizing per-head nq8_tail across VS slices via self-resetting i8ctr[n * h + hv].
extern "C" __global__ __launch_bounds__(128) void GDN_NAME(qw4_gdn_tree16_nr8b, k128_v128_ab1_vs2_adv0)(
    sgdn::cbf q, sgdn::cbf k, sgdn::cbf v, sgdn::cbf av, sgdn::cbf bv, long ab_stride,
    sgdn::cf32 a_log, sgdn::cf32 dt_bias, sgdn::wbf state, long st_slot, long st_head,
    sgdn::ci32 slot, sgdn::wbf o, sgdn::ci32 cu, sgdn::cbf anc, sgdn::cf32 ts_in,
    sgdn::wf32 ts_out, long ts_seq, long ts_head, sgdn::ci32 acc, sgdn::cbf zg, sgdn::cf32 nw,
    float neps, int nact, int h, int hg, float scale, float sp_thr, sgdn::cbf nz, long nzs,
    sgdn::cbf nw8, sgdn::wbf nout, unsigned char *__restrict__ nq, sgdn::wf32 nsc, float neps8,
    sgdn::cf32 i8sg, sgdn::wi32 i8ctr) {
  qw4_tc::tree_update_nplive<16, 2, false, false, GDN_KIND>(sgdn::TreeArgs{
      q, k, v, av, bv, ab_stride, a_log, dt_bias, state, st_slot, st_head, slot, o, cu, anc,
      ts_in, ts_out, ts_seq, ts_head, acc, zg, nw, neps, nact, h, hg, scale, sp_thr});
  const int n = blockIdx.x, hv = blockIdx.y;
  __shared__ int s_last;
  if (!i8r::arrive_last(i8ctr + n * h + hv, 2, s_last)) return;
  const int bos = cu[n];
  const int T = min(cu[n + 1] - bos, 16);
  if (T <= 0) return;
  const sgdn::Nq8Args tail{nz, nzs, nw8, nout, nq, nsc, neps8};
  sgdn::nq8_tail<false, false, true, 128>(o, h, tail, bos, T, hv, i8sg);
}

extern "C" __global__ __launch_bounds__(64) void GDN_NAME(qw4_gdn_tree16_nr8b, k128_v128_ab1_vs4_adv0)(
    sgdn::cbf q, sgdn::cbf k, sgdn::cbf v, sgdn::cbf av, sgdn::cbf bv, long ab_stride,
    sgdn::cf32 a_log, sgdn::cf32 dt_bias, sgdn::wbf state, long st_slot, long st_head,
    sgdn::ci32 slot, sgdn::wbf o, sgdn::ci32 cu, sgdn::cbf anc, sgdn::cf32 ts_in,
    sgdn::wf32 ts_out, long ts_seq, long ts_head, sgdn::ci32 acc, sgdn::cbf zg, sgdn::cf32 nw,
    float neps, int nact, int h, int hg, float scale, float sp_thr, sgdn::cbf nz, long nzs,
    sgdn::cbf nw8, sgdn::wbf nout, unsigned char *__restrict__ nq, sgdn::wf32 nsc, float neps8,
    sgdn::cf32 i8sg, sgdn::wi32 i8ctr) {
  qw4_tc::tree_update_nplive<16, 4, false, false, GDN_KIND>(sgdn::TreeArgs{
      q, k, v, av, bv, ab_stride, a_log, dt_bias, state, st_slot, st_head, slot, o, cu, anc,
      ts_in, ts_out, ts_seq, ts_head, acc, zg, nw, neps, nact, h, hg, scale, sp_thr});
  const int n = blockIdx.x, hv = blockIdx.y;
  __shared__ int s_last;
  if (!i8r::arrive_last(i8ctr + n * h + hv, 4, s_last)) return;
  const int bos = cu[n];
  const int T = min(cu[n + 1] - bos, 16);
  if (T <= 0) return;
  const sgdn::Nq8Args tail{nz, nzs, nw8, nout, nq, nsc, neps8};
  sgdn::nq8_tail<false, false, true, 64>(o, h, tail, bos, T, hv, i8sg);
}
