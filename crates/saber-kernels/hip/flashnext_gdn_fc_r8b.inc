// Included once per state precision.

extern "C" __global__ __launch_bounds__(256) void GDN_NAME(fn86i_gdn_fused_update_nr8b_fc, w4k128v128_ab1)(
    SGDN_FUSED_PARAMS, SGDN_NQ8_PARAMS, sgdn::cf32 i8sg, sgdn::wi32 i8ctr) {
  const sgdn::Nq8Args tail = SGDN_NQ8_ARGS;
  (void)i8ctr;
  sgdn::fused_update<GDN_KIND, true, GDN_CARRY, 4, 1>(SGDN_FUSED_ARGS, &tail, i8sg, nullptr);
}

// Track B1: 64-WG CU-fill twins for b=1 (VS=4, 64t, grid=[64,1,1]) and b=2 (VS=2, 128t, grid=[64,1,1]).
// Synchronizes per-head nq8_tail across VS slices via self-resetting i8ctr[item] (100% bit-exact).
extern "C" __global__ __launch_bounds__(64) void GDN_NAME(fn86i_gdn_fused_update_nr8b_fc, w4k128v128_ab1_vs4)(
    SGDN_FUSED_PARAMS, SGDN_NQ8_PARAMS, sgdn::cf32 i8sg, sgdn::wi32 i8ctr) {
  const sgdn::Nq8Args tail = SGDN_NQ8_ARGS;
  sgdn::fused_update<GDN_KIND, true, GDN_CARRY, 4, 4>(SGDN_FUSED_ARGS, &tail, i8sg, i8ctr);
}

extern "C" __global__ __launch_bounds__(128) void GDN_NAME(fn86i_gdn_fused_update_nr8b_fc, w4k128v128_ab1_vs2)(
    SGDN_FUSED_PARAMS, SGDN_NQ8_PARAMS, sgdn::cf32 i8sg, sgdn::wi32 i8ctr) {
  const sgdn::Nq8Args tail = SGDN_NQ8_ARGS;
  sgdn::fused_update<GDN_KIND, true, GDN_CARRY, 4, 2>(SGDN_FUSED_ARGS, &tail, i8sg, i8ctr);
}

// Recurrent-update had_128 F5 twin for items > FUSED_MAX_ITEMS (b=4..8): keeps all 30 GDN layers
// fused into one norm + had_128 + int8 quant epilogue without a global barrier.
extern "C" __global__ __launch_bounds__(256) void GDN_NAME(fn86i_gdn_recurrent_nr8b_fc, k128_v128_ab1_vs1)(
    SGDN_REC_PARAMS, SGDN_NQ8_PARAMS, sgdn::cf32 i8sg, sgdn::wi32 i8ctr) {
  (void)i8ctr;
  sgdn::recurrent_nq8<GDN_KIND, true, GDN_CARRY, 4>(
      SGDN_REC_ARGS, SGDN_NQ8_ARGS, blockIdx.x, blockIdx.y, i8sg);
}
