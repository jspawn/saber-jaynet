// Calibration-free online per-64-dim symmetric INT8 KV front fusion (`fn_attnfuse_front_h256_i8`).
// Separate code object so `flashnext_attnfuse` keeps its exact bytes. Built with -ffp-contract=off.
#define AF_ONLY_I8 1
#include "flashnext_attnfuse.hip"

#define KVT unsigned char
extern "C" __global__ __launch_bounds__(256) void fn_attnfuse_front_h256_i8(AF_PARAMS) {
  AF_FILL;
  af_front<true, true>(a);
}
#undef KVT
