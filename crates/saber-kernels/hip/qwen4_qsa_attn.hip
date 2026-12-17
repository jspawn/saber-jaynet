// Qwen4-35B-A3B (qwen4_moe) QSA gather attention at GQA8, head_dim 256, bf16 KV.
// Instantiates Saber's cleanroom sattn_prefill / sattn_decode templates with UnionKeys.
#include "sattn_decode.h"
#include "sattn_prefill.h"

namespace {
using namespace sattn;
using GatherPrefill = PrefillSpec<8, false, false, false, true, Skip::None, false>;
using GatherPrefillBq32 = PrefillSpec<8, false, false, false, true, Skip::Wave, false, false, false, 32>;
using GatherDecodeNw4 = DecodeSpec<8, 4, false, KeyMap::List, RowSrc::Uniform, MaskBy::Bits, Tail::Partial>;
using GatherDecodeNw1 = DecodeSpec<8, 1, false, KeyMap::List, RowSrc::Uniform, MaskBy::Bits, Tail::Partial>;
}  // namespace

extern "C" __global__ __launch_bounds__(768) void
q4_qsa_attn_prefill_h256_gqa8_bf16kv(sattn::Params args, sattn::UnionKeys qa) {
  prefill_body<GatherPrefill>(args, qa);
}

extern "C" __global__ __launch_bounds__(768) void
q4_qsa_attn_prefill_h256_gqa8_bf16kv_bq32(sattn::Params args, sattn::UnionKeys qa) {
  prefill_body<GatherPrefillBq32>(args, qa);
}

extern "C" __global__ __launch_bounds__(128) void
q4_qsa_attn_decode_h256_gqa8_bf16kv_nw4(sattn::Params args, int splits, sattn::UnionKeys qa) {
  decode_body<GatherDecodeNw4>(args, splits, nullptr, nullptr, qa, nullptr);
}

extern "C" __global__ __launch_bounds__(32) void
q4_qsa_attn_decode_h256_gqa8_bf16kv_nw1(sattn::Params args, int splits, sattn::UnionKeys qa) {
  decode_body<GatherDecodeNw1>(args, splits, nullptr, nullptr, qa, nullptr);
}
