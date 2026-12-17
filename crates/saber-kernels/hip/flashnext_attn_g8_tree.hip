// QW4-W4: Qwen4-35B-A3B tree-verify decode attention at GQA 8 (ancestor-mask, up to 10 or 16 rows).
// Instantiates `sattn_decode.h` (`MaskBy::Ancestor`, `RowSrc::Uniform`, `Tail::Partial`) for
// online INT8 KV (`i8kv`), FP8 KV (`fp8kv`), and BF16 KV (`bf16kv`) at NW=5 (10 rows x GQA 8 = 80)
// and NW=8 (16 rows x GQA 8 = 128). Built with -ffp-contract=off (`flashnext_attn` prefix).
#define SATTN_OPT_QV_LDS 1
#include "sattn_decode.h"

namespace qw4_tree_attn {
namespace {
using namespace sattn;
template <int NW, bool KV8, bool I8>
using TreeDecode = DecodeSpec<8, NW, KV8, KeyMap::Pages, RowSrc::Uniform, MaskBy::Ancestor, Tail::Partial, I8>;
template <int NW, bool KV8, bool I8>
using TreeQsaDecode = DecodeSpec<8, NW, KV8, KeyMap::List, RowSrc::Uniform, MaskBy::Bits, Tail::Partial, I8>;
}  // namespace

extern "C" __global__ void __launch_bounds__(256)
qw4_attn_decode_anc16_h256_gqa8_i8kv_nw8(sattn::Params args, int splits, const int* cu_q, const uint16_t* anc) {
  decode_body<TreeDecode<8, true, true>>(args, splits, cu_q, anc, UnionKeys{}, nullptr);
}

extern "C" __global__ void __launch_bounds__(160)
qw4_attn_decode_anc10_h256_gqa8_i8kv_nw5(sattn::Params args, int splits, const int* cu_q, const uint16_t* anc) {
  decode_body<TreeDecode<5, true, true>>(args, splits, cu_q, anc, UnionKeys{}, nullptr);
}

extern "C" __global__ void __launch_bounds__(256)
qw4_attn_decode_anc16_h256_gqa8_fp8kv_nw8(sattn::Params args, int splits, const int* cu_q, const uint16_t* anc) {
  decode_body<TreeDecode<8, true, false>>(args, splits, cu_q, anc, UnionKeys{}, nullptr);
}

extern "C" __global__ void __launch_bounds__(160)
qw4_attn_decode_anc10_h256_gqa8_fp8kv_nw5(sattn::Params args, int splits, const int* cu_q, const uint16_t* anc) {
  decode_body<TreeDecode<5, true, false>>(args, splits, cu_q, anc, UnionKeys{}, nullptr);
}

extern "C" __global__ void __launch_bounds__(256)
qw4_attn_decode_anc16_h256_gqa8_bf16kv_nw8(sattn::Params args, int splits, const int* cu_q, const uint16_t* anc) {
  decode_body<TreeDecode<8, false, false>>(args, splits, cu_q, anc, UnionKeys{}, nullptr);
}

extern "C" __global__ void __launch_bounds__(160)
qw4_attn_decode_anc10_h256_gqa8_bf16kv_nw5(sattn::Params args, int splits, const int* cu_q, const uint16_t* anc) {
  decode_body<TreeDecode<5, false, false>>(args, splits, cu_q, anc, UnionKeys{}, nullptr);
}

// QW4-W9 (Sparse-QSA tree verify): KeyMap::List + MaskBy::Bits at NW=5 (W<=10) and NW=8 (W<=16).
extern "C" __global__ void __launch_bounds__(160)
qw4_qsa_attn_decode_h256_gqa8_i8kv_nw5(sattn::Params args, int splits, sattn::UnionKeys qa) {
  decode_body<TreeQsaDecode<5, true, true>>(args, splits, nullptr, nullptr, qa, nullptr);
}

extern "C" __global__ void __launch_bounds__(256)
qw4_qsa_attn_decode_h256_gqa8_i8kv_nw8(sattn::Params args, int splits, sattn::UnionKeys qa) {
  decode_body<TreeQsaDecode<8, true, true>>(args, splits, nullptr, nullptr, qa, nullptr);
}

extern "C" __global__ void __launch_bounds__(160)
qw4_qsa_attn_decode_h256_gqa8_fp8kv_nw5(sattn::Params args, int splits, sattn::UnionKeys qa) {
  decode_body<TreeQsaDecode<5, true, false>>(args, splits, nullptr, nullptr, qa, nullptr);
}

extern "C" __global__ void __launch_bounds__(256)
qw4_qsa_attn_decode_h256_gqa8_fp8kv_nw8(sattn::Params args, int splits, sattn::UnionKeys qa) {
  decode_body<TreeQsaDecode<8, true, false>>(args, splits, nullptr, nullptr, qa, nullptr);
}

extern "C" __global__ void __launch_bounds__(160)
qw4_qsa_attn_decode_h256_gqa8_bf16kv_nw5(sattn::Params args, int splits, sattn::UnionKeys qa) {
  decode_body<TreeQsaDecode<5, false, false>>(args, splits, nullptr, nullptr, qa, nullptr);
}

extern "C" __global__ void __launch_bounds__(256)
qw4_qsa_attn_decode_h256_gqa8_bf16kv_nw8(sattn::Params args, int splits, sattn::UnionKeys qa) {
  decode_body<TreeQsaDecode<8, false, false>>(args, splits, nullptr, nullptr, qa, nullptr);
}
}  // namespace qw4_tree_attn
