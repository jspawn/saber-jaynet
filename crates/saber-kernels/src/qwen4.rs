//! Qwen4-35B-A3B (`qwen4_moe`) kernel constants and launch-geometry helpers.

pub const HIDDEN: u32 = 2048;
pub const HC_COUNT: u32 = 4;
pub const HC_WIDTH: u32 = HIDDEN * HC_COUNT; // 8192
pub const HC_LOWRANK: u32 = 256;
pub const HC_PSTR: u32 = 272; // 17 tiles x 16
pub const HC_DOWN_THREADS: u32 = 192; // 6 waves
pub const HC_UP_THREADS: u32 = 128; // 4 waves
pub const HC_UP_BLOCKS_X: u32 = HIDDEN / 64; // 32

pub const QSA_ATTN_PREFILL: &str = "q4_qsa_attn_prefill_h256_gqa8_bf16kv";
pub const QSA_ATTN_PREFILL_BQ32: &str = "q4_qsa_attn_prefill_h256_gqa8_bf16kv_bq32";
pub const QSA_ATTN_DECODE_NW4: &str = "q4_qsa_attn_decode_h256_gqa8_bf16kv_nw4";
pub const QSA_ATTN_DECODE_NW1: &str = "q4_qsa_attn_decode_h256_gqa8_bf16kv_nw1";
pub const PLE_GATE_X: &str = "q4_ple_gate_x";
pub const PLE_GATE_COMBINE: &str = "q4_ple_gate_combine";
pub const PLE_CONV: &str = "q4_ple_conv";
pub const HC_COMBINE: &str = "q4_hc_combine";
pub const HC_STREAM_MEAN: &str = "q4_hc_stream_mean";
pub const GDN_NORM_QUANT_SIG: &str = "q4_gdn_norm_quant_sig_t256";
pub const GDN_NORM_QUANT_SIG_HADI8: &str = "q4_gdn_norm_quant_sig_hadi8_t256";

/// Valid split-K slices per stream for `q4_hc_down_*` (`2048 / sps` must be a multiple of 64).
#[must_use]
pub fn hc_down_sps(m: u32) -> u32 {
    match m {
        1..=16 => 8,
        17..=64 => 4,
        _ => 2,
    }
}

/// Row blocking factor `mf` (1 = 16 rows/block, 2 = 32 rows/block) for `q4_hc_{down,up}_*`.
#[must_use]
pub fn hc_mf(m: u32) -> u32 {
    if m <= 16 {
        1
    } else {
        2
    }
}

#[must_use]
pub fn hc_down_grid(m: u32, sps: u32, mf: u32) -> [u32; 3] {
    [HC_COUNT * sps, m.div_ceil(16 * mf), 1]
}

#[must_use]
pub fn hc_up_grid(m: u32, mf: u32) -> [u32; 3] {
    [HC_UP_BLOCKS_X, m.div_ceil(16 * mf), 1]
}

#[must_use]
pub fn ple_conv_grid(m: u32) -> [u32; 3] {
    [m, 4, 1]
}
