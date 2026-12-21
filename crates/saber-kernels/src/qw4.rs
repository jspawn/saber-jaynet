//! QW4-WP2a: the Qwen4-35B-A3B kernel twins -- the symbols a `qwen4_moe` boot launches where the
//! Flash-Next parent is shape-specialised, and what the host must do differently to launch them.
//!
//! The naming law is QW4-WP1's (`saber_model::qwen4_exp::QwGeom::resolve_symbol`): a twin keeps its
//! Flash-Next parent's name with every shape token re-spelled at the geometry (`gqa12` -> `gqa8`),
//! so `resolve_symbol(parent, has)` finds it once the twin's object is in the prebuilt set. A twin
//! whose parent carries NO shape token cannot be found by re-spelling (the re-spelled name IS the
//! parent): those are listed in [`EXTRAS`] with the host condition that selects them, and the
//! engine must route them explicitly, never through `resolve_symbol`.
//!
//! | object | generator | what |
//! |---|---|---|
//! | `flashnext_attn_g8` | `tools/gen_qw4_attn.py` | every `gqa12` symbol of `flashnext_attn`, `flashnext_attn_kv8`, `flashnext_qsa_attn`, `flashnext_qsa_attn_kv8`, `flashnext_qsa124` at GQA 8 (the shared `sattn_*` templates; nothing else changes) |
//! | `flashnext_qsa_g8` | `tools/gen_qw4_qsa.py` | `fn_qsa_union_r64`: FN19's union at a 64-row CTA (u64 row masks, 64-row kbits) |
//! | `moe_route_q4` | `tools/gen_qw4_moe.py` | QW4-WP2a2: `moe_route.hip` at 256 experts / top-8 (lane = 8 experts; FN111's `MF_EPT` ceil) |
//! | `moe_route163_q4` | `tools/gen_qw4_moe.py` | QW4-WP2a2: `moe_route163.hip` at 256 experts / top-8 |
//! | `moe_macfn7_q4` | `tools/gen_qw4_moe.py` | QW4-WP2a2: MACFN7's fused back half at H 2048 / IH 256 / top-8 |
//! | `flashnext_glue_h2048` | `tools/gen_qw4_glue.py` | QW4-WP2a3: FN6's PLE gate / conv / fp8 rows and MTP norms / add at H 2048 ([`GLUE_TWINS`]) |
//! | `flashnext_draft_h2048` | `tools/gen_qw4_glue.py` | QW4-WP2a3: FN22 / FN33 / FN86d's draft chain, LR-N's couple, FN119's ahead / ahead3 embedding rows at H 2048 ([`GLUE_TWINS`]) |
//! | `flashnext_dstep_w8` | `tools/gen_qw4_dstep.py` | QW4-WP2d: FN119's sampler + walk (`fn119_draw_walk`, `fn119a_walk`) at verify widths up to 8 ([`walk_symbol`]) |
//! | `flashnext_t8far_h2048` | `tools/gen_qw4_t8far.py` | QW4-WP2d: FN164's mixer-out push GEMV at H 2048 ([`t8far_symbol`]) |
//!
//! Host laws at GQA 8 (`docs/QWEN4-35B.md` §8.wp2a):
//! - a prefill / QSA gather prefill workgroup holds [`prefill_cta_rows`] = 384 / GQA = 48 query
//!   rows (grid x = ceil(q_len / 48));
//! - the QSA prefill's union CTA = the attention's CTA (48 rows): the kbits plane has
//!   [`kbits_rows`] = 64 rows a block (`kstride * 8` bytes a CTA), `who` / `kmask` are u64 --
//!   [`union_symbol`] names `fn_qsa_union_r64`; a decode CTA (one sequence's <= 8 verify rows) keeps
//!   the parent's 32-row plane and `fn_qsa_union` / FN128's union;
//! - a decode / verify workgroup of NW waves holds 16 NW / GQA queries: q_len <= 2 NW, so the
//!   verify width runs to 8 at NW 4 ([`max_verify_rows`]).

/// A Qwen4 twin of a shape-specialised Flash-Next symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Twin {
    /// The twin's code object (`prebuilt/gfx1201/<plugin>.hsaco`).
    pub plugin: &'static str,
    /// The Flash-Next parent's code object.
    pub parent_plugin: &'static str,
    /// The Flash-Next parent symbol.
    pub parent: &'static str,
    /// The twin symbol (the parent re-spelled at Qwen4's geometry).
    pub twin: &'static str,
}

const fn t(parent_plugin: &'static str, parent: &'static str, twin: &'static str) -> Twin {
    Twin {
        plugin: "flashnext_attn_g8",
        parent_plugin,
        parent,
        twin,
    }
}

/// Every re-spelled twin (found by `QwGeom::resolve_symbol`).
pub const TWINS: &[Twin] = &[
    t(
        "flashnext_attn",
        "fn_attn_prefill_h256_gqa12_bf16kv",
        "fn_attn_prefill_h256_gqa8_bf16kv",
    ),
    t(
        "flashnext_attn",
        "fn_attn_decode_h256_gqa12_bf16kv_nw1",
        "fn_attn_decode_h256_gqa8_bf16kv_nw1",
    ),
    t(
        "flashnext_attn",
        "fn_attn_decode_h256_gqa12_bf16kv_nw2",
        "fn_attn_decode_h256_gqa8_bf16kv_nw2",
    ),
    t(
        "flashnext_attn",
        "fn_attn_decode_h256_gqa12_bf16kv_nw3",
        "fn_attn_decode_h256_gqa8_bf16kv_nw3",
    ),
    t(
        "flashnext_attn",
        "fn_attn_decode_h256_gqa12_bf16kv_nw4",
        "fn_attn_decode_h256_gqa8_bf16kv_nw4",
    ),
    t(
        "flashnext_attn",
        "fn_attn_declc_h256_gqa12_bf16kv_nw1",
        "fn_attn_declc_h256_gqa8_bf16kv_nw1",
    ),
    t(
        "flashnext_attn",
        "fn_attn_declc_h256_gqa12_bf16kv_nw1_drop1",
        "fn_attn_declc_h256_gqa8_bf16kv_nw1_drop1",
    ),
    t(
        "flashnext_attn",
        "fn_attn_declc_h256_gqa12_bf16kv_nw2",
        "fn_attn_declc_h256_gqa8_bf16kv_nw2",
    ),
    t(
        "flashnext_attn",
        "fn_attn_declc_h256_gqa12_bf16kv_nw2_drop1",
        "fn_attn_declc_h256_gqa8_bf16kv_nw2_drop1",
    ),
    t(
        "flashnext_attn",
        "fn_attn_declc_h256_gqa12_bf16kv_nw3",
        "fn_attn_declc_h256_gqa8_bf16kv_nw3",
    ),
    t(
        "flashnext_attn",
        "fn_attn_declc_h256_gqa12_bf16kv_nw3_drop1",
        "fn_attn_declc_h256_gqa8_bf16kv_nw3_drop1",
    ),
    t(
        "flashnext_attn",
        "fn_attn_declc_h256_gqa12_bf16kv_nw4",
        "fn_attn_declc_h256_gqa8_bf16kv_nw4",
    ),
    t(
        "flashnext_attn",
        "fn_attn_declc_h256_gqa12_bf16kv_nw4_drop1",
        "fn_attn_declc_h256_gqa8_bf16kv_nw4_drop1",
    ),
    t(
        "flashnext_attn_kv8",
        "fn_attn_prefill_h256_gqa12_fp8kv",
        "fn_attn_prefill_h256_gqa8_fp8kv",
    ),
    t(
        "flashnext_attn_kv8",
        "fn_attn_decode_h256_gqa12_fp8kv_nw1",
        "fn_attn_decode_h256_gqa8_fp8kv_nw1",
    ),
    t(
        "flashnext_attn_kv8",
        "fn_attn_decode_h256_gqa12_fp8kv_nw2",
        "fn_attn_decode_h256_gqa8_fp8kv_nw2",
    ),
    t(
        "flashnext_attn_kv8",
        "fn_attn_decode_h256_gqa12_fp8kv_nw3",
        "fn_attn_decode_h256_gqa8_fp8kv_nw3",
    ),
    t(
        "flashnext_attn_kv8",
        "fn_attn_decode_h256_gqa12_fp8kv_nw4",
        "fn_attn_decode_h256_gqa8_fp8kv_nw4",
    ),
    t(
        "flashnext_qsa_attn",
        "fn_qsa_attn_prefill_h256_gqa12_bf16kv",
        "fn_qsa_attn_prefill_h256_gqa8_bf16kv",
    ),
    t(
        "flashnext_qsa_attn",
        "fn_qsa_attn_decode_h256_gqa12_bf16kv_nw4",
        "fn_qsa_attn_decode_h256_gqa8_bf16kv_nw4",
    ),
    t(
        "flashnext_qsa_attn_kv8",
        "fn_qsa_attn_prefill_h256_gqa12_fp8kv",
        "fn_qsa_attn_prefill_h256_gqa8_fp8kv",
    ),
    t(
        "flashnext_qsa_attn_kv8",
        "fn_qsa_attn_decode_h256_gqa12_fp8kv_nw4",
        "fn_qsa_attn_decode_h256_gqa8_fp8kv_nw4",
    ),
    t(
        "flashnext_qsa124",
        "fn124_qsa_attn_prefill_h256_gqa12_fp8kv_skip",
        "fn124_qsa_attn_prefill_h256_gqa8_fp8kv_skip",
    ),
    t(
        "flashnext_qsa124",
        "fn124_qsa_attn_prefill_h256_gqa12_fp8kv_skipctl",
        "fn124_qsa_attn_prefill_h256_gqa8_fp8kv_skipctl",
    ),
];

/// A twin the re-spelling cannot find (its parent carries no shape token): the host selects it
/// by [`Extra::when`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extra {
    pub plugin: &'static str,
    pub parent_plugin: &'static str,
    pub parent: &'static str,
    pub symbol: &'static str,
    /// The host condition that selects it over the parent.
    pub when: &'static str,
}

/// The explicitly routed twins.
pub const EXTRAS: &[Extra] = &[
    Extra {
        plugin: "flashnext_qsa_g8",
        parent_plugin: "flashnext_qsa",
        parent: "fn_qsa_union",
        symbol: "fn_qsa_union_r64",
        when: "a QSA union over CTAs of more than 32 rows (the GQA-8 prefill CTA of 48)",
    },
    // ---- QW4-WP2a3: the H-2048 glue / draft twins (tokenless parents; routed by `glue_symbol`)
    g("flashnext_glue", "fn_ple_gate_x", "fn_ple_gate_x_h2048"),
    g(
        "flashnext_glue",
        "fn_ple_gate_combine",
        "fn_ple_gate_combine_h2048",
    ),
    g("flashnext_glue", "fn_ple_conv", "fn_ple_conv_h2048"),
    g("flashnext_glue", "fn_ple_rows_fp8", "fn_ple_rows_fp8_h2048"),
    g("flashnext_glue", "fn_mtp_norms", "fn_mtp_norms_h2048"),
    g("flashnext_glue", "fn_mtp_add", "fn_mtp_add_h2048"),
    d("flashnext_draft", "fn_draft_pack", "fn_draft_pack_h2048"),
    d(
        "flashnext_draft",
        "fn_draft_select",
        "fn_draft_select_h2048",
    ),
    d(
        "flashnext_draft",
        "fn_draft_x_gather",
        "fn_draft_x_gather_h2048",
    ),
    d(
        "flashnext_draft",
        "fn_draft_head_int2_quant",
        "fn_draft_head_int2_quant_h2048",
    ),
    d(
        "flashnext_draft",
        "fn_draft_wgather",
        "fn_draft_wgather_h2048",
    ),
    d(
        "flashnext_draft",
        "fn86_draft_xg_sum_q8",
        "fn86_draft_xg_sum_q8_h2048",
    ),
    d(
        "flashnext_draft",
        "fn86_draft_xg_sum_q8_rc",
        "fn86_draft_xg_sum_q8_rc_h2048",
    ),
    d(
        "flashnext_draft",
        "fn86_draft_argmax_cand_pack",
        "fn86_draft_argmax_cand_pack_h2048",
    ),
    d(
        "flashnext_draft",
        "fn86_draft_argmax_cand_pack_rc",
        "fn86_draft_argmax_cand_pack_rc_h2048",
    ),
    d("flashnext_couple", "fn_couple_acp", "fn_couple_acp_h2048"),
    d(
        "flashnext_couple",
        "fn_couple_select",
        "fn_couple_select_h2048",
    ),
    d("flashnext_ahead", "fn119a_emb", "fn119a_emb_h2048"),
    d("flashnext_ahead3", "fn119d_vemb", "fn119d_vemb_h2048"),
    // ---- end QW4-WP2a3
    // ---- QW4-WP2d: FN119's walk at WMAX 8 (`walk_symbol`) + FN164's push GEMV at H 2048 (`t8far_symbol`)
    w8("flashnext_dstep", "fn119_draw_walk", "fn119_draw_walk_w8"),
    w8("flashnext_dstep", "fn119_expf_probe", "fn119_expf_probe_w8"),
    w8("flashnext_ahead", "fn119a_walk", "fn119a_walk_w8"),
    far("fn164_delay", "fn164_delay_h2048"),
    far(
        "fn164_far_fn111_t8_a8w8_n64_ldc",
        "fn164_far_fn111_t8_a8w8_n64_ldc_h2048",
    ),
    far(
        "fn164_far_fn111_t8_a8w8_n64_ldc_ctl",
        "fn164_far_fn111_t8_a8w8_n64_ldc_ctl_h2048",
    ),
    far(
        "fn164_far_fn111_t8_a8w8_n64_ldc_chk",
        "fn164_far_fn111_t8_a8w8_n64_ldc_chk_h2048",
    ),
    far(
        "fn164_far_fn141_t8_a8w8_n64_pf4_ldc",
        "fn164_far_fn141_t8_a8w8_n64_pf4_ldc_h2048",
    ),
    far(
        "fn164_far_fn141_t8_a8w8_n64_pf4_ldc_ctl",
        "fn164_far_fn141_t8_a8w8_n64_pf4_ldc_ctl_h2048",
    ),
    far(
        "fn164_far_fn141_t8_a8w8_n64_pf4_ldc_chk",
        "fn164_far_fn141_t8_a8w8_n64_pf4_ldc_chk_h2048",
    ),
    far(
        "fn164_far_fn_t8p_a8w8_d2w4_ldc",
        "fn164_far_fn_t8p_a8w8_d2w4_ldc_h2048",
    ),
    far(
        "fn164_far_fn_t8p_a8w8_d2w4_ldc_ctl",
        "fn164_far_fn_t8p_a8w8_d2w4_ldc_ctl_h2048",
    ),
    far(
        "fn164_far_fn_t8p_a8w8_d2w4_ldc_chk",
        "fn164_far_fn_t8p_a8w8_d2w4_ldc_chk_h2048",
    ),
    far(
        "fn164_far_fn_t8p_a8w8_d4w4_ldc",
        "fn164_far_fn_t8p_a8w8_d4w4_ldc_h2048",
    ),
    far(
        "fn164_far_fn_t8p_a8w8_d4w4_ldc_ctl",
        "fn164_far_fn_t8p_a8w8_d4w4_ldc_ctl_h2048",
    ),
    far(
        "fn164_far_fn_t8p_a8w8_d4w4_ldc_chk",
        "fn164_far_fn_t8p_a8w8_d4w4_ldc_chk_h2048",
    ),
    // ---- end QW4-WP2d
];

/// The objects this module names.
pub const OBJECTS: &[&str] = &[
    "flashnext_attn_g8",
    "flashnext_qsa_g8",
    // ---- QW4-WP2a3
    "flashnext_glue_h2048",
    "flashnext_draft_h2048",
    // ---- end QW4-WP2a3
    // ---- QW4-WP2d
    "flashnext_dstep_w8",
    "flashnext_t8far_h2048",
    // ---- end QW4-WP2d
];

// ------------------------------------------------------------------------- QW4-WP2a3 (glue / draft)
//
// The Flash-Next glue / PLE / MTP / draft / couple / ahead kernels whose code carries the hidden
// size (`FG_H`, `FN22_H`, `FN33_K`, `FNC_H`, `FN119A_H`, `FN119D_H` and the PLE grouped norm's
// literals) have twins at H 2048 named `<parent>_h2048` (tools/gen_qw4_glue.py; docs/QWEN4-35B.md
// §8.wp2a3). Their parents carry no shape token, so `QwGeom::resolve_symbol` cannot find them: a
// qwen4_moe executor routes every launch of a listed parent through [`glue_symbol`]. Every OTHER
// kernel of those five objects is H-free (instruction-identical when re-spelled at 2048, the
// generator's `--check --isa`) and stays the parent's. Host laws at H 2048: `fn_ple_conv`'s grid y
// = W / 2048 = 4 (Flash-Next 5); the int2 head has 16 groups a row, 4 a quarter ([`int2_groups`]);
// the drafter payload row is 2 H + 16 = 4,112 bf16.

const fn g(parent_plugin: &'static str, parent: &'static str, symbol: &'static str) -> Extra {
    Extra {
        plugin: "flashnext_glue_h2048",
        parent_plugin,
        parent,
        symbol,
        when: "hidden 2048 (qwen4_moe): every launch of the parent",
    }
}

const fn d(parent_plugin: &'static str, parent: &'static str, symbol: &'static str) -> Extra {
    Extra {
        plugin: "flashnext_draft_h2048",
        parent_plugin,
        parent,
        symbol,
        when: "hidden 2048 (qwen4_moe): every launch of the parent",
    }
}

/// The QW4-WP2a3 twins (the H-2048 entries of [`EXTRAS`]).
pub fn glue_twins() -> impl Iterator<Item = &'static Extra> {
    EXTRAS
        .iter()
        .filter(|e| e.plugin == "flashnext_glue_h2048" || e.plugin == "flashnext_draft_h2048")
}

/// The Flash-Next parent of an H-2048 glue / draft twin symbol.
#[must_use]
pub fn glue_twin_parent(symbol: &str) -> Option<&'static str> {
    glue_twins().find(|e| e.symbol == symbol).map(|e| e.parent)
}

/// The symbol to launch for the glue / draft parent `parent` at `hidden`: a listed (H-carrying)
/// parent's twin at 2048 and itself at 2560; an unlisted parent is H-free and launches itself;
/// `None` = a listed parent at a hidden with no body (refuse by name, never the parent).
#[must_use]
pub fn glue_symbol(parent: &str, hidden: u32) -> Option<&str> {
    match glue_twins().find(|e| e.parent == parent) {
        None => Some(parent),
        Some(t) if hidden == 2048 => Some(t.symbol),
        Some(t) if hidden == 2560 => Some(t.parent),
        Some(_) => None,
    }
}

/// The FN33 int2 head's (groups a row, groups a quarter) at `hidden` (128-element groups).
#[must_use]
pub const fn int2_groups(hidden: u32) -> (u32, u32) {
    (hidden / 128, hidden / 512)
}

// ------------------------------------------------------------------------- end QW4-WP2a3

// ------------------------------------------------------------------------- QW4-WP2d
//
// (1) The slab4 MTP experts (`--fn-mtp-experts slab4`, the served default) at Qwen4's shapes need NO
// twin: the trunk's seven-launch W4A8 train (`moe_grouped_w4a8_*` decode / `_p*` / `_n64_*` / FN20's
// `pf_tm*`, `moe_silu_mul_quant_t256`) takes N / K as kernargs and pins no hidden size (only FN26's
// fused back halves do, which the slab4 MTP block never launches): gate_up N 1,024 K 2,048, down N
// 2,048 K 512 run the SHIPPED symbols ([`MTP_SLAB4_SHAPE_FREE`]), byte-gated against a host twin on
// the pack v1's records (`tools/capture/qw4wp2d/mtp_oracle.py`). The route / combine are WP2a2's
// top-8 twins (`moe_combine_bf16` -> `moe_combine_bf16_topk8`). FN6's `flashnext_moe` bodies (the
// bf16 / fp8 MTP experts) take N / K too and are gated at the same shapes. Host law for WP1 / WP6:
// the slab's EP split is 128 routed experts a rank + the shared expert at entry 128
// (`mtpx4::ELOC` is Flash-Next's 256).
// (2) FN119's walk at verify widths 6..8 (GQA 8's `64 / gqa`): `flashnext_dstep_w8`
// ([`walk_symbol`]); the sequence block is [`W8_SQ_WORDS`] words, the result block keeps its 16 words
// and every consumer word ([1] acc, [2] tokens, [3 + t] token t) -- only the per-row flags move
// ([`w8_row_flags`]). The shipped WMAX-5 symbols keep their bytes and serve widths <= 5.
// (3) FN164's push GEMV at H 2048 (`W16 = 2048 / 8`, 32 workgroups): `flashnext_t8far_h2048`
// ([`t8far_symbol`]); the window slot, flags and counters are FN164's (40 a rank, 32 used).

/// The shipped MoE symbols a Qwen4 slab4 MTP block launches as THEMSELVES (N / K kernargs; prefixes).
pub const MTP_SLAB4_SHAPE_FREE: &[&str] = &["moe_grouped_w4a8_", "moe_silu_mul_quant_t256"];

const fn w8(parent_plugin: &'static str, parent: &'static str, symbol: &'static str) -> Extra {
    Extra {
        plugin: "flashnext_dstep_w8",
        parent_plugin,
        parent,
        symbol,
        when: "a verify width past 5 (GQA 8: up to 8 rows a sequence)",
    }
}

const fn far(parent: &'static str, symbol: &'static str) -> Extra {
    Extra {
        plugin: "flashnext_t8far_h2048",
        parent_plugin: "flashnext_t8far",
        parent,
        symbol,
        when: "hidden 2048 (qwen4_moe): every launch of the parent",
    }
}

/// The QW4-WP2d twins.
pub fn wp2d_twins() -> impl Iterator<Item = &'static Extra> {
    EXTRAS
        .iter()
        .filter(|e| e.plugin == "flashnext_dstep_w8" || e.plugin == "flashnext_t8far_h2048")
}

/// The parent of a QW4-WP2d twin symbol (its kernarg signature).
#[must_use]
pub fn wp2d_twin_parent(symbol: &str) -> Option<&'static str> {
    wp2d_twins().find(|e| e.symbol == symbol).map(|e| e.parent)
}

/// Words of `fn119_draw_walk_w8` / `fn119a_walk_w8`'s sequence block ([0] first row, [1] w, [2]
/// ndraft, [3..10] drafts); the parents' block is 8 words.
pub const W8_SQ_WORDS: usize = 16;

/// FN119's walk for a step whose widest verify is `wmax` rows: the shipped parent up to 5, the
/// `_w8` twin up to 8, `None` past 8 (refuse by name).
#[must_use]
pub fn walk_symbol(parent: &str, wmax: u32) -> Option<&str> {
    let t = wp2d_twins().find(|e| e.parent == parent && e.plugin == "flashnext_dstep_w8")?;
    match wmax {
        1..=5 => Some(t.parent),
        6..=8 => Some(t.symbol),
        _ => None,
    }
}

/// Row `r`'s flags in a `_w8` walk's 16-word result block (byte `r & 3` of word `11 + r / 4`; the
/// parents keep them at word `8 + r`).
#[must_use]
pub fn w8_row_flags(out: &[u32; 16], r: usize) -> u32 {
    (out[11 + (r >> 2)] >> (8 * (r & 3))) & 0xFF
}

/// FN164's push GEMV (or its delay kernel) at `hidden`: itself at 2560, the `_h2048` twin at 2048,
/// `None` elsewhere.
#[must_use]
pub fn t8far_symbol(parent: &str, hidden: u32) -> Option<&str> {
    let t = wp2d_twins().find(|e| e.parent == parent && e.plugin == "flashnext_t8far_h2048")?;
    match hidden {
        2560 => Some(t.parent),
        2048 => Some(t.symbol),
        _ => None,
    }
}

// ------------------------------------------------------------------------- end QW4-WP2d

// ---- QW4-WP2a2 (MoE): the route / front / combine / MACaQ back-half twins (tools/gen_qw4_moe.py) ----
const fn tm(
    plugin: &'static str,
    parent_plugin: &'static str,
    parent: &'static str,
    twin: &'static str,
) -> Twin {
    Twin {
        plugin,
        parent_plugin,
        parent,
        twin,
    }
}
/// QW4-WP2a2: every re-spelled MoE twin (`e512` -> `e256`, `topk10` -> `topk8`; found by `QwGeom::resolve_symbol`).
pub const MOE_TWINS: &[Twin] = &[
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_front_e512_nw4_s1",
        "moe_front_e256_nw4_s1",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_front_e512_nw4_s2",
        "moe_front_e256_nw4_s2",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_front_e512_nw4_s4",
        "moe_front_e256_nw4_s4",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_front_e512_nw4_u20",
        "moe_front_e256_nw4_u20",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_front_e512_nw4_u8",
        "moe_front_e256_nw4_u8",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_front_e512_nw8_s1",
        "moe_front_e256_nw8_s1",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_front_e512_nw8_s1_dpp",
        "moe_front_e256_nw8_s1_dpp",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_front_e512_nw8_s2",
        "moe_front_e256_nw8_s2",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_front_e512_nw8_s2_dpp",
        "moe_front_e256_nw8_s2_dpp",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_front_e512_nw8_s4",
        "moe_front_e256_nw8_s4",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_front_e512_nw8_s4_dpp",
        "moe_front_e256_nw8_s4_dpp",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_route_topk10_sort_e512",
        "moe_route_topk8_sort_e256",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_route_topk10_sort_e512_lds",
        "moe_route_topk8_sort_e256_lds",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_route_topk10_sort_e512_lds_dpp",
        "moe_route_topk8_sort_e256_lds_dpp",
    ),
    tm(
        "moe_route_q4",
        "moe_route",
        "moe_route_topk10_sort_e512_v2",
        "moe_route_topk8_sort_e256_v2",
    ),
    tm(
        "moe_route163_q4",
        "moe_route163",
        "fn163_front_e512_nw8_s2",
        "fn163_front_e256_nw8_s2",
    ),
    tm(
        "moe_route163_q4",
        "moe_route163",
        "fn163_front_e512_nw8_s4",
        "fn163_front_e256_nw8_s4",
    ),
];
const fn xm(
    plugin: &'static str,
    parent_plugin: &'static str,
    parent: &'static str,
    symbol: &'static str,
    when: &'static str,
) -> Extra {
    Extra {
        plugin,
        parent_plugin,
        parent,
        symbol,
        when,
    }
}
/// QW4-WP2a2: the MoE twins whose parent carries no shape token (re-spelling returns the PARENT, which a Qwen4
/// boot must never launch): the geometry suffix names them; the engine routes them explicitly.
pub const MOE_EXTRAS: &[Extra] = &[
    xm(
        "moe_route_q4",
        "moe_route",
        "fn111_moe_route_lds_dpp_nt512",
        "fn111_moe_route_lds_dpp_nt512_e256_topk8",
        "a Qwen4 (256 experts / top-8) route at the parent's band",
    ),
    xm(
        "moe_route_q4",
        "moe_route",
        "moe_combine_bf16",
        "moe_combine_bf16_topk8",
        "a Qwen4 (top-8) combine",
    ),
    xm(
        "moe_route163_q4",
        "moe_route163",
        "fn163_attr_route_nt1024_fast",
        "fn163_attr_route_nt1024_fast_e256_topk8",
        "a Qwen4 (256 experts / top-8) route at the parent's band",
    ),
    xm(
        "moe_route163_q4",
        "moe_route163",
        "fn163_attr_route_nt512_fast",
        "fn163_attr_route_nt512_fast_e256_topk8",
        "a Qwen4 (256 experts / top-8) route at the parent's band",
    ),
    xm(
        "moe_route163_q4",
        "moe_route163",
        "fn163_route_nt1024",
        "fn163_route_nt1024_e256_topk8",
        "a Qwen4 (256 experts / top-8) route at the parent's band",
    ),
    xm(
        "moe_macfn7_q4",
        "moe_macfn7",
        "macfn7_back_h2_far_gu1_dn1",
        "macfn7_back_h2_far_gu1_dn1_h2048_ih256_topk8",
        "a Qwen4 (H 2048 / IH 256 / top-8) MACaQ back half",
    ),
    xm(
        "moe_macfn7_q4",
        "moe_macfn7",
        "macfn7_back_h2_far_gu1_dn1_tk",
        "macfn7_back_h2_far_gu1_dn1_tk_h2048_ih256_topk8",
        "a Qwen4 (H 2048 / IH 256 / top-8) MACaQ back half",
    ),
    xm(
        "moe_macfn7_q4",
        "moe_macfn7",
        "macfn7_back_h2_far_gu2_dn1",
        "macfn7_back_h2_far_gu2_dn1_h2048_ih256_topk8",
        "a Qwen4 (H 2048 / IH 256 / top-8) MACaQ back half",
    ),
    xm(
        "moe_macfn7_q4",
        "moe_macfn7",
        "macfn7_back_h2_far_gu2_dn1_tk",
        "macfn7_back_h2_far_gu2_dn1_tk_h2048_ih256_topk8",
        "a Qwen4 (H 2048 / IH 256 / top-8) MACaQ back half",
    ),
    xm(
        "moe_macfn7_q4",
        "moe_macfn7",
        "macfn7_back_h2_far_gu4_dn2",
        "macfn7_back_h2_far_gu4_dn2_h2048_ih256_topk8",
        "a Qwen4 (H 2048 / IH 256 / top-8) MACaQ back half",
    ),
    xm(
        "moe_macfn7_q4",
        "moe_macfn7",
        "macfn7_back_h2_far_gu4_dn2_tk",
        "macfn7_back_h2_far_gu4_dn2_tk_h2048_ih256_topk8",
        "a Qwen4 (H 2048 / IH 256 / top-8) MACaQ back half",
    ),
    xm(
        "moe_macfn7_q4",
        "moe_macfn7",
        "macfn7_back_h2_gu1_dn1",
        "macfn7_back_h2_gu1_dn1_h2048_ih256_topk8",
        "a Qwen4 (H 2048 / IH 256 / top-8) MACaQ back half",
    ),
    xm(
        "moe_macfn7_q4",
        "moe_macfn7",
        "macfn7_back_h2_gu1_dn1_tk",
        "macfn7_back_h2_gu1_dn1_tk_h2048_ih256_topk8",
        "a Qwen4 (H 2048 / IH 256 / top-8) MACaQ back half",
    ),
    xm(
        "moe_macfn7_q4",
        "moe_macfn7",
        "macfn7_back_h2_gu2_dn1",
        "macfn7_back_h2_gu2_dn1_h2048_ih256_topk8",
        "a Qwen4 (H 2048 / IH 256 / top-8) MACaQ back half",
    ),
    xm(
        "moe_macfn7_q4",
        "moe_macfn7",
        "macfn7_back_h2_gu2_dn1_tk",
        "macfn7_back_h2_gu2_dn1_tk_h2048_ih256_topk8",
        "a Qwen4 (H 2048 / IH 256 / top-8) MACaQ back half",
    ),
    xm(
        "moe_macfn7_q4",
        "moe_macfn7",
        "macfn7_back_h2_gu4_dn2",
        "macfn7_back_h2_gu4_dn2_h2048_ih256_topk8",
        "a Qwen4 (H 2048 / IH 256 / top-8) MACaQ back half",
    ),
    xm(
        "moe_macfn7_q4",
        "moe_macfn7",
        "macfn7_back_h2_gu4_dn2_tk",
        "macfn7_back_h2_gu4_dn2_tk_h2048_ih256_topk8",
        "a Qwen4 (H 2048 / IH 256 / top-8) MACaQ back half",
    ),
];
/// Width-ten Qwen4 verification router, with one wave per output tile.
pub const FRONT10: &str = "moe_front_e256_nw16_s4_dpp";

/// QW4-WP2a2: the MoE objects.
pub const MOE_OBJECTS: &[&str] = &["moe_route_q4", "moe_route163_q4", "moe_macfn7_q4"];
// ---- end QW4-WP2a2 (MoE) ----

/// Query rows a prefill / QSA gather prefill workgroup holds (sattn_prefill.h `kBQ`).
#[must_use]
pub const fn prefill_cta_rows(gqa: u32) -> u32 {
    384 / gqa
}

/// Rows a block of the QSA kbits plane (sattn_prefill.h `kBitRows`).
#[must_use]
pub const fn kbits_rows(cta_rows: u32) -> u32 {
    if cta_rows <= 32 {
        32
    } else {
        64
    }
}

/// The union symbol for CTAs of `cta_rows` rows: the parent up to 32, the 64-row twin to 64.
#[must_use]
pub fn union_symbol(cta_rows: u32) -> Option<&'static str> {
    match cta_rows {
        1..=32 => Some("fn_qsa_union"),
        33..=64 => Some("fn_qsa_union_r64"),
        _ => None,
    }
}

/// The decode verify width at NW waves: 16 NW / GQA query rows.
#[must_use]
pub const fn max_verify_rows(gqa: u32, nw: u32) -> u32 {
    16 * nw / gqa
}

/// The Qwen4 twin of a Flash-Next parent symbol, if one is listed.
#[must_use]
pub fn twin_of(parent: &str) -> Option<&'static Twin> {
    TWINS
        .iter()
        .chain(MOE_TWINS) // QW4-WP2a2
        .find(|t| t.parent == parent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::Manifest;
    use crate::prebuilt;
    use std::collections::BTreeSet;

    fn kernels(plugin: &str) -> BTreeSet<String> {
        let m = Manifest::load(prebuilt::dir().join(format!("{plugin}.manifest.toml")))
            .unwrap_or_else(|e| panic!("{plugin}: {e}"));
        m.kernel.into_iter().map(|k| k.name).collect()
    }

    /// QW4-WP1's re-spelling for the one token these twins move (`gqa12` -> `gqa8`), token by
    /// token on `_` (the `SHAPE_TOKENS` law; `h256` / `nw4` / `kv8` never move).
    fn respell_gqa8(parent: &str) -> String {
        parent
            .split('_')
            .map(|tok| if tok == "gqa12" { "gqa8" } else { tok })
            .collect::<Vec<_>>()
            .join("_")
    }

    #[test]
    fn every_twin_is_its_parent_respelled_and_both_are_shipped() {
        for t in TWINS {
            assert_eq!(t.twin, respell_gqa8(t.parent), "{t:?}");
            assert_ne!(t.twin, t.parent, "{t:?}");
            assert!(
                kernels(t.plugin).contains(t.twin),
                "{t:?}: twin not in its object"
            );
            assert!(
                kernels(t.parent_plugin).contains(t.parent),
                "{t:?}: parent not in its object"
            );
        }
        for e in EXTRAS {
            assert!(kernels(e.plugin).contains(e.symbol), "{e:?}");
            assert!(kernels(e.parent_plugin).contains(e.parent), "{e:?}");
        }
    }

    #[test]
    fn every_gqa12_symbol_has_a_twin_and_the_objects_carry_nothing_unlisted() {
        // every shape-specialised parent of the five attention objects has its twin
        for p in [
            "flashnext_attn",
            "flashnext_attn_kv8",
            "flashnext_qsa_attn",
            "flashnext_qsa_attn_kv8",
            "flashnext_qsa124",
        ] {
            for k in kernels(p) {
                if k.split('_').any(|t| t == "gqa12") {
                    assert!(twin_of(&k).is_some(), "{p}: {k} has no Qwen4 twin");
                }
            }
        }
        let listed: BTreeSet<String> = TWINS
            .iter()
            .map(|t| t.twin.to_string())
            .chain(EXTRAS.iter().map(|e| e.symbol.to_string()))
            .collect();
        let shipped: BTreeSet<String> = OBJECTS.iter().flat_map(|o| kernels(o)).collect();
        assert_eq!(listed, shipped);
    }

    // ---- QW4-WP2a2 (MoE) tests ----
    #[test]
    fn qw4wp2a2_every_moe_twin_is_shipped_and_the_objects_carry_nothing_unlisted() {
        let fnx = |p: &str| {
            p.split('_')
                .map(|t| match t {
                    "e512" => "e256",
                    "topk10" => "topk8",
                    _ => t,
                })
                .collect::<Vec<_>>()
                .join("_")
        };
        for t in MOE_TWINS {
            assert_eq!(t.twin, fnx(t.parent), "{t:?}");
            assert_ne!(t.twin, t.parent, "{t:?}");
            assert!(kernels(t.plugin).contains(t.twin), "{t:?}");
            assert!(kernels(t.parent_plugin).contains(t.parent), "{t:?}");
            assert_eq!(twin_of(t.parent), Some(t));
        }
        for e in MOE_EXTRAS {
            // a tokenless parent: re-spelling cannot move it, the suffix names the twin
            assert_eq!(fnx(e.parent), e.parent, "{e:?}");
            assert!(
                e.symbol.starts_with(e.parent) && e.symbol != e.parent,
                "{e:?}"
            );
            assert!(kernels(e.plugin).contains(e.symbol), "{e:?}");
            assert!(kernels(e.parent_plugin).contains(e.parent), "{e:?}");
        }
        let listed: BTreeSet<String> = MOE_TWINS
            .iter()
            .map(|t| t.twin.to_string())
            .chain(MOE_EXTRAS.iter().map(|e| e.symbol.to_string()))
            .chain([FRONT10.to_string()])
            .collect();
        let shipped: BTreeSet<String> = MOE_OBJECTS.iter().flat_map(|o| kernels(o)).collect();
        assert_eq!(listed, shipped);
        // every geometry-dependent parent symbol has its twin (the A16 control is geometry-free)
        for p in ["moe_route", "moe_route163", "moe_macfn7"] {
            for k in kernels(p) {
                if k.starts_with("moe_grouped_a16_ref_") {
                    continue;
                }
                assert!(
                    MOE_TWINS.iter().any(|t| t.parent == k)
                        || MOE_EXTRAS.iter().any(|e| e.parent == k),
                    "{p}: {k} has no Qwen4 twin"
                );
            }
        }
    }
    // ---- end QW4-WP2a2 (MoE) tests ----
    // ---- QW4-WP2a3
    #[test]
    fn the_h2048_glue_twins_are_their_parents_suffixed_and_routed() {
        let n = glue_twins().count();
        assert_eq!(n, 19);
        for e in glue_twins() {
            assert_eq!(e.symbol, format!("{}_h2048", e.parent), "{e:?}");
            assert_eq!(glue_symbol(e.parent, 2048), Some(e.symbol));
            assert_eq!(glue_symbol(e.parent, 2560), Some(e.parent));
            assert_eq!(glue_symbol(e.parent, 3072), None);
            assert_eq!(glue_twin_parent(e.symbol), Some(e.parent));
            assert!(
                crate::abi::signature_for(e.symbol).is_some(),
                "{e:?}: no ABI signature"
            );
            assert_eq!(
                crate::abi::signature_for(e.symbol),
                crate::abi::signature_for(e.parent)
            );
        }
        assert_eq!(
            glue_symbol("fn_kv_append_ring_h256_bf16", 2048),
            Some("fn_kv_append_ring_h256_bf16")
        );
        assert_eq!(glue_twin_parent("fn_ple_gate_x"), None);
        assert_eq!(int2_groups(2560), (20, 5));
        assert_eq!(int2_groups(2048), (16, 4));
    }
    // ---- end QW4-WP2a3
    // ---- QW4-WP2d
    #[test]
    fn qw4wp2d_twins_are_routed_shipped_and_carry_their_parents_signature() {
        assert_eq!(wp2d_twins().count(), 16);
        for e in wp2d_twins() {
            let suffix = if e.plugin == "flashnext_dstep_w8" {
                "_w8"
            } else {
                "_h2048"
            };
            assert_eq!(e.symbol, format!("{}{suffix}", e.parent), "{e:?}");
            assert_eq!(wp2d_twin_parent(e.symbol), Some(e.parent));
            assert!(crate::abi::signature_for(e.symbol).is_some(), "{e:?}");
            assert_eq!(
                crate::abi::signature_for(e.symbol),
                crate::abi::signature_for(e.parent)
            );
        }
        // each object carries exactly its listed twins
        for o in ["flashnext_dstep_w8", "flashnext_t8far_h2048"] {
            let listed: BTreeSet<String> = wp2d_twins()
                .filter(|e| e.plugin == o)
                .map(|e| e.symbol.to_string())
                .collect();
            assert_eq!(kernels(o), listed, "{o}");
        }
        // every shipped flashnext_t8far kernel has its H-2048 twin
        for k in kernels("flashnext_t8far") {
            assert!(t8far_symbol(&k, 2048).is_some(), "{k}");
            assert_eq!(t8far_symbol(&k, 2560), Some(k.as_str()));
            assert_eq!(t8far_symbol(&k, 3072), None);
        }
        for p in ["fn119_draw_walk", "fn119a_walk"] {
            assert_eq!(walk_symbol(p, 5), Some(p));
            assert_eq!(walk_symbol(p, 6), Some(format!("{p}_w8").as_str()));
            assert_eq!(walk_symbol(p, 8), Some(format!("{p}_w8").as_str()));
            assert_eq!(walk_symbol(p, 9), None);
        }
        assert_eq!(walk_symbol("fn119a_push", 8), None);
        let mut out = [0u32; 16];
        out[11] = 0x0403_0201;
        out[12] = 0x0008_0706;
        assert_eq!(
            (0..8).map(|r| w8_row_flags(&out, r)).collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 6, 7, 8, 0]
        );
    }

    #[test]
    fn qw4wp2d_the_slab4_mtp_train_is_shape_free() {
        // every shipped grouped W4A8 cell + the silu producer take N / K (or N) as kernargs: the
        // Qwen4 slab4 MTP block launches the shipped symbols (no twin), the combine is WP2a2's top-8
        for k in kernels("moe_grouped") {
            if !MTP_SLAB4_SHAPE_FREE.iter().any(|p| k.starts_with(p)) {
                continue;
            }
            let sig = crate::abi::signature_for(&k).unwrap_or_else(|| panic!("{k}: no signature"));
            let names: Vec<&str> = sig.iter().map(|a| a.name).collect();
            if k.starts_with("moe_grouped_w4a8_") {
                assert!(
                    names.ends_with(&["n", "k", "pmax"]),
                    "{k}: {names:?} (N / K must be kernargs)"
                );
            } else {
                assert!(names.contains(&"n"), "{k}: {names:?}");
            }
        }
        assert!(MOE_EXTRAS
            .iter()
            .any(|e| e.parent == "moe_combine_bf16" && e.symbol == "moe_combine_bf16_topk8"));
    }
    // ---- end QW4-WP2d

    #[test]
    fn the_gqa8_host_laws() {
        assert_eq!(prefill_cta_rows(12), 32);
        assert_eq!(prefill_cta_rows(8), 48);
        assert_eq!(kbits_rows(prefill_cta_rows(12)), 32);
        assert_eq!(kbits_rows(prefill_cta_rows(8)), 64);
        assert_eq!(union_symbol(32), Some("fn_qsa_union"));
        assert_eq!(union_symbol(48), Some("fn_qsa_union_r64"));
        assert_eq!(union_symbol(65), None);
        assert_eq!(max_verify_rows(12, 4), 5);
        assert_eq!(max_verify_rows(8, 4), 8);
    }
}
