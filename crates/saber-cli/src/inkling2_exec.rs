//! INK7: the Inkling 2 executor on ONE card (`saber engine --pack <inkling2 pack> --tp 1
//! --ink-run tf|decode`): the eager 48-visit prefill, the per-visit-state decode and the decode step
//! captured as ONE hipGraph, on Saber's own bodies (`ink_loop` / `ink_glue` / `ink_attn` + the
//! native expert cells `moe_fn148` / `ink_moe`, or the MXFP4 cells of `moe_grouped` on an INK2
//! pack), weights straight from the pack's records.
//!
//! The op sequence, grids, argument values and zero-initialisation are the INK4 / INK5 harness's
//! (`tools/capture/ink4/ink4_prefill.py`, `ink5_decode.py`) one for one, so the rows are gated
//! BYTE for byte against the harness's dumped rows (`tools/capture/ink7/ink7_cmp.py`). Every buffer
//! a visit takes comes zeroed from a bump arena (the harness's `torch.zeros` / `torch.full(0)`),
//! the route's `row_slot` from an all-ones fill (-1). `--ink-split` runs the TP = 2 / EP = 2 split
//! on this one card (each rank's halves as their own launches, the two reduces a visit = rank 0 +
//! rank 1 in that order), the harness's `--tp 2` form. `--tp 2 --ink-run tf` is the TWO-CARD
//! process ([`run_two_card`]): one process, two HIP threads, each rank its halves, the reduces over
//! P2P ([`Peer::reduce`]) -- not the split's bytes (the reduce order differs), gated by the FN80d
//! envelope (`tools/capture/ink7/ink7_envelope.py`).

use std::collections::BTreeMap;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, ensure, Context};
use saber_exec::loader::{FunctionTable, PluginSet};
use saber_exec::LoadCounters;
use saber_hip::{DevicePtr, Event, EventFlags, HipThread, Stream, StreamCaptureMode, StreamFlags};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::inkling2::{InkFlags, Pack, NATIVE_PACK_FORMAT};

#[path = "inkling2_draft.rs"]
mod draft;
#[path = "inkling2_ngram.rs"]
mod ngram;
#[path = "inkling2_pcache.rs"]
mod pcache;
#[path = "inkling2_serve.rs"]
mod serve;

const D: u64 = 2304;
const I: u64 = 1152;
const HD: u64 = 128;
const PAGE: u64 = 64;
const INK_R: u64 = 8;
const GLOBAL: [u32; 4] = [5, 11, 17, 23];
const CS: u32 = 6;
const CE: u32 = 18;
const NPASS: u32 = 3;
const BLOCK: u32 = 6;
const EPS: f32 = 1e-6;
/// The unpadded vocabulary (the rows the gates read).
pub const VOCAB: usize = 200_058;
const QK_CLIP: f32 = 22.627_417;
const REL_CLIP: f32 = 8.0;
const NFLOOR: f32 = 8192.0;
const ALPHA: f32 = 0.1;
const EXT: u64 = 1024;

/// The code objects this path launches.
pub const PLUGINS: [&str; 48] = [
    "ink_loop",
    "ink_glue",
    "ink_attn",
    "moe_grouped",
    "moe_fn148",
    "ink_moe",
    "ink_p2p",
    "ink_fast",
    "ink_fuse",
    "ink_fuse11",
    "ink_draft",
    "ink_w8",
    "ink_pf",
    "ink_pf2",
    "ink_vt",
    "ink_dr2",
    "ink_xl",
    "ink_mv",
    "ink_dr3",
    "ink_dr4",
    "ink_dr5",
    "ink_i8",
    "ink_fa",
    "ink_r28",
    "ink_p29",
    "ink_dr6",
    "ink_fa35",
    // INK-NUM: the prefill numerics study twins (`--ink-num`)
    "ink_num",
    // INK-FAR: the restaged prefill attention (`--ink-fuse ...,fr`)
    "ink_far",
    // INK-ROT: the block-Hadamard-rotated per-row quantizers (`--ink-num r128 / r256`)
    "ink_rot",
    "moe_fn153",
    "ink_p37",
    "ink_ks49",
    // INK55: the prefill reduce wire (staged push, f32 / bf16, raw / exponent-group coded)
    "ink_xw55",
    // INK58: the byte-equal prefill trunk re-tiles (LDS-staged iu8 b16, bf16 n-subtile reuse)
    "ink_p58",
    "ink_p60",
    // INK61: the byte-equal prefill stack (MXFP8 64-row tile, router + act quant)
    "ink_p61",
    // INK62: byte-equal NVFP4 MoE prefill GEMM schedules
    "ink_p62",
    // INK55 task C: the key-split prefill attention (global layers, late chunks)
    "ink_fa55",
    // INK54: the row-shared split-key verify attention
    "ink_ks54",
    // INK48: the DFlash2 drafter's glue + the 27B selector's edge scores
    "ink_df2",
    "dflash_selector",
    // INKL1: the NVFP4 MoE back half in two launches
    "ink_l1",
    // INK-GEMV: the 8-bit trunk GEMVs with branchless staging + counted waits
    "ink_gv",
    // INK-GEMV2: the 8-bit trunk GEMVs with the row chains split across lane groups
    "ink_g2",
    // FN-MQFLAT: the INKL1 back half on FN148 form (b) with GLOBAL weight addressing (`mq`)
    "ink_l1mq",
    // INK-MSG: the prefill message gate in one launch (`mg`)
    "ink_msg",
    // DMA-WIRE: the DMA wire's c16 round / fold / slab sconv (`--ink-fuse dw`)
    "ink_dw",
];

/// INK10 `--ink-fuse` bits: the push reduce fused into the next sconv + depth (`x`), the route
/// logits + tail as one launch (`route`).
pub const FUSE_X: u32 = 1;
pub const FUSE_ROUTE: u32 = 2;
/// INK10 task 2: the M <= 8 GEMVs on the narrow column tiles (`ink_gemv_n16` / `n32`, byte-equal).
pub const FUSE_GEMV: u32 = 4;
/// INK10: a visit's message gates as one z + one out launch, the in norms in the out launch.
pub const FUSE_MSG: u32 = 8;
/// INK11: a pass's 48 message depth attends in ONE launch (`ink_depth_mq`).
pub const FUSE_MDEP: u32 = 16;
/// INK11: a visit's q / k / v GEMVs of three input rows in ONE launch (`ink_gemv3_f32_bf16`).
pub const FUSE_QKV: u32 = 32;
/// INK11: the decode rows' kv conv / post / append folded into the attention (`ink_attn_kvc`)
/// under the state parity law (two buffers a kv conv state; needs `x`).
pub const FUSE_KVC: u32 = 64;
/// INK17: the fused form for the chained rows of ONE sequence (a verify chunk / a <= 8-row
/// continuation): `ink_xsdc` (`ink_vt`) forms the rows' reduce + sconv + depth and writes the
/// verify history itself (needs `x`).
pub const FUSE_VT: u32 = 128;
/// INK17: the route's tail per row at > 1 row (`ink_route_fused_rt`, byte-equal; needs `route`).
pub const FUSE_RT: u32 = 256;
/// INK17: the 8-bit trunk GEMVs on the 16-wide tile at EVERY N (`ink_gemv_n16_f32_w8` /
/// `ink_gemv_gate_push_n16_w8`, byte-equal: each output still one sequential sum) -- INK14's
/// 64-wide grid left the local q..v GEMV at 68 workgroups (latency-bound); needs `gemv`.
pub const FUSE_G16: u32 = 512;
/// INK18: the fused consumers' pushed-window loads after ONE system-scope acquire a thread
/// (`ink_xsd_l` / `ink_xsdc_l`, `ink_xl`; byte-equal: the same values, plain loads; needs `x`).
pub const FUSE_XL: u32 = 1024;
/// INK19: the plain 2..8-row GEMVs (batched decode rows, verify chunks, the head) and the q / k / v
/// triple on the column-lane GEMM (`ink_gemm_cl_*_r1n1`, INK16's body: byte-equal, each output one
/// sequential sum over k) -- the b8 census put `ink_gemv_f32_w8` at 97 us (M 8) vs 61 (M 1) and the
/// head half at 972 us; needs `cl` (`--ink-prefill-gemm cl`); one row keeps the GEMV.
pub const FUSE_CL8: u32 = 2048;
/// INK19: the widest GEMV `cl8` moves (the head halves stay on the GEMV).
const CL8_MAX_N: u64 = 8192;
/// INK19: the rows from which `cl8` splits the bf16 q / k / v triple into three launches.
const CL8_GEMV3_MIN_M: u64 = 8;
/// INK28: the decode route on ONE workgroup a row (`ink_route_r1`, `ink_r28`): the 128 lanes are
/// the 128 experts, each logit one lane's sequential sum in the parents' order -> byte-equal to
/// `ink_route_fused` / `_rt` (the 16-workgroup forms: 43 us at one row, 89 at eight); needs `route`.
pub const FUSE_R1: u32 = 4096;
/// INK28: `ink_xsd` with the depth attend's block reductions batched a phase (`ink_xsd2`, `ink_r28`:
/// S + S nq + nq dependent bsum256 rounds -> 3; each value its own tree -> byte-equal); needs `x`.
pub const FUSE_XS2: u32 = 8192;
/// INK30: the latency twins of the single-workgroup train kernels (`ink_r28`: `ink_xsd_p`,
/// `ink_combine_push_p`, `ink_msg_z3_p`, `ink_msg_out3n_p`): the parents' values in the parents'
/// order (byte-equal), the butterflies on DPP / `permlanex16`, one barrier a block sum, every load
/// of a phase issued ahead of its first use; each twin runs exactly where its parent ran.
pub const FUSE_P30: u32 = 16384;
/// INK30 task 4 (MEASUREMENT ONLY, never served): the p30 consumers' `_pw` twins stamp the
/// exchange's spin (the exposed peer wait) and the kernel (`FZ_WT`, read by `--ink-run vprice`);
/// needs `p30`.
pub const FUSE_WT: u32 = 32768;
/// INKL1 (`hip/ink_l1.hip`): the NVFP4 MoE back half in TWO launches at the decode tile (16 rows, <= 32 rows):
/// gate_up + the SwiGLU / act quant by each tile's last arriver (`ink_l1_gu`), down + the combine (+ push) by
/// each token's last local route's arriver (`ink_l1_dn[_push]`); byte-equal to the four-launch chain.
pub const FUSE_L1: u32 = 65536;
/// INK-GEMV (`hip/ink_gv.hip`, generated by `tools/gen_inkgv.py` from `ink_w8.hip`): the 64-wide 8-bit trunk
/// GEMVs (`ink_gemv_f32_w8`, `ink_gemv_gate_f32_w8`, `ink_gemv_gate_push_w8`, `ink_gemv3_f32_w8`) on their
/// `ink_gv*` twins -- clamped rows / k tiles instead of exec-masked loads, a whole-step ring + counted
/// `s_wait_loadcnt`, the activations NB tiles ahead; byte-equal (the parents' `w8_step` / `w8_sum` verbatim).
/// The 16-wide forms stay on the parents (counted as stood down in the end line).
pub const FUSE_GV: u32 = 131072;
/// INK-L2: the decode visit's MoE back-half scratch (`gu`, `dn`, `q8`, `l1.pmax`: plain takes sized by the padded
/// `maxrows`, ~10.3 MB a visit at b1 TP2 = ~97 % of the bytes the per-visit region reset zeroes) taken from a
/// separate never-zeroed slab (`L2_SCR_BYTES`), so the reset zeroes only the visit's small takes. Byte-equal:
/// every byte of those buffers a consumer reads is written earlier in the same visit (`l2p` = the proof). Stands
/// down (counted) in a prefill chunk's lazy-zero form (INK36 `hg`), the two-half form (`ov`) and past the slab.
pub const FUSE_L2: u32 = 262144;
/// INK-L2 control: every scratch take is filled with 0xFF before its producer (needs `l2`); byte-equal to `l2`
/// and to the default = the skipped zeroing was dead.
pub const FUSE_L2P: u32 = 524288;
/// INK-GEMV2 (`hip/ink_g2.hip`, generated by `tools/gen_inkg2.py` from ink_w8.hip + gen_inkgv's ring): the same four
/// 64-wide 8-bit trunk GEMVs on their `ink_g2*` twins -- each output column's M row chains walked by separate
/// 64-lane groups (up to 4 = all 8 waves sum, a per-M table), each chain the parent's exact k order and final store
/// (byte-equal by construction, no cross-lane combine). Takes precedence over `gv` (its ring at M 1..4).
pub const FUSE_G2: u32 = 1048576;
/// FN-MQFLAT (`hip/ink_l1mq.hip`, generated by `tools/gen_inkl1.py` from moe_fn148 + `tools/gen_mqf148.py`): the
/// INKL1 back half (`ink_l1mq_gu`, `ink_l1mq_dn[_push]`) on FN148's form (b) with its weight / scale reads through
/// address-space(1) pointers (GLOBAL loads on LOADcnt only, never FLAT), the slab's loads issued before its decode,
/// a clamped branchless A stage and LDS-only slab barriers; byte-equal (the parents' decode / WMMA / epilogue text
/// verbatim). Needs `l1` (it swaps l1's kernels; l1's stand-downs keep the chain).
pub const FUSE_MQ: u32 = 2097152;
/// INK-MSG: the prefill message gate (rows > MG_MIN_ROWS, 127 since INK-MSG2, on the `mzs` + `glue` chain:
/// ink29_msg_norm2 -> ink35_gemm_bws_s6 -> ink37_msg_out_r8) as ONE launch a gate, `ink_mg_t16_n768` (hip/ink_msg.hip, generated by tools/gen_inkmsg.py; byte-equal).
pub const FUSE_MG: u32 = 4194304;
/// DMA-WIRE: the TP2 prefill reduces (attention o + MoE) on the engine's DMA wire (`saber_hip::DmaWire`):
/// the own partial rounded to bf16 (`ink_dw_round`), carried to the peer by the SDMA engines in two row
/// slabs, folded by the slab-aware sconv consumer (`ink_dw_sconv`, generated by tools/gen_dmawire.py)
/// while slab 1 is in flight; the attention consumer's depth + message gate run per slab too. Byte-equal
/// to `ink_xw55_c16` (needs `--ink-p55 c16`); eager prefill chunks of >= DW_MIN_ROWS rows only.
pub const FUSE_DW: u32 = 8388608;
/// INK-WAVE: the cross-chunk prefill wavefront on the DMA wire (needs `dw`): two consecutive prefill chunks of
/// one sequence run as a pair on the ONE compute stream, phase-interleaved per visit -- A's attention (its o
/// reduce on the wire), B's attention, A's consumer + MoE (its MoE reduce on the wire), B's consumer + MoE, A's
/// MoE consumer + next attention, ... -- so each chunk's reduces cross the link while the other chunk computes.
/// Every op is the shipped kernel on the same rows in the same per-chunk order (byte-exact by construction:
/// B's visit-v attention reads A's visit-v KV, B's sconvs read A's visit-v conv tails, all issued before them on
/// the same stream). Eager prefill only, both chunks of DW_MIN_ROWS..=P55_ROWS rows; the second chunk's pass +
/// visit regions are a second arena (`wv_init`). In the default since INK-WVFLIP (`INKWAVE_CONTROL` = the rollback).
pub const FUSE_WV: u32 = 16777216;
/// INK-FAR: the prefill attention's wm128 launches (global + local, the CONS40 `fa128` row-tiled form; not
/// INK55's key-split segments, not an INK-NUM variant) on `ink_far_db128` (hip/ink_far.hip): wm128's program
/// restaged -- LDS-only barriers, K / V^T double-buffered (one barrier a 32-key tile), the LEAN address forms,
/// mask-free interior tiles, p on the raw v_exp_f32, an unpadded swizzled V^T -- byte-equal by construction
/// (every tile's WMMA chains, softmax steps and order are wm128's). Prefill only (decode never runs wm128).
/// In the default since INK-FRFLIP (`INKFAR_CONTROL` = the rollback).
pub const FUSE_FR: u32 = 33554432;
/// DMA-WIRE: the smallest chunk the wire takes (two slabs of >= 128 rows: the `mg` gate's floor per slab).
pub const DW_MIN_ROWS: u64 = 256;
/// INK-L2: the scratch slab (TP1 t 32 at the 16-row decode tile: (256 + 16 x 128) rows x 10.5 KB = 24.2 MB).
pub const L2_SCR_BYTES: u64 = 32 << 20;
/// INK-L2: the widest visit (rows) that takes the scratch = the decode tile's (INKL1's `t <= 32`); a wider eager
/// visit keeps the zeroed region (hold e1 try 1: a 38-row prefill visit on the scratch HUNG the MTP harness at p03,
/// unattributed -- the forms past 32 rows are not on the decode step path).
pub const L2_MAX_ROWS: u64 = 32;
/// INK-L2 the floor law: with the scratch out of the region a decode visit's extent is small and varies by layer
/// kind, so a reset zeroing only the previous visit's `top` (the default's law, safe there because every decode
/// visit's ~10.5 MB extent covered every form's zeroed takes) can leave a later visit's or a captured graph's zeroed
/// take (an l1 ticket) on dirt -- e1 try 2 hung at p03. Under `l2` every reset zeroes max(top, floor): the floor of a
/// run of t <= 32 rows = the widest visit extent its earlier runs of t rows reached (committed at the next run's
/// begin, so a run's floor never changes inside it nor between a capture and its replays), `L2_FLOOR_MAX` before
/// one completed and for every other run.
pub const L2_FLOOR_MAX: u64 = 16 << 20;
/// INK10's `all` (the INK11 control).
pub const FUSE_ALL10: u32 = FUSE_X | FUSE_ROUTE | FUSE_GEMV | FUSE_MSG;
/// INK11's `all11` = INK10's `all` + `mdep` + `qkv` (h1 / h2: 712 -> 634 launches, b1 graph
/// 14.21 -> 13.53 ms paired, rows byte-equal); `kvc` stays an ARM (586 launches but the folded
/// attention is 24.5 us vs 8.7 + 12.6: b1 14.01 ms, slower).
pub const FUSE_ALL11: u32 = FUSE_ALL10 | FUSE_MDEP | FUSE_QKV;
/// INK17's `all17` = `all11` + `vt` + `rt` (THE INKLING DEFAULT since INK17; `all11` = the
/// control): verify rounds sha256-equal k1..k4, batch rows byte-equal, served single +15 %,
/// conc-8 +11 % (BetterBench --quick, A B B A).
pub const FUSE_ALL17: u32 = FUSE_ALL11 | FUSE_VT | FUSE_RT;
/// INK10: the fuse words a card (`Card::fz`): two push sites (attention 0, MoE 1), each a
/// `[2 slots][8 rows][D]` f32 receive window + 256 flags (the PEER writes them) + 256 call counters;
/// then the spin diagnostic word and the route's last-arriver counter.
const FZ_WIN: u64 = 2 * 8 * D * 4;
const FZ_FLAGS: u64 = FZ_WIN;
const FZ_CTR: u64 = FZ_WIN + 1024;
const FZ_SITE: u64 = FZ_WIN + 2048;
const FZ_DIAG: u64 = 2 * FZ_SITE;
const FZ_ARRIVE: u64 = 2 * FZ_SITE + 64;
const FZ_MSG: u64 = 2 * FZ_SITE + 128;
/// INK17: `ink_xsdc`'s last-arriver counter (zero between launches).
const FZ_VT: u64 = 2 * FZ_SITE + 256;
/// INK17: `ink_route_fused_rt`'s per-row counters (8 words, zero between launches).
const FZ_RT: u64 = 2 * FZ_SITE + 288;
/// INK30: the `wt` stamps (u64 spin ticks, kernel ticks, launch rows; 100 MHz).
const FZ_WT: u64 = 2 * FZ_SITE + 384;
/// INK54 (`--ink-p54 wk`): the wake word the PEER stores into before a push (never read).
const FZ_WAKE: u64 = 2 * FZ_SITE + 448;
const FZ_BYTES: u64 = 2 * FZ_SITE + 512;

/// `--ink-fuse` -> the bit set (a comma list of `x`, `route`, `gemv`; `all`; `off`).
/// INK15: `--ink-prefill-gemm`: `pf` (the re-tiles) | `base` (the parents, the control).
/// INK16: `cl` = `pf` + the column-lane GEMM (`ink_pf2`) where [`cl_pick`] names a cell.
/// `clp` = `cl` + the prefill reduce as a push (`ink_p2p_push_v5`). Returns (pf, cl, push).
pub fn prefill_gemm(v: &str) -> anyhow::Result<(bool, bool, bool)> {
    match v {
        "clp" => Ok((true, true, true)),
        "cl" => Ok((true, true, false)),
        "pf" => Ok((true, false, false)),
        "base" => Ok((false, false, false)),
        o => {
            anyhow::bail!("--ink-prefill-gemm {o:?}: clp | cl | pf (INK15's) | base (the control)")
        }
    }
}

/// INK25: `--ink-prefill-trunk`: `iu8` (the matrix-core W8A8 prefill trunk, an arm) | `f32` (the
/// byte-law bodies, the default).
pub fn prefill_trunk(v: &str) -> anyhow::Result<bool> {
    match v {
        "iu8" => Ok(true),
        "f32" => Ok(false),
        o => anyhow::bail!(
            "--ink-prefill-trunk {o:?}: f32 (the default, the control) | iu8 (an arm)"
        ),
    }
}

/// INK27: `--ink-prefill-attn`: `v1` (the default, the control) -> 0 | `rt8` -> 8 | `rt16` -> 16
/// (the rows a workgroup of `ink_fa_rt<R>`); INK31: `rt8t` -> 8 on `ink_fa_rt8t` (the union tile's tail keys
/// spread one (row, key) a thread, byte-equal).
#[cfg(test)]
pub fn prefill_attn(v: &str) -> anyhow::Result<u64> {
    Ok(prefill_attn_sym(v)?.0)
}

/// INK31: `--ink-prefill-attn` -> (rows a workgroup, the symbol; 0 / "" = v1).
pub fn prefill_attn_sym(v: &str) -> anyhow::Result<(u64, &'static str)> {
    match v {
        "v1" => Ok((0, "")),
        "rt8" => Ok((8, "ink_fa_rt8")),
        "rt8t" => Ok((8, "ink_fa_rt8t")),
        "rt16" => Ok((16, "ink_fa_rt16")),
        // INK35: the matrix-core flash attention (64 rows a workgroup; a numerics arm)
        "wm" => Ok((64, "ink_fa35_wm")),
        "wm32" => Ok((32, "ink_fa35_wm32")),
        o => anyhow::bail!(
            "--ink-prefill-attn {o:?}: v1 (the control) | rt8 (the default) | rt8t | rt16 | wm | wm32"
        ),
    }
}

/// INK25: `ink_gemm_i8_w8`'s launch law for an `[m, n]` output: one 16-column n-tile x WV 16-row
/// m-tiles a workgroup (one m-tile a wave, WV <= 16) -> (grid, block threads).
pub fn i8_grid(m: u64, n: u64) -> ([u64; 3], u32) {
    let mt = m.div_ceil(16);
    let wv = mt.min(16);
    ([n.div_ceil(16), mt.div_ceil(wv), 1], 32 * wv as u32)
}

/// INK29 `--ink-p29` items (hip/ink_p29.hip): byte-equal levers and numerics arms.
pub const P29_KX: u32 = 1;
pub const P29_RS: u32 = 2;
pub const P29_FQ: u32 = 4;
pub const P29_LS: u32 = 8;
pub const P29_B16: u32 = 16;
pub const P29_BW: u32 = 32;
pub const P29_I8IN: u32 = 64;
pub const P29_I8O: u32 = 128;
pub const P29_MT: u32 = 256;
pub const P29_MZ: u32 = 512;
pub const P29_MZB: u32 = 1024;

/// INK29 `mt`: the expert tile's rows for a `t`-row prefill chunk on the NVFP4 layers (fn148
/// tm1 / tm2 / tm4 = 16 / 32 / 64 rows; the same per-row bytes): by the mean rows an expert
/// (t x 8 / 64 a rank).
pub fn mt_rows(t: u64) -> u64 {
    match t * 8 / 64 {
        ..=MT32_MIN => 16,
        x if x < MT64_MIN => 32,
        _ => 64,
    }
}
pub const MT32_MIN: u64 = 23;
pub const MT64_MIN: u64 = 56;

/// INK39 `--ink-p39` items: the multi-sequence verify levers (byte-equal; `cat` = the default, `push` an arm).
pub const P39_CAT: u32 = 1;
pub const P39_PUSH: u32 = 2;

/// INK39: `--ink-p39` -> its bits (`none` / empty = 0; `all` = cat + push).
pub fn ink39_bits(v: &str) -> anyhow::Result<u32> {
    let mut b = 0;
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        b |= match it {
            "cat" => P39_CAT,
            "push" => P39_PUSH,
            "all" => P39_CAT | P39_PUSH,
            o => anyhow::bail!("--ink-p39 item {o:?}: cat | push | all | none"),
        };
    }
    Ok(b)
}

/// INK29: `--ink-p29` -> its bits (`none` / empty = 0).
/// INK35 `--ink-p35` items: `mzs` = the prefill message-gate z on the matrix cores (hi + lo bf16).
pub const P35_MZS: u32 = 1;
pub fn ink35_bits(v: &str) -> anyhow::Result<u32> {
    let mut b = 0;
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        b |= match it {
            "mzs" => P35_MZS,
            o => anyhow::bail!("--ink-p35 item {o:?}: mzs"),
        };
    }
    Ok(b)
}

/// INK36 `--ink-p36` items (`DEFAULT_INK36`): `ov` = the two-half prefill pipeline, `hg` = the
/// lazy visit zeroing + the per-slot row table, `hgp` = `hg` with the plain takes poisoned (the
/// control), `xw<N>` = the exchange's workgroup cap under `ov` (1..=1024; default 128).
pub const P36_OV: u32 = 1;
pub const P36_HG: u32 = 2;
pub const P36_HGP: u32 = 4;
/// The two-half pipeline's smallest chunk (rows) and the default exchange cap under it.
pub const OV_MIN_ROWS: u64 = 256;
pub const OV_XW: u64 = 128;
/// The per-slot row table's rows (a continued chunk of more rows writes its slot words).
pub const SLOT_ROWS: u64 = 4096;
/// `hg`'s smallest chunk (rows).
pub const HG_MIN_ROWS: u64 = 512;
/// The second half's link words: 64 bytes into the two ranks' 256-byte link allocations.
pub const OV_LINK_OFF: u64 = 64;
pub fn ink36_bits(v: &str) -> anyhow::Result<(u32, u64)> {
    let (mut b, mut xw) = (0, OV_XW);
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        b |= match it {
            "ov" => P36_OV,
            "hg" => P36_HG,
            "hgp" => P36_HG | P36_HGP,
            o if o.starts_with("xw") => {
                xw = o[2..]
                    .parse()
                    .ok()
                    .filter(|n| (1..=1024).contains(n))
                    .with_context(|| format!("--ink-p36 {o:?}: xw<1..1024>"))?;
                0
            }
            o => anyhow::bail!("--ink-p36 item {o:?}: ov | hg | hgp | xw<N>"),
        };
    }
    Ok((b, xw))
}

/// INK37 `--ink-p37` items (hip/ink_p37.hip + moe_fn153), every one BYTE-EQUAL to its control:
/// `moe` = a prefill chunk's NVFP4 expert GEMMs on FN153's grouped prefill tile `pf_tm4` (64-row
/// expert tiles; h1: 56.4 -> 33.9 ms a 1,024-row chunk); `moe8` = `pf_tm8` (128-row tiles when an
/// expert's mean rows reach `P37_TM8_MIN`; h1: 36.4 ms, slower than tm4 -- an arm); `glue` = the prefill router on 4 rows a workgroup (`ink37_post_norm_route_e128_r4`;
/// `glue8` = 8 rows) + the message out on 8 rows a workgroup (`ink37_msg_out_r8`).
pub const P37_MOE: u32 = 1;
pub const P37_MOE8: u32 = 2;
pub const P37_GLUE: u32 = 4;
pub const P37_GLUE8: u32 = 8;
pub const P37_TM8_MIN: u64 = 96;
pub fn ink37_bits(v: &str) -> anyhow::Result<u32> {
    let mut b = 0;
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        b |= match it {
            "moe" => P37_MOE,
            "moe8" => P37_MOE8,
            "glue" => P37_GLUE,
            "glue8" => P37_GLUE8,
            o => anyhow::bail!("--ink-p37 item {o:?}: moe | moe8 | glue | glue8"),
        };
    }
    Ok(b)
}
/// CONS40 `--ink-p40` items: `fa128` (global layers), `fa128l` (+ the local layers), `fam<N>` = the
/// smallest chunk start (rows) for either (default `P40_FA_MIN`).
pub const P40_FA128: u32 = 1;
pub const P40_FA128L: u32 = 2;
pub const P40_FA_MIN: u64 = 2048;
/// CONS40 `zd1` / `zd2` (under INK36 `hg`): the visit takes named here are NOT zeroed (their
/// producers write every byte the chunk reads); `zp` POISONS them (0xFF) instead -- the control
/// that the skipped zeroing was dead (byte-equal to A under `zp` = proof).
pub const P40_ZD1: u32 = 4;
pub const P40_ZD2: u32 = 8;
pub const P40_ZP: u32 = 16;
pub const ZD1_NAMES: [&str; 6] = [
    "reduce.out",
    "depth.out",
    "msg.out",
    "rmsnorm.out",
    "sconv.out",
    "u",
];
pub const ZD2_NAMES: [&str; 14] = [
    "attn.out", "o", "og", "gt", "proj.all", "proj.q", "proj.k", "proj.v", "kraw", "vraw", "qraw",
    "rraw", "rp", "sink",
];
pub fn ink40_bits(v: &str) -> anyhow::Result<(u32, u64)> {
    let (mut b, mut fam) = (0, P40_FA_MIN);
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        b |= match it {
            "fa128" => P40_FA128,
            "fa128l" => P40_FA128 | P40_FA128L,
            "zd1" => P40_ZD1,
            "zd2" => P40_ZD2,
            "zd" => P40_ZD1 | P40_ZD2,
            "zp" => P40_ZP,
            o if o.starts_with("fam") => {
                fam = o[3..]
                    .parse()
                    .ok()
                    .with_context(|| format!("--ink-p40 {o:?}: fam<rows>"))?;
                0
            }
            o => {
                anyhow::bail!("--ink-p40 item {o:?}: fa128 | fa128l | fam<N> | zd | zd1 | zd2 | zp")
            }
        };
    }
    Ok((b, fam))
}

/// INK49 `--ink-p49`: the split-key decode attention (target global layers `tgt`, the drafter
/// `dr`), S = 1 at <= `thresh` keys, the target's workgroup goal `wg`, the minimum segment `segmin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P49 {
    pub tgt: bool,
    pub dr: bool,
    pub thresh: u64,
    pub wg: u64,
    pub segmin: u64,
    /// INK54 `rv1` / `rv3` / `rv4`: a verify launch (T > 1 rows) of the target's split runs the row-shared
    /// body with 1 / 3 query heads a workgroup (`ink_ks54_rv<N>`, byte-equal rows); 0 = INK49's.
    pub rv: u8,
}

pub const P49_OFF: P49 = P49 {
    tgt: false,
    dr: false,
    thresh: 2048,
    wg: 512,
    segmin: 512,
    rv: 0,
};

impl Default for P49 {
    fn default() -> Self {
        P49_OFF
    }
}

/// INK55 `--ink-p55`: the prefill reduce wire. `mode` = the kernel form (None = the control:
/// `ink_p2p_xchg_v4`'s pull), `parts` = the stage count, `min_rows` = the smallest reduce it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P55 {
    pub mode: Option<u8>,
    pub parts: u32,
    pub min_rows: u64,
    /// task C: the global layers' wm128 prefill attention cut into `ks` key segments (0 = off, the
    /// control) once the chunk starts at >= `ks_floor` (`ink_fa55_ks128` + `ink_fa55_comb`)
    pub ks: u64,
    pub ks_floor: u64,
}

pub const P55_OFF: P55 = P55 {
    mode: None,
    // INK55 x2: one stage measured fastest at every size (a stage's system-scope release costs more
    // than the fold it overlaps)
    parts: 1,
    // above the largest decode / verify form (8 sequences x 8 rows): a captured graph never takes it
    min_rows: 128,
    ks: 0,
    ks_floor: 8192,
};

impl Default for P55 {
    fn default() -> Self {
        P55_OFF
    }
}

/// INK55: the kernel of a wire mode (`hip/ink_xw55.hip`'s MODE 0..3).
pub const P55_SYM: [&str; 4] = [
    "ink_xw55_f32",
    "ink_xw55_c32",
    "ink_xw55_b16",
    "ink_xw55_c16",
];
/// INK55: a block's window stride in dwords by mode (raw size; the header dwords of the coded forms).
pub const P55_STRIDE: [u64; 4] = [2048, 2080, 1024, 1056];
/// INK55: values a block (256 threads x 8).
pub const P55_BLK: u64 = 2048;
/// INK55: rows a window slot holds (a 2,048-row chunk + a mixed step's decode rows); above it the
/// reduce stands down to the control's pull (counted).
pub const P55_ROWS: u64 = 2304;

pub fn ink55_bits(v: &str) -> anyhow::Result<P55> {
    let mut p = P55_OFF;
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        let num = |o: &str| -> anyhow::Result<u64> {
            o[1..]
                .parse()
                .ok()
                .filter(|&n: &u64| n > 0)
                .with_context(|| format!("--ink-p55 {o:?}: {}<N>, N > 0", &o[..1]))
        };
        match it {
            "x32" => p.mode = Some(0),
            "c32" => p.mode = Some(1),
            "b16" => p.mode = Some(2),
            "c16" => p.mode = Some(3),
            o if o.starts_with('p') => {
                let n = num(o)?;
                ensure!(n <= 8, "--ink-p55 {o:?}: p<N>, N in 1..8");
                p.parts = u32::try_from(n)?;
            }
            o if o.starts_with("kf") => {
                p.ks_floor = o[2..]
                    .parse()
                    .with_context(|| format!("--ink-p55 {o:?}: kf<N>"))?
            }
            o if o.starts_with('k') => {
                p.ks = num(o)?;
                ensure!(
                    (2..=P55_KS_MAX).contains(&p.ks),
                    "--ink-p55 {o:?}: k<S>, S in 2..{P55_KS_MAX}"
                );
            }
            o if o.starts_with('r') => {
                p.min_rows = num(o)?;
                ensure!(
                    p.min_rows >= 9,
                    "--ink-p55 {o:?}: r<N>, N >= 9 (the decode rows stay on v4)"
                );
            }
            o => anyhow::bail!(
                "--ink-p55 item {o:?}: x32 | c32 | b16 | c16 | p<N> | r<N> | k<S> | kf<N> | none"
            ),
        }
    }
    Ok(p)
}

/// INK55 task C: the most key segments (the partial buffer's bound).
pub const P55_KS_MAX: u64 = 8;
/// INK55 task C: a segment partial's f32 (128 accumulators + m + l, padded; `FA55_LD`).
pub const P55_KS_LD: u64 = 132;

/// INK55: a window slot's dwords for `mode` (P55_ROWS rows of D).
pub fn p55_slot_dw(mode: u8) -> u64 {
    (P55_ROWS * D).div_ceil(P55_BLK) * P55_STRIDE[mode as usize]
}

/// INK58 `--ink-p58` items (hip/ink_p58.hip), each byte-equal to the body it replaces.
pub const P58_I8: u32 = 1;
pub const P58_BW: u32 = 2;
/// INK58: the smallest chunk the re-tiles take (the oracle's range 128..2,048 rows; the 128-row tile).
pub const P58_MIN_ROWS: u64 = 128;
/// INK58: the iu8 tile's columns (`ink58_i8l_m2n1_g4x4`: 128 rows x 64 columns, 16 waves) and the bf16 body's.
pub const P58_I8_TILE: (u64, u64) = (128, 64);
pub const P58_BW_COLS: u64 = 64;

/// INK58: `--ink-p58` -> item bits (`none` / empty = 0, the control; `all` the default since INK59).
pub fn ink58_bits(v: &str) -> anyhow::Result<u32> {
    let mut b = 0;
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        b |= match it {
            "i8" => P58_I8,
            "bw" => P58_BW,
            "all" => P58_I8 | P58_BW,
            o => anyhow::bail!("--ink-p58 {o:?}: all (the default) | i8 | bw | none (the control)"),
        };
    }
    Ok(b)
}

/// INK58: the end line (the re-tiled launches / the trunk GEMMs that kept the shipped body).
fn p58_line(c: &Card<'_, '_>, f: &InkFlags, tag: &str, rank: u32) {
    if c.p58 != 0 {
        println!(
            "INK58 {tag} rank{rank}: p58 {:?} (0x{:x}): iu8 re-tiled {} / bf16 re-tiled {} / kept the shipped body {}",
            f.ink58, c.p58, c.p58_n[0], c.p58_n[1], c.p58_n[2]
        );
    }
}

/// INK60 `--ink-p60` items (hip/ink_p60.hip): a NUMERICS arm (the summation order of the MoE prefill GEMM).
pub const P60_F16: u32 = 1;

/// INK60: `--ink-p60` -> item bits (`none` / empty = 0, THE DEFAULT and the control).
pub fn ink60_bits(v: &str) -> anyhow::Result<u32> {
    let mut b = 0;
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        b |= match it {
            "f16" => P60_F16,
            o => anyhow::bail!(
                "--ink-p60 {o:?}: f16 (the f16 scale-folded MoE prefill GEMM) | none (the default)"
            ),
        };
    }
    Ok(b)
}

/// INK-NUM `--ink-num`: the attention variant (`ink_num_fa_q<Q>p<V>` replaces `ink_fa35_wm128`) and the
/// per-row activation trunk (`i8r`). A NUMERICS study arm; `none` = THE DEFAULT and the control.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InkNum {
    /// the wm128 twin (128 rows a workgroup)
    pub fa: Option<&'static str>,
    /// the wm twin (64 rows a workgroup: the first 2,048-row chunk)
    pub fa4: Option<&'static str>,
    pub i8r: bool,
    /// INK-ROT `i8c`: the per-row trunk on a per-COLUMN weight scale (`ink_num_i8r_*_c`, the
    /// `inkrot-overlay/1` requant's form c; implies `i8r`)
    pub i8c: bool,
    /// INK-ROT `r128` / `r256`: the per-row codes of a block-Hadamard-rotated row (`ink_rot_q8r_h<B>`)
    /// on the overlay's rotated weights (0 = none)
    pub rot: u16,
}

/// INK-NUM: `--ink-num` -> the arm (`none` / empty = off).
pub fn ink_num_bits(v: &str) -> anyhow::Result<InkNum> {
    let mut n = InkNum::default();
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        let (fa, fa4) = match it {
            "q0p1" => ("ink_num_fa_q0p1", "ink_num_fa4_q0p1"),
            "q1p0" => ("ink_num_fa_q1p0", "ink_num_fa4_q1p0"),
            "q1p1" => ("ink_num_fa_q1p1", "ink_num_fa4_q1p1"),
            "q2p0" => ("ink_num_fa_q2p0", "ink_num_fa4_q2p0"),
            "q2p1" => ("ink_num_fa_q2p1", "ink_num_fa4_q2p1"),
            "q2p2" => ("ink_num_fa_q2p2", "ink_num_fa4_q2p2"),
            "i8r" => {
                n.i8r = true;
                continue;
            }
            "i8c" => {
                n.i8r = true;
                n.i8c = true;
                continue;
            }
            "r128" | "r256" => {
                ensure!(n.rot == 0, "--ink-num: one rotation at a time ({v:?})");
                n.rot = if it == "r128" { 128 } else { 256 };
                continue;
            }
            o => anyhow::bail!(
                "--ink-num {o:?}: q1p0 | q1p1 | q2p0 | q2p1 | q2p2 | q0p1 (one attention variant), i8r | i8c, r128 | r256 | none (the default)"
            ),
        };
        ensure!(
            n.fa.is_none(),
            "--ink-num: one attention variant at a time ({v:?})"
        );
        n.fa = Some(fa);
        n.fa4 = Some(fa4);
    }
    ensure!(
        n.rot == 0 || n.i8r,
        "--ink-num {v:?}: a rotation (r128 / r256) rotates the per-row trunk: add i8r or i8c"
    );
    Ok(n)
}

/// INK-NUM: the flag's arm + its boot line (only when on).
fn num_setup(c: &mut Card<'_, '_>, f: &InkFlags) -> anyhow::Result<()> {
    c.num = ink_num_bits(&f.ink_num)?;
    if c.num != InkNum::default() {
        println!(
            "INKNUM boot: --ink-num {:?} = {:?} (prefill numerics; the default {:?} since INK-ROTF, `{}` = the rollback)",
            f.ink_num,
            c.num,
            crate::inkling2::DEFAULT_INK_NUM,
            crate::inkling2::INKROT_CONTROL
        );
    }
    Ok(())
}

/// INK-ROT: the requantized overlay (`inkrot-overlay/1`, `tools/pack/build_inkrot_overlay.py`) of the
/// per-row arms that need one (`i8c` = form c, `r<B>` = rotated records): every local layer's tile
/// record of this rank (q / r / gate / k / v / o_proj) uploaded beside the served one and mapped by
/// the served record's address, + the channel signs a K. INK-ROTF: the default (`i8r,r256`) reads it; an
/// overlay that is missing or does not bind to the served pack (every record's `src_sha256` == the pack's
/// rank record, the shapes, the 8-bit served record) STANDS DOWN to `none` with one loud boot line a rank
/// ([`rot_fallback`]), never FATAL and never a rotation-less per-row trunk under the arm's name.
fn rot_load(
    c: &mut Card<'_, '_>,
    f: &InkFlags,
    pk: &PackReader,
    w: &Weights,
    rank: u32,
) -> anyhow::Result<()> {
    if c.num.rot == 0 && !c.num.i8c {
        return Ok(());
    }
    if let Err(e) = rot_load_bound(c, f, pk, w, rank) {
        rot_stand_down(c, f, rank, &format!("cannot bind its overlay: {e:#}"));
    }
    Ok(())
}

/// INK-ROTF: the loud stand-down to `none` (the per-row trunk and its rotation off) -- [`rot_load`]'s
/// failed bind, and every Card that never loads an overlay (the `--ink-run` harness, the one-card
/// plane): an arm that needs the overlay never runs the per-row trunk unrotated under its name.
fn rot_stand_down(c: &mut Card<'_, '_>, f: &InkFlags, rank: u32, why: &str) {
    if c.num.rot == 0 && !c.num.i8c {
        return;
    }
    let was = c.num;
    c.num = rot_fallback(c.num);
    c.rot_map.clear();
    c.rot_sg.clear();
    println!(
        "INKROT FALLBACK rank{rank}: --ink-num {:?} ({was:?}) {why}; this rank serves `{}` (= {:?}, the \
         rollback) -- build the overlay with tools/pack/build_inkrot_overlay.py (docs/INKLING-SERVE.md) \
         or pass --ink-rot-dir",
        f.ink_num,
        crate::inkling2::INKROT_CONTROL,
        c.num
    );
}

/// INK-ROTF: the arm a failed overlay bind stands down to -- the per-row trunk and its rotation off
/// (`none`; `i8r` alone is +15 % KL, never a silent stand-in), any attention variant kept.
fn rot_fallback(n: InkNum) -> InkNum {
    InkNum {
        i8r: false,
        i8c: false,
        rot: 0,
        ..n
    }
}

/// INK-ROTF: the overlay's records of `rank` bind to the served pack -- each `src_sha256` is the pack's
/// rank record of that tensor (the bytes the overlay was requantized from).
fn rot_bind(man: &Value, recs: &BTreeMap<String, Rec>, rank: u32) -> anyhow::Result<usize> {
    let mut n = 0;
    for t in man["tensors"]
        .as_array()
        .context("INK-ROT overlay tensors")?
    {
        if t["rank"].as_u64() != Some(u64::from(rank)) {
            continue;
        }
        let name = t["tensor"].as_str().unwrap_or("");
        let src = t["src_sha256"].as_str().unwrap_or("");
        let base = recs.get(name).map(|r| r.sha256.as_str()).with_context(|| {
            format!("INK-ROT overlay {name}: no rank{rank} record in the served pack")
        })?;
        ensure!(
            src == base,
            "INK-ROT overlay {name} rank {rank}: built from {src}, the served pack's record is {base}"
        );
        n += 1;
    }
    ensure!(n > 0, "INK-ROT overlay: no rank{rank} records");
    Ok(n)
}

/// INK-ROT: [`rot_load`]'s body (any error = the INK-ROTF stand-down).
fn rot_load_bound(
    c: &mut Card<'_, '_>,
    f: &InkFlags,
    pk: &PackReader,
    w: &Weights,
    rank: u32,
) -> anyhow::Result<()> {
    let tag = if c.num.rot == 0 {
        "none".to_string()
    } else {
        format!("h{}", c.num.rot)
    };
    let dir = f
        .ink_rot_dir
        .clone()
        .unwrap_or_else(|| pk.dir.join(format!("inkrot-{tag}")));
    let mp = dir.join("manifest.json");
    let man: Value = serde_json::from_str(
        &std::fs::read_to_string(&mp)
            .with_context(|| format!("INK-ROT overlay {}", mp.display()))?,
    )?;
    ensure!(
        man["format"].as_str() == Some(INKROT_FORMAT),
        "{}: format {:?}, this path reads {INKROT_FORMAT}",
        mp.display(),
        man["format"]
    );
    ensure!(
        man["rot"].as_str() == Some(tag.as_str()),
        "{}: an overlay of rotation {:?}, the arm needs {tag:?}",
        mp.display(),
        man["rot"]
    );
    let form = if c.num.i8c { "c" } else { "b" };
    ensure!(
        man["forms"]
            .as_array()
            .is_some_and(|v| v.iter().any(|x| x.as_str() == Some(form))),
        "{}: no form {form} records",
        mp.display()
    );
    // INK-ROTF: the binding before any upload (a TP=1 view's rank-0 records are whole tensors: no bind)
    ensure!(
        pk.view.is_none(),
        "the one-card view (the overlay holds the two-card form's rank records)"
    );
    let recs_pk = pk
        .recs
        .get(1 + rank as usize)
        .with_context(|| format!("no rank{rank} records in the served pack"))?;
    rot_bind(&man, recs_pk, rank)?;
    let file = std::fs::File::open(dir.join(format!("rank{rank}/inkrot.bin")))
        .with_context(|| format!("INK-ROT overlay rank{rank}/inkrot.bin"))?;
    let read = |off: u64, len: u64| -> anyhow::Result<Vec<u8>> {
        let mut b = vec![0u8; len as usize];
        file.read_exact_at(&mut b, off)?;
        Ok(b)
    };
    if c.num.rot > 0 {
        for k in [D, 1_536u64] {
            let off = man["signs"][k.to_string()]
                .as_u64()
                .with_context(|| format!("INK-ROT overlay: no signs for K {k}"))?;
            let addr = c.up(&read(off, 4 * k)?)?;
            c.rot_sg.push((k, addr));
        }
    }
    let mut recs = BTreeMap::new();
    for t in man["tensors"]
        .as_array()
        .context("INK-ROT overlay tensors")?
    {
        if t["rank"].as_u64() == Some(u64::from(rank)) {
            recs.insert(t["tensor"].as_str().unwrap_or("").to_string(), t);
        }
    }
    let mut bytes = 0u64;
    for (l, lw) in w.layers.iter().enumerate() {
        let Some(rw) = lw.r.first() else { continue };
        for (p, tw) in [
            ("q_proj", &rw.q),
            ("r_proj", &rw.r),
            ("gate_proj", &rw.gate),
            ("k_proj", &rw.k),
            ("v_proj", &rw.v),
            ("o_proj", &rw.o),
        ] {
            let name = format!("language_model.model.layers.{l}.self_attn.{p}.weight");
            let Some(t) = recs.get(&name) else { continue };
            ensure!(
                tw.sc != 0,
                "INK-ROT overlay {name}: the served record is bf16 (the overlay covers 8-bit records)"
            );
            let (rows, cols) = (
                t["rows"].as_u64().unwrap_or(0),
                t["cols"].as_u64().unwrap_or(0),
            );
            ensure!(
                tw.shape == vec![rows, cols],
                "INK-ROT overlay {name}: [{rows}, {cols}] vs the served {:?}",
                tw.shape
            );
            let co = t[format!("codes_{form}")].as_u64().context("codes")?;
            let cb = read(co, rows * cols)?;
            ensure!(
                Some(hex::encode(Sha256::digest(&cb)).as_str())
                    == t[format!("codes_{form}_sha256")].as_str(),
                "INK-ROT overlay {name}: codes sha256"
            );
            let sl = if form == "b" {
                rows * cols / 32 * 2
            } else {
                rows * 4
            };
            let so = t[format!("scales_{form}")].as_u64().context("scales")?;
            let sb = read(so, sl)?;
            ensure!(
                Some(hex::encode(Sha256::digest(&sb)).as_str())
                    == t[format!("scales_{form}_sha256")].as_str(),
                "INK-ROT overlay {name}: scales sha256"
            );
            let (ca, sa) = (c.up(&cb)?, c.up(&sb)?);
            ensure!(
                ca % 16 == 0 && sa % 16 == 0,
                "INK-ROT overlay {name}: unaligned upload"
            );
            bytes += cb.len() as u64 + sb.len() as u64;
            c.rot_map.push((tw.addr, ca, sa));
        }
    }
    println!(
        "INKROT boot rank{rank}: overlay {} (rot {tag}, form {form}): {} records, {:.1} MiB, signs {:?}",
        dir.display(),
        c.rot_map.len(),
        bytes as f64 / 1_048_576.0,
        c.rot_sg.iter().map(|e| e.0).collect::<Vec<_>>()
    );
    Ok(())
}

/// INK-ROT: the requantized overlay's format (`tools/pack/build_inkrot_overlay.py`).
pub const INKROT_FORMAT: &str = "inkrot-overlay/1";

/// INK-NUM: the end line (variant attention launches / per-row trunk GEMMs / per-row quantizer launches).
fn num_line(c: &Card<'_, '_>, f: &InkFlags, tag: &str, rank: u32) {
    if c.num != InkNum::default() {
        println!(
            "INKNUM {tag} rank{rank}: --ink-num {:?}: attention launches {} / i8r GEMMs {} / q8r launches {} / overlay GEMMs {} / overlay misses {}",
            f.ink_num, c.num_n[0], c.num_n[1], c.num_n[2], c.num_n[3], c.num_n[4]
        );
    }
}

/// INK60: the flag's bits, its boot line and (when on) the MXFP8 fold's range counter (one word,
/// zeroed once; every `ink60_f16_mx_*` launch adds the blocks it could not fold exactly).
fn p60_setup(c: &mut Card<'_, '_>, f: &InkFlags) -> anyhow::Result<()> {
    c.p60 = ink60_bits(&f.ink60)?;
    if c.p60 != 0 && c.p60_cnt == 0 {
        c.p60_cnt = c.alloc_zero(256)?;
        println!(
            "INK60 boot: --ink-p60 {:?} = 0x{:x} (the f16 scale-folded MoE prefill GEMM, a NUMERICS arm; \
             `none` = the default and the control)",
            f.ink60, c.p60
        );
    }
    Ok(())
}

/// INK60: the end line (f16 launches by record kind + the MXFP8 fold's out-of-range blocks, which
/// must be 0: a non-zero count means a block was folded inexactly and the run is not the arm's law).
fn p60_line(c: &Card<'_, '_>, f: &InkFlags, tag: &str, rank: u32) -> anyhow::Result<()> {
    if c.p60 == 0 {
        return Ok(());
    }
    c.hip.sync_stream(&c.stream)?;
    let w = c.read(c.p60_cnt, 4)?;
    let bad = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
    println!(
        "INK60 {tag} rank{rank}: p60 {:?}: f16 nvfp4 launches {} / mxfp8 launches {} / mxfp8 blocks out of the \
         f16 range {bad}{}",
        f.ink60,
        c.p60_n[0],
        c.p60_n[1],
        if bad == 0 { "" } else { " -- INEXACT FOLD: this run is void" }
    );
    ensure!(
        bad == 0,
        "INK60: {bad} MXFP8 blocks outside the exact f16 fold range"
    );
    Ok(())
}

/// INK61 `--ink-p61` letters (hip/ink_p61.hip), each byte-equal to the body it replaces.
/// `a` = the MXFP8 expert GEMMs (layers 20..23) of a sorted prefill visit on INK37's 64-row tile
/// (`ink61_mx8_tm4_n2_g*`, 64 x 256 a workgroup; byte-equal to `ink_mx8_w8a8_g*` per row);
/// `b` = the prefill router + the MoE cells' act quant in one launch (`ink61_route_q8_e128_r4` ==
/// `ink37_post_norm_route_e128_r4` + `ink_act_quant_rows` byte for byte).
pub const P61_MX8: u32 = 1;
pub const P61_RQ8: u32 = 2;
/// INK61: the MXFP8 64-row body's columns a workgroup.
pub const P61_MX8_BN: u64 = 256;

/// INK61: `--ink-p61` -> item bits (`none` / empty = 0, the control): letters `a` / `b` (a run of
/// letters, comma separated or not), `all` = every letter.
pub fn ink61_bits(v: &str) -> anyhow::Result<u32> {
    let mut b = 0;
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        if it == "all" {
            b |= P61_MX8 | P61_RQ8;
            continue;
        }
        for ch in it.chars() {
            b |= match ch {
                'a' => P61_MX8,
                'b' => P61_RQ8,
                o => anyhow::bail!(
                    "--ink-p61 {it:?} ({o:?}): letters a (MXFP8 64-row tile) | b (router + act quant) | all | none (the control)"
                ),
            };
        }
    }
    Ok(b)
}

/// INK61: the flag's bits + the boot line (the control named).
fn p61_setup(c: &mut Card<'_, '_>, f: &InkFlags) -> anyhow::Result<()> {
    c.p61 = ink61_bits(&f.ink61)?;
    println!(
        "INK61 boot: --ink-p61 {:?} = 0x{:x} (byte-equal prefill stack: a = MXFP8 64-row tile, b = router + act \
         quant; the default `ab` since INK61, `{}` = the shipped bodies)",
        f.ink61,
        c.p61,
        crate::inkling2::INK61_CONTROL
    );
    Ok(())
}

/// INK61: the end line (launches by letter).
fn p61_line(c: &Card<'_, '_>, f: &InkFlags, tag: &str, rank: u32) {
    if c.p61 != 0 {
        println!(
            "INK61 {tag} rank{rank}: p61 {:?} (0x{:x}): a mxfp8 64-row visits {} / b fused router + quant {}",
            f.ink61, c.p61, c.p61_n[0], c.p61_n[1]
        );
    }
}

/// INK62 `--ink-p62` letters (hip/ink_p62.hip): schedules of the NVFP4 MoE prefill GEMM, each byte-equal
/// per row to FN153's `fn153_w4a8b_pf_tm4_g*` (INK37's `moe` cell) wherever that 64-row tile fires:
/// `p` = the parent's 64 x 128 tile, the next slab prefetched into registers; `w` = 64 x 256 (a wave = 4
/// row x 2 column fragments); `t` = 128 x 128 on the route sort's 128-row tables (INK37's `moe8` sort).
/// One body runs a visit: the first of w, t, p that is set (w = the twin's fastest at the 2,048-row chunk).
pub const P62_P: u32 = 1;
pub const P62_W: u32 = 2;
pub const P62_T: u32 = 4;

/// INK62: `--ink-p62` -> item bits (`none` / empty = 0, the control): letters p / w / t (comma
/// separated or not), `all` = every letter.
pub fn ink62_bits(v: &str) -> anyhow::Result<u32> {
    let mut b = 0;
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        if it == "all" {
            b |= P62_P | P62_W | P62_T;
            continue;
        }
        for ch in it.chars() {
            b |= match ch {
                'p' => P62_P,
                'w' => P62_W,
                't' => P62_T,
                o => anyhow::bail!(
                    "--ink-p62 {it:?} ({o:?}): letters p (prefetched slab) | w (64 x 256) | t (128 x 128) | all | none (the control)"
                ),
            };
        }
    }
    Ok(b)
}

/// INK62: the body a sorted NVFP4 prefill visit runs under `bits` (the first of w, t, p set):
/// (gate_up symbol, down symbol, columns a workgroup, tile rows, letter index).
pub fn p62_body(bits: u32) -> Option<(&'static str, &'static str, u64, u64, usize)> {
    if bits & P62_W != 0 {
        Some(("ink62_nv_w_g1", "ink62_nv_w_g0", 256, 64, 1))
    } else if bits & P62_T != 0 {
        Some(("ink62_nv_t_g1", "ink62_nv_t_g0", 128, 128, 2))
    } else if bits & P62_P != 0 {
        Some(("ink62_nv_p_g1", "ink62_nv_p_g0", 128, 64, 0))
    } else {
        None
    }
}

/// INK62: the flag's bits + the boot line (the control named).
fn p62_setup(c: &mut Card<'_, '_>, f: &InkFlags) -> anyhow::Result<()> {
    c.p62 = ink62_bits(&f.ink62)?;
    c.p62_routes = f.ink_p62_routes;
    println!(
        "INK62 boot: --ink-p62 {:?} = 0x{:x} (byte-equal NVFP4 MoE prefill GEMM schedules: p = prefetched slab, w = \
         64 x 256, t = 128 x 128; the default `w` since INK62, `{}` = FN153's tile){}",
        f.ink62,
        c.p62,
        crate::inkling2::INK62_CONTROL,
        if c.p62_routes { "; route census ON (a sync a visit)" } else { "" }
    );
    Ok(())
}

/// INK62: the end line (visits by letter) + the route census file.
fn p62_line(c: &Card<'_, '_>, f: &InkFlags, tag: &str, rank: u32) -> anyhow::Result<()> {
    if c.p62 != 0 {
        println!(
            "INK62 {tag} rank{rank}: p62 {:?} (0x{:x}): nvfp4 visits p {} / w {} / t {}",
            f.ink62, c.p62, c.p62_n[0], c.p62_n[1], c.p62_n[2]
        );
    }
    if c.p62_routes {
        let v: Vec<Value> = c
            .routes62
            .iter()
            .map(|(t, rows)| json!({"t": t, "rows": rows}))
            .collect();
        let n = v.len();
        if let Some(d) = &f.ink_out {
            std::fs::write(
                d.join(format!("routes62_{tag}_rank{rank}.json")),
                serde_json::to_vec(&json!({"visits": v}))?,
            )?;
        }
        println!("INK62 {tag} rank{rank}: route census {n} visits");
    }
    Ok(())
}

/// INK61: the boot line of the prefill reduce wire (`c16` the default since INK61, the rollback named;
/// a one-card boot has no exchange, so the wire is inert there).
fn p55_boot_line(f: &InkFlags, p55: &P55) {
    println!(
        "INK55 boot: --ink-p55 {:?} = {} (the prefill reduce wire; the default `c16` since INK61, `{}` = the \
         pulled f32 exchange; inert on one card)",
        f.ink55,
        p55.mode.map_or("off", |m| P55_SYM[m as usize]),
        crate::inkling2::INK55_CONTROL
    );
}

/// INK59: the boot line (the prefill trunk re-tiles; `all` the default since INK59, the rollback named).
fn p58_boot_line(f: &InkFlags, p58: u32) {
    println!(
        "INK58 boot: --ink-p58 {:?} = 0x{p58:x} (byte-equal prefill trunk re-tiles; the default `all` since INK59, \
         `{}` = the shipped bodies)",
        f.ink58,
        crate::inkling2::INK58_CONTROL
    );
}

/// INKP30R: the boot line (INK30's latency twins; `p30` in the default fuse set since INKP30R, the rollback named).
fn p30_boot_line(f: &InkFlags, fuse: u32) {
    println!(
        "INKP30R boot: --ink-fuse {:?} p30 {} (INK30's DPP / permlanex16 twins, byte-equal; the default since INKP30R, \
         `{}` = the shipped parents)",
        f.ink_fuse,
        if fuse & FUSE_P30 != 0 { "ON" } else { "off" },
        crate::inkling2::INKP30R_CONTROL
    );
    println!(
        "INKL1 boot: --ink-fuse {:?} l1 {} (the NVFP4 MoE back half in two launches, byte-equal; the default since INKL1, \
         `{}` = the rollback, the four-launch chain)",
        f.ink_fuse,
        if fuse & FUSE_L1 != 0 { "ON" } else { "off" },
        crate::inkling2::INKL1_CONTROL
    );
    println!(
        "FNMQFLAT boot: --ink-fuse {:?} mq {} (the INKL1 back half on GLOBAL weight addressing, byte-equal; the default \
         since FN-MQFLAT, `{}` = the rollback, the shipped ink_l1)",
        f.ink_fuse,
        if fuse & FUSE_MQ != 0 { "ON" } else { "off" },
        crate::inkling2::INKMQ_CONTROL
    );
}

/// INK-GEMV: the branchless twin of a shipped 64-wide 8-bit trunk GEMV (same signature, byte-equal), if any.
fn gv_twin(sym: &str) -> Option<&'static str> {
    match sym {
        "ink_gemv_f32_w8" => Some("ink_gv_f32_w8"),
        "ink_gemv_gate_f32_w8" => Some("ink_gv_gate_f32_w8"),
        "ink_gemv_gate_push_w8" => Some("ink_gv_gate_push_w8"),
        "ink_gemv3_f32_w8" => Some("ink_gv3_f32_w8"),
        _ => None,
    }
}

/// INK-GEMV: the boot line (in the default since INK-S2; `INKS2_CONTROL` = the rollback).
fn gv_boot_line(f: &InkFlags, fuse: u32) {
    println!(
        "INKGV boot: --ink-fuse {:?} gv {} (the 8-bit trunk GEMVs, branchless staging + counted waits, byte-equal; \
         the default since INK-S2, `{}` = the rollback; without `gv` = the shipped ink_w8 bodies)",
        f.ink_fuse,
        if fuse & FUSE_GV != 0 { "ON" } else { "off" },
        crate::inkling2::INKS2_CONTROL
    );
}

/// INK-GEMV: the end line (twin launches; the 16-wide parents while `gv` is set = the which-path counter).
fn gv_line(c: &Card<'_, '_>, tag: &str, rank: u32) {
    if c.fuse & FUSE_GV != 0 {
        println!(
            "INKGV {tag} rank{rank}: gv twin launches {} / 16-wide parents stood down {}",
            c.gv_n[0], c.gv_n[1]
        );
    }
}

/// INK-GEMV2: the split-walk twin of a shipped 64-wide 8-bit trunk GEMV (same signature, byte-equal), if any.
fn g2_twin(sym: &str) -> Option<&'static str> {
    match sym {
        "ink_gemv_f32_w8" | "ink_gv_f32_w8" => Some("ink_g2_f32_w8"),
        "ink_gemv_gate_f32_w8" | "ink_gv_gate_f32_w8" => Some("ink_g2_gate_f32_w8"),
        "ink_gemv_gate_push_w8" | "ink_gv_gate_push_w8" => Some("ink_g2_gate_push_w8"),
        "ink_gemv3_f32_w8" | "ink_gv3_f32_w8" => Some("ink_g2v3_f32_w8"),
        _ => None,
    }
}

/// INK-GEMV2: the boot line (in the default since INK-S2; `INKS2_CONTROL` = the rollback).
fn g2_boot_line(f: &InkFlags, fuse: u32) {
    println!(
        "INKG2 boot: --ink-fuse {:?} g2 {} (the 8-bit trunk GEMVs, each column's row chains on separate lane groups, \
         byte-equal; the default since INK-S2, `{}` = the rollback; without `g2` = the shipped ink_w8 bodies (or gv's))",
        f.ink_fuse,
        if fuse & FUSE_G2 != 0 { "ON" } else { "off" },
        crate::inkling2::INKS2_CONTROL
    );
}

/// INK-MSG: the fused message gate runs above this many rows (the prefill path; decode / verify keep the chain).
/// INK-MSG2: 32 -> 127 (fuse at >= 128 rows): at 33..127 rows the 16-row tile runs only 3..8 workgroups and the
/// fused gate lost to the chain (`INK16 prefill p50` rows [64, 128) +2.7 ms a chunk, BetterBench TTFT p50 +2.75 ms).
pub const MG_MIN_ROWS: u64 = 127;

/// INK-MSG: the boot line (in the default since INK-MSG2; `INKMSG_CONTROL` = the rollback).
fn mg_boot_line(f: &InkFlags, fuse: u32) {
    println!(
        "INKMSG boot: --ink-fuse {:?} mg {} (the prefill message gate in one launch a gate above {MG_MIN_ROWS} rows \
         (INK-MSG2 floor; <= {MG_MIN_ROWS} rows keep the chain), `ink_mg_t16_n768`, byte-equal to norm2 -> bws_s6 -> \
         msg_out_r8; the default since INK-MSG2, `{}` = the rollback, the 3-launch chain)",
        f.ink_fuse,
        if fuse & FUSE_MG != 0 { "ON" } else { "off" },
        crate::inkling2::INKMSG_CONTROL
    );
}

/// INK-MSG: the end line (fused launches / chain gates at <= MG_MIN_ROWS rows while `mg` is set).
fn mg_line(c: &Card<'_, '_>, tag: &str, rank: u32) {
    if c.fuse & FUSE_MG != 0 {
        println!(
            "INKMSG {tag} rank{rank}: mg fused launches {} / chain gates at <= {MG_MIN_ROWS} rows {}",
            c.mg_n[0], c.mg_n[1]
        );
    }
}

/// INK-FAR: the boot line (the default since INK-FRFLIP; `INKFAR_CONTROL` = `ink_fa35_wm128` = the rollback).
fn fr_boot_line(f: &InkFlags, fuse: u32) {
    println!(
        "INKFAR boot: --ink-fuse {:?} fr {} (the prefill attention's wm128 launches on `ink_far_db128`, the restage: \
         LDS-only barriers, double-buffered K / V^T, LEAN, mask-free interior tiles, raw v_exp; byte-equal to \
         `ink_fa35_wm128`; the default since INK-FRFLIP, `{}` = the rollback)",
        f.ink_fuse,
        if fuse & FUSE_FR != 0 { "ON" } else { "off" },
        crate::inkling2::INKFAR_CONTROL,
    );
}

/// INK-FAR: the end line (restaged launches / wm128-form launches INK55's key split or INK-NUM took while `fr` was set).
fn fr_line(c: &Card<'_, '_>, tag: &str, rank: u32) {
    if c.fuse & FUSE_FR != 0 {
        println!(
            "INKFAR {tag} rank{rank}: fr launches {} / wm128-form launches on ks55 or ink-num {}",
            c.fr_n[0], c.fr_n[1]
        );
    }
    // INK-DET: the in-place conv-state copies (every cached chunk of > 8 rows past position 0)
    println!("INKDET {tag} rank{rank}: conv-state copies {}", c.det_n);
}

/// DMA-WIRE: the boot line.
fn dw_boot_line(f: &InkFlags, fuse: u32) {
    println!(
        "DMAWIRE boot: --ink-fuse {:?} dw {} (the TP2 prefill reduces of >= {DW_MIN_ROWS} rows on the pulled SDMA wire \
         in two row slabs, `ink_dw_round` + `ink_dw_sconv`, byte-equal to ink_xw55_c16; eager only, decode keeps xw55; \
         the default since DMA-WIRE2, `{}` = the rollback)",
        f.ink_fuse,
        if fuse & FUSE_DW != 0 { "ON" } else { "off" },
        crate::inkling2::DMAWIRE_CONTROL,
    );
}

/// DMA-WIRE2: a one-card Card has no peer and no reduce: `dw` stands down there, loudly (never FATAL).
fn dw_one_card_line(fuse: u32) {
    if fuse & FUSE_WV != 0 {
        println!("INKWAVE STAND DOWN: one card (no peer, no wire): `wv` is inert on this plane");
    }
    if fuse & FUSE_DW != 0 {
        println!(
            "DMAWIRE STAND DOWN: one card (no peer, no TP2 reduce): `dw` is inert on this plane; the wire is \
             TP2-only"
        );
    }
}

/// DMA-WIRE2: why a two-card boot with `dw` set runs without the wire (None = it runs it).
fn dw_stand_down(p55_mode: Option<u8>, p36: u32, dev: bool) -> Option<&'static str> {
    if !dev {
        Some("--ink-reduce gemm (no P2P reduce)")
    } else if p55_mode != Some(3) {
        Some("--ink-p55 is not c16 (the wire's byte law is the c16 wire's)")
    } else if p36 & P36_OV != 0 {
        Some("--ink-p36 ov (one reduce stream a rank)")
    } else {
        None
    }
}

/// DMA-WIRE: the end line (wire calls, slabs, MiB, stand-downs while `dw` is set).
fn dw_line(c: &Card<'_, '_>, tag: &str, rank: u32) {
    if c.fuse & FUSE_WV != 0 {
        println!(
            "INKWAVE {tag} rank{rank}: arena {}, pairs {} / chunk pairs run sequentially by rule {} / visits split {}",
            if c.pass2.cap != 0 { "live" } else { "ABSENT" },
            c.wv_n[0],
            c.wv_n[1],
            c.wv_n[2]
        );
    }
    if c.fuse & FUSE_DW != 0 {
        let st = c.dw.as_ref().map(|w| w.stats).unwrap_or_default();
        println!(
            "DMAWIRE {tag} rank{rank}: wire {} calls {} / slabs {} / {} MiB, stood down {} (wire {}); host issue ms \
             send {:.1} ready {:.1} wait {:.1} finish {:.1}",
            if c.dw.is_some() { "live" } else { "ABSENT" },
            c.dw_n[0],
            st.slabs,
            st.bytes >> 20,
            c.dw_n[1],
            st.calls,
            c.dw_ns[0] as f64 / 1e6,
            c.dw_ns[1] as f64 / 1e6,
            c.dw_ns[2] as f64 / 1e6,
            c.dw_ns[3] as f64 / 1e6
        );
    }
}

/// INK-GEMV2: the end line (twin launches; the 16-wide parents while `g2` is set = the which-path counter).
fn g2_line(c: &Card<'_, '_>, tag: &str, rank: u32) {
    if c.fuse & FUSE_G2 != 0 {
        println!(
            "INKG2 {tag} rank{rank}: g2 twin launches {} / 16-wide parents stood down {}",
            c.g2_n[0], c.g2_n[1]
        );
    }
}

/// INK-L2: the boot line (in the default since INK-S2; `INKS2_CONTROL` = the rollback).
fn l2_boot_line(f: &InkFlags, fuse: u32) {
    println!(
        "INKL2 boot: --ink-fuse {:?} l2 {}{} (the decode visit's MoE scratch outside the zeroed region, byte-equal; \
         the default since INK-S2, `{}` = the rollback; without `l2` = every visit take in the zeroed region)",
        f.ink_fuse,
        if fuse & FUSE_L2 != 0 { "ON" } else { "off" },
        if fuse & FUSE_L2P != 0 { " POISON (l2p)" } else { "" },
        crate::inkling2::INKS2_CONTROL
    );
}

/// INK-L2: the end line (scratch takes; the stood-down takes while `l2` is set = the which-path counter).
fn l2_line(c: &Card<'_, '_>, tag: &str, rank: u32) {
    if c.fuse & FUSE_L2 != 0 {
        println!(
            "INKL2 {tag} rank{rank}: l2 scratch takes {} / stood down {} / poison fills {} / slab high {} KiB / \
             over-floor {} / fallback resets {} / re-captures {} / fallback in kept graphs {} / floors (rows: KiB) {:?}",
            c.l2_n[0],
            c.l2_n[1],
            c.l2_n[2],
            c.scr.high >> 10,
            c.l2_over,
            c.l2_fb[0],
            c.l2_fb[1],
            c.l2_fb[2],
            c.l2_floor.iter().map(|(t, f)| (*t, f >> 10)).collect::<Vec<_>>()
        );
    }
}

/// INK-L2b the capture-twice law: run a capture `f` (begin .. end + instantiate); when any reset inside it took the
/// fallback floor (its rows' floor not yet learned), drop that graph and capture once more -- the first emission
/// committed its rows' floor (`l2_end`), so the kept graph resets at the learned floor. Both ranks decide alike (the
/// floors' keys follow the same runs on both). Fallback resets left in the kept graph count `l2_fb[2]`.
pub(crate) fn l2_cap<T>(
    c: &mut Card<'_, '_>,
    mut f: impl FnMut(&mut Card<'_, '_>) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let fb0 = c.l2_fb[0];
    let r = f(c)?;
    if c.fuse & FUSE_L2 == 0 || c.l2_fb[0] == fb0 {
        return Ok(r);
    }
    drop(r);
    c.l2_fb[1] += 1;
    let fb1 = c.l2_fb[0];
    let r = f(c)?;
    c.l2_fb[2] += c.l2_fb[0] - fb1;
    Ok(r)
}

/// INKL1: the end line (the fused launches; the chain visits while `l1` is set = the which-path counter).
fn l1_line(c: &Card<'_, '_>, tag: &str, rank: u32) {
    if c.fuse & FUSE_L1 != 0 {
        println!(
            "INKL1 {tag} rank{rank}: l1 fused gate_up {} / fused down {} / chain visits {}",
            c.l1_n[0], c.l1_n[1], c.l1_n[2]
        );
    }
}

/// INK55: the end line (the reduces on the wire / stood down past the window).
fn p55_line(c: &Card<'_, '_>, f: &InkFlags, tag: &str, rank: u32) {
    if c.p55 != P55_OFF {
        println!(
            "INK55 {tag} rank{rank}: p55 {:?} ({:?}): wire reduces {} / stood down {} / key-split attention {}",
            f.ink55, c.p55, c.p55_n[0], c.p55_n[1], c.p55_n[2]
        );
    }
}

/// INK49: the drafter's minimum segment (keys; <= its 4,224-score plane).
pub const P49_DR_SEG: u64 = 2048;
/// INK49: the drafter's score plane (`DR_MAXS`): a segment holds at most this many keys.
pub const P49_DR_MAXS: u64 = 4224;
/// INK49: the partials' row (128 accumulators + max + sum, padded).
pub const P49_LD: u64 = 132;

pub fn ink49_bits(v: &str) -> anyhow::Result<P49> {
    let mut p = P49_OFF;
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        let num = |o: &str| -> anyhow::Result<u64> {
            o[1..]
                .parse()
                .ok()
                .filter(|&n: &u64| n > 0)
                .with_context(|| format!("--ink-p49 {o:?}: {}<N>, N > 0", &o[..1]))
        };
        match it {
            "ks" => (p.tgt, p.dr) = (true, true),
            "kt" => p.tgt = true,
            "kd" => p.dr = true,
            "rv" | "rv1" => p.rv = 1,
            "rv3" => p.rv = 3,
            "rv4" => p.rv = 4,
            o if o.starts_with('t') => p.thresh = num(o)?,
            o if o.starts_with('w') => p.wg = num(o)?,
            o if o.starts_with('g') => {
                p.segmin = num(o)?;
                ensure!(
                    p.segmin % 256 == 0,
                    "--ink-p49 {o:?}: g<N>, N a multiple of 256"
                );
            }
            o => anyhow::bail!(
                "--ink-p49 item {o:?}: ks | kt | kd | rv | rv1 | rv3 | rv4 | t<N> | w<N> | g<N> | none"
            ),
        }
    }
    ensure!(
        p.rv == 0 || p.tgt,
        "--ink-p49 {v:?}: rv / rv1 / rv3 (INK54's row-shared verify body) needs the target split (ks | kt)"
    );
    Ok(p)
}

/// INK49: the target's segment cap (the grid's z) over at most `keys` keys a row: the workgroup goal
/// over ONE row's heads (never the launch's row count: a row's segments -- its summation order --
/// must not depend on how many rows ride the launch, or a T-row verify row differs from the same
/// row decoded alone and the MTP law breaks; measured h5/h6), never past `keys / segmin` segments,
/// at most 64. 1 = the parent kernel (byte-equal).
#[must_use]
pub fn ks49_smax(p: &P49, heads: u64, keys: u64) -> u64 {
    if !p.tgt || keys <= p.thresh {
        return 1;
    }
    p.wg.div_ceil(heads.max(1))
        .min(keys.div_ceil(p.segmin))
        .clamp(1, 64)
}

/// INK49: the drafter's segment cap for a context of `cap` rows (+ the 8 block keys): enough
/// segments that none holds more than the score plane, at least `cap / P49_DR_SEG`.
#[must_use]
pub fn ks49_dr_smax(p: &P49, cap: u64) -> u64 {
    if !p.dr {
        return 1;
    }
    (cap + 8)
        .div_ceil(P49_DR_SEG)
        .max((cap + 8).div_ceil(P49_DR_MAXS))
        .clamp(2, 128)
}

/// INK54 `--ink-p54`: `il<N>` = N decode-only steps after a chunk beside decoders (the serve plane's
/// scheduler), `wk` = a wake store into the peer before each decode push (attention + MoE), `wke` =
/// the MoE site's wake one launch earlier (before the down GEMM). Default `none` = the control.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct P54 {
    pub yield_steps: u32,
    pub wake: bool,
    pub wake_early: bool,
}

pub fn ink54_bits(v: &str) -> anyhow::Result<P54> {
    let mut p = P54::default();
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        match it {
            "wk" => p.wake = true,
            "wke" => (p.wake, p.wake_early) = (true, true),
            o => match o.strip_prefix("il").map(str::parse::<u32>) {
                Some(Ok(n)) if (1..=256).contains(&n) => p.yield_steps = n,
                _ => anyhow::bail!("--ink-p54 item {o:?}: il<N> (N 1..=256) | wk | wke | none"),
            },
        }
    }
    Ok(p)
}

/// INK54: the row-shared verify body's symbol and grid y (`rv` 1 = one query head a workgroup,
/// 3 = the KV head's three query heads, GQA 3 at TP 1 and TP 2; 4 = one query head, runs of <= 4 rows).
#[must_use]
pub fn ks54_launch(rv: u8, heads: u64, kv: u64) -> (&'static str, u64) {
    if rv == 3 && kv > 0 && heads == 3 * kv {
        ("ink_ks54_rv3", kv)
    } else if rv == 4 {
        ("ink_ks54_rv1r4", heads)
    } else {
        ("ink_ks54_rv1", heads)
    }
}

/// INK49: the split law's host twin (`ks_split` in `hip/ink_ks49.hip`): (segments, keys a segment)
/// for `n` keys.
#[cfg(test)]
#[must_use]
pub fn ks49_split(n: u64, smax: u64, thresh: u64, segmin: u64, tile: u64, cap: u64) -> (u64, u64) {
    if n <= thresh || smax <= 1 {
        return (1, n);
    }
    let s = smax.min(n.div_ceil(segmin));
    let seg = (n.div_ceil(s).div_ceil(tile) * tile).min(cap);
    (n.div_ceil(seg), seg)
}

/// INK37 `moe`: the pf tile's rows for a `t`-row chunk (None = the INK29 cells).
pub fn p37_rows(bits: u32, t: u64) -> Option<u64> {
    let mean = t * 8 / 64;
    if bits & P37_MOE8 != 0 && mean >= MT64_MIN {
        Some(if mean >= P37_TM8_MIN { 128 } else { 64 })
    } else if bits & P37_MOE != 0 && mean >= MT64_MIN {
        Some(64)
    } else {
        None
    }
}

pub fn ink29_bits(v: &str) -> anyhow::Result<u32> {
    let mut b = 0;
    for it in v
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "none")
    {
        b |= match it {
            "kx" => P29_KX,
            "rs" => P29_RS,
            "fq" => P29_FQ,
            "ls" => P29_LS,
            "b16" => P29_B16,
            "bw" => P29_BW,
            "i8in" => P29_I8IN,
            "i8o" => P29_I8O,
            "mt" => P29_MT,
            "mz" => P29_MZ,
            "mzb" => P29_MZB,
            o => {
                anyhow::bail!(
                    "--ink-p29 item {o:?}: kx | rs | fq | mt | mz | mzb | ls | b16 | bw | i8in | i8o"
                )
            }
        };
    }
    ensure!(
        b & (P29_LS | P29_B16) != (P29_LS | P29_B16),
        "--ink-p29: ls and b16 are two quant laws; pick one"
    );
    ensure!(
        b & (P29_I8IN | P29_I8O) != (P29_I8IN | P29_I8O),
        "--ink-p29: i8in and i8o are two subsets; pick one"
    );
    Ok(b)
}

/// INK29 `kx`: the K-slice count of the byte-equal iu8 GEMM at an `[m, ., k]` shape, or `None` =
/// INK25's body. Slices only pay where the chunk is latency-bound (few m-tiles); the LDS holds
/// 48 stored blocks ((G - ceil(G / S)) x 4, G = k / 128).
pub fn kx_slices(m: u64, n: u64, k: u64) -> Option<u64> {
    // the twin (INK29 h1, IC-cold): the slices win only where the n-tiles are few (k / v / r /
    // sink); q / gate / o (N >= 1,536) already fill the card and lose at every M
    let max_m = match n {
        ..=32 => 1024,
        33..=192 => 256,
        193..=512 => 64,
        _ => 0,
    };
    if k % 128 != 0 || m > max_m {
        return None;
    }
    let g = k / 128;
    [3u64, 2]
        .into_iter()
        .find(|&s| (g - g.div_ceil(s)) * 4 <= 48 && g >= s)
}

/// INK29 `bw`: the bf16 WMMA GEMM's slice count (a law of K alone: 768 k a slice).
pub fn bw_slices(k: u64) -> Option<u64> {
    (k % 768 == 0 && matches!(k / 768, 1..=3 | 6)).then_some(k / 768)
}

/// INK16: the column-lane cell (rows a lane RM, columns a lane RN) for an `[m, n]` prefill GEMM,
/// or `None` = INK15's `ink_pf` tile. The table is the card-1 twin's IC-cold timing
/// (`tools/capture/ink16/ink16_twin.py`, INK16 h3: every cell below beat the pf tile at M 9..256
/// for N 32 / 192 / 512 / 1,536 / 2,304; above 256 rows the pf tile is kept, unmeasured).
pub fn cl_pick(m: u64, n: u64) -> Option<(u64, u64)> {
    if !(9..=256).contains(&m) {
        return None;
    }
    Some(if n <= 32 {
        (1, 1)
    } else if n <= 192 {
        match m {
            ..=26 => (1, 1),
            27..=52 => (2, 1),
            53..=160 => (2, 2),
            _ => (4, 2),
        }
    } else if n <= 512 {
        match m {
            ..=12 => (1, 1),
            13..=26 => (2, 1),
            27..=52 => (2, 2),
            _ => (4, 2),
        }
    } else {
        (4, 2)
    })
}

/// INK15: the `ink_pf` tile (rows, columns) for an `[m, n]` output: the largest of 64x64, 32x64,
/// 32x32, 16x64, 16x32 whose rows fit `m` (16 always fits) and whose grid has >= 128 workgroups
/// (two a CU), else the smallest-row tile at 16x32.
pub fn pf_tile(m: u64, n: u64) -> (u64, u64) {
    const TILES: [(u64, u64); 5] = [(64, 64), (32, 64), (32, 32), (16, 64), (16, 32)];
    for &(tm, tn) in &TILES {
        if tm > 16 && m < tm * 3 / 4 {
            continue;
        }
        if m.div_ceil(tm) * n.div_ceil(tn) >= 128 {
            return (tm, tn);
        }
    }
    (16, 32)
}

pub fn fuse_bits(v: &str) -> anyhow::Result<u32> {
    let mut b = 0;
    for t in v.split(',') {
        b |= match t {
            "off" => 0,
            "x" => FUSE_X,
            "route" => FUSE_ROUTE,
            "gemv" => FUSE_GEMV,
            "msg" => FUSE_MSG,
            "all" => FUSE_ALL10,
            "mdep" => FUSE_MDEP,
            "qkv" => FUSE_QKV,
            "kvc" => FUSE_KVC,
            "all11" => FUSE_ALL11,
            "all17" => FUSE_ALL17,
            "vt" => FUSE_VT,
            "rt" => FUSE_RT,
            "g16" => FUSE_G16,
            "xl" => FUSE_XL,
            "cl8" => FUSE_CL8,
            "r1" => FUSE_R1,
            "xs2" => FUSE_XS2,
            "p30" => FUSE_P30,
            "wt" => FUSE_WT,
            "l1" => FUSE_L1,
            "gv" => FUSE_GV,
            "l2" => FUSE_L2,
            "l2p" => FUSE_L2P,
            "g2" => FUSE_G2,
            "mq" => FUSE_MQ,
            "mg" => FUSE_MG,
            "dw" => FUSE_DW,
            "wv" => FUSE_WV,
            "fr" => FUSE_FR,
            o => bail!(
                "--ink-fuse {o:?}: off (INK9's chain, the control) | a list of x, route, gemv, msg, \
                 mdep, qkv, kvc, vt, rt, g16, xl, cl8, r1, xs2, p30, wt, l1, gv, l2, l2p, g2, mq, mg, dw, wv, fr | all (INK10's set) | all11 | all17"
            ),
        };
    }
    ensure!(
        b & FUSE_MQ == 0 || b & FUSE_L1 != 0,
        "--ink-fuse mq needs l1 (it swaps l1's fused back half)"
    );
    ensure!(
        b & FUSE_L2P == 0 || b & FUSE_L2 != 0,
        "--ink-fuse l2p needs l2 (the scratch it poisons)"
    );
    ensure!(
        b & FUSE_VT == 0 || b & FUSE_X != 0,
        "--ink-fuse vt needs x (the fused decode form)"
    );
    ensure!(
        b & FUSE_RT == 0 || b & FUSE_ROUTE != 0,
        "--ink-fuse rt needs route (the fused route)"
    );
    ensure!(
        b & FUSE_XS2 == 0 || b & FUSE_X != 0,
        "--ink-fuse xs2 needs x (the fused decode form)"
    );
    ensure!(
        b & FUSE_WT == 0 || b & FUSE_P30 != 0,
        "--ink-fuse wt needs p30 (the stamped twins)"
    );
    ensure!(
        b & FUSE_R1 == 0 || b & FUSE_ROUTE != 0,
        "--ink-fuse r1 needs route (the fused route)"
    );
    ensure!(
        b & FUSE_XL == 0 || b & FUSE_X != 0,
        "--ink-fuse xl needs x (the fused decode form)"
    );
    ensure!(
        b & FUSE_G16 == 0 || b & FUSE_GEMV != 0,
        "--ink-fuse g16 needs gemv (the narrow tiles)"
    );
    ensure!(
        b & FUSE_KVC == 0 || b & FUSE_X != 0,
        "--ink-fuse kvc needs x (the fused decode form)"
    );
    Ok(b)
}

/// INK12: the drafter's target taps (`mtp_config.target_layer_ids` 5 / 23 / 41 / 48): the
/// partial ENTERING these visits; 48 = the normalized final hidden (read after the loop).
pub const TAP_VISITS: [usize; 3] = [5, 23, 41];

/// The visit schedule (`Inkling2Config::schedule`'s; `noloop` = one pass of the loop).
#[must_use]
pub fn schedule(noloop: bool) -> Vec<u32> {
    let npass = if noloop { 1 } else { NPASS };
    let mut s: Vec<u32> = (0..CS).collect();
    for _ in 0..npass {
        s.extend(CS..CE);
    }
    s.extend(CE..24);
    s
}

/// One explicit kernel argument (packed at the manifest's offsets, its size checked).
#[derive(Debug, Clone)]
pub enum A {
    /// A device address (0 = null).
    P(u64),
    I(i32),
    /// An 8-byte integer (`long`).
    L(i64),
    F(f32),
    /// A by-value struct.
    Blob(Vec<u8>),
}

fn pi(x: u64) -> A {
    A::I(i32::try_from(x).expect("an i32 argument"))
}

/// The function table + the symbol -> plugin map.
pub struct Kernels<'m> {
    table: FunctionTable<'m>,
    plugin_of: BTreeMap<String, String>,
    pub launches: u64,
}

impl<'m> Kernels<'m> {
    fn new(ps: &'m PluginSet, hip: &HipThread) -> anyhow::Result<Self> {
        let mut plugin_of = BTreeMap::new();
        for p in ps.plugins() {
            for k in &p.manifest.kernel {
                plugin_of.insert(k.name.clone(), p.facts.plugin.clone());
            }
        }
        Ok(Self {
            table: ps.functions(hip)?,
            plugin_of,
            launches: 0,
        })
    }

    /// The kernarg image of `sym` (the manifest's explicit args in order, each at its offset).
    pub fn pack(&self, sym: &str, args: &[A]) -> anyhow::Result<Vec<u8>> {
        let plugin = self
            .plugin_of
            .get(sym)
            .with_context(|| format!("{sym}: in none of {PLUGINS:?}"))?;
        let (_, d) = self.table.get(plugin, sym).context("table")?;
        let exp: Vec<_> = d
            .arg
            .iter()
            .filter(|a| !a.value_kind.starts_with("hidden"))
            .collect();
        ensure!(
            exp.len() == args.len(),
            "{sym}: {} explicit args declared, {} given",
            exp.len(),
            args.len()
        );
        let mut img = vec![0u8; d.kernarg_segment_size as usize];
        for (a, v) in exp.iter().zip(args) {
            let o = a.offset as usize;
            let b: Vec<u8> = match v {
                A::P(x) => x.to_le_bytes().to_vec(),
                A::I(x) => x.to_le_bytes().to_vec(),
                A::L(x) => x.to_le_bytes().to_vec(),
                A::F(x) => x.to_le_bytes().to_vec(),
                A::Blob(b) => b.clone(),
            };
            ensure!(
                b.len() == a.size as usize && o + b.len() <= img.len(),
                "{sym}: arg {:?} at {o} is {} B, given {} B ({v:?})",
                a.name,
                a.size,
                b.len()
            );
            img[o..o + b.len()].copy_from_slice(&b);
        }
        Ok(img)
    }
}

// ============================================================================================ pack

/// A device tensor: address, element size, shape (the record's, as the harness reshapes it).
#[derive(Debug, Clone)]
pub struct Tw {
    pub addr: u64,
    pub es: u64,
    pub shape: Vec<u64>,
    /// INK14: the 8-bit trunk record's bf16 scales `[N, K / 32]` (`addr` = the int8 codes
    /// `[N, K]`, `es` 1); 0 = a bf16 weight
    pub sc: u64,
}

impl Tw {
    fn rows(&self) -> u64 {
        self.shape[0]
    }
    /// Row `i` of a tensor viewed as `[*, cols]`.
    fn row(&self, i: u64, cols: u64) -> u64 {
        self.addr + i * cols * self.es
    }
}

struct Rec {
    file: String,
    offset: u64,
    length: u64,
    stride: u64,
    count: u64,
    sha256: String,
}

/// The pack's records + the checkpoint's shapes (host side).
struct PackReader {
    /// where the bytes live (INK41: the TP=2 pack under a one-card view; else the pack)
    dir: PathBuf,
    /// INK41: the one-card view's own directory (its index files); None for a TP=2 pack
    view: Option<PathBuf>,
    ckpt: PathBuf,
    man: Value,
    recs: [BTreeMap<String, Rec>; 3],
    shapes: BTreeMap<String, (String, Vec<u64>)>,
    files: std::cell::RefCell<BTreeMap<String, std::fs::File>>,
    /// INK14: the 8-bit trunk overlay (`--ink-trunk w8 | w8-head`); None = the bf16 trunk
    t8: Option<Trunk8>,
    /// Native `.fitq` container backing (`None` for legacy `ink1-pack/1` / `ink6-pack/1`).
    fitq: Option<std::sync::Arc<saber_mem::fitq::FitqFile>>,
    /// Tensor sharding map from `PackPlan::new(&cfg, ExpertForm::Native)` for native `.fitq`.
    fitq_splits: BTreeMap<String, saber_model::inkling2::pack_plan::Split>,
    /// When `fitq.is_some()` and `--ink-trunk w8|w8-head` is active: `Some(head_too)`.
    fitq_w8: Option<bool>,
}

/// INK14: the 8-bit dense trunk overlay (`ink14-trunk8/1`, `tools/pack/build_inkling2_pack.py
/// --trunk8`): per (tensor, rank) int8 codes `[rows, cols]` + bf16 scales `[rows, cols / 32]`,
/// each bound to the base pack's bf16 record by that record's sha256.
pub const TRUNK8_FORMAT: &str = "ink14-trunk8/1";

/// INK14: an 8-bit record as read: (int8 codes, bf16 scales, [rows, cols]).
type W8Record = (Vec<u8>, Vec<u8>, Vec<u64>);

struct T8Rec {
    file: String,
    rows: u64,
    cols: u64,
    codes_off: u64,
    scales_off: u64,
}

/// INK41: one 8-bit tensor of the one-card view -- its two rank records re-joined on `axis`
/// (0 = row halves, 1 = column halves row by row), the whole bytes' sha256s pinned.
struct T8Whole {
    axis: u32,
    parts: Vec<T8Rec>,
    codes_sha256: String,
    scales_sha256: String,
}

struct Trunk8 {
    dir: PathBuf,
    /// the head (`lm_head`) from the overlay too (`w8-head`)
    head: bool,
    /// a SUBSET overlay (the manifest's `partial`: a bisection arm) -- a tensor it does not carry
    /// stays bf16; a full overlay refuses a missing record
    partial: bool,
    recs: BTreeMap<(String, u32), T8Rec>,
    /// INK41: the one-card view's whole tensors (`trunk8.json`); empty for the TP=2 overlay
    whole: BTreeMap<String, T8Whole>,
}

impl Trunk8 {
    /// INK41: the one-card view's index (`<view>/trunk8.json`, `ink41-trunk8-view/1`) over the TP=2
    /// overlay's files in `<blobs>/<dir>`; every whole tensor bound to the view's whole dense
    /// record by its sha256 and the overlay manifest by its own.
    fn open_view(
        view: &Path,
        blobs: &Path,
        mode: &str,
        base: &BTreeMap<String, Rec>,
    ) -> anyhow::Result<Self> {
        let head = match mode {
            "w8" => false,
            "w8-head" => true,
            o => bail!("--ink-trunk {o:?}: bf16 (the control) | w8 | w8-head"),
        };
        let ip = view.join("trunk8.json");
        let man: Value = serde_json::from_str(
            &std::fs::read_to_string(&ip).with_context(|| ip.display().to_string())?,
        )?;
        ensure!(
            man["format"].as_str() == Some(crate::inkling2::TRUNK8_VIEW_FORMAT),
            "{}: format {:?}, this path reads {}",
            ip.display(),
            man["format"],
            crate::inkling2::TRUNK8_VIEW_FORMAT
        );
        let dir = blobs.join(man["dir"].as_str().unwrap_or("trunk8"));
        let raw = std::fs::read(dir.join("manifest.json"))
            .with_context(|| dir.join("manifest.json").display().to_string())?;
        let got = hex::encode(Sha256::digest(&raw));
        ensure!(
            man["overlay_manifest_sha256"].as_str() == Some(got.as_str()),
            "{}: the view pins the overlay manifest {} but {} is {got}",
            ip.display(),
            man["overlay_manifest_sha256"],
            dir.display()
        );
        let mut whole = BTreeMap::new();
        for t in man["tensors"].as_array().context("trunk8 view tensors")? {
            let name = t["tensor"].as_str().unwrap_or("").to_string();
            let src = t["src_sha256"].as_str().unwrap_or("");
            let b = base
                .get(&name)
                .with_context(|| format!("trunk8 view {name}: no whole dense record"))?;
            ensure!(
                src == b.sha256,
                "trunk8 view {name}: built from {src}, the view's dense record is {}",
                b.sha256
            );
            let u = |v: &Value, k: &str| v[k].as_u64().unwrap_or(0);
            let parts = t["parts"]
                .as_array()
                .context("trunk8 view parts")?
                .iter()
                .map(|x| T8Rec {
                    file: x["file"].as_str().unwrap_or("").to_string(),
                    rows: u(x, "rows"),
                    cols: u(x, "cols"),
                    codes_off: u(x, "codes_off"),
                    scales_off: u(x, "scales_off"),
                })
                .collect::<Vec<_>>();
            let axis = u32::try_from(u(t, "axis"))?;
            let (rows, cols) = (u(t, "rows"), u(t, "cols"));
            ensure!(
                parts.len() == 2
                    && axis < 2
                    && parts.iter().all(|x| x.cols % 32 == 0)
                    && if axis == 0 {
                        parts[0].cols == cols
                            && parts[1].cols == cols
                            && parts[0].rows + parts[1].rows == rows
                    } else {
                        parts[0].rows == rows
                            && parts[1].rows == rows
                            && parts[0].cols + parts[1].cols == cols
                    },
                "trunk8 view {name}: parts do not tile [{rows}, {cols}] on axis {axis}"
            );
            whole.insert(
                name,
                T8Whole {
                    axis,
                    parts,
                    codes_sha256: t["codes_sha256"].as_str().unwrap_or("").to_string(),
                    scales_sha256: t["scales_sha256"].as_str().unwrap_or("").to_string(),
                },
            );
        }
        println!(
            "INK14 trunk8: --ink-trunk {mode} from the one-card view {} over {} ({} whole tensors, head {})",
            ip.display(),
            dir.display(),
            whole.len(),
            if head { "8-bit" } else { "bf16" }
        );
        Ok(Self {
            dir,
            head,
            partial: man["partial"].as_bool().unwrap_or(false),
            recs: BTreeMap::new(),
            whole,
        })
    }

    /// `mode` = `w8` (attention projections + o_proj) | `w8-head` (+ the head).
    fn open(dir: &Path, mode: &str, base: &[BTreeMap<String, Rec>; 3]) -> anyhow::Result<Self> {
        let head = match mode {
            "w8" => false,
            "w8-head" => true,
            o => bail!("--ink-trunk {o:?}: bf16 (the default, the control) | w8 | w8-head"),
        };
        let mp = dir.join("manifest.json");
        let man: Value = serde_json::from_str(
            &std::fs::read_to_string(&mp).with_context(|| mp.display().to_string())?,
        )?;
        ensure!(
            man["format"].as_str() == Some(TRUNK8_FORMAT),
            "{}: format {:?}, this path reads {TRUNK8_FORMAT}",
            mp.display(),
            man["format"]
        );
        let mut recs = BTreeMap::new();
        for r in man["tensors"].as_array().context("trunk8 tensors")? {
            let name = r["tensor"].as_str().unwrap_or("").to_string();
            let rank = u32::try_from(r["rank"].as_u64().unwrap_or(9))?;
            ensure!(rank < 2, "trunk8 {name}: rank {rank}");
            let src = r["src_sha256"].as_str().unwrap_or("");
            let base_sha = base[1 + rank as usize]
                .get(&name)
                .map(|b| b.sha256.as_str())
                .with_context(|| format!("trunk8 {name}: no rank{rank} record in the base pack"))?;
            ensure!(
                src == base_sha,
                "trunk8 {name} rank {rank}: built from {src}, the base pack's record is {base_sha}"
            );
            let u = |k: &str| r[k].as_u64().unwrap_or(0);
            recs.insert(
                (name, rank),
                T8Rec {
                    file: r["file"].as_str().unwrap_or("").to_string(),
                    rows: u("rows"),
                    cols: u("cols"),
                    codes_off: u("codes_off"),
                    scales_off: u("scales_off"),
                },
            );
        }
        println!(
            "INK14 trunk8: --ink-trunk {mode} from {} ({} records, head {})",
            dir.display(),
            recs.len(),
            if head { "8-bit" } else { "bf16" }
        );
        Ok(Self {
            dir: dir.to_path_buf(),
            head,
            partial: man["partial"].as_bool().unwrap_or(false),
            recs,
            whole: BTreeMap::new(),
        })
    }
}

impl PackReader {
    fn open(p: &Pack) -> anyhow::Result<Self> {
        if let Some(fq) = &p.fitq {
            let pp = saber_model::inkling2::PackPlan::new(
                &p.cfg,
                saber_model::inkling2::ExpertForm::Native,
            );
            let mut shapes = BTreeMap::new();
            let mut fitq_splits = BTreeMap::new();
            for dr in &pp.dense {
                shapes.insert(dr.tensor.clone(), (dr.dtype.to_string(), dr.shape.clone()));
                fitq_splits.insert(dr.tensor.clone(), dr.split);
            }
            for (k, t) in &fq.tensors {
                let dt = t.dtype.clone().unwrap_or_else(|| "BF16".to_string());
                shapes.entry(k.clone()).or_insert((dt, t.shape.clone()));
            }
            return Ok(Self {
                dir: p.blobs.clone(),
                view: p.view.then(|| p.dir.clone()),
                ckpt: p.ckpt.clone(),
                man: p.manifest.clone(),
                recs: Default::default(),
                shapes,
                files: std::cell::RefCell::new(BTreeMap::new()),
                t8: None,
                fitq: Some(std::sync::Arc::clone(fq)),
                fitq_splits,
                fitq_w8: None,
            });
        }
        let mut recs: [BTreeMap<String, Rec>; 3] = Default::default();
        // INK41: a one-card view's `shared/dense.json` holds EVERY tensor whole (no rank halves)
        let dirs: &[&str] = if p.view {
            &["shared"]
        } else {
            &["shared", "rank0", "rank1"]
        };
        for (i, d) in dirs.iter().enumerate() {
            let f = p.dir.join(d).join("dense.json");
            let v: Value = serde_json::from_str(&std::fs::read_to_string(&f)?)?;
            for r in v.as_array().context("dense.json")? {
                let u = |k: &str| r[k].as_u64().unwrap_or(0);
                recs[i].insert(
                    r["tensor"].as_str().unwrap_or("").to_string(),
                    Rec {
                        file: r["file"].as_str().unwrap_or("").to_string(),
                        offset: u("offset"),
                        length: u("length"),
                        stride: u("stride"),
                        count: u("count"),
                        sha256: r["sha256"].as_str().unwrap_or("").to_string(),
                    },
                );
            }
        }
        let mut shapes = BTreeMap::new();
        for e in std::fs::read_dir(&p.ckpt)? {
            let path = e?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("safetensors") {
                continue;
            }
            let f = std::fs::File::open(&path)?;
            let mut n8 = [0u8; 8];
            f.read_exact_at(&mut n8, 0)?;
            let n = u64::from_le_bytes(n8) as usize;
            let mut h = vec![0u8; n];
            f.read_exact_at(&mut h, 8)?;
            let hv: Value = serde_json::from_slice(&h)?;
            for (k, v) in hv.as_object().context("header")? {
                if k == "__metadata__" {
                    continue;
                }
                let shape = v["shape"]
                    .as_array()
                    .map(|a| a.iter().filter_map(Value::as_u64).collect())
                    .unwrap_or_default();
                shapes.insert(
                    k.clone(),
                    (v["dtype"].as_str().unwrap_or("").to_string(), shape),
                );
            }
        }
        Ok(Self {
            dir: p.blobs.clone(),
            view: p.view.then(|| p.dir.clone()),
            ckpt: p.ckpt.clone(),
            man: p.manifest.clone(),
            recs,
            shapes,
            files: std::cell::RefCell::new(BTreeMap::new()),
            t8: None,
            fitq: None,
            fitq_splits: BTreeMap::new(),
            fitq_w8: None,
        })
    }

    /// INK14: bind the 8-bit trunk overlay (`--ink-trunk`, `--ink-trunk8-dir`). An UNSET
    /// `--ink-trunk` resolves to `DEFAULT_INK_TRUNK` when the overlay is present and the boot is
    /// the two-card form, else STANDS DOWN to bf16 by name; an explicit `w8*` refuses.
    fn with_trunk(mut self, f: &InkFlags, pack_dir: &Path, two_card: bool) -> anyhow::Result<Self> {
        if self.fitq.is_some() {
            let mode = f
                .ink_trunk
                .as_deref()
                .unwrap_or(crate::inkling2::DEFAULT_INK_TRUNK);
            match mode {
                "bf16" => self.fitq_w8 = None,
                "w8" => self.fitq_w8 = Some(false),
                "w8-head" => self.fitq_w8 = Some(true),
                o => bail!("--ink-trunk {o:?}: bf16 | w8 | w8-head"),
            }
            if let Some(head) = self.fitq_w8 {
                println!(
                    "INK14 trunk8: native .fitq on-the-fly group-32 W8 trunk (--ink-trunk {mode}, head {})",
                    if head { "8-bit" } else { "bf16" }
                );
            }
            return Ok(self);
        }
        // INK41: the one-card view reads its whole-tensor index over the TP=2 overlay's files;
        // its default follows `two_card` (the caller: the serve plane's form)
        if let Some(view) = self.view.clone() {
            ensure!(
                f.ink_trunk8_dir.is_none(),
                "--ink-trunk8-dir: the one-card view names its overlay (trunk8.json)"
            );
            let has = view.join("trunk8.json").is_file();
            let mode = match f.ink_trunk.as_deref() {
                Some(m) => m.to_string(),
                None if two_card && has => crate::inkling2::DEFAULT_INK_TRUNK.to_string(),
                None => {
                    println!(
                        "INK14 trunk8: STANDS DOWN to bf16 (the default {} on the one-card view: {})",
                        crate::inkling2::DEFAULT_INK_TRUNK,
                        if has { "the harness form" } else { "no trunk8.json" }
                    );
                    "bf16".to_string()
                }
            };
            if mode != "bf16" {
                self.t8 = Some(Trunk8::open_view(&view, &self.dir, &mode, &self.recs[0])?);
            }
            return Ok(self);
        }
        let dir = f
            .ink_trunk8_dir
            .clone()
            .unwrap_or_else(|| pack_dir.join("trunk8"));
        let mode = match f.ink_trunk.as_deref() {
            Some(m) => m.to_string(),
            None if two_card && dir.join("manifest.json").is_file() => {
                crate::inkling2::DEFAULT_INK_TRUNK.to_string()
            }
            None => {
                println!(
                    "INK14 trunk8: STANDS DOWN to bf16 (the default {} needs the two-card form and \
                     an overlay at {}: {})",
                    crate::inkling2::DEFAULT_INK_TRUNK,
                    dir.display(),
                    if two_card { "absent" } else { "a one-card run" }
                );
                "bf16".to_string()
            }
        };
        if mode != "bf16" {
            ensure!(
                two_card,
                "--ink-trunk {mode}: the 8-bit trunk is the two-card form's (rank records)"
            );
            self.t8 = Some(Trunk8::open(&dir, &mode, &self.recs)?);
        }
        Ok(self)
    }

    /// INK14: the 8-bit record of `name` (no `language_model.` prefix) for `rank`, when the
    /// overlay is bound and covers it: (codes, scales, [rows, cols]).
    fn tensor_w8(
        &self,
        name: &str,
        rank: Option<u32>,
        head: bool,
    ) -> anyhow::Result<Option<W8Record>> {
        if self.fitq.is_some() {
            let Some(w8_head) = self.fitq_w8 else {
                return Ok(None);
            };
            if head && !w8_head {
                return Ok(None);
            }
            // Leave global-layer attention projections in BF16 (matching `--trunk8-layers local`).
            if !head
                && GLOBAL
                    .iter()
                    .any(|&g| name.contains(&format!("layers.{g}.")))
            {
                return Ok(None);
            }
            let (raw, es, shape) = self.tensor(name, rank)?;
            if es != 2 || shape.len() != 2 || shape[1] % 32 != 0 {
                return Ok(None);
            }
            let (rows, cols) = (shape[0] as usize, shape[1] as usize);
            let f32s: Vec<f32> = raw
                .chunks_exact(2)
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                .collect();
            let (codes, sc) = saber_mem::fitq::quant_ink_w8(&f32s, rows, cols);
            return Ok(Some((codes, sc, shape)));
        }
        let Some(t8) = &self.t8 else { return Ok(None) };
        if head && !t8.head {
            return Ok(None);
        }
        if !t8.whole.is_empty() {
            ensure!(
                rank.is_none(),
                "the one-card view's 8-bit trunk is whole (no rank records)"
            );
            return self.tensor_w8_whole(t8, &format!("language_model.{name}"));
        }
        let rk = rank.context("the 8-bit trunk is the two-card form's (a rank's records)")?;
        let key = (format!("language_model.{name}"), rk);
        if t8.partial && !t8.recs.contains_key(&key) {
            return Ok(None);
        }
        let r = t8
            .recs
            .get(&key)
            .with_context(|| format!("trunk8: no record {} rank {rk}", key.0))?;
        let f = std::fs::File::open(t8.dir.join(&r.file))
            .with_context(|| t8.dir.join(&r.file).display().to_string())?;
        let mut codes = vec![0u8; (r.rows * r.cols) as usize];
        f.read_exact_at(&mut codes, r.codes_off)?;
        let mut sc = vec![0u8; (r.rows * r.cols / 32 * 2) as usize];
        f.read_exact_at(&mut sc, r.scales_off)?;
        Ok(Some((codes, sc, vec![r.rows, r.cols])))
    }

    /// INK41: a whole 8-bit tensor of the one-card view, its two rank records re-joined on the
    /// view's axis; the re-joined bytes must hash to the view's sha256s.
    fn tensor_w8_whole(&self, t8: &Trunk8, key: &str) -> anyhow::Result<Option<W8Record>> {
        let Some(w) = t8.whole.get(key) else {
            ensure!(t8.partial, "trunk8 view: no record {key}");
            return Ok(None);
        };
        let mut cs = Vec::new();
        let mut ss = Vec::new();
        for r in &w.parts {
            let f = std::fs::File::open(t8.dir.join(&r.file))
                .with_context(|| t8.dir.join(&r.file).display().to_string())?;
            let mut c = vec![0u8; (r.rows * r.cols) as usize];
            f.read_exact_at(&mut c, r.codes_off)?;
            let mut sc = vec![0u8; (r.rows * r.cols / 32 * 2) as usize];
            f.read_exact_at(&mut sc, r.scales_off)?;
            cs.push(c);
            ss.push(sc);
        }
        let (p0, p1) = (&w.parts[0], &w.parts[1]);
        let join = |a: &[u8], b: &[u8], n0: usize, n1: usize| -> Vec<u8> {
            if w.axis == 0 {
                [a, b].concat()
            } else {
                let mut v = Vec::with_capacity(a.len() + b.len());
                for i in 0..p0.rows as usize {
                    v.extend_from_slice(&a[i * n0..(i + 1) * n0]);
                    v.extend_from_slice(&b[i * n1..(i + 1) * n1]);
                }
                v
            }
        };
        let codes = join(&cs[0], &cs[1], p0.cols as usize, p1.cols as usize);
        let sc = join(&ss[0], &ss[1], p0.cols as usize / 16, p1.cols as usize / 16);
        ensure!(
            hex::encode(Sha256::digest(&codes)) == w.codes_sha256
                && hex::encode(Sha256::digest(&sc)) == w.scales_sha256,
            "trunk8 view {key}: the re-joined codes / scales differ from the view's sha256"
        );
        let (rows, cols) = if w.axis == 0 {
            (p0.rows + p1.rows, p0.cols)
        } else {
            (p0.rows, p0.cols + p1.cols)
        };
        Ok(Some((codes, sc, vec![rows, cols])))
    }

    fn read_at(&self, file: &str, off: u64, buf: &mut [u8]) -> anyhow::Result<()> {
        let mut fs = self.files.borrow_mut();
        if !fs.contains_key(file) {
            let f = std::fs::File::open(self.ckpt.join(file)).with_context(|| file.to_string())?;
            fs.insert(file.to_string(), f);
        }
        fs[file].read_exact_at(buf, off)?;
        Ok(())
    }

    fn rec_bytes(&self, r: &Rec) -> anyhow::Result<Vec<u8>> {
        let mut out = vec![0u8; (r.length * r.count) as usize];
        if r.count == 1 {
            self.read_at(&r.file, r.offset, &mut out)?;
        } else {
            let span = r.stride * (r.count - 1) + r.length;
            let mut blob = vec![0u8; span as usize];
            self.read_at(&r.file, r.offset, &mut blob)?;
            for i in 0..r.count as usize {
                let (s, l) = (i * r.stride as usize, r.length as usize);
                out[i * l..(i + 1) * l].copy_from_slice(&blob[s..s + l]);
            }
        }
        Ok(out)
    }

    /// `Pack.tensor` of the harness: (bytes, element size, shape). `rank None` = the whole tensor
    /// (shared, or the two rank halves assembled); else the rank's piece.
    fn tensor(&self, name: &str, rank: Option<u32>) -> anyhow::Result<(Vec<u8>, u64, Vec<u64>)> {
        let full_name = format!("language_model.{name}");
        if let Some(fq) = &self.fitq {
            let fq_key = if fq.has(&full_name) {
                full_name.clone()
            } else if fq.has(name) {
                name.to_string()
            } else {
                bail!("{full_name}: not in native .fitq container");
            };
            let (dt, shape) = self
                .shapes
                .get(&full_name)
                .or_else(|| self.shapes.get(&fq_key))
                .cloned()
                .with_context(|| format!("{full_name}: shape missing"))?;
            let (es, raw) = if dt == "F32" {
                let raw = fq.read_part(&fq_key, "data").or_else(|_| {
                    let b = fq.decode_tensor_bf16(&fq_key)?;
                    Ok::<_, saber_mem::fitq::FitqError>(saber_mem::fitq::bf16_bytes_to_f32_bytes(
                        &b,
                    ))
                })?;
                (4u64, raw)
            } else {
                (2u64, fq.decode_tensor_bf16(&fq_key)?)
            };
            let split = self
                .fitq_splits
                .get(&full_name)
                .copied()
                .unwrap_or(saber_model::inkling2::pack_plan::Split::Replicated);
            match (rank, split) {
                (Some(rk), saber_model::inkling2::pack_plan::Split::Half { dim: 0 }) => {
                    let half = raw.len() / 2;
                    let slice = if rk == 0 {
                        raw[..half].to_vec()
                    } else {
                        raw[half..].to_vec()
                    };
                    let mut sh = shape;
                    sh[0] /= 2;
                    return Ok((slice, es, sh));
                }
                (Some(rk), saber_model::inkling2::pack_plan::Split::Half { dim: 1 }) => {
                    let rows = shape[0] as usize;
                    let cols = shape[1] as usize;
                    let half_cols = cols / 2;
                    let row_bytes = cols * es as usize;
                    let half_bytes = half_cols * es as usize;
                    let col_off = rk as usize * half_bytes;
                    let mut out = Vec::with_capacity(rows * half_bytes);
                    for r in 0..rows {
                        let a = r * row_bytes + col_off;
                        out.extend_from_slice(&raw[a..a + half_bytes]);
                    }
                    return Ok((out, es, vec![rows as u64, half_cols as u64]));
                }
                _ => return Ok((raw, es, shape)),
            }
        }
        let name = full_name;
        let (dt, shape) = self
            .shapes
            .get(&name)
            .with_context(|| format!("{name}: not in the checkpoint"))?;
        let es = if dt == "BF16" { 2 } else { 4 };
        ensure!(
            self.view.is_none() || rank.is_none(),
            "{name}: rank {rank:?}'s half asked of the one-card view (whole records only)"
        );
        if let Some(r) = self.recs[0].get(&name) {
            return Ok((self.rec_bytes(r)?, es, shape.clone()));
        }
        ensure!(
            self.view.is_none(),
            "{name}: not in the one-card view's whole records"
        );
        let r0 = self.recs[1].get(&name).with_context(|| name.clone())?;
        let r1 = self.recs[2].get(&name).with_context(|| name.clone())?;
        if let Some(rk) = rank {
            let r = if rk == 0 { r0 } else { r1 };
            let b = self.rec_bytes(r)?;
            let sh = if r.count == 1 {
                let mut s = shape.clone();
                s[0] /= 2;
                s
            } else {
                vec![r.count, r.length / es]
            };
            return Ok((b, es, sh));
        }
        let (a0, a1) = (self.rec_bytes(r0)?, self.rec_bytes(r1)?);
        if r0.count == 1 {
            let mut v = a0;
            v.extend_from_slice(&a1);
            return Ok((v, es, shape.clone()));
        }
        let (l0, l1) = (r0.length as usize, r1.length as usize);
        let mut v = Vec::with_capacity(a0.len() + a1.len());
        for i in 0..r0.count as usize {
            v.extend_from_slice(&a0[i * l0..(i + 1) * l0]);
            v.extend_from_slice(&a1[i * l1..(i + 1) * l1]);
        }
        Ok((v, es, shape.clone()))
    }

    /// The embedding rows of `ids` as f32 (bf16 bits << 16), `[T, D]`.
    fn embed_rows(&self, ids: &[u32]) -> anyhow::Result<Vec<u8>> {
        if let Some(fq) = &self.fitq {
            let key = if fq.has("language_model.model.embed_tokens.weight") {
                "language_model.model.embed_tokens.weight"
            } else {
                "model.embed_tokens.weight"
            };
            let all = fq.decode_tensor_bf16(key)?;
            let row_b = 2 * D as usize;
            let mut out = Vec::with_capacity(ids.len() * D as usize * 4);
            for &i in ids {
                let a = i as usize * row_b;
                for c in all[a..a + row_b].chunks_exact(2) {
                    let b = u32::from(u16::from_le_bytes([c[0], c[1]])) << 16;
                    out.extend_from_slice(&b.to_le_bytes());
                }
            }
            return Ok(out);
        }
        let r = self.recs[0]
            .get("language_model.model.embed_tokens.weight")
            .context("embed_tokens")?;
        let mut out = Vec::with_capacity(ids.len() * D as usize * 4);
        let mut row = vec![0u8; 2 * D as usize];
        for &i in ids {
            self.read_at(&r.file, r.offset + 2 * D * u64::from(i), &mut row)?;
            for c in row.chunks_exact(2) {
                let b = u32::from(u16::from_le_bytes([c[0], c[1]])) << 16;
                out.extend_from_slice(&b.to_le_bytes());
            }
        }
        Ok(out)
    }
}

// ============================================================================================ card

/// A bump region of one device allocation; every take is 256-aligned and comes ZEROED (the region
/// is zeroed at birth and every reset zeroes what the pass dirtied).
struct Bump {
    off: u64,
    cap: u64,
    top: u64,
    high: u64,
}

impl Bump {
    fn take(&mut self, bytes: u64, what: &str) -> anyhow::Result<u64> {
        let b = bytes.div_ceil(256) * 256;
        ensure!(
            self.top + b <= self.cap,
            "ink arena: {what} {bytes} B past the region's {} B (used {})",
            self.cap,
            self.top
        );
        let o = self.off + self.top;
        self.top += b;
        self.high = self.high.max(self.top);
        Ok(o)
    }
}

/// The card: HIP thread, stream, kernels, the work allocation (pass + visit regions), the weight
/// allocations.
/// INK-NSLOT: a heterogeneous multi verify's device tables (after `Cache::keep_m`; [`mvh_tables`])
/// and its sequence count: `rj` = each row's index inside its sequence, `r0` / `len` = each
/// sequence's first row and row count.
#[derive(Clone, Copy, Debug)]
pub struct MvH {
    pub rj: u64,
    pub r0: u64,
    pub len: u64,
    pub b: u64,
}

/// INK-NSLOT: the heterogeneous tables of `cache` for `b` sequences.
fn mvh_tables(cache: &Cache, b: u64) -> MvH {
    let rj = cache.keep_m + 32;
    let r0 = rj + 4 * MV_ROWS;
    MvH {
        rj,
        r0,
        len: r0 + 32,
        b,
    }
}

pub struct Card<'h, 'm> {
    pub hip: &'h HipThread,
    pub stream: Stream,
    pub k: Kernels<'m>,
    work: DevicePtr,
    pass: Bump,
    visit: Bump,
    keep: Vec<DevicePtr>,
    /// The visit region's high-water mark over the run (bytes).
    pub visit_high: u64,
    /// INK9: the fast bodies (`--ink-bodies fast`, byte-equal to v0's); false = v0 (the control).
    pub fast: bool,
    /// INK10: the fused decode bodies (`--ink-fuse`, bit set `FUSE_*`; 0 = INK9's chain, the
    /// control) and their words (`fz`: the push windows / flags / counters + the route counter)
    pub fuse: u32,
    fz: u64,
    /// INK15: the prefill GEMMs on `ink_pf`'s re-tiles (`--ink-prefill-gemm pf`)
    pub pf: bool,
    /// INK16: the column-lane cells where [`cl_pick`] names one (`--ink-prefill-gemm cl`); the
    /// path counters (cl launches, pf fallbacks of a picked cell: alignment / K % 64)
    pub cl: bool,
    pub cl_n: [u64; 3],
    /// INK16: the prefill reduce as a push (`ink_p2p_push_v5`, `--ink-prefill-gemm clp`); `cl_n[2]`
    /// counts its launches
    pub push: bool,
    /// INK25: the matrix-core W8A8 prefill trunk (`--ink-prefill-trunk iu8`); `i8_live` = the
    /// current GEMMs are a prefill chunk's attention projections (set by `Forward::attention`);
    /// the quantized inputs of this visit (a, m, k) -> (codes, scales), dropped at every region
    /// reset; counters (iu8 GEMMs, quant launches, law misses -> the f32 body)
    pub i8: bool,
    /// INK27: the rows a workgroup of the row-tiled prefill attention (`ink_fa_rt<R>`; 0 = v1);
    /// `fa_n` counts its launches
    pub fa: u64,
    pub fa_sym: &'static str,
    pub fa_n: u64,
    /// INK31: the routing floor (a chunk's last position >= `fa_floor`)
    pub fa_floor: u64,
    pub i8_live: bool,
    i8_cache: Vec<(u64, u64, u64, u64, u64)>,
    /// INK-NUM `i8r`: the per-row activation codes (a, m, k, qa, sa) of the region
    i8r_cache: Vec<(u64, u64, u64, u64, u64)>,
    pub i8_n: [u64; 3],
    /// INK29: `--ink-p29` bits; `p29_live` = a prefill chunk's attention projections (set with
    /// `i8_live`, independent of `i8`); counters (kx GEMMs, bw GEMMs, v2 route sorts, fused
    /// out_gate quants, ls / b16 quants, subset skips)
    pub p29: u32,
    pub p29_live: bool,
    /// INK35: `--ink-p35` bits; `p35_live` = a prefill chunk's visit (the p29_live rows, set
    /// for the whole visit); `p35_n` = mzs GEMMs
    pub p35: u32,
    pub p35_live: bool,
    /// INK37: `--ink-p37` bits; `p37_n` = [pf-tile MoE parts, R-row routes]
    pub p37: u32,
    pub p37_n: [u64; 2],
    /// CONS40: `--ink-p40` bits + the chunk start floor; `p40_n` = wm128 launches
    pub p40: u32,
    pub p40_fam: u64,
    pub p40_n: u64,
    pub p40_zd: u64,
    pub p35_n: u64,
    /// INK49: `--ink-p49` + the split launches (target, drafter)
    pub p49: P49,
    pub p49_n: [u64; 2],
    /// INK55: `--ink-p55` + the reduces on the wire / stood down to the pull (rows past the window)
    pub p55: P55,
    /// wire reduces / stood down past the window / key-split attention launches (task C)
    pub p55_n: [u64; 3],
    /// INK58: `--ink-p58` items + (iu8 re-tiled, bf16 re-tiled, kept the shipped body)
    pub p58: u32,
    pub p58_n: [u64; 3],
    /// INK60: `--ink-p60` items + (NVFP4 f16 launches, MXFP8 f16 launches) + the MXFP8 range
    /// counter's device word (0 = not allocated)
    pub p60: u32,
    pub p60_n: [u64; 2],
    pub num: InkNum,
    pub num_n: [u64; 5],
    /// INK-ROT: the overlay's records by the served record's address: (served codes, codes, scales)
    pub rot_map: Vec<(u64, u64, u64)>,
    /// INK-ROT: the overlay's channel signs on the card: (K, f32 +-1 [K])
    pub rot_sg: Vec<(u64, u64)>,
    /// INK-ROT: the rotated per-row codes of the region (a, m, k, qa, sa)
    rot_cache: Vec<(u64, u64, u64, u64, u64)>,
    pub p60_cnt: u64,
    /// INK61: `--ink-p61` letters + (a: MXFP8 64-row visits, b: fused router + quant launches)
    pub p61: u32,
    pub p61_n: [u64; 2],
    /// INK62: `--ink-p62` letters + NVFP4 visits by letter (p, w, t, u); the route census
    /// (`--ink-p62-routes`: per sorted NVFP4 visit, the chunk rows + each local expert's live rows)
    pub p62: u32,
    pub p62_n: [u64; 3],
    pub p62_routes: bool,
    pub routes62: Vec<(u64, Vec<u32>)>,
    /// INK60 `--ink-pfk`: a pass's head runs every row in 8-row GEMV launches
    pub pfk_head: bool,
    /// INK54: the row-shared verify launches
    pub p54_n: u64,
    /// INK54 `--ink-p54` (the wake arm) + the wake launches
    pub p54: P54,
    pub wake_n: u64,
    /// INKL1: [fused gate_up launches, fused down launches, chain visits while `l1` is set]
    pub l1_n: [u64; 3],
    /// INK-GEMV: [branchless twin launches, 16-wide parents launched while `gv` is set (stood down)]
    pub gv_n: [u64; 2],
    /// INK-GEMV2: [split-walk twin launches, 16-wide parents launched while `g2` is set (stood down)]
    pub g2_n: [u64; 2],
    /// INK-MSG: fused message-gate launches / prefill gates that ran the 3-launch chain while `mg` was set
    pub mg_n: [u64; 2],
    /// INK-FAR: [`ink_far_db128` launches, wm128 launches left on the parent while `fr` was set]
    pub fr_n: [u64; 2],
    /// INK-DET: chunk visits whose k / v conv states were copied before an in-place multi-tile glue launch
    pub det_n: u64,
    /// DMA-WIRE: the rank's wire (`--ink-fuse ...,dw` on a TP2 p2p boot) and [wire calls, prefill reduces
    /// of >= DW_MIN_ROWS rows that stood down to xw55 while `dw` was set]
    pub dw: Option<saber_hip::DmaWire>,
    pub dw_n: [u64; 2],
    /// DMA-WIRE: host ns spent issuing [send (plan), ready, wait, finish] (the HIP thread's round trips)
    pub dw_ns: [u64; 4],
    /// INK-WAVE (`--ink-fuse ...,wv`): `wv_live` inside a chunk pair, `wv_b` = chunk B's regions are current,
    /// `wv_split` = the visit being issued stops at its open wire call (the continuation in `wv_pend`); the
    /// second chunk's pass region (`pass2`; its visit region is `visit2`, both from `wv_init`'s arena);
    /// [pairs, chunk pairs that ran sequentially by rule, visits split]
    pub wv_live: bool,
    wv_b: bool,
    wv_split: bool,
    wv_pend: Option<WvPend>,
    pass2: Bump,
    pub wv_n: [u64; 3],
    /// INK-L2: the scratch slab (`--ink-fuse ...,l2`; allocated by `l2_init`), its bump (reset with the visit
    /// region) and [scratch takes, stood-down takes while `l2` is set, poison fills under `l2p`]
    scr_mem: Option<DevicePtr>,
    scr: Bump,
    pub l2_n: [u64; 3],
    /// INK-L2 the floor law: committed floors by run rows, the current run's rows + its widest visit extent so far,
    /// and the over-floor count (a run's visit wider than its committed floor; 0 expected)
    l2_floor: BTreeMap<u64, u64>,
    l2_run: Option<u64>,
    l2_cur: u64,
    pub l2_over: u64,
    /// INK-L2b the floor known at capture: [resets that used `L2_FLOOR_MAX` because their run's rows had no committed
    /// floor (eager and captured), re-captures (a graph whose capture used the fallback is captured once more, after
    /// its own emission committed the floor), fallback resets left in a KEPT graph (0 expected after warm-up)]
    pub l2_fb: [u64; 3],
    /// INK36: `--ink-p36` bits + the exchange cap under `ov`; `hg_live` = a prefill chunk's
    /// lazy zeroing is on (the visit region's zeroed takes memset at their take, merged into
    /// `zpend`; the plain takes stale, or poisoned under `hgp`); `hg_high` = the visit region's
    /// extent dirtied while live (zeroed once at the chunk's end); `alt` / `visit2` / `link_off` =
    /// the second half's stream, visit region and link words while `ov` swaps them in;
    /// `p36_n` = (ov chunks, hg chunks, lazy memsets, ov stand-downs)
    pub p36: u32,
    pub p36_xw: u64,
    pub hg_live: bool,
    zpend: Option<(u64, u64)>,
    hg_high: u64,
    hg_high2: u64,
    alt: Option<Stream>,
    visit2: Bump,
    pub link_off: u64,
    ovev: Vec<Event>,
    ov_live: bool,
    pub p36_n: [u64; 4],
    pub p29_n: [u64; 6],
    /// INK39: `--ink-p39` bits; `mv_live` = inside a multi-sequence verify pass (`Forward::mrow`);
    /// counters (merged projection GEMMs, push reduces)
    pub p39: u32,
    pub mv_live: bool,
    /// INK-NSLOT: the heterogeneous multi verify's tables while its pass is captured
    pub mvh: Option<MvH>,
    pub p39_n: [u64; 2],
    /// INK9: per-launch event pairs while `Some` (`--ink-op-timing`).
    timing: Option<OpTiming>,
    tpool: Vec<Event>,
    /// INK12: the drafter's taps of one eager pass while `Some` -- the partial entering visits
    /// 5 / 23 / 41 and the normalized final hidden (visit 48), each `[t, D]` f32, in that order
    pub taps: Option<Vec<Vec<u8>>>,
    /// INK12: the same taps copied on the card into 4 planes (base, plane bytes) of the drafter
    pub tapdev: Option<(u64, u64)>,
    /// INK12 task 3: a verify chunk's conv history (`stash` / `commit`) while `Some`
    pub hist: Option<draft::Hist>,
    pub hist_spare: Option<draft::Hist>,
}

/// INK9: one timed step's event pairs + what each launch was.
#[derive(Default)]
struct OpTiming {
    ev: Vec<Event>,
    log: Vec<(String, [u32; 3])>,
}

/// Which region a take comes from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reg {
    /// Cross-visit tensors (the residual stream, the head).
    Pass,
    /// One visit's temporaries.
    Visit,
}

impl<'h, 'm> Card<'h, 'm> {
    fn new(
        hip: &'h HipThread,
        k: Kernels<'m>,
        pass_bytes: u64,
        visit_bytes: u64,
    ) -> anyhow::Result<Self> {
        let stream = hip.create_stream(StreamFlags::NonBlocking)?;
        let work = hip.malloc(pass_bytes + visit_bytes)?;
        hip.memset(&work, 0, &stream)?;
        hip.sync_stream(&stream)?;
        Ok(Self {
            hip,
            stream,
            k,
            pass: Bump {
                off: 0,
                cap: pass_bytes,
                top: 0,
                high: 0,
            },
            visit: Bump {
                off: pass_bytes,
                cap: visit_bytes,
                top: 0,
                high: 0,
            },
            work,
            keep: Vec::new(),
            visit_high: 0,
            fast: true,
            fuse: 0,
            pf: false,
            cl: false,
            cl_n: [0; 3],
            push: false,
            i8: false,
            fa: 0,
            fa_sym: "",
            fa_n: 0,
            fa_floor: 0,
            i8_live: false,
            i8_cache: Vec::new(),
            i8r_cache: Vec::new(),
            i8_n: [0; 3],
            p29: 0,
            p29_live: false,
            p35: 0,
            p35_live: false,
            p37: 0,
            p37_n: [0; 2],
            p40: 0,
            p40_fam: P40_FA_MIN,
            p40_n: 0,
            p40_zd: 0,
            p35_n: 0,
            p49: P49_OFF,
            p49_n: [0; 2],
            p55: P55_OFF,
            p55_n: [0; 3],
            p58: 0,
            p58_n: [0; 3],
            p60: 0,
            p60_n: [0; 2],
            num: InkNum::default(),
            num_n: [0; 5],
            rot_map: Vec::new(),
            rot_sg: Vec::new(),
            rot_cache: Vec::new(),
            p60_cnt: 0,
            p61: 0,
            p61_n: [0; 2],
            p62: 0,
            p62_n: [0; 3],
            p62_routes: false,
            routes62: Vec::new(),
            pfk_head: false,
            p54_n: 0,
            p54: P54 {
                yield_steps: 0,
                wake: false,
                wake_early: false,
            },
            wake_n: 0,
            l1_n: [0; 3],
            gv_n: [0; 2],
            g2_n: [0; 2],
            mg_n: [0; 2],
            fr_n: [0; 2],
            det_n: 0,
            dw: None,
            dw_n: [0; 2],
            dw_ns: [0; 4],
            wv_live: false,
            wv_b: false,
            wv_split: false,
            wv_pend: None,
            pass2: Bump {
                off: 0,
                cap: 0,
                top: 0,
                high: 0,
            },
            wv_n: [0; 3],
            scr_mem: None,
            scr: Bump {
                off: 0,
                cap: 0,
                top: 0,
                high: 0,
            },
            l2_n: [0; 3],
            l2_floor: BTreeMap::new(),
            l2_run: None,
            l2_cur: 0,
            l2_over: 0,
            l2_fb: [0; 3],
            p36: 0,
            p36_xw: OV_XW,
            hg_live: false,
            zpend: None,
            hg_high: 0,
            hg_high2: 0,
            alt: None,
            visit2: Bump {
                off: pass_bytes + visit_bytes,
                cap: 0,
                top: 0,
                high: 0,
            },
            link_off: 0,
            ovev: Vec::new(),
            ov_live: false,
            p36_n: [0; 4],
            p29_n: [0; 6],
            p39: 0,
            mv_live: false,
            mvh: None,
            p39_n: [0; 2],
            fz: 0,
            timing: None,
            tpool: Vec::new(),
            taps: None,
            tapdev: None,
            hist: None,
            hist_spare: None,
        })
    }

    fn base(&self) -> u64 {
        self.work.addr().as_u64()
    }

    fn take_raw(&mut self, reg: Reg, bytes: u64, what: &str) -> anyhow::Result<u64> {
        let o = match reg {
            Reg::Pass => self.pass.take(bytes, what)?,
            Reg::Visit => self.visit.take(bytes, what)?,
        };
        Ok(self.base() + o)
    }

    /// A plain take: zeroed (the region law) -- except a visit take while INK36's `hg` is live,
    /// which holds whatever the region held (its producer writes every byte it reads: `hgp`
    /// poisons it to prove that).
    fn take(&mut self, reg: Reg, bytes: u64, what: &str) -> anyhow::Result<u64> {
        let a = self.take_raw(reg, bytes, what)?;
        if self.hg_live && reg == Reg::Visit && self.p36 & P36_HGP != 0 {
            self.flush_z()?;
            let b = bytes.div_ceil(256) * 256;
            self.hip
                .memset_at(&self.work, a - self.base(), b, 0xFF, &self.stream)?;
            self.p36_n[2] += 1;
        }
        Ok(a)
    }

    /// INK-L2: allocate the scratch slab when `l2` is set (after `fuse` is resolved, before any capture).
    fn l2_init(&mut self) -> anyhow::Result<()> {
        if self.fuse & FUSE_L2 != 0 && self.scr_mem.is_none() {
            let d = self.hip.malloc(L2_SCR_BYTES)?;
            self.hip.memset(&d, 0, &self.stream)?;
            self.hip.sync_stream(&self.stream)?;
            self.scr = Bump {
                off: 0,
                cap: L2_SCR_BYTES,
                top: 0,
                high: 0,
            };
            self.scr_mem = Some(d);
        }
        Ok(())
    }

    /// INK-L2: a decode visit's scratch take (never zeroed: its producer writes every byte a consumer reads in
    /// the same visit) from the slab; the region's plain take whenever `l2` stands down.
    fn scr_take(&mut self, t: u64, bytes: u64, what: &str) -> anyhow::Result<u64> {
        if self.fuse & FUSE_L2 == 0 {
            return self.take(Reg::Visit, bytes, what);
        }
        let b = bytes.div_ceil(256) * 256;
        let fits = self.scr.top + b <= self.scr.cap;
        if !fits
            || t > L2_MAX_ROWS
            || self.hg_live
            || self.ov_live
            || self.wv_live
            || self.scr_mem.is_none()
        {
            self.l2_n[1] += 1;
            return self.take(Reg::Visit, bytes, what);
        }
        let o = self.scr.take(bytes, what)?;
        let m = self.scr_mem.as_ref().context("l2: no slab")?;
        self.l2_n[0] += 1;
        if self.fuse & FUSE_L2P != 0 {
            self.hip.memset_at(m, o, b, 0xFF, &self.stream)?;
            self.l2_n[2] += 1;
        }
        Ok(m.addr().as_u64() + o)
    }

    /// INK-L2: the current run's reset floor (the law at `L2_FLOOR_MAX`); INK-L2b counts a reset of a decode-sized
    /// run (or of a pass outside any run) that had to take the fallback (`l2_fb[0]`).
    fn l2_floor_now(&mut self) -> u64 {
        match self.l2_run {
            Some(t) if t <= L2_MAX_ROWS => match self.l2_floor.get(&t) {
                Some(&f) => f,
                None => {
                    self.l2_fb[0] += 1;
                    L2_FLOOR_MAX
                }
            },
            Some(_) => L2_FLOOR_MAX,
            None => {
                self.l2_fb[0] += 1;
                L2_FLOOR_MAX
            }
        }
    }

    /// INK-L2b: a run's emission ended (its head emitted) -- its widest visit so far is committed as its rows' floor
    /// NOW (the next `l2_begin` commits the rest of its last visit too), so a graph captured after it (the drafter's,
    /// a re-capture) resets at the learned floor. Inside a run the floor never changes (it is read per reset and
    /// committed only at a run's end / the next begin).
    fn l2_end(&mut self) {
        if self.fuse & FUSE_L2 == 0 {
            return;
        }
        if let Some(p) = self.l2_run.filter(|&p| p <= L2_MAX_ROWS) {
            let w = self.l2_cur.max(self.visit.top);
            let f = self.l2_floor.entry(p).or_insert(0);
            *f = (*f).max(w);
        }
    }

    /// INK-L2: a run of `t` rows begins -- the previous run's widest visit (its last visit's `top` included) is
    /// committed as its rows' floor.
    fn l2_begin(&mut self, t: u64) {
        if self.fuse & FUSE_L2 == 0 {
            return;
        }
        if let Some(p) = self.l2_run.take() {
            let w = self.l2_cur.max(self.visit.top);
            if p <= L2_MAX_ROWS {
                let f = self.l2_floor.entry(p).or_insert(0);
                *f = (*f).max(w);
            }
        }
        self.l2_run = Some(t);
        self.l2_cur = 0;
    }

    /// A zeroed f32 / i32 buffer of `n` elements. INK36 `hg`: a visit take is zeroed HERE
    /// (contiguous zeroed takes merged into one memset, issued before the next launch).
    fn z4(&mut self, reg: Reg, n: u64, what: &str) -> anyhow::Result<u64> {
        // CONS40 `zd1` / `zd2`: a named take whose producer writes every byte read is not zeroed
        // (`zp`: poisoned, the control)
        if self.hg_live
            && reg == Reg::Visit
            && ((self.p40 & P40_ZD1 != 0 && ZD1_NAMES.contains(&what))
                || (self.p40 & P40_ZD2 != 0 && ZD2_NAMES.contains(&what)))
        {
            let a = self.take_raw(reg, 4 * n, what)?;
            self.p40_zd += 1;
            if self.p40 & P40_ZP != 0 {
                self.flush_z()?;
                let b = (4 * n).div_ceil(256) * 256;
                self.hip
                    .memset_at(&self.work, a - self.base(), b, 0xFF, &self.stream)?;
            }
            return Ok(a);
        }
        if self.hg_live && reg == Reg::Visit {
            let a = self.take_raw(reg, 4 * n, what)?;
            let e = a + (4 * n).div_ceil(256) * 256;
            match self.zpend {
                Some((s0, e0)) if e0 == a => self.zpend = Some((s0, e)),
                _ => {
                    self.flush_z()?;
                    self.zpend = Some((a, e));
                }
            }
            return Ok(a);
        }
        self.take(reg, 4 * n, what)
    }

    /// INK36 `hg`: issue the pending merged zero run.
    fn flush_z(&mut self) -> anyhow::Result<()> {
        if let Some((a, e)) = self.zpend.take() {
            let off = a - self.base();
            if let Some(tm) = self.timing.as_mut() {
                let i = tm.log.len();
                while tm.ev.len() < 2 * i + 2 {
                    tm.ev.push(self.hip.create_event(EventFlags::Default)?);
                }
                self.hip.record_event(&tm.ev[2 * i], &self.stream)?;
                self.hip
                    .memset_at(&self.work, off, e - a, 0, &self.stream)?;
                self.hip.record_event(&tm.ev[2 * i + 1], &self.stream)?;
                tm.log
                    .push(("memset.z4".into(), [u32::try_from((e - a) >> 10)?, 0, 0]));
            } else {
                self.hip
                    .memset_at(&self.work, off, e - a, 0, &self.stream)?;
            }
            self.p36_n[2] += 1;
        }
        Ok(())
    }

    /// INK36 `hg`: start (a prefill chunk's forward) / end the lazy zeroing. The end zeroes the
    /// visit region's whole extent dirtied while live (stale plain takes included) once, so the
    /// region law holds again for every later user.
    fn hg_begin(&mut self) -> anyhow::Result<()> {
        if self.p36 & P36_HG != 0 && !self.hg_live {
            self.reset(Reg::Visit)?;
            self.hg_live = true;
            self.hg_high = 0;
            self.p36_n[1] += 1;
        }
        Ok(())
    }

    fn hg_end(&mut self) -> anyhow::Result<()> {
        if self.hg_live {
            self.flush_z()?;
            self.hg_high = self.hg_high.max(self.visit.top);
            self.hg_live = false;
            let (off, top) = (self.visit.off, self.hg_high);
            self.i8_cache.clear();
            self.i8r_cache.clear();
            self.rot_cache.clear();
            self.visit_high = self.visit_high.max(top);
            self.hip.memset_at(&self.work, off, top, 0, &self.stream)?;
            // the last stage's takes stay marked dirty (zero now): the next reset zeroes them
            // again, as after the control's pass -- a graph captured next records that reset,
            // and its replays rely on it to re-zero their own last stage (vp / conc gates, h3)
        }
        Ok(())
    }

    /// An all-ones buffer (i32 -1).
    fn neg1(&mut self, n: u64, what: &str) -> anyhow::Result<u64> {
        let a = self.take(Reg::Visit, 4 * n, what)?;
        self.hip
            .memset_at(&self.work, a - self.base(), 4 * n, 0xFF, &self.stream)?;
        Ok(a)
    }

    /// Zero what a region's takes dirtied and restart it.
    fn reset(&mut self, reg: Reg) -> anyhow::Result<()> {
        let b = match reg {
            Reg::Pass => &mut self.pass,
            Reg::Visit => &mut self.visit,
        };
        let (off, top) = (b.off, b.top);
        b.top = 0;
        let mut top = top;
        if reg == Reg::Visit {
            self.scr.top = 0;
            if self.fuse & FUSE_L2 != 0 && !self.hg_live && !self.ov_live && !self.wv_live {
                self.l2_cur = self.l2_cur.max(top);
                let fl = self.l2_floor_now();
                if fl < self.l2_cur {
                    self.l2_over += 1;
                }
                top = top.max(fl).min(self.visit.cap);
            }
        }
        // INK25: a quantized input lives in the visit region and its source may be re-taken
        self.i8_cache.clear();
        self.i8r_cache.clear();
        self.rot_cache.clear();
        if reg == Reg::Visit {
            self.visit_high = self.visit_high.max(top);
            if self.hg_live {
                // INK36 `hg`: nothing zeroed here (each zeroed take zeroes itself)
                self.flush_z()?;
                self.hg_high = self.hg_high.max(top);
                return Ok(());
            }
        }
        if let Some(tm) = self.timing.as_mut() {
            // INK36: the census names the region resets (`memset.visit` / `.pass`, KiB)
            let i = tm.log.len();
            while tm.ev.len() < 2 * i + 2 {
                tm.ev.push(self.hip.create_event(EventFlags::Default)?);
            }
            self.hip.record_event(&tm.ev[2 * i], &self.stream)?;
            self.hip.memset_at(&self.work, off, top, 0, &self.stream)?;
            self.hip.record_event(&tm.ev[2 * i + 1], &self.stream)?;
            let what = if reg == Reg::Visit {
                "memset.visit"
            } else {
                "memset.pass"
            };
            tm.log
                .push((what.into(), [u32::try_from(top >> 10)?, 0, 0]));
            return Ok(());
        }
        self.hip.memset_at(&self.work, off, top, 0, &self.stream)?;
        Ok(())
    }

    /// INK36 `ov`: an event of the pipeline's pool (dependencies only, no timing).
    fn ov_event(&mut self, i: usize) -> anyhow::Result<()> {
        while self.ovev.len() <= i {
            self.ovev
                .push(self.hip.create_event(EventFlags::DisableTiming)?);
        }
        Ok(())
    }

    /// INK36 `ov`: enter the two-half form -- the second stream ordered behind everything queued
    /// so far (the pass prologue), the visit region split in two halves (the second half's is
    /// `visit2`), half A current.
    fn ov_begin(&mut self) -> anyhow::Result<()> {
        ensure!(!self.ov_live, "ov: re-entered");
        self.reset(Reg::Visit)?;
        self.flush_z()?;
        if self.alt.is_none() {
            self.alt = Some(self.hip.create_stream(StreamFlags::NonBlocking)?);
        }
        self.ov_event(0)?;
        self.hip.record_event(&self.ovev[0], &self.stream)?;
        self.hip
            .stream_wait_event(self.alt.as_ref().context("alt")?, &self.ovev[0])?;
        let half = (self.visit.cap / 2) / 256 * 256;
        self.visit2 = Bump {
            off: self.visit.off + half,
            cap: half,
            top: 0,
            high: 0,
        };
        self.visit.cap = half;
        self.ov_live = true;
        self.p36_n[0] += 1;
        Ok(())
    }

    /// INK36 `ov`: switch halves (stream, visit region, link words, dirty extent, tap rows).
    fn ov_swap(&mut self, tap_rows: u64) -> anyhow::Result<()> {
        self.flush_z()?;
        self.i8_cache.clear();
        self.i8r_cache.clear();
        self.rot_cache.clear();
        let alt = self.alt.as_mut().context("ov: no second stream")?;
        std::mem::swap(&mut self.stream, alt);
        std::mem::swap(&mut self.visit, &mut self.visit2);
        std::mem::swap(&mut self.hg_high, &mut self.hg_high2);
        self.link_off = if self.link_off == 0 { OV_LINK_OFF } else { 0 };
        // the half-B rows of a drafter tap start `tap_rows` rows into each plane
        if let Some((tb, tp)) = self.tapdev {
            let d = tap_rows * D * 4;
            self.tapdev = Some((if self.link_off != 0 { tb + d } else { tb - d }, tp));
        }
        Ok(())
    }

    /// INK36 `ov`: the current half's stream marks visit `vi` done / waits for the other half's.
    fn ov_mark(&mut self, vi: usize) -> anyhow::Result<()> {
        self.flush_z()?;
        self.ov_event(vi + 2)?;
        self.hip.record_event(&self.ovev[vi + 2], &self.stream)?;
        Ok(())
    }

    fn ov_wait(&mut self, vi: usize) -> anyhow::Result<()> {
        self.hip
            .stream_wait_event(&self.stream, &self.ovev[vi + 2])?;
        Ok(())
    }

    /// INK36 `ov`: leave the two-half form from half B: its region zeroed over everything it
    /// dirtied, the main stream ordered behind it, the region whole again, half A's state current.
    fn ov_end(&mut self, tap_rows: u64) -> anyhow::Result<()> {
        ensure!(
            self.ov_live && self.link_off != 0,
            "ov: ended outside half B"
        );
        self.flush_z()?;
        let ext = if self.hg_live {
            self.hg_high.max(self.visit.top)
        } else {
            self.visit.top
        };
        self.visit_high = self.visit_high.max(ext);
        self.hip
            .memset_at(&self.work, self.visit.off, ext, 0, &self.stream)?;
        self.visit.top = 0;
        self.hg_high = 0;
        self.ov_event(1)?;
        self.hip.record_event(&self.ovev[1], &self.stream)?;
        self.ov_swap(tap_rows)?;
        self.hip.stream_wait_event(&self.stream, &self.ovev[1])?;
        self.visit.cap += self.visit2.cap;
        self.visit2.cap = 0;
        self.ov_live = false;
        Ok(())
    }

    fn up(&mut self, bytes: &[u8]) -> anyhow::Result<u64> {
        let d = self.hip.malloc(bytes.len().max(1) as u64)?;
        self.hip.memcpy_h2d_blocking(&d, bytes, &self.stream)?;
        let a = d.addr().as_u64();
        self.keep.push(d);
        Ok(a)
    }

    fn alloc_zero(&mut self, bytes: u64) -> anyhow::Result<u64> {
        let d = self.hip.malloc(bytes.max(256))?;
        self.hip.memset(&d, 0, &self.stream)?;
        let a = d.addr().as_u64();
        self.keep.push(d);
        Ok(a)
    }

    /// Write host bytes at a device address inside one of this card's allocations.
    fn write(&self, addr: u64, bytes: &[u8]) -> anyhow::Result<()> {
        ensure!(self.zpend.is_none(), "ink write under a pending zero run");
        for d in std::iter::once(&self.work).chain(self.keep.iter()) {
            let b = d.addr().as_u64();
            if addr >= b && addr + bytes.len() as u64 <= b + d.len() {
                self.hip
                    .memcpy_h2d_at_blocking(d, addr - b, bytes, &self.stream)?;
                return Ok(());
            }
        }
        bail!("ink write: {addr:#x} in none of the card's allocations")
    }

    fn read(&self, addr: u64, bytes: usize) -> anyhow::Result<Vec<u8>> {
        ensure!(self.zpend.is_none(), "ink read under a pending zero run");
        let mut v = vec![0u8; bytes];
        for d in std::iter::once(&self.work).chain(self.keep.iter()) {
            let b = d.addr().as_u64();
            if addr >= b && addr + bytes as u64 <= b + d.len() {
                self.hip
                    .memcpy_d2h_at_blocking(&mut v, d, addr - b, &self.stream)?;
                return Ok(v);
            }
        }
        bail!("ink read: {addr:#x} in none of the card's allocations")
    }

    fn launch(&mut self, sym: &str, grid: [u64; 3], block: u32, args: &[A]) -> anyhow::Result<()> {
        self.flush_z()?;
        let sym = if self.fuse & FUSE_G2 != 0 {
            match g2_twin(sym) {
                Some(t) => {
                    self.g2_n[0] += 1;
                    t
                }
                None => {
                    if sym == "ink_gemv_n16_f32_w8" || sym == "ink_gemv_gate_push_n16_w8" {
                        self.g2_n[1] += 1;
                    }
                    sym
                }
            }
        } else if self.fuse & FUSE_GV != 0 {
            match gv_twin(sym) {
                Some(t) => {
                    self.gv_n[0] += 1;
                    t
                }
                None => {
                    if sym == "ink_gemv_n16_f32_w8" || sym == "ink_gemv_gate_push_n16_w8" {
                        self.gv_n[1] += 1;
                    }
                    sym
                }
            }
        } else {
            sym
        };
        let mut img = self.k.pack(sym, args)?;
        let plugin = self.k.plugin_of[sym].clone();
        let (f, _) = self.k.table.get(&plugin, sym).context("table")?;
        let g = grid.map(|x| u32::try_from(x).expect("grid"));
        if let Some(tm) = self.timing.as_mut() {
            let i = tm.log.len();
            while tm.ev.len() < 2 * i + 2 {
                tm.ev.push(self.hip.create_event(EventFlags::Default)?);
            }
            self.hip.record_event(&tm.ev[2 * i], &self.stream)?;
            self.hip
                .launch(f, g, [block, 1, 1], 0, &self.stream, &mut img)?;
            self.hip.record_event(&tm.ev[2 * i + 1], &self.stream)?;
            tm.log.push((sym.to_string(), g));
        } else {
            self.hip
                .launch(f, g, [block, 1, 1], 0, &self.stream, &mut img)?;
        }
        self.k.launches += 1;
        Ok(())
    }

    /// INK9: start timing every launch (event pairs).
    fn time_begin(&mut self) {
        self.timing = Some(OpTiming {
            ev: std::mem::take(&mut self.tpool),
            log: Vec::new(),
        });
    }

    /// INK9: stop timing; every launch since `time_begin` as (symbol, grid, device ms).
    fn time_end(&mut self) -> anyhow::Result<Vec<(String, [u32; 3], f32)>> {
        self.hip.sync_stream(&self.stream)?;
        let Some(t) = self.timing.take() else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(t.log.len());
        for (i, (s, g)) in t.log.iter().enumerate() {
            out.push((
                s.clone(),
                *g,
                self.hip.elapsed_ms(&t.ev[2 * i], &t.ev[2 * i + 1])?,
            ));
        }
        self.tpool = t.ev;
        Ok(out)
    }

    /// INK8: `ink_p2p_xchg` (sum = the reduce, else the head gather), the peer's operand read over
    /// P2P, the call-numbered handshake on the two ranks' link words.
    #[allow(clippy::too_many_arguments)]
    fn xchg(
        &mut self,
        own: (u64, u64),
        peer: (u64, u64),
        out: (u64, u64),
        rows: u64,
        n0: u64,
        n1: u64,
        sum: bool,
        link: (u64, u64),
    ) -> anyhow::Result<()> {
        let cols = if sum { n0 } else { n0 + n1 };
        // INK15: 16 bytes a peer load (`ink_pf`'s ink_p2p_xchg_v4, the parent's protocol and
        // values) when every stride and base allows it
        // (h4: at <= 8 rows -- the verify chain, the decode head gather -- it was not faster)
        let v4 = self.pf
            && rows > 8
            && cols % 4 == 0
            && n0 % 4 == 0
            && [own.1, peer.1, out.1].iter().all(|l| l % 4 == 0)
            && [own.0, peer.0, out.0].iter().all(|a| a % 16 == 0);
        // INK36 `ov`: the exchange beside the other half's compute takes at most `p36_xw`
        // workgroups (a grid-stride loop: the same element, the same one add -- value-neutral)
        let cap = if self.ov_live { self.p36_xw } else { 1024 };
        let wg = if v4 {
            (rows * cols / 4).div_ceil(256).clamp(1, cap)
        } else {
            (rows * cols).div_ceil(256).clamp(1, cap)
        };
        let link = (link.0 + self.link_off, link.1 + self.link_off);
        self.launch(
            if v4 {
                "ink_p2p_xchg_v4"
            } else {
                "ink_p2p_xchg"
            },
            [wg, 1, 1],
            256,
            &[
                A::P(own.0),
                pi(own.1),
                A::P(peer.0),
                pi(peer.1),
                A::P(out.0),
                pi(out.1),
                pi(rows),
                pi(n0),
                pi(n1),
                A::I(i32::from(sum)),
                A::P(link.0),
                A::P(link.1),
            ],
        )
    }

    // ---- bodies (the harness's `Card` methods)

    /// INK16: the column-lane cell for this GEMM, when `cl` is on, [`cl_pick`] names one and the
    /// body's load law holds (K % 64, A 16-byte aligned with lda = K % 4, weight rows aligned to
    /// `walign` bytes: 8 for the 8-bit record's 8-byte loads, 16 for bf16's); a picked cell that
    /// fails the law runs the pf tile and is counted (`cl_n[1]`).
    fn cl_cell(
        &mut self,
        a: u64,
        m: u64,
        n: u64,
        k: u64,
        w: u64,
        walign: u64,
    ) -> Option<(u64, u64)> {
        if !self.cl {
            return None;
        }
        let cell = cl_pick(m, n)?;
        let row_bytes = if walign == 8 { k } else { 2 * k };
        if k % 64 == 0 && k % 4 == 0 && a % 16 == 0 && w % walign == 0 && row_bytes % walign == 0 {
            self.cl_n[0] += 1;
            Some(cell)
        } else {
            self.cl_n[1] += 1;
            None
        }
    }

    /// INK19 (`cl8`): the column-lane cell r1n1 for a 2..8-row GEMV when `cl` is on and the load
    /// law holds (as [`Card::cl_cell`]; a miss keeps the GEMV, counted `cl_n[1]`).
    fn cl8_cell(&mut self, a: u64, k: u64, w: u64, walign: u64) -> Option<(u64, u64)> {
        if !self.cl {
            return None;
        }
        let row_bytes = if walign == 8 { k } else { 2 * k };
        if k % 64 == 0 && a % 16 == 0 && w % walign == 0 && row_bytes % walign == 0 {
            self.cl_n[0] += 1;
            Some((1, 1))
        } else {
            self.cl_n[1] += 1;
            None
        }
    }

    /// INK25: an 8-bit trunk GEMM of a prefill chunk on the matrix cores: the input quantized once
    /// a visit (int8 a 32-k block, `ink_act_q8_b32`; cached by (a, m, k) until the region resets),
    /// then `ink_gemm_i8_w8` (the contract in `hip/ink_i8.hip`). False = the load law fails (K %
    /// 128, 16-byte aligned A / W rows) -> the caller runs the f32 body (counted `i8_n[2]`).
    #[allow(clippy::too_many_arguments)]
    fn i8_gemm(
        &mut self,
        a: u64,
        m: u64,
        k: u64,
        w: &Tw,
        c: u64,
        ldc: u64,
        acc: bool,
    ) -> anyhow::Result<bool> {
        let n = w.rows();
        // INK29 subsets (numerics bisection): o = the [D, h x HD] row-split projection
        let is_o = n == D && k != D;
        if (self.p29 & P29_I8IN != 0 && is_o) || (self.p29 & P29_I8O != 0 && !is_o) {
            self.p29_n[5] += 1;
            return Ok(false);
        }
        if k % 128 != 0 || a % 16 != 0 || w.addr % 16 != 0 || w.sc % 8 != 0 || w.es != 1 {
            self.i8_n[2] += 1;
            return Ok(false);
        }
        let b16 = self.p29 & P29_B16 != 0;
        // INK-NUM `i8r`: one activation scale a row, wherever INK58's tile runs (its own code cache: a
        // non-tile shape or the fused out_gate quant keeps the b16 codes of `i8_cache`)
        if b16
            && self.num.i8r
            && self.p58 & P58_I8 != 0
            && m >= P58_MIN_ROWS
            && n % P58_I8_TILE.1 == 0
        {
            // INK-ROT: a record the overlay carries runs on its requant (form c) and / or its rotated
            // codes; anything else keeps INK-NUM's per-row path (counted miss)
            if self.num.rot > 0 || self.num.i8c {
                if let Some(&(_, wc, ws)) = self.rot_map.iter().find(|e| e.0 == w.addr) {
                    let (qa, sa) = self.rot_codes(a, m, k)?;
                    let tw = Tw {
                        addr: wc,
                        es: 1,
                        shape: w.shape.clone(),
                        sc: if self.num.i8c { 0 } else { ws },
                    };
                    let swc = if self.num.i8c { ws } else { 0 };
                    self.num_n[3] += 1;
                    return self.i8_gemm_tail(a, m, k, &tw, c, ldc, acc, qa, sa, n, b16, swc);
                }
                // not an overlay record (the drafter's, a global layer's): INK-NUM's unrotated
                // per-row path on its own record and its own code cache
                self.num_n[4] += 1;
            }
            let hit = self
                .i8r_cache
                .iter()
                .find(|e| e.0 == a && e.1 == m && e.2 == k)
                .map(|e| (e.3, e.4));
            let (qa, sa) = match hit {
                Some(x) => x,
                None => {
                    let qa = self.take(Reg::Visit, m * k, "i8r.qa")?;
                    let sa = self.z4(Reg::Visit, m, "i8r.sa")?;
                    self.num_n[2] += 1;
                    self.launch(
                        "ink_num_q8r",
                        [m, 1, 1],
                        256,
                        &[A::P(a), pi(k), A::P(qa), A::P(sa), pi(k)],
                    )?;
                    self.i8_n[1] += 1;
                    self.i8r_cache.push((a, m, k, qa, sa));
                    (qa, sa)
                }
            };
            return self.i8_gemm_tail(a, m, k, w, c, ldc, acc, qa, sa, n, b16, 0);
        }
        let hit = self
            .i8_cache
            .iter()
            .find(|e| e.0 == a && e.1 == m && e.2 == k)
            .map(|e| (e.3, e.4));
        let (qa, sa) = match hit {
            Some(x) => x,
            None => {
                let qa = self.take(Reg::Visit, m * k, "i8.qa")?;
                let sa = self.z4(Reg::Visit, m * k / if b16 { 16 } else { 32 }, "i8.sa")?;
                let qk = if b16 {
                    "ink29_q8_b16"
                } else if self.p29 & P29_LS != 0 {
                    "ink29_q8_ls"
                } else {
                    "ink_act_q8_b32_v2"
                };
                if qk != "ink_act_q8_b32_v2" {
                    self.p29_n[4] += 1;
                }
                self.launch(
                    qk,
                    [(m * k / 8).div_ceil(256), 1, 1],
                    256,
                    &[A::P(a), pi(k), A::P(qa), A::P(sa), pi(m), pi(k)],
                )?;
                self.i8_n[1] += 1;
                self.i8_cache.push((a, m, k, qa, sa));
                (qa, sa)
            }
        };
        self.i8_gemm_tail(a, m, k, w, c, ldc, acc, qa, sa, n, b16, 0)
    }

    /// INK-ROT: the per-row codes of `a` [m, k] for the overlay's records -- rotated
    /// (`ink_rot_q8r_h<B>`, one wave a B-block) under `r<B>`, else INK-NUM's `ink_num_q8r`; cached
    /// by (a, m, k) until the region resets.
    fn rot_codes(&mut self, a: u64, m: u64, k: u64) -> anyhow::Result<(u64, u64)> {
        if let Some(e) = self
            .rot_cache
            .iter()
            .find(|e| e.0 == a && e.1 == m && e.2 == k)
        {
            return Ok((e.3, e.4));
        }
        let qa = self.take(Reg::Visit, m * k, "rot.qa")?;
        let sa = self.z4(Reg::Visit, m, "rot.sa")?;
        self.num_n[2] += 1;
        if self.num.rot > 0 {
            let b = u64::from(self.num.rot);
            let sg = self
                .rot_sg
                .iter()
                .find(|e| e.0 == k)
                .map(|e| e.1)
                .with_context(|| format!("INK-ROT: no channel signs for K {k}"))?;
            ensure!(
                k % b == 0 && k / b <= 32,
                "INK-ROT: K {k} is not a whole number of <= 32 blocks of {b}"
            );
            self.launch(
                &format!("ink_rot_q8r_h{b}"),
                [m, 1, 1],
                (32 * (k / b)) as u32,
                &[A::P(a), pi(k), A::P(sg), A::P(qa), A::P(sa), pi(k)],
            )?;
        } else {
            self.launch(
                "ink_num_q8r",
                [m, 1, 1],
                256,
                &[A::P(a), pi(k), A::P(qa), A::P(sa), pi(k)],
            )?;
        }
        self.i8_n[1] += 1;
        self.rot_cache.push((a, m, k, qa, sa));
        Ok((qa, sa))
    }

    /// INK25 / INK58 / INK-NUM: the trunk GEMM's launch after the activation quant (`qa`, `sa`).
    #[allow(clippy::too_many_arguments)]
    fn i8_gemm_tail(
        &mut self,
        _a: u64,
        m: u64,
        k: u64,
        w: &Tw,
        c: u64,
        ldc: u64,
        acc: bool,
        qa: u64,
        sa: u64,
        n: u64,
        b16: bool,
        swc: u64,
    ) -> anyhow::Result<bool> {
        let kx = if b16 || self.p29 & P29_KX == 0 {
            None
        } else {
            kx_slices(m, n, k)
        };
        // INK58 `i8`: the LDS-staged b16 tile (byte-equal) on a >= 128-row chunk with whole 64-column tiles
        let p58 = b16 && self.p58 & P58_I8 != 0 && m >= P58_MIN_ROWS && n % P58_I8_TILE.1 == 0;
        if b16 && self.p58 & P58_I8 != 0 && !p58 {
            self.p58_n[2] += 1;
        }
        // INK-NUM `i8r`: a per-row-scaled chunk runs the per-row twin of INK58's tile (same grid / block)
        let i8r = p58 && self.num.i8r;
        let (sym, grid, block) = match kx {
            _ if i8r => {
                self.num_n[1] += 1;
                (
                    if swc != 0 {
                        "ink_num_i8r_m2n1_g4x4_c".to_string()
                    } else {
                        "ink_num_i8r_m2n1_g4x4_b".to_string()
                    },
                    [n / P58_I8_TILE.1, m.div_ceil(P58_I8_TILE.0), 1],
                    512,
                )
            }
            _ if p58 => {
                self.p58_n[0] += 1;
                (
                    "ink58_i8l_m2n1_g4x4".to_string(),
                    [n / P58_I8_TILE.1, m.div_ceil(P58_I8_TILE.0), 1],
                    512,
                )
            }
            Some(sl) => {
                self.p29_n[0] += 1;
                (
                    format!("ink29_gemm_i8_kx{sl}"),
                    [n.div_ceil(16), m.div_ceil(16), 1],
                    32 * sl as u32,
                )
            }
            None => {
                let (g, b) = i8_grid(m, n);
                let s = if b16 {
                    "ink29_gemm_i8b16"
                } else {
                    "ink_gemm_i8_w8"
                };
                (s.to_string(), g, b)
            }
        };
        self.launch(
            &sym,
            grid,
            block,
            &[
                A::P(qa),
                A::P(sa),
                A::P(w.addr),
                pi(k),
                A::P(w.sc),
                pi(k / 32),
            ]
            .into_iter()
            // `ink_num_i8r_*`: the per-column scale pointer (0 = the `_b` form, which never reads it)
            .chain(i8r.then_some(A::P(swc)))
            .chain([A::P(c), pi(ldc), pi(m), pi(n), pi(k), A::I(i32::from(acc))])
            .collect::<Vec<_>>(),
        )?;
        self.i8_n[0] += 1;
        // the output never aliases a cached input; drop any that it overlaps anyway
        let end = c + 4 * ((m - 1) * ldc + n);
        self.i8_cache
            .retain(|e| e.0 + 4 * e.1 * e.2 <= c || e.0 >= end);
        self.i8r_cache
            .retain(|e| e.0 + 4 * e.1 * e.2 <= c || e.0 >= end);
        self.rot_cache
            .retain(|e| e.0 + 4 * e.1 * e.2 <= c || e.0 >= end);
        Ok(true)
    }

    /// INK29 `bw`: a bf16 projection of a prefill chunk (the global layers) on the bf16 matrix
    /// cores (`ink29_gemm_bw_s<S>`, S = k / 768). False = the load law fails -> the f32 bodies.
    #[allow(clippy::too_many_arguments)]
    fn bw_gemm(
        &mut self,
        a: u64,
        m: u64,
        k: u64,
        w: &Tw,
        c: u64,
        ldc: u64,
        acc: bool,
    ) -> anyhow::Result<bool> {
        let n = w.rows();
        let Some(sl) = bw_slices(k) else {
            return Ok(false);
        };
        if a % 16 != 0 || w.addr % 16 != 0 || w.es != 2 {
            return Ok(false);
        }
        // INK58 `bw`: 4 n-subtiles a wave on one converted activation fragment (byte-equal)
        if self.p58 & P58_BW != 0 {
            if m >= P58_MIN_ROWS && n % P58_BW_COLS == 0 && (sl == 2 || sl == 3) {
                self.launch(
                    &format!("ink58_bw_t4_s{sl}"),
                    [n / P58_BW_COLS, m.div_ceil(16), 1],
                    32 * sl as u32,
                    &[
                        A::P(a),
                        pi(k),
                        A::P(w.addr),
                        pi(k),
                        A::P(c),
                        pi(ldc),
                        pi(m),
                        pi(n),
                        pi(k),
                        A::I(i32::from(acc)),
                    ],
                )?;
                self.p29_n[1] += 1;
                self.p58_n[1] += 1;
                return Ok(true);
            }
            self.p58_n[2] += 1;
        }
        self.launch(
            &format!("ink29_gemm_bw_s{sl}"),
            [n.div_ceil(16), m.div_ceil(16), 1],
            32 * sl as u32,
            &[
                A::P(a),
                pi(k),
                A::P(w.addr),
                pi(k),
                A::P(c),
                pi(ldc),
                pi(m),
                pi(n),
                pi(k),
                A::I(i32::from(acc)),
            ],
        )?;
        self.p29_n[1] += 1;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &mut self,
        a: u64,
        m: u64,
        k: u64,
        w: &Tw,
        c: u64,
        ldc: u64,
        acc: bool,
    ) -> anyhow::Result<()> {
        let n = w.rows();
        ensure!(
            w.shape.iter().skip(1).product::<u64>() == k && k % 32 == 0,
            "gemm K {k} vs {:?}",
            w.shape
        );
        let gemv = self.fast && m <= 8 && k % 256 == 0;
        // INK19 (`cl8`): 2..8 rows on the column-lane cell r1n1 (8 rows a workgroup, 32 columns)
        // below N 8,192 (h7 census: the local q..v GEMV at N 4,300 M 8 97 -> 71 us, M 2 43 -> 36;
        // the head half (N 100k) LOSES on it at every M: 979 -> 1,223 us at M 8)
        let cl8 = gemv && m >= 2 && n <= CL8_MAX_N && self.fuse & FUSE_CL8 != 0;
        ensure!(
            !gemv || w.addr % 16 == 0,
            "gemv: weight at {:#x} not 16-byte aligned",
            w.addr
        );
        if w.sc != 0 && !gemv && self.i8_live && self.i8_gemm(a, m, k, w, c, ldc, acc)? {
            return Ok(());
        }
        if w.sc == 0
            && !gemv
            && self.p29_live
            && self.p29 & P29_BW != 0
            && self.bw_gemm(a, m, k, w, c, ldc, acc)?
        {
            return Ok(());
        }
        if w.sc != 0 {
            // INK14: the 8-bit trunk record (int8 codes + bf16 scales a 32-k block); the same
            // routes as the bf16 weight (the 16-wide tile at N <= 1,024)
            ensure!(
                w.es == 1 && w.sc % 16 == 0,
                "gemm: an 8-bit record with es {}",
                w.es
            );
            let narrow =
                gemv && self.fuse & FUSE_GEMV != 0 && (n <= 1024 || self.fuse & FUSE_G16 != 0);
            let gw = if narrow { 16 } else { 64 };
            let cell8 = if cl8 {
                self.cl8_cell(a, k, w.addr, 8)
            } else {
                None
            };
            if (!gemv && self.pf) || cell8.is_some() {
                if let Some((rm, rn)) = cell8.or_else(|| self.cl_cell(a, m, n, k, w.addr, 8)) {
                    return self.launch(
                        &format!("ink_gemm_cl_f32_w8_r{rm}n{rn}"),
                        [n.div_ceil(32 * rn), m.div_ceil(8 * rm), 1],
                        256,
                        &[
                            A::P(a),
                            pi(k),
                            A::P(w.addr),
                            pi(k),
                            A::P(w.sc),
                            pi(k / 32),
                            A::P(c),
                            pi(ldc),
                            pi(m),
                            pi(n),
                            pi(k),
                            A::I(i32::from(acc)),
                        ],
                    );
                }
                let (tm, tn) = pf_tile(m, n);
                return self.launch(
                    &format!("ink_gemm_pf_f32_w8_t{tm}x{tn}"),
                    [n.div_ceil(tn), m.div_ceil(tm), 1],
                    256,
                    &[
                        A::P(a),
                        pi(k),
                        A::P(w.addr),
                        pi(k),
                        A::P(w.sc),
                        pi(k / 32),
                        A::P(c),
                        pi(ldc),
                        pi(m),
                        pi(n),
                        pi(k),
                        A::I(i32::from(acc)),
                    ],
                );
            }
            return self.launch(
                match (gemv, narrow) {
                    (true, true) => "ink_gemv_n16_f32_w8",
                    (true, false) => "ink_gemv_f32_w8",
                    _ => "ink_gemm_f32_w8",
                },
                [n.div_ceil(gw), if gemv { 1 } else { m.div_ceil(64) }, 1],
                256,
                &[
                    A::P(a),
                    pi(k),
                    A::P(w.addr),
                    pi(k),
                    A::P(w.sc),
                    pi(k / 32),
                    A::P(c),
                    pi(ldc),
                    pi(m),
                    pi(n),
                    pi(k),
                    A::I(i32::from(acc)),
                ],
            );
        }
        // INK10 task 2: the narrow tiles (16 / 32 columns a workgroup, three k-tiles in flight)
        // (h2: the 32-wide tile LOST at N 3,328 / 4,352 -- those GEMVs already sit near the
        // capped read rate; the 16-wide one wins at N 512 / 576, 8 -> 32 workgroups)
        let narrow = gemv && self.fuse & FUSE_GEMV != 0 && (k / 256) % 3 == 0 && n <= 1024;
        let gw = if narrow { 16 } else { 64 };
        let cell8 = if cl8 {
            self.cl8_cell(a, k, w.addr, 16)
        } else {
            None
        };
        if (!gemv && self.pf) || cell8.is_some() {
            if let Some((rm, rn)) = cell8.or_else(|| self.cl_cell(a, m, n, k, w.addr, 16)) {
                return self.launch(
                    &format!("ink_gemm_cl_f32_bf16_r{rm}n{rn}"),
                    [n.div_ceil(32 * rn), m.div_ceil(8 * rm), 1],
                    256,
                    &[
                        A::P(a),
                        pi(k),
                        A::P(w.addr),
                        pi(k),
                        A::P(c),
                        pi(ldc),
                        pi(m),
                        pi(n),
                        pi(k),
                        A::I(i32::from(acc)),
                    ],
                );
            }
            let (tm, tn) = pf_tile(m, n);
            return self.launch(
                &format!("ink_gemm_pf_f32_bf16_t{tm}x{tn}"),
                [n.div_ceil(tn), m.div_ceil(tm), 1],
                256,
                &[
                    A::P(a),
                    pi(k),
                    A::P(w.addr),
                    pi(k),
                    A::P(c),
                    pi(ldc),
                    pi(m),
                    pi(n),
                    pi(k),
                    A::I(i32::from(acc)),
                ],
            );
        }
        self.launch(
            match (gemv, narrow, gw) {
                (true, true, _) => "ink_gemv_n16_f32_bf16",
                (true, false, _) => "ink_gemv_f32_bf16",
                _ => "ink_gemm_f32_bf16",
            },
            [n.div_ceil(gw), if gemv { 1 } else { m.div_ceil(64) }, 1],
            256,
            &[
                A::P(a),
                pi(k),
                A::P(w.addr),
                pi(k),
                A::P(c),
                pi(ldc),
                pi(m),
                pi(n),
                pi(k),
                A::I(i32::from(acc)),
            ],
        )
    }

    /// INK11: `ink_gemv3_f32_bf16` -- up to three `(a, w, c, n)` GEMVs (`a` `[m, D]` f32, `c`
    /// `[m, n]` f32, row stride n) in one launch.
    fn gemv3(&mut self, m: u64, segs: &[(u64, &Tw, u64, u64)]) -> anyhow::Result<()> {
        ensure!(
            (1..=3).contains(&segs.len()) && m <= 8 && self.fast,
            "gemv3: {} segments at m {m}",
            segs.len()
        );
        if m >= CL8_GEMV3_MIN_M && segs[0].1.sc == 0 && self.fuse & FUSE_CL8 != 0 && self.cl {
            // INK19 (`cl8`): each segment its own column-lane launch (each output the same sum) --
            // the bf16 triple at 8 rows only (h7: 136 -> 106 us; the 8-bit triple and fewer rows
            // lose to the one-launch GEMV: three launches)
            for &(a, w, c, n) in segs {
                self.gemm(a, m, D, w, c, n, false)?;
            }
            return Ok(());
        }
        let mut blob = Vec::with_capacity(120);
        let get = |i: usize| segs.get(i).copied();
        // INK14: the 8-bit trunk's form carries the scale pointers after the code pointers
        let w8 = segs[0].1.sc != 0;
        ensure!(
            segs.iter().all(|s| (s.1.sc != 0) == w8),
            "gemv3: mixed bf16 / 8-bit segments"
        );
        for i in 0..3 {
            blob.extend_from_slice(&get(i).map_or(0, |s| s.0).to_le_bytes());
        }
        for i in 0..3 {
            let w = get(i).map_or(0, |s| s.1.addr);
            ensure!(w % 16 == 0, "gemv3: weight at {w:#x} not 16-byte aligned");
            blob.extend_from_slice(&w.to_le_bytes());
        }
        if w8 {
            for i in 0..3 {
                let w = get(i).map_or(0, |s| s.1.sc);
                ensure!(w % 16 == 0, "gemv3: scales at {w:#x} not 16-byte aligned");
                blob.extend_from_slice(&w.to_le_bytes());
            }
        }
        for i in 0..3 {
            blob.extend_from_slice(&get(i).map_or(0, |s| s.2).to_le_bytes());
        }
        let mut tiles = 0;
        for i in 0..3 {
            let n = get(i).map_or(0, |s| s.3);
            if let Some(sg) = get(i) {
                ensure!(
                    sg.1.rows() == n && sg.1.shape.iter().skip(1).product::<u64>() == D,
                    "gemv3 shape"
                );
            }
            tiles += n.div_ceil(64);
            blob.extend_from_slice(&u32::try_from(n)?.to_le_bytes());
        }
        for i in 0..3 {
            blob.extend_from_slice(&u32::try_from(get(i).map_or(0, |s| s.3))?.to_le_bytes());
        }
        self.launch(
            if w8 {
                "ink_gemv3_f32_w8"
            } else {
                "ink_gemv3_f32_bf16"
            },
            [tiles, 1, 1],
            256,
            &[A::Blob(blob), pi(D), pi(m), pi(D)],
        )
    }

    /// INK11: `ink_depth_mq` -- the depth attend over `states` for `4 g` queries `q0 + j D`
    /// (no gains) into `o0 + j t D` (pass region).
    fn depth_mq(&mut self, t: u64, states: &[u64], q0: u64, g: u64) -> anyhow::Result<u64> {
        ensure!(states.len() <= 8 && t <= 8, "depth_mq");
        let o0 = self.z4(Reg::Pass, 4 * g * t * D, "msg.all")?;
        let mut blob = Vec::with_capacity(64);
        for i in 0..8 {
            blob.extend_from_slice(&states.get(i).copied().unwrap_or(0).to_le_bytes());
        }
        self.launch(
            "ink_depth_mq",
            [t, g, 1],
            256,
            &[
                A::Blob(blob),
                pi(states.len() as u64),
                A::P(q0),
                pi(D),
                A::P(o0),
                A::L(i64::try_from(t * D)?),
                pi(D),
                pi(D),
                A::F(EPS),
            ],
        )?;
        Ok(o0)
    }

    /// `depth(states, queries, gains)` -> one `[T, D]` output a query (visit region).
    fn depth(
        &mut self,
        t: u64,
        states: &[u64],
        queries: &[u64],
        gains: Option<&[u64]>,
    ) -> anyhow::Result<Vec<u64>> {
        ensure!(
            states.len() <= 8 && queries.len() <= 4,
            "depth: {} states {} queries",
            states.len(),
            queries.len()
        );
        let nq = queries.len();
        let mut outs = Vec::with_capacity(nq);
        for _ in 0..nq {
            outs.push(self.z4(Reg::Visit, t * D, "depth.out")?);
        }
        self.depth_to(t, states, queries, gains, &outs)?;
        Ok(outs)
    }

    /// [`Card::depth`] into given (zeroed) outputs (DMA-WIRE: a slab's rows; every state, query output
    /// address offset by the slab's first row).
    fn depth_to(
        &mut self,
        t: u64,
        states: &[u64],
        queries: &[u64],
        gains: Option<&[u64]>,
        outs: &[u64],
    ) -> anyhow::Result<()> {
        let nq = queries.len();
        ensure!(outs.len() == nq && states.len() <= 8 && nq <= 4, "depth_to");
        let mut blob = Vec::with_capacity(160);
        for i in 0..8 {
            blob.extend_from_slice(&states.get(i).copied().unwrap_or(0).to_le_bytes());
        }
        for i in 0..4 {
            blob.extend_from_slice(&queries.get(i).copied().unwrap_or(0).to_le_bytes());
        }
        for i in 0..4 {
            blob.extend_from_slice(&outs.get(i).copied().unwrap_or(0).to_le_bytes());
        }
        for i in 0..4 {
            let g = gains.and_then(|g| g.get(i).copied()).unwrap_or(0);
            blob.extend_from_slice(&g.to_le_bytes());
        }
        self.launch(
            "ink_depth_attend",
            [t, 1, 1],
            256,
            &[
                A::Blob(blob),
                pi(states.len() as u64),
                pi(nq as u64),
                pi(D),
                pi(D),
                A::F(EPS),
            ],
        )
    }

    /// DMA-WIRE: the first slab's rows h = floor(t / 2) to 64 rows: `[0, h)`, `[h, t)` (h x 4,608 B
    /// on the wire's 4 KiB grid),
    /// so BOTH slabs keep > MG_MIN_ROWS rows at t >= DW_MIN_ROWS (a slab of <= 127 rows ran the
    /// message gate's 3-launch chain, whose bytes differ from `ink_mg_t16_n768`'s: hold r4pf, a
    /// 300-row chunk cut 192 + 108 moved 7 / 7 pfc rows).
    fn dw_cut(t: u64) -> u64 {
        (t / 2) / 64 * 64
    }

    /// DMA-WIRE: the producer side of a prefill reduce on the wire: the own partial's bf16 rows
    /// (`ink_dw_round`, a slab at a time, into the wire's send slot) and each slab handed to the
    /// wire. Returns the bf16 rows (the send slot: the consumer folds them with the peer's).
    fn dw_send(&mut self, partial: u64, t: u64) -> anyhow::Result<u64> {
        // DMA-WIRE2: the bf16 rows go straight into the wire's send slot (the peer pulls them; the
        // slot carries the 4 KiB slack of the last slab's rounded copy)
        let w = self.dw.as_mut().context("dw: no wire")?;
        let t0 = std::time::Instant::now();
        let plan = w.send_slabs(self.hip, &self.stream, D * 2, t, Self::dw_cut(t))?;
        let own16 = w.send_slot()?;
        let (pw, ps) = w.pulled_word()?.unwrap_or((0, 0));
        self.dw_ns[0] += t0.elapsed().as_nanos() as u64;
        for (k, &(r0, r1)) in plan.slabs.iter().enumerate() {
            let n = (r1 - r0) * D;
            self.launch(
                "ink_dw_round",
                [(n / 8).div_ceil(256).min(1024), 1, 1],
                256,
                &[
                    A::P(partial + r0 * D * 4),
                    A::P(own16 + r0 * D * 2),
                    A::L(i64::try_from(n)?),
                    A::P(pw),
                    A::I(ps as i32),
                ],
            )?;
            // DMA-WIRE2: the rows past L2 before the peer's copy engine reads them
            self.launch("ink_dw_wb", [1, 1, 1], 32, &[])?;
            self.flush_z()?;
            let w = self.dw.as_mut().context("dw: no wire")?;
            let t0 = std::time::Instant::now();
            w.ready(self.hip, &self.stream, k)?;
            self.dw_ns[1] += t0.elapsed().as_nanos() as u64;
        }
        self.dw_n[0] += 1;
        Ok(own16)
    }

    /// INK-WAVE: the selected open call's count.
    fn dw_call(&self) -> anyhow::Result<u32> {
        Ok(self
            .dw
            .as_ref()
            .and_then(|w| w.open_plan())
            .context("dw: no open call")?
            .s)
    }

    /// INK-WAVE: the second chunk's arena (a pass region + a visit region, the sizes of the first): the work
    /// allocation is replaced by one of twice the size (before any take, after `fuse` is resolved).
    fn wv_init(&mut self) -> anyhow::Result<()> {
        if self.fuse & FUSE_WV == 0 || self.pass2.cap != 0 {
            return Ok(());
        }
        ensure!(
            self.pass.top == 0 && self.visit.top == 0 && self.pass.high == 0,
            "wv: the arena grows only before its first take"
        );
        let (p, v) = (self.pass.cap, self.visit.cap);
        let w = self.hip.malloc(2 * (p + v))?;
        self.hip.memset(&w, 0, &self.stream)?;
        self.hip.sync_stream(&self.stream)?;
        self.work = w;
        self.visit2 = Bump {
            off: p + v,
            cap: v,
            top: 0,
            high: 0,
        };
        self.pass2 = Bump {
            off: p + 2 * v,
            cap: p,
            top: 0,
            high: 0,
        };
        Ok(())
    }

    /// INK-WAVE: switch the current chunk of a pair (pass + visit regions, the dirty extent, tap rows).
    fn wv_swap(&mut self, tap_rows: u64) -> anyhow::Result<()> {
        ensure!(
            self.wv_live && self.pass2.cap != 0,
            "wv: a swap outside a pair"
        );
        self.flush_z()?;
        self.i8_cache.clear();
        self.i8r_cache.clear();
        self.rot_cache.clear();
        std::mem::swap(&mut self.visit, &mut self.visit2);
        std::mem::swap(&mut self.pass, &mut self.pass2);
        std::mem::swap(&mut self.hg_high, &mut self.hg_high2);
        self.wv_b = !self.wv_b;
        if let Some((tb, tp)) = self.tapdev {
            let d = tap_rows * D * 4;
            self.tapdev = Some((if self.wv_b { tb + d } else { tb - d }, tp));
        }
        Ok(())
    }

    /// DMA-WIRE: the open call's slabs.
    fn dw_slabs(&self) -> anyhow::Result<Vec<(u64, u64)>> {
        Ok(self
            .dw
            .as_ref()
            .and_then(|w| w.open_plan())
            .context("dw: no open call")?
            .slabs
            .clone())
    }

    /// DMA-WIRE: the consumer of one slab: wait it, then `ink_dw_sconv` over its rows (the fold of own +
    /// peer inside the sconv's reads); the last slab writes the conv state and acks the slot.
    #[allow(clippy::too_many_arguments)]
    fn dw_sconv(
        &mut self,
        k: usize,
        own16: u64,
        w: u64,
        st_in: u64,
        st_out: u64,
        resid: u64,
        o: u64,
    ) -> anyhow::Result<()> {
        let slabs = self.dw_slabs()?;
        let (r0, r1) = slabs[k];
        let last = k + 1 == slabs.len();
        self.flush_z()?;
        let wire = self.dw.as_mut().context("dw: no wire")?;
        let t0 = std::time::Instant::now();
        wire.wait_slab(self.hip, &self.stream, k)?;
        self.dw_ns[2] += t0.elapsed().as_nanos() as u64;
        let slot = wire.slot_addr()?;
        let (fw, fs) = wire.flag_word(k)?;
        // INK-WAVE pricing probe: the kernel spins on no flag
        let fw = if wire.probe > 0 { 0 } else { fw };
        // the last slab's kernel acks the receive slot itself (its grid's C = D % 256 == 0: no early exit)
        let (aw_ctr, aw_ack, aw_s) = if last { wire.ack_ticket()? } else { (0, 0, 0) };
        self.launch(
            "ink_dw_sconv",
            [D.div_ceil(256), (r1 - r0).div_ceil(64), 1],
            256,
            &[
                A::P(own16),
                A::P(slot),
                pi(D),
                A::P(w),
                A::P(st_in),
                A::P(if last { st_out } else { 0 }),
                A::P(resid),
                pi(D),
                A::P(o),
                pi(D),
                pi(r0),
                pi(r1),
                pi(D),
                A::P(fw),
                A::I(fs as i32),
                A::P(aw_ctr),
                A::P(aw_ack),
                A::I(aw_s as i32),
            ],
        )?;
        if last {
            self.flush_z()?;
            let wire = self.dw.as_mut().context("dw: no wire")?;
            let t0 = std::time::Instant::now();
            wire.finish(self.hip, &self.stream, true)?;
            self.dw_ns[3] += t0.elapsed().as_nanos() as u64;
        }
        Ok(())
    }

    fn rmsnorm(
        &mut self,
        reg: Reg,
        x: u64,
        rows: u64,
        cols: u64,
        gain: u64,
    ) -> anyhow::Result<u64> {
        let o = self.z4(reg, rows * cols, "rmsnorm.out")?;
        self.launch(
            "ink_rmsnorm",
            [rows, 1, 1],
            256,
            &[
                A::P(x),
                pi(cols),
                A::P(gain),
                A::P(o),
                pi(cols),
                pi(cols),
                A::F(EPS),
            ],
        )?;
        Ok(o)
    }

    fn msg_gate(&mut self, h: u64, rows: u64, m: u64, g: &Gate) -> anyhow::Result<u64> {
        let o = self.z4(Reg::Visit, rows * D, "msg.out")?;
        self.msg_gate_to(h, rows, m, g, o)
    }

    /// [`Card::msg_gate`] into a given (zeroed) `o` (DMA-WIRE: a slab's rows of the visit's gate).
    fn msg_gate_to(&mut self, h: u64, rows: u64, m: u64, g: &Gate, o: u64) -> anyhow::Result<u64> {
        if self.fast {
            // INK9: ink_msg_z + ink_msg_out (the parent's order, byte-equal)
            let chain = rows > 8
                && self.p35_live
                && self.p35 & P35_MZS != 0
                && self.p37 & (P37_GLUE | P37_GLUE8) != 0;
            if self.fuse & FUSE_MG != 0 && chain {
                if rows > MG_MIN_ROWS {
                    // INK-MSG `mg`: norm2 + the bws_s6 z GEMM + msg_out_r8 in one launch (byte-equal)
                    self.mg_n[0] += 1;
                    self.launch(
                        "ink_mg_t16_n768",
                        [rows.div_ceil(16), 1, 1],
                        768,
                        &[
                            A::P(h),
                            pi(D),
                            A::P(m),
                            pi(D),
                            A::P(g.down),
                            A::P(g.forget),
                            A::P(g.gain),
                            A::P(o),
                            pi(D),
                            pi(rows),
                            A::F(EPS),
                        ],
                    )?;
                    return Ok(o);
                }
                self.mg_n[1] += 1;
            }
            let z = self.z4(Reg::Visit, rows * 64, "msg.z")?;
            if rows > 8 && self.p35_live && self.p35 & P35_MZS != 0 {
                // INK35 `mzs`: the normed pair, then the hi + lo bf16 matrix-core GEMM
                let nz = self.take(Reg::Visit, rows * 2 * D * 4, "msg.norm2")?;
                self.launch(
                    "ink29_msg_norm2",
                    [rows, 1, 1],
                    256,
                    &[A::P(h), pi(D), A::P(m), pi(D), A::P(nz), A::F(EPS)],
                )?;
                self.launch(
                    "ink35_gemm_bws_s6",
                    [64 / 16, rows.div_ceil(16), 1],
                    32 * 6,
                    &[
                        A::P(nz),
                        pi(2 * D),
                        A::P(g.down),
                        pi(2 * D),
                        A::P(z),
                        pi(64),
                        pi(rows),
                        pi(64),
                        pi(2 * D),
                        A::I(0),
                    ],
                )?;
                self.p35_n += 1;
            } else if rows > 8 && self.p29 & P29_MZB != 0 {
                // INK29 `mzb`: the normed pair, then the bf16 matrix-core GEMM (K 4,608 = 6 slices)
                let nz = self.take(Reg::Visit, rows * 2 * D * 4, "msg.norm2")?;
                self.launch(
                    "ink29_msg_norm2",
                    [rows, 1, 1],
                    256,
                    &[A::P(h), pi(D), A::P(m), pi(D), A::P(nz), A::F(EPS)],
                )?;
                self.launch(
                    "ink29_gemm_bw_s6",
                    [64 / 16, rows.div_ceil(16), 1],
                    32 * 6,
                    &[
                        A::P(nz),
                        pi(2 * D),
                        A::P(g.down),
                        pi(2 * D),
                        A::P(z),
                        pi(64),
                        pi(rows),
                        pi(64),
                        pi(2 * D),
                        A::I(0),
                    ],
                )?;
                self.p29_n[1] += 1;
            } else {
                // INK29 `mz`: the same bytes, the Wd windows prefetched (prefill rows)
                self.launch(
                    if rows > 8 && self.p29 & P29_MZ != 0 {
                        "ink29_msg_z_p"
                    } else {
                        "ink_msg_z"
                    },
                    [rows, 8, 1],
                    256,
                    &[
                        A::P(h),
                        pi(D),
                        A::P(m),
                        pi(D),
                        A::P(g.down),
                        A::P(z),
                        A::F(EPS),
                    ],
                )?;
            }
            if rows > 8 && self.p35_live && self.p37 & (P37_GLUE | P37_GLUE8) != 0 {
                // INK37 `glue`: the same bytes, the column's weights loaded once per 8 rows
                self.p37_n[1] += 1;
                self.launch(
                    "ink37_msg_out_r8",
                    [D / 64, rows.div_ceil(8), 1],
                    64,
                    &[
                        A::P(h),
                        pi(D),
                        A::P(m),
                        pi(D),
                        A::P(z),
                        A::P(g.forget),
                        A::P(g.gain),
                        A::P(o),
                        pi(D),
                        pi(D),
                        pi(rows),
                    ],
                )?;
                return Ok(o);
            }
            self.launch(
                "ink_msg_out",
                [D / 64, rows, 1],
                64,
                &[
                    A::P(h),
                    pi(D),
                    A::P(m),
                    pi(D),
                    A::P(z),
                    A::P(g.forget),
                    A::P(g.gain),
                    A::P(o),
                    pi(D),
                ],
            )?;
            return Ok(o);
        }
        self.launch(
            "ink_msg_gate",
            [rows, 1, 1],
            256,
            &[
                A::P(h),
                pi(D),
                A::P(m),
                pi(D),
                A::P(g.down),
                A::P(g.forget),
                A::P(g.gain),
                A::P(o),
                pi(D),
                A::F(EPS),
            ],
        )?;
        Ok(o)
    }

    /// INK10: `ink_xsd` -- (the push reduce's consumer: own + the peer's pushed rows from site
    /// `xs = (site, flags, per_row)`) + the sconv of row t at state slot `rseq[t]` (+ resid) into
    /// `o`, then the depth attend over `states` (the last one is `o`) for `queries` into `outs`.
    #[allow(clippy::too_many_arguments)]
    fn xsd(
        &mut self,
        own: u64,
        xs: Option<(u64, u64, bool)>,
        t: u64,
        w: u64,
        st: u64,
        rseq: u64,
        resid: u64,
        o: u64,
        states: &[u64],
        queries: &[u64],
        gains: Option<&[u64]>,
        outs: &[u64],
        chain: Option<(u64, bool)>,
    ) -> anyhow::Result<()> {
        ensure!(
            states.len() <= 8 && queries.len() <= 4 && outs.len() == queries.len() && t <= 8,
            "xsd: {} states {} queries t {t}",
            states.len(),
            queries.len()
        );
        ensure!(self.fz != 0, "xsd: no fuse words");
        let mut blob = Vec::with_capacity(160);
        for i in 0..8 {
            blob.extend_from_slice(&states.get(i).copied().unwrap_or(0).to_le_bytes());
        }
        for i in 0..4 {
            blob.extend_from_slice(&queries.get(i).copied().unwrap_or(0).to_le_bytes());
        }
        for i in 0..4 {
            blob.extend_from_slice(&outs.get(i).copied().unwrap_or(0).to_le_bytes());
        }
        for i in 0..4 {
            let g = gains.and_then(|g| g.get(i).copied()).unwrap_or(0);
            blob.extend_from_slice(&g.to_le_bytes());
        }
        let (site, nfl, per_row) = xs.unwrap_or((0, 0, false));
        let sb = self.fz + site * FZ_SITE;
        let mut args = vec![
            A::P(own),
            pi(D),
            A::P(sb),
            pi(D),
            A::P(sb + FZ_FLAGS),
            A::P(sb + FZ_CTR),
            pi(nfl),
            A::I(i32::from(per_row)),
            A::I(i32::from(xs.is_some())),
            A::P(w),
            A::P(st),
            A::P(rseq),
            A::P(resid),
            pi(D),
            A::P(o),
            pi(D),
            A::Blob(blob),
            pi(states.len() as u64),
            pi(queries.len() as u64),
            pi(D),
            pi(D),
            A::F(EPS),
            A::P(self.fz + FZ_DIAG),
        ];
        let sym = if let Some((hist, commit)) = chain {
            // INK17: the chained rows of one sequence (`ink_xsdc`): + the history entry + the
            // last arriver's counter (none when the verify's commit writes the state)
            args.extend([A::P(hist), A::P(if commit { 0 } else { self.fz + FZ_VT })]);
            if self.fuse & FUSE_XL != 0 {
                "ink_xsdc_l"
            } else if self.fuse & FUSE_WT != 0 {
                args.push(A::P(self.fz + FZ_WT));
                "ink_xsdc_pw"
            } else if self.fuse & FUSE_P30 != 0 {
                "ink_xsdc_p"
            } else {
                "ink_xsdc"
            }
        } else if self.fuse & FUSE_XL != 0 {
            "ink_xsd_l"
        } else if self.fuse & FUSE_WT != 0 {
            args.push(A::P(self.fz + FZ_WT));
            "ink_xsd_pw"
        } else if self.fuse & FUSE_P30 != 0 {
            "ink_xsd_p"
        } else if self.fuse & FUSE_XS2 != 0 {
            "ink_xsd2"
        } else {
            "ink_xsd"
        };
        self.launch(sym, [t, 1, 1], 256, &args)
    }

    /// INK10: up to three message gates `(h, m, gate, gain)` in two launches (`ink_msg_z3` +
    /// `ink_msg_out3n`); a gate with a gain returns its in-normed row, else the raw gate row.
    fn msg_gates(
        &mut self,
        t: u64,
        g: &[(u64, u64, Gate, Option<u64>)],
    ) -> anyhow::Result<Vec<u64>> {
        ensure!(
            !g.is_empty() && g.len() <= 3 && t <= 8 && self.fz != 0,
            "msg_gates"
        );
        let n = g.len();
        let mut zs = Vec::with_capacity(n);
        let mut os = Vec::with_capacity(n);
        let mut nos = Vec::with_capacity(n);
        for (_, _, _, gain) in g {
            zs.push(self.z4(Reg::Visit, t * 64, "msg.z")?);
            os.push(self.z4(Reg::Visit, t * D, "msg.out")?);
            nos.push(if gain.is_some() {
                self.z4(Reg::Visit, t * D, "rmsnorm.out")?
            } else {
                0
            });
        }
        let put = |v: &mut Vec<u8>, f: &dyn Fn(usize) -> u64| {
            for i in 0..3 {
                v.extend_from_slice(&(if i < n { f(i) } else { 0 }).to_le_bytes());
            }
        };
        let mut zb = Vec::with_capacity(96);
        put(&mut zb, &|i| g[i].0);
        put(&mut zb, &|i| g[i].1);
        put(&mut zb, &|i| g[i].2.down);
        put(&mut zb, &|i| zs[i]);
        let p30 = self.fuse & FUSE_P30 != 0;
        self.launch(
            if p30 { "ink_msg_z3_p" } else { "ink_msg_z3" },
            [t, 8, n as u64],
            256,
            &[A::Blob(zb), pi(D), A::F(EPS)],
        )?;
        let mut ob = Vec::with_capacity(192);
        put(&mut ob, &|i| g[i].0);
        put(&mut ob, &|i| g[i].1);
        put(&mut ob, &|i| zs[i]);
        put(&mut ob, &|i| g[i].2.forget);
        put(&mut ob, &|i| g[i].2.gain);
        put(&mut ob, &|i| os[i]);
        put(&mut ob, &|i| g[i].3.unwrap_or(0));
        put(&mut ob, &|i| nos[i]);
        self.launch(
            if p30 {
                "ink_msg_out3n_p"
            } else {
                "ink_msg_out3n"
            },
            [D / 64, t, n as u64],
            64,
            &[A::Blob(ob), pi(D), A::F(EPS), A::P(self.fz + FZ_MSG)],
        )?;
        Ok((0..n)
            .map(|i| if g[i].3.is_some() { nos[i] } else { os[i] })
            .collect())
    }

    /// INK10: the spin-timeout word of the push reduce (0 expected).
    pub fn fuse_diag(&self) -> anyhow::Result<u32> {
        if self.fz == 0 {
            return Ok(0);
        }
        let b = self.read(self.fz + FZ_DIAG, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// INK30 task 4: the `wt` stamps since the last call (spin ticks, kernel ticks, rows), zeroed.
    pub fn fuse_wt_take(&self) -> anyhow::Result<[u64; 3]> {
        if self.fz == 0 || self.fuse & FUSE_WT == 0 {
            return Ok([0; 3]);
        }
        let b = self.read(self.fz + FZ_WT, 24)?;
        self.write(self.fz + FZ_WT, &[0u8; 24])?;
        let w = |i: usize| u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap_or([0; 8]));
        Ok([w(0), w(1), w(2)])
    }

    /// INK9 task 4: `ink_sconv_rows` (one token a row, the row's state slot `rseq[t]`).
    #[allow(clippy::too_many_arguments)]
    fn sconv_rows(
        &mut self,
        x: u64,
        t: u64,
        w: u64,
        st: u64,
        rseq: u64,
        resid: u64,
        reg: Reg,
    ) -> anyhow::Result<u64> {
        let o = self.z4(reg, t * D, "sconv.out")?;
        self.launch(
            "ink_sconv_rows",
            [D.div_ceil(256), t, 1],
            256,
            &[
                A::P(x),
                pi(D),
                A::P(w),
                A::P(st),
                A::P(rseq),
                A::P(resid),
                pi(D),
                A::P(o),
                pi(D),
                pi(t),
                pi(D),
            ],
        )?;
        Ok(o)
    }

    #[allow(clippy::too_many_arguments)]
    fn sconv(
        &mut self,
        reg: Reg,
        x: u64,
        t: u64,
        w: u64,
        st_in: u64,
        resid: u64,
        st_out: u64,
    ) -> anyhow::Result<u64> {
        let c = D;
        let o = self.z4(reg, t * c, "sconv.out")?;
        self.launch(
            "ink_sconv_resid",
            [c.div_ceil(256), t.div_ceil(64), 1],
            256,
            &[
                A::P(x),
                pi(c),
                A::P(w),
                A::P(st_in),
                A::P(st_out),
                A::P(resid),
                pi(c),
                A::P(o),
                pi(c),
                pi(t),
                pi(c),
            ],
        )?;
        Ok(o)
    }
}

impl Card<'_, '_> {
    /// INK20: `ink_mv_sconv` -- B sequences x `w` chained rows (row t = sequence t / w), each
    /// row's conv over its own sequence's rows and its slot's state (no state write).
    #[allow(clippy::too_many_arguments)]
    fn sconv_m(
        &mut self,
        x: u64,
        t: u64,
        w: u64,
        wt: u64,
        st: u64,
        rseq: u64,
        resid: u64,
        reg: Reg,
    ) -> anyhow::Result<u64> {
        let o = self.z4(reg, t * D, "sconv.out")?;
        if let Some(h) = self.mvh {
            // INK-NSLOT: the heterogeneous layout (row j from the table)
            self.launch(
                "ink_mvh_sconv",
                [D.div_ceil(256), t, 1],
                256,
                &[
                    A::P(x),
                    pi(D),
                    A::P(wt),
                    A::P(st),
                    A::P(rseq),
                    A::P(resid),
                    pi(D),
                    A::P(o),
                    pi(D),
                    A::P(h.rj),
                    pi(D),
                ],
            )?;
            return Ok(o);
        }
        ensure!(
            w >= 1 && t % w == 0,
            "a {t}-row multi verify of {w}-row sequences"
        );
        self.launch(
            "ink_mv_sconv",
            [D.div_ceil(256), t, 1],
            256,
            &[
                A::P(x),
                pi(D),
                A::P(wt),
                A::P(st),
                A::P(rseq),
                A::P(resid),
                pi(D),
                A::P(o),
                pi(D),
                pi(w),
                pi(D),
            ],
        )?;
        Ok(o)
    }

    /// INK20: log one conv of a multi-sequence verify -- the states `[slots][3][cw]` at `st`
    /// (a sequence's at its slot `rseq[b w]`), the rows of `x`; entry b at `at + b (3 + w) cw`;
    /// the commit (`ink_mv_commit`) writes state base `dst` at each sequence's own keep.
    #[allow(clippy::too_many_arguments)]
    fn stash_m(
        &mut self,
        st: u64,
        rseq: u64,
        x: u64,
        ldx: u64,
        t: u64,
        w: u64,
        cw: u64,
        dst: u64,
    ) -> anyhow::Result<()> {
        if let Some(m) = self.mvh {
            // INK-NSLOT: entry b = [state ; its len_b rows] at stride 3 + Wm (w = Wm)
            let Some(h) = self.hist.as_mut() else {
                bail!("a multi-sequence verify without a history");
            };
            let bytes = m.b * (3 + w) * cw * 4;
            ensure!(h.off + bytes <= h.cap, "the verify history is full");
            let at = h.buf + h.off;
            h.off += bytes;
            h.entries.extend_from_slice(&[at, dst, cw]);
            h.max_w = h.max_w.max(cw);
            return self.launch(
                "ink_mvh_hist",
                [cw.div_ceil(256), 3 + w, m.b],
                256,
                &[
                    A::P(st),
                    A::P(rseq),
                    A::P(x),
                    pi(ldx),
                    pi(cw),
                    pi(w),
                    A::P(m.r0),
                    A::P(m.len),
                    A::P(at),
                ],
            );
        }
        let Some(h) = self.hist.as_mut() else {
            bail!("a multi-sequence verify without a history");
        };
        ensure!(
            w >= 1 && t % w == 0,
            "a {t}-row multi verify of {w}-row sequences"
        );
        let b = t / w;
        let bytes = b * (3 + w) * cw * 4;
        ensure!(h.off + bytes <= h.cap, "the verify history is full");
        let at = h.buf + h.off;
        h.off += bytes;
        h.entries.extend_from_slice(&[at, dst, cw]);
        h.max_w = h.max_w.max(cw);
        self.launch(
            "ink_mv_hist",
            [cw.div_ceil(256), 3 + w, b],
            256,
            &[
                A::P(st),
                A::P(rseq),
                A::P(x),
                pi(ldx),
                pi(cw),
                pi(w),
                A::P(at),
            ],
        )
    }

    /// INK20: roll every logged conv of a multi-sequence verify (`b` sequences x `w` rows, the
    /// table `tab` of `n` convs of width <= `max_w`) back to each sequence's own keep (`keeps`
    /// already written at `Cache::keep_m`).
    fn commit_m_launch(
        &mut self,
        cache: &Cache,
        tab: u64,
        n: u64,
        max_w: u64,
        b: u64,
        w: u64,
    ) -> anyhow::Result<()> {
        self.launch(
            "ink_mv_commit",
            [max_w.div_ceil(256), n, b],
            256,
            &[A::P(tab), A::P(cache.keep_m), A::P(cache.rseq_m), pi(w)],
        )
    }

    /// INK-NSLOT: [`Self::commit_m_launch`] for a heterogeneous layout (`w` = Wm, the stride).
    fn commit_mh_launch(
        &mut self,
        cache: &Cache,
        m: MvH,
        tab: u64,
        n: u64,
        max_w: u64,
        w: u64,
    ) -> anyhow::Result<()> {
        self.launch(
            "ink_mvh_commit",
            [max_w.div_ceil(256), n, m.b],
            256,
            &[
                A::P(tab),
                A::P(cache.keep_m),
                A::P(cache.rseq_m),
                A::P(m.r0),
                pi(w),
            ],
        )
    }

    /// INK20: the eager multi-sequence commit: write the keeps, the log's table, launch, clear.
    fn commit_m(&mut self, cache: &Cache, keeps: &[u32], w: u64) -> anyhow::Result<()> {
        let mut h = self.hist.take().context("no verify history")?;
        ensure!(
            keeps.iter().all(|&k| (1..=w).contains(&u64::from(k))),
            "keeps {keeps:?} of a {w}-row verify"
        );
        let n = h.entries.len() as u64 / 3;
        let tab: Vec<u8> = h.entries.iter().flat_map(|v| v.to_le_bytes()).collect();
        ensure!(
            tab.len() as u64 <= 3 * 8 * 512,
            "the history table holds {n} convs"
        );
        self.write(h.tab, &tab)?;
        let kb: Vec<u8> = keeps.iter().flat_map(|k| k.to_le_bytes()).collect();
        self.write(cache.keep_m, &kb)?;
        if n > 0 {
            self.commit_m_launch(cache, h.tab, n, h.max_w, keeps.len() as u64, w)?;
        }
        h.off = 0;
        h.entries.clear();
        h.max_w = 0;
        self.hist_spare = Some(h);
        Ok(())
    }
}

// ============================================================================================ model

/// A message gate's three projections.
#[derive(Debug, Clone, Copy)]
struct Gate {
    down: u64,
    forget: u64,
    gain: u64,
}

/// One rank's attention weights of a layer.
struct RankW {
    q: Tw,
    k: Tw,
    v: Tw,
    r: Tw,
    sink: Tw,
    gate: Tw,
    o: Tw,
    q_scale: u64,
    rel_scale: u64,
    wk: u64,
    wv: u64,
    pk: Option<Tw>,
    pv: Option<Tw>,
    h: u64,
    kv: u64,
    /// INK9: the projections laid out contiguously ([q r sink gate k (pk) v (pv)] rows, one
    /// upload): `qg` = q..gate (the q-input's), `kg` = k (+ pk), `vg` = v (+ pv), `all` = q..v
    /// (local layers: one GEMV when the three inputs are one row)
    qg: Tw,
    kg: Tw,
    vg: Tw,
    all: Option<Tw>,
}

struct LayerW {
    attn_sconv: u64,
    mlp_sconv: u64,
    post_ln: u64,
    mlp_q: Tw,
    router: u64,
    bias: u64,
    rel_proj: u64,
    attn_q: Option<Tw>,
    ln: [u64; 3],
    gates: Option<[Gate; 4]>,
    r: Vec<RankW>,
}

struct Weights {
    tp: u32,
    embed_norm: u64,
    norm: u64,
    final_q: Tw,
    msg_q: Tw,
    layers: Vec<LayerW>,
    head: Vec<Tw>,
}

/// INK14: a dense weight on the card -- the 8-bit record when the overlay covers it (`head` =
/// the `lm_head`, only under `w8-head`), else the bf16 tensor.
fn put_dense(
    card: &mut Card<'_, '_>,
    pk: &PackReader,
    name: &str,
    rank: Option<u32>,
    head: bool,
) -> anyhow::Result<Tw> {
    if let Some((codes, sc, shape)) = pk.tensor_w8(name, rank, head)? {
        let addr = card.up(&codes)?;
        let sc = card.up(&sc)?;
        ensure!(
            addr % 16 == 0 && sc % 16 == 0,
            "trunk8 {name}: unaligned upload"
        );
        return Ok(Tw {
            addr,
            es: 1,
            shape,
            sc,
        });
    }
    put(card, pk.tensor(name, rank)?)
}

fn put(card: &mut Card<'_, '_>, t: (Vec<u8>, u64, Vec<u64>)) -> anyhow::Result<Tw> {
    let addr = card.up(&t.0)?;
    Ok(Tw {
        addr,
        es: t.1,
        shape: t.2,
        sc: 0,
    })
}

impl Weights {
    /// `only` = the two-card process's rank (its halves only).
    fn load(
        pk: &PackReader,
        card: &mut Card<'_, '_>,
        tp: u32,
        only: Option<u32>,
    ) -> anyhow::Result<Self> {
        let g = |n: &str, card: &mut Card<'_, '_>| -> anyhow::Result<Tw> {
            put(card, pk.tensor(n, None)?)
        };
        let embed_norm = g("model.embed_norm.weight", card)?.addr;
        let norm = g("model.norm.weight", card)?.addr;
        let final_q = g("model.final_input.query", card)?;
        let msg_q = g("model.message_input.query", card)?;
        let mut layers = Vec::new();
        for l in 0..24u32 {
            let n = |s: &str| format!("model.layers.{l}.{s}");
            let glob = GLOBAL.contains(&l);
            let ln = if glob {
                [
                    g(&n("q_input_layernorm.weight"), card)?.addr,
                    g(&n("k_input_layernorm.weight"), card)?.addr,
                    g(&n("v_input_layernorm.weight"), card)?.addr,
                ]
            } else {
                let a = g(&n("input_layernorm.weight"), card)?.addr;
                [a, a, a]
            };
            let gates = if (CS..CE).contains(&l) {
                let mut gs = [Gate {
                    down: 0,
                    forget: 0,
                    gain: 0,
                }; 4];
                for (i, w) in ["q", "k", "v", "mlp"].iter().enumerate() {
                    gs[i] = Gate {
                        down: g(&n(&format!("{w}_message_gate.down_proj.weight")), card)?.addr,
                        forget: g(
                            &n(&format!("{w}_message_gate.forget_gate_proj.weight")),
                            card,
                        )?
                        .addr,
                        gain: g(
                            &n(&format!("{w}_message_gate.message_gate_proj.weight")),
                            card,
                        )?
                        .addr,
                    };
                }
                Some(gs)
            } else {
                None
            };
            let ranks: Vec<Option<u32>> = if tp == 1 {
                vec![None]
            } else if let Some(r) = only {
                vec![Some(r)]
            } else {
                vec![Some(0), Some(1)]
            };
            let mut r = Vec::new();
            for rk in ranks {
                let a = |s: &str, card: &mut Card<'_, '_>| -> anyhow::Result<Tw> {
                    put(
                        card,
                        pk.tensor(&format!("model.layers.{l}.self_attn.{s}"), rk)?,
                    )
                };
                // INK9: q, r, sink, gate, k, (pk), v, (pv) as ONE upload (row blocks of the same
                // K), each tensor a view into it -- the same bytes at new addresses
                let tn = |s: &str| -> anyhow::Result<(Vec<u8>, u64, Vec<u64>)> {
                    pk.tensor(&format!("model.layers.{l}.self_attn.{s}"), rk)
                };
                let mut names = vec![
                    "q_proj.weight",
                    "r_proj.weight",
                    "sink_proj.weight",
                    "gate_proj.weight",
                    "k_proj.weight",
                ];
                if glob {
                    names.push("k_sconv.weight_proj.weight");
                }
                names.push("v_proj.weight");
                if glob {
                    names.push("v_sconv.weight_proj.weight");
                }
                // INK14: the 8-bit trunk -- the same row blocks as int8 codes + bf16 scales (two
                // uploads, the views address both)
                let mut parts = Vec::new();
                let mut w8parts = Vec::new();
                for nm in &names {
                    let full = format!("model.layers.{l}.self_attn.{nm}");
                    match pk.tensor_w8(&full, rk, false)? {
                        Some(t) => w8parts.push(t),
                        None => parts.push(tn(nm)?),
                    }
                }
                ensure!(
                    w8parts.is_empty() || parts.is_empty(),
                    "layer {l}: a partial 8-bit projection set"
                );
                let rows_of: Vec<u64> = if w8parts.is_empty() {
                    parts.iter().map(|p| p.2[0]).collect()
                } else {
                    w8parts.iter().map(|p| p.2[0]).collect()
                };
                let (base, sbase, offs, soffs, es) = if w8parts.is_empty() {
                    let mut blob = Vec::new();
                    let mut offs = Vec::new();
                    for (b, es, shape) in &parts {
                        ensure!(
                            *es == 2 && shape.len() == 2 && shape[1] == D && b.len() % 16 == 0,
                            "layer {l}: an attention projection {shape:?} / {es} B is not a bf16 [n, {D}]"
                        );
                        offs.push(blob.len() as u64);
                        blob.extend_from_slice(b);
                    }
                    (card.up(&blob)?, 0, offs, vec![0; parts.len()], 2)
                } else {
                    let (mut cb, mut sb) = (Vec::new(), Vec::new());
                    let (mut offs, mut soffs) = (Vec::new(), Vec::new());
                    for (codes, sc, shape) in &w8parts {
                        ensure!(
                            shape[1] == D && codes.len() % 16 == 0 && sc.len() % 16 == 0,
                            "layer {l}: an 8-bit projection {shape:?} is not [n, {D}]"
                        );
                        offs.push(cb.len() as u64);
                        soffs.push(sb.len() as u64);
                        cb.extend_from_slice(codes);
                        sb.extend_from_slice(sc);
                    }
                    (card.up(&cb)?, card.up(&sb)?, offs, soffs, 1)
                };
                let view = |i: usize, j: usize| -> Tw {
                    let rows: u64 = rows_of[i..j].iter().sum();
                    Tw {
                        addr: base + offs[i],
                        es,
                        shape: vec![rows, D],
                        sc: if sbase == 0 { 0 } else { sbase + soffs[i] },
                    }
                };
                let q = view(0, 1);
                let rr = view(1, 2);
                let sink = view(2, 3);
                let gate = view(3, 4);
                let k = view(4, 5);
                let (pk_i, v_i) = if glob { (Some(5), 6) } else { (None, 5) };
                let v = view(v_i, v_i + 1);
                let qg = view(0, 4);
                let kg = view(4, v_i);
                let vg = view(v_i, names.len());
                let all = (!glob).then(|| view(0, names.len()));
                let pk_view = pk_i.map(|i| view(i, i + 1));
                let pv_view = glob.then(|| view(7, 8));
                let o = put_dense(
                    card,
                    pk,
                    &format!("model.layers.{l}.self_attn.o_proj.weight"),
                    rk,
                    false,
                )?;
                let q_scale = a("q_scale", card)?.addr;
                let rel_scale = a("rel_scale", card)?.addr;
                let (wk, wv, pkk, pvv) = if glob {
                    (
                        a("k_sconv.static_weight", card)?.addr,
                        a("v_sconv.static_weight", card)?.addr,
                        pk_view,
                        pv_view,
                    )
                } else {
                    (
                        a("k_sconv.conv.weight", card)?.addr,
                        a("v_sconv.conv.weight", card)?.addr,
                        None,
                        None,
                    )
                };
                let (h, kv) = (q.rows() / HD, k.rows() / HD);
                r.push(RankW {
                    q,
                    k,
                    v,
                    r: rr,
                    sink,
                    gate,
                    o,
                    q_scale,
                    rel_scale,
                    wk,
                    wv,
                    pk: pkk,
                    pv: pvv,
                    h,
                    kv,
                    qg,
                    kg,
                    vg,
                    all,
                });
            }
            layers.push(LayerW {
                attn_sconv: g(&n("attn_sconv.conv.weight"), card)?.addr,
                mlp_sconv: g(&n("mlp_sconv.conv.weight"), card)?.addr,
                post_ln: g(&n("post_attention_layernorm.weight"), card)?.addr,
                mlp_q: g(&n("mlp_input.query"), card)?,
                router: g(&n("mlp.gate_weight"), card)?.addr,
                bias: g(&n("mlp.e_score_correction_bias"), card)?.addr,
                rel_proj: g(&n("self_attn.rel_proj"), card)?.addr,
                attn_q: if l > 0 {
                    Some(g(&n("attention_input.query"), card)?)
                } else {
                    None
                },
                ln,
                gates,
                r,
            });
        }
        // INK41: the whole head takes the 8-bit record when the trunk is bound (the one-card view's
        // served form); unbound (the harness), the bf16 tensor as before
        let head = if tp == 1 {
            vec![put_dense(card, pk, "lm_head.weight", None, true)?]
        } else if let Some(r) = only {
            vec![put_dense(card, pk, "lm_head.weight", Some(r), true)?]
        } else {
            vec![
                put(card, pk.tensor("lm_head.weight", Some(0))?)?,
                put(card, pk.tensor("lm_head.weight", Some(1))?)?,
            ]
        };
        Ok(Self {
            tp,
            embed_norm,
            norm,
            final_q,
            msg_q,
            layers,
            head,
        })
    }
}

/// Both tiers' records on the card + the xptr tables (128 slots; rank r = its 64).
struct Experts {
    kind: BTreeMap<u32, String>,
    /// (layer, part 0 = gate_up / 1 = down) -> the full table's address (128 x 3 pointers).
    xp: BTreeMap<(u32, u32), u64>,
}

impl Experts {
    /// `only` = the two-card process's rank (its 64 records a layer; the other rank's table
    /// entries are null).
    fn load(pk: &PackReader, card: &mut Card<'_, '_>, only: Option<u32>) -> anyhow::Result<Self> {
        let man = &pk.man;
        let native = man["format"] == NATIVE_PACK_FORMAT;
        let layers: Vec<u32> = man["layers"]
            .as_array()
            .context("layers")?
            .iter()
            .filter_map(Value::as_u64)
            .map(|x| x as u32)
            .collect();
        let mut kind = BTreeMap::new();
        for &l in &layers {
            kind.insert(
                l,
                if native {
                    man["expert_kinds"][l.to_string()]
                        .as_str()
                        .context("expert_kinds")?
                        .to_string()
                } else {
                    "mxfp4".to_string()
                },
            );
        }
        // (rank, layer) -> the 64 records' base
        let mut blobs = BTreeMap::new();
        let read_tier = |file: &str,
                         tl: &[u32],
                         stride: u64,
                         r: u32,
                         card: &mut Card<'_, '_>,
                         blobs: &mut BTreeMap<(u32, u32), u64>|
         -> anyhow::Result<()> {
            let f = std::fs::File::open(pk.dir.join(file)).with_context(|| file.to_string())?;
            let mut hdr = vec![0u8; 4096];
            f.read_exact_at(&mut hdr, 0)?;
            let doff = u64::from_le_bytes(hdr[168..176].try_into().expect("8"));
            let mut buf = vec![0u8; (stride * 64) as usize];
            for (slot, &l) in tl.iter().enumerate() {
                f.read_exact_at(&mut buf, doff + slot as u64 * 64 * stride)?;
                let a = card.up(&buf)?;
                blobs.insert((r, l), a);
            }
            Ok(())
        };
        // Native `.fitq` expert path: decode each local expert on CPU in parallel and encode
        // directly into INK6's `MXFP8_E8M0G32` record layout (zero disk repack, zero loss).
        if let Some(fq) = &pk.fitq {
            let lay = saber_model::inkling2::mxfp8_layout(D, I);
            let stride = lay.stride as usize;
            let ranks: Vec<u32> = match only {
                Some(r) => vec![r],
                None => vec![0, 1],
            };
            for &r in &ranks {
                for &l in &layers {
                    let mut buf = vec![0u8; stride * 64];
                    let e0 = r * 64;
                    let results: Vec<anyhow::Result<()>> = std::thread::scope(|sc| {
                        let workers = std::thread::available_parallelism()
                            .map(std::num::NonZeroUsize::get)
                            .unwrap_or(8)
                            .clamp(1, 16);
                        let per_w = 64usize.div_ceil(workers);
                        let mut handles = Vec::new();
                        for (wi, chunk) in buf.chunks_mut(per_w * stride).enumerate() {
                            let s0 = wi * per_w;
                            let fq = fq.as_ref();
                            handles.push(sc.spawn(move || -> anyhow::Result<()> {
                                let count = chunk.len() / stride;
                                for j in 0..count {
                                    let e = e0 + (s0 + j) as u32;
                                    let slot = &mut chunk[j * stride..(j + 1) * stride];
                                    let (gu_f, dn_f) = decode_ink_fitq_expert(fq, l, e)?;
                                    let (gu_w, gu_ws) = saber_mem::fitq::encode_mxfp8_e8m0_g32(
                                        &gu_f,
                                        (2 * I) as usize,
                                        D as usize,
                                    );
                                    let (dn_w, dn_ws) = saber_mem::fitq::encode_mxfp8_e8m0_g32(
                                        &dn_f, D as usize, I as usize,
                                    );
                                    let copy_at = |dst: &mut [u8], off: u64, src: &[u8]| {
                                        let o = off as usize;
                                        dst[o..o + src.len()].copy_from_slice(src);
                                    };
                                    copy_at(slot, lay.gate_up_w.0, &gu_w);
                                    copy_at(slot, lay.gate_up_ws.0, &gu_ws);
                                    copy_at(slot, lay.down_w.0, &dn_w);
                                    copy_at(slot, lay.down_ws.0, &dn_ws);
                                }
                                Ok(())
                            }));
                        }
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    for res in results {
                        res?;
                    }
                    let a = card.up(&buf)?;
                    blobs.insert((r, l), a);
                }
            }
            let mut xp = BTreeMap::new();
            for &l in &layers {
                let rec = &man["records"]["mxfp8"];
                let stride_u64 = rec["stride"].as_u64().context("stride")?;
                for (pi_, part) in ["gate_up", "down"].iter().enumerate() {
                    let mut tab = Vec::with_capacity(128 * 3 * 8);
                    for r in 0..2u32 {
                        let base = blobs.get(&(r, l)).copied();
                        for s in 0..64u64 {
                            for k in ["_w", "_ws", "_wref"] {
                                let o = rec[format!("{part}{k}")][0]
                                    .as_u64()
                                    .context("record offset")?;
                                let a = base.map_or(0, |b| b + s * stride_u64 + o);
                                tab.extend_from_slice(&a.to_le_bytes());
                            }
                        }
                    }
                    xp.insert((l, pi_ as u32), card.up(&tab)?);
                }
            }
            return Ok(Self { kind, xp });
        }
        // INK41: the one-card view's tier = two PARTS a format, part r = the TP=2 rank r file
        // (experts 64 r .. 64 r + 63 of every layer): the same blobs map, the same 128-slot table
        if pk.view.is_some() {
            ensure!(
                only.is_none(),
                "the one-card view loads all 128 experts a layer"
            );
            for (k, tier) in man["tiers"]["0"].as_object().context("view tiers")? {
                let stride = man["records"][k]["stride"].as_u64().context("stride")?;
                let tl: Vec<u32> = tier["layers"]
                    .as_array()
                    .context("tier layers")?
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|x| x as u32)
                    .collect();
                let parts = tier["parts"].as_array().context("view tier parts")?;
                ensure!(parts.len() == 2, "view tier {k}: {} parts", parts.len());
                for (r, part) in parts.iter().enumerate() {
                    let file = part["file"].as_str().context("file")?;
                    let f =
                        std::fs::File::open(pk.dir.join(file)).with_context(|| file.to_string())?;
                    let mut hdr = vec![0u8; 4096];
                    f.read_exact_at(&mut hdr, 0)?;
                    let w32 = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().expect("4"));
                    // the v2 header's rank / first expert / count: part r IS rank r's 64 experts
                    ensure!(
                        &hdr[..8] == b"SBRXPRT1"
                            && (w32(16), w32(24), w32(28)) == (r as u32, 64 * r as u32, 64)
                            && w32(20) as usize == tl.len()
                            && hex::encode(&hdr[184..216]) == part["table_sha256"].as_str().unwrap_or(""),
                        "{}: view part {r} of {k} is not TP=2 rank {r}'s experts {}..{} (header / table pin)",
                        pk.dir.join(file).display(),
                        64 * r,
                        64 * r + 63
                    );
                    read_tier(file, &tl, stride, r as u32, card, &mut blobs)?;
                }
            }
        }
        for r in 0..2u32 {
            if only.is_some_and(|o| o != r) || pk.view.is_some() {
                continue;
            }
            let t = &man["tiers"][r.to_string()];
            if native {
                for (k, tier) in t.as_object().context("tiers")? {
                    let stride = man["records"][k]["stride"].as_u64().context("stride")?;
                    let tl: Vec<u32> = tier["layers"]
                        .as_array()
                        .context("tier layers")?
                        .iter()
                        .filter_map(Value::as_u64)
                        .map(|x| x as u32)
                        .collect();
                    read_tier(
                        tier["file"].as_str().context("file")?,
                        &tl,
                        stride,
                        r,
                        card,
                        &mut blobs,
                    )?;
                }
            } else {
                let stride = man["record"]["stride"].as_u64().context("stride")?;
                read_tier(
                    t["file"].as_str().context("file")?,
                    &layers,
                    stride,
                    r,
                    card,
                    &mut blobs,
                )?;
            }
        }
        let mut xp = BTreeMap::new();
        for &l in &layers {
            let rec = if native {
                &man["records"][&kind[&l]]
            } else {
                &man["record"]
            };
            let stride = rec["stride"].as_u64().context("stride")?;
            for (pi_, part) in ["gate_up", "down"].iter().enumerate() {
                let mut tab = Vec::with_capacity(128 * 3 * 8);
                for r in 0..2u32 {
                    let base = blobs.get(&(r, l)).copied();
                    for s in 0..64u64 {
                        for k in ["_w", "_ws", "_wref"] {
                            let o = rec[format!("{part}{k}")][0]
                                .as_u64()
                                .context("record offset")?;
                            let a = base.map_or(0, |b| b + s * stride + o);
                            tab.extend_from_slice(&a.to_le_bytes());
                        }
                    }
                }
                xp.insert((l, pi_ as u32), card.up(&tab)?);
            }
        }
        Ok(Self { kind, xp })
    }
}

/// Decode one Inkling 2 expert `(layer, expert)` from a native `.fitq` container into
/// `(gate_up [2*I, D], down [D, I])` f32 matrices (supporting both fused `gate_up` and split
/// `gate_proj` + `up_proj`, with or without `language_model.` prefix).
fn decode_ink_fitq_expert(
    fq: &saber_mem::fitq::FitqFile,
    layer: u32,
    expert: u32,
) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
    let prefixes = [
        format!("language_model.model.layers.{layer}.mlp.experts.{expert}"),
        format!("model.layers.{layer}.mlp.experts.{expert}"),
        format!("language_model.model.layers.{layer}.mlp.switch_mlp.experts.{expert}"),
    ];
    for pre in &prefixes {
        let gu_fused = format!("{pre}.gate_up");
        let gu_fused_w = format!("{pre}.gate_up.weight");
        let dn_a = format!("{pre}.down");
        let dn_b = format!("{pre}.down_proj.weight");
        if fq.has(&gu_fused) || fq.has(&gu_fused_w) {
            let gu_k = if fq.has(&gu_fused) {
                &gu_fused
            } else {
                &gu_fused_w
            };
            let dn_k = if fq.has(&dn_a) { &dn_a } else { &dn_b };
            let (gu, _, _) = fq.decode_matrix_f32(gu_k)?;
            let (dn, _, _) = fq.decode_matrix_f32(dn_k)?;
            return Ok((gu, dn));
        }
        let g_k = format!("{pre}.gate_proj.weight");
        let u_k = format!("{pre}.up_proj.weight");
        if fq.has(&g_k) && fq.has(&u_k) {
            let (mut g, _, _) = fq.decode_matrix_f32(&g_k)?;
            let (u, _, _) = fq.decode_matrix_f32(&u_k)?;
            g.extend_from_slice(&u);
            let (dn, _, _) = fq.decode_matrix_f32(&dn_b)?;
            return Ok((g, dn));
        }
    }
    bail!("native .fitq missing Inkling 2 expert L{layer}.E{expert}")
}

/// INK5: one sequence's per-visit state, allocated up front (a capture allocates nothing).
struct Cache {
    npg: u64,
    table: u64,
    /// INK9: the local layers' ring (`--ink-local-ring` rows; 0 = full per-visit pools, the
    /// control): page p of a local visit lives at physical page p % ring_pages, so a local pool
    /// holds ring_pages x 64 rows (>= the 1,024 window + a chunk's rows - 1: a chunk writes all
    /// its rows before its attention reads any); `ltable` is that map.
    ring_pages: u64,
    ltable: u64,
    rpos: u64,
    rpos_dec: u64,
    /// INK9 task 4: a batched decode step's per-row slot / position words (8 a step, data)
    rseq_b: u64,
    rpos_b: u64,
    /// INK13: a captured verify chunk's per-row slot / position words (8, data)
    rseq_v: u64,
    rpos_v: u64,
    /// INK20: a multi-sequence verify chunk's per-row slot / position words (MV_ROWS each) and
    /// its per-sequence keep counts (8): ONE buffer, one write a replay (slots, then positions)
    rseq_m: u64,
    rpos_m: u64,
    keep_m: u64,
    /// INK36 `hg`: every slot's row words for a continued chunk of <= `SLOT_ROWS` rows
    /// (`SLOT_ROWS` i32 a slot, the slot's index: the bytes the per-visit write would write)
    rseq_s: u64,
    /// live slots (the pad slot is `seqs`)
    seqs: u64,
    ctl_reset: bool,
    /// (visit, rank) -> (k pool, v pool, k state, v state)
    pools: BTreeMap<(usize, usize), [u64; 4]>,
    /// INK11: (visit, rank) -> the k / v conv states' parity-1 buffers (the state parity law)
    pools2: BTreeMap<(usize, usize), [u64; 2]>,
    /// (visit, 2 | 3) -> the sconv state [3, D]
    convs: BTreeMap<(usize, u32), u64>,
    zeros: BTreeMap<u64, u64>,
}

impl Cache {
    fn new(
        card: &mut Card<'_, '_>,
        w: &Weights,
        sched: &[u32],
        max_ctx: u64,
        ring: u64,
        seqs: u64,
    ) -> anyhow::Result<Self> {
        let npg = max_ctx.div_ceil(PAGE);
        // INK9 task 4: `seqs` live sequence slots + one PAD slot (a padded batch row reads and
        // writes only the pad slot's pages and states); slot s owns pages s * pages + p
        ensure!(
            (1..=8).contains(&seqs),
            "ink cache: {seqs} sequences (1..8)"
        );
        let slots = seqs + 1;
        let ring_pages = if ring == 0 || ring.div_ceil(PAGE) >= npg {
            0
        } else {
            ensure!(
                ring >= EXT + PAGE,
                "--ink-local-ring {ring}: at least the 1,024-row window + a page"
            );
            ring.div_ceil(PAGE)
        };
        let lp = if ring_pages > 0 { ring_pages } else { npg };
        let ltab: Vec<u8> = (0..slots as i32)
            .flat_map(|sl| (0..npg as i32).map(move |p| sl * lp as i32 + p % lp as i32))
            .flat_map(i32::to_le_bytes)
            .collect();
        let ltable = card.up(&ltab)?;
        let tab: Vec<u8> = (0..slots as i32)
            .flat_map(|sl| (0..npg as i32).map(move |p| sl * npg as i32 + p))
            .flat_map(i32::to_le_bytes)
            .collect();
        let pos: Vec<u8> = (0..max_ctx as i32).flat_map(i32::to_le_bytes).collect();
        let table = card.up(&tab)?;
        let rpos = card.up(&pos)?;
        let rpos_dec = card.alloc_zero(4)?;
        let rseq_b = card.alloc_zero(4 * 8)?;
        let rpos_b = card.alloc_zero(4 * 8)?;
        // contiguous: one 64-byte write a verify (slot words, then position words)
        let rseq_v = card.alloc_zero(4 * 16)?;
        let rpos_v = rseq_v + 32;
        // INK-NSLOT: + the heterogeneous layout's tables after the keeps ([`mvh_tables`])
        let rseq_m = card.alloc_zero(4 * (3 * MV_ROWS + 24))?;
        let rpos_m = rseq_m + 4 * MV_ROWS;
        let keep_m = rpos_m + 4 * MV_ROWS;
        let rs: Vec<u8> = (0..slots as i32)
            .flat_map(|sl| (0..SLOT_ROWS).map(move |_| sl))
            .flat_map(i32::to_le_bytes)
            .collect();
        let rseq_s = card.up(&rs)?;
        let mut pools = BTreeMap::new();
        let mut pools2 = BTreeMap::new();
        let mut convs = BTreeMap::new();
        let mut zeros = BTreeMap::new();
        for (vi, &l) in sched.iter().enumerate() {
            let pages = if ring_pages > 0 && !GLOBAL.contains(&l) {
                ring_pages
            } else {
                npg
            };
            for (ri, rw) in w.layers[l as usize].r.iter().enumerate() {
                let c = rw.kv * HD;
                let kp = card.alloc_zero(slots * pages * PAGE * c * 2)?;
                let vp = card.alloc_zero(slots * pages * PAGE * c * 2)?;
                let sk = card.alloc_zero(slots * 3 * c * 4)?;
                let sv = card.alloc_zero(slots * 3 * c * 4)?;
                pools.insert((vi, ri), [kp, vp, sk, sv]);
                let sk1 = card.alloc_zero(slots * 3 * c * 4)?;
                let sv1 = card.alloc_zero(slots * 3 * c * 4)?;
                pools2.insert((vi, ri), [sk1, sv1]);
                if let std::collections::btree_map::Entry::Vacant(e) = zeros.entry(c) {
                    e.insert(card.alloc_zero(slots * 3 * c * 4)?);
                }
            }
            for which in [2u32, 3] {
                convs.insert((vi, which), card.alloc_zero(slots * 3 * D * 4)?);
            }
        }
        Ok(Self {
            npg,
            table,
            ring_pages,
            ltable,
            rpos,
            rpos_dec,
            rseq_b,
            rpos_b,
            rseq_v,
            rpos_v,
            rseq_m,
            rpos_m,
            keep_m,
            rseq_s,
            seqs,
            ctl_reset: false,
            pools,
            pools2,
            convs,
            zeros,
        })
    }
}

/// INK20: the most rows a multi-sequence verify chunk holds (8 sequences x 4 rows).
pub const MV_ROWS: u64 = 32;

/// The forward (the harness's `Forward`).
struct Forward<'w> {
    w: &'w Weights,
    x: &'w Experts,
    sched: Vec<u32>,
    noloop: bool,
    nomsg: bool,
    pos0: u64,
    /// INK8: the decode form a captured graph replays (the position is the `rpos_dec` word, data);
    /// eager runs read `rpos[pos0..]` (the same values), so a prefill chunk may continue a sequence.
    graph: bool,
    /// INK7 task 3: the two-card process's rank and its peer (None = one card).
    peer: Option<&'w Peer>,
    /// INK9 task 4: the cache slot a single-sequence run (prefill / b1 harness decode) uses
    slot: u64,
    /// INK9 task 4: a batched decode step -- every row its own sequence: the rows' slot and
    /// position words live in the cache (`rseq_b` / `rpos_b`), states by slot, sconv per row
    batch: bool,
    /// INK13: a captured VERIFY chunk (INK9's chain, one sequence): the rows' position / slot
    /// words are data (`Cache::rpos_v` / `rseq_v`, written before every replay), so one graph
    /// a (slot, width) replays at any position; `pos0` only selects the carried state (> 0)
    vrow: bool,
    /// INK20: a multi-sequence verify chunk -- `mrow` chained rows a sequence (0 = off), the rows'
    /// slot / position words in the cache (`rseq_m` / `rpos_m`, data); INK9's chain with the
    /// per-sequence sconv / history (`ink_mv`), the kv conv's state written to scratch (the
    /// commit owns every state)
    mrow: u64,
}

/// INK36: a forward's state between visits ([`Forward::run_visit`]).
/// INK-WAVE: a chunk's visit stopped at an open wire call -- what its continuation needs.
#[derive(Debug, Clone)]
enum WvPend {
    /// the attention's o reduce is on the wire (call `s`): the attention consumer + depth + gate + MoE next
    Attn {
        l: u32,
        vi: usize,
        x: u64,
        own16: u64,
        s: u32,
        msgs: Option<Vec<u64>>,
    },
    /// the MoE reduce is on the wire (call `s`): the mlp sconv consumer next
    Moe {
        l: u32,
        resid: u64,
        own2: u64,
        s: u32,
        s3i: u64,
        s3o: u64,
    },
}

struct RunSt {
    pend: Option<WvPend>,
    x: u64,
    blocks: Vec<u64>,
    pre: Option<(u64, Vec<u64>)>,
    prev: Option<(Vec<u64>, u64)>,
    fused: bool,
    pre_next: Option<Vec<u64>>,
    mdep: bool,
    pass_msgs: Option<u64>,
}

/// INK7: the two-card process's pair link -- the peer's partial addresses (one process, two HIP
/// threads, peer access on), the head rows, and a barrier.
pub struct Peer {
    pub rank: u32,
    tx: std::sync::mpsc::Sender<u64>,
    rx: std::sync::mpsc::Receiver<u64>,
    rows_tx: std::sync::mpsc::Sender<Vec<u8>>,
    rows_rx: std::sync::mpsc::Receiver<Vec<u8>>,
    /// The `[D, D]` bf16 identity: the reduce runs on the GEMM body (exact: one product of 1 a
    /// column, zeros elsewhere; a -0.0 partial reads back as +0.0). INK8: the `--ink-reduce gemm`
    /// control (host-synchronised, host head gather).
    ident: Tw,
    /// INK8 (`--ink-reduce p2p`, the default): the fused on-card reduce + head gather
    /// (`ink_p2p_xchg`); the peer's work-region base and the two ranks' link words.
    dev: bool,
    peer_base: u64,
    link: (u64, u64),
    /// INK10: the PEER's fuse words (`Card::fz` of the other card; 0 = none)
    pfz: u64,
    /// INK16: the push reduce's receive windows (ours, the peer's: two slots of `PWIN_ROWS` x D
    /// f32 each; (0, 0) = none) -- `ink_p2p_push_v5` above 8 rows under `--ink-prefill-gemm clp`
    pwin: (u64, u64),
    /// INK55: the staged-push wire's receive windows (ours, the peer's: two slots of
    /// `p55_slot_dw(mode)` dwords each; (0, 0) = none)
    pwin55: (u64, u64),
}

/// INK16: rows a push-reduce window slot holds (the prefill chunk).
const PWIN_ROWS: u64 = 1024;

/// INK10: a visit's reduce -- done (the reduced `[t, D]` rows), or pushed (the own partial; the
/// consumer `ink_xsd` forms own + peer from the site's window).
#[derive(Clone, Copy)]
enum Red {
    Done(u64),
    /// the own partial + the producer's flag count (its workgroups)
    Pushed(u64, u64),
    /// DMA-WIRE: the own partial's bf16 rows, on the wire (the layer's consumer folds slab by slab)
    Dma(u64),
}

impl Peer {
    /// The all-reduce of a `[t, D]` f32 partial: both ranks compute `own + peer` (f32 addition is
    /// commutative, so both hold the same bytes = rank 0 + rank 1), the peer's partial read over
    /// P2P inside the GEMM's A loads.
    /// INK8: the peer's address of one of our work-region buffers (both ranks take the same
    /// sequence of buffers, so the offsets agree -- checked over the host link every call).
    fn peer_addr(&self, c: &Card<'_, '_>, a: u64) -> anyhow::Result<u64> {
        let off = a - c.base();
        self.tx.send(off).context("peer gone")?;
        let theirs = self.rx.recv().context("peer gone")?;
        ensure!(
            theirs == off,
            "ink p2p: rank {} operand at work offset {off:#x}, the peer's at {theirs:#x}",
            self.rank
        );
        Ok(self.peer_base + off)
    }

    fn reduce(&self, c: &mut Card<'_, '_>, partial: u64, t: u64) -> anyhow::Result<u64> {
        // INK55 (`--ink-p55`): a prefill-sized reduce as the staged push on the chosen wire form
        // (f32 raw / coded = the control's bytes; bf16 = the numerics arm); a reduce past the
        // window's rows stands down to the pull (counted)
        if let Some(mode) = c.p55.mode {
            if self.dev && self.pwin55.0 != 0 && t >= c.p55.min_rows && partial % 16 == 0 {
                if t <= P55_ROWS {
                    let fin = c.z4(Reg::Visit, t * D, "reduce.out")?;
                    let wg = (t * D).div_ceil(P55_BLK).clamp(1, 128);
                    c.p55_n[0] += 1;
                    c.launch(
                        P55_SYM[mode as usize],
                        [wg, 1, 1],
                        256,
                        &[
                            A::P(partial),
                            A::P(self.pwin55.0),
                            A::P(self.pwin55.1),
                            A::L(i64::try_from(p55_slot_dw(mode))?),
                            A::P(fin),
                            pi(t),
                            pi(D),
                            A::I(i32::try_from(c.p55.parts)?),
                            A::P(self.link.0 + c.link_off),
                            A::P(self.link.1 + c.link_off),
                        ],
                    )?;
                    return Ok(fin);
                }
                c.p55_n[1] += 1;
            }
        }
        // INK39 (`push`): a > 8-row multi verify's reduces take the push too (v4's bytes)
        let mv_push = c.mv_live && c.p39 & P39_PUSH != 0;
        if self.dev
            && (c.push || mv_push)
            && self.pwin.0 != 0
            && (9..=PWIN_ROWS).contains(&t)
            && partial % 16 == 0
        {
            let fin = c.z4(Reg::Visit, t * D, "reduce.out")?;
            let wg = (t * D / 4).div_ceil(256).clamp(1, 128);
            if mv_push && !c.push {
                c.p39_n[1] += 1;
            } else {
                c.cl_n[2] += 1;
            }
            c.launch(
                "ink_p2p_push_v5",
                [wg, 1, 1],
                256,
                &[
                    A::P(partial),
                    pi(D),
                    A::P(self.pwin.0),
                    A::P(self.pwin.1),
                    A::L(i64::try_from(PWIN_ROWS * D)?),
                    A::P(fin),
                    pi(D),
                    pi(t),
                    pi(D),
                    A::P(self.link.0 + c.link_off),
                    A::P(self.link.1 + c.link_off),
                ],
            )?;
            return Ok(fin);
        }
        if self.dev {
            let theirs = self.peer_addr(c, partial)?;
            let fin = c.z4(Reg::Visit, t * D, "reduce.out")?;
            c.xchg(
                (partial, D),
                (theirs, D),
                (fin, D),
                t,
                D,
                0,
                true,
                self.link,
            )?;
            return Ok(fin);
        }
        c.hip.sync_stream(&c.stream)?;
        self.tx.send(partial).context("peer gone")?;
        let theirs = self.rx.recv().context("peer gone")?;
        let fin = c.z4(Reg::Visit, t * D, "reduce.out")?;
        c.gemm(partial, t, D, &self.ident, fin, D, false)?;
        c.gemm(theirs, t, D, &self.ident, fin, D, true)?;
        c.hip.sync_stream(&c.stream)?;
        // both ranks done reading each other's partial (a token each way; a dead peer = an error)
        self.tx.send(0).context("peer gone")?;
        self.rx.recv().context("peer gone")?;
        Ok(fin)
    }

    /// INK27 (`--ink-prefix-cache-sync`): both ranks' streams drained, then a host rendezvous (a
    /// token each way, the same program point on both ranks): neither rank's next launch is
    /// queued before both ranks' prior work is complete.
    pub(super) fn barrier(&self, c: &Card<'_, '_>, tag: u64) -> anyhow::Result<()> {
        c.hip.sync_stream(&c.stream)?;
        self.tx.send(tag).context("peer gone")?;
        let t = self.rx.recv().context("peer gone")?;
        ensure!(
            t == tag,
            "ink barrier: rank {} sent {tag:#x}, the peer {t:#x}",
            self.rank
        );
        Ok(())
    }
}

impl Forward<'_> {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn attention(
        &self,
        c: &mut Card<'_, '_>,
        cache: Option<&Cache>,
        l: u32,
        vi: usize,
        t: u64,
        qi: u64,
        ki: u64,
        vin: u64,
        push: bool,
    ) -> anyhow::Result<Red> {
        let glob = GLOBAL.contains(&l);
        // INK10: the last head group's o GEMV pushes the partial (two-card, the fused form)
        let push_to = match self.peer {
            Some(pr) if push && pr.dev && pr.pfz != 0 => Some(pr.pfz),
            _ => None,
        };
        let mut pushed = false;
        let mut nfl = 0;
        let ngroups = self.w.layers[l as usize].r.len();
        let lw = &self.w.layers[l as usize];
        let out = c.z4(Reg::Visit, t * D, "attn.out")?;
        let (npg, table, rpos) = match cache {
            None => {
                let npg = t.div_ceil(PAGE);
                let table = c.z4(Reg::Visit, npg, "table")?;
                let tab: Vec<u8> = (0..npg as i32).flat_map(i32::to_le_bytes).collect();
                c.flush_z()?;
                c.write(table, &tab)?;
                let rpos = c.z4(Reg::Visit, t, "rpos")?;
                let pos: Vec<u8> = (0..t as i32).flat_map(i32::to_le_bytes).collect();
                c.flush_z()?;
                c.write(rpos, &pos)?;
                (npg, table, rpos)
            }
            Some(k) => (
                k.npg,
                if k.ring_pages > 0 && !glob {
                    ensure!(
                        t + EXT - 1 <= k.ring_pages * PAGE,
                        "a {t}-row chunk over a {}-row local ring",
                        k.ring_pages * PAGE
                    );
                    k.ltable
                } else {
                    k.table
                },
                if self.batch {
                    k.rpos_b
                } else if self.mrow > 0 {
                    k.rpos_m
                } else if self.graph {
                    k.rpos_dec
                } else if self.vrow {
                    k.rpos_v
                } else {
                    k.rpos + 4 * self.pos0
                },
            ),
        };
        let rseq = match cache {
            Some(k) if self.batch => k.rseq_b,
            Some(k) if self.mrow > 0 => k.rseq_m,
            Some(k) if self.vrow => k.rseq_v,
            // INK36 `hg`: the slot's row words from the cache's table (no blocking write)
            Some(k) if c.hg_live && !self.graph && t <= SLOT_ROWS => {
                k.rseq_s + self.slot * SLOT_ROWS * 4
            }
            _ => {
                let r = c.z4(Reg::Visit, t, "rseq")?;
                if self.slot > 0 {
                    ensure!(!self.graph, "a single-sequence graph runs slot 0");
                    let v: Vec<u8> = (0..t)
                        .flat_map(|_| i32::try_from(self.slot).unwrap_or(0).to_le_bytes())
                        .collect();
                    c.flush_z()?;
                    c.write(r, &v)?;
                }
                r
            }
        };
        for (ri, rw) in lw.r.iter().enumerate() {
            let (h, kv) = (rw.h, rw.kv);
            let cc = kv * HD;
            // INK9 (fast, decode rows): the projections of one input row as ONE GEMV over the
            // contiguous weights (byte-equal: every output its own sequential sum); the views'
            // row strides are the group's width
            // INK39 (`cat`): a > 8-row multi verify takes the merged projections too (the cl
            // GEMM: every output its own sequential sum, so the bytes are the separate GEMMs')
            let cat = c.fast && (t <= 8 || (self.mrow > 0 && c.p39 & P39_CAT != 0));
            let (nq, nr, ns) = (h * HD, h * 16, h);
            let qw = nq + nr + ns + nq;
            let nk = if glob { cc + 4 * kv } else { cc };
            let (cs_, l0, ls) = if glob { (1, 0, cc as i32) } else { (4, 3, -1) };
            let (qraw, rraw, sink, gt, ldq);
            let (kraw, vraw, ldkv, dk, dv, lddyn);
            if cat {
                if let (Some(all), true) = (rw.all.as_ref(), qi == ki && ki == vin) {
                    let wd = qw + 2 * cc;
                    let x = c.z4(Reg::Visit, t * wd, "proj.all")?;
                    c.gemm(qi, t, D, all, x, wd, false)?;
                    if t > 8 {
                        c.p39_n[0] += 1;
                    }
                    (qraw, rraw, sink, gt, ldq) =
                        (x, x + 4 * nq, x + 4 * (nq + nr), x + 4 * (nq + nr + ns), wd);
                    let d = c.z4(Reg::Visit, t * kv * 4, "dkv")?;
                    (kraw, vraw, ldkv, dk, dv, lddyn) =
                        (x + 4 * qw, x + 4 * (qw + cc), wd, d, d, kv * 4);
                } else {
                    let xq = c.z4(Reg::Visit, t * qw, "proj.q")?;
                    (qraw, rraw, sink, gt, ldq) = (
                        xq,
                        xq + 4 * nq,
                        xq + 4 * (nq + nr),
                        xq + 4 * (nq + nr + ns),
                        qw,
                    );
                    let xk = c.z4(Reg::Visit, t * nk, "proj.k")?;
                    let xv = c.z4(Reg::Visit, t * nk, "proj.v")?;
                    if t > 8 {
                        // INK39 (`cat`, > 8 rows): the three group GEMMs (gemv3 is <= 8 rows)
                        c.gemm(qi, t, D, &rw.qg, xq, qw, false)?;
                        c.gemm(ki, t, D, &rw.kg, xk, nk, false)?;
                        c.gemm(vin, t, D, &rw.vg, xv, nk, false)?;
                        c.p39_n[0] += 3;
                    } else if c.fuse & FUSE_QKV != 0 {
                        // INK11: the three GEMVs as one launch (each output its own sum)
                        c.gemv3(
                            t,
                            &[
                                (qi, &rw.qg, xq, qw),
                                (ki, &rw.kg, xk, nk),
                                (vin, &rw.vg, xv, nk),
                            ],
                        )?;
                    } else {
                        c.gemm(qi, t, D, &rw.qg, xq, qw, false)?;
                        c.gemm(ki, t, D, &rw.kg, xk, nk, false)?;
                        c.gemm(vin, t, D, &rw.vg, xv, nk, false)?;
                    }
                    if glob {
                        (kraw, vraw, ldkv, dk, dv, lddyn) =
                            (xk, xv, nk, xk + 4 * cc, xv + 4 * cc, nk);
                    } else {
                        let d = c.z4(Reg::Visit, t * kv * 4, "dkv")?;
                        (kraw, vraw, ldkv, dk, dv, lddyn) = (xk, xv, nk, d, d, kv * 4);
                    }
                }
            } else {
                kraw = c.z4(Reg::Visit, t * cc, "kraw")?;
                vraw = c.z4(Reg::Visit, t * cc, "vraw")?;
                qraw = c.z4(Reg::Visit, t * h * HD, "qraw")?;
                rraw = c.z4(Reg::Visit, t * h * 16, "rraw")?;
                c.gemm(ki, t, D, &rw.k, kraw, cc, false)?;
                c.gemm(vin, t, D, &rw.v, vraw, cc, false)?;
                c.gemm(qi, t, D, &rw.q, qraw, h * HD, false)?;
                c.gemm(qi, t, D, &rw.r, rraw, h * 16, false)?;
                ldkv = cc;
                ldq = h * HD;
                if glob {
                    dk = c.z4(Reg::Visit, t * kv * 4, "dk")?;
                    dv = c.z4(Reg::Visit, t * kv * 4, "dv")?;
                    c.gemm(ki, t, D, rw.pk.as_ref().context("pk")?, dk, kv * 4, false)?;
                    c.gemm(vin, t, D, rw.pv.as_ref().context("pv")?, dv, kv * 4, false)?;
                } else {
                    let d = c.z4(Reg::Visit, t * kv * 4, "dkv")?;
                    (dk, dv) = (d, d);
                }
                lddyn = kv * 4;
                sink = 0;
                gt = 0;
            }
            // INK11: the state parity law (`kvc`): the state before position p lives in buffer
            // p & 1; a decode row's attention reads / writes it in-kernel, a chunk here
            let par = c.fuse & FUSE_KVC != 0 && cache.is_some();
            let kvc = par && push && cat && (self.batch || t == 1);
            ensure!(
                !par || kvc || (!self.batch && !self.graph),
                "the state parity law: a batched / captured row outside the kvc attention"
            );
            let mut st1 = (0, 0);
            let (kpool, vpool, sk, sv, sko, svo) = match cache {
                None => {
                    let sk = c.z4(Reg::Visit, 3 * cc, "sk")?;
                    let sv = c.z4(Reg::Visit, 3 * cc, "sv")?;
                    let sko = c.z4(Reg::Visit, 3 * cc, "sko")?;
                    let svo = c.z4(Reg::Visit, 3 * cc, "svo")?;
                    let kp = c.take(Reg::Visit, npg * PAGE * cc * 2, "kpool")?;
                    let vp = c.take(Reg::Visit, npg * PAGE * cc * 2, "vpool")?;
                    (kp, vp, sk, sv, sko, svo)
                }
                Some(k) => {
                    let [kp, vp, sko, svo] = k.pools[&(vi, ri)];
                    let [sk1, sv1] = k.pools2[&(vi, ri)];
                    st1 = (sk1, sv1);
                    let zero = !self.batch && (self.pos0 == 0 || k.ctl_reset);
                    if par && !kvc {
                        let pick = |p: u64| if p & 1 == 0 { (sko, svo) } else { (sk1, sv1) };
                        let (si, vi_) = if zero {
                            (k.zeros[&cc], k.zeros[&cc])
                        } else {
                            pick(self.pos0)
                        };
                        let (so, vo) = pick(self.pos0 + t);
                        (kp, vp, si, vi_, so, vo)
                    } else {
                        let (sk, sv) = if zero {
                            (k.zeros[&cc], k.zeros[&cc])
                        } else {
                            (sko, svo)
                        };
                        (kp, vp, sk, sv, sko, svo)
                    }
                }
            };
            let (sink, ldsink) = if cat { (sink, ldq) } else { (0, 0) };
            let o = c.z4(Reg::Visit, t * h * HD, "o")?;
            if kvc {
                // INK11: the conv / post / append + the attention in one launch
                c.launch(
                    "ink_attn_kvc",
                    [t, h, 1],
                    256,
                    &[
                        A::P(kraw),
                        A::P(vraw),
                        pi(ldkv),
                        A::P(qraw),
                        pi(ldq),
                        A::P(rraw),
                        pi(ldq),
                        A::P(dk),
                        A::P(dv),
                        pi(lddyn),
                        A::P(rw.wk),
                        A::P(rw.wv),
                        A::I(cs_),
                        A::I(l0),
                        A::I(ls),
                        A::P(rw.q_scale),
                        A::P(rw.rel_scale),
                        A::P(sko),
                        A::P(st1.0),
                        A::P(svo),
                        A::P(st1.1),
                        A::P(kpool),
                        A::P(vpool),
                        A::P(table),
                        pi(npg),
                        A::P(rseq),
                        A::P(rpos),
                        A::P(lw.rel_proj),
                        A::P(sink),
                        pi(ldsink),
                        A::P(o),
                        pi(h * HD),
                        pi(h),
                        pi(kv),
                        pi(EXT),
                        A::I(if glob { 0 } else { 1024 }),
                        A::I(i32::from(glob)),
                        A::F(QK_CLIP),
                        A::F(REL_CLIP),
                        A::F(NFLOOR),
                        A::F(ALPHA),
                    ],
                )?;
            } else {
                let qp = c.take(Reg::Visit, t * h * HD * 2, "qp")?;
                let rp = c.z4(Reg::Visit, t * h * 16, "rp")?;
                let (sko, svo) = match cache {
                    Some(k) if self.mrow > 0 => {
                        // INK20: every sequence's kv state is the commit's (its history entry);
                        // the kernel's own state write goes to scratch, so a sequence's rows
                        // across two 8-row tiles never race its in-place state
                        ensure!(!par, "a multi-sequence verify under the kvc parity law");
                        ensure!(
                            c.hist.is_some(),
                            "a multi-sequence verify without a history"
                        );
                        c.stash_m(sk, rseq, kraw, ldkv, t, self.mrow, cc, sko)?;
                        c.stash_m(sv, rseq, vraw, ldkv, t, self.mrow, cc, svo)?;
                        let sc = c.take(Reg::Visit, 2 * (k.seqs + 1) * 3 * cc * 4, "kv.scratch")?;
                        (sc, sc + (k.seqs + 1) * 3 * cc * 4)
                    }
                    _ => (sko, svo),
                };
                if c.hist.is_some() && self.mrow == 0 {
                    // INK12: a verify chunk is one sequence at slot `self.slot`
                    let so = self.slot * 3 * cc * 4;
                    c.stash(sk + so, kraw, ldkv, t, cc, sko + so)?;
                    c.stash(sv + so, vraw, ldkv, t, cc, svo + so)?;
                }
                // INK-DET: the glue reads a sequence's old conv state in its FIRST row tile and writes the
                // new one in its LAST; in place (state in == state out: every cached chunk past position 0)
                // that is a cross-workgroup race once the chunk spans more than one INK_R-row tile (the
                // glue's own law: in place only when a sequence's rows sit in one tile). Whether the last
                // tile's write landed before the first tile's read depended on the dispatch: the default was
                // not run-to-run reproducible at 129 / 257 / 300 / 777 / 1,025 / 1,279 / 1,777-row chunks.
                // The old states are copied to scratch first, so every row reads the state from before
                // the chunk (what the race's winning order read; the bytes of every size that reproduced).
                let (sk, sv) = match cache {
                    Some(k) if t > INK_R && (sk == sko || sv == svo) => {
                        let n = (k.seqs + 1) * 3 * cc;
                        let sc = c.take(Reg::Visit, 2 * n * 4, "kv.state.in")?;
                        for (src, dst) in [(sk, sc), (sv, sc + n * 4)] {
                            c.launch(
                                "ink_dr_copy",
                                [n.div_ceil(256).min(1024), 1, 1],
                                256,
                                &[A::P(src), A::P(dst), A::L(i64::try_from(n)?)],
                            )?;
                        }
                        c.det_n += 1;
                        (sc, sc + n * 4)
                    }
                    _ => (sk, sv),
                };
                c.launch(
                    "ink_kv_conv_post_append",
                    [t.div_ceil(INK_R), 2 * kv + h, 1],
                    128,
                    &[
                        A::P(kraw),
                        A::P(vraw),
                        pi(ldkv),
                        A::P(qraw),
                        pi(ldq),
                        A::P(rraw),
                        pi(if cat { ldq } else { h * 16 }),
                        A::P(dk),
                        A::P(dv),
                        pi(lddyn),
                        A::P(rw.wk),
                        A::P(rw.wv),
                        A::I(cs_),
                        A::I(l0),
                        A::I(ls),
                        A::P(rw.q_scale),
                        A::P(rw.rel_scale),
                        A::P(sk),
                        A::P(sv),
                        A::P(sko),
                        A::P(svo),
                        A::P(kpool),
                        A::P(vpool),
                        A::P(table),
                        pi(npg),
                        A::P(rseq),
                        A::P(rpos),
                        A::P(qp),
                        pi(h * HD),
                        A::P(rp),
                        pi(h * 16),
                        pi(t),
                        pi(kv),
                        A::I(i32::from(glob)),
                        A::F(QK_CLIP),
                        A::F(REL_CLIP),
                        A::F(NFLOOR),
                        A::F(ALPHA),
                    ],
                )?;
                let rel = if c.fast {
                    0
                } else {
                    c.z4(Reg::Visit, t * h * EXT, "rel")?
                };
                if !c.fast {
                    c.launch(
                        "ink_rel_bias",
                        [t, h, 1],
                        256,
                        &[
                            A::P(rp),
                            pi(h * 16),
                            A::P(lw.rel_proj),
                            A::P(rel),
                            pi(h * EXT),
                            pi(EXT),
                        ],
                    )?;
                }
                let (sink, ldsink) = if cat {
                    (sink, ldq)
                } else {
                    let _ = sink;
                    let sk = c.z4(Reg::Visit, t * h, "sink")?;
                    c.gemm(qi, t, D, &rw.sink, sk, h, false)?;
                    (sk, h)
                };
                // INK27: a prefill chunk (one sequence, consecutive positions) on the row-tiled body
                let rt = c.fast
                    && c.fa > 0
                    && t > 8
                    && self.pos0 + t > c.fa_floor
                    && !self.batch
                    && self.mrow == 0
                    && !self.vrow
                    && !self.graph;
                if rt {
                    // CONS40 `fa128`: wm on 128 rows a workgroup past the chunk-start floor
                    let w128 = c.fa_sym == "ink_fa35_wm"
                        && c.p40 & P40_FA128 != 0
                        && self.pos0 >= c.p40_fam
                        && (glob || c.p40 & P40_FA128L != 0);
                    let (sym, fr) = if w128 {
                        c.p40_n += 1;
                        ("ink_fa35_wm128", 128)
                    } else {
                        (c.fa_sym, c.fa)
                    };
                    c.fa_n += 1;
                    // INK55 task C: a global layer's late chunk as key segments + the merge
                    let ks55 = w128 && glob && c.p55.ks > 1 && self.pos0 >= c.p55.ks_floor;
                    let (sym, nseg) = if ks55 {
                        ("ink_fa55_ks128", c.p55.ks)
                    } else {
                        (sym, 1)
                    };
                    // INK-NUM: the 8-bit attention variant on wm128's launches (the same grid, block and arguments)
                    let sym = match (c.num.fa, c.num.fa4) {
                        (Some(v), _) if w128 && !ks55 => {
                            c.num_n[0] += 1;
                            v
                        }
                        (_, Some(v)) if sym == "ink_fa35_wm" => {
                            c.num_n[0] += 1;
                            v
                        }
                        _ => sym,
                    };
                    // INK-FAR: the restaged wm128 (same grid, block and arguments)
                    // (fr_n[1]: a wm128-form launch INK55 / INK-NUM took instead)
                    let sym = if w128 && c.fuse & FUSE_FR != 0 {
                        if sym == "ink_fa35_wm128" {
                            c.fr_n[0] += 1;
                            "ink_far_db128"
                        } else {
                            c.fr_n[1] += 1;
                            sym
                        }
                    } else {
                        sym
                    };
                    let part = if ks55 {
                        c.p55_n[2] += 1;
                        c.take(Reg::Visit, t * h * nseg * P55_KS_LD * 4, "fa55.part")?
                    } else {
                        0
                    };
                    let mut fargs = vec![
                        A::P(qp),
                        pi(h * HD),
                        A::P(kpool),
                        A::P(vpool),
                        A::P(table),
                        pi(npg),
                        A::P(rseq),
                        A::P(rpos),
                        A::P(rp),
                        pi(h * 16),
                        A::P(lw.rel_proj),
                        A::P(sink),
                        pi(ldsink),
                        A::P(o),
                        pi(h * HD),
                        pi(t),
                        pi(h),
                        pi(kv),
                        pi(EXT),
                        A::I(if glob { 0 } else { 1024 }),
                    ];
                    if ks55 {
                        fargs.extend([A::P(part), pi(nseg)]);
                        c.launch(sym, [t.div_ceil(fr), h, nseg], 256, &fargs)?;
                        c.launch(
                            "ink_fa55_comb",
                            [t, h, 1],
                            128,
                            &[
                                A::P(part),
                                A::P(sink),
                                pi(ldsink),
                                A::P(o),
                                pi(h * HD),
                                pi(h),
                                pi(nseg),
                            ],
                        )?;
                    } else {
                        c.launch(
                            sym,
                            [t.div_ceil(fr), h, 1],
                            if sym.starts_with("ink_fa35")
                                || sym.starts_with("ink_num_fa")
                                || sym.starts_with("ink_far")
                            {
                                // 16 rows a wave (wm32 was launched at 128 threads > its 64-thread bound)
                                2 * fr as u32
                            } else {
                                256
                            },
                            &[
                                A::P(qp),
                                pi(h * HD),
                                A::P(kpool),
                                A::P(vpool),
                                A::P(table),
                                pi(npg),
                                A::P(rseq),
                                A::P(rpos),
                                A::P(rp),
                                pi(h * 16),
                                A::P(lw.rel_proj),
                                A::P(sink),
                                pi(ldsink),
                                A::P(o),
                                pi(h * HD),
                                pi(t),
                                pi(h),
                                pi(kv),
                                pi(EXT),
                                A::I(if glob { 0 } else { 1024 }),
                            ],
                        )?;
                    }
                } else if c.fast && glob && ks49_smax(&c.p49, h, npg * PAGE) > 1 {
                    // INK49 `ks`: the key range cut into segments + the merge (S = 1 below the
                    // threshold runs v1's body and epilogue in the part kernel: byte-equal)
                    let smax = ks49_smax(&c.p49, h, npg * PAGE);
                    let part = c.take(Reg::Visit, t * h * smax * P49_LD * 4, "ks49.part")?;
                    let law = [
                        A::P(part),
                        pi(smax),
                        A::I(i32::try_from(c.p49.thresh.min(i32::MAX as u64))?),
                        pi(c.p49.segmin),
                    ];
                    let mut args = vec![
                        A::P(qp),
                        pi(h * HD),
                        A::P(kpool),
                        A::P(vpool),
                        A::P(table),
                        pi(npg),
                        A::P(rseq),
                        A::P(rpos),
                        A::P(rp),
                        pi(h * 16),
                        A::P(lw.rel_proj),
                        A::P(sink),
                        pi(ldsink),
                        A::P(o),
                        pi(h * HD),
                        pi(h),
                        pi(kv),
                        pi(EXT),
                        A::I(0),
                    ];
                    args.extend(law.iter().cloned());
                    // INK54 `rv<N>`: a verify launch's rows of one sequence share each key load
                    // (a single-sequence verify: ceil(t / R) groups; a multi-sequence verify: at
                    // most one ragged group more a sequence slot; a batched decode has no rows to share)
                    let rr = if c.p49.rv == 4 { 4 } else { 8 };
                    let groups = if self.vrow && self.mrow == 0 && !self.batch {
                        Some(t.div_ceil(rr))
                    } else if self.mrow > 0 {
                        Some(t.min(t.div_ceil(rr) + cache.map_or(t, |k| k.seqs + 1)))
                    } else {
                        None
                    };
                    if let (true, true, Some(gx)) = (c.p49.rv != 0, t > 1, groups) {
                        let (sym, gy) = ks54_launch(c.p49.rv, h, kv);
                        let mut rargs = args.clone();
                        rargs.push(pi(t));
                        c.launch(sym, [gx, gy, smax], 256, &rargs)?;
                        // the groups whose rows are all at S = 1: INK49's per-row body beside it
                        let mut sargs = args.clone();
                        sargs.push(pi(rr));
                        c.launch("ink_ks54_short", [t, h, smax], 256, &sargs)?;
                        c.p54_n += 1;
                    } else {
                        c.launch("ink_ks49_part", [t, h, smax], 256, &args)?;
                    }
                    let mut args = vec![
                        A::P(rpos),
                        A::P(sink),
                        pi(ldsink),
                        A::P(o),
                        pi(h * HD),
                        pi(h),
                        A::I(0),
                    ];
                    args.extend(law.iter().cloned());
                    c.launch("ink_ks49_comb", [t, h, 1], 128, &args)?;
                    c.p49_n[0] += 1;
                } else if c.fast {
                    c.launch(
                        "ink_attn_bias_sink_v1",
                        [t, h, 1],
                        256,
                        &[
                            A::P(qp),
                            pi(h * HD),
                            A::P(kpool),
                            A::P(vpool),
                            A::P(table),
                            pi(npg),
                            A::P(rseq),
                            A::P(rpos),
                            A::P(rp),
                            pi(h * 16),
                            A::P(lw.rel_proj),
                            A::P(sink),
                            pi(ldsink),
                            A::P(o),
                            pi(h * HD),
                            pi(h),
                            pi(kv),
                            pi(EXT),
                            A::I(if glob { 0 } else { 1024 }),
                        ],
                    )?;
                } else {
                    c.launch(
                        "ink_attn_bias_sink_v0",
                        [t, h, 1],
                        256,
                        &[
                            A::P(qp),
                            pi(h * HD),
                            A::P(kpool),
                            A::P(vpool),
                            A::P(table),
                            pi(npg),
                            A::P(rseq),
                            A::P(rpos),
                            A::P(rel),
                            pi(h * EXT),
                            A::P(sink),
                            pi(ldsink),
                            A::P(o),
                            pi(h * HD),
                            pi(h),
                            pi(kv),
                            pi(EXT),
                            A::I(if glob { 0 } else { 1024 }),
                        ],
                    )?;
                }
            }
            let (gt, ldg) = if cat {
                (gt, ldq)
            } else {
                let _ = gt;
                let g = c.z4(Reg::Visit, t * h * HD, "gt")?;
                c.gemm(qi, t, D, &rw.gate, g, h * HD, false)?;
                (g, h * HD)
            };
            if c.fast && t <= 8 && (h * HD) % 256 == 0 {
                // INK9: o * sigmoid(g) formed in the o GEMV's staging (byte-equal)
                ensure!(rw.o.addr % 16 == 0, "o_proj not 16-byte aligned");
                if let (Some(pf), true) = (push_to, ri + 1 == ngroups) {
                    let ctr = c.fz + FZ_CTR;
                    // INK10 h2: the 16-wide push tile measured slower at N 2,304 (42.5 vs 40 us
                    // a launch): the narrow form serves N <= 1,024 only
                    let w8 = rw.o.sc != 0;
                    // INK17 (`g16`): the 8-bit push on the 16-wide tile at N 2,304 too
                    let narrow = c.fuse & FUSE_GEMV != 0
                        && (h * HD / 256) % 3 == 0
                        && (D <= 1024 || (w8 && c.fuse & FUSE_G16 != 0));
                    let gw = if narrow { 16 } else { 64 };
                    nfl = D / gw;
                    // INK54 `wk`: wake the idle P2P path right before the pushing GEMV
                    if c.p54.wake {
                        c.launch("ink_wake54", [1, 1, 1], 32, &[A::P(pf + FZ_WAKE)])?;
                        c.wake_n += 1;
                    }
                    let mut args = vec![
                        A::P(o),
                        pi(h * HD),
                        A::P(gt),
                        pi(ldg),
                        A::P(rw.o.addr),
                        pi(h * HD),
                    ];
                    if w8 {
                        // INK14: the 8-bit o_proj (codes + scales)
                        args.extend([A::P(rw.o.sc), pi(h * HD / 32)]);
                    }
                    args.extend([
                        A::P(out),
                        pi(D),
                        pi(t),
                        pi(D),
                        pi(h * HD),
                        A::I(i32::from(ri > 0)),
                        A::P(pf),
                        pi(D),
                        A::P(pf + FZ_FLAGS),
                        A::P(ctr),
                    ]);
                    c.launch(
                        match (narrow, w8) {
                            (true, false) => "ink_gemv_gate_push_n16",
                            (false, false) => "ink_gemv_gate_push",
                            (true, true) => "ink_gemv_gate_push_n16_w8",
                            (false, true) => "ink_gemv_gate_push_w8",
                        },
                        [D.div_ceil(gw), 1, 1],
                        256,
                        &args,
                    )?;
                    pushed = true;
                    continue;
                }
                if rw.o.sc != 0 {
                    c.launch(
                        "ink_gemv_gate_f32_w8",
                        [D.div_ceil(64), 1, 1],
                        256,
                        &[
                            A::P(o),
                            pi(h * HD),
                            A::P(gt),
                            pi(ldg),
                            A::P(rw.o.addr),
                            pi(h * HD),
                            A::P(rw.o.sc),
                            pi(h * HD / 32),
                            A::P(out),
                            pi(D),
                            pi(t),
                            pi(D),
                            pi(h * HD),
                            A::I(i32::from(ri > 0)),
                        ],
                    )?;
                    continue;
                }
                c.launch(
                    "ink_gemv_gate_f32_bf16",
                    [D.div_ceil(64), 1, 1],
                    256,
                    &[
                        A::P(o),
                        pi(h * HD),
                        A::P(gt),
                        pi(ldg),
                        A::P(rw.o.addr),
                        pi(h * HD),
                        A::P(out),
                        pi(D),
                        pi(t),
                        pi(D),
                        pi(h * HD),
                        A::I(i32::from(ri > 0)),
                    ],
                )?;
                continue;
            }
            let og = c.z4(Reg::Visit, t * h * HD, "og")?;
            // INK29 `fq`: the o input's q8 in the out_gate launch (byte-equal to the pair; only
            // where the iu8 GEMM will read it at INK25's own quant law)
            let fq = c.p29 & P29_FQ != 0
                && c.i8_live
                && rw.o.sc != 0
                && c.p29 & (P29_LS | P29_I8IN) == 0
                && (h * HD) % 128 == 0
                && og % 16 == 0
                && !c.i8_cache.iter().any(|e| e.0 == og);
            if fq {
                let b16 = c.p29 & P29_B16 != 0;
                let qa = c.take(Reg::Visit, t * h * HD, "i8.qa")?;
                let sa = c.z4(Reg::Visit, t * h * HD / if b16 { 16 } else { 32 }, "i8.sa")?;
                c.launch(
                    if b16 {
                        "ink29_out_gate_q8_b16"
                    } else {
                        "ink29_out_gate_q8"
                    },
                    [(t * h * HD / 8).div_ceil(256), 1, 1],
                    256,
                    &[
                        A::P(o),
                        pi(h * HD),
                        A::P(gt),
                        pi(ldg),
                        A::P(og),
                        pi(h * HD),
                        pi(t),
                        pi(h * HD),
                        A::P(qa),
                        A::P(sa),
                    ],
                )?;
                c.i8_cache.push((og, t, h * HD, qa, sa));
                c.p29_n[3] += 1;
            } else {
                c.launch(
                    "ink_out_gate",
                    [1024.min((t * h * HD).div_ceil(256)), 1, 1],
                    256,
                    &[
                        A::P(o),
                        pi(h * HD),
                        A::P(gt),
                        pi(ldg),
                        A::P(og),
                        pi(h * HD),
                        pi(t),
                        pi(h * HD),
                    ],
                )?;
            }
            c.gemm(og, t, h * HD, &rw.o, out, D, ri > 0)?;
        }
        if pushed {
            return Ok(Red::Pushed(out, nfl));
        }
        self.reduce_red(c, out, t)
    }

    fn moe(&self, c: &mut Card<'_, '_>, l: u32, h: u64, t: u64, push: bool) -> anyhow::Result<Red> {
        let lw = &self.w.layers[l as usize];
        let u = c.z4(Reg::Visit, t * D, "u")?;
        let ids = c.z4(Reg::Visit, t * 8, "ids")?;
        let wts = c.z4(Reg::Visit, t * 8, "wts")?;
        let mut tail_sk: Option<u64> = None;
        let parts: Vec<(u64, u64, Option<u64>)> = if self.w.tp == 1 {
            vec![(0, 128, None)]
        } else if let Some(pr) = self.peer {
            let r = u64::from(pr.rank);
            vec![(64 * r, 64, Some(r))]
        } else {
            vec![(0, 64, Some(0)), (64, 64, Some(1))]
        };
        let push_to = match self.peer {
            Some(pr) if push && pr.dev && pr.pfz != 0 && parts.len() == 1 => Some(pr.pfz),
            _ => None,
        };
        let a8 = c.take(Reg::Visit, t * D, "a8")?;
        let as_ = c.z4(Reg::Visit, t, "as")?;
        // INK10: the route's sort tables of part 0, taken before the route when it is fused
        let mut tabs0: Option<[u64; 7]> = None;
        // INK61 `b`: the router launch wrote a8 / as too
        let mut q_done = false;
        // INK30: `r1` also takes every row count the logits + tail pair ran (<= 32, <= 8 under pf):
        // the 24-row batched verify; the same tables (the tail's stable 256-wide rank)
        let r1_rows = if c.pf { 8 } else { 32 };
        let route_fused = c.fast
            && c.fuse & FUSE_ROUTE != 0
            && (t <= 8 || (c.fuse & FUSE_R1 != 0 && t <= r1_rows))
            && c.fz != 0;
        if route_fused {
            let tb = Self::route_tables(c, t, parts[0].1, 16)?;
            let sk = c.z4(Reg::Visit, t * 256, "route.sk")?;
            let (lo, nloc) = (parts[0].0, parts[0].1);
            // INK17 (`rt`): the tail per row (`ink_route_fused_rt`) at > 1 row
            let rt = c.fuse & FUSE_RT != 0 && t > 1;
            // INK28 (`r1`): one workgroup a row, every row count <= 8 (INK30: <= 32)
            let r1 = c.fuse & FUSE_R1 != 0;
            let mut args = vec![
                A::P(h),
                pi(D),
                A::P(lw.post_ln),
                A::P(lw.router),
                A::P(lw.bias),
                A::P(u),
                pi(D),
                A::P(sk),
                pi(D),
                A::P(ids),
                A::P(wts),
                A::F(8.0),
                A::P(a8),
                pi(D),
                A::P(as_),
                pi(t),
                pi(lo),
                pi(nloc),
                A::P(tb[0]),
                A::P(tb[1]),
                A::P(tb[2]),
                A::P(tb[3]),
                A::P(tb[4]),
                A::P(tb[5]),
                A::P(tb[6]),
                A::P(c.fz + FZ_ARRIVE),
            ];
            if rt || r1 {
                args.push(A::P(c.fz + FZ_RT));
            }
            c.launch(
                if r1 {
                    "ink_route_r1"
                } else if rt {
                    "ink_route_fused_rt"
                } else {
                    "ink_route_fused"
                },
                [t, if r1 { 1 } else { 16 }, 1],
                128,
                &args,
            )?;
            tabs0 = Some(tb);
        } else if c.fast && t <= if c.pf { 8 } else { 32 } {
            // INK9: ink_route_logits + ink_route_tail (the parent's order, byte-equal); INK15
            // (`--ink-prefill-gemm pf`): a prefill chunk of 9..32 rows takes the parent instead
            // (census: logits + tail 340 us vs the parent's ~100 at 26 rows)
            let sk = c.z4(Reg::Visit, t * 256, "route.sk")?;
            c.launch(
                "ink_route_logits",
                [t, 16, 1],
                128,
                &[
                    A::P(h),
                    pi(D),
                    A::P(lw.post_ln),
                    A::P(lw.router),
                    A::P(lw.bias),
                    A::P(u),
                    pi(D),
                    A::P(sk),
                    pi(D),
                ],
            )?;
            // INK9: the top-8 rides ink_route_tail with the act quant and the first route sort
            tail_sk = Some(sk);
        } else if t > 8
            && c.p35_live
            && c.p37 & P37_GLUE != 0
            && c.p37 & P37_GLUE8 == 0
            && c.p61 & P61_RQ8 != 0
        {
            // INK61 `b`: INK37's 4-row router + the act quant of its u in one launch (the same bytes)
            c.p61_n[1] += 1;
            c.launch(
                "ink61_route_q8_e128_r4",
                [t.div_ceil(4), 1, 1],
                128,
                &[
                    A::P(h),
                    pi(D),
                    A::P(lw.post_ln),
                    A::P(lw.router),
                    A::P(lw.bias),
                    A::P(u),
                    pi(D),
                    A::P(ids),
                    A::P(wts),
                    pi(D),
                    A::F(8.0),
                    pi(t),
                    A::P(a8),
                    pi(D),
                    A::P(as_),
                ],
            )?;
            q_done = true;
        } else if t > 8 && c.p35_live && c.p37 & (P37_GLUE | P37_GLUE8) != 0 {
            // INK37 `glue`: the same bytes, R rows a workgroup (the router rows read once per R)
            let r = if c.p37 & P37_GLUE8 != 0 { 8 } else { 4 };
            c.p37_n[1] += 1;
            c.launch(
                if r == 8 {
                    "ink37_post_norm_route_e128_r8"
                } else {
                    "ink37_post_norm_route_e128_r4"
                },
                [t.div_ceil(r), 1, 1],
                128,
                &[
                    A::P(h),
                    pi(D),
                    A::P(lw.post_ln),
                    A::P(lw.router),
                    A::P(lw.bias),
                    A::P(u),
                    pi(D),
                    A::P(ids),
                    A::P(wts),
                    pi(D),
                    A::F(8.0),
                    pi(t),
                ],
            )?;
        } else {
            c.launch(
                "ink_post_norm_route_e128",
                [t, 1, 1],
                128,
                &[
                    A::P(h),
                    pi(D),
                    A::P(lw.post_ln),
                    A::P(lw.router),
                    A::P(lw.bias),
                    A::P(u),
                    pi(D),
                    A::P(ids),
                    A::P(wts),
                    pi(D),
                    A::F(8.0),
                ],
            )?;
        }
        let kind = self.x.kind[&l].as_str();
        if tail_sk.is_none() && tabs0.is_none() && !q_done {
            c.launch(
                "ink_act_quant_rows",
                [t, 1, 1],
                256,
                &[A::P(u), pi(D), A::P(a8), pi(D), A::P(as_), pi(D)],
            )?;
        }
        let y = c.z4(Reg::Visit, t * D, "y")?;
        let mut pushed = false;
        for (pidx, &(lo, nloc, rk)) in parts.iter().enumerate() {
            // INK29 `mt`: 32 / 64-row expert tiles on the NVFP4 layers (the sort's own path only)
            let sorted = !(pidx == 0 && (tabs0.is_some() || tail_sk.is_some()));
            // INK37 `moe`: FN153's grouped prefill tile (byte-equal to the fn148 ks1 cells per row)
            let p37r = if sorted && t > 8 && kind == "nvfp4_native" && c.p35_live {
                p37_rows(c.p37, t)
            } else {
                None
            };
            // INK60 `f16`: the scale-folded f16 cells at INK37's 64-row tile, both record kinds, wherever
            // INK37's tile fires for the NVFP4 layers (the same chunk rows on the MXFP8 layers)
            let p60 = c.p60 & P60_F16 != 0
                && sorted
                && t > 8
                && c.p35_live
                && (kind == "nvfp4_native" || kind == "mxfp8_native")
                && p37_rows(c.p37 | P37_MOE, t).is_some();
            // INK61 `a`: the MXFP8 cell on INK37's 64-row tile at the same chunk rows (byte-equal per row)
            let p61a = !p60
                && c.p61 & P61_MX8 != 0
                && sorted
                && t > 8
                && c.p35_live
                && kind == "mxfp8_native"
                && p37_rows(c.p37 | P37_MOE, t).is_some();
            // INK62: the NVFP4 cell's byte-equal schedules where INK37's 64-row tile fires (`moe`, not `moe8`)
            let p62 = if !p60 && kind == "nvfp4_native" && p37r == Some(64) {
                p62_body(c.p62)
            } else {
                None
            };
            let tr = if let Some((.., rows, _)) = p62 {
                rows
            } else if p60 || p61a {
                64
            } else if let Some(r) = p37r {
                r
            } else if sorted && t > 8 && kind == "nvfp4_native" && c.p29 & P29_MT != 0 {
                mt_rows(t)
            } else {
                16
            };
            let (maxrows, maxt) = (t * 8 + tr * nloc, t * 8 / tr + nloc);
            let [row_tok, row_slot, te, tr0, tn, meta, pos] = match (pidx, tabs0) {
                (0, Some(tb)) => tb,
                _ => Self::route_tables(c, t, nloc, tr)?,
            };
            if pidx == 0 && tabs0.is_some() {
                // INK10: the tail ran inside ink_route_fused
            } else if let (Some(sk), 0) = (tail_sk, pidx) {
                c.launch(
                    "ink_route_tail",
                    [t + 1, 1, 1],
                    256,
                    &[
                        A::P(sk),
                        A::P(ids),
                        A::P(wts),
                        A::F(8.0),
                        A::P(u),
                        pi(D),
                        A::P(a8),
                        pi(D),
                        A::P(as_),
                        pi(D),
                        pi(t),
                        pi(lo),
                        pi(nloc),
                        A::P(row_tok),
                        A::P(row_slot),
                        A::P(te),
                        A::P(tr0),
                        A::P(tn),
                        A::P(meta),
                        A::P(pos),
                    ],
                )?;
            } else {
                // INK29 `rs`: the same outputs, a workgroup an expert (prefill chunks)
                let v2 = (c.p29 & P29_RS != 0 && t > 8) || tr > 16;
                if v2 {
                    c.p29_n[2] += 1;
                }
                c.launch(
                    match (v2, tr) {
                        (_, 128) => "ink37_route_sort_e128_v2_t128",
                        (_, 32) => "ink29_route_sort_e128_v2_t32",
                        (_, 64) => "ink29_route_sort_e128_v2_t64",
                        (true, _) => "ink29_route_sort_e128_v2",
                        _ => "ink_route_sort_e128",
                    },
                    [if v2 { nloc } else { 1 }, 1, 1],
                    256,
                    &[
                        A::P(ids),
                        pi(t),
                        pi(lo),
                        pi(nloc),
                        A::P(row_tok),
                        A::P(row_slot),
                        A::P(te),
                        A::P(tr0),
                        A::P(tn),
                        A::P(meta),
                        A::P(pos),
                    ],
                )?;
            }
            let dummy = c.z4(Reg::Visit, 64, "dummy")?;
            let cnt = c.z4(Reg::Visit, 64, "cnt")?;
            let off = rk.map_or(0, |r| r * 64 * 3 * 8);
            let (xgu, xdn) = (self.x.xp[&(l, 0)] + off, self.x.xp[&(l, 1)] + off);
            let tt = [A::P(te), A::P(tr0), A::P(tn), A::P(row_tok), A::P(meta)];
            let gu = c.scr_take(t, maxrows * 2 * I * 2, "gu")?;
            let dn = c.scr_take(t, maxrows * D * 2, "dn")?;
            let mut a1 = vec![A::P(a8), A::P(xgu)];
            a1.extend(tt.iter().cloned());
            if c.p62_routes && kind == "nvfp4_native" && p37r.is_some() {
                // INK62 census: the tables are on the card after the sort (a sync: census runs only;
                // the pending merged zero run is issued first, as the next launch would)
                c.flush_z()?;
                c.hip.sync_stream(&c.stream)?;
                let rd = |c: &Card<'_, '_>, a: u64, n: u64| -> anyhow::Result<Vec<u32>> {
                    Ok(c.read(a, n as usize * 4)?
                        .chunks_exact(4)
                        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                        .collect())
                };
                let nt = u64::from(rd(c, meta, 1)?[0]);
                let (tex, tnv) = (rd(c, te, nt)?, rd(c, tn, nt)?);
                let mut rows = vec![0u32; nloc as usize];
                for (e, n) in tex.iter().zip(&tnv) {
                    rows[*e as usize] += n;
                }
                c.routes62.push((t, rows));
            }
            let (s1, s0) = match kind {
                "nvfp4_native" if p60 => {
                    c.p60_n[0] += 1;
                    ("ink60_f16_nv2_g1", "ink60_f16_nv2_g0")
                }
                "mxfp8_native" if p60 => {
                    c.p60_n[1] += 1;
                    ("ink60_f16_mx_g1", "ink60_f16_mx_g0")
                }
                "mxfp4" => (
                    "moe_grouped_w4a8_bk128_ks1_tm1_g1",
                    "moe_grouped_w4a8_bk128_ks1_tm1_g0",
                ),
                "nvfp4_native" if p62.is_some() => {
                    let (g1, g0, _, _, li) = p62.unwrap_or_default();
                    c.p62_n[li] += 1;
                    c.p37_n[0] += 1;
                    (g1, g0)
                }
                "nvfp4_native" if p37r.is_some() => {
                    c.p37_n[0] += 1;
                    if tr == 128 {
                        ("fn153_w4a8b_pf_tm8_g1", "fn153_w4a8b_pf_tm8_g0")
                    } else {
                        ("fn153_w4a8b_pf_tm4_g1", "fn153_w4a8b_pf_tm4_g0")
                    }
                }
                "nvfp4_native" => match tr {
                    32 => (
                        "fn148_w4a8b_bk128_ks1_tm2_g1",
                        "fn148_w4a8b_bk128_ks1_tm2_g0",
                    ),
                    64 => (
                        "fn148_w4a8b_bk128_ks1_tm4_g1",
                        "fn148_w4a8b_bk128_ks1_tm4_g0",
                    ),
                    _ => (
                        "fn148_w4a8b_bk128_ks1_tm1_g1",
                        "fn148_w4a8b_bk128_ks1_tm1_g0",
                    ),
                },
                "mxfp8_native" if p61a => {
                    c.p61_n[0] += 1;
                    ("ink61_mx8_tm4_n2_g1", "ink61_mx8_tm4_n2_g0")
                }
                "mxfp8_native" => ("ink_mx8_w8a8_g1", "ink_mx8_w8a8_g0"),
                k => bail!("layer {l}: expert kind {k:?}"),
            };
            // INK60: the f16 cells take FN148's signature for both kinds (`cnt` = the range counter)
            let cnt60 = if p60 { c.p60_cnt } else { cnt };
            if kind == "mxfp8_native" && !p60 {
                a1.extend([A::P(as_), A::P(gu), pi(2 * I), pi(D)]);
            } else {
                a1.extend([
                    A::P(as_),
                    A::P(dummy),
                    A::P(cnt60),
                    A::P(gu),
                    pi(2 * I),
                    pi(D),
                    A::I(0),
                ]);
                if kind == "nvfp4_native" || p60 {
                    a1.push(pi(I));
                }
            }
            // INK60: the NVFP4 f16 body (nv2) is 256 columns a workgroup
            let bn = if let Some((_, _, b, ..)) = p62 {
                b
            } else if p60 && kind == "nvfp4_native" {
                256
            } else if p61a {
                P61_MX8_BN
            } else {
                128
            };
            // INKL1: the fused back half at the decode tile (the FN148 ks1 tm1 cells, no prefill tile, no wake)
            let l1 = c.fuse & FUSE_L1 != 0
                && kind == "nvfp4_native"
                && tr == 16
                && !p60
                && !p61a
                && p62.is_none()
                && p37r.is_none()
                && t <= 32
                && !c.p54.wake
                && !c.p54.wake_early;
            if c.fuse & FUSE_L1 != 0 && !l1 {
                c.l1_n[2] += 1;
            }
            if l1 {
                let q8 = c.scr_take(t, maxrows * I, "q8")?;
                let qs = c.z4(Reg::Visit, maxrows, "qs")?;
                let tick_gu = c.z4(Reg::Visit, maxt, "l1.tick.gu")?;
                let pmax = c.scr_take(t, maxrows * (2 * I / bn) * 4, "l1.pmax")?;
                let tick_dn = c.z4(Reg::Visit, t, "l1.tick.dn")?;
                a1.extend([
                    A::P(row_slot),
                    A::P(q8),
                    pi(I),
                    A::P(qs),
                    pi(I),
                    A::F(4.0),
                    A::F(25.0),
                    A::P(pmax),
                    A::P(tick_gu),
                ]);
                let mq = c.fuse & FUSE_MQ != 0;
                c.launch(
                    if mq { "ink_l1mq_gu" } else { "ink_l1_gu" },
                    [2 * I / bn, maxt, 1],
                    256,
                    &a1,
                )?;
                c.l1_n[0] += 1;
                let mut a0 = vec![A::P(q8), A::P(xdn)];
                a0.extend(tt.iter().cloned());
                a0.extend([
                    A::P(qs),
                    A::P(dummy),
                    A::P(cnt),
                    A::P(dn),
                    pi(D),
                    pi(I),
                    A::I(0),
                    pi(D),
                    A::P(pos),
                    A::P(wts),
                    A::P(y),
                    pi(D),
                    A::I(i32::from(pidx > 0)),
                ]);
                c.l1_n[1] += 1;
                if let Some(pf) = push_to {
                    a0.extend([
                        A::P(pf + FZ_SITE),
                        pi(D),
                        A::P(pf + FZ_SITE + FZ_FLAGS),
                        A::P(c.fz + FZ_SITE + FZ_CTR),
                        pi(t),
                        A::P(tick_dn),
                    ]);
                    c.launch(
                        if mq {
                            "ink_l1mq_dn_push"
                        } else {
                            "ink_l1_dn_push"
                        },
                        [D / bn, maxt, 1],
                        256,
                        &a0,
                    )?;
                    pushed = true;
                } else {
                    a0.extend([A::P(0), pi(D), A::P(0), A::P(0), pi(t), A::P(tick_dn)]);
                    c.launch(
                        if mq { "ink_l1mq_dn" } else { "ink_l1_dn" },
                        [D / bn, maxt, 1],
                        256,
                        &a0,
                    )?;
                }
                continue;
            }
            c.launch(s1, [2 * I / bn, maxt, 1], 256, &a1)?;
            let q8 = c.scr_take(t, maxrows * I, "q8")?;
            let qs = c.z4(Reg::Visit, maxrows, "qs")?;
            c.launch(
                "ink_swiglu_q8",
                [maxrows, 1, 1],
                256,
                &[
                    A::P(gu),
                    pi(2 * I),
                    A::P(row_slot),
                    A::P(meta),
                    A::P(0),
                    pi(I),
                    A::P(q8),
                    pi(I),
                    A::P(qs),
                    pi(I),
                    A::F(4.0),
                    A::F(25.0),
                ],
            )?;
            let mut a0 = vec![A::P(q8), A::P(xdn)];
            a0.extend(tt.iter().cloned());
            if kind == "mxfp8_native" && !p60 {
                a0.extend([A::P(qs), A::P(dn), pi(D), pi(I)]);
            } else {
                a0.extend([
                    A::P(qs),
                    A::P(dummy),
                    A::P(cnt60),
                    A::P(dn),
                    pi(D),
                    pi(I),
                    A::I(0),
                ]);
                if kind == "nvfp4_native" || p60 {
                    a0.push(pi(D));
                }
            }
            // INK54 `wke`: the MoE site's wake before the down GEMM (lead = its run time)
            if let (Some(pf), true) = (push_to, c.p54.wake_early) {
                c.launch("ink_wake54", [1, 1, 1], 32, &[A::P(pf + FZ_WAKE)])?;
                c.wake_n += 1;
            }
            c.launch(s0, [D / bn, maxt, 1], 256, &a0)?;
            if let Some(pf) = push_to {
                if c.p54.wake && !c.p54.wake_early {
                    c.launch("ink_wake54", [1, 1, 1], 32, &[A::P(pf + FZ_WAKE)])?;
                    c.wake_n += 1;
                }
                let ctr = c.fz + FZ_SITE + FZ_CTR;
                c.launch(
                    if c.fuse & FUSE_P30 != 0 {
                        "ink_combine_push_p"
                    } else {
                        "ink_combine_push"
                    },
                    [t, 1, 1],
                    256,
                    &[
                        A::P(dn),
                        pi(D),
                        A::P(pos),
                        A::P(wts),
                        A::P(y),
                        pi(D),
                        pi(D),
                        A::I(i32::from(pidx > 0)),
                        A::P(pf + FZ_SITE),
                        pi(D),
                        A::P(pf + FZ_SITE + FZ_FLAGS),
                        A::P(ctr),
                    ],
                )?;
                pushed = true;
                continue;
            }
            c.launch(
                "ink_moe_combine",
                [t, 1, 1],
                256,
                &[
                    A::P(dn),
                    pi(D),
                    A::P(pos),
                    A::P(wts),
                    A::P(y),
                    pi(D),
                    pi(D),
                    A::I(i32::from(pidx > 0)),
                ],
            )?;
        }
        if pushed {
            return Ok(Red::Pushed(y, t));
        }
        self.reduce_red(c, y, t)
    }

    /// The route sort's tables of one part (`[row_tok, row_slot, te, tr0, tn, meta, pos]`).
    fn route_tables(c: &mut Card<'_, '_>, t: u64, nloc: u64, tr: u64) -> anyhow::Result<[u64; 7]> {
        let (maxrows, maxt) = (t * 8 + tr * nloc, t * 8 / tr + nloc);
        Ok([
            c.z4(Reg::Visit, maxrows, "row_tok")?,
            c.neg1(maxrows, "row_slot")?,
            c.z4(Reg::Visit, maxt, "te")?,
            c.z4(Reg::Visit, maxt, "tr0")?,
            c.z4(Reg::Visit, maxt, "tn")?,
            c.z4(Reg::Visit, 4, "meta")?,
            c.z4(Reg::Visit, t * 8, "pos")?,
        ])
    }

    /// INK10: the fused decode form applies (the fast bodies, `--ink-fuse x`, decode / verify rows
    /// of a carried cache: every sconv reads its carried state).
    /// A visit's reduce: DMA-WIRE's wire (`dw`) on an eager single-sequence prefill chunk of
    /// >= DW_MIN_ROWS rows (the plain layer form consumes it), else the peer's reduce.
    fn reduce_red(&self, c: &mut Card<'_, '_>, partial: u64, t: u64) -> anyhow::Result<Red> {
        let Some(pr) = self.peer else {
            return Ok(Red::Done(partial));
        };
        if c.fuse & FUSE_DW != 0 && t >= DW_MIN_ROWS {
            if c.dw.is_some()
                && pr.dev
                && t <= P55_ROWS
                && partial % 16 == 0
                && c.p55.mode == Some(3)
                && !self.graph
                && !self.batch
                && !self.vrow
                && self.mrow == 0
                && c.hist.is_none()
                && !c.ov_live
            {
                return Ok(Red::Dma(c.dw_send(partial, t)?));
            }
            c.dw_n[1] += 1;
        }
        Ok(Red::Done(pr.reduce(c, partial, t)?))
    }

    /// DMA-WIRE: the plain layer form's tail after an attention reduce on the wire: per slab the
    /// attention sconv (folding own + peer), the mlp depth and the message gate, then the MoE; its
    /// reduce on the wire too (per slab the mlp sconv), else the shipped tail.
    #[allow(clippy::too_many_arguments)]
    fn layer_dw(
        &self,
        c: &mut Card<'_, '_>,
        cache: Option<&Cache>,
        l: u32,
        vi: usize,
        t: u64,
        x: u64,
        blocks: &mut Vec<u64>,
        msgs: Option<&[u64]>,
        own16: u64,
    ) -> anyhow::Result<(u64, Option<Vec<u64>>)> {
        let lw = &self.w.layers[l as usize];
        let boundary = l % BLOCK == 0;
        let zst = c.z4(Reg::Visit, 3 * D, "zst")?;
        let (s2i, s3i, s2o, s3o) = match cache {
            None => (zst, zst, 0, 0),
            Some(k) => {
                let so = self.slot * 3 * D * 4;
                let (s2o, s3o) = (k.convs[&(vi, 2)] + so, k.convs[&(vi, 3)] + so);
                if self.pos0 == 0 || k.ctl_reset {
                    (zst, zst, s2o, s3o)
                } else {
                    (s2o, s3o, s2o, s3o)
                }
            }
        };
        let resid = c.z4(Reg::Visit, t * D, "sconv.out")?;
        if boundary {
            blocks.push(x);
        }
        let mut st = blocks.clone();
        st.push(resid);
        let hq = c.z4(Reg::Visit, t * D, "depth.out")?;
        let g3 = match msgs {
            Some(_) => Some(lw.gates.as_ref().context("gates")?[3]),
            None => None,
        };
        let hm = if msgs.is_some() {
            c.z4(Reg::Visit, t * D, "msg.out")?
        } else {
            0
        };
        let slabs = c.dw_slabs()?;
        for (k, &(r0, r1)) in slabs.iter().enumerate() {
            c.dw_sconv(
                k,
                own16,
                lw.attn_sconv,
                s2i,
                s2o,
                if boundary { 0 } else { x },
                resid,
            )?;
            let off = r0 * D * 4;
            let sts: Vec<u64> = st.iter().map(|&a| a + off).collect();
            c.depth_to(r1 - r0, &sts, &[lw.mlp_q.addr], None, &[hq + off])?;
            if let (Some(m), Some(g)) = (msgs, g3.as_ref()) {
                c.msg_gate_to(hq + off, r1 - r0, m[3] + off, g, hm + off)?;
            }
        }
        let h = if msgs.is_some() { hm } else { hq };
        match self.moe(c, l, h, t, false)? {
            Red::Dma(own2) => {
                if c.wv_split {
                    let s = c.dw_call()?;
                    c.wv_pend = Some(WvPend::Moe {
                        l,
                        resid,
                        own2,
                        s,
                        s3i,
                        s3o,
                    });
                    return Ok((0, None));
                }
                Ok((self.dw_mlp(c, l, own2, s3i, s3o, resid, t)?, None))
            }
            Red::Done(m) => {
                c.stash(s3i, m, D, t, D, s3o)?;
                Ok((
                    c.sconv(Reg::Pass, m, t, lw.mlp_sconv, s3i, resid, s3o)?,
                    None,
                ))
            }
            Red::Pushed(..) => bail!("a pushed MoE reduce outside the fused form"),
        }
    }

    /// DMA-WIRE: the MoE reduce's consumer (the open call's slabs through the mlp sconv) -> the visit's output.
    #[allow(clippy::too_many_arguments)]
    fn dw_mlp(
        &self,
        c: &mut Card<'_, '_>,
        l: u32,
        own2: u64,
        s3i: u64,
        s3o: u64,
        resid: u64,
        t: u64,
    ) -> anyhow::Result<u64> {
        let lw = &self.w.layers[l as usize];
        let xo = c.z4(Reg::Pass, t * D, "sconv.out")?;
        let n = c.dw_slabs()?.len();
        for k in 0..n {
            c.dw_sconv(k, own2, lw.mlp_sconv, s3i, s3o, resid, xo)?;
        }
        Ok(xo)
    }

    /// INK-WAVE: run a chunk's pending continuation (its open wire call selected), up to its next open call.
    fn wv_resume(
        &self,
        c: &mut Card<'_, '_>,
        cache: Option<&Cache>,
        rs: &mut RunSt,
        t: u64,
    ) -> anyhow::Result<()> {
        match rs.pend.take() {
            None => Ok(()),
            Some(WvPend::Attn {
                l,
                vi,
                x,
                own16,
                s,
                msgs,
            }) => {
                c.dw.as_mut().context("wv: no wire")?.select(s)?;
                c.wv_split = true;
                let r = self.layer_dw(
                    c,
                    cache,
                    l,
                    vi,
                    t,
                    x,
                    &mut rs.blocks,
                    msgs.as_deref(),
                    own16,
                );
                c.wv_split = false;
                let (xo, _) = r?;
                match c.wv_pend.take() {
                    Some(p) => rs.pend = Some(p),
                    None => rs.x = xo,
                }
                Ok(())
            }
            Some(WvPend::Moe {
                l,
                resid,
                own2,
                s,
                s3i,
                s3o,
            }) => {
                c.dw.as_mut().context("wv: no wire")?.select(s)?;
                rs.x = self.dw_mlp(c, l, own2, s3i, s3o, resid, t)?;
                Ok(())
            }
        }
    }

    /// INK-WAVE: a chunk's previous visit finished (its MoE consumer), then visit `vi` up to its first open call.
    fn wv_visit(
        &self,
        c: &mut Card<'_, '_>,
        cache: Option<&Cache>,
        rs: &mut RunSt,
        vi: usize,
        t: u64,
    ) -> anyhow::Result<()> {
        self.wv_resume(c, cache, rs, t)?;
        ensure!(
            rs.pend.is_none(),
            "wv: visit {vi} entered with a pending attention"
        );
        c.wv_split = true;
        let r = self.run_visit(c, cache, rs, vi, t);
        c.wv_split = false;
        r?;
        rs.pend = c.wv_pend.take();
        Ok(())
    }

    /// INK-WAVE: two consecutive chunks of one sequence (`self` = chunk A at `emb_a`, `fb` = chunk B) as a
    /// phase-interleaved pair on the one stream (see `FUSE_WV`); returns each chunk's head (A's, B's). The
    /// caller made the pass regions (`pass_pair`); B's regions are current between `wv_swap`s.
    #[allow(clippy::too_many_arguments)]
    fn run_pair(
        &self,
        fb: &Forward<'_>,
        c: &mut Card<'_, '_>,
        cache: Option<&Cache>,
        emb_a: u64,
        ta: u64,
        emb_b: u64,
        tb: u64,
        head: (u64, u64),
    ) -> anyhow::Result<((u64, u64), (u64, u64))> {
        let mut ra = self.run_begin(c, cache, emb_a, ta)?;
        c.wv_swap(ta)?;
        let mut rb = fb.run_begin(c, cache, emb_b, tb)?;
        c.wv_swap(ta)?;
        for vi in 0..self.sched.len() {
            self.wv_visit(c, cache, &mut ra, vi, ta)?;
            c.wv_swap(ta)?;
            fb.wv_visit(c, cache, &mut rb, vi, tb)?;
            c.wv_swap(ta)?;
            self.wv_resume(c, cache, &mut ra, ta)?;
            c.wv_swap(ta)?;
            fb.wv_resume(c, cache, &mut rb, tb)?;
            c.wv_swap(ta)?;
        }
        self.wv_resume(c, cache, &mut ra, ta)?;
        c.wv_swap(ta)?;
        fb.wv_resume(c, cache, &mut rb, tb)?;
        c.wv_swap(ta)?;
        ensure!(
            ra.pend.is_none() && rb.pend.is_none(),
            "wv: a chunk ended with a pending visit"
        );
        let ha = self.run_end(c, ra, ta, Some(head.0))?;
        c.wv_swap(ta)?;
        let hb = fb.run_end(c, rb, tb, Some(head.1));
        c.wv_swap(ta)?;
        Ok((ha, hb?))
    }

    fn fused(&self, c: &Card<'_, '_>, cache: Option<&Cache>, t: u64) -> bool {
        c.fast
            && c.fuse & FUSE_X != 0
            && c.fz != 0
            && t <= 8
            && self.mrow == 0
            // INK11: one row a sequence (a <= 8-row continuation chunk of ONE sequence chains its
            // rows' states: INK9's chain) -- INK17 (`vt`): the chained rows on `ink_xsdc`
            && (self.batch || t == 1 || c.fuse & FUSE_VT != 0)
            && cache.is_some_and(|k| self.batch || (self.pos0 > 0 && !k.ctl_reset))
    }

    /// INK17: the history entry (verify) or a scratch `[3 + t, D]` for `ink_xsdc` when the fused
    /// visit's rows chain one sequence's states, and whether the verify's commit (`ink_dr_commit`
    /// from that history) writes the state; `None` = one row a sequence (`ink_xsd`).
    fn chain(
        &self,
        c: &mut Card<'_, '_>,
        cache: &Cache,
        vi: usize,
        which: u32,
        t: u64,
    ) -> anyhow::Result<Option<(u64, bool)>> {
        if self.batch || t == 1 {
            return Ok(None);
        }
        let dst = cache.convs[&(vi, which)] + self.slot * 3 * D * 4;
        if let Some(at) = c.hist_entry(t, D, dst)? {
            return Ok(Some((at, true)));
        }
        Ok(Some((c.z4(Reg::Visit, (3 + t) * D, "xsdc.hist")?, false)))
    }

    /// INK10: the rows' state slots (`rseq`) of a fused visit.
    fn rseq(&self, c: &mut Card<'_, '_>, cache: &Cache, t: u64) -> anyhow::Result<u64> {
        if self.batch {
            return Ok(cache.rseq_b);
        }
        if self.vrow {
            return Ok(cache.rseq_v);
        }
        let r = c.z4(Reg::Visit, t, "rseq.x")?;
        if self.slot > 0 {
            ensure!(!self.graph, "a single-sequence graph runs slot 0");
            let v: Vec<u8> = (0..t)
                .flat_map(|_| i32::try_from(self.slot).unwrap_or(0).to_le_bytes())
                .collect();
            c.flush_z()?;
            c.write(r, &v)?;
        }
        Ok(r)
    }

    /// The visit's input depth attend (queries + gains) as `layer` forms it, for visit `l` with
    /// or without messages: (queries, gains, replicate one output to q / k / v).
    fn in_depth(&self, l: u32, msgs: bool) -> anyhow::Result<(Vec<u64>, Option<Vec<u64>>, bool)> {
        let lw = &self.w.layers[l as usize];
        let qn = if GLOBAL.contains(&l) { 3 } else { 1 };
        let aq = lw.attn_q.as_ref().context("attn_q")?;
        let qs: Vec<u64> = (0..qn).map(|i| aq.row(i, D)).collect();
        if msgs {
            Ok((qs, None, false))
        } else {
            Ok((qs, Some(lw.ln[..qn as usize].to_vec()), qn == 1))
        }
    }

    /// One visit. `pre` = this visit's input depth outputs, computed by the previous visit's fused
    /// tail (INK10); `ahead` = the next visit's input depth (queries, gains) to fuse into this
    /// visit's mlp sconv, its outputs returned with the visit's output.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn layer(
        &self,
        c: &mut Card<'_, '_>,
        cache: Option<&Cache>,
        l: u32,
        vi: usize,
        t: u64,
        x: u64,
        blocks: &mut Vec<u64>,
        msgs: Option<&[u64]>,
        pre: Option<Vec<u64>>,
        ahead: Option<(Vec<u64>, Option<Vec<u64>>, bool)>,
    ) -> anyhow::Result<(u64, Option<Vec<u64>>)> {
        let lw = &self.w.layers[l as usize];
        let glob = GLOBAL.contains(&l);
        let fused = self.fused(c, cache, t);
        let mut mixed_raw: Vec<u64> = Vec::new();
        let mut qkv: Vec<u64> = Vec::new();
        if let Some(p) = pre {
            if msgs.is_none() {
                qkv = if p.len() == 1 { vec![p[0]; 3] } else { p };
            } else {
                mixed_raw = p;
            }
        } else if l == 0 {
            mixed_raw = vec![x];
            if msgs.is_none() {
                let n = c.rmsnorm(Reg::Visit, x, t, D, lw.ln[0])?;
                qkv = vec![n, n, n];
            }
        } else {
            let qn = if glob { 3 } else { 1 };
            let aq = lw.attn_q.as_ref().context("attn_q")?;
            let qs: Vec<u64> = (0..qn).map(|i| aq.row(i, D)).collect();
            let mut st = blocks.clone();
            st.push(x);
            if msgs.is_none() {
                let outs = c.depth(t, &st, &qs, Some(&lw.ln[..qn as usize]))?;
                qkv = if qn == 1 { vec![outs[0]; 3] } else { outs };
            } else {
                mixed_raw = c.depth(t, &st, &qs, None)?;
            }
        }
        c.p35_live = t > 8 && !self.graph && !self.vrow && self.mrow == 0 && !self.batch;
        let msg_fused = c.fast && c.fuse & FUSE_MSG != 0 && t <= 8 && c.fz != 0;
        if let (Some(m), true) = (msgs, msg_fused) {
            let g = lw.gates.as_ref().context("gates")?;
            let items: Vec<(u64, u64, Gate, Option<u64>)> = (0..3)
                .map(|i| {
                    (
                        mixed_raw[i.min(mixed_raw.len() - 1)],
                        m[i],
                        g[i],
                        Some(lw.ln[i]),
                    )
                })
                .collect();
            qkv = c.msg_gates(t, &items)?;
        } else if let Some(m) = msgs {
            let g = lw.gates.as_ref().context("gates")?;
            qkv.clear();
            for i in 0..3 {
                let p = mixed_raw[i.min(mixed_raw.len() - 1)];
                let p = c.msg_gate(p, t, m[i], &g[i])?;
                qkv.push(c.rmsnorm(Reg::Visit, p, t, D, lw.ln[i])?);
            }
        }
        let (qi, ki, vin) = (qkv[0], qkv[1], qkv[2]);
        // INK25: the attention projections + o of a PREFILL chunk (> 8 rows, eager, one sequence)
        // may take the matrix-core trunk; verify / batch / multi-row / captured forms never do
        c.p29_live = t > 8 && !self.graph && !self.vrow && self.mrow == 0 && !self.batch;
        c.i8_live = c.i8 && c.p29_live;
        let attn = self.attention(c, cache, l, vi, t, qi, ki, vin, fused);
        c.i8_live = false;
        c.p29_live = false;
        let attn = attn?;
        let boundary = l % BLOCK == 0;
        if fused {
            // INK10: (push reduce) + attn sconv + mlp depth in one launch; (push reduce) + mlp
            // sconv + the next visit's input depth in one launch
            let k = cache.context("fused without a cache")?;
            let rseq = self.rseq(c, k, t)?;
            let (own, xs) = match attn {
                Red::Done(a) => (a, None),
                Red::Pushed(a, n) => (a, Some((0, n, false))),
                Red::Dma(_) => bail!("a DMA-wire reduce in the fused form"),
            };
            let resid = c.z4(Reg::Visit, t * D, "sconv.out")?;
            if boundary {
                blocks.push(x);
            }
            let mut st = blocks.clone();
            st.push(resid);
            let h = c.z4(Reg::Visit, t * D, "depth.out")?;
            let ch = self.chain(c, k, vi, 2, t)?;
            c.xsd(
                own,
                xs,
                t,
                lw.attn_sconv,
                k.convs[&(vi, 2)],
                rseq,
                if boundary { 0 } else { x },
                resid,
                &st,
                &[lw.mlp_q.addr],
                None,
                &[h],
                ch,
            )?;
            let mut h = h;
            if let Some(m) = msgs {
                let g3 = lw.gates.as_ref().context("gates")?[3];
                h = if msg_fused {
                    c.msg_gates(t, &[(h, m[3], g3, None)])?[0]
                } else {
                    c.msg_gate(h, t, m[3], &g3)?
                };
            }
            let (own, xs) = match self.moe(c, l, h, t, true)? {
                Red::Done(a) => (a, None),
                Red::Pushed(a, _) => (a, Some((1, 0, true))),
                Red::Dma(_) => bail!("a DMA-wire reduce in the fused form"),
            };
            let xo = c.z4(Reg::Pass, t * D, "sconv.out")?;
            let (qs, gs, rep, outs) = match &ahead {
                Some((qs, gs, rep)) => {
                    let mut outs = Vec::with_capacity(qs.len());
                    for _ in 0..qs.len() {
                        outs.push(c.z4(Reg::Pass, t * D, "depth.next")?);
                    }
                    (qs.clone(), gs.clone(), *rep, outs)
                }
                None => (Vec::new(), None, false, Vec::new()),
            };
            let mut st = blocks.clone();
            st.push(xo);
            let ch = self.chain(c, k, vi, 3, t)?;
            c.xsd(
                own,
                xs,
                t,
                lw.mlp_sconv,
                k.convs[&(vi, 3)],
                rseq,
                resid,
                xo,
                if qs.is_empty() { &[] } else { &st },
                &qs,
                gs.as_deref(),
                &outs,
                ch,
            )?;
            let _ = rep;
            return Ok((xo, ahead.map(|_| outs)));
        }
        let attn = match attn {
            Red::Done(a) => a,
            Red::Dma(own16) => {
                if c.wv_split {
                    // INK-WAVE: the visit stops here; the pair runs the other chunk's phase first
                    let s = c.dw_call()?;
                    c.wv_pend = Some(WvPend::Attn {
                        l,
                        vi,
                        x,
                        own16,
                        s,
                        msgs: msgs.map(<[u64]>::to_vec),
                    });
                    c.wv_n[2] += 1;
                    return Ok((0, None));
                }
                return self.layer_dw(c, cache, l, vi, t, x, blocks, msgs, own16);
            }
            Red::Pushed(..) => bail!("a pushed reduce outside the fused form"),
        };
        let zst = c.z4(Reg::Visit, 3 * D, "zst")?;
        if let (Some(k), true) = (cache, self.mrow > 0) {
            // INK20: B sequences x mrow chained rows: each row's sconv over its own sequence's
            // rows + its slot's state; the history entry per sequence (the commit writes states)
            let (s2, s3) = (k.convs[&(vi, 2)], k.convs[&(vi, 3)]);
            c.stash_m(s2, k.rseq_m, attn, D, t, self.mrow, D, s2)?;
            let resid = c.sconv_m(
                attn,
                t,
                self.mrow,
                lw.attn_sconv,
                s2,
                k.rseq_m,
                if boundary { 0 } else { x },
                Reg::Visit,
            )?;
            if boundary {
                blocks.push(x);
            }
            let mut st = blocks.clone();
            st.push(resid);
            let mut h = c.depth(t, &st, &[lw.mlp_q.addr], None)?[0];
            if let Some(m) = msgs {
                h = c.msg_gate(h, t, m[3], &lw.gates.as_ref().context("gates")?[3])?;
            }
            let Red::Done(m) = self.moe(c, l, h, t, false)? else {
                bail!("a pushed MoE reduce outside the fused form")
            };
            c.stash_m(s3, k.rseq_m, m, D, t, self.mrow, D, s3)?;
            let xo = c.sconv_m(
                m,
                t,
                self.mrow,
                lw.mlp_sconv,
                s3,
                k.rseq_m,
                resid,
                Reg::Pass,
            )?;
            return Ok((xo, None));
        }
        if let (Some(k), true) = (cache, self.batch) {
            // INK9 task 4: every row its own sequence's sconv state (by slot)
            let resid = c.sconv_rows(
                attn,
                t,
                lw.attn_sconv,
                k.convs[&(vi, 2)],
                k.rseq_b,
                if boundary { 0 } else { x },
                Reg::Visit,
            )?;
            if boundary {
                blocks.push(x);
            }
            let mut st = blocks.clone();
            st.push(resid);
            let mut h = c.depth(t, &st, &[lw.mlp_q.addr], None)?[0];
            if let Some(m) = msgs {
                h = c.msg_gate(h, t, m[3], &lw.gates.as_ref().context("gates")?[3])?;
            }
            let Red::Done(m) = self.moe(c, l, h, t, false)? else {
                bail!("a pushed MoE reduce outside the fused form")
            };
            let xo = c.sconv_rows(
                m,
                t,
                lw.mlp_sconv,
                k.convs[&(vi, 3)],
                k.rseq_b,
                resid,
                Reg::Pass,
            )?;
            return Ok((xo, None));
        }
        let (s2i, s3i, s2o, s3o) = match cache {
            None => (zst, zst, 0, 0),
            Some(k) => {
                let so = self.slot * 3 * D * 4;
                let (s2o, s3o) = (k.convs[&(vi, 2)] + so, k.convs[&(vi, 3)] + so);
                if self.pos0 == 0 || k.ctl_reset {
                    (zst, zst, s2o, s3o)
                } else {
                    (s2o, s3o, s2o, s3o)
                }
            }
        };
        c.stash(s2i, attn, D, t, D, s2o)?;
        let resid = c.sconv(
            Reg::Visit,
            attn,
            t,
            lw.attn_sconv,
            s2i,
            if boundary { 0 } else { x },
            s2o,
        )?;
        if boundary {
            blocks.push(x);
        }
        let mut st = blocks.clone();
        st.push(resid);
        let mut h = c.depth(t, &st, &[lw.mlp_q.addr], None)?[0];
        if let Some(m) = msgs {
            h = c.msg_gate(h, t, m[3], &lw.gates.as_ref().context("gates")?[3])?;
        }
        let Red::Done(m) = self.moe(c, l, h, t, false)? else {
            bail!("a pushed MoE reduce outside the fused form")
        };
        c.stash(s3i, m, D, t, D, s3o)?;
        Ok((
            c.sconv(Reg::Pass, m, t, lw.mlp_sconv, s3i, resid, s3o)?,
            None,
        ))
    }

    /// The forward over `t` rows of the embedding at `emb` (`[t, D]` f32 on the card): returns the
    /// softcapped logits' address (rows `head_from..t`, row stride `vpad`) and that stride.
    fn run(
        &self,
        c: &mut Card<'_, '_>,
        cache: Option<&Cache>,
        emb: u64,
        t: u64,
        head_from: u64,
    ) -> anyhow::Result<(u64, u64)> {
        // INK39: the multi verify's levers read `mv_live` (cleared on every exit of the pass)
        c.mv_live = self.mrow > 0;
        let r = self.run_plain(c, cache, emb, t, head_from);
        c.mv_live = false;
        c.l2_end();
        r
    }

    fn run_plain(
        &self,
        c: &mut Card<'_, '_>,
        cache: Option<&Cache>,
        emb: u64,
        t: u64,
        head_from: u64,
    ) -> anyhow::Result<(u64, u64)> {
        let mut rs = self.run_begin(c, cache, emb, t)?;
        for vi in 0..self.sched.len() {
            self.run_visit(c, cache, &mut rs, vi, t)?;
        }
        self.run_end(c, rs, t, Some(head_from))
    }

    /// INK36: the prefill chunk's entry -- the two-half pipeline when `ov` is on and the chunk
    /// qualifies, else [`Forward::run`] (a stand-down by rule is counted `p36_n[3]`).
    fn run_chunk(
        &self,
        c: &mut Card<'_, '_>,
        cache: Option<&Cache>,
        emb: u64,
        t: u64,
        head_from: u64,
    ) -> anyhow::Result<(u64, u64)> {
        if c.p36 & P36_OV == 0 {
            return self.run(c, cache, emb, t, head_from);
        }
        let h = (t / 2) / 64 * 64;
        let form = t >= OV_MIN_ROWS
            && !self.graph
            && !self.batch
            && !self.vrow
            && self.mrow == 0
            && c.taps.is_none()
            && c.hist.is_none()
            && !c.push
            && head_from >= h
            && self.peer.is_some_and(|p| p.dev);
        let k = match cache {
            Some(k) if form && !k.ctl_reset => k,
            _ => {
                if t >= OV_MIN_ROWS {
                    c.p36_n[3] += 1;
                }
                return self.run(c, cache, emb, t, head_from);
            }
        };
        // the attention's routing floor must route both halves as the whole chunk
        if (self.pos0 + h > c.fa_floor) != (self.pos0 + t > c.fa_floor) {
            c.p36_n[3] += 1;
            return self.run(c, cache, emb, t, head_from);
        }
        let fb = Forward {
            pos0: self.pos0 + h,
            sched: self.sched.clone(),
            ..*self
        };
        c.ov_begin()?;
        let mut ra = self.run_begin(c, Some(k), emb, h)?;
        c.ov_swap(h)?;
        let mut rb = fb.run_begin(c, Some(k), emb + h * D * 4, t - h)?;
        c.ov_swap(h)?;
        for vi in 0..self.sched.len() {
            self.run_visit(c, Some(k), &mut ra, vi, h)?;
            c.ov_mark(vi)?;
            c.ov_swap(h)?;
            c.ov_wait(vi)?;
            fb.run_visit(c, Some(k), &mut rb, vi, t - h)?;
            c.ov_swap(h)?;
        }
        if c.tapdev.is_some() {
            self.run_end(c, ra, h, None)?;
        }
        c.ov_swap(h)?;
        let r = fb.run_end(c, rb, t - h, Some(head_from - h))?;
        c.ov_end(h)?;
        Ok(r)
    }

    /// INK36: [`Forward::run`]'s state between visits (so two row halves can interleave).
    fn run_begin(
        &self,
        c: &mut Card<'_, '_>,
        cache: Option<&Cache>,
        emb: u64,
        t: u64,
    ) -> anyhow::Result<RunSt> {
        c.l2_begin(t);
        Ok(RunSt {
            pend: None,
            x: c.rmsnorm(Reg::Pass, emb, t, D, self.w.embed_norm)?,
            blocks: Vec::new(),
            pre: None,
            prev: None,
            fused: self.fused(c, cache, t),
            pre_next: None,
            // INK11 (`mdep`): the pass's 48 messages, computed at the pass's first visit
            mdep: c.fast && c.fuse & FUSE_MDEP != 0 && t <= 8,
            pass_msgs: None,
        })
    }

    /// INK36: one visit of [`Forward::run`] (visit index `vi`).
    fn run_visit(
        &self,
        c: &mut Card<'_, '_>,
        cache: Option<&Cache>,
        rs: &mut RunSt,
        vi: usize,
        t: u64,
    ) -> anyhow::Result<()> {
        let l = self.sched[vi];
        let RunSt {
            pend: _,
            x,
            blocks,
            pre,
            prev,
            fused,
            pre_next,
            mdep,
            pass_msgs,
        } = rs;
        let (fused, mdep) = (*fused, *mdep);
        {
            c.reset(Reg::Visit)?;
            let mut msgs = None;
            if l == CS && !self.noloop {
                match &*pre {
                    None => *pre = Some((*x, blocks.clone())),
                    Some((px, pb)) => {
                        *prev = Some((blocks[pb.len() + 1..].to_vec(), *x));
                        *x = *px;
                        *blocks = pb.clone();
                    }
                }
            }
            if let Some((pb, px)) = &*prev {
                if l < CE && !self.nomsg {
                    let mut st = pb.clone();
                    st.push(*px);
                    if mdep {
                        if l == CS {
                            *pass_msgs = Some(c.depth_mq(
                                t,
                                &st,
                                self.w.msg_q.row(0, D),
                                u64::from(CE - CS),
                            )?);
                        }
                        let o0 = pass_msgs.context("mdep: no pass messages")?;
                        msgs = Some(
                            (0..4)
                                .map(|i| o0 + ((u64::from(l - CS) * 4 + i) * t * D) * 4)
                                .collect(),
                        );
                    } else {
                        let q: Vec<u64> = (0..4)
                            .map(|i| self.w.msg_q.row(u64::from(l - CS) * 4 + i, D))
                            .collect();
                        msgs = Some(c.depth(t, &st, &q, None)?);
                    }
                }
            }
            // INK10: the next visit's input depth rides this visit's fused mlp sconv unless the
            // next visit restarts the loop (x replaced by the saved pass input) or has no depth
            let ahead = if fused {
                match self.sched.get(vi + 1) {
                    None => Some((vec![self.w.final_q.addr], None, false)),
                    Some(&ln) => {
                        let restart = ln == CS && !self.noloop && pre.is_some();
                        if restart || ln == 0 {
                            None
                        } else {
                            let next_msgs = prev.is_some() && ln < CE && !self.nomsg;
                            Some(self.in_depth(ln, next_msgs)?)
                        }
                    }
                }
            } else {
                None
            };
            if let (Some((tb, tp)), Some(ti)) = (c.tapdev, TAP_VISITS.iter().position(|&v| v == vi))
            {
                c.launch(
                    "ink_dr_copy",
                    [(t * D).div_ceil(256).min(1024), 1, 1],
                    256,
                    &[A::P(*x), A::P(tb + ti as u64 * tp), A::L((t * D) as i64)],
                )?;
            }
            if c.taps.is_some() && TAP_VISITS.contains(&vi) {
                c.hip.sync_stream(&c.stream)?;
                let row = c.read(*x, (t * D * 4) as usize)?;
                c.taps.as_mut().context("taps")?.push(row);
            }
            let (xo, nxt) = self.layer(
                c,
                cache,
                l,
                vi,
                t,
                *x,
                blocks,
                msgs.as_deref(),
                pre_next.take(),
                ahead,
            )?;
            *x = xo;
            *pre_next = nxt;
        }
        Ok(())
    }

    /// INK36: [`Forward::run`]'s tail after the last visit (the final depth, norm, head).
    fn run_end(
        &self,
        c: &mut Card<'_, '_>,
        rs: RunSt,
        t: u64,
        head_from: Option<u64>,
    ) -> anyhow::Result<(u64, u64)> {
        let RunSt {
            x,
            blocks,
            mut pre_next,
            ..
        } = rs;
        c.reset(Reg::Visit)?;
        let mut st = blocks.clone();
        st.push(x);
        let h = match pre_next.take() {
            Some(p) => p[0],
            None => c.depth(t, &st, &[self.w.final_q.addr], None)?[0],
        };
        let hn = c.rmsnorm(Reg::Visit, h, t, D, self.w.norm)?;
        if let Some((tb, tp)) = c.tapdev {
            c.launch(
                "ink_dr_copy",
                [(t * D).div_ceil(256).min(1024), 1, 1],
                256,
                &[A::P(hn), A::P(tb + 3 * tp), A::L((t * D) as i64)],
            )?;
        }
        if c.taps.is_some() {
            c.hip.sync_stream(&c.stream)?;
            let row = c.read(hn, (t * D * 4) as usize)?;
            c.taps.as_mut().context("taps")?.push(row);
        }
        // INK36 `ov`: half A runs no head (its tail only for the drafter's tap)
        let Some(head_from) = head_from else {
            return Ok((0, 0));
        };
        let rows = t - head_from;
        let hs = hn + head_from * D * 4;
        let vpad: u64 = self.w.head.iter().map(Tw::rows).sum();
        let lg = c.z4(Reg::Pass, rows * vpad, "logits")?;
        let pr_rank = self.peer.map_or(0, |p| p.rank);
        let tstamp = |c: &Card<'_, '_>, what: &str| -> anyhow::Result<()> {
            if c.pfk_head {
                c.hip.sync_stream(&c.stream)?;
                let t = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0.0, |d| d.as_secs_f64());
                println!("PFKT rank{pr_rank} {what} {t:.3}");
            }
            Ok(())
        };
        tstamp(c, "trunk-done")?;
        let mut col = 0;
        for hw in &self.w.head {
            if c.pfk_head && rows > PFK_HEAD_ROWS {
                // INK60 `--ink-pfk`: every row through the served head's own GEMV class, 8 rows a
                // launch (the column-lane f32 GEMM over 2,048 rows x the 100k-column half is ~100x slower)
                for r0 in (0..rows).step_by(PFK_HEAD_ROWS as usize) {
                    let mr = (rows - r0).min(PFK_HEAD_ROWS);
                    c.gemm(
                        hs + r0 * D * 4,
                        mr,
                        D,
                        hw,
                        lg + (r0 * vpad + col) * 4,
                        vpad,
                        false,
                    )?;
                }
            } else {
                c.gemm(hs, rows, D, hw, lg + col * 4, vpad, false)?;
            }
            col += hw.rows();
        }
        c.launch(
            "ink_softcap",
            [1024, 1, 1],
            256,
            &[A::P(lg), A::L((rows * vpad) as i64), A::F(30.0)],
        )?;
        tstamp(c, "head-done")?;
        if let Some(pr) = self.peer.filter(|p| p.dev) {
            // INK8: the head's vocab halves gathered on the card: rank 0 = [its half | the
            // peer's], read over P2P; rank 1 only answers the handshake (rows 0)
            let theirs = pr.peer_addr(c, lg)?;
            let full = 2 * vpad;
            if pr.rank == 0 {
                let out = c.z4(Reg::Pass, rows * full, "logits.full")?;
                c.xchg(
                    (lg, vpad),
                    (theirs, vpad),
                    (out, full),
                    rows,
                    vpad,
                    vpad,
                    false,
                    pr.link,
                )?;
                return Ok((out, full));
            }
            c.xchg(
                (lg, vpad),
                (theirs, vpad),
                (0, full),
                0,
                vpad,
                vpad,
                false,
                pr.link,
            )?;
            return Ok((lg, full));
        }
        Ok((lg, vpad))
    }
}

// ============================================================================================ runs

fn npy_rows(p: &Path) -> anyhow::Result<usize> {
    if !p.is_file() {
        return Ok(0);
    }
    let b = std::fs::read(p)?;
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    let h = String::from_utf8_lossy(&b[10..10 + hl]);
    let s = h.split("'shape': (").nth(1).context("npy shape")?;
    Ok(s.split(',')
        .next()
        .unwrap_or("0")
        .trim()
        .parse()
        .unwrap_or(0))
}

fn ids_of(v: &Value) -> Vec<u32> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(Value::as_u64)
                .map(|x| x as u32)
                .collect()
        })
        .unwrap_or_default()
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// A pass: reset the pass region, upload the embedding, run, read back the rows (each `VOCAB`
/// f32, unpadded).
/// INK16: [`pass`]'s forward without the read-back: the logits rows' (address, row stride f32),
/// queued (not synchronised).
fn pass_lg(
    c: &mut Card<'_, '_>,
    fw: &Forward<'_>,
    pk: &PackReader,
    cache: Option<&Cache>,
    ids: &[u32],
    head_from: u64,
) -> anyhow::Result<(u64, u64)> {
    c.reset(Reg::Pass)?;
    let t = ids.len() as u64;
    let emb = c.z4(Reg::Pass, t * D, "emb")?;
    c.write(emb, &pk.embed_rows(ids)?)?;
    let hg = hg_form(c, fw, t);
    if hg {
        c.hg_begin()?;
    }
    let r = fw.run_chunk(c, cache, emb, t, head_from);
    if hg {
        c.hg_end()?;
    }
    r
}

/// INK-WAVE: two consecutive chunks of `ta` / `tb` rows run as a wavefront pair (`FUSE_WV`): the wire and the
/// second arena are up, both chunks are wire-sized `hg` chunks, eager one-sequence TP2 p2p forms, nothing timed.
fn wv_pair_ok(c: &Card<'_, '_>, fw: &Forward<'_>, ta: u64, tb: u64) -> bool {
    c.fuse & FUSE_WV != 0
        && c.fuse & FUSE_DW != 0
        && c.pass2.cap != 0
        && c.dw.is_some()
        && c.p36 & P36_OV == 0
        && c.p55.mode == Some(3)
        && [ta, tb]
            .iter()
            .all(|&t| t >= DW_MIN_ROWS.max(HG_MIN_ROWS) && t <= P55_ROWS && hg_form(c, fw, t))
        && c.taps.is_none()
        && c.hist.is_none()
        && c.timing.is_none()
        && !c.push
        && !c.pfk_head
        && fw.peer.is_some_and(|p| p.dev)
}

/// INK-WAVE: chunks A (`ids_a` at `fa.pos0`) and B (`ids_b`, right after) as one wavefront pair -> each
/// chunk's logits rows from its `head` row on (rank 0; rank 1 empty), as two [`pass`] calls would return them.
#[allow(clippy::too_many_arguments)]
fn pass_pair(
    c: &mut Card<'_, '_>,
    fa: &Forward<'_>,
    fb: &Forward<'_>,
    pk: &PackReader,
    cache: &Cache,
    ids_a: &[u32],
    ids_b: &[u32],
    head: (u64, u64),
) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
    let (ta, tb) = (ids_a.len() as u64, ids_b.len() as u64);
    let ((lga, lda), (lgb, ldb)) = pass_pair_lg(c, fa, fb, pk, cache, ids_a, ids_b, head)?;
    c.hip.sync_stream(&c.stream)?;
    if fa.peer.is_some_and(|p| p.rank == 1) {
        return Ok((Vec::new(), Vec::new()));
    }
    let rows = |c: &Card<'_, '_>, lg: u64, ld: u64, n: u64| -> anyhow::Result<Vec<u8>> {
        let mut out = Vec::with_capacity(n as usize * VOCAB * 4);
        for r in 0..n {
            out.extend(c.read(lg + r * ld * 4, VOCAB * 4)?);
        }
        Ok(out)
    };
    Ok((
        rows(c, lga, lda, ta - head.0)?,
        rows(c, lgb, ldb, tb - head.1)?,
    ))
}

/// INK-WAVE2: [`pass_pair`]'s forward without the read-back: each chunk's logits rows (address, row stride
/// f32), queued (not synchronised) -- the served pair's seam reads B's (the pair's last row).
#[allow(clippy::too_many_arguments)]
fn pass_pair_lg(
    c: &mut Card<'_, '_>,
    fa: &Forward<'_>,
    fb: &Forward<'_>,
    pk: &PackReader,
    cache: &Cache,
    ids_a: &[u32],
    ids_b: &[u32],
    head: (u64, u64),
) -> anyhow::Result<((u64, u64), (u64, u64))> {
    let (ta, tb) = (ids_a.len() as u64, ids_b.len() as u64);
    ensure!(
        wv_pair_ok(c, fa, ta, tb) && fb.pos0 == fa.pos0 + ta,
        "wv: pair of {ta} + {tb} rows off its law"
    );
    c.reset(Reg::Pass)?;
    let ea = c.z4(Reg::Pass, ta * D, "emb")?;
    c.write(ea, &pk.embed_rows(ids_a)?)?;
    c.wv_live = true;
    c.wv_b = false;
    c.dw.as_mut().context("wv: no wire")?.set_max_open(2)?;
    c.hg_high2 = 0;
    c.wv_swap(ta)?;
    c.reset(Reg::Pass)?;
    let eb = c.z4(Reg::Pass, tb * D, "emb")?;
    c.write(eb, &pk.embed_rows(ids_b)?)?;
    c.wv_swap(ta)?;
    c.hg_begin()?;
    let r = fa.run_pair(fb, c, Some(cache), ea, ta, eb, tb, head);
    // chunk B's visit region zeroed over everything it dirtied (the region law), then A's by hg_end
    c.wv_swap(ta)?;
    c.flush_z()?;
    let ext = c.hg_high.max(c.visit.top);
    c.visit_high = c.visit_high.max(ext);
    c.hip.memset_at(&c.work, c.visit.off, ext, 0, &c.stream)?;
    c.visit.top = 0;
    c.hg_high = 0;
    c.wv_swap(ta)?;
    c.wv_live = false;
    c.dw.as_mut().context("wv: no wire")?.set_max_open(1)?;
    c.hg_end()?;
    c.l2_end();
    c.wv_n[0] += 1;
    r
}

/// INK36 `hg`: the lazy visit zeroing runs on an eager prefill chunk (one sequence) of at least
/// `HG_MIN_ROWS` rows: below it the per-take memsets (~24 a visit) cost more than the small
/// region's one reset (served single TTFT p50 +2 ms at the 8-row floor, s2 / s2b).
fn hg_form(c: &Card<'_, '_>, fw: &Forward<'_>, t: u64) -> bool {
    c.p36 & P36_HG != 0 && t >= HG_MIN_ROWS && !fw.graph && !fw.batch && !fw.vrow && fw.mrow == 0
}

/// INK60: the reference's ids a position in `--ink-pfk-ref` (ref_gpu.py's top-20).
pub const PFK_REF: usize = 20;
/// INK60: `--ink-pfk`'s head rows a launch (the served GEMV's widest form, `m <= 8`).
pub const PFK_HEAD_ROWS: u64 = 8;

/// INK60 `--ink-pfk K`: each logits row (`VOCAB` f32, the softcapped head) -> one record of
/// little-endian 4-byte words: argmax (i32), log-sum-exp (f32, summed in f64), the row's own top-K
/// ids (i32, descending) then their logprobs (f32), then the logprobs at the reference's ids `rf`
/// (`PFK_REF` a row, f32; absent when `rf` is empty). Rows split over the host's threads.
pub fn pfk_rows(rows: &[u8], k: usize, rf: &[i32]) -> Vec<u8> {
    let n = rows.len() / (VOCAB * 4);
    let rec = 2 + 2 * k + if rf.is_empty() { 0 } else { PFK_REF };
    let mut out = vec![0u8; n * rec * 4];
    let nt = std::thread::available_parallelism()
        .map_or(8, |x| x.get())
        .min(16);
    let per = n.div_ceil(nt.max(1)).max(1);
    std::thread::scope(|sc| {
        for (ti, dst) in out.chunks_mut(per * rec * 4).enumerate() {
            sc.spawn(move || {
                for (j, d) in dst.chunks_exact_mut(rec * 4).enumerate() {
                    let r = ti * per + j;
                    let row: Vec<f32> = rows[r * VOCAB * 4..(r + 1) * VOCAB * 4]
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    let (mut am, mut mx) = (0usize, f32::NEG_INFINITY);
                    // the top-K, kept descending (ties: the lower id first, as a stable sort)
                    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
                    for (i, &v) in row.iter().enumerate() {
                        if v > mx {
                            mx = v;
                            am = i;
                        }
                        if top.len() < k || v > top[top.len() - 1].0 {
                            let at = top.partition_point(|&(x, _)| x >= v);
                            top.insert(at, (v, i as u32));
                            top.truncate(k);
                        }
                    }
                    let m = f64::from(mx);
                    let lse = m + row
                        .iter()
                        .map(|&v| (f64::from(v) - m).exp())
                        .sum::<f64>()
                        .ln();
                    let mut w = |i: usize, b: [u8; 4]| d[i * 4..i * 4 + 4].copy_from_slice(&b);
                    w(0, (am as i32).to_le_bytes());
                    w(1, (lse as f32).to_le_bytes());
                    for (q, &(v, id)) in top.iter().enumerate() {
                        w(2 + q, (id as i32).to_le_bytes());
                        w(2 + k + q, ((f64::from(v) - lse) as f32).to_le_bytes());
                    }
                    if !rf.is_empty() {
                        for q in 0..PFK_REF {
                            let id = rf[r * PFK_REF + q] as usize;
                            w(
                                2 + 2 * k + q,
                                ((f64::from(row[id]) - lse) as f32).to_le_bytes(),
                            );
                        }
                    }
                }
            });
        }
    });
    out
}

fn pass(
    c: &mut Card<'_, '_>,
    fw: &Forward<'_>,
    pk: &PackReader,
    cache: Option<&Cache>,
    ids: &[u32],
    head_from: u64,
) -> anyhow::Result<Vec<u8>> {
    let t = ids.len() as u64;
    let (lg, vpad) = pass_lg(c, fw, pk, cache, ids, head_from)?;
    c.hip.sync_stream(&c.stream)?;
    if let Some(pr) = fw.peer.filter(|p| p.dev) {
        if pr.rank == 1 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity((t - head_from) as usize * VOCAB * 4);
        for r in 0..t - head_from {
            out.extend(c.read(lg + r * vpad * 4, VOCAB * 4)?);
        }
        return Ok(out);
    }
    if let Some(pr) = fw.peer {
        // the head's vocab halves gathered on the host: rank 1 sends its rows, rank 0 concatenates
        let rows = (t - head_from) as usize;
        let mine = c.read(lg, rows * vpad as usize * 4)?;
        if pr.rank == 1 {
            pr.rows_tx.send(mine).context("peer gone")?;
            return Ok(Vec::new());
        }
        let theirs = pr.rows_rx.recv().context("peer gone")?;
        let tv = theirs.len() / rows / 4;
        let mut out = Vec::with_capacity(rows * VOCAB * 4);
        for r in 0..rows {
            let mut row = mine[r * vpad as usize * 4..(r + 1) * vpad as usize * 4].to_vec();
            row.extend_from_slice(&theirs[r * tv * 4..(r + 1) * tv * 4]);
            row.truncate(VOCAB * 4);
            out.extend_from_slice(&row);
        }
        return Ok(out);
    }
    let mut out = Vec::with_capacity((t - head_from) as usize * VOCAB * 4);
    for r in 0..t - head_from {
        out.extend(c.read(lg + r * vpad * 4, VOCAB * 4)?);
    }
    Ok(out)
}

/// The executor's entry (`--ink-run tf|decode`).
#[allow(clippy::too_many_lines, clippy::needless_range_loop)]
pub fn run(
    p: &Pack,
    tp: u32,
    prebuilt: &Path,
    hip_lib: &str,
    device: i32,
    f: &InkFlags,
) -> anyhow::Result<()> {
    if f.ink_serve.is_some() {
        ensure!(
            f.ink_run.is_none() && !f.ink_split,
            "--ink-serve: no --ink-run / --ink-split"
        );
        // INK41: one card = the one-rank plane on the pack's TP=1 view (open_pack refused the
        // TP=2 pack at --tp 1 by name); two cards = the two-card process
        if tp == 1 {
            ensure!(p.view, "--tp 1 --ink-serve reads the one-card (TP=1) view");
            return run_one_card(p, prebuilt, hip_lib, device, f);
        }
        ensure!(tp == 2, "--ink-serve: --tp 1 (the one-card view) or --tp 2");
        return run_two_card(p, prebuilt, hip_lib, f);
    }
    let mode = f.ink_run.clone().unwrap_or_default();
    ensure!(
        mode == "tf"
            || mode == "decode"
            || mode == "taps"
            || (tp == 1 && mode == "df2gate")
            || (tp == 2
                && (mode == "long"
                    || mode == "pfc"
                    || mode == "batch"
                    || mode == "vprice"
                    || mode == "mtp"
                    || mode == "mverify"
                    || mode == "mtpm")),
        "--ink-run {mode:?}: tf | decode (two cards: also long | batch)"
    );
    if tp == 2 {
        ensure!(
            !f.ink_split,
            "--tp 2 --ink-run: the two-card process (--ink-split is the one-card form)"
        );
        return run_two_card(p, prebuilt, hip_lib, f);
    }
    ensure!(
        tp == 1,
        "--ink-run is the one-card executor: --tp 1 (--ink-split = the TP=2 split on that card)"
    );
    let rf = f
        .ink_ref
        .as_ref()
        .context("--ink-run needs --ink-ref <oracle run dir>")?;
    let out = f
        .ink_out
        .as_ref()
        .context("--ink-run needs --ink-out DIR")?;
    std::fs::create_dir_all(out)?;
    let only: Vec<String> = f
        .ink_only
        .split(',')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    ensure!(!only.is_empty(), "--ink-only p00,...");
    ensure!(
        !(f.ink_split && p.view),
        "--ink-split runs the TP=2 halves on one card: it reads the TP=2 pack, not its one-card view"
    );
    let wtp = if f.ink_split { 2 } else { 1 };
    let t0 = Instant::now();
    let hip = HipThread::spawn(hip_lib)?;
    hip.set_device(device)?;
    let lc = LoadCounters::new();
    let ps = PluginSet::load_named(&hip, prebuilt, &PLUGINS, &lc)?;
    let k = Kernels::new(&ps, &hip)?;
    let mut c = Card::new(&hip, k, f.ink_pass_mib << 20, f.ink_visit_mib << 20)?;
    c.fast = match f.ink_bodies.as_str() {
        "fast" => true,
        "v0" => false,
        o => bail!("--ink-bodies {o:?}: fast (the default) | v0 (the INK3b bodies, the control)"),
    };
    c.fuse = fuse_bits(&f.ink_fuse)?;
    c.l2_init()?;
    (c.pf, c.cl, c.push) = prefill_gemm(&f.ink_prefill_gemm)?;
    c.i8 = prefill_trunk(&f.ink_prefill_trunk)?;
    (c.fa, c.fa_sym) = prefill_attn_sym(&f.ink_prefill_attn)?;
    c.fa_floor = f.ink_prefill_attn_floor;
    c.p29 = ink29_bits(&f.ink29)?;
    c.p35 = ink35_bits(&f.ink35)?;
    (c.p36, c.p36_xw) = ink36_bits(&f.ink36)?;
    // INK36: the two-half pipeline exchanges over the pair's link words (TP=2 only)
    c.p36 &= !P36_OV;
    c.p37 = ink37_bits(&f.ink37)?;
    (c.p40, c.p40_fam) = ink40_bits(&f.ink40)?;
    c.p49 = ink49_bits(&f.ink49)?;
    c.p55 = ink55_bits(&f.ink55)?;
    p55_boot_line(f, &c.p55);
    c.p58 = ink58_bits(&f.ink58)?;
    p58_boot_line(f, c.p58);
    p30_boot_line(f, c.fuse);
    gv_boot_line(f, c.fuse);
    g2_boot_line(f, c.fuse);
    mg_boot_line(f, c.fuse);
    fr_boot_line(f, c.fuse);
    dw_one_card_line(c.fuse);
    l2_boot_line(f, c.fuse);
    p60_setup(&mut c, f)?;
    num_setup(&mut c, f)?;
    rot_stand_down(
        &mut c,
        f,
        0,
        "the one-card `--ink-run` executor loads no rank overlay",
    );
    p61_setup(&mut c, f)?;
    p62_setup(&mut c, f)?;
    c.p54 = ink54_bits(&f.ink54)?;
    if c.p49 != P49_OFF {
        println!(
            "INK49 boot: --ink-p49 {:?} = {:?} (split-key decode attention + the row-shared verify; \
             the default since INK57, `{}` = INK52's per-row verify, `{}` = no split)",
            f.ink49,
            c.p49,
            crate::inkling2::INK57_CONTROL,
            crate::inkling2::INK49_CONTROL
        );
    }
    c.p39 = ink39_bits(&f.ink_p39)?;
    c.fz = c.alloc_zero(FZ_BYTES)?;
    let pk = PackReader::open(p)?.with_trunk(f, &p.dir, false)?;
    let x = Experts::load(&pk, &mut c, None)?;
    let w = Weights::load(&pk, &mut c, wtp, None)?;
    let (free, total) = hip.mem_info()?;
    println!(
        "ink7: weights on card {device} in {:.1} s (TP={wtp}{}), {:.2} of {:.2} GiB used",
        t0.elapsed().as_secs_f64(),
        if f.ink_split {
            " split on one card"
        } else {
            ""
        },
        (total - free) as f64 / f64::from(1 << 30),
        total as f64 / f64::from(1 << 30)
    );
    let fw = Forward {
        w: &w,
        x: &x,
        sched: schedule(f.ink_control == "noloop"),
        noloop: f.ink_control == "noloop",
        nomsg: f.ink_control == "nomsg",
        pos0: 0,
        graph: false,
        peer: None,
        slot: 0,
        batch: false,
        vrow: false,
        mrow: 0,
    };
    let tag = format!(
        "tp{wtp}{}",
        if f.ink_control.is_empty() {
            String::new()
        } else {
            format!("_{}", f.ink_control)
        }
    );
    if mode == "df2gate" {
        // INK48: the DFlash2 drafter's card drafts vs the host f32 oracle (no target pass)
        let r = draft::df2::gate(&mut c, &pk, &w.head[0], &p.blobs.join("draft"), f, out);
        drop(fw);
        drop(w);
        drop(x);
        drop(c);
        drop(ps);
        drop(hip);
        return r;
    }
    let mut rep = serde_json::Map::new();
    let mut ok = true;
    let mut tap_cache: Option<(Cache, u64)> = None;
    for pid in &only {
        let meta: Value =
            serde_json::from_str(&std::fs::read_to_string(rf.join(pid).join("meta.json"))?)?;
        let p_ids = ids_of(&meta["token_ids"]);
        let gen = ids_of(&meta["generated_ids"]);
        let n0 = p_ids.len();
        if mode == "taps" {
            // INK12 task 1: the card's own greedy continuation (eos stops it), then ONE eager
            // teacher-forced pass over prompt + continuation with the drafter's taps read back
            let steps = f.ink_steps as usize;
            // one cache for every prompt (the slot law: a sequence at position 0 reads zero conv
            // states and only the KV rows it wrote); per-prompt allocations ran card 0 out at p25
            if tap_cache.is_none() {
                tap_cache = Some((
                    Cache::new(&mut c, &w, &fw.sched, f.ink_cache_ctx, f.ink_local_ring, 1)?,
                    c.alloc_zero(D * 4)?,
                ));
            }
            let (cache, emb_in) = tap_cache.as_ref().context("cache")?;
            let (cache, emb_in) = (cache, *emb_in);
            let mut fwd = Forward {
                pos0: 0,
                sched: fw.sched.clone(),
                ..fw
            };
            if meta["ink47_feed"].as_bool() == Some(true) {
                // INK47: a LONG prompt's taps -- the ref's own continuation (`generated_ids`, the
                // served greedy ids, first `--ink-steps`) teacher-forced in `--ink-chunk`-row chunks
                // through the cache (INK9's chunk continuation), each chunk's four taps read back and
                // joined per visit; no greedy decode and no tf row check (one head row a chunk)
                let mut feed = p_ids.clone();
                feed.extend(gen.iter().take(f.ink_steps as usize));
                let ch = usize::try_from(f.ink_chunk)?;
                let mut per: [Vec<u8>; 4] = Default::default();
                let mut p0 = 0;
                while p0 < feed.len() {
                    let e = (p0 + ch).min(feed.len());
                    fwd.pos0 = p0 as u64;
                    c.taps = Some(Vec::new());
                    pass(
                        &mut c,
                        &fwd,
                        &pk,
                        Some(cache),
                        &feed[p0..e],
                        (e - p0 - 1) as u64,
                    )?;
                    let taps = c.taps.take().context("taps")?;
                    ensure!(taps.len() == 4, "taps: {} of 4 read", taps.len());
                    for (v, t) in taps.into_iter().enumerate() {
                        per[v].extend(t);
                    }
                    p0 = e;
                }
                std::fs::write(out.join(format!("{pid}.taps.f32")), per.concat())?;
                let ng = feed.len() - n0;
                std::fs::write(
                    out.join(format!("{pid}.taps.json")),
                    serde_json::to_string(
                        &json!({"prompt": p_ids, "gen": &feed[n0..], "rows": feed.len(),
                        "chunk": ch, "visits": [5, 23, 41, 48], "ink47_feed": true}),
                    )?,
                )?;
                println!(
                    "TAPS {pid}: n {n0} gen {ng} rows {} chunk {ch} (INK47 feed)",
                    feed.len()
                );
                rep.insert(pid.clone(), json!({"n": n0, "gen": ng, "chunk": ch}));
                continue;
            }
            let last = pass(&mut c, &fwd, &pk, Some(cache), &p_ids, n0 as u64 - 1)?;
            let mut nxt = argmax(&f32s(&last[last.len() - VOCAB * 4..]));
            let mut toks = Vec::new();
            for i in 0..steps {
                toks.push(nxt);
                if nxt == 200_006 {
                    break;
                }
                fwd.pos0 = (n0 + i) as u64;
                c.write(cache.rpos_dec, &((n0 + i) as i32).to_le_bytes())?;
                c.write(emb_in, &pk.embed_rows(&[nxt])?)?;
                c.reset(Reg::Pass)?;
                let (lg, _) = fwd.run(&mut c, Some(cache), emb_in, 1, 0)?;
                c.hip.sync_stream(&c.stream)?;
                nxt = argmax(&f32s(&c.read(lg, VOCAB * 4)?));
            }
            fwd.pos0 = 0;
            let mut feed = p_ids.clone();
            feed.extend_from_slice(&toks);
            c.taps = Some(Vec::new());
            let rows = pass(&mut c, &fwd, &pk, None, &feed, n0 as u64 - 1)?;
            let taps = c.taps.take().context("taps")?;
            ensure!(taps.len() == 4, "taps: {} of 4 read", taps.len());
            // the pass's own greedy tokens must be the decode's (decode == tf, INK5's law)
            let tf_toks: Vec<u32> = (0..toks.len())
                .map(|i| argmax(&f32s(&rows[i * VOCAB * 4..(i + 1) * VOCAB * 4])))
                .collect();
            let same = tf_toks.iter().zip(&toks).filter(|(a, b)| a == b).count();
            std::fs::write(out.join(format!("{pid}.taps.f32")), taps.concat())?;
            std::fs::write(
                out.join(format!("{pid}.taps.json")),
                serde_json::to_string(&json!({"prompt": p_ids, "gen": toks, "rows": feed.len(),
                    "tf_greedy_equal": same, "visits": [5, 23, 41, 48]}))?,
            )?;
            println!(
                "TAPS {pid}: n {n0} gen {} rows {} tf==dec {same}/{}",
                toks.len(),
                feed.len(),
                toks.len()
            );
            rep.insert(
                pid.clone(),
                json!({"n": n0, "gen": toks.len(), "tf_greedy_equal": same}),
            );
            continue;
        }
        if mode == "tf" {
            // INK4's kl feed: prompt + the oracle's greedy tokens (as many as it has top rows)
            let nrow = npy_rows(&rf.join(pid).join("gen_top_ids.npy"))?;
            let mut feed = p_ids.clone();
            feed.extend_from_slice(&gen[..nrow.min(gen.len())]);
            let l0 = c.k.launches;
            let ts = Instant::now();
            let rows = pass(&mut c, &fw, &pk, None, &feed, n0 as u64 - 1)?;
            let ms = ts.elapsed().as_secs_f64() * 1e3;
            std::fs::write(out.join(format!("{pid}.{tag}.tf.f32")), &rows)?;
            let r0 = f32s(&rows[..VOCAB * 4]);
            println!(
                "TF {tag} {pid}: n {n0} rows {} first {} launches {} {ms:.0} ms",
                rows.len() / (VOCAB * 4),
                argmax(&r0),
                c.k.launches - l0
            );
            rep.insert(pid.clone(), json!({"n": n0, "rows": rows.len() / (VOCAB * 4), "launches": c.k.launches - l0, "ms": ms}));
            continue;
        }
        // ---- decode (INK5)
        let steps = f.ink_steps as usize;
        let cache = Cache::new(&mut c, &w, &fw.sched, f.ink_cache_ctx, f.ink_local_ring, 1)?;
        let emb_in = c.alloc_zero(D * 4)?;
        let mut fwd = Forward {
            pos0: 0,
            sched: fw.sched.clone(),
            ..fw
        };
        let last = pass(&mut c, &fwd, &pk, Some(&cache), &p_ids, n0 as u64 - 1)?;
        let mut nxt = argmax(&f32s(&last[last.len() - VOCAB * 4..]));
        let mut toks = Vec::new();
        let mut rows: Vec<Vec<u8>> = Vec::new();
        let mut t_eager = Vec::new();
        let step = |c: &mut Card<'_, '_>,
                    fwd: &Forward<'_>,
                    cache: &Cache,
                    tok: u32,
                    pos: u64|
         -> anyhow::Result<Vec<u8>> {
            c.write(cache.rpos_dec, &(pos as i32).to_le_bytes())?;
            c.write(emb_in, &pk.embed_rows(&[tok])?)?;
            c.reset(Reg::Pass)?;
            let (lg, _) = fwd.run(c, Some(cache), emb_in, 1, 0)?;
            c.hip.sync_stream(&c.stream)?;
            c.read(lg, VOCAB * 4)
        };
        let l0 = c.k.launches;
        for i in 0..steps {
            toks.push(nxt);
            fwd.pos0 = (n0 + i) as u64;
            let ts = Instant::now();
            let lg = step(&mut c, &fwd, &cache, nxt, (n0 + i) as u64)?;
            t_eager.push(ts.elapsed().as_secs_f64() * 1e3);
            nxt = argmax(&f32s(&lg));
            rows.push(lg);
        }
        let launches_per_step = (c.k.launches - l0) / steps.max(1) as u64;
        let mut dec = Vec::new();
        for r in &rows {
            dec.extend_from_slice(r);
        }
        std::fs::write(out.join(format!("{pid}.{tag}.dec.f32")), &dec)?;
        std::fs::write(
            out.join(format!("{pid}.{tag}.dec.toks.json")),
            serde_json::to_string(&toks)?,
        )?;
        // A: the teacher-forced prefill of the same tokens (no cache)
        fwd.pos0 = 0;
        let mut feed = p_ids.clone();
        feed.extend_from_slice(&toks);
        let tf = pass(&mut c, &fwd, &pk, None, &feed, n0 as u64)?;
        let a_eq = (0..steps)
            .filter(|&i| rows[i][..] == tf[i * VOCAB * 4..(i + 1) * VOCAB * 4])
            .count();
        // control A: the conv states not carried (reset every step)
        let mut cc = Cache::new(&mut c, &w, &fw.sched, f.ink_cache_ctx, f.ink_local_ring, 1)?;
        fwd.pos0 = 0;
        pass(&mut c, &fwd, &pk, Some(&cc), &p_ids, n0 as u64 - 1)?;
        cc.ctl_reset = true;
        let mut ctl_a = 0;
        for i in 0..steps.min(4) {
            fwd.pos0 = (n0 + i) as u64;
            if step(&mut c, &fwd, &cc, toks[i], (n0 + i) as u64)? == rows[i] {
                ctl_a += 1;
            }
        }
        // B: one captured step, replayed (static inputs: the embedding row + the position word)
        let mut graph_rep = json!(null);
        let mut b_ok = true;
        if f.ink_capture {
            let cg = Cache::new(&mut c, &w, &fw.sched, f.ink_cache_ctx, f.ink_local_ring, 1)?;
            fwd.pos0 = 0;
            pass(&mut c, &fwd, &pk, Some(&cg), &p_ids, n0 as u64 - 1)?;
            c.hip.sync_stream(&c.stream)?;
            fwd.pos0 = n0 as u64; // any pos0 > 0 selects the decode form; the word is data
            fwd.graph = true;
            let mut lb = c.k.launches;
            let (g, lg_static) = l2_cap(&mut c, |c| {
                lb = c.k.launches;
                c.hip
                    .begin_capture(&c.stream, StreamCaptureMode::ThreadLocal)?;
                c.reset(Reg::Pass)?;
                let cap = fwd.run(c, Some(&cg), emb_in, 1, 0);
                let g = c.hip.end_capture(&c.stream)?;
                let (lg_static, _) = cap?;
                Ok((g, lg_static))
            })?;
            let nodes = c.hip.graph_node_count(&g)?;
            let exec = c.hip.instantiate(&g)?;
            let cap_launches = c.k.launches - lb;
            let mut rows_g = Vec::new();
            let mut t_graph = Vec::new();
            for i in 0..steps {
                c.write(emb_in, &pk.embed_rows(&[toks[i]])?)?;
                c.write(cg.rpos_dec, &((n0 + i) as i32).to_le_bytes())?;
                c.hip.sync_stream(&c.stream)?;
                let ts = Instant::now();
                c.hip.graph_launch(&exec, &c.stream)?;
                c.hip.sync_stream(&c.stream)?;
                t_graph.push(ts.elapsed().as_secs_f64() * 1e3);
                rows_g.push(c.read(lg_static, VOCAB * 4)?);
            }
            fwd.graph = false;
            let b_eq = (0..steps).filter(|&i| rows_g[i] == rows[i]).count();
            // control B: one more replay at the STALE position word with the next token
            c.write(emb_in, &pk.embed_rows(&[*toks.last().context("steps")?])?)?;
            c.hip.graph_launch(&exec, &c.stream)?;
            c.hip.sync_stream(&c.stream)?;
            let ctl_b = c.read(lg_static, VOCAB * 4)? == rows[steps - 1];
            let mut gd = Vec::new();
            for r in &rows_g {
                gd.extend_from_slice(r);
            }
            std::fs::write(out.join(format!("{pid}.{tag}.graph.f32")), &gd)?;
            t_graph.sort_by(f64::total_cmp);
            b_ok = b_eq == steps && !ctl_b;
            graph_rep = json!({"B_rows_equal": b_eq, "B_ctl_stale_pos_equal": ctl_b, "nodes": nodes,
                               "capture_launches": cap_launches, "graph_ms_p50": t_graph[t_graph.len() / 2]});
            drop(exec);
            drop(g);
        }
        t_eager.sort_by(f64::total_cmp);
        let good = a_eq == steps && ctl_a == 0 && b_ok;
        ok &= good;
        let r = json!({"steps": steps, "A_rows_equal": a_eq, "A_ctl_reset_equal": ctl_a, "graph": graph_rep,
                       "launches_per_step": launches_per_step, "eager_ms_p50": t_eager[t_eager.len() / 2],
                       "toks": toks, "pass": good});
        println!("DEC {tag} {pid} {r}");
        rep.insert(pid.clone(), r);
        drop(cache);
    }
    rep.insert("visit_high_mib".into(), json!(c.visit_high >> 20));
    std::fs::write(
        out.join(format!("ink7_{mode}_{tag}.json")),
        serde_json::to_string_pretty(&Value::Object(rep))?,
    )?;
    if mode == "decode" {
        println!("INK7 DECODE {}", if ok { "PASS" } else { "FAIL" });
    }
    println!(
        "INK7 {mode} done in {:.1} s, {} launches",
        t0.elapsed().as_secs_f64(),
        c.k.launches
    );
    drop(c);
    drop(ps);
    drop(hip);
    ensure!(ok, "INK7 decode gate FAILED");
    Ok(())
}

/// INK7 task 3: the two-card TP=2 / EP=2 process (one process, two HIP threads, card r = rank r):
/// each rank its halves + its 64 experts a layer, the two reduces a visit as [`Peer::reduce`]
/// (P2P), the head's halves gathered on the host. Rows -> `<id>.tp2x.tf.f32`.
/// INK41: the ONE-CARD serve plane -- rank 0 alone on `device` with the pack's TP=1 view (all
/// 128 experts a layer, every tensor whole, the whole head), no peer: no reduces, no command
/// channel, no exchange. The levers that ARE the pair's (the push reduce `clp` / `--ink-p39
/// push`, the half-chunk exchange `--ink-p36 ov`, the prefix cache's pair barrier) stand down
/// by name; the prefix cache itself is refused (untested at one card).
fn run_one_card(
    p: &Pack,
    prebuilt: &Path,
    hip_lib: &str,
    device: i32,
    f: &InkFlags,
) -> anyhow::Result<()> {
    let t0 = Instant::now();
    ensure!(
        f.ink_prefix_cache == 0,
        "--ink-prefix-cache: not at one card (INK41: the prefix cache stays off)"
    );
    let hip = HipThread::spawn(hip_lib)?;
    hip.set_device(device)?;
    let lc = LoadCounters::new();
    let ps = PluginSet::load_named(&hip, prebuilt, &PLUGINS, &lc)?;
    let k = Kernels::new(&ps, &hip)?;
    let mut c = Card::new(&hip, k, f.ink_pass_mib << 20, f.ink_visit_mib << 20)?;
    c.fast = match f.ink_bodies.as_str() {
        "fast" => true,
        "v0" => false,
        o => bail!("--ink-bodies {o:?}: fast (the default) | v0 (the INK3b bodies, the control)"),
    };
    // the served form: the 8-bit trunk + head by default (the view's trunk8.json)
    let pk = PackReader::open(p)?.with_trunk(f, &p.dir, true)?;
    let x = Experts::load(&pk, &mut c, None)?;
    let w = Weights::load(&pk, &mut c, 1, None)?;
    c.fuse = fuse_bits(&f.ink_fuse)?;
    c.l2_init()?;
    (c.pf, c.cl, c.push) = prefill_gemm(&f.ink_prefill_gemm)?;
    if c.push {
        c.push = false;
        println!(
            "INK41 one card: --ink-prefill-gemm {} push reduce STANDS DOWN (no peer)",
            f.ink_prefill_gemm
        );
    }
    c.i8 = prefill_trunk(&f.ink_prefill_trunk)?;
    (c.fa, c.fa_sym) = prefill_attn_sym(&f.ink_prefill_attn)?;
    c.fa_floor = f.ink_prefill_attn_floor;
    c.p29 = ink29_bits(&f.ink29)?;
    c.p35 = ink35_bits(&f.ink35)?;
    (c.p36, c.p36_xw) = ink36_bits(&f.ink36)?;
    if c.p36 & P36_OV != 0 {
        c.p36 &= !P36_OV;
        println!(
            "INK41 one card: --ink-p36 ov STANDS DOWN (the half-chunk exchange is the pair's)"
        );
    }
    c.p37 = ink37_bits(&f.ink37)?;
    (c.p40, c.p40_fam) = ink40_bits(&f.ink40)?;
    c.p49 = ink49_bits(&f.ink49)?;
    c.p55 = ink55_bits(&f.ink55)?;
    p55_boot_line(f, &c.p55);
    c.p58 = ink58_bits(&f.ink58)?;
    p58_boot_line(f, c.p58);
    p30_boot_line(f, c.fuse);
    gv_boot_line(f, c.fuse);
    g2_boot_line(f, c.fuse);
    mg_boot_line(f, c.fuse);
    fr_boot_line(f, c.fuse);
    dw_one_card_line(c.fuse);
    l2_boot_line(f, c.fuse);
    p60_setup(&mut c, f)?;
    num_setup(&mut c, f)?;
    rot_stand_down(
        &mut c,
        f,
        0,
        "the one-card plane (the overlay holds the two-card form's rank records)",
    );
    p61_setup(&mut c, f)?;
    p62_setup(&mut c, f)?;
    c.p54 = ink54_bits(&f.ink54)?;
    if c.p49 != P49_OFF {
        println!(
            "INK49 boot: --ink-p49 {:?} = {:?} (split-key decode attention + the row-shared verify; \
             the default since INK57, `{}` = INK52's per-row verify, `{}` = no split)",
            f.ink49,
            c.p49,
            crate::inkling2::INK57_CONTROL,
            crate::inkling2::INK49_CONTROL
        );
    }
    c.p39 = ink39_bits(&f.ink_p39)?;
    if c.p39 & P39_PUSH != 0 {
        c.p39 &= !P39_PUSH;
        println!("INK41 one card: --ink-p39 push STANDS DOWN (no peer)");
    }
    c.fz = c.alloc_zero(FZ_BYTES)?;
    let (free, total) = hip.mem_info()?;
    println!(
        "INK41 one card: card {device} weights in {:.1} s ({:.2} of {:.2} GiB used), the TP=1 view {} over {}",
        t0.elapsed().as_secs_f64(),
        (total - free) as f64 / f64::from(1 << 30),
        total as f64 / f64::from(1 << 30),
        p.dir.display(),
        p.blobs.display()
    );
    let fw = Forward {
        w: &w,
        x: &x,
        sched: schedule(f.ink_control == "noloop"),
        noloop: f.ink_control == "noloop",
        nomsg: f.ink_control == "nomsg",
        pos0: 0,
        graph: false,
        peer: None,
        slot: 0,
        batch: false,
        vrow: false,
        mrow: 0,
    };
    let r = serve::rank_serve(&mut c, &fw, &pk, &w, f, 0, &p.blobs.join("draft"));
    // INK59: the one-card serve's end lines (the two-card plane prints them per rank)
    p55_line(&c, f, "serve1", 0);
    p58_line(&c, f, "serve1", 0);
    p60_line(&c, f, "serve1", 0)?;
    num_line(&c, f, "serve1", 0);
    p61_line(&c, f, "serve1", 0);
    p62_line(&c, f, "serve1", 0)?;
    l1_line(&c, "serve1", 0);
    gv_line(&c, "serve1", 0);
    g2_line(&c, "serve1", 0);
    mg_line(&c, "serve1", 0);
    fr_line(&c, "serve1", 0);
    dw_line(&c, "serve1", 0);
    l2_line(&c, "serve1", 0);
    drop(fw);
    drop(c);
    drop(ps);
    drop(hip);
    r
}

fn run_two_card(p: &Pack, prebuilt: &Path, hip_lib: &str, f: &InkFlags) -> anyhow::Result<()> {
    use std::sync::mpsc::channel;
    let (a_tx, b_rx) = channel();
    let (b_tx, a_rx) = channel();
    let (ra_tx, rb_rx) = channel();
    let (rb_tx, ra_rx) = channel();
    std::thread::scope(|s| {
        let h1 = s.spawn(move || rank_main(p, prebuilt, hip_lib, f, 1, b_tx, b_rx, rb_tx, rb_rx));
        let r0 = rank_main(p, prebuilt, hip_lib, f, 0, a_tx, a_rx, ra_tx, ra_rx);
        let r1 = h1.join().map_err(|_| anyhow::anyhow!("rank 1 panicked"))?;
        r0.and(r1)
    })
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_range_loop
)]
fn rank_main(
    p: &Pack,
    prebuilt: &Path,
    hip_lib: &str,
    f: &InkFlags,
    rank: u32,
    tx: std::sync::mpsc::Sender<u64>,
    rx: std::sync::mpsc::Receiver<u64>,
    rows_tx: std::sync::mpsc::Sender<Vec<u8>>,
    rows_rx: std::sync::mpsc::Receiver<Vec<u8>>,
) -> anyhow::Result<()> {
    let t0 = Instant::now();
    let hip = HipThread::spawn(hip_lib)?;
    let dev_ = i32::try_from(rank)?;
    hip.set_device(dev_)?;
    ensure!(
        hip.can_access_peer(dev_, 1 - dev_)?,
        "card {dev_} cannot reach card {} over P2P",
        1 - dev_
    );
    hip.enable_peer_access(1 - dev_)?;
    let lc = LoadCounters::new();
    let ps = PluginSet::load_named(&hip, prebuilt, &PLUGINS, &lc)?;
    let k = Kernels::new(&ps, &hip)?;
    let mut c = Card::new(&hip, k, f.ink_pass_mib << 20, f.ink_visit_mib << 20)?;
    c.fast = match f.ink_bodies.as_str() {
        "fast" => true,
        "v0" => false,
        o => bail!("--ink-bodies {o:?}: fast (the default) | v0 (the INK3b bodies, the control)"),
    };
    let pk = PackReader::open(p)?.with_trunk(f, &p.dir, true)?;
    let x = Experts::load(&pk, &mut c, Some(rank))?;
    let w = Weights::load(&pk, &mut c, 2, Some(rank))?;
    let mut id = vec![0u8; (D * D * 2) as usize];
    for i in 0..D as usize {
        id[(i * D as usize + i) * 2..(i * D as usize + i) * 2 + 2]
            .copy_from_slice(&0x3F80u16.to_le_bytes());
    }
    let ident = Tw {
        addr: c.up(&id)?,
        es: 2,
        shape: vec![D, D],
        sc: 0,
    };
    let dev = match f.ink_reduce.as_str() {
        "p2p" => true,
        "gemm" => false,
        o => bail!("--ink-reduce {o:?}: p2p (the default) | gemm (the INK7 control)"),
    };
    // INK8: the link words (zeroed once) + the work bases, swapped once over the host link
    let link = c.alloc_zero(256)?;
    c.fuse = fuse_bits(&f.ink_fuse)?;
    c.l2_init()?;
    // INK-WAVE: the second chunk's arena BEFORE the work bases are swapped (the peer reads our work by offset
    // from the base it was sent: an arena grown after the swap was a freed allocation to it, hold q1)
    if c.fuse & FUSE_WV != 0 && dev {
        c.wv_init()?;
    }
    (c.pf, c.cl, c.push) = prefill_gemm(&f.ink_prefill_gemm)?;
    c.i8 = prefill_trunk(&f.ink_prefill_trunk)?;
    (c.fa, c.fa_sym) = prefill_attn_sym(&f.ink_prefill_attn)?;
    c.fa_floor = f.ink_prefill_attn_floor;
    c.p29 = ink29_bits(&f.ink29)?;
    c.p35 = ink35_bits(&f.ink35)?;
    (c.p36, c.p36_xw) = ink36_bits(&f.ink36)?;
    c.p37 = ink37_bits(&f.ink37)?;
    (c.p40, c.p40_fam) = ink40_bits(&f.ink40)?;
    c.p49 = ink49_bits(&f.ink49)?;
    c.p55 = ink55_bits(&f.ink55)?;
    p55_boot_line(f, &c.p55);
    c.p58 = ink58_bits(&f.ink58)?;
    p58_boot_line(f, c.p58);
    p30_boot_line(f, c.fuse);
    gv_boot_line(f, c.fuse);
    g2_boot_line(f, c.fuse);
    mg_boot_line(f, c.fuse);
    fr_boot_line(f, c.fuse);
    l2_boot_line(f, c.fuse);
    p60_setup(&mut c, f)?;
    num_setup(&mut c, f)?;
    rot_load(&mut c, f, &pk, &w, rank)?;
    p61_setup(&mut c, f)?;
    p62_setup(&mut c, f)?;
    c.p54 = ink54_bits(&f.ink54)?;
    if c.p49 != P49_OFF {
        println!(
            "INK49 boot: --ink-p49 {:?} = {:?} (split-key decode attention + the row-shared verify; \
             the default since INK57, `{}` = INK52's per-row verify, `{}` = no split)",
            f.ink49,
            c.p49,
            crate::inkling2::INK57_CONTROL,
            crate::inkling2::INK49_CONTROL
        );
    }
    c.p39 = ink39_bits(&f.ink_p39)?;
    c.fz = c.alloc_zero(FZ_BYTES)?;
    // INK16: the push reduce's receive window (two slots), only when the arm asks for it
    // INK39 (`--ink-p39 push`): the same window for the multi verify's reduces
    let pwin = if (c.push || c.p39 & P39_PUSH != 0) && dev {
        c.alloc_zero(2 * PWIN_ROWS * D * 4)?
    } else {
        0
    };
    tx.send(c.base()).context("peer gone")?;
    tx.send(link).context("peer gone")?;
    tx.send(c.fz).context("peer gone")?;
    tx.send(pwin).context("peer gone")?;
    // INK55: the wire's receive window (two slots), only when the arm asks for it
    c.p55 = ink55_bits(&f.ink55)?;
    p55_boot_line(f, &c.p55);
    c.p58 = ink58_bits(&f.ink58)?;
    p60_setup(&mut c, f)?;
    // INK-ROTF: `c.num` stands as num_setup + rot_load left it above (a second num_setup here re-armed
    // the arm after an overlay stand-down: per-row codes with every record a miss)
    p61_setup(&mut c, f)?;
    p62_setup(&mut c, f)?;
    let pwin55 = match c.p55.mode {
        Some(m) if dev => {
            ensure!(
                c.p36 & P36_OV == 0,
                "--ink-p55 with --ink-p36 ov: the wire's link words are not split per half"
            );
            c.alloc_zero(2 * p55_slot_dw(m) * 4)?
        }
        _ => 0,
    };
    if c.p55.mode.is_some() {
        println!(
            "INK55 boot rank{rank}: --ink-p55 {:?} = {:?} ({}, window {} MiB)",
            f.ink55,
            c.p55,
            c.p55.mode.map_or("off", |m| P55_SYM[m as usize]),
            (u64::from(pwin55 != 0) * 2 * c.p55.mode.map_or(0, p55_slot_dw) * 4) >> 20
        );
    }
    tx.send(pwin55).context("peer gone")?;
    // DMA-WIRE (`--ink-fuse ...,dw`): the rank's wire (copy stream, two-slot window of P55_ROWS bf16 rows,
    // word block), connected to the peer's below
    dw_boot_line(f, c.fuse);
    let dw_why = dw_stand_down(c.p55.mode, c.p36, dev);
    if let (true, Some(why)) = (c.fuse & FUSE_DW != 0, dw_why) {
        println!(
            "DMAWIRE STAND DOWN rank{rank}: {why}; every prefill reduce keeps the shipped wire (counted as stood down)"
        );
    }
    let dw_local = if c.fuse & FUSE_DW != 0 && dw_why.is_none() {
        let mut wire = saber_hip::DmaWire::new(&hip, dev_, 1 - dev_, P55_ROWS * D * 2)?;
        wire.probe = match f.ink_wave_probe.as_str() {
            "none" => 0,
            "nowait" => 1,
            "nowire" => 2,
            v => bail!("--ink-wave-probe {v:?}: none | nowait | nowire"),
        };
        anyhow::ensure!(wire.probe == 0 || f.ink_serve.is_none(), "DMA timing probes cannot serve results");
        if wire.probe > 0 {
            println!(
                "INKWAVE PROBE rank{rank}: --ink-wave-probe {} (a pricing arm: the consumers never wait; numerics garbage)",
                f.ink_wave_probe
            );
        }
        let l = wire.local();
        println!(
            "DMAWIRE boot rank{rank}: wire card {dev_} -> card {}, window 2 x {} MiB, copy stream on its own queue",
            1 - dev_,
            (P55_ROWS * D * 2) >> 20
        );
        c.dw = Some(wire);
        l
    } else {
        (0, 0)
    };
    // INK-WAVE (`--ink-fuse ...,wv`): the second chunk's arena, only on a rank with the wire
    if c.fuse & FUSE_WV != 0 {
        if c.dw.is_some() && c.pass2.cap != 0 {
            println!(
                "INKWAVE boot rank{rank}: --ink-fuse {:?} wv ON (two prefill chunks a pair, phase-interleaved on the \
                 DMA wire; second arena pass {} + visit {} MiB; the default since INK-WVFLIP, `{}` = the rollback)",
                f.ink_fuse,
                c.pass2.cap >> 20,
                c.visit2.cap >> 20,
                crate::inkling2::INKWAVE_CONTROL,
            );
        } else {
            println!(
                "INKWAVE STAND DOWN rank{rank}: no DMA wire on this boot (`wv` rides `dw`); every chunk runs alone"
            );
            c.fuse &= !FUSE_WV;
        }
    } else if c.dw.is_some() {
        println!(
            "INKWAVE boot rank{rank}: --ink-fuse {:?} wv off (every prefill chunk alone; `wv` is the default since \
             INK-WVFLIP, this is its rollback `{}`)",
            f.ink_fuse,
            crate::inkling2::INKWAVE_CONTROL,
        );
    }
    tx.send(dw_local.0).context("peer gone")?;
    tx.send(dw_local.1).context("peer gone")?;
    tx.send(w.head[0].rows()).context("peer gone")?;
    let peer_base = rx.recv().context("peer gone")?;
    let peer_link = rx.recv().context("peer gone")?;
    let pfz = rx.recv().context("peer gone")?;
    let ppwin = rx.recv().context("peer gone")?;
    let ppwin55 = rx.recv().context("peer gone")?;
    let pdw = (
        rx.recv().context("peer gone")?,
        rx.recv().context("peer gone")?,
    );
    ensure!(
        (dw_local.0 == 0) == (pdw.0 == 0),
        "the DMA-WIRE wires differ across the ranks"
    );
    if let Some(wire) = c.dw.as_mut() {
        wire.connect(pdw.0, pdw.1);
    }
    ensure!(
        (pwin55 == 0) == (ppwin55 == 0),
        "the INK55 wire windows differ across the ranks"
    );
    ensure!(
        (pwin == 0) == (ppwin == 0),
        "the push windows differ across the ranks"
    );
    ensure!(
        rx.recv().context("peer gone")? == w.head[0].rows(),
        "the head halves differ in rows"
    );
    let peer = Peer {
        rank,
        tx,
        rx,
        rows_tx,
        rows_rx,
        ident,
        dev,
        peer_base,
        link: (link, peer_link),
        pfz,
        pwin: (pwin, ppwin),
        pwin55: (pwin55, ppwin55),
    };
    let (free, total) = hip.mem_info()?;
    println!(
        "ink8 rank{rank}: card {dev_} weights in {:.1} s ({:.2} of {:.2} GiB used), peer access to card {}, reduce {}",
        t0.elapsed().as_secs_f64(),
        (total - free) as f64 / f64::from(1 << 30),
        total as f64 / f64::from(1 << 30),
        1 - dev_,
        f.ink_reduce
    );
    let fw = Forward {
        w: &w,
        x: &x,
        sched: schedule(f.ink_control == "noloop"),
        noloop: f.ink_control == "noloop",
        nomsg: f.ink_control == "nomsg",
        pos0: 0,
        graph: false,
        peer: Some(&peer),
        slot: 0,
        batch: false,
        vrow: false,
        mrow: 0,
    };
    if f.ink_serve.is_some() {
        let r = serve::rank_serve(&mut c, &fw, &pk, &w, f, link, &p.blobs.join("draft"));
        p55_line(&c, f, "serve", rank);
        p58_line(&c, f, "serve", rank);
        p60_line(&c, f, "serve", rank)?;
        num_line(&c, f, "serve", rank);
        p61_line(&c, f, "serve", rank);
        p62_line(&c, f, "serve", rank)?;
        l1_line(&c, "serve", rank);
        gv_line(&c, "serve", rank);
        g2_line(&c, "serve", rank);
        mg_line(&c, "serve", rank);
        fr_line(&c, "serve", rank);
        dw_line(&c, "serve", rank);
        l2_line(&c, "serve", rank);
        drop(fw);
        drop(peer);
        drop(c);
        drop(ps);
        drop(hip);
        return r;
    }
    let rf = f.ink_ref.as_ref().context("--ink-ref")?;
    let out = f.ink_out.as_ref().context("--ink-out")?;
    std::fs::create_dir_all(out)?;
    let mode = f.ink_run.clone().unwrap_or_default();
    let tag = if dev { "tp2x" } else { "tp2g" };
    let only: Vec<&str> = f.ink_only.split(',').filter(|s| !s.is_empty()).collect();
    let mut rep = serde_json::Map::new();
    let mut ok = true;
    let emb_in = c.alloc_zero(D * 4)?;
    // the two decode caches a rank, REUSED prompt after prompt (the serve plane's slot law: a
    // new sequence at position 0 reads zero conv states and only the KV rows it wrote)
    let (cache, cg) = if mode == "decode" {
        (
            Some(Cache::new(
                &mut c,
                &w,
                &fw.sched,
                f.ink_cache_ctx,
                f.ink_local_ring,
                1,
            )?),
            Some(Cache::new(
                &mut c,
                &w,
                &fw.sched,
                f.ink_cache_ctx,
                f.ink_local_ring,
                1,
            )?),
        )
    } else {
        (None, None)
    };
    if mode == "batch" {
        let r = batch_gate(&mut c, &fw, &pk, &w, f, rf, out, &only, rank, tag);
        l2_line(&c, &mode, rank);
        drop(fw);
        drop(peer);
        drop(c);
        drop(ps);
        drop(hip);
        return r;
    }
    if mode == "mtp" {
        let r = mtp_gate(&mut c, &fw, &pk, &w, f, p, rf, out, &only, rank);
        l2_line(&c, &mode, rank);
        drop(fw);
        drop(peer);
        drop(c);
        drop(ps);
        drop(hip);
        return r;
    }
    if mode == "mtpm" {
        let r = mtpm_gate(&mut c, &fw, &pk, &w, f, p, rf, out, &only, rank);
        l2_line(&c, &mode, rank);
        drop(fw);
        drop(peer);
        drop(c);
        drop(ps);
        drop(hip);
        return r;
    }
    if mode == "mverify" {
        let r = mverify_gate(&mut c, &fw, &pk, &w, f, rf, out, &only, rank);
        l2_line(&c, &mode, rank);
        drop(fw);
        drop(peer);
        drop(c);
        drop(ps);
        drop(hip);
        return r;
    }
    if mode == "vprice" {
        let r = vprice(&mut c, &fw, &pk, &w, f, rf, &only, rank);
        l2_line(&c, &mode, rank);
        drop(fw);
        drop(peer);
        drop(c);
        drop(ps);
        drop(hip);
        return r;
    }
    for pid in &only {
        let meta: Value =
            serde_json::from_str(&std::fs::read_to_string(rf.join(pid).join("meta.json"))?)?;
        let p_ids = ids_of(&meta["token_ids"]);
        if mode == "pfc" {
            // ---- INK27 task 1: the long-prompt prefill census. The prompt in `--ink-chunk`-row
            // chunks through the per-visit caches (the served chunk law), each chunk's host clock
            // and (`--ink-op-timing`) every launch timed -> pfcensus_<pid>_rank<r>.json; no oracle
            // rows are read (any meta.json with `token_ids` serves).
            // INK60: the prompt's caches are freed after it (a 76-prompt run leaked them into an OOM)
            let keep0 = c.keep.len();
            let cache = Cache::new(&mut c, &w, &fw.sched, f.ink_cache_ctx, f.ink_local_ring, 1)?;
            let keep1 = c.keep.len();
            let mut fwd = Forward {
                pos0: 0,
                graph: false,
                sched: fw.sched.clone(),
                ..fw
            };
            let n0 = p_ids.len();
            let ch = usize::try_from(f.ink_chunk)?;
            let (mut p0, mut k, mut chunks) = (0usize, 0usize, Vec::new());
            // INK60 `--ink-pfk K`: every row of every chunk scored (the head over all rows) + the
            // reference's top-20 ids a position (`--ink-pfk-ref <dir>/<id>.i32`)
            let pfk = f.ink_pfk as usize;
            let pfk_ref = match (&f.ink_pfk_ref, pfk) {
                (Some(d), 1..) if rank == 0 => {
                    let b = std::fs::read(d.join(format!("{pid}.i32")))
                        .with_context(|| format!("--ink-pfk-ref {}/{pid}.i32", d.display()))?;
                    ensure!(
                        b.len() == n0 * PFK_REF * 4,
                        "{pid}: the reference ids hold {} rows, the prompt {n0}",
                        b.len() / (PFK_REF * 4)
                    );
                    b.chunks_exact(4)
                        .map(|w| i32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                        .collect::<Vec<_>>()
                }
                _ => Vec::new(),
            };
            let mut pfk_out = Vec::new();
            c.pfk_head = pfk > 0;
            let tall = Instant::now();
            while p0 < n0 {
                let e = (p0 + ch).min(n0);
                fwd.pos0 = p0 as u64;
                c.hip.sync_stream(&c.stream)?;
                // INK-WAVE: this chunk and the next as one wavefront pair (each chunk's last row written)
                let e2 = (e + ch).min(n0);
                if pfk == 0
                    && !f.ink_op_timing
                    && e < n0
                    && wv_pair_ok(&c, &fwd, (e - p0) as u64, (e2 - e) as u64)
                {
                    let fb = Forward {
                        pos0: e as u64,
                        sched: fw.sched.clone(),
                        ..fwd
                    };
                    let ts = Instant::now();
                    let l0 = c.k.launches;
                    let (ra, rb) = pass_pair(
                        &mut c,
                        &fwd,
                        &fb,
                        &pk,
                        &cache,
                        &p_ids[p0..e],
                        &p_ids[e..e2],
                        ((e - p0 - 1) as u64, (e2 - e - 1) as u64),
                    )?;
                    let ms = ts.elapsed().as_secs_f64() * 1e3;
                    for (k2, (q0, q1, row)) in [(p0, e, ra), (e, e2, rb)].into_iter().enumerate() {
                        if rank == 0 {
                            std::fs::write(out.join(format!("pfc_{pid}_c{}.f32", k + k2)), &row)?;
                            println!(
                                "PFC {pid} chunk {} pos0 {q0} rows {} host_ms {:.2} kernel_ms 0.00 \
                                 launches {} pair",
                                k + k2,
                                q1 - q0,
                                ms / 2.0,
                                (c.k.launches - l0) / 2
                            );
                        }
                        chunks.push(json!({"chunk": k + k2, "pos0": q0, "rows": q1 - q0,
                                           "host_ms": ms / 2.0, "pair": true, "ops": []}));
                    }
                    p0 = e2;
                    k += 2;
                    continue;
                }
                if c.fuse & FUSE_WV != 0 && e < n0 {
                    c.wv_n[1] += 1;
                }
                if f.ink_op_timing {
                    c.time_begin();
                }
                let ts = Instant::now();
                let l0 = c.k.launches;
                if pfk > 0 {
                    println!(
                        "PFKT rank{rank} start {:.3}",
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0.0, |d| d.as_secs_f64())
                    );
                }
                let lastrow = pass(
                    &mut c,
                    &fwd,
                    &pk,
                    Some(&cache),
                    &p_ids[p0..e],
                    if pfk > 0 { 0 } else { (e - p0 - 1) as u64 },
                )?;
                let ms = ts.elapsed().as_secs_f64() * 1e3;
                if rank == 0 && pfk > 0 {
                    let rr = if pfk_ref.is_empty() {
                        &[][..]
                    } else {
                        &pfk_ref[p0 * PFK_REF..e * PFK_REF]
                    };
                    pfk_out.extend(pfk_rows(&lastrow, pfk, rr));
                    // the chunk's last row (the head over every row: the M = rows class)
                    std::fs::write(
                        out.join(format!("pfc_{pid}_c{k}.f32")),
                        &lastrow[(e - p0 - 1) * VOCAB * 4..],
                    )?;
                } else if rank == 0 {
                    // every chunk's last logits row (the arms' byte compare)
                    std::fs::write(out.join(format!("pfc_{pid}_c{k}.f32")), &lastrow)?;
                }
                let ops = if f.ink_op_timing {
                    c.time_end()?
                } else {
                    Vec::new()
                };
                let ksum: f32 = ops.iter().map(|o| o.2).sum();
                if rank == 0 {
                    println!(
                        "PFC {pid} chunk {k} pos0 {p0} rows {} host_ms {ms:.2} kernel_ms {ksum:.2} \
                         launches {}",
                        e - p0,
                        c.k.launches - l0
                    );
                }
                let v: Vec<Value> = ops.iter().map(|(s, g, ms)| json!([s, g, ms])).collect();
                chunks.push(
                    json!({"chunk": k, "pos0": p0, "rows": e - p0, "host_ms": ms,
                                   "ops": v}),
                );
                p0 = e;
                k += 1;
            }
            let tot = tall.elapsed().as_secs_f64() * 1e3;
            c.pfk_head = false;
            if rank == 0 && pfk > 0 {
                std::fs::write(out.join(format!("pfk_{pid}.bin")), &pfk_out)?;
                println!(
                    "PFK {pid} rows {n0} k {pfk} ref {} record {} words",
                    !pfk_ref.is_empty(),
                    2 + 2 * pfk + if pfk_ref.is_empty() { 0 } else { PFK_REF }
                );
            }
            std::fs::write(
                out.join(format!("pfcensus_{pid}_rank{rank}.json")),
                serde_json::to_string(&json!({"prompt_rows": n0, "chunk": ch,
                                              "total_ms": tot, "chunks": chunks}))?,
            )?;
            if rank == 0 {
                println!("PFC {pid} total rows {n0} chunk {ch} {tot:.1} ms");
            }
            drop(cache);
            c.hip.sync_stream(&c.stream)?;
            ensure!(
                c.keep.len() == keep1,
                "pfc {pid}: {} allocations past the prompt's caches; not freed",
                c.keep.len() - keep1
            );
            c.keep.truncate(keep0);
            continue;
        }
        let gen = ids_of(&meta["generated_ids"]);
        let n0 = p_ids.len();
        let nrow = npy_rows(&rf.join(pid).join("gen_top_ids.npy"))?.min(gen.len());
        let mut feed = p_ids.clone();
        feed.extend_from_slice(&gen[..nrow]);
        let l0 = c.k.launches;
        // INK15: `--ink-op-timing` on a tf run times every launch of each prompt's prefill pass
        // (the prefill price census, `tools/capture/ink15/pcensus.py`)
        let timed = f.ink_op_timing && mode == "tf";
        if timed {
            c.hip.sync_stream(&c.stream)?;
            c.time_begin();
        }
        let ts = Instant::now();
        let tf = pass(&mut c, &fw, &pk, None, &feed, n0 as u64 - 1)?;
        let ms = ts.elapsed().as_secs_f64() * 1e3;
        if timed {
            let ops = c.time_end()?;
            let v: Vec<Value> = ops.iter().map(|(s, g, ms)| json!([s, g, ms])).collect();
            std::fs::write(
                out.join(format!("poptime_{pid}_rank{rank}.json")),
                serde_json::to_string(&v)?,
            )?;
        }
        if rank == 0 {
            std::fs::write(out.join(format!("{pid}.{tag}.tf.f32")), &tf)?;
            println!(
                "TF {tag} {pid}: n {n0} rows {} first {} launches/rank {} {ms:.0} ms (two cards) \
                 iu8 {:?} p29 {:?}",
                tf.len() / (VOCAB * 4),
                argmax(&f32s(&tf[..VOCAB * 4])),
                c.k.launches - l0,
                c.i8_n,
                c.p29_n
            );
        }
        if mode == "long" {
            // ---- INK9 task 3: chunk continuation (prefill at pos0 > 0) through the per-visit
            // caches with the local rings: the prompt in `--ink-chunk`-row chunks, then the
            // oracle's tokens fed one a step (eager) == the one-pass teacher-forced rows, bytes
            let cache = Cache::new(&mut c, &w, &fw.sched, f.ink_cache_ctx, f.ink_local_ring, 1)?;
            let mut fwd = Forward {
                pos0: 0,
                graph: false,
                sched: fw.sched.clone(),
                ..fw
            };
            let ch = usize::try_from(f.ink_chunk)?;
            let mut rows = Vec::new();
            let mut p0 = 0;
            let mut chunks = 0;
            while p0 < n0 {
                let e = (p0 + ch).min(n0);
                fwd.pos0 = p0 as u64;
                let r = pass(
                    &mut c,
                    &fwd,
                    &pk,
                    Some(&cache),
                    &p_ids[p0..e],
                    (e - p0 - 1) as u64,
                )?;
                if e == n0 {
                    rows = r;
                }
                p0 = e;
                chunks += 1;
            }
            for i in 0..nrow {
                fwd.pos0 = (n0 + i) as u64;
                c.write(emb_in, &pk.embed_rows(&[gen[i]])?)?;
                c.reset(Reg::Pass)?;
                let (lg, _) = fwd.run(&mut c, Some(&cache), emb_in, 1, 0)?;
                c.hip.sync_stream(&c.stream)?;
                if rank == 0 {
                    rows.extend(c.read(lg, VOCAB * 4)?);
                }
            }
            if rank == 0 {
                let n = rows.len() / (VOCAB * 4);
                let eq = (0..n)
                    .filter(|&i| {
                        rows[i * VOCAB * 4..(i + 1) * VOCAB * 4]
                            == tf[i * VOCAB * 4..(i + 1) * VOCAB * 4]
                    })
                    .count();
                let ring = cache.ring_pages * PAGE;
                std::fs::write(out.join(format!("{pid}.{tag}l{ring}.tf.f32")), &rows)?;
                let good = eq == n && n == nrow + 1;
                ok &= good;
                let r = json!({"prompt_rows": n0, "chunk": ch, "chunks": chunks,
                               "local_ring_rows": ring, "rows": n, "equal_to_one_pass": eq,
                               "pass": good});
                println!("LONG {tag} {pid} {r}");
                rep.insert((*pid).to_string(), r);
            }
            continue;
        }
        if mode != "decode" {
            continue;
        }
        // ---- INK8 task 1: the two-card decode on the rank-local per-visit cache, fed the
        // ORACLE's tokens (teacher-forced decode: every row comparable to run1's gen rows)
        let steps = nrow;
        if steps < 2 {
            println!("DEC {tag} {pid}: skipped ({steps} oracle decode rows)");
            continue;
        }
        let mut fwd = Forward {
            pos0: 0,
            graph: false,
            sched: fw.sched.clone(),
            ..fw
        };
        let cache = cache.as_ref().context("cache")?;
        let cg = cg.as_ref().context("cache")?;
        let mut drows = pass(&mut c, &fwd, &pk, Some(cache), &p_ids, n0 as u64 - 1)?;
        let mut t_eager = Vec::new();
        let l1 = c.k.launches;
        for i in 0..steps {
            fwd.pos0 = (n0 + i) as u64;
            c.write(emb_in, &pk.embed_rows(&[gen[i]])?)?;
            let timed = f.ink_op_timing && i == steps / 2;
            if timed {
                c.hip.sync_stream(&c.stream)?;
                c.time_begin();
            }
            let ts = Instant::now();
            c.reset(Reg::Pass)?;
            let (lg, ld) = fwd.run(&mut c, Some(cache), emb_in, 1, 0)?;
            c.hip.sync_stream(&c.stream)?;
            t_eager.push(ts.elapsed().as_secs_f64() * 1e3);
            if timed {
                let ops = c.time_end()?;
                let tot: f32 = ops.iter().map(|o| o.2).sum();
                println!(
                    "OPT {tag} {pid} rank{rank}: step {i} pos {} launches {} sum of kernel ms {tot:.3}",
                    n0 + i,
                    ops.len()
                );
                let v: Vec<Value> = ops.iter().map(|(s, g, ms)| json!([s, g, ms])).collect();
                std::fs::write(
                    out.join(format!("optime_{pid}_rank{rank}.json")),
                    serde_json::to_string(&v)?,
                )?;
            }
            if rank == 0 {
                let _ = ld;
                drows.extend(c.read(lg, VOCAB * 4)?);
            }
        }
        let lps = (c.k.launches - l1) / steps as u64;
        // A: decode == the two-card teacher-forced rows (bytes; every body is row-local and the
        // reduce elementwise)
        let a_eq = if rank == 0 {
            (0..=steps)
                .filter(|&i| {
                    drows[i * VOCAB * 4..(i + 1) * VOCAB * 4]
                        == tf[i * VOCAB * 4..(i + 1) * VOCAB * 4]
                })
                .count()
        } else {
            0
        };
        if rank == 0 {
            std::fs::write(out.join(format!("{pid}.{tag}d.tf.f32")), &drows)?;
        }
        // B: one captured step a rank, replayed (static inputs: the embedding row + the position
        // word); the reduces' handshake replays on the card
        fwd.pos0 = 0;
        pass(&mut c, &fwd, &pk, Some(cg), &p_ids, n0 as u64 - 1)?;
        c.hip.sync_stream(&c.stream)?;
        fwd.pos0 = n0 as u64;
        fwd.graph = true;
        let mut lb = c.k.launches;
        let (g, lg_static) = l2_cap(&mut c, |c| {
            lb = c.k.launches;
            c.hip
                .begin_capture(&c.stream, StreamCaptureMode::ThreadLocal)?;
            c.reset(Reg::Pass)?;
            let cap = fwd.run(c, Some(cg), emb_in, 1, 0);
            let g = c.hip.end_capture(&c.stream)?;
            let (lg_static, _) = cap?;
            Ok((g, lg_static))
        })?;
        fwd.graph = false;
        let nodes = c.hip.graph_node_count(&g)?;
        let exec = c.hip.instantiate(&g)?;
        let cap_launches = c.k.launches - lb;
        let mut t_graph = Vec::new();
        let mut b_eq = 0;
        for i in 0..steps {
            c.write(emb_in, &pk.embed_rows(&[gen[i]])?)?;
            c.write(cg.rpos_dec, &((n0 + i) as i32).to_le_bytes())?;
            c.hip.sync_stream(&c.stream)?;
            let ts = Instant::now();
            c.hip.graph_launch(&exec, &c.stream)?;
            c.hip.sync_stream(&c.stream)?;
            t_graph.push(ts.elapsed().as_secs_f64() * 1e3);
            if rank == 0
                && c.read(lg_static, VOCAB * 4)?[..]
                    == drows[(i + 1) * VOCAB * 4..(i + 2) * VOCAB * 4]
            {
                b_eq += 1;
            }
        }
        // control B: one more replay at the STALE position word
        c.write(emb_in, &pk.embed_rows(&[gen[steps - 1]])?)?;
        c.hip.graph_launch(&exec, &c.stream)?;
        c.hip.sync_stream(&c.stream)?;
        let ctl_b = rank == 0
            && c.read(lg_static, VOCAB * 4)?[..]
                == drows[steps * VOCAB * 4..(steps + 1) * VOCAB * 4];
        drop(exec);
        drop(g);
        t_eager.sort_by(f64::total_cmp);
        t_graph.sort_by(f64::total_cmp);
        if rank == 0 {
            let good = a_eq == steps + 1 && b_eq == steps && !ctl_b;
            ok &= good;
            let r = json!({"steps": steps, "A_dec_eq_tf": a_eq, "B_replay_eq_eager": b_eq,
                           "B_ctl_stale_pos_equal": ctl_b, "launches_per_step": lps,
                           "capture_launches": cap_launches, "nodes": nodes,
                           "eager_ms_p50": t_eager[t_eager.len() / 2],
                           "graph_ms_p50": t_graph[t_graph.len() / 2], "pass": good});
            println!("DEC {tag} {pid} {r}");
            rep.insert((*pid).to_string(), r);
        }
    }
    if rank == 0 {
        std::fs::write(
            out.join(format!("ink8_{mode}_{tag}.json")),
            serde_json::to_string_pretty(&Value::Object(rep))?,
        )?;
        if mode == "decode" {
            println!("INK8 DECODE {tag} {}", if ok { "PASS" } else { "FAIL" });
        }
        if mode == "long" {
            println!("INK9 LONG {tag} {}", if ok { "PASS" } else { "FAIL" });
        }
    }
    println!(
        "INK8 {tag} rank{rank} done in {:.1} s, {} launches",
        t0.elapsed().as_secs_f64(),
        c.k.launches
    );
    p60_line(&c, f, "harness", rank)?;
    num_line(&c, f, "harness", rank);
    let diag = c.fuse_diag()?;
    println!(
        "INK10 {tag} rank{rank}: fuse {} ({:#x}), push-spin timeouts {diag}",
        f.ink_fuse, c.fuse
    );
    if c.p36 != 0 {
        println!(
            "INK36 {tag} rank{rank}: p36 {:?} ({:#x}, xw {}): ov chunks {} / hg chunks {} / \
             lazy memsets {} / ov stand-downs {}, visit high {} MiB",
            f.ink36,
            c.p36,
            c.p36_xw,
            c.p36_n[0],
            c.p36_n[1],
            c.p36_n[2],
            c.p36_n[3],
            c.visit_high >> 20
        );
    }
    if c.p40 != 0 {
        println!(
            "CONS40 {tag} rank{rank}: p40 {:?} ({:#x}, fam {}): wm128 launches {} / undezeroed takes {}",
            f.ink40, c.p40, c.p40_fam, c.p40_n, c.p40_zd
        );
    }
    p55_line(&c, f, tag, rank);
    p58_line(&c, f, tag, rank);
    p61_line(&c, f, tag, rank);
    p62_line(&c, f, tag, rank)?;
    if c.p49 != P49_OFF {
        println!(
            "INK49 {tag} rank{rank}: p49 {:?} ({:?}): split launches target {} / drafter {}; INK54 row-shared verify {}",
            f.ink49, c.p49, c.p49_n[0], c.p49_n[1], c.p54_n
        );
    }
    if c.p54 != P54::default() {
        println!(
            "INK54 {tag} rank{rank}: p54 {:?} ({:?}): wake launches {}",
            f.ink54, c.p54, c.wake_n
        );
    }
    l1_line(&c, tag, rank);
    gv_line(&c, tag, rank);
    g2_line(&c, tag, rank);
    mg_line(&c, tag, rank);
    fr_line(&c, tag, rank);
    dw_line(&c, tag, rank);
    l2_line(&c, tag, rank);
    ok &= diag == 0;
    drop(fw);
    drop(peer);
    drop(c);
    drop(ps);
    drop(hip);
    ensure!(ok, "INK8 two-card decode gate FAILED");
    Ok(())
}

/// INK12 tasks 2-4: the drafter (rank 0) + the verify chunk (INK9's chain, both ranks) + the
/// conv rollback, greedy, per prompt: the committed tokens must equal the NON-MTP greedy tokens of
/// `--ink-mtp-ref` (the `taps` run's, decode == tf) -- the byte law (a chunk's rows == the decode
/// rows); `--ink-mtp-control nocommit` skips the rollback and must differ. Round 0's k drafter
/// logits rows are dumped for the oracle gate (`dspark_ref.py rows`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn mtp_gate(
    c: &mut Card<'_, '_>,
    fw: &Forward<'_>,
    pk: &PackReader,
    w: &Weights,
    f: &InkFlags,
    pack: &Pack,
    rf: &Path,
    out: &Path,
    only: &[&str],
    rank: u32,
) -> anyhow::Result<()> {
    let pr = fw.peer.context("mtp: the two-card process")?;
    let k = f.ink_mtp_k;
    let n_tok = f.ink_mtp_tokens as usize;
    let mref = f.ink_mtp_ref.as_ref().context("--ink-mtp-ref <taps dir>")?;
    // INK13: the rollback controls -- `nocommit` (no rollback), `shift` (the rollback one row
    // off: keep + 1, or keep - 1 at a full accept), `zero` (every logged state zeroed); each must
    // DIFFER from the reference
    let ctl = f.ink_mtp_control.as_str();
    ensure!(
        matches!(ctl, "" | "none" | "nocommit" | "shift" | "zero"),
        "--ink-mtp-control {ctl:?}: none | nocommit | shift | zero"
    );
    let nocommit = !matches!(ctl, "" | "none");
    let graph = f.ink_mtp_graph;
    ensure!(
        graph || matches!(ctl, "" | "none" | "nocommit"),
        "--ink-mtp-control {ctl} needs --ink-mtp-graph"
    );
    let emb_v = c.alloc_zero(8 * D * 4)?;
    let zeros = c.alloc_zero(3 * D * 4)?;
    let mut vgs: BTreeMap<u64, draft::VGraph> = BTreeMap::new();
    let cache = Cache::new(c, w, &fw.sched, f.ink_cache_ctx, f.ink_local_ring, 1)?;
    // INK33 (`--ink-mtp-gate`): the confidence-gated depth (graph form; drafts at k, verifies the
    // confident prefix; every round's p1s recorded in the json)
    // INK34: the harness reads the serve default `auto` as off (the gate needs --ink-mtp-graph)
    let gate = serve::mtp_gate(if f.ink_mtp_gate == "auto" {
        ""
    } else {
        &f.ink_mtp_gate
    })?;
    ensure!(
        gate.is_none() || graph,
        "--ink-mtp-gate needs --ink-mtp-graph"
    );
    let mut dr = if rank == 0 {
        let mut o = draft::DraftOpt::of(f.draft_vocab(), &f.ink_draft_gemv, f.draft_layers())?
            .with_mm(&f.ink_draft_mm)?;
        o.conf = gate.is_some();
        o.ks = ink49_bits(&f.ink49)?;
        o.df2 = f.dflash2()?;
        Some(draft::Drafter::load(
            c,
            pk,
            &pack.blobs.join("draft"),
            &w.head[0],
            f.ink_cache_ctx,
            1024,
            &o,
        )?)
    } else {
        None
    };
    let hcap = 3 * (3 + 8) * D * 4 * 48 * 2;
    c.hist_spare = Some(draft::Hist {
        buf: c.alloc_zero(hcap)?,
        cap: hcap,
        tab: c.alloc_zero(3 * 8 * 512)?,
        ..Default::default()
    });
    let send = |v: &[u32]| -> anyhow::Result<()> {
        pr.rows_tx
            .send(v.iter().flat_map(|x| x.to_le_bytes()).collect())
            .context("peer gone")
    };
    let recv = || -> anyhow::Result<Vec<u32>> {
        let b = pr.rows_rx.recv().context("peer gone")?;
        Ok(b.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };
    let mut rep = serde_json::Map::new();
    let mut ok = true;
    let (mut t_draft, mut t_ver, mut t_post, mut rounds_all, mut toks_all) =
        (0f64, 0f64, 0f64, 0usize, 0usize);
    let (mut ndiff, mut nprompts) = (0usize, 0usize);
    for pid in only {
        let meta: Value =
            serde_json::from_str(&std::fs::read_to_string(rf.join(pid).join("meta.json"))?)?;
        let p_ids = ids_of(&meta["token_ids"]);
        let n0 = p_ids.len();
        // the reference: a `taps` run's dir (TP=1 greedy) or a `--ink-mtp-k 0` run's json (the
        // two-card non-MTP greedy: one row a step, the served decode form)
        let want = if mref.is_file() {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(mref)?)?;
            ids_of(&v[*pid]["got"])
        } else {
            let tj: Value = serde_json::from_str(&std::fs::read_to_string(
                mref.join(format!("{pid}.taps.json")),
            )?)?;
            ids_of(&tj["gen"])
        };
        let mut fwd = Forward {
            pos0: 0,
            graph: false,
            sched: fw.sched.clone(),
            ..*fw
        };
        if let Some(d) = dr.as_mut() {
            d.nctx = 0;
            c.tapdev = Some((d.taps, d.tcap * D * 4));
        }
        let last = pass(c, &fwd, pk, Some(&cache), &p_ids, n0 as u64 - 1)?;
        c.tapdev = None;
        let mut tok = if rank == 0 {
            let t = argmax(&f32s(&last[last.len() - VOCAB * 4..]));
            send(&[t])?;
            dr.as_mut().context("dr")?.append(c, n0 as u64, 0)?;
            t
        } else {
            recv()?[0]
        };
        let mut got = vec![tok];
        let mut p = n0 as u64;
        let mut accs = Vec::new();
        let mut r0 = Vec::new();
        let mut vsha: Vec<String> = Vec::new();
        let mut gp1: Vec<Value> = Vec::new();
        while got.len() < n_tok && tok != 200_006 {
            let kk = k.min((f.ink_cache_ctx - p - 8).min(7));
            let ts = Instant::now();
            let feed: Vec<u32> = if kk == 0 {
                vec![tok]
            } else if rank == 0 {
                let d = dr.as_mut().context("dr")?;
                if accs.is_empty() {
                    // the oracle gate's input: this card's own taps of the prompt rows
                    let mut tp = Vec::new();
                    for i in 0..4 {
                        tp.extend(c.read(d.taps + i * d.tcap * D * 4, n0 * D as usize * 4)?);
                    }
                    std::fs::write(out.join(format!("{pid}.taps.f32")), &tp)?;
                    std::fs::write(
                        out.join(format!("{pid}.taps.json")),
                        serde_json::to_string(&json!({"prompt": p_ids, "gen": [tok], "rows": n0}))?,
                    )?;
                }
                if f.ink_op_timing && graph && rounds_all == 4 {
                    // INK18: the drafter census -- one eager round with per-launch event pairs
                    // (`poptime_draft_k<k>_rank0.json`), then the captured round alone (device
                    // p50 of 24 replays) and its prep (host: embed row + norm + the blocking write)
                    d.issue(c, pk, tok, kk)?;
                    d.drafts(c, kk)?;
                    c.hip.sync_stream(&c.stream)?;
                    c.time_begin();
                    d.body(c, kk, false)?;
                    let ops = c.time_end()?;
                    let v: Vec<Value> = ops.iter().map(|(s, g, ms)| json!([s, g, ms])).collect();
                    std::fs::write(
                        out.join(format!("poptime_draft_k{kk}_rank0.json")),
                        serde_json::to_string(&v)?,
                    )?;
                    let (mut tg, mut tp) = (Vec::new(), Vec::new());
                    for _ in 0..24 {
                        let ts = Instant::now();
                        d.prep(c, pk, tok, kk)?;
                        tp.push(ts.elapsed().as_secs_f64() * 1e3);
                        let ts = Instant::now();
                        d.issue(c, pk, tok, kk)?;
                        c.hip.sync_stream(&c.stream)?;
                        tg.push(ts.elapsed().as_secs_f64() * 1e3);
                    }
                    tg.sort_by(f64::total_cmp);
                    tp.sort_by(f64::total_cmp);
                    println!(
                        "DPRICE k {kk}: eager kernel sum {:.3} ms ({} launches); issue + sync p50 {:.3} ms (p10 {:.3}); prep p50 {:.3} ms ({:?})",
                        ops.iter().map(|o| f64::from(o.2)).sum::<f64>(),
                        ops.len(),
                        tg[12],
                        tg[2],
                        tp[12],
                        d.opt
                    );
                }
                let dd = if let (true, Some((prod, tau, dmin, _))) = (graph, gate) {
                    d.issue(c, pk, tok, kk)?;
                    let (mut dd, p1) = d.drafts_conf(c, kk)?;
                    let g = serve::gated_depth(&p1, prod, tau, dmin.min(kk));
                    dd.truncate(g as usize);
                    gp1.push(json!([p1, g]));
                    dd
                } else if graph {
                    d.issue(c, pk, tok, kk)?;
                    d.drafts(c, kk)?
                } else {
                    let (dd, lg) = d.draft(c, pk, tok, kk, accs.is_empty())?;
                    if accs.is_empty() {
                        r0 = lg;
                    }
                    dd
                };
                let mut fd = vec![tok];
                fd.extend_from_slice(&dd);
                send(&fd)?;
                fd
            } else {
                recv()?
            };
            let td = ts.elapsed().as_secs_f64() * 1e3;
            let ts = Instant::now();
            let t = feed.len() as u64;
            let rows = if graph && t > 1 {
                if let std::collections::btree_map::Entry::Vacant(slot_e) = vgs.entry(t) {
                    let taps = dr.as_ref().map(|d| (d.taps, d.tcap * D * 4));
                    let vg = capture_verify(c, &fwd, &cache, emb_v, t, 0, taps)?;
                    if rank == 0 {
                        println!(
                            "INK13 verify graph T {t}: {} launches, {} nodes, {} convs logged",
                            vg.launches, vg.nodes, vg.n
                        );
                    }
                    slot_e.insert(vg);
                }
                let vg = &vgs[&t];
                replay_verify(c, pk, &cache, emb_v, vg, &feed, p, 0)?;
                let mut out = Vec::new();
                if rank == 0 {
                    for a in 0..t {
                        out.extend(c.read(vg.lg + a * vg.ld * 4, VOCAB * 4)?);
                    }
                }
                out
            } else {
                ensure!(!graph, "a one-row verify in the graph harness (k 0)");
                c.hist = c.hist_spare.take();
                if let Some(d) = dr.as_ref() {
                    c.tapdev = Some((d.taps, d.tcap * D * 4));
                }
                fwd.pos0 = p;
                let rows = pass(c, &fwd, pk, Some(&cache), &feed, 0)?;
                c.tapdev = None;
                rows
            };
            if rank == 0 {
                use sha2::Digest;
                let hx = sha2::Sha256::digest(&rows);
                vsha.push(
                    hx[..8]
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect::<String>(),
                );
            }
            let tv = ts.elapsed().as_secs_f64() * 1e3;
            let ts = Instant::now();
            let (keep, newt) = if rank == 0 {
                let mut a = 0;
                let mut newt = Vec::new();
                loop {
                    let t = argmax(&f32s(&rows[a * VOCAB * 4..(a + 1) * VOCAB * 4]));
                    newt.push(t);
                    if a < feed.len() - 1 && t == feed[a + 1] && t != 200_006 {
                        a += 1;
                    } else {
                        break;
                    }
                }
                let keep = a + 1;
                let mut m = vec![keep as u32];
                m.extend_from_slice(&newt);
                send(&m)?;
                (keep, newt)
            } else {
                let m = recv()?;
                (m[0] as usize, m[1..].to_vec())
            };
            if graph && t > 1 {
                let vg = &vgs[&t];
                match ctl {
                    "nocommit" => {}
                    "shift" => c.commit_tab(
                        vg,
                        if keep < t as usize {
                            keep + 1
                        } else {
                            keep - 1
                        } as u64,
                    )?,
                    "zero" => c.commit_zero(vg, zeros)?,
                    _ => c.commit_tab(vg, keep as u64)?,
                }
            } else if nocommit {
                let mut h = c.hist.take().context("hist")?;
                h.off = 0;
                h.entries.clear();
                h.max_w = 0;
                c.hist_spare = Some(h);
            } else {
                c.commit(keep as u64)?;
            }
            if let Some(d) = dr.as_mut() {
                d.append(c, keep as u64, p)?;
            }
            c.hip.sync_stream(&c.stream)?;
            let tp = ts.elapsed().as_secs_f64() * 1e3;
            accs.push(keep - 1);
            t_draft += td;
            t_ver += tv;
            t_post += tp;
            rounds_all += 1;
            toks_all += newt.len();
            tok = *newt.last().context("walk")?;
            got.extend_from_slice(&newt);
            p += keep as u64;
        }
        got.truncate(n_tok);
        let m = got.len().min(want.len());
        let same = (0..m).take_while(|&i| got[i] == want[i]).count();
        let good = same == m;
        if nocommit {
            ndiff += usize::from(!good);
        } else {
            ok &= good || rank == 1;
        }
        nprompts += 1;
        if rank == 0 {
            if !r0.is_empty() {
                std::fs::write(out.join(format!("{pid}.r0.draft.f32")), &r0)?;
            }
            let mean = accs.iter().sum::<usize>() as f64 / accs.len().max(1) as f64;
            let r = json!({"tokens": got.len(), "equal_prefix": same, "compared": m, "rounds": accs.len(),
                           "accepted_mean": mean, "accs": accs, "got": got, "pass": good, "vsha": vsha,
                           "gate_p1": gp1});
            println!("MTP {pid}: k {k} tokens {} rounds {} accepted/verify {mean:.2} equal prefix {same}/{m} {}",
                     got.len(), accs.len(), if good { "EQUAL" } else { "DIFFER" });
            rep.insert((*pid).to_string(), r);
        }
    }
    if nocommit && rank == 0 {
        // a control passes when it changes the output on a MAJORITY of the prompts
        ok = 2 * ndiff > nprompts;
        println!("INK13 MTP control {ctl}: output differs on {ndiff}/{nprompts} prompts");
    }
    if rank == 0 {
        let n = rounds_all.max(1) as f64;
        let msg = format!(
            "MTPTIME k {k}: rounds {rounds_all} tokens {toks_all} ({:.3}/round) draft {:.2} verify {:.2} post {:.2} ms a round -> {:.2} ms a token (host clock, {})",
            toks_all as f64 / n, t_draft / n, t_ver / n, t_post / n, (t_draft + t_ver + t_post) / toks_all.max(1) as f64,
            if graph { "graph" } else { "eager" }
        );
        println!("{msg}");
        rep.insert("time".into(), json!(msg));
        std::fs::write(
            out.join(format!(
                "mtp_k{k}{}{}.json",
                if graph { "_graph" } else { "" },
                if nocommit {
                    format!("_{ctl}")
                } else {
                    String::new()
                }
            )),
            serde_json::to_string_pretty(&Value::Object(rep))?,
        )?;
        println!(
            "INK12 MTP {} ({})",
            if ok { "PASS" } else { "FAIL" },
            if nocommit {
                "a rollback control: must differ"
            } else {
                "byte law"
            }
        );
    }
    drop(dr);
    drop(cache);
    ensure!(ok, "INK12 mtp gate FAILED");
    Ok(())
}

/// INK13: capture a verify chunk of `t` rows of cache slot `slot` as ONE graph -- INK9's chain
/// with the rows' slot / position words as data (`Cache::rseq_v` / `rpos_v`, [`replay_verify`]),
/// every conv's stash (the rollback log; its table uploaded once: the graph's addresses never
/// move), and the drafter's taps when `taps` (rank 0). Both ranks capture in lockstep (the peer
/// offsets are exchanged on the host at capture; the reduces' handshakes are call-keyed device
/// counters, so a replay needs no host step).
fn capture_verify(
    c: &mut Card<'_, '_>,
    fw: &Forward<'_>,
    cache: &Cache,
    emb: u64,
    t: u64,
    slot: u64,
    taps: Option<(u64, u64)>,
) -> anyhow::Result<draft::VGraph> {
    l2_cap(c, |c| capture_verify_once(c, fw, cache, emb, t, slot, taps))
}

fn capture_verify_once(
    c: &mut Card<'_, '_>,
    fw: &Forward<'_>,
    cache: &Cache,
    emb: u64,
    t: u64,
    slot: u64,
    taps: Option<(u64, u64)>,
) -> anyhow::Result<draft::VGraph> {
    ensure!((2..=8).contains(&t), "a verify chunk of {t} rows (2..8)");
    let fwd = Forward {
        pos0: 1,
        graph: false,
        vrow: true,
        slot,
        batch: false,
        sched: fw.sched.clone(),
        ..*fw
    };
    c.hip.sync_stream(&c.stream)?;
    let mut h = c.hist_spare.take().context("no verify history buffer")?;
    h.off = 0;
    h.entries.clear();
    h.max_w = 0;
    c.hist = Some(h);
    c.tapdev = taps;
    let l0 = c.k.launches;
    c.hip
        .begin_capture(&c.stream, StreamCaptureMode::ThreadLocal)?;
    c.reset(Reg::Pass)?;
    let r = fwd.run(c, Some(cache), emb, t, 0);
    let g = c.hip.end_capture(&c.stream)?;
    c.tapdev = None;
    let mut h = c.hist.take().context("hist")?;
    let (lg, ld) = r?;
    let launches = c.k.launches - l0;
    let n = h.entries.len() as u64 / 3;
    let ent = h.entries.clone();
    let tab: Vec<u8> = h.entries.iter().flat_map(|v| v.to_le_bytes()).collect();
    let max_w = h.max_w;
    h.off = 0;
    h.entries.clear();
    h.max_w = 0;
    c.hist_spare = Some(h);
    let tab = c.up(&tab)?;
    let e = c.hip.instantiate(&g)?;
    let nodes = c.hip.graph_node_count(&g)?;
    Ok(draft::VGraph {
        _g: g,
        e,
        lg,
        ld,
        tab,
        n,
        max_w,
        t,
        launches,
        nodes,
        ent,
    })
}

/// INK20: capture a multi-sequence verify chunk (`b` sequences x `w` chained rows) as ONE graph:
/// the rows' slot / position words are data (`Cache::rseq_m` / `rpos_m`), every conv's history
/// entry per sequence; the rollback = `ink_mv_commit` on the graph's table at the keeps in
/// `Cache::keep_m`.
fn capture_mverify(
    c: &mut Card<'_, '_>,
    fw: &Forward<'_>,
    cache: &Cache,
    emb: u64,
    b: u64,
    w: u64,
    taps: Option<(u64, u64)>,
) -> anyhow::Result<draft::VGraph> {
    l2_cap(c, |c| {
        capture_mverify_once(c, fw, cache, emb, b, w, taps, b * w)
    })
}

#[allow(clippy::too_many_arguments)]
fn capture_mverify_once(
    c: &mut Card<'_, '_>,
    fw: &Forward<'_>,
    cache: &Cache,
    emb: u64,
    b: u64,
    w: u64,
    taps: Option<(u64, u64)>,
    // INK-NSLOT: the pass's rows (b * w; a heterogeneous layout's own count, w = the stride)
    t: u64,
) -> anyhow::Result<draft::VGraph> {
    ensure!(
        (1..=8).contains(&b)
            && (2..=8).contains(&w)
            && t <= MV_ROWS
            && (t == b * w || c.mvh.is_some()),
        "a multi verify of {b} x {w} rows"
    );
    let fwd = Forward {
        pos0: 1,
        graph: false,
        vrow: false,
        mrow: w,
        slot: 0,
        batch: false,
        sched: fw.sched.clone(),
        ..*fw
    };
    c.hip.sync_stream(&c.stream)?;
    let mut h = c.hist_spare.take().context("no verify history buffer")?;
    h.off = 0;
    h.entries.clear();
    h.max_w = 0;
    c.hist = Some(h);
    c.tapdev = taps;
    let l0 = c.k.launches;
    c.hip
        .begin_capture(&c.stream, StreamCaptureMode::ThreadLocal)?;
    c.reset(Reg::Pass)?;
    let r = fwd.run(c, Some(cache), emb, t, 0);
    let g = c.hip.end_capture(&c.stream)?;
    c.tapdev = None;
    let mut h = c.hist.take().context("hist")?;
    let (lg, ld) = r?;
    let launches = c.k.launches - l0;
    let n = h.entries.len() as u64 / 3;
    let ent = h.entries.clone();
    let tab: Vec<u8> = h.entries.iter().flat_map(|v| v.to_le_bytes()).collect();
    ensure!(
        tab.len() as u64 <= 3 * 8 * 512,
        "the history table holds {n} convs"
    );
    let max_w = h.max_w;
    h.off = 0;
    h.entries.clear();
    h.max_w = 0;
    c.hist_spare = Some(h);
    let tab = c.up(&tab)?;
    let e = c.hip.instantiate(&g)?;
    let nodes = c.hip.graph_node_count(&g)?;
    Ok(draft::VGraph {
        _g: g,
        e,
        lg,
        ld,
        tab,
        n,
        max_w,
        t,
        launches,
        nodes,
        ent,
    })
}

/// INK-NSLOT: capture a HETEROGENEOUS multi verify -- `b` sequences, `t` rows in all, the longest
/// `wm` rows (the history stride); each sequence's row count / first row and every row's index
/// inside its sequence are data ([`mvh_words`] writes them with the slot / position words), so
/// one graph a (B, T) replays any split of T rows over B sequences of <= `wm` rows.
fn capture_mverify_h(
    c: &mut Card<'_, '_>,
    fw: &Forward<'_>,
    cache: &Cache,
    emb: u64,
    b: u64,
    t: u64,
    taps: Option<(u64, u64)>,
) -> anyhow::Result<draft::VGraph> {
    ensure!(
        (1..=8).contains(&b) && (b..=MV_ROWS).contains(&t),
        "a heterogeneous multi verify of {b} sequences, {t} rows"
    );
    c.mvh = Some(mvh_tables(cache, b));
    // the stride: every sequence holds <= 8 rows
    let r = l2_cap(c, |c| {
        capture_mverify_once(c, fw, cache, emb, b, 8, taps, t)
    });
    c.mvh = None;
    r
}

/// INK-NSLOT: the rows' slot / position words + the heterogeneous tables (`rows` = (slot, first
/// position, row count) a sequence) as the one `rseq_m` write (slot, position, keeps (zero), the
/// row-in-sequence words, the first rows, the counts).
fn mvh_words(rows: &[(u64, u64, u64)]) -> anyhow::Result<Vec<u8>> {
    let m = MV_ROWS as usize;
    let (mut sq, mut ps, mut rj) = (Vec::new(), Vec::new(), Vec::new());
    let (mut r0, mut ln) = (Vec::new(), Vec::new());
    let mut at = 0u64;
    for &(slot, pos, n) in rows {
        ensure!((1..=8).contains(&n), "a sequence of {n} verify rows");
        r0.extend_from_slice(&i32::try_from(at)?.to_le_bytes());
        ln.extend_from_slice(&i32::try_from(n)?.to_le_bytes());
        for j in 0..n {
            sq.extend_from_slice(&i32::try_from(slot)?.to_le_bytes());
            ps.extend_from_slice(&i32::try_from(pos + j)?.to_le_bytes());
            rj.extend_from_slice(&i32::try_from(j)?.to_le_bytes());
        }
        at += n;
    }
    ensure!(
        at <= MV_ROWS && rows.len() <= 8,
        "a multi verify past {MV_ROWS} rows"
    );
    sq.resize(4 * m, 0);
    ps.resize(4 * m, 0);
    rj.resize(4 * m, 0);
    r0.resize(32, 0);
    ln.resize(32, 0);
    let mut v = sq;
    v.extend_from_slice(&ps);
    v.extend_from_slice(&[0u8; 32]);
    v.extend_from_slice(&rj);
    v.extend_from_slice(&r0);
    v.extend_from_slice(&ln);
    Ok(v)
}

/// INK-NSLOT: roll a captured heterogeneous multi verify back to each sequence's keep
/// (`keeps[b]` in 1..=its row count).
fn commit_mverify_h(
    c: &mut Card<'_, '_>,
    cache: &Cache,
    vg: &draft::VGraph,
    b: u64,
    keeps: &[u32],
) -> anyhow::Result<()> {
    ensure!(
        keeps.len() as u64 == b && keeps.iter().all(|&k| (1..=8).contains(&k)),
        "keeps {keeps:?} of a {b}-sequence heterogeneous verify"
    );
    let kb: Vec<u8> = keeps.iter().flat_map(|k| k.to_le_bytes()).collect();
    c.write(cache.keep_m, &kb)?;
    c.commit_mh_launch(cache, mvh_tables(cache, b), vg.tab, vg.n, vg.max_w, 8)
}

/// INK20: the rows' slot / position words of a multi-sequence verify (`rows` = (slot, first
/// position) a sequence, `w` rows each) as the one `rseq_m` / `rpos_m` write.
fn mverify_words(rows: &[(u64, u64)], w: u64) -> anyhow::Result<Vec<u8>> {
    let mut sq = Vec::with_capacity(8 * MV_ROWS as usize);
    let mut ps = Vec::with_capacity(4 * MV_ROWS as usize);
    for &(slot, pos) in rows {
        for j in 0..w {
            sq.extend_from_slice(&i32::try_from(slot)?.to_le_bytes());
            ps.extend_from_slice(&i32::try_from(pos + j)?.to_le_bytes());
        }
    }
    ensure!(
        sq.len() as u64 <= 4 * MV_ROWS,
        "a multi verify past {MV_ROWS} rows"
    );
    sq.resize(4 * MV_ROWS as usize, 0);
    ps.resize(4 * MV_ROWS as usize, 0);
    sq.extend_from_slice(&ps);
    Ok(sq)
}

/// INK20: roll a captured multi verify back to each sequence's keep (one write + one launch).
fn commit_mverify(
    c: &mut Card<'_, '_>,
    cache: &Cache,
    vg: &draft::VGraph,
    w: u64,
    keeps: &[u32],
) -> anyhow::Result<()> {
    let b = vg.t / w;
    ensure!(
        keeps.len() as u64 == b && keeps.iter().all(|&k| (1..=w).contains(&u64::from(k))),
        "keeps {keeps:?} of a {b} x {w} verify"
    );
    let kb: Vec<u8> = keeps.iter().flat_map(|k| k.to_le_bytes()).collect();
    c.write(cache.keep_m, &kb)?;
    c.commit_m_launch(cache, vg.tab, vg.n, vg.max_w, b, w)
}

/// INK20 (`--ink-run mverify`): the multi-sequence verify byte law. For every `BxW` cell of
/// `--ink-mseq`: B prompts prefilled into slots 0..B-1, then rounds of a W-row verify a sequence
/// (the anchor + W - 1 drafts taken from the non-MTP greedy reference, some corrupted on a fixed
/// pattern so the keeps vary), sequence s running `--ink-mseq-rounds` - s % 4 rounds (the live
/// count walks down). Arm `single`: each sequence's verify alone (the served b1 verify form,
/// eager), the eager commit. Arm `multi`: every live sequence in ONE chunk (eager) + the
/// per-sequence commit; arm `mgraph`: the same on a captured graph a live count. Law: every row of
/// every round sha256-equal across the three arms (the walk follows the rows, so equal rows =
/// equal schedules), and the committed ids == the reference.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::needless_range_loop
)]
fn mverify_gate(
    c: &mut Card<'_, '_>,
    fw: &Forward<'_>,
    pk: &PackReader,
    w: &Weights,
    f: &InkFlags,
    rf: &Path,
    out: &Path,
    only: &[&str],
    rank: u32,
) -> anyhow::Result<()> {
    use sha2::Digest;
    let pr = fw.peer.context("mverify: the two-card process")?;
    let mref = f.ink_mtp_ref.as_ref().context("--ink-mtp-ref <k0 json>")?;
    let refj: Value = serde_json::from_str(&std::fs::read_to_string(mref)?)?;
    let send = |v: &[u32]| -> anyhow::Result<()> {
        pr.rows_tx
            .send(v.iter().flat_map(|x| x.to_le_bytes()).collect())
            .context("peer gone")
    };
    let recv = || -> anyhow::Result<Vec<u32>> {
        let b = pr.rows_rx.recv().context("peer gone")?;
        Ok(b.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };
    // the greedy walk a sequence on rank 0 (keep, committed ids), exchanged with rank 1
    let walk_x = |rows: &[Vec<u8>], feeds: &[Vec<u32>]| -> anyhow::Result<Vec<(u32, Vec<u32>)>> {
        if rank == 0 {
            let mut v = Vec::new();
            for (b, fd) in feeds.iter().enumerate() {
                let mut a = 0;
                let mut newt = Vec::new();
                loop {
                    let t = argmax(&f32s(&rows[b][a * VOCAB * 4..(a + 1) * VOCAB * 4]));
                    newt.push(t);
                    if a + 1 < fd.len() && t == fd[a + 1] {
                        a += 1;
                    } else {
                        break;
                    }
                }
                v.push(((a + 1) as u32, newt));
            }
            let mut m = Vec::new();
            for (k, nt) in &v {
                m.push(*k);
                m.push(nt.len() as u32);
                m.extend_from_slice(nt);
            }
            send(&m)?;
            Ok(v)
        } else {
            let m = recv()?;
            let mut v = Vec::new();
            let mut i = 0;
            while i < m.len() {
                let n = m[i + 1] as usize;
                v.push((m[i], m[i + 2..i + 2 + n].to_vec()));
                i += 2 + n;
            }
            Ok(v)
        }
    };
    let hcap = 3 * (3 + 8) * D * 4 * 48 * 2 * 6;
    c.hist_spare = Some(draft::Hist {
        buf: c.alloc_zero(hcap)?,
        cap: hcap,
        tab: c.alloc_zero(3 * 8 * 512)?,
        ..Default::default()
    });
    let emb_m = c.alloc_zero(MV_ROWS * D * 4)?;
    let mut rep = serde_json::Map::new();
    let mut ok = true;
    for cell in f.ink_mseq.split(',').filter(|s| !s.is_empty()) {
        let (bs, ws) = cell.split_once('x').context("--ink-mseq BxW")?;
        let (nb, vw): (usize, u64) = (bs.parse()?, ws.parse()?);
        ensure!(
            (2..=8).contains(&nb)
                && (2..=8).contains(&vw)
                && nb as u64 * vw <= MV_ROWS
                && nb <= only.len(),
            "--ink-mseq {cell}: 2..8 sequences (<= --ink-only) x 2..8 rows (<= 32 rows)"
        );
        let mut seqs: Vec<(String, Vec<u32>, Vec<u32>)> = Vec::new();
        for pid in &only[..nb] {
            let meta: Value =
                serde_json::from_str(&std::fs::read_to_string(rf.join(pid).join("meta.json"))?)?;
            seqs.push((
                (*pid).to_string(),
                ids_of(&meta["token_ids"]),
                ids_of(&refj[*pid]["got"]),
            ));
        }
        let rounds = |s: usize| f.ink_mseq_rounds as usize - s % 4;
        // per arm: [seq][round] -> (row sha256 prefixes, keep); committed ids per seq
        let mut res: BTreeMap<&str, (Vec<Vec<(Vec<String>, u32)>>, Vec<Vec<u32>>)> =
            BTreeMap::new();
        let mut tms: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut mv_timed = std::collections::BTreeSet::new();
        for arm in ["single", "multi", "mgraph"] {
            let cache = Cache::new(
                c,
                w,
                &fw.sched,
                f.ink_cache_ctx,
                f.ink_local_ring,
                nb as u64,
            )?;
            let mut toks: Vec<u32> = Vec::new();
            let mut pos: Vec<u64> = Vec::new();
            for (s, (_, p_ids, _)) in seqs.iter().enumerate() {
                let fwd = Forward {
                    pos0: 0,
                    graph: false,
                    slot: s as u64,
                    batch: false,
                    sched: fw.sched.clone(),
                    ..*fw
                };
                let last = pass(c, &fwd, pk, Some(&cache), p_ids, p_ids.len() as u64 - 1)?;
                let t = if rank == 0 {
                    let t = argmax(&f32s(&last[last.len() - VOCAB * 4..]));
                    send(&[t])?;
                    t
                } else {
                    recv()?[0]
                };
                toks.push(t);
                pos.push(p_ids.len() as u64);
            }
            let mut got: Vec<Vec<u32>> = toks.iter().map(|&t| vec![t]).collect();
            let mut log: Vec<Vec<(Vec<String>, u32)>> = vec![Vec::new(); nb];
            let mut vgs: BTreeMap<u64, draft::VGraph> = BTreeMap::new();
            let maxr = (0..nb).map(rounds).max().unwrap_or(0);
            for r in 0..maxr {
                let live: Vec<usize> = (0..nb).filter(|&s| r < rounds(s)).collect();
                // the feeds: the anchor + W - 1 drafts (the reference, corrupted on a pattern)
                let feeds: Vec<Vec<u32>> = live
                    .iter()
                    .map(|&s| {
                        let g = &got[s];
                        let want = &seqs[s].2;
                        let mut fd = vec![*g.last().unwrap_or(&0)];
                        for i in 1..vw as usize {
                            let mut d = want.get(g.len() - 1 + i).copied().unwrap_or(13);
                            if (r + s) % 3 == 1 && i + 1 == vw as usize
                                || (r + s) % 5 == 2 && i == 1
                            {
                                d = (d + 1) % VOCAB as u32;
                            }
                            fd.push(d);
                        }
                        fd
                    })
                    .collect();
                // the rows, one Vec of VOCAB f32 rows a live sequence (rank 0)
                let mut rows: Vec<Vec<u8>> = vec![Vec::new(); live.len()];
                let mut single_kn: Vec<(u32, Vec<u32>)> = Vec::new();
                let mut tdev = 0f64;
                let ts = Instant::now();
                if arm == "single" {
                    for (b, &s) in live.iter().enumerate() {
                        let fwd = Forward {
                            pos0: pos[s],
                            graph: false,
                            slot: s as u64,
                            batch: false,
                            sched: fw.sched.clone(),
                            ..*fw
                        };
                        c.hist = c.hist_spare.take();
                        rows[b] = pass(c, &fwd, pk, Some(&cache), &feeds[b], 0)?;
                        let kn = walk_x(&rows[b..=b], &feeds[b..=b])?;
                        c.commit(u64::from(kn[0].0))?;
                        single_kn.extend(kn);
                    }
                } else {
                    let all: Vec<u32> = feeds.concat();
                    let t = all.len() as u64;
                    let words = mverify_words(
                        &live.iter().map(|&s| (s as u64, pos[s])).collect::<Vec<_>>(),
                        vw,
                    )?;
                    c.write(emb_m, &pk.embed_rows(&all)?)?;
                    c.write(cache.rseq_m, &words)?;
                    let (lg, ld) = if arm == "multi" {
                        let fwd = Forward {
                            pos0: 1,
                            graph: false,
                            slot: 0,
                            batch: false,
                            vrow: false,
                            mrow: vw,
                            sched: fw.sched.clone(),
                            ..*fw
                        };
                        c.hist = c.hist_spare.take();
                        c.reset(Reg::Pass)?;
                        // INK21: the multi verify census (`poptime_mv<t>_rank<r>.json`, one
                        // eager chunk of each row count with per-launch event pairs)
                        let timed = f.ink_op_timing && mv_timed.insert(t);
                        if timed {
                            c.time_begin();
                        }
                        let r = fwd.run(c, Some(&cache), emb_m, t, 0)?;
                        if timed {
                            let ops = c.time_end()?;
                            let v: Vec<Value> =
                                ops.iter().map(|(s, g, ms)| json!([s, g, ms])).collect();
                            std::fs::write(
                                out.join(format!("poptime_mv{t}_rank{rank}.json")),
                                serde_json::to_string(&v)?,
                            )?;
                            if rank == 0 {
                                println!(
                                    "MVPRICE {t} rows ({vw} a sequence): eager kernel sum {:.3} ms ({} launches)",
                                    ops.iter().map(|o| f64::from(o.2)).sum::<f64>(),
                                    ops.len()
                                );
                            }
                        }
                        r
                    } else {
                        let b = live.len() as u64;
                        if let std::collections::btree_map::Entry::Vacant(e) = vgs.entry(b) {
                            let vg = capture_mverify(c, fw, &cache, emb_m, b, vw, None)?;
                            if rank == 0 {
                                println!(
                                    "INK20 mverify graph {b} x {vw}: {} launches, {} nodes, {} convs logged",
                                    vg.launches, vg.nodes, vg.n
                                );
                            }
                            e.insert(vg);
                        }
                        let vg = &vgs[&b];
                        c.hip.graph_launch(&vg.e, &c.stream)?;
                        (vg.lg, vg.ld)
                    };
                    c.hip.sync_stream(&c.stream)?;
                    tdev = ts.elapsed().as_secs_f64() * 1e3;
                    if rank == 0 {
                        let all_rows = c.read(lg, (t * ld * 4) as usize)?;
                        for b in 0..live.len() {
                            for j in 0..vw as usize {
                                let r0 = (b * vw as usize + j) * ld as usize * 4;
                                rows[b].extend_from_slice(&all_rows[r0..r0 + VOCAB * 4]);
                            }
                        }
                    }
                }
                if tdev == 0.0 {
                    tdev = ts.elapsed().as_secs_f64() * 1e3;
                }
                tms.entry(format!("{arm}_b{}", live.len()))
                    .or_default()
                    .push(tdev);
                let keeps_new = if arm == "single" {
                    single_kn
                } else {
                    walk_x(&rows, &feeds)?
                };
                let keeps: Vec<u32> = keeps_new.iter().map(|k| k.0).collect();
                if arm == "single" {
                } else if arm == "multi" {
                    c.commit_m(&cache, &keeps, vw)?;
                } else {
                    let vg = &vgs[&(live.len() as u64)];
                    commit_mverify(c, &cache, vg, vw, &keeps)?;
                }
                c.hip.sync_stream(&c.stream)?;
                for (b, &s) in live.iter().enumerate() {
                    let (k, nt) = &keeps_new[b];
                    if rank == 0 {
                        let shas: Vec<String> = (0..vw as usize)
                            .map(|j| {
                                let hx = sha2::Sha256::digest(
                                    &rows[b][j * VOCAB * 4..(j + 1) * VOCAB * 4],
                                );
                                hx[..8].iter().map(|x| format!("{x:02x}")).collect()
                            })
                            .collect();
                        log[s].push((shas, *k));
                    }
                    got[s].extend_from_slice(nt);
                    pos[s] += u64::from(*k);
                }
            }
            drop(vgs);
            res.insert(arm, (log, got));
        }
        if rank == 0 {
            let (sl, sg) = &res["single"];
            let mut cellrep = serde_json::Map::new();
            for arm in ["multi", "mgraph"] {
                let (ml, mg) = &res[arm];
                let (mut eq, mut n) = (0usize, 0usize);
                let mut first_diff = Value::Null;
                for s in 0..nb {
                    for (r, (a, b)) in sl[s].iter().zip(&ml[s]).enumerate() {
                        for j in 0..a.0.len() {
                            n += 1;
                            if a.0.get(j) == b.0.get(j) {
                                eq += 1;
                            } else if first_diff.is_null() {
                                first_diff = json!({"seq": s, "round": r, "row": j});
                            }
                        }
                    }
                }
                let ids_eq = (0..nb).filter(|&s| sg[s] == mg[s]).count();
                let pass = eq == n && n > 0 && ids_eq == nb;
                ok &= pass;
                println!(
                    "MVERIFY {cell} {arm}: rows sha256-equal {eq}/{n}, committed ids equal {ids_eq}/{nb} {} first diff {first_diff}",
                    if pass { "PASS" } else { "FAIL" }
                );
                cellrep.insert(
                    arm.into(),
                    json!({"rows_equal": eq, "rows": n, "ids_equal": ids_eq, "pass": pass, "first_diff": first_diff}),
                );
            }
            let refeq = (0..nb)
                .filter(|&s| {
                    let m = sg[s].len().min(seqs[s].2.len());
                    sg[s][..m] == seqs[s].2[..m]
                })
                .count();
            let keeps: Vec<u32> = sl.iter().flatten().map(|x| x.1).collect();
            let mean = f64::from(keeps.iter().sum::<u32>()) / keeps.len().max(1) as f64;
            println!(
                "MVERIFY {cell}: single-arm ids == the non-MTP greedy reference {refeq}/{nb} (prefix), keep mean {mean:.2} over {} rounds",
                keeps.len()
            );
            let mut p50 = serde_json::Map::new();
            for (k, v) in &mut tms {
                v.sort_by(f64::total_cmp);
                p50.insert(k.clone(), json!(v[v.len() / 2]));
            }
            println!(
                "MVERIFY {cell} host-clock p50 ms (launch + sync): {}",
                Value::Object(p50.clone())
            );
            cellrep.insert("ref_equal".into(), json!(refeq));
            cellrep.insert("keep_mean".into(), json!(mean));
            cellrep.insert("ms_p50".into(), Value::Object(p50));
            rep.insert(cell.into(), Value::Object(cellrep));
        }
    }
    if rank == 0 {
        std::fs::write(
            out.join("ink20_mverify.json"),
            serde_json::to_string_pretty(&Value::Object(rep))?,
        )?;
        println!(
            "INK39 mv levers {:?}: merged projection GEMMs {} push reduces {}",
            f.ink_p39, c.p39_n[0], c.p39_n[1]
        );
        println!("INK20 MVERIFY {}", if ok { "PASS" } else { "FAIL" });
    }
    Ok(())
}

/// INK20 (`--ink-run mtpm`): batched speculation end to end on the harness. For every `BxW` cell
/// of `--ink-mseq` (W = drafts + 1): B prompts prefilled into slots 0..B-1 (each tapped into its
/// own drafter context), then rounds of: the batched drafter pass (every live sequence's k
/// drafts in ONE pass), the multi-sequence verify graph (taps on), the greedy walk a sequence,
/// the per-sequence commit, the drafter appends. Law: every sequence's committed ids == the
/// non-MTP greedy reference (`--ink-mtp-ref`, the k0 json). Also: the batched drafts vs each
/// slot's own single-sequence round (agreement), and the host-clock phases a round.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn mtpm_gate(
    c: &mut Card<'_, '_>,
    fw: &Forward<'_>,
    pk: &PackReader,
    w: &Weights,
    f: &InkFlags,
    pack: &Pack,
    rf: &Path,
    out: &Path,
    only: &[&str],
    rank: u32,
) -> anyhow::Result<()> {
    let pr = fw.peer.context("mtpm: the two-card process")?;
    let mref = f.ink_mtp_ref.as_ref().context("--ink-mtp-ref <k0 json>")?;
    let refj: Value = serde_json::from_str(&std::fs::read_to_string(mref)?)?;
    let n_tok = f.ink_mtp_tokens as usize;
    let send = |v: &[u32]| -> anyhow::Result<()> {
        pr.rows_tx
            .send(v.iter().flat_map(|x| x.to_le_bytes()).collect())
            .context("peer gone")
    };
    let recv = || -> anyhow::Result<Vec<u32>> {
        let b = pr.rows_rx.recv().context("peer gone")?;
        Ok(b.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };
    let hcap = 3 * (3 + 8) * D * 4 * 48 * 2 * 6;
    c.hist_spare = Some(draft::Hist {
        buf: c.alloc_zero(hcap)?,
        cap: hcap,
        tab: c.alloc_zero(3 * 8 * 512)?,
        ..Default::default()
    });
    let emb_m = c.alloc_zero(MV_ROWS * D * 4)?;
    let mut opt = draft::DraftOpt::of(f.draft_vocab(), &f.ink_draft_gemv, f.draft_layers())?
        .with_mm(&f.ink_draft_mm)?;
    opt.slots = 8;
    opt.ks = ink49_bits(&f.ink49)?;
    opt.df2 = f.dflash2()?;
    let mut dr = if rank == 0 {
        Some(draft::Drafter::load(
            c,
            pk,
            &pack.blobs.join("draft"),
            &w.head[0],
            f.ink_cache_ctx,
            1024,
            &opt,
        )?)
    } else {
        None
    };
    let mut rep = serde_json::Map::new();
    let mut ok = true;
    for cell in f.ink_mseq.split(',').filter(|s| !s.is_empty()) {
        let (bs, ws) = cell.split_once('x').context("--ink-mseq BxW")?;
        let (nb, vw): (usize, u64) = (bs.parse()?, ws.parse()?);
        let k = vw - 1;
        ensure!(
            (1..=8).contains(&nb)
                && (2..=8).contains(&vw)
                && nb as u64 * vw <= MV_ROWS
                && nb <= only.len(),
            "--ink-mseq {cell}: 1..8 sequences x 2..8 rows (<= 32 rows)"
        );
        let cache = Cache::new(
            c,
            w,
            &fw.sched,
            f.ink_cache_ctx,
            f.ink_local_ring,
            nb as u64,
        )?;
        let mut want: Vec<Vec<u32>> = Vec::new();
        let mut toks: Vec<u32> = Vec::new();
        let mut pos: Vec<u64> = Vec::new();
        for (s, pid) in only[..nb].iter().enumerate() {
            let meta: Value =
                serde_json::from_str(&std::fs::read_to_string(rf.join(pid).join("meta.json"))?)?;
            let p_ids = ids_of(&meta["token_ids"]);
            want.push(ids_of(&refj[*pid]["got"]));
            let fwd = Forward {
                pos0: 0,
                graph: false,
                slot: s as u64,
                batch: false,
                sched: fw.sched.clone(),
                ..*fw
            };
            if let Some(d) = dr.as_ref() {
                c.tapdev = Some((d.taps, d.tcap * D * 4));
            }
            let last = pass(c, &fwd, pk, Some(&cache), &p_ids, p_ids.len() as u64 - 1)?;
            c.tapdev = None;
            let t = if rank == 0 {
                let d = dr.as_mut().context("dr")?;
                d.select(s)?;
                d.reset_ctx();
                d.append(c, p_ids.len() as u64, 0)?;
                let t = argmax(&f32s(&last[last.len() - VOCAB * 4..]));
                send(&[t])?;
                t
            } else {
                recv()?[0]
            };
            toks.push(t);
            pos.push(p_ids.len() as u64);
        }
        let mut got: Vec<Vec<u32>> = toks.iter().map(|&t| vec![t]).collect();
        let mut vgs: BTreeMap<u64, draft::VGraph> = BTreeMap::new();
        let (mut agree, mut ndr, mut rounds, mut ntok) = (0usize, 0usize, 0usize, 0usize);
        let mut tph: Vec<[f64; 5]> = Vec::new();
        let mut censused = false;
        loop {
            let live: Vec<usize> = (0..nb)
                .filter(|&s| got[s].len() < n_tok && !got[s].ends_with(&[200_006]))
                .collect();
            if live.is_empty() {
                break;
            }
            let b = live.len() as u64;
            let t0 = Instant::now();
            // 1. the drafts (rank 0): the batched pass, then each slot's own round (agreement)
            let feeds: Vec<Vec<u32>> = if rank == 0 {
                let d = dr.as_mut().context("dr")?;
                let rows: Vec<(usize, u32)> = live.iter().map(|&s| (s, toks[s])).collect();
                d.issue_multi(c, pk, &rows, k)?;
                let dm = d.drafts_multi(c, b, k)?;
                let t1 = t0.elapsed().as_secs_f64() * 1e3;
                if f.ink_op_timing && b as usize == nb && !censused {
                    // INK21: the batched drafter census (one eager pass with per-launch event
                    // pairs: `poptime_draftm_b<b>_rank0.json`)
                    censused = true;
                    c.hip.sync_stream(&c.stream)?;
                    c.time_begin();
                    d.body_multi(c, b, k)?;
                    let ops = c.time_end()?;
                    let v: Vec<Value> = ops.iter().map(|(s, g, ms)| json!([s, g, ms])).collect();
                    std::fs::write(
                        out.join(format!("poptime_draftm_b{b}_rank0.json")),
                        serde_json::to_string(&v)?,
                    )?;
                    println!(
                        "DPRICEM b {b} k {k}: eager kernel sum {:.3} ms ({} launches, --ink-draft-mm {})",
                        ops.iter().map(|o| f64::from(o.2)).sum::<f64>(),
                        ops.len(),
                        f.ink_draft_mm
                    );
                }
                for (i, &s) in live.iter().enumerate() {
                    d.select(s)?;
                    d.issue(c, pk, toks[s], k)?;
                    let ds = d.drafts(c, k)?;
                    agree += ds.iter().zip(&dm[i]).filter(|(a, b)| a == b).count();
                    ndr += ds.len();
                }
                let fd: Vec<Vec<u32>> = live
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| {
                        let mut v = vec![toks[s]];
                        v.extend_from_slice(&dm[i]);
                        v
                    })
                    .collect();
                send(&fd.concat())?;
                tph.push([t1, 0.0, 0.0, 0.0, 0.0]);
                fd
            } else {
                let v = recv()?;
                tph.push([0.0; 5]);
                v.chunks(vw as usize).map(<[u32]>::to_vec).collect()
            };
            let t2 = Instant::now();
            // 2. the multi verify (taps on rank 0)
            let all: Vec<u32> = feeds.concat();
            let words = mverify_words(
                &live.iter().map(|&s| (s as u64, pos[s])).collect::<Vec<_>>(),
                vw,
            )?;
            c.write(emb_m, &pk.embed_rows(&all)?)?;
            c.write(cache.rseq_m, &words)?;
            if let std::collections::btree_map::Entry::Vacant(e) = vgs.entry(b) {
                let taps = dr.as_ref().map(|d| (d.taps, d.tcap * D * 4));
                let vg = capture_mverify(c, fw, &cache, emb_m, b, vw, taps)?;
                if rank == 0 {
                    println!(
                        "INK20 mtpm verify graph {b} x {vw}: {} launches, {} nodes",
                        vg.launches, vg.nodes
                    );
                }
                e.insert(vg);
            }
            let vg = &vgs[&b];
            c.hip.graph_launch(&vg.e, &c.stream)?;
            c.hip.sync_stream(&c.stream)?;
            let tv = t2.elapsed().as_secs_f64() * 1e3;
            // 3. the walk (rank 0), the keeps to rank 1
            let kn: Vec<(u32, Vec<u32>)> = if rank == 0 {
                let all_rows = c.read(vg.lg, (b * vw * vg.ld * 4) as usize)?;
                let mut v = Vec::new();
                for (i, fd) in feeds.iter().enumerate() {
                    let mut a = 0usize;
                    let mut nt = Vec::new();
                    loop {
                        let r0 = (i * vw as usize + a) * vg.ld as usize * 4;
                        let t = argmax(&f32s(&all_rows[r0..r0 + VOCAB * 4]));
                        nt.push(t);
                        if a + 1 < fd.len() && t == fd[a + 1] && t != 200_006 {
                            a += 1;
                        } else {
                            break;
                        }
                    }
                    v.push(((a + 1) as u32, nt));
                }
                let mut m = Vec::new();
                for (kp, nt) in &v {
                    m.push(*kp);
                    m.push(nt.len() as u32);
                    m.extend_from_slice(nt);
                }
                send(&m)?;
                v
            } else {
                let m = recv()?;
                let mut v = Vec::new();
                let mut i = 0;
                while i < m.len() {
                    let n = m[i + 1] as usize;
                    v.push((m[i], m[i + 2..i + 2 + n].to_vec()));
                    i += 2 + n;
                }
                v
            };
            let t3 = Instant::now();
            let keeps: Vec<u32> = kn.iter().map(|x| x.0).collect();
            commit_mverify(c, &cache, vg, vw, &keeps)?;
            if let Some(d) = dr.as_mut() {
                let rows: Vec<(usize, u64, u64, u64)> = live
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (s, u64::from(keeps[i]), pos[s], i as u64 * vw))
                    .collect();
                d.append_multi(c, &rows)?;
            }
            c.hip.sync_stream(&c.stream)?;
            let tc = t3.elapsed().as_secs_f64() * 1e3;
            if let Some(l) = tph.last_mut() {
                l[1] = tv;
                l[2] = tc;
                l[3] = t0.elapsed().as_secs_f64() * 1e3;
                l[4] = b as f64;
            }
            for (i, &s) in live.iter().enumerate() {
                let (kp, nt) = &kn[i];
                got[s].extend_from_slice(nt);
                toks[s] = *nt.last().context("walk")?;
                pos[s] += u64::from(*kp);
                ntok += nt.len();
            }
            rounds += 1;
        }
        drop(vgs);
        drop(cache);
        if rank == 0 {
            let mut eq = 0;
            let mut per = Vec::new();
            for s in 0..nb {
                let mut g = got[s].clone();
                g.truncate(n_tok);
                let m = g.len().min(want[s].len());
                let same = (0..m).take_while(|&i| g[i] == want[s][i]).count();
                eq += usize::from(same == m);
                per.push(json!({"tokens": g.len(), "equal_prefix": same, "compared": m}));
            }
            let pass = eq == nb;
            ok &= pass;
            let full: Vec<&[f64; 5]> = tph.iter().filter(|r| r[4] as usize == nb).collect();
            let p50 = |j: usize| -> f64 {
                let mut v: Vec<f64> = full.iter().map(|r| r[j]).collect();
                v.sort_by(f64::total_cmp);
                v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
            };
            let msg = format!(
                "MTPM {cell}: ids == the non-MTP greedy {eq}/{nb} {}; rounds {rounds} tokens {ntok} ({:.3} a sequence-round); batched drafts == each slot's own round {agree}/{ndr}; at {nb} live (n {}) p50 ms: draft {:.2} verify {:.2} commit + append {:.2} round {:.2} -> {:.2} ms a token",
                if pass { "PASS" } else { "FAIL" },
                ntok as f64 / tph.iter().map(|r| r[4]).sum::<f64>().max(1.0),
                full.len(),
                p50(0),
                p50(1),
                p50(2),
                p50(3),
                p50(3) / (ntok as f64 / tph.iter().map(|r| r[4]).sum::<f64>().max(1.0)) / nb as f64
            );
            println!("{msg}");
            rep.insert(cell.into(), json!({"pass": pass, "per": per, "msg": msg}));
        }
    }
    if rank == 0 {
        std::fs::write(
            out.join("ink20_mtpm.json"),
            serde_json::to_string_pretty(&Value::Object(rep))?,
        )?;
        println!("INK20 MTPM {}", if ok { "PASS" } else { "FAIL" });
    }
    drop(dr);
    Ok(())
}

/// INK13: replay a captured verify: the `ids` rows' embeddings + the slot / position words
/// (two blocking writes, ordered behind the stream), then the graph (queued, not synchronised).
#[allow(clippy::too_many_arguments)]
fn replay_verify(
    c: &mut Card<'_, '_>,
    pk: &PackReader,
    cache: &Cache,
    emb: u64,
    vg: &draft::VGraph,
    ids: &[u32],
    pos: u64,
    slot: u64,
) -> anyhow::Result<()> {
    ensure!(
        ids.len() as u64 == vg.t,
        "a {}-row verify on the {}-row graph",
        ids.len(),
        vg.t
    );
    c.write(emb, &pk.embed_rows(ids)?)?;
    let mut w = Vec::with_capacity(64);
    for _ in 0..8 {
        w.extend_from_slice(&i32::try_from(slot)?.to_le_bytes());
    }
    for i in 0..8 {
        w.extend_from_slice(&i32::try_from(pos + i.min(vg.t - 1))?.to_le_bytes());
    }
    c.write(cache.rseq_v, &w)?;
    c.hip.graph_launch(&vg.e, &c.stream)?;
    Ok(())
}

/// INK12 task 4: the price of a verify of T rows of ONE sequence on the two-card process, paired in
/// one window: T 1 = the served b1 decode graph (the fused form), T 2..8 = INK9's chain as a
/// continuation chunk at the same position (a captured graph of it, and eager), every arm
/// interleaved rep by rep; host clock around launch + sync (device-bound forms).
#[allow(clippy::too_many_arguments)]
fn vprice(
    c: &mut Card<'_, '_>,
    fw: &Forward<'_>,
    pk: &PackReader,
    w: &Weights,
    f: &InkFlags,
    rf: &Path,
    only: &[&str],
    rank: u32,
) -> anyhow::Result<()> {
    let pid = only.first().context("--ink-only")?;
    let meta: Value =
        serde_json::from_str(&std::fs::read_to_string(rf.join(pid).join("meta.json"))?)?;
    let p_ids = ids_of(&meta["token_ids"]);
    let n0 = p_ids.len();
    let bats: Vec<u64> = f
        .ink_vprice_batch
        .split(',')
        .filter(|x| !x.is_empty())
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let nseq = if bats.is_empty() { 1 } else { 8 };
    let cache = Cache::new(c, w, &fw.sched, f.ink_cache_ctx, f.ink_local_ring, nseq)?;
    let mut fwd = Forward {
        pos0: 0,
        graph: false,
        sched: fw.sched.clone(),
        ..*fw
    };
    pass(c, &fwd, pk, Some(&cache), &p_ids, n0 as u64 - 1)?;
    // INK19: up to 32 rows (rows 0..8 = the INK12 rows: the prompt's first 8 ids; past 8 the
    // prompt's ids in order, so a wide chunk routes distinct tokens as a batched verify would)
    let emb8 = c.alloc_zero(VPRICE_MAX * D * 4)?;
    let mut eids: Vec<u32> = p_ids[..8.min(n0)].repeat(8)[..8].to_vec();
    eids.extend((8..VPRICE_MAX as usize).map(|i| p_ids[i % n0]));
    c.write(emb8, &pk.embed_rows(&eids)?)?;
    let widths: Vec<u64> = f
        .ink_vprice_widths
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let mut graphs = Vec::new();
    for &t in &widths {
        ensure!(
            (1..=VPRICE_MAX).contains(&t),
            "--ink-vprice-widths: 1..{VPRICE_MAX}"
        );
        fwd.pos0 = n0 as u64;
        fwd.graph = t == 1;
        c.write(cache.rpos_dec, &(n0 as i32).to_le_bytes())?;
        c.hip.sync_stream(&c.stream)?;
        let mut l0 = c.k.launches;
        let g = l2_cap(c, |c| {
            c.hip.sync_stream(&c.stream)?;
            l0 = c.k.launches;
            c.hip
                .begin_capture(&c.stream, StreamCaptureMode::ThreadLocal)?;
            c.reset(Reg::Pass)?;
            let cap = fwd.run(c, Some(&cache), emb8, t, 0);
            let g = c.hip.end_capture(&c.stream)?;
            cap?;
            Ok(g)
        })?;
        let nodes = c.hip.graph_node_count(&g)?;
        let e = c.hip.instantiate(&g)?;
        if rank == 0 {
            println!(
                "VPRICE capture T {t}: {} launches, {nodes} nodes",
                c.k.launches - l0
            );
        }
        graphs.push((g, e));
    }
    fwd.graph = false;
    // INK19: the batched decode graphs (one row a sequence, slots 0..b, every row at position n0;
    // slots past 0 hold no prompt: their attention reads zero pages -- a price, not a row law)
    let mut bgraphs = Vec::new();
    for &b in &bats {
        ensure!(
            [1, 2, 4, 8].contains(&b),
            "--ink-vprice-batch: buckets 1 / 2 / 4 / 8"
        );
        let bf = Forward {
            pos0: 1,
            graph: false,
            slot: 0,
            batch: true,
            sched: fw.sched.clone(),
            ..*fw
        };
        let rs: Vec<u8> = (0..b as i32).flat_map(i32::to_le_bytes).collect();
        let rp: Vec<u8> = (0..b).flat_map(|_| (n0 as i32).to_le_bytes()).collect();
        c.write(cache.rseq_b, &rs)?;
        c.write(cache.rpos_b, &rp)?;
        c.hip.sync_stream(&c.stream)?;
        let mut l0 = c.k.launches;
        let g = l2_cap(c, |c| {
            c.hip.sync_stream(&c.stream)?;
            l0 = c.k.launches;
            c.hip
                .begin_capture(&c.stream, StreamCaptureMode::ThreadLocal)?;
            c.reset(Reg::Pass)?;
            let cap = bf.run(c, Some(&cache), emb8, b, 0);
            let g = c.hip.end_capture(&c.stream)?;
            cap?;
            Ok(g)
        })?;
        let nodes = c.hip.graph_node_count(&g)?;
        let e = c.hip.instantiate(&g)?;
        if rank == 0 {
            println!(
                "VPRICE capture b{b}: {} launches, {nodes} nodes",
                c.k.launches - l0
            );
        }
        bgraphs.push((g, e));
    }
    let mut tb = vec![Vec::new(); bats.len()];
    let reps = f.ink_steps as usize;
    let mut tg = vec![Vec::new(); widths.len()];
    let mut te = vec![Vec::new(); widths.len()];
    // INK30 task 4: the `wt` stamps a graph form (widths, then the batches)
    let mut wts = vec![[0u64; 4]; widths.len() + bats.len()];
    c.fuse_wt_take()?;
    for _ in 0..reps {
        for (i, &t) in widths.iter().enumerate() {
            c.hip.sync_stream(&c.stream)?;
            c.fuse_wt_take()?;
            let ts = Instant::now();
            c.hip.graph_launch(&graphs[i].1, &c.stream)?;
            c.hip.sync_stream(&c.stream)?;
            tg[i].push(ts.elapsed().as_secs_f64() * 1e3);
            let w = c.fuse_wt_take()?;
            for j in 0..3 {
                wts[i][j] += w[j];
            }
            wts[i][3] += 1;
            if f.ink_op_timing && tg[i].len() == 2 {
                // INK17: one eager run of the width with per-launch event pairs, after a replay
                // (the verify census: `poptime_vT<t>_rank<r>.json`, tools/capture/ink15/pcensus.py)
                fwd.pos0 = n0 as u64;
                c.time_begin();
                c.reset(Reg::Pass)?;
                fwd.run(c, Some(&cache), emb8, t, 0)?;
                let ops = c.time_end()?;
                let v: Vec<Value> = ops.iter().map(|(s, g, ms)| json!([s, g, ms])).collect();
                std::fs::write(
                    f.ink_out
                        .as_ref()
                        .context("--ink-out")?
                        .join(format!("poptime_vT{t}_rank{rank}.json")),
                    serde_json::to_string(&v)?,
                )?;
            }
            if t > 1 {
                fwd.pos0 = n0 as u64;
                let ts = Instant::now();
                c.reset(Reg::Pass)?;
                fwd.run(c, Some(&cache), emb8, t, 0)?;
                c.hip.sync_stream(&c.stream)?;
                te[i].push(ts.elapsed().as_secs_f64() * 1e3);
            }
        }
        for (i, (_, e)) in bgraphs.iter().enumerate() {
            c.hip.sync_stream(&c.stream)?;
            c.fuse_wt_take()?;
            let ts = Instant::now();
            c.hip.graph_launch(e, &c.stream)?;
            c.hip.sync_stream(&c.stream)?;
            tb[i].push(ts.elapsed().as_secs_f64() * 1e3);
            let w = c.fuse_wt_take()?;
            for j in 0..3 {
                wts[widths.len() + i][j] += w[j];
            }
            wts[widths.len() + i][3] += 1;
            if f.ink_op_timing && tb[i].len() == 2 {
                // INK19: the batched decode census (`poptime_b<b>_rank<r>.json`)
                let b = bats[i];
                let bf = Forward {
                    pos0: 1,
                    graph: false,
                    slot: 0,
                    batch: true,
                    sched: fw.sched.clone(),
                    ..*fw
                };
                c.time_begin();
                c.reset(Reg::Pass)?;
                bf.run(c, Some(&cache), emb8, b, 0)?;
                let ops = c.time_end()?;
                let v: Vec<Value> = ops.iter().map(|(s, g, ms)| json!([s, g, ms])).collect();
                std::fs::write(
                    f.ink_out
                        .as_ref()
                        .context("--ink-out")?
                        .join(format!("poptime_b{b}_rank{rank}.json")),
                    serde_json::to_string(&v)?,
                )?;
            }
        }
    }
    let p50 = |v: &mut Vec<f64>| {
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    if rank == 0 {
        for (i, &t) in widths.iter().enumerate() {
            let (g, e) = (p50(&mut tg[i]), p50(&mut te[i]));
            let p10 = tg[i][tg[i].len() / 10];
            println!(
                "VPRICE T {t}: graph p50 {g:.2} ms (p10 {p10:.2}) eager p50 {e:.2} ms ({reps} reps, {})",
                if t == 1 {
                    "b1 decode form"
                } else if c.fuse & FUSE_VT != 0 && t <= 8 {
                    "INK17 fused T rows"
                } else {
                    "INK9 chain chunk"
                }
            );
        }
    }
    if rank == 0 {
        for (i, &b) in bats.iter().enumerate() {
            let g = p50(&mut tb[i]);
            println!("VPRICE b{b}: graph p50 {g:.2} ms ({reps} reps, batched decode form)");
        }
    }
    if c.fuse & FUSE_WT != 0 {
        // INK30 task 4: a graph step's summed consumer spin (the exposed wait on the peer) and the
        // consumers' kernel time, both from wall_clock64 (100 MHz = 10 ns a tick)
        for (i, w) in wts.iter().enumerate() {
            let name = if i < widths.len() {
                format!("T {}", widths[i])
            } else {
                format!("b{}", bats[i - widths.len()])
            };
            let n = w[3].max(1) as f64;
            println!(
                "INK30 WT rank{rank} {name}: consumer spin {:.3} ms a step, consumer kernels {:.3} ms a step ({} launch rows a step, {} steps)",
                w[0] as f64 * 1e-5 / n,
                w[1] as f64 * 1e-5 / n,
                w[2] / w[3].max(1),
                w[3]
            );
        }
    }
    drop(bgraphs);
    drop(graphs);
    drop(cache);
    Ok(())
}

/// INK19: rows `--ink-run vprice` prices at most (a b8 x T 3 verify = 24 rows + headroom).
const VPRICE_MAX: u64 = 32;

/// INK9 task 4: batched decode with per-row sequence tables. Up to 8 prompts, each prefilled
/// into its own slot of ONE cache, then decoded in lockstep (the oracle's tokens fed; a sequence
/// whose rows ran out leaves the batch, so the bucket walks 8 -> 4 -> 2 -> 1 with pad rows on
/// the pad slot): eager (`<pid>.<tag>b.tf.f32`) and one captured graph a bucket
/// (`<pid>.<tag>bg.tf.f32`) on a second cache, both laid out as the b1 decode rows (row 0 = the
/// prompt's last row) -- gated BYTE-equal to the b1 rows by `tools/capture/ink9/cmp9.py`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn batch_gate(
    c: &mut Card<'_, '_>,
    fw: &Forward<'_>,
    pk: &PackReader,
    w: &Weights,
    f: &InkFlags,
    rf: &Path,
    out: &Path,
    only: &[&str],
    rank: u32,
    tag: &str,
) -> anyhow::Result<()> {
    let mut seqs: Vec<(String, Vec<u32>, Vec<u32>)> = Vec::new();
    for pid in only {
        let meta: Value =
            serde_json::from_str(&std::fs::read_to_string(rf.join(pid).join("meta.json"))?)?;
        let p_ids = ids_of(&meta["token_ids"]);
        let gen = ids_of(&meta["generated_ids"]);
        let nrow = npy_rows(&rf.join(pid).join("gen_top_ids.npy"))?.min(gen.len());
        if nrow >= 2 {
            seqs.push(((*pid).to_string(), p_ids, gen[..nrow].to_vec()));
        }
    }
    seqs.truncate(8);
    let nb = seqs.len() as u64;
    ensure!(nb >= 1, "batch gate: no prompt with decode rows");
    let emb_in = c.alloc_zero(8 * D * 4)?;
    let mut rep = serde_json::Map::new();
    let vpad2 = 2 * w.head[0].rows();
    for arm in ["eager", "graph"] {
        let cache = Cache::new(c, w, &fw.sched, f.ink_cache_ctx, f.ink_local_ring, nb)?;
        let mut rows: Vec<Vec<u8>> = vec![Vec::new(); seqs.len()];
        for (s, (_, p_ids, _)) in seqs.iter().enumerate() {
            let fwd = Forward {
                pos0: 0,
                graph: false,
                slot: s as u64,
                batch: false,
                sched: fw.sched.clone(),
                ..*fw
            };
            rows[s] = pass(c, &fwd, pk, Some(&cache), p_ids, p_ids.len() as u64 - 1)?;
        }
        let fwd = Forward {
            pos0: 1,
            graph: false,
            slot: 0,
            batch: true,
            sched: fw.sched.clone(),
            ..*fw
        };
        let mut graphs: Vec<Option<(saber_hip::Graph, saber_hip::GraphExec, u64)>> =
            (0..4).map(|_| None).collect();
        let maxs = seqs.iter().map(|q| q.2.len()).max().unwrap_or(0);
        let mut buckets: BTreeMap<String, u64> = BTreeMap::new();
        let mut ms = Vec::new();
        for i in 0..maxs {
            let live: Vec<usize> = (0..seqs.len()).filter(|&s| i < seqs[s].2.len()).collect();
            let bucket = live.len().next_power_of_two();
            *buckets.entry(format!("b{bucket}")).or_insert(0) += 1;
            let toks: Vec<u32> = live.iter().map(|&s| seqs[s].2[i]).collect();
            let mut emb = pk.embed_rows(&toks)?;
            emb.resize(bucket * D as usize * 4, 0);
            let (mut rs, mut rp) = (Vec::new(), Vec::new());
            for j in 0..bucket {
                let (sl, pos) = live
                    .get(j)
                    .map_or((nb, 0), |&s| (s as u64, (seqs[s].1.len() + i) as u64));
                rs.extend_from_slice(&i32::try_from(sl)?.to_le_bytes());
                rp.extend_from_slice(&i32::try_from(pos)?.to_le_bytes());
            }
            c.write(emb_in, &emb)?;
            c.write(cache.rseq_b, &rs)?;
            c.write(cache.rpos_b, &rp)?;
            let lg = if arm == "eager" {
                let ts = Instant::now();
                c.reset(Reg::Pass)?;
                let (lg, _) = fwd.run(c, Some(&cache), emb_in, bucket as u64, 0)?;
                c.hip.sync_stream(&c.stream)?;
                ms.push((bucket, ts.elapsed().as_secs_f64() * 1e3));
                lg
            } else {
                let bi = bucket.trailing_zeros() as usize;
                if graphs[bi].is_none() {
                    let (g, lg) = l2_cap(c, |c| {
                        c.hip.sync_stream(&c.stream)?;
                        c.hip
                            .begin_capture(&c.stream, StreamCaptureMode::ThreadLocal)?;
                        c.reset(Reg::Pass)?;
                        let cap = fwd.run(c, Some(&cache), emb_in, bucket as u64, 0);
                        let g = c.hip.end_capture(&c.stream)?;
                        let (lg, _) = cap?;
                        Ok((g, lg))
                    })?;
                    let e = c.hip.instantiate(&g)?;
                    graphs[bi] = Some((g, e, lg));
                }
                let (_, e, lg) = graphs[bi].as_ref().expect("captured");
                let ts = Instant::now();
                c.hip.graph_launch(e, &c.stream)?;
                c.hip.sync_stream(&c.stream)?;
                ms.push((bucket, ts.elapsed().as_secs_f64() * 1e3));
                *lg
            };
            if rank == 0 {
                for (j, &s) in live.iter().enumerate() {
                    rows[s].extend(c.read(lg + j as u64 * vpad2 * 4, VOCAB * 4)?);
                }
            }
        }
        if rank == 0 {
            let suf = if arm == "eager" { "b" } else { "bg" };
            for (s, (pid, _, _)) in seqs.iter().enumerate() {
                std::fs::write(out.join(format!("{pid}.{tag}{suf}.tf.f32")), &rows[s])?;
            }
            let mut by: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
            for (b, m) in ms {
                by.entry(b).or_default().push(m);
            }
            let p50: serde_json::Map<String, Value> = by
                .iter_mut()
                .map(|(b, v)| {
                    v.sort_by(f64::total_cmp);
                    (format!("b{b}"), json!(v[v.len() / 2]))
                })
                .collect();
            let r = json!({"sequences": nb, "steps_by_bucket": buckets, "step_ms_p50": p50});
            println!("BATCH {tag} {arm} {r}");
            rep.insert(arm.to_string(), r);
        }
        drop(graphs);
    }
    if rank == 0 {
        std::fs::write(
            out.join(format!("ink9_batch_{tag}.json")),
            serde_json::to_string_pretty(&Value::Object(rep))?,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ink55_wire_flag_and_window() {
        // INK61: the default is c16 (the bf16 coded wire); `INK55_CONTROL` = the pulled f32 exchange
        let d = ink55_bits(&crate::inkling2::InkFlags::default().ink55).unwrap();
        assert_eq!((d.mode, d.parts, d.min_rows, d.ks), (Some(3), 1, 128, 0));
        assert_eq!(P55_SYM[3], "ink_xw55_c16");
        assert_eq!(crate::inkling2::INK55_CONTROL, "--ink-p55 none");
        assert_eq!(
            ink55_bits(crate::inkling2::INK55_CONTROL.trim_start_matches("--ink-p55 ")).unwrap(),
            P55_OFF
        );
        let c = ink55_bits("c16,p8,r128").unwrap();
        assert_eq!((c.mode, c.parts, c.min_rows), (Some(3), 8, 128));
        assert_eq!(ink55_bits("x32").unwrap().mode, Some(0));
        assert!(ink55_bits("p9").is_err());
        assert!(ink55_bits("r8").is_err());
        assert!(ink55_bits("f16").is_err());
        let k = ink55_bits("k4,kf16384").unwrap();
        assert_eq!((k.mode, k.ks, k.ks_floor), (None, 4, 16384));
        assert!(ink55_bits("k1").is_err());
        assert!(ink55_bits("k9").is_err());
        // a slot holds P55_ROWS rows at the raw stride (the coded forms never write more)
        assert_eq!(P55_ROWS * D % 64, 0);
        for m in 0..4u8 {
            assert!(p55_slot_dw(m) * 4 % 16 == 0);
            assert!(p55_slot_dw(m) >= P55_ROWS * D / if m >= 2 { 2 } else { 1 });
        }
    }

    #[test]
    fn ink49_split_law_and_flag() {
        // INK57: the default is `ks,rv4` (INK52's `ks` + INK54's row-shared verify body); the
        // rollbacks `ks` (INK52's default) and `none` (no split anywhere)
        assert_eq!(crate::inkling2::DEFAULT_INK49, "ks,rv4");
        assert_eq!(crate::inkling2::INK49_CONTROL, "--ink-p49 none");
        assert_eq!(crate::inkling2::INK57_CONTROL, "--ink-p49 ks");
        let def = ink49_bits(&crate::inkling2::InkFlags::default().ink49).unwrap();
        assert_eq!(def, ink49_bits("ks,rv4").unwrap());
        assert!(def.tgt && def.dr && def.rv == 4);
        assert_eq!((def.thresh, def.wg, def.segmin), (2048, 512, 512));
        let ks_ctl =
            ink49_bits(crate::inkling2::INK57_CONTROL.trim_start_matches("--ink-p49 ")).unwrap();
        assert!(ks_ctl.tgt && ks_ctl.dr && ks_ctl.rv == 0);
        assert_eq!(
            ink49_bits(crate::inkling2::INK49_CONTROL.trim_start_matches("--ink-p49 ")).unwrap(),
            P49_OFF
        );
        assert!(ink49_bits("kd,rv4").is_err());
        assert_eq!(ink49_bits("none").unwrap(), P49_OFF);
        let ks = ink49_bits("ks").unwrap();
        assert!(ks.tgt && ks.dr);
        assert_eq!((ks.thresh, ks.wg, ks.segmin), (2048, 512, 512));
        let kt = ink49_bits("kt,t4096,w256,g1024").unwrap();
        assert!(kt.tgt && !kt.dr);
        assert_eq!((kt.thresh, kt.wg, kt.segmin), (4096, 256, 1024));
        assert!(ink49_bits("g300").is_err());
        assert!(ink49_bits("t0").is_err());
        assert!(ink49_bits("split").is_err());
        // short context = the parent (smax 1); 32k b1 TP2 = 43 segments of 768 keys
        assert_eq!(ks49_smax(&ks, 12, 2048), 1);
        assert_eq!(ks49_smax(&P49_OFF, 12, 40960), 1);
        assert_eq!(ks49_smax(&ks, 12, 40960), 43);
        assert_eq!(ks49_smax(&ks, 24, 40960), 22);
        assert_eq!(ks49_split(2048, 43, 2048, 512, 256, 1 << 30), (1, 2048));
        assert_eq!(ks49_split(32768, 43, 2048, 512, 256, 1 << 30), (43, 768));
        assert_eq!(ks49_split(2049, 43, 2048, 512, 256, 1 << 30), (5, 512));
        // every key is in exactly one segment
        for n in [2049_u64, 3000, 8191, 32768, 65537, 131_072] {
            let (s, seg) = ks49_split(n, 43, 2048, 512, 256, 1 << 30);
            assert!(s <= 43 && seg % 256 == 0 && (s - 1) * seg < n && s * seg >= n);
        }
        // the drafter: no segment past the 4,224-score plane at any served context
        for cap in [4096_u64, 40960, 131_072, 262_144] {
            let sm = ks49_dr_smax(&ks, cap);
            let (s, seg) = ks49_split(cap + 8, sm, 2048, P49_DR_SEG, 256, P49_DR_MAXS);
            assert!(
                s <= sm && seg <= P49_DR_MAXS,
                "cap {cap}: {s} x {seg} (smax {sm})"
            );
        }
    }

    #[test]
    fn ink54_the_row_shared_verify_arm_parses_and_names_its_body() {
        // default off; rv = rv1; rv3 at GQA 3 only; rv without the target split refuses
        assert_eq!(P49_OFF.rv, 0);
        assert_eq!(ink49_bits("ks").unwrap().rv, 0);
        assert_eq!(ink49_bits("ks,rv").unwrap().rv, 1);
        assert_eq!(ink49_bits("kt,rv1").unwrap().rv, 1);
        assert_eq!(ink49_bits("ks,rv3").unwrap().rv, 3);
        assert!(ink49_bits("rv").is_err());
        assert!(ink49_bits("kd,rv3").is_err());
        assert_eq!(ks54_launch(1, 12, 4), ("ink_ks54_rv1", 12));
        assert_eq!(ks54_launch(3, 12, 4), ("ink_ks54_rv3", 4));
        assert_eq!(ks54_launch(3, 24, 8), ("ink_ks54_rv3", 8));
        assert_eq!(ks54_launch(3, 16, 4), ("ink_ks54_rv1", 16));
        assert_eq!(ks54_launch(4, 12, 4), ("ink_ks54_rv1r4", 12));
        assert_eq!(ink49_bits("ks,rv4").unwrap().rv, 4);
        assert!(PLUGINS.contains(&"ink_ks54"));
        assert_eq!(ink54_bits("none").unwrap(), P54::default());
        let w = ink54_bits("wk,il8").unwrap();
        assert!(w.wake && !w.wake_early && w.yield_steps == 8);
        assert!(ink54_bits("wke").unwrap().wake_early);
        assert!(ink54_bits("il0").is_err() && ink54_bits("wake").is_err());
    }

    #[test]
    fn ink14_the_trunk_defaults_to_w8_head_with_the_overlay_and_stands_down_without() {
        // INK14: unset = w8-head when <pack>/trunk8 exists (two-card), else bf16 by name; `bf16`
        // is the control; an explicit w8 refuses a missing overlay and a one-card run
        assert_eq!(crate::inkling2::InkFlags::default().ink_trunk, None);
        assert_eq!(crate::inkling2::DEFAULT_INK_TRUNK, "w8-head");
        let scratch = saber_test_scratch::ScratchDir::new("ink14-trunk");
        let pk = || PackReader {
            dir: scratch.path().to_path_buf(),
            view: None,
            ckpt: scratch.path().to_path_buf(),
            man: Value::Null,
            recs: Default::default(),
            shapes: BTreeMap::new(),
            files: std::cell::RefCell::new(BTreeMap::new()),
            t8: None,
            fitq: None,
            fitq_splits: BTreeMap::new(),
            fitq_w8: None,
        };
        let f = crate::inkling2::InkFlags::default();
        assert!(pk()
            .with_trunk(&f, scratch.path(), true)
            .unwrap()
            .t8
            .is_none());
        assert!(pk()
            .with_trunk(&f, scratch.path(), false)
            .unwrap()
            .t8
            .is_none());
        let w8 = crate::inkling2::InkFlags {
            ink_trunk: Some("w8-head".into()),
            ..Default::default()
        };
        assert!(pk().with_trunk(&w8, scratch.path(), true).is_err());
        assert!(pk().with_trunk(&w8, scratch.path(), false).is_err());
        let bf = crate::inkling2::InkFlags {
            ink_trunk: Some("bf16".into()),
            ..Default::default()
        };
        assert!(pk()
            .with_trunk(&bf, scratch.path(), true)
            .unwrap()
            .t8
            .is_none());
    }

    #[test]
    fn ink31_the_prefill_attention_rt8_is_the_default_v1_the_control_and_rt_names_its_rows() {
        // CONS40: wm at floor 0 is the default; rt8 at 256 the control
        assert_eq!(
            prefill_attn(crate::inkling2::DEFAULT_INK_PREFILL_ATTN).unwrap(),
            64
        );
        assert_eq!(crate::inkling2::DEFAULT_INK_PREFILL_ATTN_FLOOR, 0);
        assert!(crate::inkling2::CONS40_CONTROL
            .contains("--ink-prefill-attn rt8 --ink-prefill-attn-floor 256"));
        assert_eq!(prefill_attn("v1").unwrap(), 0);
        assert_eq!(prefill_attn("rt8").unwrap(), 8);
        assert_eq!(prefill_attn("rt16").unwrap(), 16);
        assert_eq!(prefill_attn_sym("rt8t").unwrap(), (8, "ink_fa_rt8t"));
        assert!(prefill_attn("rt4").is_err());
        assert!(PLUGINS.contains(&"ink_fa"));
        assert_eq!(prefill_attn_sym("wm").unwrap(), (64, "ink_fa35_wm"));
        assert_eq!(prefill_attn_sym("wm32").unwrap(), (32, "ink_fa35_wm32"));
        assert!(PLUGINS.contains(&"ink_fa35"));
    }

    #[test]
    fn ink36_levers_parse_and_default_off() {
        assert_eq!(
            ink36_bits(crate::inkling2::DEFAULT_INK36).unwrap(),
            (P36_HG, OV_XW)
        );
        assert_eq!(ink36_bits("none").unwrap(), (0, OV_XW));
        assert_eq!(ink36_bits("ov").unwrap(), (P36_OV, OV_XW));
        assert_eq!(ink36_bits("hgp").unwrap(), (P36_HG | P36_HGP, OV_XW));
        assert_eq!(ink36_bits("ov,hg,xw256").unwrap(), (P36_OV | P36_HG, 256));
        assert!(ink36_bits("xw0").is_err());
        assert!(ink36_bits("xw2048").is_err());
        assert!(ink36_bits("ovx").is_err());
    }

    #[test]
    fn ink35_levers_parse_and_default_off() {
        assert_eq!(ink35_bits(crate::inkling2::DEFAULT_INK35).unwrap(), P35_MZS);
        assert_eq!(ink35_bits("none").unwrap(), 0);
        assert_eq!(ink35_bits("mzs").unwrap(), P35_MZS);
        assert!(ink35_bits("mzb").is_err());
    }

    #[test]
    fn cons40_levers_parse_default_off() {
        assert_eq!(
            ink40_bits(crate::inkling2::DEFAULT_INK40).unwrap(),
            (P40_FA128 | P40_FA128L | P40_ZD1 | P40_ZD2, P40_FA_MIN)
        );
        assert_eq!(ink40_bits("none").unwrap(), (0, P40_FA_MIN));
        assert_eq!(ink40_bits("fa128").unwrap(), (P40_FA128, P40_FA_MIN));
        assert_eq!(
            ink40_bits("fa128l,fam1024").unwrap(),
            (P40_FA128 | P40_FA128L, 1024)
        );
        assert!(ink40_bits("moe").is_err());
    }

    #[test]
    fn ink37_levers_parse_default_off_and_pick_tiles() {
        assert_eq!(
            ink37_bits(crate::inkling2::DEFAULT_INK37).unwrap(),
            P37_MOE | P37_GLUE
        );
        assert_eq!(ink37_bits("none").unwrap(), 0);
        assert_eq!(ink37_bits("moe,glue").unwrap(), P37_MOE | P37_GLUE);
        assert!(ink37_bits("mzs").is_err());
        assert_eq!(p37_rows(0, 1024), None);
        assert_eq!(p37_rows(P37_MOE, 1024), Some(64));
        assert_eq!(p37_rows(P37_MOE, 256), None);
        assert_eq!(p37_rows(P37_MOE8, 1024), Some(128));
        assert_eq!(p37_rows(P37_MOE8, 512), Some(64));
        assert_eq!(crate::inkling2::DEFAULT_INK_PREFILL_ATTN, "wm");
    }

    #[test]
    fn ink29_levers_parse_and_their_shape_laws() {
        assert_ne!(ink29_bits(crate::inkling2::DEFAULT_INK29).unwrap(), 0);
        assert_eq!(ink29_bits("none").unwrap(), 0);
        assert_eq!(
            ink29_bits("kx,rs,fq,mt").unwrap(),
            P29_KX | P29_RS | P29_FQ | P29_MT
        );
        assert!(ink29_bits("ls,b16").is_err());
        assert!(ink29_bits("i8in,i8o").is_err());
        assert!(ink29_bits("w4").is_err());
        // K slices: 3 at the local shapes (K 2,304: 48 stored blocks), 2 at K 3,072; only the
        // narrow outputs (the twin's law)
        assert_eq!(kx_slices(25, 512, 2304), Some(3));
        assert_eq!(kx_slices(65, 512, 2304), None);
        assert_eq!(kx_slices(256, 192, 2304), Some(3));
        assert_eq!(kx_slices(1024, 12, 2304), Some(3));
        assert_eq!(kx_slices(25, 1536, 2304), None);
        assert_eq!(kx_slices(25, 2304, 1536), None);
        assert_eq!(kx_slices(25, 12, 3072), Some(2));
        assert_eq!(bw_slices(2304), Some(3));
        assert_eq!(bw_slices(1536), Some(2));
        assert_eq!(bw_slices(1000), None);
        assert_eq!(bw_slices(4608), Some(6));
        assert_eq!(bw_slices(3072), None);
        assert_eq!(mt_rows(25), 16);
        assert_eq!(mt_rows(405), 32);
        assert_eq!(mt_rows(1024), 64);
    }

    #[test]
    fn ink60_the_f16_fold_is_an_arm_and_pfk_scores_every_row() {
        // INK60: `none` is the default (the control); `f16` the numerics arm
        assert_eq!(ink60_bits(crate::inkling2::DEFAULT_INK60).unwrap(), 0);
        assert_eq!(ink60_bits("none").unwrap(), 0);
        assert_eq!(ink60_bits("f16").unwrap(), P60_F16);
        assert!(ink60_bits("f8").is_err());
        assert!(PLUGINS.contains(&"ink_p60"));
        // the f16 cells take INK37's 64-row tile at the 2,048-row chunk (both record kinds); nv2 tiles
        // 256 columns, the MXFP8 body 128: both expert GEMMs' N are whole tiles
        assert_eq!(p37_rows(P37_MOE, 2048), Some(64));
        assert_eq!((2 * I) % 256, 0);
        assert_eq!(D % 256, 0);
        // pfk_rows: two rows, k 3, the reference ids -> argmax, lse, own top-3, logprobs at the ids
        let mut rows = vec![0f32; 2 * VOCAB];
        rows[7] = 5.0;
        rows[9] = 4.0;
        rows[3] = 4.0;
        rows[VOCAB + 100] = -1.0;
        rows[VOCAB + 200] = 2.0;
        let b: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut rf = vec![0i32; 2 * PFK_REF];
        rf[0] = 9;
        rf[PFK_REF] = 200;
        let out = pfk_rows(&b, 3, &rf);
        let rec = 2 + 2 * 3 + PFK_REF;
        assert_eq!(out.len(), 2 * rec * 4);
        let w = |r: usize, i: usize| {
            let o = (r * rec + i) * 4;
            [out[o], out[o + 1], out[o + 2], out[o + 3]]
        };
        assert_eq!(i32::from_le_bytes(w(0, 0)), 7);
        assert_eq!(i32::from_le_bytes(w(1, 0)), 200);
        let lse0 = f64::from(f32::from_le_bytes(w(0, 1)));
        let want = (5f64.exp() + 2.0 * 4f64.exp() + (VOCAB - 3) as f64).ln();
        assert!((lse0 - want).abs() < 1e-5, "{lse0} vs {want}");
        // own top-3 descending, ties by the lower id first
        assert_eq!(
            (1..4)
                .map(|q| i32::from_le_bytes(w(0, q + 1)))
                .collect::<Vec<_>>(),
            vec![7, 3, 9]
        );
        let lp9 = f64::from(f32::from_le_bytes(w(0, 2 + 2 * 3)));
        assert!((lp9 - (4.0 - want)).abs() < 1e-5);
        let lp200 = f64::from(f32::from_le_bytes(w(1, 2 + 2 * 3)));
        assert!(lp200 < 0.0 && lp200 > -13.0);
    }

    #[test]
    fn ink61_the_prefill_stack_letters_parse_and_ab_is_the_default() {
        assert_eq!(
            ink61_bits(crate::inkling2::DEFAULT_INK61).unwrap(),
            P61_MX8 | P61_RQ8,
            "the default is the stack a + b"
        );
        assert_eq!(crate::inkling2::INK61_CONTROL, "--ink-p61 none");
        assert_eq!(
            ink61_bits(crate::inkling2::INK61_CONTROL.trim_start_matches("--ink-p61 ")).unwrap(),
            0,
            "the rollback is the shipped bodies"
        );
        assert_eq!(ink61_bits("").unwrap(), 0);
        assert_eq!(ink61_bits("a").unwrap(), P61_MX8);
        assert_eq!(ink61_bits("b").unwrap(), P61_RQ8);
        assert_eq!(ink61_bits("ab").unwrap(), P61_MX8 | P61_RQ8);
        assert_eq!(ink61_bits("a,b").unwrap(), P61_MX8 | P61_RQ8);
        assert_eq!(ink61_bits("all").unwrap(), P61_MX8 | P61_RQ8);
        assert!(ink61_bits("c").is_err());
        assert!(ink61_bits("a,x").is_err());
        assert!(PLUGINS.contains(&"ink_p61"));
        // the MXFP8 GEMMs' N (2 I gate_up, D down) are whole 256-column tiles, K a whole 128-deep slab
        for n in [2 * I, D] {
            assert_eq!(n % P61_MX8_BN, 0);
        }
        for k in [I, D] {
            assert_eq!(k % 128, 0);
        }
    }

    #[test]
    fn ink62_the_nvfp4_moe_schedules_parse_and_w_is_the_default() {
        assert_eq!(ink62_bits(crate::inkling2::DEFAULT_INK62).unwrap(), P62_W);
        assert_eq!(crate::inkling2::INK62_CONTROL, "--ink-p62 none");
        assert_eq!(
            ink62_bits(crate::inkling2::INK62_CONTROL.trim_start_matches("--ink-p62 ")).unwrap(),
            0
        );
        assert_eq!(ink62_bits("").unwrap(), 0);
        assert_eq!(ink62_bits("p").unwrap(), P62_P);
        assert_eq!(ink62_bits("w").unwrap(), P62_W);
        assert_eq!(ink62_bits("t,p").unwrap(), P62_T | P62_P);
        assert_eq!(ink62_bits("all").unwrap(), P62_P | P62_W | P62_T);
        assert!(ink62_bits("q").is_err());
        assert!(PLUGINS.contains(&"ink_p62"));
        // one body a visit: w, then t, then p
        assert_eq!(p62_body(0), None);
        assert_eq!(p62_body(P62_P | P62_W).map(|b| b.0), Some("ink62_nv_w_g1"));
        assert_eq!(
            p62_body(ink62_bits("all").unwrap()).map(|b| b.0),
            Some("ink62_nv_w_g1")
        );
        assert_eq!(p62_body(P62_T | P62_P).map(|b| b.0), Some("ink62_nv_t_g1"));
        // N (2 I gate_up, D down) whole tiles of every body's columns, K whole 64-deep slabs
        for bits in [P62_P, P62_W, P62_T] {
            let (_, _, bn, rows, _) = p62_body(bits).unwrap();
            for n in [2 * I, D] {
                assert_eq!(n % bn, 0);
            }
            assert!(rows == 64 || rows == 128);
        }
        for k in [I, D] {
            assert_eq!(k % 64, 0);
        }
    }

    #[test]
    fn ink58_the_trunk_retiles_parse_and_all_is_the_default() {
        // INK59: `all` is the default; `INK58_CONTROL` (`--ink-p58 none`) = the rollback
        assert_eq!(
            ink58_bits(crate::inkling2::DEFAULT_INK58).unwrap(),
            P58_I8 | P58_BW,
            "the default is all"
        );
        assert_eq!(crate::inkling2::INK58_CONTROL, "--ink-p58 none");
        assert_eq!(
            ink58_bits(crate::inkling2::INK58_CONTROL.trim_start_matches("--ink-p58 ")).unwrap(),
            0,
            "the rollback is the shipped bodies"
        );
        assert_eq!(ink58_bits("none").unwrap(), 0);
        assert_eq!(ink58_bits("i8").unwrap(), P58_I8);
        assert_eq!(ink58_bits("bw").unwrap(), P58_BW);
        assert_eq!(ink58_bits("all").unwrap(), P58_I8 | P58_BW);
        assert_eq!(ink58_bits("i8,bw").unwrap(), P58_I8 | P58_BW);
        assert!(ink58_bits("i16").is_err());
        assert!(PLUGINS.contains(&"ink_p58"));
        // every local / global trunk shape the re-tiles take is whole 64-column tiles (sink keeps the parent)
        for n in [512u64, 1536, 192, 2304] {
            assert_eq!(n % P58_I8_TILE.1, 0);
            assert_eq!(n % P58_BW_COLS, 0);
        }
    }

    #[test]
    fn ink_num_parses_the_study_arms_and_i8r_r256_is_the_default() {
        // INK-ROTF: the default is the rotated per-row trunk; the rollback is `none`
        let d = ink_num_bits(crate::inkling2::DEFAULT_INK_NUM).unwrap();
        assert!(d.i8r && !d.i8c && d.rot == 256 && d.fa.is_none());
        assert_eq!(crate::inkling2::DEFAULT_INK_NUM, "i8r,r256");
        assert_eq!(crate::inkling2::INKROT_CONTROL, "--ink-num none");
        assert_eq!(
            ink_num_bits(crate::inkling2::INKROT_CONTROL.trim_start_matches("--ink-num ")).unwrap(),
            InkNum::default()
        );
        assert_eq!(ink_num_bits("none").unwrap(), InkNum::default());
        let n = ink_num_bits("q1p1,i8r").unwrap();
        assert_eq!(n.fa, Some("ink_num_fa_q1p1"));
        assert_eq!(n.fa4, Some("ink_num_fa4_q1p1"));
        assert!(n.i8r);
        assert_eq!(ink_num_bits("q2p0").unwrap().fa, Some("ink_num_fa_q2p0"));
        assert!(ink_num_bits("q1p0,q2p0").is_err());
        assert!(ink_num_bits("q3p0").is_err());
        // INK-ROT: i8c implies the per-row path; a rotation needs one of them; one rotation at a time
        let n = ink_num_bits("i8c,r256").unwrap();
        assert!(n.i8r && n.i8c && n.rot == 256);
        assert_eq!(ink_num_bits("i8r,r128").unwrap().rot, 128);
        assert!(ink_num_bits("r256").is_err());
        assert!(ink_num_bits("i8r,r128,r256").is_err());
        assert_eq!(ink_num_bits("i8r").unwrap().rot, 0);
    }

    #[test]
    fn inkrotf_a_missing_or_unbound_overlay_stands_down_to_the_rollback() {
        // the stand-down: per-row + rotation off (= the rollback), an attention variant kept
        let d = ink_num_bits(crate::inkling2::DEFAULT_INK_NUM).unwrap();
        assert_eq!(rot_fallback(d), InkNum::default());
        let q = ink_num_bits("q1p1,i8c,r256").unwrap();
        assert_eq!(rot_fallback(q), ink_num_bits("q1p1").unwrap());
        // the bind: every record of the rank names the served pack's sha256
        let rec = |sha: &str| Rec {
            file: String::new(),
            offset: 0,
            length: 0,
            stride: 0,
            count: 1,
            sha256: sha.into(),
        };
        let q0 = "language_model.model.layers.0.self_attn.q_proj.weight";
        let mut recs = BTreeMap::new();
        recs.insert(q0.to_string(), rec("aa"));
        let man = serde_json::json!({"tensors": [
            {"tensor": q0, "rank": 0, "src_sha256": "aa"},
            {"tensor": q0, "rank": 1, "src_sha256": "bb"}
        ]});
        assert_eq!(rot_bind(&man, &recs, 0).unwrap(), 1);
        // another pack's bytes, a record the pack lacks, an overlay without this rank: no bind
        recs.insert(q0.to_string(), rec("cc"));
        assert!(rot_bind(&man, &recs, 0).is_err());
        assert!(rot_bind(&man, &BTreeMap::new(), 0).is_err());
        assert!(rot_bind(&man, &recs, 2).is_err());
        assert!(rot_bind(&serde_json::json!({}), &recs, 0).is_err());
    }

    #[test]
    fn ink26_the_prefill_trunk_iu8_is_the_default_and_f32_is_the_control_with_its_launch_law() {
        assert!(prefill_trunk(crate::inkling2::DEFAULT_INK_PREFILL_TRUNK).unwrap());
        assert!(prefill_trunk("iu8").unwrap());
        assert!(!prefill_trunk("f32").unwrap());
        assert!(prefill_trunk("int8").is_err());
        // one 16-column n-tile x up to 16 m-tiles a workgroup, one m-tile a wave
        assert_eq!(i8_grid(25, 1536), ([96, 1, 1], 64));
        assert_eq!(i8_grid(117, 12), ([1, 1, 1], 256));
        assert_eq!(i8_grid(256, 2304), ([144, 1, 1], 512));
        assert_eq!(i8_grid(405, 512), ([32, 2, 1], 512));
        assert_eq!(i8_grid(1024, 192), ([12, 4, 1], 512));
        for m in 9..=2048u64 {
            let (g, b) = i8_grid(m, 1536);
            assert!(g[1] * u64::from(b / 32) * 16 >= m && b <= 512 && b % 32 == 0);
        }
    }

    #[test]
    fn ink15_the_prefill_gemm_pf_is_the_default_its_tile_fills_the_card_and_base_is_the_control() {
        assert_eq!(prefill_gemm("base").unwrap(), (false, false, false));
        assert_eq!(prefill_gemm("pf").unwrap(), (true, false, false));
        assert_eq!(prefill_gemm("cl").unwrap(), (true, true, false));
        assert_eq!(prefill_gemm("clp").unwrap(), (true, true, true));
        assert!(prefill_gemm("x").is_err());
        assert!(
            prefill_gemm(crate::inkling2::DEFAULT_INK_PREFILL_GEMM)
                .unwrap()
                .0
        );
        // a 26-row chunk at N 1,536 / 512: 16-row tiles (the 64 x 64 parent ran 24 workgroups)
        assert_eq!(pf_tile(26, 1536), (16, 32));
        assert_eq!(pf_tile(26, 512), (16, 32));
        // a 1,024-row chunk keeps the parent's 64 x 64 tile
        assert_eq!(pf_tile(1024, 4352), (64, 64));
        for m in [9u64, 17, 33, 100, 406, 1024] {
            for n in [12u64, 192, 512, 1536, 2304, 4352, 100_512] {
                let (tm, tn) = pf_tile(m, n);
                assert!(tm == 16 || m >= tm * 3 / 4, "{m} x {n}: {tm}");
                assert!([32, 64].contains(&tn));
            }
        }
    }

    #[test]
    fn inkfar_fr_is_the_default_its_rollback_is_inkwvflips_set_and_its_object_is_listed() {
        let d = fuse_bits(crate::inkling2::DEFAULT_INK_FUSE).unwrap();
        // INK-FRFLIP: fr is in the default; the rollback names INK-WVFLIP's set (no fr bit = ink_fa35_wm128)
        assert_eq!(d & FUSE_FR, FUSE_FR, "fr is the default since INK-FRFLIP");
        assert_eq!(
            crate::inkling2::INKFAR_CONTROL,
            "--ink-fuse all17,cl8,r1,p30,l1,mq,l2,gv,g2,mg,dw,wv"
        );
        let r =
            fuse_bits(crate::inkling2::INKFAR_CONTROL.trim_start_matches("--ink-fuse ")).unwrap();
        assert_eq!(r & FUSE_FR, 0);
        assert_eq!(d & !FUSE_FR, r);
        assert_eq!(fuse_bits("fr").unwrap(), FUSE_FR);
        // a fresh bit: no other fuse bit shares it
        let others = FUSE_ALL17
            | FUSE_KVC
            | FUSE_G16
            | FUSE_XL
            | FUSE_CL8
            | FUSE_R1
            | FUSE_XS2
            | FUSE_P30
            | FUSE_WT
            | FUSE_L1
            | FUSE_GV
            | FUSE_L2
            | FUSE_L2P
            | FUSE_G2
            | FUSE_MQ
            | FUSE_MG
            | FUSE_DW
            | FUSE_WV;
        assert_eq!(others & FUSE_FR, 0);
        assert_eq!(FUSE_FR.count_ones(), 1);
        assert!(PLUGINS.contains(&"ink_far"));
    }

    #[test]
    fn inkmsg_mg_is_the_default_and_its_rollback_is_ink_s2s_set() {
        assert_eq!(fuse_bits("mg").unwrap(), FUSE_MG);
        let d = fuse_bits(crate::inkling2::DEFAULT_INK_FUSE).unwrap();
        // INK-MSG2: mg is in the default; the rollback names INK-S2's set (no mg bit)
        assert_eq!(d & FUSE_MG, FUSE_MG);
        assert_eq!(
            crate::inkling2::INKMSG_CONTROL,
            "--ink-fuse all17,cl8,r1,p30,l1,mq,l2,gv,g2"
        );
        assert_eq!(
            d & !FUSE_MG & !FUSE_DW & !FUSE_WV & !FUSE_FR,
            fuse_bits(crate::inkling2::INKMSG_CONTROL.trim_start_matches("--ink-fuse ")).unwrap()
        );
        // a distinct bit, past every other token's
        assert_eq!(
            FUSE_MG & (FUSE_ALL17 | FUSE_MQ | FUSE_G2 | FUSE_L2P | FUSE_L2 | FUSE_GV),
            0
        );
        // INK-MSG2: fuse only at >= 128 rows (the served 33..127-row band keeps the 3-launch chain)
        assert_eq!(MG_MIN_ROWS, 127);
    }

    #[test]
    fn inkwave_wv_is_a_distinct_bit_in_the_default_and_its_pend_carries_the_call() {
        assert_eq!(fuse_bits("wv").unwrap(), FUSE_WV);
        let d = fuse_bits(crate::inkling2::DEFAULT_INK_FUSE).unwrap();
        // INK-WVFLIP: wv is in the default (with dw, which it rides); the rollback names DMA-WIRE2's set (no wv bit)
        assert_eq!(d & (FUSE_WV | FUSE_DW), FUSE_WV | FUSE_DW);
        assert_eq!(
            crate::inkling2::INKWAVE_CONTROL,
            "--ink-fuse all17,cl8,r1,p30,l1,mq,l2,gv,g2,mg,dw"
        );
        let r =
            fuse_bits(crate::inkling2::INKWAVE_CONTROL.trim_start_matches("--ink-fuse ")).unwrap();
        assert_eq!(r & FUSE_WV, 0);
        assert_eq!(d & !FUSE_WV & !FUSE_FR, r);
        assert_eq!(FUSE_WV & (FUSE_DW | FUSE_MG | FUSE_L2 | FUSE_ALL17), 0);
        // a pair needs two wire-sized hg chunks
        assert!(DW_MIN_ROWS.max(HG_MIN_ROWS) <= 2048 && 2048 <= P55_ROWS);
        let p = WvPend::Moe {
            l: 3,
            resid: 1,
            own2: 2,
            s: 7,
            s3i: 4,
            s3o: 5,
        };
        assert!(matches!(p, WvPend::Moe { s: 7, .. }));
    }

    #[test]
    fn dmawire2_dw_stands_down_by_name_off_its_law_never_fatal() {
        assert_eq!(dw_stand_down(Some(3), 0, true), None);
        assert!(dw_stand_down(Some(3), 0, false).is_some_and(|w| w.contains("gemm")));
        assert!(dw_stand_down(Some(2), 0, true).is_some_and(|w| w.contains("c16")));
        assert!(dw_stand_down(None, 0, true).is_some_and(|w| w.contains("c16")));
        assert!(dw_stand_down(Some(3), P36_OV, true).is_some_and(|w| w.contains("ov")));
    }

    #[test]
    fn dmawire_dw_parses_is_a_distinct_bit_and_cuts_two_slabs_of_64_row_multiples() {
        assert_eq!(fuse_bits("dw").unwrap(), FUSE_DW);
        let d = fuse_bits(crate::inkling2::DEFAULT_INK_FUSE).unwrap();
        // DMA-WIRE2: dw is in the default; the rollback names INK-MSG2's set (no dw bit)
        assert_eq!(d & FUSE_DW, FUSE_DW);
        assert_eq!(
            crate::inkling2::DMAWIRE_CONTROL,
            "--ink-fuse all17,cl8,r1,p30,l1,mq,l2,gv,g2,mg"
        );
        assert_eq!(
            d & !FUSE_DW & !FUSE_WV & !FUSE_FR,
            fuse_bits(crate::inkling2::DMAWIRE_CONTROL.trim_start_matches("--ink-fuse ")).unwrap()
        );
        assert_eq!(
            FUSE_DW & (FUSE_ALL17 | FUSE_MQ | FUSE_G2 | FUSE_L2P | FUSE_L2 | FUSE_GV | FUSE_MG),
            0
        );
        assert!(PLUGINS.contains(&"ink_dw"));
        // DMA-WIRE2: the last slab's consumer acks from its last workgroup after a barrier (no early exit)
        assert_eq!(D % 256, 0);
        // every chunk the wire takes splits in exactly two slabs, each > MG_MIN_ROWS rows (the
        // message gate runs ink_mg on both, as on the whole chunk), the second a 64-row multiple
        for t in DW_MIN_ROWS..=P55_ROWS {
            let s0 = Card::dw_cut(t);
            let c = saber_hip::dw_cut(t, s0).unwrap();
            assert_eq!(c.len(), 2, "t {t}");
            assert_eq!(s0 % 64, 0, "t {t}");
            assert_eq!((s0 * D * 2) % saber_hip::DW_ALIGN, 0, "t {t}");
            assert!(s0 > MG_MIN_ROWS && c[1].1 - c[1].0 >= s0, "t {t}");
        }
    }

    #[test]
    fn ink16_the_column_lane_cells_cover_the_short_prompt_band_and_leave_the_rest_to_pf() {
        // the decode GEMV owns m <= 8; past 256 rows the pf tile (unmeasured for cl)
        assert_eq!(cl_pick(8, 1536), None);
        assert_eq!(cl_pick(257, 1536), None);
        assert_eq!(cl_pick(26, 32), Some((1, 1)));
        assert_eq!(cl_pick(26, 512), Some((2, 1)));
        assert_eq!(cl_pick(85, 192), Some((2, 2)));
        assert_eq!(cl_pick(117, 1536), Some((4, 2)));
        for m in 9..=256u64 {
            for n in [12u64, 32, 192, 512, 1536, 2304, 4352, 100_512] {
                let (rm, rn) = cl_pick(m, n).unwrap();
                // a symbol the object carries
                assert!(
                    [(1, 1), (2, 1), (4, 1), (8, 1), (2, 2), (4, 2)].contains(&(rm, rn)),
                    "{m} x {n}"
                );
            }
        }
    }

    #[test]
    fn inkl1_the_fused_back_half_is_a_fuse_bit_its_object_is_loaded_and_its_control_is_named() {
        // INKL1: `l1` is its own bit (the default since INKL1's flip); the control = the default set without it
        assert_eq!(fuse_bits("l1").unwrap(), FUSE_L1);
        assert_eq!(FUSE_L1 & FUSE_ALL17, 0);
        assert_eq!(
            fuse_bits("all17,cl8,r1,p30,l1").unwrap() & !FUSE_L1,
            fuse_bits(crate::inkling2::INKL1_CONTROL.trim_start_matches("--ink-fuse ")).unwrap()
        );
        assert!(PLUGINS.contains(&"ink_l1"));
        for k in ["ink_l1_gu", "ink_l1_dn", "ink_l1_dn_push"] {
            assert!(saber_kernels::abi::signature_for(k).is_some(), "{k}");
        }
    }

    #[test]
    fn inkl2_the_visit_scratch_is_an_arm_and_its_poison_needs_it() {
        // INK-L2: `l2` / `l2p` are their own bits; `l2` is in the default since INK-S2 (the poison control is
        // not), the poison control needs the arm
        assert_eq!(fuse_bits("l2").unwrap(), FUSE_L2);
        assert_eq!(fuse_bits("l2,l2p").unwrap(), FUSE_L2 | FUSE_L2P);
        assert!(fuse_bits("l2p").is_err());
        assert_eq!(
            (FUSE_L2 | FUSE_L2P) & fuse_bits(crate::inkling2::DEFAULT_INK_FUSE).unwrap(),
            FUSE_L2
        );
        assert_eq!(
            (FUSE_L2 | FUSE_L2P)
                & (FUSE_ALL17 | FUSE_CL8 | FUSE_R1 | FUSE_P30 | FUSE_WT | FUSE_L1 | FUSE_GV),
            0
        );
        // the slab holds TP1's widest decode-tile back half (t 32, 128 local experts, 16-row tiles)
        let rows = 32 * 8 + 16 * 128;
        assert!(rows * (2 * I * 2 + D * 2 + I + (2 * I / 64) * 4) + 4 * 256 <= L2_SCR_BYTES);
    }

    #[test]
    fn inkg2_the_split_walk_gemvs_are_an_arm_and_each_twin_has_its_parents_signature() {
        // INK-GEMV2: `g2` is its own bit (in the default since INK-S2), the four 64-wide twins map 1:1 from the
        // parents AND from gv's twins (g2 takes precedence when both are set)
        assert_eq!(fuse_bits("g2").unwrap(), FUSE_G2);
        assert_eq!(
            FUSE_G2 & fuse_bits(crate::inkling2::DEFAULT_INK_FUSE).unwrap(),
            FUSE_G2
        );
        assert_eq!(
            FUSE_G2
                & (FUSE_ALL17
                    | FUSE_CL8
                    | FUSE_R1
                    | FUSE_P30
                    | FUSE_WT
                    | FUSE_L1
                    | FUSE_GV
                    | FUSE_L2
                    | FUSE_L2P),
            0
        );
        assert!(PLUGINS.contains(&"ink_g2"));
        for (p, t) in [
            ("ink_gemv_f32_w8", "ink_g2_f32_w8"),
            ("ink_gemv_gate_f32_w8", "ink_g2_gate_f32_w8"),
            ("ink_gemv_gate_push_w8", "ink_g2_gate_push_w8"),
            ("ink_gemv3_f32_w8", "ink_g2v3_f32_w8"),
        ] {
            assert_eq!(g2_twin(p), Some(t));
            assert_eq!(g2_twin(gv_twin(p).unwrap()), Some(t));
            let (sp, st) = (
                saber_kernels::abi::signature_for(p).expect(p),
                saber_kernels::abi::signature_for(t).expect(t),
            );
            assert!(std::ptr::eq(sp, st), "{t} carries {p}'s signature");
        }
        for p in [
            "ink_gemv_n16_f32_w8",
            "ink_gemv_gate_push_n16_w8",
            "ink_gemm_f32_w8",
        ] {
            assert_eq!(g2_twin(p), None);
        }
    }

    #[test]
    fn fnmqflat_the_global_back_half_is_an_arm_that_needs_l1_and_carries_l1s_signatures() {
        // FN-MQFLAT: `mq` is its own bit (the default since the FN-MQFLAT flip; the rollback names INKL1's set),
        // needs `l1`, its object is loaded, and each twin carries its ink_l1 parent's signature
        // (INK-S2 / INK-MSG2: the default also carries l2, gv, g2, mg; the mq law reads it without them = INKS2_CONTROL's set)
        let mq = fuse_bits(crate::inkling2::DEFAULT_INK_FUSE).unwrap()
            & !(FUSE_L2 | FUSE_GV | FUSE_G2 | FUSE_MG | FUSE_DW | FUSE_WV | FUSE_FR);
        assert_eq!(mq & FUSE_MQ, FUSE_MQ);
        assert_eq!(
            crate::inkling2::INKMQ_CONTROL,
            "--ink-fuse all17,cl8,r1,p30,l1"
        );
        assert_eq!(
            FUSE_MQ
                & fuse_bits(crate::inkling2::INKMQ_CONTROL.trim_start_matches("--ink-fuse "))
                    .unwrap(),
            0
        );
        assert_eq!(
            mq & !FUSE_MQ,
            fuse_bits(crate::inkling2::INKMQ_CONTROL.trim_start_matches("--ink-fuse ")).unwrap()
        );
        assert_eq!(
            FUSE_MQ
                & (FUSE_ALL17
                    | FUSE_CL8
                    | FUSE_R1
                    | FUSE_P30
                    | FUSE_WT
                    | FUSE_L1
                    | FUSE_GV
                    | FUSE_L2
                    | FUSE_L2P
                    | FUSE_G2),
            0
        );
        assert!(
            fuse_bits("all17,cl8,r1,p30,mq").is_err(),
            "mq without l1 is refused"
        );
        assert!(PLUGINS.contains(&"ink_l1mq"));
        for (p, t) in [
            ("ink_l1_gu", "ink_l1mq_gu"),
            ("ink_l1_dn", "ink_l1mq_dn"),
            ("ink_l1_dn_push", "ink_l1mq_dn_push"),
        ] {
            let (sp, st) = (
                saber_kernels::abi::signature_for(p).expect(p),
                saber_kernels::abi::signature_for(t).expect(t),
            );
            assert!(std::ptr::eq(sp, st), "{t} carries {p}'s signature");
        }
    }

    #[test]
    fn inkgv_the_branchless_gemvs_are_an_arm_and_each_twin_has_its_parents_signature() {
        // INK-GEMV: `gv` is its own bit (in the default since INK-S2), the four 64-wide twins map 1:1
        assert_eq!(fuse_bits("gv").unwrap(), FUSE_GV);
        assert_eq!(
            FUSE_GV & fuse_bits(crate::inkling2::DEFAULT_INK_FUSE).unwrap(),
            FUSE_GV
        );
        assert_eq!(
            FUSE_GV & (FUSE_ALL17 | FUSE_CL8 | FUSE_R1 | FUSE_P30 | FUSE_WT | FUSE_L1),
            0
        );
        assert!(PLUGINS.contains(&"ink_gv"));
        for (p, t) in [
            ("ink_gemv_f32_w8", "ink_gv_f32_w8"),
            ("ink_gemv_gate_f32_w8", "ink_gv_gate_f32_w8"),
            ("ink_gemv_gate_push_w8", "ink_gv_gate_push_w8"),
            ("ink_gemv3_f32_w8", "ink_gv3_f32_w8"),
        ] {
            assert_eq!(gv_twin(p), Some(t));
            let (sp, st) = (
                saber_kernels::abi::signature_for(p).expect(p),
                saber_kernels::abi::signature_for(t).expect(t),
            );
            assert!(std::ptr::eq(sp, st), "{t} carries {p}'s signature");
        }
        for p in [
            "ink_gemv_n16_f32_w8",
            "ink_gemv_gate_push_n16_w8",
            "ink_gemm_f32_w8",
        ] {
            assert_eq!(gv_twin(p), None);
        }
    }

    #[test]
    fn ink11_the_fuse_flag_defaults_to_all11_and_names_its_parts() {
        // INK11: the Inkling default (the user's authorisation, every gate green); `all` =
        // INK10's set (the control), `off` = INK9's chain
        assert_eq!(
            crate::inkling2::InkFlags::default().ink_fuse,
            "all17,cl8,r1,p30,l1,mq,l2,gv,g2,mg,dw,wv,fr"
        );
        // INK-S2: l2, gv and g2 are the default; the rollback names FN-MQFLAT's set (none of the three bits)
        assert_eq!(
            crate::inkling2::INKS2_CONTROL,
            "--ink-fuse all17,cl8,r1,p30,l1,mq"
        );
        assert_eq!(
            fuse_bits(crate::inkling2::DEFAULT_INK_FUSE).unwrap()
                & !(FUSE_L2 | FUSE_GV | FUSE_G2 | FUSE_MG | FUSE_DW | FUSE_WV | FUSE_FR),
            fuse_bits(crate::inkling2::INKS2_CONTROL.trim_start_matches("--ink-fuse ")).unwrap()
        );
        // INKP30R: p30 is in the default; its rollback names INK30's set (no p30 bit)
        assert_eq!(crate::inkling2::INKP30R_CONTROL, "--ink-fuse all17,cl8,r1");
        assert_eq!(
            fuse_bits(crate::inkling2::DEFAULT_INK_FUSE).unwrap()
                & !(FUSE_P30
                    | FUSE_L1
                    | FUSE_MQ
                    | FUSE_L2
                    | FUSE_GV
                    | FUSE_G2
                    | FUSE_MG
                    | FUSE_DW
                    | FUSE_WV
                    | FUSE_FR),
            fuse_bits("all17,cl8,r1").unwrap()
        );
        // INKL1: l1 is the default; the rollback names INKP30R's set (no l1 bit)
        assert_eq!(
            crate::inkling2::INKL1_CONTROL,
            "--ink-fuse all17,cl8,r1,p30"
        );
        assert_eq!(
            fuse_bits(crate::inkling2::DEFAULT_INK_FUSE).unwrap()
                & !(FUSE_L1
                    | FUSE_MQ
                    | FUSE_L2
                    | FUSE_GV
                    | FUSE_G2
                    | FUSE_MG
                    | FUSE_DW
                    | FUSE_WV
                    | FUSE_FR),
            fuse_bits("all17,cl8,r1,p30").unwrap()
        );
        assert_ne!(
            fuse_bits(crate::inkling2::DEFAULT_INK_FUSE).unwrap() & FUSE_L1,
            0
        );
        assert_eq!(crate::inkling2::InkFlags::default().ink_sampler, "seam");
        assert_eq!(
            fuse_bits("all11").unwrap(),
            FUSE_ALL10 | FUSE_MDEP | FUSE_QKV
        );
        assert!(fuse_bits("kvc").is_err());
        assert_eq!(fuse_bits("all11,kvc").unwrap() & FUSE_KVC, FUSE_KVC);
        assert_eq!(fuse_bits("off").unwrap(), 0);
        assert_eq!(
            fuse_bits("all").unwrap(),
            FUSE_X | FUSE_ROUTE | FUSE_GEMV | FUSE_MSG
        );
        assert_eq!(fuse_bits("x,route").unwrap(), FUSE_X | FUSE_ROUTE);
        assert!(fuse_bits("everything").is_err());
        // two push sites, the flags / counters inside a site, the route + msg counters after
        const { assert!(FZ_CTR + 1024 <= FZ_SITE && FZ_MSG + 4 * 24 <= FZ_BYTES && FZ_ARRIVE < FZ_MSG) };
    }

    #[test]
    fn ink17_vt_is_an_arm_on_the_fused_form_and_its_counter_has_its_own_word() {
        // INK17: the fused T-row verify is an ARM (`all11` stays the default and the control);
        // it needs the fused form (`x`)
        assert_eq!(fuse_bits("all11,vt").unwrap(), FUSE_ALL11 | FUSE_VT);
        // INK19: `cl8` is an arm, outside every named set
        assert_eq!(fuse_bits("all17,cl8").unwrap(), FUSE_ALL17 | FUSE_CL8);
        assert_eq!(FUSE_ALL17 & FUSE_CL8, 0);
        // INK28: the one-workgroup route and the batched-reduction consumer are arms off the default
        assert_eq!(
            fuse_bits("all17,cl8,r1,xs2").unwrap(),
            FUSE_ALL17 | FUSE_CL8 | FUSE_R1 | FUSE_XS2
        );
        assert_eq!((FUSE_ALL17 | FUSE_CL8) & (FUSE_R1 | FUSE_XS2), 0);
        assert!(fuse_bits("r1").is_err());
        // INK30: the latency twins are an arm off the default, a bit of their own
        assert_eq!(
            fuse_bits("all17,cl8,r1,p30").unwrap(),
            FUSE_ALL17 | FUSE_CL8 | FUSE_R1 | FUSE_P30
        );
        assert_eq!((FUSE_ALL17 | FUSE_CL8 | FUSE_R1 | FUSE_XS2) & FUSE_P30, 0);
        assert!(fuse_bits("xs2").is_err());
        assert_eq!(fuse_bits("all11").unwrap() & FUSE_VT, 0);
        assert_eq!(fuse_bits("all17").unwrap(), FUSE_ALL11 | FUSE_VT | FUSE_RT);
        assert!(fuse_bits("vt").is_err());
        assert!(fuse_bits("route,vt").is_err());
        assert!(PLUGINS.contains(&"ink_vt"));
        assert!(PLUGINS.contains(&"ink_dr2"));
        const { assert!(FZ_MSG + 4 * 24 <= FZ_VT && FZ_VT + 4 <= FZ_RT && FZ_RT + 4 * 8 <= FZ_BYTES) };
        assert_eq!(fuse_bits("all11,rt").unwrap(), FUSE_ALL11 | FUSE_RT);
        assert!(fuse_bits("x,rt").is_err());
        assert_eq!(fuse_bits("all11,g16").unwrap(), FUSE_ALL11 | FUSE_G16);
        assert!(fuse_bits("x,g16").is_err());
    }

    #[test]
    fn ink7_the_schedule_is_48_visits_and_noloop_24() {
        assert_eq!(schedule(false).len(), 48);
        assert_eq!(schedule(true).len(), 24);
        assert_eq!(schedule(false)[6..18], (6..18).collect::<Vec<_>>()[..]);
    }

    #[test]
    fn ink_rot_every_ink_num_symbol_resolves_to_a_listed_object() {
        // host-only: every body `--ink-num` can route (attention twins, the per-row quantizers incl.
        // INK-ROT's rotated ones, the per-row trunk tiles) is declared by a PLUGINS object's manifest
        let pre = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../prebuilt/gfx1201");
        let mut names = std::collections::HashSet::new();
        for p in PLUGINS {
            let m = saber_kernels::manifest::Manifest::load(pre.join(format!("{p}.manifest.toml")))
                .unwrap();
            names.extend(m.kernel.into_iter().map(|k| k.name));
        }
        let mut syms: Vec<String> = vec![
            "ink_num_q8r".into(),
            "ink_num_i8r_m2n1_g4x4_b".into(),
            "ink_num_i8r_m2n1_g4x4_c".into(),
        ];
        for b in [128, 256] {
            let n = ink_num_bits(&format!("i8c,r{b}")).unwrap();
            assert_eq!(n.rot, b);
            syms.push(format!("ink_rot_q8r_h{b}"));
        }
        for a in ["q0p1", "q1p0", "q1p1", "q2p0", "q2p1", "q2p2"] {
            let n = ink_num_bits(a).unwrap();
            syms.push(n.fa.unwrap().into());
            syms.push(n.fa4.unwrap().into());
        }
        for s in &syms {
            assert!(names.contains(s), "{s}: in none of PLUGINS {PLUGINS:?}");
        }
    }

    #[test]
    fn ink7_the_kernargs_pack_at_the_manifest_offsets() {
        // host-only: the manifests of the frozen objects; every body the executor names is declared
        let pre = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../prebuilt/gfx1201");
        for p in PLUGINS {
            let m = saber_kernels::manifest::Manifest::load(pre.join(format!("{p}.manifest.toml")))
                .unwrap();
            assert!(!m.kernel.is_empty(), "{p}");
        }
        let m =
            saber_kernels::manifest::Manifest::load(pre.join("ink_loop.manifest.toml")).unwrap();
        let d = m
            .kernel
            .iter()
            .find(|k| k.name == "ink_depth_attend")
            .unwrap();
        let ex: Vec<_> = d
            .arg
            .iter()
            .filter(|a| !a.value_kind.starts_with("hidden"))
            .collect();
        assert_eq!(ex[0].size, 160, "8 states + 4 queries + 4 outs + 4 gains");
        let s = m.kernel.iter().find(|k| k.name == "ink_softcap").unwrap();
        let ex: Vec<_> = s
            .arg
            .iter()
            .filter(|a| !a.value_kind.starts_with("hidden"))
            .collect();
        assert_eq!(ex[1].size, 8, "the element count is a long");
    }

    /// INK41: the one-card view reads the TP=2 pack's bytes whole: every dense tensor == the TP=2
    /// reader's halves assembled, the 8-bit trunk re-joined == the TP=2 overlay's rank records
    /// joined by hand (row halves and column halves), the split / rank forms refused by name.
    #[test]
    fn ink41_the_one_card_view_reads_the_two_card_bytes_whole() {
        let (vdir, tdir) = (
            Path::new("/mnt/nvme/models/ink2-pack-nv-tp1"),
            Path::new("/mnt/nvme/models/ink2-pack-nv"),
        );
        if !vdir.join("trunk8.json").is_file() || !tdir.join("trunk8/manifest.json").is_file() {
            eprintln!("skip: {} absent", vdir.display());
            return;
        }
        let pv = crate::inkling2::open_pack(vdir, 1).unwrap();
        let p2 = crate::inkling2::open_pack(tdir, 2).unwrap();
        assert!(pv.view && !p2.view);
        assert_eq!(
            pv.blobs.canonicalize().unwrap(),
            tdir.canonicalize().unwrap()
        );
        assert_eq!(
            (pv.ckpt.clone(), pv.plan_sha256.clone()),
            (p2.ckpt.clone(), p2.plan_sha256.clone())
        );
        let rv = PackReader::open(&pv).unwrap();
        let r2 = PackReader::open(&p2).unwrap();
        assert_eq!(rv.recs[0].len(), 645);
        assert!(rv.recs[1].is_empty() && rv.recs[2].is_empty());
        for n in [
            "model.layers.3.self_attn.q_proj.weight",
            "model.layers.3.self_attn.o_proj.weight",
            "model.layers.5.self_attn.k_sconv.static_weight",
            "model.layers.0.self_attn.rel_scale",
            "model.embed_norm.weight",
        ] {
            assert_eq!(
                rv.tensor(n, None).unwrap(),
                r2.tensor(n, None).unwrap(),
                "{n}"
            );
        }
        let e = rv
            .tensor("model.layers.3.self_attn.q_proj.weight", Some(0))
            .unwrap_err()
            .to_string();
        assert!(e.contains("one-card view"), "{e}");
        // the 8-bit trunk: the view's whole tensors vs the TP=2 overlay's rank records
        let w8 = crate::inkling2::InkFlags {
            ink_trunk: Some("w8-head".into()),
            ..Default::default()
        };
        let rv = rv.with_trunk(&w8, vdir, false).unwrap();
        let r2 = r2.with_trunk(&w8, tdir, true).unwrap();
        for (n, axis) in [
            ("model.layers.3.self_attn.q_proj.weight", 0),
            ("model.layers.3.self_attn.o_proj.weight", 1),
            ("model.layers.20.self_attn.v_proj.weight", 0),
        ] {
            let (c, s, sh) = rv.tensor_w8(n, None, false).unwrap().unwrap();
            let (c0, s0, sh0) = r2.tensor_w8(n, Some(0), false).unwrap().unwrap();
            let (c1, s1, sh1) = r2.tensor_w8(n, Some(1), false).unwrap().unwrap();
            let join = |a: &[u8], b: &[u8], n0: usize, n1: usize| -> Vec<u8> {
                if axis == 0 {
                    [a, b].concat()
                } else {
                    (0..sh0[0] as usize)
                        .flat_map(|i| {
                            a[i * n0..(i + 1) * n0]
                                .iter()
                                .chain(&b[i * n1..(i + 1) * n1])
                                .copied()
                        })
                        .collect()
                }
            };
            let (k0, k1) = (sh0[1] as usize, sh1[1] as usize);
            assert_eq!(c, join(&c0, &c1, k0, k1), "{n} codes");
            assert_eq!(s, join(&s0, &s1, k0 / 16, k1 / 16), "{n} scales");
            assert_eq!(
                sh,
                if axis == 0 {
                    vec![sh0[0] + sh1[0], sh0[1]]
                } else {
                    vec![sh0[0], sh0[1] + sh1[1]]
                }
            );
        }
        assert!(rv
            .tensor_w8("lm_head.weight", None, true)
            .unwrap()
            .is_some());
        // a rank's record is not the view's form; the global layers stay bf16 (the overlay's policy)
        assert!(rv
            .tensor_w8("model.layers.3.self_attn.q_proj.weight", Some(0), false)
            .is_err());
        assert!(rv
            .tensor_w8("model.layers.5.self_attn.q_proj.weight", None, false)
            .unwrap()
            .is_none());
        // the harness form's default stands down to bf16 on the view; the served form takes w8-head
        let f = crate::inkling2::InkFlags::default();
        let pv = crate::inkling2::open_pack(vdir, 1).unwrap();
        assert!(PackReader::open(&pv)
            .unwrap()
            .with_trunk(&f, vdir, false)
            .unwrap()
            .t8
            .is_none());
        let t8 = PackReader::open(&pv)
            .unwrap()
            .with_trunk(&f, vdir, true)
            .unwrap()
            .t8
            .unwrap();
        assert!(t8.head && t8.whole.len() == 141);
    }
}
