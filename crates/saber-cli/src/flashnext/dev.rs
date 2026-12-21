//! One rank on its card: the arena allocation, the eager launch of an emitted list (the seeds
//! first, then every launch in order on the rank's compute stream), the per-op timing arm, and the
//! two-rank reduce on the 27B's certified AR kernels at the 27B's band.

use anyhow::Context;
use saber_exec::loader::FunctionTable;
use saber_hip::{
    DeviceAddr, DevicePtr, Event, EventFlags, HipThread, Job, MallocFlags, Stream, StreamFlags,
};
use saber_model::qwen4_exp::layer_graph::Group;

use super::exec::{geo_h, geo_w, Emitter, FarChan, H512Chan, HcPre, Reduce, RpChan, SdmaPend, EPS};

/// QW4-WP1c: the hidden the device-reduce kernels' grids are built at (FAR_SLICES x 128,
/// MIX_WGS x 64; the payload capacities): Flash-Next's 2,560. At another hidden the far / mix /
/// low-latency routes stand down (counted) until WP2b's twins carry that hidden.
pub const KERNEL_H: u64 = 2560;
use super::kern::{ArenaSizes, Arg, RecAux};

/// The 27B's reduce rules (`saber_gfx1201.toml [ar]`), the constants the harness's `ArPair` used.
#[derive(Debug, Clone, Copy)]
pub struct ArRules {
    pub quant_min_bytes: u64,
    pub min_nb: u64,
    pub max_nb: u64,
    pub max_nb_exact: u64,
    pub words_per_block: u64,
    pub max_blocks: u64,
    pub threads: u64,
    pub drain: i32,
    pub acq: i32,
    pub group: u64,
    pub chunk_groups_even_bits: u64,
}

impl ArRules {
    /// FN13's boundary-law arm: every reduce on the EXACT kernel (the wht6 band switched off).
    #[must_use]
    pub fn exact_all(mut self) -> ArRules {
        self.quant_min_bytes = u64::MAX;
        self
    }
    pub fn prod() -> anyhow::Result<ArRules> {
        let t: toml::Value = toml::from_str(saber_kernels::saber::PROD_RULES_TEXT)?;
        let a = t.get("ar").context("[ar]")?;
        let g = |k: &str| -> anyhow::Result<i64> {
            a.get(k)
                .and_then(toml::Value::as_integer)
                .with_context(|| format!("ar.{k}"))
        };
        Ok(ArRules {
            quant_min_bytes: g("quant_min_bytes")? as u64,
            min_nb: g("min_nb")? as u64,
            max_nb: g("max_nb")? as u64,
            max_nb_exact: g("max_nb_exact")? as u64,
            words_per_block: g("words_per_block")? as u64,
            max_blocks: g("max_blocks")? as u64,
            threads: g("threads")? as u64,
            drain: g("drain")? as i32,
            acq: g("acq")? as i32,
            group: g("group")? as u64,
            chunk_groups_even_bits: g("chunk_groups_even_bits")? as u64,
        })
    }
}

/// Mailbox size of the reduce (the harness's 16 MiB).
pub const AR_MB: u64 = 16 << 20;

/// FN38: the mailbox a boot whose widest chunk is `max_chunk` rows needs: [`AR_MB`] holds a wht6
/// payload of 4,096 x 2,560 elements; an 8,192-row chunk's reduce needs twice that. The mailbox's
/// size is a kernel argument (layout, not arithmetic: the reduce's bytes do not depend on it).
#[must_use]
pub fn ar_mb(max_chunk: u32) -> u64 {
    let need = u64::from(max_chunk) * geo_h() * 6 / 8;
    let mut mb = AR_MB;
    while need > mb / 2 {
        mb *= 2;
    }
    mb
}

/// Keep exact payloads below the private channels at 3/4 of each slot.
/// SDMA separately checks the larger half against local staging capacity.
pub fn boot_mailbox(rows: u32, exact: bool) -> u64 {
    let mut mb = ar_mb(rows);
    if exact {
        let bytes = u64::from(rows) * geo_h() * 2;
        while bytes > hcrr_scratch_off(mb) {
            mb *= 2;
        }
    }
    mb
}

fn advance_wire(seq: &mut u32) -> anyhow::Result<u32> {
    *seq = seq
        .checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("SDMA sequence exhausted, restart both ranks"))?;
    Ok(*seq)
}

/// The wht6 group (`[ar] group`, elements per f32 scale of the local pack).
pub const AR_WHT_GROUP: u64 = 64;

/// FIX-AR-LOC: the bytes of one rank's wht6 LOCAL PACK (`loc`) at mailbox `mb`. The layout is the
/// kernel ABI (CR2-4a spec 2.3.5 / 3.1): the packed symbols from offset 0, then one f32 scale per
/// group of [`AR_WHT_GROUP`] elements from `scale_off = mb / 2`. The emitter admits every wht6
/// reduce whose 6-bit payload fits half a slot (`n * 6 / 8 <= mb / 2`), so the scale array may reach
/// `4 * floor(mb * 2 / 3 / 64)` bytes -- more than the `mb / 32` the pre-fix size left (the 27B's
/// rule bounds n by its bf16 bytes, `n * 2 <= max_bytes`, and `mb / 32` covers it; Flash-Next's
/// bound is the payload's, so the served 8,192-row chunk's n = 20,971,520 needed 1,310,720 B of
/// scales against 1,052,672 B: 258,048 B past `loc` on each rank, CR2-4b `oob_finding`). Kept:
/// `mb / 32` as the floor and the 4,096 B tail.
#[must_use]
pub fn ar_loc_bytes(mb: u64) -> u64 {
    let max_groups = (mb / 2) * 8 / 6 / AR_WHT_GROUP;
    mb / 2 + (max_groups * 4).max(mb / 32) + 4096
}

/// The `fn.buffers` ledger's reduce term at mailbox `mb` (unchanged by FIX-AR-LOC: its 1 MiB
/// slack covers the flags, the seq counters and the larger local pack; asserted by a host test).
#[must_use]
pub fn ar_ledger_bytes(mb: u64) -> u64 {
    2 * mb + mb / 2 + mb / 32 + (1 << 20)
}

/// FN37: the producer-rr reduce's PRIVATE channel -- its flag / sequence slots start at this block
/// index (the exact kernel uses <= 24, wht6 <= 96, of 512) and its scratch window at this byte
/// offset inside each 16 MiB slot (wht6's payload + scales end below 8.5 MiB); a row per block.
pub const HCRR_FLAG0: u64 = 256;
/// FN38: the offset is 3/4 of a slot of `mb` bytes (12 MiB at the 16 MiB mailbox, FN37's constant;
/// wht6's payload + scales end below `mb / 2 + mb / 32`).
#[must_use]
pub fn hcrr_scratch_off(mb: u64) -> u64 {
    mb / 4 * 3
}
/// FN37: the most rows a producer-rr reduce takes (the decode HC bands; its payload window).
pub const HCRR_MAX_ROWS: u64 = 64;
/// FN85: the prologue reduce's private channel -- flags (the pushers' words, <= 8) and the
/// channel counter `ctl` [calls, readers] in the seq array from this word, its mailbox window 384
/// KiB above FN37's (64 rows x 5,120 B = 320 KiB each, inside every slot of [`AR_MB`] or more).
pub const RP_FLAG0: u64 = 384;
#[must_use]
pub fn rp_scratch_off(mb: u64) -> u64 {
    hcrr_scratch_off(mb) + (384 << 10)
}

/// FN114b (`--fn-ar ll`): the flag-in-data reduce's PRIVATE window inside each slot (above FN85's
/// prologue channel). Its payload capacity a slot is [`LL_PAYLOAD`] (64 rows of bf16 = every
/// exact-band reduce: < 128 KiB, or a decode form of <= [`DECODE_EXACT_MAX_ROWS`] rows), its tail
/// (the wave flags) sits in slot 0 right after the payload, and its own seq counters are words
/// [`LL_SEQ0`]..+32 of `ar_seq` (the shipped kernels use <= 96, FN37's from 256, FN85's 384..386).
/// The window and the counters start zeroed (`ar_alloc`) and only this form touches them.
#[must_use]
pub fn ll_scratch_off(mb: u64) -> u64 {
    rp_scratch_off(mb) + (384 << 10)
}
/// FN114b: the flag-in-data window's payload a slot (`flashnext_ar.hip`'s caller contract).
pub const LL_PAYLOAD: u64 = HCRR_MAX_ROWS * KERNEL_H * 2;
/// FN114b: the tail (the race checker's check flags + words, slot 0) after the payload and its zero-mask
/// words (one u32 a 16-byte word: `flashnext_ar.hip`'s `LL_PAYLOAD16`).
pub const LL_TAIL_OFF: u64 = LL_PAYLOAD + LL_PAYLOAD / 4;
/// FN114b: the flag-in-data form's seq counters (word index into `ar_seq`; 32 of them).
pub const LL_SEQ0: u64 = 448;
/// FN114b: the most blocks a flag-in-data call takes (`LL_NC` in `flashnext_ar.hip`).
pub const LL_MAX_BLOCKS: u64 = 32;
/// FN114b: the flag-in-data form's symbol.
pub const LL_SYMBOL: &str = "fn_ar_ll_exact_bf16";

/// FN114d (`--fn-ar gp`): the global-parity one-shot's own counter AND flag words -- words
/// [`GP_WORD0`]..+[`GP_NC`] of `ar_seq` and of `ar_flags` (the shipped one-shot uses 0..96, FN37's
/// producer-rr from 256, FN85's 384..391, FN114b's seq 448..479). The exact and the wht6 forms SHARE
/// them (one call sequence, one parity), they start zeroed (`ar_alloc`) and only these forms touch
/// them: every one of the [`GP_NC`] counters advances once a call whatever the grid, so the slot is
/// the call's parity (`flashnext_ar_gp.hip`).
pub const GP_WORD0: u64 = 128;
/// FN114d: the global-parity form's counters = the most blocks a call takes (`FN114D_GP_NC`).
pub const GP_NC: u64 = 96;
/// FN114d: the global-parity exact reduce (the shipped one-shot's body, the slot by call parity).
pub const GP_EXACT_SYMBOL: &str = "saber_ar_oneshot_2rank_exact_bf16_gp";
/// FN114d: the global-parity wht6 reduce (the shipped wht6 body, the slot by call parity).
pub const GP_WHT6_SYMBOL: &str = "saber_ar_oneshot_2rank_wht6_bf16_gp";

/// FN137 (`--fn-moe-ar-push on`): the fused MoE-out reduce's PRIVATE channel -- its 20 slice
/// flags are words [`FAR_FLAG0`].. of `ar_flags` (FN114b's flag-in-data form keeps its flags in its
/// window, so 448.. of `ar_flags` are free), its channel counter [calls, this call] and its three
/// diagnostic words (spin timeouts, `_chk`'s flag-range and late-word events) are words
/// [`FAR_CTR0`].. of `ar_seq` (after FN114b's 448..480), its window [`far_scratch_off`] above
/// FN114b's in each slot. They start zeroed (`ar_alloc`) and only this form touches them.
pub const FAR_FLAG0: u64 = 448;
/// FN137: the slices a fused back half exchanges (2,560 columns / 128).
pub const FAR_SLICES: u64 = 20;
/// FN137: the channel counter's first word in `ar_seq` ([calls, this call], then the diagnostics).
pub const FAR_CTR0: u64 = 480;
/// FN137: the diagnostic words after the counter ([`FAR_CTR0`] + 2..+5).
pub const FAR_DIAG0: u64 = FAR_CTR0 + 2;
/// FN137: the fused channel's window inside each slot, 64 KiB above FN119's issue-ahead seam
/// window (`dstep::win_off`, 512 KiB above FN114b's, [`super::dstep::WIN_BYTES`] = 40 KiB) --
/// [`FAR_PAYLOAD`] = 64 rows x 5,120 B. (FN137b h1: a window AT `win_off` overwrote the served
/// device step's seam rows: FN119's twin FATAL.)
#[must_use]
pub fn far_scratch_off(mb: u64) -> u64 {
    super::dstep::win_off(mb) + (64 << 10)
}
/// FN137: the fused channel's payload a slot (the fused back half serves T <= 64).
pub const FAR_PAYLOAD: u64 = HCRR_MAX_ROWS * KERNEL_H * 2;
/// FN137: the fused back half's symbol at a split pair (`moe_grouped_far`).
#[must_use]
pub fn far_symbol(gu_ks: u32, dn_ks: u32) -> String {
    format!("fn137_moe_back_h2_far_gu{gu_ks}_dn{dn_ks}_p1")
}

/// FN164 (`--fn-mixer-ar-push on|b1`): the fused MIXER-OUT reduce's PRIVATE channel -- one flag a
/// GEMV workgroup (the out / o projection's 40 workgroups of 64 columns) at words
/// [`MIX_FLAG0`].. of `ar_flags` (after FN137's 448..468), one call counter a workgroup at words
/// [`MIX_CTR0`].. of `ar_seq` (free: FN85's 384..386, FN114b's 448..480), the three diagnostic
/// words (spin timeouts, `_chk`'s flag-range and late-word events) at [`MIX_DIAG0`].. (after
/// FN137's 482..485), the window [`mix_scratch_off`] above FN137's in each slot. They start zeroed
/// (`ar_alloc`) and only this form touches them.
pub const MIX_FLAG0: u64 = 468;
/// FN164: the workgroups a fused out / o projection exchanges (2,560 columns / 64).
pub const MIX_WGS: u64 = 40;
/// FN164: the workgroups' call counters' first word in `ar_seq`.
pub const MIX_CTR0: u64 = 400;
/// FN164: the diagnostic words' first word in `ar_seq` (+0..+3).
pub const MIX_DIAG0: u64 = 488;
/// FN164: the fused mixer channel's window inside each slot, 384 KiB above FN137's (its payload
/// ends 320 KiB above it) -- [`MIX_PAYLOAD`] = 64 rows x 5,120 B.
#[must_use]
pub fn mix_scratch_off(mb: u64) -> u64 {
    far_scratch_off(mb) + (384 << 10)
}
/// FN164: the fused mixer channel's payload a slot (the decode forms' <= 64 rows).
pub const MIX_PAYLOAD: u64 = HCRR_MAX_ROWS * KERNEL_H * 2;

/// Multi-rot_in (`tqd_rot`): private P2P channel for the exact TP=2 cross-rank Hadamard-512
/// butterfly (`down.rot_in = 512`): 32 blocks at words `[320, 352)` of `ar_flags` and `ar_seq`
/// (completely disjoint from shipped `[0,96)`, gp `[128,224)`, hcrr `[256,320)`, rp `[384,392)`,
/// mix `[400,440)`, ll `[448,480)`, far `[448,468)`/`[480,486)`), and a 1 MiB (2,048 rows x
/// 256 bf16) chunked window per slot above FN164's mixer channel.
pub const H512_FLAG0: u64 = 320;
/// Fused TP=2 `rot_in = 512` decode back-half single-word P2P flag/seq in `ar_flags`/`ar_seq`
/// (word `392`, inside the unused `[392, 400)` gap between `RP_FLAG0` `[384, 392)` and `MIX_CTR0` `[400, 440)`).
pub const H512_FUSED_FLAG0: u64 = 392;
/// Multi-rot_in: fixed block count for `tqd_h512_xchg_q8_t256`.
pub const H512_BLOCKS: u64 = 32;
/// Multi-rot_in: chunk window bytes per slot (2,048 rows x 256 bf16 = 1 MiB).
pub const H512_CHUNK_BYTES: u64 = 1 << 20;
/// Multi-rot_in: byte offset of the H512 P2P window inside each `mb`-byte slot.
#[must_use]
pub fn h512_scratch_off(mb: u64) -> u64 {
    mix_scratch_off(mb) + (384 << 10)
}

/// QW4-W10c: Zero-CU hardware SDMA WHT6 prefill AllReduce private flag/counter words in
/// `ar_flags` and `ar_seq`: words `[352, 384)` (completely disjoint from shipped `[0,96)`,
/// gp `[128,224)`, hcrr `[256,320)`, h512 `[320,352)`, rp `[384,392)`, mix `[400,440)`,
/// ll `[448,480)`, far `[448,468)`/`[480,486)`).
/// - `ar_flags[352..360]`: per-slice `ready[0..8]` written by peer's `ar_stream` after SDMA push.
/// - `ar_flags[360..368]`: per-slice `ack[0..8]` written by consumer's last WG after `unpack_add`.
/// - `ar_flags[368..376]`: local per-slice `pack_done[0..8]` CP words (`StreamWriteValue32`/`WaitValueGte`).
/// - `ar_flags[376]`: local `push_done` CP word (`ar_stream` -> `stream`, replaces `ev_push_done`).
/// - `ar_seq[352..360]`: per-slice `arr_cnt[0..8]` local WG arrival counter for `unpack_add`.
pub const SDMA_FLAG0: u64 = 352;
/// QW4-W10c: max SDMA pipeline slices per prefill AllReduce (`pack_done[0..8]`).
pub const SDMA_MAX_SLICES: u64 = 8;
/// FN164: 64-WG (`BN=32`) fused mixer-out channel words `[512..576)` in `ar_flags` and `ar_seq`
/// (completely disjoint from `MIX_FLAG0` `[468..508)` and `MIX_CTR0` `[400..440)`).
pub const MIX32_FLAG0: u64 = 512;
pub const MIX32_CTR0: u64 = 512;
/// Track 1B (`SABER_PF_HC_SP`): Sequence-Parallel HC AllGather & Layer-39 unshard private flag
/// words in `ar_flags`: words `[224, 248)` (24 words, completely disjoint from shipped `[0,96)`,
/// gp `[128,224)`, hcrr `[256,320)`, h512 `[320,352)`, sdma `[352,384)`, far `[448,468)`,
/// mix `[468,508)`, mix32 `[512,576)`):
/// - `[224..232)`: `ag_ready[0..8]` (peer's `ar_stream` -> consumer compute stream per `bi` slice)
/// - `[232]`:      `ag_ack` (consumer compute stream -> peer's `ar_stream` after copying `bi`)
/// - `[233..241)`: `bi_up_done[0..8]` (local compute stream -> `ar_stream` per `bi` slice)
/// - `[241]`:      `ag_push_done` (local `ar_stream` -> compute stream after all `bi` SDMA pushes)
/// - `[242]`:      `unshard_ready` (Layer-39 final `hid`/`injo` chunk ready)
/// - `[243]`:      `unshard_ack` (Layer-39 final `hid`/`injo` chunk consumed)
/// - `[244]`:      `unshard_src_ready` (local compute stream -> `ar_stream` per unshard chunk)
/// - `[245]`:      `unshard_push_done` (local `ar_stream` -> compute stream after unshard)
pub const SP_FLAG0: u64 = 224;
/// Whether Sequence-Parallel Hyper-Connections (WHT6 Reduce-Scatter + M/2 HC + Pipelined exact
/// BF16 AllGather of `bi`) are enabled for TP=2 prefill (default on; `SABER_PF_HC_SP=0` disables).
#[must_use]
pub fn sdma_sp_enabled() -> bool {
    std::env::var("SABER_PF_HC_SP")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}
/// Track A1 (`SABER_PF_SLICE_OUT_PROJ`): row-slice peer-first `out_proj` / `o_proj` (`i8r_gemm_q`)
/// in TP=2 SP prefill so each peer slice's WHT6 pack + SDMA push overlaps the remaining producer
/// GEMM slices (100% bit-exact; default on; `SABER_PF_SLICE_OUT_PROJ=0` disables).
#[must_use]
pub fn sdma_slice_out_proj_enabled() -> bool {
    std::env::var("SABER_PF_SLICE_OUT_PROJ")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}
/// Track A2 (`SABER_PF_SDMA_PULL`): pull-based zero-CU `ar_stream` for TP=2 SP prefill WHT6 RS
/// (packs directly into fine-grained `s.scratch`, consumer `ar_stream` pulls into local `s.loc`
/// with purely local CP `StreamWriteValue32` completion — zero CU `qw4_ar_sdma_signal` launches on
/// `ar_stream`; default on; `SABER_PF_SDMA_PULL=0` reverts to push).
#[must_use]
pub fn sdma_pull_enabled() -> bool {
    std::env::var("SABER_PF_SDMA_PULL")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}
/// Split `m >= 512` rows between rank 0 and rank 1 for SP-HC:
/// rank 0 owns `[0, m0)` with `m0 = (m / 2) & !63` (multiple of 64),
/// rank 1 owns `[m0, m)` (`m1 = m - m0`). Returns `(my_row0, my_m, peer_row0, peer_m)`.
#[must_use]
pub fn sdma_sp_split(m: u64, rank: u32) -> (u64, u64, u64, u64) {
    let m0 = (m / 2) & !63;
    let m1 = m - m0;
    if rank == 0 {
        (0, m0, m0, m1)
    } else {
        (m0, m1, 0, m0)
    }
}

/// Slice count for SP Reduce-Scatter + HC + AllGather (`SABER_PF_SP_SLICES=1..8`, default 2:
/// measured optimal at 8k prefill -- 390.7 ms / 20,966 tok/s GPU vs 391.6 ms at K=3 and 420.1 ms at K=4).
#[must_use]
pub fn sdma_sp_slices(_m: u64) -> u64 {
    if let Ok(v) = std::env::var("SABER_PF_SP_SLICES") {
        if let Ok(k) = v.parse::<u64>() {
            if (1..=SDMA_MAX_SLICES).contains(&k) {
                return k;
            }
        }
    }
    2
}
/// QW4-W10c: choose SDMA pipeline slice count for `m` rows (default 2: optimal balance of
/// zero-CU SDMA overlap vs fn179/p4s wave occupancy and wdown/wup reuse; overridable via
/// `SABER_PF_SDMA_SLICES=1..8`).
#[must_use]
pub fn sdma_slices(_m: u64) -> u64 {
    if let Ok(v) = std::env::var("SABER_PF_SDMA_SLICES") {
        if let Ok(k) = v.parse::<u64>() {
            if (1..=SDMA_MAX_SLICES).contains(&k) {
                return k;
            }
        }
    }
    2
}
/// FN164: the parents a fused out / o projection replaces (`flashnext_t8far`'s `fn164_far_<parent>`;
/// the decode cells of `Emitter::w8_gemm_q` at N = ldc = 2,560: FN111's n64 tile and FN141's ring
/// (<= 16 rows), FN61e's d2w4 (<= 32) and d4w4 (<= 64) tiles).
pub const MIX_PARENTS: [&str; 4] = [
    "fn111_t8_a8w8_n64_ldc",
    "fn141_t8_a8w8_n64_pf4_ldc",
    "fn_t8p_a8w8_d2w4_ldc",
    "fn_t8p_a8w8_d4w4_ldc",
];
/// FN164: the fused symbol of a parent cell, or `None` (no twin: the reduce stays standalone).
#[must_use]
pub fn mix_symbol(parent: &str) -> Option<String> {
    MIX_PARENTS
        .contains(&parent)
        .then(|| format!("fn164_far_{parent}"))
}

/// QW4-WP6e: whether FN164's push GEMV has a body at `hidden` (Flash-Next's 2,560 = the parent
/// objects, Qwen4's 2,048 = `flashnext_t8far_h2048` via `qw4::t8far_symbol`, which the emitter's
/// launch resolves) -- the workgroups it exchanges are [`mix_wgs`] of 64 columns.
#[must_use]
pub fn mix_hidden_ok(hidden: u64) -> bool {
    u32::try_from(hidden).is_ok_and(|h| {
        hidden % 64 == 0
            && hidden / 64 <= MIX_WGS
            && saber_kernels::qw4::t8far_symbol("fn164_delay", h).is_some()
    })
}

/// QW4-WP6e: the workgroups (= call counters / flags used of FN164's [`MIX_WGS`]) a push GEMV at
/// `hidden` exchanges: 40 at 2,560, 32 at 2,048.
#[must_use]
pub const fn mix_wgs(hidden: u64) -> u64 {
    hidden / 64
}

/// FN164 (`--fn-mixer-ar-push`): where the mixer-out reduce rides the out / o projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MixPush {
    /// The standalone reduce after the GEMV (the control).
    #[default]
    Off,
    /// Every TP = 2 target decode / verify form.
    On,
    /// The batch-1 forms only (a single sequence's decode / verify step).
    B1,
}

/// One rank's reduce state (fine-grained scratch + flags, plain seq counters + the wht6 pack).
#[derive(Debug, Clone, Copy, Default)]
pub struct ArState {
    pub scratch: u64,
    pub flags: u64,
    pub seq: u64,
    pub loc: u64,
}

/// The two-rank reduce as emission (host only: every address is already known).
pub struct ArPair {
    pub rules: ArRules,
    pub st: [ArState; 2],
    /// FN38: the mailbox size both ranks allocated ([`ar_mb`]).
    pub mb: u64,
    pub calls_exact: u64,
    pub calls_wht6: u64,
    /// FN78, the decode-form band law (`--fn-decode-ar exact`, THE DEFAULT; `band` = the control):
    /// a reduce emitted by a DECODE form (a target decode / verify step, a drafter pass; every
    /// emitter's `ar_decode`) of at most [`DECODE_EXACT_MAX_ROWS`] rows runs on the EXACT kernel
    /// (and the producer-rr twin) whatever its payload -- so a b8 verify at width 4 or more (32+
    /// rows, 160+ KiB, wht6 under the payload band) reduces each row exactly as SPEC 0's b8 step does
    /// (the exact two-rank sum is elementwise: a row's bytes do not depend on the rows beside it).
    /// Every cell of the pre-FN78 served law (<= 24 decode rows = 120 KiB) was exact already.
    pub decode_exact: bool,
    /// FN78 which-path counter: reduces the decode-form law moved from wht6 to the exact kernel.
    pub calls_decode_exact: u64,
    /// FN114b (`--fn-ar ll`): every standalone exact reduce runs the flag-in-data form
    /// ([`LL_SYMBOL`]: the same vadd on the same words, byte-equal to the one-shot by its oracle).
    pub ll: bool,
    /// FN114b which-path counter (`fnar114b`): exact reduces emitted on the flag-in-data form.
    pub calls_ll: u64,
    /// FN114d (`--fn-ar gp`): every standalone exact AND wht6 reduce runs its global-parity twin
    /// ([`GP_EXACT_SYMBOL`] / [`GP_WHT6_SYMBOL`]: the shipped bodies, the slot chosen by the call's
    /// parity over [`GP_NC`] counters at [`GP_WORD0`]; byte-equal to the shipped symbols by the
    /// two-rank oracle). Exclusive with [`Self::ll`].
    pub gp: bool,
    /// FN114d which-path counter (`fnar114b`): reduces (exact + wht6) emitted on the gp form.
    pub calls_gp: u64,
    /// FN137 (`--fn-moe-ar-push on`): a fused tp2 back half's MoE-out reduce runs inside it
    /// ([`Reduce::far_channel`]); off = the standalone reduce (the control).
    pub far: bool,
    /// FN137 which-path counters (`fnar137`): reduces the back half carried / reduces the arm
    /// asked for that stood down to the standalone launch.
    pub calls_far: u64,
    pub far_stood_down: u64,
    /// FN164 (`--fn-mixer-ar-push on|b1`): the out / o projection's mixer-out reduce runs inside
    /// it ([`Reduce::mix_channel`]); off = the standalone reduce (the control).
    pub mix: MixPush,
    /// FN164 which-path counters (`fnar164`): reduces the GEMV carried / reduces the arm asked for
    /// that stood down to the standalone launch.
    pub calls_mix: u64,
    pub mix_stood_down: u64,
    /// QW4-W10c: zero-CU hardware SDMA WHT6 prefill AllReduce monotonic sequence counter,
    /// per-slot `(seq, slices, sp)` active state (deadlock-free across varying K=2/4/8 & SP),
    /// dirty flag, call counter, and SP Layer-39 unshard sequence counter.
    pub sdma_seq: u32,
    pub sdma_slot_active: [(u32, u32, bool); 2],
    pub sdma_dirty: bool,
    pub calls_sdma: u64,
    pub sp_unshard_seq: u32,
}

/// FN78: the most rows a decode-form reduce takes on the exact kernel under the decode-form law
/// (the producer-rr window [`HCRR_MAX_ROWS`]; the widest decode form is b8 x w5 = 40 rows).
pub const DECODE_EXACT_MAX_ROWS: u64 = HCRR_MAX_ROWS;

impl ArPair {
    /// FN78: whether this reduce runs on the lossy (wht6) band: the payload band, except a
    /// decode-form reduce of <= [`DECODE_EXACT_MAX_ROWS`] rows under [`Self::decode_exact`].
    #[must_use]
    pub fn lossy(&self, ems: &[Emitter<'_>], n_elem: u64) -> bool {
        n_elem * 2 >= self.rules.quant_min_bytes && !self.decode_exact_at(ems, n_elem)
    }

    fn decode_exact_at(&self, ems: &[Emitter<'_>], n_elem: u64) -> bool {
        self.decode_exact
            && n_elem % geo_h() == 0
            && n_elem / geo_h() <= DECODE_EXACT_MAX_ROWS
            && !ems.is_empty()
            && ems.iter().all(|e| e.ar_decode)
    }

    /// FN140: the law a STANDALONE decode-form reduce relies on (FN119's pass-1 embeddings,
    /// FN119d's next-verify embeddings): a reduce of `rows` x [`H`] bf16 rows emitted by a decode
    /// form runs on the EXACT kernel iff it is under the payload band OR the decode-form law
    /// (FN78, [`Self::decode_exact`]) covers it (`rows <= DECODE_EXACT_MAX_ROWS`). Refuses (by
    /// name) a reduce the law would put on wht6: > 64 rows, or past the band under
    /// `--fn-decode-ar band` (the control). FN136 h3's FATAL was the pre-FN140 guard, which checked
    /// the PAYLOAD band only (b8 x w4 = 32 rows = 160 KiB) and so refused a reduce FN78 makes exact.
    pub fn decode_form_exact_law(&self, rows: u64, what: &str) -> anyhow::Result<()> {
        anyhow::ensure!(rows >= 1, "{what}: an empty reduce");
        let payload = rows * geo_h() * 2;
        if payload < self.rules.quant_min_bytes {
            return Ok(());
        }
        anyhow::ensure!(
            rows <= DECODE_EXACT_MAX_ROWS,
            "{what}: {rows} rows ({payload} B) is past the decode-form exact law \
             (FN78: <= {DECODE_EXACT_MAX_ROWS} rows) -- the payload band would put it on wht6"
        );
        anyhow::ensure!(
            self.decode_exact,
            "{what}: {rows} rows ({payload} B) is past the payload band and `--fn-decode-ar band` \
             (the control) keeps it there -- this reduce must be EXACT"
        );
        Ok(())
    }

    /// FN140: a STANDALONE decode-form reduce of `rows` x [`H`] bf16 rows on the EXACT kernel
    /// (one emitter: a worker's rank): [`Self::decode_form_exact_law`] first, then the reduce with
    /// the emitter marked a decode form (its `ar_decode` restored after), so FN78's law -- not the
    /// emitter's leftover form -- picks the kernel; a lossy pick after that is refused. Counted in
    /// `calls_decode_exact` when the law (not the band) made it exact.
    pub fn reduce_decode_form(
        &mut self,
        em: &mut Emitter<'_>,
        input: u64,
        rows: u64,
        what: &str,
    ) -> anyhow::Result<u64> {
        self.decode_form_exact_law(rows, what)?;
        let was = em.ar_decode;
        em.ar_decode = true;
        let lossy = self.lossy(std::slice::from_ref(em), rows * geo_h());
        let out = if lossy {
            Err(anyhow::anyhow!("{what}: the reduce would run on wht6"))
        } else {
            self.reduce(std::slice::from_mut(em), &[input], rows * geo_h(), false)
        };
        em.ar_decode = was;
        Ok(out?[0])
    }
}

impl ArPair {
    fn drain_sdma(&mut self, ems: &mut [Emitter<'_>]) {
        if !self.sdma_dirty {
            return;
        }
        let pull = sdma_pull_enabled();
        for em in ems.iter_mut() {
            let r = em.dims.rank as usize;
            let s = self.st[r];
            em.push_aux(RecAux::WaitValGte {
                on_ar: false,
                word: s.flags + (SDMA_FLAG0 + 24) * 4,
                value: self.sdma_seq,
            });
            for &(pseq, pslices, psp) in &self.sdma_slot_active {
                if pseq > 0 {
                    if pull && psp {
                        em.push_aux(RecAux::WaitValGte {
                            on_ar: false,
                            word: s.flags + (SDMA_FLAG0 + 8) * 4,
                            value: pseq,
                        });
                    } else {
                        for pk in 0..u64::from(pslices) {
                            em.push_aux(RecAux::WaitValGte {
                                on_ar: false,
                                word: s.flags + (SDMA_FLAG0 + 8 + pk) * 4,
                                value: pseq,
                            });
                        }
                    }
                    if psp {
                        em.push_aux(RecAux::WaitValGte {
                            on_ar: false,
                            word: s.flags + (SP_FLAG0 + 8) * 4,
                            value: pseq,
                        });
                        em.push_aux(RecAux::WaitValGte {
                            on_ar: false,
                            word: s.flags + (SP_FLAG0 + 17) * 4,
                            value: pseq,
                        });
                    }
                }
            }
        }
        self.sdma_slot_active = [(0, 0, false); 2];
        self.sdma_dirty = false;
    }
}

impl Reduce for ArPair {
    fn reduce(
        &mut self,
        ems: &mut [Emitter<'_>],
        ins: &[u64],
        n_elem: u64,
        carry: bool,
    ) -> anyhow::Result<Vec<u64>> {
        self.drain_sdma(ems);
        let a = self.rules;
        let mb = self.mb;
        let nbytes = n_elem * 2;
        let lossy = self.lossy(ems, n_elem);
        if !lossy && nbytes >= a.quant_min_bytes {
            self.calls_decode_exact += 1;
        }
        let mut outs = Vec::with_capacity(2);
        for (i, em) in ems.iter_mut().enumerate() {
            // the rank is the emitter's own (a worker process emits ONE rank; the one-process form both)
            let r = em.dims.rank as usize;
            let out = if carry {
                let slot = (em.layer.max(0) as usize) % 2;
                em.arena.carry[slot].take(nbytes)?
            } else {
                em.arena.take(nbytes, super::kern::Seed::None)?
            };
            let (s, p) = (self.st[r], self.st[1 - r]);
            if !lossy {
                anyhow::ensure!(nbytes <= hcrr_scratch_off(mb) && nbytes % 16 == 0,
                    "exact reduce: {nbytes} bytes overlap private channels or form a partial word");
                let n16 = nbytes / 16;
                let nb = a.min_nb.max(a.max_nb_exact.min(n16 / a.words_per_block));
                let nb = nb.min(n16).max(1).min(a.max_blocks);
                if self.ll {
                    anyhow::ensure!(
                        nbytes <= LL_PAYLOAD && nb <= LL_MAX_BLOCKS,
                        "--fn-ar ll: a {nbytes} B reduce on {nb} blocks is past the form's window"
                    );
                    let off = ll_scratch_off(mb);
                    em.run_pub(
                        LL_SYMBOL,
                        [nb, 1, 1],
                        a.threads.clamp(64, 1024),
                        vec![
                            Arg::P(ins[i]),
                            Arg::P(p.scratch + off),
                            Arg::P(s.scratch + off),
                            Arg::P(out),
                            Arg::P(p.scratch + off + LL_TAIL_OFF),
                            Arg::P(s.scratch + off + LL_TAIL_OFF),
                            Arg::P(s.seq + LL_SEQ0 * 4),
                            Arg::I(n16 as i32),
                            Arg::I((mb / 16) as i32),
                            Arg::I(a.drain),
                            Arg::I(a.acq),
                        ],
                        Group::Ar,
                    )?;
                    outs.push(out);
                    continue;
                }
                // FN114d: the gp twin takes the same arguments with its own flag / counter words
                let (sym, w0) = if self.gp {
                    anyhow::ensure!(nb <= GP_NC, "--fn-ar gp: an exact reduce on {nb} blocks");
                    (GP_EXACT_SYMBOL, GP_WORD0 * 4)
                } else {
                    ("saber_ar_oneshot_2rank_exact_bf16", 0)
                };
                em.run_pub(
                    sym,
                    [nb, 1, 1],
                    u64::from(a.threads.clamp(64, 1024)),
                    vec![
                        Arg::P(ins[i]),
                        Arg::P(p.scratch),
                        Arg::P(s.scratch),
                        Arg::P(out),
                        Arg::P(p.flags + w0),
                        Arg::P(s.flags + w0),
                        Arg::P(s.seq + w0),
                        Arg::I(n16 as i32),
                        Arg::I((mb / 16) as i32),
                        Arg::I(a.drain),
                        Arg::I(a.acq),
                    ],
                    Group::Ar,
                )?;
            } else {
                anyhow::ensure!(
                    n_elem % a.group == 0,
                    "wht6: {n_elem} elements, group {}",
                    a.group
                );
                let n_groups = n_elem / a.group;
                let n_chunks = n_groups.div_ceil(a.chunk_groups_even_bits);
                anyhow::ensure!(n_elem * 6 / 8 <= mb / 2, "wht6 payload over the mailbox");
                anyhow::ensure!(
                    mb / 2 + n_groups * 4 <= ar_loc_bytes(mb),
                    "wht6: {n_groups} scales past the local pack"
                );
                let nb = a
                    .min_nb
                    .max(a.max_nb.min(nbytes / (a.words_per_block * 16)));
                let nb = nb.min(n_chunks.max(1)).max(1).min(a.max_blocks);
                let nt = (a.threads.clamp(64, 1024) / 64) * 64;
                let (sym, w0) = if self.gp {
                    anyhow::ensure!(nb <= GP_NC, "--fn-ar gp: a wht6 reduce on {nb} blocks");
                    (GP_WHT6_SYMBOL, GP_WORD0 * 4)
                } else {
                    ("saber_ar_oneshot_2rank_wht6_bf16", 0)
                };
                em.run_pub(
                    sym,
                    [nb, 1, 1],
                    nt,
                    vec![
                        Arg::P(ins[i]),
                        Arg::P(p.scratch),
                        Arg::P(s.scratch),
                        Arg::P(s.loc),
                        Arg::P(out),
                        Arg::P(p.flags + w0),
                        Arg::P(s.flags + w0),
                        Arg::P(s.seq + w0),
                        Arg::I(n_groups as i32),
                        Arg::I(n_chunks as i32),
                        Arg::L(mb as i64),
                        Arg::L((mb / 2) as i64),
                        Arg::I(a.drain),
                        Arg::I(a.acq),
                    ],
                    Group::Ar,
                )?;
            }
            outs.push(out);
        }
        if !lossy {
            self.calls_exact += 1;
            if self.ll {
                self.calls_ll += 1;
            }
        } else {
            self.calls_wht6 += 1;
        }
        if self.gp {
            self.calls_gp += 1;
        }
        Ok(outs)
    }

    fn far_channel(&mut self, ems: &[Emitter<'_>], n_elem: u64) -> Option<Vec<FarChan>> {
        if !self.far {
            return None;
        }
        // the kernel exchanges FAR_SLICES combine slices of 128 columns (its flag words)
        const { assert!(FAR_SLICES * 128 == KERNEL_H) };
        // the exact decode-form reduce only (FN78's law), at the fused back half's rows
        // QW4-WP1c / Phase 2: supports every hidden with a compiled far back-half body (2,560 and 2,048)
        if self.lossy(ems, n_elem)
            || !mix_hidden_ok(geo_h())
            || n_elem % geo_h() != 0
            || n_elem / geo_h() > HCRR_MAX_ROWS
            || !ems.iter().all(|e| e.ar_decode)
            || far_scratch_off(self.mb) + FAR_PAYLOAD > self.mb
        {
            self.far_stood_down += 1;
            return None;
        }
        let ch = ems
            .iter()
            .map(|em| {
                let r = em.dims.rank as usize;
                let (s, p) = (self.st[r], self.st[1 - r]);
                FarChan {
                    peer: p.scratch + far_scratch_off(self.mb),
                    my: s.scratch + far_scratch_off(self.mb),
                    pflags: p.flags + FAR_FLAG0 * 4,
                    mflags: s.flags + FAR_FLAG0 * 4,
                    ctr: s.seq + FAR_CTR0 * 4,
                    diag: s.seq + FAR_DIAG0 * 4,
                    stride16: self.mb / 16,
                }
            })
            .collect();
        if n_elem * 2 >= self.rules.quant_min_bytes {
            self.calls_decode_exact += 1;
        }
        self.calls_exact += 1;
        self.calls_far += 1;
        Some(ch)
    }

    fn far_stood_down(&mut self) {
        if self.far {
            self.far_stood_down += 1;
        }
    }

    fn mix_arm(&self) -> MixPush {
        self.mix
    }

    fn mix_channel(&mut self, ems: &[Emitter<'_>], n_elem: u64) -> Option<Vec<FarChan>> {
        if self.mix == MixPush::Off {
            return None;
        }
        // the kernel exchanges MIX_WGS workgroups of 64 columns (its flag / counter words)
        const { assert!(MIX_WGS * 64 == KERNEL_H) };
        // the exact decode-form reduce only (FN78's law), at the decode cells' rows
        // QW4-WP1c: the kernel's grid is KERNEL_H's; QW4-WP6e: or a hidden with a t8far twin
        // (`mix_hidden_ok`: 2,048's `_h2048`, routed at the launch); another stands down
        if self.lossy(ems, n_elem)
            || !mix_hidden_ok(geo_h())
            || n_elem % geo_h() != 0
            || n_elem / geo_h() > HCRR_MAX_ROWS
            || !ems.iter().all(|e| e.ar_decode)
            || mix_scratch_off(self.mb) + MIX_PAYLOAD > self.mb
        {
            self.mix_stood_down += 1;
            return None;
        }
        let ch = ems
            .iter()
            .map(|em| {
                let r = em.dims.rank as usize;
                let (s, p) = (self.st[r], self.st[1 - r]);
                FarChan {
                    peer: p.scratch + mix_scratch_off(self.mb),
                    my: s.scratch + mix_scratch_off(self.mb),
                    pflags: p.flags + MIX_FLAG0 * 4,
                    mflags: s.flags + MIX_FLAG0 * 4,
                    ctr: s.seq + MIX_CTR0 * 4,
                    diag: s.seq + MIX_DIAG0 * 4,
                    stride16: self.mb / 16,
                }
            })
            .collect();
        if n_elem * 2 >= self.rules.quant_min_bytes {
            self.calls_decode_exact += 1;
        }
        self.calls_exact += 1;
        self.calls_mix += 1;
        Some(ch)
    }

    fn mix_stood_down(&mut self) {
        if self.mix != MixPush::Off {
            self.mix_stood_down += 1;
        }
    }

    fn h512_channel(&mut self, ems: &[Emitter<'_>]) -> Option<Vec<H512Chan>> {
        let a = self.rules;
        if h512_scratch_off(self.mb) + H512_CHUNK_BYTES > self.mb
            || H512_FLAG0 + H512_BLOCKS > a.max_blocks
        {
            return None;
        }
        let ch = ems
            .iter()
            .map(|em| {
                let r = em.dims.rank as usize;
                let (s, p) = (self.st[r], self.st[1 - r]);
                H512Chan {
                    peer_scr: p.scratch + h512_scratch_off(self.mb),
                    my_scr: s.scratch + h512_scratch_off(self.mb),
                    peer_flags: p.flags + H512_FLAG0 * 4,
                    my_flags: s.flags + H512_FLAG0 * 4,
                    seq: s.seq + H512_FLAG0 * 4,
                    stride16: self.mb / 16,
                    drain: a.drain,
                    acq: a.acq,
                }
            })
            .collect();
        Some(ch)
    }

    fn h512_fused_channel(&mut self, ems: &[Emitter<'_>]) -> Option<Vec<H512Chan>> {
        let a = self.rules;
        if h512_scratch_off(self.mb) + H512_CHUNK_BYTES > self.mb
            || H512_FUSED_FLAG0 + 1 > a.max_blocks
        {
            return None;
        }
        let ch = ems
            .iter()
            .map(|em| {
                let r = em.dims.rank as usize;
                let (s, p) = (self.st[r], self.st[1 - r]);
                H512Chan {
                    peer_scr: p.scratch + h512_scratch_off(self.mb),
                    my_scr: s.scratch + h512_scratch_off(self.mb),
                    peer_flags: p.flags + H512_FUSED_FLAG0 * 4,
                    my_flags: s.flags + H512_FUSED_FLAG0 * 4,
                    seq: s.seq + H512_FUSED_FLAG0 * 4,
                    stride16: self.mb / 16,
                    drain: a.drain,
                    acq: a.acq,
                }
            })
            .collect();
        Some(ch)
    }

    fn rp_channel(&mut self, ems: &[Emitter<'_>], n_elem: u64) -> Option<Vec<RpChan>> {
        let a = self.rules;
        if self.lossy(ems, n_elem)
            || geo_h() != KERNEL_H
            || n_elem % geo_h() != 0
            || n_elem / geo_h() > super::exec::DECODE_RP_MAX_ROWS
            || rp_scratch_off(self.mb) + n_elem * 2 > self.mb
        {
            return None;
        }
        let ch = ems
            .iter()
            .map(|em| {
                let r = em.dims.rank as usize;
                let (s, p) = (self.st[r], self.st[1 - r]);
                RpChan {
                    peer_scr: p.scratch + rp_scratch_off(self.mb),
                    my_scr: s.scratch + rp_scratch_off(self.mb),
                    peer_flags: p.flags + RP_FLAG0 * 4,
                    my_flags: s.flags + RP_FLAG0 * 4,
                    ctl: s.seq + RP_FLAG0 * 4,
                    stride16: self.mb / 16,
                    drain: a.drain,
                    acq: a.acq,
                }
            })
            .collect();
        if n_elem * 2 >= a.quant_min_bytes {
            self.calls_decode_exact += 1;
        }
        self.calls_exact += 1;
        Some(ch)
    }

    fn reduce_hc(
        &mut self,
        ems: &mut [Emitter<'_>],
        ins: &[u64],
        n_elem: u64,
        carry: bool,
        next: &[(u64, u64)],
    ) -> anyhow::Result<(Vec<u64>, Vec<Option<HcPre>>)> {
        let a = self.rules;
        let nbytes = n_elem * 2;
        let m = n_elem / geo_h();
        let on = ems.iter().all(|e| e.rules.hc.rr_producer);
        if !on
            || self.lossy(ems, n_elem)
            || geo_h() != KERNEL_H
            || n_elem % geo_h() != 0
            || m > HCRR_MAX_ROWS
        {
            let outs = self.reduce(ems, ins, n_elem, carry)?;
            let n = outs.len();
            return Ok((outs, vec![None; n]));
        }
        anyhow::ensure!(next.len() == ems.len(), "one (res, inj) per rank");
        let mut outs = Vec::with_capacity(2);
        let mut pres = Vec::with_capacity(2);
        for (i, em) in ems.iter_mut().enumerate() {
            let r = em.dims.rank as usize;
            let slot = (em.layer.max(0) as usize) % 2;
            let out = if carry {
                em.arena.carry[slot].take(nbytes)?
            } else {
                em.arena.take(nbytes, super::kern::Seed::None)?
            };
            // x' and rr outlive this layer's scratch (the next layer's first mix reads them)
            let x = em.arena.carry[slot].take(m * geo_w() * 2)?;
            let rr = em.arena.carry[slot].take(m * 4 * 4)?;
            let (s, p) = (self.st[r], self.st[1 - r]);
            let (res, inj) = next[i];
            em.run_pub(
                "fn_ar_exact_hcrr_bf16",
                [m, 1, 1],
                geo_h() / 8,
                vec![
                    Arg::P(ins[i]),
                    Arg::P(p.scratch + hcrr_scratch_off(self.mb)),
                    Arg::P(s.scratch + hcrr_scratch_off(self.mb)),
                    Arg::P(out),
                    Arg::P(p.flags + HCRR_FLAG0 * 4),
                    Arg::P(s.flags + HCRR_FLAG0 * 4),
                    Arg::P(s.seq + HCRR_FLAG0 * 4),
                    Arg::P(res),
                    Arg::P(inj),
                    Arg::P(x),
                    Arg::P(rr),
                    Arg::I((self.mb / 16) as i32),
                    Arg::F(EPS),
                    Arg::I(a.drain),
                    Arg::I(a.acq),
                ],
                Group::Ar,
            )?;
            outs.push(out);
            pres.push(Some(HcPre { x, rr }));
        }
        if nbytes >= a.quant_min_bytes {
            self.calls_decode_exact += 1;
        }
        self.calls_exact += 1;
        Ok((outs, pres))
    }

    fn sdma_wht6_pack_push(
        &mut self,
        ems: &mut [Emitter<'_>],
        ins: &[u64],
        m: u64,
        carry: bool,
        sp: bool,
    ) -> anyhow::Result<Option<Vec<SdmaPend>>> {
        if sp {
            let m0 = (m / 2) & !63;
            let m1 = m - m0;
            let m_max = m0.max(m1);
            let k_slices = sdma_sp_slices(m);
            let sm0 = (m0 / k_slices) / 64 * 64;
            let sm1 = (m1 / k_slices) / 64 * 64;
            let format = super::exec::WireFormat::for_reduce(self.lossy(ems, m * geo_h()));
            let rs_bytes_max = m_max * format.row_bytes();
            let ag_off = rs_bytes_max.next_multiple_of(4096);
            let ag_bytes_max = m_max * geo_h() * 2;
            if geo_h() != 2048
                || m < 512
                || m0 < 256
                || m1 < 256
                || sm0 < 64
                || sm1 < 64
                || !sdma_sp_enabled()
                || !ems.iter().all(|e| e.pf_ar_pipe && !e.ar_decode && e.tap_layer < 0)
                || !format.enabled()
                || !ems.iter().all(|e| {
                    e.d.get(format.pack()).is_ok() && e.d.get(format.fold()).is_ok() && e.d.get("fn119b_copy").is_ok()
                })
                || 2 * rs_bytes_max > ar_loc_bytes(self.mb)
                || ag_off + ag_bytes_max > hcrr_scratch_off(self.mb)
            {
                return Ok(None);
            }
            let seq = advance_wire(&mut self.sdma_seq)?;
            let slot = (seq & 1) as usize;
            let (prev_seq, prev_slices, prev_sp) = self.sdma_slot_active[slot];
            self.sdma_slot_active[slot] = (seq, k_slices as u32, true);
            self.sdma_dirty = true;
            self.calls_sdma += 1;
            if format == super::exec::WireFormat::Bf16 {
                self.calls_exact += 1;
            } else {
                self.calls_wht6 += 1;
            }
            let pull = sdma_pull_enabled();
            let slot_off = (slot as u64) * self.mb;
            let mut pends = Vec::with_capacity(ems.len());
            for (i, em) in ems.iter_mut().enumerate() {
                let r = em.dims.rank as usize;
                let (s, p) = (self.st[r], self.st[1 - r]);
                let (my_row0, my_m, peer_row0, peer_m) = sdma_sp_split(m, em.dims.rank);
                let sm_my = if r == 0 { sm0 } else { sm1 };
                let sm_peer = if r == 0 { sm1 } else { sm0 };
                let nbytes_my = my_m * geo_h() * 2;
                let out_base = if carry {
                    let cslot = (em.layer.max(0) as usize) % 2;
                    em.arena.carry[cslot].take(nbytes_my)?
                } else {
                    em.arena.take(nbytes_my, super::kern::Seed::None)?
                };
                if pull {
                    // Track A2 (Pull): wait for peer to finish pulling our previous send slot,
                    // then pack PEER's rows directly into fine-grained s.scratch + slot_off.
                    if prev_seq > 0 {
                        em.push_aux(RecAux::WaitValGte {
                            on_ar: false,
                            word: s.flags + (SDMA_FLAG0 + 8) * 4,
                            value: prev_seq,
                        });
                    }
                    for k in 0..k_slices {
                        let row0 = k * sm_peer;
                        let sm_k = if k + 1 == k_slices {
                            peer_m - row0
                        } else {
                            sm_peer
                        };
                        let sym_bytes_k = sm_k * 1536;
                        let byte_off_k = row0 * format.row_bytes();
                        let in_k = ins[i] + (peer_row0 + row0) * geo_h() * 2;
                        let send_k = s.scratch + slot_off + byte_off_k;
                        let nb = sm_k.min(64);
                        em.run_pub(
                            format.pack(),
                            [nb, 1, 1],
                            256,
                            vec![
                                Arg::P(in_k),
                                Arg::P(send_k),
                                Arg::I((sm_k * 32) as i32),
                                Arg::I(sm_k as i32),
                                Arg::L(sym_bytes_k as i64),
                            ],
                            Group::Ar,
                        )?;
                        em.push_aux(RecAux::WriteVal32 {
                            on_ar: false,
                            word: p.flags + (SDMA_FLAG0 + k) * 4,
                            value: seq,
                        });
                    }
                    // Consumer ar_stream: zero-CU pull of MY slices from p.scratch -> local s.loc.
                    if seq > 1 {
                        em.push_aux(RecAux::WaitValGte {
                            on_ar: true,
                            word: s.flags + (SDMA_FLAG0 + 24) * 4,
                            value: seq - 1,
                        });
                    }
                    for k in 0..k_slices {
                        let row0 = k * sm_my;
                        let sm_k = if k + 1 == k_slices {
                            my_m - row0
                        } else {
                            sm_my
                        };
                        let byte_off_k = row0 * format.row_bytes();
                        let slice_bytes_k = sm_k * format.row_bytes();
                        em.push_aux(RecAux::WaitValGte {
                            on_ar: true,
                            word: s.flags + (SDMA_FLAG0 + k) * 4,
                            value: seq,
                        });
                        em.push_aux(RecAux::SdmaCopy {
                            dst: s.loc + byte_off_k,
                            src: p.scratch + slot_off + byte_off_k,
                            bytes: slice_bytes_k,
                        });
                        em.push_aux(RecAux::WriteVal32 {
                            on_ar: true,
                            word: s.flags + (SDMA_FLAG0 + 16 + k) * 4,
                            value: seq,
                        });
                    }
                    em.push_aux(RecAux::WriteVal32 {
                        on_ar: true,
                        word: p.flags + (SDMA_FLAG0 + 8) * 4,
                        value: seq,
                    });
                    if prev_seq > 0 && prev_sp {
                        em.push_aux(RecAux::WaitValGte {
                            on_ar: true,
                            word: s.flags + (SP_FLAG0 + 8) * 4,
                            value: prev_seq,
                        });
                    }
                } else {
                    // Ensure our own ar_stream finished reading s.loc[0..rs_bytes_max] from the previous SDMA AR.
                    if seq > 1 {
                        em.push_aux(RecAux::WaitValGte {
                            on_ar: false,
                            word: s.flags + (SDMA_FLAG0 + 24) * 4,
                            value: seq - 1,
                        });
                    }
                    // Phase A: pack PEER's `peer_m` rows into s.loc[0..rs_bytes_max] and push via ar_stream.
                    for k in 0..k_slices {
                        let row0 = k * sm_peer;
                        let sm_k = if k + 1 == k_slices {
                            peer_m - row0
                        } else {
                            sm_peer
                        };
                        let sym_bytes_k = sm_k * 1536;
                        let slice_bytes_k = sm_k * format.row_bytes();
                        let byte_off_k = row0 * format.row_bytes();
                        let in_k = ins[i] + (peer_row0 + row0) * geo_h() * 2;
                        let loc_k = s.loc + byte_off_k;
                        let dst_k = p.scratch + slot_off + byte_off_k;
                        let nb = sm_k.min(64);
                        em.run_pub(
                            format.pack(),
                            [nb, 1, 1],
                            256,
                            vec![
                                Arg::P(in_k),
                                Arg::P(loc_k),
                                Arg::I((sm_k * 32) as i32),
                                Arg::I(sm_k as i32),
                                Arg::L(sym_bytes_k as i64),
                            ],
                            Group::Ar,
                        )?;
                        let pack_word = s.flags + (SDMA_FLAG0 + 16 + k) * 4;
                        em.push_aux(RecAux::WriteVal32 {
                            on_ar: false,
                            word: pack_word,
                            value: seq,
                        });
                        em.push_aux(RecAux::WaitValGte {
                            on_ar: true,
                            word: pack_word,
                            value: seq,
                        });
                        if k == 0 && prev_seq > 0 {
                            for pk in 0..u64::from(prev_slices) {
                                em.push_aux(RecAux::WaitValGte {
                                    on_ar: true,
                                    word: s.flags + (SDMA_FLAG0 + 8 + pk) * 4,
                                    value: prev_seq,
                                });
                            }
                            if prev_sp {
                                em.push_aux(RecAux::WaitValGte {
                                    on_ar: true,
                                    word: s.flags + (SP_FLAG0 + 8) * 4,
                                    value: prev_seq,
                                });
                            }
                        }
                        em.push_aux(RecAux::SdmaCopy {
                            dst: dst_k,
                            src: loc_k,
                            bytes: slice_bytes_k,
                        });
                        em.run_pub_ar(
                            "qw4_ar_sdma_signal",
                            [1, 1, 1],
                            64,
                            vec![
                                Arg::P(p.flags + (SDMA_FLAG0 + k) * 4),
                                Arg::I(seq as i32),
                            ],
                            Group::Ar,
                        )?;
                    }
                    em.push_aux(RecAux::WriteVal32 {
                        on_ar: true,
                        word: s.flags + (SDMA_FLAG0 + 24) * 4,
                        value: seq,
                    });
                }
                // Phase B: pack LOCAL `my_m` rows into disjoint s.loc[rs_bytes_max..2*rs_bytes_max]
                // on compute stream -- completely overlapped behind ar_stream's RS transfer!
                let loc_self = s.loc + rs_bytes_max;
                for k in 0..k_slices {
                    let row0 = k * sm_my;
                    let sm_k = if k + 1 == k_slices {
                        my_m - row0
                    } else {
                        sm_my
                    };
                    let sym_bytes_k = sm_k * 1536;
                    let byte_off_k = row0 * format.row_bytes();
                    let in_k = ins[i] + (my_row0 + row0) * geo_h() * 2;
                    let nb = sm_k.min(64);
                    em.run_pub(
                        format.pack(),
                        [nb, 1, 1],
                        256,
                        vec![
                            Arg::P(in_k),
                            Arg::P(loc_self + byte_off_k),
                            Arg::I((sm_k * 32) as i32),
                            Arg::I(sm_k as i32),
                            Arg::L(sym_bytes_k as i64),
                        ],
                        Group::Ar,
                    )?;
                }
                em.sdma_added += if pull {
                    2 * k_slices as i32 - 1
                } else {
                    3 * k_slices as i32 - 1
                };
                pends.push(SdmaPend {
                    format,
                    seq,
                    slices: k_slices as u32,
                    sm: sm_my,
                    my_scr_slot: if pull { s.loc } else { s.scratch + slot_off },
                    loc_base: loc_self,
                    my_ready: if pull {
                        s.flags + (SDMA_FLAG0 + 16) * 4
                    } else {
                        s.flags + SDMA_FLAG0 * 4
                    },
                    peer_ack: if pull {
                        s.flags + (SDMA_FLAG0 + 25) * 4
                    } else {
                        p.flags + (SDMA_FLAG0 + 8) * 4
                    },
                    arr_cnt: s.seq + SDMA_FLAG0 * 4,
                    out_base,
                    sp: true,
                    pull,
                    my_rx_ack: s.flags + (SDMA_FLAG0 + 24) * 4,
                    mh: my_m,
                    peer_m,
                    sm_peer,
                    peer_scr_ag: p.scratch + slot_off + ag_off,
                    my_scr_ag: s.scratch + slot_off + ag_off,
                    peer_ag_ready: p.flags + SP_FLAG0 * 4,
                    my_ag_ready: s.flags + SP_FLAG0 * 4,
                    peer_ag_ack: p.flags + (SP_FLAG0 + 8) * 4,
                    my_bi_up_done: s.flags + (SP_FLAG0 + 9) * 4,
                    my_ag_push_done: s.flags + (SP_FLAG0 + 17) * 4,
                });
            }
            return Ok(Some(pends));
        }
        let k_slices = sdma_slices(m);
        let sm = (m / k_slices) / 64 * 64;
        if geo_h() != 2048
            || m < 512
            || sm < 64
            || !ems.iter().all(|e| e.pf_ar_pipe && !e.ar_decode)
            || !self.lossy(ems, m * geo_h())
            || !ems.iter().all(|e| e.d.get("qw4_ar_sdma_wht6_pack").is_ok())
        {
            return Ok(None);
        }
        // At hidden = 2048: 1 row = 32 WHT6 groups = 1 chunk (1536 B symbols + 64 B bf16 scales = 1600 B).
        // First (K - 1) slices have `sm` rows (multiple of 64 -> 4 KiB-aligned offsets); last slice takes `m - (K-1)*sm`.
        let total_bytes = m * 1600;
        if total_bytes > ar_loc_bytes(self.mb) || total_bytes > hcrr_scratch_off(self.mb) {
            return Ok(None);
        }
        let seq = advance_wire(&mut self.sdma_seq)?;
        let slot = (seq & 1) as usize;
        let (prev_seq, prev_slices, prev_sp) = self.sdma_slot_active[slot];
        self.sdma_slot_active[slot] = (seq, k_slices as u32, false);
        self.sdma_dirty = true;
        self.calls_sdma += 1;
        self.calls_wht6 += 1;
        let nbytes = m * geo_h() * 2;
        let slot_off = (slot as u64) * self.mb;
        let mut pends = Vec::with_capacity(ems.len());
        for (i, em) in ems.iter_mut().enumerate() {
            let r = em.dims.rank as usize;
            let (s, p) = (self.st[r], self.st[1 - r]);
            let out_base = if carry {
                let slot = (em.layer.max(0) as usize) % 2;
                em.arena.carry[slot].take(nbytes)?
            } else {
                em.arena.take(nbytes, super::kern::Seed::None)?
            };
            // Ensure our own ar_stream finished reading s.loc from the previous SDMA AR before pack overwrites it.
            if seq > 1 {
                em.push_aux(RecAux::WaitValGte {
                    on_ar: false,
                    word: s.flags + (SDMA_FLAG0 + 24) * 4,
                    value: seq - 1,
                });
            }
            for k in 0..k_slices {
                let row0 = k * sm;
                let sm_k = if k + 1 == k_slices { m - row0 } else { sm };
                let sym_bytes_k = sm_k * 1536;
                let slice_bytes_k = sm_k * 1600;
                let byte_off_k = row0 * 1600;
                let in_k = ins[i] + row0 * geo_h() * 2;
                let loc_k = s.loc + byte_off_k;
                let dst_k = p.scratch + slot_off + byte_off_k;
                let nb = sm_k.min(64);
                em.run_pub(
                    "qw4_ar_sdma_wht6_pack",
                    [nb, 1, 1],
                    256,
                    vec![
                        Arg::P(in_k),
                        Arg::P(loc_k),
                        Arg::I((sm_k * 32) as i32),
                        Arg::I(sm_k as i32),
                        Arg::L(sym_bytes_k as i64),
                    ],
                    Group::Ar,
                )?;
                let pack_word = s.flags + (SDMA_FLAG0 + 16 + k) * 4;
                em.push_aux(RecAux::WriteVal32 {
                    on_ar: false,
                    word: pack_word,
                    value: seq,
                });
                em.push_aux(RecAux::WaitValGte {
                    on_ar: true,
                    word: pack_word,
                    value: seq,
                });
                if k == 0 && prev_seq > 0 {
                    for pk in 0..u64::from(prev_slices) {
                        em.push_aux(RecAux::WaitValGte {
                            on_ar: true,
                            word: s.flags + (SDMA_FLAG0 + 8 + pk) * 4,
                            value: prev_seq,
                        });
                    }
                    if prev_sp {
                        em.push_aux(RecAux::WaitValGte {
                            on_ar: true,
                            word: s.flags + (SP_FLAG0 + 8) * 4,
                            value: prev_seq,
                        });
                    }
                }
                em.push_aux(RecAux::SdmaCopy {
                    dst: dst_k,
                    src: loc_k,
                    bytes: slice_bytes_k,
                });
                em.run_pub_ar(
                    "qw4_ar_sdma_signal",
                    [1, 1, 1],
                    64,
                    vec![
                        Arg::P(p.flags + (SDMA_FLAG0 + k) * 4),
                        Arg::I(seq as i32),
                    ],
                    Group::Ar,
                )?;
            }
            em.push_aux(RecAux::WriteVal32 {
                on_ar: true,
                word: s.flags + (SDMA_FLAG0 + 24) * 4,
                value: seq,
            });
            em.sdma_added += 2 * k_slices as i32 - 1;
            pends.push(SdmaPend {
                format: super::exec::WireFormat::Wht6,
                seq,
                slices: k_slices as u32,
                sm,
                my_scr_slot: s.scratch + slot_off,
                loc_base: s.loc,
                my_ready: s.flags + SDMA_FLAG0 * 4,
                peer_ack: p.flags + (SDMA_FLAG0 + 8) * 4,
                arr_cnt: s.seq + SDMA_FLAG0 * 4,
                out_base,
                sp: false,
                pull: false,
                my_rx_ack: 0,
                mh: m,
                peer_m: 0,
                sm_peer: 0,
                peer_scr_ag: 0,
                my_scr_ag: 0,
                peer_ag_ready: 0,
                my_ag_ready: 0,
                peer_ag_ack: 0,
                my_bi_up_done: 0,
                my_ag_push_done: 0,
            });
        }
        Ok(Some(pends))
    }

    fn sdma_prepare_sp_out(
        &mut self,
        ems: &mut [Emitter<'_>],
        m: u64,
    ) -> Option<Vec<super::exec::SdmaOutPlan>> {
        let m0 = (m / 2) & !63;
        let m1 = m - m0;
        let m_max = m0.max(m1);
        let k_slices = sdma_sp_slices(m);
        let sm0 = (m0 / k_slices) / 64 * 64;
        let sm1 = (m1 / k_slices) / 64 * 64;
        let format = super::exec::WireFormat::for_reduce(self.lossy(ems, m * geo_h()));
        let rs_bytes_max = m_max * format.row_bytes();
        let ag_off = rs_bytes_max.next_multiple_of(4096);
        let ag_bytes_max = m_max * geo_h() * 2;
        if geo_h() != 2048
            || m < 512
            || m0 < 256
            || m1 < 256
            || sm0 < 64
            || sm1 < 64
            || !sdma_sp_enabled()
            || !sdma_slice_out_proj_enabled()
            || !ems
                .iter()
                .all(|e| e.pf_ar_pipe && !e.ar_decode && e.tap_layer < 0)
            || !format.enabled()
            || !ems.iter().all(|e| {
                e.d.get(format.pack()).is_ok() && e.d.get(format.fold()).is_ok() && e.d.get("fn119b_copy").is_ok()
            })
            || 2 * rs_bytes_max > ar_loc_bytes(self.mb)
            || ag_off + ag_bytes_max > hcrr_scratch_off(self.mb)
        {
            return None;
        }
        let seq = advance_wire(&mut self.sdma_seq).ok()?;
        let slot = (seq & 1) as usize;
        let (prev_seq, prev_slices, prev_sp) = self.sdma_slot_active[slot];
        self.sdma_slot_active[slot] = (seq, k_slices as u32, true);
        self.sdma_dirty = true;
        self.calls_sdma += 1;
        if format == super::exec::WireFormat::Bf16 {
            self.calls_exact += 1;
        } else {
            self.calls_wht6 += 1;
        }
        let pull = sdma_pull_enabled();
        let slot_off = (slot as u64) * self.mb;
        let mut plans = Vec::with_capacity(ems.len());
        for em in ems.iter() {
            let r = em.dims.rank as usize;
            let (s, p) = (self.st[r], self.st[1 - r]);
            let (my_row0, my_m, peer_row0, peer_m) = sdma_sp_split(m, em.dims.rank);
            let sm_my = if r == 0 { sm0 } else { sm1 };
            let sm_peer = if r == 0 { sm1 } else { sm0 };
            let loc_self = s.loc + rs_bytes_max;
            let pend = SdmaPend {
                format,
                seq,
                slices: k_slices as u32,
                sm: sm_my,
                my_scr_slot: if pull { s.loc } else { s.scratch + slot_off },
                loc_base: loc_self,
                my_ready: if pull {
                    s.flags + (SDMA_FLAG0 + 16) * 4
                } else {
                    s.flags + SDMA_FLAG0 * 4
                },
                peer_ack: if pull {
                    s.flags + (SDMA_FLAG0 + 25) * 4
                } else {
                    p.flags + (SDMA_FLAG0 + 8) * 4
                },
                arr_cnt: s.seq + SDMA_FLAG0 * 4,
                out_base: 0,
                sp: true,
                pull,
                my_rx_ack: s.flags + (SDMA_FLAG0 + 24) * 4,
                mh: my_m,
                peer_m,
                sm_peer,
                peer_scr_ag: p.scratch + slot_off + ag_off,
                my_scr_ag: s.scratch + slot_off + ag_off,
                peer_ag_ready: p.flags + SP_FLAG0 * 4,
                my_ag_ready: s.flags + SP_FLAG0 * 4,
                peer_ag_ack: p.flags + (SP_FLAG0 + 8) * 4,
                my_bi_up_done: s.flags + (SP_FLAG0 + 9) * 4,
                my_ag_push_done: s.flags + (SP_FLAG0 + 17) * 4,
            };
            plans.push(super::exec::SdmaOutPlan {
                seq,
                prev_seq,
                prev_slices,
                prev_sp,
                pull,
                k_slices,
                my_row0,
                my_m,
                peer_row0,
                peer_m,
                sm_my,
                sm_peer,
                rs_bytes_max,
                s_flags: s.flags,
                p_flags: p.flags,
                s_loc: s.loc,
                s_scr_slot: s.scratch + slot_off,
                p_scr_slot: p.scratch + slot_off,
                pend,
            });
        }
        Some(plans)
    }

    fn sdma_sp_unshard_peer_half(
        &mut self,
        ems: &mut [Emitter<'_>],
        hids: &[u64],
        injos: &[u64],
        m: u64,
    ) -> anyhow::Result<()> {
        // Drain any prior SDMA slots first so both ar_scratch slots are idle.
        self.drain_sdma(ems);
        let m0 = (m / 2) & !63;
        let m1 = m - m0;
        let m_max = m0.max(m1);
        let chunk_cap = (hcrr_scratch_off(self.mb) & !4095).min(16 << 20);
        // Build the chunk plan once from m_max so both ranks use identical monotonic u_seq and slot parity.
        let mut plan: Vec<(usize, u64, u32, usize)> = Vec::new();
        for (buf_idx, max_bytes) in [(0usize, m_max * geo_w() * 2), (1usize, m_max * 4 * 2)] {
            let mut off = 0u64;
            while off < max_bytes {
                let u_seq = advance_wire(&mut self.sp_unshard_seq)?;
                let slot = (u_seq & 1) as usize;
                plan.push((buf_idx, off, u_seq, slot));
                off += chunk_cap;
            }
        }
        let n_chunks = plan.len();
        if n_chunks == 0 {
            return Ok(());
        }
        let last_seq = plan[n_chunks - 1].2;
        for (i, em) in ems.iter_mut().enumerate() {
            let r = em.dims.rank as usize;
            let (s, p) = (self.st[r], self.st[1 - r]);
            let (my_row0, my_m, peer_row0, peer_m) = sdma_sp_split(m, em.dims.rank);
            let my_off = [my_row0 * geo_w() * 2, my_row0 * 4 * 2];
            let peer_off = [peer_row0 * geo_w() * 2, peer_row0 * 4 * 2];
            let my_tot = [my_m * geo_w() * 2, (my_m * 4 * 2).next_multiple_of(16)];
            let peer_tot = [peer_m * geo_w() * 2, (peer_m * 4 * 2).next_multiple_of(16)];
            let bases = [hids[i], injos[i]];
            let mut added_k = 0i32;
            for (step, &(buf_idx, off, u_seq, slot)) in plan.iter().enumerate() {
                let slot_off = (slot as u64) * self.mb;
                let send_len = my_tot[buf_idx].saturating_sub(off).min(chunk_cap);
                let recv_len = peer_tot[buf_idx].saturating_sub(off).min(chunk_cap);
                let src = bases[buf_idx] + my_off[buf_idx] + off;
                let dst = bases[buf_idx] + peer_off[buf_idx] + off;
                em.push_aux(RecAux::WriteVal32 {
                    on_ar: false,
                    word: s.flags + (SP_FLAG0 + 20) * 4,
                    value: u_seq,
                });
                em.push_aux(RecAux::WaitValGte {
                    on_ar: true,
                    word: s.flags + (SP_FLAG0 + 20) * 4,
                    value: u_seq,
                });
                if step >= 2 {
                    em.push_aux(RecAux::WaitValGte {
                        on_ar: true,
                        word: s.flags + (SP_FLAG0 + 19) * 4,
                        value: plan[step - 2].2,
                    });
                }
                if send_len > 0 {
                    em.push_aux(RecAux::SdmaCopy {
                        dst: p.scratch + slot_off,
                        src,
                        bytes: send_len,
                    });
                }
                em.run_pub_ar(
                    "qw4_ar_sdma_signal",
                    [1, 1, 1],
                    64,
                    vec![
                        Arg::P(p.flags + (SP_FLAG0 + 18) * 4),
                        Arg::I(u_seq as i32),
                    ],
                    Group::Ar,
                )?;
                added_k += 1;
                em.push_aux(RecAux::WaitValGte {
                    on_ar: false,
                    word: s.flags + (SP_FLAG0 + 18) * 4,
                    value: u_seq,
                });
                if recv_len > 0 {
                    let n16 = recv_len / 16;
                    em.run_pub(
                        "fn119b_copy",
                        [n16.div_ceil(256), 1, 1],
                        256,
                        vec![
                            Arg::P(s.scratch + slot_off),
                            Arg::P(dst),
                            Arg::I(i32::try_from(n16)?),
                        ],
                        Group::Ar,
                    )?;
                    added_k += 1;
                }
                em.run_pub(
                    "qw4_ar_sdma_signal",
                    [1, 1, 1],
                    64,
                    vec![
                        Arg::P(p.flags + (SP_FLAG0 + 19) * 4),
                        Arg::I(u_seq as i32),
                    ],
                    Group::Ar,
                )?;
                added_k += 1;
            }
            em.push_aux(RecAux::WriteVal32 {
                on_ar: true,
                word: s.flags + (SP_FLAG0 + 21) * 4,
                value: last_seq,
            });
            em.push_aux(RecAux::WaitValGte {
                on_ar: false,
                word: s.flags + (SP_FLAG0 + 21) * 4,
                value: last_seq,
            });
            em.push_aux(RecAux::WaitValGte {
                on_ar: false,
                word: s.flags + (SP_FLAG0 + 19) * 4,
                value: last_seq,
            });
            em.sdma_added += added_k;
        }
        Ok(())
    }
}

/// A host-only reduce for sizing and launch-count tests (same allocations, same launches).
pub fn fake_pair() -> anyhow::Result<ArPair> {
    Ok(ArPair {
        rules: ArRules::prod()?,
        st: [ArState::default(); 2],
        mb: AR_MB,
        calls_exact: 0,
        calls_wht6: 0,
        decode_exact: true,
        calls_decode_exact: 0,
        ll: false,
        calls_ll: 0,
        gp: false,
        calls_gp: 0,
        far: false,
        calls_far: 0,
        far_stood_down: 0,
        mix: MixPush::Off,
        calls_mix: 0,
        mix_stood_down: 0,
        sdma_seq: 0,
        sdma_slot_active: [(0, 0, false); 2],
        sdma_dirty: false,
        calls_sdma: 0,
        sp_unshard_seq: 0,
    })
}

/// One rank on its card.
pub struct RankDev<'h> {
    pub hip: &'h HipThread,
    pub rank: u32,
    pub stream: Stream,
    /// Dedicated hardware-queue stream for zero-CU hardware SDMA P2P copies + signals (`create_stream_own_queue`).
    pub ar_stream: Stream,
    /// The arena (shared: FN42b's borrow lends its wide tail to the expert tier's copy queue).
    pub arena: std::rc::Rc<DevicePtr>,
    /// Pre-allocated per-step timing events (`ev.0`, `ev.1`) so `decode_step_with` avoids
    /// `hipEventCreate`/`hipEventDestroy` on every decode step.
    pub step_ev: (Event, Event),
    /// Pre-allocated pinned host staging buffer (4 MiB) for async batched `Emb` + `consts` H2D.
    pub step_pin: saber_hip::PinnedBuf,
    /// Per-chunk constant tables.
    pub consts: DevicePtr,
    /// The bf16 cos/sin cache.
    pub cs: DevicePtr,
    /// Fill the scratch region with this byte before every layer (the poison arm).
    pub poison: Option<u8>,
    /// Per-op events (the timing arm): (group, layer, symbol, start, end).
    pub op_timing: bool,
    /// FN54b: the gate timer (`--fn-gate-time`): its event pairs and the pairs used this step.
    pub gate_time: bool,
    pub gate_pool: Vec<(Event, Event)>,
    pub gate_used: usize,
    pub timed: Vec<(Group, i32, String, usize)>,
    pool: Vec<(Event, Event)>,
    pub launches: u64,
    pub capture_symbols: Option<std::collections::BTreeMap<String, u64>>,
    /// Memsets issued by `exec` (seeds + the poison arm): graph nodes beside the launches (FN14).
    pub memsets: u64,
    /// FN14's verify arm: `exec` digests the records and the seeds and launches NOTHING.
    pub dry: bool,
    /// FNV-1a over every record (symbol, grid, block, LDS, kernarg image) and seed range `exec` saw
    /// since the caller last reset it: the captured graph's identity.
    pub digest: u64,
    pub ar: Option<(DevicePtr, DevicePtr, DevicePtr, DevicePtr)>,
    /// FN57: how this rank's host waits for the card (`--host-wait`).
    pub host_wait: saber_exec::HostWait,
    /// FN57: the aimed arm's memory (per wait key, the minimum of the recent waits).
    aims: std::cell::RefCell<saber_exec::AimMemory>,
    /// FN57: per step wait (key, step wall ms, wait ms, excess ms = the wait's return past the
    /// card's end as the host can bound it: issue-to-return minus the device span).
    pub waits: std::cell::RefCell<Vec<(u64, f64, f64, f64)>>,
}

/// FNV-1a, folded (the digest of a launch list).
pub(super) fn fnv(h: &mut u64, b: &[u8]) {
    for x in b {
        *h ^= u64::from(*x);
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

/// The digest's start value.
pub const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

impl<'h> RankDev<'h> {
    pub fn new(
        hip: &'h HipThread,
        rank: u32,
        sizes: ArenaSizes,
        cs_bytes: &[u8],
    ) -> anyhow::Result<RankDev<'h>> {
        let stream = hip.create_stream(StreamFlags::NonBlocking)?;
        let dev_id = hip.current_device()?;
        let cus = hip.device_attribute(
            dev_id,
            saber_hip::DeviceAttribute::MultiprocessorCount.id(),
        )?;
        let ar_stream = hip.create_stream_own_queue(u32::try_from(cus.max(1)).unwrap_or(1))?;
        let step_ev = (
            hip.create_event(EventFlags::Default)?,
            hip.create_event(EventFlags::Default)?,
        );
        let step_pin = hip.host_malloc(4 << 20)?;
        let arena = std::rc::Rc::new(hip.malloc(sizes.total())?);
        hip.memset(&arena, 0, &stream)?;
        let consts = hip.malloc(8 << 20)?;
        let cs = hip.malloc(cs_bytes.len() as u64)?;
        hip.memcpy_h2d_blocking(&cs, cs_bytes, &stream)?;
        Ok(RankDev {
            hip,
            rank,
            stream,
            ar_stream,
            step_ev,
            step_pin,
            arena,
            consts,
            cs,
            poison: None,
            op_timing: false,
            gate_time: false,
            gate_pool: Vec::new(),
            gate_used: 0,
            timed: Vec::new(),
            pool: Vec::new(),
            launches: 0,
            capture_symbols: None,
            memsets: 0,
            dry: false,
            digest: FNV0,
            ar: None,
            host_wait: super::run::DEFAULT_FN_HOST_WAIT,
            aims: std::cell::RefCell::new(saber_exec::AimMemory::default()),
            waits: std::cell::RefCell::new(Vec::new()),
        })
    }

    /// The reduce's allocations on this card (zeroed; peer access is the caller's).
    pub fn ar_alloc(&mut self, rules: &ArRules, mb: u64) -> anyhow::Result<ArState> {
        let hip = self.hip;
        let scratch = hip.malloc_with_flags(2 * mb, MallocFlags::FineGrained)?;
        let words = rules.max_blocks.max(640);
        let flags = hip.malloc_with_flags(words * 4, MallocFlags::FineGrained)?;
        let seq = hip.malloc(words * 4)?;
        anyhow::ensure!(
            rules.group == AR_WHT_GROUP,
            "[ar] group {} != the local pack's {AR_WHT_GROUP}",
            rules.group
        );
        let loc = hip.malloc(ar_loc_bytes(mb))?;
        for d in [&scratch, &flags, &seq, &loc] {
            hip.memset(d, 0, &self.stream)?;
        }
        hip.sync_stream(&self.stream)?;
        let st = ArState {
            scratch: scratch.addr().as_u64(),
            flags: flags.addr().as_u64(),
            seq: seq.addr().as_u64(),
            loc: loc.addr().as_u64(),
        };
        self.ar = Some((scratch, flags, seq, loc));
        Ok(st)
    }

    /// FN57: wait for everything on the compute stream by this boot's arm: `spin` / `block` = the
    /// runtime's `hipStreamSynchronize` (an active wait, or the interrupt sleep under the
    /// BlockingSync schedule set at boot); `aimed` = ws-h32's aimed poll at `key`'s recent waits
    /// first, so the runtime's wait that follows finds the work done.
    ///
    /// # Errors
    /// A HIP call failing, or the aimed poll's deadline.
    pub fn wait_stream(&self, key: u64) -> anyhow::Result<()> {
        if self.host_wait == saber_exec::HostWait::Aimed {
            let aim = self.aims.borrow().aim(key);
            let seen = saber_exec::wait_polled(
                || Ok(self.hip.stream_ready(&self.stream)?),
                "the rank's stream",
                saber_exec::WaitWindow::STEP,
                aim,
            )?;
            self.aims.borrow_mut().observe(key, &seen);
        }
        self.hip.sync_stream(&self.stream)?;
        Ok(())
    }

    /// FN57: [`RankDev::wait_stream`] on one event (a step's end).
    ///
    /// # Errors
    /// A HIP call failing, or the aimed poll's deadline.
    pub fn wait_event(&self, ev: &Event, key: u64) -> anyhow::Result<()> {
        if self.host_wait == saber_exec::HostWait::Aimed {
            let aim = self.aims.borrow().aim(key);
            let seen = saber_exec::wait_polled(
                || Ok(self.hip.query_event(ev)?),
                "the step's end",
                saber_exec::WaitWindow::STEP,
                aim,
            )?;
            self.aims.borrow_mut().observe(key, &seen);
        }
        self.hip.sync_event(ev)?;
        Ok(())
    }

    /// FN57: the end-of-run sleeper line: the step waits' excess past the card (p50 / p99 / max),
    /// the waits' own wall, and the TAIL (steps whose wall passed twice their key's median).
    #[must_use]
    pub fn wait_line(&self) -> String {
        let w = self.waits.borrow();
        let q = |mut v: Vec<f64>, p: f64| -> f64 {
            if v.is_empty() {
                return 0.0;
            }
            v.sort_by(f64::total_cmp);
            v[((v.len() - 1) as f64 * p).round() as usize]
        };
        let ex: Vec<f64> = w.iter().map(|x| x.3).collect();
        let wt: Vec<f64> = w.iter().map(|x| x.2).collect();
        let mut keys: Vec<u64> = w.iter().map(|x| x.0).collect();
        keys.sort_unstable();
        keys.dedup();
        let mut tail = 0usize;
        let mut worst = 0f64;
        for k in keys {
            let st: Vec<f64> = w.iter().filter(|x| x.0 == k).map(|x| x.1).collect();
            let med = q(st.clone(), 0.5);
            for s in st {
                if s > 2.0 * med {
                    tail += 1;
                }
                if med > 0.0 {
                    worst = worst.max(s / med);
                }
            }
        }
        format!(
            "fnwait57 rank{}: arm {} schedule {:?} | {} step waits | excess ms p50 {:.3} p99 {:.3} max {:.3} | wait ms p50 {:.3} p99 {:.3} | tail {} steps > 2x their key's median (worst {:.2}x)",
            self.rank,
            self.host_wait,
            self.hip.device_schedule().ok().flatten(),
            ex.len(),
            q(ex.clone(), 0.5),
            q(ex.clone(), 0.99),
            q(ex, 1.0),
            q(wt.clone(), 0.5),
            q(wt, 0.99),
            tail,
            worst
        )
    }

    #[must_use]
    pub fn base(&self) -> u64 {
        self.arena.addr().as_u64()
    }

    /// Launch everything emitted since the last flush: the seeds, then the launches, in order.
    pub fn exec(&mut self, table: &FunctionTable<'_>, em: &mut Emitter<'_>) -> anyhow::Result<()> {
        let base = self.base();
        let recs = std::mem::take(&mut em.recs);
        let seeds = em.arena.drain_seeds();
        if !self.dry && !self.op_timing {
            let mut jobs: Vec<Job<'_>> = Vec::with_capacity(1 + seeds.len() + recs.len());
            if let Some(p) = self.poison {
                if recs.iter().any(|r| r.layer >= 0 && !r.capture) {
                    fnv(&mut self.digest, &[0xA5, p]);
                    jobs.push(Job::MemsetAt {
                        dst: &self.arena,
                        dst_offset: em.arena.scratch.base - base,
                        value: p,
                        bytes: em.arena.scratch.cap,
                        stream: &self.stream,
                    });
                    self.memsets += 1;
                }
            }
            for &(a, n, v) in &seeds {
                fnv(&mut self.digest, &a.to_le_bytes());
                fnv(&mut self.digest, &n.to_le_bytes());
                fnv(&mut self.digest, &[v]);
                jobs.push(Job::MemsetAt {
                    dst: &self.arena,
                    dst_offset: a - base,
                    value: v,
                    bytes: n,
                    stream: &self.stream,
                });
                self.memsets += 1;
            }
            for r in &recs {
                if let Some(aux) = r.aux {
                    match aux {
                        RecAux::WriteVal32 { on_ar, word, value } => {
                            fnv(&mut self.digest, &[0xE1, u8::from(on_ar)]);
                            fnv(&mut self.digest, &word.to_le_bytes());
                            fnv(&mut self.digest, &value.to_le_bytes());
                            let st = if on_ar { &self.ar_stream } else { &self.stream };
                            jobs.push(Job::StreamWriteValue32 {
                                stream: st,
                                word: DeviceAddr::NULL.offset(word).context("cp write word")?,
                                value,
                            });
                            continue;
                        }
                        RecAux::WaitValGte { on_ar, word, value } => {
                            fnv(&mut self.digest, &[0xE2, u8::from(on_ar)]);
                            fnv(&mut self.digest, &word.to_le_bytes());
                            fnv(&mut self.digest, &value.to_le_bytes());
                            let st = if on_ar { &self.ar_stream } else { &self.stream };
                            jobs.push(Job::StreamWaitValueGte {
                                stream: st,
                                word: DeviceAddr::NULL.offset(word).context("cp wait word")?,
                                value,
                                mask: u32::MAX,
                            });
                            continue;
                        }
                        RecAux::SdmaCopy { dst, src, bytes } => {
                            fnv(&mut self.digest, &[0xE3]);
                            fnv(&mut self.digest, &dst.to_le_bytes());
                            fnv(&mut self.digest, &src.to_le_bytes());
                            fnv(&mut self.digest, &bytes.to_le_bytes());
                            jobs.push(Job::MemcpyD2dNoCuAddr {
                                dst: DeviceAddr::NULL.offset(dst).context("sdma dst addr")?,
                                src: DeviceAddr::NULL.offset(src).context("sdma src addr")?,
                                bytes,
                                stream: &self.ar_stream,
                            });
                            continue;
                        }
                        RecAux::OnArStream => {
                            fnv(&mut self.digest, &[0xE4]);
                        }
                    }
                }
                fnv(&mut self.digest, r.sym.as_bytes());
                for g in r.grid {
                    fnv(&mut self.digest, &g.to_le_bytes());
                }
                fnv(&mut self.digest, &r.block.to_le_bytes());
                fnv(&mut self.digest, &r.shared.to_le_bytes());
                fnv(&mut self.digest, &r.args);
                let (f, _) = table
                    .get(r.plugin, &r.sym)
                    .with_context(|| format!("{}::{} not loaded", r.plugin, r.sym))?;
                let on_ar = matches!(r.aux, Some(RecAux::OnArStream));
                let target_stream = if on_ar { &self.ar_stream } else { &self.stream };
                jobs.push(Job::Launch {
                    function: f,
                    grid: r.grid,
                    block: [r.block, 1, 1],
                    dynamic_lds: r.shared,
                    stream: target_stream,
                    kernargs: &r.args,
                });
                if let Some(counts) = &mut self.capture_symbols {
                    *counts.entry(r.sym.clone()).or_default() += 1;
                }
                self.launches += 1;
            }
            self.hip.run_batch(&jobs).context("batched exec")?;
            return Ok(());
        }
        if let Some(p) = self.poison {
            if recs.iter().any(|r| r.layer >= 0 && !r.capture) {
                fnv(&mut self.digest, &[0xA5, p]);
                if !self.dry {
                    self.hip.memset_at(
                        &self.arena,
                        em.arena.scratch.base - base,
                        em.arena.scratch.cap,
                        p,
                        &self.stream,
                    )?;
                    self.memsets += 1;
                }
            }
        }
        for (a, n, v) in seeds {
            fnv(&mut self.digest, &a.to_le_bytes());
            fnv(&mut self.digest, &n.to_le_bytes());
            fnv(&mut self.digest, &[v]);
            if !self.dry {
                self.hip
                    .memset_at(&self.arena, a - base, n, v, &self.stream)?;
                self.memsets += 1;
            }
        }
        for mut r in recs {
            if let Some(aux) = r.aux {
                match aux {
                    RecAux::WriteVal32 { on_ar, word, value } => {
                        fnv(&mut self.digest, &[0xE1, u8::from(on_ar)]);
                        fnv(&mut self.digest, &word.to_le_bytes());
                        fnv(&mut self.digest, &value.to_le_bytes());
                        if !self.dry {
                            let st = if on_ar { &self.ar_stream } else { &self.stream };
                            self.hip.run_batch(&[Job::StreamWriteValue32 {
                                stream: st,
                                word: DeviceAddr::NULL.offset(word).context("cp write word")?,
                                value,
                            }])?;
                        }
                        continue;
                    }
                    RecAux::WaitValGte { on_ar, word, value } => {
                        fnv(&mut self.digest, &[0xE2, u8::from(on_ar)]);
                        fnv(&mut self.digest, &word.to_le_bytes());
                        fnv(&mut self.digest, &value.to_le_bytes());
                        if !self.dry {
                            let st = if on_ar { &self.ar_stream } else { &self.stream };
                            self.hip.run_batch(&[Job::StreamWaitValueGte {
                                stream: st,
                                word: DeviceAddr::NULL.offset(word).context("cp wait word")?,
                                value,
                                mask: u32::MAX,
                            }])?;
                        }
                        continue;
                    }
                    RecAux::SdmaCopy { dst, src, bytes } => {
                        fnv(&mut self.digest, &[0xE3]);
                        fnv(&mut self.digest, &dst.to_le_bytes());
                        fnv(&mut self.digest, &src.to_le_bytes());
                        fnv(&mut self.digest, &bytes.to_le_bytes());
                        if !self.dry {
                            self.hip.memcpy_d2d_nocu_addr_async(
                                DeviceAddr::NULL.offset(dst).context("sdma dst addr")?,
                                DeviceAddr::NULL.offset(src).context("sdma src addr")?,
                                bytes,
                                &self.ar_stream,
                            )?;
                        }
                        continue;
                    }
                    RecAux::OnArStream => {
                        fnv(&mut self.digest, &[0xE4]);
                    }
                }
            }
            fnv(&mut self.digest, r.sym.as_bytes());
            for g in r.grid {
                fnv(&mut self.digest, &g.to_le_bytes());
            }
            fnv(&mut self.digest, &r.block.to_le_bytes());
            fnv(&mut self.digest, &r.shared.to_le_bytes());
            fnv(&mut self.digest, &r.args);
            if self.dry {
                continue;
            }
            let (f, _) = table
                .get(r.plugin, &r.sym)
                .with_context(|| format!("{}::{} not loaded", r.plugin, r.sym))?;
            let on_ar = matches!(r.aux, Some(RecAux::OnArStream));
            let target_stream = if on_ar { &self.ar_stream } else { &self.stream };
            let ev = if self.op_timing && !on_ar {
                let i = self.timed.len();
                if self.pool.len() <= i {
                    self.pool.push((
                        self.hip.create_event(EventFlags::Default)?,
                        self.hip.create_event(EventFlags::Default)?,
                    ));
                }
                self.hip.record_event(&self.pool[i].0, target_stream)?;
                self.timed.push((r.group, r.layer, r.sym.clone(), i));
                Some(i)
            } else {
                None
            };
            self.hip
                .launch(
                    f,
                    r.grid,
                    [r.block, 1, 1],
                    r.shared,
                    target_stream,
                    &mut r.args,
                )
                .with_context(|| format!("launch {}", r.sym))?;
            if let Some(i) = ev {
                self.hip.record_event(&self.pool[i].1, target_stream)?;
            }
            if let Some(counts) = &mut self.capture_symbols {
                *counts.entry(r.sym.clone()).or_default() += 1;
            }
            self.launches += 1;
        }
        Ok(())
    }

    /// Per-op times (ms) of the timing arm since the last call: (group, layer, symbol, ms).
    pub fn take_times(&mut self) -> anyhow::Result<Vec<(Group, i32, String, f64)>> {
        self.hip.sync_stream(&self.stream)?;
        let mut out = Vec::with_capacity(self.timed.len());
        for (g, l, s, i) in std::mem::take(&mut self.timed) {
            let ms = self.hip.elapsed_ms(&self.pool[i].0, &self.pool[i].1)?;
            out.push((g, l, s, f64::from(ms)));
        }
        Ok(out)
    }
}

impl Emitter<'_> {
    /// `run` for the reduce (outside this module's privacy).
    pub fn run_pub(
        &mut self,
        sym: &str,
        grid: [u64; 3],
        block: u64,
        args: Vec<Arg>,
        g: Group,
    ) -> anyhow::Result<()> {
        self.run(sym, grid, block, args, g)
    }

    /// QW4-W10c: `run` on `RankDev::ar_stream`.
    pub fn run_pub_ar(
        &mut self,
        sym: &str,
        grid: [u64; 3],
        block: u64,
        args: Vec<Arg>,
        g: Group,
    ) -> anyhow::Result<()> {
        self.run(sym, grid, block, args, g)?;
        if let Some(last) = self.recs.last_mut() {
            last.aux = Some(RecAux::OnArStream);
        }
        Ok(())
    }

    /// QW4-W10c: push a non-kernel side-stream / SDMA auxiliary op into `recs`.
    pub fn push_aux(&mut self, aux: RecAux) {
        self.recs.push(super::kern::Rec {
            plugin: "",
            sym: String::new(),
            grid: [0, 0, 0],
            block: 0,
            args: Vec::new(),
            group: Group::Ar,
            layer: self.layer,
            capture: self.capture,
            shared: 0,
            aux: Some(aux),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{ar_ledger_bytes, ar_loc_bytes, ar_mb, geo_h, ArRules, AR_MB, AR_WHT_GROUP};
    use crate::flashnext::run::{MAX_ROWS, WIDE_ROWS_MAX};

    #[test]
    fn exact_mailbox_and_sequence_boundaries() {
        for rows in [1, 512, 2048, 4096, 8192] {
            let mb = super::boot_mailbox(rows, true);
            assert!(u64::from(rows) * geo_h() * 2 <= super::hcrr_scratch_off(mb));
            assert_eq!(super::boot_mailbox(rows, false), ar_mb(rows));
        }
        let mut seq = u32::MAX - 1;
        assert_eq!(super::advance_wire(&mut seq).unwrap(), u32::MAX);
        assert!(super::advance_wire(&mut seq).is_err());
        assert_eq!(seq, u32::MAX);
    }

    /// The bytes one wht6 reduce of `n` elements writes into `loc` (packed symbols, then f32
    /// scales from `mb / 2`): the spec's layout (CR2-4a 2.3.5 / 3.1).
    fn loc_need(mb: u64, n: u64) -> u64 {
        mb / 2 + n / AR_WHT_GROUP * 4
    }

    /// The pre-fix size (`mb / 2 + mb / 32 + 4096`): the negative control.
    fn loc_old(mb: u64) -> u64 {
        mb / 2 + mb / 32 + 4096
    }

    /// FIX-AR-LOC (CR2-4b `oob_finding`): the local pack covers the scale area of every reduce the
    /// emitter admits, at every served chunk (the clamp MAX_ROWS..=WIDE_ROWS_MAX, the plan's
    /// `ar_mb(max(m, MAX_ROWS))`, below-clamp chunks), at every mailbox the doubling law can pick,
    /// and the pre-fix size fails at the served 8,192-row chunk by exactly the measured 258,048 B.
    #[test]
    fn the_local_pack_covers_every_admitted_wht6_scale_area() {
        let r = ArRules::prod().unwrap();
        assert_eq!(r.group, AR_WHT_GROUP, "[ar] group");
        // every chunk width a boot can serve, its widest reduce = rows x hidden
        for rows in 1..=WIDE_ROWS_MAX {
            for mb in [ar_mb(rows), ar_mb(rows.max(MAX_ROWS))] {
                let n = u64::from(rows) * geo_h();
                if n * 6 / 8 > mb / 2 {
                    continue; // the emitter refuses it (payload over the mailbox)
                }
                assert!(loc_need(mb, n) <= ar_loc_bytes(mb), "rows {rows} mb {mb}");
            }
        }
        // every mailbox the doubling law can pick (an mb override / a wider cap): the widest
        // message the emitter's payload guard admits still fits
        for k in 0..8 {
            let mb = AR_MB << k;
            let n_max = (mb / 2) * 8 / 6 / AR_WHT_GROUP * AR_WHT_GROUP;
            assert!(n_max * 6 / 8 <= mb / 2);
            assert!(loc_need(mb, n_max) <= ar_loc_bytes(mb), "mb {mb}");
            assert!(ar_loc_bytes(mb) >= loc_old(mb), "only `loc` grows");
        }
        // the finding: the served 8,192-row chunk at mb 32 MiB
        let mb = ar_mb(8192);
        assert_eq!(mb, 32 << 20);
        let n = 8192 * geo_h();
        assert_eq!(n, 20_971_520);
        assert_eq!(loc_old(mb), 17_829_888);
        assert_eq!(loc_need(mb, n), 18_087_936);
        assert_eq!(
            loc_need(mb, n) - loc_old(mb),
            258_048,
            "the old size overflows"
        );
        assert_eq!(ar_loc_bytes(mb), 18_179_412);
        assert_eq!(ar_loc_bytes(mb) - loc_old(mb), 349_524, "extra VRAM a rank");
        assert_eq!(ar_loc_bytes(AR_MB) - loc_old(AR_MB), 174_760);
        // the 27B's rule is safe by its bf16 bound (n * 2 <= max_bytes): unchanged
        let rules = saber_kernels::saber::SaberRules::prod_saber().unwrap();
        let mx = rules.ar.max_bytes;
        let cap = rules.workspace["ar_loc_pack"].capacity_bytes;
        assert!(mx / 2 + (mx / 2) / AR_WHT_GROUP * 4 <= cap);
    }

    /// FIX-AR-LOC: the `fn.buffers` ledger's reduce term (unchanged) still covers what
    /// `ar_alloc` allocates with the larger local pack, so the expert-slot remainder and the FN130
    /// boot window are the same numbers as before the fix.
    #[test]
    fn the_ar_ledger_term_covers_ar_alloc() {
        let r = ArRules::prod().unwrap();
        for rows in [MAX_ROWS, 4096, WIDE_ROWS_MAX] {
            let mb = ar_mb(rows);
            let alloc = 2 * mb + 2 * r.max_blocks * 4 + ar_loc_bytes(mb);
            assert!(alloc <= ar_ledger_bytes(mb), "rows {rows}: {alloc}");
        }
        assert_eq!(
            ar_ledger_bytes(32 << 20),
            2 * (32 << 20) + 17_825_792 + (1 << 20)
        );
    }
}
