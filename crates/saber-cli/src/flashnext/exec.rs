//! The Flash-Next layer executor (FN12): `layer_graph`'s op list as launches.
//!
//! Every op is the FN9 / FN9b harness's (`tools/capture/fn9/fn9_layers.py`, the bar gate A holds
//! this to byte for byte): the same kernels, the same grids, the same arguments in the same order;
//! the HC mixes take FN11's v2 routes through `FlashNextRules::mix_plan` (byte-identical to FN5's
//! symbols of the same `sps`, FN11's kernel-vs-kernel oracle); the bf16 GEMMs FN5's routes
//! (`bgemm_route`); the MoE block FN4's train + FN9's shared-gate GEMV (7 launches) at
//! `moe::measured_cell`; the GDN core FN9b's exact-gate scan; the attention FN6's prefill body.
//!
//! What the harness allocated fresh and zeroed per op, the executor takes from the rank's arena
//! under the SEED LAW ([`Seed`]): counters, route tables, the `-1` row map and the per-sequence
//! states start seeded; everything else is scratch that its own op writes before anything reads it
//! (the poison arm, `--fn-poison`, proves it on the card: a 0xA5-filled arena gives the same bytes).

use anyhow::{ensure, Context};
use saber_kernels::flashnext::{FlashNextRules, MixMode, MixOut};
use saber_kernels::moe::{self, MoeGemm};
use saber_model::qwen4_exp::layer_graph::Group;
pub use saber_model::qwen4_exp::layer_graph::{moe_block_front, moe_block_fused, MoeTrain};
use saber_model::qwen4_exp::QwGeom;

use super::kern::{Arena, Arg, Bump, Decls, Rec, RecAux, Seed};

/// QW4-WP1c: the boot geometry's hidden size (Flash-Next 2,560; was the const `H`).
#[inline]
pub fn geo_h() -> u64 {
    u64::from(super::boot_geom().hidden)
}
/// QW4-WP1c: the boot geometry's HC stream width `hidden x hc_count` (Flash-Next 10,240; was `W`).
#[inline]
pub fn geo_w() -> u64 {
    u64::from(super::boot_geom().hc_width())
}
/// QW4-WP6b: one row's route ids in bytes (`top_k` i32: Flash-Next 40, Qwen4 32) -- the route-id
/// log's row, the glue fold's ids stride, every reader of either. A fixed 40 under Qwen4 put the
/// fold's ids beside the router's (top-8) allocation, so the log the tier / trace read was zeros.
#[inline]
pub fn rid_w() -> u64 {
    4 * u64::from(super::boot_geom().top_k)
}
/// QW4-WP6: FN33's int2 head groups a row at the boot hidden (`fn33::NG` 20 at 2,560, 16 at 2,048 =
/// `qw4::int2_groups`).
#[inline]
pub fn i2_ng() -> u64 {
    saber_kernels::fn33::ng_at(geo_h() as usize) as u64
}
/// QW4-WP6: FN33's int2 head's packed bytes a row at the boot hidden (`fn33::ROW_BYTES` at 2,560).
#[inline]
pub fn i2_row_bytes() -> u64 {
    saber_kernels::fn33::row_bytes_at(geo_h() as usize) as u64
}
/// QW4-WP6: the drafter chain's payload row at the boot hidden, `2 x H + LANES` bf16
/// (`fn22::PAY_ROW` 5,136 at 2,560; 4,112 at 2,048 -- WP2a3's twin law).
#[inline]
pub fn pay_row() -> u64 {
    2 * geo_h() + u64::from(saber_kernels::fn22::LANES)
}
pub const HD: u64 = 256;
pub const EPS: f32 = 1e-6;
pub const VOCAB: u64 = 248_320;
/// The indexer's raw-key ring rows per sequence per layer at spec 0..4 (EXEC §13: `4 ceil((4+spec)/4)`).
#[cfg_attr(not(test), allow(dead_code))]
pub const RING: u64 = 8;
/// The PLE conv history rows (`9 + spec` at MTP-4, EXEC §13).
#[cfg_attr(not(test), allow(dead_code))]
pub const PLE_HIST: u64 = 13;
/// FN15b: the verify-width law's maximum (MTP-4: the committed token + 4 drafts; fn6's GQA-12 cap).
/// Flash-Next's value; QW4-DFP-A4b: the engine reads [`wmax`] (the boot geometry's).
pub const WMAX: u32 = 5;
/// QW4-DFP-A4b: the boot geometry's widest verify = the attention's 64-row cap over GQA
/// (`64 / gqa`: Flash-Next 12 -> 5 = [`WMAX`], Qwen4 8 -> 8 = DFlash2's chain7 block).
pub fn wmax() -> u32 {
    wmax_of(super::boot_geom())
}
/// QW4-DFP-A4b: [`wmax`] at geometry `g` (refuses nothing: the attention rules refuse a GQA past 12).
pub fn wmax_of(g: &saber_model::qwen4_exp::QwGeom) -> u32 {
    (64 / g.gqa()).min(8)
}
/// QW4-DFP-A4b: the indexer ring rows at the boot's widest verify (`4 ceil((4 + spec) / 4)`,
/// spec = wmax - 1): Flash-Next 8 = [`RING`], Qwen4 12.
pub fn ring() -> u64 {
    ring_of(super::boot_geom())
}
/// QW4-DF2-P1: [`ring`] at geometry `g`.
pub fn ring_of(g: &saber_model::qwen4_exp::QwGeom) -> u64 {
    4 * (4 + u64::from(wmax_of(g)) - 1).div_ceil(4)
}
/// QW4-DF2-P1: Family 6 (ATTN-OPT-3 QSA front fusion) widest verify width at geometry `g` -- the
/// ring's disjointness bound `ring - 3` (Flash-Next 8 - 3 = 5 = `fuse86::F6_MAX_W`; Qwen4 12 - 3
/// = 9 >= `wmax_of(Qwen4)` = 8, recovering 20 fused launches/step on `w = 6..=8` verify).
pub fn f6_max_w_of(g: &saber_model::qwen4_exp::QwGeom) -> u32 {
    ring_of(g).saturating_sub(3) as u32
}
/// QW4-DF2-P1: [`f6_max_w_of`] at the boot geometry.
pub fn f6_max_w() -> u32 {
    f6_max_w_of(super::boot_geom())
}
/// QW4-DFP-A4b: the PLE conv history rows (`9 + spec`): Flash-Next 13 = [`PLE_HIST`], Qwen4 16.
pub fn ple_hist() -> u64 {
    9 + u64::from(wmax()) - 1
}

/// FN24: which kernel CLASS a verify step's rows run in (`--fn-verify-class`).
///
/// `Width1` (the default): every M-keyed cell of a width-`w` verify step of `b` sequences (M = b x w
/// rows) is the cell a SPEC-0 step of the same `b` runs (M = b) -- the bf16 GEMM band + split-K,
/// the HC mix band (`sps`), the MXFP4 expert cell (split-K), the GDN decode form (fused / pair) --
/// and the GDN carry matches the stored precision after every row. FP16 rounds the carry,
/// while FP32 keeps the full register value as in a single-token store and reload. So a
/// verify row's bytes are SPEC 0's bytes for the same token (every cell is row-independent at a
/// fixed class: a WMMA row, a split-K partial order, a per-row mix / norm), and MTP-k's greedy ids
/// ARE SPEC 0's. The one M-keyed law it does not move is the all-reduce's exact / wht6 band (a
/// payload law; FN78: `--fn-decode-ar exact` keeps every decode form exact). `Wide` = FN15b's routing (each cell at M = b x w, the fp32
/// carry): the pre-FN24 control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VerifyClass {
    #[default]
    Width1,
    Wide,
}

impl std::str::FromStr for VerifyClass {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim() {
            "width1" => Ok(VerifyClass::Width1),
            "wide" => Ok(VerifyClass::Wide),
            t => Err(format!("--fn-verify-class width1 | wide, not {t}")),
        }
    }
}

impl std::fmt::Display for VerifyClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            VerifyClass::Width1 => "width1",
            VerifyClass::Wide => "wide",
        })
    }
}

/// FN24: the f16-carry GDN decode bodies (`flashnext_gdn_fc`): the shipped fused / recurrent update
/// with the carried state rounded to f16 after each row (== SPEC 0's store + reload); at one row a
/// sequence they compute the shipped bodies' bytes.
pub const GDN_FUSED_FC: &str = "fn_gdn_fused_update_fc_f16s_w4k128v128_ab1";
pub const GDN_RECURRENT_FC: &str = "fn_gdn_recurrent_update_fc_f16s_k128_v128_ab1_norm0_vs1";

/// With FP32 storage, a snapshot and a register carry have identical precision.
/// Reuse the same FP32 kernels for single-token and multi-token verification.
fn gdn_f32_symbol(sym: &str) -> String {
    let base = match sym {
        "saber_gdn_fused_update_f16s_w4k128v128_ab1" => GDN_FUSED_FC,
        "saber_gdn_recurrent_update_f16s_k128_v128_ab1_norm0_vs1" => GDN_RECURRENT_FC,
        _ => sym,
    };
    base.replace("_f16s_", "_f32s_")
}

/// FN134 / FN138: the dims the slab4 MTP layer's MoE runs at -- [`Dims::mtp_form`] (EP split,
/// whole shape) for the EP slab, the target's own tp2 dims for the half slab (refused unless the
/// target IS at the tp2 form: the half tables have 513 entries).
pub fn mtp_x4_dims(lw: &LayerW, target: Dims) -> anyhow::Result<Dims> {
    if lw.mtp_xtp2 {
        ensure!(
            target.xtp2 && target.eloc == target.experts && target.shared,
            "--fn-mtp-split tp2: the MTP half slab runs at the target's tp2 dims ({target:?})"
        );
        Ok(Dims {
            xnv: false,
            xnv_plain: false,
            xmq: false,
            xmq_sh: false,
            xtq: false,
            xexl3: false,
            ..target
        })
    } else {
        Ok(target.mtp_form())
    }
}

/// MoE-side HC combine output format: BF16 when the layer's MoE consumes BF16 directly
/// (non-slab4 MTP FP8/BF16 experts, or a target layer whose routed + shared experts run on
/// MACaQ/TQD4/EXL3), and Q8 when the layer's MoE runs the W4A8/MXFP4 grouped path (including
/// a `slab4` MTP layer even when the target uses MACaQ/TQD4/EXL3).
#[must_use]
pub(crate) fn moe_mix_out(dims: Dims, lw: &LayerW) -> MixOut {
    if lw.mtp {
        if lw.mtp_x4 {
            MixOut::Q8
        } else {
            MixOut::Bf16
        }
    } else if (dims.xtq || dims.xmq) && dims.xmq_sh {
        MixOut::Bf16
    } else {
        MixOut::Q8
    }
}

/// Per-rank dense dimensions (TP=1 or the TP=2 shard).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    pub tp: u32,
    pub rank: u32,
    /// QW4-WP1: the model's hidden size (Flash-Next 2,560; was the const `H`).
    pub h: u64,
    /// QW4-WP1: the HC stream width `hidden x hc_count` (Flash-Next 10,240; was the const `W`).
    pub w: u64,
    /// QW4-WP1c: the routed experts (whole model; Flash-Next 512), the route's top-k (10), the
    /// whole expert intermediate (640) and the HC mixers' low rank (320).
    pub experts: u32,
    pub topk: u64,
    pub inter: u64,
    pub hc_r: u64,
    pub hk: u64,
    pub hv: u64,
    pub conv: u64,
    pub zn: u64,
    pub gn: u64,
    pub nq: u64,
    pub nkv: u64,
    pub qn: u64,
    pub v_off: u64,
    pub idx_off: u64,
    pub eloc: u32,
    pub e_lo: u32,
    pub shared: bool,
    /// FN80b-2 (`--fn-experts tp2`): the TARGET's routed experts are TP-split -- every rank holds
    /// half `rank` of EVERY expert's intermediate dimension (`rank<r>/experts.tp2.xtier`) and of
    /// the shared expert, so the route keeps all 512 experts local (`eloc` 512, `e_lo` 0, the
    /// shared rows on both ranks) and the expert GEMMs run at half width (gate_up N 640, down K
    /// 320). The MTP layer's experts STAY EP ([`Dims::mtp_experts`]).
    pub xtp2: bool,
    /// FN150 (`--fn-experts-fmt nvfp4`): the TARGET's routed-expert records are the FP4-Local v2
    /// NVFP4 form (`xptr[3e..3e+3]` = `w` / `ws` E4M3 g16 / `gs` f32), so the seven-launch train's
    /// grouped GEMMs run FN148's form (b) cells (`moe::nvfp4_symbol`, + `gsplit`); every other
    /// expert body (fused back half, `far`, prefill tiles) refuses by name. False for the MTP
    /// layer ([`Dims::mtp_form`]).
    /// FN152: the grouped cells are FN151's `_p1` twins (`moe::Nvfp4Body::P1`) and the fused back
    /// half is FN152's (`moe::nvfp4_back_symbol`); `xnv_plain` = FN150's fn148-only route (control).
    pub xnv: bool,
    /// FN152: FN150's route (FN148's plain cells, no fused back half) -- the byte control.
    pub xnv_plain: bool,
    /// MACFN3b (`--fn-experts-fmt macaq`): the TARGET's routed-expert records are the MACaQ int4
    /// tp2 half records (xtier v2 tag 3): the seven-launch train runs the MACaQ route
    /// ([`Emitter::moe_experts`]: the token int8 row + the shared-only tables, the shared expert
    /// on the shipped MXFP4 cells, the routed experts on `moe_macfn3`'s `_sx` cells). False for the
    /// MTP layer ([`Dims::mtp_form`]).
    pub xmq: bool,
    /// MACFN5 (`--fn-macaq-shared int4`, with [`Self::xmq`]): the shared expert's xptr entry is its
    /// MACaQ int4 half record, so the route runs EVERY tile on `moe_macfn3`'s stage-2 cells (no
    /// `_sx` exit, no shared-only tables, no MXFP4 shared cells). False for the MTP layer.
    pub xmq_sh: bool,
    /// TQD-B (`--fn-experts-fmt tqd4`, with [`Self::xmq`] + [`Self::xmq_sh`]): the routed-expert records
    /// are tag-4 tqd t4 tp2 halves; the shared expert stays the MACaQ int4 half (MACFN5's record) on
    /// shared-only tables, the routed tiles run `tqd4`'s bodies + glue ([`Emitter::moe_experts`]).
    /// False for the MTP layer.
    pub xtq: bool,
    /// Native EXL3 v2 (`--fn-experts-fmt exl3`, with [`Self::xtq`]): routed gate_up reads raw BF16
    /// `mx.bi` directly (fusing `had128(bi * suh)` per expert inside `exl3_moe`). False for MTP.
    pub xexl3: bool,
}

impl Dims {
    /// The boot geometry's dims at `tp` / `rank` (= [`Dims::of`] at `boot_geom`; Flash-Next's
    /// unless a boot set another -- QW4-WP1c: the dry runs that size the arena read it).
    #[must_use]
    pub fn new(tp: u32, rank: u32) -> Dims {
        Dims::of(super::boot_geom(), tp, rank).expect("the boot geometry shards at tp 1 / 2")
    }

    /// QW4-WP1: the per-rank dense dims of geometry `g` at `tp` / `rank`.
    ///
    /// # Errors
    /// A `tp` that does not divide a head count, or a head dim other than [`HD`] (the attention
    /// bodies' instantiation), by name.
    pub fn of(g: &QwGeom, tp: u32, rank: u32) -> anyhow::Result<Dims> {
        let r = g.shard(tp).map_err(|e| anyhow::anyhow!("{e}"))?;
        ensure!(
            u64::from(g.head_dim) == HD,
            "Dims::of: head dim {} (the attention bodies are instantiated at {HD})",
            g.head_dim
        );
        let (hk, hv, conv, zn) = (
            u64::from(r.hk),
            u64::from(r.hv),
            u64::from(r.conv),
            u64::from(r.zn),
        );
        let (nq, nkv) = (u64::from(r.nq), u64::from(r.nkv));
        let qn = nq * 2 * HD + 2 * nkv * HD + u64::from(r.idx_rows);
        Ok(Dims {
            tp,
            rank,
            h: u64::from(g.hidden),
            w: u64::from(g.hc_width()),
            experts: g.experts,
            topk: u64::from(g.top_k),
            inter: u64::from(g.moe_inter),
            hc_r: u64::from(g.hc_lowrank),
            hk,
            hv,
            conv,
            zn,
            gn: conv + zn + 2 * hv,
            nq,
            nkv,
            qn,
            v_off: nq * 2 * HD + nkv * HD,
            idx_off: nq * 2 * HD + 2 * nkv * HD,
            eloc: r.eloc,
            e_lo: rank * r.eloc,
            shared: rank == 0,
            xtp2: false,
            xnv: false,
            xnv_plain: false,
            xmq: false,
            xmq_sh: false,
            xtq: false,
            xexl3: false,
        })
    }
    /// FN150: the dims of the NVFP4 expert records (`--fn-experts-fmt nvfp4`).
    #[must_use]
    pub fn experts_nvfp4(self) -> Dims {
        Dims { xnv: true, ..self }
    }
    /// MACFN3b: the dims of the MACaQ int4 expert records (`--fn-experts-fmt macaq`, tp2 or EP FITQ).
    #[must_use]
    pub fn experts_macaq(self) -> Dims {
        assert!(
            self.xtp2 || self.tp == 1 || self.h == 2560,
            "--fn-experts-fmt macaq is a tp2 form"
        );
        Dims { xmq: true, ..self }
    }
    /// MACFN5: [`Self::experts_macaq`] with the shared expert on its MACaQ int4 record.
    #[must_use]
    pub fn experts_macaq_shared(self) -> Dims {
        assert!(
            self.xmq,
            "--fn-macaq-shared int4 needs --fn-experts-fmt macaq"
        );
        Dims {
            xmq_sh: true,
            ..self
        }
    }
    /// TQD-B: [`Self::experts_macaq_shared`] with the routed experts on tag-4 tqd t4 records.
    #[must_use]
    pub fn experts_tqd4(self) -> Dims {
        assert!(
            self.xmq && self.xmq_sh,
            "--fn-experts-fmt tqd4 rides the MACaQ shared expert's route"
        );
        Dims { xtq: true, ..self }
    }
    /// Native EXL3 v2: [`Self::experts_tqd4`] with raw BF16 gate_up input (`mx.bi`).
    #[must_use]
    pub fn experts_exl3(self) -> Dims {
        assert!(
            self.xtq,
            "--fn-experts-fmt exl3 rides the tqd4 route"
        );
        Dims {
            xexl3: true,
            ..self
        }
    }
    /// FN152: [`Self::experts_nvfp4`] on FN150's route (FN148's plain cells only): the control.
    #[must_use]
    pub fn experts_nvfp4_plain(self) -> Dims {
        Dims {
            xnv: true,
            xnv_plain: true,
            ..self
        }
    }
    /// FN80b-2: the dims of the TP-split expert form (`--fn-experts tp2`; TP=2 only): every
    /// routed expert local on both ranks, the shared expert's half on both ranks.
    #[must_use]
    pub fn experts_tp2(self) -> Dims {
        assert_eq!(self.tp, 2, "--fn-experts tp2 is a TP=2 form");
        Dims {
            eloc: self.experts,
            e_lo: 0,
            shared: true,
            xtp2: true,
            ..self
        }
    }
    /// The MTP layer's routed experts (always EP=2 at TP=2: FLASHNEXT-PLAN §13 item 5):
    /// `(eloc, e_lo, shared)`.
    #[must_use]
    pub fn mtp_experts(&self) -> (u32, u32, bool) {
        let t = self.tp;
        let e = self.experts;
        (e / t, self.rank * (e / t), self.rank == 0)
    }
    /// FN134: the dims the MTP layer's routed experts run at when they ride the TRUNK's train
    /// (`--fn-mtp-experts slab4`: the seven-launch W4A8 route + grouped GEMMs over the slab's EP
    /// tables): [`Self::mtp_experts`]'s EP split and the whole-expert shape, whatever the target's
    /// expert form. Equal to `self` under EP (and at TP=1) by construction, so the EP slab4 path
    /// is byte for byte today's; under `--fn-experts tp2` it undoes [`Self::experts_tp2`] for the
    /// MTP layer only (the slab holds EP's records: 257 entries, the shared expert on rank 0).
    #[must_use]
    pub fn mtp_form(self) -> Dims {
        let (eloc, e_lo, shared) = self.mtp_experts();
        Dims {
            eloc,
            e_lo,
            shared,
            xtp2: false,
            xnv: false,
            xnv_plain: false,
            xmq: false,
            xmq_sh: false,
            xtq: false,
            xexl3: false,
            ..self
        }
    }
    /// FN80b-1's shape key of the target's routed-expert cells (`TpHalf` under `--fn-experts tp2`).
    #[must_use]
    pub fn xshape(&self) -> moe::ExpertShape {
        if self.xtp2 {
            moe::ExpertShape::TpHalf
        } else {
            moe::ExpertShape::Whole
        }
    }
    /// The target's expert intermediate width a rank computes (640 whole, 320 under TP split).
    #[must_use]
    pub fn x_inter(&self) -> u64 {
        // QW4-WP1c: the geometry's intermediate (Flash-Next 640 = `ExpertShape::inter`'s)
        match self.xshape() {
            moe::ExpertShape::Whole => self.inter,
            moe::ExpertShape::TpHalf => self.inter / 2,
        }
    }
    /// QW4-WP1c: query heads a KV head (Flash-Next 12, Qwen4 8).
    #[must_use]
    pub fn gqa(&self) -> u32 {
        (self.nq / self.nkv) as u32
    }
    #[must_use]
    pub fn tps(&self) -> &'static str {
        if self.tp == 1 {
            "tp1"
        } else {
            "tp2"
        }
    }
}

/// One HC mix's weights.
#[derive(Debug, Clone, Copy, Default)]
pub struct HcW {
    /// Per-rank compute-stream workspace for native FITQ pairs, zero otherwise.
    pub workspace: u64,
    /// FN108: `wdown` / `wup` are the e4m3 records (codes + f32 row-group scales) and the mix
    /// launches the `_h8` twins (`flashnext_hc8`).
    pub w8: bool,
    pub w: u64,
    pub tiled: Option<(u64, u64)>,
    pub wdown: u64,
    pub wup: u64,
    /// 0 for the final mixer (no injection rows).
    pub winj: u64,
}

/// The mixer of a layer.
#[derive(Debug, Clone, Copy)]
pub enum MixerW {
    Gdn {
        win: u64,
        conv: u64,
        alog: u64,
        dtb: u64,
        nw: u64,
        wout: u64,
    },
    Qsa {
        wproj: u64,
        wo: u64,
        qw: u64,
        kw: u64,
        iqw: u64,
        ikw: u64,
    },
}

/// Layer 1's PLE weights.
#[derive(Debug, Clone, Copy, Default)]
pub struct PleW {
    pub pkey: u64,
    pub pval: u64,
    pub pk: u64,
    pub pq: u64,
    pub pc: u64,
    pub pcw: u64,
}

/// FN61c: one target layer's fp8 W8 trunk records (`--fn-trunk w8`, the `-trunk8` pack variant):
/// the merged projection's W8 PREFIX (GDN `in_proj_qkvz` 8,192 rows / QSA q|gate + k + v 6,656
/// rows, preshuffled e4m3 + fp32 128 x 128 block scales, one upload) and the out / o projection.
/// The merged rows' bf16 SUFFIX (`in_proj_ba` 48, the indexer 640) stays in the bf16 record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct T8W {
    /// The merged projection's W8 prefix: weight, scales, rows.
    pub w: u64,
    pub s: u64,
    pub n: u64,
    /// The out_proj / o_proj: weight, scales.
    pub wo: u64,
    pub so: u64,
    /// FN61e: the merged projection's bf16 SUFFIX rows (in_proj_ba / the indexer) as their own
    /// upload when the bf16 trunk records are DROPPED (`--fn-trunk w8`: every form reads W8, the
    /// mixer's `win` / `wproj` / `wout` / `wo` are 0); 0 = FN61d's `w8-decode` (the suffix is read
    /// in the resident merged bf16 record).
    pub sfx: u64,
    /// I8-TRUNK-B2 (`--fn-trunk w8i-hc8-head`): the rotation signs (f32 [K] of the rank) of the
    /// merged projection's input (`sg`) and of the out / o projection's (`sgo`); 0 = the e4m3
    /// trunk (then `w` / `s` / `wo` / `so` are e4m3 + block scales; under i8r they are the
    /// overlay's preshuffled int8 + f32 row scales).
    pub sg: u64,
    pub sgo: u64,
}

/// I8-TRUNK-B2: the rotated int8 trunk's producer (x * signs -> FWHT-2048 -> int8 1 x 128) and its
/// iu8 GEMMs (`flashnext_trunk8i`, card oracle `tools/capture/i8tb/i8tb_gate.py`).
pub const I8R_ROT_Q8: &str = "fn_i8r_rot_q8_g2048";
pub const I8R_GEMM_N128: &str = "fn_t8i_a8w8_bs128_ldc";
pub const I8R_GEMM_N64: &str = "fn111i_t8_a8w8_n64_ldc";
/// I8-TRUNK-B3: the rotation in the consumer's prologue (`flashnext_trunk8i`, card oracle `b3`):
/// the out / o GEMM, its FN164 mixer-out push twin and the merged in-projection with the bf16
/// suffix, each at MR 1 / 4 / 8 / 16 staged rows (the LDS a variant takes). <= 16 rows, K 2,048.
pub const I8R_FUSE_MAX_ROWS: u64 = 16;
/// Multi-M-tile plain-int8 out / o projection + FN164 mixer-out push (`mt2` for 17..=32, `mt4` for
/// 33..=64) removes standalone AR + rot launches and halves/quarters W8 weight reads at `b8`.
pub const I8R_P_MAX_ROWS: u64 = 64;
/// I8-TRUNK-B4: families 5 / 7's producer twins write the out / o input's rotated int8 row (codes +
/// 1 x 128 scales, the last arriving workgroup of the row: `i8r_rot.h`) and the out / o GEMM reads it
/// with no rotation (`fn111i_t8_p8w8_n64_ldc` / FN164's push twin `fn164i_far_p8w8_n64_h2048`).
pub const I8R_F5_NR8: &str = "fn86i_gdn_fused_update_nr8_fc_f16s_w4k128v128_ab1";
pub const I8R_F7_R8: &str = "fn_attnfuse_combine_gate_r8_h256";
pub const I8R_F1_R8: &str = "fn_gdn_norm_r8_sig_t256";
/// I8-TRUNK-B6 (`--fn-i8r-rot had128`): the had_128 block-rotation twins (each 16-lane half wave
/// rotates its own 1 x 128 group in registers: no LDS exchange, no last arriver; `i8r_rot.h`
/// `rot8_b128`). The rq8 cells are `*_rq8bw8_*` ([`Emitter::i8r_rq`]).
pub const I8R_ROT_Q8_B128: &str = "fn_i8r_rot_q8_b128";
pub const I8R_F5_NR8_B128: &str = "fn86i_gdn_fused_update_nr8b_fc_f16s_w4k128v128_ab1";
/// Track B1: 64-WG CU-fill twins for b=1 (VS=4, 64t) and b=2 (VS=2, 128t).
pub const I8R_F5_NR8_B128_VS4: &str = "fn86i_gdn_fused_update_nr8b_fc_f16s_w4k128v128_ab1_vs4";
pub const I8R_F5_NR8_B128_VS2: &str = "fn86i_gdn_fused_update_nr8b_fc_f16s_w4k128v128_ab1_vs2";
/// Recurrent-update had_128 F5 twin for items > FUSED_MAX_ITEMS (b=4..8).
pub const I8R_F5_REC_B128: &str = "fn86i_gdn_recurrent_nr8b_fc_f16s_k128_v128_ab1_vs1";
pub const I8R_F7_R8_B128: &str = "fn_attnfuse_combine_gate_r8b_h256";
pub const I8R_F1_R8_B128: &str = "fn_gdn_norm_r8b_sig_t256";
pub const I8R_F1_QSA_B128: &str = "fn_attn_gate_r8b_t256";
/// I8-TRUNK-B4: the producers' self-resetting arrival counters inside the decode grid barrier's
/// 512-byte region (zero at rest; the barrier is its first i32): family 5's one i32 at byte 64,
/// family 7's one a token at bytes 128..256 (<= 16 tokens), Track B1's per-head VS arrival
/// counters (up to 32 items = 128 B) at bytes 256..384.
pub const I8R_F5_CTR: u64 = 64;
pub const I8R_F7_CTR: u64 = 128;
pub const I8R_F5_CTR_VS: u64 = 256;
#[must_use]
pub fn i8r_mr(m: u64) -> u64 {
    match m {
        0..=1 => 1,
        2..=4 => 4,
        5..=8 => 8,
        _ => 16,
    }
}

/// One decoder layer's device addresses.
#[derive(Debug, Clone, Copy)]
pub struct LayerW {
    pub l: u32,
    pub ahc: HcW,
    pub mhc: HcW,
    pub mixer: MixerW,
    pub router: u64,
    pub sg: u64,
    pub ple: Option<PleW>,
    /// The xptr tables (gate_up, down) this chunk's grouped GEMMs read.
    pub xgu: u64,
    pub xdn: u64,
    /// FN15: the MTP layer (bf16 routed + shared experts on FN6's grouped bf16 band, 16-row
    /// tiles; the mlp mix hands a bf16 block input). False for every target layer.
    pub mtp: bool,
    /// FN50: the MTP layer's routed experts are Qwen's fp8 (`xptr[2e + 1]` = their fp32 block
    /// scales; the shared expert's entry stays `[bf16, 0]`): the mixed-table train
    /// ([`Emitter::moe_experts_fp8`]). False for every target layer and the bf16 default.
    pub mtp_fp8: bool,
    /// FN110: the MTP layer's routed experts + shared expert are MXFP4 records in the expert
    /// tier's NATIVE form (`--fn-mtp-experts slab4`; the pack's additional `rank<r>/mtp_x4.*`):
    /// the mlp mix hands the TARGET's Q8 block input and the MoE block is the trunk's seven-launch
    /// train (route + FN4's grouped W4A8 GEMMs, `xptr[3e..3e+3]` = w / ws / wref). False for every
    /// target layer, the bf16 control and the fp8 default.
    pub mtp_x4: bool,
    /// FN138 (`--fn-mtp-split tp2`, under `--fn-experts tp2` + slab4): the slab holds this rank's
    /// HALF of every MTP expert (FN80a's split, sliced at load from both ranks' `mtp_x4` files;
    /// 513 entries, the shared half at 512 on both ranks) and the MTP MoE runs at the TARGET's
    /// tp2 dims (all 512 experts local, the TpHalf cells) instead of [`Dims::mtp_form`]. False for
    /// every target layer and the EP split (the control).
    pub mtp_xtp2: bool,
    /// FN61c: the fp8 W8 trunk records (`--fn-trunk w8`; None = bf16, the default and the MTP
    /// layer). Read by DECODE forms only (decode, verify): prefill keeps the bf16 records.
    pub t8: Option<T8W>,
}

/// FN15: the MTP drafter's device weights (upstream `Qwen4ExpMultiTokenPredictor`, LEDGER FN15).
#[derive(Debug, Clone, Copy)]
pub struct MtpW {
    /// `pre_fc_norm_embedding` (2,560) and `pre_fc_norm_hidden` (ONE norm over 10,240).
    pub ne: u64,
    pub nh: u64,
    /// `fc_embedding` / `fc_hidden`, both column halves on every rank (`[2560, 2560]`).
    pub fce: u64,
    pub fch: u64,
    /// The MTP decoder layer (a QSA layer, `mtp: true`; xgu / xdn = the resident bf16 tables).
    pub lw: LayerW,
    /// `mtp.hyper_connection_mixer` (no inject rows).
    pub fm: HcW,
}

/// A sequence's per-layer persistent state (the chunk-boundary carriers).
#[derive(Debug, Clone, Copy, Default)]
pub struct LayerState {
    /// GDN conv state `[1, conv, 3]` bf16 (updated in place by the conv prep).
    pub cst: u64,
    /// GDN recurrent state ping-pong `[1, hv, 128, 128]` f16: chunk c reads `h[c % 2]`, writes the other.
    pub h: [u64; 2],
    /// QSA KV pages `[nb, nkv, 16, 512]` bf16.
    pub kv: u64,
    /// Indexer raw-key ring `[RING, 128]` bf16 + positions `[RING, 3]` i64.
    pub ring: u64,
    pub ringp: u64,
    /// Indexer compressed store `[nb * 4, 128]` bf16.
    pub comp: u64,
    /// PLE conv history ping-pong `[1, 13, W]` bf16.
    pub ple_st: [u64; 2],
}

/// QW4-W4: b1 tree-verify step bindings attached to [`ChunkConsts`].
#[derive(Clone, Copy, Debug)]
pub struct TreeExec {
    /// Verify rows (`10` for `ancestor9`, `16` for `best16`).
    pub rows: u32,
    /// Ancestor bitmask words `[rows]` u16.
    pub anc: u64,
    /// GDN conv committed history source indices `[4]` i32.
    pub hsrc: u64,
    /// GDN conv per-row tap source indices `[rows][4]` i32.
    pub tsrc: u64,
    /// Layer-1 PLE dilated conv source indices `[rows][4]` i32.
    pub ple_src: u64,
    /// Single-element `[1]` i32 holding the committed GDN recurrent state slot index.
    pub slot_in: u64,
    /// Saved Layer-1 PLE `xc` `[rows, geo_w]` bf16 (consumed by eager commit).
    pub tree_xc: u64,
    /// Per-GDN-layer tree16 record buffer base (`gdn_l * gdn_ts_stride`).
    pub gdn_ts_base: u64,
    pub gdn_ts_stride: u64,
    /// Per-QSA-layer captured `ikey` buffer base (`qsa_l * qsa_ikey_stride`, `[rows, 128]` bf16).
    pub qsa_ikey_base: u64,
    pub qsa_ikey_stride: u64,
    /// Per-QSA-layer captured `ikey_pos` scratch (`qsa_l * qsa_ikey_pos_stride`, `[rows, 3]` i64).
    pub qsa_ikey_pos_base: u64,
    pub qsa_ikey_pos_stride: u64,
    /// Sequential `[0..rows]` i64 `rslot` table for `fn_kv_append_ring_h256_*`.
    pub rslot_seq: u64,
}

/// The per-step constant tables (uploaded once per chunk / decode step, shared by every layer).
///
/// A PREFILL chunk is one sequence (index 0 of its own state bases, the FN12 tables). A DECODE
/// step (FN13) is `b` sequences of one row each; sequence `s` of the batch is POOL SLOT `s` of every
/// per-sequence pool (conv / GDN state at slot `s + 1` -- slot 0 is the kernels' null slot --, KV
/// pages `s * nb ..`, indexer ring rows `s * RING ..`, PLE history `s`), so every per-sequence table
/// below has `b` entries.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChunkConsts {
    /// Rows in the chunk / step.
    pub m: u32,
    /// The chunk's first absolute position (prefill).
    pub p0: u32,
    /// The chunk's index in its sequence (0 = the first; it picks the ping-pong parity).
    pub chunk: u32,
    /// A decode step (the decode-form ops).
    pub decode: bool,
    /// Sequences in the step (1 for a prefill chunk).
    pub b: u32,
    /// i64 `[3, m]` mrope positions (text: three equal rows).
    pub pos3: u64,
    /// i64 `[m]` absolute positions.
    pub pos: u64,
    /// i64 `[m]` the KV slot of each row (prefill: == pos at the identity block table).
    pub slot: u64,
    /// i32 `[m]` row -> sequence.
    pub zeros: u64,
    /// FN17: i32 `[m]` the PLE conv's row -> sequence (== `zeros` but for pad rows, which form ONE
    /// pseudo-sequence at the pad slot: the PLE history is indexed by the row's sequence).
    pub ple_seq: u64,
    /// i32 `[b + 1]` cumulative rows.
    pub cu: u64,
    /// i32 `[1]` = 0 (prefill's conv cache index).
    pub zero1: u64,
    /// i32 `[b]` each sequence's first row.
    pub seq_row0: u64,
    /// i32 `[b]` each sequence's indexer ring block.
    pub ring_row0: u64,
    /// i32 `[b]` the PLE history's dropped rows (0: SPEC 0).
    pub drop: u64,
    /// i32 `[b]` decode: the conv-state slot per sequence (s + 1).
    pub cidx: u64,
    /// i32 `[b]` decode: the GDN-state slot per sequence (s + 1).
    pub sidx: u64,
    /// i64 `[b]` each sequence's first position of this step.
    pub p0v: u64,
    /// u8 `[1]` has_init for the conv prep (chunk > 0).
    pub hi8: u64,
    /// i32 `[b]` has_init for the PLE conv.
    pub hi32: u64,
    /// i32 `[b]` rows per sequence (the PLE conv's seq_rows).
    pub mv: u64,
    /// i32 `[b]` each sequence's context after this step (the attention's seqused_k).
    pub ctx: u64,
    /// i64 `[m]` ring slot per row (-1 = not stored).
    pub rslot: u64,
    /// i32 `[b, nb]` block table.
    pub bt: u64,
    /// FN24: a verify step's attention as `b x w` pseudo-sequences of ONE row (the width-1 class):
    /// i32 `[m]` each row's own context (`position + 1`: SPEC 0's `seqused_k` for that token) and
    /// i32 `[m, nb]` each row's sequence's block table. == `ctx` / `bt` at width 1.
    pub ctx_rows: u64,
    pub bt_rows: u64,
    pub nb: u32,
    /// FN51f: the row length of the step's `bt` (the index store / score table): `nb`, or a
    /// decode-form step's band ([`super::kvwire::band_nb`]) on a long boot.
    pub bt_nb: u32,
    /// The bf16 cos/sin cache.
    pub cs: u64,
    /// Decode: the attention's segmentation context (the split law's `max_ctx`).
    pub max_ctx: u32,
    /// Decode: the fused update's self-resetting grid barrier (one i32, zero at rest).
    pub bar: u64,
    /// FN15b: rows per sequence of a decode step (the verify width; 1 at SPEC 0 and prefill).
    pub w: u32,
    /// FN15b: i32 `[b]` tokens each sequence committed in the PREVIOUS step (the GDN snapshot and
    /// the conv window the step starts from: `sidx[s * pw + naccept - 1]`); 0 = the null table.
    pub naccept: u64,
    /// FN16: the GDN snapshot table's stride (`pool_w`: every snapshot of a sequence is in the
    /// table, so a step NARROWER than the last one's commit resumes from the right snapshot; 1 at
    /// SPEC 0, where it equals FN15b's `w`).
    pub pw: u32,
    /// FN19: a decode step whose rows all sit at positions <= 2,050 (`fn19::short_rows`): the
    /// dense decode (== the gather over identity lists, byte for byte), no selection launches.
    pub qsa_short: bool,
    /// FN45b2 (the tiered KV): i64 `[13, m]` each QSA layer's append slot (0 = the flat pools:
    /// `slot` / the identity table), i32 `[13, m, kvwire::KBTR]` each layer's per-row table of a
    /// dense verify step (0 = none), and the byte offset of the chunk's sequence row in a layer's
    /// page table (a prefill chunk: its pool slot's row; a decode step: 0, rows = pool slots).
    pub kslot: u64,
    pub kbtr: u64,
    pub kv_row0: u64,
    /// QW4-W4: `Some` on a b1 tree-verify step (routes PLE conv, GDN, and QSA through the tree
    /// kernels; `None` on every chain / prefill step).
    pub tree: Option<TreeExec>,
    /// Item 1 (Batched Ragged Prefill): total 64-token GDN chunks across all sequences (`sum_k ceil(len_k/64)`).
    pub gdn_chunks: u32,
    /// Item 1: max per-sequence row length in a batched ragged prefill step (`max_k len_k`).
    pub max_qlen: u32,
    /// Item 1: i32 `[b]` GDN input state pool indices (`h0_idx`) for ragged prefill `b > 1`.
    pub h0_idx: u64,
    /// Item 1: i32 `[b]` GDN output state pool indices (`ht_idx`) for ragged prefill `b > 1`.
    pub ht_idx: u64,
    /// Item 1: i32 `[b]` pool slot indices (`seq_slots`) for ragged prefill attention `b > 1`.
    pub seq_slots: u64,
}

pub(super) fn put_table(
    b: &mut Vec<u8>,
    offs: &mut Vec<(&'static str, usize)>,
    name: &'static str,
    v: &[u8],
) {
    while b.len() % 256 != 0 {
        b.push(0);
    }
    offs.push((name, b.len()));
    b.extend_from_slice(v);
}

fn le64(v: &[i64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 8);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

/// FN51e: sized up front (a 262,144-token boot's decode tables are 16,385 entries a row: the
/// `flat_map` collect re-grew a 2 MiB vector every b8 verify step).
pub(super) fn le32(v: &[i32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

/// FN51e: the block table of `slots` (row `r` = slot `slots[r]`'s identity blocks `0..nb`).
#[cfg(test)]
fn block_rows(slots: &[i32], nb: u32) -> Vec<i32> {
    let mut v = Vec::with_capacity(slots.len() * nb as usize);
    for &i in slots {
        v.extend((0..nb as i32).map(|j| i * nb as i32 + j));
    }
    v
}

/// FN51e: [`put_table`] of `le32(&block_rows(slots, nb))`, written in place (no intermediate
/// vectors: 2 MiB a b8 verify step at a 262,144-token boot's 16,385 entries a row).
fn put_block_rows(
    b: &mut Vec<u8>,
    offs: &mut Vec<(&'static str, usize)>,
    name: &'static str,
    slots: &[i32],
    nb: u32,
    row: u32,
) {
    put_table(b, offs, name, &[]);
    b.reserve(slots.len() * row as usize * 4);
    for &i in slots {
        let base = i * nb as i32;
        for j in 0..row as i32 {
            b.extend_from_slice(&(base + j).to_le_bytes());
        }
    }
}

/// FN17: the PAD LAW of a decode step -- which pool slot each batch sequence reads and writes.
/// Batch sequences `0..live` are the live ones (pool slots `0..live`, the ready set); a PAD
/// sequence (`live..b`, the bucket's padding) goes to the `pad` slot when set (the pools' SPARE
/// slot). FN14's pad row `i` read and wrote pool slot `i`, which may hold a multi-chunk prompt still
/// prefilling between its chunks; `pad: None` is that pre-FN17 law, the gate's control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PadLaw {
    /// Live sequences (the first `live` of the batch).
    pub live: usize,
    /// The pad slot (`None` = the pre-FN17 control: pad `i` at slot `i`).
    pub pad: Option<u32>,
    /// FN96: the pools' index law -- (conv slots, GDN slots) a sequence slot's region holds under
    /// `--fn-pools-layout seq` (`cidx` = `1 + slot x conv`, `sidx` = `1 + slot x gdn + t`);
    /// `None` = FN13's (`slot + 1`, `1 + slot x pool_w + t`).
    pub idx: Option<(u32, u32)>,
    /// FN183 (`--fn-pools-tail on`): `Some(rows)` = a region holds `rows` snapshot rows and the
    /// table's entry `t == rows` (the widest verify row's) is the sequence's LIVE row, right below
    /// snapshot 0 in its region; the batch base sits one row lower, so the live row is `1 + slot x
    /// gdn` and snapshot `t` is `2 + slot x gdn + t` (slot 0's live row is never the null index 0).
    /// `None` = every entry a snapshot row (`1 + slot x gdn + t`).
    pub tail: Option<u32>,
}

impl PadLaw {
    /// Every batch sequence live (no pads: the unit tests' and FN16's form).
    #[cfg(test)]
    #[must_use]
    pub fn every_live(n: usize) -> PadLaw {
        PadLaw {
            live: n,
            pad: None,
            idx: None,
            tail: None,
        }
    }
    /// The pool slot of batch sequence `s`.
    #[must_use]
    pub fn slot(&self, s: usize) -> u32 {
        match self.pad {
            Some(p) if s >= self.live => p,
            _ => s as u32,
        }
    }
    /// The table index of the pad pseudo-sequence (PLE) whenever a pad slot is set -- with or
    /// without pads in THIS step: a captured graph bakes every table's address, so the layout of
    /// a (bucket, width) must not depend on how many of its rows are live (hold 1 found it: a b4
    /// graph captured on a padded step read `ple_seq` from a stale upload on an unpadded one).
    #[must_use]
    pub fn pad_entry(&self) -> Option<usize> {
        self.pad.map(|p| p as usize)
    }
}

impl ChunkConsts {
    /// The host bytes of every table of a PREFILL chunk (one sequence), and each table's offset.
    #[must_use]
    pub fn host(m: u32, p0: u32, chunk: u32, nb: u32) -> (Vec<u8>, Vec<(&'static str, usize)>) {
        let mut b: Vec<u8> = Vec::new();
        let mut offs = Vec::new();
        let pos: Vec<i64> = (0..m).map(|i| i64::from(p0 + i)).collect();
        let mut p3 = pos.clone();
        p3.extend_from_slice(&pos);
        p3.extend_from_slice(&pos);
        put_table(&mut b, &mut offs, "pos3", &le64(&p3));
        put_table(&mut b, &mut offs, "pos", &le64(&pos));
        put_table(&mut b, &mut offs, "zeros", &vec![0u8; 4 * m as usize]);
        put_table(&mut b, &mut offs, "cu", &le32(&[0, m as i32]));
        put_table(&mut b, &mut offs, "zero1", &[0u8; 8]);
        put_table(&mut b, &mut offs, "p0v", &le64(&[i64::from(p0)]));
        put_table(&mut b, &mut offs, "hi8", &[u8::from(chunk > 0), 0, 0, 0]);
        put_table(&mut b, &mut offs, "hi32", &le32(&[i32::from(chunk > 0)]));
        put_table(&mut b, &mut offs, "mv", &le32(&[m as i32]));
        put_table(&mut b, &mut offs, "ctx", &le32(&[(p0 + m) as i32]));
        let rslot: Vec<i64> = pos
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                if i as u64 + ring() >= u64::from(m) {
                    p % ring() as i64
                } else {
                    -1
                }
            })
            .collect();
        put_table(&mut b, &mut offs, "rslot", &le64(&rslot));
        put_table(
            &mut b,
            &mut offs,
            "bt",
            &le32(&(0..nb as i32).collect::<Vec<i32>>()),
        );
        (b, offs)
    }

    /// Item 1 (Batched Ragged Prefill): host constant tables for `K` independent dense prefill
    /// sequences packed into one forward pass (`m = sum_k lens[k]`, all `p0s[k] + lens[k] <= 2051`).
    /// Pool-slot-indexed tables (`seq_row0`, `mv`, `drop`, `hi32`, `p0v`, `ring_row0`, `bt`) are
    /// sized `max_slot + 1` so `fn_ple_conv` (`ple_seq = slots[k]`) and `fn_idx_q_compress_h128_v2`
    /// (`zeros = slots[k]`) share them cleanly without collision. Sequence-indexed tables (`cu`,
    /// `cidx`, `hi8`, `h0_idx`, `ht_idx`, `ctx`, `seq_slots`) are dense `0..K`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn host_prefill_batch(
        slots: &[u32],
        p0s: &[u32],
        lens: &[u32],
        has_init: &[bool],
        flat_nb: u32,
        bt_nb: u32,
        pool_rows: u32,
        pool_idx: Option<(u32, u32)>,
        pool_tail: bool,
    ) -> (Vec<u8>, Vec<(&'static str, usize)>) {
        let k = slots.len();
        let m: usize = lens.iter().map(|&l| l as usize).sum();
        let max_slot = slots.iter().copied().max().unwrap_or(0) as usize + 1;
        let mut b: Vec<u8> = Vec::with_capacity(m * 48 + max_slot * bt_nb as usize * 4 + (32 << 10));
        let mut offs = Vec::new();

        let mut pos = Vec::with_capacity(m);
        let mut slot_flat = Vec::with_capacity(m);
        let mut row_slot = Vec::with_capacity(m);
        let mut rslot = Vec::with_capacity(m);
        let mut cu = Vec::with_capacity(k + 1);
        cu.push(0i32);

        let mut seq_row0 = vec![0i32; max_slot];
        let mut mv = vec![0i32; max_slot];
        let drop = vec![0i32; max_slot];
        let mut hi32 = vec![0i32; max_slot];
        let mut p0v = vec![0i64; max_slot];
        let ring_row0: Vec<i32> = (0..max_slot as i32).collect();

        let mut hi8 = vec![0u8; k.max(4)];
        let mut ctx = Vec::with_capacity(k);
        let mut seq_slots = Vec::with_capacity(k);

        let (ck, gk) = pool_idx.map_or((1i32, pool_rows as i32), |(c, g)| (c as i32, g as i32));
        let mut cidx = Vec::with_capacity(k);
        let mut h0_idx = Vec::with_capacity(k);
        let mut ht_idx = Vec::with_capacity(k);

        let rng = ring();
        for i in 0..k {
            let sl = slots[i];
            let sl_u = sl as usize;
            let sl_i = sl as i32;
            let p0 = p0s[i];
            let len = lens[i];
            let r0 = *cu.last().unwrap();
            seq_row0[sl_u] = r0;
            mv[sl_u] = len as i32;
            hi32[sl_u] = i32::from(has_init[i]);
            p0v[sl_u] = i64::from(p0);
            hi8[i] = u8::from(has_init[i]);
            ctx.push((p0 + len) as i32);
            seq_slots.push(sl_i);
            cidx.push(1 + sl_i * ck);
            h0_idx.push(1 + i32::from(pool_tail) + sl_i * gk);
            ht_idx.push(if pool_idx.is_some() { 1 + sl_i * gk } else { 1 + sl_i });

            for r in 0..len {
                let p = i64::from(p0 + r);
                pos.push(p);
                slot_flat.push((i64::from(sl) * i64::from(flat_nb)) * 16 + p);
                row_slot.push(sl_i);
                if u64::from(r) + rng >= u64::from(len) {
                    rslot.push(i64::from(sl) * rng as i64 + p % rng as i64);
                } else {
                    rslot.push(-1);
                }
            }
            cu.push(r0 + len as i32);
        }

        let mut p3 = pos.clone();
        p3.extend_from_slice(&pos);
        p3.extend_from_slice(&pos);
        put_table(&mut b, &mut offs, "pos3", &le64(&p3));
        put_table(&mut b, &mut offs, "pos", &le64(&pos));
        put_table(&mut b, &mut offs, "slot", &le64(&slot_flat));
        put_table(&mut b, &mut offs, "zeros", &le32(&row_slot));
        put_table(&mut b, &mut offs, "cu", &le32(&cu));
        put_table(&mut b, &mut offs, "zero1", &[0u8; 8]);
        put_table(&mut b, &mut offs, "seq_row0", &le32(&seq_row0));
        put_table(&mut b, &mut offs, "ring_row0", &le32(&ring_row0));
        put_table(&mut b, &mut offs, "drop", &le32(&drop));
        put_table(&mut b, &mut offs, "cidx", &le32(&cidx));
        put_table(&mut b, &mut offs, "h0_idx", &le32(&h0_idx));
        put_table(&mut b, &mut offs, "ht_idx", &le32(&ht_idx));
        put_table(&mut b, &mut offs, "seq_slots", &le32(&seq_slots));
        put_table(&mut b, &mut offs, "p0v", &le64(&p0v));
        put_table(&mut b, &mut offs, "hi8", &hi8);
        put_table(&mut b, &mut offs, "hi32", &le32(&hi32));
        put_table(&mut b, &mut offs, "mv", &le32(&mv));
        put_table(&mut b, &mut offs, "ctx", &le32(&ctx));
        put_table(&mut b, &mut offs, "rslot", &le64(&rslot));
        let all_slots: Vec<i32> = (0..max_slot as i32).collect();
        put_block_rows(&mut b, &mut offs, "bt", &all_slots, flat_nb, bt_nb);
        (b, offs)
    }

    /// Item 1: build `ChunkConsts` for a batched ragged prefill step from [`Self::host_prefill_batch`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn at_prefill_batch(
        base: u64,
        offs: &[(&'static str, usize)],
        m: u32,
        b: u32,
        gdn_chunks: u32,
        max_qlen: u32,
        max_ctx: u32,
        nb: u32,
        bt_nb: u32,
        cs: u64,
    ) -> ChunkConsts {
        let mut cc = Self::at(base, offs, m, 0, 0, nb, cs);
        cc.decode = false;
        cc.b = b;
        cc.bt_nb = bt_nb;
        cc.max_ctx = max_ctx;
        cc.gdn_chunks = gdn_chunks;
        cc.max_qlen = max_qlen;
        cc
    }

    /// The host bytes of a DECODE step: sequence `s` at position `pos[s]`, one row each, pool slot
    /// `s`; `nb` blocks per sequence (SPEC 0: [`ChunkConsts::host_verify`] at width 1, every
    /// sequence having committed one token, GDN snapshot slot `s + 1`).
    #[cfg(test)]
    #[must_use]
    pub fn host_decode(pos: &[u32], nb: u32) -> (Vec<u8>, Vec<(&'static str, usize)>) {
        let n = pos.len();
        Self::host_verify(pos, 1, &vec![1; n], &vec![0; n], nb, 1)
    }

    /// FN15b: the host bytes of a VERIFY step: sequence `s` (pool slot `s`) feeds `w` rows at
    /// positions `pos[s] .. pos[s] + w` (the committed token + `w - 1` drafts). Row `r = s * w + t`:
    /// KV slot `s * nb * 16 + pos[s] + t`, GDN snapshot slot `1 + s * pool_w + t` (the pools hold
    /// `pool_w >= w` snapshots per sequence; the step starts from `naccept[s] - 1`), indexer ring
    /// slot `s * RING + (pos[s] + t) % RING`; per sequence: conv slot `s + 1`, `naccept[s]` (the
    /// tokens the previous step committed), `drop[s]` (its rejected rows, the PLE history's),
    /// context after the step `pos[s] + w`. `w = 1`, `pool_w = 1`, `naccept = 1`, `drop = 0` is
    /// FN13's SPEC-0 table byte for byte (plus the all-ones `naccept`, the kernels' null).
    #[cfg(test)]
    #[must_use]
    pub fn host_verify(
        pos: &[u32],
        w: u32,
        naccept: &[u32],
        drop: &[u32],
        nb: u32,
        pool_w: u32,
    ) -> (Vec<u8>, Vec<(&'static str, usize)>) {
        Self::host_verify_at(
            pos,
            w,
            naccept,
            drop,
            nb,
            pool_w,
            PadLaw::every_live(pos.len()),
        )
    }

    /// FN17: [`ChunkConsts::host_verify`] under a PAD LAW: batch sequence `s` is pool slot
    /// `pads.slot(s)` in EVERY per-sequence table (KV slot, ring block, ring slot, block table, conv
    /// slot, GDN snapshots) and in the PLE history's row -> sequence table (`ple_seq`: the pad rows
    /// form ONE pseudo-sequence at the pad slot -- the PLE conv indexes its history by the row's
    /// sequence, so the pseudo-sequence's `seq_row0` / `mv` / `drop` / `hi32` entries sit at index
    /// `pad slot` of the same tables, past the batch's `b` entries every other kernel reads). The
    /// live rows' tables are FN16's byte for byte.
    #[must_use]
    pub fn host_verify_at(
        pos: &[u32],
        w: u32,
        naccept: &[u32],
        drop: &[u32],
        nb: u32,
        pool_w: u32,
        pads: PadLaw,
    ) -> (Vec<u8>, Vec<(&'static str, usize)>) {
        Self::host_verify_band(pos, w, naccept, drop, nb, nb, true, pool_w, pads)
    }

    /// FN51f: [`ChunkConsts::host_verify_at`] with `bt` rows of `bt_nb` entries (the band's row
    /// length; each row still the identity from `slot * nb`) and, without `rows_table` (the tiered
    /// KV: its per-row K/V table is `kbtr`, nothing reads `bt_rows`), no `bt_rows` -- the long
    /// boot's step blob shrinks to the 10,240 boot's at the 10,240 band.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn host_verify_band(
        pos: &[u32],
        w: u32,
        naccept: &[u32],
        drop: &[u32],
        nb: u32,
        bt_nb: u32,
        rows_table: bool,
        pool_w: u32,
        pads: PadLaw,
    ) -> (Vec<u8>, Vec<(&'static str, usize)>) {
        let n = pos.len();
        let wu = w as usize;
        // FN51e: the blob's block tables dominate it at a long boot (no re-growth copies)
        let mut b: Vec<u8> = Vec::with_capacity(n * (wu + 1) * bt_nb as usize * 4 + (64 << 10));
        let mut offs = Vec::new();
        let live = pads.live.min(n);
        let p: Vec<i64> = (0..n * wu)
            .map(|r| i64::from(pos[r / wu]) + (r % wu) as i64)
            .collect();
        let row_seq: Vec<i32> = (0..(n * wu) as i32).map(|r| r / w as i32).collect();
        let s: Vec<i32> = (0..n as i32).collect();
        // the pool slot of each batch sequence (the pad law)
        let ps: Vec<i32> = (0..n).map(|i| pads.slot(i) as i32).collect();
        let row_slot: Vec<i32> = row_seq.iter().map(|&q| ps[q as usize]).collect();
        let mut p3 = p.clone();
        p3.extend_from_slice(&p);
        p3.extend_from_slice(&p);
        put_table(&mut b, &mut offs, "pos3", &le64(&p3));
        put_table(&mut b, &mut offs, "pos", &le64(&p));
        let slot: Vec<i64> = (0..n * wu)
            .map(|r| (i64::from(row_slot[r]) * i64::from(nb)) * 16 + p[r])
            .collect();
        put_table(&mut b, &mut offs, "slot", &le64(&slot));
        put_table(&mut b, &mut offs, "zeros", &le32(&row_seq));
        put_table(
            &mut b,
            &mut offs,
            "cu",
            &le32(&(0..=n as i32).map(|x| x * w as i32).collect::<Vec<_>>()),
        );
        put_table(&mut b, &mut offs, "zero1", &[0u8; 8]);
        // FN17: the per-sequence tables the PLE conv reads through `ple_seq` carry the pad
        // pseudo-sequence at index `pad slot` (past the batch's `b` entries)
        let pe = pads.pad_entry();
        let ext = |mut v: Vec<i32>, at_pad: i32| -> Vec<i32> {
            if let Some(ix) = pe {
                v.resize(ix + 1, 0);
                v[ix] = at_pad;
            }
            v
        };
        put_table(
            &mut b,
            &mut offs,
            "seq_row0",
            &le32(&ext(
                s.iter().map(|x| x * w as i32).collect::<Vec<_>>(),
                (live * wu) as i32,
            )),
        );
        put_table(&mut b, &mut offs, "ring_row0", &le32(&ps));
        let dr: Vec<i32> = drop.iter().map(|&x| x as i32).collect();
        put_table(&mut b, &mut offs, "drop", &le32(&ext(dr, 0)));
        // FN96: the region-strided index under the sequence-major pools
        let (ck, gk) = pads
            .idx
            .map_or((1, pool_w as i32), |(c, g)| (c as i32, g as i32));
        let s1: Vec<i32> = ps.iter().map(|x| 1 + x * ck).collect();
        put_table(&mut b, &mut offs, "cidx", &le32(&s1));
        // FN16: EVERY snapshot of a sequence (stride pool_w, not w): the step resumes from
        // `naccept - 1`, which may be >= w when this step is narrower than the last one's commit
        let pwu = pool_w.max(w) as usize;
        // FN183: the live-row tail (entry `rows` = the live row, the base one row lower)
        let sidx: Vec<i32> = (0..n * pwu)
            .map(|r| {
                let (q, t) = (ps[r / pwu] * gk, (r % pwu) as u32);
                match pads.tail {
                    Some(rows) if t >= rows => 1 + q,
                    Some(_) => 2 + q + t as i32,
                    None => 1 + q + t as i32,
                }
            })
            .collect();
        put_table(&mut b, &mut offs, "sidx", &le32(&sidx));
        let na: Vec<i32> = naccept.iter().map(|&x| x as i32).collect();
        put_table(&mut b, &mut offs, "naccept", &le32(&na));
        let p0: Vec<i64> = pos.iter().map(|&x| i64::from(x)).collect();
        put_table(&mut b, &mut offs, "p0v", &le64(&p0));
        put_table(&mut b, &mut offs, "hi8", &[1, 0, 0, 0]);
        put_table(&mut b, &mut offs, "hi32", &le32(&ext(vec![1; n], 1)));
        put_table(
            &mut b,
            &mut offs,
            "mv",
            &le32(&ext(vec![w as i32; n], ((n - live) * wu) as i32)),
        );
        let ctx: Vec<i32> = pos.iter().map(|&x| (x + w) as i32).collect();
        put_table(&mut b, &mut offs, "ctx", &le32(&ctx));
        let rslot: Vec<i64> = (0..n * wu)
            .map(|r| i64::from(row_slot[r]) * ring() as i64 + p[r] % ring() as i64)
            .collect();
        put_table(&mut b, &mut offs, "rslot", &le64(&rslot));
        put_block_rows(&mut b, &mut offs, "bt", &ps, nb, bt_nb);
        if w > 1 {
            // FN24: the per-row attention tables (a row = SPEC 0's step of its token)
            let cr: Vec<i32> = p.iter().map(|&x| (x + 1) as i32).collect();
            put_table(&mut b, &mut offs, "ctx_rows", &le32(&cr));
            if rows_table {
                put_block_rows(&mut b, &mut offs, "bt_rows", &row_slot, nb, bt_nb);
            }
        }
        if let Some(ix) = pe {
            // FN17: the PLE conv's row -> sequence: live rows their own, pad rows the
            // pseudo-sequence at the pad slot
            let ple_seq: Vec<i32> = row_seq
                .iter()
                .map(|&q| if (q as usize) < live { q } else { ix as i32 })
                .collect();
            put_table(&mut b, &mut offs, "ple_seq", &le32(&ple_seq));
        }
        (b, offs)
    }

    /// Addresses at `base` for the layout [`ChunkConsts::host`] / [`ChunkConsts::host_decode`]
    /// returned (a prefill layout aliases the per-sequence tables of its one sequence).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn at(
        base: u64,
        offs: &[(&'static str, usize)],
        m: u32,
        p0: u32,
        chunk: u32,
        nb: u32,
        cs: u64,
    ) -> ChunkConsts {
        let get = |n: &str| {
            offs.iter()
                .find(|(k, _)| *k == n)
                .map(|x| base + x.1 as u64)
        };
        let o = |n: &str| get(n).expect("table");
        let decode = get("sidx").is_some();
        ChunkConsts {
            m,
            p0,
            chunk,
            decode,
            b: if decode { m } else { 1 },
            pos3: o("pos3"),
            pos: o("pos"),
            slot: get("slot").unwrap_or_else(|| o("pos")),
            zeros: o("zeros"),
            ple_seq: get("ple_seq").unwrap_or_else(|| o("zeros")),
            cu: o("cu"),
            zero1: o("zero1"),
            seq_row0: get("seq_row0").unwrap_or_else(|| o("zero1")),
            ring_row0: get("ring_row0").unwrap_or_else(|| o("zero1")),
            drop: get("drop").unwrap_or_else(|| o("zero1")),
            cidx: get("cidx").unwrap_or_else(|| o("zero1")),
            sidx: get("sidx").unwrap_or(0),
            p0v: o("p0v"),
            hi8: o("hi8"),
            hi32: o("hi32"),
            mv: o("mv"),
            ctx: o("ctx"),
            rslot: o("rslot"),
            bt: o("bt"),
            ctx_rows: get("ctx_rows").unwrap_or_else(|| o("ctx")),
            bt_rows: get("bt_rows").unwrap_or_else(|| o("bt")),
            nb,
            bt_nb: nb,
            cs,
            max_ctx: 0,
            bar: 0,
            w: 1,
            naccept: get("naccept").unwrap_or(0),
            pw: 1,
            qsa_short: false,
            kslot: get("kslot").unwrap_or(0),
            kbtr: get("kbtr").unwrap_or(0),
            kv_row0: 0,
            tree: None,
            gdn_chunks: 0,
            max_qlen: 0,
            h0_idx: get("h0_idx").unwrap_or(0),
            ht_idx: get("ht_idx").unwrap_or(0),
            seq_slots: get("seq_slots").unwrap_or(0),
        }
    }
}

/// What a mix hands on.
#[derive(Debug, Clone, Copy)]
pub struct MixOutBufs {
    /// The stream the mix read (written by the down in expand / combine / final mode).
    pub hid: u64,
    /// The next sub-layer's pending injection logits `[m, 4]` bf16.
    pub injo: u64,
    /// The block input `[m, H]` bf16.
    pub bi: u64,
    /// e4m3 block input + per-row scale (Q8 only).
    pub q8: u64,
    pub scale: u64,
}

/// MACFN3b: the MACaQ route's boot region (one a rank, outside the arena, billed with the shared
/// expert's class): the layer-shared gate_up t of every layer (`rank<r>/experts.tsh`, f32
/// `[48, 2560]`) and the token producer's outputs (int8 rows + f32 scales for up to `rows` tokens,
/// and the shared-only route tables for up to `tiles` tiles), reused layer after layer on the
/// step's stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mq3Region {
    pub tsh: u64,
    pub base: u64,
    pub rows: u64,
    pub tiles: u64,
    /// TQD-B: the tqd4 route's part of the region (`--fn-experts-fmt tqd4`; `None` otherwise).
    pub tqd: Option<Tqd4Region>,
}

/// TQD-B: the tqd4 route's boot region (inside MACFN3b's `fn.macaq.mq3` allocation, after its
/// scratch): the layer's gate_up input signs of every layer (`rank<r>/experts.tqs`, 256 B a layer)
/// and the route's per-layer scratch at the boot's widest MoE block (`rows` tokens): the token int8
/// rows + sx / sa, the tqd4 item table (`tc_cap` tiles), the down row map + the down rows' sa
/// (`pcap_cap` route rows). Reused layer after layer on the step's stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tqd4Region {
    pub tqs: u64,
    pub xq: u64,
    pub xs: u64,
    pub xa: u64,
    pub tab: u64,
    pub dnrows: u64,
    pub sad: u64,
    pub tc_cap: u64,
    pub pcap_cap: u64,
}

impl Tqd4Region {
    /// The signs side record's bytes (layers x hidden / 8).
    #[must_use]
    pub fn tqs_bytes() -> u64 {
        u64::from(super::plan::geo_layers()) * (u64::from(super::boot_geom().hidden) / 8)
    }
    fn a(b: u64) -> u64 {
        b.div_ceil(256) * 256
    }
    /// `(tc_cap, pcap_cap)` of a boot whose widest MoE block has `rows` rows (FN4's bounds at tm 1,
    /// every routed expert local).
    #[must_use]
    pub fn caps(rows: u64) -> (u64, u64) {
        let e = u64::from(geo_experts_tp2());
        let r = rows * u64::from(super::boot_geom().top_k);
        let me = e.min(r);
        (moe_tiles_cap(rows, 1, e), r + 15 * me + cdiv(rows, 16) * 16)
    }
    /// The region's bytes for `rows` tokens (the signs first).
    #[must_use]
    pub fn bytes(rows: u64) -> u64 {
        let h = u64::from(super::boot_geom().hidden);
        let (tc, pc) = Self::caps(rows);
        Self::a(Self::tqs_bytes())
            + Self::a(rows * h)
            + 2 * Self::a(rows * 4)
            + Self::a(tc * 12)
            + 2 * Self::a(pc * 4)
    }
    /// The region laid out at `base` (the signs at `base`).
    #[must_use]
    pub fn at(base: u64, rows: u64) -> Tqd4Region {
        let h = u64::from(super::boot_geom().hidden);
        let (tc_cap, pcap_cap) = Self::caps(rows);
        let tqs = base;
        let xq = tqs + Self::a(Self::tqs_bytes());
        let xs = xq + Self::a(rows * h);
        let xa = xs + Self::a(rows * 4);
        let tab = xa + Self::a(rows * 4);
        let dnrows = tab + Self::a(tc_cap * 12);
        let sad = dnrows + Self::a(pcap_cap * 4);
        Tqd4Region {
            tqs,
            xq,
            xs,
            xa,
            tab,
            dnrows,
            sad,
            tc_cap,
            pcap_cap,
        }
    }
}

/// TQD-B: the tp2 expert count (every routed expert local), the boot geometry's.
fn geo_experts_tp2() -> u32 {
    super::boot_geom().experts
}

impl Mq3Region {
    /// QW4-WP1c: the region's hidden = the boot geometry's (Flash-Next 2,560; the `moe_macfn*`
    /// cells are resolved at the geometry by `QwGeom::resolve_symbol`, refused by name if absent).
    #[must_use]
    pub fn h() -> u64 {
        geo_h()
    }
    /// The token rows' bytes, 256-aligned.
    #[must_use]
    pub fn q_bytes(rows: u64) -> u64 {
        (rows * Self::h()).div_ceil(256) * 256
    }
    /// The scratch region's bytes for `rows` tokens (the int8 rows, their scales, meta_sh and the
    /// three shared-only tables of `tiles` entries).
    #[must_use]
    pub fn scratch_bytes(rows: u64, tiles: u64) -> u64 {
        Self::q_bytes(rows)
            + (rows * 4).div_ceil(256) * 256
            + 256
            + 3 * (tiles * 4).div_ceil(256) * 256
    }
    /// The tsh side record's bytes (layers x hidden f32; Flash-Next 48 x 2,560).
    #[must_use]
    pub fn tsh_bytes() -> u64 {
        u64::from(super::plan::geo_layers()) * Self::h() * 4
    }
    /// The shared-only tables' capacity for a boot whose widest MoE block has `rows` rows (the route
    /// cuts the shared expert's rows into 16-row blocks; one tile = at least one block).
    #[must_use]
    pub fn tiles_for(rows: u64) -> u64 {
        rows.div_ceil(16)
    }
    fn addrs(&self) -> (u64, u64, u64, u64, u64, u64) {
        let q = self.base;
        let sc = q + Self::q_bytes(self.rows);
        let msh = sc + (self.rows * 4).div_ceil(256) * 256;
        let tb = (self.tiles * 4).div_ceil(256) * 256;
        let te = msh + 256;
        (q, sc, msh, te, te + tb, te + 2 * tb)
    }
}

/// FN110: the MTP drafter's routed-expert record form (`--fn-mtp-experts`): `Fp8` = FN50's
/// default, `Bf16` = the control, `Slab4` = the expert tier's native MXFP4 record form in a fixed
/// VRAM slab (the trunk's grouped W4A8 train; numerics: the drafts move, the target's verify does
/// not).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpX {
    Bf16,
    Fp8,
    Slab4,
    /// FN138: the slab4 records at the TARGET's tp2 split (`--fn-mtp-split tp2`): each rank's
    /// half of every MTP expert, the MoE at the TpHalf cells (an ARM; numerics: the drafts move).
    Slab4Tp2,
}

impl MtpX {
    /// The flag's value (`bf16` / `fp8` / `slab4`).
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        Ok(match s {
            "bf16" => Self::Bf16,
            "fp8" => Self::Fp8,
            "slab4" => Self::Slab4,
            o => anyhow::bail!("--fn-mtp-experts {o}: bf16 | fp8 | slab4"),
        })
    }

    /// FN138: the form from `--fn-mtp-experts` (resolved) and `--fn-mtp-split` (`ep` | `tp2`;
    /// `tp2` is slab4's split only).
    pub fn resolve(experts: &str, split: &str) -> anyhow::Result<Self> {
        let x = Self::parse(experts)?;
        match (x, split) {
            (_, "ep") => Ok(x),
            (Self::Slab4, "tp2") => Ok(Self::Slab4Tp2),
            (_, "tp2") => anyhow::bail!(
                "--fn-mtp-split tp2 is the slab4 records' split (--fn-mtp-experts {experts})"
            ),
            (_, o) => anyhow::bail!("--fn-mtp-split {o}: ep | tp2"),
        }
    }

    /// The slab4 record form (either split).
    #[must_use]
    pub fn slab4(self) -> bool {
        matches!(self, Self::Slab4 | Self::Slab4Tp2)
    }
}

/// Qwen4 2048-wide rows. The existing compressed path is an explicit opt-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireFormat {
    Bf16,
    Wht6,
}

impl WireFormat {
    pub fn for_reduce(lossy: bool) -> Self {
        if lossy { Self::Wht6 } else { Self::Bf16 }
    }

    pub fn enabled(self) -> bool {
        self == Self::Wht6
            || (super::dev::sdma_pull_enabled()
                && matches!(crate::p2p_mode(), Ok("sdma")))
    }

    pub fn row_bytes(self) -> u64 {
        match self {
            Self::Bf16 => 4096,
            Self::Wht6 => 1600,
        }
    }

    pub fn pack(self) -> &'static str {
        match self {
            Self::Bf16 => "qw4_ar_sdma_bf16_pack",
            Self::Wht6 => "qw4_ar_sdma_wht6_pack",
        }
    }

    pub fn fold(self) -> &'static str {
        match self {
            Self::Bf16 => "qw4_ar_sdma_bf16_unpack_add",
            Self::Wht6 => "qw4_ar_sdma_wht6_unpack_add",
        }
    }
}

/// QW4-W10c: in-flight zero-CU hardware SDMA WHT6 prefill AllReduce (or Track 1B SP Reduce-Scatter
/// + AllGather) state handed from `Reduce::sdma_wht6_pack_push` to `Emitter::mix_sdma`.
#[derive(Debug, Clone, Copy)]
pub struct SdmaPend {
    pub format: WireFormat,
    pub seq: u32,
    pub slices: u32,
    pub sm: u64,
    pub my_scr_slot: u64,
    pub loc_base: u64,
    pub my_ready: u64,
    pub peer_ack: u64,
    pub arr_cnt: u64,
    pub out_base: u64,
    /// Track 1B (`SABER_PF_HC_SP`): true when Reduce-Scatter + M/2 SP-HC + pipelined BF16 `bi` AG.
    pub sp: bool,
    /// Track A2 (`SABER_PF_SDMA_PULL`): true when WHT6 RS uses zero-CU pull onto local `s.loc`.
    pub pull: bool,
    pub my_rx_ack: u64,
    pub mh: u64,
    pub peer_m: u64,
    pub sm_peer: u64,
    pub peer_scr_ag: u64,
    pub my_scr_ag: u64,
    pub peer_ag_ready: u64,
    pub my_ag_ready: u64,
    pub peer_ag_ack: u64,
    pub my_bi_up_done: u64,
    pub my_ag_push_done: u64,
}

/// Track A1: per-rank plan for row-sliced peer-first `out_proj` / `o_proj` overlapped with SP
/// WHT6 pack + SDMA push inside `gdn_core` / `qsa_core`.
#[derive(Debug, Clone, Copy)]
pub struct SdmaOutPlan {
    pub seq: u32,
    pub prev_seq: u32,
    pub prev_slices: u32,
    pub prev_sp: bool,
    pub pull: bool,
    pub k_slices: u64,
    pub my_row0: u64,
    pub my_m: u64,
    pub peer_row0: u64,
    pub peer_m: u64,
    pub sm_my: u64,
    pub sm_peer: u64,
    pub rs_bytes_max: u64,
    pub s_flags: u64,
    pub p_flags: u64,
    pub s_loc: u64,
    pub s_scr_slot: u64,
    pub p_scr_slot: u64,
    pub pend: SdmaPend,
}

/// The pending triple a layer hands the next: (stream, MoE output, injection logits).
#[derive(Debug, Clone, Copy)]
pub struct Pending {
    pub hid: u64,
    pub mo: u64,
    pub injo: u64,
    /// FN37: the combine x' and its norm factor rr, already written by the MoE output's reduce.
    pub pre: Option<HcPre>,
    /// FN85 (`--fn-ar-prologue norm`): `mo` is THIS rank's MoE partial, not yet reduced -- the next
    /// layer's attention-side combine down reduces it in its prologue (`_rp`).
    pub rp: bool,
    /// QW4-W10c: in-flight SDMA WHT6 prefill AllReduce to unpack+overlap inside the next layer's
    /// attention-side HC Combine mix (`mix_sdma`).
    pub sdma: Option<SdmaPend>,
}

/// FN85: one rank's exchange channel for a reduce run INSIDE its consumer's prologue (the `_rp`
/// combine downs): the peer's and my mailbox windows (fine-grained, the one-shot's two slots of
/// `stride16` 16-byte words), the peer's and my flag words, my channel counter `ctl` [calls,
/// readers] (plain device memory), the one-shot's drain / acquire modes. ONE keyed set a family
/// (T10): every `_rp` down of every graph shares it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RpChan {
    pub peer_scr: u64,
    pub my_scr: u64,
    pub peer_flags: u64,
    pub my_flags: u64,
    pub ctl: u64,
    pub stride16: u64,
    pub drain: i32,
    pub acq: i32,
}

/// FN137 (`--fn-moe-ar-push on`): one rank's fused MoE-out reduce channel (`moe_grouped_far`'s
/// `FarArgs` less the per-call SUM): the peer's / this rank's window (slot 0; slot 1 at +
/// `stride16` 16-byte words), the peer's / this rank's 20 slice flags, the channel counter and the
/// diagnostic words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FarChan {
    pub peer: u64,
    pub my: u64,
    pub pflags: u64,
    pub mflags: u64,
    pub ctr: u64,
    pub diag: u64,
    pub stride16: u64,
}

impl FarChan {
    /// The kernel's by-value `FarArgs` (72 bytes; `abi::STRUCT_FAR_ARGS`) for a call writing its
    /// SUM to `red` (the stamp pointer 0: the served form never stamps).
    #[must_use]
    pub fn blob(&self, red: u64) -> Vec<u8> {
        let mut b = Vec::with_capacity(72);
        for x in [
            self.peer,
            self.my,
            self.pflags,
            self.mflags,
            self.ctr,
            red,
            self.diag,
            0,
        ] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b.extend_from_slice(&(self.stride16 as i32).to_le_bytes());
        b.extend_from_slice(&0i32.to_le_bytes());
        b
    }

    /// 64-WG (`BN=32`) variant using private `[512..576)` words in `ar_flags` and `ar_seq`.
    #[must_use]
    pub fn blob_n32(&self, red: u64) -> Vec<u8> {
        let f_off = (super::dev::MIX32_FLAG0 - super::dev::MIX_FLAG0) * 4;
        let c_off = (super::dev::MIX32_CTR0 - super::dev::MIX_CTR0) * 4;
        let mut b = Vec::with_capacity(72);
        for x in [
            self.peer,
            self.my,
            self.pflags + f_off,
            self.mflags + f_off,
            self.ctr + c_off,
            red,
            self.diag,
            0,
        ] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b.extend_from_slice(&(self.stride16 as i32).to_le_bytes());
        b.extend_from_slice(&0i32.to_le_bytes());
        b
    }
}

/// FN85: the next combine mix reduces its `blk` (this rank's partial) in its prologue over `ch`
/// and stores the reduced block output to `out` (0 = not stored).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RpIn {
    pub ch: RpChan,
    pub out: u64,
}

/// Multi-rot_in (`tqd_rot`): one rank's fine-grained P2P channel for the exact TP=2 cross-rank
/// Hadamard-512 butterfly (`tqd_h512_xchg_q8_t256`, 32 blocks, 1 MiB/slot chunked window).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H512Chan {
    pub peer_scr: u64,
    pub my_scr: u64,
    pub peer_flags: u64,
    pub my_flags: u64,
    pub seq: u64,
    pub stride16: u64,
    pub drain: i32,
    pub acq: i32,
}

impl H512Chan {
    /// Pack into `H512Args` (56 bytes, 8-byte aligned) for `tqd4_back_h2_{far_,}tk_r512`.
    #[must_use]
    pub fn blob(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(56);
        for x in [
            self.peer_scr,
            self.my_scr,
            self.peer_flags,
            self.my_flags,
            self.seq,
        ] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b.extend_from_slice(&(self.stride16 as i32).to_le_bytes());
        b.extend_from_slice(&self.drain.to_le_bytes());
        b.extend_from_slice(&self.acq.to_le_bytes());
        b.extend_from_slice(&0i32.to_le_bytes());
        b
    }
}

/// FN37 (the producer-rr law): what the block output's producer wrote for the NEXT mix -- the
/// combined stream x' `[m, W]` bf16 (= the down's `hid` in combine / final mode) and its norm
/// factor rr `[m, 4]` fp32, both in the layer's carry slot. The mix then runs the down's norm-free
/// twin (MODE 3), which reads them instead of computing them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HcPre {
    pub x: u64,
    pub rr: u64,
}

/// FN49b: an HC v2 symbol of a DPP cfg (`..._v2_m1w3t1d`, `..._v2_s1d`) -> its `ds_bpermute`
/// twin (the cfg without `d`: same geometry, same bytes); every other symbol unchanged.
#[must_use]
pub fn hc_dpp_control(sym: &str) -> String {
    match sym.strip_suffix('d') {
        Some(base)
            if sym.starts_with("fn_hc_")
                && sym.contains("_v2_")
                && (base.ends_with("t1") || base.ends_with("_s1")) =>
        {
            base.to_string()
        }
        _ => sym.to_string(),
    }
}

/// FN108: the `flashnext_hc8` twin of a planned HC v2 symbol (`<sym>_h8`: the same arguments, the
/// mixing matrix read as an e4m3 record) when the connection's mixers are fp8; else `sym`.
#[must_use]
pub fn hc8_symbol(sym: &str, w8: bool) -> String {
    if w8 {
        format!("{sym}_h8")
    } else {
        sym.to_string()
    }
}

/// FN108: the up of an fp8-mixer mix -- the prefill `p4s` cfg has no `_h8` twin (MF 4 spills with
/// the fp8 operand), so its rows run on `p2s` (32-row blocks, the same 20 column groups and 8
/// waves; FN21: both byte-identical to FN5's up), the row-block counters with it.
pub fn hc8_up_plan(up: &mut saber_kernels::flashnext::Launch, up_counters: &mut u32, m: u64) {
    if let Some(base) = up.symbol.strip_suffix("_v2_p4s") {
        up.symbol = format!("{base}_v2_p2s");
        up.grid[1] = (m as u32).div_ceil(32);
        if *up_counters > 0 {
            *up_counters = up.grid[1];
        }
    }
}

/// FN37: the rr twin of a planned combine / final down (`fn_hc_down_{combine,final}_v2_<cfg>` ->
/// `fn_hc_down_{combine,final}rr_v2_<cfg>`); `None` for any other symbol (the FN5 bands, mix,
/// expand).
#[must_use]
pub fn rr_down_symbol(sym: &str) -> Option<String> {
    // FN49b: the rr twins read the producer's rr (no norm butterfly): a DPP cfg maps to its base
    let sym = &hc_dpp_control(sym);
    for m in ["combine", "final"] {
        let from = format!("fn_hc_down_{m}_v2_");
        if let Some(cfg) = sym.strip_prefix(&from) {
            return Some(format!("fn_hc_down_{m}rr_v2_{cfg}"));
        }
    }
    None
}

/// FN85: the `_rp` twin of a planned combine down (`fn_hc_down_combine_v2_<cfg>_rp`: the exact
/// two-rank reduce in its prologue). The decode bands' cfgs carry one (`m1w3t1d`, `m1w3t1` = the
/// route control's, `m1w7t1`); any other planned down has none.
#[must_use]
pub fn rp_down_symbol(sym: &str) -> String {
    format!("{sym}_rp")
}

/// FN85: the DECODE forms' rows the arm takes (the decode HC bands; the rp mailbox window).
pub const DECODE_RP_MAX_ROWS: u64 = 64;

/// FN85: whether the planned combine down `sym` has an `_rp` twin.
#[must_use]
pub fn has_rp_twin(sym: &str) -> bool {
    ["m1w3t1d", "m1w3t1", "m1w7t1"]
        .iter()
        .any(|c| sym == format!("fn_hc_down_combine_v2_{c}"))
}

/// Where layer 0's (or a materialized) stream comes from.
#[derive(Debug, Clone, Copy)]
pub enum LayerIn {
    /// The embedding `[m, H]` bf16 (layer 0: expand).
    Embed(u64),
    /// The previous layer's pending triple.
    Pending(Pending),
    /// FN15: a materialized multi-stream `[m, W]` bf16 (the MTP layer's input): a plain mix.
    Stream(u64),
}

/// What the capture reads of a layer.
#[derive(Debug, Clone, Copy)]
pub struct LayerOut {
    pub pend: Pending,
    /// The mixer output (after its all-reduce at TP=2).
    pub att: u64,
    /// Route ids `[m * 10]` i32 (the route kernel's `topk_ids`).
    pub ids: u64,
    /// Router logits `[m, 512]` bf16.
    pub logits: u64,
    /// The PLE addition `[m, W]` bf16 (layer 1).
    pub ple: Option<u64>,
    /// Launches this layer emitted (the forward's, capture excluded).
    pub launches: u32,
}

/// A two-rank reduce the emitter calls between phases (TP=2), or none (TP=1).
pub trait Reduce {
    /// Reduce `ins[r]` (`n_elem` bf16 per rank) into new buffers; appends each rank's launch.
    fn reduce(
        &mut self,
        ems: &mut [Emitter<'_>],
        ins: &[u64],
        n_elem: u64,
        carry: bool,
    ) -> anyhow::Result<Vec<u64>>;

    /// FN37: [`Reduce::reduce`] of a BLOCK OUTPUT whose next consumer is a combine-mode mix over
    /// `next[r]` = (res `[m, W]`, inj `[m, 4]`): a reduce that can also writes that mix's x' and rr
    /// (in the layer's carry slot) and returns them. The default writes neither (the control).
    fn reduce_hc(
        &mut self,
        ems: &mut [Emitter<'_>],
        ins: &[u64],
        n_elem: u64,
        carry: bool,
        next: &[(u64, u64)],
    ) -> anyhow::Result<(Vec<u64>, Vec<Option<HcPre>>)> {
        let _ = next;
        let outs = self.reduce(ems, ins, n_elem, carry)?;
        let n = outs.len();
        Ok((outs, vec![None; n]))
    }

    /// FN85: the exchange channel per emitter for a reduce of `n_elem` bf16 a rank run INSIDE the
    /// consumer's prologue, or `None` when this reduce cannot take that form (lossy band, rows
    /// past the window, no channel). Counts the call as a prologue reduce when it answers.
    fn rp_channel(&mut self, ems: &[Emitter<'_>], n_elem: u64) -> Option<Vec<RpChan>> {
        let _ = (ems, n_elem);
        None
    }

    /// FN137: the fused MoE-out reduce's channel per emitter for a reduce of `n_elem` bf16 a rank
    /// run INSIDE the tp2 back half (`--fn-moe-ar-push on`), or `None` (the arm off, or this
    /// reduce is not the exact decode-form one: counted as a stand-down). Counts the call.
    fn far_channel(&mut self, ems: &[Emitter<'_>], n_elem: u64) -> Option<Vec<FarChan>> {
        let _ = (ems, n_elem);
        None
    }

    /// FN137: the arm asked for a fused reduce at a back half that cannot carry it (counted).
    fn far_stood_down(&mut self) {}

    /// FN164: which forms the mixer-out reduce rides the out / o projection at
    /// (`--fn-mixer-ar-push`; `Off` = the standalone reduce, the control).
    fn mix_arm(&self) -> super::dev::MixPush {
        super::dev::MixPush::Off
    }

    /// FN164: the fused MIXER-OUT reduce's channel per emitter for a reduce of `n_elem` bf16 a rank
    /// run INSIDE the out / o projection (`flashnext_t8far`), or `None` (the arm off, or this reduce
    /// is not the exact decode-form one: counted as a stand-down). Counts the call.
    fn mix_channel(&mut self, ems: &[Emitter<'_>], n_elem: u64) -> Option<Vec<FarChan>> {
        let _ = (ems, n_elem);
        None
    }

    /// FN164: the arm asked for a fused mixer reduce at a form that cannot carry it (counted).
    fn mix_stood_down(&mut self) {}

    /// Multi-rot_in (`tqd_rot`): per-emitter fine-grained P2P channel for the exact TP=2 cross-rank
    /// Hadamard-512 butterfly (`down.rot_in == 512`), or `None` when unavailable.
    fn h512_channel(&mut self, ems: &[Emitter<'_>]) -> Option<Vec<H512Chan>> {
        let _ = ems;
        None
    }

    /// Single-word P2P channel (`H512_FUSED_FLAG0`) for the fused TP=2 `rot_in = 512` decode back half.
    fn h512_fused_channel(&mut self, ems: &[Emitter<'_>]) -> Option<Vec<H512Chan>> {
        let _ = ems;
        None
    }

    /// QW4-W10c / Track 1B: pack `ins[r]` into local WHT6 slices and launch zero-CU hardware SDMA
    /// P2P pushes on `RankDev::ar_stream`, returning per-rank `SdmaPend` handles for `Emitter::mix_sdma`.
    /// When `sp` is true, performs WHT6 Reduce-Scatter (each rank pushes only peer's `m/2` rows).
    fn sdma_wht6_pack_push(
        &mut self,
        ems: &mut [Emitter<'_>],
        ins: &[u64],
        m: u64,
        carry: bool,
        sp: bool,
    ) -> anyhow::Result<Option<Vec<SdmaPend>>> {
        let _ = (ems, ins, m, carry, sp);
        Ok(None)
    }

    /// Track A1: prepare a per-rank SP WHT6 Reduce-Scatter plan to run row-sliced inside
    /// `gdn_core` / `qsa_core`'s `i8r_gemm_q` (`out_proj` / `o_proj`), overlapping peer SDMA push
    /// with the remaining producer GEMM slices.
    fn sdma_prepare_sp_out(
        &mut self,
        ems: &mut [Emitter<'_>],
        m: u64,
    ) -> Option<Vec<SdmaOutPlan>> {
        let _ = (ems, m);
        None
    }

    /// Track 1B: at Layer 39 end (before final mixer), exchange peer's `m/2` half of full-allocated
    /// `hid` and `injo` carry buffers so `emit_post3` sees standard unsharded `M`-row tensors.
    fn sdma_sp_unshard_peer_half(
        &mut self,
        ems: &mut [Emitter<'_>],
        hids: &[u64],
        injos: &[u64],
        m: u64,
    ) -> anyhow::Result<()> {
        let _ = (ems, hids, injos, m);
        Ok(())
    }
}

/// Control arms that must move the bytes (gate A's negative control).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Ctl {
    #[default]
    None,
    /// The GDN gated norm's arguments swapped (z stride off by one head) -- a wiring bug on purpose.
    SwapArg,
    /// FN13's gate-C control: the certified saber chunk scan (split-and-clamped gates, FN9b's fault)
    /// in place of the exact-gate scan at prefill.
    CertifiedScan,
    /// FN13's chunk-law control: the GDN recurrent state a chunk > 0 reads is zeroed first (a
    /// dropped carry; the driver applies it).
    DropCarry,
}

/// One rank's emitter: the arena, the launch list, the kernel declarations.
pub struct Emitter<'d> {
    /// FN61c: the W8 records of the layer being emitted (set by [`emit_layer`] for a decode-form
    /// target layer under `--fn-trunk w8`, None otherwise) and the W8 head (weight, scales) the
    /// target's post reads when the last layer emitted ran W8 (`t8_post`).
    pub t8_cur: Option<T8W>,
    pub t8_head: Option<(u64, u64)>,
    /// WS-7: when `Some(sg)`, `t8_head` is rotated int8 (`plain8`, `model::trunk8i_head`) with
    /// `signs.head.in` at `sg` (dispatched via `i8r_gemm` instead of FP8 `w8_gemm`).
    pub t8_head_sg: Option<u64>,
    pub t8_post: bool,
    /// FN61e: PREFILL forms read the W8 records too (`--fn-trunk w8` / `w8-head`; false under
    /// FN61d's `w8-decode`, whose prefill keeps the resident bf16 records).
    pub t8_prefill: bool,
    /// FN68 (`--fn-kv-dtype fp8`): the QSA layers' K/V pages are e4m3 bytes -- the append is
    /// `fn_kv_append_ring_h256_fp8` and every attention / gather symbol its `_fp8kv` twin (same
    /// kernargs, same element strides; the combine and the indexer unchanged).
    pub kv8: bool,
    /// FN68d (`--fn-kv-mtp-dtype`): the MTP layer's (48's) pages are e4m3 too -- false = bf16
    /// pages for the MTP layer alone (its own one-layer tier / pool; the bf16 append + attention
    /// symbols at layer 48, every target layer unchanged). Equal to `kv8` = one dtype.
    pub kv8_mtp: bool,
    /// Calibration-free online per-64-dim symmetric INT8 KV pages (`--fn-kv-dtype int8`,
    /// 8,704 B/page = 8,192 B int8 K|V + 256 B f16 scales + 256 B O_DIRECT pad).
    pub kv_i8: bool,
    pub kv_i8_mtp: bool,
    /// FN68d: the MTP layer's twin tier's device page table (`[1, 9, nbs]` i32; 0 = layer 48
    /// reads the main tier's table at its tier layer 12).
    pub kv_mtp_table: u64,
    /// FN68b: this rank's (K, V) page scale per layer (`[0, 49)`; empty = FN68's 1.0) and the
    /// descale table's device base (`kvscale::KvScales::table`; 0 = the null descale pointers,
    /// FN68's kernargs).
    pub kv_scale: Vec<(f32, f32)>,
    pub kv_desc: u64,
    /// FN61g: the bf16 head is NOT resident (`--fn-trunk w8-head`): EVERY post -- the target's
    /// and the drafter's (FN22's full head, FN33's check arm) -- reads the W8 head `t8_head`, and
    /// FN33's rerank scores its candidates from the same W8 bytes (`fn_t8r_a8w8_gather_m16n64`).
    pub head_bf16_dropped: bool,
    pub d: &'d Decls,
    pub rules: &'d FlashNextRules,
    pub dims: Dims,
    pub arena: Arena,
    pub recs: Vec<Rec>,
    pub layer: i32,
    /// FN45b2: the tiered KV's device page table (`[13, 9, nbs]` i32; 0 = the flat pools) and one
    /// layer's table bytes -- a QSA layer's K/V readers take `kv_table + tier_layer * kv_ls`.
    pub kv_table: u64,
    pub kv_ls: u64,
    pub capture: bool,
    pub ctl: Ctl,
    /// Forward launches emitted since construction (capture excluded; survives a flush).
    pub emitted: u32,
    /// The GDN recurrent state stored in f32 (`fn_gdn_chunk_scan_xg_*`) instead of f16 (the default).
    pub state_f32: bool,
    /// Dynamic LDS bytes of the NEXT launch (taken by `run`).
    pub next_shared: u32,
    /// Buffers of layer `tap_layer` recorded for the boundary-law diagnostic (name, addr, bytes).
    pub tap_layer: i32,
    /// QW4-DFP-A3: the DFlash2 tap copy (rank 0): the attention-side mixer output (`mo.bi`, bf16
    /// [m, H]) of each `df2spec::TAP_LAYERS` layer into plane i of this buffer ([5][rows][H] bf16;
    /// rows = `df2_tap_rows`); one `fn119b_copy` a tap layer, counted in `df2_added`.
    pub df2_tap: Option<u64>,
    pub df2_tap_rows: u64,
    pub df2_tap_layers: Vec<u32>,
    /// DFlash2 `stream_mean = 1` (Flash-Next / Agnes-3.1-Pro): tap the unweighted mean across the
    /// 4 HyperConn streams (`mo.hid`) rather than the attention mixer output (`mo.bi`).
    pub df2_tap_stream_mean: bool,
    pub df2_added: u32,
    /// FN150: also tap the seven-launch train's expert-half buffers (`moe.gu` / `moe.q` /
    /// `moe.sc` / `moe.y`) at `tap_layer` (the engine-path byte test `saber fn150-moe-check`).
    pub tap_moe: bool,
    pub taps: Vec<(String, u64, u64)>,
    /// Which-path counter (FN14): decode attentions whose table cell says `declc`, run as the pair.
    pub declc_as_pair: u32,
    /// FN15b: the GDN conv state's per-slot length `3 + W_max - 1` (3 at SPEC 0: FN13's layout;
    /// `3 + k` under `--fn-mtp k`), for EVERY form (the prefill prep writes entries 0..3 of it).
    pub conv_l: u64,
    /// FN183: the conv rows' slot stride in window entries (`cs_seq = conv_slot x conv`; ==
    /// `conv_l` except under the live-row tail's padded slot, `seqpool::conv_slot`).
    pub conv_slot: u64,
    /// FN19: `--fn-qsa` (the model's sparse law above 2,048 by default; `dense` = the control).
    pub qsa: saber_kernels::fn19::QsaMode,
    /// FN19 (the dump): the last sparse QSA layer's selection `(sel, iq, rows)`: `sel` `[rows, 512]`
    /// i32 ascending group lists, `iq` the indexer queries `[rows, 4, 128]` bf16 the scores read
    /// (the capture takes both after the layer runs: the exact selection gate's inputs).
    pub qsa_sel: Option<(u64, u64, u64)>,
    /// FN24: `--fn-verify-class` (the verify step's cell class; `Width1` = SPEC 0's).
    pub vclass: VerifyClass,
    /// FN24: while a TARGET verify step is emitted in the width-1 class, `(rows, class rows)`:
    /// every M-keyed route of an op over `rows` rows reads the cell of `class rows` (set by
    /// [`emit_layer`] from the step's consts, cleared by [`emit_post3`] and [`Emitter::mtp_pre`]).
    pub route_m: Option<(u64, u64)>,
    /// FN24 (`--fn-glue-control`): the pre-switch glue symbols (`qk_norm_rope_wg8_h256_rot64_mi1_red5`,
    /// `fn_idx_q_compress_h128`) -- the control of FN21's byte-identical switch.
    pub glue_v1: bool,
    /// FN24 which-path counter: target layers of a width >= 2 step emitted in SPEC 0's class
    /// (`[0]`) / in their own M's class (`[1]`, the `Wide` control).
    pub vclass_layers: [u64; 2],
    /// FN78: the layer being emitted is a DECODE form (a target decode / verify step or a drafter
    /// pass; set by [`emit_layer`] from the step's consts, false for a prefill chunk): the TP = 2
    /// reduce reads it for the decode-form band law ([`super::dev::ArPair::decode_exact`]).
    pub ar_decode: bool,
    /// FN24 which-path counter: GEMMs whose class cell ran as its row-slice twin
    /// (`flashnext::class_symbol_at`: the m16 tile above 16 rows).
    pub mtile_twin: u64,
    /// FN30: `--fn-moe-train` (the target's MoE train; `Fused` = FN26's back half at a decode step
    /// of <= 64 rows, the default; `Legacy` = FN4's seven launches, the control).
    pub moe_train: MoeTrain,
    /// MACFN7 (`--fn-macaq-back`): the MACaQ fused back half's token-row form (`Some(tk)`), `None`
    /// = the seven-launch MACaQ train (a fused MACaQ block then refuses).
    pub macaq_back: Option<bool>,
    /// MACFN9 (`--fn-macaq-prefill wc`): the MACaQ shared-expert route's tm 4 (prefill) cells run
    /// `moe_macfn9`'s cached-W twins (byte-equal); `false` = MACFN5's cells.
    pub macaq_prefill_wc: bool,
    /// FN-MQFLAT (`--fn-macaq-prefill go`): the same tm 4 cells on `moe_mqflat`'s GLOBAL-addressed twins
    /// (byte-equal); `false` = MACFN5's cells.
    pub macaq_prefill_go: bool,
    /// TQD-G (`--fn-tqd4-prefill tqdg`, the default): the tqd4 route's silu / epi glue on one wave a
    /// route row (`moe::TQD4_SILU_W8_SYMBOL` / `moe::TQD4_EPI_W8_SYMBOL`, byte-equal); `false` = TQD-B's.
    pub tqd4_pf_w8: bool,
    /// TQD-H (`--fn-tqd4-prefill tqdh`, the default): + the tm 4 band's gate_up on
    /// `moe::tqd4h_pf_symbol` (byte-equal to the `pf` body); `false` = TQD-B's `pf` body.
    pub tqd4_pf_h: bool,
    /// TQD-I (`--fn-tqd4-prefill tqdi`): + the tm 4 band's down on `moe::TQD4I_DN_EPI_SYMBOL` (the epi
    /// pass folded into its epilogue, one launch fewer, byte-equal); `false` = TQD-H's down + epi.
    pub tqd4_pf_i: bool,
    /// FN30: the device address of this rank's fused-MoE `sync` region ([`moe_sync_bytes`], zeroed
    /// ONCE at boot, outside the arena: the counters are back at zero after every launch); 0 = none
    /// (a fused block then refuses).
    pub moe_sync: u64,
    /// FN114c (`--fn-shared-expert split`): the device address of this rank's shared-expert HALF
    /// tables (48 layers x 6 u64: gate_up w / ws / wref, down w / ws / wref at FN80a's half
    /// layout, [`SHX_TABLE_BYTES`] a layer); 0 = `rank0` (today: the whole shared expert on rank 0
    /// only). Non-zero: every TARGET MoE block on the fused decode / verify train lays out the
    /// shared rows on BOTH ranks and runs `moe_back_ss_*` (the shared tile at this rank's half);
    /// prefill chunks and the drafter keep rank 0's whole shared expert.
    pub shared_split: u64,
    /// FN120b (`--fn-glue`): the run-wide seed region (None = `off`, today: per-layer seed fills).
    pub glue: Option<GlueSeeds>,
    /// FN120c (`--fn-dataflow gdn`): the persistent GDN-tail tables (None = `off`, the train).
    pub df: Option<DfTables>,
    /// FN120c: the launches the dataflow form removed from the layer being emitted (2 a folded
    /// GDN tail; the declared law's count minus these is what the layer emits).
    pub df_saved: u32,
    /// FN30 which-path counter: target MoE blocks emitted as the fused train (`[0]`) / as the seven
    /// launches (`[1]`: prefill chunks, `--fn-moe-train legacy`; the drafter's bf16 experts are not
    /// counted).
    pub moe_blocks: [u64; 2],
    /// FN31 which-path counter: fused blocks whose router GEMM + route ran as the front half.
    pub moe_front_blocks: u64,
    /// Extra router GEMMs folded at width ten, beyond the normal eight-row band.
    pub front10_saved: u32,
    /// FN47b (`--fn-pregate-capture`, a DIAGNOSTIC; every forward byte unchanged): while set,
    /// `(log, next_router)` -- a target decode layer `l` also runs (a) its own router on its
    /// attention-side mix output (the stream the previous layer handed it) into slot (0, l) and
    /// (b) layer l + 1's router (`next_router`, 0 = none) on its MoE input into slot (1, l + 1)
    /// of the log `[2][LAYERS][PREGATE_ROWS][512]` bf16. Those launches are NOT forward launches
    /// (`emitted` excludes them; [`Self::pregate_launches`] counts them).
    pub pregate: Option<(u64, u64)>,
    /// FN47b which-path counter: the capture's router launches.
    pub pregate_launches: u64,
    /// FN49b (`--fn-route-control` = `Shipped`): the route's lowering. `Dpp` (THE DEFAULT): every
    /// MoE route of T 1..16 rows -- the seven-launch train's too (target, drafter, short prefill
    /// chunks) -- is FN31's LDS route on FN49a's DPP butterflies (`moe::route_symbol`), the front
    /// half `moe_front_*_dpp`; `Shipped` = main before FN49b (FN4's route in the seven, the
    /// `ds_bpermute` LDS route / front in the fused train). Tables byte-identical by FN31's + FN49a's
    /// oracles.
    pub route_form: moe::RouteForm,
    /// FN84 (`--fn-moe-miss-order`, `id` = FN26's symbol, the default): the fused back half's work
    /// order. Every order is the shipped bytes (LEDGER FN84); only the tickets move.
    pub miss_order: moe::MissOrder,
    /// FN84: this rank's pinned-RAM expert slab, `[lo, hi)` device addresses (the order law's RAM
    /// predicate; an ordering hint, no byte depends on it). `(0, 0)` = no tier: nothing is RAM.
    pub miss_ram: (u64, u64),
    /// FN84 which-path counter: fused back-half launches by order ([`moe::MissOrder::index`]).
    pub miss_launches: [u64; 4],
    /// FN85 (`--fn-ar-prologue norm`): at a TP = 2 target decode / verify form the exact reduce
    /// of a block output whose consumer is a combine down runs INSIDE that down's prologue (the
    /// `_rp` twin); the reduce's own launch, node and edge go. Off = the control (the default).
    pub ar_prologue: bool,
    /// FN85: the channel the NEXT mix's combine down reduces its `blk` over (taken by [`Self::mix`]).
    pub rp_next: Option<RpIn>,
    /// FN137: the channel the NEXT fused back half reduces its MoE output over (taken by
    /// [`Self::moe_back`], which then returns the SUM in the layer's carry).
    pub far_next: Option<FarChan>,
    /// Multi-rot_in (`tqd_rot`): routed expert `down` input rotation block size (`256` default,
    /// `128` local wave-H128, `512` TP=2 cross-rank H512 butterfly).
    pub tqd_down_rot_in: u32,
    /// Whether the loaded `tqd4_back` plugin exports the fused TP=2 `rot_in = 512` back-half
    /// (`tqdmix_back::tqd4_back_h2_{far_,}tk_r512`).
    pub tqd_has_r512_back: bool,
    /// Multi-rot_in (`tqd_rot`): P2P channel for the NEXT `moe_experts_tqd4` or `moe_back_tqd4` with `rot_in == 512`.
    pub h512_next: Option<H512Chan>,
    /// FN137 which-path counter (`fnar137`): back halves that carried the MoE-out reduce.
    pub ar_far: u64,
    /// FN137: the reduce launches the arm removed from the layer being emitted.
    pub ar_far_saved: u32,
    /// FN164: the channel the NEXT out / o projection (N = ldc = 2,560) reduces its partial over
    /// (taken by [`Self::w8_gemm_q`], which then leaves the SUM's address in [`Self::mix_red`]).
    pub mix_next: Option<FarChan>,
    /// FN164: the SUM the fused out / o projection wrote (the address the reduce would have).
    pub mix_red: Option<u64>,
    /// Track A1: SP WHT6 Reduce-Scatter plan carried inside `out_proj` / `o_proj` (`i8r_gemm_q`).
    pub sdma_out_next: Option<SdmaOutPlan>,
    /// Track A1: completed `SdmaPend` produced by `i8r_gemm_q_sdma_out`.
    pub sdma_out_pend: Option<SdmaPend>,
    /// FN164 which-path counter (`fnar164`): out / o projections that carried the mixer-out reduce.
    pub ar_mix: u64,
    /// FN164: the reduce launches the arm removed from the layer being emitted.
    pub ar_mix_saved: u32,
    /// FN85 which-path counter (`fnarpro`): reduces run inside a consumer's prologue (`[0]`) /
    /// reduces the arm left standalone because the consumer or the channel cannot take them (`[1]`).
    pub ar_rp: [u64; 2],
    /// FN85: the reduce launches the arm removed from the layer being emitted (the declared law's
    /// count minus these is what the layer emits).
    pub ar_rp_saved: u32,
    /// FN86b (`--fn-fuse`): the launch-fusion families this emitter runs fused
    /// (`saber_kernels::flashnext::fuse86`; from the rules at construction).
    pub fuse86: u32,
    /// FN86b which-path counter (`fnfuse86`): per family (index = family - 1) the launches its
    /// fused symbol ran (`[0]`) and the chain launches it removed (`[1]`) -- or, with the family
    /// off, `[0]` 0 and `[1]` the chain launches the family WOULD have removed at its sites (the
    /// control's count).
    pub fuse86_n: [[u64; 2]; 10],
    /// FN86b: the launches the fusion arm removed from the layer being emitted (the declared
    /// law's count minus these is what the layer emits).
    pub fuse86_saved: u32,
    /// QW4-W9b: launches saved by single-launch 64-WG fused decode HC Down+Up (`qw4_hc_du_*_h8`).
    pub hc_du_saved: u32,
    /// Cumulative resident BF16 launches for captured-graph trace accounting.
    pub hc_bf16_emitted: u64,
    /// QW4-W10b: static zeroed-once 8-byte barrier region (bytes 128..136 of `rk.bar`, self-resetting
    /// to 0 after each launch) for `qw4_hc_du_*_h8`. Avoids allocating 81 `self.z(8)` seeds and
    /// prevents FN120b `glue` spills.
    pub hc_bar: u64,
    /// QW4-W10c: enable zero-CU hardware SDMA WHT6 prefill AllReduce overlap behind HC Combine.
    pub pf_ar_pipe: bool,
    /// QW4-W10c: net extra kernel launches emitted by SDMA sliced AllReduce overlap this layer.
    pub sdma_added: i32,
    /// I8-TRUNK-B3: the launches the rotation-in-the-consumer cells removed from the layer (vs the
    /// declared unfused W8 chain: 1 at an out / o site off family 1, 2 at a merged projection).
    pub i8r_saved: u32,
    /// ATTN-OPT-3 family 7: the decode attention's combine left to the gate (its `SABERArgs` blob
    /// and split count), taken by [`Self::qsa_core`]'s family-1 site, which runs the combine + gate +
    /// quant as one launch.
    pub f7_pending: Option<(Vec<u8>, u64)>,
    /// FN111 (`--fn-tiles`): the re-tiled cells this emitter runs (`saber_kernels::flashnext::
    /// tiles111`; from the rules at construction).
    pub tiles111: u32,
    /// FN111 which-path counter (`fntile111`): per tile the launches its fn111_ symbol ran (`[0]`)
    /// and the sites that kept the shipped cell (`[1]`).
    pub tiles111_n: [[u64; 2]; 3],
    /// FN122b which-path counter (`fnpfx122`): the fp8-mixer prefill downs that ran a
    /// `flashnext_hc8p` tile (`[0]`) and those that kept the shipped cfg (`[1]`).
    pub pf122_n: [u64; 2],
    /// FN122c which-path counter: the mixes whose down / up ran dequantized on the bf16 bodies.
    pub pf122_dq: [u64; 2],
    /// FN122c: the dequant launches the dq family added to the layer being emitted (the declared
    /// law's count plus these is what the layer emits).
    pub pf122_added: u32,
    /// MACFN3b: the MACaQ route's boot region (`--fn-experts-fmt macaq`; `None` otherwise).
    pub mq3: Option<Mq3Region>,
    /// MACFN3b: the launches the MACaQ route added to the layer's MoE block (the token producer +
    /// the shared expert's two MXFP4 cells), for the layer's launch law.
    pub mq3_added: u32,
    /// MACFN7: MACaQ fused back halves emitted (the end line's count).
    pub macaq_fused: u64,
    /// FN124 which-path counter: fp8 QSA prefill gathers on the qsa124 body (`[0]`) / the shipped
    /// symbol (`[1]`); the in-situ twins emitted; the twin's counter (device; None = no twin).
    pub pf124_n: [u64; 2],
    /// FN128 (`--fn-sel128`): the decode-form selection launches on an added `flashnext_qsa128`
    /// symbol / on the parent, per kernel (score, top-k, union) -- the which-path count.
    pub sel128_n: [[u64; 2]; 3],
    /// FN131 (`--fn-hc-down`): the fp8-mixer decode downs on an added `flashnext_hc131` symbol
    /// (`[0]`) / on the shipped `flashnext_hc8` down of a routed cfg (`[1]`) -- the which-path count.
    pub down131_n: [u64; 2],
    /// FN179 (`--fn-prefill-hc-down`): the prefill dq downs on an added `flashnext_hc179` symbol
    /// (`[0]`) / on the shipped `flashnext_hc8p` dq down (`[1]`) -- the which-path count.
    pub down179_n: [u64; 2],
    /// FN141 (`--fn-k141`): per family (up, t8, router) the launches on an added symbol (`[0]`) /
    /// on the shipped parent at a gated site (`[1]`) -- the which-path count.
    pub k141_n: [[u64; 2]; 3],
    /// FN163 (`--fn-route163`): per band (b8 route, b1 front) the launches on the added symbol
    /// (`[0]`) / the sites that kept the shipped one (`[1]`) -- the `fnroute163` which-path count.
    pub route163_n: [[u64; 2]; 2],
    pub pf124_twins: u64,
    pub pf124_twin: Option<u64>,
    /// Looped Flash-Next: active layer's pre-folded LoRA hooks (`None` = unmodified base layer).
    pub lora: Option<super::looped::LayerLoraW>,
    /// Looped Flash-Next: override KV tier layer index for extra pass QSA / shifted MTP layer.
    pub kv_tl_override: Option<u32>,
    /// Looped Flash-Next: suppress FN85 `moe_rp` on layers whose pending HC will be materialized.
    pub loop_no_rp: bool,
    /// Looped Flash-Next: skip `glue_ids` on extra passes (`p >= 1`) so `idlog` stays 48-layer.
    pub loop_skip_glue_ids: bool,
    /// Looped Flash-Next: extra kernel launches added by LoRA hooks in the layer being emitted.
    pub loop_added: u32,
}

/// FN47b: the capture log's rows per (method, layer) slot (decode / verify steps of more rows are
/// not captured).
pub const PREGATE_ROWS: u64 = 64;

/// FN47b: the byte offset of (method, layer)'s slot in the capture log.
#[must_use]
pub fn pregate_slot(method: u64, layer: u64) -> u64 {
    let g = super::boot_geom();
    (method * u64::from(g.layers) + layer) * PREGATE_ROWS * u64::from(g.experts) * 2
}

/// FN30: the fused MoE back half's `sync` region: ONE slot per step row count `T` in
/// `1..=BackTrain::MAX_TOKENS` (every (bucket, width) of a decode / verify step maps to its
/// `T = b x w`; steps sharing a `T` share a slot -- they run in stream order and the counters are
/// back at zero after every launch), each slot `BackTrain::sync_words(tiles_cap(64))` i32 at its
/// start + FN31's front-half word (`FrontTrain::SYNC_WORDS`) as its LAST word, rounded to 256 B for
/// this rank's local experts.
#[must_use]
pub fn moe_sync_slot_bytes(eloc: u32) -> u64 {
    let tc = moe_tiles_cap(u64::from(moe::BackTrain::MAX_TOKENS), 1, u64::from(eloc));
    ((moe::BackTrain::sync_words(tc as u32) + moe::FrontTrain::SYNC_WORDS) * 4).div_ceil(256) * 256
}

/// FN30: the whole `sync` region of a rank with `eloc` local experts (the ledger class
/// `fn.moe.sync`): TP=2 (256 local experts) 64 x 3,840 B = 240 KiB.
#[must_use]
pub fn moe_sync_bytes(eloc: u32) -> u64 {
    u64::from(moe::BackTrain::MAX_TOKENS) * moe_sync_slot_bytes(eloc)
}

/// FN120b: the run-wide seed region's zero / ones parts at FN120b's boot (6 + 2 MiB, sized by
/// observation at the b8 w3 census). FN120e: a boot SIZES the region from the dry run over every
/// form it can serve ([`GlueRegion::of_need`], `run::glue_census`); these constants are only
/// [`GlueRegion::fixed`] (the unit tests' region).
#[cfg_attr(not(test), allow(dead_code))]
pub const GLUE_ZERO_BYTES: u64 = 6 << 20;
#[cfg_attr(not(test), allow(dead_code))]
pub const GLUE_ONES_BYTES: u64 = 2 << 20;
/// FN120e: the margin each part carries over the widest form's high-water (one 2 MiB page), and
/// the granule both parts round up to.
pub const GLUE_MARGIN_BYTES: u64 = 2 << 20;

/// FN120e: the glue region's two parts a rank (the ledger class `fn.glue120` = their sum).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlueRegion {
    pub zero: u64,
    pub ones: u64,
}

impl GlueRegion {
    /// THE SIZE LAW (FN120e): each part = the widest form's high-water + [`GLUE_MARGIN_BYTES`],
    /// rounded up to a whole 2 MiB page.
    #[must_use]
    pub fn of_need(zero: u64, ones: u64) -> GlueRegion {
        let part = |n: u64| (n + GLUE_MARGIN_BYTES).div_ceil(GLUE_MARGIN_BYTES) * GLUE_MARGIN_BYTES;
        GlueRegion {
            zero: part(zero),
            ones: part(ones),
        }
    }
    /// FN120b's fixed region (6 + 2 MiB).
    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn fixed() -> GlueRegion {
        GlueRegion {
            zero: GLUE_ZERO_BYTES,
            ones: GLUE_ONES_BYTES,
        }
    }
    #[must_use]
    pub fn total(&self) -> u64 {
        self.zero + self.ones
    }
}

/// FN120e: a run whose seeds passed the region -- the take that would have passed it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlueSpill {
    /// The ones part (false = the zero part).
    pub ones: bool,
    /// The part's end the take wanted, and the part's bytes.
    pub want: u64,
    pub cap: u64,
}

/// FN120b (`--fn-glue seeds|fold`): THE GLUE FOLD. A captured decode / verify RUN takes every
/// seeded buffer (the seed law: zero, or all-ones for `row_tok`) from ONE region outside the
/// arena, at a distinct address per layer (the bumps do not restart at a layer), so the per-layer
/// seed fills disappear: the region is seeded at boot and the run RESTORES it with two fills at
/// its end (after its last reader), keeping the invariant "every byte of the region holds its
/// seed between runs". Every buffer still holds its seed value when its first reader runs (bytes
/// identical by construction; only addresses move). `fold` also lays the route ids of every target
/// layer at the route-id log's own offsets (layer `l` at `l x m x 40` from the zero part's base),
/// so ONE copy a run replaces the per-layer copy.
///
/// FN120e: the region is sized at boot ([`GlueRegion`]); a take that would pass it is NEVER a
/// fatal on a served boot: the run SPILLS -- that take and every later seed of the run come from
/// the arena under the per-layer fills (`--fn-glue off`'s law; the seeds already taken stay in
/// the region and are restored at the run's end as always), counted and logged
/// (`fnglue120 rank<r>: FALLBACK`). `strict` (`--fn-glue fold-strict`, and every boot that is not
/// `--fn-serve`: the gates and the harness) keeps FN120b's loud refusal.
#[derive(Debug, Clone)]
pub struct GlueSeeds {
    pub zero: Bump,
    pub ones: Bump,
    /// This run's high-water marks (bytes from each part's base) -- the restore's extents.
    pub zhi: u64,
    pub ohi: u64,
    /// `fold`: the ids block's per-layer stride (`m x 40`); 0 = `seeds` (or the run has no ids).
    pub ids_stride: u64,
    /// `fold` is the form.
    pub idlog: bool,
    /// A run is open (between [`GlueSeeds::begin`] and [`GlueSeeds::end`]).
    pub on: bool,
    /// FN120e: refuse a take past the region (the gates) instead of spilling (the served boot).
    pub strict: bool,
    /// FN120e: this run spilled (the first take past the region); None = it fit.
    pub spill: Option<GlueSpill>,
    /// FN120e: emitted runs that spilled / seeds the spills sent to the arena (a held run's dry
    /// re-emission counts again: these count emissions).
    pub spills: u64,
    pub spilled_seeds: u64,
}

impl GlueSeeds {
    /// FN120b's fixed region at `base`, strict (the unit tests).
    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new(base: u64, idlog: bool) -> GlueSeeds {
        GlueSeeds::sized(base, GlueRegion::fixed(), idlog, true)
    }
    /// FN120e: the region `r` at `base` (the zero part first, the ones part after it).
    #[must_use]
    pub fn sized(base: u64, r: GlueRegion, idlog: bool, strict: bool) -> GlueSeeds {
        GlueSeeds {
            zero: Bump::new(base, r.zero),
            ones: Bump::new(base + r.zero, r.ones),
            zhi: 0,
            ohi: 0,
            ids_stride: 0,
            idlog,
            on: false,
            strict,
            spill: None,
            spills: 0,
            spilled_seeds: 0,
        }
    }
    /// The ones part's offset from the region's base (the restore's second fill).
    #[must_use]
    pub fn ones_at(&self) -> u64 {
        self.ones.base - self.zero.base
    }
    /// Does `a` lie inside the zero part (FN120e: a spilled run's later seeds are the arena's)?
    #[must_use]
    pub fn holds(&self, a: u64) -> bool {
        a >= self.zero.base && a < self.zero.base + self.zero.cap
    }
    /// Open a run of `m` rows: both parts restart; under `fold` the ids block (48 x m x 40) is
    /// reserved at the zero part's base (FN120e: an ids block past the region runs the run as
    /// `seeds` -- the ids are ordinary seeds, the per-layer copies run -- unless strict).
    pub fn begin(&mut self, m: u64) -> anyhow::Result<()> {
        ensure!(!self.on, "FN120b: a glue run opened twice");
        self.zero.reset();
        self.ones.reset();
        self.spill = None;
        self.ids_stride = if self.idlog { m * rid_w() } else { 0 };
        if self.ids_stride > 0 {
            let ids = u64::from(super::plan::geo_layers()) * self.ids_stride;
            if ids > self.zero.cap && !self.strict {
                self.ids_stride = 0;
            } else {
                self.zero.take(ids)?;
            }
        }
        self.zhi = self.zero.top;
        self.ohi = 0;
        self.on = true;
        Ok(())
    }
    /// A seed of `bytes` from the region: Some(address), or None = the run has spilled (the
    /// caller takes it from the arena under the per-layer fills). Strict: a take past the region
    /// refuses loudly (FN120b's law).
    pub fn take(&mut self, bytes: u64, ones: bool) -> anyhow::Result<Option<u64>> {
        if self.spill.is_some() {
            self.spilled_seeds += 1;
            return Ok(None);
        }
        let b = if ones { &self.ones } else { &self.zero };
        let want = b.top.div_ceil(super::kern::ALIGN) * super::kern::ALIGN + bytes.max(4);
        if want > b.cap && !self.strict {
            self.spill = Some(GlueSpill {
                ones,
                want,
                cap: b.cap,
            });
            self.spills += 1;
            self.spilled_seeds += 1;
            return Ok(None);
        }
        if ones {
            let a = self.ones.take(bytes)?;
            self.ohi = self.ohi.max(self.ones.top);
            Ok(Some(a))
        } else {
            let a = self.zero.take(bytes)?;
            self.zhi = self.zhi.max(self.zero.top);
            Ok(Some(a))
        }
    }
    /// Close the run: (zero bytes, ones bytes) to restore, each rounded up to 256.
    pub fn end(&mut self) -> anyhow::Result<(u64, u64)> {
        ensure!(self.on, "FN120b: a glue run closed twice");
        self.on = false;
        Ok((self.zhi.div_ceil(256) * 256, self.ohi.div_ceil(256) * 256))
    }
}

/// FN120c: the dataflow table region a rank (the ledger class `fn.df120`): 512 sites of 4 KiB
/// (a b1 verify GDN tail takes one site a layer and form; 36 layers x the b1 widths fit 3x over).
pub const DF120_BYTES: u64 = 2 << 20;
/// FN120c: one site -- [0, 256) the control words (zero at boot, the kernel leaves them zero but
/// the sticky ones), [256, 384) the stage descriptors, [384, ..) the kernarg images then the tasks.
pub const DF120_SITE_BYTES: u64 = 4096;
const DF120_STAGES_AT: usize = 256;
const DF120_IMGS_AT: usize = 384;
/// FN120c: the persistent launch's symbol (`flashnext_df120b`).
pub const DF120_KERNEL: &str = "fn120_df_gdn_b1";
/// FN120c: its grid -- THIS kernel's measured co-residency (card 1, fn120c_probe `res`: 64
/// workgroups check in, 80 refuse -- not FN120's 96 for the forced-budget kernels); the fused
/// update's own grid barrier needs its <= 32 virtual blocks resident at once.
pub const DF120_GRID: u64 = 64;
/// FN120c: the check-in / dependency timeout in REALTIME ticks (100 MHz): 20 ms.
pub const DF120_TIMEOUT_TICKS: i64 = 2_000_000;
/// FN120c: the sticky control words a site reports (`ctl[4..7]`: refusals, dependency timeouts,
/// launches begun).
pub const DF120_STICKY: [usize; 3] = [4, 5, 6];

/// FN120c (`--fn-dataflow gdn`): the host-built tables of the persistent GDN-tail launches. A
/// site's bytes (stages, the three bodies' kernarg images, tasks in topological order) are keyed
/// by CONTENT: a re-emission of the same layer and form (a dry re-emit, a re-capture) finds its
/// site, so a captured graph's argument never moves and nothing in flight is rewritten. New sites
/// are uploaded after the capture closes (`pending`, before the graph's first launch).
#[derive(Debug, Clone)]
pub struct DfTables {
    pub base: u64,
    next: u64,
    slots: std::collections::HashMap<Vec<u8>, u64>,
    /// (offset in the region, bytes) not yet on the card.
    pub pending: Vec<(u64, Vec<u8>)>,
    /// A captured target run is being emitted (only then does a site fold).
    pub armed: bool,
    /// `gdn-nodep` (the gate's CONTROL): no task waits for its producer stage (must differ).
    pub nodep: bool,
    /// Which-path count: GDN tails folded into one launch (`[0]`) / armed tails that kept the
    /// train (`[1]`: not the b1 verify chain).
    pub sites: [u64; 2],
}

impl DfTables {
    #[must_use]
    pub fn new(base: u64, nodep: bool) -> DfTables {
        DfTables {
            base,
            nodep,
            next: 0,
            slots: std::collections::HashMap::new(),
            pending: Vec::new(),
            armed: false,
            sites: [0; 2],
        }
    }
    /// The distinct sites (each one a control block the end line reads).
    #[must_use]
    pub fn used(&self) -> u64 {
        self.next / DF120_SITE_BYTES
    }
    /// The site holding `bytes` (found by content, or a new one queued for upload).
    pub fn site(&mut self, bytes: Vec<u8>) -> anyhow::Result<u64> {
        if let Some(&a) = self.slots.get(&bytes) {
            return Ok(a);
        }
        ensure!(
            self.next + DF120_SITE_BYTES <= DF120_BYTES,
            "FN120c: the dataflow region is full ({} sites)",
            self.used()
        );
        let off = self.next;
        self.next += DF120_SITE_BYTES;
        self.pending.push((off, bytes.clone()));
        self.slots.insert(bytes, self.base + off);
        Ok(self.base + off)
    }
}

/// FN120c: the body kinds of `flashnext_df120b` (its `DF_*`) and their threads.
fn df120_kind(sym: &str) -> Option<(u32, u32)> {
    use saber_kernels::flashnext::{fuse86, tiles111};
    if sym == fuse86::Q8W8_SFX {
        Some((1, 128))
    } else if sym == fuse86::F5_FUSED {
        Some((2, 256))
    } else if sym == tiles111::SYMS[0] {
        Some((3, 128))
    } else {
        None
    }
}

/// FN120c: the persistent kernel unpacks a body's kernarg image at each argument's NATURAL
/// alignment (`fn120b_layout`); the manifest's offsets must be exactly that (fail loud).
fn df120_abi(d: &Decls, sym: &str) -> anyhow::Result<()> {
    let (_, k) = d.get(sym)?;
    let mut end = 0u64;
    for a in k.arg.iter().filter(|a| !a.value_kind.starts_with("hidden")) {
        let size = u64::from(a.size);
        ensure!(
            matches!(size, 4 | 8),
            "FN120c: {sym} arg {:?} is {size} B (scalars and pointers only)",
            a.name
        );
        let at = end.div_ceil(size) * size;
        ensure!(
            u64::from(a.offset) == at,
            "FN120c: {sym} arg {:?} at {} in the manifest, {at} by natural alignment",
            a.name,
            a.offset
        );
        end = at + size;
    }
    Ok(())
}

/// FN114c: one layer's shared-expert half table (6 u64: gate_up w / ws / wref, down w / ws / wref).
pub const SHX_TABLE_BYTES: u64 = 6 * 8;

/// FN114c: the fused back half with the shared tile at this rank's half (`moe_grouped_ss`).
#[must_use]
pub fn shared_split_symbol(bt: &moe::BackTrain) -> String {
    format!("moe_back_ss_gu{}_dn{}_p1", bt.gu_ks, bt.dn_ks)
}

/// QW4-WP1c: the symbol a non-Flash-Next geometry launches for the Flash-Next parent `parent`:
/// a tokenless MoE parent's listed twin (`qw4::MOE_EXTRAS`, WP2a2), a tokenless glue / draft
/// parent's (`qw4::glue_symbol`, WP2a3; refused at a hidden without a body), else the token
/// re-spelling (`QwGeom::resolve_symbol`). Never the parent's body where a twin is owed.
///
/// # Errors
/// The wanted symbol, by name, when the prebuilt set lacks it.
pub fn qw4_symbol(g: &QwGeom, parent: &str, has: impl Fn(&str) -> bool) -> anyhow::Result<String> {
    use saber_kernels::qw4;
    if let Some(x) = qw4::MOE_EXTRAS.iter().find(|x| x.parent == parent) {
        ensure!(
            has(x.symbol),
            "{}: no MoE twin {} (of {parent}) in the prebuilt set",
            g.family.model_type(),
            x.symbol
        );
        return Ok(x.symbol.to_string());
    }
    // QW4-WP6e: FN164's push GEMV (`fn164_far_<cell>` / `fn164_delay`) at the geometry's hidden
    // (`qw4::t8far_symbol`: the `_h2048` twin at 2048; refused by name at a hidden without a body)
    if qw4::wp2d_twins().any(|e| e.plugin == "flashnext_t8far_h2048" && e.parent == parent) {
        let far = qw4::t8far_symbol(parent, g.hidden).with_context(|| {
            format!(
                "{}: FN164's {parent} has no body at hidden {}",
                g.family.model_type(),
                g.hidden
            )
        })?;
        ensure!(
            has(far),
            "{}: no t8far twin {far} (of {parent}) in the prebuilt set",
            g.family.model_type()
        );
        return Ok(far.to_string());
    }
    let glue = qw4::glue_symbol(parent, g.hidden).with_context(|| {
        format!(
            "{}: the glue parent {parent} has no body at hidden {}",
            g.family.model_type(),
            g.hidden
        )
    })?;
    if glue != parent {
        ensure!(
            has(glue),
            "{}: no glue twin {glue} (of {parent}) in the prebuilt set",
            g.family.model_type()
        );
        return Ok(glue.to_string());
    }
    g.resolve_symbol(parent, has)
        .map_err(|e| anyhow::anyhow!("{e}"))
}

/// FN4's static tile bound of a route over `m` tokens at `tm` blocks a tile (`tiles_cap`).
#[must_use]
pub fn moe_tiles_cap(m: u64, tm: u64, eloc: u64) -> u64 {
    let r = m * u64::from(super::boot_geom().top_k);
    let me = eloc.min(r);
    me + r / (16 * tm) + 1 + cdiv(m, 16).div_ceil(tm)
}

/// FN61c: the W8 trunk's output-stride cells (`flashnext_trunk8`).
pub const T8_A8W8_LDC: &str = "fn_t8_a8w8_bs128_ldc";
pub const T8_BGEMM_LDC: &str = "fn_t8_bgemm_m16_ldc";
/// FN61c: launches a W8 layer adds over its bf16 form at a decode step (merged projection: quant +
/// W8 prefix + bf16 suffix = 3 for 1; out / o projection: quant + W8 = 2 for 1).
pub const T8_LAYER_EXTRA: u32 = 3;

/// FN61e: the W8A8 cell by rows (`flashnext_trunk8p`, each element the FN61c parent's arithmetic,
/// byte-gated on card 1 vs the parent -- `tools/gates/fn61e_hold.sh`, LEDGER FN61e): (max rows,
/// symbol, rows a tile, columns a tile, rows-fastest grid). Up to 16 rows the FN61c / dflash cells
/// stay (the bytes and the shipped speed of b1..b16); past the last row the prefill tile. Picked
/// by hold k1 (card 1, 210 W, IC-cold, us): the 32-wide 2-wave tiles lose to 64-wide 4-wave ones
/// at every M, d2w4 <= 32 rows (out m24 20.2 -> 16.8), d4w4 <= 64 (out m64 23.3 -> 20.4, qkvz
/// 42.3 -> 38.5), p4w8 past 64 (qkvz m2048 1,307 -> 752, m8192 5,195 -> 3,048).
pub const T8_TILES: &[(u64, &str, u64, u64, bool)] = &[
    (32, "fn_t8p_a8w8_d2w4_ldc", 32, 64, false),
    (64, "fn_t8p_a8w8_d4w4_ldc", 64, 64, false),
    (u64::MAX, "fn_t8p_a8w8_p4w8_ldc", 64, 128, true),
];
/// FN61e: the bf16 suffix's 64-row tile -- byte-identical but SLOWER than FN61c's 16-row cell at
/// every M measured (k1: idx m2048 149 -> 283 us, ba m24 8.2 -> 16.9): not routed; the suffix
/// stays on `fn_t8_bgemm_m16_ldc` at every form.
#[cfg(test)]
pub const T8_BGEMM_M64: &str = "fn_t8p_bgemm_m64_ldc";

/// FN61e: the W8A8 GEMM's (symbol, grid, threads, takes ldc) at `m` rows.
#[must_use]
pub fn t8_cell(m: u64, n: u64, ldc: u64) -> (&'static str, [u64; 3], u64, bool) {
    if m <= 16 {
        return if ldc != n {
            (T8_A8W8_LDC, [n / 128, 1, 1], 128, true)
        } else {
            (
                "dflash_gemm_a8w8_bs128_m16n128k128",
                [n / 128, 1, 1],
                128,
                false,
            )
        };
    }
    let &(_, sym, bm, bn, mfast) = T8_TILES
        .iter()
        .find(|t| m <= t.0)
        .expect("the last tile takes any rows");
    let grid = if mfast {
        [cdiv(m, bm), n / bn, 1]
    } else {
        [n / bn, cdiv(m, bm), 1]
    };
    (sym, grid, bn / 16 * 32, true)
}

/// The fused decode update's limits (`saber_gfx1201.toml [gdn]`: fused_max_items / fused_max_wg).
pub const FUSED_MAX_ITEMS: u64 = 32;

/// FN86c family 5: the gated norm + act quant arguments the decode update's tail takes (`z` the
/// gate at row stride `zs` elements, `nw` the norm weight, `nrm` / `q8` / `s8` family 1's outputs).
#[derive(Clone, Copy, Debug)]
pub struct F5Tail {
    pub z: u64,
    pub zs: u64,
    pub nw: u64,
    pub nrm: u64,
    pub q8: u64,
    pub s8: u64,
    /// I8-TRUNK-B4: (signs, counter) -- the twin writing the rotated int8 row into q8 / s8.
    pub i8: Option<(u64, u64)>,
}
pub const FUSED_MAX_WG: u64 = 32;

fn cdiv(a: u64, b: u64) -> u64 {
    a.div_ceil(b)
}

impl<'d> Emitter<'d> {
    #[must_use]
    pub fn new(d: &'d Decls, rules: &'d FlashNextRules, dims: Dims, arena: Arena) -> Emitter<'d> {
        Emitter {
            t8_cur: None,
            t8_head: None,
            t8_head_sg: None,
            t8_post: false,
            t8_prefill: false,
            kv8: false,
            kv8_mtp: false,
            kv_i8: false,
            kv_i8_mtp: false,
            kv_mtp_table: 0,
            kv_scale: Vec::new(),
            kv_desc: 0,
            head_bf16_dropped: false,
            d,
            rules,
            dims,
            arena,
            recs: Vec::new(),
            layer: -1,
            capture: false,
            ctl: Ctl::None,
            emitted: 0,
            state_f32: false,
            next_shared: 0,
            tap_layer: -1,
            df2_tap: None,
            df2_tap_rows: 0,
            df2_tap_layers: Vec::new(),
            df2_tap_stream_mean: false,
            df2_added: 0,
            tap_moe: false,
            kv_table: 0,
            kv_ls: 0,
            taps: Vec::new(),
            declc_as_pair: 0,
            conv_l: 3,
            conv_slot: 3,
            qsa: saber_kernels::fn19::QsaMode::default(),
            qsa_sel: None,
            vclass: VerifyClass::default(),
            route_m: None,
            glue_v1: false,
            vclass_layers: [0; 2],
            ar_decode: false,
            mtile_twin: 0,
            moe_train: MoeTrain::default(),
            macaq_back: None,
            macaq_prefill_wc: false,
            macaq_prefill_go: false,
            tqd4_pf_w8: true,
            tqd4_pf_h: true,
            tqd4_pf_i: false,
            moe_sync: 0,
            shared_split: 0,
            glue: None,
            df: None,
            df_saved: 0,
            moe_blocks: [0; 2],
            moe_front_blocks: 0,
            front10_saved: 0,
            pregate: None,
            pregate_launches: 0,
            route_form: moe::RouteForm::default(),
            miss_order: moe::MissOrder::default(),
            miss_ram: (0, 0),
            miss_launches: [0; 4],
            ar_prologue: rules.hc.ar_prologue,
            rp_next: None,
            far_next: None,
            tqd_down_rot_in: 256,
            tqd_has_r512_back: false,
            h512_next: None,
            ar_far: 0,
            ar_far_saved: 0,
            mix_next: None,
            mix_red: None,
            sdma_out_next: None,
            sdma_out_pend: None,
            ar_mix: 0,
            ar_mix_saved: 0,
            ar_rp: [0; 2],
            ar_rp_saved: 0,
            fuse86: rules.hc.fuse86,
            fuse86_n: [[0; 2]; 10],
            fuse86_saved: 0,
            hc_du_saved: 0,
            hc_bf16_emitted: 0,
            hc_bar: 0,
            pf_ar_pipe: false,
            sdma_added: 0,
            i8r_saved: 0,
            f7_pending: None,
            tiles111: rules.hc.tiles111,
            tiles111_n: [[0; 2]; 3],
            pf122_n: [0; 2],
            pf122_dq: [0; 2],
            pf122_added: 0,
            mq3: None,
            mq3_added: 0,
            macaq_fused: 0,
            pf124_n: [0; 2],
            sel128_n: [[0; 2]; 3],
            down131_n: [0; 2],
            down179_n: [0; 2],
            k141_n: [[0; 2]; 3],
            route163_n: [[0; 2]; 2],
            pf124_twins: 0,
            pf124_twin: None,
            lora: None,
            kv_tl_override: None,
            loop_no_rp: false,
            loop_skip_glue_ids: false,
            loop_added: 0,
        }
    }

    /// FN24: the rows whose CELL an op over `m` rows takes (the step's class rows while a target
    /// verify step is emitted in the width-1 class; `m` otherwise).
    #[must_use]
    pub fn rm(&self, m: u64) -> u64 {
        match self.route_m {
            Some((rows, class)) if rows == m => class,
            _ => m,
        }
    }

    /// FN85: the HC symbol this emitter runs for a planned one (FN49b's control strips the `d`).
    #[must_use]
    pub fn hc_route(&self, sym: &str) -> String {
        if self.route_form == moe::RouteForm::Shipped {
            hc_dpp_control(sym)
        } else {
            sym.to_owned()
        }
    }

    /// FN24: the class rows of a TARGET step at `cc`: a decode step of `m / w` sequences at width
    /// `w >= 2` runs SPEC 0's `m / w` in the width-1 class; everything else (a prefill chunk,
    /// SPEC 0, the `Wide` control) its own `m`.
    #[must_use]
    pub fn class_rows(&self, cc: &ChunkConsts) -> u32 {
        if cc.decode && cc.w > 1 && self.vclass == VerifyClass::Width1 {
            cc.m / cc.w
        } else {
            cc.m
        }
    }

    /// Max decode/verify rows served by the single-window fused TP=2 `rot_in = 512` back-half
    /// (`16 * 8 = 128` routes <= `2,048` padded rows = `1 MiB` `H512_CHUNK_BYTES`).
    pub const R512_FUSED_MAX_ROWS: u32 = 16;

    /// Effective MoE train for a target step of `m` rows -- the single predicate shared by
    /// `emit_layer` and `declared_form_qsa` so launch accounting always matches emitted ops.
    #[must_use]
    pub fn effective_moe_train(&self, m: u32) -> MoeTrain {
        if self.dims.xtq
            && self.tqd_down_rot_in != 256
            && self.dims.x_inter() != 512
            && !(self.dims.h == 2560 && self.dims.x_inter() == 640)
            && !(self.tqd_down_rot_in == 512
                && self.tqd_has_r512_back
                && m <= Self::R512_FUSED_MAX_ROWS)
        {
            MoeTrain::Legacy
        } else {
            self.moe_train
        }
    }

    /// FN68: an attention / gather symbol at this emitter's page dtype (`_bf16kv` -> `_fp8kv`
    /// under `--fn-kv-dtype fp8`; the twin is named, never a fallback: a missing one refuses).
    #[must_use]
    pub fn kv_sym(&self, sym: &str) -> String {
        if self.kv_i8_here() {
            sym.replace("_bf16kv", "_i8kv").replace("_fp8kv", "_i8kv")
        } else if self.kv8_here() {
            sym.replace("_bf16kv", "_fp8kv")
        } else {
            sym.to_string()
        }
    }

    /// FN68b: the append's (K, V) scale at the layer being emitted (1.0 = FN68's law).
    #[must_use]
    pub fn kv_append_scales(&self) -> (f32, f32) {
        usize::try_from(self.layer)
            .ok()
            .and_then(|l| self.kv_scale.get(l).copied())
            .unwrap_or((1.0, 1.0))
    }

    /// FN68b: the attention's (k_descale, v_descale) pointers at the layer being emitted for a
    /// launch indexing `entries` = `num_seqs * kv_heads` descale slots (null under bf16 or FN68's
    /// unit law: the kernels then read 1.0).
    pub fn kv_desc_ptrs(&self, entries: u64) -> anyhow::Result<(u64, u64)> {
        use super::kvscale::{KvScales, DESC_N, TABLE_LAYERS};
        if !self.kv8_here() || self.kv_desc == 0 {
            return Ok((0, 0));
        }
        let l = usize::try_from(self.layer)
            .ok()
            .filter(|&l| l < TABLE_LAYERS)
            .ok_or_else(|| anyhow::anyhow!("kv descale: layer {}", self.layer))?;
        ensure!(
            entries as usize <= DESC_N,
            "kv descale: {entries} sequence entries past the table's {DESC_N}"
        );
        Ok((
            self.kv_desc + KvScales::table_off(l, 0),
            self.kv_desc + KvScales::table_off(l, 1),
        ))
    }

    /// FN68d: the pages of the layer being emitted are e4m3 (`kv8`; the MTP layer, 48, by
    /// `kv8_mtp`).
    #[must_use]
    pub fn kv8_here(&self) -> bool {
        if self.layer == super::plan::geo_layers() as i32 {
            self.kv8_mtp
        } else {
            self.kv8
        }
    }

    /// Online per-64-dim symmetric INT8 pages at the layer being emitted.
    #[must_use]
    pub fn kv_i8_here(&self) -> bool {
        if self.layer == super::plan::geo_layers() as i32 {
            self.kv_i8_mtp
        } else {
            self.kv_i8
        }
    }

    /// FN68: bytes of one K/V element at this emitter's page dtype.
    #[must_use]
    pub fn kv_eb(&self) -> u64 {
        if self.kv8_here() || self.kv_i8_here() {
            1
        } else {
            2
        }
    }

    /// Distance in page elements between two KV heads (and between physical pages per head):
    /// 8,192 elements for bf16/fp8, 8,704 bytes for inline-scaled INT8 (`17 x 512 B`).
    #[must_use]
    pub fn kv_head_stride_elems(&self) -> u64 {
        if self.kv_i8_here() {
            8704
        } else {
            16 * 512
        }
    }

    /// Bytes of one 16-token KV page of one head at this layer's dtype.
    #[must_use]
    pub fn kv_page_bytes(&self) -> u64 {
        if self.kv_i8_here() {
            8704
        } else {
            16 * 512 * self.kv_eb()
        }
    }

    /// FN19's step law (`saber_kernels::fn19::sparse_step`) for this emitter's `--fn-qsa` at `cc`.
    #[must_use]
    pub fn qsa_sparse(&self, cc: &ChunkConsts) -> bool {
        if !cc.decode && cc.b > 1 && cc.seq_slots != 0 {
            return saber_kernels::fn19::sparse_step(self.qsa, false, 0, cc.max_ctx, cc.max_ctx);
        }
        saber_kernels::fn19::sparse_step(self.qsa, cc.decode, cc.p0, cc.m, cc.max_ctx)
            && !(cc.decode && cc.qsa_short)
    }

    /// FN45b2: this QSA layer's K/V bindings `(block table, append slots, per-row table, its
    /// stride)`: the tier's per-layer tables, or the step's own (the flat pools).
    fn kv_binds(&self, cc: &ChunkConsts, m: u64) -> anyhow::Result<(u64, u64, u64, u64)> {
        if self.kv_table == 0 {
            ensure!(cc.kslot == 0, "a tier step table on a flat-pools boot");
            return Ok((cc.bt, cc.slot, cc.bt_rows, u64::from(cc.nb)));
        }
        ensure!(
            cc.kslot != 0,
            "the tiered KV is on but the step carries no per-layer tables (layer {})",
            self.layer
        );
        let tl = u64::from(match self.kv_tl_override {
            Some(tl) => tl,
            None => super::kvwire::tier_layer(self.layer)
                .with_context(|| format!("layer {} is not a QSA layer", self.layer))?,
        });
        let kb = u64::from(super::kvwire::KBTR);
        // FN68d: the MTP layer in its own one-layer tier reads ITS table (layer 0 of it); the
        // step constants' append slots / per-row tables keep the 13-layer layout (row 12)
        let table = if self.layer == super::plan::geo_layers() as i32 && self.kv_mtp_table != 0 {
            self.kv_mtp_table + cc.kv_row0
        } else {
            self.kv_table + tl * self.kv_ls + cc.kv_row0
        };
        Ok((
            table,
            cc.kslot + tl * m * 8,
            if cc.kbtr == 0 {
                0
            } else {
                cc.kbtr + tl * m * kb * 4
            },
            kb,
        ))
    }

    pub(super) fn run(
        &mut self,
        sym: &str,
        grid: [u64; 3],
        block: u64,
        args: Vec<Arg>,
        group: Group,
    ) -> anyhow::Result<()> {
        // Resolve state width before geometry and ABI lookup. This also covers the
        // worker's multi-layer tree commit, which bypasses gdn_decode.
        let state_sym;
        let sym = if self.state_f32 && sym.contains("_gdn_") && sym.contains("_f16s_") {
            state_sym = gdn_f32_symbol(sym);
            state_sym.as_str()
        } else {
            sym
        };
        // QW4-WP1c: a shape-specialised symbol at the boot geometry (`QwGeom::resolve_symbol`):
        // the parent itself on Flash-Next; elsewhere its twin, refused BY NAME when the prebuilt
        // set lacks it -- never the parent's body
        let g = super::boot_geom();
        let twin;
        let sym = if g.is_flashnext_shape() {
            sym
        } else {
            twin = qw4_symbol(g, sym, |s| self.d.get(s).is_ok())?;
            twin.as_str()
        };
        let (plugin, _) = self.d.get(sym)?;
        let img = self.d.pack(sym, &args)?;
        self.recs.push(Rec {
            plugin,
            sym: sym.to_string(),
            grid: [grid[0] as u32, grid[1] as u32, grid[2] as u32],
            block: block as u32,
            args: img,
            group,
            layer: self.layer,
            capture: self.capture,
            shared: std::mem::take(&mut self.next_shared),
            aux: None,
        });
        if !self.capture {
            self.emitted += 1;
        }
        Ok(())
    }

    fn s(&mut self, bytes: u64) -> anyhow::Result<u64> {
        self.arena.take(bytes, Seed::None)
    }
    fn z(&mut self, bytes: u64) -> anyhow::Result<u64> {
        if let Some(g) = self.glue.as_mut().filter(|g| g.on) {
            // FN120e: None = the run spilled -> the arena's per-layer fills (`off`'s law)
            if let Some(a) = g.take(bytes, false)? {
                return Ok(a);
            }
        }
        self.arena.take(bytes, Seed::Zero)
    }
    /// The all-ones seed law (`row_tok`'s -1), routed like [`Self::z`].
    fn o(&mut self, bytes: u64) -> anyhow::Result<u64> {
        if let Some(g) = self.glue.as_mut().filter(|g| g.on) {
            if let Some(a) = g.take(bytes, true)? {
                return Ok(a);
            }
        }
        self.arena.take(bytes, Seed::Ones)
    }
    /// FN120b (`--fn-glue fold`): this TARGET layer's route ids at their route-id-log offset
    /// inside the run's seed region (layer `l` at `l x m x 40`, the log's own layout), so ONE
    /// copy a run replaces the per-layer copy; None = the ids are an ordinary zero seed.
    fn glue_ids(&mut self, bytes: u64) -> Option<u64> {
        if self.loop_skip_glue_ids {
            return None;
        }
        let l = u64::try_from(self.layer).ok()?;
        let g = self.glue.as_ref().filter(|g| g.on && g.ids_stride > 0)?;
        (l < u64::from(super::plan::geo_layers()) && bytes == g.ids_stride)
            .then(|| g.zero.base + l * g.ids_stride)
    }

    /// FN120c (`--fn-dataflow gdn`): fold the records emitted since `r0` -- when they are exactly
    /// the b1 verify GDN tail (`fn86_t8_q8w8_sfx_ldc` -> `fn86_gdn_fused_update_nq8_fc_*` ->
    /// `fn111_t8_a8w8_n64_ldc`, no capture-only launch, no dynamic LDS) -- into ONE persistent
    /// launch over a host-built table: each body's virtual blocks are tasks, a stage waits for
    /// the whole previous stage (striped counters), the kernarg images are the train's own bytes.
    /// Anything else keeps the train (counted).
    fn df_fold(&mut self, r0: usize) -> anyhow::Result<()> {
        if !self.df.as_ref().is_some_and(|d| d.armed) {
            return Ok(());
        }
        let tail = &self.recs[r0..];
        let kinds: Vec<Option<(u32, u32)>> = tail.iter().map(|r| df120_kind(&r.sym)).collect();
        let fits = tail.len() == 3
            && kinds
                .iter()
                .zip(1u32..)
                .all(|(k, want)| k.is_some_and(|(kd, _)| kd == want))
            && tail
                .iter()
                .zip(&kinds)
                .all(|(r, k)| !r.capture && r.shared == 0 && k.is_some_and(|(_, t)| t == r.block))
            && u64::from(tail[1].grid[0]) <= DF120_GRID
            && tail[1].grid[1] == 1
            && tail[1].grid[2] == 1;
        let df = self.df.as_mut().context("FN120c: the tables")?;
        if !fits {
            df.sites[1] += 1;
            return Ok(());
        }
        for r in tail {
            df120_abi(self.d, &r.sym)?;
        }
        // the site: stages at 256, images from 384 (8-aligned), tasks after (16-aligned)
        let mut site = vec![0u8; DF120_SITE_BYTES as usize];
        let mut img = DF120_IMGS_AT;
        let mut counts = Vec::with_capacity(3);
        for (s, (r, k)) in tail.iter().zip(&kinds).enumerate() {
            let (kind, thr) = k.context("FN120c: a kind")?;
            img = img.div_ceil(8) * 8;
            ensure!(
                img + r.args.len() <= DF120_SITE_BYTES as usize,
                "FN120c: the site's images overflow"
            );
            site[img..img + r.args.len()].copy_from_slice(&r.args);
            let words = [
                kind,
                thr,
                r.grid[0],
                r.grid[1],
                r.grid[2],
                (img - DF120_IMGS_AT) as u32,
                0,
                0,
            ];
            let at = DF120_STAGES_AT + s * 32;
            for (j, w) in words.iter().enumerate() {
                site[at + j * 4..at + j * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            img += r.args.len();
            counts.push(r.grid.iter().map(|&g| u64::from(g)).product::<u64>());
        }
        let tasks_at = img.div_ceil(16) * 16;
        let mut t = tasks_at;
        for (s, &n) in counts.iter().enumerate() {
            let (dep, need) = if s == 0 || df.nodep {
                (u32::MAX, 0u32)
            } else {
                (s as u32 - 1, counts[s - 1] as u32)
            };
            for vb in 0..n as u32 {
                ensure!(
                    t + 16 <= DF120_SITE_BYTES as usize,
                    "FN120c: the site's tasks overflow"
                );
                for (j, w) in [s as u32, vb, dep, need].iter().enumerate() {
                    site[t + j * 4..t + j * 4 + 4].copy_from_slice(&w.to_le_bytes());
                }
                t += 16;
            }
        }
        let ntasks: u64 = counts.iter().sum();
        let a = df.site(site)?;
        df.sites[0] += 1;
        self.recs.truncate(r0);
        self.emitted -= 3;
        self.df_saved += 2;
        self.run(
            DF120_KERNEL,
            [DF120_GRID, 1, 1],
            256,
            vec![
                Arg::P(a + DF120_STAGES_AT as u64),
                Arg::P(a + tasks_at as u64),
                Arg::I(ntasks as i32),
                Arg::P(a + DF120_IMGS_AT as u64),
                Arg::P(a),
                Arg::I(3),
                Arg::L(DF120_TIMEOUT_TICKS),
            ],
            Group::Core,
        )
    }

    /// Launches of the forward emitted so far (capture excluded).
    #[must_use]
    pub fn forward_launches(&self) -> u32 {
        self.emitted
    }

    /// FN47b: one capture router GEMM (`w` on the `[m, H]` bf16 stream `a` into `c`), counted as
    /// a capture launch, not a forward one.
    fn pregate_gemm(&mut self, a: u64, w: u64, c: u64, m: u64) -> anyhow::Result<()> {
        let geo_h = self.dims.h;
        let n0 = self.emitted;
        let e = u64::from(self.dims.experts);
        self.gemm("moe.router", a, w, c, m, e, geo_h, Group::Moe)?;
        let d = self.emitted - n0;
        self.emitted = n0;
        self.pregate_launches += u64::from(d);
        Ok(())
    }

    // ------------------------------------------------------------------------ bf16 GEMM
    /// `C[m, n] = A[m, k] . W[n, k]^T` on FN5's route for `shape`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &mut self,
        shape: &str,
        a: u64,
        w: u64,
        c: u64,
        m: u64,
        n: u64,
        k: u64,
        g: Group,
    ) -> anyhow::Result<()> {
        // FN24: the CELL is the class rows' (== m unless a width-1-class verify step); the launch
        // (grid, partials) is m's -- every bf16 GEMM symbol tiles any M (`band_rows`)
        let (l, sp) = self
            .rules
            .bgemm_route(shape, self.rm(m) as u32, n as u32)
            .with_context(|| format!("bgemm {shape} m {m} n {n}"))?;
        // the class cell's symbol at m rows (the m16 tile's row-slice twin above 16 rows)
        let sym = saber_kernels::flashnext::class_symbol_at(&l.symbol, m as u32);
        if sym != l.symbol {
            self.mtile_twin += 1;
        }
        self.gemm_sym(sym, a, w, c, m, n, k, u64::from(sp), g)
    }

    /// FN33: `shape`'s bf16 GEMM CELL at `class_m` rows (its N = `full_n`, a rules shape), launched
    /// at `m` rows x `n` columns -- the drafter's exact rerank runs the head's own symbol on the
    /// candidates' gathered rows: every routed bf16 symbol walks one output element's K in the same
    /// ascending steps into one accumulator whatever M, N or the column (split 1 at every head
    /// band; asserted), so a candidate's score is the full head's logit bit for bit. Returns the
    /// symbol.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_cell_at(
        &mut self,
        shape: &str,
        class_m: u64,
        full_n: u64,
        a: u64,
        w: u64,
        c: u64,
        m: u64,
        n: u64,
        k: u64,
        g: Group,
    ) -> anyhow::Result<String> {
        let (l, sp) = self
            .rules
            .bgemm_route(shape, self.rm(class_m) as u32, full_n as u32)
            .with_context(|| format!("bgemm {shape} m {class_m} n {full_n}"))?;
        ensure!(
            sp == 1,
            "the rerank needs a one-split head cell ({shape} m {class_m}: {sp})"
        );
        let sym = saber_kernels::flashnext::class_symbol_at(&l.symbol, m as u32).to_string();
        self.gemm_sym(&sym, a, w, c, m, n, k, 1, g)?;
        Ok(sym)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_sym(
        &mut self,
        sym: &str,
        a: u64,
        w: u64,
        c: u64,
        m: u64,
        n: u64,
        k: u64,
        sp: u64,
        g: Group,
    ) -> anyhow::Result<()> {
        let (rows, cols, thr) =
            saber_kernels::flashnext::band_rows(sym).with_context(|| sym.to_string())?;
        let grid = [cdiv(n, u64::from(cols)), cdiv(m, u64::from(rows)), 1];
        let mi = |x: u64| Arg::I(x as i32);
        if sym.starts_with("fn_bgemm_sk_") {
            // FN141 (`--fn-k141 router`): the router's 80-step slices on the 16-step ring
            // (same arguments, grid, partials and counters)
            let sym = if saber_kernels::flashnext::k141::router_takes(sym, n, k, sp)
                && self.k141_site(saber_kernels::flashnext::k141::ROUTER)
            {
                saber_kernels::flashnext::k141::ROUTER_SYM
            } else {
                sym
            };
            let (part, cnt) = if sp > 1 {
                (self.s(sp * m * n * 4)?, self.z(grid[0] * grid[1] * 4)?)
            } else {
                (0, 0)
            };
            self.run(
                sym,
                [grid[0], grid[1], sp],
                u64::from(thr),
                vec![
                    Arg::P(a),
                    Arg::P(w),
                    Arg::P(part),
                    Arg::P(cnt),
                    Arg::P(c),
                    mi(m),
                    mi(n),
                    mi(k),
                ],
                g,
            )
        } else {
            self.run(
                sym,
                grid,
                u64::from(thr),
                vec![Arg::P(a), Arg::P(w), Arg::P(c), mi(m), mi(n), mi(k)],
                g,
            )
        }
    }

    // ------------------------------------------------------------------------ FN61c W8 trunk
    /// FN61c: `C[m, n] (row stride ldc) = A[m, k] . W8[n, k]^T` at fp8 W8A8 -- the per-128
    /// activation quant (`dflash_act_quant_g128`) then the drafter's block-scale GEMM
    /// (`dflash_gemm_a8w8_bs128_*`, unchanged) when `ldc == n`, its output-stride twin
    /// (`fn_t8_a8w8_bs128_ldc`) otherwise. Every output row's bytes depend on its own row only (the
    /// quant is per row, the GEMM's k walk is fixed): no class, no split. 2 launches.
    #[allow(clippy::too_many_arguments)]
    pub fn w8_gemm(
        &mut self,
        a: u64,
        w: u64,
        ws: u64,
        c: u64,
        m: u64,
        n: u64,
        k: u64,
        ldc: u64,
        g: Group,
    ) -> anyhow::Result<()> {
        use saber_kernels::fn50;
        ensure!(
            n % 128 == 0 && k % 128 == 0,
            "W8 GEMM {m} x {n} x {k}: 128 tiles"
        );
        let (q, s) = (self.s(m * k)?, self.s(m * (k / 128) * 4)?);
        self.run(
            fn50::ACT_QUANT_SYMBOL,
            [fn50::act_quant_blocks(m, k), 1, 1],
            fn50::ACT_QUANT_THREADS,
            vec![
                Arg::P(a),
                Arg::P(q),
                Arg::P(s),
                Arg::I(m as i32),
                Arg::I(k as i32),
            ],
            g,
        )?;
        self.w8_gemm_q(q, s, w, ws, c, m, n, k, ldc, g)
    }

    /// I8-TRUNK-B2: the rotated int8 trunk GEMM -- `a` (bf16 [m, k], unrotated) x signs ->
    /// FWHT-2048 -> int8 1 x 128 (`fn_i8r_rot_q8_g2048`, its own launch this round), then the iu8
    /// GEMM on the overlay's int8 rows (BN 64 at N <= 2,048, else BN 128). 2 launches.
    #[allow(clippy::too_many_arguments)]
    pub fn i8r_gemm(
        &mut self,
        a: u64,
        w: u64,
        ws: u64,
        sg: u64,
        c: u64,
        m: u64,
        n: u64,
        k: u64,
        ldc: u64,
        g: Group,
    ) -> anyhow::Result<()> {
        ensure!(
            sg != 0 && k % 2048 == 0 && n % 64 == 0,
            "i8r GEMM {m} x {n} x {k}: signs + K in 2,048 blocks + N in 64 tiles"
        );
        let (q, s) = (self.s(m * k)?, self.s(m * (k / 128) * 4)?);
        let mi = |x: u64| Arg::I(x as i32);
        self.run(
            self.i8r_sym(I8R_ROT_Q8, I8R_ROT_Q8_B128),
            [k / 2048, m, 1],
            256,
            vec![
                Arg::P(a),
                Arg::P(sg),
                Arg::P(q),
                Arg::P(s),
                Arg::P(0),
                mi(k),
            ],
            g,
        )?;
        self.i8r_gemm_q(q, s, w, ws, c, m, n, k, ldc, g)
    }

    #[allow(clippy::too_many_arguments)]
    fn i8r_gemm_q_sdma_out(
        &mut self,
        q: u64,
        s: u64,
        w: u64,
        ws: u64,
        out: u64,
        m: u64,
        k: u64,
    ) -> anyhow::Result<()> {
        let geo_h = self.dims.h;
        let Some(mut plan) = self.sdma_out_next.take() else {
            return self.i8r_gemm_q(q, s, w, ws, out, m, geo_h, k, geo_h, Group::Proj);
        };
        plan.pend.out_base = self.s(plan.my_m * geo_h * 2)?;
        if plan.pull {
            if plan.prev_seq > 0 {
                self.push_aux(RecAux::WaitValGte {
                    on_ar: false,
                    word: plan.s_flags + (super::dev::SDMA_FLAG0 + 8) * 4,
                    value: plan.prev_seq,
                });
            }
            if plan.seq > 1 {
                self.push_aux(RecAux::WaitValGte {
                    on_ar: true,
                    word: plan.s_flags + (super::dev::SDMA_FLAG0 + 24) * 4,
                    value: plan.seq - 1,
                });
            }
            // Phase A (Track A1 + A2 Pull): compute PEER's slices first, pack into fine-grained
            // s_scr_slot, CP-signal peer's ar_stream, and enqueue zero-CU ar_stream pull for MY slices.
            for slice_k in 0..plan.k_slices {
                let row0 = slice_k * plan.sm_peer;
                let sm_k = if slice_k + 1 == plan.k_slices {
                    plan.peer_m - row0
                } else {
                    plan.sm_peer
                };
                let abs_row0 = plan.peer_row0 + row0;
                let in_k = out + abs_row0 * geo_h * 2;
                self.i8r_gemm_q(
                    q + abs_row0 * k,
                    s + abs_row0 * (k / 128) * 4,
                    w,
                    ws,
                    in_k,
                    sm_k,
                    geo_h,
                    k,
                    geo_h,
                    Group::Proj,
                )?;
                let sym_bytes_k = sm_k * 1536;
                let byte_off_k = row0 * plan.pend.format.row_bytes();
                let send_k = plan.s_scr_slot + byte_off_k;
                let nb = sm_k.min(64);
                self.run_pub(
                    plan.pend.format.pack(),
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
                self.push_aux(RecAux::WriteVal32 {
                    on_ar: false,
                    word: plan.p_flags + (super::dev::SDMA_FLAG0 + slice_k) * 4,
                    value: plan.seq,
                });
                // Zero-CU pull of MY slice `slice_k` on independent ar_stream.
                let my_row0_k = slice_k * plan.sm_my;
                let my_sm_k = if slice_k + 1 == plan.k_slices {
                    plan.my_m - my_row0_k
                } else {
                    plan.sm_my
                };
                let my_off_k = my_row0_k * plan.pend.format.row_bytes();
                self.push_aux(RecAux::WaitValGte {
                    on_ar: true,
                    word: plan.s_flags + (super::dev::SDMA_FLAG0 + slice_k) * 4,
                    value: plan.seq,
                });
                self.push_aux(RecAux::SdmaCopy {
                    dst: plan.s_loc + my_off_k,
                    src: plan.p_scr_slot + my_off_k,
                    bytes: my_sm_k * plan.pend.format.row_bytes(),
                });
                self.push_aux(RecAux::WriteVal32 {
                    on_ar: true,
                    word: plan.s_flags + (super::dev::SDMA_FLAG0 + 16 + slice_k) * 4,
                    value: plan.seq,
                });
            }
            self.push_aux(RecAux::WriteVal32 {
                on_ar: true,
                word: plan.p_flags + (super::dev::SDMA_FLAG0 + 8) * 4,
                value: plan.seq,
            });
            if plan.prev_seq > 0 && plan.prev_sp {
                self.push_aux(RecAux::WaitValGte {
                    on_ar: true,
                    word: plan.s_flags + (super::dev::SP_FLAG0 + 8) * 4,
                    value: plan.prev_seq,
                });
            }
        } else {
            if plan.seq > 1 {
                self.push_aux(RecAux::WaitValGte {
                    on_ar: false,
                    word: plan.s_flags + (super::dev::SDMA_FLAG0 + 24) * 4,
                    value: plan.seq - 1,
                });
            }
            // Phase A: compute PEER's out_proj/o_proj slices FIRST, packing & pushing each slice on
            // ar_stream immediately so Slice 0..K-1's PCIe SDMA overlaps remaining peer + own GEMM.
            for slice_k in 0..plan.k_slices {
                let row0 = slice_k * plan.sm_peer;
                let sm_k = if slice_k + 1 == plan.k_slices {
                    plan.peer_m - row0
                } else {
                    plan.sm_peer
                };
                let abs_row0 = plan.peer_row0 + row0;
                let in_k = out + abs_row0 * geo_h * 2;
                self.i8r_gemm_q(
                    q + abs_row0 * k,
                    s + abs_row0 * (k / 128) * 4,
                    w,
                    ws,
                    in_k,
                    sm_k,
                    geo_h,
                    k,
                    geo_h,
                    Group::Proj,
                )?;
                let sym_bytes_k = sm_k * 1536;
                let slice_bytes_k = sm_k * plan.pend.format.row_bytes();
                let byte_off_k = row0 * plan.pend.format.row_bytes();
                let loc_k = plan.s_loc + byte_off_k;
                let dst_k = plan.p_scr_slot + byte_off_k;
                let nb = sm_k.min(64);
                self.run_pub(
                    plan.pend.format.pack(),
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
                let pack_word = plan.s_flags + (super::dev::SDMA_FLAG0 + 16 + slice_k) * 4;
                self.push_aux(RecAux::WriteVal32 {
                    on_ar: false,
                    word: pack_word,
                    value: plan.seq,
                });
                self.push_aux(RecAux::WaitValGte {
                    on_ar: true,
                    word: pack_word,
                    value: plan.seq,
                });
                if slice_k == 0 && plan.prev_seq > 0 {
                    for pk in 0..u64::from(plan.prev_slices) {
                        self.push_aux(RecAux::WaitValGte {
                            on_ar: true,
                            word: plan.s_flags + (super::dev::SDMA_FLAG0 + 8 + pk) * 4,
                            value: plan.prev_seq,
                        });
                    }
                    if plan.prev_sp {
                        self.push_aux(RecAux::WaitValGte {
                            on_ar: true,
                            word: plan.s_flags + (super::dev::SP_FLAG0 + 8) * 4,
                            value: plan.prev_seq,
                        });
                    }
                }
                self.push_aux(RecAux::SdmaCopy {
                    dst: dst_k,
                    src: loc_k,
                    bytes: slice_bytes_k,
                });
                self.run_pub_ar(
                    "qw4_ar_sdma_signal",
                    [1, 1, 1],
                    64,
                    vec![
                        Arg::P(plan.p_flags + (super::dev::SDMA_FLAG0 + slice_k) * 4),
                        Arg::I(plan.seq as i32),
                    ],
                    Group::Ar,
                )?;
            }
            self.push_aux(RecAux::WriteVal32 {
                on_ar: true,
                word: plan.s_flags + (super::dev::SDMA_FLAG0 + 24) * 4,
                value: plan.seq,
            });
        }
        // Phase B: compute OWN half of out_proj/o_proj + local WHT6 pack into loc_self while
        // ar_stream finishes transferring slices over PCIe.
        self.i8r_gemm_q(
            q + plan.my_row0 * k,
            s + plan.my_row0 * (k / 128) * 4,
            w,
            ws,
            out + plan.my_row0 * geo_h * 2,
            plan.my_m,
            geo_h,
            k,
            geo_h,
            Group::Proj,
        )?;
        let loc_self = plan.s_loc + plan.rs_bytes_max;
        for slice_k in 0..plan.k_slices {
            let row0 = slice_k * plan.sm_my;
            let sm_k = if slice_k + 1 == plan.k_slices {
                plan.my_m - row0
            } else {
                plan.sm_my
            };
            let sym_bytes_k = sm_k * 1536;
            let byte_off_k = row0 * plan.pend.format.row_bytes();
            let in_k = out + (plan.my_row0 + row0) * geo_h * 2;
            let nb = sm_k.min(64);
            self.run_pub(
                plan.pend.format.pack(),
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
        self.sdma_added += if plan.pull {
            3 * plan.k_slices as i32 - 1
        } else {
            4 * plan.k_slices as i32 - 1
        };
        self.sdma_out_pend = Some(plan.pend);
        Ok(())
    }

    /// QW4-W2: rotated int8 trunk GEMM on pre-rotated/quantized int8 activations `(q, s)`.
    /// Routes multi-row decode (17..=64) and prefill (> 64) to `flashnext_trunk8ip` multi-row tiles
    /// (`BM=64, BN=128`, 8 waves, rows-fastest for L2 weight reuse) — bit-exact to `fn_t8i_a8w8_bs128_ldc`.
    #[allow(clippy::too_many_arguments)]
    pub fn i8r_gemm_q(
        &mut self,
        q: u64,
        s: u64,
        w: u64,
        ws: u64,
        c: u64,
        m: u64,
        n: u64,
        k: u64,
        ldc: u64,
        g: Group,
    ) -> anyhow::Result<()> {
        let mi = |x: u64| Arg::I(x as i32);
        let args = vec![
            Arg::P(q),
            Arg::P(w),
            Arg::P(s),
            Arg::P(ws),
            Arg::P(c),
            mi(m),
            mi(n),
            mi(k),
            mi(ldc),
        ];
        if m > 64 {
            if n % 256 == 0 {
                return self.run(
                    "fn_t8ip_a8w8_p4w8n2_ldc",
                    [cdiv(m, 64), n / 256, 1],
                    256,
                    args,
                    g,
                );
            }
            if n % 128 == 0 {
                return self.run(
                    "fn_t8ip_a8w8_p4w8_ldc",
                    [cdiv(m, 64), n / 128, 1],
                    256,
                    args,
                    g,
                );
            }
            return self.run(
                "fn_t8ip_a8w8_p4w4_ldc",
                [cdiv(m, 64), n / 64, 1],
                128,
                args,
                g,
            );
        }
        if m > 32 {
            return self.run("fn_t8ip_a8w8_d4w4_ldc", [n / 64, 1, 1], 128, args, g);
        }
        if m > 16 {
            return self.run("fn_t8ip_a8w8_d2w4_ldc", [n / 64, 1, 1], 128, args, g);
        }
        let (sym, bn) = if n <= 2048 || n % 128 != 0 {
            (I8R_GEMM_N64, 64)
        } else {
            (I8R_GEMM_N128, 128)
        };
        self.run(sym, [n / bn, cdiv(m, 16), 1], 128, args, g)
    }

    /// I8-TRUNK-B6: the rq8 cells' rotation token (`rq8w8` had_2048, `rq8bw8` had_128 block).
    #[must_use]
    pub fn i8r_rq(&self) -> &'static str {
        if self.rules.hc.i8r_b128 {
            "rq8bw8"
        } else {
            "rq8w8"
        }
    }

    /// I8-TRUNK-B6: `b128` when the had_128 block twins serve, else `h2048` (the B2..B5 symbol).
    #[must_use]
    pub fn i8r_sym(&self, h2048: &'static str, b128: &'static str) -> &'static str {
        if self.rules.hc.i8r_b128 {
            b128
        } else {
            h2048
        }
    }

    /// I8-TRUNK-B3: whether the rotation-in-the-consumer cells serve an `m x n x k` trunk GEMM.
    #[must_use]
    pub fn i8r_fuses(m: u64, n: u64, k: u64) -> bool {
        (1..=I8R_FUSE_MAX_ROWS).contains(&m) && k == 2048 && n % 64 == 0
    }

    /// Plain rotated-int8 out / o projection (`p8w8_n64` / `mt2` / `mt4`) supports up to 64 rows.
    #[must_use]
    pub fn i8r_p_fuses(m: u64, n: u64, k: u64) -> bool {
        (1..=I8R_P_MAX_ROWS).contains(&m) && k == 2048 && n % 64 == 0
    }

    /// I8-TRUNK-B3/B6 / QW4-W2: family 1 / 5 / 7's producer sites run under i8r for ANY row count
    /// under `had128` (`i8r_b128`, counter-free per-128 block rotation) and up to 16 rows for `had2048`.
    #[must_use]
    pub fn i8r_f1_ok(&self, m: u64) -> bool {
        !self.rules.hc.i8r || self.rules.hc.i8r_b128 || m <= I8R_FUSE_MAX_ROWS
    }

    /// I8-TRUNK-B3: the rotated int8 out / o projection of the UNROTATED bf16 row `a` -- at <= 16
    /// rows ONE launch (`fn111i_t8_rq8w8_n64_m<MR>_ldc`, or FN164's push twin
    /// `fn164i_far_rq8w8_n64_m<MR>_h2048` when the layer's mixer-out reduce rides it), else B2's
    /// rotation + GEMM. `count`: the site is off family 1 (the declared chain's quant launch is
    /// the one this removes).
    #[allow(clippy::too_many_arguments)]
    pub fn i8r_out(
        &mut self,
        a: u64,
        t: &T8W,
        c: u64,
        m: u64,
        n: u64,
        k: u64,
        count: bool,
    ) -> anyhow::Result<()> {
        let geo_h = self.dims.h;
        if !Self::i8r_fuses(m, n, k) {
            if Self::i8r_p_fuses(m, n, k) && n == geo_h && self.mix_next.is_some() {
                let (q, s) = (self.s(m * k)?, self.s(m * (k / 128) * 4)?);
                let mi = |x: u64| Arg::I(x as i32);
                self.run(
                    self.i8r_sym(I8R_ROT_Q8, I8R_ROT_Q8_B128),
                    [k / 2048, m, 1],
                    256,
                    vec![
                        Arg::P(a),
                        Arg::P(t.sgo),
                        Arg::P(q),
                        Arg::P(s),
                        Arg::P(0),
                        mi(k),
                    ],
                    Group::Proj,
                )?;
                return self.i8r_out_p(q, s, t, c, m, n, k);
            }
            ensure!(
                self.mix_next.is_none(),
                "I8-TRUNK-B3: the mixer-out push at {m} x {n} x {k} has no rotated twin"
            );
            return self.i8r_gemm(a, t.wo, t.so, t.sgo, c, m, n, k, n, Group::Proj);
        }
        let mi = |x: u64| Arg::I(x as i32);
        let mut args = vec![
            Arg::P(a),
            Arg::P(t.sgo),
            Arg::P(t.wo),
            Arg::P(t.so),
            Arg::P(c),
            mi(m),
            mi(n),
            mi(k),
            mi(n),
        ];
        let mr = i8r_mr(m);
        let sym = if n == geo_h && self.mix_next.is_some() {
            ensure!(
                geo_h == 2048,
                "I8-TRUNK-B3: the push twin is built at H 2,048"
            );
            let ch = self.mix_next.take().context("FN164: the channel")?;
            let red = self.s(m * geo_h * 2)?;
            args.push(Arg::Blob(ch.blob(red)));
            self.mix_red = Some(red);
            self.ar_mix += 1;
            format!("fn164i_far_{}_n64_m{mr}_h2048", self.i8r_rq())
        } else {
            format!("fn111i_t8_{}_n64_m{mr}_ldc", self.i8r_rq())
        };
        if count {
            self.i8r_saved += 1;
        }
        self.run(&sym, [n / 64, cdiv(m, 16), 1], 128, args, Group::Proj)
    }

    /// I8-TRUNK-B4: the rotated int8 out / o projection of a producer twin's rotated int8 row
    /// (`q` codes `m x k`, `qs` f32 1 x 128 scales) -- ONE launch, no rotation in the GEMM
    /// (`fn111i_t8_p8w8_n64_ldc`, or FN164's push twin `fn164i_far_p8w8_n64_h2048` when the
    /// layer's mixer-out reduce rides it). Only where [`Self::i8r_fuses`] holds.
    #[allow(clippy::too_many_arguments)]
    pub fn i8r_out_p(
        &mut self,
        q: u64,
        qs: u64,
        t: &T8W,
        c: u64,
        m: u64,
        n: u64,
        k: u64,
    ) -> anyhow::Result<()> {
        let geo_h = self.dims.h;
        ensure!(
            Self::i8r_p_fuses(m, n, k),
            "I8-TRUNK-B4: the plain int8 out / o cell at {m} x {n} x {k}"
        );
        let mi = |x: u64| Arg::I(x as i32);
        let mut args = vec![
            Arg::P(q),
            Arg::P(qs),
            Arg::P(t.wo),
            Arg::P(t.so),
            Arg::P(c),
            mi(m),
            mi(n),
            mi(k),
            mi(n),
        ];
        let far = n == geo_h && self.mix_next.is_some();
        let use_n32 = (1..=16).contains(&m)
            && n % 32 == 0
            && std::env::var("SABER_I8P_N32").as_deref() != Ok("0")
            && self
                .d
                .get(if far {
                    "fn164i_far_p8w8_n32_h2048"
                } else {
                    "fn111i_t8_p8w8_n32_ldc"
                })
                .is_ok();
        if far {
            ensure!(
                geo_h == 2048,
                "I8-TRUNK-B4: the push twin is built at H 2,048"
            );
            let ch = self.mix_next.take().context("FN164: the channel")?;
            let red = self.s(m * geo_h * 2)?;
            args.push(Arg::Blob(if use_n32 {
                ch.blob_n32(red)
            } else {
                ch.blob(red)
            }));
            self.mix_red = Some(red);
            self.ar_mix += 1;
        }
        let (sym, bn) = match (m, far, use_n32) {
            (1..=16, true, true) => ("fn164i_far_p8w8_n32_h2048", 32u64),
            (1..=16, false, true) => ("fn111i_t8_p8w8_n32_ldc", 32u64),
            (1..=16, true, false) => ("fn164i_far_p8w8_n64_h2048", 64),
            (1..=16, false, false) => ("fn111i_t8_p8w8_n64_ldc", 64),
            (17..=32, true, _) => ("fn164i_far_p8w8_n64_mt2_h2048", 64),
            (17..=32, false, _) => ("fn111i_t8_p8w8_n64_mt2_ldc", 64),
            (_, true, _) => ("fn164i_far_p8w8_n64_mt4_h2048", 64),
            (_, false, _) => ("fn111i_t8_p8w8_n64_mt4_ldc", 64),
        };
        self.run(sym, [n / bn, 1, 1], 128, args, Group::Proj)
    }

    /// FN86b: the W8 GEMM of [`Self::w8_gemm`] on an activation a fused producer already
    /// quantised (`q` e4m3 `m x k`, `s` the fp32 scales a 128 group) -- the GEMM launch alone.
    #[allow(clippy::too_many_arguments)]
    pub fn w8_gemm_q(
        &mut self,
        q: u64,
        s: u64,
        w: u64,
        ws: u64,
        c: u64,
        m: u64,
        n: u64,
        k: u64,
        ldc: u64,
        g: Group,
    ) -> anyhow::Result<()> {
        let mut args = vec![
            Arg::P(q),
            Arg::P(w),
            Arg::P(s),
            Arg::P(ws),
            Arg::P(c),
            Arg::I(m as i32),
            Arg::I(n as i32),
            Arg::I(k as i32),
        ];
        // FN61e: <= 16 rows = FN61c's cells; past them the multi-row tiles (same bytes, gated)
        let (sym, grid, thr, with_ldc) = t8_cell(m, n, ldc);
        // FN111 t1: the dflash m16 cell (out / o projections) on 64-column tiles, byte-equal
        {
            use saber_kernels::flashnext::{k141, tiles111 as t111};
            if sym == "dflash_gemm_a8w8_bs128_m16n128k128"
                && n <= t111::T1_MAX_N
                && n % 64 == 0
                && self.tile111_site(t111::T1)
            {
                args.push(Arg::I(ldc as i32));
                // FN141 (`--fn-k141 t8`): the n64 tile as a register ring (same arguments, grid)
                let s = if k141::t8_takes(t111::SYMS[0], n, k, m) && self.k141_site(k141::T8) {
                    k141::T8_SYM
                } else {
                    t111::SYMS[0]
                };
                let s = self.mix_take(s, m, n, ldc, &mut args)?;
                return self.run(&s, [n / 64, cdiv(m, 16), 1], 128, args, g);
            }
        }
        if with_ldc {
            args.push(Arg::I(ldc as i32));
        }
        let sym = self.mix_take(sym, m, n, ldc, &mut args)?;
        self.run(&sym, grid, thr, args, g)
    }

    /// FN164: at the out / o projection (N = ldc = 2,560) of a layer whose mixer-out reduce rides
    /// it (`mix_next` set by [`emit_layer`]), the chosen cell's fused twin + the channel blob whose
    /// SUM is a fresh scratch of the reduce's size (the address the standalone reduce's output
    /// takes: the arena's next scratch after the GEMM's); else the cell unchanged.
    fn mix_take(
        &mut self,
        sym: &str,
        m: u64,
        n: u64,
        ldc: u64,
        args: &mut Vec<Arg>,
    ) -> anyhow::Result<String> {
        let geo_h = self.dims.h;
        if n != geo_h || ldc != geo_h || self.mix_next.is_none() {
            return Ok(sym.to_string());
        }
        let ch = self.mix_next.take().context("FN164: the channel")?;
        let far = super::dev::mix_symbol(sym).with_context(|| {
            format!("--fn-mixer-ar-push: the out / o projection at {m} rows ran {sym}, which has no fused twin")
        })?;
        ensure!(
            args.len() == 9,
            "--fn-mixer-ar-push: {sym} takes the ldc signature"
        );
        let red = self.s(m * geo_h * 2)?;
        args.push(Arg::Blob(ch.blob(red)));
        self.mix_red = Some(red);
        self.ar_mix += 1;
        Ok(far)
    }

    /// FN61c: the bf16 suffix of a merged projection at its row stride (`fn_t8_bgemm_m16_ldc`:
    /// FN5's `fn_bgemm_sk_m16` at one split + ldc). 1 launch.
    #[allow(clippy::too_many_arguments)]
    pub fn bgemm_ldc(
        &mut self,
        a: u64,
        w: u64,
        c: u64,
        m: u64,
        n: u64,
        k: u64,
        ldc: u64,
        g: Group,
    ) -> anyhow::Result<()> {
        let mi = |x: u64| Arg::I(x as i32);
        let args = vec![
            Arg::P(a),
            Arg::P(w),
            Arg::P(c),
            mi(m),
            mi(n),
            mi(k),
            mi(ldc),
        ];
        if self.rules.hc.i8r && m >= 512 && n >= 128 && k % 64 == 0 {
            return self.run(
                "fn_t8ip_bgemm_p4w4n2_ldc",
                [cdiv(m, 64), cdiv(n, 128), 1],
                128,
                args,
                g,
            );
        }
        self.run(T8_BGEMM_LDC, [cdiv(n, 64), cdiv(m, 16), 1], 128, args, g)
    }

    /// FN86b: one site of a launch-fusion family -- whether it runs fused (the family is on), and
    /// the which-path count (`fnfuse86`: fused sites / chain sites; each fused site of the built
    /// families removes ONE launch from the layer).
    pub fn fuse86_site(&mut self, fam: u32) -> bool {
        self.fuse86_site_n(fam, 1)
    }

    /// [`Self::fuse86_site`] for a family that removes `saved` launches at a site (ATTN-OPT-3's f6: 2).
    pub fn fuse86_site_n(&mut self, fam: u32, saved: u32) -> bool {
        let i = fam.trailing_zeros() as usize;
        let on = self.fuse86 & fam != 0;
        self.fuse86_n[i][usize::from(!on)] += 1;
        if on {
            self.fuse86_saved += saved;
        }
        on
    }

    /// ATTN-OPT-3 family 7: whether this decode attention's combine is left to the gate (a TARGET
    /// layer whose gate is family 1's q8 site), counted at the site.
    fn f7_site(&mut self, cc: &ChunkConsts) -> bool {
        use saber_kernels::flashnext::fuse86 as f86;
        cc.decode
            && self.t8_cur.is_some()
            && self.fuse86 & f86::F1 != 0
            && self.i8r_f1_ok(u64::from(cc.m))
            && self.rules.kernels.attn_gate_bf16 == f86::ATTN_GATE
            && self.fuse86_site(f86::F7)
    }

    /// FN141: one gated site of a drained-ring family -- whether its fn141_ symbol runs, counted
    /// (`fnk141`).
    pub fn k141_site(&mut self, fam: u32) -> bool {
        let i = fam.trailing_zeros() as usize;
        let on = self.rules.hc.k141 & fam != 0;
        self.k141_n[i][usize::from(!on)] += 1;
        on
    }

    /// FN164: whether the out / o projection (N = ldc = 2,560) at `m` rows runs a cell with a fused
    /// mixer-out twin ([`super::dev::MIX_PARENTS`]) -- [`Self::w8_gemm_q`]'s pick without counting:
    /// <= 16 rows FN111's n64 tile (or FN141's ring over it) when the t1 re-tile is on, 17..64 rows
    /// FN61e's d2w4 / d4w4 tiles; the m16 cell (t1 off) and prefill tiles have none.
    #[must_use]
    pub fn mix_cell_fuses(&self, m: u64) -> bool {
        let geo_h = self.dims.h;
        use saber_kernels::flashnext::tiles111 as t111;
        // I8-TRUNK-B3: the rotated iu8 out / o GEMM's push twin (`fn164i_far_rq8w8_n64_m*_h2048`)
        // at <= 16 rows and H 2,048; past them the standalone reduce (B2's chain)
        if self.rules.hc.i8r {
            return (1..=I8R_P_MAX_ROWS).contains(&m) && geo_h == 2048;
        }
        match m {
            0 => false,
            1..=16 => self.tiles111 & t111::T1 != 0 && geo_h <= t111::T1_MAX_N && geo_h % 64 == 0,
            17..=64 => matches!(
                t8_cell(m, geo_h, geo_h).0,
                "fn_t8p_a8w8_d2w4_ldc" | "fn_t8p_a8w8_d4w4_ldc"
            ),
            _ => false,
        }
    }

    /// FN163: one gated site of a route band -- whether its fn163_ symbol runs, counted
    /// (`fnroute163`).
    pub fn route163_site(&mut self, band: u32) -> bool {
        let i = band.trailing_zeros() as usize;
        let on = self.rules.hc.route163 & band != 0;
        self.route163_n[i][usize::from(!on)] += 1;
        on
    }

    /// FN111: one site of a re-tile -- whether its fn111_ symbol runs, counted (`fntile111`).
    pub fn tile111_site(&mut self, t: u32) -> bool {
        let i = t.trailing_zeros() as usize;
        let on = self.tiles111 & t != 0;
        self.tiles111_n[i][usize::from(!on)] += 1;
        on
    }

    /// FN86b family 4: a merged projection = the W8 prefix (`n8` rows of `t`, at row stride `ldc`)
    /// and the bf16 suffix (`ns` rows of `sfx`, written at column `n8`) of the same input `a`.
    /// Off: quant, W8 GEMM, suffix GEMM (3 launches); on: `fn86_q8_bgemm_m16_ldc` (the quant's
    /// workgroups and the suffix's in one launch), then the W8 GEMM (2).
    #[allow(clippy::too_many_arguments)]
    pub fn w8_merged(
        &mut self,
        a: u64,
        t: &T8W,
        sfx: u64,
        o: u64,
        m: u64,
        n8: u64,
        ns: u64,
        k: u64,
        ldc: u64,
    ) -> anyhow::Result<()> {
        use saber_kernels::fn50;
        if self.rules.hc.i8r && Self::i8r_fuses(m, n8, k) {
            // I8-TRUNK-B3: ONE launch -- the rotated iu8 prefix (the rotation in its prologue) +
            // family 4's bf16 suffix on the UNROTATED row (2 launches under the declared 3)
            let mi = |x: u64| Arg::I(x as i32);
            self.i8r_saved += 2;
            // I8-TRUNK-B7 + QW4-W8c: under had128, use 4.5 KiB-LDS BN=64 NT ring for MR=8/16
            // (full 64-CU utilization & 4x occupancy, bit-exact), else BN=128 in-staging cell.
            let mr = i8r_mr(m);
            let (sym, bn) = if self.rules.hc.i8r_s128 && (mr == 8 || mr == 16) && n8 % 64 == 0 {
                (format!("fn86i_t8_rq8gw8_sfx_n64_m{mr}_ldc"), 64)
            } else if self.rules.hc.i8r_s128 && n8 % 128 == 0 {
                (format!("fn86i_t8_rq8gw8_sfx_n128_m{mr}_ldc"), 128)
            } else {
                (format!("fn86i_t8_{}_sfx_m{mr}_ldc", self.i8r_rq()), 64)
            };
            return self.run(
                &sym,
                [n8 / bn + cdiv(ns, 64), cdiv(m, 16), 1],
                128,
                vec![
                    Arg::P(a),
                    Arg::P(t.sg),
                    Arg::P(t.w),
                    Arg::P(t.s),
                    Arg::P(o),
                    mi(m),
                    mi(n8),
                    mi(k),
                    mi(ldc),
                    mi(n8 / bn),
                    Arg::P(sfx),
                    Arg::P(o + n8 * 2),
                    mi(ns),
                ],
                Group::Proj,
            );
        }
        if self.rules.hc.i8r {
            // I8-TRUNK-B2: the prefix rotated int8, the bf16 suffix on the UNROTATED row
            self.i8r_gemm(a, t.w, t.s, t.sg, o, m, n8, k, ldc, Group::Proj)?;
            return self.bgemm_ldc(a, sfx, o + n8 * 2, m, ns, k, ldc, Group::Proj);
        }
        if !self.fuse86_site(saber_kernels::flashnext::fuse86::F4) {
            self.w8_gemm(a, t.w, t.s, o, m, n8, k, ldc, Group::Proj)?;
            return self.bgemm_ldc(a, sfx, o + n8 * 2, m, ns, k, ldc, Group::Proj);
        }
        ensure!(
            n8 % 128 == 0 && k % 128 == 0,
            "W8 GEMM {m} x {n8} x {k}: 128 tiles"
        );
        let (q, s) = (self.s(m * k)?, self.s(m * (k / 128) * 4)?);
        // FN86c family 2 (composes on family 4): the act quant in the W8 GEMM's A staging and the
        // suffix as its extra workgroups -- ONE launch; `q` / `s` stay taken (the arena unchanged)
        if m <= saber_kernels::flashnext::fuse86::F2_MAX_ROWS
            && self.fuse86_site(saber_kernels::flashnext::fuse86::F2)
        {
            let _ = (q, s);
            // FN111 t2: the W8 prefix on 64-column tiles (byte-equal; missed the bar, not in all)
            let t2 = n8 % 64 == 0 && self.tile111_site(saber_kernels::flashnext::tiles111::T2);
            let nbx8 = if t2 { n8 / 64 } else { n8 / 128 };
            let mi = |x: u64| Arg::I(x as i32);
            return self.run(
                if t2 {
                    saber_kernels::flashnext::tiles111::SYMS[1]
                } else {
                    saber_kernels::flashnext::fuse86::Q8W8_SFX
                },
                [nbx8 + cdiv(ns, 64), cdiv(m, 16), 1],
                128,
                vec![
                    Arg::P(a),
                    Arg::P(t.w),
                    Arg::P(t.s),
                    Arg::P(o),
                    mi(m),
                    mi(n8),
                    mi(k),
                    mi(ldc),
                    mi(nbx8),
                    Arg::P(sfx),
                    Arg::P(o + n8 * 2),
                    mi(ns),
                ],
                Group::Proj,
            );
        }
        let nqb = fn50::act_quant_blocks(m, k);
        let (nbx, nby) = (cdiv(ns, 64), cdiv(m, 16));
        ensure!(
            fn50::ACT_QUANT_THREADS == 128,
            "family 4 runs the quant's 128 threads"
        );
        let mi = |x: u64| Arg::I(x as i32);
        self.run(
            saber_kernels::flashnext::fuse86::Q8_BGEMM_LDC,
            [nqb + nbx * nby, 1, 1],
            128,
            vec![
                Arg::P(a),
                Arg::P(q),
                Arg::P(s),
                mi(m),
                mi(k),
                mi(nqb),
                Arg::P(sfx),
                Arg::P(o + n8 * 2),
                mi(ns),
                mi(ldc),
                mi(nbx),
            ],
            Group::Proj,
        )?;
        self.w8_gemm_q(q, s, t.w, t.s, o, m, n8, k, ldc, Group::Proj)
    }

    /// FN122b (`--fn-prefill-tiles hc`): a planned fp8-mixer prefill down on the shipped
    /// `m2w21t1` cfg (sps 1, the class) runs `flashnext_hc8p`'s tile for its row count
    /// (`prefill122::hc_cfg`): the same body at another row block / waves / A-slab chunk, byte for
    /// byte (FN122b twin); the grid's row blocks and the counters follow the tile. Counted
    /// (`fnpfx122`) at every site the shipped cfg was planned.
    fn hc8_prefill_down(&mut self, p: &mut saber_kernels::flashnext::MixPlan, m: u64) {
        use saber_kernels::flashnext::prefill122 as p122;
        let shipped = format!("_v2_{}", p122::HC_SHIPPED_CFG);
        let Some(base) = p.down.symbol.strip_suffix(&shipped) else {
            return;
        };
        if p.sps != 1 {
            return;
        }
        let pick = (self.rules.hc.prefill122 & p122::HC != 0)
            .then(|| p122::hc_cfg(m as u32))
            .flatten();
        let Some((cfg, mf, waves, groups)) = pick else {
            self.pf122_n[1] += 1;
            return;
        };
        self.pf122_n[0] += 1;
        let blocks = (m as u32).div_ceil(16 * mf);
        p.down.symbol = format!("{base}_v2_{cfg}");
        p.down.grid = [p.down.grid[0], blocks, groups];
        p.down.threads = 32 * waves;
        p.down_counters = blocks * groups;
    }

    /// FN122c (`--fn-prefill-tiles dq`): a fp8-mixer mix of >= `DQ_MIN_ROWS` rows whose planned
    /// down is the shipped `m2w21t1` (sps 1) and whose planned up is the bf16 prefill `p4s` runs
    /// both on the BF16 bodies over its matrices dequantized once (`hc8_dequant`; FN108's law: an
    /// `_h8` symbol on a record == its bf16 parent on bf16(code x scale)): the down on
    /// `flashnext_hc8p`'s q body (`DQ_DOWN`), the up on the shipped `p4s`. A producer-rr mix (no
    /// qb rr twin) keeps the fp8 forms. Returns (down, up) dequantized; counted (`fnpfx122`).
    fn hc8_dequant_route(
        &mut self,
        p: &mut saber_kernels::flashnext::MixPlan,
        m: u64,
        no_pre: bool,
    ) -> (bool, bool) {
        use saber_kernels::flashnext::prefill122 as p122;
        // I8-CENSUS: every geometry takes the dq route -- `fn122_hc8_dequant` is (rows, cols, g)
        // generic and the dequant is sized from the boot geometry (`hc8_dequant`'s callers: rank x
        // width, `hc8::group`); Qwen4's qb down / p4s up are its `_qw4` objects' (QW4-WP1c had
        // kept the fp8 mix off Flash-Next while the dequant was written at rank 320 / group 80)
        if self.rules.hc.prefill122 & p122::DQ == 0
            || m < u64::from(p122::dq_min_rows(self.rules.hc.prefill122))
            || p.sps != 1
        {
            return (false, false);
        }
        let shipped = format!("_v2_{}", p122::HC_SHIPPED_CFG);
        let down = no_pre && p.down.symbol.ends_with(&shipped);
        if down {
            let base = p
                .down
                .symbol
                .strip_suffix(&shipped)
                .expect("checked")
                .to_string();
            let (cfg, mf, waves, groups) = p122::DQ_DOWN;
            let blocks = (m as u32).div_ceil(16 * mf);
            p.down.symbol = format!("{base}_v2_{cfg}");
            p.down.grid = [p.down.grid[0], blocks, groups];
            p.down.threads = 32 * waves;
            p.down_counters = blocks * groups;
            self.pf122_dq[0] += 1;
            // FN179 (`--fn-prefill-hc-down lean`): the lean twin (64-row blocks, sps 1, the
            // parent's arguments and grid x / z; byte-equal) -- counted at every dq down
            use saber_kernels::flashnext::down179 as d179;
            if let Some(new) = d179::route(&p.down.symbol, p.sps) {
                let on = self.rules.hc.down179 & d179::LEAN != 0;
                self.down179_n[usize::from(!on)] += 1;
                if on {
                    let blocks = (m as u32).div_ceil(16 * d179::MF);
                    p.down.symbol = new;
                    p.down.grid = [p.down.grid[0], blocks, 1];
                    p.down.threads = 32 * d179::waves_for(self.rules.model.lowrank);
                    p.down_counters = blocks;
                }
            }
        }
        let up = p.up.symbol.ends_with(&format!("_v2_{}", p122::DQ_UP_CFG));
        if up {
            self.pf122_dq[1] += 1;
        }
        (down, up)
    }

    /// FN122c: an hc8 record (e4m3 codes [rows, cols] + f32 scales [rows, cols / g]) as the bf16
    /// matrix its `_h8` symbols multiply, in this pass's scratch -- one `fn122_hc8_dequant`
    /// launch (counted in `pf122_added` for the layer's launch law).
    fn hc8_dequant(&mut self, rec: u64, rows: u32, cols: u32, g: u32) -> anyhow::Result<u64> {
        use saber_kernels::flashnext::prefill122 as p122;
        let n = u64::from(rows) * u64::from(cols);
        let out = self.s(n * 2)?;
        self.run(
            p122::DEQUANT,
            [cdiv(n / 8, 256), 1, 1],
            256,
            vec![
                Arg::P(rec),
                Arg::P(out),
                Arg::I(rows as i32),
                Arg::I(cols as i32),
                Arg::I(g as i32),
            ],
            Group::Hc,
        )?;
        self.pf122_added += 1;
        Ok(out)
    }

    /// Decode both matrices before their consumer. The workspace belongs to
    /// this rank and is reused in compute-stream order, including graph replay.
    fn hc_weights(&mut self, hc: &HcW) -> anyhow::Result<(u64, u64)> {
        use saber_mem::fitq::HC_ELEMENTS;
        if hc.workspace == 0 {
            return Ok((hc.wdown, hc.wup));
        }
        let out = hc.workspace + HC_ELEMENTS * 8;
        let mut args = vec![Arg::P(hc.wdown), Arg::P(hc.wup), Arg::P(hc.workspace)];
        self.run("qw4_hc_fitq_cols", [512, 2, 1], 256, args.clone(), Group::Hc)?;
        args.push(Arg::P(out));
        self.run("qw4_hc_fitq_rows", [8192 + 256, 1, 1], 256, args, Group::Hc)?;
        self.pf122_added += 2;
        Ok((out, out + HC_ELEMENTS * 2))
    }

    // ------------------------------------------------------------------------ HC mix (v2 routes)
    /// One mix of `m` rows. `hid_out` / `injo_out`: where the down writes the stream and the next
    /// injection logits (the carry region for the MoE side, scratch otherwise).
    #[allow(clippy::too_many_arguments)]
    pub fn mix(
        &mut self,
        hc: &HcW,
        mode: MixMode,
        out: MixOut,
        m: u64,
        src: u64,
        blk: Option<u64>,
        inj: Option<u64>,
        carry: bool,
        pre: Option<HcPre>,
    ) -> anyhow::Result<MixOutBufs> {
        let (geo_h, geo_w) = (self.dims.h, self.dims.w);
        let mut p = self
            .rules
            .mix_plan_at(mode, out, self.rm(m) as u32, m as u32)?;
        // FN49b: the control plans the HC cfgs without FN49b's DPP `d` (same grid / threads)
        if self.route_form == moe::RouteForm::Shipped {
            p.down.symbol = hc_dpp_control(&p.down.symbol);
            p.up.symbol = hc_dpp_control(&p.up.symbol);
        }
        // FN108: the fp8 mixers' up has no p4s twin (it spills at MF 4): its rows run on p2s_h8
        // (FN21: p2s and p4s are both byte-identical to FN5's up) -- 32-row blocks, same columns
        // FN122c (`dq`): the down / up on the bf16 bodies over the matrices dequantized once a mix
        let (dq_down, dq_up) = if hc.w8 {
            self.hc8_dequant_route(&mut p, m, pre.is_none())
        } else {
            (false, false)
        };
        if hc.w8 && !dq_up {
            hc8_up_plan(&mut p.up, &mut p.up_counters, m);
        }
        if hc.w8 && !dq_down {
            self.hc8_prefill_down(&mut p, m);
        }
        // FN85: this mix's `blk` is THIS rank's partial; the down's `_rp` twin reduces it in its
        // prologue (the same vadd as the one-shot, the exchange over `rp.ch`)
        let rp = self.rp_next.take();
        ensure!(
            !(hc.w8 && rp.is_some()),
            "the prologue-reduce mix (FN85) has no fp8-mixer twin (--fn-trunk w8-hc8)"
        );
        if rp.is_some() {
            ensure!(
                mode == MixMode::Combine && pre.is_none() && blk.is_some(),
                "a prologue-reduce mix is a combine mix of a partial (no producer rr)"
            );
        }
        // FN37: the producer wrote x' and rr -> the down's norm-free twin reads them (its `src` is
        // x', read as a materialized stream; `blk` / `hid` unused)
        let rrsym = match pre {
            Some(_) => {
                ensure!(
                    matches!(mode, MixMode::Combine | MixMode::Final),
                    "a producer-rr mix is a combine / final mix"
                );
                Some(rr_down_symbol(&p.down.symbol).with_context(|| {
                    format!("no rr twin of the planned down `{}`", p.down.symbol)
                })?)
            }
            None => None,
        };
        let (hid, injo) = match (pre, carry) {
            (Some(x), true) => {
                let slot = (self.layer.max(0) as usize) % 2;
                (x.x, self.arena.carry[slot].take(m * 4 * 2)?)
            }
            (Some(x), false) => (x.x, self.s(m * 4 * 2)?),
            (None, true) => {
                let slot = (self.layer.max(0) as usize) % 2;
                (
                    self.arena.carry[slot].take(m * geo_w * 2)?,
                    self.arena.carry[slot].take(m * 4 * 2)?,
                )
            }
            (None, false) => (self.s(m * geo_w * 2)?, self.s(m * 4 * 2)?),
        };
        // Both fused paths share a 64-workgroup launch and grid barriers.
        // Resident BF16 must match the reference K partition exactly. Native
        // weights require reconstruction and must never enter this path.
        // Single-request speculative verification can have many physical
        // rows but must retain the one-row reference's 16 K slices.
        let width1_du = !hc.w8 && p.sps == 4 && (2..=16).contains(&m);
        let use_hc_du = geo_h == 2048
            && geo_w == 8192
            && self.dims.hc_r == 256
            && (hc.w8
                || (hc.workspace == 0
                    && self.rules.hc.i8r
                    && (width1_du || p.sps == if m == 1 { 4 } else { 2 })
                    && std::env::var("SABER_QW4_BF16_DU").as_deref() != Ok("0")))
            && !dq_down
            && !dq_up
            && out == MixOut::Bf16
            && (1..=64).contains(&m)
            && rp.is_none()
            && pre.is_none()
            && self.route_form != moe::RouteForm::Shipped
            && (self.rules.hc.down131 & saber_kernels::flashnext::down131::SPLIT != 0)
            && (self.rules.hc.k141 & saber_kernels::flashnext::k141::UP != 0)
            && std::env::var("SABER_QW4_HC_DU").as_deref() != Ok("0");
        if use_hc_du {
            let band = match m {
                _ if width1_du => "k16_",
                1..=16 => "",
                17..=32 => "m32_",
                _ => "m64_",
            };
            let op = match mode {
                MixMode::Mix => "mix",
                MixMode::Expand => "expand",
                MixMode::Combine => "combine",
                MixMode::Final => "final",
            };
            let dtype = if hc.w8 { "h8" } else { "bf16" };
            let mut symbol = format!("qw4_hc_du_{band}{op}_{dtype}");
            let mut weights = (hc.wdown, hc.wup);
            if let Some(pair) = hc.tiled.filter(|_| m <= 16) {
                let tile = format!("qw4_hc_du_tile_{band}{op}_bf16");
                if self.d.get(&tile).is_ok() {
                    weights = pair;
                    symbol = tile;
                }
            }
            let fus_sym = symbol.as_str();
            // Older BF16 objects publish FP32 K slices through argument 8.
            // Only the compact variant can safely use the smaller allocation.
            if self.d.get(fus_sym).is_ok_and(|(_, decl)| {
                hc.w8 || decl.arg_offset("activated") == Some(64)
            }) {
                let xnorm_rows = if m <= 16 {
                    16u64
                } else if m <= 32 {
                    32u64
                } else {
                    64u64
                };
                let part_f = if hc.w8 {
                    self.s(4 * m * 272 * 4)?
                } else {
                    self.s(m * self.dims.hc_r * 2)?
                };
                if !hc.w8 && self.hc_du_saved == 0 {
                    static SEEN: [std::sync::atomic::AtomicU64; 2] = [
                        std::sync::atomic::AtomicU64::new(0),
                        std::sync::atomic::AtomicU64::new(0),
                    ];
                    // Dry planning uses row-major fake weights. Log the real tiled
                    // dispatch separately even when planning already saw this width.
                    let slot = usize::from(weights.0 != hc.wdown);
                    let bit = 1u64 << (m - 1);
                    if SEEN[slot].fetch_or(bit, std::sync::atomic::Ordering::Relaxed) & bit == 0 {
                        eprintln!("fnmix fused BF16 rows={m} symbol={fus_sym}");
                    }
                }
                let bar_f = if self.hc_bar != 0 {
                    self.hc_bar
                } else {
                    self.z(8)?
                };
                let xnorm_f = self.s(4 * xnorm_rows * geo_h * 2)?;
                let bi_f = self.s(m * geo_h * 2)?;
                self.down131_n[0] += 1;
                let _ = self.k141_site(saber_kernels::flashnext::k141::UP);
                self.hc_du_saved += 1;
                self.hc_bf16_emitted += u64::from(!hc.w8);
                let fin = mode == MixMode::Final;
                self.run(
                    fus_sym,
                    [64, 1, 1],
                    256,
                    vec![
                        Arg::P(src),
                        Arg::P(blk.unwrap_or(src)),
                        Arg::P(inj.unwrap_or(injo)),
                        Arg::P(hid),
                        Arg::P(hc.w),
                        Arg::P(weights.0),
                        Arg::P(if fin { 0 } else { hc.winj }),
                        Arg::P(weights.1),
                        Arg::P(part_f),
                        Arg::P(bar_f),
                        Arg::P(xnorm_f),
                        Arg::P(injo),
                        Arg::P(bi_f),
                        Arg::I(m as i32),
                        Arg::F(EPS),
                    ],
                    Group::Hc,
                )?;
                let hid = if mode == MixMode::Mix { src } else { hid };
                return Ok(MixOutBufs {
                    hid,
                    injo,
                    bi: bi_f,
                    q8: 0,
                    scale: 0,
                });
            }
        }
        let part = self.s(p.part_bytes)?;
        let rr = match pre {
            Some(x) => x.rr,
            None => self.s(m * 4 * 4)?,
        };
        let (src, blk) = match pre {
            Some(x) => (x.x, Some(x.x)),
            None => (src, blk),
        };
        let cnta = self.z(u64::from(p.down_counters) * 4)?;
        let lora = self.s(m * self.dims.hc_r * 2)?;
        let bi = self.s(m * geo_h * 2)?;
        let (q8, scale, amax, cntb) = if out == MixOut::Bf16 {
            (0, 0, 0, 0)
        } else {
            (
                self.s(p.q8_bytes)?,
                self.s(m * 4)?,
                self.s(p.amax_bytes)?,
                self.z(u64::from(p.up_counters) * 4)?,
            )
        };
        let fin = mode == MixMode::Final;
        // FN122c: the mix's fp8 matrices as bf16, once (each launch = bf16(code x scale))
        let (wdown, wup) = self.hc_weights(hc)?;
        let wdown = if dq_down {
            let r = self.dims.hc_r as usize;
            self.hc8_dequant(
                wdown,
                r as u32,
                geo_w as u32,
                super::hc8::group(geo_w as usize) as u32,
            )?
        } else {
            wdown
        };
        let wup = if dq_up {
            let r = self.dims.hc_r as usize;
            self.hc8_dequant(wup, geo_w as u32, r as u32, super::hc8::group(r) as u32)?
        } else {
            wup
        };
        let d = &p.down;
        let mut dargs = vec![
            Arg::P(src),
            Arg::P(blk.unwrap_or(src)),
            Arg::P(inj.unwrap_or(injo)),
            Arg::P(hid),
            Arg::P(hc.w),
            Arg::P(wdown),
            Arg::P(if fin { 0 } else { hc.winj }),
            Arg::P(part),
            Arg::P(rr),
            Arg::P(cnta),
            Arg::P(lora),
            Arg::P(injo),
            Arg::I(m as i32),
            Arg::I(p.sps as i32),
            Arg::F(EPS),
        ];
        let dsym = match rp {
            Some(x) => {
                let c = x.ch;
                dargs.extend([
                    Arg::P(c.peer_scr),
                    Arg::P(c.my_scr),
                    Arg::P(x.out),
                    Arg::P(c.peer_flags),
                    Arg::P(c.my_flags),
                    Arg::P(c.ctl),
                    Arg::I(c.stride16 as i32),
                    Arg::I(c.drain),
                    Arg::I(c.acq),
                ]);
                rp_down_symbol(&d.symbol)
            }
            None => rrsym.unwrap_or_else(|| d.symbol.clone()),
        };
        // FN108: the planned symbol's fp8-mixer twin (same arguments, `wdown` / `wup` = the records)
        let dsym = hc8_symbol(&dsym, hc.w8 && !dq_down);
        // FN131 (`--fn-hc-down split`): a routed decode down runs its phase-split twin (the same
        // arguments and grid, more threads; byte-equal) -- counted at every routed site
        let (dsym, dthreads) = match saber_kernels::flashnext::down131::route(&dsym, p.sps) {
            Some((new, thr)) => {
                let on = self.rules.hc.down131 & saber_kernels::flashnext::down131::SPLIT != 0;
                self.down131_n[usize::from(!on)] += 1;
                if on {
                    (new, thr)
                } else {
                    (dsym, d.threads)
                }
            }
            None => (dsym, d.threads),
        };
        self.run(
            &dsym,
            [
                u64::from(d.grid[0]),
                u64::from(d.grid[1]),
                u64::from(d.grid[2]),
            ],
            u64::from(dthreads),
            dargs,
            Group::Hc,
        )?;
        let hid = if mode == MixMode::Mix { src } else { hid };
        let u = &p.up;
        let usym = hc8_symbol(&u.symbol, hc.w8 && !dq_up);
        // FN141 (`--fn-k141 up`): the decode s1d up on its twin (same arguments, grid, threads)
        let usym = match saber_kernels::flashnext::k141::up_route(&usym) {
            Some(new) if self.k141_site(saber_kernels::flashnext::k141::UP) => new.to_string(),
            _ => usym,
        };
        self.run(
            &usym,
            [
                u64::from(u.grid[0]),
                u64::from(u.grid[1]),
                u64::from(u.grid[2]),
            ],
            u64::from(u.threads),
            vec![
                Arg::P(hid),
                Arg::P(rr),
                Arg::P(hc.w),
                Arg::P(lora),
                Arg::P(wup),
                Arg::P(bi),
                Arg::P(q8),
                Arg::P(scale),
                Arg::P(amax),
                Arg::P(cntb),
                Arg::P(0),
                Arg::I(m as i32),
            ],
            Group::Hc,
        )?;
        Ok(MixOutBufs {
            hid,
            injo,
            bi,
            q8,
            scale,
        })
    }

    /// QW4-W10c: sliced prefill HC Combine mix overlapped with zero-CU hardware SDMA WHT6
    /// AllReduce (`sdma`). Dequantizes `wdown` and `wup` once, then for each slice `k` runs
    /// `qw4_ar_sdma_wht6_unpack_add(k)` + `fn179_down(k)` + `p4s_up(k)` while `ar_stream` pushes
    /// subsequent slices across PCIe 5.0 via hardware SDMA (`27 GB/s/dir`, 0 CUs) and keeps
    /// Pure eligibility check for Track 1B SP-HC (`mix_sdma` on both ranks' halves `(m0, m1)`).
    #[must_use]
    pub fn can_sp_mix(&self, hc: &HcW, out: MixOut, m: u64, k_slices: u64) -> bool {
        use saber_kernels::flashnext::prefill122 as p122;
        if !(hc.w8 || (self.rules.hc.i8r && self.dims.h == 2048))
            || out != MixOut::Bf16
            || m < 512
            || self.rules.hc.prefill122 & p122::DQ == 0
        {
            return false;
        }
        let m0 = (m / 2) & !63;
        let m1 = m - m0;
        let min_dq = u64::from(p122::dq_min_rows(self.rules.hc.prefill122));
        let shipped = format!("_v2_{}", p122::HC_SHIPPED_CFG);
        let up_cfg = format!("_v2_{}", p122::DQ_UP_CFG);
        for mh in [m0, m1] {
            let sm = (mh / k_slices) / 64 * 64;
            if mh < 256 || mh < min_dq || sm < 64 {
                return false;
            }
            let Ok(mut p) = self
                .rules
                .mix_plan_at(MixMode::Combine, out, self.rm(mh) as u32, mh as u32)
            else {
                return false;
            };
            if self.route_form == moe::RouteForm::Shipped {
                p.down.symbol = hc_dpp_control(&p.down.symbol);
                p.up.symbol = hc_dpp_control(&p.up.symbol);
            }
            let m_blocks = (mh as u32).div_ceil(64);
            if !(p.sps == 1
                && p.down.symbol.ends_with(&shipped)
                && p.up.symbol.ends_with(&up_cfg)
                && p.up.grid[1] == m_blocks)
            {
                return false;
            }
        }
        true
    }

    /// QW4-W10c / Track 1B: sliced HC Combine overlapping zero-CU hardware SDMA WHT6 AllReduce
    /// (or SP Reduce-Scatter + M/2 HC + pipelined exact BF16 `bi` AllGather).
    #[allow(clippy::too_many_arguments)]
    pub fn mix_sdma(
        &mut self,
        hc: &HcW,
        mode: MixMode,
        out: MixOut,
        m: u64,
        src: u64,
        inj: Option<u64>,
        carry: bool,
        sdma: SdmaPend,
        src_is_full: bool,
        full_hid_out: bool,
    ) -> anyhow::Result<MixOutBufs> {
        let (geo_h, geo_w) = (self.dims.h, self.dims.w);
        if sdma.sp {
            let (my_row0, mh, peer_row0, peer_m) = super::dev::sdma_sp_split(m, self.dims.rank);
            let k_slices = u64::from(sdma.slices);
            let sm = sdma.sm;
            let sm_peer = sdma.sm_peer;
            let sm_max = sm.max(mh - (k_slices - 1) * sm);
            let mut p = self
                .rules
                .mix_plan_at(mode, out, self.rm(mh) as u32, mh as u32)?;
            if self.route_form == moe::RouteForm::Shipped {
                p.down.symbol = hc_dpp_control(&p.down.symbol);
                p.up.symbol = hc_dpp_control(&p.up.symbol);
            }
            let (dq_down, dq_up) = self.hc8_dequant_route(&mut p, mh, true);
            let m_blocks = (mh as u32).div_ceil(64);
            ensure!(
                mode == MixMode::Combine
                    && out == MixOut::Bf16
                    && dq_down
                    && dq_up
                    && sm % 64 == 0
                    && sm > 0
                    && p.down.grid[1] == m_blocks
                    && p.up.grid[1] == m_blocks,
                "mix_sdma SP invariant violated at mh={mh} sm={sm}"
            );
            let hid_rows = if full_hid_out { m } else { mh };
            let (hid, injo) = if carry {
                let slot = (self.layer.max(0) as usize) % 2;
                (
                    self.arena.carry[slot].take(hid_rows * geo_w * 2)?,
                    self.arena.carry[slot].take(hid_rows * 4 * 2)?,
                )
            } else {
                (self.s(hid_rows * geo_w * 2)?, self.s(hid_rows * 4 * 2)?)
            };
            let hid_dst = if full_hid_out {
                hid + my_row0 * geo_w * 2
            } else {
                hid
            };
            let injo_dst = if full_hid_out {
                injo + my_row0 * 4 * 2
            } else {
                injo
            };
            let src_base = if src_is_full {
                src + my_row0 * geo_w * 2
            } else {
                src
            };
            let inj_base = match inj {
                Some(a) if src_is_full => a + my_row0 * 4 * 2,
                Some(a) => a,
                None => injo_dst,
            };
            let bi = self.s(m * geo_h * 2)?;
            let part = self.s(p.part_bytes)?;
            let rr = self.s(sm_max * 4 * 4)?;
            let cnta = self.z(u64::from(p.down_counters) * 4)?;
            let lora = self.s(sm_max * self.dims.hc_r * 2)?;
            let (wdown, wup) = if hc.w8 {
                let r_dim = self.dims.hc_r as usize;
                let wdown = self.hc8_dequant(
                    hc.wdown,
                    r_dim as u32,
                    geo_w as u32,
                    super::hc8::group(geo_w as usize) as u32,
                )?;
                let wup = self.hc8_dequant(
                    hc.wup,
                    geo_w as u32,
                    r_dim as u32,
                    super::hc8::group(r_dim) as u32,
                )?;
                (wdown, wup)
            } else {
                self.hc_weights(hc)?
            };
            let dsym = p.down.symbol.clone();
            let usym = p.up.symbol.clone();
            for k in 0..k_slices {
                let row0 = k * sm;
                let sm_k = if k + 1 == k_slices { mh - row0 } else { sm };
                let byte_off_k = row0 * sdma.format.row_bytes();
                let blk_k = sdma.out_base + row0 * geo_h * 2;
                // CP-wait for peer's SDMA slice before launching unpack_add (zero CU spin power).
                self.push_aux(RecAux::WaitValGte {
                    on_ar: false,
                    word: sdma.my_ready + k * 4,
                    value: sdma.seq,
                });
                self.run(
                    sdma.format.fold(),
                    [sm_k.min(64), 1, 1],
                    256,
                    vec![
                        Arg::P(sdma.my_scr_slot + byte_off_k),
                        Arg::P(sdma.loc_base + byte_off_k),
                        Arg::P(blk_k),
                        Arg::P(sdma.my_ready + k * 4),
                        Arg::P(if sdma.pull {
                            sdma.peer_ack
                        } else {
                            sdma.peer_ack + k * 4
                        }),
                        Arg::P(sdma.arr_cnt + k * 4),
                        Arg::I((sm_k * 32) as i32),
                        Arg::I(sm_k as i32),
                        Arg::L((sm_k * 1536) as i64),
                        Arg::I(sdma.seq as i32),
                    ],
                    Group::Ar,
                )?;
                let blocks_k = (sm_k as u32).div_ceil(64);
                let hid_k = hid_dst + row0 * geo_w * 2;
                self.run(
                    &dsym,
                    [
                        u64::from(p.down.grid[0]),
                        u64::from(blocks_k),
                        u64::from(p.down.grid[2]),
                    ],
                    u64::from(p.down.threads),
                    vec![
                        Arg::P(src_base + row0 * geo_w * 2),
                        Arg::P(blk_k),
                        Arg::P(inj_base + row0 * 4 * 2),
                        Arg::P(hid_k),
                        Arg::P(hc.w),
                        Arg::P(wdown),
                        Arg::P(hc.winj),
                        Arg::P(part),
                        Arg::P(rr),
                        Arg::P(cnta),
                        Arg::P(lora),
                        Arg::P(injo_dst + row0 * 4 * 2),
                        Arg::I(sm_k as i32),
                        Arg::I(p.sps as i32),
                        Arg::F(EPS),
                    ],
                    Group::Hc,
                )?;
                let bi_my_k = bi + (my_row0 + row0) * geo_h * 2;
                self.run(
                    &usym,
                    [
                        u64::from(p.up.grid[0]),
                        u64::from(blocks_k),
                        u64::from(p.up.grid[2]),
                    ],
                    u64::from(p.up.threads),
                    vec![
                        Arg::P(hid_k),
                        Arg::P(rr),
                        Arg::P(hc.w),
                        Arg::P(lora),
                        Arg::P(wup),
                        Arg::P(bi_my_k),
                        Arg::P(0),
                        Arg::P(0),
                        Arg::P(0),
                        Arg::P(0),
                        Arg::P(0),
                        Arg::I(sm_k as i32),
                    ],
                    Group::Hc,
                )?;
                // Pipelined exact BF16 AllGather: immediately SDMA-push local bi slice to peer!
                let up_word = sdma.my_bi_up_done + k * 4;
                self.push_aux(RecAux::WriteVal32 {
                    on_ar: false,
                    word: up_word,
                    value: sdma.seq,
                });
                self.push_aux(RecAux::WaitValGte {
                    on_ar: true,
                    word: up_word,
                    value: sdma.seq,
                });
                self.push_aux(RecAux::SdmaCopy {
                    dst: sdma.peer_scr_ag + row0 * geo_h * 2,
                    src: bi_my_k,
                    bytes: sm_k * geo_h * 2,
                });
                self.run_pub_ar(
                    "qw4_ar_sdma_signal",
                    [1, 1, 1],
                    64,
                    vec![Arg::P(sdma.peer_ag_ready + k * 4), Arg::I(sdma.seq as i32)],
                    Group::Ar,
                )?;
            }
            self.push_aux(RecAux::WriteVal32 {
                on_ar: true,
                word: sdma.my_ag_push_done,
                value: sdma.seq,
            });
            if sdma.pull {
                // Track A2: local unpack_add finished reading s.loc[0..rs_bytes_max]; release s.loc
                // for the next SDMA pull on ar_stream!
                self.push_aux(RecAux::WriteVal32 {
                    on_ar: false,
                    word: sdma.my_rx_ack,
                    value: sdma.seq,
                });
            }
            // Gather peer's bi slices into bi[peer_row0 .. peer_row0 + peer_m] via zero-CU CP waits.
            for k in 0..k_slices {
                let row0 = k * sm_peer;
                let sm_k = if k + 1 == k_slices {
                    peer_m - row0
                } else {
                    sm_peer
                };
                self.push_aux(RecAux::WaitValGte {
                    on_ar: false,
                    word: sdma.my_ag_ready + k * 4,
                    value: sdma.seq,
                });
                let n16 = sm_k * geo_h * 2 / 16;
                self.run(
                    "fn119b_copy",
                    [n16.div_ceil(256), 1, 1],
                    256,
                    vec![
                        Arg::P(sdma.my_scr_ag + row0 * geo_h * 2),
                        Arg::P(bi + (peer_row0 + row0) * geo_h * 2),
                        Arg::I(i32::try_from(n16)?),
                    ],
                    Group::Ar,
                )?;
            }
            self.run(
                "qw4_ar_sdma_signal",
                [1, 1, 1],
                64,
                vec![Arg::P(sdma.peer_ag_ack), Arg::I(sdma.seq as i32)],
                Group::Ar,
            )?;
            self.push_aux(RecAux::WaitValGte {
                on_ar: false,
                word: sdma.my_ag_push_done,
                value: sdma.seq,
            });
            self.sdma_added += 5 * k_slices as i32 - 1;
            return Ok(MixOutBufs {
                hid,
                injo,
                bi,
                q8: 0,
                scale: 0,
            });
        }
        let k_slices = u64::from(sdma.slices);
        let sm = sdma.sm;
        let sm_max = sm.max(m - (k_slices - 1) * sm);
        let mut p = self
            .rules
            .mix_plan_at(mode, out, self.rm(m) as u32, m as u32)?;
        if self.route_form == moe::RouteForm::Shipped {
            p.down.symbol = hc_dpp_control(&p.down.symbol);
            p.up.symbol = hc_dpp_control(&p.up.symbol);
        }
        let (dq_down, dq_up) = if hc.w8 {
            self.hc8_dequant_route(&mut p, m, true)
        } else {
            (false, false)
        };
        // Fast sliced path requires dq_down + dq_up (fn179_down + p4s_up) with 64-row y-blocks.
        let m_blocks = (m as u32).div_ceil(64);
        let can_slice = mode == MixMode::Combine
            && hc.w8
            && dq_down
            && dq_up
            && sm % 64 == 0
            && sm > 0
            && p.down.grid[1] == m_blocks
            && p.up.grid[1] == m_blocks;
        if !can_slice {
            // Safe fallback: unpack all slices first, then run standard `mix`.
            self.sdma_added += k_slices as i32;
            for k in 0..k_slices {
                let row0 = k * sm;
                let sm_k = if k + 1 == k_slices { m - row0 } else { sm };
                let byte_off_k = row0 * sdma.format.row_bytes();
                self.run(
                    sdma.format.fold(),
                    [sm_k.min(64), 1, 1],
                    256,
                    vec![
                        Arg::P(sdma.my_scr_slot + byte_off_k),
                        Arg::P(sdma.loc_base + byte_off_k),
                        Arg::P(sdma.out_base + row0 * geo_h * 2),
                        Arg::P(sdma.my_ready + k * 4),
                        Arg::P(if sdma.pull {
                            sdma.peer_ack
                        } else {
                            sdma.peer_ack + k * 4
                        }),
                        Arg::P(sdma.arr_cnt + k * 4),
                        Arg::I((sm_k * 32) as i32),
                        Arg::I(sm_k as i32),
                        Arg::L((sm_k * 1536) as i64),
                        Arg::I(sdma.seq as i32),
                    ],
                    Group::Ar,
                )?;
            }
            return self.mix(
                hc,
                mode,
                out,
                m,
                src,
                Some(sdma.out_base),
                inj,
                carry,
                None,
            );
        }
        let (hid, injo) = if carry {
            let slot = (self.layer.max(0) as usize) % 2;
            (
                self.arena.carry[slot].take(m * geo_w * 2)?,
                self.arena.carry[slot].take(m * 4 * 2)?,
            )
        } else {
            (self.s(m * geo_w * 2)?, self.s(m * 4 * 2)?)
        };
        let bi = self.s(m * geo_h * 2)?;
        let (q8, scale, amax, cntb) = if out == MixOut::Bf16 {
            (0, 0, 0, 0)
        } else {
            (
                self.s(p.q8_bytes)?,
                self.s(m * 4)?,
                self.s(p.amax_bytes)?,
                self.z(u64::from(p.up_counters) * 4)?,
            )
        };
        // Per-slice scratch reused across slices (stays hot inside 64 MiB Infinity Cache!).
        // Both `cnta` (fn179_down line 491) and `cntb` (p4s_up line 708) self-reset to 0 after
        // every launch, so allocating each ONCE matches `mix()`'s exact `arena.zero` budget!
        let part = self.s(p.part_bytes)?;
        let rr = self.s(sm_max * 4 * 4)?;
        let cnta = self.z(u64::from(p.down_counters) * 4)?;
        let lora = self.s(sm_max * self.dims.hc_r * 2)?;
        // Dequantize wdown and wup ONCE while slice 0 is in flight over SDMA!
        let r_dim = self.dims.hc_r as usize;
        let wdown = self.hc8_dequant(
            hc.wdown,
            r_dim as u32,
            geo_w as u32,
            super::hc8::group(geo_w as usize) as u32,
        )?;
        let wup = self.hc8_dequant(
            hc.wup,
            geo_w as u32,
            r_dim as u32,
            super::hc8::group(r_dim) as u32,
        )?;
        let dsym = p.down.symbol.clone();
        let usym = p.up.symbol.clone();
        self.sdma_added += 3 * k_slices as i32 - 2;
        let inj_base = inj.unwrap_or(injo);
        for k in 0..k_slices {
            let row0 = k * sm;
            let sm_k = if k + 1 == k_slices { m - row0 } else { sm };
            let byte_off_k = row0 * sdma.format.row_bytes();
            let blk_k = sdma.out_base + row0 * geo_h * 2;
            // CP-wait for peer's SDMA slice before launching unpack_add (zero CU spin power).
            self.push_aux(RecAux::WaitValGte {
                on_ar: false,
                word: sdma.my_ready + k * 4,
                value: sdma.seq,
            });
            self.run(
                sdma.format.fold(),
                [sm_k.min(64), 1, 1],
                256,
                vec![
                    Arg::P(sdma.my_scr_slot + byte_off_k),
                    Arg::P(sdma.loc_base + byte_off_k),
                    Arg::P(blk_k),
                    Arg::P(sdma.my_ready + k * 4),
                    Arg::P(sdma.peer_ack + k * 4),
                    Arg::P(sdma.arr_cnt + k * 4),
                    Arg::I((sm_k * 32) as i32),
                    Arg::I(sm_k as i32),
                    Arg::L((sm_k * 1536) as i64),
                    Arg::I(sdma.seq as i32),
                ],
                Group::Ar,
            )?;
            let blocks_k = (sm_k as u32).div_ceil(64);
            let hid_k = hid + row0 * geo_w * 2;
            self.run(
                &dsym,
                [
                    u64::from(p.down.grid[0]),
                    u64::from(blocks_k),
                    u64::from(p.down.grid[2]),
                ],
                u64::from(p.down.threads),
                vec![
                    Arg::P(src + row0 * geo_w * 2),
                    Arg::P(blk_k),
                    Arg::P(inj_base + row0 * 4 * 2),
                    Arg::P(hid_k),
                    Arg::P(hc.w),
                    Arg::P(wdown),
                    Arg::P(hc.winj),
                    Arg::P(part),
                    Arg::P(rr),
                    Arg::P(cnta),
                    Arg::P(lora),
                    Arg::P(injo + row0 * 4 * 2),
                    Arg::I(sm_k as i32),
                    Arg::I(p.sps as i32),
                    Arg::F(EPS),
                ],
                Group::Hc,
            )?;
            self.run(
                &usym,
                [
                    u64::from(p.up.grid[0]),
                    u64::from(blocks_k),
                    u64::from(p.up.grid[2]),
                ],
                u64::from(p.up.threads),
                vec![
                    Arg::P(hid_k),
                    Arg::P(rr),
                    Arg::P(hc.w),
                    Arg::P(lora),
                    Arg::P(wup),
                    Arg::P(bi + row0 * geo_h * 2),
                    Arg::P(if out == MixOut::Bf16 { 0 } else { q8 + row0 * geo_h }),
                    Arg::P(if out == MixOut::Bf16 { 0 } else { scale + row0 * 4 }),
                    Arg::P(amax),
                    Arg::P(cntb),
                    Arg::P(0),
                    Arg::I(sm_k as i32),
                ],
                Group::Hc,
            )?;
        }
        Ok(MixOutBufs {
            hid,
            injo,
            bi,
            q8,
            scale,
        })
    }

    /// The materialized residual (capture only): `bf16(res + blk * 2 sigmoid(inj / 4))`.
    pub fn materialize(&mut self, p: &Pending, m: u64, out: u64) -> anyhow::Result<()> {
        let geo_w = self.dims.w;
        let was = self.capture;
        self.capture = true;
        let r = self.run(
            "fn_hc_combine",
            [cdiv(m * geo_w / 8, 256), 1, 1],
            256,
            vec![
                Arg::P(p.hid),
                Arg::P(p.mo),
                Arg::P(p.injo),
                Arg::P(out),
                Arg::I(m as i32),
            ],
            Group::Hc,
        );
        self.capture = was;
        r
    }

    /// Forward-pass HC combine (`fn_hc_combine`, non-capture) for looped core boundaries.
    pub fn materialize_fwd(&mut self, p: &Pending, m: u64, out: u64) -> anyhow::Result<()> {
        ensure!(
            p.sdma.is_none(),
            "materialize_fwd requires a fully reduced Pending (pending SDMA transfer not allowed)"
        );
        let w = self.dims.w;
        self.run(
            "fn_hc_combine",
            [cdiv(m * w / 8, 256), 1, 1],
            256,
            vec![
                Arg::P(p.hid),
                Arg::P(p.mo),
                Arg::P(p.injo),
                Arg::P(out),
                Arg::I(m as i32),
            ],
            Group::Hc,
        )
    }

    // ------------------------------------------------------------------------ Looped Flash-Next ops
    fn lora_add(
        &mut self,
        sl: &super::looped::LoraSliceW,
        x: u64,
        out: u64,
        m: u64,
        ld_out: u64,
        meta: u64,
        group: Group,
    ) -> anyhow::Result<()> {
        let h = self.s(m * u64::from(sl.r) * 2)?;
        self.run(
            "fn_lora_proj_a_bf16",
            [u64::from(sl.r), m, 1],
            256,
            vec![
                Arg::P(x),
                Arg::P(sl.a),
                Arg::P(h),
                Arg::I(m as i32),
                Arg::I(sl.k as i32),
                Arg::I(sl.r as i32),
            ],
            group,
        )?;
        self.run(
            "fn_lora_add_b_bf16",
            [cdiv(u64::from(sl.n), 256), m, 1],
            256,
            vec![
                Arg::P(h),
                Arg::P(sl.b_t),
                Arg::P(out),
                Arg::P(meta),
                Arg::I(m as i32),
                Arg::I(sl.r as i32),
                Arg::I(sl.n as i32),
                Arg::I(sl.col_off as i32),
                Arg::I(ld_out as i32),
            ],
            group,
        )?;
        self.loop_added += 2;
        Ok(())
    }

    fn lora_shared_down_add(
        &mut self,
        sl: &super::looped::LoraSliceW,
        gu: u64,
        y: u64,
        meta: u64,
        m: u64,
    ) -> anyhow::Result<()> {
        let h = self.s(m * u64::from(sl.r) * 2)?;
        self.run(
            "fn_lora_shared_down_proj_a_bf16",
            [u64::from(sl.r), m, 1],
            256,
            vec![
                Arg::P(gu),
                Arg::P(meta),
                Arg::P(sl.a),
                Arg::P(h),
                Arg::I(m as i32),
                Arg::I(sl.k as i32),
                Arg::I(sl.r as i32),
            ],
            Group::Moe,
        )?;
        self.run(
            "fn_lora_add_b_bf16",
            [cdiv(u64::from(sl.n), 256), m, 1],
            256,
            vec![
                Arg::P(h),
                Arg::P(sl.b_t),
                Arg::P(y),
                Arg::P(meta),
                Arg::I(m as i32),
                Arg::I(sl.r as i32),
                Arg::I(sl.n as i32),
                Arg::I(sl.col_off as i32),
                Arg::I(self.dims.h as i32),
            ],
            Group::Moe,
        )?;
        self.loop_added += 2;
        Ok(())
    }

    /// Emit `HCPreFoldedWorkspaceEntry(anchor, s_prev) -> out` (`[m, W]` BF16), tiled in chunks
    /// of <= 512 rows so FP32 scratch stays <= 42 MiB even at `max_chunk = 8192`.
    pub fn loop_workspace_entry(
        &mut self,
        w: &super::looped::EntryW,
        anchor: u64,
        s_prev: u64,
        out: u64,
        m: u64,
    ) -> anyhow::Result<()> {
        const TILE: u64 = 512;
        let w_dim = self.dims.w;
        let mut r0 = 0u64;
        while r0 < m {
            let tm = (m - r0).min(TILE);
            self.arena.new_layer();
            let cat = self.s(tm * 2 * w_dim * 4)?;
            let a_rms = self.s(tm * 4 * 4)?;
            let h = self.s(tm * u64::from(w.rank) * 4)?;
            let row_off = r0 * w_dim * 2;
            self.run(
                "fn_loop_entry_norm_f32",
                [tm, 4, 1],
                256,
                vec![
                    Arg::P(s_prev + row_off),
                    Arg::P(anchor + row_off),
                    Arg::P(w.norm_s),
                    Arg::P(w.norm_a),
                    Arg::P(cat),
                    Arg::P(a_rms),
                    Arg::I(tm as i32),
                    Arg::F(EPS),
                ],
                Group::Hc,
            )?;
            self.run(
                "fn_loop_f32_gemm_nt",
                [u64::from(w.rank), tm, 1],
                256,
                vec![
                    Arg::P(cat),
                    Arg::P(w.entry_a),
                    Arg::P(h),
                    Arg::I(tm as i32),
                    Arg::I((2 * w_dim) as i32),
                    Arg::I(w.rank as i32),
                ],
                Group::Hc,
            )?;
            self.run(
                "fn_loop_entry_out_bf16",
                [cdiv(w_dim, 256), tm, 1],
                256,
                vec![
                    Arg::P(anchor + row_off),
                    Arg::P(cat),
                    Arg::P(a_rms),
                    Arg::P(h),
                    Arg::P(w.entry_b_t),
                    Arg::P(w.tanh_gs),
                    Arg::P(w.gm),
                    Arg::P(out + row_off),
                    Arg::I(tm as i32),
                    Arg::I(w.rank as i32),
                ],
                Group::Hc,
            )?;
            r0 += tm;
        }
        Ok(())
    }

    /// Emit `HCPreFoldedCrossPassMixer(x, m_prev) -> out` (`[m, W]` BF16; `x == out` safe), tiled.
    pub fn loop_cross_pass_mixer(
        &mut self,
        w: &super::looped::MixerLoopW,
        x: u64,
        m_prev: u64,
        out: u64,
        m: u64,
    ) -> anyhow::Result<()> {
        const TILE: u64 = 512;
        let w_dim = self.dims.w;
        let mut r0 = 0u64;
        while r0 < m {
            let tm = (m - r0).min(TILE);
            self.arena.new_layer();
            let u = self.s(tm * w_dim * 4)?;
            let h = self.s(tm * u64::from(w.rank) * 4)?;
            let row_off = r0 * w_dim * 2;
            self.run(
                "fn_loop_mixer_norm_f32",
                [tm, 4, 1],
                256,
                vec![
                    Arg::P(m_prev + row_off),
                    Arg::P(w.norm),
                    Arg::P(u),
                    Arg::I(tm as i32),
                    Arg::F(EPS),
                ],
                Group::Hc,
            )?;
            self.run(
                "fn_loop_f32_gemm_nt",
                [u64::from(w.rank), tm, 1],
                256,
                vec![
                    Arg::P(u),
                    Arg::P(w.mix_a),
                    Arg::P(h),
                    Arg::I(tm as i32),
                    Arg::I(w_dim as i32),
                    Arg::I(w.rank as i32),
                ],
                Group::Hc,
            )?;
            self.run(
                "fn_loop_mixer_out_bf16",
                [cdiv(w_dim, 256), tm, 1],
                256,
                vec![
                    Arg::P(x + row_off),
                    Arg::P(h),
                    Arg::P(w.mix_b_t),
                    Arg::P(w.g_eff),
                    Arg::P(w.dk_eff),
                    Arg::P(out + row_off),
                    Arg::I(tm as i32),
                    Arg::I(w.rank as i32),
                ],
                Group::Hc,
            )?;
            r0 += tm;
        }
        Ok(())
    }

    /// Emit in-place FP32 LoopCD-Hidden on `m_curr` against `m_ref` (`[m, W]` BF16).
    pub fn loop_cd_hidden(
        &mut self,
        m_curr: u64,
        m_ref: u64,
        m: u64,
        omega: f32,
        rms_match: bool,
    ) -> anyhow::Result<()> {
        if omega == 0.0 {
            return Ok(());
        }
        self.run(
            "fn_loop_cd_hidden_bf16",
            [m, 1, 1],
            256,
            vec![
                Arg::P(m_curr),
                Arg::P(m_ref),
                Arg::I(m as i32),
                Arg::F(omega),
                Arg::I(i32::from(rms_match)),
                Arg::F(EPS),
            ],
            Group::Hc,
        )
    }

    // ------------------------------------------------------------------------ GDN core
    fn gdn_core(
        &mut self,
        mx: &MixerW,
        bi: u64,
        m: u64,
        st: &LayerState,
        cc: &ChunkConsts,
    ) -> anyhow::Result<u64> {
        let geo_h = self.dims.h;
        let MixerW::Gdn {
            win,
            conv,
            alog,
            dtb,
            nw,
            wout,
        } = *mx
        else {
            unreachable!()
        };
        let dm = self.dims;
        let (gn, hv, hk) = (dm.gn, dm.hv, dm.hk);
        // FN120c: the GDN tail's first record (`df_fold` takes the records from here)
        let r0 = self.recs.len();
        let o = self.s(m * gn * 2)?;
        if let Some(t) = self.t8_cur {
            // FN61c: qkvz at W8A8 into the merged row (stride gn), in_proj_ba bf16 after it
            let pre = dm.conv + dm.zn;
            ensure!(t.n == pre, "W8 in_proj rows {} vs {pre}", t.n);
            // FN86b family 4: quant + suffix in one launch when on
            let sfx = if t.sfx != 0 {
                t.sfx
            } else {
                win + pre * geo_h * 2
            };
            self.w8_merged(bi, &t, sfx, o, m, pre, gn - pre, geo_h, gn)?;
        } else {
            self.gemm(
                &format!("gdn.in_proj.{}", dm.tps()),
                bi,
                win,
                o,
                m,
                gn,
                geo_h,
                Group::Proj,
            )?;
        }
        if let Some(lora) = self.lora {
            for sl in lora.attn_in.iter().flatten() {
                self.lora_add(sl, bi, o, m, gn, 0, Group::Proj)?;
            }
        }
        let q = self.s(m * hk * 128 * 2)?;
        let k = self.s(m * hk * 128 * 2)?;
        let v = self.s(m * hv * 128 * 2)?;
        let g = self.s(m * hv * 4)?;
        let beta = self.s(m * hv * 4)?;
        let a = self.s(m * hv * 64 * 2)?;
        let core = self.s(m * hv * 128 * 2)?;
        let nch = cdiv(m, 64) + 1;
        let (b_off, a_off) = (dm.conv + dm.zn, dm.conv + dm.zn + hv);
        let l = |x: u64| Arg::L(x as i64);
        // FN86c family 5: the fc decode update with family 1's norm + act quant in its tail (one
        // launch fewer); the norm's buffers are taken here, in the chain's order (nrm, out, q8, s8:
        // nothing between the update and the norm takes arena bytes)
        let zs = if self.ctl == Ctl::SwapArg {
            gn + 128
        } else {
            gn
        };
        let f5 = cc.decode
            && cc.tree.is_none()
            && self.t8_cur.is_some()
            && self.rules.kernels.gdn_norm_bf16_sigmoid
                == saber_kernels::flashnext::fuse86::GDN_NORM
            && self.fuse86 & saber_kernels::flashnext::fuse86::F1 != 0
            && self.i8r_f1_ok(m)
            && self.gdn_decode_fc(m, cc)
            // I8-TRUNK-B4: had2048 only has the fused update twin (cross-head arrival counter);
            // had128 (`i8r_b128`) now also has the recurrent twin `I8R_F5_REC_B128` for b=4..8.
            && !(self.rules.hc.i8r
                && !self.rules.hc.i8r_b128
                && Self::i8r_p_fuses(m, geo_h, dm.zn)
                && self.rm(m) * hv > FUSED_MAX_ITEMS)
            && self.fuse86_site(saber_kernels::flashnext::fuse86::F5);
        let tree_nr8b = cc.decode
            && cc.tree.is_some()
            && self.t8_cur.is_some()
            && self.rules.hc.i8r
            && self.rules.hc.i8r_b128
            && (Self::i8r_p_fuses(m, geo_h, dm.zn) || dm.zn % 128 == 0)
            && self.rules.kernels.gdn_norm_bf16_sigmoid
                == saber_kernels::flashnext::fuse86::GDN_NORM
            && self.fuse86 & saber_kernels::flashnext::fuse86::F1 != 0
            && self.i8r_f1_ok(m)
            && self.fuse86_site(saber_kernels::flashnext::fuse86::F5);
        let f5bufs = if f5 || tree_nr8b {
            ensure!(
                dm.zn == hv * 128,
                "family 5: the norm's N {} is the update's {hv} heads x 128",
                dm.zn
            );
            let nrm = self.s(m * dm.zn * 2)?;
            let out = self.s(m * geo_h * 2)?;
            let (q8, s8) = (self.s(m * dm.zn)?, self.s(m * (dm.zn / 128) * 4)?);
            Some((nrm, out, q8, s8))
        } else {
            None
        };
        let f1_r8 = self.rules.hc.i8r
            && (Self::i8r_p_fuses(m, geo_h, dm.zn)
                || (self.rules.hc.i8r_b128 && dm.zn % 128 == 0));
        // I8-TRUNK-B4/B6: family 5's twin writes the out_proj's rotated int8 row. Under had128
        // (`i8r_b128`) both the fused twin (b <= 2) and the recurrent twin `I8R_F5_REC_B128`
        // (b = 3..8, m > 16) emit rotated int8 into (q8, s8) whenever `f1_r8` will consume it.
        let i8r_f5 = self
            .t8_cur
            .filter(|_| f1_r8 && (self.rules.hc.i8r_b128 || Self::i8r_fuses(m, geo_h, dm.zn)))
            .map(|t| (t.sgo, cc.bar + I8R_F5_CTR));
        ensure!(
            f5bufs.is_none() || !f1_r8 || i8r_f5.is_some(),
            "family 5 / tree_nr8b under f1_r8 (m={m}) must emit rotated int8"
        );
        if cc.decode {
            let nq = f5bufs.map(|(nrm, _, q8, s8)| F5Tail {
                z: o + 2 * dm.conv,
                zs,
                nw,
                nrm,
                q8,
                s8,
                i8: i8r_f5,
            });
            self.gdn_decode(mx, o, q, k, v, core, m, st, cc, nq)?;
        } else {
            let ragged = cc.b > 1 && cc.h0_idx != 0;
            let nch_pf = if ragged {
                u64::from(cc.gdn_chunks)
            } else {
                nch
            };
            self.run(
                "saber_gdn_conv_prep_w4_h128_hpb8_ab1",
                [nch_pf, dm.conv / 1024, 1],
                256,
                vec![
                    Arg::P(o),
                    l(gn),
                    Arg::P(conv),
                    Arg::P(0),
                    Arg::P(st.cst),
                    l(self.conv_slot * dm.conv),
                    l(self.conv_l),
                    l(1),
                    Arg::P(if ragged { cc.cidx } else { cc.zero1 }),
                    l(1),
                    Arg::P(cc.hi8),
                    Arg::P(o + 2 * a_off),
                    Arg::P(o + 2 * b_off),
                    l(gn),
                    Arg::P(alog),
                    Arg::P(dtb),
                    Arg::P(q),
                    Arg::P(k),
                    Arg::P(v),
                    Arg::P(g),
                    Arg::P(beta),
                    Arg::P(cc.cu),
                    Arg::I(if ragged { cc.b as i32 } else { 1 }),
                    Arg::I(hv as i32),
                    Arg::I(hk as i32),
                    Arg::F(20.0),
                ],
                Group::Core,
            )?;
            // QW4-WP6: the solve's v heads a k head (R = H / Hg) is its template (Flash-Next 48 / 16 =
            // 3; Qwen4 32 / 16 = 2): the symbol at the geometry's ratio
            ensure!(
                hk > 0 && hv % hk == 0 && [1, 2, 3, 4, 6, 8].contains(&(hv / hk)),
                "the GDN solve has no body at {hv} v heads over {hk} k heads"
            );
            let kkt = format!("saber_gdn_kkt_solve_k128_c64_r{}", hv / hk);
            self.run(
                &kkt,
                [nch_pf, hk, 1],
                128,
                vec![
                    Arg::P(k),
                    Arg::P(beta),
                    Arg::P(g),
                    Arg::P(a),
                    Arg::P(cc.cu),
                    Arg::I(if ragged { cc.b as i32 } else { 1 }),
                    Arg::I(hv as i32),
                    Arg::I(hk as i32),
                ],
                Group::Core,
            )?;
            let h0 = st.h[(cc.chunk % 2) as usize];
            let ht = st.h[((cc.chunk + 1) % 2) as usize];
            let (scan_sym, scan_bv) = if ragged {
                ensure!(
                    self.ctl != Ctl::CertifiedScan && cc.h0_idx != 0 && cc.ht_idx != 0,
                    "batched ragged prefill requires exact xg scan with h0_idx/ht_idx"
                );
                if hv <= 16 {
                    (
                        if self.state_f32 {
                            "fn_gdn_chunk_scan_xg_idx_k128_v32_c64"
                        } else {
                            "fn_gdn_chunk_scan_xg_idx_f16s_k128_v32_c64"
                        },
                        4,
                    )
                } else if self.state_f32 {
                    ("fn_gdn_chunk_scan_xg_idx_k128_v128_c64", 2)
                } else {
                    ("fn_gdn_chunk_scan_xg_idx_f16s_k128_v128_c64", 2)
                }
            } else if self.ctl == Ctl::CertifiedScan {
                ensure!(
                    !self.state_f32,
                    "the certified-scan control runs the f16 state"
                );
                ("saber_gdn_chunk_scan_f16s_k128_v128_c64", 2)
            } else if hv <= 16 {
                // QW4-W2: 32-wide V quarters -> 4 * hv = 64 WGs on 64-CU gfx1201 (100% CU util, bit-exact).
                (
                    if self.state_f32 {
                        "fn_gdn_chunk_scan_xg_k128_v32_c64"
                    } else {
                        "fn_gdn_chunk_scan_xg_f16s_k128_v32_c64"
                    },
                    4,
                )
            } else if self.state_f32 {
                ("fn_gdn_chunk_scan_xg_k128_v128_c64", 2)
            } else {
                ("fn_gdn_chunk_scan_xg_f16s_k128_v128_c64", 2)
            };
            let mut scan_args = vec![
                Arg::P(q),
                Arg::P(k),
                Arg::P(v),
                Arg::P(a),
                Arg::P(g),
                Arg::P(beta),
                Arg::P(h0),
                Arg::P(core),
                Arg::P(ht),
                Arg::P(cc.cu),
                Arg::I(hv as i32),
                Arg::I(hk as i32),
                Arg::F(1.0 / (128f32).sqrt()),
            ];
            if ragged {
                scan_args.push(Arg::P(cc.h0_idx));
                scan_args.push(Arg::P(cc.ht_idx));
            }
            self.run(
                scan_sym,
                [scan_bv, hv, if ragged { u64::from(cc.b) } else { 1 }],
                256,
                scan_args,
                Group::Core,
            )?;
            if self.layer == self.tap_layer {
                let sb = if self.state_f32 { 4 } else { 2 };
                for (n, a_, b_) in [
                    ("bi", bi, m * geo_h * 2),
                    ("inproj", o, m * gn * 2),
                    ("q", q, m * hk * 128 * 2),
                    ("k", k, m * hk * 128 * 2),
                    ("v", v, m * hv * 128 * 2),
                    ("g", g, m * hv * 4),
                    ("beta", beta, m * hv * 4),
                    ("a", a, m * hv * 64 * 2),
                    ("h0", h0, hv * 128 * 128 * sb),
                    ("ht", ht, hv * 128 * 128 * sb),
                    ("core", core, m * hv * 128 * 2),
                ] {
                    self.taps.push((n.to_string(), a_, b_));
                }
            }
        }
        let nrm = match f5bufs {
            Some((nrm, ..)) => nrm,
            None => self.s(m * dm.zn * 2)?,
        };
        // FN86b family 1: the gated norm + the W8 out_proj's act quant as ONE launch (the norm's
        // bf16 output still stored; the arena takes nrm, out, q, s in the chain's order)
        if let Some(t) = self.t8_cur.filter(|_| {
            self.rules.kernels.gdn_norm_bf16_sigmoid == saber_kernels::flashnext::fuse86::GDN_NORM
                && self.i8r_f1_ok(m)
        }) {
            if self.fuse86_site(saber_kernels::flashnext::fuse86::F1) {
                ensure!(
                    dm.zn % 128 == 0 && dm.zn / 8 <= 5 * 256,
                    "family 1: the norm's N {} in 128 groups of <= 5 x 256 lanes",
                    dm.zn
                );
                let (out, q8, s8) = match f5bufs {
                    // FN86c family 5: the update's tail wrote nrm, q8, s8
                    Some((_, out, q8, s8)) => (out, q8, s8),
                    None if f1_r8 => {
                        // I8-TRUNK-B4 / QW4-W2: family 1's twin writes the rotated int8 row into q8 / s8
                        let out = self.s(m * geo_h * 2)?;
                        let (q8, s8) = (self.s(m * dm.zn)?, self.s(m * (dm.zn / 128) * 4)?);
                        self.run(
                            self.i8r_sym(I8R_F1_R8, I8R_F1_R8_B128),
                            [m, 1, 1],
                            256,
                            vec![
                                Arg::P(core),
                                Arg::P(o + 2 * dm.conv),
                                l(zs),
                                Arg::P(nw),
                                Arg::P(if self.rules.hc.i8r_b128 && self.layer != self.tap_layer {
                                    0
                                } else {
                                    nrm
                                }),
                                Arg::P(q8),
                                Arg::P(s8),
                                Arg::I(dm.zn as i32),
                                Arg::F(EPS),
                                Arg::P(t.sgo),
                            ],
                            Group::Core,
                        )?;
                        (out, q8, s8)
                    }
                    None => {
                        let out = self.s(m * geo_h * 2)?;
                        let (q8, s8) = (self.s(m * dm.zn)?, self.s(m * (dm.zn / 128) * 4)?);
                        self.run(
                            saber_kernels::flashnext::fuse86::GDN_NORM_Q8,
                            [m, 1, 1],
                            256,
                            vec![
                                Arg::P(core),
                                Arg::P(o + 2 * dm.conv),
                                l(zs),
                                Arg::P(nw),
                                Arg::P(nrm),
                                Arg::P(q8),
                                Arg::P(s8),
                                Arg::I(dm.zn as i32),
                                Arg::F(EPS),
                            ],
                            Group::Core,
                        )?;
                        (out, q8, s8)
                    }
                };
                if f1_r8 {
                    if Self::i8r_p_fuses(m, geo_h, dm.zn) {
                        // I8-TRUNK-B4: family 5's / family 1's twin wrote the rotated int8 row into q8 / s8
                        self.i8r_out_p(q8, s8, &t, out, m, geo_h, dm.zn)?;
                    } else {
                        // QW4-W2 + Track A1: prefill m > 64 -> multi-row iu8 GEMM directly on q8 / s8 (optionally row-sliced with SP SDMA)
                        self.i8r_gemm_q_sdma_out(q8, s8, t.wo, t.so, out, m, dm.zn)?;
                    }
                } else if self.rules.hc.i8r {
                    // I8-TRUNK-B3: the producer's bf16 row, rotated in the GEMM's prologue
                    let _ = (q8, s8);
                    self.i8r_out(nrm, &t, out, m, geo_h, dm.zn, false)?;
                } else {
                    self.w8_gemm_q(q8, s8, t.wo, t.so, out, m, geo_h, dm.zn, geo_h, Group::Proj)?;
                }
                if let Some(sl) = self.lora.and_then(|l| l.attn_out) {
                    self.lora_add(&sl, nrm, out, m, geo_h, 0, Group::Proj)?;
                }
                if self.lora.is_none() {
                    self.df_fold(r0)?;
                }
                if self.layer == self.tap_layer {
                    self.taps.push(("nrm".into(), nrm, m * dm.zn * 2));
                    self.taps.push(("out".into(), out, m * geo_h * 2));
                }
                return Ok(out);
            }
        }
        ensure!(f5bufs.is_none(), "family 5 runs inside family 1's site");
        self.run(
            &self.rules.kernels.gdn_norm_bf16_sigmoid.clone(),
            [m, 1, 1],
            256,
            vec![
                Arg::P(core),
                Arg::P(o + 2 * dm.conv),
                l(zs),
                Arg::P(nw),
                Arg::P(nrm),
                Arg::I(dm.zn as i32),
                Arg::F(EPS),
            ],
            Group::Core,
        )?;
        let out = self.s(m * geo_h * 2)?;
        if let Some(t) = self.t8_cur.filter(|_| self.rules.hc.i8r) {
            self.i8r_out(nrm, &t, out, m, geo_h, dm.zn, true)?;
        } else if let Some(t) = self.t8_cur {
            self.w8_gemm(nrm, t.wo, t.so, out, m, geo_h, dm.zn, geo_h, Group::Proj)?;
        } else {
            self.gemm(
                &format!("gdn.out_proj.{}", dm.tps()),
                nrm,
                wout,
                out,
                m,
                geo_h,
                dm.zn,
                Group::Proj,
            )?;
        }
        if let Some(sl) = self.lora.and_then(|l| l.attn_out) {
            self.lora_add(&sl, nrm, out, m, geo_h, 0, Group::Proj)?;
        }
        if self.layer == self.tap_layer {
            self.taps.push(("nrm".into(), nrm, m * dm.zn * 2));
            self.taps.push(("out".into(), out, m * geo_h * 2));
        }
        Ok(out)
    }

    /// The GDN decode form (FN13): one row per sequence, the state in place at slot `s + 1`.
    /// `b * hv <= fused_max_items` (32): the fused update (conv + grid barrier + recurrent, one
    /// launch); above it the conv_update + recurrent_update PAIR (layer_graph's decode law). Both
    /// take ONE decay exponent per token (`eg = e^g`, g <= 0 -- FN9b's safe form; no split, no
    /// clamp).
    #[allow(clippy::too_many_arguments)]
    /// FN86c: whether this decode / verify GDN update runs the f16-carry (`fc`) bodies -- the only
    /// bodies family 5 derives (`gdn_decode`'s own predicate).
    fn gdn_decode_fc(&self, m: u64, cc: &ChunkConsts) -> bool {
        self.route_m.is_some() && u64::from(cc.w.max(1)) > 1 && m % u64::from(cc.w.max(1)) == 0
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_decode(
        &mut self,
        mx: &MixerW,
        o: u64,
        q: u64,
        k: u64,
        v: u64,
        core: u64,
        m: u64,
        st: &LayerState,
        cc: &ChunkConsts,
        nq: Option<F5Tail>,
    ) -> anyhow::Result<()> {
        let MixerW::Gdn {
            conv, alog, dtb, ..
        } = *mx
        else {
            unreachable!()
        };
        let dm = self.dims;
        let (gn, hv, hk) = (dm.gn, dm.hv, dm.hk);
        let (b_off, a_off) = (dm.conv + dm.zn, dm.conv + dm.zn + hv);
        let l = |x: u64| Arg::L(x as i64);
        let i = |x: u64| Arg::I(x as i32);
        let scale = 1.0 / (128f32).sqrt();
        // FN15b: a verify step (w rows per sequence) runs the conv window at `3 + w - 1`, starts
        // from `naccept - 1`, and keeps one GDN snapshot per row (`sidx` stride w)
        let w = u64::from(cc.w.max(1));
        let nseq = m / w;
        ensure!(
            nseq * w == m,
            "decode: {m} rows are not whole windows of {w}"
        );
        let (csl, stl) = (self.conv_l, 3 + w - 1);
        // FN16: the snapshot table's stride (every snapshot of a sequence; == w when pw == w)
        let sstride = u64::from(cc.pw.max(cc.w).max(1));
        ensure!(stl <= csl, "a width-{w} window over a conv state of {csl}");
        if let Some(tr) = cc.tree {
            ensure!(
                (1..=2).contains(&nseq) && w == u64::from(tr.rows),
                "tree GDN decode: nseq {nseq} w {w} rows {}",
                tr.rows
            );
            let gdn_l = (0..self.layer as u32)
                .filter(|&x| super::plan::kind(x) != saber_model::qwen4_exp::LayerKind::Qsa)
                .count() as u64;
            // QW4-W4b + Item 2: parallel-row tree conv (4 waves/unit x nseq*32 WGs -> 64 WGs at b=2).
            self.run(
                "qw4_gdn_conv_tree_w4_h128_p4",
                [nseq, 2 * hk + hv, 1],
                128,
                vec![
                    Arg::P(o),
                    l(gn),
                    Arg::P(conv),
                    Arg::P(0),
                    Arg::P(st.cst),
                    l(self.conv_slot * dm.conv),
                    l(csl),
                    l(1),
                    i(stl),
                    Arg::P(cc.cidx),
                    l(1),
                    Arg::P(tr.hsrc),
                    Arg::P(tr.tsrc),
                    Arg::P(q),
                    Arg::P(k),
                    Arg::P(v),
                    Arg::P(cc.cu),
                    i(hv),
                    i(hk),
                    i(w),
                ],
                Group::Core,
            )?;
            let ts_head = saber_engine::spec_tree::tree_record_bytes(16) / 4;
            let ts_seq = hv * ts_head;
            let ts_out = tr.gdn_ts_base + gdn_l * tr.gdn_ts_stride;
            let mut args = vec![
                Arg::P(q),
                Arg::P(k),
                Arg::P(v),
                Arg::P(o + 2 * a_off),
                Arg::P(o + 2 * b_off),
                l(gn),
                Arg::P(alog),
                Arg::P(dtb),
                Arg::P(st.h[0]),
                l(hv * 128 * 128),
                l(128 * 128),
                Arg::P(tr.slot_in),
                Arg::P(core),
                Arg::P(cc.cu),
                Arg::P(tr.anc),
                Arg::P(0),
                Arg::P(ts_out),
                l(ts_seq),
                l(ts_head),
                Arg::P(0),
                Arg::P(0),
                Arg::P(0),
                Arg::F(EPS),
                Arg::I(0),
                i(hv),
                i(hk),
                Arg::F(scale),
                Arg::F(20.0),
            ];
            if let Some(t) = nq {
                let (sg, _) = t.i8.context("tree16_nr8b needs i8sg")?;
                args.extend([
                    Arg::P(t.z),
                    l(t.zs),
                    Arg::P(t.nw),
                    Arg::P(t.nrm),
                    Arg::P(t.q8),
                    Arg::P(t.s8),
                    Arg::F(EPS),
                    Arg::P(sg),
                ]);
                let tree_vs: u64 = std::env::var("SABER_GDN_TREE_VS")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .filter(|&v| v == 1 || v == 2 || v == 4)
                    .unwrap_or(2)
                    .min(if nseq == 1 { 4 } else { 2 });
                if tree_vs == 4
                    && self.d.get("qw4_gdn_tree16_nr8b_f16s_k128_v128_ab1_vs4_adv0").is_ok()
                {
                    args.push(Arg::P(cc.bar + I8R_F5_CTR_VS));
                    return self.run(
                        "qw4_gdn_tree16_nr8b_f16s_k128_v128_ab1_vs4_adv0",
                        [nseq, hv, 4],
                        64,
                        args,
                        Group::Core,
                    );
                }
                if tree_vs == 2
                    && self.d.get("qw4_gdn_tree16_nr8b_f16s_k128_v128_ab1_vs2_adv0").is_ok()
                {
                    args.push(Arg::P(cc.bar + I8R_F5_CTR_VS));
                    return self.run(
                        "qw4_gdn_tree16_nr8b_f16s_k128_v128_ab1_vs2_adv0",
                        [nseq, hv, 2],
                        128,
                        args,
                        Group::Core,
                    );
                }
                return self.run(
                    "qw4_gdn_tree16_nr8b_f16s_k128_v128_ab1_vs1_adv0",
                    [nseq, hv, 1],
                    256,
                    args,
                    Group::Core,
                );
            }
            return self.run(
                "p27_gdn_tree16_f16s_k128_v128_ab1_norm0_vs1_adv0",
                [nseq, hv, 1],
                256,
                args,
                Group::Core,
            );
        }
        // FN24: the decode FORM is the class rows' (SPEC 0's `nseq` in a width-1-class verify: the
        // fused update at b1 -- it work-loops sequences x heads and runs any window, as the pair
        // does), and a width-1-class window carries the state at f16 between its rows (the `fc`
        // bodies: SPEC 0's store + reload, byte for byte)
        let items = self.rm(m) * hv;
        let fc = self.route_m.is_some() && w > 1;
        ensure!(
            nq.is_none() || fc,
            "family 5 derives the fc bodies only (w {w})"
        );
        // FN86c family 5: the norm + quant's arguments after the update's own
        let tail = |a: &mut Vec<Arg>| {
            if let Some(t) = nq {
                a.extend([
                    Arg::P(t.z),
                    l(t.zs),
                    Arg::P(t.nw),
                    Arg::P(t.nrm),
                    Arg::P(t.q8),
                    Arg::P(t.s8),
                    Arg::F(EPS),
                ]);
                if let Some((sg, ctr)) = t.i8 {
                    a.extend([Arg::P(sg), Arg::P(ctr)]);
                }
            }
        };
        if items <= FUSED_MAX_ITEMS {
            let gdn_vs_on = std::env::var("SABER_GDN_VS")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true);
            let is_nr8b = nq.is_some_and(|t| t.i8.is_some()) && self.rules.hc.i8r_b128;
            let (fused_sym, nwg, thr, use_vs_ctr) = if gdn_vs_on && is_nr8b && items <= 16
                && self.d.get(I8R_F5_NR8_B128_VS4).is_ok()
            {
                (I8R_F5_NR8_B128_VS4, (items * 4).clamp(1, 64), 64, true)
            } else if gdn_vs_on && is_nr8b && items <= 32
                && self.d.get(I8R_F5_NR8_B128_VS2).is_ok()
            {
                (I8R_F5_NR8_B128_VS2, (items * 2).clamp(1, 64), 128, true)
            } else {
                let sym = if nq.is_some_and(|t| t.i8.is_some()) {
                    self.i8r_sym(I8R_F5_NR8, I8R_F5_NR8_B128)
                } else if nq.is_some() {
                    saber_kernels::flashnext::fuse86::F5_FUSED
                } else if fc {
                    GDN_FUSED_FC
                } else {
                    "saber_gdn_fused_update_f16s_w4k128v128_ab1"
                };
                (sym, items.clamp(1, FUSED_MAX_WG), 256, false)
            };
            let mut args = vec![
                Arg::P(o),
                l(gn),
                Arg::P(conv),
                Arg::P(0),
                Arg::P(st.cst),
                l(self.conv_slot * dm.conv),
                l(csl),
                l(1),
                i(stl),
                Arg::P(cc.cidx),
                l(1),
                Arg::P(cc.naccept),
                Arg::P(cc.cu),
                // N sequences of `w` rows (SPEC 0: m sequences of one row -- the old args)
                i(nseq),
                i(hv),
                i(hk),
                i(w),
                Arg::P(q),
                Arg::P(k),
                Arg::P(v),
                Arg::P(o + 2 * a_off),
                Arg::P(o + 2 * b_off),
                l(gn),
                Arg::P(alog),
                Arg::P(dtb),
                Arg::P(st.h[0]),
                l(hv * 128 * 128),
                l(128 * 128),
                Arg::P(core),
                Arg::P(cc.sidx),
                l(sstride),
                Arg::F(scale),
                Arg::F(20.0),
                Arg::P(cc.bar),
                i(nwg),
                i(m),
            ];
            tail(&mut args);
            if use_vs_ctr {
                if let Some(last) = args.last_mut() {
                    *last = Arg::P(cc.bar + I8R_F5_CTR_VS);
                }
            }
            self.run(fused_sym, [nwg, 1, 1], thr, args, Group::Core)
        } else {
            let hpb = 8;
            self.run(
                "saber_gdn_conv_update_w4_h128_hpb8",
                [nseq, (2 * hk + hv) / hpb, 1],
                hpb * 32,
                vec![
                    Arg::P(o),
                    l(gn),
                    Arg::P(conv),
                    Arg::P(0),
                    Arg::P(st.cst),
                    l(self.conv_slot * dm.conv),
                    l(csl),
                    l(1),
                    i(stl),
                    Arg::P(cc.cidx),
                    l(1),
                    Arg::P(cc.naccept),
                    Arg::P(q),
                    Arg::P(k),
                    Arg::P(v),
                    Arg::P(cc.cu),
                    i(hv),
                    i(hk),
                    i(w),
                ],
                Group::Core,
            )?;
            let mut args = vec![
                Arg::P(q),
                Arg::P(k),
                Arg::P(v),
                Arg::P(o + 2 * a_off),
                Arg::P(o + 2 * b_off),
                l(gn),
                Arg::P(alog),
                Arg::P(dtb),
                Arg::P(st.h[0]),
                l(hv * 128 * 128),
                l(128 * 128),
                Arg::P(core),
                Arg::P(cc.cu),
                Arg::P(cc.sidx),
                l(sstride),
                Arg::P(cc.naccept),
                Arg::P(0),
                Arg::P(0),
                Arg::F(0.0),
                i(0),
                i(hv),
                i(hk),
                Arg::F(scale),
                Arg::F(20.0),
            ];
            tail(&mut args);
            if nq.is_some_and(|t| t.i8.is_some()) {
                ensure!(
                    self.rules.hc.i8r_b128,
                    "I8R_F5_REC_B128 requires had128 (`i8r_b128`)"
                );
            }
            self.run(
                if nq.is_some_and(|t| t.i8.is_some()) {
                    I8R_F5_REC_B128
                } else if nq.is_some() {
                    saber_kernels::flashnext::fuse86::F5_RECUR
                } else if fc {
                    GDN_RECURRENT_FC
                } else {
                    "saber_gdn_recurrent_update_f16s_k128_v128_ab1_norm0_vs1"
                },
                [nseq, hv, 1],
                256,
                args,
                Group::Core,
            )
        }
    }

    // ------------------------------------------------------------------------ QSA core
    /// FN116: the QSA layer's K-SIDE front only -- the merged projection, q / k norm + rope, the
    /// indexer (queries + its ring / compressed store) and the KV append: every byte a LATER pass
    /// reads of these rows (their attention output, MoE and mixers are read by nothing). The same
    /// emission, allocations and order as [`Self::qsa_core`]'s front.
    pub fn qsa_kv_front(
        &mut self,
        mx: &MixerW,
        bi: u64,
        m: u64,
        st: &LayerState,
        cc: &ChunkConsts,
    ) -> anyhow::Result<()> {
        self.qsa_front(mx, bi, m, st, cc).map(|_| ())
    }

    /// The front of [`Self::qsa_core`]: (merged projection rows, queries, keys, indexer queries,
    /// the KV block table).
    fn qsa_front(
        &mut self,
        mx: &MixerW,
        bi: u64,
        m: u64,
        st: &LayerState,
        cc: &ChunkConsts,
    ) -> anyhow::Result<(u64, u64, u64, u64, u64)> {
        let geo_h = self.dims.h;
        let MixerW::Qsa {
            wproj,
            qw,
            kw,
            iqw,
            ikw,
            ..
        } = *mx
        else {
            unreachable!()
        };
        let dm = self.dims;
        let (nq, nkv, qn) = (dm.nq, dm.nkv, dm.qn);
        let qk = self.s(m * qn * 2)?;
        if let Some(t) = self.t8_cur {
            // FN61c: q|gate + k + v at W8A8 into the merged row (stride qn), the indexer bf16
            let pre = dm.idx_off;
            ensure!(t.n == pre, "W8 QSA rows {} vs {pre}", t.n);
            // FN86b family 4: quant + the indexer's suffix in one launch when on
            let sfx = if t.sfx != 0 {
                t.sfx
            } else {
                wproj + pre * geo_h * 2
            };
            self.w8_merged(bi, &t, sfx, qk, m, pre, qn - pre, geo_h, qn)?;
        } else {
            self.gemm(
                &format!("qsa.proj.{}", dm.tps()),
                bi,
                wproj,
                qk,
                m,
                qn,
                geo_h,
                Group::Proj,
            )?;
        }
        if let Some(lora) = self.lora {
            for sl in lora.attn_in.iter().flatten() {
                self.lora_add(sl, bi, qk, m, qn, 0, Group::Proj)?;
            }
        }
        let qo = self.s(m * nq * HD * 2)?;
        let ko = self.s(m * nkv * HD * 2)?;
        let i = |x: u64| Arg::I(x as i32);
        let l = |x: u64| Arg::L(x as i64);
        let (ring_dst, ringp_dst, rslot_dst) = if let Some(tr) = cc.tree {
            let qsa_l = (0..self.layer as u32)
                .filter(|&x| super::plan::kind(x) == saber_model::qwen4_exp::LayerKind::Qsa)
                .count() as u64;
            (
                tr.qsa_ikey_base + qsa_l * tr.qsa_ikey_stride,
                tr.qsa_ikey_pos_base + qsa_l * tr.qsa_ikey_pos_stride,
                tr.rslot_seq,
            )
        } else {
            (st.ring, st.ringp, cc.rslot)
        };
        // ATTN-OPT-3 family 6: at a TARGET decode / verify step the norm + rope, the indexer and the
        // KV / ring append as ONE launch (byte-equal to the three below); prefill chunks, the drafter
        // and verify widths past `f6_max_w()` (`ring() - 3`: Flash-Next 5, Qwen4 9) keep the chain
        {
            use saber_kernels::flashnext::fuse86 as f86;
            // Dense tree verification has no indexer jobs. Issue only the
            // norm/RoPE/append grid prefix, targeting sequential tree scratch.
            // No live ring reads occur, so the chain's wrap bound is irrelevant.
            let tree_front = cc.tree.is_some()
                && m == 10
                && self.kv_i8_here()
                && !self.qsa_sparse(cc)
                && std::env::var("SABER_QW4_TREE_FRONT").as_deref() != Ok("0");
            if cc.decode
                && (tree_front || (cc.tree.is_none() && cc.w.max(1) <= f6_max_w()))
                && self.t8_cur.is_some()
                && !self.glue_v1
                && self.fuse86_site_n(f86::F6, if tree_front { 1 } else { f86::F6_SAVED })
            {
                let q_out = if tree_front { 0 } else { self.s(m * 4 * 128 * 2)? };
                let idx_groups = if tree_front {
                    0
                } else {
                    cdiv(m, u64::from(saber_kernels::fn6::IDX_Q_COMPRESS_V2_ROWS))
                };
                let (kv_bt, kv_slot, _, _) = self.kv_binds(cc, m)?;
                let (sym, ks, vs) = if self.kv_i8_here() {
                    (f86::F6_FRONT_I8, 1.0, 1.0)
                } else if self.kv8_here() {
                    let (ks, vs) = self.kv_append_scales();
                    (f86::F6_FRONT_FP8, ks, vs)
                } else {
                    (f86::F6_FRONT_BF16, 1.0, 1.0)
                };
                let kv_hs = self.kv_head_stride_elems();
                self.run(
                    sym,
                    [
                        cdiv(m * (nq + nkv), 8) + idx_groups,
                        1,
                        1,
                    ],
                    256,
                    vec![
                        Arg::P(qk),
                        Arg::P(qw),
                        Arg::P(kw),
                        Arg::P(cc.cs),
                        Arg::P(cc.pos3),
                        Arg::P(qo),
                        Arg::P(ko),
                        i(m),
                        i(nq),
                        i(nkv),
                        i(qn),
                        Arg::F(EPS),
                        Arg::I(11),
                        Arg::I(10),
                        Arg::P(qk + 2 * dm.idx_off),
                        l(qn),
                        Arg::P(iqw),
                        Arg::P(ikw),
                        Arg::P(cc.zeros),
                        Arg::P(cc.pos),
                        Arg::P(cc.seq_row0),
                        Arg::P(cc.p0v),
                        Arg::P(cc.ring_row0),
                        Arg::P(ring_dst),
                        Arg::P(ringp_dst),
                        i(ring()),
                        Arg::P(cc.bt),
                        i(u64::from(cc.bt_nb)),
                        Arg::P(q_out),
                        Arg::P(st.comp),
                        Arg::P(qk + 2 * dm.v_off),
                        l(qn),
                        Arg::P(st.kv),
                        Arg::P(kv_slot),
                        l(nkv * kv_hs),
                        l(512),
                        l(kv_hs),
                        Arg::P(qk + 2 * (dm.idx_off + 512)),
                        l(qn),
                        Arg::P(rslot_dst),
                        Arg::F(ks),
                        Arg::F(vs),
                    ],
                    Group::Core,
                )?;
                return Ok((qk, qo, ko, q_out, kv_bt));
            }
        }
        // FN21 (switched by FN24): Flash-Next's own instantiation, byte-identical to attn_glue's
        // `qk_norm_rope_wg8_h256_rot64_mi1_red5` (5,345 checks), same kernargs, same launch
        self.run(
            if self.glue_v1 {
                "qk_norm_rope_wg8_h256_rot64_mi1_red5"
            } else {
                saber_kernels::fn6::QK_NORM_ROPE_V2
            },
            [cdiv(m * (nq + nkv), 8), 1, 1],
            256,
            vec![
                Arg::P(qk),
                Arg::P(qw),
                Arg::P(kw),
                Arg::P(cc.cs),
                Arg::P(cc.pos3),
                Arg::P(qo),
                Arg::P(ko),
                i(m),
                i(nq),
                i(nkv),
                i(qn),
                Arg::F(EPS),
                Arg::I(11),
                Arg::I(11),
                Arg::I(10),
            ],
            Group::Core,
        )?;
        let q_out = if cc.tree.is_some() {
            if self.qsa_sparse(cc) {
                // QW4-W9: sparse-QSA tree verify computes indexer Q at each tree node's true depth
                // position (`pos3`) without mutating `ring`/`comp` (`qw4_tree_qsa_commit` commits
                // the accepted path after verification).
                let q_out = self.s(m * 4 * 128 * 2)?;
                self.run(
                    "qw4_tree_idx_q",
                    [m, 1, 1],
                    128,
                    vec![
                        Arg::P(qk + 2 * dm.idx_off),
                        l(qn),
                        Arg::P(iqw),
                        Arg::P(cc.cs),
                        Arg::P(cc.pos3),
                        Arg::P(q_out),
                        i(m),
                        Arg::I(11),
                        Arg::I(10),
                    ],
                    Group::Core,
                )?;
                q_out
            } else {
                // QW4-W4: dense band (`ctx + W <= 2048`), indexer query unused.
                0
            }
        } else {
            let q_out = self.s(m * 4 * 128 * 2)?;
            // FN21 (switched by FN24): byte-identical to `fn_idx_q_compress_h128`, same kernargs, four
            // rows a 256-thread workgroup
            let (isym, igrid, ithr) = if self.glue_v1 {
                ("fn_idx_q_compress_h128", m, 160)
            } else {
                (
                    saber_kernels::fn6::IDX_Q_COMPRESS_V2,
                    cdiv(m, u64::from(saber_kernels::fn6::IDX_Q_COMPRESS_V2_ROWS)),
                    256,
                )
            };
            self.run(
                isym,
                [igrid, 1, 1],
                ithr,
                vec![
                    Arg::P(qk + 2 * dm.idx_off),
                    l(qn),
                    Arg::P(iqw),
                    Arg::P(ikw),
                    Arg::P(cc.cs),
                    Arg::P(cc.pos3),
                    Arg::P(cc.zeros),
                    Arg::P(cc.pos),
                    Arg::P(cc.seq_row0),
                    Arg::P(cc.p0v),
                    Arg::P(cc.ring_row0),
                    Arg::P(st.ring),
                    Arg::P(st.ringp),
                    i(ring()),
                    Arg::P(cc.bt),
                    i(u64::from(cc.bt_nb)),
                    Arg::P(q_out),
                    Arg::P(st.comp),
                    i(m),
                    Arg::I(11),
                    Arg::I(10),
                ],
                Group::Core,
            )?;
            q_out
        };
        let (kv_bt, kv_slot, _, _) = self.kv_binds(cc, m)?;
        let kv_hs = self.kv_head_stride_elems();
        let mut app = vec![
            Arg::P(ko),
            l(nkv * HD),
            Arg::P(qk + 2 * dm.v_off),
            l(qn),
            Arg::P(st.kv),
            Arg::P(kv_slot),
            l(nkv * kv_hs),
            l(512),
            l(kv_hs),
            Arg::P(qk + 2 * (dm.idx_off + 512)),
            l(qn),
            Arg::P(ring_dst),
            Arg::P(ringp_dst),
            Arg::P(rslot_dst),
            Arg::P(cc.pos3),
            i(m),
        ];
        // FN68: the e4m3 append at one per-tensor scale for K and for V; FN68b: the layer's
        // calibrated (K, V) scale of this rank's head (1.0 = FN68's law, `--fn-kv-scales unit`),
        // the attention reading it back through the descale pointers (`kv_desc_ptrs`); INT8 computes
        // online per-64-dim scales in-kernel and stores them inline in the 8,704 B page.
        let asym = if self.kv_i8_here() {
            app.extend([Arg::F(1.0), Arg::F(1.0)]);
            "fn_kv_append_ring_h256_i8"
        } else if self.kv8_here() {
            // FN68b: the layer's calibrated scales (1.0 under `--fn-kv-scales unit`)
            let (ks, vs) = self.kv_append_scales();
            app.extend([Arg::F(ks), Arg::F(vs)]);
            "fn_kv_append_ring_h256_fp8"
        } else {
            "fn_kv_append_ring_h256_bf16"
        };
        self.run(asym, [m, nkv, 1], 128, app, Group::Core)?;
        Ok((qk, qo, ko, q_out, kv_bt))
    }

    fn qsa_core(
        &mut self,
        mx: &MixerW,
        bi: u64,
        m: u64,
        st: &LayerState,
        cc: &ChunkConsts,
    ) -> anyhow::Result<u64> {
        let geo_h = self.dims.h;
        let MixerW::Qsa { wo, .. } = *mx else {
            unreachable!()
        };
        let (qk, qo, ko, q_out, kv_bt) = self.qsa_front(mx, bi, m, st, cc)?;
        let dm = self.dims;
        let (nq, nkv, qn) = (dm.nq, dm.nkv, dm.qn);
        let i = |x: u64| Arg::I(x as i32);
        let nb = u64::from(cc.nb);
        let core = self.s(m * nq * HD * 2)?;
        if self.qsa_sparse(cc) {
            self.qsa_sparse_attn(q_out, qo, core, m, st, cc)?;
        } else if cc.decode {
            self.attn_decode(qo, core, m, st, cc)?;
        } else if cc.b > 1 && cc.seq_slots != 0 {
            ensure!(
                self.dims.gqa() == 8 && cc.seq_slots != 0,
                "batched ragged prefill attention requires GQA=8 and seq_slots"
            );
            let b = u64::from(cc.b);
            let qlen = u64::from(cc.max_qlen);
            let ctx = u64::from(cc.max_ctx);
            let mut blob = Vec::with_capacity(136);
            let (kd, vd) = self.kv_desc_ptrs(b * nkv)?;
            for v in [qo, st.kv, kv_bt, cc.ctx, core, kd, vd, 0, 0] {
                blob.extend_from_slice(&v.to_le_bytes());
            }
            for v in [b, qlen, nq, nkv, HD, 16, nb] {
                blob.extend_from_slice(&(v as i32).to_le_bytes());
            }
            blob.extend_from_slice(&[0u8; 4]);
            let kv_hs = self.kv_head_stride_elems();
            blob.extend_from_slice(&((nkv * kv_hs) as i64).to_le_bytes());
            blob.extend_from_slice(&(kv_hs as i64).to_le_bytes());
            blob.extend_from_slice(&(1.0f32 / 16.0).to_le_bytes());
            blob.extend_from_slice(&0i32.to_le_bytes());
            blob.extend_from_slice(&(ctx as i32).to_le_bytes());
            blob.extend_from_slice(&[0u8; 4]);
            ensure!(blob.len() == 136, "SABERArgs is 136 bytes");
            let sym = if self.kv_i8_here() {
                "fn_attn_prefill_ragged_h256_gqa8_i8kv"
            } else if self.kv8_here() {
                "fn_attn_prefill_ragged_h256_gqa8_fp8kv"
            } else {
                "fn_attn_prefill_ragged_h256_gqa8_bf16kv"
            };
            self.run(
                sym,
                [
                    cdiv(
                        qlen,
                        u64::from(saber_kernels::qw4::prefill_cta_rows(self.dims.gqa())),
                    ),
                    nkv,
                    b,
                ],
                768,
                vec![Arg::Blob(blob), Arg::P(cc.cu), Arg::P(cc.seq_slots)],
                Group::Core,
            )?;
        } else {
            let ctx = u64::from(cc.p0) + m;
            let mut blob = Vec::with_capacity(136);
            let (kd, vd) = self.kv_desc_ptrs(nkv)?;
            for v in [qo, st.kv, kv_bt, cc.ctx, core, kd, vd, 0, 0] {
                blob.extend_from_slice(&v.to_le_bytes());
            }
            for v in [1, m, nq, nkv, HD, 16, nb] {
                blob.extend_from_slice(&(v as i32).to_le_bytes());
            }
            blob.extend_from_slice(&[0u8; 4]);
            let kv_hs = self.kv_head_stride_elems();
            blob.extend_from_slice(&((nkv * kv_hs) as i64).to_le_bytes());
            blob.extend_from_slice(&(kv_hs as i64).to_le_bytes());
            blob.extend_from_slice(&(1.0f32 / 16.0).to_le_bytes());
            blob.extend_from_slice(&0i32.to_le_bytes());
            blob.extend_from_slice(&(ctx as i32).to_le_bytes());
            blob.extend_from_slice(&[0u8; 4]);
            ensure!(blob.len() == 136, "SABERArgs is 136 bytes");
            self.run(
                &self.kv_sym(saber_kernels::fn6::PREFILL_SYMBOL),
                [
                    cdiv(
                        m,
                        u64::from(saber_kernels::qw4::prefill_cta_rows(self.dims.gqa())),
                    ),
                    nkv,
                    1,
                ],
                768,
                vec![Arg::Blob(blob)],
                Group::Core,
            )?;
        }
        let gated = self.s(m * nq * HD * 2)?;
        // FN86b family 1 (the QSA half): the gate + the W8 o_proj's act quant as ONE launch (the
        // gated core still stored; the arena takes gated, out, q, s in the chain's order)
        let qsa_f1_ok = !self.rules.hc.i8r
            || m <= I8R_FUSE_MAX_ROWS
            || self.rules.hc.i8r_b128;
        let fused_out = match self.t8_cur.filter(|_| {
            self.rules.kernels.attn_gate_bf16 == saber_kernels::flashnext::fuse86::ATTN_GATE
                && qsa_f1_ok
        }) {
            Some(t) if self.fuse86_site(saber_kernels::flashnext::fuse86::F1) => {
                let n = nq * HD;
                ensure!(
                    n % 128 == 0 && n / 8 <= 3 * 256,
                    "family 1: the gate's N {n} in 128 groups of <= 3 x 256 lanes"
                );
                let out = self.s(m * geo_h * 2)?;
                let (q8, s8) = (self.s(m * n)?, self.s(m * (n / 128) * 4)?);
                let mut f7_r8 = false;
                let mut f1_qsa_r8b = false;
                if let Some((blob, sp)) = self.f7_pending.take() {
                    // ATTN-OPT-3 family 7: the decode attention's combine + this gate + quant
                    // (I8-TRUNK-B4: the twin writing the o_proj's rotated int8 row instead)
                    f7_r8 = self.rules.hc.i8r
                        && (Self::i8r_p_fuses(m, geo_h, n)
                            || (self.rules.hc.i8r_b128 && n % 128 == 0));
                    self.next_shared = (sp * 4) as u32;
                    let mut args = vec![
                        Arg::Blob(blob),
                        Arg::I(sp as i32),
                        Arg::I(16),
                        Arg::P(qk),
                        Arg::P(gated),
                        Arg::P(q8),
                        Arg::P(s8),
                        i(n),
                        i(HD),
                        i(qn),
                    ];
                    if f7_r8 {
                        args.extend([Arg::P(t.sgo), Arg::P(cc.bar + I8R_F7_CTR)]);
                    }
                    self.run(
                        if f7_r8 {
                            self.i8r_sym(I8R_F7_R8, I8R_F7_R8_B128)
                        } else {
                            saber_kernels::flashnext::fuse86::F7_COMBINE_GATE_Q8
                        },
                        [m * nq, 1, 1],
                        256,
                        args,
                        Group::Core,
                    )?;
                } else if self.rules.hc.i8r && self.rules.hc.i8r_b128 {
                    // QW4-W2: fused attention gate + had_128 sign/FWHT/int8 quant for arbitrary m
                    f1_qsa_r8b = true;
                    self.run(
                        I8R_F1_QSA_B128,
                        [m, 1, 1],
                        256,
                        vec![
                            Arg::P(core),
                            Arg::P(qk),
                            Arg::P(if self.layer != self.tap_layer {
                                0
                            } else {
                                gated
                            }),
                            Arg::P(q8),
                            Arg::P(s8),
                            i(n),
                            i(HD),
                            i(qn),
                            Arg::P(t.sgo),
                        ],
                        Group::Core,
                    )?;
                } else {
                    self.run(
                        saber_kernels::flashnext::fuse86::ATTN_GATE_Q8,
                        [m, 1, 1],
                        256,
                        vec![
                            Arg::P(core),
                            Arg::P(qk),
                            Arg::P(gated),
                            Arg::P(q8),
                            Arg::P(s8),
                            i(n),
                            i(HD),
                            i(qn),
                        ],
                        Group::Core,
                    )?;
                }
                if f7_r8 || f1_qsa_r8b {
                    if Self::i8r_p_fuses(m, geo_h, n) {
                        // I8-TRUNK-B4: family 7 / family 1 twin wrote the rotated int8 row into q8 / s8
                        self.i8r_out_p(q8, s8, &t, out, m, geo_h, n)?;
                    } else {
                        // QW4-W2 + Track A1: prefill m > 64 -> multi-row iu8 GEMM directly on q8 / s8 (optionally row-sliced with SP SDMA)
                        self.i8r_gemm_q_sdma_out(q8, s8, t.wo, t.so, out, m, n)?;
                    }
                } else if self.rules.hc.i8r {
                    // I8-TRUNK-B3: the gate's bf16 row, rotated in the GEMM's prologue
                    let _ = (q8, s8);
                    self.i8r_out(gated, &t, out, m, geo_h, n, false)?;
                } else {
                    self.w8_gemm_q(q8, s8, t.wo, t.so, out, m, geo_h, n, geo_h, Group::Proj)?;
                }
                Some(out)
            }
            _ => None,
        };
        ensure!(
            self.f7_pending.is_none(),
            "family 7: the combine was left to a gate that did not run fused"
        );
        let out = if let Some(out) = fused_out {
            out
        } else {
            self.run(
                &self.rules.kernels.attn_gate_bf16.clone(),
                [m, 1, 1],
                256,
                vec![
                    Arg::P(core),
                    Arg::P(qk),
                    Arg::P(gated),
                    i(nq * HD),
                    i(HD),
                    i(qn),
                ],
                Group::Core,
            )?;
            let out = self.s(m * geo_h * 2)?;
            if let Some(t) = self.t8_cur.filter(|_| self.rules.hc.i8r) {
                self.i8r_out(gated, &t, out, m, geo_h, nq * HD, true)?;
            } else if let Some(t) = self.t8_cur {
                self.w8_gemm(
                    gated,
                    t.wo,
                    t.so,
                    out,
                    m,
                    geo_h,
                    nq * HD,
                    geo_h,
                    Group::Proj,
                )?;
            } else {
                self.gemm(
                    &format!("gdn.out_proj.{}", dm.tps()),
                    gated,
                    wo,
                    out,
                    m,
                    geo_h,
                    nq * HD,
                    Group::Proj,
                )?;
            }
            out
        };
        if let Some(sl) = self.lora.and_then(|l| l.attn_out) {
            self.lora_add(&sl, gated, out, m, geo_h, 0, Group::Proj)?;
        }
        if self.layer == self.tap_layer {
            // FN15b's per-op tap of a QSA layer (the MTP pass's bisect): the block input, the merged
            // projection, q / k after norm + rope, the K/V pages (the sequence's first `nb` blocks),
            // the attention core, the gated core, the o_proj partial (before the reduce)
            for (n, a_, b_) in [
                ("bi", bi, m * geo_h * 2),
                ("qk", qk, m * qn * 2),
                ("qo", qo, m * nq * HD * 2),
                ("ko", ko, m * nkv * HD * 2),
                ("kv", st.kv, nb * nkv * self.kv_page_bytes()),
                ("core", core, m * nq * HD * 2),
                ("gated", gated, m * nq * HD * 2),
                ("out", out, m * geo_h * 2),
            ] {
                // FN68b: under the tier (`kv_table` set) the pages live in the tier's hot pool,
                // outside the pools the tap reads: the page tap is the flat pools' only
                if n == "kv" && self.kv_table != 0 {
                    continue;
                }
                self.taps.push((n.to_string(), a_, b_));
            }
        }
        Ok(out)
    }

    /// FN19: the QSA SPARSE attention -- the indexer's block scores and the exact top-512 per
    /// [`saber_kernels::fn19::SEL_ROWS`]-row slice, the per-CTA union key list, the gather attention
    /// (prefill: FN6's prefill body over the list; decode: its decode body + FN6's combine at the
    /// DENSE route's split count, so a sequence whose rows all select the identity keeps FN13's
    /// bytes). `iq` = the indexer queries `[m, 4, 128]` (`fn_idx_q_compress_h128`), `qo` the
    /// attention's queries, `core` its output.
    fn qsa_sparse_attn(
        &mut self,
        iq: u64,
        qo: u64,
        core: u64,
        m: u64,
        st: &LayerState,
        cc: &ChunkConsts,
    ) -> anyhow::Result<()> {
        use saber_kernels::fn19 as q19;
        let dm = self.dims;
        let (nq, nkv) = (dm.nq, dm.nkv);
        let nb = u64::from(cc.nb);
        let i = |x: u64| Arg::I(x as i32);
        let l = |x: u64| Arg::L(x as i64);
        // rows per sequence / per score tile / per attention CTA; CTAs per sequence; the context
        // bound of a CTA's list; the last row's position (the score grid's extent)
        let (rps, rt, rcta, cps, ncta, ctx_bound, max_pos) = if cc.decode {
            let w = u64::from(cc.w.max(1));
            ensure!(
                m % w == 0 && m <= u64::from(q19::SEL_ROWS),
                "a sparse decode step of {m} rows"
            );
            let nseq = m / w;
            (
                w,
                w,
                w,
                1,
                nseq,
                u64::from(cc.max_ctx),
                cc.max_ctx.saturating_sub(1),
            )
        } else {
            // QW4-WP1c: a gather prefill CTA holds 384 / GQA rows (Flash-Next's 32 = fn19's cut;
            // 48 at GQA 8, `qw4::prefill_cta_rows`)
            let cta = u64::from(saber_kernels::qw4::prefill_cta_rows(self.dims.gqa()));
            let ncta = cdiv(m, cta);
            let ctx = u64::from(cc.p0) + m;
            (
                m,
                u64::from(q19::SCORE_TILE_ROWS),
                cta,
                ncta,
                ncta,
                ctx,
                (ctx - 1) as u32,
            )
        };
        let ss = u64::from(q19::score_stride(max_pos));
        let ws = u64::from(q19::who_stride(max_pos));
        let ks = u64::from(q19::key_stride(ctx_bound as u32, rcta as u32));
        let slice = m.min(u64::from(q19::SEL_ROWS));
        let scores = self.s(slice * ss * 4)?;
        let sel = self.s(m * u64::from(q19::TOPK) * 4)?;
        // QW4-WP1c: a CTA past 32 rows (GQA 8's 48) runs the 64-row union: `who` / `kmask` u64
        // row masks and the 64-row kbits plane (`qw4::kbits_rows`) -- 8 bytes where 32 rows take 4
        let mw = u64::from(saber_kernels::qw4::kbits_rows(rcta as u32)) / 8;
        // FN128 (`--fn-sel128`): a decode-form step whose CTAs hold <= 8 rows runs the added
        // `flashnext_qsa128` symbols (each byte-equal to its parent by the card-1 oracle);
        // QW4-W8a: decode CTAs up to 16 rows and ctx <= 65536 (ss <= 16384) run the bit-exact LDS
        // bitmap union `fn128_qsa_union_bm` (2.6x-7.9x faster, no `who` memset), and decode score
        // uses `fn128_qsa_score_wmma_r32_g128` (beats both scalar and g512 on single-row-tile decode).
        use saber_kernels::flashnext::sel128 as s128;
        let small = cc.decode && rcta <= u64::from(s128::MAX_ROWS) && rt <= 8;
        let on = |bit: u32| small && self.rules.hc.sel128 & bit != 0;
        let (score_sym, score_thr, score_gspan) = if on(s128::SCORE) {
            (
                s128::SCORE_SYMBOL,
                u64::from(s128::SCORE_THREADS),
                u64::from(q19::SCORE_TILE_GROUPS),
            )
        } else if self.rules.hc.sel128 != 0 {
            if !cc.decode && ss > 1024 {
                ("fn128_qsa_score_wmma_r32_g512", 256, 512)
            } else {
                ("fn128_qsa_score_wmma_r32_g128", 256, 128)
            }
        } else {
            (q19::SCORE_SYMBOL, 256, u64::from(q19::SCORE_TILE_GROUPS))
        };
        let topk_new = if self.rules.hc.sel128 & s128::TOPK != 0 {
            s128::topk_cell_h8(ss)
        } else {
            None
        };
        let (topk_sym, topk_thr) = match topk_new {
            Some((s, nt)) => (s, u64::from(nt)),
            None => (q19::TOPK_SYMBOL, 256),
        };
        let (union_sym, union_thr) = if cc.decode
            && rcta <= u64::from(s128::UNION_BM_MAX_ROWS)
            && ss <= s128::UNION_BM_MAX_GROUPS
            && self.rules.hc.sel128 & s128::UNION != 0
        {
            (s128::UNION_BM_SYMBOL, u64::from(s128::UNION_BM_THREADS))
        } else if on(s128::UNION) {
            (s128::UNION_SYMBOL, u64::from(s128::UNION_THREADS))
        } else if rcta > u64::from(q19::PREFILL_CTA_ROWS) {
            // QW4-WP1c: the 64-row union (`qw4::union_symbol`; its parent has no shape token)
            (
                saber_kernels::qw4::union_symbol(rcta as u32)
                    .with_context(|| format!("no QSA union for {rcta}-row CTAs"))?,
                256,
            )
        } else {
            (q19::UNION_SYMBOL, 256)
        };
        let who = if cc.tree.is_none() && union_sym == s128::UNION_BM_SYMBOL {
            0
        } else {
            self.z(ncta * ws * mw)?
        };
        let kslot = self.s(ncta * ks * 4)?;
        let kmask = self.s(ncta * ks * mw)?;
        let kbits = self.s(ncta * ks * mw)?;
        let nkeys = self.s(ncta * 4)?;
        let (kv_bt, _, _, _) = self.kv_binds(cc, m)?;
        if cc.decode {
            self.sel128_n[0][usize::from(score_sym == q19::SCORE_SYMBOL)] += 1;
            self.sel128_n[1][usize::from(topk_new.is_none())] += 1;
            self.sel128_n[2][usize::from(union_sym == q19::UNION_SYMBOL)] += 1;
        }
        let mut r0 = 0;
        while r0 < m {
            let rows = (m - r0).min(u64::from(q19::SEL_ROWS));
            // Track B2: avoid 50-91% CU starvation on short prefill / tail slices where g512
            // yields fewer than 64 WGs across the 64 CUs.
            let (slice_score_sym, slice_score_gspan) =
                if score_sym == "fn128_qsa_score_wmma_r32_g512"
                    && cdiv(ss, 512) * cdiv(rows, rt) < 64
                {
                    ("fn128_qsa_score_wmma_r32_g128", 128)
                } else {
                    (score_sym, score_gspan)
                };
            self.run(
                slice_score_sym,
                [cdiv(ss, slice_score_gspan), cdiv(rows, rt), 1],
                score_thr,
                vec![
                    Arg::P(iq + r0 * 4 * 128 * 2),
                    Arg::P(st.comp),
                    Arg::P(cc.bt),
                    i(u64::from(cc.bt_nb)),
                    Arg::P(cc.pos + r0 * 8),
                    Arg::P(scores),
                    l(ss),
                    i(rows),
                    i(rps),
                    i(rt),
                ],
                Group::Core,
            )?;
            self.run(
                topk_sym,
                [rows, 1, 1],
                topk_thr,
                vec![
                    Arg::P(scores),
                    l(ss),
                    Arg::P(cc.pos + r0 * 8),
                    Arg::P(sel + r0 * u64::from(q19::TOPK) * 4),
                    i(rows),
                ],
                Group::Core,
            )?;
            r0 += rows;
        }
        if let Some(tr) = cc.tree {
            // QW4-W9: sparse-QSA tree union uses `cc.pos3` (`pos3[0] == pos0`) and masks the
            // speculative tree tail `[pos0 .. pos0 + nr - 1]` by the tree ancestor bitmask `tr.anc`.
            self.run(
                "fn128_qsa_union_bm_tree",
                [ncta, 1, 1],
                512,
                vec![
                    Arg::P(sel),
                    Arg::P(cc.pos3),
                    i(m),
                    i(rcta),
                    i(cps),
                    Arg::P(kv_bt),
                    i(nb),
                    Arg::P(who),
                    l(ws),
                    Arg::P(kslot),
                    Arg::P(kmask),
                    Arg::P(kbits),
                    Arg::P(nkeys),
                    l(ks),
                    Arg::P(tr.anc),
                ],
                Group::Core,
            )?;
        } else {
            self.run(
                union_sym,
                [ncta, 1, 1],
                union_thr,
                vec![
                    Arg::P(sel),
                    Arg::P(cc.pos),
                    i(m),
                    i(rcta),
                    i(cps),
                    Arg::P(kv_bt),
                    i(nb),
                    Arg::P(who),
                    l(ws),
                    Arg::P(kslot),
                    Arg::P(kmask),
                    Arg::P(kbits),
                    Arg::P(nkeys),
                    l(ks),
                ],
                Group::Core,
            )?;
        }
        self.qsa_sel = Some((sel, iq, m));
        let mut qa = Vec::with_capacity(q19::QSA_KEYS_BYTES);
        for v in [kslot, kbits, nkeys, ks] {
            qa.extend_from_slice(&v.to_le_bytes());
        }
        if !cc.decode {
            let ctx = u64::from(cc.p0) + m;
            let (kd, vd) = self.kv_desc_ptrs(nkv)?;
            let kv_hs = self.kv_head_stride_elems();
            let blob = |out: u64| -> anyhow::Result<Vec<u8>> {
                let mut blob = Vec::with_capacity(136);
                for v in [qo, st.kv, kv_bt, cc.ctx, out, kd, vd, 0, 0] {
                    blob.extend_from_slice(&v.to_le_bytes());
                }
                for v in [1, m, nq, nkv, HD, 16, nb] {
                    blob.extend_from_slice(&(v as i32).to_le_bytes());
                }
                blob.extend_from_slice(&[0u8; 4]);
                blob.extend_from_slice(&((nkv * kv_hs) as i64).to_le_bytes());
                blob.extend_from_slice(&(kv_hs as i64).to_le_bytes());
                blob.extend_from_slice(&(1.0f32 / 16.0).to_le_bytes());
                blob.extend_from_slice(&0i32.to_le_bytes());
                blob.extend_from_slice(&(ctx as i32).to_le_bytes());
                blob.extend_from_slice(&[0u8; 4]);
                ensure!(blob.len() == 136, "SABERArgs is 136 bytes");
                Ok(blob)
            };
            // FN124 (`--fn-prefill-tiles qsa`): the fp8/i8-KV gather on flashnext_qsa124's body (the
            // masked sub-tile skip, byte-equal); `qsatwin` runs a qsa124 body BESIDE the shipped
            // symbol into scratch and counts the differing words (the in-situ twin)
            use saber_kernels::flashnext::prefill122 as p122;
            let pf = self.rules.hc.prefill122;
            let q8 = self.kv8_here() || self.kv_i8_here();
            let lever = q8 && pf & p122::QSA != 0 && pf & p122::QSATWIN == 0;
            self.pf124_n[usize::from(!lever)] += 1;
            let sym = if lever {
                self.kv_sym(p122::QSA_SYMBOL)
            } else {
                self.kv_sym(q19::PREFILL_SYMBOL)
            };
            self.run(
                &sym,
                [ncta, nkv, 1],
                768,
                vec![Arg::Blob(blob(core)?), Arg::Blob(qa.clone())],
                Group::Core,
            )?;
            if q8 && pf & p122::QSATWIN != 0 {
                // a dry run (the boot's arena sizing) has no region: its records never launch
                let ctr = self.pf124_twin.unwrap_or(0);
                let bytes = m * nq * HD * 2;
                let core2 = self.s(bytes)?;
                // `qsatwin` with `qsa` = the lever beside the shipped symbol (0 words must
                // differ); `qsatwin` alone = the CONTROL beside it (must differ)
                let twin = if pf & p122::QSA != 0 {
                    self.kv_sym(p122::QSA_SYMBOL)
                } else {
                    self.kv_sym(p122::QSA_CONTROL)
                };
                self.run(
                    &twin,
                    [ncta, nkv, 1],
                    768,
                    vec![Arg::Blob(blob(core2)?), Arg::Blob(qa)],
                    Group::Core,
                )?;
                let words = bytes / 4;
                self.run(
                    p122::QSA_CMP,
                    [cdiv(words, 256).min(1024), 1, 1],
                    256,
                    vec![
                        Arg::P(core2),
                        Arg::P(core),
                        Arg::L(words as i64),
                        Arg::P(ctr),
                    ],
                    Group::Core,
                )?;
                self.pf122_added += 2;
                self.pf124_twins += 1;
            }
            return Ok(());
        }
        // decode: the DENSE route's split count (the identity list is then FN13's bytes); the
        // declc cells run the pair (the sparse decode has no declc form)
        let w = u64::from(cc.w.max(1));
        let nseq = m / w;
        let rt_ = super::attn_rules()?
            .decode_route(w.min(8) as u32, cc.max_ctx, nseq as u32)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let sp = u64::from(rt_.splits);
        let scr = self.s(m * nq * sp * (HD * 2 + 8))?;
        let mut blob = Vec::with_capacity(136);
        // seqused_k = the lists' key counts: the segmentation runs over the union's keys
        let (kd, vd) = self.kv_desc_ptrs(nseq * nkv)?;
        for v in [qo, st.kv, kv_bt, nkeys, core, kd, vd, 0, scr] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        for v in [nseq, w, nq, nkv, HD, 16, nb] {
            blob.extend_from_slice(&(v as i32).to_le_bytes());
        }
        blob.extend_from_slice(&[0u8; 4]);
        let kv_hs = self.kv_head_stride_elems();
        blob.extend_from_slice(&((nkv * kv_hs) as i64).to_le_bytes());
        blob.extend_from_slice(&(kv_hs as i64).to_le_bytes());
        blob.extend_from_slice(&(1.0f32 / 16.0).to_le_bytes());
        blob.extend_from_slice(&0i32.to_le_bytes());
        blob.extend_from_slice(&(cc.max_ctx as i32).to_le_bytes());
        blob.extend_from_slice(&[0u8; 4]);
        ensure!(blob.len() == 136, "SABERArgs is 136 bytes");
        if let Some(tr) = cc.tree {
            let (nw_tag, block) = if tr.rows <= 10 {
                ("nw5", 160u64)
            } else {
                ("nw8", 256u64)
            };
            let kv_tag = if self.kv_i8_here() {
                "i8kv"
            } else if self.kv8_here() {
                "fp8kv"
            } else {
                "bf16kv"
            };
            let dsym = format!("qw4_qsa_attn_decode_h256_gqa8_{kv_tag}_{nw_tag}");
            self.run(
                &dsym,
                [sp, nkv, nseq],
                block,
                vec![Arg::Blob(blob.clone()), Arg::I(sp as i32), Arg::Blob(qa)],
                Group::Core,
            )?;
        } else {
            self.run(
                &self.kv_sym(q19::DECODE_SYMBOL),
                [sp, nkv, nseq],
                128,
                vec![Arg::Blob(blob.clone()), Arg::I(sp as i32), Arg::Blob(qa)],
                Group::Core,
            )?;
        }
        // ATTN-OPT-3 family 7: the combine runs inside the gate's launch (qsa_core's family-1 site)
        if self.f7_site(cc) {
            ensure!(
                self.f7_pending.is_none(),
                "family 7: a combine already pending"
            );
            self.f7_pending = Some((blob, sp));
            return Ok(());
        }
        self.next_shared = (sp * 4) as u32;
        self.run(
            saber_kernels::fn6::COMBINE_SYMBOL,
            [m * nq, 1, 1],
            256,
            vec![Arg::Blob(blob), Arg::I(sp as i32), Arg::I(16)],
            Group::Core,
        )
    }

    /// The decode attention (FN13): FN10's routed form at (q_len 1, the plan's context band, b
    /// sequences) -- the decode + combine PAIR (57/60 cells); the declc form is refused by name.
    fn attn_decode(
        &mut self,
        qo: u64,
        core: u64,
        m: u64,
        st: &LayerState,
        cc: &ChunkConsts,
    ) -> anyhow::Result<()> {
        let dm = self.dims;
        let (nq, nkv) = (dm.nq, dm.nkv);
        ensure!(
            cc.max_ctx > 0,
            "decode: the attention's context band is not set"
        );
        let w = u64::from(cc.w.max(1));
        let nseq = m / w;
        // FN24: in the width-1 class a verify step's attention runs its m rows as m pseudo-
        // sequences of ONE row each (`ctx_rows` / `bt_rows`) at SPEC 0's route for `nseq`
        // sequences: every row's segmentation (tiles per split, splits used), its wave mates (the
        // lazy rescale is a wave decision) and its combine chains are SPEC 0's for that token
        let per_row = self.route_m.is_some() && w > 1;
        // FN45b2: under the tier, each layer's own tables; a per-row step's table is `kbtr` (dense
        // rows only: its stride is `KBTR`, every such row sits at <= 2,050)
        let (kv_bt, _, kv_btr, kv_btr_nb) = self.kv_binds(cc, m)?;
        let mut nb = u64::from(cc.nb);
        if let Some(tr) = cc.tree {
            ensure!(
                (1..=2).contains(&nseq) && w == u64::from(tr.rows),
                "tree attn_decode: nseq {nseq} w {w} rows {}",
                tr.rows
            );
            let rt = super::attn_rules()?
                .decode_route(w.min(8) as u32, cc.max_ctx, nseq as u32)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let sp = u64::from(rt.splits);
            let scr = self.s(m * nq * sp * (HD * 2 + 8))?;
            let (anc_tag, nw_tag, block) = if tr.rows <= 10 {
                ("anc10", "nw5", 160u64)
            } else {
                ("anc16", "nw8", 256u64)
            };
            let kv_tag = if self.kv_i8_here() {
                "i8kv"
            } else if self.kv8_here() {
                "fp8kv"
            } else {
                "bf16kv"
            };
            let dsym = format!("qw4_attn_decode_{anc_tag}_h256_gqa8_{kv_tag}_{nw_tag}");
            let mut blob = Vec::with_capacity(136);
            let (kd, vd) = self.kv_desc_ptrs(nseq * nkv)?;
            for v in [qo, st.kv, kv_bt, cc.ctx, core, kd, vd, 0, scr] {
                blob.extend_from_slice(&v.to_le_bytes());
            }
            for v in [nseq, w, nq, nkv, HD, 16, nb] {
                blob.extend_from_slice(&(v as i32).to_le_bytes());
            }
            blob.extend_from_slice(&[0u8; 4]);
            let kv_hs = self.kv_head_stride_elems();
            blob.extend_from_slice(&((nkv * kv_hs) as i64).to_le_bytes());
            blob.extend_from_slice(&(kv_hs as i64).to_le_bytes());
            blob.extend_from_slice(&(1.0f32 / 16.0).to_le_bytes());
            blob.extend_from_slice(&0i32.to_le_bytes());
            blob.extend_from_slice(&(cc.max_ctx as i32).to_le_bytes());
            blob.extend_from_slice(&[0u8; 4]);
            ensure!(blob.len() == 136, "SABERArgs is 136 bytes");
            self.run(
                &dsym,
                [sp, nkv, nseq],
                block,
                vec![
                    Arg::Blob(blob.clone()),
                    Arg::I(sp as i32),
                    Arg::P(cc.cu),
                    Arg::P(tr.anc),
                ],
                Group::Core,
            )?;
            if self.f7_site(cc) {
                ensure!(
                    self.f7_pending.is_none(),
                    "family 7: a combine already pending"
                );
                self.f7_pending = Some((blob, sp));
                return Ok(());
            }
            self.next_shared = (sp * 4) as u32;
            return self.run(
                saber_kernels::fn6::COMBINE_SYMBOL,
                [m * nq, 1, 1],
                256,
                vec![Arg::Blob(blob), Arg::I(sp as i32), Arg::I(16)],
                Group::Core,
            );
        }
        let (lseq, lq, lctx, lbt) = if per_row {
            if self.kv_table != 0 {
                ensure!(
                    kv_btr != 0 && cc.qsa_short,
                    "a tiered per-row decode step past 2,050 (or without its kbtr table)"
                );
                nb = kv_btr_nb;
            }
            (m, 1, cc.ctx_rows, kv_btr)
        } else {
            (nseq, w, cc.ctx, kv_bt)
        };
        let mut rt = super::attn_rules()?
            .decode_route(lq as u32, cc.max_ctx, nseq as u32)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        if rt.form == saber_kernels::fn6::AttnForm::DecodeDeclc {
            // FN14: the table's declc cells (b8 w1 above 2,048) run the decode + combine PAIR at
            // the row's own split count (the pair is correct in every cell; the declc is one launch
            // fewer and is not wired) -- counted, so a plan that hits it says so (rule 5)
            rt.form = saber_kernels::fn6::AttnForm::DecodePair;
            rt.symbol = format!(
                "fn_attn_decode_h256_gqa12_bf16kv_nw{}",
                saber_kernels::fn6::ROUTED_DECODE_NW
            );
            self.declc_as_pair += 1;
        }
        let sp = u64::from(rt.splits);
        let scr = self.s(m * nq * sp * (HD * 2 + 8))?;
        let dsym = self.kv_sym(&rt.symbol);
        let mut blob = Vec::with_capacity(136);
        let (kd, vd) = self.kv_desc_ptrs(lseq * nkv)?;
        for v in [qo, st.kv, lbt, lctx, core, kd, vd, 0, scr] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        for v in [lseq, lq, nq, nkv, HD, 16, nb] {
            blob.extend_from_slice(&(v as i32).to_le_bytes());
        }
        blob.extend_from_slice(&[0u8; 4]);
        let kv_hs = self.kv_head_stride_elems();
        blob.extend_from_slice(&((nkv * kv_hs) as i64).to_le_bytes());
        blob.extend_from_slice(&(kv_hs as i64).to_le_bytes());
        blob.extend_from_slice(&(1.0f32 / 16.0).to_le_bytes());
        blob.extend_from_slice(&0i32.to_le_bytes());
        blob.extend_from_slice(&(cc.max_ctx as i32).to_le_bytes());
        blob.extend_from_slice(&[0u8; 4]);
        ensure!(blob.len() == 136, "SABERArgs is 136 bytes");
        self.run(
            &dsym,
            [sp, nkv, lseq],
            128,
            vec![Arg::Blob(blob.clone()), Arg::I(sp as i32)],
            Group::Core,
        )?;
        // ATTN-OPT-3 family 7: the combine runs inside the gate's launch (qsa_core's family-1 site)
        if self.f7_site(cc) {
            ensure!(
                self.f7_pending.is_none(),
                "family 7: a combine already pending"
            );
            self.f7_pending = Some((blob, sp));
            return Ok(());
        }
        self.next_shared = (sp * 4) as u32;
        self.run(
            saber_kernels::fn6::COMBINE_SYMBOL,
            [m * nq, 1, 1],
            256,
            vec![Arg::Blob(blob), Arg::I(sp as i32), Arg::I(16)],
            Group::Core,
        )
    }

    // ------------------------------------------------------------------------ MoE (7 launches)
    /// The route half: router GEMM, shared-gate GEMV, route + sort (3 launches); `fused` (FN30):
    /// router GEMM + `moe::route_symbol(m)` only (2 launches) -- the gate GEMV rides the back half.
    pub fn moe_route(
        &mut self,
        lw: &LayerW,
        mx: &MixOutBufs,
        m: u64,
        fused: bool,
    ) -> anyhow::Result<MoeRoute> {
        self.moe_route_tm(lw, mx, m, None, fused)
    }

    /// [`Self::moe_route`] at a forced `tile_blocks` (FN15: the MTP experts' bf16 band takes
    /// 16-row tiles, `tm` 1, and FN10's split rows).
    pub fn moe_route_tm(
        &mut self,
        lw: &LayerW,
        mx: &MixOutBufs,
        m: u64,
        tm_force: Option<u64>,
        fused: bool,
    ) -> anyhow::Result<MoeRoute> {
        let geo_h = self.dims.h;
        let dm = self.dims;
        let ex = u64::from(dm.experts);
        let logits = self.s(m * ex * 2)?;
        // the one predicate the declared counts share (`fused` already means a decode step)
        let router_lora = self.lora.and_then(|l| l.router);
        // Only the single-sequence Qwen4 tree uses this experimental front.
        // Keep the width-one router split and DPP tie ordering.
        let wide_front = fused
            && router_lora.is_none()
            && m == 10
            && self.rm(m) == 1
            && ex == 256
            && geo_h == 2048
            && self.route_form == moe::RouteForm::Dpp
            && std::env::var("SABER_QW4_FRONT10").as_deref() != Ok("0")
            && self.d.get(saber_kernels::qw4::FRONT10).is_ok();
        let front = wide_front
            || (fused
                && router_lora.is_none()
                && moe_block_front(self.effective_moe_train(m as u32), true, m as u32));
        if !front {
            self.gemm(
                "moe.router",
                mx.bi,
                lw.router,
                logits,
                m,
                ex,
                geo_h,
                Group::Moe,
            )?;
            if let Some(sl) = router_lora {
                self.lora_add(&sl, mx.bi, logits, m, 512, 0, Group::Moe)?;
            }
        }
        let sg = self.s(m * 2)?;
        if !fused {
            self.gemm_sym(
                "fn_bgemm_sk_m16",
                lw.sg,
                mx.bi,
                sg,
                1,
                m,
                geo_h,
                1,
                Group::Moe,
            )?;
        }
        // FN24: the expert cell of the class rows (T = 1's split-K in a width-1-class b1 verify;
        // every decode cell runs any T: FN4's grouped == N dense calls, row for row)
        // FN80b-2: the TP-split target takes EP's measured cells (the class choice of FN4/FN20,
        // split counts included); its down half names FN80b-1's DBK-64 cells at tm 1 and the
        // committed pf tiles above (`moe::ExpertShape::TpHalf`, in `moe_experts` / `moe_back`)
        let gu_c = moe::measured_cell(MoeGemm::GateUp, self.rm(m) as u32);
        let dn_c = moe::measured_cell(MoeGemm::Down, self.rm(m) as u32);
        ensure!(
            gu_c.tm == dn_c.tm,
            "the route's tile_blocks is both GEMMs' tm"
        );
        let tm = tm_force.unwrap_or_else(|| {
            if self.dims.xtq && self.tqd4_pf_i {
                let r = self.rm(m);
                if r >= 2048 {
                    16
                } else if r >= 256 {
                    4
                } else {
                    u64::from(gu_c.tm)
                }
            } else {
                u64::from(gu_c.tm)
            }
        });
        let (gu_ks, dn_ks) = if tm_force.is_some() {
            let (a, b) = super::attn_rules()?
                .mtp_expert_splits(saber_kernels::fn6::MtpExperts::Bf16, m as u32)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            (u64::from(a), u64::from(b))
        } else {
            (u64::from(gu_c.ks), u64::from(dn_c.ks))
        };
        // the MTP layer's experts stay EP (FLASHNEXT-PLAN §13 item 5)
        let (eloc, e_lo, shared) = if tm_force.is_some() {
            dm.mtp_experts()
        } else {
            // FN114c: the fused train's shared rows on BOTH ranks under `--fn-shared-expert split`
            (
                dm.eloc,
                dm.e_lo,
                dm.shared || (fused && self.shared_split != 0),
            )
        };
        let eloc = u64::from(eloc);
        let r = m * dm.topk;
        let me = eloc.min(r);
        let pcap = r + 15 * me + cdiv(m, 16) * 16;
        let tc = moe_tiles_cap(m, tm, eloc);
        let ids = match self.glue_ids(r * 4) {
            Some(a) => a,
            None => self.z(r * 4)?,
        };
        let wts = self.z(r * 4)?;
        let pos = self.z(r * 4)?;
        let row_tok = self.o(pcap * 4)?;
        let row_route = self.z(pcap * 4)?;
        let te = self.z(tc * 4)?;
        let t0 = self.z(tc * 4)?;
        let tr = self.z(tc * 4)?;
        let ecnt = self.z(eloc * 4)?;
        let meta = self.z(8 * 4)?;
        let blk = self.z(cdiv(m, 32) * eloc * 4)?;
        let rank = self.z(r * 4)?;
        let arrive = self.z(4)?;
        let i = |x: u64| Arg::I(x as i32);
        if front {
            // FN31's front half: the router GEMM at the CLASS rows' split (FN24: a b1 verify keeps
            // T = 1's split 4 -- the split is bytes) + the route in one workgroup's LDS
            let rm = self.rm(m) as u32;
            let (_, sp) = self
                .rules
                .bgemm_route("moe.router", rm, ex as u32)
                .context("bgemm moe.router")?;
            // QW4-WP6: the split IS the rules row's (Flash-Next's table == `moe::router_split`,
            // host test; Qwen4's `moe.router` row is s4 to 4 rows, then s1 -- WP2c)
            ensure!(
                [1, 2, 4].contains(&sp),
                "the rules' router split {sp} at {rm} rows has no fused front body (s1 / s2 / s4)"
            );
            ensure!(!wide_front || sp == 4, "Qwen4 wide front requires four K slices");
            let ft = moe::FrontTrain {
                split: sp,
                waves: if wide_front { 16 } else { moe::FrontTrain::WAVES },
                unrolled: true,
                route: self.route_form,
            };
            // QW4-WP1c: the partials and the grid at the geometry's experts (Flash-Next 512 =
            // `FrontTrain::part_floats` / `grid`'s)
            let part = self.s(u64::from(ft.split) * m * ex * 4)?;
            ensure!(self.moe_sync != 0, "the front half needs the sync region");
            let slot = moe_sync_slot_bytes(dm.eloc);
            let fsync = self.moe_sync + (m - 1) * slot + slot - 4 * moe::FrontTrain::SYNC_WORDS;
            let g = [
                dm.experts / (16 * ft.waves),
                (m as u32).div_ceil(16),
                ft.split,
            ];
            // FN163 (`--fn-route163 b1`): the split-4 front's register-rank twin (same args, grid)
            let mut fsym = if wide_front {
                saber_kernels::qw4::FRONT10.to_owned()
            } else {
                ft.symbol()
            };
            if let Some(t) = saber_kernels::flashnext::route163::front_route(&fsym) {
                if self.route163_site(saber_kernels::flashnext::route163::B1) {
                    fsym = t.to_string();
                }
            }
            self.run(
                &fsym,
                [u64::from(g[0]), u64::from(g[1]), u64::from(g[2])],
                u64::from(ft.threads()),
                vec![
                    Arg::P(mx.bi),
                    Arg::P(lw.router),
                    Arg::P(part),
                    Arg::P(fsync),
                    Arg::P(logits),
                    i(geo_h),
                    i(m),
                    i(u64::from(e_lo)),
                    i(eloc),
                    i(tm),
                    i(u64::from(shared)),
                    Arg::P(ids),
                    Arg::P(wts),
                    Arg::P(pos),
                    Arg::P(row_tok),
                    Arg::P(row_route),
                    Arg::P(te),
                    Arg::P(t0),
                    Arg::P(tr),
                    Arg::P(ecnt),
                    Arg::P(meta),
                ],
                Group::Moe,
            )?;
            self.moe_front_blocks += 1;
            self.front10_saved += u32::from(wide_front);
            return Ok(MoeRoute {
                logits,
                sg,
                ids,
                wts,
                pos,
                row_tok,
                row_route,
                te,
                t0,
                tr,
                meta,
                pcap,
                tc,
                tm,
                gu_ks,
                dn_ks,
            });
        }
        // FN30: under the fused train `moe::route_symbol(T)` (FN31's LDS route at T 1..16:
        // FN4's tables by construction, 3,534 oracle cases); FN49b: the seven-launch train
        // takes it too at the DPP default (FN49a's oracle: 4,548 cases, 0 bytes)
        let mut rsym = if fused || self.route_form == moe::RouteForm::Dpp {
            moe::route_symbol_form(m as u32, self.route_form)
        } else {
            moe::ROUTE_SYMBOL
        };
        let mut rthr = 256;
        {
            // FN111 t3: FN4's route at 17..64 tokens -> the LDS + DPP body at 16 waves (byte-equal)
            use saber_kernels::flashnext::tiles111 as t111;
            if rsym == moe::ROUTE_SYMBOL
                && self.route_form == moe::RouteForm::Dpp
                && (t111::T3_MIN_T..=t111::T3_MAX_T).contains(&(m as u32))
                && self.tile111_site(t111::T3)
            {
                rsym = t111::SYMS[2];
                rthr = t111::T3_THREADS;
            }
            // FN163 (`--fn-route163 b8`): the shipped selection at 32 waves + one packed scan
            // (byte-equal to every shipped route at 9..64 rows; same args, grid)
            use saber_kernels::flashnext::route163 as r163;
            if self.route_form == moe::RouteForm::Dpp
                && r163::route_takes(rsym, m as u32)
                && self.route163_site(r163::B8)
            {
                rsym = r163::ROUTE_SYM;
                rthr = r163::ROUTE_THREADS;
            }
        }
        if !fused && dm.experts == 256 && dm.topk == 8 && m > 256 && self.d.get("moe_route_topk8_cnt64_e256").is_ok() {
            self.run(
                "moe_route_topk8_cnt64_e256",
                [cdiv(m, 64), 1, 1],
                256,
                vec![
                    Arg::P(logits),
                    i(m),
                    i(u64::from(e_lo)),
                    i(eloc),
                    i(tm),
                    i(u64::from(shared)),
                    Arg::P(ids),
                    Arg::P(wts),
                    Arg::P(pos),
                    Arg::P(row_tok),
                    Arg::P(row_route),
                    Arg::P(te),
                    Arg::P(t0),
                    Arg::P(tr),
                    Arg::P(ecnt),
                    Arg::P(meta),
                    Arg::P(blk),
                    Arg::P(rank),
                    Arg::P(arrive),
                ],
                Group::Moe,
            )?;
            self.run(
                "moe_route_topk8_place64_e256",
                [cdiv(r, 256), 1, 1],
                256,
                vec![
                    Arg::P(ids),
                    Arg::P(blk),
                    Arg::P(rank),
                    Arg::P(pos),
                    Arg::P(row_tok),
                    Arg::P(row_route),
                    i(m),
                    i(u64::from(e_lo)),
                    i(eloc),
                ],
                Group::Moe,
            )?;
            self.mq3_added += 1;
        } else {
            self.run(
                rsym,
                [cdiv(m, 32), 1, 1],
                rthr,
                vec![
                    Arg::P(logits),
                    i(m),
                    i(u64::from(e_lo)),
                    i(eloc),
                    i(tm),
                    i(u64::from(shared)),
                    Arg::P(ids),
                    Arg::P(wts),
                    Arg::P(pos),
                    Arg::P(row_tok),
                    Arg::P(row_route),
                    Arg::P(te),
                    Arg::P(t0),
                    Arg::P(tr),
                    Arg::P(ecnt),
                    Arg::P(meta),
                    Arg::P(blk),
                    Arg::P(rank),
                    Arg::P(arrive),
                ],
                Group::Moe,
            )?;
        }
        Ok(MoeRoute {
            logits,
            sg,
            ids,
            wts,
            pos,
            row_tok,
            row_route,
            te,
            t0,
            tr,
            meta,
            pcap,
            tc,
            tm,
            gu_ks,
            dn_ks,
        })
    }

    /// The expert half over the xptr tables `(xgu, xdn)`: grouped gate_up, silu-quant, grouped
    /// down, combine (4 launches). Returns the MoE output (the carry when `carry_out`).
    pub fn moe_experts(
        &mut self,
        rt: &MoeRoute,
        mx: &MixOutBufs,
        m: u64,
        xgu: u64,
        xdn: u64,
        carry_out: bool,
    ) -> anyhow::Result<u64> {
        let geo_h = self.dims.h;
        let MoeRoute {
            sg,
            wts,
            pos,
            row_tok,
            te,
            t0,
            tr,
            meta,
            pcap,
            tc,
            tm,
            ..
        } = *rt;
        if self.dims.xmq {
            return self.moe_experts_macaq(rt, mx, m, xgu, xdn, carry_out);
        }
        ensure!(
            mx.q8 != 0 && mx.scale != 0,
            "L{}: W4A8 moe_experts requires MixOut::Q8 (got null q8/scale)",
            self.layer
        );
        let grouped = |em: &mut Self,
                       g: MoeGemm,
                       a: u64,
                       a_s: u64,
                       xp: u64,
                       c: u64,
                       n: u64,
                       k: u64,
                       ks: u64|
         -> anyhow::Result<()> {
            let (part, cnt) = if ks > 1 {
                (em.s(ks * pcap * n * 4)?, em.z(tc * (n / 128) * 4)?)
            } else {
                (0, 0)
            };
            // FN80b-2: the cell's symbol at the rank's expert shape (FN80b-1's key: the TP half's
            // down at DBK 64; identical to `moe::grouped_symbol` for the whole expert)
            let cell = moe::Cell {
                ks: ks as u32,
                tm: tm as u32,
            };
            let shape = em.dims.xshape();
            // FN150: NVFP4 records run FN148's form (b) at the same cell (+ `gsplit`); FN152:
            // FN151's `_p1` twin of that cell where one exists (`xnv_plain` = FN150's route)
            let sym = if em.dims.xnv {
                let body = if em.dims.xnv_plain {
                    moe::Nvfp4Body::Plain
                } else {
                    moe::Nvfp4Body::P1
                };
                moe::nvfp4_symbol_body(shape, g, cell, body).map_err(|e| anyhow::anyhow!("{e}"))?
            } else {
                match g {
                    MoeGemm::GateUp => shape.gate_up_symbol(cell, moe::DECODE_BODY),
                    MoeGemm::Down => shape
                        .down_symbol(cell, moe::DECODE_BODY)
                        .map_err(|e| anyhow::anyhow!("{e}"))?,
                }
            };
            let mut args = vec![
                Arg::P(a),
                Arg::P(xp),
                Arg::P(te),
                Arg::P(t0),
                Arg::P(tr),
                Arg::P(row_tok),
                Arg::P(meta),
                Arg::P(a_s),
                Arg::P(part),
                Arg::P(cnt),
                Arg::P(c),
                Arg::I(n as i32),
                Arg::I(k as i32),
                Arg::I(pcap as i32),
            ];
            if em.dims.xnv {
                args.push(Arg::I(moe::nvfp4_gsplit(g, n as u32) as i32));
            }
            em.run(&sym, [n / 128, tc, ks], 256, args, Group::Moe)
        };
        // FN80b-2: the TP-split form computes this rank's half of every expert (gate_up N 640 =
        // gate rows then up rows of the half, the silu at n 320, down K 320); the partial outputs
        // ride the post-MoE all-reduce the layer already pays
        let inter = self.dims.x_inter();
        let gu = self.s(pcap * 2 * inter * 2)?;
        grouped(
            self,
            MoeGemm::GateUp,
            mx.q8,
            mx.scale,
            xgu,
            gu,
            2 * inter,
            geo_h,
            rt.gu_ks,
        )?;
        if let Some(lora) = self.lora {
            for sl in lora.shared_gu.iter().flatten() {
                self.lora_add(sl, mx.bi, gu, m, 2 * inter, meta, Group::Moe)?;
            }
        }
        let q = self.s(pcap * inter)?;
        let sc = self.s(pcap * 4)?;
        self.run(
            moe::SILU_SYMBOL,
            [pcap, 1, 1],
            256,
            vec![
                Arg::P(gu),
                Arg::P(q),
                Arg::P(sc),
                Arg::I(inter as i32),
                Arg::P(row_tok),
                Arg::P(meta),
            ],
            Group::Moe,
        )?;
        let y = self.s(pcap * geo_h * 2)?;
        grouped(self, MoeGemm::Down, q, sc, xdn, y, geo_h, inter, rt.dn_ks)?;
        if let Some(sl) = self.lora.and_then(|l| l.shared_down) {
            self.lora_shared_down_add(&sl, gu, y, meta, m)?;
        }
        if self.tap_moe && self.layer == self.tap_layer {
            for (n, a_, b_) in [
                ("moe.gu", gu, pcap * 2 * inter * 2),
                ("moe.q", q, pcap * inter),
                ("moe.sc", sc, pcap * 4),
                ("moe.y", y, pcap * geo_h * 2),
            ] {
                self.taps.push((n.to_string(), a_, b_));
            }
        }
        let out = if carry_out {
            let slot = (self.layer.max(0) as usize) % 2;
            self.arena.carry[slot].take(m * geo_h * 2)?
        } else {
            self.s(m * geo_h * 2)?
        };
        self.run(
            moe::COMBINE_SYMBOL,
            [m, 1, 1],
            256,
            vec![
                Arg::P(y),
                Arg::P(wts),
                Arg::P(pos),
                Arg::P(sg),
                Arg::P(meta),
                Arg::P(out),
                Arg::I(geo_h as i32),
            ],
            Group::Moe,
        )?;
        Ok(out)
    }

    /// MACFN3b: [`Self::moe_experts`] over the MACaQ int4 tp2 half records (`Dims::xmq`): the token
    /// producer (the layer-shared t, had32, the int8 row a token -- once a layer -- + the route's
    /// shared-expert tiles copied into shared-only tables), gate_up as the shipped MXFP4 cell over the
    /// shared-only tables (the shared expert's MXFP4 record, the e4m3 block input, the route's own
    /// class split) + the MACaQ `_sx` cell over the full route (its shared tiles exit), the silu twin
    /// (routed rows: the expert's own t_dn + had32 + int8; shared rows: the shipped silu-quant's e4m3
    /// law), down the same pair, FN4's combine. 3 launches more than the seven-launch train
    /// (`mq3_added`).
    pub fn moe_experts_macaq(
        &mut self,
        rt: &MoeRoute,
        mx: &MixOutBufs,
        m: u64,
        xgu: u64,
        xdn: u64,
        carry_out: bool,
    ) -> anyhow::Result<u64> {
        let geo_h = self.dims.h;
        let MoeRoute {
            sg,
            wts,
            pos,
            row_tok,
            te,
            t0,
            tr,
            meta,
            pcap,
            tc,
            tm,
            gu_ks,
            dn_ks,
            ..
        } = *rt;
        let mq = self
            .mq3
            .context("--fn-experts-fmt macaq: the MACaQ route's boot region is not set")?;
        let fn_ep_tqd = self.dims.xtq && self.dims.h == 2560 && self.dims.x_inter() == 640;
        ensure!(
            fn_ep_tqd
                || ((self.dims.xtp2 || self.dims.tp == 1)
                    && self.dims.shared
                    && self.dims.eloc == self.dims.experts),
            "--fn-experts-fmt macaq: the tp2 form with the shared expert's half on both ranks"
        );
        ensure!(
            m <= mq.rows,
            "--fn-experts-fmt macaq: a MoE block of {m} rows past the region's {} rows",
            mq.rows
        );
        let sh_tm = if self.dims.xtq { tm.min(4) } else { tm };
        let sh_tiles = m.div_ceil(16).div_ceil(sh_tm);
        ensure!(
            sh_tiles <= mq.tiles,
            "--fn-experts-fmt macaq: {sh_tiles} shared tiles past the region's {}",
            mq.tiles
        );
        let l = u64::try_from(self.layer.max(0)).unwrap_or(0);
        ensure!(
            l < u64::from(super::plan::geo_layers()),
            "--fn-experts-fmt macaq: layer {l} has no tsh row"
        );
        let (tq, tsc, msh, te_sh, t0_sh, tr_sh) = mq.addrs();
        let shape = self.dims.xshape();
        let inter = self.dims.x_inter();
        let i = |x: u64| Arg::I(x as i32);
        if self.dims.xtq {
            return self.moe_experts_tqd4(rt, mx, m, (xgu, xdn), carry_out, mq, sh_tiles, l);
        }
        if self.dims.xmq_sh {
            return self.moe_experts_macaq_shq(rt, mx, m, xgu, xdn, carry_out, (tq, tsc));
        }
        // the token producer (+ the shared-only tables)
        self.run(
            moe::MACFN3_TOK_SH_SYMBOL,
            [m, 1, 1],
            256,
            vec![
                Arg::P(mx.bi),
                Arg::P(mq.tsh + l * geo_h * 4),
                Arg::P(tq),
                Arg::P(tsc),
                i(geo_h),
                Arg::P(meta),
                Arg::P(te),
                Arg::P(t0),
                Arg::P(tr),
                Arg::P(msh),
                Arg::P(te_sh),
                Arg::P(t0_sh),
                Arg::P(tr_sh),
                i(sh_tiles),
                i(u64::from(self.dims.eloc)),
            ],
            Group::Moe,
        )?;
        // one shipped MXFP4 cell over the shared-only tables (the shared expert's record)
        let shared = |em: &mut Self,
                      g: MoeGemm,
                      a: u64,
                      a_s: u64,
                      xp: u64,
                      c: u64,
                      n: u64,
                      k: u64,
                      ks: u64|
         -> anyhow::Result<()> {
            let (part, cnt) = if ks > 1 {
                (em.s(ks * pcap * n * 4)?, em.z(sh_tiles * (n / 128) * 4)?)
            } else {
                (0, 0)
            };
            let cell = moe::Cell {
                ks: ks as u32,
                tm: tm as u32,
            };
            let sym = match g {
                MoeGemm::GateUp => shape.gate_up_symbol(cell, moe::DECODE_BODY),
                MoeGemm::Down => shape
                    .down_symbol(cell, moe::DECODE_BODY)
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
            };
            em.run(
                &sym,
                [n / 128, sh_tiles, ks],
                256,
                vec![
                    Arg::P(a),
                    Arg::P(xp),
                    Arg::P(te_sh),
                    Arg::P(t0_sh),
                    Arg::P(tr_sh),
                    Arg::P(row_tok),
                    Arg::P(msh),
                    Arg::P(a_s),
                    Arg::P(part),
                    Arg::P(cnt),
                    Arg::P(c),
                    i(n),
                    i(k),
                    i(pcap),
                ],
                Group::Moe,
            )
        };
        // one MACaQ `_sx` cell over the full route (ks 1)
        let routed = |em: &mut Self,
                      g: MoeGemm,
                      a: u64,
                      a_s: u64,
                      xp: u64,
                      c: u64,
                      n: u64,
                      k: u64|
         -> anyhow::Result<()> {
            let sym =
                moe::macfn3_symbol(shape, g, tm as u32).map_err(|e| anyhow::anyhow!("{e}"))?;
            em.run(
                &sym,
                [n / 128, tc, 1],
                256,
                vec![
                    Arg::P(a),
                    Arg::P(xp),
                    Arg::P(te),
                    Arg::P(t0),
                    Arg::P(tr),
                    Arg::P(row_tok),
                    Arg::P(meta),
                    Arg::P(a_s),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(c),
                    i(n),
                    i(k),
                    i(pcap),
                ],
                Group::Moe,
            )
        };
        let gu = self.s(pcap * 2 * inter * 2)?;
        shared(
            self,
            MoeGemm::GateUp,
            mx.q8,
            mx.scale,
            xgu,
            gu,
            2 * inter,
            geo_h,
            gu_ks,
        )?;
        routed(self, MoeGemm::GateUp, tq, tsc, xgu, gu, 2 * inter, geo_h)?;
        if let Some(lora) = self.lora {
            for sl in lora.shared_gu.iter().flatten() {
                self.lora_add(sl, mx.bi, gu, m, 2 * inter, meta, Group::Moe)?;
            }
        }
        let q = self.s(pcap * inter)?;
        let sc = self.s(pcap * 4)?;
        self.run(
            moe::MACFN3_SILU_MX_SYMBOL,
            [tc, 1, 1],
            64,
            vec![
                Arg::P(gu),
                Arg::P(xdn),
                Arg::P(te),
                Arg::P(t0),
                Arg::P(tr),
                Arg::P(meta),
                Arg::P(q),
                Arg::P(sc),
                Arg::P(0),
                i(inter),
            ],
            Group::Moe,
        )?;
        let y = self.s(pcap * geo_h * 2)?;
        shared(self, MoeGemm::Down, q, sc, xdn, y, geo_h, inter, dn_ks)?;
        routed(self, MoeGemm::Down, q, sc, xdn, y, geo_h, inter)?;
        if let Some(sl) = self.lora.and_then(|l| l.shared_down) {
            self.lora_shared_down_add(&sl, gu, y, meta, m)?;
        }
        if self.tap_moe && self.layer == self.tap_layer {
            for (n, a_, b_) in [
                ("moe.gu", gu, pcap * 2 * inter * 2),
                ("moe.q", q, pcap * inter),
                ("moe.sc", sc, pcap * 4),
                ("moe.y", y, pcap * geo_h * 2),
            ] {
                self.taps.push((n.to_string(), a_, b_));
            }
        }
        let out = if carry_out {
            let slot = (self.layer.max(0) as usize) % 2;
            self.arena.carry[slot].take(m * geo_h * 2)?
        } else {
            self.s(m * geo_h * 2)?
        };
        self.run(
            moe::COMBINE_SYMBOL,
            [m, 1, 1],
            256,
            vec![
                Arg::P(y),
                Arg::P(wts),
                Arg::P(pos),
                Arg::P(sg),
                Arg::P(meta),
                Arg::P(out),
                Arg::I(geo_h as i32),
            ],
            Group::Moe,
        )?;
        self.mq3_added += 3;
        Ok(out)
    }

    /// TQD-B (`Dims::xtq`): [`Self::moe_experts_macaq`] with the routed experts on tag-4 tqd t4
    /// records: MACFN3b's token producer (the MACaQ token row + the shared-only tables) and the
    /// shared expert on MACFN5's int4 cells over those tables (gate_up, the MACaQ silu, down);
    /// `tqd4_tok` (the layer's gate_up input signs, had_2048, q8 a token + the tqd4 item table + the
    /// down row map), the tqd4 gate_up body over the route's routed tiles (bf16 rotated Y), `tqd4_silu`
    /// (inverse rotation, silu, down rotation, q8 a rank's 256), the tqd4 down body, `tqd4_epi` (the
    /// down output's inverse rotation in place), FN4's combine -- 6 launches more than the
    /// seven-launch train (`mq3_added`). The shared and routed rows share every buffer (disjoint
    /// rows), so the arena takes what MACFN5's route takes.
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_tqd4(
        &mut self,
        rt: &MoeRoute,
        mx: &MixOutBufs,
        m: u64,
        (xgu, xdn): (u64, u64),
        carry_out: bool,
        mq: Mq3Region,
        sh_tiles: u64,
        l: u64,
    ) -> anyhow::Result<u64> {
        let geo_h = self.dims.h;
        let MoeRoute {
            sg,
            wts,
            pos,
            row_tok,
            te,
            t0,
            tr,
            meta,
            pcap,
            tc,
            tm,
            ..
        } = *rt;
        let tq4 = mq
            .tqd
            .context("--fn-experts-fmt tqd4: the tqd4 route's boot region is not set")?;
        let inter = self.dims.x_inter();
        let fn_i640 = geo_h == 2560 && inter == 640;
        ensure!(
            (geo_h == 2048 && (inter == 256 || inter == 512)) || fn_i640,
            "--fn-experts-fmt tqd4: the bodies serve Qwen4's tp2 half (H 2048, I 256/512) or Flash-Next EP (H 2560, I 640), not H {geo_h} I {inter}"
        );
        let i512 = inter == 512;
        ensure!(
            pcap <= tq4.pcap_cap && tc <= tq4.tc_cap,
            "--fn-experts-fmt tqd4: a route of {pcap} rows / {tc} tiles past the region's {} / {}",
            tq4.pcap_cap,
            tq4.tc_cap
        );
        let (tq, tsc, msh, te_sh, t0_sh, tr_sh) = mq.addrs();
        let shape = self.dims.xshape();
        let e_sh = u64::from(self.dims.eloc);
        let i = |x: u64| Arg::I(x as i32);
        if self.dims.shared {
            self.run(
                moe::MACFN3_TOK_SH_SYMBOL,
                [m, 1, 1],
                256,
                vec![
                    Arg::P(mx.bi),
                    Arg::P(mq.tsh + l * geo_h * 4),
                    Arg::P(tq),
                    Arg::P(tsc),
                    i(geo_h),
                    Arg::P(meta),
                    Arg::P(te),
                    Arg::P(t0),
                    Arg::P(tr),
                    Arg::P(msh),
                    Arg::P(te_sh),
                    Arg::P(t0_sh),
                    Arg::P(tr_sh),
                    i(sh_tiles),
                    i(e_sh),
                ],
                Group::Moe,
            )?;
        }
        self.run(
            moe::TQD4_TOK_SYMBOL,
            [m, 1, 1],
            256,
            vec![
                Arg::P(mx.bi),
                Arg::P(tq4.tqs + l * (geo_h / 8)),
                Arg::P(tq4.xq),
                Arg::P(tq4.xs),
                Arg::P(tq4.xa),
                Arg::P(meta),
                Arg::P(te),
                Arg::P(t0),
                Arg::P(tr),
                Arg::P(tq4.tab),
                Arg::P(tq4.dnrows),
                i(tc),
                i(pcap),
                i(e_sh),
            ],
            Group::Moe,
        )?;
        // the shared expert: MACFN5's int4 cell over the shared-only tables (capped at tm=4 = 64 rows/tile).
        // All macfn5 / mqflat / macfn9 cells take runtime (N, K) and serve IH=256, IH=512, and I=640.
        let sh_tm = tm.min(4);
        let sh_shape = if i512 || fn_i640 {
            moe::ExpertShape::TpHalf
        } else {
            shape
        };
        let shared = |em: &mut Self,
                      g: MoeGemm,
                      a: u64,
                      a_s: u64,
                      xp: u64,
                      c: u64,
                      n: u64,
                      k: u64|
         -> anyhow::Result<()> {
            let sym = if em.macaq_prefill_go && sh_tm == 4 {
                moe::mqflat_prefill_symbol(sh_shape, g, 4)
            } else if em.macaq_prefill_wc && sh_tm == 4 {
                moe::macfn9_prefill_symbol(sh_shape, g, 4)
            } else {
                moe::macfn5_symbol(sh_shape, g, sh_tm as u32)
            }
            .map_err(|e| anyhow::anyhow!("{e}"))?;
            em.run(
                &sym,
                [n / 128, sh_tiles, 1],
                256,
                vec![
                    Arg::P(a),
                    Arg::P(xp),
                    Arg::P(te_sh),
                    Arg::P(t0_sh),
                    Arg::P(tr_sh),
                    Arg::P(row_tok),
                    Arg::P(msh),
                    Arg::P(a_s),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(c),
                    i(n),
                    i(k),
                    i(pcap),
                ],
                Group::Moe,
            )
        };
        // the routed experts: the tqd4 body over the route's tiles (the item table's)
        let routed = |em: &mut Self,
                      g: MoeGemm,
                      rows: u64,
                      x: u64,
                      sx: u64,
                      sa: u64,
                      y: u64,
                      n: u64|
         -> anyhow::Result<()> {
            // TQD-H (`--fn-tqd4-prefill tqdh`): the tm 4 band's gate_up on the latency-fixed body (byte-equal)
            // TQD-I (`tqdi`): at tm 4 (items <= 64 rows) the 2-n-tile twin (byte-equal)
            let (sym, thr, cols) = if i512 {
                if g == MoeGemm::GateUp && em.tqd4_pf_i && tm >= 4 {
                    (
                        moe::TQD4I_GU_N4_I512_SYMBOL.to_string(),
                        if em.dims.xexl3 {
                            512
                        } else {
                            moe::TQD4H_THREADS
                        },
                        if em.dims.xexl3 {
                            256
                        } else {
                            moe::TQD4I_GU_N4_COLS
                        },
                    )
                } else {
                    (
                        format!("{}_i512", moe::tqd4_symbol(g, tm as u32)),
                        moe::tqd4_threads(g),
                        16,
                    )
                }
            } else {
                match moe::tqd4h_pf_symbol(g) {
                    Some(_) if em.tqd4_pf_i && tm >= 4 => {
                        if em.dims.xexl3 {
                            (moe::TQD4I_GU_SYMBOL.to_string(), 512, 256)
                        } else if em.d.get(moe::TQD4I_GU_N4_SYMBOL).is_ok() {
                            (
                                moe::TQD4I_GU_N4_SYMBOL.to_string(),
                                moe::TQD4H_THREADS,
                                moe::TQD4I_GU_N4_COLS,
                            )
                        } else {
                            (
                                moe::TQD4I_GU_SYMBOL.to_string(),
                                moe::TQD4H_THREADS,
                                moe::TQD4I_GU_COLS,
                            )
                        }
                    }
                    Some(s) if em.tqd4_pf_h && tm >= 4 => (s.to_string(), moe::TQD4H_THREADS, 16),
                    _ => (moe::tqd4_symbol(g, tm as u32), moe::tqd4_threads(g), 16),
                }
            };
            em.run(
                &sym,
                [n / cols, tc, 1],
                u64::from(thr),
                vec![
                    Arg::P(xgu),
                    Arg::P(tq4.tab),
                    Arg::P(rows),
                    Arg::P(x),
                    Arg::P(sx),
                    Arg::P(sa),
                    Arg::P(y),
                ],
                Group::Moe,
            )
        };
        let gu = self.s(pcap * 2 * inter * 2)?;
        if self.dims.shared {
            shared(self, MoeGemm::GateUp, tq, tsc, xgu, gu, 2 * inter, geo_h)?;
        }
        routed(
            self,
            MoeGemm::GateUp,
            row_tok,
            if self.dims.xexl3 { mx.bi } else { tq4.xq },
            tq4.xs,
            tq4.xa,
            gu,
            2 * inter,
        )?;
        let q = self.s(pcap * inter)?;
        let sc = self.s(pcap * 4)?;
        let fold = self.tqd4_pf_i && tm >= 4;
        let y = self.s(pcap * geo_h * 2)?;
        if self.dims.shared {
            let (sh_silu_sym, sh_silu_thr) = if fn_i640 {
                (moe::FN_SH_SILU_SYMBOL, 256)
            } else {
                (moe::MACFN3_SILU_SYMBOL, 64)
            };
            self.run(
                sh_silu_sym,
                [sh_tiles, 1, 1],
                sh_silu_thr,
                vec![
                    Arg::P(gu),
                    Arg::P(xdn),
                    Arg::P(te_sh),
                    Arg::P(t0_sh),
                    Arg::P(tr_sh),
                    Arg::P(msh),
                    Arg::P(q),
                    Arg::P(sc),
                    Arg::P(0),
                    i(inter),
                ],
                Group::Moe,
            )?;
        }
        if fn_i640 {
            self.run(
                if self.tqd4_pf_w8 {
                    moe::TQD4_SILU_W8_SYMBOL
                } else {
                    moe::TQD4_SILU_SYMBOL
                },
                [tc, 1, 1],
                256,
                vec![
                    Arg::P(gu),
                    Arg::P(xdn),
                    Arg::P(te),
                    Arg::P(t0),
                    Arg::P(tr),
                    Arg::P(meta),
                    Arg::P(q),
                    Arg::P(sc),
                    Arg::P(tq4.sad),
                    i(u64::from(self.dims.rank)),
                    i(e_sh),
                ],
                Group::Moe,
            )?;
        } else if i512 {
            let rot_code: u64 = match self.tqd_down_rot_in {
                256 => 0,
                128 => 1,
                512 => 2,
                other => {
                    anyhow::bail!(
                        "--fn-experts-fmt tqdmix (TP=1): unsupported down rot_in {other} (supported: 128, 256, 512)"
                    );
                }
            };
            self.run(
                moe::TQD4_SILU_W8_I512_SYMBOL,
                [tc, 1, 1],
                256,
                vec![
                    Arg::P(gu),
                    Arg::P(xdn),
                    Arg::P(te),
                    Arg::P(t0),
                    Arg::P(tr),
                    Arg::P(meta),
                    Arg::P(q),
                    Arg::P(sc),
                    Arg::P(tq4.sad),
                    i(rot_code),
                    i(e_sh),
                ],
                Group::Moe,
            )?;
        } else {
            match self.tqd_down_rot_in {
                256 => {
                    self.run(
                        if self.tqd4_pf_w8 {
                            moe::TQD4_SILU_W8_SYMBOL
                        } else {
                            moe::TQD4_SILU_SYMBOL
                        },
                        [tc, 1, 1],
                        256,
                        vec![
                            Arg::P(gu),
                            Arg::P(xdn),
                            Arg::P(te),
                            Arg::P(t0),
                            Arg::P(tr),
                            Arg::P(meta),
                            Arg::P(q),
                            Arg::P(sc),
                            Arg::P(tq4.sad),
                            i(u64::from(self.dims.rank)),
                            i(e_sh),
                        ],
                        Group::Moe,
                    )?;
                }
                128 => {
                    self.run(
                        moe::TQD_SILU_R128_SYMBOL,
                        [tc, 1, 1],
                        256,
                        vec![
                            Arg::P(gu),
                            Arg::P(xdn),
                            Arg::P(te),
                            Arg::P(t0),
                            Arg::P(tr),
                            Arg::P(meta),
                            Arg::P(q),
                            Arg::P(sc),
                            Arg::P(tq4.sad),
                            i(u64::from(self.dims.rank)),
                            i(e_sh),
                        ],
                        Group::Moe,
                    )?;
                }
                512 => {
                    // Reuse `y` ([pcap, 2048] bf16) as temporary `u` ([pcap, 256] bf16) before Down
                    // runs: zero extra scratch arena bytes (preserves exact dry_run / borrow sizing).
                    let u = y;
                    self.run(
                        moe::TQD_SILU_H512_PRE_SYMBOL,
                        [tc, 1, 1],
                        256,
                        vec![
                            Arg::P(gu),
                            Arg::P(xdn),
                            Arg::P(te),
                            Arg::P(t0),
                            Arg::P(tr),
                            Arg::P(meta),
                            Arg::P(u),
                            i(u64::from(self.dims.rank)),
                            i(e_sh),
                        ],
                        Group::Moe,
                    )?;
                    let h512 = self
                        .h512_next
                        .take()
                        .context("rot_in=512: missing TP=2 H512 P2P channel")?;
                    self.run(
                        moe::TQD_H512_XCHG_Q8_SYMBOL,
                        [u64::from(moe::TQD_H512_XCHG_BLOCKS), 1, 1],
                        256,
                        vec![
                            Arg::P(u),
                            Arg::P(h512.peer_scr),
                            Arg::P(h512.my_scr),
                            Arg::P(h512.peer_flags),
                            Arg::P(h512.my_flags),
                            Arg::P(h512.seq),
                            Arg::P(meta),
                            Arg::P(q),
                            Arg::P(sc),
                            Arg::P(tq4.sad),
                            i(pcap),
                            i(h512.stride16),
                            i(u64::from(self.dims.rank)),
                            Arg::I(h512.drain),
                            Arg::I(h512.acq),
                        ],
                        Group::Moe,
                    )?;
                }
                other => {
                    anyhow::bail!(
                        "--fn-experts-fmt tqdmix: unsupported down rot_in {other} (supported: 128, 256, 512)"
                    );
                }
            }
        }
        if self.dims.shared {
            shared(self, MoeGemm::Down, q, sc, xdn, y, geo_h, inter)?;
        }
        // TQD-I / QW4-W2: the tm >= 4 prefill band's down with the epi pass folded (byte-equal)
        if fold {
            let (dn_sym, dn_thr) = if i512 {
                if self.d.get(moe::TQD4I_DN_EPI_W4N2_I512_SYMBOL).is_ok() {
                    (
                        moe::TQD4I_DN_EPI_W4N2_I512_SYMBOL,
                        u64::from(moe::TQD4I_DN_EPI_W4N2_THREADS),
                    )
                } else {
                    (moe::TQD4I_DN_EPI_I512_SYMBOL, u64::from(moe::TQD4H_THREADS))
                }
            } else if self.d.get(moe::TQD4I_DN_EPI_W4N2_SYMBOL).is_ok() {
                (
                    moe::TQD4I_DN_EPI_W4N2_SYMBOL,
                    u64::from(moe::TQD4I_DN_EPI_W4N2_THREADS),
                )
            } else {
                (moe::TQD4I_DN_EPI_SYMBOL, u64::from(moe::TQD4H_THREADS))
            };
            self.run(
                dn_sym,
                [geo_h / 128, tc, 1],
                dn_thr,
                vec![
                    Arg::P(xgu),
                    Arg::P(tq4.tab),
                    Arg::P(tq4.dnrows),
                    Arg::P(q),
                    Arg::P(sc),
                    Arg::P(tq4.sad),
                    Arg::P(y),
                    Arg::P(xdn),
                ],
                Group::Moe,
            )?;
        } else {
            routed(self, MoeGemm::Down, tq4.dnrows, q, sc, tq4.sad, y, geo_h)?;
            self.run(
                if self.tqd4_pf_w8 {
                    moe::TQD4_EPI_W8_SYMBOL
                } else {
                    moe::TQD4_EPI_SYMBOL
                },
                [tc, 1, 1],
                256,
                vec![
                    Arg::P(y),
                    Arg::P(xdn),
                    Arg::P(te),
                    Arg::P(t0),
                    Arg::P(tr),
                    Arg::P(meta),
                    i(e_sh),
                ],
                Group::Moe,
            )?;
        }
        if self.tap_moe && self.layer == self.tap_layer {
            for (n, a_, b_) in [
                ("moe.gu", gu, pcap * 2 * inter * 2),
                ("moe.q", q, pcap * inter),
                ("moe.sc", sc, pcap * 4),
                ("moe.y", y, pcap * geo_h * 2),
            ] {
                self.taps.push((n.to_string(), a_, b_));
            }
        }
        let out = if carry_out {
            let slot = (self.layer.max(0) as usize) % 2;
            self.arena.carry[slot].take(m * geo_h * 2)?
        } else {
            self.s(m * geo_h * 2)?
        };
        self.run(
            moe::COMBINE_SYMBOL,
            [m, 1, 1],
            256,
            vec![
                Arg::P(y),
                Arg::P(wts),
                Arg::P(pos),
                Arg::P(sg),
                Arg::P(meta),
                Arg::P(out),
                Arg::I(geo_h as i32),
            ],
            Group::Moe,
        )?;
        let base_add = if fold { 5 } else { 6 };
        let sh_sub = if self.dims.shared { 0 } else { 4 };
        self.mq3_added += (base_add - sh_sub) + u32::from(!i512 && self.tqd_down_rot_in == 512);
        Ok(out)
    }

    /// MACFN5 (`Dims::xmq_sh`): [`Self::moe_experts_macaq`] with the shared expert on its MACaQ int4
    /// half record (its xptr entry, `xtp2::shared_macaq_halves`): the token int8 row (MACFN3's
    /// stage-2 producer, once a layer), gate_up on the MACaQ cell over the FULL route (no `_sx`
    /// exit), the MACaQ silu on every tile (the shared expert's own t_dn), down the same, FN4's
    /// combine -- ONE launch more than the seven-launch train (`mq3_added`).
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_macaq_shq(
        &mut self,
        rt: &MoeRoute,
        mx: &MixOutBufs,
        m: u64,
        xgu: u64,
        xdn: u64,
        carry_out: bool,
        (tq, tsc): (u64, u64),
    ) -> anyhow::Result<u64> {
        let geo_h = self.dims.h;
        let MoeRoute {
            sg,
            wts,
            pos,
            row_tok,
            te,
            t0,
            tr,
            meta,
            pcap,
            tc,
            tm,
            ..
        } = *rt;
        let mq = self
            .mq3
            .context("--fn-macaq-shared int4: the MACaQ route's boot region is not set")?;
        let l = u64::try_from(self.layer.max(0)).unwrap_or(0);
        let shape = self.dims.xshape();
        let inter = self.dims.x_inter();
        let i = |x: u64| Arg::I(x as i32);
        self.run(
            moe::MACFN3_TOK_SYMBOL,
            [m, 1, 1],
            256,
            vec![
                Arg::P(mx.bi),
                Arg::P(mq.tsh + l * geo_h * 4),
                Arg::P(tq),
                Arg::P(tsc),
                i(geo_h),
            ],
            Group::Moe,
        )?;
        let cell = |em: &mut Self,
                    g: MoeGemm,
                    a: u64,
                    a_s: u64,
                    xp: u64,
                    c: u64,
                    n: u64,
                    k: u64|
         -> anyhow::Result<()> {
            let sym = if em.macaq_prefill_go && tm == 4 {
                moe::mqflat_prefill_symbol(shape, g, 4)
            } else if em.macaq_prefill_wc && tm == 4 {
                moe::macfn9_prefill_symbol(shape, g, 4)
            } else {
                moe::macfn5_symbol(shape, g, tm as u32)
            }
            .map_err(|e| anyhow::anyhow!("{e}"))?;
            em.run(
                &sym,
                [n / 128, tc, 1],
                256,
                vec![
                    Arg::P(a),
                    Arg::P(xp),
                    Arg::P(te),
                    Arg::P(t0),
                    Arg::P(tr),
                    Arg::P(row_tok),
                    Arg::P(meta),
                    Arg::P(a_s),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(c),
                    i(n),
                    i(k),
                    i(pcap),
                ],
                Group::Moe,
            )
        };
        let gu = self.s(pcap * 2 * inter * 2)?;
        cell(self, MoeGemm::GateUp, tq, tsc, xgu, gu, 2 * inter, geo_h)?;
        if let Some(lora) = self.lora {
            for sl in lora.shared_gu.iter().flatten() {
                self.lora_add(sl, mx.bi, gu, m, 2 * inter, meta, Group::Moe)?;
            }
        }
        let q = self.s(pcap * inter)?;
        let sc = self.s(pcap * 4)?;
        self.run(
            moe::MACFN3_SILU_SYMBOL,
            [tc, 1, 1],
            64,
            vec![
                Arg::P(gu),
                Arg::P(xdn),
                Arg::P(te),
                Arg::P(t0),
                Arg::P(tr),
                Arg::P(meta),
                Arg::P(q),
                Arg::P(sc),
                Arg::P(0),
                i(inter),
            ],
            Group::Moe,
        )?;
        let y = self.s(pcap * geo_h * 2)?;
        cell(self, MoeGemm::Down, q, sc, xdn, y, geo_h, inter)?;
        if let Some(sl) = self.lora.and_then(|l| l.shared_down) {
            self.lora_shared_down_add(&sl, gu, y, meta, m)?;
        }
        if self.tap_moe && self.layer == self.tap_layer {
            for (n, a_, b_) in [
                ("moe.gu", gu, pcap * 2 * inter * 2),
                ("moe.q", q, pcap * inter),
                ("moe.sc", sc, pcap * 4),
                ("moe.y", y, pcap * geo_h * 2),
            ] {
                self.taps.push((n.to_string(), a_, b_));
            }
        }
        let out = if carry_out {
            let slot = (self.layer.max(0) as usize) % 2;
            self.arena.carry[slot].take(m * geo_h * 2)?
        } else {
            self.s(m * geo_h * 2)?
        };
        self.run(
            moe::COMBINE_SYMBOL,
            [m, 1, 1],
            256,
            vec![
                Arg::P(y),
                Arg::P(wts),
                Arg::P(pos),
                Arg::P(sg),
                Arg::P(meta),
                Arg::P(out),
                Arg::I(geo_h as i32),
            ],
            Group::Moe,
        )?;
        self.mq3_added += 1;
        Ok(out)
    }

    /// FN30: FN26's fused back half (`moe::BackTrain`, ONE launch: the shared-expert gate GEMV,
    /// gate_up, silu-quant, down and the combine, ticket-ordered) over the route `rt` taken with
    /// `fused`; the split pair is the route's own class cell (`gu_ks` / `dn_ks`: FN24's width-1
    /// class keeps T = 1's ks4 / ks2 in a b1 verify), the body FN26's `DECODE_BODY`. Byte-identical
    /// to [`Self::moe_experts`] + the gate GEMV (FN26: 0 of 150,984 rows at T 1..40, both pairs).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_back(
        &mut self,
        rt: &MoeRoute,
        lw: &LayerW,
        mx: &MixOutBufs,
        m: u64,
        xgu: u64,
        xdn: u64,
        carry_out: bool,
    ) -> anyhow::Result<u64> {
        let geo_h = self.dims.h;
        let MoeRoute {
            sg,
            wts,
            pos,
            row_tok,
            te,
            t0,
            tr,
            meta,
            pcap,
            tc,
            tm,
            gu_ks,
            dn_ks,
            ..
        } = *rt;
        ensure!(
            !self.dims.xnv_plain,
            "--fn-experts-fmt nvfp4 on FN150's plain route: no fused back half (FN152's is P1's)"
        );
        if self.dims.xtq {
            return self.moe_back_tqd4(rt, lw, mx, m, (xgu, xdn), carry_out);
        }
        if self.dims.xmq {
            return self.moe_back_macaq(rt, lw, mx, m, xgu, xdn, carry_out);
        }
        let bt = moe::BackTrain {
            gu_ks: gu_ks as u32,
            dn_ks: dn_ks as u32,
            prefetch: moe::BACK_PREFETCH_BODY == moe::DecodeBody::Prefetch,
        };
        ensure!(
            tm == 1 && moe::BackTrain::CELLS.contains(&(bt.gu_ks, bt.dn_ks)),
            "no fused back half at tm {tm} ks {gu_ks}/{dn_ks}"
        );
        ensure!(
            (1..=u64::from(moe::BackTrain::MAX_TOKENS)).contains(&m),
            "the fused back half serves T <= {}, not {m}",
            moe::BackTrain::MAX_TOKENS
        );
        ensure!(
            self.moe_sync != 0,
            "the fused MoE train needs the boot's sync region (fn.moe.sync)"
        );
        let slot = moe_sync_slot_bytes(self.dims.eloc);
        ensure!(
            (moe::BackTrain::sync_words(tc as u32) + moe::FrontTrain::SYNC_WORDS) * 4 <= slot,
            "sync words of tc {tc} past the slot"
        );
        let sync = self.moe_sync + (m - 1) * slot;
        // FN80b-2: the rank's expert shape (FN80b-1's `moe_back_h2_*` at the TP half)
        let shape = self.dims.xshape();
        let gun = 2 * self.dims.x_inter();
        let p_gu = if gu_ks > 1 {
            self.s(gu_ks * pcap * gun * 4)?
        } else {
            0
        };
        let p_dn = if dn_ks > 1 {
            self.s(dn_ks * pcap * geo_h * 4)?
        } else {
            0
        };
        // FN4's split-K arrival counters (the kernels zero their own; seeded as the train's are)
        let cnt_gu = self.z(tc * (gun / 64) * 4)?;
        let cnt_dn = self.z(tc * (geo_h / 64) * 4)?;
        let gu = self.s(pcap * gun * 2)?;
        let q = self.s(pcap * self.dims.x_inter())?;
        let sc = self.s(pcap * 4)?;
        let y = self.s(pcap * geo_h * 2)?;
        // FN137: under the fused reduce the partial is scratch and the SUM takes the reduce's
        // place in the layer's carry (the standalone reduce's `carry` output)
        let far = self.far_next.take();
        let out = if carry_out && far.is_none() {
            let slot = (self.layer.max(0) as usize) % 2;
            self.arena.carry[slot].take(m * geo_h * 2)?
        } else {
            self.s(m * geo_h * 2)?
        };
        let red = if far.is_some() {
            let slot = (self.layer.max(0) as usize) % 2;
            self.arena.carry[slot].take(m * geo_h * 2)?
        } else {
            0
        };
        let i = |x: u64| Arg::I(x as i32);
        // FN84: the order law's symbol + (ram_lo, ram_hi, kint), or FN26's symbol at `id`
        let order = self.miss_order;
        let mo = match order.symbol(&bt) {
            Some(s) => {
                ensure!(
                    bt.prefetch,
                    "the FN84 order law is instantiated at the prefetch body only"
                );
                let k = order.kint(self.rules, m as u32).ok_or_else(|| {
                    anyhow::anyhow!(
                        "--fn-moe-miss-order {}: no [[moe_miss]] row holds {m} rows",
                        order.name()
                    )
                })?;
                Some((s, k))
            }
            None => None,
        };
        self.miss_launches[order.index()] += 1;
        // FN80b-2: the TP half's back half is FN80b-1's `moe_back_h2_*` (no FN84 order twin yet)
        ensure!(
            shape == moe::ExpertShape::Whole || mo.is_none(),
            "--fn-experts tp2: the FN84 miss order has no half-width back half (--fn-moe-miss-order)"
        );
        // FN114c: the shared tile at this rank's half (`moe_back_ss_*`, FN26's routed tiles)
        let ss = self.shared_split != 0;
        ensure!(
            !ss || (shape == moe::ExpertShape::Whole && mo.is_none() && bt.prefetch),
            "--fn-shared-expert split: the EP whole-expert train at the id order and the _p1 body only"
        );
        ensure!(
            far.is_none() || (shape == moe::ExpertShape::TpHalf && mo.is_none() && !ss && bt.prefetch),
            "--fn-moe-ar-push on: the fused reduce rides FN80b-1's id-order half-width _p1 back half only"
        );
        // FN152: NVFP4 records run FN151's body in the fused back half (id order, no shared split)
        ensure!(
            !self.dims.xnv || (mo.is_none() && !ss),
            "--fn-experts-fmt nvfp4: the fused back half is FN152's id-order train only (no FN84 \
             miss order, no shared split)"
        );
        let sym = match &mo {
            Some((s, _)) => s.clone(),
            None if self.dims.xnv => moe::nvfp4_back_symbol(shape, &bt, far.is_some())
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            None if ss => shared_split_symbol(&bt),
            None if far.is_some() => super::dev::far_symbol(bt.gu_ks, bt.dn_ks),
            None => shape.back_symbol(&bt).map_err(|e| anyhow::anyhow!("{e}"))?,
        };
        let mut args = vec![
            Arg::P(mx.q8),
            Arg::P(mx.scale),
            Arg::P(xgu),
            Arg::P(xdn),
            Arg::P(te),
            Arg::P(t0),
            Arg::P(tr),
            Arg::P(row_tok),
            Arg::P(meta),
            Arg::P(p_gu),
            Arg::P(p_dn),
            Arg::P(cnt_gu),
            Arg::P(cnt_dn),
            Arg::P(gu),
            Arg::P(q),
            Arg::P(sc),
            Arg::P(y),
            Arg::P(wts),
            Arg::P(pos),
            Arg::P(lw.sg),
            Arg::P(mx.bi),
            Arg::P(sg),
            Arg::P(out),
            Arg::P(sync),
            i(m),
            i(pcap),
            i(tc),
        ];
        if ss {
            args.push(Arg::P(
                self.shared_split + u64::from(lw.l) * SHX_TABLE_BYTES,
            ));
        }
        if let Some((_, k)) = mo {
            args.extend([
                Arg::L(self.miss_ram.0 as i64),
                Arg::L(self.miss_ram.1 as i64),
                Arg::I(k),
            ]);
        }
        if let Some(ch) = &far {
            args.push(Arg::Blob(ch.blob(red)));
        }
        self.run(
            &sym,
            [u64::from(shape.back_grid(&bt, tc as u32)), 1, 1],
            u64::from(moe::BackTrain::THREADS),
            args,
            Group::Moe,
        )?;
        if far.is_some() {
            self.ar_far += 1;
            return Ok(red);
        }
        Ok(out)
    }

    /// MACFN7 (`--fn-macaq-back fused|fused-tk`, `Dims::xmq_sh`): the MACaQ fused back half
    /// (`moe_macfn7`, ONE ticket-ordered launch: the shared-gate GEMV, (`tk`) the token int8 rows,
    /// gate_up, the silu-had32-int8 down input, down, the combine, + FN137's fused reduce when the
    /// layer took the channel) over the fused route `rt`. Without `tk` the token producer
    /// (`macfn3_tok_hadi8_t256`) runs first (+1 launch, `mq3_added`). Byte law: MACFN5's
    /// seven-launch MACaQ train (exact int32 sums at any split, a max amax).
    #[allow(clippy::too_many_arguments)]
    fn moe_back_macaq(
        &mut self,
        rt: &MoeRoute,
        lw: &LayerW,
        mx: &MixOutBufs,
        m: u64,
        xgu: u64,
        xdn: u64,
        carry_out: bool,
    ) -> anyhow::Result<u64> {
        let geo_h = self.dims.h;
        let MoeRoute {
            sg,
            wts,
            pos,
            row_tok,
            te,
            t0,
            tr,
            meta,
            pcap,
            tc,
            tm,
            gu_ks,
            dn_ks,
            ..
        } = *rt;
        // the split is not numerics here (exact int32 over K): the probe's fastest pair at every T
        let (mgu, mdn) = moe::MACFN7_KS;
        let tk = self
            .macaq_back
            .context("--fn-experts-fmt macaq: a fused MoE block under --fn-macaq-back legacy")?;
        ensure!(
            self.dims.xmq_sh,
            "--fn-macaq-back fused: the MACaQ shared expert's route only (--fn-macaq-shared int4)"
        );
        ensure!(
            tm == 1 && (1..=u64::from(moe::BackTrain::MAX_TOKENS)).contains(&m),
            "the MACaQ fused back half serves tm 1 at T <= {}, not tm {tm} T {m}",
            moe::BackTrain::MAX_TOKENS
        );
        ensure!(
            self.miss_order
                .symbol(&moe::BackTrain {
                    gu_ks: gu_ks as u32,
                    dn_ks: dn_ks as u32,
                    prefetch: true,
                })
                .is_none()
                && self.shared_split == 0,
            "--fn-macaq-back fused: the id order without a shared split only"
        );
        ensure!(
            self.moe_sync != 0,
            "the fused MoE train needs the boot's sync region (fn.moe.sync)"
        );
        let mq = self
            .mq3
            .context("--fn-experts-fmt macaq: the MACaQ route's boot region is not set")?;
        ensure!(
            m <= mq.rows,
            "--fn-experts-fmt macaq: a MoE block of {m} rows past the region's {} rows",
            mq.rows
        );
        let l = u64::try_from(self.layer.max(0)).unwrap_or(0);
        ensure!(
            l < u64::from(super::plan::geo_layers()),
            "--fn-experts-fmt macaq: layer {l} has no tsh row"
        );
        let (tq, tsc, ..) = mq.addrs();
        let tsh = mq.tsh + l * geo_h * 4;
        let slot = moe_sync_slot_bytes(self.dims.eloc);
        ensure!(
            (moe::macfn7_sync_words(tc as u32) + moe::FrontTrain::SYNC_WORDS) * 4 <= slot,
            "MACFN7: sync words of tc {tc} past the slot"
        );
        let sync = self.moe_sync + (m - 1) * slot;
        let shape = self.dims.xshape();
        let inter = self.dims.x_inter();
        let gun = 2 * inter;
        let i = |x: u64| Arg::I(x as i32);
        if !tk {
            self.run(
                moe::MACFN3_TOK_SYMBOL,
                [m, 1, 1],
                256,
                vec![
                    Arg::P(mx.bi),
                    Arg::P(tsh),
                    Arg::P(tq),
                    Arg::P(tsc),
                    i(geo_h),
                ],
                Group::Moe,
            )?;
            self.mq3_added += 1;
        }
        let (mgu, mdn) = (u64::from(mgu), u64::from(mdn));
        let p_gu = if mgu > 1 {
            self.s(mgu * pcap * gun * 4)?
        } else {
            0
        };
        let p_dn = if mdn > 1 {
            self.s(mdn * pcap * geo_h * 4)?
        } else {
            0
        };
        let cnt_gu = self.z(tc * (gun / 64) * 4)?;
        let cnt_dn = self.z(tc * (geo_h / 64) * 4)?;
        let gu = self.s(pcap * gun * 2)?;
        let q = self.s(pcap * inter)?;
        let sc = self.s(pcap * 4)?;
        let y = self.s(pcap * geo_h * 2)?;
        let far = self.far_next.take();
        let out = if carry_out && far.is_none() {
            let slot = (self.layer.max(0) as usize) % 2;
            self.arena.carry[slot].take(m * geo_h * 2)?
        } else {
            self.s(m * geo_h * 2)?
        };
        let red = if far.is_some() {
            let slot = (self.layer.max(0) as usize) % 2;
            self.arena.carry[slot].take(m * geo_h * 2)?
        } else {
            0
        };
        self.miss_launches[self.miss_order.index()] += 1;
        let sym = moe::macfn7_back_symbol(shape, mgu as u32, mdn as u32, far.is_some(), tk)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut args = vec![
            Arg::P(tq),
            Arg::P(tsc),
            Arg::P(xgu),
            Arg::P(xdn),
            Arg::P(te),
            Arg::P(t0),
            Arg::P(tr),
            Arg::P(row_tok),
            Arg::P(meta),
            Arg::P(p_gu),
            Arg::P(p_dn),
            Arg::P(cnt_gu),
            Arg::P(cnt_dn),
            Arg::P(gu),
            Arg::P(q),
            Arg::P(sc),
            Arg::P(y),
            Arg::P(wts),
            Arg::P(pos),
            Arg::P(lw.sg),
            Arg::P(mx.bi),
            Arg::P(sg),
            Arg::P(out),
            Arg::P(sync),
            i(m),
            i(pcap),
            i(tc),
            Arg::P(tsh),
        ];
        if let Some(ch) = &far {
            args.push(Arg::Blob(ch.blob(red)));
        }
        if self.tap_moe && self.layer == self.tap_layer {
            for (n, a_, b_) in [
                ("moe.gu", gu, pcap * gun * 2),
                ("moe.q", q, pcap * inter),
                ("moe.sc", sc, pcap * 4),
                ("moe.y", y, pcap * geo_h * 2),
            ] {
                self.taps.push((n.to_string(), a_, b_));
            }
        }
        // QW4-WP1c: MACFN7's name carries no shape token: `run` routes its twin through
        // `qw4::MOE_EXTRAS`; its grid is read at the geometry (Flash-Next: `moe::macfn7_back_grid`)
        let (sym, grid) = if super::boot_geom().is_flashnext_shape() {
            (
                sym,
                u64::from(moe::macfn7_back_grid(
                    m as u32, mgu as u32, mdn as u32, tk, tc as u32,
                )),
            )
        } else {
            let ih = self.dims.inter / 2;
            let nb = u64::from(moe::N_TILE);
            let g = 1 + if tk { m } else { 0 } + tc * (2 * ih / nb) * mgu + tc * (geo_h / nb) * mdn;
            (sym, g)
        };
        self.run(
            &sym,
            [grid, 1, 1],
            u64::from(moe::BackTrain::THREADS),
            args,
            Group::Moe,
        )?;
        self.macaq_fused += 1;
        if far.is_some() {
            self.ar_far += 1;
            return Ok(red);
        }
        Ok(out)
    }

    /// TQD-D (`Dims::xtq` under the fused train): the tqd4 fused back half (`tqd4_back`, ONE
    /// ticket-ordered launch: the shared-gate GEMV, the MACaQ + tqd4 token int8 rows, gate_up (the
    /// shared tile on MACFN7's int4 body, routed tiles on the tqd4 m16 body), the down input rows
    /// (MACaQ silu / tqd4 silu on one wave), down (routed: the tqd4 body + `tqd4_epi`'s inverse
    /// rotation of the block), the combine, + FN137's fused reduce when the layer took the channel)
    /// over the fused route `rt`. Byte law: TQD-B's seven-launch tqd4 route
    /// ([`Self::moe_experts_tqd4`], `--fn-moe-train legacy`, the control).
    fn moe_back_tqd4(
        &mut self,
        rt: &MoeRoute,
        lw: &LayerW,
        mx: &MixOutBufs,
        m: u64,
        (xgu, xdn): (u64, u64),
        carry_out: bool,
    ) -> anyhow::Result<u64> {
        let geo_h = self.dims.h;
        let MoeRoute {
            sg,
            wts,
            pos,
            row_tok,
            te,
            t0,
            tr,
            meta,
            pcap,
            tc,
            tm,
            gu_ks,
            dn_ks,
            ..
        } = *rt;
        let tk = self
            .macaq_back
            .context("--fn-experts-fmt tqd4: a fused MoE block under --fn-macaq-back legacy")?;
        ensure!(
            tk && self.dims.xmq_sh,
            "--fn-experts-fmt tqd4: the fused back half carries the token rows inside \
             (--fn-macaq-back auto|fused-tk) and the MACaQ shared expert"
        );
        let inter = self.dims.x_inter();
        ensure!(
            (geo_h == 2048 && (inter == 256 || inter == 512)) || (geo_h == 2560 && inter == 640),
            "--fn-experts-fmt tqd4: the fused back half serves Qwen4 (H 2048, I in {{256, 512}}) \
             or Flash-Next EP (H 2560, I 640), not H {geo_h} I {inter}"
        );
        let i512 = inter == 512;
        ensure!(
            tm == 1 && (1..=u64::from(moe::BackTrain::MAX_TOKENS)).contains(&m),
            "the tqd4 fused back half serves tm 1 at T <= {}, not tm {tm} T {m}",
            moe::BackTrain::MAX_TOKENS
        );
        ensure!(
            self.miss_order
                .symbol(&moe::BackTrain {
                    gu_ks: gu_ks as u32,
                    dn_ks: dn_ks as u32,
                    prefetch: true,
                })
                .is_none()
                && self.shared_split == 0,
            "--fn-experts-fmt tqd4: the fused back half in the id order without a shared split only"
        );
        ensure!(
            self.moe_sync != 0,
            "the fused MoE train needs the boot's sync region (fn.moe.sync)"
        );
        let mq = self
            .mq3
            .context("--fn-experts-fmt tqd4: the MACaQ route's boot region is not set")?;
        let tq4 = mq
            .tqd
            .context("--fn-experts-fmt tqd4: the tqd4 route's boot region is not set")?;
        ensure!(
            m <= mq.rows && pcap <= tq4.pcap_cap,
            "--fn-experts-fmt tqd4: a MoE block of {m} rows / {pcap} route rows past the region's {} / {}",
            mq.rows,
            tq4.pcap_cap
        );
        let l = u64::try_from(self.layer.max(0)).unwrap_or(0);
        ensure!(
            l < u64::from(super::plan::geo_layers()),
            "--fn-experts-fmt tqd4: layer {l} has no tsh row"
        );
        let (tq, tsc, ..) = mq.addrs();
        let tsh = mq.tsh + l * geo_h * 4;
        let slot = moe_sync_slot_bytes(self.dims.eloc);
        ensure!(
            (moe::macfn7_sync_words(tc as u32) + moe::FrontTrain::SYNC_WORDS) * 4 <= slot,
            "TQD-D: sync words of tc {tc} past the slot"
        );
        let sync = self.moe_sync + (m - 1) * slot;
        let gun = 2 * inter;
        let i = |x: u64| Arg::I(x as i32);
        let cnt_gu = self.z(tc * (gun / 64) * 4)?;
        let cnt_dn = self.z(tc * (geo_h / 64) * 4)?;
        let gu = self.s(pcap * gun * 2)?;
        let q = self.s(pcap * inter)?;
        let sc = self.s(pcap * 4)?;
        let y = self.s(pcap * geo_h * 2)?;
        let far = self.far_next.take();
        let out = if carry_out && far.is_none() {
            let slot = (self.layer.max(0) as usize) % 2;
            self.arena.carry[slot].take(m * geo_h * 2)?
        } else {
            self.s(m * geo_h * 2)?
        };
        let red = if far.is_some() {
            let slot = (self.layer.max(0) as usize) % 2;
            self.arena.carry[slot].take(m * geo_h * 2)?
        } else {
            0
        };
        self.miss_launches[self.miss_order.index()] += 1;
        let mut args = vec![
            Arg::P(tq),
            Arg::P(tsc),
            Arg::P(xgu),
            Arg::P(xdn),
            Arg::P(te),
            Arg::P(t0),
            Arg::P(tr),
            Arg::P(row_tok),
            Arg::P(meta),
            Arg::P(0),
            Arg::P(0),
            Arg::P(cnt_gu),
            Arg::P(cnt_dn),
            Arg::P(gu),
            Arg::P(q),
            Arg::P(sc),
            Arg::P(y),
            Arg::P(wts),
            Arg::P(pos),
            Arg::P(lw.sg),
            Arg::P(mx.bi),
            Arg::P(sg),
            Arg::P(out),
            Arg::P(sync),
            i(m),
            i(pcap),
            i(tc),
            Arg::P(tsh),
            Arg::P(tq4.tqs + l * (geo_h / 8)),
            Arg::P(tq4.xq),
            Arg::P(tq4.xs),
            Arg::P(tq4.xa),
            Arg::P(tq4.sad),
            i(u64::from(self.dims.eloc)),
            i(u64::from(self.dims.rank)),
        ];
        if let Some(ch) = &far {
            args.push(Arg::Blob(ch.blob(red)));
        }
        let r512_fused = !i512 && self.tqd_down_rot_in == 512 && self.tqd_has_r512_back;
        if r512_fused {
            let h512 = self
                .h512_next
                .take()
                .context("moe_back_tqd4 (rot_in=512): missing H512 P2P channel")?;
            args.push(Arg::Blob(h512.blob()));
        }
        if self.tap_moe && self.layer == self.tap_layer {
            for (n, a_, b_) in [
                ("moe.gu", gu, pcap * gun * 2),
                ("moe.q", q, pcap * inter),
                ("moe.sc", sc, pcap * 4),
                ("moe.y", y, pcap * geo_h * 2),
            ] {
                self.taps.push((n.to_string(), a_, b_));
            }
        }
        let fn_i640 = geo_h == 2560 && inter == 640;
        let back_grid = if fn_i640 {
            moe::tqd4_back_grid_fn(m as u32, tc as u32)
        } else if i512 && self.dims.xexl3 {
            ensure!(far.is_none(), "TP=1 i512 fused back half does not use far");
            moe::exl3_back_grid_i512(m as u32, tc as u32)
        } else if i512 {
            ensure!(far.is_none(), "TP=1 i512 fused back half does not use far");
            moe::tqd4_back_grid_i512(m as u32, tc as u32)
        } else if self.dims.xexl3 {
            moe::exl3_back_grid(m as u32, tc as u32)
        } else {
            moe::tqd4_back_grid(m as u32, tc as u32)
        };
        let back_sym = if i512 {
            moe::TQD4_BACK_I512_SYMBOL
        } else if r512_fused {
            moe::tqd4_back_r512_symbol(far.is_some())
        } else {
            moe::tqd4_back_symbol(far.is_some())
        };
        self.run(
            back_sym,
            [u64::from(back_grid), 1, 1],
            u64::from(moe::BackTrain::THREADS),
            args,
            Group::Moe,
        )?;
        self.macaq_fused += 1;
        if far.is_some() {
            self.ar_far += 1;
            return Ok(red);
        }
        Ok(out)
    }

    /// FN50: the MTP expert half over the MIXED table (Qwen's fp8 routed experts, `xptr[2e + 1]` =
    /// their fp32 block scales; the bf16 shared expert `[w, 0]`): the per-128 activation quant of
    /// the token rows, gate_up as two launches over the same tiles (`fn50::fp8_symbol` -- bf16
    /// tiles exit -- then `fn50::bf16_symbol` at the bf16 arm's split -- fp8 tiles exit), the bf16
    /// SiluAndMul, the quant of the compact rows, down as two launches, FN4's combine (8 launches;
    /// `fn50::MOE_BLOCK_LAUNCHES_FP8` with the route half).
    pub fn moe_experts_fp8(
        &mut self,
        rt: &MoeRoute,
        mx: &MixOutBufs,
        m: u64,
        xgu: u64,
        xdn: u64,
        carry_out: bool,
    ) -> anyhow::Result<u64> {
        let geo_h = self.dims.h;
        use saber_kernels::fn50;
        let MoeRoute {
            sg,
            wts,
            pos,
            row_tok,
            te,
            t0,
            tr,
            meta,
            pcap,
            tc,
            ..
        } = *rt;
        let quant = |em: &mut Self, x: u64, rows: u64, n: u64| -> anyhow::Result<(u64, u64)> {
            let (q, s) = (em.s(rows * n)?, em.s(rows * (n / 128) * 4)?);
            em.run(
                fn50::ACT_QUANT_SYMBOL,
                [fn50::act_quant_blocks(rows, n), 1, 1],
                fn50::ACT_QUANT_THREADS,
                vec![
                    Arg::P(x),
                    Arg::P(q),
                    Arg::P(s),
                    Arg::I(rows as i32),
                    Arg::I(n as i32),
                ],
                Group::Moe,
            )?;
            Ok((q, s))
        };
        let grouped = |em: &mut Self,
                       gather: bool,
                       (a8, as8): (u64, u64),
                       a: u64,
                       xp: u64,
                       c: u64,
                       n: u64,
                       k: u64,
                       ks: u64|
         -> anyhow::Result<()> {
            let tabs = [
                Arg::P(xp),
                Arg::P(te),
                Arg::P(t0),
                Arg::P(tr),
                Arg::P(row_tok),
                Arg::P(meta),
            ];
            let mut args = vec![Arg::P(a8)];
            args.extend(tabs.iter().cloned());
            args.extend([Arg::P(as8), Arg::P(c), Arg::I(n as i32), Arg::I(k as i32)]);
            em.run(
                fn50::fp8_symbol(gather),
                [n / 128, tc, 1],
                128,
                args,
                Group::Moe,
            )?;
            let (part, cnt) = if ks > 1 {
                (em.s(ks * pcap * n * 4)?, em.z(tc * (n / 64) * 4)?)
            } else {
                (0, 0)
            };
            let mut args = vec![Arg::P(a)];
            args.extend(tabs);
            args.extend([
                Arg::P(part),
                Arg::P(cnt),
                Arg::P(c),
                Arg::I(n as i32),
                Arg::I(k as i32),
                Arg::I(pcap as i32),
            ]);
            em.run(
                fn50::bf16_symbol(gather),
                [n / 64, tc, ks],
                128,
                args,
                Group::Moe,
            )
        };
        let xi = self.dims.inter;
        let gu = self.s(pcap * 2 * xi * 2)?;
        let a8 = quant(self, mx.bi, m, geo_h)?;
        grouped(self, true, a8, mx.bi, xgu, gu, 2 * xi, geo_h, rt.gu_ks)?;
        let act = self.s(pcap * xi * 2)?;
        self.run(
            "fn_moe_silu_mul_bf16_t256",
            [pcap, 1, 1],
            256,
            vec![
                Arg::P(gu),
                Arg::P(act),
                Arg::I(xi as i32),
                Arg::P(row_tok),
                Arg::P(meta),
            ],
            Group::Moe,
        )?;
        let d8 = quant(self, act, pcap, xi)?;
        let y = self.s(pcap * geo_h * 2)?;
        grouped(self, false, d8, act, xdn, y, geo_h, xi, rt.dn_ks)?;
        let out = if carry_out {
            let slot = (self.layer.max(0) as usize) % 2;
            self.arena.carry[slot].take(m * geo_h * 2)?
        } else {
            self.s(m * geo_h * 2)?
        };
        self.run(
            moe::COMBINE_SYMBOL,
            [m, 1, 1],
            256,
            vec![
                Arg::P(y),
                Arg::P(wts),
                Arg::P(pos),
                Arg::P(sg),
                Arg::P(meta),
                Arg::P(out),
                Arg::I(geo_h as i32),
            ],
            Group::Moe,
        )?;
        Ok(out)
    }

    /// FN15: the MTP expert half over the resident bf16 tables (`xptr[2e]` = the expert's weight):
    /// FN6's grouped bf16 gate_up (A rows gathered by token), `fn_moe_silu_mul_bf16_t256`, the
    /// grouped bf16 down, FN4's combine (4 launches, the block's 7 with the route half).
    pub fn moe_experts_bf16(
        &mut self,
        rt: &MoeRoute,
        mx: &MixOutBufs,
        m: u64,
        xgu: u64,
        xdn: u64,
        carry_out: bool,
    ) -> anyhow::Result<u64> {
        let geo_h = self.dims.h;
        let MoeRoute {
            sg,
            wts,
            pos,
            row_tok,
            te,
            t0,
            tr,
            meta,
            pcap,
            tc,
            ..
        } = *rt;
        let grouped = |em: &mut Self,
                       gather: bool,
                       a: u64,
                       xp: u64,
                       c: u64,
                       n: u64,
                       k: u64,
                       ks: u64|
         -> anyhow::Result<()> {
            let (part, cnt) = if ks > 1 {
                (em.s(ks * pcap * n * 4)?, em.z(tc * (n / 64) * 4)?)
            } else {
                (0, 0)
            };
            em.run(
                saber_kernels::fn6::MtpExperts::Bf16.symbol(gather),
                [n / 64, tc, ks],
                128,
                vec![
                    Arg::P(a),
                    Arg::P(xp),
                    Arg::P(te),
                    Arg::P(t0),
                    Arg::P(tr),
                    Arg::P(row_tok),
                    Arg::P(meta),
                    Arg::P(part),
                    Arg::P(cnt),
                    Arg::P(c),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                    Arg::I(pcap as i32),
                ],
                Group::Moe,
            )
        };
        let xi = self.dims.inter;
        let gu = self.s(pcap * 2 * xi * 2)?;
        grouped(self, true, mx.bi, xgu, gu, 2 * xi, geo_h, rt.gu_ks)?;
        let act = self.s(pcap * xi * 2)?;
        self.run(
            "fn_moe_silu_mul_bf16_t256",
            [pcap, 1, 1],
            256,
            vec![
                Arg::P(gu),
                Arg::P(act),
                Arg::I(xi as i32),
                Arg::P(row_tok),
                Arg::P(meta),
            ],
            Group::Moe,
        )?;
        let y = self.s(pcap * geo_h * 2)?;
        grouped(self, false, act, xdn, y, geo_h, xi, rt.dn_ks)?;
        let out = if carry_out {
            let slot = (self.layer.max(0) as usize) % 2;
            self.arena.carry[slot].take(m * geo_h * 2)?
        } else {
            self.s(m * geo_h * 2)?
        };
        self.run(
            moe::COMBINE_SYMBOL,
            [m, 1, 1],
            256,
            vec![
                Arg::P(y),
                Arg::P(wts),
                Arg::P(pos),
                Arg::P(sg),
                Arg::P(meta),
                Arg::P(out),
                Arg::I(geo_h as i32),
            ],
            Group::Moe,
        )?;
        Ok(out)
    }

    /// FN15: the MTP pass BEFORE its layer (4 launches, `fn6::MTP_PRE_LAYER_LAUNCHES`):
    /// `fn_mtp_norms` (the embedding norm + ONE norm over the whole 10,240 stream), `fc_embedding`,
    /// `fc_hidden` at M = 4 x rows (the four HC streams share the weight), `fn_mtp_add`
    /// (`x[t, s] = bf16(fe[t] + fh[t, s])`, HC-outer). `emb` `[m, H]`, `hid` `[m, W]` bf16.
    /// Returns `x` `[m, W]` in carry slot 1 (the MTP layer, index 48, resets slot 0).
    pub fn mtp_pre(&mut self, w: &MtpW, emb: u64, hid: u64, m: u64) -> anyhow::Result<u64> {
        let (geo_h, geo_w) = (self.dims.h, self.dims.w);
        self.route_m = None;
        self.layer = super::plan::geo_layers() as i32;
        self.arena.new_layer();
        self.arena.carry[1].reset();
        let en = self.s(m * geo_h * 2)?;
        let hn = self.s(m * geo_w * 2)?;
        self.run(
            "fn_mtp_norms",
            [2 * m, 1, 1],
            256,
            vec![
                Arg::P(emb),
                Arg::P(w.ne),
                Arg::P(en),
                Arg::P(hid),
                Arg::P(w.nh),
                Arg::P(hn),
                Arg::I(m as i32),
            ],
            Group::Proj,
        )?;
        let fe = self.s(m * geo_h * 2)?;
        self.gemm("mtp.fc", en, w.fce, fe, m, geo_h, geo_h, Group::Proj)?;
        let fh = self.s(4 * m * geo_h * 2)?;
        self.gemm("mtp.fc", hn, w.fch, fh, 4 * m, geo_h, geo_h, Group::Proj)?;
        let x = self.arena.carry[1].take(m * geo_w * 2)?;
        self.run(
            "fn_mtp_add",
            [cdiv(m * geo_w / 8, 256), 1, 1],
            256,
            vec![Arg::P(fe), Arg::P(fh), Arg::P(x), Arg::I(m as i32)],
            Group::Proj,
        )?;
        Ok(x)
    }

    // ------------------------------------------------------------------------ PLE (layer 1)
    /// Returns (the stream after the PLE add, the PLE addition).
    fn ple(
        &mut self,
        pw: &PleW,
        m: u64,
        pend: &Pending,
        rows: u64,
        st: &LayerState,
        cc: &ChunkConsts,
    ) -> anyhow::Result<(u64, u64)> {
        let (geo_h, geo_w) = (self.dims.h, self.dims.w);
        let key = self.s(m * geo_w * 2)?;
        let val = self.s(m * geo_h * 2)?;
        self.gemm(
            "ple.key_proj",
            rows,
            pw.pkey,
            key,
            m,
            geo_w,
            geo_h,
            Group::Ple,
        )?;
        // FN38: `ple.value_proj` = `mtp.fc`'s bands to 2,048 rows, the wide rung above
        self.gemm(
            "ple.value_proj",
            rows,
            pw.pval,
            val,
            m,
            geo_h,
            geo_h,
            Group::Ple,
        )?;
        let gv = self.s(m * geo_w * 2)?;
        let xc = self.s(m * geo_w * 2)?;
        let xs = self.s(m * geo_w * 2)?;
        self.run(
            "fn_ple_gate_combine",
            [m, 1, 1],
            256,
            vec![
                Arg::P(pend.hid),
                Arg::P(pend.mo),
                Arg::P(pend.injo),
                Arg::P(key),
                Arg::P(val),
                Arg::P(pw.pk),
                Arg::P(pw.pq),
                Arg::P(pw.pc),
                Arg::P(xs),
                Arg::P(gv),
                Arg::P(xc),
            ],
            Group::Ple,
        )?;
        let out = self.s(m * geo_w * 2)?;
        let po = self.s(m * geo_w * 2)?;
        let sin = st.ple_st[(cc.chunk % 2) as usize];
        let sout = st.ple_st[((cc.chunk + 1) % 2) as usize];
        if let Some(tr) = cc.tree {
            self.run(
                "qw4_ple_conv_tree_h2048",
                [m, geo_w / 2048, 1],
                256,
                vec![
                    Arg::P(xc),
                    Arg::P(gv),
                    Arg::P(xs),
                    Arg::P(pw.pcw),
                    Arg::P(sin),
                    Arg::P(tr.tree_xc),
                    Arg::P(tr.ple_src),
                    Arg::I(0),
                    Arg::I(ple_hist() as i32),
                    Arg::P(out),
                    Arg::P(po),
                ],
                Group::Ple,
            )?;
        } else {
            self.run(
                "fn_ple_conv",
                // QW4-WP1c: y = the stream's 2,048-column blocks (Flash-Next 5, Qwen4 4)
                [m, geo_w / 2048, 1],
                256,
                vec![
                    Arg::P(xc),
                    Arg::P(gv),
                    Arg::P(xs),
                    Arg::P(pw.pcw),
                    Arg::P(cc.ple_seq),
                    Arg::P(cc.seq_row0),
                    Arg::P(cc.mv),
                    Arg::P(sin),
                    Arg::P(sout),
                    Arg::P(cc.drop),
                    Arg::P(cc.hi32),
                    Arg::I(ple_hist() as i32),
                    Arg::P(out),
                    Arg::P(po),
                ],
                Group::Ple,
            )?;
        }
        Ok((out, po))
    }
}

/// The route half's buffers, which the expert half and the capture read.
#[derive(Debug, Clone, Copy)]
pub struct MoeRoute {
    pub logits: u64,
    pub sg: u64,
    pub ids: u64,
    pub wts: u64,
    pub pos: u64,
    pub row_tok: u64,
    pub row_route: u64,
    pub te: u64,
    pub t0: u64,
    pub tr: u64,
    pub meta: u64,
    pub pcap: u64,
    pub tc: u64,
    pub tm: u64,
    pub gu_ks: u64,
    pub dn_ks: u64,
}

/// Where each rank's grouped GEMMs read their xptr tables, decided between the route half and the
/// expert half: the complete tier (and TP=1) answer from what is already resident; the demand path
/// (after `evict_all`) runs the route half, reads the routes back, resolves them (NVMe reads) and
/// uploads fresh tables.
pub trait XptrHook {
    /// `ids[r]`: rank r's route ids buffer (`m * 10` i32). Returns `(xgu, xdn)` per rank.
    fn tables(
        &mut self,
        ems: &mut [Emitter<'_>],
        layer: u32,
        ids: &[u64],
        m: u64,
    ) -> anyhow::Result<Vec<(u64, u64)>>;
}

/// The weights' own tables (TP=1, or a complete tier filled before the chunk).
pub struct Resident<'a>(pub &'a [LayerW]);

impl XptrHook for Resident<'_> {
    fn tables(
        &mut self,
        _ems: &mut [Emitter<'_>],
        _layer: u32,
        _ids: &[u64],
        _m: u64,
    ) -> anyhow::Result<Vec<(u64, u64)>> {
        Ok(self.0.iter().map(|w| (w.xgu, w.xdn)).collect())
    }
}

/// One decoder layer on 1 or 2 ranks (the harness's `run_layer`). `rows`: the PLE staged rows
/// `[m, 2560]` bf16 per rank (layer 1). The carry region of layer `l % 2` receives the pending
/// triple; the reduced attention output goes to scratch, the reduced MoE output to the carry.
#[allow(clippy::too_many_arguments)]
pub fn emit_layer(
    ems: &mut [Emitter<'_>],
    lws: &[LayerW],
    sts: &[LayerState],
    ins: &[LayerIn],
    rows: &[u64],
    cc: &[ChunkConsts],
    ar: &mut Option<&mut dyn Reduce>,
    hook: &mut dyn XptrHook,
) -> anyhow::Result<Vec<LayerOut>> {
    let geo_h = ems[0].dims.h;
    let n = ems.len();
    // TP=2 is the emitters' own dims: the one-process form emits both ranks, a worker process its
    // own rank only (FN13); the reduce is emitted either way.
    let tp2 = ems[0].dims.tp == 2;
    let m = u64::from(cc[0].m);
    let l = lws[0].l;
    let n0: Vec<u32> = ems.iter().map(Emitter::forward_launches).collect();
    // FN24: a TARGET verify step (w >= 2) routes every M-keyed cell at its class rows; the MTP
    // layer (the drafter) and every other form keep their own M
    for (r, em) in ems.iter_mut().enumerate() {
        let wide = cc[r].decode && cc[r].w > 1 && !lws[r].mtp;
        let class = u64::from(em.class_rows(&cc[r]));
        em.route_m = (wide && class != m).then_some((m, class));
        // FN78: the reduce's band law reads the form (decode forms reduce exactly, <= 64 rows)
        em.ar_decode = cc[r].decode;
        if wide {
            em.vclass_layers[usize::from(em.route_m.is_none())] += 1;
        }
    }
    // FN85: the arm runs at a TP = 2 TARGET decode / verify form of <= 64 rows (the drafter's MTP
    // layer, prefill chunks and the producer-rr arm keep the standalone reduce)
    let rp_form = tp2
        && m <= DECODE_RP_MAX_ROWS
        && ems
            .iter()
            .zip(lws)
            .zip(cc)
            .all(|((e, w), c)| e.ar_prologue && c.decode && !w.mtp && !e.rules.hc.rr_producer);
    for em in ems.iter_mut() {
        em.ar_rp_saved = 0;
        em.ar_far_saved = 0;
        em.far_next = None;
        em.h512_next = None;
        em.ar_mix_saved = 0;
        em.mix_next = None;
        em.mix_red = None;
        em.fuse86_saved = 0;
        em.hc_du_saved = 0;
        em.front10_saved = 0;
        em.i8r_saved = 0;
        em.df_saved = 0;
        em.pf122_added = 0;
        em.df2_added = 0;
        em.mq3_added = 0;
        em.loop_added = 0;
        em.sdma_added = 0;
    }
    // FN85: an incoming MoE partial (the previous layer's `Pending.rp`) is reduced by this layer's
    // attention-side combine down over the channel
    let rp_in: Vec<Option<RpChan>> = if ins.iter().any(|i| matches!(i, LayerIn::Pending(p) if p.rp))
    {
        ensure!(
            rp_form,
            "L{l}: a prologue-reduce partial outside the arm's form"
        );
        let red = ar.as_mut().context("TP=2 needs the reduce")?;
        let ch = red
            .rp_channel(ems, m * geo_h)
            .context("the reduce gave no prologue channel for an rp partial")?;
        ch.into_iter().map(Some).collect()
    } else {
        vec![None; n]
    };
    // FN164: the mixer-out reduce rides the out / o projection (`--fn-mixer-ar-push on|b1`) at a
    // TP = 2 TARGET decode / verify form of the W8 trunk whose reduce is the standalone exact one
    // (not FN85's prologue, not FN37's producer-rr) on a cell with a fused twin; `b1` = the
    // one-sequence forms only
    let mut mix_used = false;
    if tp2 {
        let red = ar.as_mut().context("TP=2 needs the reduce")?;
        let arm = red.mix_arm();
        let asked = arm != super::dev::MixPush::Off
            && !ems.iter().any(|e| e.lora.is_some_and(|l| l.attn_out.is_some()))
            && (0..n).all(|r| {
                cc[r].decode
                    && !lws[r].mtp
                    && lws[r].t8.is_some()
                    && (arm == super::dev::MixPush::On || cc[r].b == 1)
            });
        if asked {
            let form = !rp_form
                && ems
                    .iter()
                    .all(|e| !e.rules.hc.rr_producer && e.mix_cell_fuses(m));
            match form.then(|| red.mix_channel(ems, m * geo_h)).flatten() {
                Some(ch) => {
                    for (r, em) in ems.iter_mut().enumerate() {
                        em.mix_next = Some(ch[r]);
                        em.ar_mix_saved += 1;
                    }
                    mix_used = true;
                }
                None if !form => red.mix_stood_down(),
                None => {}
            }
        }
    }
    let mut sdma_out_used = false;
    if tp2
        && !mix_used
        && !rp_form
        && !lws[0].mtp
        && l >= super::plan::PLE_LAYER
        && m >= 512
        && !ems.iter().any(|e| e.lora.is_some_and(|l| l.attn_out.is_some()))
    {
        let moe_out_for_pre = |e: &Emitter<'_>, lw: &LayerW| -> MixOut { moe_mix_out(e.dims, lw) };
        let sp_k = super::dev::sdma_sp_slices(m);
        let can_slice_out = super::dev::sdma_sp_enabled()
            && super::dev::sdma_slice_out_proj_enabled()
            && (0..n).all(|r| {
                let e = &ems[r];
                let lw = &lws[r];
                !cc[r].decode
                    && e.t8_prefill
                    && lw.t8.is_some()
                    && e.rules.hc.i8r
                    && e.rules.hc.i8r_b128
                    && (e.fuse86 & saber_kernels::flashnext::fuse86::F1) != 0
                    && e.rules.kernels.gdn_norm_bf16_sigmoid
                        == saber_kernels::flashnext::fuse86::GDN_NORM
                    && e.rules.kernels.attn_gate_bf16 == saber_kernels::flashnext::fuse86::ATTN_GATE
                    && e.can_sp_mix(&lw.mhc, moe_out_for_pre(e, lw), m, sp_k)
            });
        if can_slice_out {
            if let Some(red) = ar.as_mut() {
                if let Some(plans) = red.sdma_prepare_sp_out(ems, m) {
                    for (r, em) in ems.iter_mut().enumerate() {
                        em.sdma_out_next = Some(plans[r]);
                    }
                    sdma_out_used = true;
                }
            }
        }
    }
    let mut am = Vec::with_capacity(n);
    let mut att = Vec::with_capacity(n);
    let mut ple = vec![None; n];
    for r in 0..n {
        let em = &mut ems[r];
        em.layer = l as i32;
        em.arena.new_layer();
        let slot = (l % 2) as usize;
        em.arena.carry[slot].reset();
        let lw = &lws[r];
        let (mode, src, blk, inj) = match (&ins[r], lw.ple) {
            (LayerIn::Embed(x), _) => (MixMode::Expand, *x, None, None),
            (LayerIn::Stream(x), _) => (MixMode::Mix, *x, None, None),
            (LayerIn::Pending(p), Some(pw)) => {
                let (x, po) = em.ple(&pw, m, p, rows[r], &sts[r], &cc[r])?;
                ple[r] = Some(po);
                (MixMode::Mix, x, None, None)
            }
            (LayerIn::Pending(p), None) => (MixMode::Combine, p.hid, Some(p.mo), Some(p.injo)),
        };
        let pre = match (&ins[r], lw.ple) {
            (LayerIn::Pending(p), None) => p.pre,
            _ => None,
        };
        // FN85: the previous layer left its MoE partial for THIS combine down to reduce
        if let LayerIn::Pending(p) = &ins[r] {
            if p.rp {
                ensure!(
                    mode == MixMode::Combine && pre.is_none(),
                    "L{l}: a prologue-reduce partial reached a {mode:?} mix"
                );
                let ch = rp_in[r].context("a prologue-reduce partial without its channel")?;
                let out = em.s(m * geo_h * 2)?;
                em.rp_next = Some(RpIn { ch, out });
            }
        }
        let in_sdma = match (&ins[r], lw.ple) {
            (LayerIn::Pending(p), None) => p.sdma,
            _ => None,
        };
        let mo = if let Some(sdma) = in_sdma {
            em.mix_sdma(&lw.ahc, mode, MixOut::Bf16, m, src, inj, false, sdma, false, false)?
        } else {
            em.mix(&lw.ahc, mode, MixOut::Bf16, m, src, blk, inj, false, pre)?
        };
        // QW4-DFP-A3: the DFlash2 drafter's tap (the attention-side mixer output = the block input)
        if let (Some(tb), false) = (em.df2_tap, lw.mtp) {
            let taps: &[u32] = if em.df2_tap_layers.is_empty() {
                &super::df2spec::TAP_LAYERS
            } else {
                &em.df2_tap_layers
            };
            if let Some(q) = taps.iter().position(|&t| t == l) {
                ensure!(
                    m <= em.df2_tap_rows,
                    "QW4-DFP: a {m}-row pass past the tap buffer's {} rows",
                    em.df2_tap_rows
                );
                let plane = em.df2_tap_rows * geo_h * 2;
                if em.df2_tap_stream_mean {
                    let elems = m * geo_h;
                    em.run(
                        "fn_stream_mean_bf16",
                        [elems.div_ceil(256), 1, 1],
                        256,
                        vec![
                            Arg::P(mo.hid),
                            Arg::P(tb + q as u64 * plane),
                            Arg::I(i32::try_from(m)?),
                            Arg::I(i32::try_from(geo_h)?),
                        ],
                        Group::Hc,
                    )?;
                } else {
                    let n16 = m * geo_h * 2 / 16;
                    em.run(
                        "fn119b_copy",
                        [n16.div_ceil(256), 1, 1],
                        256,
                        vec![
                            Arg::P(mo.bi),
                            Arg::P(tb + q as u64 * plane),
                            Arg::I(i32::try_from(n16)?),
                        ],
                        Group::Hc,
                    )?;
                }
                em.df2_added += 1;
            }
        }
        if let Some((log, _)) = em.pregate.filter(|_| cc[r].decode && !lw.mtp) {
            ensure!(
                m <= PREGATE_ROWS,
                "the pre-gate capture holds <= {PREGATE_ROWS} rows"
            );
            em.pregate_gemm(mo.bi, lw.router, log + pregate_slot(0, u64::from(l)), m)?;
        }
        // FN61c: the W8 trunk at DECODE forms; FN61e: and at PREFILL under `w8` / `w8-head` (the
        // bf16 records are dropped then: a dropped layer can never take the bf16 emission). The
        // MTP layer has none.
        em.t8_cur = lw.t8.filter(|_| cc[r].decode || em.t8_prefill);
        ensure!(
            lw.t8.is_none_or(|t| t.sfx == 0 || em.t8_cur.is_some()),
            "L{}: the bf16 trunk records were dropped but this form reads bf16",
            lw.l
        );
        em.t8_post = em.t8_cur.is_some();
        let a = match lw.mixer {
            MixerW::Gdn { .. } => em.gdn_core(&lw.mixer, mo.bi, m, &sts[r], &cc[r]),
            MixerW::Qsa { .. } => em.qsa_core(&lw.mixer, mo.bi, m, &sts[r], &cc[r]),
        };
        em.t8_cur = None;
        let a = a?;
        am.push(mo);
        att.push(a);
    }
    // FN37: the attention output's reduce also writes the MoE-side mix's x' and rr
    let mut att_pre = vec![None; n];
    // FN85: under the arm the MoE-side combine down reduces the attention partial in its prologue
    let mut att_rp: Vec<Option<RpIn>> = vec![None; n];
    // QW4-W10c: zero-CU hardware SDMA WHT6 prefill AllReduce overlap behind mhc Combine.
    let mut att_sdma: Vec<Option<SdmaPend>> = vec![None; n];
    let am_sp = ins.iter().zip(lws.iter()).all(|(inp, lw)| {
        lw.ple.is_none() && matches!(inp, LayerIn::Pending(p) if p.sdma.is_some_and(|s| s.sp))
    });
    if sdma_out_used {
        for (r, em) in ems.iter_mut().enumerate() {
            ensure!(
                em.sdma_out_next.is_none(),
                "L{l}: an SP out_proj SDMA plan was not taken by rank {r}"
            );
            let pend = em
                .sdma_out_pend
                .take()
                .with_context(|| format!("L{l}: SP out_proj SDMA left no SdmaPend"))?;
            att[r] = pend.out_base;
            att_sdma[r] = Some(pend);
        }
    } else if mix_used {
        // FN164: every rank's out / o projection took the channel and wrote the SUM
        for (r, em) in ems.iter_mut().enumerate() {
            ensure!(
                em.mix_next.is_none(),
                "L{l}: a fused mixer channel no out / o projection took"
            );
            att[r] = em
                .mix_red
                .take()
                .with_context(|| format!("L{l}: the fused mixer reduce left no SUM"))?;
        }
    } else if tp2 {
        let red = ar.as_mut().context("TP=2 needs the reduce")?;
        let moe_out_for = |e: &Emitter<'_>, lw: &LayerW| -> MixOut { moe_mix_out(e.dims, lw) };
        let twins = ems.iter().zip(lws.iter()).all(|(e, lw)| {
            e.rules
                .mix_plan_at(MixMode::Combine, moe_out_for(e, lw), e.rm(m) as u32, m as u32)
                .is_ok_and(|p| has_rp_twin(&e.hc_route(&p.down.symbol)))
        });
        let ch = if rp_form && twins {
            red.rp_channel(ems, m * geo_h)
        } else {
            None
        };
        let sp_k = super::dev::sdma_sp_slices(m);
        let want_sp_att = !rp_form
            && !lws[0].mtp
            && l >= super::plan::PLE_LAYER
            && super::dev::sdma_sp_enabled()
            && m >= 512
            && ems
                .iter()
                .zip(lws.iter())
                .all(|(e, lw)| e.can_sp_mix(&lw.mhc, moe_out_for(e, lw), m, sp_k));
        if let Some(ch) = ch {
            for (r, em) in ems.iter_mut().enumerate() {
                let out = em.s(m * geo_h * 2)?;
                att_rp[r] = Some(RpIn { ch: ch[r], out });
                em.ar_rp[0] += 1;
                em.ar_rp_saved += 1;
            }
        } else if let Some(pends) = if want_sp_att {
            match red.sdma_wht6_pack_push(ems, &att, m, false, true)? {
                Some(p) => Some(p),
                None => red.sdma_wht6_pack_push(ems, &att, m, false, false)?,
            }
        } else if !rp_form && !lws[0].mtp {
            red.sdma_wht6_pack_push(ems, &att, m, false, false)?
        } else {
            None
        } {
            for r in 0..n {
                att[r] = pends[r].out_base;
                att_sdma[r] = Some(pends[r]);
            }
        } else {
            if rp_form {
                for em in ems.iter_mut() {
                    em.ar_rp[1] += 1;
                }
            }
            let next: Vec<(u64, u64)> = am.iter().map(|o| (o.hid, o.injo)).collect();
            (att, att_pre) = red.reduce_hc(ems, &att, m * geo_h, false, &next)?;
        }
    }
    ensure!(
        !am_sp || att_sdma.iter().all(|s| s.is_some_and(|x| x.sp)),
        "L{l}: SP-sharded am.hid requires SP att_sdma"
    );
    let next_can_sdma = !lws[0].mtp
        && !ems.iter().any(|e| e.loop_no_rp)
        && l + 1 < super::plan::geo_layers()
        && l + 1 != super::plan::PLE_LAYER;
    let mm_sp = att_sdma.iter().all(|s| s.is_some_and(|x| x.sp));
    let full_hid_out = mm_sp && !next_can_sdma;
    for (r, em) in ems.iter_mut().enumerate() {
        if em.layer == em.tap_layer {
            em.taps.push(("att".into(), att[r], m * geo_h * 2));
        }
    }
    let mut mms = Vec::with_capacity(n);
    let mut rts = Vec::with_capacity(n);
    let mut fuseds = Vec::with_capacity(n);
    for r in 0..n {
        let em = &mut ems[r];
        em.rp_next = att_rp[r];
        let moe_out = moe_mix_out(em.dims, &lws[r]);
        let mm = if let Some(sdma) = att_sdma[r] {
            em.mix_sdma(
                &lws[r].mhc,
                MixMode::Combine,
                moe_out,
                m,
                am[r].hid,
                Some(am[r].injo),
                true,
                sdma,
                !am_sp,
                full_hid_out,
            )?
        } else {
            em.mix(
                &lws[r].mhc,
                MixMode::Combine,
                moe_out,
                m,
                am[r].hid,
                Some(att[r]),
                Some(am[r].injo),
                true,
                att_pre[r],
            )?
        };
        // FN85: the reduced attention output is what the rp down stored (the capture's `att`)
        if let Some(x) = att_rp[r] {
            att[r] = x.out;
        }
        if let Some((log, next)) = em
            .pregate
            .filter(|p| p.1 != 0 && cc[r].decode && !lws[r].mtp)
        {
            em.pregate_gemm(mm.bi, next, log + pregate_slot(1, u64::from(l) + 1), m)?;
        }
        // FN30: the target's MoE block at a decode / verify step of <= 64 rows runs FN26's
        // fused train (the drafter's bf16 experts and prefill chunks keep the seven); TP=2
        // `rot_in = 512` caps the single-window fused path at `R512_FUSED_MAX_ROWS` (16) and
        // falls back cleanly to the chunked `Legacy` train above that via `effective_moe_train`.
        let fused = !lws[r].mtp
            && !em.lora.is_some_and(|l| l.has_moe_lora())
            && moe_block_fused(em.effective_moe_train(m as u32), cc[r].decode, m as u32);
        if !lws[r].mtp {
            em.moe_blocks[usize::from(!fused)] += 1;
        }
        let rt = if lws[r].mtp && !lws[r].mtp_x4 {
            em.moe_route_tm(&lws[r], &mm, m, Some(1), false)?
        } else if lws[r].mtp {
            // FN134: the slab4 MTP layer routes over its EP tables whatever the target's form;
            // FN138: under `--fn-mtp-split tp2` over its half tables at the target's tp2 dims
            let keep = em.dims;
            em.dims = mtp_x4_dims(&lws[r], keep)?;
            let rt = em.moe_route(&lws[r], &mm, m, fused);
            em.dims = keep;
            rt?
        } else {
            em.moe_route(&lws[r], &mm, m, fused)?
        };
        fuseds.push(fused);
        mms.push(mm);
        rts.push(rt);
    }
    let ids: Vec<u64> = rts.iter().map(|t| t.ids).collect();
    // FN85: the MoE partial is left for the NEXT layer's attention-side combine down when that
    // layer is a target layer without PLE (the PLE layer's combine and the final mixer keep the
    // standalone reduce), at the arm's form; it then lives in the carry like the reduced output
    let moe_rp = rp_form
        && !ems.iter().any(|e| e.loop_no_rp || e.lora.is_some())
        && l + 1 < super::plan::geo_layers()
        && l + 1 != super::plan::PLE_LAYER
        && ems.iter().all(|e| {
            e.rules
                .mix_plan_at(MixMode::Combine, MixOut::Bf16, e.rm(m) as u32, m as u32)
                .is_ok_and(|p| has_rp_twin(&e.hc_route(&p.down.symbol)))
        });
    for em in ems.iter_mut() {
        if moe_rp {
            // counted at the producer: THIS layer's declared reduce is the one not emitted
            em.ar_rp[0] += 1;
            em.ar_rp_saved += 1;
        } else if rp_form {
            em.ar_rp[1] += 1;
        }
    }
    let xp = hook.tables(ems, l, &ids, m)?;
    // FN137: the MoE-out reduce rides the fused tp2 back half (`--fn-moe-ar-push on`) at a target
    // decode / verify form whose reduce is the standalone exact one (not FN85's prologue, not
    // FN37's producer-rr), on FN80b-1's id-order half-width body
    let far_form = tp2
        && !moe_rp
        && (0..n).all(|r| {
            let e = &ems[r];
            fuseds[r]
                && !lws[r].mtp
                && !e.rules.hc.rr_producer
                && e.dims.xshape() == moe::ExpertShape::TpHalf
                && e.miss_order
                    .symbol(&moe::BackTrain {
                        gu_ks: rts[r].gu_ks as u32,
                        dn_ks: rts[r].dn_ks as u32,
                        prefetch: true,
                    })
                    .is_none()
                && e.shared_split == 0
                && moe::BACK_PREFETCH_BODY == moe::DecodeBody::Prefetch
        });
    let mut far_used = false;
    if tp2 && !moe_rp {
        let red = ar.as_mut().context("TP=2 needs the reduce")?;
        if far_form {
            if let Some(ch) = red.far_channel(ems, m * geo_h) {
                for (r, em) in ems.iter_mut().enumerate() {
                    em.far_next = Some(ch[r]);
                    em.ar_far_saved += 1;
                }
                far_used = true;
            }
        } else if fuseds.iter().all(|f| *f) && !lws[0].mtp {
            red.far_stood_down();
        }
    }
    if tp2 && !lws[0].mtp && ems.iter().all(|e| e.dims.xtq && e.tqd_down_rot_in == 512) {
        let red = ar.as_mut().context("TP=2 rot_in=512 needs the reduce")?;
        let ch = if fuseds.iter().all(|f| *f) {
            red.h512_fused_channel(ems)
                .context("TP=2 rot_in=512: fused H512 P2P channel unavailable")?
        } else {
            red.h512_channel(ems)
                .context("TP=2 rot_in=512: H512 P2P channel unavailable")?
        };
        for (r, em) in ems.iter_mut().enumerate() {
            em.h512_next = Some(ch[r]);
        }
    }
    let mut mos = Vec::with_capacity(n);
    for r in 0..n {
        mos.push(if lws[r].mtp && lws[r].mtp_fp8 {
            ems[r].moe_experts_fp8(&rts[r], &mms[r], m, xp[r].0, xp[r].1, !tp2)?
        } else if lws[r].mtp && lws[r].mtp_x4 {
            // FN110: the trunk's grouped W4A8 train over the MTP's resident MXFP4 slab (FN134: at
            // the whole-expert shape and EP split under `--fn-experts tp2` too)
            let keep = ems[r].dims;
            ems[r].dims = mtp_x4_dims(&lws[r], keep)?;
            let mo = ems[r].moe_experts(&rts[r], &mms[r], m, xp[r].0, xp[r].1, !tp2);
            ems[r].dims = keep;
            mo?
        } else if lws[r].mtp {
            ems[r].moe_experts_bf16(&rts[r], &mms[r], m, xp[r].0, xp[r].1, !tp2)?
        } else if fuseds[r] {
            ems[r].moe_back(
                &rts[r],
                &lws[r],
                &mms[r],
                m,
                xp[r].0,
                xp[r].1,
                !tp2 || moe_rp,
            )?
        } else {
            ems[r].moe_experts(&rts[r], &mms[r], m, xp[r].0, xp[r].1, !tp2 || moe_rp)?
        });
    }
    // FN37: the MoE output's reduce also writes the next layer's (or the final mixer's) x' and rr
    let mut mos_pre = vec![None; n];
    // QW4-W10c: zero-CU hardware SDMA WHT6 prefill AllReduce overlap handed to next layer's ahc.
    let mut mos_sdma: Vec<Option<SdmaPend>> = vec![None; n];
    if far_used {
        ensure!(
            ems.iter().all(|e| e.far_next.is_none()),
            "L{l}: a fused-reduce channel no back half took"
        );
    }
    if tp2 && !moe_rp && !far_used {
        let red = ar.as_mut().context("TP=2 needs the reduce")?;
        if full_hid_out {
            let mm_hids: Vec<u64> = mms.iter().map(|o| o.hid).collect();
            let mm_injos: Vec<u64> = mms.iter().map(|o| o.injo).collect();
            red.sdma_sp_unshard_peer_half(ems, &mm_hids, &mm_injos, m)?;
        }
        if let Some(pends) = if next_can_sdma {
            red.sdma_wht6_pack_push(ems, &mos, m, true, mm_sp)?
        } else {
            None
        } {
            for r in 0..n {
                mos[r] = pends[r].out_base;
                mos_sdma[r] = Some(pends[r]);
            }
        } else {
            ensure!(
                !mm_sp || full_hid_out,
                "L{l}: SP-sharded mm.hid cannot exit without unshard"
            );
            let next: Vec<(u64, u64)> = mms.iter().map(|o| (o.hid, o.injo)).collect();
            (mos, mos_pre) = red.reduce_hc(ems, &mos, m * geo_h, true, &next)?;
        }
    }
    Ok((0..n)
        .map(|r| LayerOut {
            pend: Pending {
                hid: mms[r].hid,
                mo: mos[r],
                injo: mms[r].injo,
                pre: mos_pre[r],
                rp: moe_rp,
                sdma: mos_sdma[r],
            },
            att: att[r],
            ids: rts[r].ids,
            logits: rts[r].logits,
            ple: ple[r],
            launches: ems[r].forward_launches() - n0[r],
        })
        .collect())
}

/// FN116: a QSA layer over a STREAM input (the MTP layer) up to its KV append only: the
/// attention-side mix + [`Emitter::qsa_kv_front`] -- the emission [`emit_layer`] makes for those
/// ops, in its order (one rank's emitter; no reduce is reached). The rows' K / V / indexer state is
/// written; nothing else of the layer runs.
pub fn emit_layer_kv_front(
    em: &mut Emitter<'_>,
    lw: &LayerW,
    st: &LayerState,
    x: u64,
    cc: &ChunkConsts,
) -> anyhow::Result<()> {
    ensure!(
        matches!(lw.mixer, MixerW::Qsa { .. }) && lw.ple.is_none(),
        "L{}: the K-side front is a QSA layer's without PLE",
        lw.l
    );
    let m = u64::from(cc.m);
    em.route_m = None;
    em.ar_decode = cc.decode;
    em.layer = lw.l as i32;
    em.arena.new_layer();
    em.arena.carry[(lw.l % 2) as usize].reset();
    let mo = em.mix(
        &lw.ahc,
        MixMode::Mix,
        MixOut::Bf16,
        m,
        x,
        None,
        None,
        false,
        None,
    )?;
    em.t8_cur = lw.t8.filter(|_| cc.decode || em.t8_prefill);
    em.t8_post = em.t8_cur.is_some();
    let r = em.qsa_kv_front(&lw.mixer, mo.bi, m, st, cc);
    em.t8_cur = None;
    r
}

/// The final mixer over the last layer's pending triple, then the bf16 head on the last row
/// (`all_rows`: on every row -- a decode step's `m` sequences).
/// `head`: this rank's `lm_head` rows (TP=1: the whole head, two launches of 124,160 rows; TP=2:
/// the rank's half). Returns (final hidden `[m, H]`, logits `[1, vocab / tp]`).
pub fn emit_post(
    em: &mut Emitter<'_>,
    fm: &HcW,
    head: u64,
    pend: &Pending,
    m: u64,
    all_rows: bool,
) -> anyhow::Result<(u64, u64)> {
    let (bi, lg, _) = emit_post3(em, fm, head, pend, m, all_rows)?;
    Ok((bi, lg))
}

/// [`emit_post`] that also returns the final mixer's COMBINED stream `[m, W]` (the pre-final-mixer
/// multi-stream: the MTP drafter's input -- FN15's aux capture; free, the Final mix writes it).
pub fn emit_post3(
    em: &mut Emitter<'_>,
    fm: &HcW,
    head: u64,
    pend: &Pending,
    m: u64,
    all_rows: bool,
) -> anyhow::Result<(u64, u64, u64)> {
    emit_post3_opt(em, fm, head, pend, m, all_rows, true)
}

/// [`emit_post3`] with the head optional (FN33: an int2 drafter pass scores its candidates in its
/// tail instead; `with_head` false returns logits 0).
pub fn emit_post3_opt(
    em: &mut Emitter<'_>,
    fm: &HcW,
    head: u64,
    pend: &Pending,
    m: u64,
    all_rows: bool,
    with_head: bool,
) -> anyhow::Result<(u64, u64, u64)> {
    em.layer = -1;
    em.arena.new_layer();
    let fx = em.mix(
        fm,
        MixMode::Final,
        MixOut::Bf16,
        m,
        pend.hid,
        Some(pend.mo),
        Some(pend.injo),
        false,
        pend.pre,
    )?;
    if !with_head {
        em.route_m = None;
        return Ok((fx.bi, 0, fx.hid));
    }
    let lg = emit_head(em, head, fx.bi, m, all_rows)?;
    Ok((fx.bi, lg, fx.hid))
}

/// Item 1 (Batched Ragged Prefill): run the final HC mixer over `m` rows, gather the selected
/// finishing row indices `gather_rows` (`L` rows) into a contiguous `[L, H]` bf16 buffer, and
/// emit the head over those `L` rows (skips the head when `gather_rows.is_empty()`).
pub fn emit_post3_rows(
    em: &mut Emitter<'_>,
    fm: &HcW,
    head: u64,
    pend: &Pending,
    m: u64,
    gather_rows: &[u32],
) -> anyhow::Result<(u64, u64, u64)> {
    em.layer = -1;
    em.arena.new_layer();
    let fx = em.mix(
        fm,
        MixMode::Final,
        MixOut::Bf16,
        m,
        pend.hid,
        Some(pend.mo),
        Some(pend.injo),
        false,
        pend.pre,
    )?;
    if gather_rows.is_empty() {
        em.route_m = None;
        return Ok((fx.bi, 0, fx.hid));
    }
    let geo_h = em.dims.h;
    let l_rows = gather_rows.len() as u64;
    let fx_last = em.s(l_rows * geo_h * 2)?;
    let n16 = geo_h * 2 / 16;
    for (j, &r) in gather_rows.iter().enumerate() {
        em.run(
            "fn119b_copy",
            [n16.div_ceil(256), 1, 1],
            256,
            vec![
                Arg::P(fx.bi + u64::from(r) * geo_h * 2),
                Arg::P(fx_last + j as u64 * geo_h * 2),
                Arg::I(i32::try_from(n16)?),
            ],
            Group::Head,
        )?;
    }
    let lg = emit_head(em, head, fx_last, l_rows, true)?;
    Ok((fx.bi, lg, fx.hid))
}

/// [`emit_post3_opt`]'s head over the final mixer's output `fx` (`m` rows; the last one unless
/// `all_rows`), in the same arena layer (FN119g: emitted on its own after the mixer, so the
/// drafter's K-side front can start from the stream while the head runs: the same launches, the
/// same addresses). Returns the logits.
pub fn emit_head(
    em: &mut Emitter<'_>,
    head: u64,
    fx: u64,
    m: u64,
    all_rows: bool,
) -> anyhow::Result<u64> {
    let geo_h = em.dims.h;
    let half = VOCAB / 2;
    let per = u64::from(2 / em.dims.tp);
    let rows = if all_rows { m } else { 1 };
    let lg = em.s(rows * per * half * 2)?;
    let first = fx + (m - rows) * geo_h * 2;
    // FN61c: the target's decode-form post after a W8 layer reads the W8 head; FN61g: every post
    // does once the bf16 head is dropped (`w8-head`: the drafter's head = the verify step's bytes)
    let t8h = em.t8_head.filter(|_| em.t8_post || em.head_bf16_dropped);
    em.t8_post = false;
    ensure!(
        t8h.is_some() || !em.head_bf16_dropped,
        "the bf16 head is not resident (--fn-trunk w8-head) but this post reads it"
    );
    if let Some((hw, hs)) = t8h {
        let v_loc = VOCAB / u64::from(em.dims.tp);
        if let Some(sg) = em.t8_head_sg {
            em.i8r_gemm(first, hw, hs, sg, lg, rows, v_loc, geo_h, v_loc, Group::Head)?;
        } else {
            ensure!(per == 1, "the W8 head is TP=2 only");
            em.w8_gemm(first, hw, hs, lg, rows, half, geo_h, half, Group::Head)?;
        }
    } else {
        for s in 0..per {
            ensure!(per == 1 || rows == 1, "TP=1 head halves at one row only");
            em.gemm(
                "head.tp2",
                first,
                head + s * half * geo_h * 2,
                lg + s * half * 2,
                rows,
                half,
                geo_h,
                Group::Head,
            )?;
        }
    }
    // FN24: the target step ends at its head (the drafter's pass, next, keeps its own M)
    em.route_m = None;
    Ok(lg)
}

#[cfg(test)]
mod fn51e_tests {
    use super::*;

    /// The pre-FN51e law of the identity block tables (`flat_map` + `collect`).
    fn old_rows(slots: &[i32], nb: u32) -> Vec<u8> {
        let v: Vec<i32> = slots
            .iter()
            .flat_map(|&i| (0..nb as i32).map(move |j| i * nb as i32 + j))
            .collect();
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// FN51f: THE TABLE PREFIX LAW -- a 262,144 boot's decode-form blob at the 10,240 band is the
    /// 10,240 boot's blob table for table (same names, same order) except: `slot` (the flat
    /// pools' KV slot, unread under the tier), `bt` (each row the band's 641 entries, the
    /// identity from `slot * nbs` = the long boot's own first 641 entries a row), no `bt_rows`
    /// (unread under the tier: `kbtr`) -- and it is the 10,240 boot's size class, not 2 MiB.
    #[test]
    fn fn51f_the_band_blob_is_the_short_boots_blob_but_the_flat_slots() {
        let (long, short) = (16_385u32, 641u32);
        for (n, w) in [(1usize, 1u32), (8, 1), (8, 4), (4, 3), (2, 2)] {
            let pos: Vec<u32> = (0..n as u32).map(|i| 300 + i * 977).collect();
            let pads = PadLaw {
                live: n.saturating_sub(1).max(1),
                pad: Some(8),
                idx: None,
                tail: None,
            };
            let (na, dr) = (vec![1; n], vec![0; n]);
            let (a, ao) = ChunkConsts::host_verify_at(&pos, w, &na, &dr, short, w, pads);
            let (b, bo) =
                ChunkConsts::host_verify_band(&pos, w, &na, &dr, long, short, false, w, pads);
            let (c, co) = ChunkConsts::host_verify_at(&pos, w, &na, &dr, long, w, pads);
            fn names(o: &[(&'static str, usize)]) -> Vec<&'static str> {
                o.iter().map(|x| x.0).collect()
            }
            let mut want = names(&ao);
            want.retain(|x| *x != "bt_rows");
            assert_eq!(names(&bo), want, "n {n} w {w}");
            fn span(o: &[(&'static str, usize)], v: &[u8], k: &str) -> Vec<u8> {
                let i = o.iter().position(|x| x.0 == k).expect(k);
                let end = o.get(i + 1).map_or(v.len(), |x| x.1);
                v[o[i].1..end].to_vec()
            }
            for k in want.iter().filter(|k| !["slot", "bt"].contains(k)) {
                assert_eq!(span(&ao, &a, k), span(&bo, &b, k), "table {k} n {n} w {w}");
            }
            let bt = span(&bo, &b, "bt");
            assert!(bt.len() >= n * short as usize * 4 && bt.len() < n * short as usize * 4 + 512);
            let full = span(&co, &c, "bt");
            for r in 0..n {
                let row = &bt[r * short as usize * 4..(r + 1) * short as usize * 4];
                let lrow = &full[r * long as usize * 4..r * long as usize * 4 + row.len()];
                assert_eq!(row, lrow, "bt row {r}: the long boot's prefix");
            }
            assert!(b.len() < a.len() + 64 && c.len() > 8 * b.len().min(c.len() / 8));
        }
    }

    /// FN51e: the sized table builders write the same bytes as the pre-FN51e `flat_map` law at
    /// every decode shape (and the control: a shifted slot moves them).
    #[test]
    fn fn51e_the_sized_decode_tables_are_the_flat_map_bytes() {
        for &nb in &[641u32, 16_385] {
            for slots in [vec![0, 1, 2, 3, 4, 5, 6, 7], vec![0, 8, 8, 8], vec![3]] {
                assert_eq!(le32(&block_rows(&slots, nb)), old_rows(&slots, nb));
                let (mut b, mut offs) = (vec![7u8; 3], Vec::new());
                put_block_rows(&mut b, &mut offs, "bt", &slots, nb, nb);
                let mut want = vec![7u8; 3];
                put_table(&mut want, &mut Vec::new(), "bt", &old_rows(&slots, nb));
                assert_eq!((b, offs[0].1), (want, 256));
                let mut moved = slots.clone();
                moved[0] += 1;
                assert_ne!(le32(&block_rows(&moved, nb)), old_rows(&slots, nb));
            }
        }
        let v = [i64::MIN, -1, 0, 1, 1 << 40, i64::MAX];
        let old: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(le64(&v), old);
    }

    /// FN51e: the host cost of one decode step's tables at the 10,240 vs the 262,144 boot's row
    /// width (`cargo test --release ... -- --ignored --nocapture`; a timing, not a gate).
    #[test]
    #[ignore]
    fn fn51e_time_decode_tables() {
        for &(n, w) in &[(1usize, 4u32), (8, 3), (8, 1)] {
            for &nb in &[641u32, 16_385] {
                let pos: Vec<u32> = (0..n as u32).map(|i| 300 + i * 7).collect();
                let pads = PadLaw {
                    live: n,
                    pad: Some(8),
                    idx: None,
                    tail: None,
                };
                let row = le32(&(0..nb as i32).collect::<Vec<_>>());
                let t0 = std::time::Instant::now();
                let it = 200;
                let mut sz = 0;
                for _ in 0..it {
                    let (mut tb, offs) =
                        ChunkConsts::host_verify_at(&pos, w, &vec![1; n], &vec![0; n], nb, w, pads);
                    for (name, per) in [("bt", 1usize), ("bt_rows", w as usize)] {
                        if let Some(&(_, o)) = offs.iter().find(|x| x.0 == name) {
                            for r in 0..n * per {
                                let at = o + r * nb as usize * 4;
                                tb[at..at + nb as usize * 4].copy_from_slice(&row);
                            }
                        }
                    }
                    sz = tb.len();
                    std::hint::black_box(&tb);
                }
                eprintln!(
                    "n {n} w {w} nb {nb}: {:.3} ms/step, blob {} KiB",
                    t0.elapsed().as_secs_f64() * 1e3 / f64::from(it),
                    sz / 1024
                );
            }
        }
    }
}

#[cfg(test)]
mod qw4_dims_tests {
    use super::*;

    #[test]
    fn gdn_fp32_kernels_preserve_all_decode_and_tree_argument_layouts() {
        use saber_kernels::manifest::Manifest;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../prebuilt/gfx1201");
        let mut checked = 0;
        for stem in [
            "flashnext_gdn_fc",
            "flashnext_gdn_fc_r8b",
            "qw4_tree_commit",
            "p27_tree_gdn16",
        ] {
            let module = Manifest::load(root.join(format!("{stem}.manifest.toml"))).unwrap();
            for kernel in &module.kernel {
                let sym = &kernel.name;
                if !sym.contains("_f16s_")
                    || (stem == "p27_tree_gdn16" && !sym.ends_with("_adv0"))
                {
                    continue;
                }
                let name = gdn_f32_symbol(sym);
                let twin = module.kernel.iter().find(|k| k.name == name).unwrap();
                assert_eq!(kernel.arg, twin.arg, "{name}");
                assert_eq!(kernel.max_flat_workgroup_size, twin.max_flat_workgroup_size);
                checked += 1;
            }
        }
        assert!(checked >= 16);
        assert_eq!(
            gdn_f32_symbol("saber_gdn_fused_update_f16s_w4k128v128_ab1"),
            gdn_f32_symbol(GDN_FUSED_FC)
        );
        assert_eq!(
            gdn_f32_symbol("saber_gdn_recurrent_update_f16s_k128_v128_ab1_norm0_vs1"),
            gdn_f32_symbol(GDN_RECURRENT_FC)
        );
    }

    /// QW4-WP1: `Dims::new` (now `Dims::of` at Flash-Next's geometry) gives the pre-QW4 constants
    /// field for field; Qwen4-35B-A3B's shard is the plan's (docs/QWEN4-35B.md §3 #2).
    #[test]
    fn qw4_dims_of_flashnext_is_the_old_const_table() {
        for tp in [1u32, 2] {
            for rank in 0..tp {
                let t = u64::from(tp);
                let d = Dims::new(tp, rank);
                let (nq, nkv) = (24 / t, 2 / t);
                assert_eq!(
                    (d.hk, d.hv, d.conv, d.zn, d.nq, d.nkv),
                    (16 / t, 48 / t, 10240 / t, 6144 / t, nq, nkv)
                );
                assert_eq!(d.gn, 10240 / t + 6144 / t + 2 * (48 / t));
                assert_eq!(d.qn, nq * 2 * HD + 2 * nkv * HD + 640);
                assert_eq!(d.v_off, nq * 2 * HD + nkv * HD);
                assert_eq!(d.idx_off, nq * 2 * HD + 2 * nkv * HD);
                assert_eq!(
                    (d.eloc, d.e_lo, d.shared),
                    (512 / tp, rank * (512 / tp), rank == 0)
                );
                assert!(!d.xtp2 && !d.xnv && !d.xnv_plain && !d.xmq && !d.xmq_sh);
                assert_eq!(
                    (d.h, d.w),
                    (geo_h(), geo_w()),
                    "the swept exec::H / W sites read these"
                );
            }
        }
        let cfg = saber_model::qwen4_exp::Qwen4ExpConfig::from_config_json(include_str!(
            "../../../saber-model/tests/data/qwen4_moe.config.json"
        ))
        .unwrap();
        let q = Dims::of(&QwGeom::from_config(&cfg), 2, 1).unwrap();
        assert_eq!(
            (q.hk, q.hv, q.conv, q.zn, q.nq, q.nkv),
            (8, 16, 4096, 2048, 8, 1)
        );
        assert_eq!(q.qn, 8 * 2 * 256 + 2 * 256 + 640);
        assert_eq!((q.h, q.w), (2048, 8192));
        assert_eq!((q.eloc, q.e_lo, q.shared), (128, 128, false));
        assert!(Dims::of(&QwGeom::from_config(&cfg), 3, 0).is_err());
    }

    #[test]
    fn mtp_slab4_requests_q8_mix_and_clears_target_expert_fmt() {
        let macaq_shq = Dims::new(2, 0)
            .experts_tp2()
            .experts_macaq()
            .experts_macaq_shared();
        let tqd4 = macaq_shq.experts_tqd4();
        let mut lw = LayerW {
            l: 48,
            ple: None,
            ahc: HcW::default(),
            mixer: MixerW::Qsa {
                wproj: 0,
                qw: 0,
                kw: 0,
                iqw: 0,
                ikw: 0,
                wo: 0,
            },
            mhc: HcW::default(),
            router: 0,
            sg: 0,
            xgu: 0,
            xdn: 0,
            t8: None,
            mtp: false,
            mtp_fp8: false,
            mtp_x4: false,
            mtp_xtp2: false,
        };
        // Target MACaQ+MACFN5 and TQD4 layers consume BF16 directly.
        assert_eq!(moe_mix_out(macaq_shq, &lw), MixOut::Bf16);
        assert_eq!(moe_mix_out(tqd4, &lw), MixOut::Bf16);
        // Non-slab4 MTP (FP8/BF16) consumes BF16.
        lw.mtp = true;
        assert_eq!(moe_mix_out(macaq_shq, &lw), MixOut::Bf16);
        // Slab4 MXFP4 MTP MUST emit MixOut::Q8 even when the target is MACaQ+MACFN5 or TQD4!
        lw.mtp_x4 = true;
        assert_eq!(moe_mix_out(macaq_shq, &lw), MixOut::Q8);
        assert_eq!(moe_mix_out(tqd4, &lw), MixOut::Q8);
        // mtp_x4_dims must clear target expert format flags for both EP and TP2 slab4 forms.
        let ep = mtp_x4_dims(&lw, macaq_shq).unwrap();
        assert!(!ep.xtp2 && !ep.xmq && !ep.xmq_sh && !ep.xtq && !ep.xnv && !ep.xexl3);
        lw.mtp_xtp2 = true;
        let tp2 = mtp_x4_dims(&lw, tqd4).unwrap();
        assert!(tp2.xtp2 && !tp2.xmq && !tp2.xmq_sh && !tp2.xtq && !tp2.xnv && !tp2.xexl3);
    }
}
