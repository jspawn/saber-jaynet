//! QW4-DFP round A1 (docs/QW4-DFLASH2.md): `--fn-spec mtp|dflash2` + `--fn-draft-pack DIR`.
//!
//! `mtp` (THE DEFAULT) = the MTP layer under `--fn-mtp`, byte for byte as before. `dflash2` = the
//! DFlash2 block drafter (the incoai Qwen4 drafter in Inkling's `ink2-dflash2/1` pack form): Qwen4
//! only, mutually exclusive with `--fn-mtp k|auto` (`--fn-mtp` resolves to 0 under it). This round
//! checks the flags, the drafter pack's manifest and its geometry against the boot geometry, then
//! REFUSES BY NAME -- the drafter runtime, the tap copy and the width-8 verify are stages A2..A4.

use anyhow::{bail, ensure, Context};
use saber_model::qwen4_exp::config::ModelFamily;
use saber_model::qwen4_exp::QwGeom;
use serde_json::Value;
use std::path::Path;

use super::run::{FnFlags, FnMtp};

/// The default `--fn-spec`.
pub const DEFAULT_FN_SPEC: &str = "mtp";
/// The DFlash2 arm's spelling.
pub const SPEC_DFLASH2: &str = "dflash2";
/// QW4-DFP-B3: speculation by load -- both drafters resident, the DFlash2 round at decode buckets
/// <= `--fn-spec-df2-k`, the MTP layer (exactly the default's path) above it, per commit with
/// hysteresis ([`AUTO_HYST`]). Without the MTP law (`--fn-mtp 0`, the harness) it IS `dflash2`.
pub const SPEC_AUTO_DF2: &str = "auto-df2";
/// QW4-DFP-B3: the default DF2 bucket ceiling of `auto-df2` -- 1 by the served sweep (conc 1 / 4 / 8
/// agg tok/s: k1 320 / 483 / 747, k2 316 / 472 / 729, k4 311 / 414 / 731; LEDGER `## QW4-DFP-B3`).
pub const DEFAULT_AUTO_K: u32 = 1;
/// QW4-DFP-B3: commits in a row the other side must hold before `auto-df2` switches drafters.
pub const AUTO_HYST: u32 = 3;
/// QW4-DFP-B4: target-stream rows a slot's MTP hole stashes on the `auto-df2` DF2 side before
/// one prefill-form MTP pass rebuilds them (16 KiB a row at Qwen4's W: 18 MiB a rank for 9 slots).
pub const HOLE_ROWS: u32 = 128;
/// QW4-DFP-B1/B2 / Phase 2c: the served DFlash2 width by bucket (anchor + drafts; 8 = chain7);
/// `8:4` unlocks +10% conc-8 throughput under TP=2 coupled drafting (`--fn-mtp-table` overrides).
pub const DF2_TABLE: &str = "1:8,2:8,4:5,8:4,12:1,16:1";
/// Flash-Next (`GQA=12`, `exec::wmax() == 5`) default DFlash2 width table (anchor + 4 drafts).
pub const FN_DF2_TABLE: &str = "1:5,2:5,4:5,8:4,12:1,16:1";

/// Geometry-aware default DFlash2 width table capped at `wmax`.
#[must_use]
pub fn default_df2_table(wmax: u32) -> &'static str {
    if wmax >= 8 {
        DF2_TABLE
    } else {
        FN_DF2_TABLE
    }
}
/// The drafter pack's format tag (`tools/pack/build_ink2_dflash2.py`; Inkling's reader names it
/// `inkling2_draft::df2::PACK_FORMAT`).
pub const PACK_FORMAT: &str = "ink2-dflash2/1";
/// The block (1 anchor + 7 drafts), the drafter's sliding window, and the tap layers (shift 1:
/// tap t = layer t + 1's attention-side mixer input; QW4-DF2).
pub const BLOCK: u64 = 8;
pub const WINDOW: u64 = 2048;
pub const TAPS: [u64; 5] = [19, 23, 27, 31, 35];

/// The drafter's geometry as the pack's `config` states it (checked, never defaulted).
#[derive(Debug, Clone, PartialEq)]
pub struct Df2Geom {
    pub hidden: u64,
    pub vocab: u64,
    pub layers: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub ffn: u64,
    pub window: u64,
    pub block: u64,
    pub taps: Vec<u64>,
    pub mask_id: u64,
    pub selector_rank: u64,
    pub selector_top_k: u64,
    pub conv_group: u64,
    pub rope_theta: f64,
    /// `dflash_config.stream_mean` (`1` / `true` on Flash-Next / Agnes-3.1-Pro): tap the
    /// unweighted mean of the 4 HyperConn residual streams leaving layer `t`.
    pub stream_mean: bool,
}

impl Df2Geom {
    /// Target layer indices whose attention-side mixer outputs feed the drafter (`t + 1`).
    #[must_use]
    pub fn tap_layers(&self) -> Vec<u32> {
        self.taps.iter().map(|&t| t as u32 + 1).collect()
    }
}

/// Parse a drafter `config.json` (or `manifest.json["config"]` / FITQ `meta.drafter.source.config`).
pub fn parse_config(c: &Value) -> anyhow::Result<Df2Geom> {
    let d = &c["dflash_config"];
    let u = |v: &Value, k: &str| -> anyhow::Result<u64> {
        v[k].as_u64()
            .with_context(|| format!("drafter config: {k}"))
    };
    let taps = d["target_layer_ids"]
        .as_array()
        .context("drafter config: target_layer_ids")?
        .iter()
        .map(|x| x.as_u64().context("target_layer_ids"))
        .collect::<anyhow::Result<Vec<u64>>>()?;
    let rope_theta = c["rope_theta"]
        .as_f64()
        .or_else(|| c["rope_parameters"]["rope_theta"].as_f64())
        .context("drafter config: rope_theta")?;
    let stream_mean = match &d["stream_mean"] {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_u64().unwrap_or(0) != 0,
        _ => false,
    };
    Ok(Df2Geom {
        hidden: u(c, "hidden_size")?,
        vocab: u(c, "vocab_size")?,
        layers: u(c, "num_hidden_layers")?,
        heads: u(c, "num_attention_heads")?,
        kv_heads: u(c, "num_key_value_heads")?,
        head_dim: u(c, "head_dim")?,
        ffn: u(c, "intermediate_size")?,
        window: u(c, "sliding_window")?,
        block: u(d, "block_size")?,
        taps,
        mask_id: u(d, "mask_token_id")?,
        selector_rank: u(d, "selector_rank")?,
        selector_top_k: u(d, "selector_top_k")?,
        conv_group: u(d, "conv_group_size")?,
        rope_theta,
        stream_mean,
    })
}

/// Parse an `ink2-dflash2/1` manifest's drafter geometry.
pub fn parse_manifest(m: &Value) -> anyhow::Result<Df2Geom> {
    ensure!(
        m["format"].as_str() == Some(PACK_FORMAT),
        "drafter pack format {:?}, expected {PACK_FORMAT}",
        m["format"]
    );
    parse_config(&m["config"])
}

/// The drafter against the target's boot geometry and the forms round A builds (block 8,
/// window 2,048, 5 layers, 5 taps, selector 256 / 16, conv group 16; Qwen4 `H=2048` or
/// Flash-Next `H=2560`).
pub fn check_against(d: &Df2Geom, g: &QwGeom) -> anyhow::Result<()> {
    ensure!(
        matches!(
            g.family,
            ModelFamily::Qwen4Moe | ModelFamily::Qwen4Exp | ModelFamily::AgnesPro
        ),
        "--fn-spec dflash2: Qwen4 / Flash-Next / Agnes-Pro only (boot model {})",
        g.family.model_type()
    );
    ensure!(
        d.hidden == u64::from(g.hidden) && d.vocab == u64::from(g.vocab),
        "drafter hidden / vocab {} / {} vs the target's {} / {}",
        d.hidden,
        d.vocab,
        g.hidden,
        g.vocab
    );
    ensure!(
        matches!(d.hidden, 2048 | 2560),
        "drafter hidden {} unsupported (supported: 2048, 2560)",
        d.hidden
    );
    ensure!(
        d.block == BLOCK && d.window == WINDOW && d.layers == 5 && d.taps.len() == 5,
        "drafter block {} window {} layers {} taps {:?}: expected block {BLOCK}, window {WINDOW}, \
         5 layers, 5 taps",
        d.block,
        d.window,
        d.layers,
        d.taps
    );
    ensure!(
        d.taps.iter().all(|&t| t + 1 < u64::from(g.layers)),
        "drafter taps {:?} past the target's {} layers (shift 1 reads layer t + 1)",
        d.taps,
        g.layers
    );
    ensure!(
        d.selector_rank == 256 && d.selector_top_k == 16 && d.conv_group == 16,
        "drafter selector {} / {} conv group {}: round A builds 256 / 16 / 16",
        d.selector_rank,
        d.selector_top_k,
        d.conv_group
    );
    ensure!(
        d.head_dim == 128 && d.heads % d.kv_heads.max(1) == 0 && d.hidden % d.conv_group == 0,
        "drafter heads {} / {} x {}",
        d.heads,
        d.kv_heads,
        d.head_dim
    );
    let gqa = d.heads / d.kv_heads.max(1);
    ensure!(
        (d.hidden == 2048 && d.heads == 16 && d.kv_heads == 2 && gqa == 8)
            || (d.hidden == 2560 && d.heads == 32 && d.kv_heads == 8 && gqa == 4),
        "drafter head geometry {} / {} (GQA {}) unsupported for hidden {}",
        d.heads,
        d.kv_heads,
        gqa,
        d.hidden
    );
    Ok(())
}

/// The flag law (host only): the spelling, the pack only with dflash2, dflash2 never with an
/// explicit MTP depth.
pub fn check_flags(f: &FnFlags) -> anyhow::Result<()> {
    match f.fn_spec.as_str() {
        DEFAULT_FN_SPEC => {
            ensure!(
                f.fn_draft_pack.is_none(),
                "--fn-draft-pack needs --fn-spec dflash2"
            );
        }
        SPEC_AUTO_DF2 => {
            ensure!(
                matches!(f.fn_mtp_arg, None | Some(FnMtp::Off | FnMtp::Auto)),
                "--fn-spec auto-df2 runs the MTP layer by its auto law above the DF2 buckets: \
                 --fn-mtp auto | 0, not {:?}",
                f.fn_mtp_arg
            );
            ensure!(
                f.fn_draft_pack.is_some(),
                "--fn-spec auto-df2 needs --fn-draft-pack <dir>"
            );
            ensure!(
                matches!(f.fn_spec_df2_k, 1 | 2 | 4),
                "--fn-spec-df2-k {}: 1 | 2 | 4 (a decode bucket below 8)",
                f.fn_spec_df2_k
            );
        }
        SPEC_DFLASH2 => {
            ensure!(
                matches!(f.fn_mtp_arg, None | Some(FnMtp::Off)),
                "--fn-spec dflash2 and --fn-mtp {:?} are mutually exclusive (the DFlash2 drafter \
                 replaces the MTP layer)",
                f.fn_mtp_arg
            );
            ensure!(
                f.fn_draft_pack.is_some(),
                "--fn-spec dflash2 needs --fn-draft-pack <dir>"
            );
        }
        o => bail!("--fn-spec {o}: mtp | dflash2 | auto-df2"),
    }
    Ok(())
}

/// Read and check a drafter pack directory, native FITQ drafter `.fitq`/v2 folder, or raw
/// HuggingFace BF16 safetensors directory (`config.json` + `model.safetensors`).
pub fn read_pack(dir: &Path, g: &QwGeom) -> anyhow::Result<Df2Geom> {
    if let Some((fp, mdir)) = saber_mem::fitq::resolve_fitq_target(dir) {
        let fq = saber_mem::fitq::FitqFile::open(&fp)?;
        let cfg: Value = if let Some(c) = fq.meta.pointer("/drafter/source/config") {
            c.clone()
        } else {
            let cp = mdir.join("config.json");
            serde_json::from_str(
                &std::fs::read_to_string(&cp).with_context(|| format!("{}", cp.display()))?,
            )?
        };
        let d = parse_config(&cfg).with_context(|| format!("{}", fp.display()))?;
        check_against(&d, g).with_context(|| format!("{}", fp.display()))?;
        return Ok(d);
    }
    let p = dir.join("manifest.json");
    if !p.is_file()
        && dir.join("config.json").is_file()
        && (dir.join("model.safetensors").is_file()
            || dir.join("model.safetensors.index.json").is_file())
    {
        let cp = dir.join("config.json");
        let cfg: Value = serde_json::from_str(
            &std::fs::read_to_string(&cp).with_context(|| format!("{}", cp.display()))?,
        )?;
        let d = parse_config(&cfg).with_context(|| format!("{}", cp.display()))?;
        check_against(&d, g).with_context(|| format!("{}", dir.display()))?;
        return Ok(d);
    }
    let m: Value = serde_json::from_str(
        &std::fs::read_to_string(&p).with_context(|| format!("{}", p.display()))?,
    )
    .with_context(|| format!("{}", p.display()))?;
    let d = parse_manifest(&m).with_context(|| format!("{}", dir.display()))?;
    check_against(&d, g).with_context(|| format!("{}", dir.display()))?;
    Ok(d)
}

/// QW4-DFP-A3: the verify width of the DFlash2 loop; QW4-DFP-A4b: anchor + 7 drafts = chain7 (the
/// drafter's block 8 = Qwen4's `exec::wmax()`).
pub const A3_W: u32 = 8;

/// QW4-DFP-A3: the drafter's tap layers (the attention-side mixer input of these target layers =
/// taps 19 / 23 / 27 / 31 / 35 shift 1).
pub const TAP_LAYERS: [u32; 5] = [20, 24, 28, 32, 36];

/// QW4-DFP-A3: whether this boot runs the DFlash2 loop.
#[must_use]
pub fn on(f: &FnFlags) -> bool {
    f.fn_spec == SPEC_DFLASH2 || (f.fn_spec == SPEC_AUTO_DF2 && !f.fn_mtp.on())
}

/// QW4-DFP-B3: whether this boot holds the DFlash2 drafter (`dflash2` or `auto-df2`).
#[must_use]
pub fn drafter(f: &FnFlags) -> bool {
    f.fn_spec == SPEC_DFLASH2 || f.fn_spec == SPEC_AUTO_DF2
}

/// QW4-DFP-B3: whether this boot switches drafters by load (`auto-df2` with the MTP law on).
#[must_use]
pub fn auto(f: &FnFlags) -> bool {
    f.fn_spec == SPEC_AUTO_DF2 && f.fn_mtp.on()
}

/// QW4-DFP-B3: the drafter switch of an `auto-df2` boot (both ranks run it on the same ready
/// counts at each commit, so both hold the same side). `df2` = the side the NEXT step drafts on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutoSw {
    pub k: u32,
    pub df2: bool,
    run: u32,
    pub switches: u64,
}

impl AutoSw {
    #[must_use]
    pub fn new(k: u32) -> Self {
        Self {
            k,
            df2: true,
            run: 0,
            switches: 0,
        }
    }

    /// The commit's ready set of bucket `bucket`: returns true when the side switched.
    pub fn observe(&mut self, bucket: u32) -> bool {
        let want = bucket <= self.k;
        if want == self.df2 {
            self.run = 0;
            return false;
        }
        self.run += 1;
        if self.run < AUTO_HYST {
            return false;
        }
        self.run = 0;
        self.df2 = want;
        self.switches += 1;
        true
    }
}

/// The boot's check (`run::main`, after the geometry is set). `mtp`: the flag law only (inert).
/// `dflash2`: the flag law, the pack, the geometry -- then the named refusal of round A1.
pub fn boot_check(f: &FnFlags, g: &QwGeom) -> anyhow::Result<()> {
    check_flags(f)?;
    if !drafter(f) {
        return Ok(());
    }
    let dir = f.fn_draft_pack.as_deref().context("--fn-draft-pack")?;
    let d = read_pack(dir, g)?;
    println!(
        "fndf2 rank{}: --fn-spec dflash2 pack {} (hidden {}, {} layers, {} / {} heads, taps {:?}, \
         window {}, block {}) checked against the boot geometry",
        f.fn_rank,
        dir.display(),
        d.hidden,
        d.layers,
        d.heads,
        d.kv_heads,
        d.taps,
        d.window,
        d.block
    );
    // QW4-DFP-B1: the serve plane runs it (per-slot drafter contexts); the scripted schedules don't
    ensure!(
        !f.scripted(),
        "QW4-DFP: --fn-spec dflash2 does not run the scripted serve schedules (padgate / mixgate)"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn qw4dfp_b3_the_switch_holds_its_side_for_hysteresis_commits() {
        let mut s = AutoSw::new(2);
        assert!(s.df2);
        // a burst of 8: DF2 for AUTO_HYST - 1 commits, then MTP
        for _ in 1..AUTO_HYST {
            assert!(!s.observe(8));
            assert!(s.df2);
        }
        assert!(s.observe(8));
        assert!(!s.df2);
        // one dip to b2 does not flap back
        assert!(!s.observe(2));
        assert!(!s.observe(8));
        assert!(!s.df2);
        for _ in 1..AUTO_HYST {
            assert!(!s.observe(1));
        }
        assert!(s.observe(2));
        assert!(s.df2);
        assert_eq!(s.switches, 2);
        // k 4: b4 is DF2's
        let mut s = AutoSw::new(4);
        for _ in 0..10 {
            assert!(!s.observe(4));
        }
        assert!(s.df2);
    }

    #[test]
    fn qw4dfp_a3_tap_layers_are_the_manifest_taps_shift_1_and_w8_is_chain7() {
        let d = parse_manifest(&manifest()).unwrap();
        let shifted: Vec<u32> = d.taps.iter().map(|&t| t as u32 + 1).collect();
        assert_eq!(shifted, TAP_LAYERS.to_vec());
        assert_eq!(A3_W, 8);
        assert!(u64::from(A3_W) <= d.block);
        // QW4-DFP-A4b: chain7 fits Qwen4's widest verify
        let cfg = saber_model::qwen4_exp::Qwen4ExpConfig::from_config_json(include_str!(
            "../../../saber-model/tests/data/qwen4_moe.config.json"
        ))
        .unwrap();
        assert_eq!(
            crate::flashnext::exec::wmax_of(&QwGeom::from_config(&cfg)),
            A3_W
        );
    }

    fn manifest() -> Value {
        json!({
            "format": PACK_FORMAT,
            "config": {
                "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5,
                "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
                "intermediate_size": 6144, "sliding_window": 2048, "rope_theta": 1.0e7,
                "dflash_config": {
                    "block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35],
                    "mask_token_id": 248077, "selector_rank": 256, "selector_top_k": 16,
                    "conv_group_size": 16
                }
            }
        })
    }

    /// QW4-DFP-A4b: the widest verify is the boot geometry's -- Flash-Next stays 5 (`exec::WMAX`,
    /// ring 8, PLE history 13: the pre-A4b consts), Qwen4 is 8.
    #[test]
    fn qw4dfp_a4b_wmax_by_geometry_flashnext_5_qwen4_8() {
        use crate::flashnext::exec;
        assert_eq!(exec::wmax_of(&QwGeom::flashnext()), exec::WMAX);
        let cfg = saber_model::qwen4_exp::Qwen4ExpConfig::from_config_json(include_str!(
            "../../../saber-model/tests/data/qwen4_moe.config.json"
        ))
        .unwrap();
        let qg = QwGeom::from_config(&cfg);
        assert_eq!(exec::wmax_of(&qg), 8);
        assert_eq!(exec::ring_of(&QwGeom::flashnext()), exec::RING);
        assert_eq!(exec::ring_of(&qg), 12);
        assert_eq!(
            exec::f6_max_w_of(&QwGeom::flashnext()),
            saber_kernels::flashnext::fuse86::F6_MAX_W
        );
        assert_eq!(exec::f6_max_w_of(&qg), 9);
        assert!(exec::f6_max_w_of(&qg) >= exec::wmax_of(&qg));
        // unset (host tests) = Flash-Next's
        assert_eq!(exec::wmax(), 5);
        assert_eq!(exec::ring(), exec::RING);
        assert_eq!(exec::f6_max_w(), saber_kernels::flashnext::fuse86::F6_MAX_W);
        assert_eq!(exec::ple_hist(), exec::PLE_HIST);
    }

    fn qw4() -> QwGeom {
        let mut g = QwGeom::flashnext();
        g.family = ModelFamily::Qwen4Moe;
        g.hidden = 2048;
        g.vocab = 248_320;
        g.layers = 40;
        g
    }

    #[test]
    fn qw4dfp_the_incoai_manifest_passes_and_each_wrong_field_is_refused() {
        let d = parse_manifest(&manifest()).unwrap();
        assert_eq!(d.taps, TAPS);
        assert_eq!(
            (d.heads, d.kv_heads, d.ffn, d.mask_id),
            (16, 2, 6144, 248_077)
        );
        check_against(&d, &qw4()).unwrap();
        // controls: each must refuse
        let mut m = manifest();
        m["format"] = json!("ink2-dspark/1");
        assert!(parse_manifest(&m).is_err());
        for (k, v) in [
            ("hidden_size", json!(2304)),
            ("vocab_size", json!(200_058)),
            ("sliding_window", json!(4096)),
        ] {
            let mut m = manifest();
            m["config"][k] = v;
            assert!(
                check_against(&parse_manifest(&m).unwrap(), &qw4()).is_err(),
                "{k}"
            );
        }
        let mut m = manifest();
        m["config"]["dflash_config"]["target_layer_ids"] = json!([1, 9, 17, 25]);
        assert!(check_against(&parse_manifest(&m).unwrap(), &qw4()).is_err());
        // Mismatched target hidden (Flash-Next 2560 vs Qwen4 2048 drafter) refuses
        let fnx = QwGeom::flashnext();
        assert!(check_against(&d, &fnx).is_err());
        // Native Flash-Next D-Flash 2 drafter (H=2560, HQ=32, KVH=8, rope_parameters.rope_theta=10000) passes
        let fn_cfg = json!({
            "hidden_size": 2560, "vocab_size": 248320, "num_hidden_layers": 5,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "intermediate_size": 7680, "sliding_window": 2048,
            "rope_parameters": { "rope_theta": 10000.0 },
            "dflash_config": {
                "block_size": 8, "target_layer_ids": [5, 15, 25, 35, 45],
                "mask_token_id": 248077, "selector_rank": 256, "selector_top_k": 16,
                "conv_group_size": 16
            }
        });
        let fd = parse_config(&fn_cfg).unwrap();
        assert_eq!(fd.tap_layers(), vec![6, 16, 26, 36, 46]);
        assert!(!fd.stream_mean);
        assert!((fd.rope_theta - 10_000.0).abs() < 1e-6);
        check_against(&fd, &fnx).unwrap();

        // Agnes-3.1-Pro-DFlash2 (56L target, H=2560, stream_mean=1, taps [5,15,33,43,53])
        let mut agnes = QwGeom::flashnext();
        agnes.family = ModelFamily::AgnesPro;
        agnes.layers = 56;
        let agnes_df2_cfg = json!({
            "hidden_size": 2560, "vocab_size": 248320, "num_hidden_layers": 5,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "intermediate_size": 7680, "sliding_window": 2048,
            "rope_parameters": { "rope_theta": 10000, "rope_type": "default" },
            "dflash_config": {
                "block_size": 8, "target_layer_ids": [5, 15, 33, 43, 53],
                "mask_token_id": 248077, "selector_rank": 256, "selector_top_k": 16,
                "conv_group_size": 16, "stream_mean": 1
            }
        });
        let ad = parse_config(&agnes_df2_cfg).unwrap();
        assert_eq!(ad.tap_layers(), vec![6, 16, 34, 44, 54]);
        assert!(ad.stream_mean);
        check_against(&ad, &agnes).unwrap();
        // Tap 53 + 1 = 54 >= 48 must be refused against 48L Flash-Next.
        assert!(check_against(&ad, &fnx).is_err());

        // Raw HF BF16 safetensors dir (config.json + model.safetensors) is accepted by read_pack.
        let scratch = saber_test_scratch::ScratchDir::new("saber-agnes-df2-rawst");
        std::fs::write(
            scratch.path().join("config.json"),
            serde_json::to_string(&agnes_df2_cfg).unwrap(),
        )
        .unwrap();
        std::fs::write(scratch.path().join("model.safetensors"), b"").unwrap();
        let rd = read_pack(scratch.path(), &agnes).unwrap();
        assert_eq!(rd, ad);
    }

    #[test]
    fn qw4dfp_the_real_pack_parses_when_present() {
        let dir = Path::new("/mnt/nvme/saber-packs/qwen4-dflash2-incoai-w8");
        if dir.join("manifest.json").exists() {
            read_pack(dir, &qw4()).unwrap();
        }
    }
}
