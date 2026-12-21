//! The Flash-Next engine path (FN12, plan §8 F3): `saber engine --pack <flash-next pack>` boots
//! this module instead of the 27B's path. The pack's `manifest.json` names the model
//! (`"model": "qwen4_exp"`) and the checkpoint's `config.json` must parse as
//! `saber_model::qwen4_exp::Qwen4ExpConfig`; nothing of the 27B's boot runs on a Flash-Next pack and
//! nothing here runs on a 27B pack (their manifests carry no `model` key).
//!
//! * [`kern`] -- kernel declarations, kernarg images, the arena and its seed law;
//! * [`exec`] -- the layer executor (`layer_graph`'s ops as launches);
//! * [`plan`] -- host emission: the arena sized by the widest chunk, launch counts vs the graph;
//! * [`store`] / [`model`] -- weight bytes (checkpoint or sha256-checked pack records) on the card;
//! * [`dev`] -- one rank on its card, the eager launch, the two-rank reduce;
//! * [`run`] -- the drivers: gate A (TP=1, layer-major, vs the Python harness) and the engine
//!   (TP=2 / EP=2 with the tiers).

pub mod bufs;
mod command_wire;
pub mod couple;
pub mod cstop;
pub mod cstop_cal;
pub mod depth;
pub mod dev;
pub mod df2;
pub mod df2spec;
pub mod dstep;
pub mod exec;
pub mod fn150;
pub mod fp4local;
pub mod hand;
pub mod hc8;
pub mod keepalive;
pub mod kern;
pub mod kvscale;
pub mod kvwire;
pub mod lazyset;
pub mod looped;
pub mod model;
pub mod mtp8;
pub mod mtpx4;
pub mod overlap;
pub mod paths;
pub mod plan;
pub mod ple121;
pub mod run;
pub mod seqpool;
pub mod serve;
pub mod shx114;
pub mod stepledger;
pub mod store;
pub mod trunk4;
pub mod trunk8;
pub mod trunk8i;
pub mod vision;
pub mod worker;
pub mod xsplit;
pub mod xtp2;

use std::path::Path;

use anyhow::Context;
use saber_model::qwen4_exp::{ModelFamily, QwGeom};

/// The pack's model, from its `manifest.json` (or `config.json` / `.fitq` metadata for a native
/// FITQ container; `None` = no `model` key: a 27B pack).
pub fn pack_model(pack: &Path) -> anyhow::Result<Option<String>> {
    if let Some((fp, mdir)) = saber_mem::fitq::resolve_fitq_target(pack) {
        let cp = mdir.join("config.json");
        if cp.is_file() {
            let v: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(&cp).with_context(|| cp.display().to_string())?,
            )
            .with_context(|| format!("{}: not JSON", cp.display()))?;
            return Ok(v
                .get("model_type")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string));
        }
        let fq = saber_mem::fitq::FitqFile::open(&fp)?;
        return Ok(fq
            .meta
            .pointer("/model/config/model_type")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string));
    }
    if let Some(mdir) = saber_mem::exl3::resolve_exl3_target(pack) {
        let cp = mdir.join("config.json");
        let v: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&cp).with_context(|| cp.display().to_string())?,
        )
        .with_context(|| format!("{}: not JSON", cp.display()))?;
        return Ok(v
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string));
    }
    let m = pack.join("manifest.json");
    if !pack.is_dir() || !m.is_file() {
        return Ok(None);
    }
    let v: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&m).with_context(|| m.display().to_string())?,
    )
    .with_context(|| format!("{}: not JSON", m.display()))?;
    Ok(v.get("model")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string))
}

/// Whether `pack` is a Flash-Next FAMILY pack (the model selection law): Qwen3.8 Flash-Next
/// (`qwen4_exp`) or, since QW4-WP1, Qwen4-35B-A3B (`qwen4_moe`) -- the same path at the pack's
/// geometry ([`pack_geom`]). Neither ever takes the 27B's path.
pub fn is_flashnext_pack(pack: &Path) -> anyhow::Result<bool> {
    Ok(pack_model(pack)?
        .as_deref()
        .and_then(ModelFamily::from_model_type)
        .is_some())
}

/// QW4-WP1: the pack's geometry -- its manifest's `dims` block, Flash-Next's dims for a
/// `qwen4_exp` manifest without one, or `config.json` directly for a native FITQ container.
pub fn pack_geom(pack: &Path) -> anyhow::Result<QwGeom> {
    if let Some((_fp, mdir)) = saber_mem::fitq::resolve_fitq_target(pack) {
        let cp = mdir.join("config.json");
        let cfg = saber_model::qwen4_exp::Qwen4ExpConfig::from_config_json(
            &std::fs::read_to_string(&cp).with_context(|| cp.display().to_string())?,
        )
        .map_err(|e| anyhow::anyhow!("{}: {e}", cp.display()))?;
        return Ok(QwGeom::from_config(&cfg));
    }
    if let Some(mdir) = saber_mem::exl3::resolve_exl3_target(pack) {
        let cp = mdir.join("config.json");
        let cfg = saber_model::qwen4_exp::Qwen4ExpConfig::from_config_json(
            &std::fs::read_to_string(&cp).with_context(|| cp.display().to_string())?,
        )
        .map_err(|e| anyhow::anyhow!("{}: {e}", cp.display()))?;
        return Ok(QwGeom::from_config(&cfg));
    }
    let m = pack.join("manifest.json");
    let v: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&m).with_context(|| m.display().to_string())?,
    )
    .with_context(|| format!("{}: not JSON", m.display()))?;
    QwGeom::from_manifest(&v).map_err(|e| anyhow::anyhow!("{}: {e}", m.display()))
}

/// QW4-WP1c: the process's BOOT geometry -- set once by `run::main` from the pack ([`pack_geom`])
/// before any rank, pool or buffer is sized (rank 1 is a re-spawned `run::main`, so both ranks set
/// it); unset (host tests, tools) it is Flash-Next's. The executor's former consts read it:
/// `exec::h()` / `exec::w()` (were `H` / `W`), `plan::layers()` (was `LAYERS`). One model a process.
static BOOT_GEOM: std::sync::OnceLock<QwGeom> = std::sync::OnceLock::new();
static FLASHNEXT_GEOM: std::sync::LazyLock<QwGeom> = std::sync::LazyLock::new(QwGeom::flashnext);

/// QW4-WP1c: the boot geometry (Flash-Next's until [`set_boot_geom`]).
pub fn boot_geom() -> &'static QwGeom {
    BOOT_GEOM.get().unwrap_or(&FLASHNEXT_GEOM)
}

/// QW4-WP1c: fix the process's geometry; setting it again to the same geometry is a no-op, to
/// another is refused (one model a process).
pub fn set_boot_geom(g: &QwGeom) -> anyhow::Result<()> {
    let have = BOOT_GEOM.get_or_init(|| g.clone());
    anyhow::ensure!(
        have == g,
        "the boot geometry is already {} (hidden {}); this process cannot also run {} (hidden {})",
        have.family.model_type(),
        have.hidden,
        g.family.model_type(),
        g.hidden
    );
    Ok(())
}

/// QW4-WP6: the HC / bgemm dispatch table of geometry `g` (`FlashNextRules::for_geom`, WP2c):
/// Flash-Next's (4, 2560, 320) is `prod()` exactly, Qwen4's (4, 2048, 256) its own table, any
/// other geometry refused by name.
pub fn rules_for(g: &QwGeom) -> anyhow::Result<saber_kernels::flashnext::FlashNextRules> {
    saber_kernels::flashnext::FlashNextRules::for_geom(g.hc_count, g.hidden, g.hc_lowrank)
        .map_err(|e| anyhow::anyhow!("{}: {e}", g.family.model_type()))
}

/// QW4-WP6: the boot geometry's dispatch table ([`rules_for`] of [`boot_geom`]).
pub fn geom_rules() -> anyhow::Result<saber_kernels::flashnext::FlashNextRules> {
    rules_for(boot_geom())
}

/// QW4-WP6: the boot geometry's attention table (`AttnRules::for_gqa`, WP2c): GQA 12 = `prod()`,
/// GQA 8 its own table (verify widths to 8, the `_gqa8_` twins), anything else refused by name.
pub fn attn_rules() -> anyhow::Result<saber_kernels::fn6::AttnRules> {
    let g = boot_geom();
    saber_kernels::fn6::AttnRules::for_gqa(g.gqa())
        .map_err(|e| anyhow::anyhow!("{}: {e}", g.family.model_type()))
}

/// QW4-WP1: the sites of the Flash-Next path still pinned to Flash-Next's dims (kernels and the
/// executor's consts, docs/QWEN4-35B.md §8.wp1). A boot at another geometry is refused here by the
/// FIRST pinned site, by name, until the site reads the geometry -- never a silent Flash-Next
/// launch on another model's records.
pub const PINNED_SITES: &[(&str, &str, saber_model::qwen4_exp::geom::GeomAxis, u64)] = &[
    // QW4-WP1c swept the engine's geometry sites (`boot_geom`, `exec::Dims`); QW4-WP6 wired the
    // last two rows: fn33's int2 head / the drafter payload row read the boot hidden
    // (`exec::i2_ng` / `i2_row_bytes` / `pay_row`, `fn33::quant_row_at`), and the HC mix plan is
    // the geometry's table (`geom_rules` = `FlashNextRules::for_geom`) over its `hcgeom` objects
    // (`kern::plugins_for`). A site that pins Flash-Next's dims again is listed here.
];

/// QW4-WP1: refuse a geometry the path cannot run yet, naming the first pinned site; `Ok` on
/// Flash-Next (every pinned value holds).
pub fn geom_gate(g: &QwGeom) -> anyhow::Result<()> {
    for (site, what, of, fnv) in PINNED_SITES {
        if of(g) != *fnv {
            anyhow::bail!(
                "{}",
                saber_model::qwen4_exp::GeomError::Pinned {
                    site,
                    what: format!("{what} {fnv}"),
                    need: of(g).to_string(),
                    family: g.family.model_type(),
                }
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_selection_reads_the_manifest_and_nothing_else() {
        // Under `target/`, removed on drop -- never `/tmp` (FN51h).
        let d = saber_test_scratch::ScratchDir::new("fn12-sel");
        assert!(
            !is_flashnext_pack(&d).unwrap(),
            "no manifest: not Flash-Next"
        );
        std::fs::write(
            d.join("manifest.json"),
            r#"{"magic":"SBRPACK1","tp_size":2}"#,
        )
        .unwrap();
        assert!(
            !is_flashnext_pack(&d).unwrap(),
            "a 27B manifest has no model key"
        );
        std::fs::write(
            d.join("manifest.json"),
            r#"{"pack":"x","model":"qwen4_exp"}"#,
        )
        .unwrap();
        assert!(is_flashnext_pack(&d).unwrap());
        std::fs::write(d.join("manifest.json"), r#"{"model":"qwen3_next"}"#).unwrap();
        assert!(!is_flashnext_pack(&d).unwrap());
        // QW4-WP1: Qwen4-35B-A3B is of the family (never the 27B path); without its dims block
        // the geometry is refused by name, a Flash-Next manifest without one is Flash-Next.
        std::fs::write(d.join("manifest.json"), r#"{"model":"qwen4_moe"}"#).unwrap();
        assert!(is_flashnext_pack(&d).unwrap());
        assert!(format!("{:#}", pack_geom(&d).unwrap_err()).contains("dims"));
        std::fs::write(d.join("manifest.json"), r#"{"model":"qwen4_exp"}"#).unwrap();
        assert_eq!(pack_geom(&d).unwrap(), QwGeom::flashnext());
        // INK1: an Inkling 2 pack is not Flash-Next; main refuses it by this name.
        std::fs::write(d.join("manifest.json"), r#"{"model":"inkling2_loop"}"#).unwrap();
        assert!(!is_flashnext_pack(&d).unwrap());
        assert_eq!(pack_model(&d).unwrap().as_deref(), Some("inkling2_loop"));
        std::fs::write(d.join("manifest.json"), r#"{"model":"qwen3_next"}"#).unwrap();
        assert!(
            !is_flashnext_pack(&d.join("manifest.json")).unwrap(),
            "a file path is a 27B rank pack"
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn qw4_the_pinned_table_is_flashnexts_dims_and_refuses_qwen4_by_name() {
        let fnx = QwGeom::flashnext();
        geom_gate(&fnx).unwrap();
        for (site, _, of, fnv) in PINNED_SITES {
            assert_eq!(of(&fnx), *fnv, "{site}");
        }
        assert_eq!(u64::from(fnx.hidden), super::exec::geo_h());
        assert_eq!(u64::from(fnx.hc_width()), super::exec::geo_w());
        assert_eq!(fnx.layers, super::plan::geo_layers());
        assert_eq!(fnx.max_positions, super::run::ROPE_POS_MAX);
        let cfg = saber_model::qwen4_exp::Qwen4ExpConfig::from_config_json(include_str!(
            "../../../saber-model/tests/data/qwen4_moe.config.json"
        ))
        .unwrap();
        let q4 = QwGeom::from_config(&cfg);
        // QW4-WP6: no pinned site is left -- Qwen4 passes the gate; its objects / tables are the
        // geometry's (`qw4wp6_*` tests)
        geom_gate(&q4).unwrap();
    }

    fn qw4_geom() -> QwGeom {
        let cfg = saber_model::qwen4_exp::Qwen4ExpConfig::from_config_json(include_str!(
            "../../../saber-model/tests/data/qwen4_moe.config.json"
        ))
        .unwrap();
        QwGeom::from_config(&cfg)
    }

    /// QW4-WP6 (1): the rules by geometry -- Flash-Next's boot reads `prod()` exactly (both tables),
    /// Qwen4's reads WP2c's own tables; an unknown geometry is refused by name.
    #[test]
    fn qw4wp6_rules_by_geometry_flashnext_resolves_exactly_as_before() {
        use saber_kernels::flashnext::FlashNextRules;
        use saber_kernels::fn6::AttnRules;
        let fnx = QwGeom::flashnext();
        assert_eq!(rules_for(&fnx).unwrap(), FlashNextRules::prod().unwrap());
        assert_eq!(geom_rules().unwrap(), FlashNextRules::prod().unwrap());
        assert_eq!(attn_rules().unwrap(), AttnRules::prod().unwrap());
        let q4 = qw4_geom();
        let r = rules_for(&q4).unwrap();
        assert_eq!(r, FlashNextRules::for_geom(4, 2048, 256).unwrap());
        assert_ne!(r, FlashNextRules::prod().unwrap());
        // the dry plan's first refusal before WP6: Flash-Next's table has no N 6,176 row
        assert!(FlashNextRules::prod()
            .unwrap()
            .bgemm_route("gdn.in_proj.tp2", 1, 6176)
            .is_err());
        r.bgemm_route("gdn.in_proj.tp2", 1, 6176).unwrap();
        assert_eq!(
            AttnRules::for_gqa(q4.gqa()).unwrap().max_verify_rows(),
            8,
            "GQA 8's table"
        );
        let mut odd = q4.clone();
        odd.hc_lowrank = 320;
        assert!(format!("{:#}", rules_for(&odd).unwrap_err()).contains("qwen4_moe"));
    }

    /// QW4-WP6 (2): the fused front's router split IS the rules row's -- Flash-Next's table gives
    /// `moe::router_split` at every front row count (the replaced `ensure!`), Qwen4's s4 to 4 rows,
    /// then s1 (WP2c's measured class).
    #[test]
    fn qw4wp6_router_split_from_the_rules_row() {
        let ex = 512;
        let fnr = rules_for(&QwGeom::flashnext()).unwrap();
        for t in 1..=64u32 {
            let (_, sp) = fnr.bgemm_route("moe.router", t, ex).unwrap();
            assert_eq!(sp, saber_kernels::moe::router_split(t), "T {t}");
        }
        let q4 = rules_for(&qw4_geom()).unwrap();
        for t in 1..=64u32 {
            let (_, sp) = q4.bgemm_route("moe.router", t, 256).unwrap();
            assert_eq!(sp, if t <= 4 { 4 } else { 1 }, "T {t}");
        }
    }

    /// QW4-WP6 (3): the code objects by geometry -- Flash-Next loads `kern::PLUGINS` exactly;
    /// Qwen4 loads the `hcgeom::QWEN4` HC objects IN PLACE of Flash-Next's (the same symbol names:
    /// never both), no FN179, plus the twin objects; every manifest parses and no twin object
    /// shadows another object's symbol.
    #[test]
    fn qw4wp6_objects_by_geometry() {
        use saber_kernels::flashnext::hcgeom;
        let fnx = super::kern::plugins_for(&QwGeom::flashnext()).unwrap();
        assert_eq!(fnx, super::kern::PLUGINS.to_vec());
        assert_eq!(super::kern::plugins().unwrap(), fnx);
        let q = super::kern::plugins_for(&qw4_geom()).unwrap();
        let g = hcgeom::QWEN4;
        for (f, t) in [
            (hcgeom::FLASHNEXT.hc, g.hc),
            (hcgeom::FLASHNEXT.hc8, g.hc8),
            (hcgeom::FLASHNEXT.hc8p, g.hc8p),
            (hcgeom::FLASHNEXT.hc131, g.hc131),
            (hcgeom::FLASHNEXT.hc141, g.hc141),
        ] {
            assert!(!q.contains(&f) && q.contains(&t), "{f} -> {t}");
        }
        assert!(q.contains(&"flashnext_hc179_qw4"));
        assert!(!q.contains(&"flashnext_hc179"));
        for o in saber_kernels::qw4::OBJECTS
            .iter()
            .chain(saber_kernels::qw4::MOE_OBJECTS)
        {
            assert!(q.contains(o), "{o}");
        }
        // + 2: QW4-WP2d's `flashnext_dstep_w8` / `flashnext_t8far_h2048` (qw4::OBJECTS)
        // TQD-B: + the tqd4 object (a Qwen4 geometry only)
        // TQD-D: + the tqd4 fused back half (a Qwen4 geometry only)
        // + 2: `tqd_rot` (multi-rot_in expert glue) + `flashnext_attn_g8_kvi8` (online INT8 KV)
        for p in [
            saber_kernels::moe::PLUGIN_TQD4,
            saber_kernels::moe::PLUGIN_TQD4_BACK,
            saber_kernels::moe::PLUGIN_TQD_ROT,
            "flashnext_attn_g8_kvi8",
            "p27_tree_conv",
            "p27_tree_gdn16",
            "p27_tree_flush",
            "flashnext_attn_g8_tree",
            "qw4_tree_commit",
        ] {
            assert!(q.contains(&p) && !fnx.contains(&p), "{p}");
        }
        assert_eq!(q.len(), fnx.len() + 18);
        let pre =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../prebuilt/gfx1201");
        let d = super::kern::Decls::load_objects(&pre, &q).unwrap();
        assert_eq!(
            d.get("fn_attn_prefill_h256_gqa8_bf16kv").unwrap().0,
            "flashnext_attn_g8"
        );
        assert_eq!(
            d.get("fn_ple_conv_h2048").unwrap().0,
            "flashnext_glue_h2048"
        );
        // an HC symbol resolves to the geometry's object
        let hc = super::kern::Decls::load_objects(&pre, &fnx).unwrap();
        let (sym, _) = hc
            .by_sym_names()
            .find(|(_, p)| *p == "flashnext_hc131")
            .unwrap();
        assert_eq!(d.get(sym).unwrap().0, "flashnext_hc131_qw4");
        // CONTROL: a set with a parent and its twin object both is refused by name
        let mut both = q.clone();
        both.push("flashnext_hc131");
        let e = format!(
            "{:#}",
            super::kern::Decls::load_objects(&pre, &both).unwrap_err()
        );
        assert!(e.contains("two code objects"), "{e}");
    }

    /// QW4-WP6 (4): fn33's int2 head and the drafter payload row at the boot hidden -- Flash-Next's
    /// consts exactly at 2,560 (`quant_row_at` == `quant_row`), Qwen4's 16 groups / 512 B rows /
    /// 4,112-lane payload at 2,048 (WP2a3's laws).
    #[test]
    fn qw4wp6_int2_head_and_payload_at_the_geometry() {
        use saber_kernels::{fn22, fn33};
        assert_eq!(super::exec::i2_ng(), fn33::NG as u64);
        assert_eq!(super::exec::i2_row_bytes(), fn33::ROW_BYTES as u64);
        assert_eq!(super::exec::pay_row(), u64::from(fn22::PAY_ROW));
        assert_eq!(
            fn33::pack_bytes_at(124_160, 2560),
            fn33::pack_bytes(124_160)
        );
        let (ng, nq) = saber_kernels::qw4::int2_groups(2048);
        assert_eq!(
            (fn33::ng_at(2048), fn33::ng_at(2048) / 4),
            (ng as usize, nq as usize)
        );
        assert_eq!(fn33::row_bytes_at(2048), 512);
        assert_eq!(2 * 2048 + fn22::LANES, 4112);
        let mut st = 0x9e37_79b9u64;
        let mut row = |k: usize| -> Vec<u16> {
            (0..k)
                .map(|_| {
                    st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let v = ((st >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2;
                    (v.to_bits() >> 16) as u16
                })
                .collect()
        };
        let w = row(2560);
        assert_eq!(fn33::quant_row_at(&w), fn33::quant_row(&w));
        let w2 = row(2048);
        let (c, s, z) = fn33::quant_row_at(&w2);
        assert_eq!((c.len(), s.len(), z.len()), (512, 16, 16));
        // the host pack at 2,560 == FN61g's, row for row
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let [pc, ps, pz] = super::trunk8::int2_pack_host(&bytes).unwrap();
        let (c0, s0, z0) = fn33::quant_row(&w);
        assert_eq!(pc, c0);
        let le = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        assert_eq!((ps, pz), (le(&s0), le(&z0)));
        // CONTROL: the 2,048 row through the 2,560 pack is refused
        let b2: Vec<u8> = w2.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert!(super::trunk8::int2_pack_host(&b2).is_err());
        assert!(super::trunk8::int2_pack_host_at(&b2, 2048).is_ok());
    }

    /// QW4-WP1c: the host-only dry plan of a Qwen4 boot against a BUILT pack's manifest -- the
    /// geometry, the gate, the ledger geometry and the arena's dry emission at the pack's dims;
    /// prints each stage's result (`qw4dry ...`). A no-op without `SABER_QW4_PACK`; run it ALONE
    /// (`cargo test -p saber-cli qw4_dry_plan -- --nocapture`): it sets this process's boot
    /// geometry.
    #[test]
    fn qw4_dry_plan_of_the_pack() {
        let Some(pack) = std::env::var_os("SABER_QW4_PACK") else {
            return;
        };
        let pack = std::path::PathBuf::from(pack);
        let g = pack_geom(&pack).unwrap();
        set_boot_geom(&g).unwrap();
        println!(
            "qw4dry geometry: {} hidden {} layers {} experts {} top-{} gqa {} hc rank {}",
            g.family.model_type(),
            g.hidden,
            g.layers,
            g.experts,
            g.top_k,
            g.gqa(),
            g.hc_lowrank
        );
        match geom_gate(&g) {
            Ok(()) => println!("qw4dry gate: pass"),
            Err(e) => println!("qw4dry gate: REFUSED {e}"),
        }
        match super::run::ledger_geom(&g) {
            Ok(l) => println!("qw4dry ledger geometry: {l:?}"),
            Err(e) => println!("qw4dry ledger geometry: REFUSED {e:#}"),
        }
        let pre =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../prebuilt/gfx1201");
        let d = super::kern::Decls::load(&pre).unwrap();
        let rules = geom_rules().unwrap();
        for (m, xtp2) in [(1u32, true), (2048, true), (1, false)] {
            match super::plan::dry_run_cap_x(&d, &rules, 2, m, false, false, false, xtp2) {
                Ok(_) => println!("qw4dry dry run m {m} xtp2 {xtp2}: ok"),
                Err(e) => println!("qw4dry dry run m {m} xtp2 {xtp2}: REFUSED {e:#}"),
            }
        }
    }

    /// QW4-WP1c: every site that left `PINNED_SITES` reads Flash-Next's value when the boot
    /// geometry is Flash-Next's (unset in host tests = `QwGeom::flashnext`), and Qwen4's dims at
    /// Qwen4's geometry.
    #[test]
    fn qw4_swept_sites_read_flashnexts_values() {
        use super::exec::{self, Dims, Mq3Region};
        use saber_kernels::fn19 as q19;
        assert_eq!(*boot_geom(), QwGeom::flashnext());
        // exec::H / W, plan::LAYERS (+ xsplit / shx114), the MTP index
        assert_eq!((exec::geo_h(), exec::geo_w()), (2560, 10_240));
        assert_eq!(super::plan::geo_layers(), 48);
        assert_eq!(super::xsplit::geo_layers(), 48);
        assert_eq!(super::shx114::geo_layers(), 48);
        assert_eq!(super::shx114::tables_bytes(), 48 * exec::SHX_TABLE_BYTES);
        assert_eq!(boot_geom().mtp_index(), 48);
        // the layer kinds, the KV tier's layers and tier index (`kv_tier::QSA_LAYERS`, 48 -> 12)
        for l in 0..48u32 {
            let q = super::plan::kind(l) == saber_model::qwen4_exp::LayerKind::Qsa;
            assert_eq!(q, l % 4 == 3, "layer {l}");
            let want = if l % 4 == 3 { Some(l / 4) } else { None };
            assert_eq!(super::kvwire::tier_layer(l as i32), want, "layer {l}");
        }
        assert_eq!(super::kvwire::tier_layer(48), Some(12));
        assert_eq!(super::kvwire::tier_layer(49), None);
        assert_eq!(
            super::kvwire::geo_kv_layers(),
            saber_mem::kv_tier::QSA_LAYERS
        );
        // MOE_EXPERTS / TOPK / IH / the HC rank on the rank dims
        for r in 0..2 {
            let d = Dims::new(2, r);
            assert_eq!(
                (d.experts, d.topk, d.inter, d.hc_r, d.gqa()),
                (512, 10, 640, 320, 12)
            );
            assert_eq!(d.x_inter(), 640);
            let t = d.experts_tp2();
            assert_eq!((t.eloc, t.x_inter()), (512, 320));
            assert_eq!(d.mtp_experts(), (256, 256 * r, r == 0));
        }
        assert_eq!(
            exec::pregate_slot(2, 0),
            2 * 48 * exec::PREGATE_ROWS * 512 * 2
        );
        for (m, tm, e) in [(1u64, 1u64, 256u64), (8, 2, 512), (64, 4, 512)] {
            let r = m * 10;
            let me = e.min(r);
            let want = me + r / (16 * tm) + 1 + m.div_ceil(16).div_ceil(tm);
            assert_eq!(exec::moe_tiles_cap(m, tm, e), want);
        }
        let ft = saber_kernels::moe::FrontTrain {
            split: 2,
            waves: saber_kernels::moe::FrontTrain::WAVES,
            unrolled: true,
            route: saber_kernels::moe::RouteForm::Dpp,
        };
        assert_eq!(ft.grid(5)[0], 512 / (16 * ft.waves));
        assert_eq!(ft.part_floats(5), 2 * 5 * 512);
        for tk in [false, true] {
            let (gu, dn) = saber_kernels::moe::MACFN7_KS;
            let want = saber_kernels::moe::macfn7_back_grid(7, gu, dn, tk, 9);
            let nb = u64::from(saber_kernels::moe::N_TILE);
            let got = 1
                + if tk { 7 } else { 0 }
                + 9 * (2 * 320 / nb) * u64::from(gu)
                + 9 * (2560 / nb) * u64::from(dn);
            assert_eq!(u64::from(want), got);
        }
        assert_eq!(
            (Mq3Region::h(), Mq3Region::tsh_bytes()),
            (2560, 48 * 2560 * 4)
        );
        assert_eq!(super::xsplit::geo_experts(), super::xsplit::EXPERTS);
        assert_eq!(super::xsplit::geo_hidden(), super::xsplit::HIDDEN);
        assert_eq!(super::xsplit::geo_inter(), super::xsplit::INTER);
        assert_eq!(super::xsplit::geo_inter_h(), super::xsplit::INTER_H);
        // GQA 12: the prefill CTA (fn19's 32 rows), the 32-row union and its 4-byte masks
        assert_eq!(
            saber_kernels::qw4::prefill_cta_rows(12),
            q19::PREFILL_CTA_ROWS
        );
        assert_eq!(saber_kernels::qw4::kbits_rows(32) / 8, 4);
        assert_eq!(saber_kernels::qw4::kbits_rows(5) / 8, 4);
        // PLE_ROW_DIM: the row and the token's rows
        assert_eq!(
            (
                super::run::geo_ple_row_bytes(),
                super::run::geo_ple_token_bytes()
            ),
            (320, 5120)
        );
        // the device-reduce kernels' grids stay Flash-Next's
        assert_eq!(super::dev::KERNEL_H, exec::geo_h());
        // Qwen4's rank dims (the boot geometry stays Flash-Next's in this process)
        let cfg = saber_model::qwen4_exp::Qwen4ExpConfig::from_config_json(include_str!(
            "../../../saber-model/tests/data/qwen4_moe.config.json"
        ))
        .unwrap();
        let q4 = QwGeom::from_config(&cfg);
        let d = Dims::of(&q4, 2, 1).unwrap();
        assert_eq!((d.h, d.w), (2048, 8192));
        assert_eq!(
            (d.experts, d.topk, d.inter, d.hc_r, d.gqa()),
            (256, 8, 512, 256, 8)
        );
        assert_eq!(
            (d.experts_tp2().eloc, d.experts_tp2().x_inter()),
            (256, 256)
        );
        assert_eq!(saber_kernels::qw4::prefill_cta_rows(d.gqa()), 48);
        assert_eq!(saber_kernels::qw4::kbits_rows(48) / 8, 8);
        assert_eq!(q4.kv_layers(), 11);
        // one model a process: the boot geometry refuses a second, different one
        assert!(set_boot_geom(&QwGeom::flashnext()).is_ok());
        assert!(set_boot_geom(&q4).is_err());
    }
}
