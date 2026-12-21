//! QW4-WP1: the Flash-Next family geometry (`QwGeom`).
//!
//! * the `qwen4_moe` geometry from Qwen4-35B-A3B's `config.json` agrees with every tensor shape in
//!   its `shapes.json` (fixture `tests/data/qwen4_moe.shapes.json`: layers 0 / 1 / 3 / 39, the
//!   MTP layer, the PLE shards 0 / 127, the vision tower's block 0 + merger, read from the 33
//!   shard headers; the full file is checked too when the checkpoint dir is on this box);
//! * a Flash-Next manifest without a `dims` block resolves to the old dims; a `qwen4_moe` one is
//!   refused; the block round-trips and refuses unknown / missing / inconsistent keys by name;
//! * a missing shape-specialised symbol is refused by name, never the parent.

use std::path::Path;

use saber_model::qwen4_exp::{GeomError, ModelFamily, QuantConfig, QwGeom, Qwen4ExpConfig};
use serde_json::{json, Value};

const QUARK: &str = include_str!("data/qwen4_exp_quark.config.json");
const NVFP4: &str = include_str!("data/qwen4_exp_nvfp4.config.json");
const FP4LOCAL: &str = include_str!("data/qwen4_exp_fp4local.config.json");
const Q4: &str = include_str!("data/qwen4_moe.config.json");
const Q4_SHAPES: &str = include_str!("data/qwen4_moe.shapes.json");
const Q4_DIR: &str = "/mnt/nvme/models/Qwen4-35B-A3B";

fn q4() -> QwGeom {
    QwGeom::from_config(&Qwen4ExpConfig::from_config_json(Q4).expect("qwen4_moe parses"))
}

#[test]
fn every_flashnext_checkpoint_config_gives_the_flashnext_geometry() {
    for c in [QUARK, NVFP4, FP4LOCAL] {
        let cfg = Qwen4ExpConfig::from_config_json(c).unwrap();
        assert_eq!(cfg.family, ModelFamily::Qwen4Exp);
        assert_eq!(QwGeom::from_config(&cfg), QwGeom::flashnext());
    }
}

#[test]
fn qwen4_moe_config_parses_as_the_family_at_its_own_dims() {
    let cfg = Qwen4ExpConfig::from_config_json(Q4).unwrap();
    assert_eq!(cfg.family, ModelFamily::Qwen4Moe);
    assert_eq!(
        cfg.quant,
        QuantConfig::Bf16,
        "the BF16 checkpoint has no quantization_config"
    );
    let g = QwGeom::from_config(&cfg);
    g.validate().unwrap();
    assert!(!g.is_flashnext());
    assert_eq!(
        (
            g.hidden,
            g.layers,
            g.gdn_layers(),
            g.qsa_layers(),
            g.kv_layers()
        ),
        (2048, 40, 30, 10, 11)
    );
    assert_eq!(
        (g.attn_heads, g.attn_kv_heads, g.gqa(), g.head_dim),
        (16, 2, 8, 256)
    );
    assert_eq!((g.gdn_k_heads, g.gdn_v_heads), (16, 32));
    assert_eq!(
        (g.experts, g.top_k, g.moe_inter, g.shared_inter),
        (256, 8, 512, 512)
    );
    assert_eq!((g.hc_count, g.hc_lowrank, g.hc_width()), (4, 256, 8192));
    assert_eq!(
        (g.ple_row_dim, g.ple_heads, g.ple_layers.clone()),
        (128, 16, vec![1])
    );
    assert_eq!(
        (g.ple_table_rows, g.ple_shard_rows),
        (160_003_584, 1_250_028)
    );
    assert_eq!(
        (g.vocab, g.max_positions, g.mtp_layers, g.vision_out),
        (248_320, 1_048_576, 1, 2048)
    );
    assert_eq!((g.layer_slots(), g.hc_mixers()), (41, 162));
    let r = g.shard(2).unwrap();
    assert_eq!(
        (r.hk, r.hv, r.conv, r.zn, r.nq, r.nkv, r.idx_rows, r.eloc),
        (8, 16, 4096, 2048, 8, 1, 640, 128)
    );
}

#[test]
fn a_mixed_identity_is_refused_by_name() {
    // qwen4_moe architecture with the Flash-Next text model type.
    let mut v: Value = serde_json::from_str(Q4).unwrap();
    v["text_config"]["model_type"] = json!("qwen4_exp_text");
    let e = Qwen4ExpConfig::from_config_json(&v.to_string())
        .unwrap_err()
        .to_string();
    assert!(e.contains("text_config.model_type"), "{e}");
    let mut v: Value = serde_json::from_str(Q4).unwrap();
    v["vision_config"]["model_type"] = json!("qwen4_exp");
    let e = Qwen4ExpConfig::from_config_json(&v.to_string())
        .unwrap_err()
        .to_string();
    assert!(e.contains("vision_config.model_type"), "{e}");
    // A Flash-Next config without quantization_config (BF16 / native FITQ) parses as QuantConfig::Bf16.
    let mut v: Value = serde_json::from_str(QUARK).unwrap();
    v.as_object_mut().unwrap().remove("quantization_config");
    let fn_bf16 = Qwen4ExpConfig::from_config_json(&v.to_string()).unwrap();
    assert_eq!(fn_bf16.family, ModelFamily::Qwen4Exp);
    assert!(matches!(fn_bf16.quant, QuantConfig::Bf16));
}

/// Every tensor pattern the geometry predicts, against a `shapes.json` map.
fn check_shapes(g: &QwGeom, shapes: &Value) -> usize {
    let (h, w, r) = (g.hidden as u64, g.hc_width() as u64, g.hc_lowrank as u64);
    let lm = "model.language_model";
    let mut want: Vec<(String, Vec<u64>)> = vec![
        (format!("{lm}.embed_tokens.weight"), vec![g.vocab as u64, h]),
        ("lm_head.weight".into(), vec![g.vocab as u64, h]),
        (
            format!("{lm}.hyper_connection_mixer.hc_norm.weight"),
            vec![w],
        ),
        (
            format!("{lm}.hyper_connection_mixer.input_mix_weight_down.weight"),
            vec![r, w],
        ),
        (
            format!("{lm}.hyper_connection_mixer.input_mix_weight_up.weight"),
            vec![w, r],
        ),
        (
            "model.visual.merger.linear_fc2.weight".into(),
            vec![g.vision_out as u64, 4608],
        ),
        ("mtp.fc_embedding.weight".into(), vec![h, h]),
        ("mtp.fc_hidden.weight".into(), vec![h, h]),
        ("mtp.pre_fc_norm_hidden.weight".into(), vec![w]),
    ];
    let layers: Vec<(String, u32)> = shapes
        .as_object()
        .unwrap()
        .keys()
        .filter_map(|k| {
            let rest = k.strip_prefix(&format!("{lm}.layers."))?;
            let l: u32 = rest.split('.').next()?.parse().ok()?;
            Some((format!("{lm}.layers.{l}"), l))
        })
        .chain(std::iter::once(("mtp.layers.0".to_string(), g.layers + 3)))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    for (p, l) in &layers {
        // The MTP layer is a full-attention layer (`l` chosen so that kind() says QSA).
        let e = g.experts as u64;
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            want.push((format!("{p}.{hc}.hc_norm.weight"), vec![w]));
            want.push((format!("{p}.{hc}.input_mix_weight_down.weight"), vec![r, w]));
            want.push((format!("{p}.{hc}.input_mix_weight_up.weight"), vec![w, r]));
            want.push((
                format!("{p}.{hc}.block_inject_weight.weight"),
                vec![g.hc_count as u64, w],
            ));
        }
        want.push((format!("{p}.mlp.gate.weight"), vec![e, h]));
        want.push((
            format!("{p}.mlp.experts.gate_up_proj"),
            vec![e, 2 * g.moe_inter as u64, h],
        ));
        want.push((
            format!("{p}.mlp.experts.down_proj"),
            vec![e, h, g.moe_inter as u64],
        ));
        want.push((
            format!("{p}.mlp.shared_expert.gate_proj.weight"),
            vec![g.shared_inter as u64, h],
        ));
        want.push((
            format!("{p}.mlp.shared_expert.down_proj.weight"),
            vec![h, g.shared_inter as u64],
        ));
        if g.kind(*l) == saber_model::qwen4_exp::LayerKind::Qsa {
            let a = format!("{p}.self_attn");
            want.push((
                format!("{a}.q_proj.weight"),
                vec![g.q_proj_rows() as u64, h],
            ));
            let kv = (g.attn_kv_heads * g.head_dim) as u64;
            want.push((format!("{a}.k_proj.weight"), vec![kv, h]));
            want.push((format!("{a}.v_proj.weight"), vec![kv, h]));
            want.push((
                format!("{a}.o_proj.weight"),
                vec![h, (g.attn_heads * g.head_dim) as u64],
            ));
            want.push((
                format!("{a}.indexer.index_qk_proj.weight"),
                vec![g.idx_proj_rows() as u64, h],
            ));
        } else {
            let a = format!("{p}.linear_attn");
            want.push((
                format!("{a}.in_proj_qkv.weight"),
                vec![g.gdn_qkv_rows() as u64, h],
            ));
            want.push((
                format!("{a}.in_proj_z.weight"),
                vec![g.gdn_z_rows() as u64, h],
            ));
            want.push((
                format!("{a}.in_proj_b.weight"),
                vec![g.gdn_v_heads as u64, h],
            ));
            want.push((
                format!("{a}.in_proj_a.weight"),
                vec![g.gdn_v_heads as u64, h],
            ));
            want.push((
                format!("{a}.conv1d.weight"),
                vec![g.gdn_qkv_rows() as u64, 1, g.gdn_conv_kernel as u64],
            ));
            want.push((
                format!("{a}.out_proj.weight"),
                vec![h, g.gdn_z_rows() as u64],
            ));
        }
        if g.ple_layers.contains(l) {
            let pe = format!("{p}.ple.ple_embedding");
            for s in [0, 127] {
                want.push((
                    format!("{pe}.ngram_embedding.shard_{s}.weight"),
                    vec![g.ple_shard_rows, g.ple_row_dim as u64],
                ));
            }
        }
    }
    let mut checked = 0;
    for (name, shape) in want {
        let got = shapes
            .get(&name)
            .unwrap_or_else(|| panic!("{name}: absent from shapes.json"))["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(got, shape, "{name}");
        checked += 1;
    }
    // The PLE table's row count is the shards' sum, padded rows inside the last shard.
    assert!(g.ple_shard_rows * 128 >= g.ple_table_rows);
    checked
}

#[test]
fn qwen4_moe_geometry_matches_shapes_json() {
    let g = q4();
    let shapes: Value = serde_json::from_str(Q4_SHAPES).unwrap();
    let n = check_shapes(&g, &shapes);
    assert!(n > 100, "{n} tensors checked");
    // Negative control: Flash-Next's geometry must FAIL against Qwen4's shapes.
    let fnx = QwGeom::flashnext();
    let r = std::panic::catch_unwind(|| check_shapes(&fnx, &shapes));
    assert!(r.is_err(), "the control must differ");
    let full = Path::new(Q4_DIR).join("shapes.json");
    if full.exists() {
        let all: Value = serde_json::from_str(&std::fs::read_to_string(&full).unwrap()).unwrap();
        let n = check_shapes(&g, &all);
        // QW4-WP1c: the full file checks 779 tensors (WP3; the old > 800 bound was wrong)
        assert_eq!(n, 779, "{n} tensors checked in the full file");
        assert_eq!(
            std::fs::read_to_string(Path::new(Q4_DIR).join("config.json")).unwrap(),
            Q4,
            "the fixture is the checkpoint's config"
        );
    } else {
        eprintln!("SKIP: {} absent; the fixture stands alone", full.display());
    }
}

#[test]
fn a_flashnext_manifest_without_dims_gives_the_old_dims() {
    let m = json!({"pack": "qwen38-flashnext-quark-ep2", "model": "qwen4_exp"});
    assert_eq!(QwGeom::from_manifest(&m).unwrap(), QwGeom::flashnext());
    let real = Path::new("/mnt/nvme/saber-packs/qwen38-flashnext-quark-ep2/manifest.json");
    if real.exists() {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(real).unwrap()).unwrap();
        assert!(v.get("dims").is_none());
        assert_eq!(QwGeom::from_manifest(&v).unwrap(), QwGeom::flashnext());
    }
    // A qwen4_moe manifest must carry the block.
    let e = QwGeom::from_manifest(&json!({"model": "qwen4_moe"}))
        .unwrap_err()
        .to_string();
    assert!(e.contains("dims"), "{e}");
    // Not of the family.
    for m in [
        json!({"model": "inkling2_loop"}),
        json!({"magic": "SBRPACK1"}),
    ] {
        assert!(QwGeom::from_manifest(&m).is_err());
    }
}

#[test]
fn the_dims_block_round_trips_and_refuses_by_name() {
    for g in [QwGeom::flashnext(), q4()] {
        let m = json!({"model": g.family.model_type(), "dims": g.to_manifest_dims()});
        assert_eq!(QwGeom::from_manifest(&m).unwrap(), g);
    }
    let g = q4();
    let base = json!({"model": "qwen4_moe", "dims": g.to_manifest_dims()});
    let refused = |f: &dyn Fn(&mut Value), key: &str| {
        let mut m = base.clone();
        f(&mut m);
        let e = QwGeom::from_manifest(&m).unwrap_err().to_string();
        assert!(e.contains(key), "{key}: {e}");
    };
    refused(
        &|m| {
            m["dims"].as_object_mut().unwrap().remove("experts");
        },
        "dims.experts",
    );
    refused(
        &|m| {
            m["dims"]["bogus"] = json!(1);
        },
        "dims.bogus",
    );
    refused(
        &|m| {
            m["dims"]["hc_width"] = json!(10240);
        },
        "dims.hc_width",
    );
    refused(
        &|m| {
            m["dims"]["model"] = json!("qwen4_exp");
        },
        "dims.model",
    );
    refused(
        &|m| {
            m["dims"]["schema"] = json!("qwgeom/0");
        },
        "dims.schema",
    );
    refused(
        &|m| {
            m["dims"]["ple_row_dim"] = json!(160);
        },
        "ple_row_dim",
    );
    // The pack's dims vs its checkpoint config.
    let cfg = Qwen4ExpConfig::from_config_json(Q4).unwrap();
    g.check_against_config(&cfg).unwrap();
    let mut bad = g.clone();
    bad.top_k = 10;
    let e = bad.check_against_config(&cfg).unwrap_err().to_string();
    assert!(e.contains("top_k"), "{e}");
}

#[test]
fn a_missing_symbol_is_refused_by_name_never_the_parent() {
    let g = q4();
    let parent = "moe_route_topk10_sort_e512_lds_dpp";
    // Flash-Next: the parent, whatever the set holds.
    assert_eq!(
        QwGeom::flashnext()
            .resolve_symbol(parent, |_| false)
            .unwrap(),
        parent
    );
    // Qwen4: the twin when the set has it ...
    let have = ["moe_route_topk8_sort_e256_lds_dpp", parent];
    assert_eq!(
        g.resolve_symbol(parent, |s| have.contains(&s)).unwrap(),
        "moe_route_topk8_sort_e256_lds_dpp"
    );
    // ... and a refusal naming it when the set has only the parent.
    let e = g.resolve_symbol(parent, |s| s == parent).unwrap_err();
    assert_eq!(
        e,
        GeomError::MissingSymbol {
            wanted: "moe_route_topk8_sort_e256_lds_dpp".into(),
            parent: parent.into(),
            family: "qwen4_moe",
        }
    );
    let msg = e.to_string();
    assert!(
        msg.contains("moe_route_topk8_sort_e256_lds_dpp") && msg.contains("refused"),
        "{msg}"
    );
    // A shape-free symbol resolves to itself only if the set has it.
    assert_eq!(
        g.resolve_symbol("fn_gate98", |s| s == "fn_gate98").unwrap(),
        "fn_gate98"
    );
    // A pinned site.
    let e = g
        .pinned("exec::H", "hidden", 2560, 2048)
        .unwrap_err()
        .to_string();
    assert!(e.contains("exec::H") && e.contains("2048"), "{e}");
    QwGeom::flashnext()
        .pinned("exec::H", "hidden", 2560, 2560)
        .unwrap();
}
