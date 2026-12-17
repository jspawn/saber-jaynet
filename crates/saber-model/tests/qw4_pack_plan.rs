//! QW4-WP3: the pack plan of the all-bf16 Qwen4-35B-A3B checkpoint (`PackSource::Bf16`).
//!
//! * every dense record is a bf16 identity (`bf16` / `bf16_merged` / `f32_from_bf16` / `raw`):
//!   no `quark_mxfp4` record, no MXFP4 EP tier;
//! * the routed experts go to the MACaQ tp2 half-record tier at 195 pages (Flash-Next 304);
//! * the MTP routed experts are dim-0 slices of the FUSED tensors;
//! * every slice names a tensor of `shapes.json` at its shape (the fixture's layers always; the
//!   whole checkpoint's `shapes.json` when it is on this box), and the whole checkpoint is
//!   consumed exactly once outside the vision tower;
//! * the plan JSON carries `model: qwen4_moe` + the `qwgeom/1` dims block; the Flash-Next (Quark)
//!   plan JSON carries neither (its bytes are unchanged), and the bf16 constructor refuses it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use saber_model::qwen4_exp::pack_plan::{MacaqTier, PackPlan, PackSource, SourceKind};
use saber_model::qwen4_exp::{QwGeom, Qwen4ExpConfig};
use serde_json::Value;

const Q4_CONFIG: &str = include_str!("data/qwen4_moe.config.json");
const Q4_SHAPES: &str = include_str!("data/qwen4_moe.shapes.json");
const FN_CONFIG: &str = include_str!("data/qwen4_exp_quark.config.json");
const Q4_DIR: &str = "/mnt/nvme/models/Qwen4-35B-A3B";

fn plan() -> (Qwen4ExpConfig, PackPlan) {
    let c = Qwen4ExpConfig::from_config_json(Q4_CONFIG).expect("qwen4_moe config parses");
    let p = PackPlan::bf16(&c).expect("an all-bf16 checkpoint");
    (c, p)
}

fn shapes(text: &str) -> BTreeMap<String, Vec<u64>> {
    let v: Value = serde_json::from_str(text).expect("shapes json");
    v.as_object()
        .expect("object")
        .iter()
        .map(|(k, m)| {
            let s = m["shape"]
                .as_array()
                .expect("shape")
                .iter()
                .map(|x| x.as_u64().expect("dim"))
                .collect();
            (k.clone(), s)
        })
        .collect()
}

#[test]
fn qw4_plan_is_all_bf16_identity_with_the_macaq_tier_at_195_pages() {
    let (c, p) = plan();
    assert_eq!(p.source, PackSource::Bf16);
    assert!(
        p.experts.is_empty(),
        "no MXFP4 EP tier from a bf16 checkpoint"
    );
    for r in &p.dense {
        assert!(
            matches!(
                r.kind,
                SourceKind::Bf16
                    | SourceKind::Bf16Merged
                    | SourceKind::F32FromBf16
                    | SourceKind::Raw
            ),
            "{}: {:?}",
            r.name,
            r.kind
        );
    }
    let m = p.macaq.as_ref().expect("the MACaQ tier");
    assert_eq!(
        m.sub,
        [
            (0, 524_288),
            (524_288, 2_048),
            (526_336, 16),
            (526_592, 262_144),
            (788_736, 8_192),
            (796_928, 1_024)
        ]
    );
    assert_eq!((m.payload, m.stride), (797_952, 195 * 4096));
    assert_eq!((m.layers, m.experts, m.records()), (40, 256, 10_240));
    // §2's budget line: 7,800 MiB of half records a rank.
    assert_eq!(m.rank_bytes(), 7_800 * (1 << 20));
    // The shared expert is a bf16 identity (merged gate_up), replicated.
    let se: Vec<_> = p
        .dense
        .iter()
        .filter(|r| r.name == "layer.0.mlp.shared_expert.gate_up.w")
        .collect();
    assert_eq!(se.len(), 1);
    assert_eq!(se[0].shape, vec![1024, 2048]);
    assert_eq!(se[0].kind, SourceKind::Bf16Merged);
    // The MTP routed experts: rank r owns [128r, 128r + 128), one fused row each.
    let mtp: Vec<_> = p
        .dense
        .iter()
        .filter(|r| r.name.starts_with("mtp.layer.0.expert.") && r.name.ends_with(".gate_up.w"))
        .collect();
    assert_eq!(mtp.len(), 256);
    let e200 = mtp
        .iter()
        .find(|r| r.name == "mtp.layer.0.expert.200.gate_up.w")
        .expect("expert 200");
    assert_eq!(e200.placement.dir(), "rank1");
    assert_eq!(
        e200.sources[0].tensor,
        "mtp.layers.0.mlp.experts.gate_up_proj"
    );
    assert_eq!(e200.sources[0].rows, (200, 201));
    // The plan JSON: the family + the geometry block (strict round trip).
    let j = p.to_json(&c);
    assert_eq!(j["model"], "qwen4_moe");
    assert_eq!(j["source"], "bf16");
    assert_eq!(j["macaq"]["pages"], 195);
    let g = QwGeom::from_manifest(&j).expect("the dims block parses");
    assert_eq!(g, QwGeom::from_config(&c));
    g.check_against_config(&c).expect("dims == config");
}

#[test]
fn qw4_every_slice_names_a_checkpoint_tensor_at_its_shape() {
    let (_, p) = plan();
    let fixture = shapes(Q4_SHAPES);
    let full_path = Path::new(Q4_DIR).join("shapes.json");
    let full = std::fs::read_to_string(&full_path).ok().map(|t| shapes(&t));
    let want = full.as_ref().unwrap_or(&fixture);
    let mut seen = 0usize;
    let mut used: BTreeSet<String> = BTreeSet::new();
    let all = p
        .dense
        .iter()
        .flat_map(|r| r.sources.iter())
        .chain(p.aliases.iter().flat_map(|a| a.sources.iter()));
    for s in all {
        used.insert(s.tensor.clone());
        if let Some(sh) = want.get(&s.tensor) {
            assert_eq!(&s.shape, sh, "{}", s.tensor);
            seen += 1;
        } else {
            assert!(full.is_none(), "{}: not in the checkpoint", s.tensor);
        }
    }
    assert!(seen > 100, "only {seen} slices checked");
    if let Some(full) = full {
        // Coverage: every tensor outside the vision tower, the PLE table (indexed) and the routed
        // experts (the MACaQ tier) is a plan source.
        let p_ple = "ple.ple_embedding.ngram_embedding.shard_";
        let missing: Vec<_> = full
            .keys()
            .filter(|k| !k.starts_with("model.visual."))
            .filter(|k| !k.contains(p_ple))
            .filter(|k| {
                !(k.starts_with("model.language_model.layers.") && k.contains(".mlp.experts."))
            })
            .filter(|k| !used.contains(*k))
            .collect();
        assert!(missing.is_empty(), "unconsumed: {missing:?}");
    }
}

#[test]
fn qw4_flashnext_plan_json_is_unchanged_and_refuses_the_bf16_constructor() {
    let c = Qwen4ExpConfig::from_config_json(FN_CONFIG).expect("FN config");
    let p = PackPlan::ep2(&c);
    assert_eq!(p.source, PackSource::Quark);
    assert!(p.macaq.is_none());
    let j = p.to_json(&c);
    assert_eq!(j["model"], "qwen4_exp");
    assert!(j.get("dims").is_none() && j.get("macaq").is_none());
    assert!(PackPlan::bf16(&c).is_err());
    // The Flash-Next MACaQ half record is MACFN3's 304 pages under the same law.
    let m = MacaqTier::new(&c);
    assert_eq!((m.payload, m.stride), (1_243_136, 304 * 4096));
}
