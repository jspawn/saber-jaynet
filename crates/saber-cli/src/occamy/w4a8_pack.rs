//! Self-contained Occamy MXFP4 W4A8 TP2 packer (`saber occamy-w4a8-pack`).
//!
//! Quantizes routed experts, shared experts, dense mixer projections (`in_proj_qkvz`,
//! `out_proj`, merged `qkv`, `o_proj`), and optionally `lm_head` directly from the BF16
//! safetensors checkpoint using Saber's OCP/MSE MXFP4 quantizer (`flashnext::trunk4`),
//! while keeping embeddings, norms, routers, GDN `in_proj_ba`/conv/`A_log`/`dt_bias`, and
//! metadata in BF16/F32. Copies tokenizer/config/template files so the output pack is
//! completely self-contained and the 66 GiB BF16 checkpoint can be deleted after packing.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{ensure, Context};
use saber_mem::pack::writer::{write_pack, PackItem};
use saber_mem::pack::{Dtype, PackReader, ShardKind, LAYOUT_RAW};
use saber_model::qwen3_5_moe::pack_plan::{
    PackPlan, Placement, Record, Shard, Slice, SourceKind, SPIKE_LAYERS,
};
use saber_model::qwen3_5_moe::{LayerKind, Qwen35MoeConfig};
use saber_model::qwen4_exp::st::ShardSet;
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::flashnext::trunk4::{quantize, Rule};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LmHeadMode {
    W4,
    Bf16,
}

impl std::str::FromStr for LmHeadMode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "w4" | "mxfp4" => Ok(Self::W4),
            "bf16" => Ok(Self::Bf16),
            _ => anyhow::bail!("--lm-head must be w4 or bf16, got {s}"),
        }
    }
}

impl LmHeadMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::W4 => "w4",
            Self::Bf16 => "bf16",
        }
    }
}

const METADATA_FILES: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
];

fn load_config(checkpoint: &Path) -> anyhow::Result<Qwen35MoeConfig> {
    let path = checkpoint.join("config.json");
    let text = std::fs::read_to_string(&path).with_context(|| path.display().to_string())?;
    Qwen35MoeConfig::from_config_json(&text).map_err(|error| anyhow::anyhow!("{error}"))
}

fn extract_bf16(source: &Slice, raw: &[u8]) -> anyhow::Result<Vec<u8>> {
    let columns = source.shape[1..].iter().product::<u64>().max(1);
    ensure!(
        source.rows.0 <= source.rows.1
            && source.rows.1 <= source.shape[0]
            && source.cols.0 <= source.cols.1
            && source.cols.1 <= columns,
        "{}: invalid slice {:?} / {:?} for {:?}",
        source.tensor,
        source.rows,
        source.cols,
        source.shape
    );
    ensure!(
        raw.len() as u64 == source.shape.iter().product::<u64>() * 2,
        "{}: {} payload bytes for {:?}",
        source.tensor,
        raw.len(),
        source.shape
    );
    let width = (source.cols.1 - source.cols.0) as usize * 2;
    let mut output = Vec::with_capacity((source.rows.1 - source.rows.0) as usize * width);
    for row in source.rows.0..source.rows.1 {
        let start = (row * columns + source.cols.0) as usize * 2;
        output.extend_from_slice(&raw[start..start + width]);
    }
    Ok(output)
}

fn read_record_payload(record: &Record, shards: &mut ShardSet) -> anyhow::Result<Vec<u8>> {
    let mut output = Vec::with_capacity(record.bytes as usize);
    for source in &record.sources {
        let (info, raw) = shards
            .read(&source.tensor)
            .map_err(|error| anyhow::anyhow!(error))?;
        ensure!(info.dtype == "BF16", "{}: not BF16", source.tensor);
        let bytes = extract_bf16(source, &raw)?;
        if record.kind == SourceKind::F32FromBf16 {
            output.extend(bytes.chunks_exact(2).flat_map(|v| {
                (u32::from(u16::from_le_bytes([v[0], v[1]])) << 16).to_le_bytes()
            }));
        } else {
            output.extend_from_slice(&bytes);
        }
    }
    ensure!(
        output.len() as u64 == record.bytes,
        "{}: produced {} bytes, expected {}",
        record.name,
        output.len(),
        record.bytes
    );
    Ok(output)
}

fn shard_kind(shard: Shard) -> ShardKind {
    match shard {
        Shard::Replicated => ShardKind::Replicated,
        Shard::Dim0 => ShardKind::Dim0,
        Shard::Dim1 => ShardKind::Dim1,
        Shard::Dim0Segments => ShardKind::Dim0Segments,
    }
}

/// Base stem for a W4A8 trio (`{stem}.w4.{w,ws,wref}`).
fn w4_stem(record_name: &str) -> String {
    record_name
        .strip_suffix(".weight")
        .or_else(|| record_name.strip_suffix(".w"))
        .unwrap_or(record_name)
        .to_string()
}

fn w4_trio_items(
    stem: &str,
    n: usize,
    k: usize,
    shard: ShardKind,
    bf16_bytes: &[u8],
    rule: Rule,
) -> anyhow::Result<[PackItem; 3]> {
    let [w, ws, wref] = quantize(bf16_bytes, n, k, rule)?;
    Ok([
        PackItem {
            name: format!("{stem}.w4.w"),
            dtype: Dtype::U8,
            shape: vec![n as u64, (k / 2) as u64],
            shard_kind: shard,
            layout_id: LAYOUT_RAW,
            data: w,
        },
        PackItem {
            name: format!("{stem}.w4.ws"),
            dtype: Dtype::E8M0,
            shape: vec![(k / 32) as u64, n as u64],
            shard_kind: shard,
            layout_id: LAYOUT_RAW,
            data: ws,
        },
        PackItem {
            name: format!("{stem}.w4.wref"),
            dtype: Dtype::E8M0,
            shape: vec![n as u64],
            shard_kind: shard,
            layout_id: LAYOUT_RAW,
            data: wref,
        },
    ])
}

#[must_use]
fn w4_trio_bytes(n: u64, k: u64) -> u64 {
    n * (k / 2) + (k / 32) * n + n
}

/// Whether a rank/shared record from `PackPlan` should be quantized to MXFP4 W4A8
/// (excluding attention `q/k/v_proj`, which are merged separately into `self_attn.qkv.w4`).
fn is_direct_w4_record(name: &str, lm_head: LmHeadMode) -> bool {
    if name.ends_with(".gdn.in_proj_qkvz.w")
        || name.ends_with(".linear_attn.out_proj.weight")
        || name.ends_with(".self_attn.o_proj.weight")
        || name.ends_with(".mlp.shared_expert.gate_up.w")
        || name.ends_with(".mlp.shared_expert.down_proj.weight")
        || (name.contains(".expert.") && name.ends_with(".gate_up.w"))
        || (name.contains(".mlp.experts.") && name.ends_with(".down_proj.weight"))
    {
        return true;
    }
    name == "lm_head.weight" && lm_head == LmHeadMode::W4
}

fn is_merged_attn_qkv_part(name: &str) -> bool {
    name.contains(".self_attn.")
        && (name.ends_with(".q_proj.weight")
            || name.ends_with(".k_proj.weight")
            || name.ends_with(".v_proj.weight"))
}

struct QuantJob {
    stem: String,
    n: usize,
    k: usize,
    shard: ShardKind,
    bf16: Vec<u8>,
}

fn run_quant_jobs(jobs: Vec<QuantJob>, rule: Rule) -> anyhow::Result<Vec<PackItem>> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .min(jobs.len());
    let chunk_size = jobs.len().div_ceil(threads);
    std::thread::scope(|scope| -> anyhow::Result<Vec<PackItem>> {
        let mut handles = Vec::with_capacity(threads);
        for chunk in jobs.chunks(chunk_size) {
            handles.push(scope.spawn(move || -> anyhow::Result<Vec<PackItem>> {
                let mut out = Vec::with_capacity(chunk.len() * 3);
                for job in chunk {
                    out.extend(w4_trio_items(
                        &job.stem, job.n, job.k, job.shard, &job.bf16, rule,
                    )?);
                }
                Ok(out)
            }));
        }
        let mut items = Vec::with_capacity(jobs.len() * 3);
        for handle in handles {
            let chunk_items = handle
                .join()
                .map_err(|_| anyhow::anyhow!("quantization worker panicked"))??;
            items.extend(chunk_items);
        }
        Ok(items)
    })
}

fn validate_headers(
    layers_plan: &PackPlan,
    globals_plan: &PackPlan,
    shards: &mut ShardSet,
) -> anyhow::Result<usize> {
    let mut seen = HashSet::new();
    for record in layers_plan.records.iter().chain(&globals_plan.records) {
        for source in &record.sources {
            if !seen.insert(source.tensor.as_str()) {
                continue;
            }
            let info = shards
                .info(&source.tensor)
                .ok_or_else(|| anyhow::anyhow!("{}: not in a complete shard", source.tensor))?;
            ensure!(
                info.dtype == "BF16" && info.shape == source.shape,
                "{}: checkpoint has {} {:?}, plan expects BF16 {:?}",
                source.tensor,
                info.dtype,
                info.shape,
                source.shape
            );
        }
    }
    Ok(seen.len())
}

fn estimate_member_bytes(
    config: &Qwen35MoeConfig,
    layers_plan: &PackPlan,
    globals_plan: &PackPlan,
    placement: Placement,
    lm_head: LmHeadMode,
) -> (usize, u64) {
    let mut count = 0usize;
    let mut bytes = 0u64;
    for record in layers_plan.records.iter().chain(&globals_plan.records) {
        // Shared expert moves into Rank(0) so Rank 1 never loads or stores unused copies.
        let is_shared_expert = record.name.contains(".mlp.shared_expert.");
        let effective = if is_shared_expert {
            Placement::Rank(0)
        } else {
            record.placement
        };
        if effective != placement {
            continue;
        }
        if is_merged_attn_qkv_part(&record.name) {
            continue;
        }
        if is_direct_w4_record(&record.name, lm_head) {
            count += 3;
            bytes += w4_trio_bytes(record.shape[0], record.shape[1]);
        } else {
            count += 1;
            bytes += record.bytes;
        }
    }
    if let Placement::Rank(_) = placement {
        let qkv_n = u64::from(config.q_proj_rows() / 2 + config.kv_proj_rows());
        let h = u64::from(config.hidden_size);
        let attn_layers = layers_plan
            .layers
            .iter()
            .filter(|&&l| config.layers[l as usize] == LayerKind::FullAttention)
            .count();
        count += attn_layers * 3;
        bytes += attn_layers as u64 * w4_trio_bytes(qkv_n, h);
    }
    (count, bytes)
}

fn build_member_items(
    config: &Qwen35MoeConfig,
    layers_plan: &PackPlan,
    globals_plan: &PackPlan,
    placement: Placement,
    lm_head: LmHeadMode,
    rule: Rule,
    shards: &mut ShardSet,
) -> anyhow::Result<Vec<PackItem>> {
    let mut raw_items = Vec::new();
    let mut jobs = Vec::new();

    for record in layers_plan.records.iter().chain(&globals_plan.records) {
        let is_shared_expert = record.name.contains(".mlp.shared_expert.");
        let effective = if is_shared_expert {
            Placement::Rank(0)
        } else {
            record.placement
        };
        if effective != placement {
            continue;
        }
        if is_merged_attn_qkv_part(&record.name) {
            continue;
        }
        let bf16 = read_record_payload(record, shards)?;
        if is_direct_w4_record(&record.name, lm_head) {
            ensure!(record.shape.len() == 2, "{}: expected 2D matrix", record.name);
            jobs.push(QuantJob {
                stem: w4_stem(&record.name),
                n: record.shape[0] as usize,
                k: record.shape[1] as usize,
                shard: shard_kind(record.shard),
                bf16,
            });
        } else {
            raw_items.push(PackItem {
                name: record.name.clone(),
                dtype: match record.dtype {
                    "BF16" => Dtype::BF16,
                    "F32" => Dtype::F32,
                    other => anyhow::bail!("unsupported record dtype {other}"),
                },
                shape: record.shape.clone(),
                shard_kind: shard_kind(record.shard),
                layout_id: LAYOUT_RAW,
                data: bf16,
            });
        }
    }

    // Merge attention q_proj + k_proj + v_proj into one contiguous [QKV, H] W4A8 matrix per rank.
    if let Placement::Rank(rank) = placement {
        let h = u64::from(config.hidden_size);
        let q_rows = u64::from(config.q_proj_rows());
        let kv_rows = u64::from(config.kv_proj_rows());
        let q_per = q_rows / 2;
        let kv_per = kv_rows / 2;
        let qkv_n = (q_per + 2 * kv_per) as usize;
        for &layer in &layers_plan.layers {
            if config.layers[layer as usize] != LayerKind::FullAttention {
                continue;
            }
            let prefix = format!("model.language_model.layers.{layer}.self_attn");
            let mut merged = Vec::with_capacity(qkv_n * h as usize * 2);
            for (proj, total, per) in [
                ("q_proj", q_rows, q_per),
                ("k_proj", kv_rows, kv_per),
                ("v_proj", kv_rows, kv_per),
            ] {
                let tensor = format!("{prefix}.{proj}.weight");
                let (info, raw) = shards
                    .read(&tensor)
                    .map_err(|error| anyhow::anyhow!(error))?;
                ensure!(info.dtype == "BF16", "{tensor}: not BF16");
                let slice = Slice {
                    tensor,
                    shape: vec![total, h],
                    rows: (u64::from(rank) * per, (u64::from(rank) + 1) * per),
                    cols: (0, h),
                };
                merged.extend_from_slice(&extract_bf16(&slice, &raw)?);
            }
            jobs.push(QuantJob {
                stem: format!("layer.{layer}.self_attn.qkv"),
                n: qkv_n,
                k: h as usize,
                shard: ShardKind::Dim0Segments,
                bf16: merged,
            });
        }
    }

    let quant_items = run_quant_jobs(jobs, rule)?;
    raw_items.extend(quant_items);
    Ok(raw_items)
}

fn copy_metadata_files(checkpoint: &Path, out: &Path) -> anyhow::Result<Vec<String>> {
    let mut copied = Vec::new();
    for &name in METADATA_FILES {
        let src = checkpoint.join(name);
        if src.is_file() {
            std::fs::copy(&src, out.join(name))
                .with_context(|| format!("copying {}", src.display()))?;
            copied.push(name.to_string());
        }
    }
    Ok(copied)
}

pub fn run(
    checkpoint: &Path,
    out: &Path,
    dry_run: bool,
    all_layers: bool,
    lm_head: LmHeadMode,
    rule: Rule,
) -> anyhow::Result<()> {
    ensure!(
        rule != Rule::Gptq,
        "occamy-w4a8-pack supports --rule ocp or --rule mse"
    );
    let config = load_config(checkpoint)?;
    let layers_plan = if all_layers {
        PackPlan::all_layers(&config)
    } else {
        PackPlan::spike(&config)
    }
    .map_err(|error| anyhow::anyhow!(error))?;
    let globals_plan = PackPlan::globals(&config).map_err(|error| anyhow::anyhow!(error))?;

    let mut shards = ShardSet::open(checkpoint).map_err(|error| anyhow::anyhow!(error))?;
    let checked = validate_headers(&layers_plan, &globals_plan, &mut shards)?;
    let mut total_bytes = 0u64;
    for placement in [Placement::Rank(0), Placement::Rank(1), Placement::Shared] {
        let (count, bytes) =
            estimate_member_bytes(&config, &layers_plan, &globals_plan, placement, lm_head);
        total_bytes += bytes;
        println!(
            "occamy-w4a8-pack {}: {} records, {:.3} GiB",
            placement.dir(),
            count,
            bytes as f64 / (1u64 << 30) as f64
        );
    }
    println!(
        "occamy-w4a8-pack: {} layers ({checked} source tensors verified), total {:.3} GiB (lm_head={}, rule={rule:?})",
        layers_plan.layers.len(),
        total_bytes as f64 / (1u64 << 30) as f64,
        lm_head.as_str(),
    );
    if dry_run {
        println!("occamy-w4a8-pack: dry run; no files written");
        return Ok(());
    }

    ensure!(
        !out.exists(),
        "{}: output exists; refusing to overwrite",
        out.display()
    );
    let plan_json = serde_json::to_vec_pretty(&json!({
        "model": "qwen3_5_moe",
        "source": checkpoint,
        "layers": layers_plan.layers,
        "layout": {"tp": 2, "ep": 2, "routed_experts_per_rank": 128, "shared_expert": "rank0 W4A8"},
        "quantization": "MXFP4_W4A8",
        "rule": format!("{rule:?}"),
        "lm_head": lm_head.as_str(),
        "merged_attn_qkv": true,
    }))?;
    let plan_hash: [u8; 32] = Sha256::digest(&plan_json).into();
    let tier_id: [u8; 32] = Sha256::new()
        .chain_update(b"occamy-mxfp4-w4a8")
        .chain_update([0])
        .chain_update(&plan_json)
        .finalize()
        .into();

    std::fs::create_dir_all(out)?;
    let mut members = Vec::new();
    for placement in [Placement::Rank(0), Placement::Rank(1), Placement::Shared] {
        let started = std::time::Instant::now();
        let directory = out.join(placement.dir());
        std::fs::create_dir(&directory)?;
        let path = directory.join("dense.pack");
        let temporary = directory.join("dense.pack.tmp");
        let items = build_member_items(
            &config,
            &layers_plan,
            &globals_plan,
            placement,
            lm_head,
            rule,
            &mut shards,
        )?;
        let count = items.len();
        let bytes = write_pack(&temporary, 2, 0, plan_hash, tier_id, &items)?;
        drop(items);
        std::fs::rename(&temporary, &path)?;
        let reader = PackReader::open(&path)?;
        ensure!(
            reader.records().len() == count,
            "{}: record count mismatch",
            path.display()
        );
        reader.verify_all()?;
        println!(
            "occamy-w4a8-pack: verified {} ({count} records, {:.3} GiB) in {:.1}s",
            path.display(),
            bytes as f64 / (1u64 << 30) as f64,
            started.elapsed().as_secs_f64()
        );
        members.push(json!({
            "placement": placement.dir(),
            "file": path,
            "records": count,
            "bytes": bytes,
        }));
    }

    let copied = copy_metadata_files(checkpoint, out)?;
    std::fs::write(out.join("plan.json"), &plan_json)?;
    std::fs::write(
        out.join("manifest.json"),
        serde_json::to_vec_pretty(&json!({
            "model": "qwen3_5_moe",
            "source": checkpoint,
            "layers": layers_plan.layers,
            "spike": layers_plan.layers == SPIKE_LAYERS,
            "tp": 2,
            "ep": 2,
            "quantization": "MXFP4_W4A8",
            "rule": format!("{rule:?}"),
            "lm_head_w4": lm_head == LmHeadMode::W4,
            "self_contained": true,
            "metadata_files": copied,
            "plan_sha256": hex::encode(plan_hash),
            "tier_id": hex::encode(tier_id),
            "members": members,
        }))?,
    )?;
    println!("occamy-w4a8-pack: complete -> {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w4_stem_strips_weight_or_w_suffix() {
        assert_eq!(w4_stem("layer.0.expert.5.gate_up.w"), "layer.0.expert.5.gate_up");
        assert_eq!(
            w4_stem("model.language_model.layers.0.mlp.experts.5.down_proj.weight"),
            "model.language_model.layers.0.mlp.experts.5.down_proj"
        );
        assert_eq!(w4_stem("lm_head.weight"), "lm_head");
    }

    #[test]
    fn direct_w4_classification_keeps_sensitive_tensors_bf16() {
        assert!(is_direct_w4_record("layer.0.gdn.in_proj_qkvz.w", LmHeadMode::W4));
        assert!(is_direct_w4_record("layer.0.expert.0.gate_up.w", LmHeadMode::W4));
        assert!(is_direct_w4_record("layer.0.mlp.shared_expert.gate_up.w", LmHeadMode::W4));
        assert!(is_direct_w4_record("lm_head.weight", LmHeadMode::W4));
        assert!(!is_direct_w4_record("lm_head.weight", LmHeadMode::Bf16));
        assert!(!is_direct_w4_record("layer.0.gdn.in_proj_ba.w", LmHeadMode::W4));
        assert!(!is_direct_w4_record("model.language_model.embed_tokens.weight", LmHeadMode::W4));
        assert!(!is_direct_w4_record("model.language_model.layers.0.mlp.gate.weight", LmHeadMode::W4));
        assert!(is_merged_attn_qkv_part("model.language_model.layers.3.self_attn.q_proj.weight"));
    }

    #[test]
    fn parallel_quant_jobs_produce_valid_mxfp4_trios() {
        let n = 32usize;
        let k = 64usize;
        let mut bf16 = Vec::with_capacity(n * k * 2);
        for i in 0..n * k {
            let val = ((i % 17) as f32 - 8.0) * 0.125;
            bf16.extend_from_slice(&((val.to_bits() >> 16) as u16).to_le_bytes());
        }
        let jobs = vec![
            QuantJob {
                stem: "test.a".into(),
                n,
                k,
                shard: ShardKind::Dim0,
                bf16: bf16.clone(),
            },
            QuantJob {
                stem: "test.b".into(),
                n,
                k,
                shard: ShardKind::Dim1,
                bf16,
            },
        ];
        let items = run_quant_jobs(jobs, Rule::Mse).unwrap();
        assert_eq!(items.len(), 6);
        assert_eq!(items[0].name, "test.a.w4.w");
        assert_eq!(items[0].data.len(), n * k / 2);
        assert_eq!(items[1].name, "test.a.w4.ws");
        assert_eq!(items[1].data.len(), (k / 32) * n);
        assert_eq!(items[2].name, "test.a.w4.wref");
        assert_eq!(items[2].data.len(), n);
        assert_eq!(items[3].name, "test.b.w4.w");
        assert_eq!(items[0].data, items[3].data);
    }
}
