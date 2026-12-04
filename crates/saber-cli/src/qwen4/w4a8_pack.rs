//! Self-contained Qwen4-35B-A3B MXFP4 W4A8 TP2 packer (`saber qwen4-w4a8-pack`)
//! and DFlash2 drafter packer (`saber qwen4-dflash2-pack`).
//!
//! Target pack layout:
//! - `rank0/dense.pack`, `rank1/dense.pack`, `shared/dense.pack`:
//!   - Routed experts (128/rank), shared experts (rank0), dense mixer projections (`in_proj_qkvz`,
//!     `out_proj`, merged `self_attn.qkv`, `o_proj`), and optional `lm_head` quantized to MXFP4 W4A8
//!     using Saber's OCP/MSE quantizer (`flashnext::trunk4`).
//!   - Embeddings, HC mixers (`hc_norm`, `input_mix_weight_{down,up}`, `block_inject_weight`),
//!     PLE projections/norms/conv/hash buffers, QSA indexer (`index_qk_proj`, `{q,k}_layernorm`),
//!     routers, GDN `in_proj_ba`/conv/norm/`A_log`/`dt_bias` kept in BF16/F32/I64.
//! - `ple/ple_table.bin` + `ple/ple_index.json`:
//!   - All 128 BF16 PLE n-gram shards streamed into one 512-byte-aligned table readable natively
//!     by `saber_mem::ple_tier::PleTier`.
//! - Self-contained metadata copied from root and `tokenizer-compat/`.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{ensure, Context};
use saber_mem::pack::writer::{write_pack, PackItem};
use saber_mem::pack::{Dtype, PackReader, ShardKind, LAYOUT_RAW};
use saber_mem::ple_tier::{PleGate, PleIndex, PleSourceKind};
use saber_model::qwen4_exp::ple_hash::PleHash;
use saber_model::qwen4_exp::st::ShardSet;
use saber_model::qwen4_moe::pack_plan::{
    PackPlan, Placement, Record, Shard, Slice, SourceKind, SPIKE_LAYERS,
};
use saber_model::qwen4_moe::{LayerKind, Qwen4Dflash2Config, Qwen4MoeConfig};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::flashnext::trunk4::{quantize, Rule};
use crate::occamy::w4a8_pack::LmHeadMode;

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

fn load_config(checkpoint: &Path) -> anyhow::Result<Qwen4MoeConfig> {
    let path = checkpoint.join("config.json");
    let text = std::fs::read_to_string(&path).with_context(|| path.display().to_string())?;
    Qwen4MoeConfig::from_config_json(&text).map_err(|e| anyhow::anyhow!("{e}"))
}

fn extract_slice(source: &Slice, raw: &[u8], elem_bytes: usize) -> anyhow::Result<Vec<u8>> {
    if let Some(expert_idx) = source.expert_idx {
        ensure!(
            source.shape.len() == 3,
            "{}: expert_idx set on non-3D shape {:?}",
            source.tensor,
            source.shape
        );
        let (e_total, rows, cols) = (source.shape[0], source.shape[1], source.shape[2]);
        ensure!(
            expert_idx < e_total,
            "{}: expert {expert_idx} out of {e_total}",
            source.tensor
        );
        let plane = (rows * cols) as usize * elem_bytes;
        ensure!(
            raw.len() == e_total as usize * plane,
            "{}: {} bytes for {:?}",
            source.tensor,
            raw.len(),
            source.shape
        );
        let base = expert_idx as usize * plane;
        return Ok(raw[base..base + plane].to_vec());
    }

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
        raw.len() as u64 == source.shape.iter().product::<u64>() * elem_bytes as u64,
        "{}: {} payload bytes for {:?}",
        source.tensor,
        raw.len(),
        source.shape
    );
    let width = (source.cols.1 - source.cols.0) as usize * elem_bytes;
    let mut output = Vec::with_capacity((source.rows.1 - source.rows.0) as usize * width);
    for row in source.rows.0..source.rows.1 {
        let start = (row * columns + source.cols.0) as usize * elem_bytes;
        output.extend_from_slice(&raw[start..start + width]);
    }
    Ok(output)
}

struct TensorCache {
    name: String,
    dtype: String,
    raw: Vec<u8>,
}

const TENSOR_CACHE_SLOTS: usize = 2;

fn read_tensor_cached<'a>(
    shards: &mut ShardSet,
    cache: &'a mut Vec<TensorCache>,
    tensor: &str,
) -> anyhow::Result<(&'a str, &'a [u8])> {
    if let Some(pos) = cache.iter().position(|c| c.name == tensor) {
        let last = cache.len() - 1;
        if pos != last {
            cache.swap(pos, last);
        }
    } else {
        if cache.len() >= TENSOR_CACHE_SLOTS {
            cache.remove(0);
        }
        let (info, raw) = shards.read(tensor).map_err(|e| anyhow::anyhow!(e))?;
        cache.push(TensorCache {
            name: tensor.to_string(),
            dtype: info.dtype,
            raw,
        });
    }
    let c = cache.last().expect("populated above");
    Ok((c.dtype.as_str(), c.raw.as_slice()))
}

fn read_record_payload(
    record: &Record,
    shards: &mut ShardSet,
    cache: &mut Vec<TensorCache>,
) -> anyhow::Result<Vec<u8>> {
    let mut output = Vec::with_capacity(record.bytes as usize);
    let (want_dtype, src_elem_bytes) = match record.kind {
        SourceKind::I64 => ("I64", 8usize),
        _ => ("BF16", 2usize),
    };
    for source in &record.sources {
        let (dtype, raw) = read_tensor_cached(shards, cache, &source.tensor)?;
        ensure!(
            dtype == want_dtype,
            "{}: expected {want_dtype}, got {dtype}",
            source.tensor
        );
        let bytes = extract_slice(source, raw, src_elem_bytes)?;
        if record.kind == SourceKind::F32FromBf16 {
            output.extend(
                bytes.chunks_exact(2).flat_map(|v| {
                    (u32::from(u16::from_le_bytes([v[0], v[1]])) << 16).to_le_bytes()
                }),
            );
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
        Shard::Dim0 | Shard::ExpertSplit => ShardKind::Dim0,
        Shard::Dim1 => ShardKind::Dim1,
        Shard::Dim0Segments => ShardKind::Dim0Segments,
    }
}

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

fn is_direct_w4_record(name: &str, lm_head: LmHeadMode) -> bool {
    if name.ends_with(".gdn.in_proj_qkvz.w")
        || name.ends_with(".linear_attn.out_proj.weight")
        || name.ends_with(".self_attn.o_proj.weight")
        || name.ends_with(".mlp.shared_expert.gate_up.w")
        || name.ends_with(".mlp.shared_expert.down_proj.weight")
        || (name.contains(".expert.")
            && (name.ends_with(".gate_up.w") || name.ends_with(".down.w")))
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
    config: &Qwen4MoeConfig,
    layers_plan: &PackPlan,
    globals_plan: &PackPlan,
    shards: &mut ShardSet,
    include_ple_table: bool,
) -> anyhow::Result<usize> {
    let mut seen = HashSet::new();
    for record in layers_plan.records.iter().chain(&globals_plan.records) {
        let want_dtype = match record.kind {
            SourceKind::I64 => "I64",
            _ => "BF16",
        };
        for source in &record.sources {
            if !seen.insert(source.tensor.clone()) {
                continue;
            }
            let info = shards
                .info(&source.tensor)
                .ok_or_else(|| anyhow::anyhow!("{}: not in a complete shard", source.tensor))?;
            ensure!(
                info.dtype == want_dtype && info.shape == source.shape,
                "{}: checkpoint has {} {:?}, plan expects {want_dtype} {:?}",
                source.tensor,
                info.dtype,
                info.shape,
                source.shape
            );
        }
    }
    if include_ple_table {
        let ple_layer = config.ple.layer_indices()[0];
        let rows_per_shard = config.ple_rows_per_shard();
        let row_dim = u64::from(config.ple.row_dim());
        for shard_idx in 0..config.ple.split_parts {
            let tensor = format!(
                "model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_{shard_idx}.weight"
            );
            let info = shards
                .info(&tensor)
                .ok_or_else(|| anyhow::anyhow!("{tensor}: not in a complete shard"))?;
            ensure!(
                info.dtype == "BF16" && info.shape == [rows_per_shard, row_dim],
                "{tensor}: checkpoint has {} {:?}, expected BF16 [{rows_per_shard}, {row_dim}]",
                info.dtype,
                info.shape
            );
            seen.insert(tensor);
        }
    }
    Ok(seen.len())
}

fn estimate_member_bytes(
    config: &Qwen4MoeConfig,
    layers_plan: &PackPlan,
    globals_plan: &PackPlan,
    placement: Placement,
    lm_head: LmHeadMode,
) -> (usize, u64) {
    let mut count = 0usize;
    let mut bytes = 0u64;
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
            .filter(|&&l| config.layers[l as usize] == LayerKind::Qsa)
            .count();
        count += attn_layers * 3;
        bytes += attn_layers as u64 * w4_trio_bytes(qkv_n, h);
    }
    (count, bytes)
}

fn build_member_items(
    config: &Qwen4MoeConfig,
    layers_plan: &PackPlan,
    globals_plan: &PackPlan,
    placement: Placement,
    lm_head: LmHeadMode,
    rule: Rule,
    shards: &mut ShardSet,
) -> anyhow::Result<Vec<PackItem>> {
    let mut raw_items = Vec::new();
    let mut jobs = Vec::new();
    let mut cache: Vec<TensorCache> = Vec::with_capacity(TENSOR_CACHE_SLOTS);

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
        let payload = read_record_payload(record, shards, &mut cache)?;
        if is_direct_w4_record(&record.name, lm_head) {
            ensure!(
                record.shape.len() == 2,
                "{}: expected 2D matrix",
                record.name
            );
            jobs.push(QuantJob {
                stem: w4_stem(&record.name),
                n: record.shape[0] as usize,
                k: record.shape[1] as usize,
                shard: shard_kind(record.shard),
                bf16: payload,
            });
            if jobs.len() >= 128 {
                raw_items.extend(run_quant_jobs(std::mem::take(&mut jobs), rule)?);
            }
        } else {
            raw_items.push(PackItem {
                name: record.name.clone(),
                dtype: match record.dtype {
                    "BF16" => Dtype::BF16,
                    "F32" => Dtype::F32,
                    "I64" => Dtype::I64,
                    other => anyhow::bail!("unsupported record dtype {other}"),
                },
                shape: record.shape.clone(),
                shard_kind: shard_kind(record.shard),
                layout_id: LAYOUT_RAW,
                data: payload,
            });
        }
    }

    // Drop the 3D expert cache before merging attention QKV and running parallel quantization.
    cache.clear();

    if let Placement::Rank(rank) = placement {
        let h = u64::from(config.hidden_size);
        let q_rows = u64::from(config.q_proj_rows());
        let kv_rows = u64::from(config.kv_proj_rows());
        let q_per = q_rows / 2;
        let kv_per = kv_rows / 2;
        let qkv_n = (q_per + 2 * kv_per) as usize;
        for &layer in &layers_plan.layers {
            if config.layers[layer as usize] != LayerKind::Qsa {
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
                let (dtype, raw) = read_tensor_cached(shards, &mut cache, &tensor)?;
                ensure!(dtype == "BF16", "{tensor}: not BF16");
                let slice = Slice {
                    tensor,
                    shape: vec![total, h],
                    rows: (u64::from(rank) * per, (u64::from(rank) + 1) * per),
                    cols: (0, h),
                    expert_idx: None,
                };
                merged.extend_from_slice(&extract_slice(&slice, raw, 2)?);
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
    cache.clear();
    drop(cache);

    if !jobs.is_empty() {
        raw_items.extend(run_quant_jobs(jobs, rule)?);
    }
    Ok(raw_items)
}

fn verify_ple_hash_buffers(config: &Qwen4MoeConfig, shards: &mut ShardSet) -> anyhow::Result<()> {
    let ple_layer = config.ple.layer_indices()[0];
    let p = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding");
    let (_, mult) = shards
        .read(&format!("{p}.layer_multipliers"))
        .map_err(|e| anyhow::anyhow!(e))?;
    let (_, sizes) = shards
        .read(&format!("{p}.ngram_heads_vocab_sizes"))
        .map_err(|e| anyhow::anyhow!(e))?;
    let (_, offs) = shards
        .read(&format!("{p}.ngram_heads_offsets"))
        .map_err(|e| anyhow::anyhow!(e))?;
    let stored = PleHash::from_buffers(&config.ple, config.eos_token_id, &mult, &sizes, &offs)
        .map_err(|e| anyhow::anyhow!(e))?;
    let derived = PleHash::derive(&config.ple, config.vocab_size, config.eos_token_id, 0);
    ensure!(
        stored == derived,
        "PLE stored hash buffers disagree with PleHash::derive:\nstored={stored:?}\nderived={derived:?}"
    );
    Ok(())
}

fn write_ple_table(
    config: &Qwen4MoeConfig,
    shards: &mut ShardSet,
    out: &Path,
) -> anyhow::Result<serde_json::Value> {
    let started = std::time::Instant::now();
    let ple_dir = out.join("ple");
    std::fs::create_dir(&ple_dir)?;
    let table_path = ple_dir.join("ple_table.bin");
    let tmp_path = ple_dir.join("ple_table.bin.tmp");
    let ple_layer = config.ple.layer_indices()[0];
    let nshards = config.ple.split_parts;
    let rows_per_shard = config.ple_rows_per_shard();
    let row_dim = u64::from(config.ple.row_dim());
    let row_bytes = row_dim * 2;
    let shard_bytes = rows_per_shard * row_bytes;
    ensure!(
        shard_bytes % 512 == 0,
        "PLE shard bytes {shard_bytes} must be 512-byte aligned for O_DIRECT"
    );

    let mut writer = BufWriter::with_capacity(8 << 20, File::create(&tmp_path)?);
    let mut hasher = Sha256::new();
    let mut shard_entries = Vec::with_capacity(nshards as usize);
    let mut offset = 0u64;
    for k in 0..nshards {
        let tensor = format!(
            "model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_{k}.weight"
        );
        let (info, raw) = shards.read(&tensor).map_err(|e| anyhow::anyhow!(e))?;
        ensure!(
            info.dtype == "BF16" && raw.len() as u64 == shard_bytes,
            "{tensor}: expected {shard_bytes} BF16 bytes, got {} {}",
            info.dtype,
            raw.len()
        );
        writer.write_all(&raw)?;
        hasher.update(&raw);
        shard_entries.push(json!({
            "shard": k,
            "file": "ple_table.bin",
            "offset": offset,
        }));
        offset += shard_bytes;
        if (k + 1) % 32 == 0 || k + 1 == nshards {
            println!(
                "qwen4-w4a8-pack ple: {}/{nshards} shards ({:.2} GiB) in {:.1}s",
                k + 1,
                offset as f64 / (1u64 << 30) as f64,
                started.elapsed().as_secs_f64()
            );
        }
    }
    writer.flush()?;
    drop(writer);
    std::fs::rename(&tmp_path, &table_path)?;
    let table_sha = hex::encode(hasher.finalize());

    let index_json = json!({
        "table": {
            "rows": config.ple_padded_rows(),
            "rows_per_shard": rows_per_shard,
            "shards": nshards,
            "row_dim": row_dim,
            "rows_per_token": config.ple.ngram_heads(),
        },
        "sources": {
            "ckpt_bf16": {
                "checkpoint": ple_dir.display().to_string(),
                "row_bytes": row_bytes,
                "sha256": table_sha,
                "shards": shard_entries,
            }
        }
    });
    let index_text = serde_json::to_string_pretty(&index_json)?;
    std::fs::write(ple_dir.join("ple_index.json"), &index_text)?;
    // Verify the generated ple_index.json parses cleanly through saber_mem::ple_tier::PleIndex.
    let parsed = PleIndex::from_json(
        &index_text,
        PleSourceKind::CkptBf16,
        PleGate::Default,
        Some(&ple_dir),
    )
    .map_err(|e| anyhow::anyhow!("verifying ple_index.json: {e}"))?;
    ensure!(
        parsed.files.len() == 1 && parsed.shards.len() == nshards as usize,
        "ple_index.json unexpected files/shards count"
    );
    Ok(json!({
        "file": table_path,
        "index": ple_dir.join("ple_index.json"),
        "rows": config.ple_padded_rows(),
        "bytes": offset,
        "sha256": table_sha,
    }))
}

fn copy_metadata_files(checkpoint: &Path, out: &Path) -> anyhow::Result<Vec<String>> {
    let mut copied = Vec::new();
    let compat = checkpoint.join("tokenizer-compat");
    for &name in METADATA_FILES {
        let src = if checkpoint.join(name).is_file() {
            checkpoint.join(name)
        } else if compat.join(name).is_file() {
            compat.join(name)
        } else {
            continue;
        };
        std::fs::copy(&src, out.join(name))
            .with_context(|| format!("copying {}", src.display()))?;
        copied.push(name.to_string());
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
    skip_ple_table: bool,
) -> anyhow::Result<()> {
    ensure!(
        rule != Rule::Gptq,
        "qwen4-w4a8-pack supports --rule ocp or --rule mse"
    );
    let config = load_config(checkpoint)?;
    let layers_plan = if all_layers {
        PackPlan::all_layers(&config)
    } else {
        PackPlan::spike(&config)
    }
    .map_err(|e| anyhow::anyhow!(e))?;
    let globals_plan = PackPlan::globals(&config).map_err(|e| anyhow::anyhow!(e))?;
    let include_ple = !skip_ple_table && layers_plan.layers.iter().any(|&l| config.is_ple_layer(l));

    let mut shards = ShardSet::open(checkpoint).map_err(|e| anyhow::anyhow!(e))?;
    let checked = validate_headers(
        &config,
        &layers_plan,
        &globals_plan,
        &mut shards,
        include_ple,
    )?;
    if include_ple {
        verify_ple_hash_buffers(&config, &mut shards)?;
    }
    let mut total_bytes = 0u64;
    for placement in [Placement::Rank(0), Placement::Rank(1), Placement::Shared] {
        let (count, bytes) =
            estimate_member_bytes(&config, &layers_plan, &globals_plan, placement, lm_head);
        total_bytes += bytes;
        println!(
            "qwen4-w4a8-pack {}: {} records, {:.3} GiB",
            placement.dir(),
            count,
            bytes as f64 / (1u64 << 30) as f64
        );
    }
    let ple_bytes = if include_ple {
        config.ple_padded_rows() * u64::from(config.ple.row_dim()) * 2
    } else {
        0
    };
    println!(
        "qwen4-w4a8-pack: {} layers ({checked} source tensors verified), dense+w4 {:.3} GiB + ple {:.3} GiB = {:.3} GiB (lm_head={}, rule={rule:?})",
        layers_plan.layers.len(),
        total_bytes as f64 / (1u64 << 30) as f64,
        ple_bytes as f64 / (1u64 << 30) as f64,
        (total_bytes + ple_bytes) as f64 / (1u64 << 30) as f64,
        lm_head.as_str(),
    );
    if dry_run {
        println!("qwen4-w4a8-pack: dry run; no files written");
        return Ok(());
    }

    ensure!(
        !out.exists(),
        "{}: output exists; refusing to overwrite",
        out.display()
    );
    let plan_json = serde_json::to_vec_pretty(&json!({
        "model": "qwen4_moe",
        "source": checkpoint,
        "layers": layers_plan.layers,
        "layout": {
            "tp": 2,
            "ep": 2,
            "routed_experts_per_rank": 128,
            "shared_expert": "rank0 W4A8",
            "hc": {"count": config.hc.count, "lowrank": config.hc.lowrank, "dtype": "BF16"},
            "qsa_indexer": "shared BF16",
            "ple_table": include_ple,
        },
        "quantization": "MXFP4_W4A8",
        "rule": format!("{rule:?}"),
        "lm_head": lm_head.as_str(),
        "merged_attn_qkv": true,
    }))?;
    let plan_hash: [u8; 32] = Sha256::digest(&plan_json).into();
    let tier_id: [u8; 32] = Sha256::new()
        .chain_update(b"qwen4-mxfp4-w4a8")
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
            "qwen4-w4a8-pack: verified {} ({count} records, {:.3} GiB) in {:.1}s",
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

    let ple_meta = if include_ple {
        Some(write_ple_table(&config, &mut shards, out)?)
    } else {
        None
    };

    let copied = copy_metadata_files(checkpoint, out)?;
    std::fs::write(out.join("plan.json"), &plan_json)?;
    std::fs::write(
        out.join("manifest.json"),
        serde_json::to_vec_pretty(&json!({
            "model": "qwen4_moe",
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
            "ple": ple_meta,
        }))?,
    )?;
    println!("qwen4-w4a8-pack: complete -> {}", out.display());
    Ok(())
}

/// Build a self-contained BF16 Saber pack from `RadixArk/Qwen4-35B-A3B-Dflash2`.
pub fn run_dflash2(checkpoint: &Path, out: &Path, dry_run: bool) -> anyhow::Result<()> {
    let cfg_path = checkpoint.join("config.json");
    let cfg_text =
        std::fs::read_to_string(&cfg_path).with_context(|| cfg_path.display().to_string())?;
    let cfg = Qwen4Dflash2Config::from_config_json(&cfg_text).map_err(|e| anyhow::anyhow!(e))?;
    let st = crate::occamy::mtp::MtpFile::open(&checkpoint.join("model.safetensors"))?;

    let h = u64::from(cfg.hidden_size);
    let inter = u64::from(cfg.intermediate_size);
    let q_dim = u64::from(cfg.num_attention_heads * cfg.head_dim);
    let kv_dim = u64::from(cfg.num_key_value_heads * cfg.head_dim);
    let hd = u64::from(cfg.head_dim);
    let fc_in = u64::from(cfg.fc_in_dim());
    let rank = u64::from(cfg.selector_rank);
    let vocab = u64::from(cfg.draft_vocab_size);
    let conv_k = u64::from(cfg.conv_kernel_size);
    let conv_proj = (h / u64::from(cfg.conv_group_size)) * conv_k * conv_k;

    let mut expected: Vec<(String, Vec<u64>)> = vec![
        ("fc.weight".into(), vec![h, fc_in]),
        ("hidden_norm.weight".into(), vec![h]),
        ("norm.weight".into(), vec![h]),
        (
            "candidate_selector.hidden_projection.weight".into(),
            vec![rank, h],
        ),
        (
            "candidate_selector.predecessor_codebook".into(),
            vec![vocab, rank],
        ),
        (
            "candidate_selector.successor_codebook".into(),
            vec![vocab, rank],
        ),
    ];
    for l in 0..cfg.num_hidden_layers {
        let p = format!("layers.{l}");
        expected.extend([
            (format!("{p}.input_layernorm.weight"), vec![h]),
            (format!("{p}.post_attention_layernorm.weight"), vec![h]),
            (format!("{p}.self_attn.q_proj.weight"), vec![q_dim, h]),
            (format!("{p}.self_attn.k_proj.weight"), vec![kv_dim, h]),
            (format!("{p}.self_attn.v_proj.weight"), vec![kv_dim, h]),
            (format!("{p}.self_attn.o_proj.weight"), vec![h, q_dim]),
            (format!("{p}.self_attn.q_norm.weight"), vec![hd]),
            (format!("{p}.self_attn.k_norm.weight"), vec![hd]),
            (format!("{p}.mlp.gate_proj.weight"), vec![inter, h]),
            (format!("{p}.mlp.up_proj.weight"), vec![inter, h]),
            (format!("{p}.mlp.down_proj.weight"), vec![h, inter]),
            (
                format!("{p}.attention_conv.base_kernel"),
                vec![conv_k, conv_k, h],
            ),
            (
                format!("{p}.attention_conv.kernel_projection.weight"),
                vec![conv_proj, h],
            ),
            (format!("{p}.mlp_conv.base_kernel"), vec![conv_k, conv_k, h]),
            (
                format!("{p}.mlp_conv.kernel_projection.weight"),
                vec![conv_proj, h],
            ),
        ]);
    }
    let mut total_bytes = 0u64;
    for (name, shape) in &expected {
        let _ = st.whole(name, shape)?;
        total_bytes += shape.iter().product::<u64>() * 2;
    }
    println!(
        "qwen4-dflash2-pack: {} tensors verified ({} layers, block_size={}, taps={:?}), {:.2} MiB BF16",
        expected.len(),
        cfg.num_hidden_layers,
        cfg.block_size,
        cfg.target_layer_ids,
        total_bytes as f64 / (1u64 << 20) as f64,
    );
    if dry_run {
        println!("qwen4-dflash2-pack: dry run; no files written");
        return Ok(());
    }
    ensure!(
        !out.exists(),
        "{}: output exists; refusing to overwrite",
        out.display()
    );

    let mut items = Vec::new();
    for (name, shape) in [
        ("fc.weight", vec![h, fc_in]),
        ("hidden_norm.weight", vec![h]),
        ("norm.weight", vec![h]),
        ("candidate_selector.hidden_projection.weight", vec![rank, h]),
        ("candidate_selector.predecessor_codebook", vec![vocab, rank]),
        ("candidate_selector.successor_codebook", vec![vocab, rank]),
    ] {
        items.push(PackItem {
            name: name.into(),
            dtype: Dtype::BF16,
            shape: shape.clone(),
            shard_kind: ShardKind::Replicated,
            layout_id: LAYOUT_RAW,
            data: st.whole(name, &shape)?,
        });
    }
    for l in 0..cfg.num_hidden_layers {
        let p = format!("layers.{l}");
        let mut qkv = st.whole(&format!("{p}.self_attn.q_proj.weight"), &[q_dim, h])?;
        qkv.extend_from_slice(&st.whole(&format!("{p}.self_attn.k_proj.weight"), &[kv_dim, h])?);
        qkv.extend_from_slice(&st.whole(&format!("{p}.self_attn.v_proj.weight"), &[kv_dim, h])?);
        items.push(PackItem {
            name: format!("{p}.self_attn.qkv.w"),
            dtype: Dtype::BF16,
            shape: vec![q_dim + 2 * kv_dim, h],
            shard_kind: ShardKind::Replicated,
            layout_id: LAYOUT_RAW,
            data: qkv,
        });
        let mut gu = st.whole(&format!("{p}.mlp.gate_proj.weight"), &[inter, h])?;
        gu.extend_from_slice(&st.whole(&format!("{p}.mlp.up_proj.weight"), &[inter, h])?);
        items.push(PackItem {
            name: format!("{p}.mlp.gate_up.w"),
            dtype: Dtype::BF16,
            shape: vec![2 * inter, h],
            shard_kind: ShardKind::Replicated,
            layout_id: LAYOUT_RAW,
            data: gu,
        });
        for (name, shape) in [
            (format!("{p}.input_layernorm.weight"), vec![h]),
            (format!("{p}.post_attention_layernorm.weight"), vec![h]),
            (format!("{p}.self_attn.o_proj.weight"), vec![h, q_dim]),
            (format!("{p}.self_attn.q_norm.weight"), vec![hd]),
            (format!("{p}.self_attn.k_norm.weight"), vec![hd]),
            (format!("{p}.mlp.down_proj.weight"), vec![h, inter]),
            (
                format!("{p}.attention_conv.base_kernel"),
                vec![conv_k, conv_k, h],
            ),
            (
                format!("{p}.attention_conv.kernel_projection.weight"),
                vec![conv_proj, h],
            ),
            (format!("{p}.mlp_conv.base_kernel"), vec![conv_k, conv_k, h]),
            (
                format!("{p}.mlp_conv.kernel_projection.weight"),
                vec![conv_proj, h],
            ),
        ] {
            let data = st.whole(&name, &shape)?;
            items.push(PackItem {
                name,
                dtype: Dtype::BF16,
                shape,
                shard_kind: ShardKind::Replicated,
                layout_id: LAYOUT_RAW,
                data,
            });
        }
    }

    let plan_json = serde_json::to_vec_pretty(&json!({
        "model": "qwen4_dflash2",
        "source": checkpoint,
        "num_hidden_layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "block_size": cfg.block_size,
        "target_layer_ids": cfg.target_layer_ids,
        "selector_rank": cfg.selector_rank,
        "selector_top_k": cfg.selector_top_k,
        "dtype": "BF16",
    }))?;
    let plan_hash: [u8; 32] = Sha256::digest(&plan_json).into();
    let tier_id: [u8; 32] = Sha256::new()
        .chain_update(b"qwen4-dflash2-bf16")
        .chain_update([0])
        .chain_update(&plan_json)
        .finalize()
        .into();

    std::fs::create_dir_all(out)?;
    let pack_path = out.join("dflash2.pack");
    let tmp_path = out.join("dflash2.pack.tmp");
    let count = items.len();
    let bytes = write_pack(&tmp_path, 1, 0, plan_hash, tier_id, &items)?;
    drop(items);
    std::fs::rename(&tmp_path, &pack_path)?;
    let reader = PackReader::open(&pack_path)?;
    ensure!(
        reader.records().len() == count,
        "dflash2 pack record count mismatch"
    );
    reader.verify_all()?;

    std::fs::copy(&cfg_path, out.join("config.json"))?;
    std::fs::write(out.join("plan.json"), &plan_json)?;
    std::fs::write(
        out.join("manifest.json"),
        serde_json::to_vec_pretty(&json!({
            "model": "qwen4_dflash2",
            "source": checkpoint,
            "pack": pack_path,
            "records": count,
            "bytes": bytes,
            "plan_sha256": hex::encode(plan_hash),
            "tier_id": hex::encode(tier_id),
        }))?,
    )?;
    println!(
        "qwen4-dflash2-pack: verified {} ({count} records, {:.2} MiB) -> {}",
        pack_path.display(),
        bytes as f64 / (1u64 << 20) as f64,
        out.display()
    );
    Ok(())
}
