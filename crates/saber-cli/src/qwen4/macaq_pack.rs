//! Qwen4-35B-A3B (`qwen4_moe`) MACaQ W4A8-iu8 packer (`saber qwen4-macaq-pack`) and live
//! GPU numerical parity self-test (`saber qwen4-macaq-selftest`).
//!
//! Pack layout (`manifest.json` carries `"quant": "macaq_iu8/1"`, auto-detected by `qwen4::exec`
//! from `layer.0.moe.had_t_gu`):
//! - Dense projections (`in_proj_qkvz`, `out_proj`, `self_attn.qkv`, `o_proj`):
//!   `i4_row_frag` (W4, `N*K/2` B) or `i8_row_frag` (W8, `N*K` B) + `ws` (`F32`, `[N]`), plus
//!   per-site activation transforms `layer.{l}.had_t_in`, `layer.{l}.had_t_out` (GDN),
//!   `layer.{l}.had_t_o` (QSA).
//! - MoE experts (128 routed/rank + shared on rank 0, `H=2048, inter=512`):
//!   `layer.{l}.moe.had_t_gu` (`F32`, `[2048]`), GateUp `i4_row_frag` + `ws`, Down `i4_row_frag`
//!   + `ws` + `tdn` (`F32`, `[512]`).
//! - `lm_head.weight` stays **BF16** (`Dim0` `[124160, 2048]` per rank) for zero head quant error.
//! - Non-quantized records (embeddings, HC, PLE, QSA indexer, routers, GDN norms/conv/ba/A_log/
//!   dt_bias) come from the BF16 checkpoint, with optional `--nari-override <dir>` tensor overrides
//!   for Phase-4 masked-KL refinement without changing the packer.

#![allow(clippy::too_many_arguments)]

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use std::sync::Arc;

use anyhow::{ensure, Context};
use saber_exec::{ArgBindings, LaunchCounters, LaunchCtx, Launcher, LoadCounters, PluginSet};
use saber_hip::{DevicePtr, HipThread, StreamFlags};
use saber_kernels::abi::{self, SigArg};
use saber_kernels::moe;
use saber_kernels::occamy;
use saber_kernels::qwen4 as q4k;
use saber_kernels::rules::{ArgValue, LaunchDescriptor, Shape as BindingShape, Slot};
use saber_mem::pack::writer::{write_pack, PackItem};
use saber_mem::pack::{Dtype, LayoutId, PackReader, ShardKind, LAYOUT_RAW};
use saber_model::qwen4_exp::st::ShardSet;
use saber_model::qwen4_moe::pack_plan::{
    PackPlan, Placement, Record, Shard, Slice, SourceKind,
};
use saber_model::qwen4_moe::{LayerKind, Qwen4MoeConfig};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::exec::{H, HD, INTERMEDIATE, LOCAL_EXPERTS, NQ, QKV, Z};

const LAYOUT_I4_ROW_FRAG: u32 = LayoutId::I4RowFrag as u32;
const LAYOUT_I8_ROW_FRAG: u32 = LayoutId::I8RowFrag as u32;
const HAD32_INV: f32 = f32::from_bits(0x3E35_04F3); // exact 0x1.6a09e6p-3f from macaq_had.h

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

// --------------------------------------------------------------------------- fragment packing & math

#[inline]
pub fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let round = 0x7fffu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// Exact Sylvester block-32 Hadamard transform matching `macaq_had.h` (`* 1/sqrt(32)` last).
pub fn hadamard32_f32(v: &mut [f32]) {
    assert_eq!(v.len() % 32, 0);
    for blk in v.chunks_exact_mut(32) {
        let mut s = 1usize;
        while s < 32 {
            let mut i = 0usize;
            while i < 32 {
                for j in 0..s {
                    let lo = blk[i + j];
                    let hi = blk[i + j + s];
                    blk[i + j] = lo + hi;
                    blk[i + j + s] = lo - hi;
                }
                i += 2 * s;
            }
            s <<= 1;
        }
        for x in blk.iter_mut() {
            *x *= HAD32_INV;
        }
    }
}

/// Pack row-major signed int4 codes (`[-8, 7]` stored as `i8`) `[n, k]` into Saber layout 17
/// (`i4_row_frag`, 128 B per `(nt, kk)` 16x16 fragment).
pub fn pack_i4_row_frag(codes: &[i8], n: usize, k: usize) -> anyhow::Result<Vec<u8>> {
    ensure!(
        n % 16 == 0 && k % 16 == 0 && codes.len() == n * k,
        "pack_i4_row_frag: bad shape {n}x{k} for {} codes",
        codes.len()
    );
    let nt_count = n / 16;
    let ksg = k / 16;
    let mut out = vec![0u8; nt_count * ksg * 128];
    for nt in 0..nt_count {
        for kk in 0..ksg {
            let frag = (nt * ksg + kk) * 128;
            for lane in 0..32usize {
                let row = nt * 16 + (lane & 15);
                let k0 = kk * 16 + (lane >> 4) * 8;
                let base = frag + lane * 4;
                for b in 0..4usize {
                    let lo = codes[row * k + k0 + b];
                    let hi = codes[row * k + k0 + b + 4];
                    debug_assert!((-8..=7).contains(&lo) && (-8..=7).contains(&hi));
                    out[base + b] = ((lo as u8) & 0x0f) | (((hi as u8) & 0x0f) << 4);
                }
            }
        }
    }
    Ok(out)
}

/// Pack row-major signed int8 codes (`[-127, 127]`) `[n, k]` into Saber layout 18
/// (`i8_row_frag`, 256 B per `(nt, kk)` 16x16 fragment).
pub fn pack_i8_row_frag(codes: &[i8], n: usize, k: usize) -> anyhow::Result<Vec<u8>> {
    ensure!(
        n % 16 == 0 && k % 16 == 0 && codes.len() == n * k,
        "pack_i8_row_frag: bad shape {n}x{k} for {} codes",
        codes.len()
    );
    let nt_count = n / 16;
    let ksg = k / 16;
    let mut out = vec![0u8; nt_count * ksg * 256];
    for nt in 0..nt_count {
        for kk in 0..ksg {
            let frag = (nt * ksg + kk) * 256;
            for lane in 0..32usize {
                let row = nt * 16 + (lane & 15);
                let k0 = kk * 16 + (lane >> 4) * 8;
                let base = frag + lane * 8;
                for b in 0..8usize {
                    out[base + b] = codes[row * k + k0 + b] as u8;
                }
            }
        }
    }
    Ok(out)
}

/// On-the-fly parallel CPU quantizer: converts a row-major BF16 weight matrix `[n, k]`
/// into Hadamard-32 rotated per-row symmetric INT8 packed in Saber layout 18 (`i8_row_frag`)
/// plus per-row `f32` scales (`ws`), ready for `dflash_hadi8_act_t256g*` (`had_t = 1`) +
/// `macaq_iu8_dec_w8_tm*`.
pub fn quantize_bf16_hadi8_w8(
    bf16_bytes: &[u8],
    n: usize,
    k: usize,
) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
    ensure!(
        n % 16 == 0 && k % 32 == 0 && bf16_bytes.len() == n * k * 2,
        "quantize_bf16_hadi8_w8: bad shape {n}x{k} for {} bytes",
        bf16_bytes.len()
    );
    let nt_count = n / 16;
    let ksg = k / 16;
    let frag_stride = ksg * 256;
    let mut packed = vec![0u8; nt_count * frag_stride];
    let mut ws = vec![0.0f32; n];

    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(8)
        .min(16)
        .min(nt_count.max(1));
    let tiles_per = nt_count.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut rem_packed = packed.as_mut_slice();
        let mut rem_ws = ws.as_mut_slice();
        for t in 0..n_threads {
            let nt0 = t * tiles_per;
            if nt0 >= nt_count {
                break;
            }
            let nt_len = (nt_count - nt0).min(tiles_per);
            let (p_chunk, p_rest) = rem_packed.split_at_mut(nt_len * frag_stride);
            rem_packed = p_rest;
            let (w_chunk, w_rest) = rem_ws.split_at_mut(nt_len * 16);
            rem_ws = w_rest;
            let src_start = nt0 * 16 * k * 2;
            let src_end = (nt0 + nt_len) * 16 * k * 2;
            let src_slice = &bf16_bytes[src_start..src_end];

            scope.spawn(move || {
                let mut row_f = vec![0.0f32; k];
                let mut tile_q = vec![0i8; 16 * k];
                for local_nt in 0..nt_len {
                    for r in 0..16usize {
                        let row_off = (local_nt * 16 + r) * k * 2;
                        for (j, pair) in src_slice[row_off..row_off + k * 2]
                            .chunks_exact(2)
                            .enumerate()
                        {
                            let bits = u16::from_le_bytes([pair[0], pair[1]]);
                            row_f[j] = f32::from_bits(u32::from(bits) << 16);
                        }
                        hadamard32_f32(&mut row_f);
                        let amax = row_f.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                        let sc = (amax / 127.0f32).max(1e-30f32);
                        let inv = 1.0f32 / sc;
                        w_chunk[local_nt * 16 + r] = sc;
                        let dst_q = &mut tile_q[r * k..(r + 1) * k];
                        for j in 0..k {
                            dst_q[j] = (row_f[j] * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
                        }
                    }
                    let tile_out = &mut p_chunk[local_nt * frag_stride..(local_nt + 1) * frag_stride];
                    for kk in 0..ksg {
                        let frag = kk * 256;
                        for lane in 0..32usize {
                            let row = lane & 15;
                            let k0 = kk * 16 + (lane >> 4) * 8;
                            let base = frag + lane * 8;
                            for b in 0..8usize {
                                tile_out[base + b] = tile_q[row * k + k0 + b] as u8;
                            }
                        }
                    }
                }
            });
        }
    });

    let mut ws_bytes = Vec::with_capacity(n * 4);
    for &s in &ws {
        ws_bytes.extend_from_slice(&s.to_le_bytes());
    }
    Ok((packed, ws_bytes))
}

// --------------------------------------------------------------------------- minimal safetensors reader

struct StEntry {
    dtype: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

struct StFile {
    file: File,
    data_base: u64,
    entries: HashMap<String, StEntry>,
}

impl StFile {
    fn open(path: &Path) -> anyhow::Result<Self> {
        let mut file = File::open(path).with_context(|| path.display().to_string())?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let hdr_len = u64::from_le_bytes(len_buf);
        ensure!(hdr_len > 0 && hdr_len < (64 << 20), "bad safetensors header len {hdr_len}");
        let mut hdr_bytes = vec![0u8; hdr_len as usize];
        file.read_exact(&mut hdr_bytes)?;
        let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)?;
        let obj = hdr.as_object().context("safetensors header not an object")?;
        let mut entries = HashMap::new();
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"].as_str().context("missing dtype")?.to_string();
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .context("missing shape")?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect();
            let offs = v["data_offsets"].as_array().context("missing data_offsets")?;
            let start = offs[0].as_u64().context("start")?;
            let end = offs[1].as_u64().context("end")?;
            entries.insert(k.clone(), StEntry { dtype, shape, start, end });
        }
        Ok(Self {
            file,
            data_base: 8 + hdr_len,
            entries,
        })
    }

    fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    fn read_raw(&mut self, name: &str) -> anyhow::Result<(String, Vec<usize>, Vec<u8>)> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        let dtype = e.dtype.clone();
        let shape = e.shape.clone();
        let len = (e.end - e.start) as usize;
        let mut buf = vec![0u8; len];
        self.file.seek(SeekFrom::Start(self.data_base + e.start))?;
        self.file.read_exact(&mut buf)?;
        Ok((dtype, shape, buf))
    }

    fn read_f32(&mut self, name: &str) -> anyhow::Result<(Vec<usize>, Vec<u8>)> {
        let (dt, sh, raw) = self.read_raw(name)?;
        ensure!(dt == "F32", "{name}: expected F32, got {dt}");
        Ok((sh, raw))
    }

    fn read_i8(&mut self, name: &str) -> anyhow::Result<(Vec<usize>, Vec<i8>)> {
        let (dt, sh, raw) = self.read_raw(name)?;
        ensure!(dt == "I8", "{name}: expected I8, got {dt}");
        Ok((sh, raw.into_iter().map(|b| b as i8).collect()))
    }
}

// --------------------------------------------------------------------------- Qwen4 MACaQ packer

fn slice_rows_bytes(raw: &[u8], cols: usize, elem_bytes: usize, r0: usize, r1: usize) -> Vec<u8> {
    let row_b = cols * elem_bytes;
    raw[r0 * row_b..r1 * row_b].to_vec()
}

fn slice_cols_i8(codes: &[i8], rows: usize, cols: usize, c0: usize, c1: usize) -> Vec<i8> {
    let w = c1 - c0;
    let mut out = Vec::with_capacity(rows * w);
    for r in 0..rows {
        out.extend_from_slice(&codes[r * cols + c0..r * cols + c1]);
    }
    out
}

fn read_calib_dense(
    st: &mut StFile,
    ov: Option<&mut StFile>,
    key_prefix: &str,
) -> anyhow::Result<(bool, Vec<usize>, Vec<i8>, Vec<u8>)> {
    let i8_key = format!("{key_prefix}.i8");
    let i4_key = format!("{key_prefix}.i4");
    let ws_key = format!("{key_prefix}.ws");
    let (is_w8, shape, codes) = if st.has(&i8_key) {
        let (sh, c) = st.read_i8(&i8_key)?;
        (true, sh, c)
    } else if st.has(&i4_key) {
        let (sh, c) = st.read_i8(&i4_key)?;
        (false, sh, c)
    } else {
        anyhow::bail!("calibration missing {i4_key} or {i8_key}");
    };
    let ws = if let Some(ovf) = ov {
        if ovf.has(&ws_key) {
            ovf.read_f32(&ws_key)?.1
        } else {
            st.read_f32(&ws_key)?.1
        }
    } else {
        st.read_f32(&ws_key)?.1
    };
    Ok((is_w8, shape, codes, ws))
}

fn read_f32_with_override(
    st: &mut StFile,
    ov: Option<&mut StFile>,
    key: &str,
) -> anyhow::Result<(Vec<usize>, Vec<u8>)> {
    if let Some(ovf) = ov {
        if ovf.has(key) {
            return ovf.read_f32(key);
        }
    }
    st.read_f32(key)
}

fn is_quantized_record_name(name: &str) -> bool {
    name.ends_with(".gdn.in_proj_qkvz.w")
        || name.ends_with(".linear_attn.out_proj.weight")
        || name.ends_with(".self_attn.o_proj.weight")
        || name.ends_with(".self_attn.q_proj.weight")
        || name.ends_with(".self_attn.k_proj.weight")
        || name.ends_with(".self_attn.v_proj.weight")
        || name.ends_with(".mlp.shared_expert.gate_up.w")
        || name.ends_with(".mlp.shared_expert.down_proj.weight")
        || (name.contains(".expert.") && (name.ends_with(".gate_up.w") || name.ends_with(".down.w")))
}

fn shard_kind(shard: Shard) -> ShardKind {
    match shard {
        Shard::Replicated => ShardKind::Replicated,
        Shard::Dim0 | Shard::ExpertSplit => ShardKind::Dim0,
        Shard::Dim1 => ShardKind::Dim1,
        Shard::Dim0Segments => ShardKind::Dim0Segments,
    }
}

fn extract_slice(source: &Slice, raw: &[u8], elem_bytes: usize) -> anyhow::Result<Vec<u8>> {
    let columns = source.shape[1..].iter().product::<u64>().max(1);
    let width = (source.cols.1 - source.cols.0) as usize * elem_bytes;
    let mut output = Vec::with_capacity((source.rows.1 - source.rows.0) as usize * width);
    for row in source.rows.0..source.rows.1 {
        let start = (row * columns + source.cols.0) as usize * elem_bytes;
        output.extend_from_slice(&raw[start..start + width]);
    }
    Ok(output)
}

fn read_plain_record(record: &Record, shards: &mut ShardSet) -> anyhow::Result<Vec<u8>> {
    let mut output = Vec::with_capacity(record.bytes as usize);
    let (want_dtype, src_elem_bytes) = match record.kind {
        SourceKind::I64 => ("I64", 8usize),
        _ => ("BF16", 2usize),
    };
    for source in &record.sources {
        let (info, raw) = shards.read(&source.tensor).map_err(|e| anyhow::anyhow!(e))?;
        ensure!(info.dtype == want_dtype, "{}: expected {want_dtype}, got {}", source.tensor, info.dtype);
        let bytes = extract_slice(source, &raw, src_elem_bytes)?;
        if record.kind == SourceKind::F32FromBf16 {
            output.extend(
                bytes
                    .chunks_exact(2)
                    .flat_map(|v| (u32::from(u16::from_le_bytes([v[0], v[1]])) << 16).to_le_bytes()),
            );
        } else {
            output.extend_from_slice(&bytes);
        }
    }
    ensure!(output.len() as u64 == record.bytes, "{}: size mismatch", record.name);
    Ok(output)
}

fn pack_dense_item(
    stem: &str,
    is_w8: bool,
    codes: &[i8],
    ws: Vec<u8>,
    n: usize,
    k: usize,
    shard: ShardKind,
) -> anyhow::Result<[PackItem; 2]> {
    ensure!(ws.len() == n * 4, "{stem}.ws: expected {} B, got {}", n * 4, ws.len());
    let (w_bytes, layout_id, w_shape) = if is_w8 {
        (pack_i8_row_frag(codes, n, k)?, LAYOUT_I8_ROW_FRAG, vec![n as u64, k as u64])
    } else {
        (pack_i4_row_frag(codes, n, k)?, LAYOUT_I4_ROW_FRAG, vec![n as u64, (k / 2) as u64])
    };
    Ok([
        PackItem {
            name: format!("{stem}.w4.w"),
            dtype: Dtype::U8,
            shape: w_shape,
            shard_kind: shard,
            layout_id,
            data: w_bytes,
        },
        PackItem {
            name: format!("{stem}.w4.ws"),
            dtype: Dtype::F32,
            shape: vec![n as u64],
            shard_kind: shard,
            layout_id: LAYOUT_RAW,
            data: ws,
        },
    ])
}

/// Build a self-contained Qwen4-35B-A3B MACaQ W4A8-iu8 TP2/EP2 pack from BF16 checkpoint +
/// per-layer calibration safetensors (`layer_00.safetensors` .. `layer_39.safetensors`).
pub fn run_pack(
    checkpoint: &Path,
    calibration: &Path,
    out: &Path,
    nari_override: Option<&Path>,
    reuse_assets: Option<&Path>,
) -> anyhow::Result<()> {
    let started = std::time::Instant::now();
    let cfg_text = std::fs::read_to_string(checkpoint.join("config.json"))
        .with_context(|| checkpoint.join("config.json").display().to_string())?;
    let config = Qwen4MoeConfig::from_config_json(&cfg_text).map_err(|e| anyhow::anyhow!(e))?;
    config.validate_tp2().map_err(|e| anyhow::anyhow!(e))?;
    let n_layers = config.num_layers();
    let layers_plan = PackPlan::all_layers(&config).map_err(|e| anyhow::anyhow!(e))?;
    let globals_plan = PackPlan::globals(&config).map_err(|e| anyhow::anyhow!(e))?;
    let mut shards = ShardSet::open(checkpoint).map_err(|e| anyhow::anyhow!(e))?;

    ensure!(!out.exists(), "output directory already exists: {}", out.display());
    for sub in ["rank0", "rank1", "shared"] {
        std::fs::create_dir_all(out.join(sub))?;
    }

    // 1. Non-quantized records from BF16 checkpoint (with optional NARI override on norms/GDN).
    let mut per_place: BTreeMap<Placement, Vec<PackItem>> = BTreeMap::new();
    for placement in [Placement::Rank(0), Placement::Rank(1), Placement::Shared] {
        let mut items = Vec::new();
        for record in layers_plan
            .records
            .iter()
            .chain(&globals_plan.records)
            .filter(|r| r.placement == placement)
        {
            if is_quantized_record_name(&record.name) {
                continue;
            }
            let data = read_plain_record(record, &mut shards)?;
            items.push(PackItem {
                name: record.name.clone(),
                dtype: match record.dtype {
                    "BF16" => Dtype::BF16,
                    "F32" => Dtype::F32,
                    "I64" => Dtype::I64,
                    other => anyhow::bail!("unsupported dtype {other}"),
                },
                shape: record.shape.clone(),
                shard_kind: shard_kind(record.shard),
                layout_id: LAYOUT_RAW,
                data,
            });
        }
        per_place.insert(placement, items);
    }

    // 2. Quantized MACaQ W4A8-iu8 dense + MoE records per layer from calibration directory.
    let kd = config.gdn.key_dim() as usize; // 2048
    let vd = config.gdn.value_dim() as usize; // 4096
    let q_rows = config.q_proj_rows() as usize; // 8192
    let kv_rows = config.kv_proj_rows() as usize; // 512
    for layer in 0..n_layers {
        let cal_path = calibration.join(format!("layer_{layer:02}.safetensors"));
        let mut st = StFile::open(&cal_path)?;
        let mut ov = match nari_override {
            Some(dir) if dir.join(format!("layer_{layer:02}.safetensors")).is_file() => {
                Some(StFile::open(&dir.join(format!("layer_{layer:02}.safetensors")))?)
            }
            _ => None,
        };

        // Shared input transforms (replicated to both ranks).
        let (_, had_t_in) = read_f32_with_override(&mut st, ov.as_mut(), "had_t_in")?;
        ensure!(had_t_in.len() == H * 4);
        let (_, moe_t_gu) = read_f32_with_override(&mut st, ov.as_mut(), "moe.had_t_gu")?;
        ensure!(moe_t_gu.len() == H * 4);

        // Dense projections per layer kind.
        match config.layers[layer as usize] {
            LayerKind::Gdn => {
                let (in_w8, in_sh, in_c, in_ws) =
                    read_calib_dense(&mut st, ov.as_mut(), "gdn.in_proj_qkvz")?;
                ensure!(in_sh == vec![2 * kd + 2 * vd, H], "L{layer} gdn.in_proj_qkvz shape {in_sh:?}");
                let (out_w8, out_sh, out_c, out_ws) =
                    read_calib_dense(&mut st, ov.as_mut(), "gdn.out_proj")?;
                ensure!(out_sh == vec![H, vd], "L{layer} gdn.out_proj shape {out_sh:?}");
                ensure!(out_ws.len() == 2 * H * 4, "L{layer} gdn.out_proj.ws must be [2, {H}] f32");
                let (_, had_t_out) = read_f32_with_override(&mut st, ov.as_mut(), "had_t_out")?;
                ensure!(had_t_out.len() == vd * 4);

                for rank in 0..2usize {
                    let items = per_place.get_mut(&Placement::Rank(rank as u32)).unwrap();
                    items.push(PackItem {
                        name: format!("layer.{layer}.had_t_in"),
                        dtype: Dtype::F32,
                        shape: vec![H as u64],
                        shard_kind: ShardKind::Replicated,
                        layout_id: LAYOUT_RAW,
                        data: had_t_in.clone(),
                    });
                    items.push(PackItem {
                        name: format!("layer.{layer}.had_t_out"),
                        dtype: Dtype::F32,
                        shape: vec![Z as u64],
                        shard_kind: ShardKind::Dim0,
                        layout_id: LAYOUT_RAW,
                        data: had_t_out[rank * Z * 4..(rank + 1) * Z * 4].to_vec(),
                    });
                    // Shard in_proj_qkvz by segments [kd, kd, vd, vd] -> per rank [kd/2, kd/2, vd/2, vd/2]
                    let mut r_codes = Vec::with_capacity((kd + vd) * H);
                    let mut r_ws = Vec::with_capacity((kd + vd) * 4);
                    let mut base = 0usize;
                    for seg in [kd, kd, vd, vd] {
                        let per = seg / 2;
                        let s0 = base + rank * per;
                        let s1 = s0 + per;
                        r_codes.extend_from_slice(&in_c[s0 * H..s1 * H]);
                        r_ws.extend_from_slice(&in_ws[s0 * 4..s1 * 4]);
                        base += seg;
                    }
                    items.extend(pack_dense_item(
                        &format!("layer.{layer}.gdn.in_proj_qkvz"),
                        in_w8,
                        &r_codes,
                        r_ws,
                        kd + vd,
                        H,
                        ShardKind::Dim0Segments,
                    )?);
                    let o_codes = slice_cols_i8(&out_c, H, vd, rank * Z, (rank + 1) * Z);
                    let o_ws = out_ws[rank * H * 4..(rank + 1) * H * 4].to_vec();
                    items.extend(pack_dense_item(
                        &format!("model.language_model.layers.{layer}.linear_attn.out_proj"),
                        out_w8,
                        &o_codes,
                        o_ws,
                        H,
                        Z,
                        ShardKind::Dim1,
                    )?);
                }
            }
            LayerKind::Qsa => {
                let (in_w8, in_sh, in_c, in_ws) =
                    read_calib_dense(&mut st, ov.as_mut(), "attn.qkv")?;
                ensure!(in_sh == vec![q_rows + 2 * kv_rows, H], "L{layer} attn.qkv shape {in_sh:?}");
                let (out_w8, out_sh, out_c, out_ws) =
                    read_calib_dense(&mut st, ov.as_mut(), "attn.o_proj")?;
                let q_total = 2 * NQ * HD;
                ensure!(out_sh == vec![H, q_total], "L{layer} attn.o_proj shape {out_sh:?}");
                ensure!(out_ws.len() == 2 * H * 4, "L{layer} attn.o_proj.ws must be [2, {H}] f32");
                let (_, had_t_o) = read_f32_with_override(&mut st, ov.as_mut(), "had_t_o")?;
                ensure!(had_t_o.len() == q_total * 4);

                for rank in 0..2usize {
                    let items = per_place.get_mut(&Placement::Rank(rank as u32)).unwrap();
                    items.push(PackItem {
                        name: format!("layer.{layer}.had_t_in"),
                        dtype: Dtype::F32,
                        shape: vec![H as u64],
                        shard_kind: ShardKind::Replicated,
                        layout_id: LAYOUT_RAW,
                        data: had_t_in.clone(),
                    });
                    items.push(PackItem {
                        name: format!("layer.{layer}.had_t_o"),
                        dtype: Dtype::F32,
                        shape: vec![(NQ * HD) as u64],
                        shard_kind: ShardKind::Dim0,
                        layout_id: LAYOUT_RAW,
                        data: had_t_o[rank * (NQ * HD) * 4..(rank + 1) * (NQ * HD) * 4].to_vec(),
                    });
                    let mut r_codes = Vec::with_capacity(QKV * H);
                    let mut r_ws = Vec::with_capacity(QKV * 4);
                    let mut base = 0usize;
                    for seg in [q_rows, kv_rows, kv_rows] {
                        let per = seg / 2;
                        let s0 = base + rank * per;
                        let s1 = s0 + per;
                        r_codes.extend_from_slice(&in_c[s0 * H..s1 * H]);
                        r_ws.extend_from_slice(&in_ws[s0 * 4..s1 * 4]);
                        base += seg;
                    }
                    items.extend(pack_dense_item(
                        &format!("layer.{layer}.self_attn.qkv"),
                        in_w8,
                        &r_codes,
                        r_ws,
                        QKV,
                        H,
                        ShardKind::Dim0Segments,
                    )?);
                    let o_codes = slice_cols_i8(&out_c, H, q_total, rank * (NQ * HD), (rank + 1) * (NQ * HD));
                    let o_ws = out_ws[rank * H * 4..(rank + 1) * H * 4].to_vec();
                    items.extend(pack_dense_item(
                        &format!("model.language_model.layers.{layer}.self_attn.o_proj"),
                        out_w8,
                        &o_codes,
                        o_ws,
                        H,
                        NQ * HD,
                        ShardKind::Dim1,
                    )?);
                }
            }
        }

        // MoE routed experts (EP2: 0..128 rank 0, 128..256 rank 1) + shared expert (rank 0).
        let (gu_sh, gu_c) = st.read_i8("moe.experts.gate_up.i4")?;
        let (_, gu_ws) = read_f32_with_override(&mut st, ov.as_mut(), "moe.experts.gate_up.ws")?;
        let (dn_sh, dn_c) = st.read_i8("moe.experts.down.i4")?;
        let (_, dn_ws) = read_f32_with_override(&mut st, ov.as_mut(), "moe.experts.down.ws")?;
        let (_, dn_tdn) = read_f32_with_override(&mut st, ov.as_mut(), "moe.experts.down.tdn")?;
        let n_exp = config.moe.num_experts as usize;
        ensure!(gu_sh == vec![n_exp, 2 * INTERMEDIATE, H]);
        ensure!(dn_sh == vec![n_exp, H, INTERMEDIATE]);

        for rank in 0..2usize {
            let items = per_place.get_mut(&Placement::Rank(rank as u32)).unwrap();
            items.push(PackItem {
                name: format!("layer.{layer}.moe.had_t_gu"),
                dtype: Dtype::F32,
                shape: vec![H as u64],
                shard_kind: ShardKind::Replicated,
                layout_id: LAYOUT_RAW,
                data: moe_t_gu.clone(),
            });
            for local in 0..LOCAL_EXPERTS {
                let eid = rank * LOCAL_EXPERTS + local;
                let gu_plane = 2 * INTERMEDIATE * H;
                let gu_slice = &gu_c[eid * gu_plane..(eid + 1) * gu_plane];
                let gu_ws_slice = slice_rows_bytes(&gu_ws, 2 * INTERMEDIATE, 4, eid, eid + 1);
                items.extend(pack_dense_item(
                    &format!("layer.{layer}.expert.{eid}.gate_up"),
                    false,
                    gu_slice,
                    gu_ws_slice,
                    2 * INTERMEDIATE,
                    H,
                    ShardKind::Dim0,
                )?);
                let dn_plane = H * INTERMEDIATE;
                let dn_slice = &dn_c[eid * dn_plane..(eid + 1) * dn_plane];
                let dn_ws_slice = slice_rows_bytes(&dn_ws, H, 4, eid, eid + 1);
                let dn_tdn_slice = slice_rows_bytes(&dn_tdn, INTERMEDIATE, 4, eid, eid + 1);
                items.extend(pack_dense_item(
                    &format!("layer.{layer}.expert.{eid}.down"),
                    false,
                    dn_slice,
                    dn_ws_slice,
                    H,
                    INTERMEDIATE,
                    ShardKind::Dim0,
                )?);
                items.push(PackItem {
                    name: format!("layer.{layer}.expert.{eid}.down.w4.tdn"),
                    dtype: Dtype::F32,
                    shape: vec![INTERMEDIATE as u64],
                    shard_kind: ShardKind::Dim0,
                    layout_id: LAYOUT_RAW,
                    data: dn_tdn_slice,
                });
            }
        }

        // Shared expert on rank 0
        let (sgu_sh, sgu_c) = st.read_i8("moe.shared.gate_up.i4")?;
        let (_, sgu_ws) = read_f32_with_override(&mut st, ov.as_mut(), "moe.shared.gate_up.ws")?;
        let (sdn_sh, sdn_c) = st.read_i8("moe.shared.down.i4")?;
        let (_, sdn_ws) = read_f32_with_override(&mut st, ov.as_mut(), "moe.shared.down.ws")?;
        let (_, sdn_tdn) = read_f32_with_override(&mut st, ov.as_mut(), "moe.shared.down.tdn")?;
        ensure!(sgu_sh == vec![2 * INTERMEDIATE, H] && sdn_sh == vec![H, INTERMEDIATE]);
        let r0 = per_place.get_mut(&Placement::Rank(0)).unwrap();
        r0.extend(pack_dense_item(
            &format!("layer.{layer}.mlp.shared_expert.gate_up"),
            false,
            &sgu_c,
            sgu_ws,
            2 * INTERMEDIATE,
            H,
            ShardKind::Dim0,
        )?);
        r0.extend(pack_dense_item(
            &format!("model.language_model.layers.{layer}.mlp.shared_expert.down_proj"),
            false,
            &sdn_c,
            sdn_ws,
            H,
            INTERMEDIATE,
            ShardKind::Dim0,
        )?);
        r0.push(PackItem {
            name: format!("model.language_model.layers.{layer}.mlp.shared_expert.down_proj.w4.tdn"),
            dtype: Dtype::F32,
            shape: vec![INTERMEDIATE as u64],
            shard_kind: ShardKind::Dim0,
            layout_id: LAYOUT_RAW,
            data: sdn_tdn,
        });

        // Optional Phase-4 NARI overrides on non-quantized records (norms, GDN A_log/dt_bias/conv1d).
        if let Some(ovf) = ov.as_mut() {
            for (&placement, items) in per_place.iter_mut() {
                for item in items.iter_mut() {
                    if !ovf.has(&item.name) {
                        continue;
                    }
                    let (_, _, raw) = ovf.read_raw(&item.name)?;
                    let sliced = match placement {
                        Placement::Shared => raw,
                        Placement::Rank(rank) => {
                            let r = rank as usize;
                            if raw.len() == item.data.len() {
                                raw
                            } else if item.name.ends_with(".A_log") || item.name.ends_with(".dt_bias") {
                                let half = raw.len() / 2;
                                raw[r * half..(r + 1) * half].to_vec()
                            } else if item.name.ends_with(".linear_attn.conv1d.weight") {
                                // Dim0Segments [kd=2048, kd=2048, vd=4096], row width = 4 * 2 B = 8 B
                                let row_b = 8usize;
                                let mut out_b = Vec::with_capacity(item.data.len());
                                let mut base = 0usize;
                                for seg in [kd, kd, vd] {
                                    let per = seg / 2;
                                    let s0 = base + r * per;
                                    let s1 = s0 + per;
                                    out_b.extend_from_slice(&raw[s0 * row_b..s1 * row_b]);
                                    base += seg;
                                }
                                out_b
                            } else {
                                raw
                            }
                        }
                    };
                    ensure!(
                        sliced.len() == item.data.len(),
                        "NARI override {} ({placement:?}) size mismatch: {} vs {}",
                        item.name,
                        sliced.len(),
                        item.data.len()
                    );
                    item.data = sliced;
                }
            }
        }
        if (layer + 1) % 8 == 0 || layer + 1 == n_layers {
            println!(
                "qwen4-macaq-pack: {}/{n_layers} layers packed in {:.1}s",
                layer + 1,
                started.elapsed().as_secs_f64()
            );
        }
    }

    // Optional Phase-4 NARI global overrides (e.g. final hyper_connection_mixer.hc_norm.weight).
    if let Some(dir) = nari_override {
        let gpath = dir.join("globals.safetensors");
        if gpath.is_file() {
            let mut gov = StFile::open(&gpath)?;
            if let Some(items) = per_place.get_mut(&Placement::Shared) {
                for item in items.iter_mut() {
                    if gov.has(&item.name) {
                        let (_, _, raw) = gov.read_raw(&item.name)?;
                        ensure!(
                            raw.len() == item.data.len(),
                            "NARI global override {} size mismatch: {} vs {}",
                            item.name,
                            raw.len(),
                            item.data.len()
                        );
                        item.data = raw;
                    }
                }
            }
        }
    }

    // 3. Write rank0/rank1/shared dense.pack files.
    let plan_json = serde_json::to_vec_pretty(&json!({
        "model": "qwen4_moe",
        "quantization": "MACAQ_W4A8_IU8",
        "layers": n_layers,
        "lm_head": "bf16",
    }))?;
    let plan_hash: [u8; 32] = Sha256::digest(&plan_json).into();
    let tier_id: [u8; 32] = Sha256::new()
        .chain_update(b"qwen4-macaq-w4a8-iu8")
        .chain_update([0])
        .chain_update(&plan_json)
        .finalize()
        .into();
    std::fs::write(out.join("plan.json"), &plan_json)?;

    let mut pack_summaries = serde_json::Map::new();
    for (placement, items) in per_place {
        let dir = placement.dir();
        let path = out.join(&dir).join("dense.pack");
        let count = items.len();
        let bytes = write_pack(&path, 2, 0, plan_hash, tier_id, &items)?;
        let reader = PackReader::open(&path)?;
        reader.verify_all()?;
        println!(
            "qwen4-macaq-pack {dir}: {count} records, {:.2} GiB (verified)",
            bytes as f64 / (1u64 << 30) as f64
        );
        pack_summaries.insert(dir, json!({ "records": count, "bytes": bytes }));
    }

    // 4. Copy metadata files (falling back to checkpoint/tokenizer-compat/) and reuse PLE/vision/dflash2.
    for name in METADATA_FILES {
        let primary = checkpoint.join(name);
        let compat = checkpoint.join("tokenizer-compat").join(name);
        let src = if primary.is_file() {
            Some(primary)
        } else if compat.is_file() {
            Some(compat)
        } else {
            None
        };
        if let Some(src) = src {
            std::fs::copy(&src, out.join(name))?;
        }
    }
    if let Some(src_pack) = reuse_assets {
        for sub in ["ple", "vision", "dflash2"] {
            let s = src_pack.join(sub);
            if s.is_dir() {
                #[cfg(unix)]
                std::os::unix::fs::symlink(std::fs::canonicalize(&s)?, out.join(sub))?;
            }
        }
    }
    let manifest = json!({
        "format": "qwen4_macaq_iu8/1",
        "quant": "macaq_iu8/1",
        "lm_head": "bf16",
        "layers": n_layers,
        "packs": pack_summaries,
    });
    std::fs::write(out.join("manifest.json"), serde_json::to_string_pretty(&manifest)?)?;
    println!(
        "qwen4-macaq-pack: done in {:.1}s -> {}",
        started.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}

// --------------------------------------------------------------------------- GPU parity self-test

struct SimpleRng(u64);
impl SimpleRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn f32_signed(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
    fn i8_range(&mut self, lo: i8, hi: i8) -> i8 {
        let span = (i32::from(hi) - i32::from(lo) + 1) as u64;
        (i32::from(lo) + (self.next_u64() % span) as i32) as i8
    }
}

fn cpu_quant_hadi8_row(v_bf16: &[f32], had_t: &[f32], use_inv_sc: bool) -> (Vec<i8>, f32) {
    let k = v_bf16.len();
    let mut x = vec![0.0f32; k];
    for i in 0..k {
        x[i] = v_bf16[i] * had_t[i];
    }
    hadamard32_f32(&mut x);
    let amax = x.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    let sc = (amax / 127.0f32).max(1e-30f32);
    let inv_sc = 1.0f32 / sc;
    let q: Vec<i8> = x
        .iter()
        .map(|&v| {
            let scaled = if use_inv_sc { v * inv_sc } else { v / sc };
            scaled.clamp(-127.0, 127.0).round_ties_even() as i8
        })
        .collect();
    (q, sc)
}

fn cpu_gemm_iu8(
    q_a: &[i8],
    as_f32: &[f32],
    w: &[i8],
    ws: &[f32],
    m: usize,
    n: usize,
    k: usize,
    is_w8: bool,
) -> Vec<u16> {
    let u = if is_w8 { 1.0f32 } else { 0.0625f32 };
    let mult = if is_w8 { 1i32 } else { 16i32 };
    let mut out = vec![0u16; m * n];
    for r in 0..m {
        let arow = &q_a[r * k..(r + 1) * k];
        let a_s = as_f32[r];
        for c in 0..n {
            let wrow = &w[c * k..(c + 1) * k];
            let mut acc = 0i32;
            for j in 0..k {
                acc += i32::from(arow[j]) * (i32::from(wrow[j]) * mult);
            }
            let t = (acc as f32) * a_s;
            let y = t * (ws[c] * u);
            out[r * n + c] = f32_to_bf16_rne(y);
        }
    }
    out
}

fn buf_arg(spec: &str) -> ArgValue {
    ArgValue::Buffer { buffer: spec.into() }
}

fn null_arg(name: &str) -> ArgValue {
    ArgValue::NullBuffer { buffer: name.into() }
}

fn i32_arg(v: i64) -> ArgValue {
    ArgValue::I32 { ival: v }
}

fn i64_arg(v: i64) -> ArgValue {
    ArgValue::I64 { ival: v }
}

fn f32_arg(v: f32) -> ArgValue {
    ArgValue::F32 { fval: v }
}

fn mk_desc(
    plugin: &str,
    kernel: &str,
    grid: [u32; 3],
    threads: u32,
    sig: &'static [SigArg],
    values: Vec<ArgValue>,
) -> anyhow::Result<LaunchDescriptor> {
    ensure!(
        sig.len() == values.len(),
        "{kernel}: signature expects {} args, got {}",
        sig.len(),
        values.len()
    );
    let (offsets, kernarg_bytes) = abi::pack(sig);
    let args = sig
        .iter()
        .zip(offsets)
        .zip(values)
        .map(|((decl, (offset, size)), value)| Slot {
            name: decl.name.to_string(),
            offset,
            size,
            value,
        })
        .collect();
    Ok(LaunchDescriptor {
        op: kernel.into(),
        plugin: plugin.into(),
        kernel: kernel.into(),
        grid,
        block: [threads, 1, 1],
        shared_bytes: 0,
        kernarg_bytes,
        args,
        workspaces: vec![],
        n_launches: 1,
    })
}

fn run_d(
    stream: &saber_hip::Stream,
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    bufs: &BTreeMap<String, DevicePtr>,
    d: &LaunchDescriptor,
) -> anyhow::Result<()> {
    let mut b = ArgBindings::new(BindingShape::new(0, 0, 0));
    for slot in &d.args {
        if let ArgValue::Buffer { buffer } = &slot.value {
            let addr = bufs
                .get(buffer)
                .ok_or_else(|| anyhow::anyhow!("selftest missing buffer {buffer}"))?
                .addr();
            b.bind(buffer, addr);
        }
    }
    launcher
        .dispatch_one(ctx, d, &b, stream)
        .map_err(|e| anyhow::anyhow!("{}:{}: {e}", d.plugin, d.kernel))?;
    Ok(())
}

fn to_bf16_bytes(vals: &[f32]) -> (Vec<u16>, Vec<u8>) {
    let u16s: Vec<u16> = vals.iter().map(|&v| f32_to_bf16_rne(v)).collect();
    let bytes: Vec<u8> = u16s.iter().flat_map(|v| v.to_le_bytes()).collect();
    (u16s, bytes)
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_diff_stats(got: &[u16], want: &[u16]) -> (usize, f32) {
    assert_eq!(got.len(), want.len());
    let mut exact_diff = 0usize;
    let mut max_abs = 0.0f32;
    for (&g, &w) in got.iter().zip(want) {
        if g != w {
            exact_diff += 1;
            max_abs = max_abs.max((bf16_to_f32(g) - bf16_to_f32(w)).abs());
        }
    }
    (exact_diff, max_abs)
}

/// Live GPU numerical parity self-test covering all four Qwen4 MACaQ W4A8-iu8 kernel pipelines
/// (dense act+W4/W8, sigmoid GDN norm+Had32+W8, attention gate+Had32+W8, and EP2 MoE MACaQ).
pub fn run_selftest(prebuilt: &Path, hip_lib: &Path, device: i32) -> anyhow::Result<()> {
    let hip = HipThread::spawn(&hip_lib.display().to_string())?;
    hip.set_device(device)?;
    let stream = hip.create_stream(StreamFlags::NonBlocking)?;
    let load_c = Arc::new(LoadCounters::default());
    let launch_c = Arc::new(LaunchCounters::default());
    let plugins = PluginSet::load_named(
        &hip,
        prebuilt,
        &["dflash_hadi8", "macaq_iu8", "qwen4_hc", "attn_glue_hadi8", "occamy_moe", "moe_macfn3"],
        &load_c,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    let functions = plugins.functions(&hip)?;
    let mut launcher = Launcher::new("qwen4-macaq-selftest", &launch_c);
    let ctx = LaunchCtx::new(&hip, &functions);

    let mut rng = SimpleRng(0x5177_4E41_5249_3034);
    let upload = |bytes: &[u8]| -> anyhow::Result<DevicePtr> {
        let p = hip.malloc(bytes.len().max(4) as u64)?;
        hip.memcpy_h2d_blocking(&p, bytes, &stream)?;
        Ok(p)
    };
    let alloc_zero = |bytes: usize| -> anyhow::Result<DevicePtr> {
        let p = hip.malloc(bytes.max(4) as u64)?;
        hip.memset(&p, 0, &stream)?;
        Ok(p)
    };
    let read_u16 = |p: &DevicePtr, count: usize| -> anyhow::Result<Vec<u16>> {
        let mut raw = vec![0u8; count * 2];
        hip.memcpy_d2h_blocking(&mut raw, p, &stream)?;
        Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    };

    // 1. Dense act quant (`dflash_hadi8_act_t256g1`) + W4 & W8 `macaq_iu8` decode (M=1,8) & prefill (M=128)
    for &(is_w8, n) in &[(false, 6144usize), (true, 2048usize)] {
        let k = H;
        let had_t: Vec<f32> = (0..k).map(|_| 0.5 + rng.f32_signed(0.3).abs()).collect();
        let w_codes: Vec<i8> = if is_w8 {
            (0..n * k).map(|_| rng.i8_range(-100, 100)).collect()
        } else {
            (0..n * k).map(|_| rng.i8_range(-8, 7)).collect()
        };
        let ws: Vec<f32> = (0..n).map(|_| 0.01 + rng.f32_signed(0.02).abs()).collect();
        let w_packed = if is_w8 {
            pack_i8_row_frag(&w_codes, n, k)?
        } else {
            pack_i4_row_frag(&w_codes, n, k)?
        };
        for &m in &[1usize, 8, 128] {
            let x_f: Vec<f32> = (0..m * k).map(|_| rng.f32_signed(1.5)).collect();
            let (x_u16, x_bytes) = to_bf16_bytes(&x_f);
            let mut q_ref = Vec::with_capacity(m * k);
            let mut s_ref = Vec::with_capacity(m);
            for r in 0..m {
                let row_f: Vec<f32> = x_u16[r * k..(r + 1) * k]
                    .iter()
                    .map(|&b| bf16_to_f32(b))
                    .collect();
                let (q, sc) = cpu_quant_hadi8_row(&row_f, &had_t, true);
                q_ref.extend(q);
                s_ref.push(sc);
            }
            let want = cpu_gemm_iu8(&q_ref, &s_ref, &w_codes, &ws, m, n, k, is_w8);

            let mut bufs = BTreeMap::new();
            bufs.insert("x".into(), upload(&x_bytes)?);
            bufs.insert("had_t".into(), upload(&f32_bytes(&had_t))?);
            bufs.insert("q".into(), alloc_zero(m.div_ceil(16) * 16 * k)?);
            bufs.insert("as".into(), alloc_zero(m * 4)?);
            bufs.insert("w".into(), upload(&w_packed)?);
            bufs.insert("ws".into(), upload(&f32_bytes(&ws))?);
            bufs.insert("part".into(), alloc_zero(4 * m.min(32) * n * 4)?);
            bufs.insert("cnt".into(), alloc_zero((n / 128) * 4)?);
            bufs.insert("c".into(), alloc_zero(m * n * 2)?);

            let dq = mk_desc(
                "dflash_hadi8",
                "dflash_hadi8_act_t256g1",
                [m as u32, 1, 1],
                256,
                abi::SIG_DFLASH_HADI8_ACT,
                vec![
                    buf_arg("x"),
                    buf_arg("q"),
                    buf_arg("as"),
                    i32_arg(k as i64),
                    buf_arg("had_t"),
                ],
            )?;
            run_d(&stream, &ctx, &mut launcher, &bufs, &dq)?;

            let wtag = if is_w8 { "w8" } else { "w4" };
            let dg = if m > 64 {
                mk_desc(
                    "macaq_iu8",
                    &format!("macaq_iu8_pf_{wtag}_tn4_lbk64"),
                    [(n / 128) as u32, m.div_ceil(256) as u32, 1],
                    256,
                    abi::SIG_MACAQ_IU8_PF,
                    vec![
                        buf_arg("q"),
                        buf_arg("w"),
                        buf_arg("as"),
                        buf_arg("ws"),
                        buf_arg("c"),
                        i32_arg(m as i64),
                        i32_arg(n as i64),
                        i32_arg(k as i64),
                    ],
                )?
            } else {
                let ks: u32 = if m == 1 { if n <= 2048 { 4 } else { 2 } } else { 1 };
                mk_desc(
                    "macaq_iu8",
                    &format!("macaq_iu8_dec_{wtag}_tm{}", m.div_ceil(16)),
                    [(n / 128) as u32, 1, ks],
                    256,
                    abi::SIG_MACAQ_IU8_DEC,
                    vec![
                        buf_arg("q"),
                        buf_arg("w"),
                        buf_arg("as"),
                        buf_arg("ws"),
                        if ks > 1 { buf_arg("part") } else { null_arg("decode_partial") },
                        if ks > 1 { buf_arg("cnt") } else { null_arg("decode_counter") },
                        buf_arg("c"),
                        i32_arg(m as i64),
                        i32_arg(n as i64),
                        i32_arg(k as i64),
                    ],
                )?
            };
            run_d(&stream, &ctx, &mut launcher, &bufs, &dg)?;
            hip.sync_stream(&stream)?;
            let got = read_u16(bufs.get("c").unwrap(), m * n)?;
            let (diffs, max_abs) = bf16_diff_stats(&got, &want);
            println!(
                "selftest [1/4 dense {wtag} M={m:3} N={n} K={k}]: diffs={diffs}/{} max_abs={max_abs:.6}",
                m * n
            );
            ensure!(diffs == 0, "dense {wtag} M={m}: expected bit-exact 0 diffs, got {diffs} (max_abs={max_abs})");
        }
    }

    // 2. Sigmoid GDN norm + Had32 + A-tiled INT8 (`q4_gdn_norm_quant_sig_hadi8_t256`) -> W8 GEMM
    {
        let (m, n, k, zs) = (8usize, H, Z, 6144usize);
        let eps = 1e-6f32;
        let x_f: Vec<f32> = (0..m * k).map(|_| rng.f32_signed(1.5)).collect();
        let z_f: Vec<f32> = (0..m * zs).map(|_| rng.f32_signed(2.0)).collect();
        let nw_f: Vec<f32> = (0..128).map(|_| 0.8 + rng.f32_signed(0.2)).collect();
        let had_t: Vec<f32> = (0..k).map(|_| 0.5 + rng.f32_signed(0.3).abs()).collect();
        let w_codes: Vec<i8> = (0..n * k).map(|_| rng.i8_range(-100, 100)).collect();
        let ws: Vec<f32> = (0..n).map(|_| 0.01 + rng.f32_signed(0.02).abs()).collect();
        let (x_u16, x_b) = to_bf16_bytes(&x_f);
        let (z_u16, z_b) = to_bf16_bytes(&z_f);
        let (nw_u16, nw_b) = to_bf16_bytes(&nw_f);

        let mut q_ref = Vec::with_capacity(m * k);
        let mut s_ref = Vec::with_capacity(m);
        for r in 0..m {
            let mut nv = vec![0.0f32; k];
            for h in 0..(k / 128) {
                let mut ssq = 0.0f32;
                for j in 0..128 {
                    let xv = bf16_to_f32(x_u16[r * k + h * 128 + j]);
                    ssq += xv * xv;
                }
                let inv = (ssq / 128.0 + eps).sqrt().recip();
                for j in 0..128 {
                    let xv = bf16_to_f32(x_u16[r * k + h * 128 + j]);
                    let zv = bf16_to_f32(z_u16[r * zs + h * 128 + j]);
                    let wv = bf16_to_f32(nw_u16[j]);
                    let sg = 1.0f32 / (1.0f32 + (-zv).exp());
                    nv[h * 128 + j] = bf16_to_f32(f32_to_bf16_rne(((xv * inv) * wv) * sg));
                }
            }
            let (q, sc) = cpu_quant_hadi8_row(&nv, &had_t, true);
            q_ref.extend(q);
            s_ref.push(sc);
        }
        let want = cpu_gemm_iu8(&q_ref, &s_ref, &w_codes, &ws, m, n, k, true);

        let mut bufs = BTreeMap::new();
        bufs.insert("x".into(), upload(&x_b)?);
        bufs.insert("z".into(), upload(&z_b)?);
        bufs.insert("nw".into(), upload(&nw_b)?);
        bufs.insert("had_t".into(), upload(&f32_bytes(&had_t))?);
        bufs.insert("q".into(), alloc_zero(m.div_ceil(16) * 16 * k)?);
        bufs.insert("as".into(), alloc_zero(m * 4)?);
        bufs.insert("w".into(), upload(&pack_i8_row_frag(&w_codes, n, k)?)?);
        bufs.insert("ws".into(), upload(&f32_bytes(&ws))?);
        bufs.insert("c".into(), alloc_zero(m * n * 2)?);

        let dn = mk_desc(
            "qwen4_hc",
            q4k::GDN_NORM_QUANT_SIG_HADI8,
            [m as u32, 1, 1],
            256,
            abi::SIG_GDN_NORM_QUANT_HAD,
            vec![
                buf_arg("x"),
                buf_arg("z"),
                i64_arg(zs as i64),
                buf_arg("nw"),
                buf_arg("q"),
                buf_arg("as"),
                i32_arg(k as i64),
                f32_arg(eps),
                buf_arg("had_t"),
            ],
        )?;
        run_d(&stream, &ctx, &mut launcher, &bufs, &dn)?;
        let dg = mk_desc(
            "macaq_iu8",
            "macaq_iu8_dec_w8_tm1",
            [(n / 128) as u32, 1, 1],
            256,
            abi::SIG_MACAQ_IU8_DEC,
            vec![
                buf_arg("q"),
                buf_arg("w"),
                buf_arg("as"),
                buf_arg("ws"),
                null_arg("null"),
                null_arg("null"),
                buf_arg("c"),
                i32_arg(m as i64),
                i32_arg(n as i64),
                i32_arg(k as i64),
            ],
        )?;
        run_d(&stream, &ctx, &mut launcher, &bufs, &dg)?;
        hip.sync_stream(&stream)?;
        let got = read_u16(bufs.get("c").unwrap(), m * n)?;
        let (diffs, max_abs) = bf16_diff_stats(&got, &want);
        println!("selftest [2/4 GDN sig+hadi8->W8 M={m}]: diffs={diffs}/{} max_abs={max_abs:.6}", m * n);
        ensure!(max_abs < 0.05, "GDN sig+hadi8 parity failed: max_abs={max_abs}");
    }

    // 3. Attention gate + Had32 + A-tiled INT8 (`attn_gate_quant_hadi8_t256_tiled1`) -> W8 GEMM
    {
        let (m, n, k, gs) = (8usize, H, NQ * HD, QKV);
        let core_f: Vec<f32> = (0..m * k).map(|_| rng.f32_signed(1.5)).collect();
        let proj_f: Vec<f32> = (0..m * gs).map(|_| rng.f32_signed(2.0)).collect();
        let had_t: Vec<f32> = (0..k).map(|_| 0.5 + rng.f32_signed(0.3).abs()).collect();
        let w_codes: Vec<i8> = (0..n * k).map(|_| rng.i8_range(-100, 100)).collect();
        let ws: Vec<f32> = (0..n).map(|_| 0.01 + rng.f32_signed(0.02).abs()).collect();
        let (core_u16, core_b) = to_bf16_bytes(&core_f);
        let (proj_u16, proj_b) = to_bf16_bytes(&proj_f);

        let mut q_ref = Vec::with_capacity(m * k);
        let mut s_ref = Vec::with_capacity(m);
        for r in 0..m {
            let mut nv = vec![0.0f32; k];
            for h in 0..NQ {
                for o in 0..HD {
                    let cv = bf16_to_f32(core_u16[r * k + h * HD + o]);
                    let gv = bf16_to_f32(proj_u16[r * gs + h * 2 * HD + HD + o]);
                    let sig = bf16_to_f32(f32_to_bf16_rne(1.0f32 / (1.0f32 + (-gv).exp())));
                    nv[h * HD + o] = bf16_to_f32(f32_to_bf16_rne(cv * sig));
                }
            }
            let (q, sc) = cpu_quant_hadi8_row(&nv, &had_t, true);
            q_ref.extend(q);
            s_ref.push(sc);
        }
        let want = cpu_gemm_iu8(&q_ref, &s_ref, &w_codes, &ws, m, n, k, true);

        let mut bufs = BTreeMap::new();
        bufs.insert("core".into(), upload(&core_b)?);
        bufs.insert("proj".into(), upload(&proj_b)?);
        bufs.insert("had_t".into(), upload(&f32_bytes(&had_t))?);
        bufs.insert("q".into(), alloc_zero(m.div_ceil(16) * 16 * k)?);
        bufs.insert("as".into(), alloc_zero(m * 4)?);
        bufs.insert("w".into(), upload(&pack_i8_row_frag(&w_codes, n, k)?)?);
        bufs.insert("ws".into(), upload(&f32_bytes(&ws))?);
        bufs.insert("c".into(), alloc_zero(m * n * 2)?);

        let dg0 = mk_desc(
            "attn_glue_hadi8",
            "attn_gate_quant_hadi8_t256_tiled1",
            [m as u32, 1, 1],
            256,
            abi::SIG_ATTN_GATE_QUANT_HAD,
            vec![
                buf_arg("core"),
                buf_arg("proj"),
                buf_arg("q"),
                buf_arg("as"),
                i32_arg(k as i64),
                i32_arg(HD as i64),
                i32_arg(gs as i64),
                buf_arg("had_t"),
            ],
        )?;
        run_d(&stream, &ctx, &mut launcher, &bufs, &dg0)?;
        let dg1 = mk_desc(
            "macaq_iu8",
            "macaq_iu8_dec_w8_tm1",
            [(n / 128) as u32, 1, 1],
            256,
            abi::SIG_MACAQ_IU8_DEC,
            vec![
                buf_arg("q"),
                buf_arg("w"),
                buf_arg("as"),
                buf_arg("ws"),
                null_arg("null"),
                null_arg("null"),
                buf_arg("c"),
                i32_arg(m as i64),
                i32_arg(n as i64),
                i32_arg(k as i64),
            ],
        )?;
        run_d(&stream, &ctx, &mut launcher, &bufs, &dg1)?;
        hip.sync_stream(&stream)?;
        let got = read_u16(bufs.get("c").unwrap(), m * n)?;
        let (diffs, max_abs) = bf16_diff_stats(&got, &want);
        println!("selftest [3/4 QSA gate+hadi8->W8 M={m}]: diffs={diffs}/{} max_abs={max_abs:.6}", m * n);
        ensure!(max_abs < 0.05, "QSA gate+hadi8 parity failed: max_abs={max_abs}");
    }

    // 4. Full EP2 MoE MACaQ chain (`macfn3_tok_hadi8_t256` -> GateUp -> `macfn3_silu_hadi8_t64` -> Down -> combine)
    //    at Qwen4's exact dimensions (H=2048, INTERMEDIATE=512, 128 local + 1 shared expert, M=1 and M=8).
    {
        let n_local = LOCAL_EXPERTS + 1; // 128 routed + 1 shared
        let had_t_gu: Vec<f32> = (0..H).map(|_| 0.5 + rng.f32_signed(0.3).abs()).collect();
        // Build 3 distinct experts (routed 0, routed 1, shared 128) and reuse expert 0 for remaining slots
        let mut gu_w_all = Vec::new();
        let mut gu_ws_all = Vec::new();
        let mut dn_w_all = Vec::new();
        let mut dn_ws_all = Vec::new();
        let mut dn_tdn_all = Vec::new();
        let mut bufs = BTreeMap::new();
        for idx in 0..3usize {
            let gu_c: Vec<i8> = (0..2 * INTERMEDIATE * H).map(|_| rng.i8_range(-8, 7)).collect();
            let gu_ws: Vec<f32> = (0..2 * INTERMEDIATE).map(|_| 0.02 + rng.f32_signed(0.02).abs()).collect();
            let dn_c: Vec<i8> = (0..H * INTERMEDIATE).map(|_| rng.i8_range(-8, 7)).collect();
            let dn_ws: Vec<f32> = (0..H).map(|_| 0.02 + rng.f32_signed(0.02).abs()).collect();
            let tdn: Vec<f32> = (0..INTERMEDIATE).map(|_| 0.5 + rng.f32_signed(0.3).abs()).collect();
            bufs.insert(format!("e{idx}.gu.w"), upload(&pack_i4_row_frag(&gu_c, 2 * INTERMEDIATE, H)?)?);
            bufs.insert(format!("e{idx}.gu.ws"), upload(&f32_bytes(&gu_ws))?);
            bufs.insert(format!("e{idx}.dn.w"), upload(&pack_i4_row_frag(&dn_c, H, INTERMEDIATE)?)?);
            bufs.insert(format!("e{idx}.dn.ws"), upload(&f32_bytes(&dn_ws))?);
            bufs.insert(format!("e{idx}.dn.tdn"), upload(&f32_bytes(&tdn))?);
            gu_w_all.push(gu_c);
            gu_ws_all.push(gu_ws);
            dn_w_all.push(dn_c);
            dn_ws_all.push(dn_ws);
            dn_tdn_all.push(tdn);
        }
        let mut xgu = Vec::with_capacity(n_local * 24);
        let mut xdn = Vec::with_capacity(n_local * 24);
        for local in 0..n_local {
            let idx = if local == LOCAL_EXPERTS { 2 } else { local % 2 };
            for a in [
                bufs.get(&format!("e{idx}.gu.w")).unwrap().addr().as_u64(),
                bufs.get(&format!("e{idx}.gu.ws")).unwrap().addr().as_u64(),
                0u64,
            ] {
                xgu.extend_from_slice(&a.to_le_bytes());
            }
            for a in [
                bufs.get(&format!("e{idx}.dn.w")).unwrap().addr().as_u64(),
                bufs.get(&format!("e{idx}.dn.ws")).unwrap().addr().as_u64(),
                bufs.get(&format!("e{idx}.dn.tdn")).unwrap().addr().as_u64(),
            ] {
                xdn.extend_from_slice(&a.to_le_bytes());
            }
        }
        bufs.insert("xgu".into(), upload(&xgu)?);
        bufs.insert("xdn".into(), upload(&xdn)?);
        bufs.insert("t_gu".into(), upload(&f32_bytes(&had_t_gu))?);

        for &m in &[1usize, 8usize] {
            // Craft router logits that deterministically pick experts 0..8 (all local on rank 0!)
            let mut router_f = vec![-10.0f32; m * 256];
            for r in 0..m {
                for e in 0..8 {
                    router_f[r * 256 + e] = 2.0 - 0.1 * e as f32;
                }
            }
            let (_, router_b) = to_bf16_bytes(&router_f);
            let sg_f = vec![0.5f32; m];
            let (sg_u16, sg_b) = to_bf16_bytes(&sg_f);
            let bi_f: Vec<f32> = (0..m * H).map(|_| rng.f32_signed(1.2)).collect();
            let (bi_u16, bi_b) = to_bf16_bytes(&bi_f);

            // Compute exact CPU reference (top-8 softmax weights + sigmoid(sg) shared expert)
            let mut wts = vec![0.0f32; 8];
            let mut wsum = 0.0f32;
            for e in 0..8 {
                let lg = bf16_to_f32(f32_to_bf16_rne(2.0 - 0.1 * e as f32));
                wts[e] = lg.exp();
                wsum += wts[e];
            }
            for w in &mut wts {
                *w /= wsum;
            }
            let mut want = vec![0u16; m * H];
            for r in 0..m {
                let row_f: Vec<f32> = bi_u16[r * H..(r + 1) * H].iter().map(|&b| bf16_to_f32(b)).collect();
                let (q_tok, s_tok) = cpu_quant_hadi8_row(&row_f, &had_t_gu, false);
                let mut acc_out = vec![0.0f32; H];
                // 8 routed experts + 1 shared expert
                let mut eval_exp = |idx: usize, wt: f32| {
                    let gu = cpu_gemm_iu8(&q_tok, &[s_tok], &gu_w_all[idx], &gu_ws_all[idx], 1, 2 * INTERMEDIATE, H, false);
                    let mut sv = vec![0.0f32; INTERMEDIATE];
                    for j in 0..INTERMEDIATE {
                        let g = bf16_to_f32(gu[j]);
                        let u = bf16_to_f32(gu[INTERMEDIATE + j]);
                        let s = g / (1.0f32 + (-g).exp());
                        sv[j] = bf16_to_f32(f32_to_bf16_rne(s * u));
                    }
                    let (q_dn, s_dn) = cpu_quant_hadi8_row(&sv, &dn_tdn_all[idx], false);
                    let y = cpu_gemm_iu8(&q_dn, &[s_dn], &dn_w_all[idx], &dn_ws_all[idx], 1, H, INTERMEDIATE, false);
                    for j in 0..H {
                        acc_out[j] += wt * bf16_to_f32(y[j]);
                    }
                };
                for e in 0..8 {
                    eval_exp(e % 2, wts[e]);
                }
                let sgv = bf16_to_f32(sg_u16[r]);
                let sh_wt = 1.0f32 / (1.0f32 + (-sgv).exp());
                eval_exp(2, sh_wt);
                for j in 0..H {
                    want[r * H + j] = f32_to_bf16_rne(acc_out[j]);
                }
            }

            let row_cap = (m * 9).next_multiple_of(16) + 128;
            let tile_cap = (m * 9) + 128;
            let route_blocks = occamy::route_grid(m as u32)[0] as usize;
            bufs.insert("bi".into(), upload(&bi_b)?);
            bufs.insert("bi_q".into(), alloc_zero(m * H)?);
            bufs.insert("bi_s".into(), alloc_zero(m * 4)?);
            bufs.insert("router".into(), upload(&router_b)?);
            bufs.insert("sg".into(), upload(&sg_b)?);
            bufs.insert("r_ids".into(), alloc_zero(m * 8 * 4)?);
            bufs.insert("r_wts".into(), alloc_zero(m * 8 * 4)?);
            bufs.insert("r_pos".into(), alloc_zero(m * 8 * 4)?);
            let rt_buf = alloc_zero(row_cap * 4)?;
            hip.memset(&rt_buf, 0xff, &stream)?;
            bufs.insert("row_tok".into(), rt_buf);
            bufs.insert("row_route".into(), alloc_zero(row_cap * 4)?);
            bufs.insert("te".into(), alloc_zero(tile_cap * 4)?);
            bufs.insert("t0".into(), alloc_zero(tile_cap * 4)?);
            bufs.insert("tr".into(), alloc_zero(tile_cap * 4)?);
            bufs.insert("ecnt".into(), alloc_zero(LOCAL_EXPERTS * 4)?);
            bufs.insert("meta".into(), alloc_zero(64)?);
            bufs.insert("bcnt".into(), alloc_zero(route_blocks * LOCAL_EXPERTS * 4)?);
            bufs.insert("rrank".into(), alloc_zero(m * 8 * 4)?);
            bufs.insert("arr".into(), alloc_zero(4)?);
            bufs.insert("gu".into(), alloc_zero(row_cap * 2 * INTERMEDIATE * 2)?);
            bufs.insert("act_q".into(), alloc_zero(row_cap * INTERMEDIATE)?);
            bufs.insert("act_s".into(), alloc_zero(row_cap * 4)?);
            bufs.insert("y".into(), alloc_zero(row_cap * H * 2)?);
            bufs.insert("mpart".into(), alloc_zero(4 * row_cap * H * 4)?);
            bufs.insert("mcnt".into(), alloc_zero(tile_cap * (H / 128) * 4)?);
            bufs.insert("moe".into(), alloc_zero(m * H * 2)?);

            let gu_ks: u32 = if m == 1 { 4 } else { 1 };
            let dn_ks: u32 = if m == 1 { 2 } else { 1 };
            let d_route = mk_desc(
                "occamy_moe",
                occamy::ROUTE_SYMBOL,
                occamy::route_grid(m as u32),
                256,
                abi::SIG_MOE_ROUTE,
                vec![
                    buf_arg("router"),
                    i32_arg(m as i64),
                    i32_arg(0),
                    i32_arg(LOCAL_EXPERTS as i64),
                    i32_arg(1),
                    i32_arg(1),
                    buf_arg("r_ids"),
                    buf_arg("r_wts"),
                    buf_arg("r_pos"),
                    buf_arg("row_tok"),
                    buf_arg("row_route"),
                    buf_arg("te"),
                    buf_arg("t0"),
                    buf_arg("tr"),
                    buf_arg("ecnt"),
                    buf_arg("meta"),
                    buf_arg("bcnt"),
                    buf_arg("rrank"),
                    buf_arg("arr"),
                ],
            )?;
            let d_tok = mk_desc(
                "moe_macfn3",
                moe::MACFN3_TOK_SYMBOL,
                [m as u32, 1, 1],
                256,
                abi::SIG_MACFN3_TOK,
                vec![
                    buf_arg("bi"),
                    buf_arg("t_gu"),
                    buf_arg("bi_q"),
                    buf_arg("bi_s"),
                    i32_arg(H as i64),
                ],
            )?;
            let d_gu = mk_desc(
                "moe_macfn3",
                &format!("macfn3_i4_bk128_ks{gu_ks}_tm1_g1_pf"),
                [(2 * INTERMEDIATE / 128) as u32, tile_cap as u32, gu_ks],
                256,
                abi::SIG_MOE_GROUPED,
                vec![
                    buf_arg("bi_q"),
                    buf_arg("xgu"),
                    buf_arg("te"),
                    buf_arg("t0"),
                    buf_arg("tr"),
                    buf_arg("row_tok"),
                    buf_arg("meta"),
                    buf_arg("bi_s"),
                    if gu_ks > 1 { buf_arg("mpart") } else { null_arg("moe_part") },
                    if gu_ks > 1 { buf_arg("mcnt") } else { null_arg("moe_cnt") },
                    buf_arg("gu"),
                    i32_arg((2 * INTERMEDIATE) as i64),
                    i32_arg(H as i64),
                    i32_arg(row_cap as i64),
                ],
            )?;
            let d_silu = mk_desc(
                "moe_macfn3",
                moe::MACFN3_SILU_SYMBOL,
                [tile_cap as u32, 1, 1],
                64,
                abi::SIG_MACFN3_SILU,
                vec![
                    buf_arg("gu"),
                    buf_arg("xdn"),
                    buf_arg("te"),
                    buf_arg("t0"),
                    buf_arg("tr"),
                    buf_arg("meta"),
                    buf_arg("act_q"),
                    buf_arg("act_s"),
                    null_arg("null"),
                    i32_arg(INTERMEDIATE as i64),
                ],
            )?;
            let d_dn = mk_desc(
                "moe_macfn3",
                &format!("macfn3_i4_bk64_ks{dn_ks}_tm1_g0_pf"),
                [(H / 128) as u32, tile_cap as u32, dn_ks],
                256,
                abi::SIG_MOE_GROUPED,
                vec![
                    buf_arg("act_q"),
                    buf_arg("xdn"),
                    buf_arg("te"),
                    buf_arg("t0"),
                    buf_arg("tr"),
                    buf_arg("row_tok"),
                    buf_arg("meta"),
                    buf_arg("act_s"),
                    if dn_ks > 1 { buf_arg("mpart") } else { null_arg("moe_part") },
                    if dn_ks > 1 { buf_arg("mcnt") } else { null_arg("moe_cnt") },
                    buf_arg("y"),
                    i32_arg(H as i64),
                    i32_arg(INTERMEDIATE as i64),
                    i32_arg(row_cap as i64),
                ],
            )?;
            let d_comb = mk_desc(
                "occamy_moe",
                occamy::COMBINE_SYMBOL,
                [m as u32, 1, 1],
                256,
                abi::SIG_MOE_COMBINE,
                vec![
                    buf_arg("y"),
                    buf_arg("r_wts"),
                    buf_arg("r_pos"),
                    buf_arg("sg"),
                    buf_arg("meta"),
                    buf_arg("moe"),
                    i32_arg(H as i64),
                ],
            )?;
            for d in [&d_route, &d_tok, &d_gu, &d_silu, &d_dn, &d_comb] {
                run_d(&stream, &ctx, &mut launcher, &bufs, d)?;
            }
            hip.sync_stream(&stream)?;
            let got = read_u16(bufs.get("moe").unwrap(), m * H)?;
            let (diffs, max_abs) = bf16_diff_stats(&got, &want);
            println!(
                "selftest [4/4 EP2 MoE MACaQ M={m} gu_ks={gu_ks} dn_ks={dn_ks}]: diffs={diffs}/{} max_abs={max_abs:.6}",
                m * H
            );
            ensure!(max_abs < 0.15, "MoE MACaQ M={m} parity failed: max_abs={max_abs}");
        }
    }

    println!("qwen4-macaq-selftest: ALL 4 GPU PARITY CHECKS PASSED");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i4_and_i8_frag_roundtrip_matches_kernel_unpack_law() {
        let (n, k) = (32usize, 64usize);
        let mut c4 = vec![0i8; n * k];
        let mut c8 = vec![0i8; n * k];
        for r in 0..n {
            for c in 0..k {
                c4[r * k + c] = (((r * 13 + c * 7) % 16) as i8) - 8;
                c8[r * k + c] = (((r * 31 + c * 17) % 255) as i32 - 127) as i8;
            }
        }
        let p4 = pack_i4_row_frag(&c4, n, k).unwrap();
        let p8 = pack_i8_row_frag(&c8, n, k).unwrap();
        let ksg = k / 16;
        for nt in 0..(n / 16) {
            for kk in 0..ksg {
                for lane in 0..32usize {
                    let row = nt * 16 + (lane & 15);
                    let k0 = kk * 16 + (lane >> 4) * 8;
                    let off4 = (nt * ksg + kk) * 128 + lane * 4;
                    let d = u32::from_le_bytes([p4[off4], p4[off4 + 1], p4[off4 + 2], p4[off4 + 3]]);
                    let lo = (d << 4) & 0xF0F0_F0F0;
                    let hi = d & 0xF0F0_F0F0;
                    for b in 0..4usize {
                        let u_lo = ((lo >> (8 * b)) as i8) / 16;
                        let u_hi = ((hi >> (8 * b)) as i8) / 16;
                        assert_eq!(u_lo, c4[row * k + k0 + b]);
                        assert_eq!(u_hi, c4[row * k + k0 + b + 4]);
                    }
                    let off8 = (nt * ksg + kk) * 256 + lane * 8;
                    for b in 0..8usize {
                        assert_eq!(p8[off8 + b] as i8, c8[row * k + k0 + b]);
                    }
                }
            }
        }
    }

    #[test]
    fn hadamard32_is_orthogonal_involution() {
        let orig: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.1).collect();
        let mut v = orig.clone();
        hadamard32_f32(&mut v);
        hadamard32_f32(&mut v);
        for (a, b) in orig.iter().zip(&v) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn quantize_bf16_hadi8_w8_matches_reference_gemm() {
        let (m, n, k) = (4usize, 64usize, 128usize);
        let mut st: u64 = 0x1234_5678_9abc_def0;
        let mut next_f = |scale: f32| -> f32 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            let u = ((st >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        };
        let a_f: Vec<f32> = (0..m * k).map(|_| next_f(1.5)).collect();
        let w_f: Vec<f32> = (0..n * k).map(|_| next_f(0.8)).collect();
        let (a_u16, _) = to_bf16_bytes(&a_f);
        let (_, w_bytes) = to_bf16_bytes(&w_f);

        let (packed, ws_bytes) = quantize_bf16_hadi8_w8(&w_bytes, n, k).unwrap();
        assert_eq!(packed.len(), n * k);
        assert_eq!(ws_bytes.len(), n * 4);
        let ws: Vec<f32> = ws_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        // Unpack layout 18 back to row-major i8 and verify against BF16 matmul.
        let mut w_q = vec![0i8; n * k];
        let ksg = k / 16;
        for nt in 0..n / 16 {
            for kk in 0..ksg {
                let frag = (nt * ksg + kk) * 256;
                for lane in 0..32usize {
                    let row = nt * 16 + (lane & 15);
                    let k0 = kk * 16 + (lane >> 4) * 8;
                    for b in 0..8usize {
                        w_q[row * k + k0 + b] = packed[frag + lane * 8 + b] as i8;
                    }
                }
            }
        }
        let ones = vec![1.0f32; k];
        let mut q_a = Vec::with_capacity(m * k);
        let mut s_a = Vec::with_capacity(m);
        for r in 0..m {
            let row: Vec<f32> = a_u16[r * k..(r + 1) * k]
                .iter()
                .map(|&u| bf16_to_f32(u))
                .collect();
            let (q, sc) = cpu_quant_hadi8_row(&row, &ones, true);
            q_a.extend(q);
            s_a.push(sc);
        }
        let got = cpu_gemm_iu8(&q_a, &s_a, &w_q, &ws, m, n, k, true);
        let mut sq = 0.0f64;
        for r in 0..m {
            for c in 0..n {
                let mut ref_v = 0.0f32;
                for j in 0..k {
                    ref_v += bf16_to_f32(a_u16[r * k + j]) * w_f[c * k + j];
                }
                let d = bf16_to_f32(got[r * n + c]) - ref_v;
                sq += f64::from(d) * f64::from(d);
            }
        }
        let rmse = (sq / (m * n) as f64).sqrt();
        assert!(rmse < 0.05, "hadi8 W8 RMSE too high: {rmse}");
    }
}
