//! Self-contained DFlash2 Arch A speculative drafter runner for NemoChonk-Nano-95B-A7B-Preview
//! (`tlwu/NemoChonk-Nano-95B-A7B-DFlash2`: 5 Qwen3 layers, `H = 3072`, `16 / 2` heads,
//! `head_dim = 128`, `sliding_window = 2048`, `block_size = 16`, `conv_kernel_size = 2`,
//! `conv_group_size = 16`, `selector_rank = 256`, `selector_top_k = 32`, `tap_mode = "readout"`,
//! `target_layer_ids = [5, 21, 39, 57, 72]`).
//!
//! Runs exclusively on rank 0 (where NemoChonk's `lm_head` resides — zero VRAM on rank 1 and zero
//! cross-rank AllReduce inside drafting). Supports loading from either:
//! * a raw HuggingFace safetensors directory (`config.json` + `model.safetensors` / sharded), OR
//! * a FITQ 2.0 `fitq drafter` folder (`fitq_manifest.json` + sharded `.safetensors`).

#![allow(clippy::too_many_arguments)]

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, ensure, Context};
use saber_exec::{ArgBindings, LaunchCtx, Launcher};
use saber_hip::{DeviceAddr, DevicePtr, HipThread, Job, Stream};
use saber_kernels::abi::{self, SigArg};
use saber_kernels::rules::{ArgValue, LaunchDescriptor, Shape as BindingShape, Slot};
use saber_mem::fitq::{f16_to_f32, f32_to_bf16, resolve_fitq_target, FitqFile};
use saber_model::nemochonk::NemoChonkDflash2Config;
use saber_serve::sampler::{NoiseSource, SeededNoise};
use serde_json::Value;

/// Plugins required in `PluginSet` on rank 0 when `--dflash2` is enabled.
pub const DFLASH2_PLUGINS: &[&str] = &[
    "nemochonk_ops",
    "flashnext_hc",
    "qwen4_dflash",
    "dflash_conv",
    "dflash_walk",
    "ripple_draft",
];

/// Parameters for lossless shared-exponential-race coupled drafting (`temperature > 0`).
#[derive(Clone, Copy, Debug)]
pub struct CoupleParams {
    pub seed: u64,
    pub base_out_pos: u64,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
}

/// Walk a `[steps, top_k, top_k]` conditioned selector score lattice using the shared exponential
/// race `argmax_i (s_i / T - ln E(seed, base_out_pos + d, tok_i))` with `min_p`, `top_k`, `top_p`.
pub fn coupled_selector_walk(
    scores: &[f32],
    cands: &[i64],
    steps: usize,
    sel_topk: usize,
    cp: CoupleParams,
) -> Vec<u32> {
    let mut drafts = Vec::with_capacity(steps);
    let inv_t = 1.0f32 / cp.temperature.max(1e-2);
    let mut prev = 0usize;
    let mut scaled = vec![0.0f32; sel_topk];
    let mut alive = vec![false; sel_topk];
    let mut probs = vec![0.0f64; sel_topk];
    let mut order: Vec<usize> = (0..sel_topk).collect();

    for d in 0..steps {
        let row = &scores[(d * sel_topk + prev) * sel_topk..(d * sel_topk + prev + 1) * sel_topk];
        let ids = &cands[d * sel_topk..(d + 1) * sel_topk];
        let mut max_s = f32::NEG_INFINITY;
        for i in 0..sel_topk {
            let s = row[i] * inv_t;
            scaled[i] = s;
            alive[i] = s.is_finite();
            if s > max_s {
                max_s = s;
            }
            order[i] = i;
        }
        order.sort_by(|&a, &b| {
            scaled[b]
                .total_cmp(&scaled[a])
                .then_with(|| ids[a].cmp(&ids[b]))
        });

        if cp.min_p > 0.0 && max_s.is_finite() {
            let thresh = max_s + cp.min_p.ln();
            for i in 0..sel_topk {
                if scaled[i] < thresh {
                    alive[i] = false;
                }
            }
            alive[order[0]] = true;
        }

        if cp.top_k > 0 && cp.top_k < sel_topk {
            let kth = scaled[order[cp.top_k - 1]];
            for i in 0..sel_topk {
                if scaled[i] < kth {
                    alive[i] = false;
                }
            }
            alive[order[0]] = true;
        }

        if cp.top_p > 0.0 && cp.top_p < 1.0 && max_s.is_finite() {
            let mut sum = 0.0f64;
            for i in 0..sel_topk {
                if alive[i] {
                    let p = f64::from(scaled[i] - max_s).exp();
                    probs[i] = p;
                    sum += p;
                } else {
                    probs[i] = 0.0;
                }
            }
            if sum > 0.0 {
                let target_mass = f64::from(cp.top_p) * sum;
                let mut cum = 0.0f64;
                let mut reached = false;
                for &idx in &order {
                    if !alive[idx] {
                        continue;
                    }
                    if reached {
                        alive[idx] = false;
                    } else {
                        cum += probs[idx];
                        if cum >= target_mass {
                            reached = true;
                        }
                    }
                }
                alive[order[0]] = true;
            }
        }

        let mut noise = SeededNoise::new(cp.seed, cp.base_out_pos + d as u64, 0);
        let mut best_i = order[0];
        let mut best_z = f32::NEG_INFINITY;
        let mut best_id = i64::MAX;
        for i in 0..sel_topk {
            if !alive[i] {
                continue;
            }
            let tok = ids[i];
            let e = noise.exponential(tok as usize);
            let z = scaled[i] - e.ln();
            if z > best_z || (z == best_z && tok < best_id) {
                best_z = z;
                best_i = i;
                best_id = tok;
            }
        }
        drafts.push(ids[best_i] as u32);
        prev = best_i;
    }
    drafts
}

/// Pure-Rust minimal safetensors reader (single file or sharded index) for loading raw BF16
/// HuggingFace drafter checkpoints without external dependencies.
struct SafetensorsDir {
    files: Vec<File>,
    /// tensor_name -> (file_idx, dtype, abs_offset, byte_len)
    map: HashMap<String, (usize, String, u64, u64)>,
}

impl SafetensorsDir {
    fn open(dir: &Path) -> anyhow::Result<Self> {
        let mut shard_paths: Vec<PathBuf> = Vec::new();
        let idx_path = dir.join("model.safetensors.index.json");
        if idx_path.is_file() {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(&idx_path)?)?;
            let wm = v
                .get("weight_map")
                .and_then(Value::as_object)
                .ok_or_else(|| anyhow::anyhow!("invalid weight_map in {}", idx_path.display()))?;
            let mut seen: BTreeMap<String, ()> = BTreeMap::new();
            for val in wm.values() {
                if let Some(s) = val.as_str() {
                    seen.insert(s.to_owned(), ());
                }
            }
            for f in seen.keys() {
                shard_paths.push(dir.join(f));
            }
        } else {
            let single = dir.join("model.safetensors");
            if single.is_file() {
                shard_paths.push(single);
            } else {
                for ent in std::fs::read_dir(dir)? {
                    let p = ent?.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                        shard_paths.push(p);
                    }
                }
                shard_paths.sort();
            }
        }
        ensure!(
            !shard_paths.is_empty(),
            "no .safetensors files found in {}",
            dir.display()
        );

        let mut files = Vec::with_capacity(shard_paths.len());
        let mut map = HashMap::new();
        for (fi, sp) in shard_paths.iter().enumerate() {
            let f = File::open(sp).with_context(|| format!("opening {}", sp.display()))?;
            let flen = f.metadata()?.len();
            ensure!(flen >= 8, "{} too small", sp.display());
            let mut lb = [0u8; 8];
            f.read_exact_at(&mut lb, 0)?;
            let hlen = u64::from_le_bytes(lb);
            let doff = 8 + hlen;
            ensure!(doff <= flen, "{} invalid safetensors header", sp.display());
            let mut hraw = vec![0u8; hlen as usize];
            f.read_exact_at(&mut hraw, 8)?;
            let hdr: Value = serde_json::from_slice(&hraw)?;
            let obj = hdr
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("{} header not object", sp.display()))?;
            for (k, v) in obj {
                if k == "__metadata__" {
                    continue;
                }
                let dt = v
                    .get("dtype")
                    .and_then(Value::as_str)
                    .unwrap_or("BF16")
                    .to_owned();
                let offs = v
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .ok_or_else(|| anyhow::anyhow!("{k}: missing data_offsets"))?;
                let s0 = offs[0].as_u64().unwrap_or(0);
                let s1 = offs[1].as_u64().unwrap_or(0);
                ensure!(doff + s1 <= flen, "{k}: data_offsets out of bounds");
                map.insert(k.clone(), (fi, dt, doff + s0, s1 - s0));
            }
            files.push(f);
        }
        Ok(Self { files, map })
    }

    fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    fn read_bf16(&self, name: &str) -> anyhow::Result<Vec<u8>> {
        let &(fi, ref dt, off, len) = self
            .map
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("dflash2 safetensors missing tensor '{name}'"))?;
        let mut raw = vec![0u8; len as usize];
        self.files[fi].read_exact_at(&mut raw, off)?;
        match dt.as_str() {
            "BF16" => Ok(raw),
            "F32" => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for c in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                Ok(out)
            }
            "F16" => {
                let mut out = Vec::with_capacity(raw.len());
                for c in raw.chunks_exact(2) {
                    let v = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                Ok(out)
            }
            other => bail!("dflash2 tensor '{name}': unsupported dtype {other}"),
        }
    }
}

enum DrafterWeights {
    Fitq(FitqFile),
    Safetensors(SafetensorsDir),
}

impl DrafterWeights {
    fn open(dir: &Path) -> anyhow::Result<Self> {
        if let Some((fp, _)) = resolve_fitq_target(dir) {
            return Ok(Self::Fitq(FitqFile::open(&fp)?));
        }
        Ok(Self::Safetensors(SafetensorsDir::open(dir)?))
    }

    fn has(&self, name: &str) -> bool {
        match self {
            Self::Fitq(f) => f.has(name),
            Self::Safetensors(s) => s.has(name),
        }
    }

    fn read_bf16(&self, name: &str) -> anyhow::Result<Vec<u8>> {
        match self {
            Self::Fitq(f) => Ok(f.decode_tensor_bf16(name)?),
            Self::Safetensors(s) => s.read_bf16(name),
        }
    }

    fn detect_prefix(&self) -> &'static str {
        for pfx in ["", "model.", "draft_model.", "model.language_model."] {
            if self.has(&format!("{pfx}fc.weight")) {
                return pfx;
            }
        }
        ""
    }
}

fn buf(name: &str) -> ArgValue {
    ArgValue::Buffer {
        buffer: name.into(),
    }
}
fn scalar(v: i64) -> ArgValue {
    ArgValue::I32 { ival: v }
}
fn f32_arg(v: f32) -> ArgValue {
    ArgValue::F32 { fval: v }
}

fn desc(
    plugin: &str,
    symbol: &str,
    grid: [u32; 3],
    threads: u32,
    sig: &'static [SigArg],
    values: Vec<ArgValue>,
) -> anyhow::Result<LaunchDescriptor> {
    ensure!(
        sig.len() == values.len(),
        "{symbol}: signature expects {} args, got {}",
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
        op: symbol.into(),
        plugin: plugin.into(),
        kernel: symbol.into(),
        grid,
        block: [threads, 1, 1],
        shared_bytes: 0,
        kernarg_bytes,
        args,
        workspaces: vec![],
        n_launches: 1,
    })
}

fn build_rope_table_bf16(theta: f64, head_dim: usize, max_pos: usize) -> Vec<u8> {
    let half = head_dim / 2;
    let mut out = Vec::with_capacity(max_pos * head_dim * 2);
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / head_dim as f64))
        .collect();
    for pos in 0..max_pos {
        for &freq in &inv_freq {
            let c = (pos as f64 * freq).cos() as f32;
            out.extend_from_slice(&f32_to_bf16(c).to_le_bytes());
        }
        for &freq in &inv_freq {
            let s = (pos as f64 * freq).sin() as f32;
            out.extend_from_slice(&f32_to_bf16(s).to_le_bytes());
        }
    }
    out
}

/// Device-side capture buffers for the 5 target readout taps (`[5, max_chunk, H]` BF16).
pub struct TapCapture {
    /// Target sublayer IDs to capture (e.g. `[5, 21, 39, 57, 72]`).
    pub target_layer_ids: Vec<usize>,
    /// Index of the final readout (`num_target_layers`, e.g. `72`).
    pub final_sublayer_id: usize,
    /// One device buffer `[max_chunk, H]` BF16 per tap.
    pub bufs: Vec<DevicePtr>,
    pub dim: usize,
}

impl TapCapture {
    pub fn alloc(
        hip: &HipThread,
        cfg: &NemoChonkDflash2Config,
        max_chunk: usize,
    ) -> anyhow::Result<Self> {
        let mut bufs = Vec::with_capacity(cfg.target_layer_ids.len());
        let bytes = (max_chunk * cfg.hidden_size * 2) as u64;
        for _ in 0..cfg.target_layer_ids.len() {
            bufs.push(hip.malloc(bytes.max(16))?);
        }
        Ok(Self {
            target_layer_ids: cfg.target_layer_ids.clone(),
            final_sublayer_id: cfg.num_target_layers,
            bufs,
            dim: cfg.hidden_size,
        })
    }

    /// Return the tap slot index (`0..target_layer_ids.len()`) if `sublayer` is captured.
    #[must_use]
    pub fn slot_for_sublayer(&self, sublayer: usize) -> Option<usize> {
        self.target_layer_ids.iter().position(|&id| id == sublayer)
    }

    pub fn record_tap(
        &self,
        hip: &HipThread,
        stream: &Stream,
        slot: usize,
        src: &DevicePtr,
        m: usize,
    ) -> anyhow::Result<()> {
        let bytes = (m * self.dim * 2) as u64;
        hip.run_batch(&[Job::MemcpyD2d {
            dst: &self.bufs[slot],
            dst_offset: 0,
            src,
            src_offset: 0,
            bytes,
            stream,
        }])?;
        Ok(())
    }
}

/// Rank-0 DFlash2 speculative drafter for NemoChonk.
pub struct NemoChonkDflash2 {
    pub config: NemoChonkDflash2Config,
    h: usize,
    inter: usize,
    nq: usize,
    nkv: usize,
    hd: usize,
    q_dim: usize,
    kv_dim: usize,
    qkv_dim: usize,
    block_size: usize,
    draft_steps: usize,
    conv_groups: usize,
    conv_proj: usize,
    sel_rank: usize,
    sel_topk: usize,
    window: usize,
    max_ctx_chunk: usize,
    bufs: BTreeMap<String, DevicePtr>,
    /// Current context length ingested in the sliding-window ring.
    pub ctx_len: usize,
    pub tap_capture: TapCapture,
}

impl NemoChonkDflash2 {
    pub fn load(
        hip: &HipThread,
        stream: &Stream,
        dir: &Path,
        max_ctx: usize,
        max_chunk: usize,
    ) -> anyhow::Result<Self> {
        let t0 = Instant::now();
        let config = NemoChonkDflash2Config::from_dir(dir)
            .with_context(|| format!("loading DFlash2 config from {}", dir.display()))?;
        ensure!(
            config.head_dim == 128
                && config.conv_kernel_size == 2
                && config.conv_group_size == 16
                && config.selector_rank == 256
                && config.selector_top_k == 32
                && config.block_size.is_power_of_two()
                && config.block_size >= 2
                && config.hidden_size % 64 == 0,
            "unsupported NemoChonk DFlash2 geometry: H={} hd={} blk={} conv=({},{}) sel=({},{})",
            config.hidden_size,
            config.head_dim,
            config.block_size,
            config.conv_kernel_size,
            config.conv_group_size,
            config.selector_rank,
            config.selector_top_k,
        );
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let nq = config.num_attention_heads;
        let nkv = config.num_key_value_heads;
        let hd = config.head_dim;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let qkv_dim = q_dim + 2 * kv_dim;
        let block_size = config.block_size;
        let draft_steps = block_size - 1;
        let conv_groups = h / config.conv_group_size;
        let conv_proj = conv_groups * 2 * config.conv_kernel_size;
        let sel_rank = config.selector_rank;
        let sel_topk = config.selector_top_k;
        let window = config.sliding_window;

        let weights = DrafterWeights::open(dir)?;
        let pfx = weights.detect_prefix();
        let mut bufs = BTreeMap::new();
        let mut weight_bytes = 0u64;

        let mut upload = |key: &str, data: &[u8]| -> anyhow::Result<()> {
            let ptr = hip.malloc(data.len().max(16) as u64)?;
            hip.memcpy_h2d_blocking(&ptr, data, stream)?;
            weight_bytes += data.len() as u64;
            bufs.insert(key.to_owned(), ptr);
            Ok(())
        };

        for name in [
            "fc.weight",
            "hidden_norm.weight",
            "norm.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ] {
            let raw = weights.read_bf16(&format!("{pfx}{name}"))?;
            upload(&format!("df.w.{name}"), &raw)?;
        }

        for l in 0..config.num_hidden_layers {
            for leaf in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "self_attn.o_proj.weight",
                "mlp.down_proj.weight",
                "attention_conv.base_kernel",
                "attention_conv.kernel_projection.weight",
                "mlp_conv.base_kernel",
                "mlp_conv.kernel_projection.weight",
            ] {
                let raw = weights.read_bf16(&format!("{pfx}layers.{l}.{leaf}"))?;
                upload(&format!("df.w.layers.{l}.{leaf}"), &raw)?;
            }
            // Fuse [q_proj; k_proj; v_proj] -> qkv.w [qkv_dim, H]
            let mut qkv = weights.read_bf16(&format!("{pfx}layers.{l}.self_attn.q_proj.weight"))?;
            qkv.extend_from_slice(
                &weights.read_bf16(&format!("{pfx}layers.{l}.self_attn.k_proj.weight"))?,
            );
            qkv.extend_from_slice(
                &weights.read_bf16(&format!("{pfx}layers.{l}.self_attn.v_proj.weight"))?,
            );
            upload(&format!("df.w.layers.{l}.self_attn.qkv.w"), &qkv)?;

            // Fuse [gate_proj; up_proj] -> gate_up.w [2 * inter, H]
            let mut gu = weights.read_bf16(&format!("{pfx}layers.{l}.mlp.gate_proj.weight"))?;
            gu.extend_from_slice(
                &weights.read_bf16(&format!("{pfx}layers.{l}.mlp.up_proj.weight"))?,
            );
            upload(&format!("df.w.layers.{l}.mlp.gate_up.w"), &gu)?;
        }

        let rope_bytes = build_rope_table_bf16(config.rope_theta, hd, max_ctx + block_size + 32);
        let rope_ptr = hip.malloc(rope_bytes.len() as u64)?;
        hip.memcpy_h2d_blocking(&rope_ptr, &rope_bytes, stream)?;
        bufs.insert("df.rope".into(), rope_ptr);

        let mut alloc = |name: &str, bytes: usize| -> anyhow::Result<()> {
            let ptr = hip.malloc(bytes.max(16) as u64)?;
            hip.memset(&ptr, 0, stream)?;
            bufs.insert(name.to_owned(), ptr);
            Ok(())
        };

        // Sliding-window ring KV buffers: [window, NKV, HD] bf16 per layer.
        let ring_bytes = window * nkv * hd * 2;
        for l in 0..config.num_hidden_layers {
            alloc(&format!("df.l{l}.k"), ring_bytes)?;
            alloc(&format!("df.l{l}.v"), ring_bytes)?;
        }

        let max_m = max_chunk.max(block_size);
        let n_taps = config.target_layer_ids.len();
        alloc("df.aux_cat", max_m * n_taps * h * 2)?;
        alloc("df.ctx_proj", max_m * h * 2)?;
        alloc("df.ctx_normed", max_m * h * 2)?;
        alloc("df.ctx_qkv", max_m * qkv_dim * 2)?;
        alloc("df.pos", max_m * 8)?;

        alloc("df.emb", block_size * h * 2)?;
        alloc("df.res0", block_size * h * 2)?;
        alloc("df.res1", block_size * h * 2)?;
        alloc("df.h", block_size * h * 2)?;
        alloc("df.coeff", block_size * conv_proj * 2)?;
        alloc("df.prep", block_size * h * 2)?;
        alloc("df.qkv", block_size * qkv_dim * 2)?;
        alloc("df.q", block_size * q_dim * 2)?;
        alloc("df.k", block_size * kv_dim * 2)?;
        alloc("df.v", block_size * kv_dim * 2)?;
        alloc("df.attn", block_size * q_dim * 2)?;
        alloc("df.o", block_size * q_dim * 2)?;
        alloc("df.o_proj", block_size * h * 2)?;
        alloc("df.oconv", block_size * h * 2)?;
        alloc("df.gu", block_size * 2 * inter * 2)?;
        alloc("df.act", block_size * inter * 2)?;
        alloc("df.dn", block_size * h * 2)?;
        alloc("df.dnconv", block_size * h * 2)?;
        alloc("df.final_h", draft_steps * h * 2)?;

        let max_n = (2 * inter).max(qkv_dim).max(h);
        alloc("df.gemm_part", 4 * max_m * max_n * 4)?;
        alloc("df.gemm_cnt", max_m.div_ceil(16) * max_n.div_ceil(64) * 4)?;

        // Target lm_head output buffer for the 15 draft steps + top-32 selector buffers.
        alloc("df.draft_logits", draft_steps * config.vocab_size * 4)?;
        alloc("df.sel_h", draft_steps * sel_rank * 2)?;
        alloc("df.cand", draft_steps * sel_topk * 8)?;
        alloc("df.unary", draft_steps * sel_topk * 4)?;
        alloc("df.anchor", 4)?;
        alloc("df.scores", draft_steps * sel_topk * sel_topk * 4)?;
        alloc("df.req_state", draft_steps * 4)?;
        alloc("df.walk_toks", draft_steps * 8)?;
        alloc("df.walk_real", draft_steps * sel_topk * 4)?;

        let tap_capture = TapCapture::alloc(hip, &config, max_chunk)?;
        hip.sync_stream(stream)?;
        eprintln!(
            "nemochonk rank0: loaded DFlash2 ({} layers, H={}, block={}, top_k={}, taps={:?}, mode={}, {:.2} MiB weights) in {:.2}s",
            config.num_hidden_layers,
            h,
            block_size,
            sel_topk,
            config.target_layer_ids,
            config.tap_mode,
            weight_bytes as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64(),
        );
        Ok(Self {
            config,
            h,
            inter,
            nq,
            nkv,
            hd,
            q_dim,
            kv_dim,
            qkv_dim,
            block_size,
            draft_steps,
            conv_groups,
            conv_proj,
            sel_rank,
            sel_topk,
            window,
            max_ctx_chunk: max_chunk.min(64),
            bufs,
            ctx_len: 0,
            tap_capture,
        })
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn draft_steps(&self) -> usize {
        self.draft_steps
    }

    pub fn mask_token_id(&self) -> u32 {
        self.config.mask_token_id
    }

    // Preserve physical ring layout even after the sliding window wraps.
    pub(super) fn prefix_buffers(&self) -> Vec<&DevicePtr> {
        let mut rings = Vec::new();
        for l in 0..self.config.num_hidden_layers {
            rings.push(&self.bufs[&format!("df.l{l}.k")]);
            rings.push(&self.bufs[&format!("df.l{l}.v")]);
        }
        rings
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    pub fn final_h_addr(&self) -> DeviceAddr {
        self.bufs["df.final_h"].addr()
    }

    pub fn draft_logits_addr(&self) -> DeviceAddr {
        self.bufs["df.draft_logits"].addr()
    }

    fn addr(&self, name: &str) -> anyhow::Result<DeviceAddr> {
        self.bufs
            .get(name)
            .map(DevicePtr::addr)
            .ok_or_else(|| anyhow::anyhow!("dflash2 missing buffer {name}"))
    }

    fn launch(
        &self,
        stream: &Stream,
        ctx: &LaunchCtx,
        launcher: &mut Launcher,
        d: &LaunchDescriptor,
    ) -> anyhow::Result<()> {
        let mut bindings = ArgBindings::new(BindingShape::new(0, 0, 0));
        for slot in &d.args {
            if let ArgValue::Buffer { buffer } = &slot.value {
                bindings.bind(buffer, self.addr(buffer)?);
            }
        }
        launcher.launch(ctx, d, &bindings, stream)?;
        Ok(())
    }

    fn bf16_gemm(
        &self,
        stream: &Stream,
        ctx: &LaunchCtx,
        launcher: &mut Launcher,
        a: &str,
        w: &str,
        c: &str,
        m: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let (symbol, rows_tile, cols_tile, threads, splits) = if m <= 16 {
            let sp = if k % 64 == 0 && k >= 256 { 4 } else { 1 };
            ("fn_bgemm_sk_m16", 16usize, 64usize, 128u32, sp)
        } else if m <= 32 {
            let sp = if k % 32 == 0 && k >= 256 { 2 } else { 1 };
            ("fn_bgemm_sk_m32", 32, 64, 128, sp)
        } else {
            let sp = if k % 32 == 0 && k >= 256 { 2 } else { 1 };
            ("fn_bgemm_sk_m64", 64, 64, 128, sp)
        };
        let grid = [
            n.div_ceil(cols_tile) as u32,
            m.div_ceil(rows_tile) as u32,
            splits as u32,
        ];
        let d = desc(
            "flashnext_hc",
            symbol,
            grid,
            threads,
            abi::SIG_FN_BGEMM_SK,
            vec![
                buf(a),
                buf(w),
                buf("df.gemm_part"),
                buf("df.gemm_cnt"),
                buf(c),
                scalar(m as i64),
                scalar(n as i64),
                scalar(k as i64),
            ],
        )?;
        self.launch(stream, ctx, launcher, &d)
    }

    /// Ingest the first `n_tokens` captured target readout taps from `self.tap_capture` at
    /// positions `start_pos..start_pos + n_tokens` into the sliding-window KV ring.
    pub fn ingest_captured(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx,
        launcher: &mut Launcher,
        start_pos: usize,
        n_tokens: usize,
    ) -> anyhow::Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        let n_taps = self.tap_capture.bufs.len();
        let skip = n_tokens.saturating_sub(self.window);
        let row_bytes = (self.h * 2) as u64;
        let cat_stride = (n_taps * self.h * 2) as u64;

        let mut done = skip;
        while done < n_tokens {
            let chunk = (n_tokens - done).min(self.max_ctx_chunk);
            let mut pos_bytes = Vec::with_capacity(chunk * 8);
            for i in 0..chunk {
                pos_bytes.extend_from_slice(&((start_pos + done + i) as i64).to_le_bytes());
            }
            hip.memcpy_h2d_at_blocking(&self.bufs["df.pos"], 0, &pos_bytes, stream)?;

            let mut jobs = Vec::with_capacity(chunk * n_taps);
            for r in 0..chunk {
                for t_idx in 0..n_taps {
                    jobs.push(Job::MemcpyD2d {
                        dst: &self.bufs["df.aux_cat"],
                        dst_offset: r as u64 * cat_stride + t_idx as u64 * row_bytes,
                        src: &self.tap_capture.bufs[t_idx],
                        src_offset: (done + r) as u64 * row_bytes,
                        bytes: row_bytes,
                        stream,
                    });
                }
            }
            hip.run_batch(&jobs)?;

            // fc: [chunk, n_taps * H] -> [chunk, H]
            self.bf16_gemm(
                stream,
                ctx,
                launcher,
                "df.aux_cat",
                "df.w.fc.weight",
                "df.ctx_proj",
                chunk,
                self.h,
                n_taps * self.h,
            )?;
            let rms = desc(
                "qwen4_dflash",
                "q4_dflash_rms_bf16",
                [chunk as u32, 1, 1],
                256,
                abi::SIG_Q4_DF_RMS,
                vec![
                    buf("df.ctx_proj"),
                    buf("df.w.hidden_norm.weight"),
                    buf("df.ctx_normed"),
                    scalar(chunk as i64),
                    scalar(self.h as i64),
                    f32_arg(self.config.rms_norm_eps),
                ],
            )?;
            self.launch(stream, ctx, launcher, &rms)?;

            for l in 0..self.config.num_hidden_layers {
                self.bf16_gemm(
                    stream,
                    ctx,
                    launcher,
                    "df.ctx_normed",
                    &format!("df.w.layers.{l}.self_attn.qkv.w"),
                    "df.ctx_qkv",
                    chunk,
                    self.qkv_dim,
                    self.h,
                )?;
                let store = desc(
                    "qwen4_dflash",
                    "q4_dflash_ctx_kv_store_h128",
                    [chunk as u32, self.nkv as u32, 1],
                    32,
                    abi::SIG_Q4_DF_CTX_KV,
                    vec![
                        buf("df.ctx_qkv"),
                        buf(&format!("df.w.layers.{l}.self_attn.k_norm.weight")),
                        buf("df.rope"),
                        buf("df.pos"),
                        buf(&format!("df.l{l}.k")),
                        buf(&format!("df.l{l}.v")),
                        scalar(chunk as i64),
                        scalar(self.nq as i64),
                        scalar(self.nkv as i64),
                        scalar(self.window as i64),
                        f32_arg(self.config.rms_norm_eps),
                    ],
                )?;
                self.launch(stream, ctx, launcher, &store)?;
            }
            done += chunk;
        }
        self.ctx_len = start_pos + n_tokens;
        Ok(())
    }

    /// Run the 5-layer DFlash2 block-16 forward pass on `emb_bf16_bytes` (`[16, H]` BF16 for
    /// `[anchor, mask, ..., mask]`) at positions `[ctx_len .. ctx_len + 16)`.
    /// Leaves the 15 final-normed draft hidden states in `df.final_h` (`[15, H]` BF16).
    pub fn forward_block(
        &self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx,
        launcher: &mut Launcher,
        emb_bf16_bytes: &[u8],
    ) -> anyhow::Result<()> {
        let eps = self.config.rms_norm_eps;
        let bs = self.block_size;
        ensure!(emb_bf16_bytes.len() == bs * self.h * 2);

        let mut pos_bytes = Vec::with_capacity(bs * 8);
        for i in 0..bs {
            pos_bytes.extend_from_slice(&((self.ctx_len + i) as i64).to_le_bytes());
        }
        hip.memcpy_h2d_at_blocking(&self.bufs["df.pos"], 0, &pos_bytes, stream)?;
        hip.memcpy_h2d_at_blocking(&self.bufs["df.res0"], 0, emb_bf16_bytes, stream)?;

        let ln0 = desc(
            "qwen4_dflash",
            "q4_dflash_rms_bf16",
            [bs as u32, 1, 1],
            256,
            abi::SIG_Q4_DF_RMS,
            vec![
                buf("df.res0"),
                buf("df.w.layers.0.input_layernorm.weight"),
                buf("df.h"),
                scalar(bs as i64),
                scalar(self.h as i64),
                f32_arg(eps),
            ],
        )?;
        self.launch(stream, ctx, launcher, &ln0)?;

        let conv_grid = [(bs * self.h / 4).div_ceil(128) as u32, 1, 1];
        for l in 0..self.config.num_hidden_layers {
            // 1. Attention conv prepare
            self.bf16_gemm(
                stream,
                ctx,
                launcher,
                "df.h",
                &format!("df.w.layers.{l}.attention_conv.kernel_projection.weight"),
                "df.coeff",
                bs,
                self.conv_proj,
                self.h,
            )?;
            let ac_prep = desc(
                "dflash_conv",
                "dflash_grouped_conv_t2g16",
                conv_grid,
                128,
                abi::SIG_DFLASH_CONV,
                vec![
                    buf("df.h"),
                    buf("df.coeff"),
                    buf(&format!("df.w.layers.{l}.attention_conv.base_kernel")),
                    buf("df.prep"),
                    scalar(bs as i64),
                    scalar(self.h as i64),
                    scalar(self.conv_groups as i64),
                    scalar(bs as i64),
                    scalar(0),
                ],
            )?;
            self.launch(stream, ctx, launcher, &ac_prep)?;

            // 2. QKV + QK norm/RoPE + causal sliding-window GQA8 attention + o_proj
            self.bf16_gemm(
                stream,
                ctx,
                launcher,
                "df.prep",
                &format!("df.w.layers.{l}.self_attn.qkv.w"),
                "df.qkv",
                bs,
                self.qkv_dim,
                self.h,
            )?;
            let qk = desc(
                "qwen4_dflash",
                "q4_dflash_qk_rope_h128",
                [bs as u32, (self.nq + 2 * self.nkv) as u32, 1],
                32,
                abi::SIG_Q4_DF_QK_ROPE,
                vec![
                    buf("df.qkv"),
                    buf(&format!("df.w.layers.{l}.self_attn.q_norm.weight")),
                    buf(&format!("df.w.layers.{l}.self_attn.k_norm.weight")),
                    buf("df.rope"),
                    buf("df.pos"),
                    buf("df.q"),
                    buf("df.k"),
                    buf("df.v"),
                    scalar(bs as i64),
                    scalar(self.nq as i64),
                    scalar(self.nkv as i64),
                    f32_arg(eps),
                ],
            )?;
            self.launch(stream, ctx, launcher, &qk)?;
            let attn = desc(
                "qwen4_dflash",
                "q4_dflash_attn_h128_gqa8_causal_w8",
                [bs as u32, self.nq as u32, 1],
                256,
                abi::SIG_Q4_DF_ATTN,
                vec![
                    buf("df.q"),
                    buf(&format!("df.l{l}.k")),
                    buf(&format!("df.l{l}.v")),
                    buf("df.k"),
                    buf("df.v"),
                    buf("df.attn"),
                    buf("df.pos"),
                    scalar(bs as i64),
                    scalar(self.nq as i64),
                    scalar(self.nkv as i64),
                    scalar(self.window as i64),
                ],
            )?;
            self.launch(stream, ctx, launcher, &attn)?;
            self.bf16_gemm(
                stream,
                ctx,
                launcher,
                "df.attn",
                &format!("df.w.layers.{l}.self_attn.o_proj.weight"),
                "df.o_proj",
                bs,
                self.h,
                self.q_dim,
            )?;

            // 3. Attention conv finish + residual add + post_attention_layernorm
            let ac_fin = desc(
                "dflash_conv",
                "dflash_grouped_conv_t2g16",
                conv_grid,
                128,
                abi::SIG_DFLASH_CONV,
                vec![
                    buf("df.o_proj"),
                    buf("df.coeff"),
                    buf(&format!("df.w.layers.{l}.attention_conv.base_kernel")),
                    buf("df.oconv"),
                    scalar(bs as i64),
                    scalar(self.h as i64),
                    scalar(self.conv_groups as i64),
                    scalar(bs as i64),
                    scalar(1),
                ],
            )?;
            self.launch(stream, ctx, launcher, &ac_fin)?;
            let add_ln1 = desc(
                "qwen4_dflash",
                "q4_dflash_add_rms_bf16",
                [bs as u32, 1, 1],
                256,
                abi::SIG_Q4_DF_ADD_RMS,
                vec![
                    buf("df.oconv"),
                    buf("df.res0"),
                    buf(&format!("df.w.layers.{l}.post_attention_layernorm.weight")),
                    buf("df.h"),
                    buf("df.res1"),
                    scalar(bs as i64),
                    scalar(self.h as i64),
                    f32_arg(eps),
                ],
            )?;
            self.launch(stream, ctx, launcher, &add_ln1)?;

            // 4. MLP conv prepare + SwiGLU MLP + MLP conv finish + residual add + next norm
            self.bf16_gemm(
                stream,
                ctx,
                launcher,
                "df.h",
                &format!("df.w.layers.{l}.mlp_conv.kernel_projection.weight"),
                "df.coeff",
                bs,
                self.conv_proj,
                self.h,
            )?;
            let mc_prep = desc(
                "dflash_conv",
                "dflash_grouped_conv_t2g16",
                conv_grid,
                128,
                abi::SIG_DFLASH_CONV,
                vec![
                    buf("df.h"),
                    buf("df.coeff"),
                    buf(&format!("df.w.layers.{l}.mlp_conv.base_kernel")),
                    buf("df.prep"),
                    scalar(bs as i64),
                    scalar(self.h as i64),
                    scalar(self.conv_groups as i64),
                    scalar(bs as i64),
                    scalar(0),
                ],
            )?;
            self.launch(stream, ctx, launcher, &mc_prep)?;
            self.bf16_gemm(
                stream,
                ctx,
                launcher,
                "df.prep",
                &format!("df.w.layers.{l}.mlp.gate_up.w"),
                "df.gu",
                bs,
                2 * self.inter,
                self.h,
            )?;
            let swiglu = desc(
                "qwen4_dflash",
                "q4_dflash_swiglu_bf16",
                [(bs * self.inter).div_ceil(256) as u32, 1, 1],
                256,
                abi::SIG_Q4_DF_SWIGLU,
                vec![
                    buf("df.gu"),
                    buf("df.act"),
                    scalar(bs as i64),
                    scalar(self.inter as i64),
                ],
            )?;
            self.launch(stream, ctx, launcher, &swiglu)?;
            self.bf16_gemm(
                stream,
                ctx,
                launcher,
                "df.act",
                &format!("df.w.layers.{l}.mlp.down_proj.weight"),
                "df.dn",
                bs,
                self.h,
                self.inter,
            )?;
            let mc_fin = desc(
                "dflash_conv",
                "dflash_grouped_conv_t2g16",
                conv_grid,
                128,
                abi::SIG_DFLASH_CONV,
                vec![
                    buf("df.dn"),
                    buf("df.coeff"),
                    buf(&format!("df.w.layers.{l}.mlp_conv.base_kernel")),
                    buf("df.dnconv"),
                    scalar(bs as i64),
                    scalar(self.h as i64),
                    scalar(self.conv_groups as i64),
                    scalar(bs as i64),
                    scalar(1),
                ],
            )?;
            self.launch(stream, ctx, launcher, &mc_fin)?;
            let next_ln = if l + 1 < self.config.num_hidden_layers {
                format!("df.w.layers.{}.input_layernorm.weight", l + 1)
            } else {
                "df.w.norm.weight".into()
            };
            let add_ln2 = desc(
                "qwen4_dflash",
                "q4_dflash_add_rms_bf16",
                [bs as u32, 1, 1],
                256,
                abi::SIG_Q4_DF_ADD_RMS,
                vec![
                    buf("df.dnconv"),
                    buf("df.res1"),
                    buf(&next_ln),
                    buf("df.h"),
                    buf("df.res0"),
                    scalar(bs as i64),
                    scalar(self.h as i64),
                    f32_arg(eps),
                ],
            )?;
            self.launch(stream, ctx, launcher, &add_ln2)?;
        }

        // Copy rows 1..block_size (draft_steps positions) into df.final_h [draft_steps, H].
        hip.run_batch(&[Job::MemcpyD2d {
            dst: &self.bufs["df.final_h"],
            dst_offset: 0,
            src: &self.bufs["df.h"],
            src_offset: (self.h * 2) as u64,
            bytes: (self.draft_steps * self.h * 2) as u64,
            stream,
        }])?;
        Ok(())
    }

    /// After target `lm_head` has populated `df.draft_logits` (`[draft_steps, vocab_size]` f32),
    /// run top-32 selection + candidate selector scoring + greedy or coupled path walk to produce
    /// `draft_steps` proposed token IDs.
    pub fn select_drafts(
        &self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx,
        launcher: &mut Launcher,
        anchor: u32,
        couple: Option<CoupleParams>,
    ) -> anyhow::Result<Vec<u32>> {
        let steps = self.draft_steps;
        let topk = self.sel_topk;

        // 1. Exact top-32 over df.draft_logits [steps, vocab_size] f32 -> df.unary, df.cand.
        let top = desc(
            "nemochonk_ops",
            "nc_top32_f32",
            [steps as u32, 1, 1],
            256,
            abi::SIG_NC_TOP32_F32,
            vec![
                buf("df.draft_logits"),
                buf("df.unary"),
                buf("df.cand"),
                scalar(steps as i64),
                scalar(self.config.vocab_size as i64),
                scalar(topk as i64),
            ],
        )?;
        self.launch(stream, ctx, launcher, &top)?;

        // 2. Upload anchor token id [1] i32 + hidden_projection [steps, H] -> [steps, 256].
        hip.memcpy_h2d_at_blocking(&self.bufs["df.anchor"], 0, &(anchor as i32).to_le_bytes(), stream)?;
        self.bf16_gemm(
            stream,
            ctx,
            launcher,
            "df.final_h",
            "df.w.candidate_selector.hidden_projection.weight",
            "df.sel_h",
            steps,
            self.sel_rank,
            self.h,
        )?;

        // 3. Score edges [steps, 32, 32] f32 via ripple_draft_score32_r256.
        let score = desc(
            "ripple_draft",
            "ripple_draft_score32_r256",
            [(steps * topk * topk) as u32, 1, 1],
            32,
            abi::SIG_DFLASH_SELECTOR,
            vec![
                buf("df.w.candidate_selector.predecessor_codebook"),
                buf("df.w.candidate_selector.successor_codebook"),
                buf("df.cand"),
                buf("df.anchor"),
                buf("df.unary"),
                buf("df.sel_h"),
                buf("df.scores"),
                scalar(steps as i64),
                scalar(steps as i64),
                scalar(self.sel_rank as i64),
                scalar(topk as i64),
            ],
        )?;
        self.launch(stream, ctx, launcher, &score)?;

        if let Some(cp) = couple {
            let mut score_bytes = vec![0u8; steps * topk * topk * 4];
            let mut cand_bytes = vec![0u8; steps * topk * 8];
            hip.memcpy_d2h_at_blocking(&mut score_bytes, &self.bufs["df.scores"], 0, stream)?;
            hip.memcpy_d2h_at_blocking(&mut cand_bytes, &self.bufs["df.cand"], 0, stream)?;
            let scores: Vec<f32> = score_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let cands: Vec<i64> = cand_bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            Ok(coupled_selector_walk(&scores, &cands, steps, topk, cp))
        } else {
            let walk = desc(
                "dflash_walk",
                "dflash_selector_walk_greedy",
                [1, 1, 1],
                32,
                abi::SIG_DFLASH_WALK,
                vec![
                    buf("df.scores"),
                    buf("df.cand"),
                    buf("df.req_state"),
                    buf("df.walk_toks"),
                    buf("df.walk_real"),
                    scalar(1),
                    scalar(steps as i64),
                    scalar(topk as i64),
                ],
            )?;
            self.launch(stream, ctx, launcher, &walk)?;
            let mut walk_bytes = vec![0u8; steps * 8];
            hip.memcpy_d2h_at_blocking(&mut walk_bytes, &self.bufs["df.walk_toks"], 0, stream)?;
            Ok(walk_bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32)
                .collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coupled_selector_walk_k32_is_deterministic_and_matches_seeded_race() {
        let steps = 15usize;
        let topk = 32usize;
        let mut scores = vec![-100.0f32; steps * topk * topk];
        let mut cands = vec![0i64; steps * topk];
        for d in 0..steps {
            for i in 0..topk {
                cands[d * topk + i] = (1000 * d + i + 10) as i64;
            }
            for prev in 0..topk {
                let base = (d * topk + prev) * topk;
                scores[base] = 5.0;
                scores[base + 1] = 4.95;
                scores[base + 2] = 4.85;
            }
        }
        let cp = CoupleParams {
            seed: 1234,
            base_out_pos: 3,
            temperature: 1.0,
            top_k: 32,
            top_p: 0.95,
            min_p: 0.005,
        };
        let d1 = coupled_selector_walk(&scores, &cands, steps, topk, cp);
        let d2 = coupled_selector_walk(&scores, &cands, steps, topk, cp);
        assert_eq!(d1, d2);
        assert_eq!(d1.len(), steps);

        let mut noise = SeededNoise::new(1234, 3, 0);
        let mut best_id = 0u32;
        let mut best_z = f32::NEG_INFINITY;
        for i in 0..3 {
            let tok = cands[i] as u32;
            let z = scores[i] - noise.exponential(tok as usize).ln();
            if z > best_z {
                best_z = z;
                best_id = tok;
            }
        }
        assert_eq!(d1[0], best_id);
    }
}
