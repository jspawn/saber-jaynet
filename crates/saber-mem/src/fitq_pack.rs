//! Virtual `SBRPACK1` adapter over native `.fitq` containers for Dense 27B (`Qwen3.8-27B` /
//! `qwen3_5`) target checkpoints and 27B D-Flash 2 drafters (`macaq_iu8/1` and `macaq_iu8d/1`).
//!
//! Zero disk repack, zero intermediate files: [`FitqPackSource`] plans the exact `PackHeader` and
//! `PackRecord` table for a given `(rank, tp_size)` from the `.fitq` JSON header in milliseconds,
//! and materializes each record on demand during [`crate::upload::Upload::run`] (streaming straight
//! to VRAM with low peak host RAM).

#![forbid(unsafe_code)]

mod native;

/// On-device mixed-code matrix. Deliberately incompatible with layouts 17 and 18.
pub const DENSE_LAYOUT: u32 = 0x465101;

/// Opt-in until GPU acceptance. Other model families do not use this adapter.
pub fn dense_native() -> bool {
    std::env::var("SABER_DENSE_FITQ").as_deref() == Ok("1")
}

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

use crate::fitq::{
    f32_slice_to_bf16_bytes, f32_to_bf16, fwht_rows_f32, macaq_quantize_had32_l17,
    macaq_quantize_had32_l18, pack_layout17_i4, pack_layout18_i8, FitqFile, FitqKind,
};
use crate::pack::{
    align_up, Dtype, PackError, PackHeader, PackRecord, ShardKind, ALIGN, FORMAT_VERSION,
    HEADER_BYTES, LAYOUT_RAW, RECORD_BYTES,
};

// Layout IDs matching `saber-model::graph` and `saber-kernels::macaq_iu8`.
const LAYOUT_F32_CAST: u32 = 5;
const LAYOUT_BF16_MERGED: u32 = 6;
const LAYOUT_INT2_HEAD: u32 = 9;
const LAYOUT_INT2_HEAD_SCALE: u32 = 10;
const LAYOUT_INT2_HEAD_ZERO: u32 = 11;
const LAYOUT_BF16_FROM_FP8_BLOCK: u32 = 12;
const LAYOUT_ROPE_COS_SIN: u32 = 13;
const LAYOUT_BF16_FROM_FP8_CHANNEL: u32 = 14;
const LAYOUT_IU8_W4: u32 = 17;
const LAYOUT_IU8_W8: u32 = 18;
const LAYOUT_IU8_SCALE: u32 = 19;

const BF16_ONE: u16 = 0x3F80;

/// Detected architecture of a `.fitq` container adapted through [`FitqPackSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitqPackKind {
    /// Dense 27B hybrid GDN + Full-Attention target (`macaq_iu8/1`).
    Dense27bTarget,
    /// Dense 27B D-Flash 2 speculative drafter (`macaq_iu8d/1`).
    Dense27bDraft,
}

#[derive(Debug, Clone)]
enum RecSpec {
    Native(Vec<native::Piece>),
    /// Direct tensor decode to BF16 (replicated).
    Bf16Exact { name: String },
    /// Dim-0 row slice `[r * rows_per_rank .. (r + 1) * rows_per_rank]` decoded to BF16.
    Bf16Dim0Shard { name: String, from_target: bool },
    /// Constant BF16 scalar/vector (`k_scale`, `v_scale`).
    Bf16Const { val: u16, count: usize },
    /// Constant F32 vector of `1.0f32` (`macaq_had32.*_t` / drafter `*.t`).
    F32Ones { count: usize },
    /// Dim-0 slice of a 1D tensor decoded to F32 (`A_log`, `dt_bias`).
    F32Slice {
        name: String,
        start: usize,
        len: usize,
    },
    /// GDN `conv1d.weight` sharded across `(Q, K, V)` segments (`[Q/tp + K/tp + V/tp, 1, 4]`).
    Bf16Conv1dShard {
        name: String,
        q_dim: usize,
        k_dim: usize,
        v_dim: usize,
    },
    /// Column-parallel MACaQ W4/W8 matrix formed by concatenating rank-sharded segments of `sources`.
    /// Each entry is `(tensor_name, segment_split_count)` where `segment_split_count == 1` means
    /// slice the tensor's rows into `tp` equal chunks and take chunk `rank`, and `segment_split_count == 2`
    /// means split the tensor into 2 equal halves first (e.g. fused `gate_up` or `in_proj_ba`) and
    /// take chunk `rank` of each half.
    MacaqColWeight {
        /// `(tensor_name, sub_segments)` where `sub_segments` is a list of row widths inside the tensor
        /// (each independently split across `tp`). Empty `sub_segments` = single segment = full dim0.
        sources: Vec<(String, Vec<usize>)>,
        w8: bool,
        scale_rec_idx: usize,
    },
    /// Row-parallel MACaQ W4/W8 matrix: whole-row Hadamard-32 scale over full `K`, columns sliced
    /// to `[rank * (K/tp) .. (rank + 1) * (K/tp)]`.
    MacaqRowWeight {
        source: String,
        w8: bool,
        scale_rec_idx: usize,
    },
    /// Replicated MACaQ W4/W8 matrix (no sharding, e.g. drafter `aux_hidden_projection`).
    MacaqRepWeight {
        source: String,
        w8: bool,
        scale_rec_idx: usize,
    },
    /// Scale record paired with an immediately preceding `Macaq*Weight` record at `owner_idx`.
    MacaqScale { owner_idx: usize },
    /// Drafter `context_kv.kv_projection.w`: stacked per-layer `(k_proj, v_proj)` dim0-sharded BF16.
    DraftKvProjection { prefix: String, layers: usize },
    /// Drafter `context_kv.k_norm.weight`: stacked `[layers, head_dim]` BF16.
    DraftKNormStack { prefix: String, layers: usize },
    /// Drafter `context_kv.rope.cos_sin`: `[max_pos, rotary_dim]` BF16 table.
    DraftRopeCosSin {
        max_pos: u32,
        rotary_dim: u32,
        theta: f64,
    },
    /// Drafter `head.int2.wq` quantized on the fly from `lm_head` (caches `.s` and `.zs`).
    DraftHeadInt2Wq {
        source: String,
        from_target: bool,
        s_rec_idx: usize,
        zs_rec_idx: usize,
    },
    /// Drafter `head.int2.s` or `head.int2.zs` paired with `DraftHeadInt2Wq` at `owner_idx`.
    DraftHeadInt2Aux { owner_idx: usize },
}

/// Virtual `SBRPACK1` source backed by one (or target + drafter) native `.fitq` container.
pub struct FitqPackSource {
    fitq: Arc<FitqFile>,
    target_fitq: Option<Arc<FitqFile>>,
    kind: FitqPackKind,
    rank: u32,
    tp_size: u32,
    header: PackHeader,
    records: Vec<PackRecord>,
    names: Vec<String>,
    specs: Vec<RecSpec>,
    /// Short-lived cache for tiny companion records (per-row f32 scales / int2 head s+zs) computed
    /// alongside their weight record so each matrix is decoded from `.fitq` at most once.
    aux_cache: Mutex<HashMap<usize, Vec<u8>>>,
}

impl std::fmt::Debug for FitqPackSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FitqPackSource")
            .field("path", &self.fitq.path())
            .field("kind", &self.kind)
            .field("rank", &self.rank)
            .field("tp_size", &self.tp_size)
            .field("records", &self.records.len())
            .finish()
    }
}

impl FitqPackSource {
    /// Open `path` (a `.fitq` file or a directory containing one) as a virtual `SBRPACK1` pack for
    /// `(rank, tp_size)`.
    ///
    /// When opening a 27B D-Flash 2 drafter `.fitq` that omits `embed_tokens` or `lm_head`, pass
    /// the target `.fitq` path in `target_fallback` so the shared embedding, exact rerank head, and
    /// int2 draft head are built cleanly from the target container.
    pub fn open(
        path: &Path,
        rank: u32,
        tp_size: u32,
        target_fallback: Option<&Path>,
    ) -> Result<Self, PackError> {
        if tp_size == 0 || rank >= tp_size {
            return Err(PackError::Malformed(format!(
                "invalid rank {rank} for tp_size {tp_size}"
            )));
        }
        let (fp, _) = crate::fitq::resolve_fitq_target(path).ok_or_else(|| {
            PackError::Malformed(format!("{}: not a .fitq source", path.display()))
        })?;
        let fitq =
            Arc::new(FitqFile::open(&fp).map_err(|e| {
                PackError::Malformed(format!("opening fitq {}: {e}", fp.display()))
            })?);
        let target_fitq = match target_fallback.and_then(crate::fitq::resolve_fitq_target) {
            Some((tfp, _)) => Some(Arc::new(FitqFile::open(&tfp).map_err(|e| {
                PackError::Malformed(format!("opening target fitq {}: {e}", tfp.display()))
            })?)),
            None => None,
        };
        let kind = detect_kind(&fitq)?;
        match kind {
            FitqPackKind::Dense27bTarget => {
                let src = build_27b_target(fitq, rank, tp_size)?;
                if dense_native() {
                    native::convert(src)
                } else {
                    Ok(src)
                }
            }
            FitqPackKind::Dense27bDraft => build_27b_draft(fitq, target_fitq, rank, tp_size),
        }
    }

    /// Underlying `.fitq` file.
    #[must_use]
    pub fn fitq(&self) -> &Arc<FitqFile> {
        &self.fitq
    }

    /// Detected model/pack kind.
    #[must_use]
    pub fn kind(&self) -> FitqPackKind {
        self.kind
    }

    /// Synthetic `SBRPACK1` header.
    #[must_use]
    pub fn header(&self) -> &PackHeader {
        &self.header
    }

    /// Synthetic `SBRPACK1` record table.
    #[must_use]
    pub fn records(&self) -> &[PackRecord] {
        &self.records
    }

    /// Record names parallel to [`Self::records`].
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Materialize the exact payload bytes of record `index`.
    pub fn materialize_record(&self, index: usize) -> Result<Vec<u8>, PackError> {
        let rec = self
            .records
            .get(index)
            .ok_or_else(|| PackError::Malformed(format!("record index {index} out of bounds")))?;
        let name = &self.names[index];
        let spec = &self.specs[index];
        let bytes = self.materialize_spec(index, spec).map_err(|e| {
            PackError::Malformed(format!("materializing fitq record `{name}`: {e}"))
        })?;
        if bytes.len() as u64 != rec.length {
            return Err(PackError::Malformed(format!(
                "fitq record `{name}` materialized {} B, planned {} B",
                bytes.len(),
                rec.length
            )));
        }
        Ok(bytes)
    }

    fn materialize_spec(&self, index: usize, spec: &RecSpec) -> Result<Vec<u8>, String> {
        let r = self.rank as usize;
        let tp = self.tp_size as usize;
        match spec {
            RecSpec::Native(parts) => native::gather(&self.fitq, parts),
            RecSpec::Bf16Exact { name } => self
                .fitq
                .decode_tensor_bf16(name)
                .map_err(|e| e.to_string()),
            RecSpec::Bf16Dim0Shard { name, from_target } => {
                let src = self.source_file(*from_target)?;
                let all = src.decode_tensor_bf16(name).map_err(|e| e.to_string())?;
                let t = src.tensor(name).map_err(|e| e.to_string())?;
                let rows = t.shape[0] as usize;
                let row_bytes = all.len() / rows;
                let per = rows / tp;
                Ok(all[r * per * row_bytes..(r + 1) * per * row_bytes].to_vec())
            }
            RecSpec::Bf16Const { val, count } => {
                let b = val.to_le_bytes();
                let mut out = Vec::with_capacity(count * 2);
                for _ in 0..*count {
                    out.extend_from_slice(&b);
                }
                Ok(out)
            }
            RecSpec::F32Ones { count } => {
                let b = 1.0f32.to_le_bytes();
                let mut out = Vec::with_capacity(count * 4);
                for _ in 0..*count {
                    out.extend_from_slice(&b);
                }
                Ok(out)
            }
            RecSpec::F32Slice { name, start, len } => {
                let v = decode_1d_f32(&self.fitq, name)?;
                if start + len > v.len() {
                    return Err(format!(
                        "{name}: slice {}..{} past len {}",
                        start,
                        start + len,
                        v.len()
                    ));
                }
                let mut out = Vec::with_capacity(len * 4);
                for &x in &v[*start..*start + *len] {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                Ok(out)
            }
            RecSpec::Bf16Conv1dShard {
                name,
                q_dim,
                k_dim,
                v_dim,
            } => {
                let all = self
                    .fitq
                    .decode_tensor_bf16(name)
                    .map_err(|e| e.to_string())?;
                let total = q_dim + k_dim + v_dim;
                let row_bytes = all.len() / total;
                let mut out = Vec::with_capacity((total / tp) * row_bytes);
                let mut off = 0usize;
                for &seg in &[q_dim, k_dim, v_dim] {
                    let per = seg / tp;
                    let a = (off + r * per) * row_bytes;
                    let b = a + per * row_bytes;
                    out.extend_from_slice(&all[a..b]);
                    off += seg;
                }
                Ok(out)
            }
            RecSpec::MacaqColWeight {
                sources,
                w8,
                scale_rec_idx,
            } => {
                let mut combined: Vec<f32> = Vec::new();
                let mut k_dim = 0usize;
                let mut n_local = 0usize;
                for (src_name, segs) in sources {
                    let (w, n, k) = self
                        .fitq
                        .decode_matrix_f32(src_name)
                        .map_err(|e| e.to_string())?;
                    if k_dim == 0 {
                        k_dim = k;
                    } else if k_dim != k {
                        return Err(format!("{src_name}: K {k} != {k_dim}"));
                    }
                    if segs.is_empty() {
                        let per = n / tp;
                        combined.extend_from_slice(&w[r * per * k..(r + 1) * per * k]);
                        n_local += per;
                    } else {
                        let mut off = 0usize;
                        for &seg in segs {
                            let per = seg / tp;
                            let a = (off + r * per) * k;
                            let b = a + per * k;
                            combined.extend_from_slice(&w[a..b]);
                            n_local += per;
                            off += seg;
                        }
                    }
                }
                let (packed, scales) = if *w8 {
                    macaq_quantize_had32_l18(&mut combined, n_local, k_dim)
                } else {
                    macaq_quantize_had32_l17(&mut combined, n_local, k_dim)
                };
                self.stash_f32(*scale_rec_idx, &scales);
                Ok(packed)
            }
            RecSpec::MacaqRowWeight {
                source,
                w8,
                scale_rec_idx,
            } => {
                let (mut w, n, k) = self
                    .fitq
                    .decode_matrix_f32(source)
                    .map_err(|e| e.to_string())?;
                let k_local = k / tp;
                let col0 = r * k_local;
                // Whole-row Hadamard-32 scale across full K (identical on all ranks), then slice
                // columns [col0 .. col0 + k_local] for this rank's Layout-17/18 codes.
                fwht_rows_f32(&mut w, n, k, 32);
                let mut scales = vec![0f32; n];
                let mut q_local = vec![0i8; n * k_local];
                let (qmax, qmin) = if *w8 {
                    (127.0f32, -127.0f32)
                } else {
                    (7.0f32, -8.0f32)
                };
                for row in 0..n {
                    let full = &w[row * k..(row + 1) * k];
                    let mut amax = 0f32;
                    for &v in full {
                        amax = amax.max(v.abs());
                    }
                    let s = amax / qmax;
                    scales[row] = s;
                    if s > 0.0 {
                        let inv = 1.0 / s;
                        let dst = &mut q_local[row * k_local..(row + 1) * k_local];
                        for c in 0..k_local {
                            dst[c] =
                                (full[col0 + c] * inv).round_ties_even().clamp(qmin, qmax) as i8;
                        }
                    }
                }
                let packed = if *w8 {
                    pack_layout18_i8(&q_local, n, k_local)
                } else {
                    pack_layout17_i4(&q_local, n, k_local)
                };
                self.stash_f32(*scale_rec_idx, &scales);
                Ok(packed)
            }
            RecSpec::MacaqRepWeight {
                source,
                w8,
                scale_rec_idx,
            } => {
                let (mut w, n, k) = self
                    .fitq
                    .decode_matrix_f32(source)
                    .map_err(|e| e.to_string())?;
                let (packed, scales) = if *w8 {
                    macaq_quantize_had32_l18(&mut w, n, k)
                } else {
                    macaq_quantize_had32_l17(&mut w, n, k)
                };
                self.stash_f32(*scale_rec_idx, &scales);
                Ok(packed)
            }
            RecSpec::MacaqScale { owner_idx } => {
                if let Some(cached) = self.take_cached(index) {
                    return Ok(cached);
                }
                // Materialize the owner weight to populate our scale cache if queried out-of-order.
                let _ = self.materialize_spec(*owner_idx, &self.specs[*owner_idx])?;
                self.take_cached(index)
                    .ok_or_else(|| format!("scale cache miss for record {index}"))
            }
            RecSpec::DraftKvProjection { prefix, layers } => {
                let mut out = Vec::new();
                for l in 0..*layers {
                    for proj in ["k_proj", "v_proj"] {
                        let name = format!("{prefix}layers.{l}.self_attn.{proj}.weight");
                        let all = self
                            .fitq
                            .decode_tensor_bf16(&name)
                            .map_err(|e| e.to_string())?;
                        let t = self.fitq.tensor(&name).map_err(|e| e.to_string())?;
                        let rows = t.shape[0] as usize;
                        let row_bytes = all.len() / rows;
                        let per = rows / tp;
                        out.extend_from_slice(&all[r * per * row_bytes..(r + 1) * per * row_bytes]);
                    }
                }
                Ok(out)
            }
            RecSpec::DraftKNormStack { prefix, layers } => {
                let mut out = Vec::new();
                for l in 0..*layers {
                    let name = format!("{prefix}layers.{l}.self_attn.k_norm.weight");
                    let b = self
                        .fitq
                        .decode_tensor_bf16(&name)
                        .map_err(|e| e.to_string())?;
                    out.extend_from_slice(&b);
                }
                Ok(out)
            }
            RecSpec::DraftRopeCosSin {
                max_pos,
                rotary_dim,
                theta,
            } => Ok(rope_cos_sin_bf16(*max_pos, *rotary_dim, *theta)),
            RecSpec::DraftHeadInt2Wq {
                source,
                from_target,
                s_rec_idx,
                zs_rec_idx,
            } => {
                let src = self.source_file(*from_target)?;
                let all = src.decode_tensor_bf16(source).map_err(|e| e.to_string())?;
                let t = src.tensor(source).map_err(|e| e.to_string())?;
                let rows = t.shape[0] as usize;
                let k = t.shape[1] as usize;
                let per = rows / tp;
                let row_bytes = k * 2;
                let shard = &all[r * per * row_bytes..(r + 1) * per * row_bytes];
                let (wq, s_bytes, zs_bytes) = quantize_int2_head_bf16(shard, per, k);
                self.stash_bytes(*s_rec_idx, s_bytes);
                self.stash_bytes(*zs_rec_idx, zs_bytes);
                Ok(wq)
            }
            RecSpec::DraftHeadInt2Aux { owner_idx } => {
                if let Some(cached) = self.take_cached(index) {
                    return Ok(cached);
                }
                let _ = self.materialize_spec(*owner_idx, &self.specs[*owner_idx])?;
                self.take_cached(index)
                    .ok_or_else(|| format!("int2 head aux cache miss for record {index}"))
            }
        }
    }

    fn source_file(&self, from_target: bool) -> Result<&FitqFile, String> {
        if from_target {
            self.target_fitq.as_deref().ok_or_else(|| {
                "drafter .fitq omits shared embed/lm_head and no target .fitq was provided"
                    .to_string()
            })
        } else {
            Ok(&self.fitq)
        }
    }

    fn stash_f32(&self, rec_idx: usize, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.stash_bytes(rec_idx, bytes);
    }

    fn stash_bytes(&self, rec_idx: usize, bytes: Vec<u8>) {
        if let Ok(mut g) = self.aux_cache.lock() {
            g.insert(rec_idx, bytes);
        }
    }

    fn take_cached(&self, rec_idx: usize) -> Option<Vec<u8>> {
        self.aux_cache
            .lock()
            .ok()
            .and_then(|mut g| g.remove(&rec_idx))
    }
}

fn detect_kind(fitq: &FitqFile) -> Result<FitqPackKind, PackError> {
    if fitq.has("fc.weight") && fitq.has("hidden_norm.weight") {
        return Ok(FitqPackKind::Dense27bDraft);
    }
    if fitq.has("model.fc.weight") && fitq.has("model.hidden_norm.weight") {
        return Ok(FitqPackKind::Dense27bDraft);
    }
    for prefix in ["model.language_model.", "model."] {
        let is_gdn = fitq.has(&format!("{prefix}layers.0.linear_attn.in_proj_qkv.weight"))
            || fitq.has(&format!("{prefix}layers.0.linear_attn.in_proj_qkvz.weight"));
        let is_moe = fitq.has(&format!("{prefix}layers.0.mlp.experts.0.gate_up"))
            || fitq.has(&format!("{prefix}layers.0.mlp.gate.weight"));
        if is_gdn && !is_moe {
            return Ok(FitqPackKind::Dense27bTarget);
        }
    }
    Err(PackError::Malformed(format!(
        "{}: unrecognized .fitq layout for dense 27B target or drafter",
        fitq.path().display()
    )))
}

struct RecBuilder {
    rank: u32,
    tp_size: u32,
    records: Vec<PackRecord>,
    names: Vec<String>,
    specs: Vec<RecSpec>,
    data_cursor: u64,
    name_cursor: u32,
}

impl RecBuilder {
    fn new(rank: u32, tp_size: u32) -> Self {
        Self {
            rank,
            tp_size,
            records: Vec::new(),
            names: Vec::new(),
            specs: Vec::new(),
            data_cursor: ALIGN,
            name_cursor: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        name: String,
        dtype: Dtype,
        shard_kind: ShardKind,
        layout_id: u32,
        shape: Vec<u64>,
        sha_seed: &[u8],
        spec: RecSpec,
    ) -> usize {
        let idx = self.records.len();
        let elems: u64 = shape.iter().product();
        let length = elems * dtype.bits() / 8;
        let data_off = self.data_cursor;
        self.data_cursor = align_up(data_off + length);
        let name_len = name.len() as u32;
        let name_off = self.name_cursor + 2;
        self.name_cursor += 2 + name_len;

        let mut h = Sha256::new();
        h.update(sha_seed);
        h.update(self.rank.to_le_bytes());
        h.update(self.tp_size.to_le_bytes());
        let sha256: [u8; 32] = h.finalize().into();

        self.records.push(PackRecord {
            name_off,
            name_len,
            rank: self.rank,
            layout_id,
            dtype,
            shard_kind,
            data_off,
            length,
            shape,
            sha256,
            flags: 0,
        });
        self.names.push(name);
        self.specs.push(spec);
        idx
    }

    fn finish(
        mut self,
        fitq: Arc<FitqFile>,
        target_fitq: Option<Arc<FitqFile>>,
        kind: FitqPackKind,
    ) -> FitqPackSource {
        let meta_bytes = HEADER_BYTES as u64
            + self.records.len() as u64 * RECORD_BYTES as u64
            + u64::from(self.name_cursor);
        let data_off = align_up(meta_bytes);
        let shift = data_off - ALIGN;
        if shift > 0 {
            for r in &mut self.records {
                r.data_off += shift;
            }
            self.data_cursor += shift;
        }
        let header = PackHeader {
            format_version: FORMAT_VERSION,
            record_count: self.records.len() as u32,
            table_off: HEADER_BYTES as u64,
            name_blob_off: HEADER_BYTES as u64 + self.records.len() as u64 * RECORD_BYTES as u64,
            name_blob_bytes: u64::from(self.name_cursor),
            data_off,
            file_bytes: self.data_cursor,
            tp_size: self.tp_size,
            rank: self.rank,
            build_unix_seconds: 0,
            plan_hash: [0u8; 32],
            tier_id: [0u8; 32],
            table_sha256: [0u8; 32],
            chunk_blob_off: 0,
            chunk_blob_bytes: 0,
            chunk_blob_sha256: [0u8; 32],
            chunk_bytes: 0,
        };
        FitqPackSource {
            fitq,
            target_fitq,
            kind,
            rank: self.rank,
            tp_size: self.tp_size,
            header,
            records: self.records,
            names: self.names,
            specs: self.specs,
            aux_cache: Mutex::new(HashMap::new()),
        }
    }
}

fn tensor_sha_tag(fitq: &FitqFile, name: &str, domain: &str) -> Vec<u8> {
    let mut seed = Vec::new();
    seed.extend_from_slice(domain.as_bytes());
    seed.push(0);
    if let Ok(t) = fitq.tensor(name) {
        if let Some(s) = &t.sha256 {
            seed.extend_from_slice(s.as_bytes());
        } else {
            seed.extend_from_slice(name.as_bytes());
        }
    } else {
        seed.extend_from_slice(name.as_bytes());
    }
    seed
}

fn is_w8_promoted(fitq: &FitqFile, name: &str) -> bool {
    fitq.tensor(name)
        .map(|t| matches!(t.kind, FitqKind::Plain8 | FitqKind::Exact))
        .unwrap_or(false)
}

fn build_27b_target(
    fitq: Arc<FitqFile>,
    rank: u32,
    tp_size: u32,
) -> Result<FitqPackSource, PackError> {
    let prefix = if fitq.has("model.language_model.embed_tokens.weight") {
        "model.language_model."
    } else {
        "model."
    };
    let tp = u64::from(tp_size);
    let embed_name = format!("{prefix}embed_tokens.weight");
    let embed_t = fitq
        .tensor(&embed_name)
        .map_err(|e| PackError::Malformed(e.to_string()))?;
    let vocab = embed_t.shape[0];
    let hidden = embed_t.shape[1];
    if vocab % tp != 0 {
        return Err(PackError::Malformed(format!(
            "vocab {vocab} not divisible by tp_size {tp_size}"
        )));
    }
    let mut num_layers = 0usize;
    while fitq.has(&format!(
        "{prefix}layers.{num_layers}.input_layernorm.weight"
    )) {
        num_layers += 1;
    }
    if num_layers == 0 {
        return Err(PackError::Malformed(
            "dense 27B .fitq has 0 language layers".into(),
        ));
    }

    let mut b = RecBuilder::new(rank, tp_size);
    let embed_seed = tensor_sha_tag(&fitq, &embed_name, "fitq-shared-embed-bf16");
    b.push(
        "model.language_model.embed_tokens.weight".into(),
        Dtype::BF16,
        ShardKind::Dim0,
        LAYOUT_RAW,
        vec![vocab / tp, hidden],
        &embed_seed,
        RecSpec::Bf16Dim0Shard {
            name: embed_name,
            from_target: false,
        },
    );

    for l in 0..num_layers {
        let lp = format!("{prefix}layers.{l}");
        let out_lp = format!("model.language_model.layers.{l}");
        let in_ln = format!("{lp}.input_layernorm.weight");
        let in_ln_seed = in_ln.as_bytes().to_vec();
        b.push(
            format!("{out_lp}.input_layernorm.weight"),
            Dtype::BF16,
            ShardKind::Replicated,
            LAYOUT_RAW,
            vec![hidden],
            &in_ln_seed,
            RecSpec::Bf16Exact { name: in_ln },
        );
        b.push(
            format!("{out_lp}.macaq_had32.in_t"),
            Dtype::F32,
            ShardKind::Replicated,
            LAYOUT_RAW,
            vec![hidden],
            format!("L{l}.in_t").as_bytes(),
            RecSpec::F32Ones {
                count: hidden as usize,
            },
        );

        let is_gdn = fitq.has(&format!("{lp}.linear_attn.out_proj.weight"));
        if is_gdn {
            // QKVZ: either fused `in_proj_qkvz.weight` or split `in_proj_qkv.weight` + `in_proj_z.weight`.
            let qkv_name = format!("{lp}.linear_attn.in_proj_qkv.weight");
            let z_name = format!("{lp}.linear_attn.in_proj_z.weight");
            let qkvz_name = format!("{lp}.linear_attn.in_proj_qkvz.weight");
            let out_proj_name = format!("{lp}.linear_attn.out_proj.weight");
            let out_t = fitq
                .tensor(&out_proj_name)
                .map_err(|e| PackError::Malformed(e.to_string()))?;
            let v_dim = out_t.shape[1];
            let conv_name = format!("{lp}.linear_attn.conv1d.weight");
            let conv_t = fitq
                .tensor(&conv_name)
                .map_err(|e| PackError::Malformed(e.to_string()))?;
            let conv_dim = conv_t.shape[0];
            let qk_each = (conv_dim - v_dim) / 2;

            let (qkvz_sources, qkvz_n_total) = if fitq.has(&qkvz_name) {
                let t = fitq
                    .tensor(&qkvz_name)
                    .map_err(|e| PackError::Malformed(e.to_string()))?;
                (
                    vec![(
                        qkvz_name,
                        vec![
                            qk_each as usize,
                            qk_each as usize,
                            v_dim as usize,
                            v_dim as usize,
                        ],
                    )],
                    t.shape[0],
                )
            } else {
                let t1 = fitq
                    .tensor(&qkv_name)
                    .map_err(|e| PackError::Malformed(e.to_string()))?;
                let t2 = fitq
                    .tensor(&z_name)
                    .map_err(|e| PackError::Malformed(e.to_string()))?;
                (
                    vec![
                        (
                            qkv_name,
                            vec![qk_each as usize, qk_each as usize, v_dim as usize],
                        ),
                        (z_name, vec![]),
                    ],
                    t1.shape[0] + t2.shape[0],
                )
            };
            let qkvz_n = qkvz_n_total / tp;
            let w_idx = b.records.len();
            b.push(
                format!("layer.{l}.gdn.in_proj_qkvz.wi4"),
                Dtype::U8,
                ShardKind::Dim0Segments,
                LAYOUT_IU8_W4,
                vec![qkvz_n / 16, hidden * 8],
                format!("L{l}.qkvz.wi4").as_bytes(),
                RecSpec::MacaqColWeight {
                    sources: qkvz_sources,
                    w8: false,
                    scale_rec_idx: w_idx + 1,
                },
            );
            b.push(
                format!("layer.{l}.gdn.in_proj_qkvz.wi4s"),
                Dtype::F32,
                ShardKind::Dim0Segments,
                LAYOUT_IU8_SCALE,
                vec![qkvz_n],
                format!("L{l}.qkvz.wi4s").as_bytes(),
                RecSpec::MacaqScale { owner_idx: w_idx },
            );

            // BA: either fused `in_proj_ba.weight` or split `in_proj_b.weight` + `in_proj_a.weight`.
            let b_name = format!("{lp}.linear_attn.in_proj_b.weight");
            let a_name = format!("{lp}.linear_attn.in_proj_a.weight");
            let ba_name = format!("{lp}.linear_attn.in_proj_ba.weight");
            let (ba_sources, ba_total) = if fitq.has(&ba_name) {
                let t = fitq
                    .tensor(&ba_name)
                    .map_err(|e| PackError::Malformed(e.to_string()))?;
                let half = (t.shape[0] / 2) as usize;
                (vec![(ba_name, vec![half, half])], t.shape[0])
            } else {
                let tb = fitq
                    .tensor(&b_name)
                    .map_err(|e| PackError::Malformed(e.to_string()))?;
                let ta = fitq
                    .tensor(&a_name)
                    .map_err(|e| PackError::Malformed(e.to_string()))?;
                (
                    vec![(b_name, vec![]), (a_name, vec![])],
                    tb.shape[0] + ta.shape[0],
                )
            };
            let ba_n = ba_total / tp;
            let w_idx = b.records.len();
            b.push(
                format!("layer.{l}.gdn.in_proj_ba.wi4"),
                Dtype::U8,
                ShardKind::Dim0Segments,
                LAYOUT_IU8_W4,
                vec![ba_n / 16, hidden * 8],
                format!("L{l}.ba.wi4").as_bytes(),
                RecSpec::MacaqColWeight {
                    sources: ba_sources,
                    w8: false,
                    scale_rec_idx: w_idx + 1,
                },
            );
            b.push(
                format!("layer.{l}.gdn.in_proj_ba.wi4s"),
                Dtype::F32,
                ShardKind::Dim0Segments,
                LAYOUT_IU8_SCALE,
                vec![ba_n],
                format!("L{l}.ba.wi4s").as_bytes(),
                RecSpec::MacaqScale { owner_idx: w_idx },
            );

            // conv1d, A_log, dt_bias, norm
            let mut conv_shape = conv_t.shape.clone();
            conv_shape[0] = conv_dim / tp;
            let conv_seed = conv_name.as_bytes().to_vec();
            b.push(
                format!("{out_lp}.linear_attn.conv1d.weight"),
                Dtype::BF16,
                ShardKind::Dim0Segments,
                LAYOUT_RAW,
                conv_shape,
                &conv_seed,
                RecSpec::Bf16Conv1dShard {
                    name: conv_name,
                    q_dim: qk_each as usize,
                    k_dim: qk_each as usize,
                    v_dim: v_dim as usize,
                },
            );
            for pname in ["A_log", "dt_bias"] {
                let full = format!("{lp}.linear_attn.{pname}");
                let pt = fitq
                    .tensor(&full)
                    .map_err(|e| PackError::Malformed(e.to_string()))?;
                let per = (pt.shape[0] / tp) as usize;
                let full_seed = full.as_bytes().to_vec();
                b.push(
                    format!("{out_lp}.linear_attn.{pname}"),
                    Dtype::F32,
                    ShardKind::Dim0,
                    LAYOUT_F32_CAST,
                    vec![per as u64],
                    &full_seed,
                    RecSpec::F32Slice {
                        name: full,
                        start: rank as usize * per,
                        len: per,
                    },
                );
            }
            let norm_name = format!("{lp}.linear_attn.norm.weight");
            let nt = fitq
                .tensor(&norm_name)
                .map_err(|e| PackError::Malformed(e.to_string()))?;
            let norm_seed = norm_name.as_bytes().to_vec();
            b.push(
                format!("{out_lp}.linear_attn.norm.weight"),
                Dtype::BF16,
                ShardKind::Replicated,
                LAYOUT_RAW,
                nt.shape.clone(),
                &norm_seed,
                RecSpec::Bf16Exact { name: norm_name },
            );

            // out_t + out_proj (W8 if preserved plain8/exact, else W4)
            let v_local = v_dim / tp;
            b.push(
                format!("{out_lp}.macaq_had32.out_t"),
                Dtype::F32,
                ShardKind::Dim0,
                LAYOUT_RAW,
                vec![v_local],
                format!("L{l}.out_t").as_bytes(),
                RecSpec::F32Ones {
                    count: v_local as usize,
                },
            );
            let w8 = is_w8_promoted(&fitq, &out_proj_name);
            let (wsuf, ssuf, lid, kmult) = if w8 {
                ("wi8", "wi8s", LAYOUT_IU8_W8, 16)
            } else {
                ("wi4", "wi4s", LAYOUT_IU8_W4, 8)
            };
            let w_idx = b.records.len();
            b.push(
                format!("layer.{l}.gdn.out_proj.{wsuf}"),
                Dtype::U8,
                ShardKind::Dim1,
                lid,
                vec![hidden / 16, v_local * kmult],
                format!("L{l}.gdn.out.{wsuf}").as_bytes(),
                RecSpec::MacaqRowWeight {
                    source: out_proj_name,
                    w8,
                    scale_rec_idx: w_idx + 1,
                },
            );
            b.push(
                format!("layer.{l}.gdn.out_proj.{ssuf}"),
                Dtype::F32,
                ShardKind::Replicated,
                LAYOUT_IU8_SCALE,
                vec![hidden],
                format!("L{l}.gdn.out.{ssuf}").as_bytes(),
                RecSpec::MacaqScale { owner_idx: w_idx },
            );
        } else {
            // Full-Attention layer
            let q_name = format!("{lp}.self_attn.q_proj.weight");
            let k_name = format!("{lp}.self_attn.k_proj.weight");
            let v_name = format!("{lp}.self_attn.v_proj.weight");
            let o_name = format!("{lp}.self_attn.o_proj.weight");
            let qt = fitq
                .tensor(&q_name)
                .map_err(|e| PackError::Malformed(e.to_string()))?;
            let kt = fitq
                .tensor(&k_name)
                .map_err(|e| PackError::Malformed(e.to_string()))?;
            let vt = fitq
                .tensor(&v_name)
                .map_err(|e| PackError::Malformed(e.to_string()))?;
            let ot = fitq
                .tensor(&o_name)
                .map_err(|e| PackError::Malformed(e.to_string()))?;
            let qkv_n = (qt.shape[0] + kt.shape[0] + vt.shape[0]) / tp;
            let w_idx = b.records.len();
            b.push(
                format!("layer.{l}.attn.qkv.wi4"),
                Dtype::U8,
                ShardKind::Dim0Segments,
                LAYOUT_IU8_W4,
                vec![qkv_n / 16, hidden * 8],
                format!("L{l}.qkv.wi4").as_bytes(),
                RecSpec::MacaqColWeight {
                    sources: vec![(q_name, vec![]), (k_name, vec![]), (v_name, vec![])],
                    w8: false,
                    scale_rec_idx: w_idx + 1,
                },
            );
            b.push(
                format!("layer.{l}.attn.qkv.wi4s"),
                Dtype::F32,
                ShardKind::Dim0Segments,
                LAYOUT_IU8_SCALE,
                vec![qkv_n],
                format!("L{l}.qkv.wi4s").as_bytes(),
                RecSpec::MacaqScale { owner_idx: w_idx },
            );

            for nrm in ["q_norm", "k_norm"] {
                let nm = format!("{lp}.self_attn.{nrm}.weight");
                let nt = fitq
                    .tensor(&nm)
                    .map_err(|e| PackError::Malformed(e.to_string()))?;
                let nm_seed = nm.as_bytes().to_vec();
                b.push(
                    format!("{out_lp}.self_attn.{nrm}.weight"),
                    Dtype::BF16,
                    ShardKind::Replicated,
                    LAYOUT_RAW,
                    nt.shape.clone(),
                    &nm_seed,
                    RecSpec::Bf16Exact { name: nm },
                );
            }
            for sc in ["k_scale", "v_scale"] {
                let nm = format!("{lp}.self_attn.{sc}");
                if fitq.has(&nm) {
                    let nm_seed = nm.as_bytes().to_vec();
                    b.push(
                        format!("{out_lp}.self_attn.{sc}"),
                        Dtype::BF16,
                        ShardKind::Replicated,
                        LAYOUT_RAW,
                        vec![1],
                        &nm_seed,
                        RecSpec::Bf16Exact { name: nm },
                    );
                } else {
                    b.push(
                        format!("{out_lp}.self_attn.{sc}"),
                        Dtype::BF16,
                        ShardKind::Replicated,
                        LAYOUT_RAW,
                        vec![1],
                        format!("L{l}.{sc}.one").as_bytes(),
                        RecSpec::Bf16Const {
                            val: BF16_ONE,
                            count: 1,
                        },
                    );
                }
            }

            let o_k_local = ot.shape[1] / tp;
            b.push(
                format!("{out_lp}.macaq_had32.out_t"),
                Dtype::F32,
                ShardKind::Dim0,
                LAYOUT_RAW,
                vec![o_k_local],
                format!("L{l}.out_t").as_bytes(),
                RecSpec::F32Ones {
                    count: o_k_local as usize,
                },
            );
            let w8 = is_w8_promoted(&fitq, &o_name);
            let (wsuf, ssuf, lid, kmult) = if w8 {
                ("wi8", "wi8s", LAYOUT_IU8_W8, 16)
            } else {
                ("wi4", "wi4s", LAYOUT_IU8_W4, 8)
            };
            let w_idx = b.records.len();
            b.push(
                format!("layer.{l}.attn.o_proj.{wsuf}"),
                Dtype::U8,
                ShardKind::Dim1,
                lid,
                vec![hidden / 16, o_k_local * kmult],
                format!("L{l}.o.{wsuf}").as_bytes(),
                RecSpec::MacaqRowWeight {
                    source: o_name,
                    w8,
                    scale_rec_idx: w_idx + 1,
                },
            );
            b.push(
                format!("layer.{l}.attn.o_proj.{ssuf}"),
                Dtype::F32,
                ShardKind::Replicated,
                LAYOUT_IU8_SCALE,
                vec![hidden],
                format!("L{l}.o.{ssuf}").as_bytes(),
                RecSpec::MacaqScale { owner_idx: w_idx },
            );
        }

        // Dense MLP (all layers)
        let post_ln = format!("{lp}.post_attention_layernorm.weight");
        let post_ln_seed = post_ln.as_bytes().to_vec();
        b.push(
            format!("{out_lp}.post_attention_layernorm.weight"),
            Dtype::BF16,
            ShardKind::Replicated,
            LAYOUT_RAW,
            vec![hidden],
            &post_ln_seed,
            RecSpec::Bf16Exact { name: post_ln },
        );
        b.push(
            format!("{out_lp}.macaq_had32.gu_t"),
            Dtype::F32,
            ShardKind::Replicated,
            LAYOUT_RAW,
            vec![hidden],
            format!("L{l}.gu_t").as_bytes(),
            RecSpec::F32Ones {
                count: hidden as usize,
            },
        );
        let gate_name = format!("{lp}.mlp.gate_proj.weight");
        let up_name = format!("{lp}.mlp.up_proj.weight");
        let down_name = format!("{lp}.mlp.down_proj.weight");
        let gt = fitq
            .tensor(&gate_name)
            .map_err(|e| PackError::Malformed(e.to_string()))?;
        let inter = gt.shape[0];
        let inter_local = inter / tp;
        let w_idx = b.records.len();
        b.push(
            format!("layer.{l}.mlp.gate_up.wi4"),
            Dtype::U8,
            ShardKind::Dim0Segments,
            LAYOUT_IU8_W4,
            vec![(2 * inter_local) / 16, hidden * 8],
            format!("L{l}.gu.wi4").as_bytes(),
            RecSpec::MacaqColWeight {
                sources: vec![(gate_name, vec![]), (up_name, vec![])],
                w8: false,
                scale_rec_idx: w_idx + 1,
            },
        );
        b.push(
            format!("layer.{l}.mlp.gate_up.wi4s"),
            Dtype::F32,
            ShardKind::Dim0Segments,
            LAYOUT_IU8_SCALE,
            vec![2 * inter_local],
            format!("L{l}.gu.wi4s").as_bytes(),
            RecSpec::MacaqScale { owner_idx: w_idx },
        );
        b.push(
            format!("{out_lp}.macaq_had32.down_t"),
            Dtype::F32,
            ShardKind::Dim0,
            LAYOUT_RAW,
            vec![inter_local],
            format!("L{l}.down_t").as_bytes(),
            RecSpec::F32Ones {
                count: inter_local as usize,
            },
        );
        let w8 = is_w8_promoted(&fitq, &down_name);
        let (wsuf, ssuf, lid, kmult) = if w8 {
            ("wi8", "wi8s", LAYOUT_IU8_W8, 16)
        } else {
            ("wi4", "wi4s", LAYOUT_IU8_W4, 8)
        };
        let w_idx = b.records.len();
        b.push(
            format!("layer.{l}.mlp.down_proj.{wsuf}"),
            Dtype::U8,
            ShardKind::Dim1,
            lid,
            vec![hidden / 16, inter_local * kmult],
            format!("L{l}.dn.{wsuf}").as_bytes(),
            RecSpec::MacaqRowWeight {
                source: down_name,
                w8,
                scale_rec_idx: w_idx + 1,
            },
        );
        b.push(
            format!("layer.{l}.mlp.down_proj.{ssuf}"),
            Dtype::F32,
            ShardKind::Replicated,
            LAYOUT_IU8_SCALE,
            vec![hidden],
            format!("L{l}.dn.{ssuf}").as_bytes(),
            RecSpec::MacaqScale { owner_idx: w_idx },
        );
    }

    let final_norm = format!("{prefix}norm.weight");
    let final_norm_seed = final_norm.as_bytes().to_vec();
    b.push(
        "model.language_model.norm.weight".into(),
        Dtype::BF16,
        ShardKind::Replicated,
        LAYOUT_RAW,
        vec![hidden],
        &final_norm_seed,
        RecSpec::Bf16Exact { name: final_norm },
    );

    let lm_name = if fitq.has("lm_head.weight") {
        "lm_head.weight".to_string()
    } else {
        format!("{prefix}embed_tokens.weight")
    };
    let lm_seed = tensor_sha_tag(&fitq, &lm_name, "fitq-shared-lm-head-bf16");
    b.push(
        "lm_head.w".into(),
        Dtype::BF16,
        ShardKind::Dim0,
        LAYOUT_BF16_FROM_FP8_CHANNEL,
        vec![vocab / tp, hidden],
        &lm_seed,
        RecSpec::Bf16Dim0Shard {
            name: lm_name,
            from_target: false,
        },
    );

    // Optional contiguous run of `model.visual.*` records at the end (matching `SBRPACK1`).
    let mut vis_names: Vec<String> = fitq
        .tensors
        .keys()
        .filter(|k| k.starts_with("model.visual."))
        .cloned()
        .collect();
    vis_names.sort();
    for vn in vis_names {
        let vt = fitq
            .tensor(&vn)
            .map_err(|e| PackError::Malformed(e.to_string()))?;
        let vn_seed = vn.as_bytes().to_vec();
        b.push(
            vn.clone(),
            Dtype::BF16,
            ShardKind::Replicated,
            LAYOUT_RAW,
            vt.shape.clone(),
            &vn_seed,
            RecSpec::Bf16Exact { name: vn },
        );
    }

    Ok(b.finish(fitq, None, FitqPackKind::Dense27bTarget))
}

fn build_27b_draft(
    fitq: Arc<FitqFile>,
    target_fitq: Option<Arc<FitqFile>>,
    rank: u32,
    tp_size: u32,
) -> Result<FitqPackSource, PackError> {
    let prefix = if fitq.has("fc.weight") { "" } else { "model." };
    let tp = u64::from(tp_size);
    let fc_name = format!("{prefix}fc.weight");
    let fc_t = fitq
        .tensor(&fc_name)
        .map_err(|e| PackError::Malformed(e.to_string()))?;
    let hidden = fc_t.shape[0];
    let aux_in = fc_t.shape[1];

    let mut num_layers = 0usize;
    while fitq.has(&format!(
        "{prefix}layers.{num_layers}.self_attn.q_proj.weight"
    )) {
        num_layers += 1;
    }
    if num_layers == 0 {
        return Err(PackError::Malformed(
            "27B D-Flash 2 .fitq has 0 drafter layers".into(),
        ));
    }

    let k0_t = fitq
        .tensor(&format!("{prefix}layers.0.self_attn.k_proj.weight"))
        .map_err(|e| PackError::Malformed(e.to_string()))?;
    let kn0_t = fitq
        .tensor(&format!("{prefix}layers.0.self_attn.k_norm.weight"))
        .map_err(|e| PackError::Malformed(e.to_string()))?;
    let head_dim = kn0_t.shape[0];
    let kv_local = k0_t.shape[0] / tp;

    // Resolve embed_tokens & lm_head (prefer drafter .fitq, fall back to target .fitq).
    let (embed_name, embed_from_target, vocab) = resolve_shared_tensor(
        &fitq,
        target_fitq.as_deref(),
        &[
            "embed_tokens.weight",
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
        ],
    )?;
    let (lm_name, lm_from_target, _) = resolve_shared_tensor(
        &fitq,
        target_fitq.as_deref(),
        &[
            "lm_head.weight",
            "model.lm_head.weight",
            "model.language_model.embed_tokens.weight",
            "embed_tokens.weight",
        ],
    )?;
    let vocab_local = vocab / tp;

    let mut b = RecBuilder::new(rank, tp_size);
    // 1. aux_hidden_projection.{wi4, wi4s, t}
    let w_idx = b.records.len();
    b.push(
        "aux_hidden_projection.wi4".into(),
        Dtype::U8,
        ShardKind::Replicated,
        LAYOUT_IU8_W4,
        vec![hidden / 16, aux_in * 8],
        b"draft.aux.wi4",
        RecSpec::MacaqRepWeight {
            source: fc_name,
            w8: false,
            scale_rec_idx: w_idx + 1,
        },
    );
    b.push(
        "aux_hidden_projection.wi4s".into(),
        Dtype::F32,
        ShardKind::Replicated,
        LAYOUT_IU8_SCALE,
        vec![hidden],
        b"draft.aux.wi4s",
        RecSpec::MacaqScale { owner_idx: w_idx },
    );
    b.push(
        "aux_hidden_projection.t".into(),
        Dtype::F32,
        ShardKind::Replicated,
        LAYOUT_RAW,
        vec![aux_in],
        b"draft.aux.t",
        RecSpec::F32Ones {
            count: aux_in as usize,
        },
    );

    // 2. context_kv.*
    let hn = format!("{prefix}hidden_norm.weight");
    let hn_seed = hn.as_bytes().to_vec();
    b.push(
        "context_kv.hidden_norm.weight".into(),
        Dtype::BF16,
        ShardKind::Replicated,
        LAYOUT_RAW,
        vec![hidden],
        &hn_seed,
        RecSpec::Bf16Exact { name: hn },
    );
    b.push(
        "context_kv.kv_projection.w".into(),
        Dtype::BF16,
        ShardKind::Dim0Segments,
        LAYOUT_BF16_FROM_FP8_BLOCK,
        vec![num_layers as u64 * 2 * kv_local, hidden],
        b"draft.ctx_kv.proj",
        RecSpec::DraftKvProjection {
            prefix: prefix.to_string(),
            layers: num_layers,
        },
    );
    b.push(
        "context_kv.k_norm.weight".into(),
        Dtype::BF16,
        ShardKind::Replicated,
        LAYOUT_BF16_MERGED,
        vec![num_layers as u64, head_dim],
        b"draft.ctx_kv.knorm",
        RecSpec::DraftKNormStack {
            prefix: prefix.to_string(),
            layers: num_layers,
        },
    );
    b.push(
        "context_kv.rope.cos_sin".into(),
        Dtype::BF16,
        ShardKind::Replicated,
        LAYOUT_ROPE_COS_SIN,
        vec![4096, head_dim],
        b"draft.ctx_kv.rope",
        RecSpec::DraftRopeCosSin {
            max_pos: 4096,
            rotary_dim: head_dim as u32,
            theta: 10_000_000.0,
        },
    );

    // 3. input_embedding.weight (matching target's embed_tokens sha256 when identical!)
    let embed_src_file = if embed_from_target {
        target_fitq.as_deref().unwrap()
    } else {
        &fitq
    };
    let embed_seed = tensor_sha_tag(embed_src_file, &embed_name, "fitq-shared-embed-bf16");
    b.push(
        "input_embedding.weight".into(),
        Dtype::BF16,
        ShardKind::Dim0,
        LAYOUT_RAW,
        vec![vocab_local, hidden],
        &embed_seed,
        RecSpec::Bf16Dim0Shard {
            name: embed_name,
            from_target: embed_from_target,
        },
    );

    // 4. Five drafter layers
    for l in 0..num_layers {
        let lp = format!("{prefix}layers.{l}");
        let q_name = format!("{lp}.self_attn.q_proj.weight");
        let k_name = format!("{lp}.self_attn.k_proj.weight");
        let v_name = format!("{lp}.self_attn.v_proj.weight");
        let o_name = format!("{lp}.self_attn.o_proj.weight");
        let qt = fitq
            .tensor(&q_name)
            .map_err(|e| PackError::Malformed(e.to_string()))?;
        let kt = fitq
            .tensor(&k_name)
            .map_err(|e| PackError::Malformed(e.to_string()))?;
        let vt = fitq
            .tensor(&v_name)
            .map_err(|e| PackError::Malformed(e.to_string()))?;
        let ot = fitq
            .tensor(&o_name)
            .map_err(|e| PackError::Malformed(e.to_string()))?;
        let qkv_n = (qt.shape[0] + kt.shape[0] + vt.shape[0]) / tp;

        let w_idx = b.records.len();
        b.push(
            format!("layer.{l}.attn.qkv.wi4"),
            Dtype::U8,
            ShardKind::Dim0Segments,
            LAYOUT_IU8_W4,
            vec![qkv_n / 16, hidden * 8],
            format!("dL{l}.qkv.wi4").as_bytes(),
            RecSpec::MacaqColWeight {
                sources: vec![(q_name, vec![]), (k_name, vec![]), (v_name, vec![])],
                w8: false,
                scale_rec_idx: w_idx + 1,
            },
        );
        b.push(
            format!("layer.{l}.attn.qkv.wi4s"),
            Dtype::F32,
            ShardKind::Dim0Segments,
            LAYOUT_IU8_SCALE,
            vec![qkv_n],
            format!("dL{l}.qkv.wi4s").as_bytes(),
            RecSpec::MacaqScale { owner_idx: w_idx },
        );
        b.push(
            format!("layer.{l}.attn.qkv.t"),
            Dtype::F32,
            ShardKind::Replicated,
            LAYOUT_RAW,
            vec![hidden],
            format!("dL{l}.qkv.t").as_bytes(),
            RecSpec::F32Ones {
                count: hidden as usize,
            },
        );

        for nrm in ["q_norm", "k_norm"] {
            let nm = format!("{lp}.self_attn.{nrm}.weight");
            let nm_seed = nm.as_bytes().to_vec();
            b.push(
                format!("layer.{l}.attn.{nrm}.weight"),
                Dtype::BF16,
                ShardKind::Replicated,
                LAYOUT_RAW,
                vec![head_dim],
                &nm_seed,
                RecSpec::Bf16Exact { name: nm },
            );
        }

        let ok_local = ot.shape[1] / tp;
        let w_idx = b.records.len();
        b.push(
            format!("layer.{l}.attn.o_proj.wi4"),
            Dtype::U8,
            ShardKind::Dim1,
            LAYOUT_IU8_W4,
            vec![hidden / 16, ok_local * 8],
            format!("dL{l}.o.wi4").as_bytes(),
            RecSpec::MacaqRowWeight {
                source: o_name,
                w8: false,
                scale_rec_idx: w_idx + 1,
            },
        );
        b.push(
            format!("layer.{l}.attn.o_proj.wi4s"),
            Dtype::F32,
            ShardKind::Replicated,
            LAYOUT_IU8_SCALE,
            vec![hidden],
            format!("dL{l}.o.wi4s").as_bytes(),
            RecSpec::MacaqScale { owner_idx: w_idx },
        );
        b.push(
            format!("layer.{l}.attn.o_proj.t"),
            Dtype::F32,
            ShardKind::Dim0,
            LAYOUT_RAW,
            vec![ok_local],
            format!("dL{l}.o.t").as_bytes(),
            RecSpec::F32Ones {
                count: ok_local as usize,
            },
        );

        let gate_name = format!("{lp}.mlp.gate_proj.weight");
        let up_name = format!("{lp}.mlp.up_proj.weight");
        let down_name = format!("{lp}.mlp.down_proj.weight");
        let gt = fitq
            .tensor(&gate_name)
            .map_err(|e| PackError::Malformed(e.to_string()))?;
        let inter_local = gt.shape[0] / tp;
        let w_idx = b.records.len();
        b.push(
            format!("layer.{l}.mlp.gate_up.wi4"),
            Dtype::U8,
            ShardKind::Dim0Segments,
            LAYOUT_IU8_W4,
            vec![(2 * inter_local) / 16, hidden * 8],
            format!("dL{l}.gu.wi4").as_bytes(),
            RecSpec::MacaqColWeight {
                sources: vec![(gate_name, vec![]), (up_name, vec![])],
                w8: false,
                scale_rec_idx: w_idx + 1,
            },
        );
        b.push(
            format!("layer.{l}.mlp.gate_up.wi4s"),
            Dtype::F32,
            ShardKind::Dim0Segments,
            LAYOUT_IU8_SCALE,
            vec![2 * inter_local],
            format!("dL{l}.gu.wi4s").as_bytes(),
            RecSpec::MacaqScale { owner_idx: w_idx },
        );
        b.push(
            format!("layer.{l}.mlp.gate_up.t"),
            Dtype::F32,
            ShardKind::Replicated,
            LAYOUT_RAW,
            vec![hidden],
            format!("dL{l}.gu.t").as_bytes(),
            RecSpec::F32Ones {
                count: hidden as usize,
            },
        );

        let w_idx = b.records.len();
        b.push(
            format!("layer.{l}.mlp.down.wi4"),
            Dtype::U8,
            ShardKind::Dim1,
            LAYOUT_IU8_W4,
            vec![hidden / 16, inter_local * 8],
            format!("dL{l}.dn.wi4").as_bytes(),
            RecSpec::MacaqRowWeight {
                source: down_name,
                w8: false,
                scale_rec_idx: w_idx + 1,
            },
        );
        b.push(
            format!("layer.{l}.mlp.down.wi4s"),
            Dtype::F32,
            ShardKind::Replicated,
            LAYOUT_IU8_SCALE,
            vec![hidden],
            format!("dL{l}.dn.wi4s").as_bytes(),
            RecSpec::MacaqScale { owner_idx: w_idx },
        );
        b.push(
            format!("layer.{l}.mlp.down.t"),
            Dtype::F32,
            ShardKind::Dim0,
            LAYOUT_RAW,
            vec![inter_local],
            format!("dL{l}.dn.t").as_bytes(),
            RecSpec::F32Ones {
                count: inter_local as usize,
            },
        );

        // Optional D-Flash 2 dynamic conv records (if present in the checkpoint)
        for (c_name, src_c) in [
            ("attention_conv", "attention_conv"),
            ("mlp_conv", "mlp_conv"),
        ] {
            let kp = format!("{lp}.{src_c}.kernel_projection.weight");
            let bs = format!("{lp}.{src_c}.base");
            if let Ok(kt) = fitq.tensor(&kp) {
                let kp_seed = kp.as_bytes().to_vec();
                b.push(
                    format!("layer.{l}.{c_name}.kernel_projection.w"),
                    Dtype::BF16,
                    ShardKind::Replicated,
                    LAYOUT_RAW,
                    kt.shape.clone(),
                    &kp_seed,
                    RecSpec::Bf16Exact { name: kp },
                );
            }
            if let Ok(bt) = fitq.tensor(&bs) {
                let bs_seed = bs.as_bytes().to_vec();
                b.push(
                    format!("layer.{l}.{c_name}.base"),
                    Dtype::BF16,
                    ShardKind::Replicated,
                    LAYOUT_RAW,
                    bt.shape.clone(),
                    &bs_seed,
                    RecSpec::Bf16Exact { name: bs },
                );
            }
        }

        for ln in ["input_layernorm", "post_attention_layernorm"] {
            let nm = format!("{lp}.{ln}.weight");
            let nm_seed = nm.as_bytes().to_vec();
            b.push(
                format!("layer.{l}.{ln}.weight"),
                Dtype::BF16,
                ShardKind::Replicated,
                LAYOUT_RAW,
                vec![hidden],
                &nm_seed,
                RecSpec::Bf16Exact { name: nm },
            );
        }
    }

    let nrm = format!("{prefix}norm.weight");
    let nrm_seed = nrm.as_bytes().to_vec();
    b.push(
        "norm.weight".into(),
        Dtype::BF16,
        ShardKind::Replicated,
        LAYOUT_RAW,
        vec![hidden],
        &nrm_seed,
        RecSpec::Bf16Exact { name: nrm },
    );

    // 5. head.int2.{wq, s, zs} + head.rerank.w
    let wq_idx = b.records.len();
    let ng = hidden / 128;
    b.push(
        "head.int2.wq".into(),
        Dtype::U8,
        ShardKind::Dim0,
        LAYOUT_INT2_HEAD,
        vec![vocab_local, hidden / 4],
        b"draft.head.int2.wq",
        RecSpec::DraftHeadInt2Wq {
            source: lm_name.clone(),
            from_target: lm_from_target,
            s_rec_idx: wq_idx + 1,
            zs_rec_idx: wq_idx + 2,
        },
    );
    b.push(
        "head.int2.s".into(),
        Dtype::BF16,
        ShardKind::Dim0,
        LAYOUT_INT2_HEAD_SCALE,
        vec![vocab_local, ng],
        b"draft.head.int2.s",
        RecSpec::DraftHeadInt2Aux { owner_idx: wq_idx },
    );
    b.push(
        "head.int2.zs".into(),
        Dtype::BF16,
        ShardKind::Dim0,
        LAYOUT_INT2_HEAD_ZERO,
        vec![vocab_local, ng],
        b"draft.head.int2.zs",
        RecSpec::DraftHeadInt2Aux { owner_idx: wq_idx },
    );

    let lm_src_file = if lm_from_target {
        target_fitq.as_deref().unwrap()
    } else {
        &fitq
    };
    let lm_seed = tensor_sha_tag(lm_src_file, &lm_name, "fitq-shared-lm-head-bf16");
    b.push(
        "head.rerank.w".into(),
        Dtype::BF16,
        ShardKind::Dim0,
        LAYOUT_BF16_FROM_FP8_CHANNEL,
        vec![vocab_local, hidden],
        &lm_seed,
        RecSpec::Bf16Dim0Shard {
            name: lm_name,
            from_target: lm_from_target,
        },
    );

    // Optional selector records
    for (rec_name, candidates) in [
        (
            "selector.hidden_projection.w",
            &[
                "selector.hidden_projection.weight",
                "model.selector.hidden_projection.weight",
            ][..],
        ),
        (
            "selector.score_edges.pred_cb",
            &[
                "selector.score_edges.pred_cb",
                "model.selector.score_edges.pred_cb",
            ][..],
        ),
        (
            "selector.score_edges.succ_cb",
            &[
                "selector.score_edges.succ_cb",
                "model.selector.score_edges.succ_cb",
            ][..],
        ),
    ] {
        for cand in candidates {
            if let Ok(t) = fitq.tensor(cand) {
                b.push(
                    rec_name.into(),
                    Dtype::BF16,
                    ShardKind::Replicated,
                    LAYOUT_RAW,
                    t.shape.clone(),
                    cand.as_bytes(),
                    RecSpec::Bf16Exact {
                        name: (*cand).to_string(),
                    },
                );
                break;
            }
        }
    }

    Ok(b.finish(fitq, target_fitq, FitqPackKind::Dense27bDraft))
}

fn resolve_shared_tensor(
    draft: &FitqFile,
    target: Option<&FitqFile>,
    candidates: &[&str],
) -> Result<(String, bool, u64), PackError> {
    for &c in candidates {
        if let Ok(t) = draft.tensor(c) {
            return Ok((c.to_string(), false, t.shape[0]));
        }
    }
    if let Some(tf) = target {
        for &c in candidates {
            if let Ok(t) = tf.tensor(c) {
                return Ok((c.to_string(), true, t.shape[0]));
            }
        }
    }
    Err(PackError::Malformed(format!(
        "27B drafter .fitq missing shared tensor (tried {candidates:?}; pass target .fitq as fallback)"
    )))
}

fn decode_1d_f32(fitq: &FitqFile, name: &str) -> Result<Vec<f32>, String> {
    let t = fitq.tensor(name).map_err(|e| e.to_string())?;
    let raw = fitq.read_part(name, "data").map_err(|e| e.to_string())?;
    match t.dtype.as_deref().unwrap_or("F32") {
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()),
        "F16" => Ok(raw
            .chunks_exact(2)
            .map(|c| crate::fitq::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => Err(format!("{name}: unsupported 1D exact dtype {other}")),
    }
}

/// Correctly rounded BF16 RoPE `(cos, sin)` table matching `saber_model::dflash_graph::DraftRope::cos_sin_bf16`.
fn rope_cos_sin_bf16(max_pos: u32, rotary_dim: u32, theta: f64) -> Vec<u8> {
    let half = (rotary_dim / 2) as usize;
    let inv: Vec<f32> = (0..half)
        .map(|i| {
            let e = (2 * i) as f32 / rotary_dim as f32;
            1.0f32 / (theta.powf(f64::from(e)) as f32)
        })
        .collect();
    let mut out = Vec::with_capacity(max_pos as usize * rotary_dim as usize * 2);
    let mut fr = vec![0f32; half];
    for p in 0..max_pos {
        for (f, &v) in fr.iter_mut().zip(&inv) {
            *f = p as f32 * v;
        }
        for &f in &fr {
            out.extend_from_slice(&f32_to_bf16(f64::from(f).cos() as f32).to_le_bytes());
        }
        for &f in &fr {
            out.extend_from_slice(&f32_to_bf16(f64::from(f).sin() as f32).to_le_bytes());
        }
    }
    out
}

/// Asymmetric group-128 int2 head quantization matching `saber_kernels::fn33::quant_row_at`
/// (quarter-split packed `wq [rows, k/4]`, `s [rows, k/128]` BF16, `zs [rows, k/128]` BF16).
fn quantize_int2_head_bf16(bf16_rows: &[u8], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    const G: usize = 128;
    let ng = k / G;
    let q4 = k / 4;
    let mut wq = vec![0u8; rows * q4];
    let mut s_out = vec![0u8; rows * ng * 2];
    let mut zs_out = vec![0u8; rows * ng * 2];

    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(8)
        .clamp(1, 16);
    let rows_per = rows.div_ceil(workers).max(1);

    std::thread::scope(|sc| {
        for (((src_c, wq_c), s_c), zs_c) in bf16_rows
            .chunks(rows_per * k * 2)
            .zip(wq.chunks_mut(rows_per * q4))
            .zip(s_out.chunks_mut(rows_per * ng * 2))
            .zip(zs_out.chunks_mut(rows_per * ng * 2))
        {
            sc.spawn(move || {
                let n = src_c.len() / (k * 2);
                let mut row_f = vec![0f32; k];
                for r in 0..n {
                    let rb = &src_c[r * k * 2..(r + 1) * k * 2];
                    for (dst, c) in row_f.iter_mut().zip(rb.chunks_exact(2)) {
                        *dst = f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16);
                    }
                    let codes = &mut wq_c[r * q4..(r + 1) * q4];
                    let sr = &mut s_c[r * ng * 2..(r + 1) * ng * 2];
                    let zsr = &mut zs_c[r * ng * 2..(r + 1) * ng * 2];
                    for g in 0..ng {
                        let x = &row_f[g * G..(g + 1) * G];
                        let mut lo = f32::INFINITY;
                        let mut hi = f32::NEG_INFINITY;
                        for &v in x {
                            lo = lo.min(v);
                            hi = hi.max(v);
                        }
                        let scale = ((hi - lo) / 3.0).max(1e-8);
                        let zp = (-lo / scale).round_ties_even().clamp(0.0, 3.0);
                        for (i, &v) in x.iter().enumerate() {
                            let q = (v / scale + zp).round_ties_even().clamp(0.0, 3.0) as u8;
                            let idx = g * G + i;
                            let (quarter, j) = (idx / q4, idx % q4);
                            codes[j] |= q << (2 * quarter);
                        }
                        sr[2 * g..2 * g + 2]
                            .copy_from_slice(&f32_to_bf16(4.0 * scale).to_le_bytes());
                        zsr[2 * g..2 * g + 2]
                            .copy_from_slice(&f32_to_bf16(4.0 * scale + zp * scale).to_le_bytes());
                    }
                }
            });
        }
    });
    let _ = f32_slice_to_bf16_bytes;
    (wq, s_out, zs_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitq::tests::write_synthetic_fitq;
    use crate::fitq::{f32_slice_to_bf16_bytes, f32_to_f16};
    use serde_json::json;

    fn bf16_exact_rec(
        name: &'static str,
        shape: Vec<u64>,
        val: f32,
    ) -> (
        &'static str,
        serde_json::Value,
        Vec<(&'static str, Vec<u8>)>,
    ) {
        let n: usize = shape.iter().product::<u64>() as usize;
        let data = f32_slice_to_bf16_bytes(&vec![val; n]);
        (
            name,
            json!({"kind": "exact", "dtype": "BF16", "shape": shape}),
            vec![("data", data)],
        )
    }

    fn f32_exact_rec(
        name: &'static str,
        shape: Vec<u64>,
        val: f32,
    ) -> (
        &'static str,
        serde_json::Value,
        Vec<(&'static str, Vec<u8>)>,
    ) {
        let n: usize = shape.iter().product::<u64>() as usize;
        let mut data = Vec::with_capacity(n * 4);
        for _ in 0..n {
            data.extend_from_slice(&val.to_le_bytes());
        }
        (
            name,
            json!({"kind": "exact", "dtype": "F32", "shape": shape}),
            vec![("data", data)],
        )
    }

    fn plain8_rec(
        name: &'static str,
        n: usize,
        k: usize,
    ) -> (
        &'static str,
        serde_json::Value,
        Vec<(&'static str, Vec<u8>)>,
    ) {
        let u8_data: Vec<u8> = (0..n * k).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        let sr: Vec<u8> = (0..n)
            .flat_map(|i| f32_to_f16(0.01 * (i as f32 + 1.0)).to_le_bytes())
            .collect();
        (
            name,
            json!({"kind": "plain8", "shape": [n, k], "rot_in": 1, "rot_out": 1}),
            vec![("s_row", sr), ("u8", u8_data)],
        )
    }

    #[test]
    fn synthetic_27b_target_and_drafter_fitq_virtual_packs() {
        let dir = saber_test_scratch::ScratchDir::new("fitq_27b_pack");
        let target_fp = dir.path().join("target27b.fitq");
        let draft_fp = dir.path().join("draft27b.fitq");

        // Small valid geometry divisible by 512 (for int2 head) and 32 (for Hadamard-32) and TP=2:
        // H=512, I=128, V=64, GDN: Q=64, K=64, V=128, n_v_heads=32 (BA=64), Attn: Q=128, KV=64, hd=64.
        let (h, inter, v) = (512usize, 128usize, 64usize);
        let t_recs = vec![
            bf16_exact_rec(
                "model.language_model.embed_tokens.weight",
                vec![v as u64, h as u64],
                0.25,
            ),
            bf16_exact_rec(
                "model.language_model.layers.0.input_layernorm.weight",
                vec![h as u64],
                1.0,
            ),
            bf16_exact_rec(
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                vec![256, h as u64],
                0.1,
            ),
            bf16_exact_rec(
                "model.language_model.layers.0.linear_attn.in_proj_z.weight",
                vec![128, h as u64],
                0.1,
            ),
            bf16_exact_rec(
                "model.language_model.layers.0.linear_attn.in_proj_b.weight",
                vec![32, h as u64],
                0.1,
            ),
            bf16_exact_rec(
                "model.language_model.layers.0.linear_attn.in_proj_a.weight",
                vec![32, h as u64],
                0.1,
            ),
            bf16_exact_rec(
                "model.language_model.layers.0.linear_attn.conv1d.weight",
                vec![256, 1, 4],
                0.5,
            ),
            f32_exact_rec(
                "model.language_model.layers.0.linear_attn.A_log",
                vec![32],
                -1.0,
            ),
            f32_exact_rec(
                "model.language_model.layers.0.linear_attn.dt_bias",
                vec![32],
                0.5,
            ),
            bf16_exact_rec(
                "model.language_model.layers.0.linear_attn.norm.weight",
                vec![128],
                1.0,
            ),
            plain8_rec(
                "model.language_model.layers.0.linear_attn.out_proj.weight",
                h,
                128,
            ),
            bf16_exact_rec(
                "model.language_model.layers.0.post_attention_layernorm.weight",
                vec![h as u64],
                1.0,
            ),
            bf16_exact_rec(
                "model.language_model.layers.0.mlp.gate_proj.weight",
                vec![inter as u64, h as u64],
                0.1,
            ),
            bf16_exact_rec(
                "model.language_model.layers.0.mlp.up_proj.weight",
                vec![inter as u64, h as u64],
                0.1,
            ),
            bf16_exact_rec(
                "model.language_model.layers.0.mlp.down_proj.weight",
                vec![h as u64, inter as u64],
                0.1,
            ),
            // Layer 1: Full-Attention
            bf16_exact_rec(
                "model.language_model.layers.1.input_layernorm.weight",
                vec![h as u64],
                1.0,
            ),
            bf16_exact_rec(
                "model.language_model.layers.1.self_attn.q_proj.weight",
                vec![128, h as u64],
                0.1,
            ),
            bf16_exact_rec(
                "model.language_model.layers.1.self_attn.k_proj.weight",
                vec![64, h as u64],
                0.1,
            ),
            bf16_exact_rec(
                "model.language_model.layers.1.self_attn.v_proj.weight",
                vec![64, h as u64],
                0.1,
            ),
            bf16_exact_rec(
                "model.language_model.layers.1.self_attn.q_norm.weight",
                vec![64],
                1.0,
            ),
            bf16_exact_rec(
                "model.language_model.layers.1.self_attn.k_norm.weight",
                vec![64],
                1.0,
            ),
            bf16_exact_rec(
                "model.language_model.layers.1.self_attn.o_proj.weight",
                vec![h as u64, 128],
                0.1,
            ),
            bf16_exact_rec(
                "model.language_model.layers.1.post_attention_layernorm.weight",
                vec![h as u64],
                1.0,
            ),
            bf16_exact_rec(
                "model.language_model.layers.1.mlp.gate_proj.weight",
                vec![inter as u64, h as u64],
                0.1,
            ),
            bf16_exact_rec(
                "model.language_model.layers.1.mlp.up_proj.weight",
                vec![inter as u64, h as u64],
                0.1,
            ),
            bf16_exact_rec(
                "model.language_model.layers.1.mlp.down_proj.weight",
                vec![h as u64, inter as u64],
                0.1,
            ),
            bf16_exact_rec("model.language_model.norm.weight", vec![h as u64], 1.0),
            bf16_exact_rec("lm_head.weight", vec![v as u64, h as u64], 0.125),
        ];
        write_synthetic_fitq(&target_fp, t_recs, serde_json::Map::new());

        let d_recs = vec![
            bf16_exact_rec("fc.weight", vec![h as u64, (2 * h) as u64], 0.1),
            bf16_exact_rec("hidden_norm.weight", vec![h as u64], 1.0),
            bf16_exact_rec("layers.0.self_attn.q_proj.weight", vec![128, h as u64], 0.1),
            bf16_exact_rec("layers.0.self_attn.k_proj.weight", vec![64, h as u64], 0.1),
            bf16_exact_rec("layers.0.self_attn.v_proj.weight", vec![64, h as u64], 0.1),
            bf16_exact_rec("layers.0.self_attn.q_norm.weight", vec![64], 1.0),
            bf16_exact_rec("layers.0.self_attn.k_norm.weight", vec![64], 1.0),
            bf16_exact_rec("layers.0.self_attn.o_proj.weight", vec![h as u64, 128], 0.1),
            bf16_exact_rec(
                "layers.0.mlp.gate_proj.weight",
                vec![inter as u64, h as u64],
                0.1,
            ),
            bf16_exact_rec(
                "layers.0.mlp.up_proj.weight",
                vec![inter as u64, h as u64],
                0.1,
            ),
            bf16_exact_rec(
                "layers.0.mlp.down_proj.weight",
                vec![h as u64, inter as u64],
                0.1,
            ),
            bf16_exact_rec("layers.0.input_layernorm.weight", vec![h as u64], 1.0),
            bf16_exact_rec(
                "layers.0.post_attention_layernorm.weight",
                vec![h as u64],
                1.0,
            ),
            bf16_exact_rec("norm.weight", vec![h as u64], 1.0),
        ];
        write_synthetic_fitq(&draft_fp, d_recs, serde_json::Map::new());

        for (tp, rank) in [(2u32, 0u32), (2, 1), (1, 0)] {
            let tsrc = FitqPackSource::open(&target_fp, rank, tp, None).unwrap();
            assert_eq!(tsrc.kind(), FitqPackKind::Dense27bTarget);
            assert!(tsrc.names().iter().any(|n| n == "layer.0.gdn.out_proj.wi8"));
            assert!(tsrc.names().iter().any(|n| n == "lm_head.w"));
            for i in 0..tsrc.records().len() {
                let bytes = tsrc.materialize_record(i).unwrap();
                assert_eq!(bytes.len() as u64, tsrc.records()[i].length);
            }

            let dsrc = FitqPackSource::open(&draft_fp, rank, tp, Some(&target_fp)).unwrap();
            assert_eq!(dsrc.kind(), FitqPackKind::Dense27bDraft);
            // Shared embed and lm_head/head.rerank.w MUST carry identical sha256!
            let te_i = tsrc
                .names()
                .iter()
                .position(|n| n == "model.language_model.embed_tokens.weight")
                .unwrap();
            let de_i = dsrc
                .names()
                .iter()
                .position(|n| n == "input_embedding.weight")
                .unwrap();
            assert_eq!(tsrc.records()[te_i].sha256, dsrc.records()[de_i].sha256);

            let th_i = tsrc.names().iter().position(|n| n == "lm_head.w").unwrap();
            let dh_i = dsrc
                .names()
                .iter()
                .position(|n| n == "head.rerank.w")
                .unwrap();
            assert_eq!(tsrc.records()[th_i].sha256, dsrc.records()[dh_i].sha256);

            for i in 0..dsrc.records().len() {
                let bytes = dsrc.materialize_record(i).unwrap();
                assert_eq!(bytes.len() as u64, dsrc.records()[i].length);
            }
        }
    }
}
