//! Native recurrent-depth looped adapter support for Qwen3.8-Flash-Next
//! (`alesha-pro/Looped-Qwen3.8-Flash-Next`, architecture `qwen4_exp`).
//!
//! Keeps the base Flash-Next pack untouched on disk and overlays a single FP32
//! safetensors adapter (`ckpt_final.safetensors` + sibling `.json`):
//!   * `workspace_entry.*` — 4-stream HC `HCPreFoldedWorkspaceEntry` (FP32)
//!   * `core_steps.{0..15}.mixer.*` — 4-stream HC `HCPreFoldedCrossPassMixer` (FP32)
//!   * `core_steps.{0..15}.layer.*` — per-pass rank-16 LoRAs (GDN/QSA/router/shared_expert)
//!   * `coda.{0..7}.*` — static rank-16 LoRAs on layers `32..40`
//!
//! All per-pass gates (`pass_delta`, `rem_delta`, `gamma_*`, `dkappa_*`, `g_state_*`, `g_mix_*`)
//! are pre-folded once on the host at boot and sliced to each TP=2 rank's exact shard layout,
//! so runtime inference uses fixed device addresses (100% HIP-Graph compatible) and requires
//! ZERO extra AllReduces.

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context};
use saber_hip::{HipThread, Stream};

use super::exec::{Dims, H, W};
use super::model::Owned;

pub const CORE_START: u32 = 16;
pub const CORE_END: u32 = 32;
pub const CORE_LEN: u32 = CORE_END - CORE_START;
#[cfg(test)]
pub const HC_COUNT: u32 = 4;
#[cfg(test)]
pub const HC_GDIM: usize = H as usize;
pub const HC_DIM: usize = W as usize;
#[cfg(test)]
pub const LOOP_EPS: f32 = 1e-6;

/// Runtime configuration resolved from the adapter's sibling `.json` + CLI overrides.
#[derive(Debug, Clone)]
pub struct LoopConfig {
    pub ckpt_path: PathBuf,
    /// Total core passes `T >= 1` (`1` = exact unmodified stock Flash-Next bypass).
    pub num_passes: u32,
    pub core_start: u32,
    pub core_end: u32,
    pub coda_lora_layers: u32,
    pub mode: String,
    pub lora_alpha: f32,
    pub per_pass_conditioning: bool,
    pub t_max: Option<u32>,
    pub clamp_pass_idx: Option<u32>,
    pub loop_cd_omega: f32,
    pub loop_cd_ref_first: bool,
    pub loop_cd_rms_match: bool,
}

impl LoopConfig {
    /// Load from `<ckpt>.safetensors` (auto-reading sibling `<ckpt>.json` when present).
    pub fn load(
        ckpt_path: &Path,
        passes_override: Option<u32>,
        cd_omega_override: Option<f32>,
    ) -> anyhow::Result<Self> {
        ensure!(
            ckpt_path.is_file(),
            "--fn-loop-adapter: checkpoint not found: {}",
            ckpt_path.display()
        );
        let json_path = ckpt_path.with_extension("json");
        let meta: serde_json::Value = if json_path.is_file() {
            let txt = std::fs::read_to_string(&json_path)
                .with_context(|| format!("reading {}", json_path.display()))?;
            serde_json::from_str(&txt)
                .with_context(|| format!("parsing {}", json_path.display()))?
        } else {
            serde_json::json!({})
        };
        if let Some(arch) = meta.get("arch").and_then(|v| v.as_str()) {
            ensure!(
                arch == "qwen4_exp",
                "--fn-loop-adapter: expected arch `qwen4_exp`, got `{arch}`"
            );
        }
        let lc = meta.get("loop_config").unwrap_or(&meta);
        let get_u32 = |k: &str, d: u32| -> u32 {
            lc.get(k).and_then(|v| v.as_u64()).map_or(d, |x| x as u32)
        };
        let get_f32 = |k: &str, d: f32| -> f32 {
            lc.get(k).and_then(|v| v.as_f64()).map_or(d, |x| x as f32)
        };
        let get_bool = |k: &str, d: bool| -> bool {
            lc.get(k).and_then(|v| v.as_bool()).unwrap_or(d)
        };

        let core_start = get_u32("core_start", CORE_START);
        let core_end = get_u32("core_end", CORE_END);
        ensure!(
            core_start == CORE_START && core_end == CORE_END,
            "--fn-loop-adapter: only core_start={CORE_START}, core_end={CORE_END} supported (got {core_start}..{core_end})"
        );
        let mode = lc
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("gated_workspace")
            .to_string();
        ensure!(
            mode == "gated_workspace",
            "--fn-loop-adapter: only mode `gated_workspace` is supported (got `{mode}`)"
        );
        let coda_lora_layers = get_u32("coda_lora_layers", 8);
        ensure!(
            core_end + coda_lora_layers <= super::plan::LAYERS,
            "--fn-loop-adapter: coda_lora_layers={coda_lora_layers} past {} layers",
            super::plan::LAYERS
        );

        let num_passes = passes_override.unwrap_or(2);
        ensure!(
            (1..=8).contains(&num_passes),
            "--fn-loop-passes must be in 1..=8, got {num_passes}"
        );

        let t_max = meta
            .get("T_max")
            .or_else(|| lc.get("T_max"))
            .or_else(|| lc.get("t_max"))
            .and_then(|v| v.as_u64())
            .map(|x| x as u32);
        let clamp_pass_idx = lc
            .get("clamp_pass_idx")
            .and_then(|v| v.as_u64())
            .map(|x| x as u32);
        let loop_cd_omega = cd_omega_override.unwrap_or_else(|| get_f32("loop_cd_omega", 0.0));
        ensure!(
            loop_cd_omega.is_finite(),
            "--fn-loop-cd-omega must be finite, got {loop_cd_omega}"
        );
        let loop_cd_ref_first = lc
            .get("loop_cd_ref")
            .and_then(|v| v.as_str())
            .is_some_and(|s| s == "first");
        let loop_cd_rms_match = get_bool("loop_cd_rms_match", true);

        Ok(Self {
            ckpt_path: ckpt_path.to_path_buf(),
            num_passes,
            core_start,
            core_end,
            coda_lora_layers,
            mode,
            lora_alpha: get_f32("lora_alpha", 32.0),
            per_pass_conditioning: get_bool("per_pass_conditioning", true),
            t_max,
            clamp_pass_idx,
            loop_cd_omega,
            loop_cd_ref_first,
            loop_cd_rms_match,
        })
    }

    /// `_effective_max_slot` from `modeling_looped_qwen3_5.py`.
    #[must_use]
    pub fn effective_max_slot(&self) -> Option<usize> {
        let mut ms = self
            .t_max
            .filter(|&t| t >= 2)
            .map(|t| (t - 2) as usize);
        if let Some(c) = self.clamp_pass_idx {
            let cap = c as usize;
            ms = Some(ms.map_or(cap, |cur| cur.min(cap)));
        }
        ms
    }

    #[must_use]
    pub fn active(&self) -> bool {
        self.num_passes > 1
    }

    /// Stable content-addressed identity tag for prefix-tree / prompt-cache model keying.
    /// Hashes the adapter checkpoint bytes alongside active pass & LoopCD parameters so looped
    /// cache snapshots can never collide with stock Flash-Next or another adapter/pass count.
    pub fn cache_tag(&self) -> anyhow::Result<String> {
        use sha2::{Digest, Sha256};
        use std::io::Read;

        let mut f = File::open(&self.ckpt_path)
            .with_context(|| format!("hashing loop adapter {}", self.ckpt_path.display()))?;
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        let d = h.finalize();
        let ckpt_id = u64::from_le_bytes(d[..8].try_into().expect("8"));
        Ok(format!(
            "|loop t{}|cd {:08x} {} {}|pp {}|cl {:?}|tm {:?}|ckpt {:016x}",
            self.num_passes,
            self.loop_cd_omega.to_bits(),
            u8::from(self.loop_cd_ref_first),
            u8::from(self.loop_cd_rms_match),
            u8::from(self.per_pass_conditioning),
            self.clamp_pass_idx,
            self.t_max,
            ckpt_id,
        ))
    }
}

// --------------------------------------------------------------------------- logical layer indexing

/// Physical layer execution order across `passes` recurrent core passes (`48 + 16 * (T - 1)`):
/// prelude `0..16`, core `16..32` repeated `passes` times, then coda `32..48`.
/// When `passes <= 1`, this is the identity `0..48`.
#[must_use]
pub fn stage_schedule(passes: u32) -> Vec<u32> {
    let n = super::plan::LAYERS;
    if passes <= 1 {
        return (0..n).collect();
    }
    let mut out = Vec::with_capacity((n + extra_layers(passes)) as usize);
    out.extend(0..CORE_START);
    for _ in 0..passes {
        out.extend(CORE_START..CORE_END);
    }
    out.extend(CORE_END..n);
    out
}

/// Execution step index in [`stage_schedule`] for base/pass-0/coda physical layer `l` (`0..48`).
#[must_use]
pub const fn stage_step_base(l: u32, passes: u32) -> u32 {
    if l < CORE_END || passes <= 1 {
        l
    } else {
        l + extra_layers(passes)
    }
}

/// Execution step index in [`stage_schedule`] for extra core pass `p >= 1` at physical layer
/// `base_l` (`CORE_START..CORE_END`).
#[must_use]
pub const fn stage_step_extra(pass: u32, base_l: u32) -> u32 {
    base_l + pass * CORE_LEN
}

/// Extra logical core layers allocated for passes `1..T` (`16 * (T - 1)`).
#[must_use]
pub const fn extra_layers(passes: u32) -> u32 {
    passes.saturating_sub(1) * CORE_LEN
}

/// Extra logical QSA layers allocated for passes `1..T` (`4 * (T - 1)`).
#[must_use]
pub const fn extra_qsa(passes: u32) -> u32 {
    passes.saturating_sub(1) * (CORE_LEN / 4)
}

/// Total QSA layers (12 base target + `4 * (T - 1)` extra core + 1 MTP).
#[must_use]
pub const fn total_qsa(passes: u32) -> u32 {
    saber_mem::kv_tier::QSA_LAYERS + extra_qsa(passes)
}

/// Total logical pool entries (`49 + 16 * (T - 1)`).
/// Indices `0..48` = base target layers, `48` = MTP layer, `49..` = extra core passes `p >= 1`.
#[must_use]
pub const fn pool_len(passes: u32) -> usize {
    (super::plan::LAYERS + 1 + extra_layers(passes)) as usize
}

/// Pool index for `(pass, base_l)`.
#[must_use]
pub fn pool_index(pass: u32, base_l: u32) -> usize {
    if pass == 0 {
        base_l as usize
    } else {
        debug_assert!((CORE_START..CORE_END).contains(&base_l));
        (super::plan::LAYERS + 1 + (pass - 1) * CORE_LEN + (base_l - CORE_START)) as usize
    }
}

/// Physical base layer (`0..=48`) for a logical `pool_idx`.
#[must_use]
pub fn base_layer_of_pool(pool_idx: usize) -> u32 {
    let base_end = (super::plan::LAYERS + 1) as usize;
    if pool_idx < base_end {
        pool_idx as u32
    } else {
        CORE_START + ((pool_idx - base_end) % CORE_LEN as usize) as u32
    }
}

/// Whether `pool_idx` is a QSA layer (including MTP at `48`).
#[must_use]
pub fn pool_is_qsa(pool_idx: usize) -> bool {
    let l = base_layer_of_pool(pool_idx);
    l == super::plan::LAYERS || l % 4 == 3
}

/// KV tier layer index for `pool_idx` at `passes`:
/// * base QSA `0..48` (`l % 4 == 3`) -> `0..12`
/// * extra core pass `p >= 1` QSA -> `12 + (p - 1) * 4 + (step / 4)`
/// * MTP (`48`) -> `total_qsa(passes) - 1` (always the last layer, matching `split_mtp`)
#[must_use]
pub fn tier_layer_of_pool(pool_idx: usize, passes: u32) -> Option<u32> {
    let n_base = super::plan::LAYERS as usize;
    if pool_idx == n_base {
        return Some(total_qsa(passes) - 1);
    }
    if pool_idx < n_base {
        return (pool_idx % 4 == 3).then_some((pool_idx / 4) as u32);
    }
    let off = pool_idx - (n_base + 1);
    let pass_idx = (off / CORE_LEN as usize) as u32;
    if pass_idx + 1 >= passes {
        return None;
    }
    let step = (off % CORE_LEN as usize) as u32;
    let base_l = CORE_START + step;
    (base_l % 4 == 3).then_some(12 + pass_idx * 4 + step / 4)
}

/// Persistent `[max_chunk, W]` BF16 buffer bytes needed on each rank when `passes > 1`.
#[must_use]
pub fn persistent_buf_bytes(max_chunk: u32, passes: u32, cd_omega: f32) -> u64 {
    if passes <= 1 {
        return 0;
    }
    let one = u64::from(max_chunk) * W * 2;
    // anchor + m_prev + x_buf (+ m_ref when LoopCD-Hidden is active)
    let count = if cd_omega != 0.0 { 4 } else { 3 };
    count * one
}

// --------------------------------------------------------------------------- minimal safetensors reader

#[derive(Debug, Clone)]
struct StEntry {
    dtype: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

/// Minimal single-file safetensors reader (F32 / BF16 / F16).
pub struct SafeTensorFile {
    file: File,
    data_off: u64,
    entries: BTreeMap<String, StEntry>,
}

impl SafeTensorFile {
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut len_buf = [0u8; 8];
        file.read_exact_at(&mut len_buf, 0)
            .with_context(|| format!("reading safetensors header length: {}", path.display()))?;
        let hdr_len = u64::from_le_bytes(len_buf);
        ensure!(
            hdr_len <= 64 << 20,
            "{}: implausible safetensors header length {hdr_len}",
            path.display()
        );
        let mut hdr_bytes = vec![0u8; hdr_len as usize];
        file.read_exact_at(&mut hdr_bytes, 8)?;
        let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)
            .with_context(|| format!("parsing safetensors JSON header: {}", path.display()))?;
        let obj = hdr.as_object().context("safetensors header not an object")?;
        let mut entries = BTreeMap::new();
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v
                .get("dtype")
                .and_then(|x| x.as_str())
                .with_context(|| format!("{k}: missing dtype"))?
                .to_string();
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(|x| x.as_array())
                .with_context(|| format!("{k}: missing shape"))?
                .iter()
                .map(|x| x.as_u64().map(|n| n as usize))
                .collect::<Option<Vec<_>>>()
                .with_context(|| format!("{k}: non-integer shape"))?;
            let offs = v
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .with_context(|| format!("{k}: missing data_offsets"))?;
            ensure!(offs.len() == 2, "{k}: data_offsets len != 2");
            let start = offs[0].as_u64().context("data_offsets[0]")?;
            let end = offs[1].as_u64().context("data_offsets[1]")?;
            entries.insert(
                k.clone(),
                StEntry {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self {
            file,
            data_off: 8 + hdr_len,
            entries,
        })
    }

    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> anyhow::Result<&[usize]> {
        self.entries
            .get(name)
            .map(|e| e.shape.as_slice())
            .with_context(|| format!("missing tensor `{name}` in loop adapter"))
    }

    /// Read tensor as contiguous FP32 values.
    pub fn read_f32(&self, name: &str) -> anyhow::Result<Vec<f32>> {
        let e = self
            .entries
            .get(name)
            .with_context(|| format!("missing tensor `{name}` in loop adapter"))?;
        let n_bytes = (e.end - e.start) as usize;
        let mut raw = vec![0u8; n_bytes];
        self.file.read_exact_at(&mut raw, self.data_off + e.start)?;
        let n_elems: usize = e.shape.iter().product();
        match e.dtype.as_str() {
            "F32" => {
                ensure!(n_bytes == n_elems * 4, "{name}: F32 byte size mismatch");
                let mut out = Vec::with_capacity(n_elems);
                for c in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                Ok(out)
            }
            "BF16" => {
                ensure!(n_bytes == n_elems * 2, "{name}: BF16 byte size mismatch");
                let mut out = Vec::with_capacity(n_elems);
                for c in raw.chunks_exact(2) {
                    out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                }
                Ok(out)
            }
            other => bail!("{name}: unsupported loop adapter dtype `{other}`"),
        }
    }
}

// --------------------------------------------------------------------------- bf16 helpers

#[inline]
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round-to-nearest-even F32 -> BF16 (matches PyTorch `.to(torch.bfloat16)`).
#[inline]
#[must_use]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        // NaN: quiet
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let bias = 0x7fffu32 + lsb;
    (bits.wrapping_add(bias) >> 16) as u16
}

fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

fn f32_slice_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 2);
    for &x in v {
        b.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
    }
    b
}

/// Exact match to `layers.py:_clamp_slot`.
#[must_use]
pub fn clamp_slot(idx: usize, n_slots: usize, max_slot: Option<usize>) -> usize {
    let cap = if n_slots > 0 { n_slots - 1 } else { 0 };
    let cap = max_slot.map_or(cap, |ms| cap.min(ms));
    idx.min(cap)
}

/// Transpose `[rows, cols]` -> `[cols, rows]`.
fn transpose_f32(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    debug_assert_eq!(src.len(), rows * cols);
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = row[c];
        }
    }
    dst
}

// --------------------------------------------------------------------------- pre-folded host structs

/// Pre-folded `HCPreFoldedWorkspaceEntry` tensors for one pass `(p_idx, rem_idx)` (FP32).
#[derive(Debug, Clone)]
pub struct FoldedEntry {
    pub rank: u32,
    pub norm_s: Vec<f32>,      // [10240]
    pub norm_a: Vec<f32>,      // [10240]
    pub entry_a: Vec<f32>,     // [rank, 20480]
    pub entry_b_t: Vec<f32>,   // [rank, 10240] (transposed from [10240, rank] for coalesced GPU loads)
    pub tanh_gs_eff: Vec<f32>, // [10240] = tanh(g_state_base + pass[pi] + rem[ri])
    pub gm_eff: Vec<f32>,      // [10240] = g_mix_base + pass[pi] + rem[ri]
}

/// Pre-folded `HCPreFoldedCrossPassMixer` tensors for one `(pass, step_idx)` (FP32).
#[derive(Debug, Clone)]
pub struct FoldedMixer {
    pub rank: u32,
    pub norm: Vec<f32>,      // [10240]
    pub mix_a: Vec<f32>,     // [rank, 10240]
    pub mix_b_t: Vec<f32>,   // [rank, 10240] (transposed from [10240, rank])
    pub g_eff: Vec<f32>,     // [10240]
    pub dk_eff: Vec<f32>,    // [10240]
}

/// Pre-folded full (unsharded) LoRA pair `(A [r, k], B_eff_t [r, n])` in FP32.
#[derive(Debug, Clone)]
pub struct FoldedLora {
    pub r: usize,
    pub k: usize,
    pub n: usize,
    pub a: Vec<f32>,     // [r, k]
    pub b_eff_t: Vec<f32>, // [r, n] = (b * gate * scale)^T
}

/// One rank-sharded BF16 LoRA slice ready for GPU upload.
#[derive(Debug, Clone)]
pub struct ShardedLoraSlice {
    pub r: u32,
    pub k: u32,
    pub n: u32,
    pub col_off: u32,
    pub a_bf16: Vec<u8>,   // [r, k] bf16 LE bytes
    pub b_t_bf16: Vec<u8>, // [r, n] bf16 LE bytes
}

pub fn fold_workspace_entry(
    st: &SafeTensorFile,
    p_idx: usize,
    rem_idx: usize,
    per_pass: bool,
    max_slot: Option<usize>,
) -> anyhow::Result<FoldedEntry> {
    let norm_s = st.read_f32("workspace_entry.norm_s.weight")?;
    let norm_a = st.read_f32("workspace_entry.norm_a.weight")?;
    ensure!(norm_s.len() == HC_DIM && norm_a.len() == HC_DIM);
    let ea_shape = st.shape("workspace_entry.entry_a")?;
    let eb_shape = st.shape("workspace_entry.entry_b")?;
    ensure!(
        ea_shape.len() == 2 && ea_shape[1] == 2 * HC_DIM,
        "workspace_entry.entry_a shape {ea_shape:?} != [R, {}]",
        2 * HC_DIM
    );
    let rank = ea_shape[0];
    ensure!(
        eb_shape == [HC_DIM, rank],
        "workspace_entry.entry_b shape {eb_shape:?} != [{HC_DIM}, {rank}]"
    );
    let entry_a = st.read_f32("workspace_entry.entry_a")?;
    let entry_b = st.read_f32("workspace_entry.entry_b")?;
    let entry_b_t = transpose_f32(&entry_b, HC_DIM, rank);

    let mut gs = st.read_f32("workspace_entry.g_state_base")?;
    let mut gm = st.read_f32("workspace_entry.g_mix_base")?;
    ensure!(gs.len() == HC_DIM && gm.len() == HC_DIM);
    if per_pass && st.has("workspace_entry.g_state_pass") {
        let ns = st.shape("workspace_entry.g_state_pass")?[0];
        let pi = clamp_slot(p_idx, ns, max_slot);
        let ri = clamp_slot(rem_idx, ns, max_slot);
        let gsp = st.read_f32("workspace_entry.g_state_pass")?;
        let gsr = st.read_f32("workspace_entry.g_state_rem")?;
        let gmp = st.read_f32("workspace_entry.g_mix_pass")?;
        let gmr = st.read_f32("workspace_entry.g_mix_rem")?;
        for j in 0..HC_DIM {
            gs[j] += gsp[pi * HC_DIM + j] + gsr[ri * HC_DIM + j];
            gm[j] += gmp[pi * HC_DIM + j] + gmr[ri * HC_DIM + j];
        }
    }
    let tanh_gs_eff: Vec<f32> = gs.into_iter().map(f32::tanh).collect();
    Ok(FoldedEntry {
        rank: rank as u32,
        norm_s,
        norm_a,
        entry_a,
        entry_b_t,
        tanh_gs_eff,
        gm_eff: gm,
    })
}

pub fn fold_cross_pass_mixer(
    st: &SafeTensorFile,
    step_idx: usize,
    p_idx: usize,
    rem_idx: usize,
    per_pass: bool,
    max_slot: Option<usize>,
) -> anyhow::Result<FoldedMixer> {
    let pre = format!("core_steps.{step_idx}.mixer");
    let norm = st.read_f32(&format!("{pre}.norm.weight"))?;
    ensure!(norm.len() == HC_DIM);
    let ma_shape = st.shape(&format!("{pre}.mix_a"))?;
    let mb_shape = st.shape(&format!("{pre}.mix_b"))?;
    ensure!(
        ma_shape.len() == 2 && ma_shape[1] == HC_DIM,
        "{pre}.mix_a shape {ma_shape:?}"
    );
    let rank = ma_shape[0];
    ensure!(mb_shape == [HC_DIM, rank], "{pre}.mix_b shape {mb_shape:?}");
    let mix_a = st.read_f32(&format!("{pre}.mix_a"))?;
    let mix_b = st.read_f32(&format!("{pre}.mix_b"))?;
    let mix_b_t = transpose_f32(&mix_b, HC_DIM, rank);

    let mut g_eff = st.read_f32(&format!("{pre}.gamma"))?;
    let mut dk_eff = st.read_f32(&format!("{pre}.delta_kappa"))?;
    ensure!(g_eff.len() == HC_DIM && dk_eff.len() == HC_DIM);
    let gp_k = format!("{pre}.gamma_pass");
    if per_pass && st.has(&gp_k) {
        let ns = st.shape(&gp_k)?[0];
        let pi = clamp_slot(p_idx, ns, max_slot);
        let ri = clamp_slot(rem_idx, ns, max_slot);
        let gp = st.read_f32(&gp_k)?;
        let gr = st.read_f32(&format!("{pre}.gamma_rem"))?;
        let dp = st.read_f32(&format!("{pre}.dkappa_pass"))?;
        let dr = st.read_f32(&format!("{pre}.dkappa_rem"))?;
        for j in 0..HC_DIM {
            g_eff[j] += gp[pi * HC_DIM + j] + gr[ri * HC_DIM + j];
            dk_eff[j] += dp[pi * HC_DIM + j] + dr[ri * HC_DIM + j];
        }
    }
    Ok(FoldedMixer {
        rank: rank as u32,
        norm,
        mix_a,
        mix_b_t,
        g_eff,
        dk_eff,
    })
}

/// Exact match to `layers.py:fold_lora_pair`, returning `(A [r, k], B_eff_t [r, n])` in FP32.
pub fn fold_lora_pair(
    st: &SafeTensorFile,
    key_prefix: &str,
    lora_alpha: f32,
    p_idx: Option<usize>,
    rem_idx: Option<usize>,
    per_pass: bool,
    max_slot: Option<usize>,
) -> anyhow::Result<Option<FoldedLora>> {
    let ka = format!("{key_prefix}.lora_a");
    let kb = format!("{key_prefix}.lora_b");
    if !st.has(&ka) || !st.has(&kb) {
        return Ok(None);
    }
    let sa = st.shape(&ka)?;
    let sb = st.shape(&kb)?;
    ensure!(
        sa.len() == 2 && sb.len() == 2 && sa[0] == sb[1],
        "{key_prefix}: incompatible LoRA shapes a={sa:?}, b={sb:?}"
    );
    let (r, k, n) = (sa[0], sa[1], sb[0]);
    let a = st.read_f32(&ka)?; // [r, k]
    let b = st.read_f32(&kb)?; // [n, r]
    let scale = if r > 0 && lora_alpha > 0.0 {
        lora_alpha / (r as f32)
    } else if r > 0 {
        1.0
    } else {
        0.0
    };
    let mut gate = vec![1.0f32; r];
    if per_pass {
        if let (Some(p), Some(rem)) = (p_idx, rem_idx) {
            let kp = format!("{key_prefix}.pass_delta");
            let kr = format!("{key_prefix}.rem_delta");
            if st.has(&kp) && st.has(&kr) {
                let ns = st.shape(&kp)?[0];
                let pi = clamp_slot(p, ns, max_slot);
                let ri = clamp_slot(rem, ns, max_slot);
                let pd = st.read_f32(&kp)?;
                let rd = st.read_f32(&kr)?;
                for i in 0..r {
                    gate[i] += pd[pi * r + i] + rd[ri * r + i];
                }
            }
        }
    }
    // b_eff[j, i] = b[j, i] * gate[i] * scale -> b_eff_t[i, j] = b[j, i] * gate[i] * scale
    let mut b_eff_t = vec![0.0f32; r * n];
    for i in 0..r {
        let s = gate[i] * scale;
        for j in 0..n {
            b_eff_t[i * n + j] = b[j * r + i] * s;
        }
    }
    Ok(Some(FoldedLora { r, k, n, a, b_eff_t }))
}

impl FoldedLora {
    /// Whole (unsharded) slice at `col_off`.
    #[must_use]
    pub fn slice_whole(&self, col_off: u32) -> ShardedLoraSlice {
        ShardedLoraSlice {
            r: self.r as u32,
            k: self.k as u32,
            n: self.n as u32,
            col_off,
            a_bf16: f32_slice_to_bf16_bytes(&self.a),
            b_t_bf16: f32_slice_to_bf16_bytes(&self.b_eff_t),
        }
    }

    /// Column-parallel output slice: keep full `A [r, k]`, take `b_eff_t[:, ranges]` concatenated.
    #[must_use]
    pub fn slice_out_ranges(&self, ranges: &[(usize, usize)], col_off: u32) -> ShardedLoraSlice {
        let n_out: usize = ranges.iter().map(|&(lo, hi)| hi - lo).sum();
        let mut b_sub = Vec::with_capacity(self.r * n_out);
        for i in 0..self.r {
            let row = &self.b_eff_t[i * self.n..(i + 1) * self.n];
            for &(lo, hi) in ranges {
                b_sub.extend_from_slice(&row[lo..hi]);
            }
        }
        ShardedLoraSlice {
            r: self.r as u32,
            k: self.k as u32,
            n: n_out as u32,
            col_off,
            a_bf16: f32_slice_to_bf16_bytes(&self.a),
            b_t_bf16: f32_slice_to_bf16_bytes(&b_sub),
        }
    }

    /// Row-parallel input slice: take `A[:, k_lo..k_hi]`, keep full `b_eff_t [r, n]`.
    #[must_use]
    pub fn slice_in_range(&self, k_lo: usize, k_hi: usize, col_off: u32) -> ShardedLoraSlice {
        let k_sub = k_hi - k_lo;
        let mut a_sub = Vec::with_capacity(self.r * k_sub);
        for i in 0..self.r {
            let row = &self.a[i * self.k..(i + 1) * self.k];
            a_sub.extend_from_slice(&row[k_lo..k_hi]);
        }
        ShardedLoraSlice {
            r: self.r as u32,
            k: k_sub as u32,
            n: self.n as u32,
            col_off,
            a_bf16: f32_slice_to_bf16_bytes(&a_sub),
            b_t_bf16: f32_slice_to_bf16_bytes(&self.b_eff_t),
        }
    }
}

/// Host-staged sharded LoRA set for one decoder layer on one rank.
#[derive(Debug, Clone, Default)]
pub struct LayerLoraHost {
    pub attn_in: Vec<ShardedLoraSlice>,
    pub attn_out: Option<ShardedLoraSlice>,
    pub router: Option<ShardedLoraSlice>,
    pub shared_gu: Vec<ShardedLoraSlice>,
    pub shared_down: Option<ShardedLoraSlice>,
}

/// Fold and TP-shard all LoRA hooks for decoder layer `base_l` under `key_prefix`.
#[allow(clippy::too_many_arguments)]
pub fn fold_layer_loras(
    st: &SafeTensorFile,
    key_prefix: &str,
    base_l: u32,
    dm: &Dims,
    lora_alpha: f32,
    p_idx: Option<usize>,
    rem_idx: Option<usize>,
    per_pass: bool,
    max_slot: Option<usize>,
) -> anyhow::Result<LayerLoraHost> {
    let mut out = LayerLoraHost::default();
    let fold = |sub: &str| {
        fold_lora_pair(
            st,
            &format!("{key_prefix}.{sub}"),
            lora_alpha,
            p_idx,
            rem_idx,
            per_pass,
            max_slot,
        )
    };
    let tp = dm.tp as usize;
    let rank = dm.rank as usize;
    let is_qsa = base_l % 4 == 3;

    if is_qsa {
        let q_part = (dm.nq * 2 * super::exec::HD) as usize; // 6144 at TP=2
        let kv_part = (dm.nkv * super::exec::HD) as usize; // 512 at TP=2
        if let Some(p) = fold("self_attn.q_proj")? {
            ensure!(p.k == H as usize && p.n == q_part * tp);
            out.attn_in.push(p.slice_out_ranges(&[(rank * q_part, (rank + 1) * q_part)], 0));
        }
        if let Some(p) = fold("self_attn.k_proj")? {
            ensure!(p.k == H as usize && p.n == kv_part * tp);
            out.attn_in.push(p.slice_out_ranges(
                &[(rank * kv_part, (rank + 1) * kv_part)],
                q_part as u32,
            ));
        }
        if let Some(p) = fold("self_attn.v_proj")? {
            ensure!(p.k == H as usize && p.n == kv_part * tp);
            out.attn_in.push(p.slice_out_ranges(
                &[(rank * kv_part, (rank + 1) * kv_part)],
                (q_part + kv_part) as u32,
            ));
        }
        if let Some(p) = fold("self_attn.o_proj")? {
            let k_part = (dm.nq * super::exec::HD) as usize; // 3072 at TP=2
            ensure!(p.k == k_part * tp && p.n == H as usize);
            out.attn_out = Some(p.slice_in_range(rank * k_part, (rank + 1) * k_part, 0));
        }
    } else {
        // GDN: `in_proj_qkv` is [Q(2048), K(2048), V(6144)] -> TP rank r holds [Q_r, K_r, V_r]
        let kd_part = (dm.hk * 128) as usize; // 1024 at TP=2
        let vd_part = (dm.hv * 128) as usize; // 3072 at TP=2
        let kd_full = kd_part * tp; // 2048
        let vd_full = vd_part * tp; // 6144
        let hv_part = dm.hv as usize; // 24 at TP=2
        if let Some(p) = fold("linear_attn.in_proj_qkv")? {
            ensure!(p.k == H as usize && p.n == 2 * kd_full + vd_full);
            let ranges = [
                (rank * kd_part, (rank + 1) * kd_part),
                (kd_full + rank * kd_part, kd_full + (rank + 1) * kd_part),
                (
                    2 * kd_full + rank * vd_part,
                    2 * kd_full + (rank + 1) * vd_part,
                ),
            ];
            out.attn_in.push(p.slice_out_ranges(&ranges, 0));
        }
        if let Some(p) = fold("linear_attn.in_proj_z")? {
            ensure!(p.k == H as usize && p.n == vd_full);
            out.attn_in.push(p.slice_out_ranges(
                &[(rank * vd_part, (rank + 1) * vd_part)],
                dm.conv as u32,
            ));
        }
        // Note: Saber's merged `o` puts `in_proj_b` at `conv + zn`, then `in_proj_a` at `conv + zn + hv`!
        if let Some(p) = fold("linear_attn.in_proj_b")? {
            ensure!(p.k == H as usize && p.n == hv_part * tp);
            out.attn_in.push(p.slice_out_ranges(
                &[(rank * hv_part, (rank + 1) * hv_part)],
                (dm.conv + dm.zn) as u32,
            ));
        }
        if let Some(p) = fold("linear_attn.in_proj_a")? {
            ensure!(p.k == H as usize && p.n == hv_part * tp);
            out.attn_in.push(p.slice_out_ranges(
                &[(rank * hv_part, (rank + 1) * hv_part)],
                (dm.conv + dm.zn + dm.hv) as u32,
            ));
        }
        if let Some(p) = fold("linear_attn.out_proj")? {
            ensure!(p.k == vd_full && p.n == H as usize);
            out.attn_out = Some(p.slice_in_range(rank * vd_part, (rank + 1) * vd_part, 0));
        }
    }

    // MoE router (`mlp.gate`, replicated [512, 2560])
    if let Some(p) = fold("mlp.gate")? {
        ensure!(p.k == H as usize && p.n == 512);
        out.router = Some(p.slice_whole(0));
    }

    // Shared expert (`gate_proj`, `up_proj`, `down_proj`):
    // Under `--fn-experts tp2` (`dm.xtp2 == true`), each rank computes half `r` (inter = 320).
    // Under EP (`dm.xtp2 == false`), rank 0 holds the whole shared expert (inter = 640); rank 1's
    // `meta[2] < 0` so kernels cleanly no-op, and we still upload nothing extra on rank 1.
    if dm.shared {
        let inter = dm.x_inter() as usize; // 320 under tp2, 640 under EP
        let (lo, hi) = if dm.xtp2 {
            (rank * inter, (rank + 1) * inter)
        } else {
            (0, inter)
        };
        if let Some(p) = fold("mlp.shared_expert.gate_proj")? {
            ensure!(p.k == H as usize && p.n == 640);
            out.shared_gu.push(p.slice_out_ranges(&[(lo, hi)], 0));
        }
        if let Some(p) = fold("mlp.shared_expert.up_proj")? {
            ensure!(p.k == H as usize && p.n == 640);
            out.shared_gu
                .push(p.slice_out_ranges(&[(lo, hi)], inter as u32));
        }
        if let Some(p) = fold("mlp.shared_expert.down_proj")? {
            ensure!(p.k == 640 && p.n == H as usize);
            out.shared_down = Some(p.slice_in_range(lo, hi, 0));
        }
    }

    Ok(out)
}

// --------------------------------------------------------------------------- device-side handles

#[derive(Debug, Clone, Copy, Default)]
pub struct LoraSliceW {
    pub a: u64,
    pub b_t: u64,
    pub r: u32,
    pub k: u32,
    pub n: u32,
    pub col_off: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LayerLoraW {
    pub attn_in: [Option<LoraSliceW>; 4],
    pub attn_out: Option<LoraSliceW>,
    pub router: Option<LoraSliceW>,
    pub shared_gu: [Option<LoraSliceW>; 2],
    pub shared_down: Option<LoraSliceW>,
}

impl LayerLoraW {
    #[must_use]
    pub fn has_moe_lora(&self) -> bool {
        self.router.is_some()
            || self.shared_gu.iter().any(Option::is_some)
            || self.shared_down.is_some()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EntryW {
    pub norm_s: u64,
    pub norm_a: u64,
    pub entry_a: u64,
    pub entry_b_t: u64,
    pub tanh_gs: u64,
    pub gm: u64,
    pub rank: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct MixerLoopW {
    pub norm: u64,
    pub mix_a: u64,
    pub mix_b_t: u64,
    pub g_eff: u64,
    pub dk_eff: u64,
    pub rank: u32,
}

/// All device-resident looped adapter weights + persistent inter-pass buffers on one rank.
pub struct LoopDev {
    pub cfg: LoopConfig,
    pub entries: Vec<EntryW>,
    pub mixers: Vec<Vec<MixerLoopW>>,
    pub core_loras: Vec<Vec<LayerLoraW>>,
    pub coda_loras: Vec<LayerLoraW>,
    /// Persistent `[max_chunk, W]` BF16 buffers (fixed device addresses for HIP Graph capture).
    pub anchor: u64,
    pub m_prev: u64,
    pub x_buf: u64,
    pub m_ref: u64,
    pub weight_bytes: u64,
    pub buf_bytes: u64,
    pub total_hooks: usize,
    _owned: Owned,
}

fn up_slice(
    s: &ShardedLoraSlice,
    owned: &mut Owned,
    hip: &HipThread,
    st: &Stream,
) -> anyhow::Result<LoraSliceW> {
    Ok(LoraSliceW {
        a: owned.up(hip, st, &s.a_bf16)?,
        b_t: owned.up(hip, st, &s.b_t_bf16)?,
        r: s.r,
        k: s.k,
        n: s.n,
        col_off: s.col_off,
    })
}

fn up_layer_lora(
    h: &LayerLoraHost,
    owned: &mut Owned,
    hip: &HipThread,
    st: &Stream,
) -> anyhow::Result<(LayerLoraW, usize)> {
    let mut w = LayerLoraW::default();
    let mut count = 0usize;
    for (idx, sl) in h.attn_in.iter().enumerate() {
        ensure!(idx < 4, "too many attn_in LoRA slices");
        w.attn_in[idx] = Some(up_slice(sl, owned, hip, st)?);
        count += 1;
    }
    if let Some(sl) = &h.attn_out {
        w.attn_out = Some(up_slice(sl, owned, hip, st)?);
        count += 1;
    }
    if let Some(sl) = &h.router {
        w.router = Some(up_slice(sl, owned, hip, st)?);
        count += 1;
    }
    for (idx, sl) in h.shared_gu.iter().enumerate() {
        ensure!(idx < 2, "too many shared_gu LoRA slices");
        w.shared_gu[idx] = Some(up_slice(sl, owned, hip, st)?);
        count += 1;
    }
    if let Some(sl) = &h.shared_down {
        w.shared_down = Some(up_slice(sl, owned, hip, st)?);
        count += 1;
    }
    Ok((w, count))
}

impl LoopDev {
    /// Load, pre-fold, TP-shard, and upload the loop adapter + persistent buffers onto this rank.
    pub fn load(
        cfg: LoopConfig,
        dm: &Dims,
        max_chunk: u32,
        hip: &HipThread,
        stream: &Stream,
    ) -> anyhow::Result<Self> {
        ensure!(cfg.active(), "LoopDev::load called with num_passes <= 1");
        let st = SafeTensorFile::open(&cfg.ckpt_path)?;
        let mut owned = Owned::new();
        let max_slot = cfg.effective_max_slot();
        let t = cfg.num_passes as usize;
        let cs = cfg.core_start;
        let ce = cfg.core_end;
        let core_len = (ce - cs) as usize;

        let mut entries = Vec::with_capacity(t - 1);
        let mut mixers = Vec::with_capacity(t - 1);
        let mut core_loras = Vec::with_capacity(t - 1);
        let mut total_hooks = 0usize;

        for p in 1..t {
            let p_idx = p - 1;
            let rem_idx = t - 1 - p;
            let fe = fold_workspace_entry(
                &st,
                p_idx,
                rem_idx,
                cfg.per_pass_conditioning,
                max_slot,
            )?;
            entries.push(EntryW {
                norm_s: owned.up(hip, stream, &f32_slice_to_bytes(&fe.norm_s))?,
                norm_a: owned.up(hip, stream, &f32_slice_to_bytes(&fe.norm_a))?,
                entry_a: owned.up(hip, stream, &f32_slice_to_bytes(&fe.entry_a))?,
                entry_b_t: owned.up(hip, stream, &f32_slice_to_bytes(&fe.entry_b_t))?,
                tanh_gs: owned.up(hip, stream, &f32_slice_to_bytes(&fe.tanh_gs_eff))?,
                gm: owned.up(hip, stream, &f32_slice_to_bytes(&fe.gm_eff))?,
                rank: fe.rank,
            });

            let mut pass_mixers = Vec::with_capacity(core_len);
            let mut pass_loras = Vec::with_capacity(core_len);
            for i in 0..core_len {
                let fm = fold_cross_pass_mixer(
                    &st,
                    i,
                    p_idx,
                    rem_idx,
                    cfg.per_pass_conditioning,
                    max_slot,
                )?;
                pass_mixers.push(MixerLoopW {
                    norm: owned.up(hip, stream, &f32_slice_to_bytes(&fm.norm))?,
                    mix_a: owned.up(hip, stream, &f32_slice_to_bytes(&fm.mix_a))?,
                    mix_b_t: owned.up(hip, stream, &f32_slice_to_bytes(&fm.mix_b_t))?,
                    g_eff: owned.up(hip, stream, &f32_slice_to_bytes(&fm.g_eff))?,
                    dk_eff: owned.up(hip, stream, &f32_slice_to_bytes(&fm.dk_eff))?,
                    rank: fm.rank,
                });
                let lh = fold_layer_loras(
                    &st,
                    &format!("core_steps.{i}.layer"),
                    cs + i as u32,
                    dm,
                    cfg.lora_alpha,
                    Some(p_idx),
                    Some(rem_idx),
                    cfg.per_pass_conditioning,
                    max_slot,
                )?;
                let (lw, n_h) = up_layer_lora(&lh, &mut owned, hip, stream)?;
                total_hooks += n_h;
                pass_loras.push(lw);
            }
            mixers.push(pass_mixers);
            core_loras.push(pass_loras);
        }

        let mut coda_loras = Vec::with_capacity(cfg.coda_lora_layers as usize);
        for j in 0..cfg.coda_lora_layers as usize {
            let lh = fold_layer_loras(
                &st,
                &format!("coda.{j}"),
                ce + j as u32,
                dm,
                cfg.lora_alpha,
                None,
                None,
                false,
                max_slot,
            )?;
            let (lw, n_h) = up_layer_lora(&lh, &mut owned, hip, stream)?;
            total_hooks += n_h;
            coda_loras.push(lw);
        }

        let weight_bytes = owned.bytes;
        let one = u64::from(max_chunk) * W * 2;
        let mut alloc_zero = || -> anyhow::Result<u64> {
            let d = hip.malloc(one.max(256))?;
            hip.memset(&d, 0, stream)?;
            let a = d.addr().as_u64();
            owned.bytes += one;
            owned.bufs.push(d);
            Ok(a)
        };
        let anchor = alloc_zero()?;
        let m_prev = alloc_zero()?;
        let x_buf = alloc_zero()?;
        let m_ref = if cfg.loop_cd_omega != 0.0 {
            alloc_zero()?
        } else {
            0
        };
        let buf_bytes = owned.bytes - weight_bytes;

        Ok(Self {
            cfg,
            entries,
            mixers,
            core_loras,
            coda_loras,
            anchor,
            m_prev,
            x_buf,
            m_ref,
            weight_bytes,
            buf_bytes,
            total_hooks,
            _owned: owned,
        })
    }

    #[must_use]
    pub fn coda_lora(&self, base_l: u32) -> Option<LayerLoraW> {
        let ce = self.cfg.core_end;
        if base_l >= ce && base_l < ce + self.cfg.coda_lora_layers {
            self.coda_loras.get((base_l - ce) as usize).copied()
        } else {
            None
        }
    }

    /// D2D copy `bytes` between two persistent buffers owned by this `LoopDev` (HIP-Graph safe).
    pub fn copy_buf(
        &self,
        hip: &HipThread,
        stream: &Stream,
        dst_addr: u64,
        src_addr: u64,
        bytes: u64,
    ) -> anyhow::Result<()> {
        let find = |a: u64| -> anyhow::Result<(&saber_hip::DevicePtr, u64)> {
            self._owned
                .bufs
                .iter()
                .find(|d| a >= d.addr().as_u64() && a + bytes <= d.addr().as_u64() + d.len())
                .map(|d| (d, a - d.addr().as_u64()))
                .with_context(|| format!("LoopDev::copy_buf: addr {a:#x} (+{bytes} B) not owned"))
        };
        let (dd, doff) = find(dst_addr)?;
        let (sd, soff) = find(src_addr)?;
        hip.run_batch(&[saber_hip::Job::MemcpyD2d {
            dst: dd,
            dst_offset: doff,
            src: sd,
            src_offset: soff,
            bytes,
            stream,
        }])?;
        Ok(())
    }
}

// --------------------------------------------------------------------------- pure-host reference math (for parity tests)

#[cfg(test)]
pub fn ref_grouped_rmsnorm(x: &[f32], w: &[f32], groups: usize, gdim: usize, eps: f32) -> Vec<f32> {
    let dim = groups * gdim;
    let m = x.len() / dim;
    let mut out = vec![0.0f32; x.len()];
    for t in 0..m {
        for g in 0..groups {
            let off = t * dim + g * gdim;
            let mut sum2 = 0.0f32;
            for j in 0..gdim {
                let v = x[off + j];
                sum2 += v * v;
            }
            let rsqrt = 1.0f32 / (sum2 / (gdim as f32) + eps).sqrt();
            for j in 0..gdim {
                out[off + j] = x[off + j] * rsqrt * w[g * gdim + j];
            }
        }
    }
    out
}

#[cfg(test)]
pub fn ref_workspace_entry(anchor: &[f32], s_prev: &[f32], e: &FoldedEntry) -> Vec<f32> {
    let m = anchor.len() / HC_DIM;
    let r = e.rank as usize;
    let ns = ref_grouped_rmsnorm(s_prev, &e.norm_s, HC_COUNT as usize, HC_GDIM, LOOP_EPS);
    let na = ref_grouped_rmsnorm(anchor, &e.norm_a, HC_COUNT as usize, HC_GDIM, LOOP_EPS);
    let mut out = vec![0.0f32; m * HC_DIM];
    for t in 0..m {
        let mut a_rms = [0.0f32; HC_COUNT as usize];
        for g in 0..HC_COUNT as usize {
            let off = t * HC_DIM + g * HC_GDIM;
            let mut sum2 = 0.0f32;
            for j in 0..HC_GDIM {
                let v = anchor[off + j];
                sum2 += v * v;
            }
            a_rms[g] = (sum2 / (HC_GDIM as f32) + LOOP_EPS).sqrt();
        }
        let mut h = vec![0.0f32; r];
        for ri in 0..r {
            let w_row = &e.entry_a[ri * 2 * HC_DIM..(ri + 1) * 2 * HC_DIM];
            let mut acc = 0.0f32;
            for j in 0..HC_DIM {
                acc += ns[t * HC_DIM + j] * w_row[j];
            }
            for j in 0..HC_DIM {
                acc += na[t * HC_DIM + j] * w_row[HC_DIM + j];
            }
            h[ri] = acc;
        }
        for j in 0..HC_DIM {
            let mut delta = 0.0f32;
            for ri in 0..r {
                delta += h[ri] * e.entry_b_t[ri * HC_DIM + j];
            }
            let af = anchor[t * HC_DIM + j];
            let s_hat = ns[t * HC_DIM + j] * a_rms[j / HC_GDIM];
            out[t * HC_DIM + j] = af + e.tanh_gs_eff[j] * (s_hat - af) + e.gm_eff[j] * delta;
        }
    }
    out
}

#[cfg(test)]
pub fn ref_cross_pass_mixer(x: &[f32], m_prev: &[f32], mx: &FoldedMixer) -> Vec<f32> {
    let m = x.len() / HC_DIM;
    let r = mx.rank as usize;
    let u = ref_grouped_rmsnorm(m_prev, &mx.norm, HC_COUNT as usize, HC_GDIM, LOOP_EPS);
    let mut out = vec![0.0f32; m * HC_DIM];
    for t in 0..m {
        let mut h = vec![0.0f32; r];
        for ri in 0..r {
            let w_row = &mx.mix_a[ri * HC_DIM..(ri + 1) * HC_DIM];
            let mut acc = 0.0f32;
            for j in 0..HC_DIM {
                acc += u[t * HC_DIM + j] * w_row[j];
            }
            h[ri] = acc;
        }
        for j in 0..HC_DIM {
            let mut delta = 0.0f32;
            for ri in 0..r {
                delta += h[ri] * mx.mix_b_t[ri * HC_DIM + j];
            }
            let xf = x[t * HC_DIM + j];
            out[t * HC_DIM + j] = xf + mx.dk_eff[j] * xf + mx.g_eff[j] * delta;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logical_layer_and_tier_indexing_invariants() {
        // T=1 matches stock Flash-Next identically
        assert_eq!(extra_layers(1), 0);
        assert_eq!(total_qsa(1), 13);
        assert_eq!(pool_len(1), 49);
        assert_eq!(tier_layer_of_pool(3, 1), Some(0));
        assert_eq!(tier_layer_of_pool(47, 1), Some(11));
        assert_eq!(tier_layer_of_pool(48, 1), Some(12));
        assert_eq!(tier_layer_of_pool(4, 1), None);

        // T=2: 16 extra core layers (12 GDN + 4 QSA), 17 QSA total, MTP at 16
        assert_eq!(extra_layers(2), 16);
        assert_eq!(total_qsa(2), 17);
        assert_eq!(pool_len(2), 65);
        assert_eq!(pool_index(1, 16), 49);
        assert_eq!(pool_index(1, 19), 52);
        assert_eq!(pool_index(1, 31), 64);
        assert_eq!(base_layer_of_pool(52), 19);
        assert_eq!(base_layer_of_pool(64), 31);
        assert_eq!(tier_layer_of_pool(52, 2), Some(12));
        assert_eq!(tier_layer_of_pool(56, 2), Some(13));
        assert_eq!(tier_layer_of_pool(60, 2), Some(14));
        assert_eq!(tier_layer_of_pool(64, 2), Some(15));
        assert_eq!(tier_layer_of_pool(48, 2), Some(16));
        assert_eq!(tier_layer_of_pool(49, 2), None);

        // T=3: 32 extra core layers, 21 QSA total, MTP at 20
        assert_eq!(total_qsa(3), 21);
        assert_eq!(pool_len(3), 81);
        assert_eq!(tier_layer_of_pool(pool_index(2, 19), 3), Some(16));
        assert_eq!(tier_layer_of_pool(pool_index(2, 31), 3), Some(19));
        assert_eq!(tier_layer_of_pool(48, 3), Some(20));
    }

    #[test]
    fn real_adapter_loads_and_tp2_shards_reconstruct_whole() {
        let p = Path::new("/srv/models/saber-models/saber-packs/qwen38-flashnext-loop-adapter/ckpt_final.safetensors");
        if !p.is_file() {
            return;
        }
        let cfg = LoopConfig::load(p, Some(2), None).unwrap();
        assert_eq!(cfg.num_passes, 2);
        assert_eq!(cfg.core_start, 16);
        assert_eq!(cfg.core_end, 32);
        assert_eq!(cfg.coda_lora_layers, 8);
        assert_eq!(cfg.lora_alpha, 32.0);
        assert_eq!(cfg.loop_cd_omega, 0.0);

        let st = SafeTensorFile::open(p).unwrap();
        let fe = fold_workspace_entry(&st, 0, 0, true, cfg.effective_max_slot()).unwrap();
        assert_eq!(fe.rank, 128);
        assert_eq!(fe.tanh_gs_eff.len(), HC_DIM);
        for i in 0..16 {
            let fm = fold_cross_pass_mixer(&st, i, 0, 0, true, cfg.effective_max_slot()).unwrap();
            assert_eq!(fm.rank, 128);
        }

        // Verify TP=2 rank0 + rank1 row-parallel out_proj LoRA sum == TP=1 whole!
        let dm0 = Dims::new(2, 0).experts_tp2();
        let dm1 = Dims::new(2, 1).experts_tp2();
        let h0 = fold_layer_loras(&st, "core_steps.0.layer", 16, &dm0, 32.0, Some(0), Some(0), true, None).unwrap();
        let h1 = fold_layer_loras(&st, "core_steps.0.layer", 16, &dm1, 32.0, Some(0), Some(0), true, None).unwrap();
        assert_eq!(h0.attn_in.len(), 4);
        assert_eq!(h1.attn_in.len(), 4);
        assert!(h0.attn_out.is_some() && h1.attn_out.is_some());
        assert!(h0.router.is_some() && h1.router.is_some());
        assert_eq!(h0.shared_gu.len(), 2);
        assert!(h0.shared_down.is_some() && h1.shared_down.is_some());

        // Check row-parallel linearity on out_proj (k=6144 = 3072 + 3072):
        let full = fold_lora_pair(&st, "core_steps.0.layer.linear_attn.out_proj", 32.0, Some(0), Some(0), true, None)
            .unwrap()
            .unwrap();
        let x: Vec<f32> = (0..6144).map(|i| ((i % 29) as f32 - 14.0) * 0.01).collect();
        let run_bf16_lora = |sl: &ShardedLoraSlice, xin: &[f32]| -> Vec<f32> {
            let (r, k, n) = (sl.r as usize, sl.k as usize, sl.n as usize);
            let a: Vec<f32> = sl.a_bf16.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
            let bt: Vec<f32> = sl.b_t_bf16.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
            let mut h = vec![0.0f32; r];
            for ri in 0..r {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    acc += xin[ki] * a[ri * k + ki];
                }
                h[ri] = acc;
            }
            let mut y = vec![0.0f32; n];
            for j in 0..n {
                let mut acc = 0.0f32;
                for ri in 0..r {
                    acc += h[ri] * bt[ri * n + j];
                }
                y[j] = acc;
            }
            y
        };
        let y0 = run_bf16_lora(h0.attn_out.as_ref().unwrap(), &x[0..3072]);
        let y1 = run_bf16_lora(h1.attn_out.as_ref().unwrap(), &x[3072..6144]);
        let y_full = run_bf16_lora(&full.slice_whole(0), &x);
        let max_diff = y0
            .iter()
            .zip(&y1)
            .zip(&y_full)
            .map(|((a, b), c)| ((a + b) - c).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "TP2 out_proj LoRA linearity max_diff={max_diff}");

        // Exercise ref_workspace_entry + ref_cross_pass_mixer on real folded weights (T=2 and T=3)
        let anchor: Vec<f32> = (0..HC_DIM).map(|i| ((i % 37) as f32 - 18.0) * 0.02).collect();
        let s_prev: Vec<f32> = (0..HC_DIM).map(|i| ((i % 41) as f32 - 20.0) * 0.02).collect();
        let entry_out = ref_workspace_entry(&anchor, &s_prev, &fe);
        assert_eq!(entry_out.len(), HC_DIM);
        assert!(entry_out.iter().all(|v| v.is_finite()));
        let entry_delta = entry_out
            .iter()
            .zip(&anchor)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(entry_delta > 1e-4, "workspace_entry should modify anchor");

        let fm0 = fold_cross_pass_mixer(&st, 0, 0, 0, true, None).unwrap();
        let mix_out = ref_cross_pass_mixer(&entry_out, &s_prev, &fm0);
        assert_eq!(mix_out.len(), HC_DIM);
        assert!(mix_out.iter().all(|v| v.is_finite()));

        // Per-pass conditioning: T=3 pass 1 (p_idx=0, rem_idx=1) differs from T=2 (p_idx=0, rem_idx=0)
        let fe_t3 = fold_workspace_entry(&st, 0, 1, true, None).unwrap();
        let entry_t3 = ref_workspace_entry(&anchor, &s_prev, &fe_t3);
        let pass_diff = entry_out
            .iter()
            .zip(&entry_t3)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(pass_diff > 1e-6, "per_pass_conditioning rem_delta must differentiate T=2 vs T=3");
    }

    #[test]
    fn host_emission_packs_every_flashnext_loop_kernel_against_manifest() {
        let prebuilt = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../prebuilt/gfx1201");
        if !prebuilt.join("flashnext_loop.manifest.toml").is_file() {
            return;
        }
        let decls = super::super::kern::Decls::load(&prebuilt).unwrap();
        let rules = saber_kernels::flashnext::FlashNextRules::prod().unwrap();
        let dm = Dims::new(2, 0).experts_tp2();
        let sizes = super::super::kern::ArenaSizes {
            scratch: 128 << 20,
            zero: 4 << 20,
            ones: 4 << 20,
            carry: 32 << 20,
        };
        let arena = super::super::kern::Arena::carve(0x1000_0000, sizes);
        let mut em = super::super::exec::Emitter::new(&decls, &rules, dm, arena);

        // 1. Entry + Mixer (single-row decode and tiled >512 prefill) + LoopCD
        let ew = EntryW {
            norm_s: 0x2000,
            norm_a: 0x3000,
            entry_a: 0x4000,
            entry_b_t: 0x5000,
            tanh_gs: 0x6000,
            gm: 0x7000,
            rank: 128,
        };
        em.loop_workspace_entry(&ew, 0x1_0000, 0x2_0000, 0x3_0000, 1).unwrap();
        assert_eq!(em.recs.len(), 3);
        em.recs.clear();
        em.loop_workspace_entry(&ew, 0x1_0000, 0x2_0000, 0x3_0000, 700).unwrap();
        assert_eq!(em.recs.len(), 6, "700 rows = 2 tiles of 3 launches");
        em.recs.clear();

        let mw = MixerLoopW {
            norm: 0x2000,
            mix_a: 0x3000,
            mix_b_t: 0x4000,
            g_eff: 0x5000,
            dk_eff: 0x6000,
            rank: 128,
        };
        em.loop_cross_pass_mixer(&mw, 0x3_0000, 0x2_0000, 0x3_0000, 4).unwrap();
        assert_eq!(em.recs.len(), 3);
        em.recs.clear();

        em.loop_cd_hidden(0x2_0000, 0x4_0000, 4, 0.15, true).unwrap();
        assert_eq!(em.recs.len(), 1);
        assert_eq!(em.recs[0].sym, "fn_loop_cd_hidden_bf16");

        // 2. Verify all 3 LoRA kernel ABI signatures pack cleanly against flashnext_loop.manifest.toml
        use super::super::kern::Arg;
        let _ = decls
            .pack(
                "fn_lora_proj_a_bf16",
                &[
                    Arg::P(0x1000),
                    Arg::P(0x2000),
                    Arg::P(0x3000),
                    Arg::I(4),
                    Arg::I(2560),
                    Arg::I(16),
                ],
            )
            .unwrap();
        let _ = decls
            .pack(
                "fn_lora_shared_down_proj_a_bf16",
                &[
                    Arg::P(0x1000),
                    Arg::P(0x2000),
                    Arg::P(0x3000),
                    Arg::P(0x4000),
                    Arg::I(4),
                    Arg::I(320),
                    Arg::I(16),
                ],
            )
            .unwrap();
        let _ = decls
            .pack(
                "fn_lora_add_b_bf16",
                &[
                    Arg::P(0x1000),
                    Arg::P(0x2000),
                    Arg::P(0x3000),
                    Arg::P(0),
                    Arg::I(4),
                    Arg::I(16),
                    Arg::I(512),
                    Arg::I(0),
                    Arg::I(512),
                ],
            )
            .unwrap();
    }

    #[test]
    fn stage_schedule_matches_execution_order_and_buffer_parity() {
        for passes in 1..=4 {
            let sched = stage_schedule(passes);
            assert_eq!(sched.len(), (48 + extra_layers(passes)) as usize);
            let mut visited = vec![false; sched.len()];
            for l in 0..48u32 {
                let s = stage_step_base(l, passes) as usize;
                assert_eq!(sched[s], l);
                assert!(!visited[s]);
                visited[s] = true;
                if passes > 1 && l + 1 == CORE_END {
                    for p in 1..passes {
                        for bl in CORE_START..CORE_END {
                            let se = stage_step_extra(p, bl) as usize;
                            assert_eq!(sched[se], bl);
                            assert!(!visited[se]);
                            visited[se] = true;
                        }
                    }
                }
            }
            assert!(visited.iter().all(|&v| v));
            // Any buffer count dividing CORE_LEN (1, 2, 4, 8, 16) maps every physical layer
            // to the exact same ring buffer slot across all passes, preserving xptr retargets.
            for buffers in [1u32, 2, 4, 8, 16] {
                for (step, &l) in sched.iter().enumerate() {
                    assert_eq!((step as u32) % buffers, l % buffers);
                }
            }
        }
    }

    #[test]
    fn loop_cache_tag_distinguishes_passes_omega_and_bytes() {
        let dir = std::env::temp_dir().join(format!(
            "saber-loop-tag-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = dir.join("a.safetensors");
        let p2 = dir.join("b.safetensors");
        std::fs::write(&p1, b"adapter-weights-v1").unwrap();
        std::fs::write(&p2, b"adapter-weights-v2").unwrap();
        let base = LoopConfig {
            ckpt_path: p1.clone(),
            num_passes: 2,
            core_start: CORE_START,
            core_end: CORE_END,
            coda_lora_layers: 8,
            mode: "gated_workspace".into(),
            lora_alpha: 32.0,
            per_pass_conditioning: true,
            t_max: None,
            clamp_pass_idx: None,
            loop_cd_omega: 0.0,
            loop_cd_ref_first: false,
            loop_cd_rms_match: true,
        };
        let t2 = base.cache_tag().unwrap();
        let t3 = LoopConfig { num_passes: 3, ..base.clone() }.cache_tag().unwrap();
        let tw = LoopConfig { loop_cd_omega: 0.5, ..base.clone() }.cache_tag().unwrap();
        let tb = LoopConfig { ckpt_path: p2, ..base.clone() }.cache_tag().unwrap();
        assert_ne!(t2, t3);
        assert_ne!(t2, tw);
        assert_ne!(t2, tb);
        assert_eq!(t2, base.cache_tag().unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
