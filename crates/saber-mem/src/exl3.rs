//! Native EXL3 v2 safetensors reader, host trellis decoder, and TP=1/TP=2 expert record gatherer.
//!
//! Reads ExLlamaV3 (MIT) safetensors checkpoints directly with zero offline repacking:
//! - Trellis projections: `<prefix>.trellis` (`I16 [kt, nt, 16*K]`), `<prefix>.suh` (`F16 [k]`),
//!   `<prefix>.svh` (`F16 [n]`), plus optional codebook marker `<prefix>.mul1` (`0x83DCD12D`) or
//!   `<prefix>.mcg` (`0xCBAC1FED`) (absent => `3inst`).
//! - Unquantized tensors: `<name>` (`BF16`, `F16`, `F32`, `I64`, `I32`).
//! - Hashed n-gram PLE table: `ngram_embedding.safetensors` (`format: "exl3_ngram_trellis"`).

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde_json::Value;

use crate::fitq::{
    f16_to_f32, f32_to_bf16, f32_to_f16, fwht_rows_f32, macaq_quantize_had32_l17,
    pack_layout17_i4,
};
use crate::xtier::{record_layout_exl3, record_layout_macaq};

/// Magic constant for the EXL3 `mul1` codebook (`s * MUL1_CONST mod 2^32`).
pub const EXL3_MUL1_CONST: u32 = 0x83DC_D12D;
/// Magic constant for the EXL3 `mcg` codebook (`s * MCG_CONST mod 2^32`).
pub const EXL3_MCG_CONST: u32 = 0xCBAC_1FED;
/// `mul1` affine scale (`fp16 0x1EEE = 0.00676727294921875`).
pub const EXL3_MUL1_KINV_BITS: u16 = 0x1EEE;
/// `mul1` affine bias (`fp16 0xC931 = -10.3828125`).
pub const EXL3_MUL1_KBIAS_BITS: u16 = 0xC931;
/// Tag byte placed in `meta[3] >> 24` of every EXL3 routed-expert record.
pub const EXL3_META_TAG: u32 = 0xE3;

/// Errors returned by [`Exl3Ckpt`] and EXL3 helper routines.
#[derive(Debug, thiserror::Error)]
pub enum Exl3Error {
    /// Underlying filesystem I/O failure.
    #[error("exl3 io {path}: {source}")]
    Io {
        /// Path that failed.
        path: String,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// Malformed safetensors header, missing tensor, or unsupported layout.
    #[error("exl3 format {path}: {what}")]
    Format {
        /// Checkpoint directory or file path.
        path: String,
        /// Description of the format violation.
        what: String,
    },
}

/// EXL3 procedural codebook family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Exl3Codebook {
    /// Legacy 3-instruction LCG codebook (`x * 89226354 + 64248484`).
    Inst3 = 0,
    /// Multiplicative congruential codebook (`x * 0xCBAC1FED`).
    Mcg = 1,
    /// Byte-sum affine codebook (`x * 0x83DCD12D`, fast `q8` iu8-WMMA path).
    Mul1 = 2,
}

impl Exl3Codebook {
    /// Short name for logs.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Exl3Codebook::Inst3 => "3inst",
            Exl3Codebook::Mcg => "mcg",
            Exl3Codebook::Mul1 => "mul1",
        }
    }

    /// Numeric tag stored in EXL3 expert record `meta[3]`.
    #[must_use]
    pub fn id(self) -> u32 {
        self as u32
    }
}

/// Safetensors element dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StDtype {
    /// IEEE 754 float32.
    F32,
    /// IEEE 754 float16.
    F16,
    /// Brain float16.
    Bf16,
    /// Signed 16-bit integer (used by EXL3 `.trellis` containers).
    I16,
    /// Signed 32-bit integer (used by `.mul1` / `.mcg` markers).
    I32,
    /// Signed 64-bit integer (used by n-gram metadata).
    I64,
    /// Unsigned 8-bit integer.
    U8,
}

impl StDtype {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "F32" => Some(Self::F32),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::Bf16),
            "I16" => Some(Self::I16),
            "I32" => Some(Self::I32),
            "I64" => Some(Self::I64),
            "U8" => Some(Self::U8),
            _ => None,
        }
    }

    /// Bytes per scalar element.
    #[must_use]
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::F16 | Self::Bf16 | Self::I16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 => 8,
        }
    }
}

/// Indexed tensor entry inside a safetensors shard.
#[derive(Debug, Clone)]
pub struct StTensor {
    /// Index into [`Exl3Ckpt::files`].
    pub shard: u32,
    /// Element dtype.
    pub dtype: StDtype,
    /// Logical tensor dimensions.
    pub shape: Vec<u64>,
    /// Absolute byte offset in the shard file (`8 + header_len + data_offsets[0]`).
    pub offset: u64,
    /// Byte length (`data_offsets[1] - data_offsets[0]`).
    pub len: u64,
}

/// Parsed safetensors file handle + metadata (used for `ngram_embedding.safetensors` as well).
#[derive(Debug)]
pub struct StFile {
    /// File path.
    pub path: PathBuf,
    /// Open read-only file handle (for positioned `read_exact_at`).
    pub file: File,
    /// Optional `__metadata__` map from the safetensors JSON header.
    pub metadata: HashMap<String, String>,
    /// Tensor table.
    pub tensors: HashMap<String, StTensor>,
}

/// Read-only handle to a native EXL3 v2 checkpoint directory.
///
/// Shards are mapped via [`crate::dio::RoMap`] so both ranks share one OS page-cache copy and
/// avoid ~92k `pread` syscalls during expert upload and trunk decoding.
#[derive(Debug)]
pub struct Exl3Ckpt {
    dir: PathBuf,
    files: Vec<(PathBuf, crate::dio::RoMap)>,
    tensors: HashMap<String, StTensor>,
    ngram_path: Option<PathBuf>,
}

/// Resolve an EXL3 checkpoint directory.
///
/// Matches a directory (without Saber's `manifest.json` and without `*.fitq`) whose `config.json`
/// declares `"quantization_config": { "quant_method": "exl3", ... }`.
#[must_use]
pub fn resolve_exl3_target(path: &Path) -> Option<PathBuf> {
    if !path.is_dir() {
        return None;
    }
    if path.join("manifest.json").is_file() {
        return None;
    }
    if crate::fitq::resolve_fitq_target(path).is_some() {
        return None;
    }
    let cfg_path = path.join("config.json");
    let text = std::fs::read_to_string(&cfg_path).ok()?;
    let val: Value = serde_json::from_str(&text).ok()?;
    let qm = val
        .get("quantization_config")
        .and_then(|q| q.get("quant_method"))
        .and_then(|v| v.as_str())?;
    if qm == "exl3" {
        Some(path.to_path_buf())
    } else {
        None
    }
}

/// Whether `path` points to a native EXL3 checkpoint directory.
#[must_use]
pub fn is_exl3_source(path: &Path) -> bool {
    resolve_exl3_target(path).is_some()
}

/// Parse a single safetensors file header (all tensors receive `shard = shard_idx`).
pub fn open_safetensors_file(path: &Path, shard_idx: u32) -> Result<StFile, Exl3Error> {
    let p_str = path.display().to_string();
    let file = File::open(path).map_err(|source| Exl3Error::Io {
        path: p_str.clone(),
        source,
    })?;
    let mut len_buf = [0u8; 8];
    file.read_exact_at(&mut len_buf, 0)
        .map_err(|source| Exl3Error::Io {
            path: p_str.clone(),
            source,
        })?;
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len == 0 || hdr_len > (128 << 20) {
        return Err(Exl3Error::Format {
            path: p_str,
            what: format!("invalid safetensors header length {hdr_len}"),
        });
    }
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    file.read_exact_at(&mut hdr_bytes, 8)
        .map_err(|source| Exl3Error::Io {
            path: p_str.clone(),
            source,
        })?;
    let root: Value = serde_json::from_slice(&hdr_bytes).map_err(|e| Exl3Error::Format {
        path: p_str.clone(),
        what: format!("safetensors header json: {e}"),
    })?;
    let obj = root.as_object().ok_or_else(|| Exl3Error::Format {
        path: p_str.clone(),
        what: "safetensors header is not a JSON object".into(),
    })?;
    let data_base = 8 + hdr_len;
    let mut metadata = HashMap::new();
    let mut tensors = HashMap::with_capacity(obj.len());
    for (name, v) in obj {
        if name == "__metadata__" {
            if let Some(m) = v.as_object() {
                for (mk, mv) in m {
                    if let Some(s) = mv.as_str() {
                        metadata.insert(mk.clone(), s.to_string());
                    }
                }
            }
            continue;
        }
        let o = v.as_object().ok_or_else(|| Exl3Error::Format {
            path: p_str.clone(),
            what: format!("{name}: entry is not an object"),
        })?;
        let dt_str = o
            .get("dtype")
            .and_then(|x| x.as_str())
            .ok_or_else(|| Exl3Error::Format {
                path: p_str.clone(),
                what: format!("{name}: missing dtype"),
            })?;
        let dtype = StDtype::parse(dt_str).ok_or_else(|| Exl3Error::Format {
            path: p_str.clone(),
            what: format!("{name}: unsupported dtype {dt_str}"),
        })?;
        let shape_arr = o
            .get("shape")
            .and_then(|x| x.as_array())
            .ok_or_else(|| Exl3Error::Format {
                path: p_str.clone(),
                what: format!("{name}: missing shape"),
            })?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(d.as_u64().ok_or_else(|| Exl3Error::Format {
                path: p_str.clone(),
                what: format!("{name}: non-integer shape dim"),
            })?);
        }
        let offs = o
            .get("data_offsets")
            .and_then(|x| x.as_array())
            .filter(|a| a.len() == 2)
            .ok_or_else(|| Exl3Error::Format {
                path: p_str.clone(),
                what: format!("{name}: missing data_offsets"),
            })?;
        let start = offs[0].as_u64().ok_or_else(|| Exl3Error::Format {
            path: p_str.clone(),
            what: format!("{name}: invalid data_offsets[0]"),
        })?;
        let end = offs[1].as_u64().ok_or_else(|| Exl3Error::Format {
            path: p_str.clone(),
            what: format!("{name}: invalid data_offsets[1]"),
        })?;
        if end < start {
            return Err(Exl3Error::Format {
                path: p_str.clone(),
                what: format!("{name}: data_offsets {start}..{end} reversed"),
            });
        }
        tensors.insert(
            name.clone(),
            StTensor {
                shard: shard_idx,
                dtype,
                shape,
                offset: data_base + start,
                len: end - start,
            },
        );
    }
    Ok(StFile {
        path: path.to_path_buf(),
        file,
        metadata,
        tensors,
    })
}

impl Exl3Ckpt {
    /// Open an EXL3 safetensors checkpoint directory.
    pub fn open(dir: &Path) -> Result<Self, Exl3Error> {
        let dir = dir.to_path_buf();
        let d_str = dir.display().to_string();
        let idx_path = dir.join("model.safetensors.index.json");
        let shard_names: Vec<String> = if idx_path.is_file() {
            let text = std::fs::read_to_string(&idx_path).map_err(|source| Exl3Error::Io {
                path: idx_path.display().to_string(),
                source,
            })?;
            let val: Value = serde_json::from_str(&text).map_err(|e| Exl3Error::Format {
                path: idx_path.display().to_string(),
                what: format!("index json: {e}"),
            })?;
            let wm = val
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| Exl3Error::Format {
                    path: idx_path.display().to_string(),
                    what: "missing weight_map".into(),
                })?;
            let mut uniq: Vec<String> = wm
                .values()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            uniq.sort();
            uniq.dedup();
            uniq
        } else if dir.join("model.safetensors").is_file() {
            vec!["model.safetensors".to_string()]
        } else {
            return Err(Exl3Error::Format {
                path: d_str,
                what: "neither model.safetensors.index.json nor model.safetensors found".into(),
            });
        };

        let mut files = Vec::with_capacity(shard_names.len());
        let mut tensors = HashMap::new();
        for (si, name) in shard_names.iter().enumerate() {
            let sp = dir.join(name);
            let st = open_safetensors_file(&sp, si as u32)?;
            let map = crate::dio::RoMap::open(&sp).map_err(|source| Exl3Error::Io {
                path: sp.display().to_string(),
                source,
            })?;
            files.push((st.path, map));
            for (k, v) in st.tensors {
                tensors.insert(k, v);
            }
        }
        let ng = dir.join("ngram_embedding.safetensors");
        let ngram_path = if ng.is_file() { Some(ng) } else { None };
        Ok(Self {
            dir,
            files,
            tensors,
            ngram_path,
        })
    }

    /// Checkpoint directory path.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Path to `ngram_embedding.safetensors` if present.
    #[must_use]
    pub fn ngram_path(&self) -> Option<&Path> {
        self.ngram_path.as_deref()
    }

    /// Whether an exact tensor name exists.
    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Whether an EXL3 trellis projection `<prefix>.trellis` exists.
    #[must_use]
    pub fn has_trellis(&self, prefix: &str) -> bool {
        self.tensors.contains_key(&format!("{prefix}.trellis"))
    }

    /// Lookup tensor metadata by exact key.
    pub fn tensor(&self, name: &str) -> Result<&StTensor, Exl3Error> {
        self.tensors.get(name).ok_or_else(|| Exl3Error::Format {
            path: self.dir.display().to_string(),
            what: format!("missing tensor `{name}`"),
        })
    }

    /// Iterate over all indexed tensor names.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Zero-copy slice into mmap'd shard `shard` at `offset..offset+len`.
    pub fn slice_at(&self, shard: u32, offset: u64, len: usize) -> Result<&[u8], Exl3Error> {
        let (path, map) = self
            .files
            .get(shard as usize)
            .ok_or_else(|| Exl3Error::Format {
                path: self.dir.display().to_string(),
                what: format!("invalid shard index {shard}"),
            })?;
        let start = usize::try_from(offset).map_err(|_| Exl3Error::Format {
            path: path.display().to_string(),
            what: format!("offset overflow {offset}"),
        })?;
        let end = start.checked_add(len).ok_or_else(|| Exl3Error::Format {
            path: path.display().to_string(),
            what: format!("offset+len overflow {offset}+{len}"),
        })?;
        map.bytes().get(start..end).ok_or_else(|| Exl3Error::Format {
            path: path.display().to_string(),
            what: format!(
                "slice_at out of bounds: {start}..{end} (shard {} B)",
                map.bytes().len()
            ),
        })
    }

    /// Read exact byte slice from shard `shard` at `offset` (zero-syscall memcpy from `RoMap`).
    pub fn read_exact_at(&self, shard: u32, offset: u64, dst: &mut [u8]) -> Result<(), Exl3Error> {
        let src = self.slice_at(shard, offset, dst.len())?;
        dst.copy_from_slice(src);
        Ok(())
    }

    /// Read the complete raw bytes of a tensor.
    pub fn read_raw(&self, name: &str) -> Result<(StDtype, Vec<u64>, Vec<u8>), Exl3Error> {
        let t = self.tensor(name)?;
        let src = self.slice_at(t.shard, t.offset, t.len as usize)?;
        Ok((t.dtype, t.shape.clone(), src.to_vec()))
    }

    /// Drop this process's PTE references to all safetensors weight shards (`MADV_DONTNEED`)
    /// without unmapping them. Safe after boot weight uploads complete; any future read
    /// (e.g., lazy vision tower) faults transparently from disk.
    pub fn advise_dontneed_maps(&self) {
        for (_, map) in &self.files {
            map.advise_dontneed();
        }
    }

    /// Release clean boot-only safetensors weight pages from the OS page cache
    /// (`POSIX_FADV_DONTNEED`), returning ~18–20 GiB of RAM headroom for the resident PLE table.
    /// Does not touch `ngram_embedding.safetensors`. Returns total shard bytes advised.
    pub fn drop_page_cache(&self) -> u64 {
        let mut total = 0u64;
        for (path, map) in &self.files {
            total += map.bytes().len() as u64;
            crate::dio::fadvise_dontneed(path);
        }
        total
    }

    /// Read a tensor's values as `Vec<f32>` (supports `F32`, `F16`, `BF16`, zero-copy from `RoMap`).
    pub fn read_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<u64>), Exl3Error> {
        let t = self.tensor(name)?;
        let raw = self.slice_at(t.shard, t.offset, t.len as usize)?;
        let dt = t.dtype;
        let shape = t.shape.clone();
        let out = match dt {
            StDtype::F32 => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            StDtype::F16 => raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            StDtype::Bf16 => raw
                .chunks_exact(2)
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                .collect(),
            other => {
                return Err(Exl3Error::Format {
                    path: self.dir.display().to_string(),
                    what: format!("{name}: expected float dtype, got {other:?}"),
                });
            }
        };
        Ok((out, shape))
    }

    /// Read a tensor as packed little-endian BF16 bytes (`2 * numel` bytes).
    ///
    /// Transparently handles `BF16` (zero-copy), `F16` (exact round-to-BF16), `F32`, or an EXL3
    /// trellis projection `<prefix>` (if `name` ends with `.weight` and `<prefix>.trellis` exists).
    pub fn read_bf16_bytes(&self, name: &str) -> Result<(Vec<u8>, Vec<u64>), Exl3Error> {
        if let Some(t) = self.tensors.get(name) {
            let mut raw = vec![0u8; t.len as usize];
            self.read_exact_at(t.shard, t.offset, &mut raw)?;
            match t.dtype {
                StDtype::Bf16 => return Ok((raw, t.shape.clone())),
                StDtype::F16 => {
                    let mut out = Vec::with_capacity(raw.len());
                    for c in raw.chunks_exact(2) {
                        let v = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                    }
                    return Ok((out, t.shape.clone()));
                }
                StDtype::F32 => {
                    let mut out = Vec::with_capacity(raw.len() / 2);
                    for c in raw.chunks_exact(4) {
                        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                    }
                    return Ok((out, t.shape.clone()));
                }
                other => {
                    return Err(Exl3Error::Format {
                        path: self.dir.display().to_string(),
                        what: format!("{name}: cannot convert {other:?} to BF16"),
                    });
                }
            }
        }
        // Fallback: decode EXL3 trellis projection for `<prefix>.weight`.
        if let Some(prefix) = name.strip_suffix(".weight") {
            if self.has_trellis(prefix) {
                let (w, n, k) = self.decode_linear_f32(prefix)?;
                let mut out = Vec::with_capacity(w.len() * 2);
                for &v in &w {
                    out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                return Ok((out, vec![n as u64, k as u64]));
            }
        }
        Err(Exl3Error::Format {
            path: self.dir.display().to_string(),
            what: format!("missing tensor `{name}`"),
        })
    }

    /// Byte length of `name` once decoded to BF16 (used for vision tower layout sizing).
    pub fn bf16_byte_len(&self, name: &str) -> Result<u64, Exl3Error> {
        if let Some(t) = self.tensors.get(name) {
            let elems: u64 = t.shape.iter().product();
            return Ok(elems * 2);
        }
        if let Some(prefix) = name.strip_suffix(".weight") {
            if self.has_trellis(prefix) {
                let (k, n, _, _) = self.trellis_meta(prefix)?;
                return Ok((n as u64) * (k as u64) * 2);
            }
        }
        Err(Exl3Error::Format {
            path: self.dir.display().to_string(),
            what: format!("missing tensor `{name}`"),
        })
    }

    /// Read PLE n-gram hash constants `(layer_multipliers, head_vocab_sizes, head_offsets)`
    /// as raw I64 little-endian byte buffers. Looks in `ngram_embedding.safetensors` first
    /// (`*.ngram_embedding.{layer_multipliers,head_vocab_sizes,head_offsets}`), then falls back
    /// to the main model shards (`*.ple_embedding.{layer_multipliers,ngram_heads_vocab_sizes,ngram_heads_offsets}`).
    pub fn read_ple_hash_buffers(&self) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), Exl3Error> {
        let pfx = "model.language_model.layers.1.ple.ple_embedding";
        if let Some(ng_path) = &self.ngram_path {
            let st = open_safetensors_file(ng_path, 0)?;
            let ng_pfx = format!("{pfx}.ngram_embedding");
            let read_st = |key: &str| -> Result<Vec<u8>, Exl3Error> {
                let t = st.tensors.get(key).ok_or_else(|| Exl3Error::Format {
                    path: ng_path.display().to_string(),
                    what: format!("missing tensor `{key}`"),
                })?;
                let mut buf = vec![0u8; t.len as usize];
                st.file
                    .read_exact_at(&mut buf, t.offset)
                    .map_err(|e| Exl3Error::Io {
                        path: ng_path.display().to_string(),
                        source: e,
                    })?;
                Ok(buf)
            };
            if st.tensors.contains_key(&format!("{ng_pfx}.layer_multipliers")) {
                return Ok((
                    read_st(&format!("{ng_pfx}.layer_multipliers"))?,
                    read_st(&format!("{ng_pfx}.head_vocab_sizes"))?,
                    read_st(&format!("{ng_pfx}.head_offsets"))?,
                ));
            }
        }
        let (_, _, mult) = self.read_raw(&format!("{pfx}.layer_multipliers"))?;
        let (_, _, vsz) = self.read_raw(&format!("{pfx}.ngram_heads_vocab_sizes"))?;
        let (_, _, offs) = self.read_raw(&format!("{pfx}.ngram_heads_offsets"))?;
        Ok((mult, vsz, offs))
    }

    /// Detect the codebook of EXL3 projection `prefix` (validating `.mul1` / `.mcg` constants).
    pub fn codebook_of(&self, prefix: &str) -> Result<Exl3Codebook, Exl3Error> {
        let mul1_key = format!("{prefix}.mul1");
        if self.has(&mul1_key) {
            let (dt, _, raw) = self.read_raw(&mul1_key)?;
            if dt != StDtype::I32 || raw.len() != 4 {
                return Err(Exl3Error::Format {
                    path: self.dir.display().to_string(),
                    what: format!("{mul1_key}: expected scalar I32"),
                });
            }
            let c = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            if c != EXL3_MUL1_CONST {
                return Err(Exl3Error::Format {
                    path: self.dir.display().to_string(),
                    what: format!("{mul1_key}: constant 0x{c:08X} != 0x{EXL3_MUL1_CONST:08X}"),
                });
            }
            return Ok(Exl3Codebook::Mul1);
        }
        let mcg_key = format!("{prefix}.mcg");
        if self.has(&mcg_key) {
            let (dt, _, raw) = self.read_raw(&mcg_key)?;
            if dt != StDtype::I32 || raw.len() != 4 {
                return Err(Exl3Error::Format {
                    path: self.dir.display().to_string(),
                    what: format!("{mcg_key}: expected scalar I32"),
                });
            }
            let c = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            if c != EXL3_MCG_CONST {
                return Err(Exl3Error::Format {
                    path: self.dir.display().to_string(),
                    what: format!("{mcg_key}: constant 0x{c:08X} != 0x{EXL3_MCG_CONST:08X}"),
                });
            }
            return Ok(Exl3Codebook::Mcg);
        }
        Ok(Exl3Codebook::Inst3)
    }

    /// Return `(kt, nt, k2, codebook)` for EXL3 projection `prefix`, where `k2 = 2 * K` (e.g., `8`
    /// for 4.0 bpw, `7` for 3.5 bpw, `12` for 6.0 bpw).
    pub fn trellis_meta(&self, prefix: &str) -> Result<(usize, usize, u32, Exl3Codebook), Exl3Error> {
        let tr = self.tensor(&format!("{prefix}.trellis"))?;
        if tr.dtype != StDtype::I16 || tr.shape.len() != 3 {
            return Err(Exl3Error::Format {
                path: self.dir.display().to_string(),
                what: format!(
                    "{prefix}.trellis: expected 3D I16, got {:?} {:?}",
                    tr.dtype, tr.shape
                ),
            });
        }
        let kt = tr.shape[0] as usize;
        let nt = tr.shape[1] as usize;
        let w16 = tr.shape[2] as u32;
        if w16 == 0 || w16 % 8 != 0 || w16 > 128 {
            return Err(Exl3Error::Format {
                path: self.dir.display().to_string(),
                what: format!("{prefix}.trellis: invalid tile word count {w16} (expected 8..=128 mult of 8)"),
            });
        }
        let k2 = w16 / 8; // 2 * K
        let cb = self.codebook_of(prefix)?;
        Ok((kt, nt, k2, cb))
    }

    /// Decode an EXL3 linear projection `prefix` (or raw BF16/F16/F32 `<prefix>.weight`) into
    /// HuggingFace row-major `f32` `[N = out, K = in]`.
    pub fn decode_linear_f32(&self, prefix: &str) -> Result<(Vec<f32>, usize, usize), Exl3Error> {
        self.decode_linear_f32_rows(prefix, None)
    }

    /// Decode rows `[row_lo .. row_hi)` (or all rows if `row_range` is `None`) of an EXL3 linear
    /// projection into row-major `f32` `[n_slice, K]`. When `row_range` is `Some((lo, hi))`, both
    /// bounds must be multiples of 128 so output-side `H_128` stays exact per block.
    pub fn decode_linear_f32_rows(
        &self,
        prefix: &str,
        row_range: Option<(usize, usize)>,
    ) -> Result<(Vec<f32>, usize, usize), Exl3Error> {
        let prefix = prefix.strip_suffix(".weight").unwrap_or(prefix);
        if !self.has_trellis(prefix) {
            let wname = format!("{prefix}.weight");
            let (vals, shape) = self.read_f32(&wname)?;
            if shape.len() != 2 {
                return Err(Exl3Error::Format {
                    path: self.dir.display().to_string(),
                    what: format!("{wname}: expected 2D weight, got {shape:?}"),
                });
            }
            let (n_full, k_dim) = (shape[0] as usize, shape[1] as usize);
            if let Some((lo, hi)) = row_range {
                if hi > n_full || lo > hi {
                    return Err(Exl3Error::Format {
                        path: self.dir.display().to_string(),
                        what: format!("{wname}: invalid row range {lo}..{hi} for N={n_full}"),
                    });
                }
                return Ok((vals[lo * k_dim..hi * k_dim].to_vec(), hi - lo, k_dim));
            }
            return Ok((vals, n_full, k_dim));
        }

        let (kt, nt, k2, cb) = self.trellis_meta(prefix)?;
        let k_dim = kt * 16;
        let n_full = nt * 16;
        let (row_lo, row_hi) = match row_range {
            Some((lo, hi)) => {
                if lo % 128 != 0 || hi % 128 != 0 || hi > n_full || lo >= hi {
                    return Err(Exl3Error::Format {
                        path: self.dir.display().to_string(),
                        what: format!(
                            "{prefix}: row_range {lo}..{hi} must be 128-aligned within 0..{n_full}"
                        ),
                    });
                }
                (lo, hi)
            }
            None => (0, n_full),
        };
        let n_dim = row_hi - row_lo;
        let tn_lo = row_lo / 16;
        let tn_hi = row_hi / 16;

        let tr_t = self.tensor(&format!("{prefix}.trellis"))?;
        let tr_bytes = self.slice_at(tr_t.shard, tr_t.offset, tr_t.len as usize)?;
        let (suh, suh_sh) = self.read_f32(&format!("{prefix}.suh"))?;
        let (svh, svh_sh) = self.read_f32(&format!("{prefix}.svh"))?;
        if suh_sh != [k_dim as u64] || svh_sh != [n_full as u64] {
            return Err(Exl3Error::Format {
                path: self.dir.display().to_string(),
                what: format!(
                    "{prefix}: suh {suh_sh:?} / svh {svh_sh:?} mismatch against [{k_dim}, {n_full}]"
                ),
            });
        }

        let tile_bytes = (k2 as usize) * 16;
        let table = codebook_table(cb);
        let (r_of, c_of) = tile_pos_rc();
        let mut w_nk = vec![0.0f32; n_dim * k_dim];

        // Parallelize across 128-row output blocks for large projections (e.g. lm_head 124,160 rows).
        let decode_block = |blk_out: &mut [f32], blk_row0: usize| {
            let blk_rows = blk_out.len() / k_dim;
            let t0 = (row_lo + blk_row0) / 16;
            let t1 = t0 + blk_rows / 16;
            let mut syms = [0u32; 256];
            for tk in 0..kt {
                let base_k = tk * 16;
                for tn in t0..t1 {
                    let off = (tk * nt + tn) * tile_bytes;
                    let tile = &tr_bytes[off..off + tile_bytes];
                    decode_tile_symbols(tile, k2, &mut syms);
                    let base_n = (tn - t0) * 16;
                    for p in 0..256 {
                        let s = tile_state_at(&syms, p, k2);
                        let r = base_k + r_of[p] as usize;
                        let c = base_n + c_of[p] as usize;
                        blk_out[c * k_dim + r] = table[s as usize];
                    }
                }
            }
            if k_dim >= 128 && k_dim % 128 == 0 {
                fwht_rows_f32(blk_out, blk_rows, k_dim, 128);
            }
            for row in 0..blk_rows {
                let r_sl = &mut blk_out[row * k_dim..(row + 1) * k_dim];
                for col in 0..k_dim {
                    r_sl[col] *= suh[col];
                }
            }
            if blk_rows >= 128 && blk_rows % 128 == 0 {
                fwht_cols_f32(blk_out, blk_rows, k_dim, 128);
            }
            for row in 0..blk_rows {
                let sv = svh[row_lo + blk_row0 + row];
                let r_sl = &mut blk_out[row * k_dim..(row + 1) * k_dim];
                for v in r_sl {
                    *v *= sv;
                }
            }
        };

        let _ = (tn_lo, tn_hi);
        if n_dim >= 16_384 && n_dim % 128 == 0 {
            let n_workers = std::thread::available_parallelism()
                .map(|n| n.get().min(16))
                .unwrap_or(8);
            let blocks_per_worker = (n_dim / 128).div_ceil(n_workers).max(1);
            let chunk_rows = blocks_per_worker * 128;
            let chunk_elems = chunk_rows * k_dim;
            std::thread::scope(|s| {
                for (ci, ch) in w_nk.chunks_mut(chunk_elems).enumerate() {
                    let blk_row0 = ci * chunk_rows;
                    s.spawn(move || decode_block(ch, blk_row0));
                }
            });
        } else {
            decode_block(&mut w_nk, 0);
        }
        Ok((w_nk, n_dim, k_dim))
    }

    /// Decode an EXL3 dense trunk projection (or `lm_head`) into Saber's rotated INT8 A8W8
    /// `trunk8i` representation: `(q_i8_rowmajor [N*K], s_row_f32 [N], signs_f32 [K])`.
    ///
    /// Applies `W_rot = H_{hk}(W_hf * diag(sg))` and symmetric row-wise FP16-scale INT8
    /// quantization (`s = f16(amax / 127)`), matching [`crate::fitq::FitqFile::read_trunk_i8_aligned`].
    #[allow(clippy::type_complexity)]
    pub fn read_trunk_i8_aligned(
        &self,
        name: &str,
        target_sg: Option<&[f32]>,
        hk: u32,
    ) -> Result<(Vec<u8>, Vec<f32>, Vec<f32>), Exl3Error> {
        self.read_trunk_i8_aligned_rows(name, target_sg, hk, None)
    }

    /// Half-width / row-sliced version of [`Self::read_trunk_i8_aligned`]: decodes and quantizes
    /// ONLY 128-aligned rows `row_range = Some((lo, hi))`, halving CPU boot decode for TP=2
    /// column-parallel projections (`lm_head`, `q/k/v`, `in_proj_qkv`, `in_proj_z`).
    #[allow(clippy::type_complexity)]
    pub fn read_trunk_i8_aligned_rows(
        &self,
        name: &str,
        target_sg: Option<&[f32]>,
        hk: u32,
        row_range: Option<(usize, usize)>,
    ) -> Result<(Vec<u8>, Vec<f32>, Vec<f32>), Exl3Error> {
        let (mut w, n, k) = self.decode_linear_f32_rows(name, row_range)?;
        let sg = match target_sg {
            Some(tsg) => {
                if tsg.len() != k {
                    return Err(Exl3Error::Format {
                        path: self.dir.display().to_string(),
                        what: format!("{name}: target_sg len {} != K {k}", tsg.len()),
                    });
                }
                tsg.to_vec()
            }
            None => {
                let prefix = name.strip_suffix(".weight").unwrap_or(name);
                let suh_name = format!("{prefix}.suh");
                if self.has(&suh_name) {
                    let (suh, _) = self.read_f32(&suh_name)?;
                    suh.into_iter()
                        .map(|v| if v.is_sign_negative() { -1.0f32 } else { 1.0f32 })
                        .collect()
                } else {
                    vec![1.0f32; k]
                }
            }
        };
        let quant_slice = |w_sl: &mut [f32], q_sl: &mut [u8], s_sl: &mut [f32]| {
            let nr = s_sl.len();
            for r in 0..nr {
                let row = &mut w_sl[r * k..(r + 1) * k];
                for c in 0..k {
                    row[c] *= sg[c];
                }
            }
            if hk > 1 {
                fwht_rows_f32(w_sl, nr, k, hk as usize);
            }
            for r in 0..nr {
                let row = &w_sl[r * k..(r + 1) * k];
                let mut amax = 0f32;
                for &v in row {
                    amax = amax.max(v.abs());
                }
                let s = f16_to_f32(f32_to_f16(amax / 127.0));
                s_sl[r] = s;
                let qrow = &mut q_sl[r * k..(r + 1) * k];
                if s > 0.0 {
                    let inv = 1.0 / s;
                    for c in 0..k {
                        let q = (row[c] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                        qrow[c] = q as u8;
                    }
                }
            }
        };
        let mut qi = vec![0u8; n * k];
        let mut s_out = vec![0f32; n];
        if n >= 16_384 {
            let n_workers = std::thread::available_parallelism()
                .map(|t| t.get().min(16))
                .unwrap_or(8);
            let chunk_rows = n.div_ceil(n_workers).max(128);
            std::thread::scope(|s| {
                for ((wc, qc), sc) in w
                    .chunks_mut(chunk_rows * k)
                    .zip(qi.chunks_mut(chunk_rows * k))
                    .zip(s_out.chunks_mut(chunk_rows))
                {
                    s.spawn(move || quant_slice(wc, qc, sc));
                }
            });
        } else {
            quant_slice(&mut w, &mut qi, &mut s_out);
        }
        Ok((qi, s_out, sg))
    }

    /// Build rank `rank`'s MACaQ int4 tag-3 shared-expert half record directly from EXL3
    /// `shared_expert.{gate,up,down}_proj` (mirrors [`crate::fitq::FitqFile::build_macaq_shq_half`]).
    #[allow(clippy::type_complexity)]
    pub fn build_macaq_shq_half(
        &self,
        layer: u32,
        rank: u32,
        hidden: u32,
        inter: u32,
        experts: u32,
    ) -> Result<(Vec<u8>, [(u64, u64); 6]), Exl3Error> {
        self.build_macaq_shq_shard(layer, rank, 2, hidden, inter, experts)
    }

    /// Build rank `rank`'s MACaQ int4 tag-3 shared-expert shard (`tp ∈ {1, 2}`, `ih = inter / tp`)
    /// directly from EXL3 `shared_expert.{gate,up,down}_proj`
    /// (mirrors [`crate::fitq::FitqFile::build_macaq_shq_shard`]).
    #[allow(clippy::type_complexity)]
    pub fn build_macaq_shq_shard(
        &self,
        layer: u32,
        rank: u32,
        tp: u32,
        hidden: u32,
        inter: u32,
        experts: u32,
    ) -> Result<(Vec<u8>, [(u64, u64); 6]), Exl3Error> {
        let ih = (inter / tp) as usize;
        let h = hidden as usize;
        let r = if tp == 1 { 0 } else { rank as usize };
        let (sub, _payload, stride) = record_layout_macaq(u64::from(hidden), u64::from(inter / tp));

        let pre = format!("model.language_model.layers.{layer}.mlp.shared_expert");
        let (gate, gn, gk) = self.decode_linear_f32(&format!("{pre}.gate_proj"))?;
        let (up, un, uk) = self.decode_linear_f32(&format!("{pre}.up_proj"))?;
        let (down, dn, dk) = self.decode_linear_f32(&format!("{pre}.down_proj"))?;
        if gn != inter as usize
            || un != inter as usize
            || gk != h
            || uk != h
            || dn != h
            || dk != inter as usize
        {
            return Err(Exl3Error::Format {
                path: self.dir.display().to_string(),
                what: format!(
                    "L{layer} shared_expert shape mismatch ({gn}x{gk}, {un}x{uk}, {dn}x{dk})"
                ),
            });
        }

        let mut gu = Vec::with_capacity(2 * ih * h);
        gu.extend_from_slice(&gate[r * ih * h..(r + 1) * ih * h]);
        gu.extend_from_slice(&up[r * ih * h..(r + 1) * ih * h]);
        let (gu_packed, gu_scales) = macaq_quantize_had32_l17(&mut gu, 2 * ih, h);

        let mut dn_w = down;
        fwht_rows_f32(&mut dn_w, h, inter as usize, 32);
        let mut dn_scales = vec![0f32; h];
        let mut dn_q_half = vec![0i8; h * ih];
        for row in 0..h {
            let full_row = &dn_w[row * inter as usize..(row + 1) * inter as usize];
            let mut amax = 0f32;
            for &v in full_row {
                amax = amax.max(v.abs());
            }
            let s = amax / 7.0;
            dn_scales[row] = s;
            if s > 0.0 {
                let inv = 1.0 / s;
                let col0 = r * ih;
                for c in 0..ih {
                    dn_q_half[row * ih + c] = (full_row[col0 + c] * inv)
                        .round_ties_even()
                        .clamp(-8.0, 7.0) as i8;
                }
            }
        }
        let dn_packed = pack_layout17_i4(&dn_q_half, h, ih);

        let mut rec = vec![0u8; stride as usize];
        let s0 = sub[0].0 as usize;
        rec[s0..s0 + gu_packed.len()].copy_from_slice(&gu_packed);
        let s1 = sub[1].0 as usize;
        for (i, &sc) in gu_scales.iter().enumerate() {
            rec[s1 + 4 * i..s1 + 4 * (i + 1)].copy_from_slice(&sc.to_le_bytes());
        }
        let s2 = sub[2].0 as usize;
        let meta_words: [u32; 4] = [layer, experts, rank, 0x4D33_0404];
        for (i, w) in meta_words.iter().enumerate() {
            rec[s2 + 4 * i..s2 + 4 * (i + 1)].copy_from_slice(&w.to_le_bytes());
        }
        let s3 = sub[3].0 as usize;
        rec[s3..s3 + dn_packed.len()].copy_from_slice(&dn_packed);
        let s4 = sub[4].0 as usize;
        for (i, &sc) in dn_scales.iter().enumerate() {
            rec[s4 + 4 * i..s4 + 4 * (i + 1)].copy_from_slice(&sc.to_le_bytes());
        }
        let s5 = sub[5].0 as usize;
        let one = 1.0f32.to_le_bytes();
        for i in 0..ih {
            rec[s5 + 4 * i..s5 + 4 * (i + 1)].copy_from_slice(&one);
        }
        Ok((rec, sub))
    }

    /// Compact 256B-aligned per-expert sub-record layout for one EXL3 TP=2 half expert.
    #[must_use]
    pub fn compact_exl3_layout(
        kg2: u32,
        ku2: u32,
        kd2: u32,
        hidden: u64,
        ih: u64,
    ) -> ([(u64, u64); 6], u64) {
        let a256 = |n: u64| (n + 255) & !255;
        let ht = hidden / 16;
        let iht = ih / 16;
        let gate_bytes = iht * ht * u64::from(kg2) * 16;
        let up_bytes = iht * ht * u64::from(ku2) * 16;
        let gu_tr = gate_bytes + up_bytes;
        let gu_sc = hidden * 4; // gate.suh [H] + up.suh [H] (all f16)
        let meta_len = 32u64;
        let dn_tr = ht * iht * u64::from(kd2) * 16;
        let dn_sc = hidden * 2; // down.svh [H] (f16)
        let aux_len = (ih * 3 + hidden) * 2; // gate.svh_half + up.svh_half + down.suh_half + down.svh (all f16)

        let gu_sc_off = a256(gu_tr);
        let meta_off = a256(gu_sc_off + gu_sc);
        let dn_tr_off = a256(meta_off + meta_len);
        let dn_sc_off = a256(dn_tr_off + dn_tr);
        let aux_off = a256(dn_sc_off + dn_sc);
        let total = a256(aux_off + aux_len);
        let sub = [
            (0, gu_tr),
            (gu_sc_off, gu_sc),
            (meta_off, meta_len),
            (dn_tr_off, dn_tr),
            (dn_sc_off, dn_sc),
            (aux_off, aux_len),
        ];
        (sub, total)
    }

    /// Build a compact VRAM packing plan `(vram_offset, sub, rec_bytes)` for every routed expert
    /// `(layer, expert)` and return `(entries, total_bytes)` (TP=2 half records).
    #[allow(clippy::type_complexity)]
    pub fn compact_exl3_plan(
        &self,
        layers: u32,
        experts: u32,
        hidden: u32,
        inter: u32,
    ) -> Result<(Vec<(u64, [(u64, u64); 6], u64)>, u64), Exl3Error> {
        self.compact_exl3_plan_tp(layers, experts, hidden, inter, 2)
    }

    /// Build a compact VRAM packing plan for `tp ∈ {1, 2}` (`ih = inter / tp`).
    #[allow(clippy::type_complexity)]
    pub fn compact_exl3_plan_tp(
        &self,
        layers: u32,
        experts: u32,
        hidden: u32,
        inter: u32,
        tp: u32,
    ) -> Result<(Vec<(u64, [(u64, u64); 6], u64)>, u64), Exl3Error> {
        let ih = u64::from(inter / tp);
        let h = u64::from(hidden);
        let mut entries = Vec::with_capacity((layers * experts) as usize);
        let mut cursor = 0u64;
        for l in 0..layers {
            for e in 0..experts {
                let pre = format!("model.language_model.layers.{l}.mlp.experts.{e}");
                let (_, _, kg2, _) = self.trellis_meta(&format!("{pre}.gate_proj"))?;
                let (_, _, ku2, _) = self.trellis_meta(&format!("{pre}.up_proj"))?;
                let (_, _, kd2, _) = self.trellis_meta(&format!("{pre}.down_proj"))?;
                let (sub, len) = Self::compact_exl3_layout(kg2, ku2, kd2, h, ih);
                entries.push((cursor, sub, len));
                cursor += len;
            }
        }
        Ok((entries, cursor))
    }

    /// Check whether all routed experts use `mul1` at `K=4.0` (enabling the fastest `q8` K=4 kernel).
    pub fn routed_all_mul1_k4(&self, layers: u32, experts: u32) -> bool {
        for l in 0..layers {
            for e in 0..experts {
                let pre = format!("model.language_model.layers.{l}.mlp.experts.{e}");
                for p in ["gate_proj", "up_proj", "down_proj"] {
                    let Ok((_, _, k2, cb)) = self.trellis_meta(&format!("{pre}.{p}")) else {
                        return false;
                    };
                    if k2 != 8 || cb != Exl3Codebook::Mul1 {
                        return false;
                    }
                }
            }
        }
        layers > 0 && experts > 0
    }

    /// Check whether all routed experts use the `mul1` codebook across arbitrary bitrates
    /// (enabling the specialized `exl3_mul1` / `exl3_mul1_back` mixed-bitrate fast path).
    pub fn routed_all_mul1(&self, layers: u32, experts: u32) -> bool {
        for l in 0..layers {
            for e in 0..experts {
                let pre = format!("model.language_model.layers.{l}.mlp.experts.{e}");
                for p in ["gate_proj", "up_proj", "down_proj"] {
                    let Ok((_, _, _, cb)) = self.trellis_meta(&format!("{pre}.{p}")) else {
                        return false;
                    };
                    if cb != Exl3Codebook::Mul1 {
                        return false;
                    }
                }
            }
        }
        layers > 0 && experts > 0
    }

    /// Gather rank `rank`'s TP=2 half routed-expert record into `dst` (fixed stride layout).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_exl3_into(
        &self,
        layer: u32,
        expert: u32,
        rank: u32,
        hidden: u32,
        inter: u32,
        dst: &mut [u8],
    ) -> Result<(), Exl3Error> {
        self.gather_exl3_shard_into(layer, expert, rank, 2, hidden, inter, dst)
    }

    /// Gather rank `rank`'s shard (`tp ∈ {1, 2}`, `ih = inter / tp`) for routed expert
    /// `(layer, expert)` into `dst` (`record_layout_exl3(hidden, inter / tp)` fixed stride layout).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_exl3_shard_into(
        &self,
        layer: u32,
        expert: u32,
        rank: u32,
        tp: u32,
        hidden: u32,
        inter: u32,
        dst: &mut [u8],
    ) -> Result<(), Exl3Error> {
        let (sub, _, stride) = record_layout_exl3(u64::from(hidden), u64::from(inter / tp));
        if dst.len() < stride as usize {
            return Err(Exl3Error::Format {
                path: self.dir.display().to_string(),
                what: format!("dst len {} < stride {stride}", dst.len()),
            });
        }
        dst[..stride as usize].fill(0);
        self.gather_exl3_with_layout_tp(layer, expert, rank, tp, hidden, inter, &sub, false, dst)
    }

    /// Gather rank `rank`'s TP=2 half routed-expert record into `dst` (compact per-expert layout).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_exl3_compact_into(
        &self,
        layer: u32,
        expert: u32,
        rank: u32,
        hidden: u32,
        inter: u32,
        sub: &[(u64, u64); 6],
        dst: &mut [u8],
    ) -> Result<(), Exl3Error> {
        self.gather_exl3_compact_into_tp(layer, expert, rank, 2, hidden, inter, sub, dst)
    }

    /// Gather rank `rank`'s shard (`tp ∈ {1, 2}`) into `dst` using a compact per-expert `sub` layout.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_exl3_compact_into_tp(
        &self,
        layer: u32,
        expert: u32,
        rank: u32,
        tp: u32,
        hidden: u32,
        inter: u32,
        sub: &[(u64, u64); 6],
        dst: &mut [u8],
    ) -> Result<(), Exl3Error> {
        dst.fill(0);
        self.gather_exl3_with_layout_tp(layer, expert, rank, tp, hidden, inter, sub, true, dst)
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_exl3_with_layout_tp(
        &self,
        layer: u32,
        expert: u32,
        rank: u32,
        tp: u32,
        hidden: u32,
        inter: u32,
        sub: &[(u64, u64); 6],
        compact: bool,
        dst: &mut [u8],
    ) -> Result<(), Exl3Error> {
        let ih = (inter / tp) as usize;
        let h = hidden as usize;
        let ht = h / 16;
        let iht = ih / 16;
        let it = (inter as usize) / 16;
        let r = if tp == 1 { 0 } else { rank as usize };

        let pre = format!("model.language_model.layers.{layer}.mlp.experts.{expert}");
        let gp = format!("{pre}.gate_proj");
        let up = format!("{pre}.up_proj");
        let dp = format!("{pre}.down_proj");

        let (g_kt, g_nt, kg2, cb_g) = self.trellis_meta(&gp)?;
        let (u_kt, u_nt, ku2, cb_u) = self.trellis_meta(&up)?;
        let (d_kt, d_nt, kd2, cb_d) = self.trellis_meta(&dp)?;
        if g_kt != ht || g_nt != it || u_kt != ht || u_nt != it || d_kt != it || d_nt != ht {
            return Err(Exl3Error::Format {
                path: self.dir.display().to_string(),
                what: format!(
                    "L{layer} E{expert}: trellis tile dims mismatch (g={g_kt}x{g_nt}, u={u_kt}x{u_nt}, d={d_kt}x{d_nt}, want ht={ht}, it={it})"
                ),
            });
        }

        // sub[0]: gate [iht, ht, tile_g] followed by up [iht, ht, tile_u] in [tn_local][tk] order
        // so every output-tile workgroup streams tk = 0..ht-1 contiguously!
        let g_tile_b = (kg2 as usize) * 16;
        let u_tile_b = (ku2 as usize) * 16;
        let d_tile_b = (kd2 as usize) * 16;

        let (_, _, g_raw) = self.read_raw(&format!("{gp}.trellis"))?;
        let (_, _, u_raw) = self.read_raw(&format!("{up}.trellis"))?;
        let s0 = sub[0].0 as usize;
        let tn0 = r * iht;
        for tn_l in 0..iht {
            let tn = tn0 + tn_l;
            for tk in 0..ht {
                let src_off = (tk * it + tn) * g_tile_b;
                let dst_off = s0 + (tn_l * ht + tk) * g_tile_b;
                dst[dst_off..dst_off + g_tile_b]
                    .copy_from_slice(&g_raw[src_off..src_off + g_tile_b]);
            }
        }
        let up_byte_off = iht * ht * g_tile_b;
        for tn_l in 0..iht {
            let tn = tn0 + tn_l;
            for tk in 0..ht {
                let src_off = (tk * it + tn) * u_tile_b;
                let dst_off = s0 + up_byte_off + (tn_l * ht + tk) * u_tile_b;
                dst[dst_off..dst_off + u_tile_b]
                    .copy_from_slice(&u_raw[src_off..src_off + u_tile_b]);
            }
        }

        // sub[1]: gate.suh [H] f16 + up.suh [H] f16
        let g_suh = self.read_f16_bytes(&format!("{gp}.suh"), h)?;
        let u_suh = self.read_f16_bytes(&format!("{up}.suh"), h)?;
        let g_svh = self.read_f16_bytes(&format!("{gp}.svh"), inter as usize)?;
        let u_svh = self.read_f16_bytes(&format!("{up}.svh"), inter as usize)?;
        let same_gu_suh = g_suh == u_suh;
        let s1 = sub[1].0 as usize;
        dst[s1..s1 + h * 2].copy_from_slice(&g_suh);
        dst[s1 + h * 2..s1 + h * 4].copy_from_slice(&u_suh);

        // sub[2]: meta <8I
        let packed_flags: u32 = (kg2 & 0x1F)
            | ((ku2 & 0x1F) << 5)
            | ((kd2 & 0x1F) << 10)
            | ((cb_g.id() & 0x3) << 15)
            | ((cb_u.id() & 0x3) << 17)
            | ((cb_d.id() & 0x3) << 19)
            | (u32::from(same_gu_suh) << 21)
            | (EXL3_META_TAG << 24);
        let meta_words: [u32; 8] = [
            layer,
            expert,
            if compact {
                (r as u32) | 0x8000_0000
            } else {
                r as u32
            },
            packed_flags,
            up_byte_off as u32,
            kg2 * 4, // u32 words per gate tile (= 8 * K)
            ku2 * 4, // u32 words per up tile
            kd2 * 4, // u32 words per down tile
        ];
        let s2 = sub[2].0 as usize;
        for (i, w) in meta_words.iter().enumerate() {
            dst[s2 + 4 * i..s2 + 4 * (i + 1)].copy_from_slice(&w.to_le_bytes());
        }

        // sub[3]: down [ht, iht, tile_d] in [tn][tk_local] order
        let (_, _, d_raw) = self.read_raw(&format!("{dp}.trellis"))?;
        let s3 = sub[3].0 as usize;
        let tk0 = r * iht;
        for tn in 0..ht {
            for tk_l in 0..iht {
                let tk = tk0 + tk_l;
                let src_off = (tk * ht + tn) * d_tile_b;
                let dst_off = s3 + (tn * iht + tk_l) * d_tile_b;
                dst[dst_off..dst_off + d_tile_b]
                    .copy_from_slice(&d_raw[src_off..src_off + d_tile_b]);
            }
        }

        // sub[4]: down.svh [H] f16
        let d_suh = self.read_f16_bytes(&format!("{dp}.suh"), inter as usize)?;
        let d_svh = self.read_f16_bytes(&format!("{dp}.svh"), h)?;
        let s4 = sub[4].0 as usize;
        dst[s4..s4 + h * 2].copy_from_slice(&d_svh);

        // sub[5]: gate.svh_half [IH] + up.svh_half [IH] + down.suh_half [IH] + down.svh [H] (all f16)
        let sv_off = r * ih * 2;
        let mut s5 = sub[5].0 as usize;
        dst[s5..s5 + ih * 2].copy_from_slice(&g_svh[sv_off..sv_off + ih * 2]);
        s5 += ih * 2;
        dst[s5..s5 + ih * 2].copy_from_slice(&u_svh[sv_off..sv_off + ih * 2]);
        s5 += ih * 2;
        dst[s5..s5 + ih * 2].copy_from_slice(&d_suh[sv_off..sv_off + ih * 2]);
        s5 += ih * 2;
        dst[s5..s5 + h * 2].copy_from_slice(&d_svh);

        Ok(())
    }

    fn read_f16_bytes(&self, name: &str, expected_len: usize) -> Result<Vec<u8>, Exl3Error> {
        let (dt, shape, raw) = self.read_raw(name)?;
        if shape != [expected_len as u64] {
            return Err(Exl3Error::Format {
                path: self.dir.display().to_string(),
                what: format!("{name}: shape {shape:?} != [{expected_len}]"),
            });
        }
        match dt {
            StDtype::F16 => Ok(raw),
            StDtype::Bf16 => {
                let mut out = Vec::with_capacity(expected_len * 2);
                for c in raw.chunks_exact(2) {
                    let v = f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16);
                    out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
                Ok(out)
            }
            StDtype::F32 => {
                let mut out = Vec::with_capacity(expected_len * 2);
                for c in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
                Ok(out)
            }
            other => Err(Exl3Error::Format {
                path: self.dir.display().to_string(),
                what: format!("{name}: expected float dtype for scale, got {other:?}"),
            }),
        }
    }
}

// -----------------------------------------------------------------------------------------------
// Bit-exact EXL3 codebook tables, tile unpacking, column FWHT, and n-gram ring decoder
// -----------------------------------------------------------------------------------------------

/// Precomputed 65,536-entry `f32` table for an EXL3 codebook (bit-exact with ExLlamaV3 FP16).
pub fn codebook_table(cb: Exl3Codebook) -> &'static [f32; 65536] {
    static MUL1: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    static MCG: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    static INST3: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    match cb {
        Exl3Codebook::Mul1 => MUL1.get_or_init(|| {
            let ki = f64::from(f16_to_f32(EXL3_MUL1_KINV_BITS));
            let kb = f64::from(f16_to_f32(EXL3_MUL1_KBIAS_BITS));
            let mut t = vec![0.0f32; 65536].into_boxed_slice();
            for s in 0..65536u32 {
                let h = s.wrapping_mul(EXL3_MUL1_CONST);
                let bs = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + (h >> 24);
                let v = (1024.0 + f64::from(bs)) * ki + kb;
                // Bit-exact FP16 rounding matching `exl3fmt.mul1_table` / `decode_mul1_product_2`
                t[s as usize] = f16_to_f32(f32_to_f16(v as f32));
            }
            t.try_into().unwrap()
        }),
        Exl3Codebook::Mcg => MCG.get_or_init(|| {
            let mut t = vec![0.0f32; 65536].into_boxed_slice();
            for s in 0..65536u32 {
                let x = s.wrapping_mul(EXL3_MCG_CONST);
                let m = (x & 0x8FFF_8FFF) ^ 0x3B60_3B60;
                let lo = f16_to_f32((m & 0xFFFF) as u16);
                let hi = f16_to_f32((m >> 16) as u16);
                t[s as usize] = f16_to_f32(f32_to_f16(lo + hi));
            }
            t.try_into().unwrap()
        }),
        Exl3Codebook::Inst3 => INST3.get_or_init(|| {
            let mut t = vec![0.0f32; 65536].into_boxed_slice();
            for s in 0..65536u32 {
                let x = s.wrapping_mul(89_226_354).wrapping_add(64_248_484);
                let m = (x & 0x8FFF_8FFF) ^ 0x3B60_3B60;
                let lo = f16_to_f32((m & 0xFFFF) as u16);
                let hi = f16_to_f32((m >> 16) as u16);
                t[s as usize] = f16_to_f32(f32_to_f16(lo + hi));
            }
            t.try_into().unwrap()
        }),
    }
}

/// EXL3 16×16 tile position map: position `p ∈ 0..256` -> `(row_k, col_n)`.
fn tile_pos_rc() -> ([u8; 256], [u8; 256]) {
    const OFF: [u8; 4] = [0, 1, 8, 9];
    let mut r = [0u8; 256];
    let mut c = [0u8; 256];
    for p in 0..256usize {
        let l = p / 8;
        let j = p % 8;
        r[p] = (2 * (l % 4)) as u8 + OFF[j % 4];
        c[p] = (l / 4 + 8 * (j / 4)) as u8;
    }
    (r, c)
}

/// Unpack one EXL3 tile (`16*k2` bytes = `4*k2` little-endian `u32` words) into 256 symbols
/// (for integer `K = k2 / 2`) or MSB-first bitstream lookup.
///
/// Supports both integer `K ∈ 1..=8` (`k2` even) and half-bit `K = m + 0.5` (`k2` odd, `mul1`).
fn decode_tile_symbols(tile_bytes: &[u8], k2: u32, syms: &mut [u32; 256]) {
    let n_u32 = tile_bytes.len() / 4;
    if k2 == 8 {
        // Fast path for K = 4.0: 8 MSB-first nibbles per u32 word.
        for wi in 0..32 {
            let w = u32::from_le_bytes([
                tile_bytes[4 * wi],
                tile_bytes[4 * wi + 1],
                tile_bytes[4 * wi + 2],
                tile_bytes[4 * wi + 3],
            ]);
            for j in 0..8 {
                syms[wi * 8 + j] = (w >> (28 - 4 * j)) & 0xF;
            }
        }
        return;
    }
    if k2 % 2 == 0 {
        // General integer K = k2 / 2 (1..=8), MSB-first bitstream across n_u32 little-endian u32 words.
        let k = (k2 / 2) as usize;
        let mask = (1u32 << k) - 1;
        for p in 0..256usize {
            let bit0 = p * k;
            let w0_i = bit0 / 32;
            let b_in = bit0 % 32;
            let w0 = read_u32_le(tile_bytes, w0_i);
            let sym = if b_in + k <= 32 {
                (w0 >> (32 - b_in - k)) & mask
            } else {
                let hi_bits = 32 - b_in;
                let lo_bits = k - hi_bits;
                let w1 = read_u32_le(tile_bytes, (w0_i + 1) % n_u32);
                ((w0 & ((1u32 << hi_bits) - 1)) << lo_bits) | (w1 >> (32 - lo_bits))
            };
            syms[p] = sym;
        }
    } else {
        // Fractional half-bit K = m + 0.5: alternating (m+1)-bit and m-bit symbols (total 128*k2 bits).
        let total_bits = 128 * (k2 as usize);
        let mut cur_bit = 0usize;
        let m = (k2 / 2) as usize;
        for p in 0..256usize {
            let k = if p % 2 == 0 { m + 1 } else { m };
            let mask = (1u32 << k) - 1;
            let w0_i = (cur_bit / 32) % n_u32;
            let b_in = cur_bit % 32;
            let w0 = read_u32_le(tile_bytes, w0_i);
            let sym = if b_in + k <= 32 {
                (w0 >> (32 - b_in - k)) & mask
            } else {
                let hi_bits = 32 - b_in;
                let lo_bits = k - hi_bits;
                let w1 = read_u32_le(tile_bytes, (w0_i + 1) % n_u32);
                ((w0 & ((1u32 << hi_bits) - 1)) << lo_bits) | (w1 >> (32 - lo_bits))
            };
            syms[p] = sym;
            cur_bit = (cur_bit + k) % total_bits;
        }
    }
}

#[inline]
fn read_u32_le(buf: &[u8], word_idx: usize) -> u32 {
    let o = word_idx * 4;
    u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
}

/// Circular 16-bit trellis state ending at position `p`.
#[inline]
fn tile_state_at(syms: &[u32; 256], p: usize, k2: u32) -> u32 {
    if k2 % 2 == 0 {
        let k = k2 / 2;
        let back = (16 + k - 1) / k;
        let mut acc = 0u32;
        for i in (0..back).rev() {
            let idx = (p + 256 - i as usize) & 255;
            acc = (acc << k) | syms[idx];
        }
        acc & 0xFFFF
    } else {
        let m = k2 / 2;
        let mut bits_have = 0u32;
        let mut acc = 0u32;
        let mut shift = 0u32;
        let mut idx = p;
        while bits_have < 16 {
            let kw = if idx % 2 == 0 { m + 1 } else { m };
            acc |= syms[idx] << shift;
            shift += kw;
            bits_have += kw;
            idx = (idx + 255) & 255;
        }
        acc & 0xFFFF
    }
}

/// Apply orthonormal Sylvester FWHT of block size `block` along columns (dim 0) of row-major `[n, k]`.
fn fwht_cols_f32(data: &mut [f32], n: usize, k: usize, block: usize) {
    debug_assert!(block.is_power_of_two() && n % block == 0);
    let scale = 1.0f32 / (block as f32).sqrt();
    for b0 in (0..n).step_by(block) {
        let mut h = 1usize;
        while h < block {
            for i in (0..block).step_by(h * 2) {
                for j in 0..h {
                    let r0 = (b0 + i + j) * k;
                    let r1 = (b0 + i + j + h) * k;
                    let (lo, hi) = data.split_at_mut(r1);
                    let a_row = &mut lo[r0..r0 + k];
                    let b_row = &mut hi[..k];
                    for c in 0..k {
                        let a = a_row[c];
                        let b = b_row[c];
                        a_row[c] = a + b;
                        b_row[c] = a - b;
                    }
                }
            }
            h *= 2;
        }
        for r in b0..b0 + block {
            for v in &mut data[r * k..(r + 1) * k] {
                *v *= scale;
            }
        }
    }
}

/// Decode one EXL3 `exl3_ngram_trellis` packed row (`src`: `2 * (1 + row_dim * K / 16)` bytes)
/// into `dst_bf16` (`2 * row_dim` bytes), adding `head_bias` (`row_dim` f32 elements).
///
/// Exact Rust mirror of ExLlamaV3's `exl3_lib/ngram_codec.py::dequant_rows`:
/// - `word[0]` = FP16 ring scale
/// - `words[1..]` = `row_dim * K`-bit LSB-first ring bitstream
/// - `state[i]` stacks the `K`-bit symbols of positions `i, i-1, ...` from bit 0 up (`& 0xFFFF`)
/// - `out[i] = bf16(mul1_codebook[state[i]] * scale + head_bias[i])`
pub fn decode_exl3_ngram_row_bf16(
    src: &[u8],
    k_bits: u32,
    codebook: Exl3Codebook,
    head_bias: &[f32],
    dst_bf16: &mut [u8],
) {
    let row_dim = head_bias.len();
    debug_assert_eq!(dst_bf16.len(), row_dim * 2);
    let words = (row_dim * k_bits as usize) / 16;
    debug_assert_eq!(src.len(), (1 + words) * 2);

    let scale = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
    let table = codebook_table(codebook);
    let k = k_bits as usize;
    let sym_mask = (1u32 << k) - 1;

    // Fast path for K=4 (4 nibbles per u16 word, LSB-first, 16-bit state = 4 consecutive symbols).
    if k == 4 {
        let mut syms = [0u32; 256];
        debug_assert!(row_dim <= 256);
        for wi in 0..words {
            let w = u16::from_le_bytes([src[2 + 2 * wi], src[2 + 2 * wi + 1]]) as u32;
            syms[4 * wi] = w & 0xF;
            syms[4 * wi + 1] = (w >> 4) & 0xF;
            syms[4 * wi + 2] = (w >> 8) & 0xF;
            syms[4 * wi + 3] = (w >> 12) & 0xF;
        }
        for i in 0..row_dim {
            let s0 = syms[i];
            let s1 = syms[(i + row_dim - 1) % row_dim];
            let s2 = syms[(i + row_dim - 2) % row_dim];
            let s3 = syms[(i + row_dim - 3) % row_dim];
            let state = (s0 | (s1 << 4) | (s2 << 8) | (s3 << 12)) as usize;
            let v = table[state] * scale + head_bias[i];
            let b = f32_to_bf16(v).to_le_bytes();
            dst_bf16[2 * i] = b[0];
            dst_bf16[2 * i + 1] = b[1];
        }
        return;
    }

    // General K in 1..=8.
    let mut syms = vec![0u32; row_dim];
    for i in 0..row_dim {
        let bit = i * k;
        let w_i = bit >> 4;
        let w0 = u16::from_le_bytes([src[2 + 2 * w_i], src[2 + 2 * w_i + 1]]) as u32;
        let w1_i = (w_i + 1) % words;
        let w1 = u16::from_le_bytes([src[2 + 2 * w1_i], src[2 + 2 * w1_i + 1]]) as u32;
        let win = w0 | (w1 << 16);
        syms[i] = (win >> (bit & 15)) & sym_mask;
    }
    let back = (15 + k) / k;
    for i in 0..row_dim {
        let mut state = 0u32;
        for j in 0..back {
            let idx = (i + row_dim - (j % row_dim)) % row_dim;
            state |= syms[idx] << (j * k);
        }
        let v = table[(state & 0xFFFF) as usize] * scale + head_bias[i];
        let b = f32_to_bf16(v).to_le_bytes();
        dst_bf16[2 * i] = b[0];
        dst_bf16[2 * i + 1] = b[1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mul1_table_matches_known_values() {
        let t = codebook_table(Exl3Codebook::Mul1);
        // state 0 -> h = 0 -> bs = 0 -> (1024 + 0) * fp16(0x1EEE) + fp16(0xC931)
        let want0 = f16_to_f32(f32_to_f16(
            (1024.0 * f64::from(f16_to_f32(0x1EEE)) + f64::from(f16_to_f32(0xC931))) as f32,
        ));
        assert_eq!(t[0], want0);
        // state 1 -> h = 0x83DCD12D -> bs = 0x83 + 0xDC + 0xD1 + 0x2D = 131 + 220 + 209 + 45 = 605
        let want1 = f16_to_f32(f32_to_f16(
            ((1024.0 + 605.0) * f64::from(f16_to_f32(0x1EEE)) + f64::from(f16_to_f32(0xC931)))
                as f32,
        ));
        assert_eq!(t[1], want1);
    }

    #[test]
    fn ngram_row_k4_roundtrip_bit_exact() {
        // Pack a known 128-element K=4 ring where every symbol is 0xA (state = 0xAAAA)
        let row_dim = 128usize;
        let scale_f16 = f32_to_f16(0.5);
        let mut src = Vec::with_capacity(66);
        src.extend_from_slice(&scale_f16.to_le_bytes());
        for _ in 0..32 {
            src.extend_from_slice(&0xAAAAu16.to_le_bytes());
        }
        let bias: Vec<f32> = (0..row_dim).map(|i| (i as f32) * 0.01).collect();
        let mut out = vec![0u8; row_dim * 2];
        decode_exl3_ngram_row_bf16(&src, 4, Exl3Codebook::Mul1, &bias, &mut out);
        let base = codebook_table(Exl3Codebook::Mul1)[0xAAAA] * f16_to_f32(scale_f16);
        for i in 0..row_dim {
            let got = u16::from_le_bytes([out[2 * i], out[2 * i + 1]]);
            let want = f32_to_bf16(base + bias[i]);
            assert_eq!(got, want, "mismatch at elem {i}");
        }
    }

    #[test]
    fn mcg_and_3inst_tables_are_finite() {
        for cb in [Exl3Codebook::Inst3, Exl3Codebook::Mcg, Exl3Codebook::Mul1] {
            let t = codebook_table(cb);
            assert!(t.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn real_qwen4_exl3_ckpt_decodes_bit_exact_and_plans_compact_slab() {
        let dir = Path::new("/home/brian/saber-cache/models/Qwen4-35B-A3B-EXL3-v2-24GB");
        if !dir.is_dir() {
            return;
        }
        assert!(is_exl3_source(dir));
        let ck = Exl3Ckpt::open(dir).expect("open real Qwen4 EXL3 ckpt");

        // 1. K=4 routed expert gate_proj vs exl3fmt.py::weight ground truth
        let (w, n, k) = ck
            .decode_linear_f32("model.language_model.layers.0.mlp.experts.0.gate_proj")
            .expect("decode L0 E0 gate_proj");
        assert_eq!((n, k), (512, 2048));
        let want0 = [
            0.022_100_609f32,
            -0.047_760_11,
            -0.005_719_507,
            -0.002_832_253_7,
            0.024_167_234,
            0.014_064_412,
        ];
        for (i, &wt) in want0.iter().enumerate() {
            assert!(
                (w[i] - wt).abs() < 1e-5,
                "gate_proj[0,{i}] got {} want {wt}",
                w[i]
            );
        }
        let want511 = [
            0.023_643_94f32,
            0.042_833_265,
            0.017_875_193,
            0.024_884_053,
        ];
        for (i, &wt) in want511.iter().enumerate() {
            let got = w[511 * 2048 + i];
            assert!(
                (got - wt).abs() < 1e-5,
                "gate_proj[511,{i}] got {got} want {wt}"
            );
        }
        let norm: f64 = w.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
        assert!((norm - 27.967_472).abs() < 1e-3, "gate_proj norm {norm}");

        // 2. K=5 trunk in_proj_qkv vs exl3fmt.py::weight ground truth
        let (w2, n2, k2) = ck
            .decode_linear_f32("model.language_model.layers.0.linear_attn.in_proj_qkv")
            .expect("decode L0 in_proj_qkv");
        assert_eq!((n2, k2), (8192, 2048));
        let want_qkv = [
            0.013_041_989f32,
            0.010_437_704,
            -0.020_483_242,
            0.010_117_602,
            0.008_393_274,
            -0.006_611_16,
        ];
        for (i, &wt) in want_qkv.iter().enumerate() {
            assert!(
                (w2[i] - wt).abs() < 1e-5,
                "in_proj_qkv[0,{i}] got {} want {wt}",
                w2[i]
            );
        }
        let norm2: f64 = w2.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
        assert!((norm2 - 109.142_394).abs() < 1e-4, "in_proj_qkv norm {norm2}");

        // 3. Compact TP=2 slab plan & gather for L0 E0
        assert!(ck.routed_all_mul1_k4(40, 256));
        let (entries, total_bytes) = ck
            .compact_exl3_plan(40, 256, 2048, 512)
            .expect("compact_exl3_plan");
        assert_eq!(entries.len(), 10_240);
        // 10,240 experts * ~782 KiB = ~7.46-7.7 GiB
        assert!(
            total_bytes > 7_500_000_000 && total_bytes < 8_500_000_000,
            "compact bytes {total_bytes}"
        );
        let (_, sub, rlen) = &entries[0];
        let mut buf = vec![0u8; *rlen as usize];
        ck.gather_exl3_compact_into(0, 0, 0, 2048, 512, sub, &mut buf)
            .expect("gather_exl3_compact_into");
        let meta_off = sub[2].0 as usize;
        let flags = u32::from_le_bytes(buf[meta_off + 12..meta_off + 16].try_into().unwrap());
        assert_eq!(flags >> 24, EXL3_META_TAG);
        assert_eq!(flags & 31, 8); // K=4 -> k2=8

        // 4. PLE hash constants + EXL3 ngram trellis PleIndex
        let (mult, vsz, offs) = ck.read_ple_hash_buffers().expect("read_ple_hash_buffers");
        assert_eq!(mult.len(), 3 * 8);
        assert_eq!(vsz.len(), 16 * 8);
        assert_eq!(offs.len(), 16 * 8);
        let ng_path = ck.ngram_path().expect("ngram_embedding.safetensors");
        let idx = crate::ple_tier::PleIndex::from_exl3(ng_path, 128, 16).expect("PleIndex::from_exl3");
        assert_eq!(idx.kind, crate::ple_tier::PleSourceKind::Exl3NgramTrellis);
        assert_eq!(idx.rows, 160_003_584);
        assert_eq!(idx.row_bytes, 66);
        assert_eq!(idx.out_row_bytes(), 256);

        // 5. Shared expert MACaQ int4 half builds cleanly
        let (shq, _) = ck
            .build_macaq_shq_half(0, 0, 2048, 512, 256)
            .expect("build_macaq_shq_half");
        assert!(!shq.is_empty());
    }
}
