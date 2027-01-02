//! Native FITQ weight container reader, trellis decoder, and TP=2 layout gathers.
//!
//! FITQ (format, converter, checkpoints) is by Morrowmake, Apache-2.0
//! (<https://github.com/Morrowmake/fitq>; `FORMAT.md 1.0`). This module is Saber Engine's own
//! clean-room Rust implementation written from the public format specification (`FORMAT.md 1.0`),
//! enabling zero-repack off-the-shelf booting of `.fitq` models directly in Saber.
//!
//! Supported tensor kinds (`FORMAT.md §5`):
//! * `packed` — all 7 trellis codes (`t2`, `t2p5`, `t3` monolithic `SyAv`; `t3p5`, `t4`, `t5`, `t6`
//!   split trellis `Q2`/`Q3`), tile-row-major `[N/16][K/16]` × 256-value rings;
//! * `plain8` — rotated or unrotated unsigned-byte `q = u - 128` (`u ^ 0x80` as `i8`) + fp16
//!   `s_row`;
//! * `int8row` — row-quantized embedding / PLE tables (`u8` + fp16 `scale`);
//! * `exact` — raw unquantized tensors (`BF16`, `F32`, `F16`, `I64`, `I32`, `U8`, etc.);
//! * `signs` — packed 1-bit random sign vectors (`±1.0`, bit 1 = `-1.0`).

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::xtier::{record_layout_macaq, record_layout_tqdmix};

/// FITQ container 4-byte magic (`"FITQ"`).
pub const FITQ_MAGIC: [u8; 4] = *b"FITQ";
/// FITQ container format version 1 (single `.fitq` binary).
pub const FITQ_VERSION: u32 = 1;
/// FITQ container format version 2 (`fitq_manifest.json` + sharded `.safetensors`).
pub const FITQ_VERSION_V2: u32 = 2;
/// Canonical FITQ 2.0 manifest filename.
pub const FITQ_MANIFEST_NAME: &str = "fitq_manifest.json";
/// Tag byte written into `tqdmix` half-record metadata (`fitq_import.py::CODES_TAG`).
pub const TQDMIX_CODES_TAG: u32 = 0x5D;
/// Code index written into `tqdmix` metadata for rotated `plain8` (`u - 128`, `W = 64`, `unit = 1.0`).
pub const TQDMIX_CODE_PLAIN8: u32 = 7;
/// Magic prefix in MACaQ tag-3 half-record metadata (`0x4D33_0404` for int4/int4).
pub const MACAQ_SHQ_META_MAGIC: u32 = 0x4D33_0404;

/// Errors raised while opening, validating, or decoding a FITQ container.
#[derive(Debug, Error)]
pub enum FitqError {
    /// Underlying filesystem error.
    #[error("fitq io {path}: {source}")]
    Io {
        /// Path that failed.
        path: String,
        /// OS error.
        #[source]
        source: std::io::Error,
    },
    /// Container header, signature, bounds, or format violation (`FORMAT.md §11.1`).
    #[error("fitq format {path}: {what}")]
    Format {
        /// Path of the container.
        path: String,
        /// Description of the violation.
        what: String,
    },
    /// Requested tensor or part missing from the container.
    #[error("fitq missing {name}: {what}")]
    Missing {
        /// Tensor or part name.
        name: String,
        /// Context.
        what: String,
    },
}

/// FITQ trellis code types (`FORMAT.md 1.0 §6.1` and `FORMAT.md 2.0 §2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FitqCode {
    /// FITQ 1.0: 2.0 bpw monolithic SyAv (`W = 16`).
    T2 = 0,
    /// FITQ 1.0: 2.5 bpw monolithic SyAv (`W = 20`).
    T2p5 = 1,
    /// FITQ 1.0: 3.0 bpw monolithic SyAv (`W = 24`).
    T3 = 2,
    /// FITQ 1.0: 3.5 bpw split Q2 (`W = 28, Wc = 12, f = 2`).
    T3p5 = 3,
    /// FITQ 1.0: 4.0 bpw split Q3 (`W = 32, Wc = 16, f = 2`).
    T4 = 4,
    /// FITQ 1.0: 5.0 bpw split Q3 (`W = 40, Wc = 16, f = 3`).
    T5 = 5,
    /// FITQ 1.0: 6.0 bpw split Q3 (`W = 48, Wc = 16, f = 4`).
    T6 = 6,
    /// FITQ 2.0: 0.5 bpw V16_LIN (`V = 16, W = 4`).
    Fq0p5 = 10,
    /// FITQ 2.0: 0.75 bpw V16_TERN (`V = 16, W = 6`).
    Fq0p75 = 11,
    /// FITQ 2.0: 1.0 bpw U4_V8 (`V = 8, W = 8`).
    Fq1 = 12,
    /// FITQ 2.0: 1.25 bpw Q2 (`V = 8, W = 10`).
    Fq1p25 = 13,
    /// FITQ 2.0: 1.5 bpw Q2 (`V = 8, W = 12`).
    Fq1p5 = 14,
    /// FITQ 2.0: 1.75 bpw Q2 (`V = 4, W = 14`).
    Fq1p75 = 15,
    /// FITQ 2.0: 2.0 bpw Q3 (`V = 4, W = 16`).
    Fq2 = 16,
    /// FITQ 2.0: 2.5 bpw Q3 (`V = 4, W = 20`).
    Fq2p5 = 17,
    /// FITQ 2.0: 3.0 bpw split Q2 (`V = 4, W = 24, Wc = 16, f = 1`).
    Fq3 = 18,
    /// FITQ 2.0: 3.5 bpw split Q2 (`V = 4, W = 28, Wc = 12, f = 2`).
    Fq3p5 = 19,
    /// FITQ 2.0: 4.0 bpw split Q3 (`V = 4, W = 32, Wc = 16, f = 2`).
    Fq4 = 20,
    /// FITQ 2.0: 4.5 bpw split Q3 (`V = 4, W = 36, Wc = 20, f = 2`).
    Fq4p5 = 21,
    /// FITQ 2.0: 5.0 bpw split Q3 (`V = 4, W = 40, Wc = 16, f = 3`).
    Fq5 = 22,
    /// FITQ 2.0: 5.5 bpw split Q3 (`V = 4, W = 44, Wc = 12, f = 4`).
    Fq5p5 = 23,
    /// FITQ 2.0: 6.0 bpw split Q4 (`V = 4, W = 48, Wc = 16, f = 4`).
    Fq6 = 24,
}

/// Constants of a FITQ trellis code (`FORMAT.md 1.0 §6.1–6.3` & `FORMAT.md 2.0 §2`).
#[derive(Debug, Clone, Copy)]
pub struct CodeSpec {
    /// Code index (`0..=6` for FITQ 1.0 `tqdmix` dispatch, `10..=24` for FITQ 2.0).
    pub idx: u32,
    /// Values decoded per trellis step (`4`, `8`, or `16`).
    pub v: usize,
    /// Words (`u32`) per 256-value ring (`16×16` tile).
    pub w: usize,
    /// Coarse words per 256-value ring (`0` for FITQ 1.0 monolithic `SyAv`; `wc` for all others).
    pub wc: usize,
    /// Window length `L` in bits.
    pub l: usize,
    /// Coarse (or monolithic) step bits `kS_c`.
    pub ks: usize,
    /// Fine bits per value (`0` for non-split codes).
    pub fine: usize,
    /// Coarse scale multiplier `sc`.
    pub sc: u32,
    /// Fine scale multiplier `delta`.
    pub delta: u32,
    /// `centre * 256` exact integer numerator (`centre = c256 / 256.0`).
    pub c256: u32,
    /// Family tag: `0 = sy`, `1 = q2`, `2 = q3`, `3 = q4`, `4 = v16_lin`, `5 = v16_tern`, `6 = u4_v8`.
    pub fam: u8,
}

impl FitqCode {
    /// Parse a FITQ 1.0 (`"t2"`..`"t6"`) or FITQ 2.0 (`"fq0p5"`..`"fq6"`) code string.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "t2" => Some(Self::T2),
            "t2p5" => Some(Self::T2p5),
            "t3" => Some(Self::T3),
            "t3p5" => Some(Self::T3p5),
            "t4" => Some(Self::T4),
            "t5" => Some(Self::T5),
            "t6" => Some(Self::T6),
            "fq0p5" => Some(Self::Fq0p5),
            "fq0p75" => Some(Self::Fq0p75),
            "fq1" => Some(Self::Fq1),
            "fq1p25" => Some(Self::Fq1p25),
            "fq1p5" => Some(Self::Fq1p5),
            "fq1p75" => Some(Self::Fq1p75),
            "fq2" => Some(Self::Fq2),
            "fq2p5" => Some(Self::Fq2p5),
            "fq3" => Some(Self::Fq3),
            "fq3p5" => Some(Self::Fq3p5),
            "fq4" => Some(Self::Fq4),
            "fq4p5" => Some(Self::Fq4p5),
            "fq5" => Some(Self::Fq5),
            "fq5p5" => Some(Self::Fq5p5),
            "fq6" => Some(Self::Fq6),
            _ => None,
        }
    }

    /// Whether this code belongs to the FITQ 2.0 `fq0p5..fq6` ladder.
    #[must_use]
    pub const fn is_v2(self) -> bool {
        (self as u32) >= 10
    }

    /// Canonical lowercase code string.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::T2 => "t2",
            Self::T2p5 => "t2p5",
            Self::T3 => "t3",
            Self::T3p5 => "t3p5",
            Self::T4 => "t4",
            Self::T5 => "t5",
            Self::T6 => "t6",
            Self::Fq0p5 => "fq0p5",
            Self::Fq0p75 => "fq0p75",
            Self::Fq1 => "fq1",
            Self::Fq1p25 => "fq1p25",
            Self::Fq1p5 => "fq1p5",
            Self::Fq1p75 => "fq1p75",
            Self::Fq2 => "fq2",
            Self::Fq2p5 => "fq2p5",
            Self::Fq3 => "fq3",
            Self::Fq3p5 => "fq3p5",
            Self::Fq4 => "fq4",
            Self::Fq4p5 => "fq4p5",
            Self::Fq5 => "fq5",
            Self::Fq5p5 => "fq5p5",
            Self::Fq6 => "fq6",
        }
    }

    /// Return the specification constants for this code.
    #[must_use]
    pub const fn spec(self) -> CodeSpec {
        match self {
            Self::T2 => CodeSpec { idx: 0, v: 4, w: 16, wc: 0, l: 32, ks: 8, fine: 0, sc: 0, delta: 0, c256: 32347, fam: 0 },
            Self::T2p5 => CodeSpec { idx: 1, v: 4, w: 20, wc: 0, l: 32, ks: 10, fine: 0, sc: 0, delta: 0, c256: 32347, fam: 0 },
            Self::T3 => CodeSpec { idx: 2, v: 4, w: 24, wc: 0, l: 32, ks: 12, fine: 0, sc: 0, delta: 0, c256: 32347, fam: 0 },
            Self::T3p5 => CodeSpec { idx: 3, v: 4, w: 28, wc: 12, l: 24, ks: 6, fine: 2, sc: 1, delta: 4, c256: 5376, fam: 1 },
            Self::T4 => CodeSpec { idx: 4, v: 4, w: 32, wc: 16, l: 32, ks: 8, fine: 2, sc: 1, delta: 4, c256: 7296, fam: 2 },
            Self::T5 => CodeSpec { idx: 5, v: 4, w: 40, wc: 16, l: 32, ks: 8, fine: 3, sc: 4, delta: 7, c256: 29312, fam: 2 },
            Self::T6 => CodeSpec { idx: 6, v: 4, w: 48, wc: 16, l: 32, ks: 8, fine: 4, sc: 4, delta: 3, c256: 28800, fam: 2 },
            Self::Fq0p5 => CodeSpec { idx: 10, v: 16, w: 4, wc: 4, l: 32, ks: 8, fine: 0, sc: 1, delta: 0, c256: 384, fam: 4 },
            Self::Fq0p75 => CodeSpec { idx: 11, v: 16, w: 6, wc: 6, l: 32, ks: 12, fine: 0, sc: 1, delta: 0, c256: 256, fam: 5 },
            Self::Fq1 => CodeSpec { idx: 12, v: 8, w: 8, wc: 8, l: 32, ks: 8, fine: 0, sc: 1, delta: 0, c256: 1920, fam: 6 },
            Self::Fq1p25 => CodeSpec { idx: 13, v: 8, w: 10, wc: 10, l: 32, ks: 10, fine: 0, sc: 1, delta: 0, c256: 3840, fam: 1 },
            Self::Fq1p5 => CodeSpec { idx: 14, v: 8, w: 12, wc: 12, l: 32, ks: 12, fine: 0, sc: 1, delta: 0, c256: 3840, fam: 1 },
            Self::Fq1p75 => CodeSpec { idx: 15, v: 4, w: 14, wc: 14, l: 32, ks: 7, fine: 0, sc: 1, delta: 0, c256: 3840, fam: 1 },
            Self::Fq2 => CodeSpec { idx: 16, v: 4, w: 16, wc: 16, l: 32, ks: 8, fine: 0, sc: 1, delta: 0, c256: 5760, fam: 2 },
            Self::Fq2p5 => CodeSpec { idx: 17, v: 4, w: 20, wc: 20, l: 32, ks: 10, fine: 0, sc: 1, delta: 0, c256: 5760, fam: 2 },
            Self::Fq3 => CodeSpec { idx: 18, v: 4, w: 24, wc: 16, l: 32, ks: 8, fine: 1, sc: 1, delta: 8, c256: 4864, fam: 1 },
            Self::Fq3p5 => CodeSpec { idx: 19, v: 4, w: 28, wc: 12, l: 24, ks: 6, fine: 2, sc: 1, delta: 4, c256: 5376, fam: 1 },
            Self::Fq4 => CodeSpec { idx: 20, v: 4, w: 32, wc: 16, l: 32, ks: 8, fine: 2, sc: 1, delta: 4, c256: 7296, fam: 2 },
            Self::Fq4p5 => CodeSpec { idx: 21, v: 4, w: 36, wc: 20, l: 32, ks: 10, fine: 2, sc: 1, delta: 4, c256: 7296, fam: 2 },
            Self::Fq5 => CodeSpec { idx: 22, v: 4, w: 40, wc: 16, l: 32, ks: 8, fine: 3, sc: 4, delta: 7, c256: 29312, fam: 2 },
            Self::Fq5p5 => CodeSpec { idx: 23, v: 4, w: 44, wc: 12, l: 24, ks: 6, fine: 4, sc: 3, delta: 4, c256: 24960, fam: 2 },
            Self::Fq6 => CodeSpec { idx: 24, v: 4, w: 48, wc: 16, l: 32, ks: 8, fine: 4, sc: 3, delta: 4, c256: 30720, fam: 3 },
        }
    }
}

/// Storage kind of a FITQ tensor record (`FORMAT.md §5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitqKind {
    /// Trellis-packed 2D matrix (`streams`, `s_row`, optional `out_signs`).
    Packed,
    /// Rotated or unrotated 8-bit matrix (`u8`, `s_row`, optional `out_signs`).
    Plain8,
    /// Row-quantized 8-bit table (`u8`, `scale`).
    Int8Row,
    /// Row-quantized trellis table (`streams`, `scale`).
    PackedRow,
    /// Exact unquantized tensor (`data`).
    Exact,
    /// Packed 1-bit sign vector (`bits`).
    Signs,
}

impl FitqKind {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "packed" => Some(Self::Packed),
            "plain8" => Some(Self::Plain8),
            "int8row" => Some(Self::Int8Row),
            "packedrow" => Some(Self::PackedRow),
            "exact" => Some(Self::Exact),
            "signs" => Some(Self::Signs),
            _ => None,
        }
    }
}

/// Qwen4 FITQ mixer geometry. One reusable FP32 pair and one BF16 pair per rank.
pub const HC_ELEMENTS: u64 = 8192 * 256;
/// Per-rank scratch for FP32 intermediate and BF16 output pairs.
pub const HC_WORKSPACE: u64 = 2 * HC_ELEMENTS * (4 + 2);

/// Plain8 codes, per-row FP16 scales, output sign bits, input sign bits.
pub const fn hc_pair_bytes() -> u64 {
    2 * HC_ELEMENTS + (8192 + 256) * 2 + 2 * (8192 + 256) / 8
}

impl FitqFile {
    /// Read a two-sided Qwen4 mixer without decoding or re-quantizing the codes.
    pub fn hc_plain8(&self, name: &str, down: bool) -> Result<Vec<u8>, FitqError> {
        let t = self.tensor(name)?;
        let (n, k) = if down { (256, 8192) } else { (8192, 256) };
        let invalid = || {
            FitqError::Format {
            path: self.path.display().to_string(),
            what: format!("{name}: native HC requires plain8 [{n},{k}], rot_in={k}, rot_out=128 and complete scale/sign data"),
        }
        };
        if t.kind != FitqKind::Plain8
            || t.shape != [n, k]
            || t.rot_in != k as u32
            || t.rot_out != 128
        {
            return Err(invalid());
        }
        let sign = t.sign_in.as_deref().ok_or_else(invalid)?;
        let st = self.tensor(sign)?;
        if st.kind != FitqKind::Signs || st.shape != [k] {
            return Err(invalid());
        }
        let mut rec = Vec::with_capacity((n * k + 2 * n + (n + k) / 8) as usize);
        for (src, key, len) in [
            (name, "u8", n * k),
            (name, "s_row", n * 2),
            (name, "out_signs", n / 8),
            (sign, "bits", k / 8),
        ] {
            if self.part_extent(src, key)?.1 != len {
                return Err(invalid());
            }
            rec.extend_from_slice(&self.read_part(src, key)?);
        }
        Ok(rec)
    }
}

/// Optional block-float descriptor on an `exact` tensor (`FORMAT.md 2.0 §5.4` / `exact_block_float`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockFloatSpec {
    /// Block format: `"fp8"` or `"fp4"`.
    pub format: String,
    /// `[block_rows, block_cols]`.
    pub block: [u64; 2],
    /// Name of the companion exact scale tensor.
    pub scale: String,
}

/// One parsed tensor descriptor from the FITQ JSON header / manifest.
#[derive(Debug, Clone)]
pub struct FitqTensor {
    /// Tensor storage kind.
    pub kind: FitqKind,
    /// Layer index (`-1` for non-layer tensors).
    pub layer: i64,
    /// Semantic role (`experts`, `attn`, `linear_attn`, `head`, `embedding`, `table`, `drafter`, ...).
    pub role: String,
    /// Tensor shape.
    pub shape: Vec<u64>,
    /// Shard index (`0` for FITQ 1.0; `rec.shard` for FITQ 2.0 sharded safetensors).
    pub shard: usize,
    /// Part name -> `(offset, byte_length)`.
    /// For FITQ 1.0 `offset` is relative to `data_base()`; for FITQ 2.0 (`data_base() == 0`),
    /// `offset` is the absolute byte offset inside `shards[shard]`.
    pub parts: HashMap<String, (u64, u64)>,
    /// Trellis code (`packed` / `packedrow`).
    pub code: Option<FitqCode>,
    /// Quantization unit (`packed` / `packedrow`).
    pub unit: Option<f32>,
    /// Input rotation block size (`packed` / `plain8`, `1` = unrotated).
    pub rot_in: u32,
    /// Output rotation block size (`packed` / `plain8`, `1` = unrotated).
    pub rot_out: u32,
    /// Name of the input `signs` record (`None` when `rot_in == 1`).
    pub sign_in: Option<String>,
    /// Exact dtype string (`BF16`, `F32`, `F16`, `I64`, ...).
    pub dtype: Option<String>,
    /// Whether `packed` tiles are stored `input_major` (`[K/16, N/16, W]`, FITQ 2.0) rather than
    /// `row_major` (`[N/16, K/16, W]`, FITQ 1.0).
    pub tile_order_input_major: bool,
    /// Optional block-scaled float metadata (`exact_block_float`).
    pub block_float: Option<BlockFloatSpec>,
    /// Expected hex sha256 over the sorted parts' concatenated bytes (`meta.tensor_sha256[name]`).
    pub sha256: Option<String>,
}

/// An opened FITQ container (v1 `.fitq` binary or v2 `fitq_manifest.json` + sharded `.safetensors`,
/// thread-safe `pread` access).
#[derive(Debug)]
pub struct FitqFile {
    path: PathBuf,
    version: u32,
    tile_order_input_major: bool,
    /// Primary file handle (v1 `.fitq` file or v2 shard 0).
    file: File,
    file_len: u64,
    /// All shard `(File, byte_len)` handles (v1 has 1 entry; v2 has `meta.shards.len()` entries).
    shards: Vec<(File, u64)>,
    /// File path for each entry in `shards` (v1: `[path]`; v2: each `.safetensors` shard path).
    shard_paths: Vec<PathBuf>,
    /// Absolute byte offset where part data begins (`16 + header_len` for v1; `0` for v2).
    base: u64,
    /// Container `meta.weights_sha256`.
    pub weights_sha256: String,
    /// Container `meta.signature`.
    pub signature: String,
    /// Container `meta` JSON object (excluding `tensor_sha256` to keep memory small).
    pub meta: Value,
    /// Parsed tensor descriptors keyed by tensor name.
    pub tensors: HashMap<String, FitqTensor>,
}

/// Resolve a CLI `--pack` or `--fn-draft-pack` path as a FITQ source (v1 `.fitq` or v2 folder).
///
/// Returns `Some((fitq_entry_path, model_dir))` when:
/// * `path` is a regular file named `fitq_manifest.json` (FITQ 2.0), OR
/// * `path` is a regular file with `.fitq` extension (or `FITQ` magic, FITQ 1.0), OR
/// * `path` is a directory WITHOUT `manifest.json` containing `fitq_manifest.json` (FITQ 2.0)
///   or a single `*.fitq` file (FITQ 1.0).
///
/// Legacy Saber pack directories (which contain `manifest.json`) always return `None`.
#[must_use]
pub fn resolve_fitq_target(path: &Path) -> Option<(PathBuf, PathBuf)> {
    if path.is_file() {
        let is_v2_manifest = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == FITQ_MANIFEST_NAME);
        if is_v2_manifest {
            let dir = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf();
            return Some((path.to_path_buf(), dir));
        }
        let is_ext = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("fitq"));
        if is_ext || has_fitq_magic(path) {
            let dir = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf();
            return Some((path.to_path_buf(), dir));
        }
        return None;
    }
    if path.is_dir() && !path.join("manifest.json").is_file() {
        let v2_man = path.join(FITQ_MANIFEST_NAME);
        if v2_man.is_file() {
            return Some((v2_man, path.to_path_buf()));
        }
        let mut found: Vec<PathBuf> = std::fs::read_dir(path)
            .ok()?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("fitq"))
            })
            .collect();
        found.sort();
        if found.len() == 1 {
            return Some((found.remove(0), path.to_path_buf()));
        }
    }
    None
}

/// Whether `path` resolves to a native FITQ container (file or directory).
#[must_use]
pub fn is_fitq_source(path: &Path) -> bool {
    resolve_fitq_target(path).is_some()
}

fn has_fitq_magic(path: &Path) -> bool {
    let Ok(f) = File::open(path) else {
        return false;
    };
    let mut m = [0u8; 4];
    f.read_exact_at(&mut m, 0).is_ok() && m == FITQ_MAGIC
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn canon_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        let o = ch as u32;
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x09' => out.push_str("\\t"),
            '\x0A' => out.push_str("\\n"),
            '\x0C' => out.push_str("\\f"),
            '\x0D' => out.push_str("\\r"),
            c if (0x20..=0x7E).contains(&o) => out.push(c),
            _ if o > 0xFFFF => {
                let adj = o - 0x10000;
                let hi = 0xD800 | (adj >> 10);
                let lo = 0xDC00 | (adj & 0x3FF);
                out.push_str(&format!("\\u{hi:04x}\\u{lo:04x}"));
            }
            _ => out.push_str(&format!("\\u{o:04x}")),
        }
    }
    out.push('"');
}

fn canon_json_value(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => canon_json_str(s, out),
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                canon_json_value(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                canon_json_str(k, out);
                out.push(':');
                canon_json_value(&map[k], out);
            }
            out.push('}');
        }
    }
}

/// Compute the layout-invariant, float-free FITQ 2.0 `weights_sha256` (`FORMAT.md 2.0 §4.2`).
pub fn logical_weights_sha256_v2(
    tensor_sha256: &serde_json::Map<String, Value>,
    tensors: &serde_json::Map<String, Value>,
) -> Result<String, String> {
    let mut logical = serde_json::Map::with_capacity(tensors.len());
    for (name, rec) in tensors {
        let obj = rec
            .as_object()
            .ok_or_else(|| format!("tensor {name}: not an object"))?;
        let mut ent = serde_json::Map::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "parts" || k == "shard" {
                continue;
            }
            if k == "unit" {
                if let Some(fv) = v.as_f64() {
                    if !fv.is_finite() {
                        return Err(format!("tensor {name}: non-finite unit"));
                    }
                    let be = (fv as f32).to_be_bytes();
                    ent.insert(k.clone(), Value::String(hex::encode(be)));
                    continue;
                }
            }
            ent.insert(k.clone(), v.clone());
        }
        logical.insert(name.clone(), Value::Object(ent));
    }
    let mut root = serde_json::Map::new();
    root.insert(
        "tensor_sha256".to_string(),
        Value::Object(tensor_sha256.clone()),
    );
    root.insert("tensors".to_string(), Value::Object(logical));
    let mut buf = String::new();
    canon_json_value(&Value::Object(root), &mut buf);
    Ok(hex::encode(Sha256::digest(buf.as_bytes())))
}

fn verify_header_signature(text: &[u8], sig: &str, pstr: &str) -> Result<(), FitqError> {
    let fmt = |what: String| FitqError::Format {
        path: pstr.to_string(),
        what,
    };
    let needle = b"\"signature\":\"";
    let pos = text
        .windows(needle.len())
        .position(|w| w == needle)
        .ok_or_else(|| fmt("meta.signature key not found in header text".into()))?;
    let val_start = pos + needle.len();
    if val_start + 64 > text.len() || &text[val_start..val_start + 64] != sig.as_bytes() {
        return Err(fmt("meta.signature span malformed".into()));
    }
    let mut h_sig = Sha256::new();
    h_sig.update(&text[..val_start]);
    h_sig.update([b'0'; 64]);
    h_sig.update(&text[val_start + 64..]);
    let got_sig = hex::encode(h_sig.finalize());
    if got_sig != sig {
        return Err(fmt(format!(
            "meta.signature mismatch (got {got_sig}, header {sig})"
        )));
    }
    Ok(())
}

impl FitqFile {
    /// Open a FITQ v1 `.fitq` file OR a FITQ v2 folder / `fitq_manifest.json` + sharded `.safetensors`.
    ///
    /// Automatically detects container version, validates signature, `weights_sha256` (v2),
    /// `required_features`, and bounds-checks every tensor part against its backing file.
    pub fn open(path: &Path) -> Result<Self, FitqError> {
        if path.is_dir() {
            let man = path.join(FITQ_MANIFEST_NAME);
            if man.is_file() {
                return Self::open_v2(&man);
            }
            if let Some((fp, _)) = resolve_fitq_target(path) {
                return Self::open(&fp);
            }
            return Err(FitqError::Format {
                path: path.display().to_string(),
                what: format!("directory contains neither {FITQ_MANIFEST_NAME} nor a single .fitq file"),
            });
        }
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
        if fname == FITQ_MANIFEST_NAME || ext.eq_ignore_ascii_case("json") {
            return Self::open_v2(path);
        }
        if ext.eq_ignore_ascii_case("safetensors") {
            if let Some(parent) = path.parent() {
                let man = parent.join(FITQ_MANIFEST_NAME);
                if man.is_file() {
                    return Self::open_v2(&man);
                }
            }
        }
        Self::open_v1(path)
    }

    fn open_v1(path: &Path) -> Result<Self, FitqError> {
        let pstr = path.display().to_string();
        let io = |source| FitqError::Io {
            path: pstr.clone(),
            source,
        };
        let fmt = |what: String| FitqError::Format {
            path: pstr.clone(),
            what,
        };
        let file = File::open(path).map_err(io)?;
        let file_len = file.metadata().map_err(io)?.len();
        if file_len < 16 {
            return Err(fmt("file shorter than 16-byte preamble".into()));
        }
        let mut pre = [0u8; 16];
        file.read_exact_at(&mut pre, 0).map_err(io)?;
        if pre[0..4] != FITQ_MAGIC {
            return Err(fmt("magic is not FITQ".into()));
        }
        let ver = u32::from_le_bytes([pre[4], pre[5], pre[6], pre[7]]);
        if ver != FITQ_VERSION {
            return Err(fmt(format!("unsupported FITQ binary version {ver} (want 1)")));
        }
        let hlen = u64::from_le_bytes([
            pre[8], pre[9], pre[10], pre[11], pre[12], pre[13], pre[14], pre[15],
        ]);
        let base = 16u64
            .checked_add(hlen)
            .ok_or_else(|| fmt("header length overflow".into()))?;
        if base > file_len || base % 64 != 0 || hlen == 0 {
            return Err(fmt(format!(
                "invalid header length {hlen} (file {file_len} B)"
            )));
        }
        let mut raw = vec![0u8; usize::try_from(hlen).map_err(|_| fmt("header too large".into()))?];
        file.read_exact_at(&mut raw, 16).map_err(io)?;
        let mut trimmed_len = raw.len();
        while trimmed_len > 0 && raw[trimmed_len - 1] == b' ' {
            trimmed_len -= 1;
        }
        if trimmed_len == 0 || raw.len() - trimmed_len >= 64 {
            return Err(fmt("header space padding is not minimal".into()));
        }
        let text = &raw[..trimmed_len];
        let mut hdr: Value =
            serde_json::from_slice(text).map_err(|e| fmt(format!("header JSON: {e}")))?;
        if hdr.get("format").and_then(Value::as_str) != Some("FITQ")
            || hdr.get("version").and_then(Value::as_u64) != Some(1)
        {
            return Err(fmt("header format/version mismatch".into()));
        }
        let sig = hdr
            .pointer("/meta/signature")
            .and_then(Value::as_str)
            .ok_or_else(|| fmt("meta.signature missing".into()))?
            .to_string();
        let wsha = hdr
            .pointer("/meta/weights_sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| fmt("meta.weights_sha256 missing".into()))?
            .to_string();
        if !is_hex64(&sig) || !is_hex64(&wsha) {
            return Err(fmt("meta.signature or weights_sha256 not 64 hex".into()));
        }
        verify_header_signature(text, &sig, &pstr)?;

        let tsha_map: HashMap<String, String> = hdr
            .get_mut("meta")
            .and_then(Value::as_object_mut)
            .and_then(|m| m.remove("tensor_sha256"))
            .and_then(|v| match v {
                Value::Object(map) => Some(
                    map.into_iter()
                        .filter_map(|(k, v)| v.as_str().map(|s| (k, s.to_string())))
                        .collect(),
                ),
                _ => None,
            })
            .ok_or_else(|| fmt("meta.tensor_sha256 missing".into()))?;

        let raw_tensors = match hdr.get_mut("tensors").map(Value::take) {
            Some(Value::Object(map)) => map,
            _ => return Err(fmt("tensors object missing".into())),
        };
        if raw_tensors.is_empty() {
            return Err(fmt("tensors object empty".into()));
        }

        let mut tensors = HashMap::with_capacity(raw_tensors.len());
        for (name, rec) in raw_tensors {
            let obj = rec
                .as_object()
                .ok_or_else(|| fmt(format!("tensor {name}: not an object")))?;
            let kind_s = obj
                .get("kind")
                .and_then(Value::as_str)
                .ok_or_else(|| fmt(format!("tensor {name}: kind missing")))?;
            let kind = FitqKind::parse(kind_s)
                .ok_or_else(|| fmt(format!("tensor {name}: unknown kind {kind_s}")))?;
            let layer = obj.get("layer").and_then(Value::as_i64).unwrap_or(-1);
            let role = obj
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let shape: Vec<u64> = obj
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| fmt(format!("tensor {name}: shape missing")))?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .ok_or_else(|| fmt(format!("tensor {name}: non-u64 shape")))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let parts_obj = obj
                .get("parts")
                .and_then(Value::as_object)
                .ok_or_else(|| fmt(format!("tensor {name}: parts missing")))?;
            let mut parts = HashMap::with_capacity(parts_obj.len());
            for (pn, pv) in parts_obj {
                let arr = pv
                    .as_array()
                    .ok_or_else(|| fmt(format!("tensor {name}.{pn}: not [off, len]")))?;
                if arr.len() != 2 {
                    return Err(fmt(format!("tensor {name}.{pn}: bad part array")));
                }
                let off = arr[0]
                    .as_u64()
                    .ok_or_else(|| fmt(format!("tensor {name}.{pn}: bad off")))?;
                let len = arr[1]
                    .as_u64()
                    .ok_or_else(|| fmt(format!("tensor {name}.{pn}: bad len")))?;
                if off % 64 != 0 || len == 0 {
                    return Err(fmt(format!(
                        "tensor {name}.{pn}: off {off} not 64-aligned or len {len} == 0"
                    )));
                }
                let end = base
                    .checked_add(off)
                    .and_then(|x| x.checked_add(len))
                    .ok_or_else(|| fmt(format!("tensor {name}.{pn}: offset overflow")))?;
                if end > file_len {
                    return Err(fmt(format!(
                        "tensor {name}.{pn}: end {end} past file length {file_len}"
                    )));
                }
                parts.insert(pn.clone(), (off, len));
            }
            let code = match obj.get("code").and_then(Value::as_str) {
                Some(cs) => Some(
                    FitqCode::parse(cs)
                        .ok_or_else(|| fmt(format!("tensor {name}: unknown code {cs}")))?,
                ),
                None => None,
            };
            let unit = obj.get("unit").and_then(Value::as_f64).map(|u| u as f32);
            let rot_in = obj.get("rot_in").and_then(Value::as_u64).unwrap_or(1) as u32;
            let rot_out = obj.get("rot_out").and_then(Value::as_u64).unwrap_or(1) as u32;
            let sign_in = obj
                .get("sign_in")
                .and_then(Value::as_str)
                .map(str::to_string);
            let dtype = obj.get("dtype").and_then(Value::as_str).map(str::to_string);
            let sha256 = tsha_map.get(&name).cloned();
            tensors.insert(
                name,
                FitqTensor {
                    kind,
                    layer,
                    role,
                    shape,
                    shard: 0,
                    parts,
                    code,
                    unit,
                    rot_in,
                    rot_out,
                    sign_in,
                    dtype,
                    tile_order_input_major: false,
                    block_float: None,
                    sha256,
                },
            );
        }

        let shard_file = file.try_clone().map_err(io)?;
        let meta = hdr.get_mut("meta").map(Value::take).unwrap_or(Value::Null);
        Ok(Self {
            path: path.to_path_buf(),
            version: FITQ_VERSION,
            tile_order_input_major: false,
            file,
            file_len,
            shards: vec![(shard_file, file_len)],
            shard_paths: vec![path.to_path_buf()],
            base,
            weights_sha256: wsha,
            signature: sig,
            meta,
            tensors,
        })
    }

    fn open_v2(manifest_path: &Path) -> Result<Self, FitqError> {
        let pstr = manifest_path.display().to_string();
        let io = |p: &Path, source| FitqError::Io {
            path: p.display().to_string(),
            source,
        };
        let fmt = |what: String| FitqError::Format {
            path: pstr.clone(),
            what,
        };
        let folder = manifest_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let text = std::fs::read(manifest_path).map_err(|e| io(manifest_path, e))?;
        let mut hdr: Value =
            serde_json::from_slice(&text).map_err(|e| fmt(format!("manifest JSON: {e}")))?;
        if hdr.get("format").and_then(Value::as_str) != Some("FITQ")
            || hdr.get("version").and_then(Value::as_u64) != Some(2)
        {
            return Err(fmt("manifest format/version mismatch (want FITQ v2)".into()));
        }
        if hdr.get("tile_order").and_then(Value::as_str) != Some("input_major") {
            return Err(fmt("manifest tile_order must be 'input_major'".into()));
        }
        let sig = hdr
            .pointer("/meta/signature")
            .and_then(Value::as_str)
            .ok_or_else(|| fmt("meta.signature missing".into()))?
            .to_string();
        let wsha = hdr
            .pointer("/meta/weights_sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| fmt("meta.weights_sha256 missing".into()))?
            .to_string();
        if !is_hex64(&sig) || !is_hex64(&wsha) {
            return Err(fmt("meta.signature or weights_sha256 not 64 hex".into()));
        }
        verify_header_signature(&text, &sig, &pstr)?;

        // Check meta.required_features (only "exact_block_float" is supported).
        if let Some(rf) = hdr.pointer("/meta/required_features") {
            let arr = rf
                .as_array()
                .ok_or_else(|| fmt("meta.required_features must be an array".into()))?;
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| fmt("meta.required_features entry not a string".into()))?;
                if s != "exact_block_float" {
                    return Err(fmt(format!(
                        "unsupported FITQ 2.0 required feature '{s}'"
                    )));
                }
            }
        }

        // Verify logical layout-invariant weights_sha256 before mutating hdr.
        let tsha_raw = hdr
            .pointer("/meta/tensor_sha256")
            .and_then(Value::as_object)
            .ok_or_else(|| fmt("meta.tensor_sha256 missing".into()))?;
        let tensors_ref = hdr
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or_else(|| fmt("tensors object missing".into()))?;
        if tensors_ref.is_empty() {
            return Err(fmt("tensors object empty".into()));
        }
        let got_wsha =
            logical_weights_sha256_v2(tsha_raw, tensors_ref).map_err(fmt)?;
        if got_wsha != wsha {
            return Err(fmt(format!(
                "meta.weights_sha256 mismatch (got {got_wsha}, manifest {wsha})"
            )));
        }

        // Open and parse safetensors headers for all declared shards.
        let shards_arr = hdr
            .pointer("/meta/shards")
            .and_then(Value::as_array)
            .ok_or_else(|| fmt("meta.shards missing".into()))?;
        if shards_arr.is_empty() {
            return Err(fmt("meta.shards empty".into()));
        }
        let mut shards: Vec<(File, u64)> = Vec::with_capacity(shards_arr.len());
        let mut shard_paths: Vec<PathBuf> = Vec::with_capacity(shards_arr.len());
        let mut shard_headers: Vec<(u64, HashMap<String, (u64, u64)>)> =
            Vec::with_capacity(shards_arr.len());
        for (si, sm) in shards_arr.iter().enumerate() {
            let fname = sm
                .get("file")
                .and_then(Value::as_str)
                .ok_or_else(|| fmt(format!("meta.shards[{si}].file missing")))?;
            if fname.contains('/') || fname.contains('\\') || fname == "." || fname == ".." {
                return Err(fmt(format!("meta.shards[{si}].file invalid: {fname}")));
            }
            let declared_bytes = sm
                .get("bytes")
                .and_then(Value::as_u64)
                .ok_or_else(|| fmt(format!("meta.shards[{si}].bytes missing")))?;
            let declared_doff = sm
                .get("data_offset")
                .and_then(Value::as_u64)
                .ok_or_else(|| fmt(format!("meta.shards[{si}].data_offset missing")))?;
            let sp = folder.join(fname);
            let sf = File::open(&sp).map_err(|e| io(&sp, e))?;
            let slen = sf.metadata().map_err(|e| io(&sp, e))?.len();
            if slen != declared_bytes || slen < 8 {
                return Err(fmt(format!(
                    "shard {fname} size {slen} != manifest {declared_bytes}"
                )));
            }
            let mut hlen_buf = [0u8; 8];
            sf.read_exact_at(&mut hlen_buf, 0).map_err(|e| io(&sp, e))?;
            let hlen = u64::from_le_bytes(hlen_buf);
            let doff = 8u64
                .checked_add(hlen)
                .ok_or_else(|| fmt(format!("shard {fname} header length overflow")))?;
            if doff != declared_doff || doff > slen {
                return Err(fmt(format!(
                    "shard {fname} data_offset {doff} != manifest {declared_doff}"
                )));
            }
            let mut hraw =
                vec![0u8; usize::try_from(hlen).map_err(|_| fmt("shard header too large".into()))?];
            sf.read_exact_at(&mut hraw, 8).map_err(|e| io(&sp, e))?;
            let st_hdr: Value = serde_json::from_slice(&hraw)
                .map_err(|e| fmt(format!("shard {fname} safetensors header JSON: {e}")))?;
            let st_obj = st_hdr
                .as_object()
                .ok_or_else(|| fmt(format!("shard {fname} header not an object")))?;
            let data_len = slen - doff;
            let mut entries = HashMap::with_capacity(st_obj.len());
            for (k, v) in st_obj {
                if k == "__metadata__" {
                    continue;
                }
                let offs = v
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .ok_or_else(|| fmt(format!("shard {fname} entry {k}: missing data_offsets")))?;
                if offs.len() != 2 {
                    return Err(fmt(format!("shard {fname} entry {k}: bad data_offsets")));
                }
                let s0 = offs[0]
                    .as_u64()
                    .ok_or_else(|| fmt(format!("shard {fname} entry {k}: bad offset[0]")))?;
                let s1 = offs[1]
                    .as_u64()
                    .ok_or_else(|| fmt(format!("shard {fname} entry {k}: bad offset[1]")))?;
                if s0 > s1 || s1 > data_len {
                    return Err(fmt(format!(
                        "shard {fname} entry {k}: offsets [{s0}, {s1}] out of range {data_len}"
                    )));
                }
                entries.insert(k.clone(), (doff + s0, s1 - s0));
            }
            shards.push((sf, slen));
            shard_paths.push(sp);
            shard_headers.push((doff, entries));
        }

        let tsha_map: HashMap<String, String> = hdr
            .get_mut("meta")
            .and_then(Value::as_object_mut)
            .and_then(|m| m.remove("tensor_sha256"))
            .and_then(|v| match v {
                Value::Object(map) => Some(
                    map.into_iter()
                        .filter_map(|(k, v)| v.as_str().map(|s| (k, s.to_string())))
                        .collect(),
                ),
                _ => None,
            })
            .ok_or_else(|| fmt("meta.tensor_sha256 missing".into()))?;

        let raw_tensors = match hdr.get_mut("tensors").map(Value::take) {
            Some(Value::Object(map)) => map,
            _ => return Err(fmt("tensors object missing".into())),
        };

        let mut tensors = HashMap::with_capacity(raw_tensors.len());
        for (name, rec) in raw_tensors {
            let obj = rec
                .as_object()
                .ok_or_else(|| fmt(format!("tensor {name}: not an object")))?;
            let kind_s = obj
                .get("kind")
                .and_then(Value::as_str)
                .ok_or_else(|| fmt(format!("tensor {name}: kind missing")))?;
            let kind = FitqKind::parse(kind_s)
                .ok_or_else(|| fmt(format!("tensor {name}: unknown kind {kind_s}")))?;
            let layer = obj.get("layer").and_then(Value::as_i64).unwrap_or(-1);
            let role = obj
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let shape: Vec<u64> = obj
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| fmt(format!("tensor {name}: shape missing")))?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .ok_or_else(|| fmt(format!("tensor {name}: non-u64 shape")))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let shard = obj
                .get("shard")
                .and_then(Value::as_u64)
                .ok_or_else(|| fmt(format!("tensor {name}: shard missing")))?
                as usize;
            if shard >= shards.len() {
                return Err(fmt(format!(
                    "tensor {name}: shard {shard} out of range {}",
                    shards.len()
                )));
            }
            let parts_obj = obj
                .get("parts")
                .and_then(Value::as_object)
                .ok_or_else(|| fmt(format!("tensor {name}: parts missing")))?;
            let mut parts = HashMap::with_capacity(parts_obj.len());
            let (_doff, st_entries) = &shard_headers[shard];
            for (pn, pv) in parts_obj {
                let st_name = pv
                    .as_str()
                    .ok_or_else(|| fmt(format!("tensor {name}.{pn}: v2 part not a string")))?;
                let &(abs_off, len) = st_entries.get(st_name).ok_or_else(|| {
                    fmt(format!(
                        "tensor {name}.{pn}: safetensors key '{st_name}' missing in shard {shard}"
                    ))
                })?;
                if len == 0 {
                    return Err(fmt(format!("tensor {name}.{pn}: empty part")));
                }
                parts.insert(pn.clone(), (abs_off, len));
            }
            let code = match obj.get("code").and_then(Value::as_str) {
                Some(cs) => {
                    let parsed = FitqCode::parse(cs)
                        .ok_or_else(|| fmt(format!("tensor {name}: unknown code {cs}")))?;
                    if !parsed.is_v2() {
                        return Err(fmt(format!(
                            "tensor {name}: FITQ 1.0 code '{cs}' is illegal in container version 2"
                        )));
                    }
                    Some(parsed)
                }
                None => None,
            };
            let unit = obj.get("unit").and_then(Value::as_f64).map(|u| u as f32);
            let rot_in = obj.get("rot_in").and_then(Value::as_u64).unwrap_or(1) as u32;
            let rot_out = obj.get("rot_out").and_then(Value::as_u64).unwrap_or(1) as u32;
            let sign_in = obj
                .get("sign_in")
                .and_then(Value::as_str)
                .map(str::to_string);
            let dtype = obj.get("dtype").and_then(Value::as_str).map(str::to_string);
            let block_float = match obj.get("block_float") {
                Some(bf_val) => {
                    let bf = bf_val
                        .as_object()
                        .ok_or_else(|| fmt(format!("tensor {name}: block_float not object")))?;
                    let bf_fmt = bf
                        .get("format")
                        .and_then(Value::as_str)
                        .ok_or_else(|| fmt(format!("tensor {name}: block_float.format missing")))?
                        .to_string();
                    let blk = bf
                        .get("block")
                        .and_then(Value::as_array)
                        .ok_or_else(|| fmt(format!("tensor {name}: block_float.block missing")))?;
                    if blk.len() != 2 {
                        return Err(fmt(format!("tensor {name}: block_float.block len != 2")));
                    }
                    let br = blk[0]
                        .as_u64()
                        .ok_or_else(|| fmt(format!("tensor {name}: block_float.block[0]")))?;
                    let bc = blk[1]
                        .as_u64()
                        .ok_or_else(|| fmt(format!("tensor {name}: block_float.block[1]")))?;
                    let scale = bf
                        .get("scale")
                        .and_then(Value::as_str)
                        .ok_or_else(|| fmt(format!("tensor {name}: block_float.scale missing")))?
                        .to_string();
                    Some(BlockFloatSpec {
                        format: bf_fmt,
                        block: [br, bc],
                        scale,
                    })
                }
                None => None,
            };
            let sha256 = tsha_map.get(&name).cloned();
            tensors.insert(
                name,
                FitqTensor {
                    kind,
                    layer,
                    role,
                    shape,
                    shard,
                    parts,
                    code,
                    unit,
                    rot_in,
                    rot_out,
                    sign_in,
                    dtype,
                    tile_order_input_major: true,
                    block_float,
                    sha256,
                },
            );
        }

        let primary_file = shards[0].0.try_clone().map_err(|e| io(manifest_path, e))?;
        let total_len: u64 = shards.iter().map(|(_, l)| *l).sum();
        let meta = hdr.get_mut("meta").map(Value::take).unwrap_or(Value::Null);
        Ok(Self {
            path: manifest_path.to_path_buf(),
            version: FITQ_VERSION_V2,
            tile_order_input_major: true,
            file: primary_file,
            file_len: total_len,
            shards,
            shard_paths,
            base: 0,
            weights_sha256: wsha,
            signature: sig,
            meta,
            tensors,
        })
    }

    /// Container version (`1` for `.fitq` binary, `2` for FITQ 2.0 sharded safetensors).
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Whether this container is FITQ 2.0.
    #[must_use]
    pub fn is_v2(&self) -> bool {
        self.version >= FITQ_VERSION_V2
    }

    /// Whether packed tensors use `input_major` (`[K/16, N/16, W]`) tile ordering.
    #[must_use]
    pub fn tile_order_input_major(&self) -> bool {
        self.tile_order_input_major
    }

    /// Path of the opened `.fitq` file or `fitq_manifest.json`.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Backing file path of shard `shard` (`.fitq` for v1, `.safetensors` shard for v2).
    #[must_use]
    pub fn shard_path(&self, shard: usize) -> Option<&Path> {
        self.shard_paths.get(shard).map(PathBuf::as_path)
    }

    /// File length in bytes (total across shards for FITQ 2.0).
    #[must_use]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Absolute byte offset where tensor part data begins (`0` for FITQ 2.0).
    #[must_use]
    pub fn data_base(&self) -> u64 {
        self.base
    }

    /// Look up a tensor descriptor by name.
    pub fn tensor(&self, name: &str) -> Result<&FitqTensor, FitqError> {
        self.tensors.get(name).ok_or_else(|| FitqError::Missing {
            name: name.to_string(),
            what: "not in FITQ header".into(),
        })
    }

    /// Whether `name` exists in the container.
    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// `(shard_index, absolute_offset_in_shard, byte_length)` of `tensor.part`.
    pub fn part_shard_extent(&self, name: &str, part: &str) -> Result<(usize, u64, u64), FitqError> {
        let t = self.tensor(name)?;
        let &(off, len) = t.parts.get(part).ok_or_else(|| FitqError::Missing {
            name: format!("{name}.{part}"),
            what: "part missing".into(),
        })?;
        Ok((t.shard, self.base + off, len))
    }

    /// Absolute `(offset, length)` in the backing shard file of `tensor.part`.
    pub fn part_extent(&self, name: &str, part: &str) -> Result<(u64, u64), FitqError> {
        let (_, abs_off, len) = self.part_shard_extent(name, part)?;
        Ok((abs_off, len))
    }

    /// Read the exact bytes of `tensor.part` into a newly allocated buffer.
    pub fn read_part(&self, name: &str, part: &str) -> Result<Vec<u8>, FitqError> {
        let (shard, off, len) = self.part_shard_extent(name, part)?;
        let n = usize::try_from(len).map_err(|_| FitqError::Format {
            path: self.path.display().to_string(),
            what: format!("{name}.{part}: length {len} overflows usize"),
        })?;
        let mut buf = vec![0u8; n];
        self.read_shard_exact_at(shard, &mut buf, off)?;
        Ok(buf)
    }

    /// Read the exact bytes of `tensor.part` directly into caller-provided `dst`.
    pub fn read_part_into(&self, name: &str, part: &str, dst: &mut [u8]) -> Result<(), FitqError> {
        let (shard, off, len) = self.part_shard_extent(name, part)?;
        if dst.len() as u64 != len {
            return Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!("{name}.{part}: dst len {} != part len {len}", dst.len()),
            });
        }
        self.read_shard_exact_at(shard, dst, off)
    }

    /// Read a byte range at absolute offset `abs_off` in shard `shard` into `dst`.
    pub fn read_shard_exact_at(
        &self,
        shard: usize,
        dst: &mut [u8],
        abs_off: u64,
    ) -> Result<(), FitqError> {
        let (f, _) = self.shards.get(shard).ok_or_else(|| FitqError::Format {
            path: self.path.display().to_string(),
            what: format!("invalid shard index {shard}"),
        })?;
        f.read_exact_at(dst, abs_off)
            .map_err(|source| FitqError::Io {
                path: self.path.display().to_string(),
                source,
            })
    }

    /// Read a byte range at absolute file offset `abs_off` in the primary file (v1) into `dst`.
    pub fn read_exact_at(&self, dst: &mut [u8], abs_off: u64) -> Result<(), FitqError> {
        self.file
            .read_exact_at(dst, abs_off)
            .map_err(|source| FitqError::Io {
                path: self.path.display().to_string(),
                source,
            })
    }

    /// Read `s_row` for a `plain8` or `packed` tensor as `Vec<f32>` (handles both FITQ 1.0 `F16`
    /// and FITQ 2.0 `F32` row scales transparently).
    pub fn read_s_row_f32(&self, name: &str) -> Result<Vec<f32>, FitqError> {
        let t = self.tensor(name)?;
        if t.shape.is_empty() {
            return Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!("{name}: empty shape for s_row"),
            });
        }
        let n = t.shape[0] as usize;
        let sb = self.read_part(name, "s_row")?;
        if sb.len() == n * 4 {
            Ok(sb
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        } else if sb.len() == n * 2 {
            Ok(sb
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        } else {
            Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!(
                    "{name}.s_row: unexpected length {} B for N={n} (want {} or {})",
                    sb.len(),
                    n * 2,
                    n * 4
                ),
            })
        }
    }

    /// Verify a tensor's `meta.tensor_sha256` against its part bytes on disk.
    pub fn verify_tensor(&self, name: &str) -> Result<(), FitqError> {
        let t = self.tensor(name)?;
        let Some(want) = &t.sha256 else {
            return Ok(());
        };
        let mut keys: Vec<&String> = t.parts.keys().collect();
        keys.sort();
        let mut h = Sha256::new();
        for pn in keys {
            let b = self.read_part(name, pn)?;
            h.update(&b);
        }
        let got = hex::encode(h.finalize());
        if got != *want {
            return Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!("tensor_sha256[{name}] mismatch (got {got}, want {want})"),
            });
        }
        Ok(())
    }

    /// Exact BF16 byte length of tensor `name` (`prod(shape) * 2`), without reading part data.
    pub fn bf16_byte_len(&self, name: &str) -> Result<u64, FitqError> {
        let t = self.tensor(name)?;
        let elems = t
            .shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| FitqError::Format {
                path: self.path.display().to_string(),
                what: format!("{name}: shape overflow {:?}", t.shape),
            })?;
        elems.checked_mul(2).ok_or_else(|| FitqError::Format {
            path: self.path.display().to_string(),
            what: format!("{name}: bf16 byte length overflow"),
        })
    }

    /// Decode any tensor (`exact`, `int8row`, `plain8`, or `packed`) to contiguous little-endian
    /// `bf16` bytes matching `tensor.shape`.
    ///
    /// Takes zero-allocation fast paths for `exact` BF16 (direct `pread`) and `int8row` (direct
    /// `i8 * fp16 -> bf16` without an intermediate `Vec<f32>`).
    pub fn decode_tensor_bf16(&self, name: &str) -> Result<Vec<u8>, FitqError> {
        let t = self.tensor(name)?;
        match t.kind {
            FitqKind::Exact => {
                if t.block_float.is_some() {
                    let (w, _, _) = self.decode_matrix_f32(name)?;
                    return Ok(f32_slice_to_bf16_bytes(&w));
                }
                let raw = self.read_part(name, "data")?;
                match t.dtype.as_deref().unwrap_or("BF16") {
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
                    dt => {
                        let vals = exact_bytes_to_f32(&raw, dt).map_err(|what| FitqError::Format {
                            path: self.path.display().to_string(),
                            what: format!("{name}: {what}"),
                        })?;
                        Ok(f32_slice_to_bf16_bytes(&vals))
                    }
                }
            }
            FitqKind::Int8Row => {
                if t.shape.len() != 2 {
                    return Err(FitqError::Format {
                        path: self.path.display().to_string(),
                        what: format!("{name}: int8row expects 2D shape, got {:?}", t.shape),
                    });
                }
                let n = t.shape[0] as usize;
                let k = t.shape[1] as usize;
                let u = self.read_part(name, "u8")?;
                let sr = self.read_part(name, "scale")?;
                if u.len() != n * k || sr.len() != n * 2 {
                    return Err(FitqError::Format {
                        path: self.path.display().to_string(),
                        what: format!(
                            "{name}: int8row size mismatch (u8={} scale={} for {n}x{k})",
                            u.len(),
                            sr.len()
                        ),
                    });
                }
                let mut out = vec![0u8; n * k * 2];
                for r in 0..n {
                    let s = f16_to_f32(u16::from_le_bytes([sr[2 * r], sr[2 * r + 1]]));
                    let urow = &u[r * k..(r + 1) * k];
                    let orow = &mut out[r * k * 2..(r + 1) * k * 2];
                    for c in 0..k {
                        let b = f32_to_bf16((f32::from(urow[c]) - 128.0) * s).to_le_bytes();
                        orow[2 * c] = b[0];
                        orow[2 * c + 1] = b[1];
                    }
                }
                Ok(out)
            }
            FitqKind::Plain8 | FitqKind::Packed | FitqKind::PackedRow => {
                let (w, _, _) = self.decode_matrix_f32(name)?;
                Ok(f32_slice_to_bf16_bytes(&w))
            }
            FitqKind::Signs => Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!("{name}: signs tensor cannot be decoded to bf16"),
            }),
        }
    }

    /// Read a `signs` record as `f32` `±1.0` vector of length `n`.
    pub fn read_signs_f32(&self, name: &str) -> Result<Vec<f32>, FitqError> {
        let t = self.tensor(name)?;
        if t.kind != FitqKind::Signs || t.shape.len() != 1 {
            return Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!("{name}: not a 1D signs record"),
            });
        }
        let bits = self.read_part(name, "bits")?;
        Ok(unpack_signs_f32(&bits, t.shape[0] as usize))
    }

    /// Gather rank `rank`'s TP=2 half record for routed expert `(layer, expert)` directly into
    /// `dst` (`record_layout_tqdmix(hidden, inter / 2)` layout, tag 5).
    ///
    /// Pure byte gather — zero trellis decoding or re-encoding — byte-identical to
    /// `tools/pack/fitq_import.py::gather`.
    pub fn gather_tqdmix_half_into(
        &self,
        layer: u32,
        expert: u32,
        rank: u32,
        hidden: u32,
        inter: u32,
        dst: &mut [u8],
    ) -> Result<(), FitqError> {
        self.gather_tqdmix_shard_into(layer, expert, rank, 2, hidden, inter, dst)
    }

    /// Gather rank `rank`'s shard (`tp ∈ {1, 2}`) for routed expert `(layer, expert)` into `dst`
    /// (`record_layout_tqdmix(hidden, inter / tp)` layout, tag 5).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_tqdmix_shard_into(
        &self,
        layer: u32,
        expert: u32,
        rank: u32,
        tp: u32,
        hidden: u32,
        inter: u32,
        dst: &mut [u8],
    ) -> Result<(), FitqError> {
        let ih = inter / tp;
        let (sub, _payload, stride) = record_layout_tqdmix(u64::from(hidden), u64::from(ih));
        if dst.len() < stride as usize {
            return Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!("tqdmix dst {} B < stride {stride} B", dst.len()),
            });
        }
        dst[..stride as usize].fill(0);
        self.gather_tqdmix_with_layout_tp(layer, expert, rank, tp, hidden, inter, &sub, false, dst)
    }

    /// Gather rank `rank`'s shard (`tp ∈ {1, 2}`) for routed expert `(layer, expert)` into `dst`
    /// using an explicit non-compact sub-record table `sub` (e.g., 6-bpw or 8-bpw padded tier).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_tqdmix_padded_into_tp(
        &self,
        layer: u32,
        expert: u32,
        rank: u32,
        tp: u32,
        hidden: u32,
        inter: u32,
        sub: &[(u64, u64); 6],
        dst: &mut [u8],
    ) -> Result<(), FitqError> {
        dst.fill(0);
        self.gather_tqdmix_with_layout_tp(layer, expert, rank, tp, hidden, inter, sub, false, dst)
    }

    /// Resolve `(tqdmix_code_idx, tile_words, unit_bits)` for a routed expert projection:
    /// FITQ 1.0 `t2..t6` (`0..=6`), `plain8` (`7`), or FITQ 2.0 V4 `fq1p75..fq6`
    /// (`fq3p5`/`fq4`/`fq5` alias exact equivalents `3`/`4`/`5`; `fq1p75`/`fq2`/`fq2p5`/
    /// `fq3`/`fq4p5`/`fq5p5`/`fq6` map to `8..=14`).
    fn routed_proj_spec(&self, name: &str) -> Result<(u32, usize, u32), FitqError> {
        let t = self.tensor(name)?;
        match t.kind {
            FitqKind::Packed => {
                let code = t.code.ok_or_else(|| FitqError::Format {
                    path: self.path.display().to_string(),
                    what: format!("{name}: missing code"),
                })?;
                let sp = code.spec();
                let mix_idx = match code {
                    FitqCode::T2 => 0,
                    FitqCode::T2p5 => 1,
                    FitqCode::T3 => 2,
                    FitqCode::T3p5 | FitqCode::Fq3p5 => 3,
                    FitqCode::T4 | FitqCode::Fq4 => 4,
                    FitqCode::T5 | FitqCode::Fq5 => 5,
                    FitqCode::T6 => 6,
                    FitqCode::Fq1p75 => 8,
                    FitqCode::Fq2 => 9,
                    FitqCode::Fq2p5 => 10,
                    FitqCode::Fq3 => 11,
                    FitqCode::Fq4p5 => 12,
                    FitqCode::Fq5p5 => 13,
                    FitqCode::Fq6 => 14,
                    other => {
                        return Err(FitqError::Format {
                            path: self.path.display().to_string(),
                            what: format!(
                                "{name}: routed expert FITQ code {other:?} is not supported by tqdmix"
                            ),
                        });
                    }
                };
                Ok((mix_idx, sp.w, t.unit.unwrap_or(0.0).to_bits()))
            }
            FitqKind::Plain8 => Ok((TQDMIX_CODE_PLAIN8, 64, 1.0f32.to_bits())),
            other => Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!("{name}: unsupported routed expert kind {other:?}"),
            }),
        }
    }

    /// Compact 256-byte-aligned sub-record layout for a single routed expert given tile word counts
    /// `(gu_w_words, dn_w_words)` (`16..=48` for `t2..t6`, `64` for `plain8`).
    #[must_use]
    pub fn compact_tqdmix_layout_words(
        gu_w_words: usize,
        dn_w_words: usize,
        hidden: u64,
        ih: u64,
    ) -> ([(u64, u64); 6], u64) {
        let gu_w = (2 * ih / 16) * (hidden / 16) * (gu_w_words as u64 * 4);
        let gu_s = 2 * ih * 2;
        let meta_off = gu_w + gu_s;
        let meta_len = 32u64;
        let dn_w_off = (meta_off + meta_len).next_multiple_of(256);
        let dn_w = (hidden / 16) * (ih / 16) * (dn_w_words as u64 * 4);
        let dn_s_off = dn_w_off + dn_w;
        let dn_s = hidden * 2;
        let signs_off = dn_s_off + dn_s;
        let signs_len = (2 * ih + hidden + ih) / 8;
        let total = (signs_off + signs_len).next_multiple_of(256);
        let sub = [
            (0, gu_w),
            (gu_w, gu_s),
            (meta_off, meta_len),
            (dn_w_off, dn_w),
            (dn_s_off, dn_s),
            (signs_off, signs_len),
        ];
        (sub, total)
    }

    /// Compact 256-byte-aligned sub-record layout for a single TP=2 routed expert with codes
    /// `(gu_code, dn_code)` (used by `tqd46` / `tqdmix` compact VRAM packing; sets bit 31 in `meta[2]`).
    #[must_use]
    pub fn compact_tqdmix_layout(
        gu_code: FitqCode,
        dn_code: FitqCode,
        hidden: u64,
        ih: u64,
    ) -> ([(u64, u64); 6], u64) {
        Self::compact_tqdmix_layout_words(gu_code.spec().w, dn_code.spec().w, hidden, ih)
    }

    /// Build a compact VRAM packing plan `(vram_offset, sub, rec_bytes)` for every routed expert
    /// `(layer, expert)` and return `(entries, total_bytes)` (TP=2 half records).
    #[allow(clippy::type_complexity)]
    pub fn compact_tqdmix_plan(
        &self,
        layers: u32,
        experts: u32,
        hidden: u32,
        inter: u32,
    ) -> Result<(Vec<(u64, [(u64, u64); 6], u64)>, u64), FitqError> {
        self.compact_tqdmix_plan_tp(layers, experts, hidden, inter, 2)
    }

    /// Build a compact VRAM packing plan for `tp ∈ {1, 2}` (`ih = inter / tp`), covering all
    /// FITQ trellis codes (`t2..t6`) and `plain8` routed experts.
    #[allow(clippy::type_complexity)]
    pub fn compact_tqdmix_plan_tp(
        &self,
        layers: u32,
        experts: u32,
        hidden: u32,
        inter: u32,
        tp: u32,
    ) -> Result<(Vec<(u64, [(u64, u64); 6], u64)>, u64), FitqError> {
        let ih = u64::from(inter / tp);
        let h = u64::from(hidden);
        let mut entries = Vec::with_capacity((layers * experts) as usize);
        let mut cursor = 0u64;
        for l in 0..layers {
            for e in 0..experts {
                let ng = format!("model.language_model.layers.{l}.mlp.experts.{e}.gate_up");
                let nd = format!("model.language_model.layers.{l}.mlp.experts.{e}.down");
                let (_, wg, _) = self.routed_proj_spec(&ng)?;
                let (_, wd, _) = self.routed_proj_spec(&nd)?;
                let (sub, len) = Self::compact_tqdmix_layout_words(wg, wd, h, ih);
                entries.push((cursor, sub, len));
                cursor += len;
            }
        }
        Ok((entries, cursor))
    }

    /// Build a compact VRAM packing plan for EP=2 whole experts (`first_expert..first_expert+local_experts`,
    /// whole `inter` per expert), covering all FITQ 1.0/2.0 trellis codes and `plain8`.
    #[allow(clippy::type_complexity)]
    pub fn compact_tqdmix_plan_ep(
        &self,
        layers: u32,
        first_expert: u32,
        local_experts: u32,
        hidden: u32,
        inter: u32,
    ) -> Result<(Vec<(u64, [(u64, u64); 6], u64)>, u64), FitqError> {
        let ih = u64::from(inter);
        let h = u64::from(hidden);
        let mut entries = Vec::with_capacity((layers * local_experts) as usize);
        let mut cursor = 0u64;
        for l in 0..layers {
            for le in 0..local_experts {
                let e = first_expert + le;
                let ng = format!("model.language_model.layers.{l}.mlp.experts.{e}.gate_up");
                let nd = format!("model.language_model.layers.{l}.mlp.experts.{e}.down");
                let (_, wg, _) = self.routed_proj_spec(&ng)?;
                let (_, wd, _) = self.routed_proj_spec(&nd)?;
                let (sub, len) = Self::compact_tqdmix_layout_words(wg, wd, h, ih);
                entries.push((cursor, sub, len));
                cursor += len;
            }
        }
        Ok((entries, cursor))
    }

    /// Gather rank `rank`'s TP=2 half record into `dst` using a compact per-expert `sub` layout
    /// (sets bit 31 in `meta[2]` so `tqd46` / `tqdmix` derives `dn_soff` from `meta[7]`).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_tqdmix_compact_into(
        &self,
        layer: u32,
        expert: u32,
        rank: u32,
        hidden: u32,
        inter: u32,
        sub: &[(u64, u64); 6],
        dst: &mut [u8],
    ) -> Result<(), FitqError> {
        self.gather_tqdmix_compact_into_tp(layer, expert, rank, 2, hidden, inter, sub, dst)
    }

    /// Gather rank `rank`'s shard (`tp ∈ {1, 2}`) into `dst` using a compact per-expert `sub` layout.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_tqdmix_compact_into_tp(
        &self,
        layer: u32,
        expert: u32,
        rank: u32,
        tp: u32,
        hidden: u32,
        inter: u32,
        sub: &[(u64, u64); 6],
        dst: &mut [u8],
    ) -> Result<(), FitqError> {
        dst.fill(0);
        self.gather_tqdmix_with_layout_tp(layer, expert, rank, tp, hidden, inter, sub, true, dst)
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_tqdmix_with_layout_tp(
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
    ) -> Result<(), FitqError> {
        let ih = inter / tp;

        let ng = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.gate_up");
        let nd = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.down");
        let g = self.tensor(&ng)?;
        let d = self.tensor(&nd)?;
        let (gu_idx, gu_w_words, gu_unit) = self.routed_proj_spec(&ng)?;
        let (dn_idx, dn_w_words, dn_unit) = self.routed_proj_spec(&nd)?;
        // Encode rot_code uniformly (`256 -> 0, 128 -> 1, 512 -> 2`; also allow proportional
        // `inter/2 -> 0, inter/4 -> 1, inter -> 2` for small synthetic test geometries `inter < 512`).
        let rot_code: u32 = if d.rot_in == 256 || (inter < 512 && d.rot_in == inter / 2) {
            0
        } else if d.rot_in == 128 || (inter < 512 && d.rot_in == inter / 4) {
            1
        } else if d.rot_in == 512 || (inter < 512 && d.rot_in == inter) {
            2
        } else {
            return Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!(
                    "{nd}: down rot_in {} unsupported for inter={inter} (supported: 128, 256, 512)",
                    d.rot_in
                ),
            });
        };
        let h_tiles = (hidden / 16) as usize;
        let ih_tiles = (ih / 16) as usize;
        let i_tiles = (inter / 16) as usize;
        let r = rank as usize;

        // 0: gate_up weights (`streams` for packed t2..t6, or tiled `[2*ih/16, h/16] x [16, 16]` u8 for plain8)
        let gu_need = (2 * ih_tiles * h_tiles * gu_w_words * 4) as u64;
        if gu_need > sub[0].1 {
            return Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!(
                    "{ng}: gate_up payload {gu_need} B exceeds sub[0] capacity {} B",
                    sub[0].1
                ),
            });
        }
        let s0 = sub[0].0 as usize;
        if g.kind == FitqKind::Plain8 {
            let u = self.read_part(&ng, "u8")?;
            let hu = hidden as usize;
            let ihu = ih as usize;
            let interu = inter as usize;
            let mut tile_off = s0;
            for seg in 0..2 {
                let row_base = seg * interu + r * ihu;
                for ti in 0..ih_tiles {
                    for tj in 0..h_tiles {
                        for lr in 0..16 {
                            let src = (row_base + ti * 16 + lr) * hu + tj * 16;
                            dst[tile_off + lr * 16..tile_off + lr * 16 + 16]
                                .copy_from_slice(&u[src..src + 16]);
                        }
                        tile_off += 256;
                    }
                }
            }
        } else {
            let (g_sh, g_st_off, g_st_len) = self.part_shard_extent(&ng, "streams")?;
            let tile_bytes = gu_w_words * 4;
            let gu_row_bytes = h_tiles * tile_bytes;
            let half_gu_bytes = ih_tiles * gu_row_bytes;
            if g.tile_order_input_major {
                // FITQ 2.0 streams are [K/16, N/16, W] = [h_tiles, 2*i_tiles, W];
                // transpose to tqdmix's output-major [2*ih_tiles, h_tiles, W].
                thread_local! {
                    static GU_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                let n_tiles_full = 2 * i_tiles;
                GU_SCRATCH.with(|cell| -> Result<(), FitqError> {
                    let mut raw = cell.borrow_mut();
                    let need = g_st_len as usize;
                    if raw.len() < need {
                        raw.resize(need, 0);
                    }
                    self.read_shard_exact_at(g_sh, &mut raw[..need], g_st_off)?;
                    for seg in 0..2 {
                        let tr_base = seg * i_tiles + r * ih_tiles;
                        let dst_seg = seg * ih_tiles;
                        for tc in 0..h_tiles {
                            let col_base = tc * n_tiles_full;
                            for tr_loc in 0..ih_tiles {
                                let src_a = (col_base + tr_base + tr_loc) * tile_bytes;
                                let dst_a = s0 + ((dst_seg + tr_loc) * h_tiles + tc) * tile_bytes;
                                dst[dst_a..dst_a + tile_bytes]
                                    .copy_from_slice(&raw[src_a..src_a + tile_bytes]);
                            }
                        }
                    }
                    Ok(())
                })?;
            } else if tp == 1 {
                self.read_shard_exact_at(g_sh, &mut dst[s0..s0 + g_st_len as usize], g_st_off)?;
            } else {
                self.read_shard_exact_at(
                    g_sh,
                    &mut dst[s0..s0 + half_gu_bytes],
                    g_st_off + (ih_tiles * r * gu_row_bytes) as u64,
                )?;
                self.read_shard_exact_at(
                    g_sh,
                    &mut dst[s0 + half_gu_bytes..s0 + 2 * half_gu_bytes],
                    g_st_off + ((i_tiles + ih_tiles * r) * gu_row_bytes) as u64,
                )?;
            }
        }

        // 1: gate_up.s_row
        let (g_sr_sh, g_sr_off, g_sr_len) = self.part_shard_extent(&ng, "s_row")?;
        let ih_s_bytes = (ih as usize) * 2;
        let s1 = sub[1].0 as usize;
        if tp == 1 {
            self.read_shard_exact_at(g_sr_sh, &mut dst[s1..s1 + g_sr_len as usize], g_sr_off)?;
        } else {
            self.read_shard_exact_at(
                g_sr_sh,
                &mut dst[s1..s1 + ih_s_bytes],
                g_sr_off + (ih as usize * r * 2) as u64,
            )?;
            self.read_shard_exact_at(
                g_sr_sh,
                &mut dst[s1 + ih_s_bytes..s1 + 2 * ih_s_bytes],
                g_sr_off + ((inter as usize + ih as usize * r) * 2) as u64,
            )?;
        }

        // 2: meta — <8I: layer, expert, rank_flags, codes, gu_unit_bits, dn_unit_bits, Wg, Wd
        // bits 16..23 of `codes` carry `rot_code` (0 = 256, 1 = 128, 2 = 512).
        // bit 31 of `rank_flags`: compact layout; bit 30: padded 8-bpw layout (sub[3].1 == H * IH).
        let padded_8bpw = !compact && sub[3].1 == u64::from(hidden) * u64::from(ih);
        let rank_flags = rank
            | if compact { 0x8000_0000 } else { 0 }
            | if padded_8bpw { 0x4000_0000 } else { 0 };
        let codes = gu_idx | (dn_idx << 8) | (rot_code << 16) | (TQDMIX_CODES_TAG << 24);
        let meta_words: [u32; 8] = [
            layer,
            expert,
            rank_flags,
            codes,
            gu_unit,
            dn_unit,
            gu_w_words as u32,
            dn_w_words as u32,
        ];
        let s2 = sub[2].0 as usize;
        for (i, w) in meta_words.iter().enumerate() {
            dst[s2 + 4 * i..s2 + 4 * (i + 1)].copy_from_slice(&w.to_le_bytes());
        }

        // 3: down weights (`streams` for packed t2..t6, or tiled `[h/16, ih/16] x [16, 16]` u8 for plain8)
        let dn_need = (h_tiles * ih_tiles * dn_w_words * 4) as u64;
        if dn_need > sub[3].1 {
            return Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!(
                    "{nd}: down payload {dn_need} B exceeds sub[3] capacity {} B",
                    sub[3].1
                ),
            });
        }
        let s3 = sub[3].0 as usize;
        if d.kind == FitqKind::Plain8 {
            let u = self.read_part(&nd, "u8")?;
            let interu = inter as usize;
            let col_base = r * (ih as usize);
            let mut tile_off = s3;
            for ti in 0..h_tiles {
                for tj in 0..ih_tiles {
                    for lr in 0..16 {
                        let src = (ti * 16 + lr) * interu + col_base + tj * 16;
                        dst[tile_off + lr * 16..tile_off + lr * 16 + 16]
                            .copy_from_slice(&u[src..src + 16]);
                    }
                    tile_off += 256;
                }
            }
        } else {
            let (d_sh, d_st_off, d_st_len) = self.part_shard_extent(&nd, "streams")?;
            let tile_bytes = dn_w_words * 4;
            if d.tile_order_input_major {
                // FITQ 2.0 streams are [K/16, N/16, W] = [i_tiles, h_tiles, W];
                // transpose to tqdmix's output-major [h_tiles, ih_tiles, W].
                thread_local! {
                    static DN_SCRATCH_V2: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                let tc_base = r * ih_tiles;
                DN_SCRATCH_V2.with(|cell| -> Result<(), FitqError> {
                    let mut dn_all = cell.borrow_mut();
                    let need = d_st_len as usize;
                    if dn_all.len() < need {
                        dn_all.resize(need, 0);
                    }
                    self.read_shard_exact_at(d_sh, &mut dn_all[..need], d_st_off)?;
                    for tc_loc in 0..ih_tiles {
                        let col_base = (tc_base + tc_loc) * h_tiles;
                        for tr in 0..h_tiles {
                            let src_a = (col_base + tr) * tile_bytes;
                            let dst_a = s3 + (tr * ih_tiles + tc_loc) * tile_bytes;
                            dst[dst_a..dst_a + tile_bytes]
                                .copy_from_slice(&dn_all[src_a..src_a + tile_bytes]);
                        }
                    }
                    Ok(())
                })?;
            } else if tp == 1 {
                self.read_shard_exact_at(d_sh, &mut dst[s3..s3 + d_st_len as usize], d_st_off)?;
            } else {
                thread_local! {
                    static DN_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                let dn_full_row = i_tiles * tile_bytes;
                let dn_half_row = ih_tiles * tile_bytes;
                let dn_col_off = ih_tiles * r * tile_bytes;
                DN_SCRATCH.with(|cell| -> Result<(), FitqError> {
                    let mut dn_all = cell.borrow_mut();
                    let need = d_st_len as usize;
                    if dn_all.len() < need {
                        dn_all.resize(need, 0);
                    }
                    self.read_shard_exact_at(d_sh, &mut dn_all[..need], d_st_off)?;
                    for tr in 0..h_tiles {
                        let src_a = tr * dn_full_row + dn_col_off;
                        let dst_a = s3 + tr * dn_half_row;
                        dst[dst_a..dst_a + dn_half_row]
                            .copy_from_slice(&dn_all[src_a..src_a + dn_half_row]);
                    }
                    Ok(())
                })?;
            }
        }

        // 4: down.s_row — whole [hidden] fp16
        let (d_sr_sh, d_sr_off, d_sr_len) = self.part_shard_extent(&nd, "s_row")?;
        let s4 = sub[4].0 as usize;
        self.read_shard_exact_at(d_sr_sh, &mut dst[s4..s4 + d_sr_len as usize], d_sr_off)?;

        // 5: signs — gate_up.out_signs + down.out_signs + down.sign_in.bits
        let mut s5 = sub[5].0 as usize;
        let (go_sh, go_off, go_len) = self.part_shard_extent(&ng, "out_signs")?;
        self.read_shard_exact_at(go_sh, &mut dst[s5..s5 + go_len as usize], go_off)?;
        s5 += go_len as usize;
        let (do_sh, do_off, do_len) = self.part_shard_extent(&nd, "out_signs")?;
        self.read_shard_exact_at(do_sh, &mut dst[s5..s5 + do_len as usize], do_off)?;
        s5 += do_len as usize;
        let dn_si = d.sign_in.as_deref().ok_or_else(|| FitqError::Format {
            path: self.path.display().to_string(),
            what: format!("{nd}: missing sign_in"),
        })?;
        let (ds_sh, ds_off, ds_len) = self.part_shard_extent(dn_si, "bits")?;
        self.read_shard_exact_at(ds_sh, &mut dst[s5..s5 + ds_len as usize], ds_off)?;

        Ok(())
    }

    /// Return the routed expert `down` projection's `rot_in` block size if this container holds
    /// Qwen 4 MoE routed experts (checking layer 0 expert 0).
    #[must_use]
    pub fn routed_down_rot_in(&self) -> Option<u32> {
        self.tensors
            .get("model.language_model.layers.0.mlp.experts.0.down")
            .map(|t| t.rot_in)
    }

    /// Return `true` if any routed expert tensor (`*.mlp.experts.*.{gate_up,down}`) uses `plain8`
    /// (8.0 bpw), which requires either compact VRAM packing or an 8-bpw padded tier stride.
    #[must_use]
    pub fn routed_has_plain8(&self) -> bool {
        self.tensors.iter().any(|(name, t)| {
            name.contains(".mlp.experts.")
                && (name.ends_with(".gate_up") || name.ends_with(".down"))
                && t.kind == FitqKind::Plain8
        })
    }

    /// Release clean boot-only weight pages of this `.fitq` container from the OS page cache
    /// (`POSIX_FADV_DONTNEED`) while preserving all resident PLE shard ranges (`*.ngram_embedding.*`),
    /// returning ~18–26 GiB of host RAM headroom so Linux reclaim does not evict PLE pages.
    /// Returns the total non-PLE bytes advised.
    pub fn drop_non_ple_page_cache(&self) -> u64 {
        const PAGE: u64 = 4096;
        let mut keep_by_shard: Vec<Vec<(u64, u64)>> = vec![Vec::new(); self.shards.len()];
        for (name, t) in &self.tensors {
            if !name.contains(".ngram_embedding.") {
                continue;
            }
            let Some((_, slen)) = self.shards.get(t.shard) else {
                continue;
            };
            for part in ["streams", "u8"] {
                if let Some(&(off, len)) = t.parts.get(part) {
                    if len > 0 {
                        let lo = (self.base + off) & !(PAGE - 1);
                        let hi = (self.base + off + len)
                            .next_multiple_of(PAGE)
                            .min(*slen);
                        if hi > lo {
                            keep_by_shard[t.shard].push((lo, hi));
                        }
                    }
                }
            }
        }
        let mut dropped = 0u64;
        for (si, (file, slen)) in self.shards.iter().enumerate() {
            let keep = &mut keep_by_shard[si];
            keep.sort_unstable();
            let mut merged: Vec<(u64, u64)> = Vec::with_capacity(keep.len());
            for &(lo, hi) in keep.iter() {
                if let Some(last) = merged.last_mut() {
                    if lo <= last.1 {
                        last.1 = last.1.max(hi);
                        continue;
                    }
                }
                merged.push((lo, hi));
            }
            let mut cur = 0u64;
            for (lo, hi) in merged {
                if lo > cur {
                    let n = lo - cur;
                    crate::dio::fadvise_dontneed_range(file, cur, n);
                    dropped += n;
                }
                cur = cur.max(hi);
            }
            if *slen > cur {
                let n = *slen - cur;
                crate::dio::fadvise_dontneed_range(file, cur, n);
                dropped += n;
            }
        }
        dropped
    }

    /// Return `true` if every routed expert weight tensor (`*.mlp.experts.*.{gate_up,down}`,
    /// excluding auxiliary `signs` tensors such as `L0.in.mlp.experts.0.down`) in this container
    /// uses only `{t4, t6}` packed codes (enabling the specialized `tqd46` / `tqd46_back` kernels).
    #[must_use]
    pub fn routed_codes_subset_t46(&self) -> bool {
        let mut count = 0usize;
        for (name, t) in &self.tensors {
            if t.kind != FitqKind::Signs
                && name.contains(".mlp.experts.")
                && (name.ends_with(".gate_up") || name.ends_with(".down"))
            {
                count += 1;
                if t.kind != FitqKind::Packed || !matches!(t.code, Some(FitqCode::T4 | FitqCode::T6))
                {
                    return false;
                }
            }
        }
        count > 0
    }

    /// Gather `[layers][hidden/32]` u32 `experts.tqs` gate_up input sign bits directly from `.fitq`.
    pub fn gather_tqs(&self, layers: u32, hidden: u32) -> Result<Vec<u8>, FitqError> {
        let per_layer = (hidden / 8) as usize;
        let mut out = vec![0u8; layers as usize * per_layer];
        for l in 0..layers {
            let gu_name = format!("model.language_model.layers.{l}.mlp.experts.0.gate_up");
            let nm = self
                .tensors
                .get(&gu_name)
                .and_then(|t| t.sign_in.as_deref())
                .map(str::to_string)
                .unwrap_or_else(|| format!("L{l}.in.mlp.experts.gate_up"));
            let b = self.read_part(&nm, "bits")?;
            if b.len() != per_layer {
                return Err(FitqError::Format {
                    path: self.path.display().to_string(),
                    what: format!("{nm}.bits: {} B != {per_layer}", b.len()),
                });
            }
            out[l as usize * per_layer..(l as usize + 1) * per_layer].copy_from_slice(&b);
        }
        Ok(out)
    }

    /// Decode any 2D tensor (`exact` BF16/F32/F16, `int8row`, `plain8`, or `packed`) into
    /// row-major `f32` `[N, K]` in the original (unrotated) basis (`FORMAT.md §7.4`).
    pub fn decode_matrix_f32(&self, name: &str) -> Result<(Vec<f32>, usize, usize), FitqError> {
        let t = self.tensor(name)?;
        if t.shape.len() != 2 {
            return Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!("{name}: expected 2D shape, got {:?}", t.shape),
            });
        }
        let n = t.shape[0] as usize;
        let k = t.shape[1] as usize;
        match t.kind {
            FitqKind::Exact => {
                let raw = self.read_part(name, "data")?;
                if let Some(bf) = &t.block_float {
                    let st = self.tensor(&bf.scale)?;
                    let sraw = self.read_part(&bf.scale, "data")?;
                    let dt = t.dtype.as_deref().unwrap_or("U8");
                    let sdt = st.dtype.as_deref().unwrap_or("U8");
                    let (out, out_k) =
                        exact_block_float_to_f32(bf, dt, &raw, n, k, sdt, &sraw).map_err(
                            |what| FitqError::Format {
                                path: self.path.display().to_string(),
                                what: format!("{name}: {what}"),
                            },
                        )?;
                    return Ok((out, n, out_k));
                }
                let out = exact_bytes_to_f32(&raw, t.dtype.as_deref().unwrap_or("BF16")).map_err(
                    |what| FitqError::Format {
                        path: self.path.display().to_string(),
                        what: format!("{name}: {what}"),
                    },
                )?;
                Ok((out, n, k))
            }
            FitqKind::Int8Row => {
                let u = self.read_part(name, "u8")?;
                let sb = self.read_part(name, "scale")?;
                let mut out = vec![0f32; n * k];
                for r in 0..n {
                    let s = f16_to_f32(u16::from_le_bytes([sb[2 * r], sb[2 * r + 1]]));
                    let u_row = &u[r * k..(r + 1) * k];
                    let o_row = &mut out[r * k..(r + 1) * k];
                    for c in 0..k {
                        o_row[c] = (f32::from(u_row[c]) - 128.0) * s;
                    }
                }
                Ok((out, n, k))
            }
            FitqKind::Plain8 => {
                let u = self.read_part(name, "u8")?;
                let s_row = self.read_s_row_f32(name)?;
                let mut w = vec![0f32; n * k];
                for r in 0..n {
                    let s = s_row[r];
                    let u_row = &u[r * k..(r + 1) * k];
                    let w_row = &mut w[r * k..(r + 1) * k];
                    for c in 0..k {
                        w_row[c] = (f32::from(u_row[c]) - 128.0) * s;
                    }
                }
                self.unrotate_matrix_f32(name, t, &mut w, n, k)?;
                Ok((w, n, k))
            }
            FitqKind::Packed => {
                let code = t.code.ok_or_else(|| FitqError::Format {
                    path: self.path.display().to_string(),
                    what: format!("{name}: missing code"),
                })?;
                let unit = t.unit.ok_or_else(|| FitqError::Format {
                    path: self.path.display().to_string(),
                    what: format!("{name}: missing unit"),
                })?;
                let streams = self.read_part(name, "streams")?;
                let s_row = self.read_s_row_f32(name)?;
                let mut w = decode_packed_rotated_f32_order(
                    code,
                    unit,
                    &streams,
                    &s_row,
                    n,
                    k,
                    t.tile_order_input_major,
                );
                self.unrotate_matrix_f32(name, t, &mut w, n, k)?;
                Ok((w, n, k))
            }
            FitqKind::PackedRow => {
                let code = t.code.ok_or_else(|| FitqError::Format {
                    path: self.path.display().to_string(),
                    what: format!("{name}: missing code"),
                })?;
                let unit = t.unit.ok_or_else(|| FitqError::Format {
                    path: self.path.display().to_string(),
                    what: format!("{name}: missing unit"),
                })?;
                if k == 0 || k % 32 != 0 {
                    return Err(FitqError::Format {
                        path: self.path.display().to_string(),
                        what: format!(
                            "{name}: packedrow row_dim {k} must be a positive multiple of 32"
                        ),
                    });
                }
                let rb = packedrow_row_bytes(code, k);
                let streams = self.read_part(name, "streams")?;
                let sb = self.read_part(name, "scale")?;
                if streams.len() != n * rb || sb.len() != n * 2 {
                    return Err(FitqError::Format {
                        path: self.path.display().to_string(),
                        what: format!(
                            "{name}: packedrow size mismatch (streams={} scale={} for {n}x{k} rb={rb})",
                            streams.len(),
                            sb.len()
                        ),
                    });
                }
                let mut out = vec![0f32; n * k];
                for r in 0..n {
                    let s16 = u16::from_le_bytes([sb[2 * r], sb[2 * r + 1]]);
                    decode_packedrow_f32(
                        code,
                        unit,
                        &streams[r * rb..(r + 1) * rb],
                        s16,
                        &mut out[r * k..(r + 1) * k],
                    );
                }
                Ok((out, n, k))
            }
            _ => Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!("{name}: unsupported matrix kind {:?}", t.kind),
            }),
        }
    }

    fn unrotate_matrix_f32(
        &self,
        name: &str,
        t: &FitqTensor,
        w: &mut [f32],
        n: usize,
        k: usize,
    ) -> Result<(), FitqError> {
        // W = diag(s_out) * H_{rot_out} * W_tilde * H_{rot_in} * diag(s_in)
        if t.rot_out > 1 {
            let out_bits = self.read_part(name, "out_signs")?;
            let out_sg = unpack_signs_f32(&out_bits, n);
            fwht_cols_f32(w, n, k, t.rot_out as usize);
            for r in 0..n {
                let s = out_sg[r];
                for c in 0..k {
                    w[r * k + c] *= s;
                }
            }
        }
        if t.rot_in > 1 {
            let si_name = t.sign_in.as_deref().ok_or_else(|| FitqError::Format {
                path: self.path.display().to_string(),
                what: format!("{name}: rot_in={} without sign_in", t.rot_in),
            })?;
            let in_sg = self.read_signs_f32(si_name)?;
            fwht_rows_f32(w, n, k, t.rot_in as usize);
            for r in 0..n {
                let row = &mut w[r * k..(r + 1) * k];
                for c in 0..k {
                    row[c] *= in_sg[c];
                }
            }
        }
        Ok(())
    }

    /// Read a 2D weight tensor aligned to Saber's rotated int8 trunk contract
    /// `(rot_in = hk, rot_out = 1, sign_in = target_sg)`.
    ///
    /// Returns `(q_i8_rowmajor [N*K], s_row_f32 [N], signs_f32 [K], zero_requant: bool)`.
    /// When the container tensor is `plain8` with `rot_out == 1`, `rot_in == hk`, and matching
    /// input signs, **zero decoding and zero re-quantization** occurs (`q = u ^ 0x80`).
    #[allow(clippy::type_complexity)]
    pub fn read_trunk_i8_aligned(
        &self,
        name: &str,
        target_sg: Option<&[f32]>,
        hk: u32,
    ) -> Result<(Vec<u8>, Vec<f32>, Vec<f32>, bool), FitqError> {
        let t = self.tensor(name)?;
        if t.shape.len() != 2 {
            return Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!("{name}: expected 2D shape"),
            });
        }
        let n = t.shape[0] as usize;
        let k = t.shape[1] as usize;

        // Fast zero-requant path for profile-aligned plain8 tensors (`FORMAT.md §9.2`).
        if t.kind == FitqKind::Plain8 && t.rot_out == 1 && t.rot_in == hk {
            let sg = match &t.sign_in {
                Some(si) => self.read_signs_f32(si)?,
                None => vec![1.0f32; k],
            };
            if target_sg.is_none_or(|tsg| tsg == sg.as_slice()) {
                let mut u = self.read_part(name, "u8")?;
                for b in &mut u {
                    *b ^= 0x80;
                }
                let s = self.read_s_row_f32(name)?;
                return Ok((u, s, sg, true));
            }
        }

        // The large Plain8 vocabulary head has no cross-row rotation.
        // Reuse its input bytes for the output instead of materializing a
        // multi-GiB f32 matrix. Keep small, already layer-parallel jobs serial.
        if let Some(si) = t.sign_in.as_deref().filter(|_| {
            t.kind == FitqKind::Plain8
                && t.rot_out == 1
                && t.rot_in > 1
                && t.role == "head"
                && n >= 4096
                && k > 0
        }) {
            let src = self.read_signs_f32(si)?;
            let sg = target_sg.unwrap_or(&src);
            let mut q = self.read_part(name, "u8")?;
            let sr_f32 = self.read_s_row_f32(name)?;
            if src.len() != k
                || sg.len() != k
                || n.checked_mul(k) != Some(q.len())
                || sr_f32.len() != n
            {
                return Err(FitqError::Format {
                    path: self.path.display().to_string(),
                    what: format!("{name}: inconsistent head dimensions"),
                });
            }
            let mut scales = vec![0.0; n];
            let workers = std::thread::available_parallelism().map_or(1, |v| v.get().min(8));
            let rows = n.div_ceil(workers);
            let signs = src.as_slice();
            std::thread::scope(|scope| {
                for ((bytes, input), output) in q
                    .chunks_mut(rows * k)
                    .zip(sr_f32.chunks(rows))
                    .zip(scales.chunks_mut(rows))
                {
                    scope.spawn(move || {
                        let mut row = vec![0.0; k];
                        for ((dst, &s), out) in bytes
                            .chunks_exact_mut(k)
                            .zip(input.iter())
                            .zip(output)
                        {
                            for c in 0..k {
                                row[c] = (f32::from(dst[c]) - 128.0) * s;
                            }
                            fwht_rows_f32(&mut row, 1, k, t.rot_in as usize);
                            for c in 0..k {
                                row[c] = (row[c] * signs[c]) * sg[c];
                            }
                            fwht_rows_f32(&mut row, 1, k, hk as usize);
                            *out = quantize_trunk_row(&row, dst);
                        }
                    });
                }
            });
            return Ok((q, scales, sg.to_vec(), false));
        }

        // Universal fallback: reconstruct original basis, align to `(sg, hk, rot_out=1)`,
        // and row-quantize to int8 (`s = f16(amax / 127)`).
        let (mut w, _, _) = self.decode_matrix_f32(name)?;
        let sg = match target_sg {
            Some(tsg) => tsg.to_vec(),
            None => match &t.sign_in {
                Some(si) => self.read_signs_f32(si)?,
                None => vec![1.0f32; k],
            },
        };
        // Rotate input: W_rot = H_{hk}(W * diag(sg))
        for r in 0..n {
            let row = &mut w[r * k..(r + 1) * k];
            for c in 0..k {
                row[c] *= sg[c];
            }
        }
        if hk > 1 {
            fwht_rows_f32(&mut w, n, k, hk as usize);
        }
        let mut qi = vec![0u8; n * k];
        let mut s_out = vec![0f32; n];
        for r in 0..n {
            let row = &w[r * k..(r + 1) * k];
            s_out[r] = quantize_trunk_row(row, &mut qi[r * k..(r + 1) * k]);
        }
        Ok((qi, s_out, sg, false))
    }

    /// Build rank `rank`'s MACaQ int4 tag-3 shared-expert half record directly in memory from
    /// `.fitq`'s `shared_expert.{gate,up,down}_proj.weight` (using `tsh = 1.0`, `t_dn = 1.0`,
    /// Hadamard-32, Layout-17 int4 packing) — eliminating `experts.shq.xtier` and `experts.tsh`.
    #[allow(clippy::type_complexity)]
    pub fn build_macaq_shq_half(
        &self,
        layer: u32,
        rank: u32,
        hidden: u32,
        inter: u32,
        experts: u32,
    ) -> Result<(Vec<u8>, [(u64, u64); 6]), FitqError> {
        self.build_macaq_shq_shard(layer, rank, 2, hidden, inter, experts)
    }

    /// Build rank `rank`'s MACaQ int4 tag-3 shared-expert shard (`tp ∈ {1, 2}`, `ih = inter / tp`)
    /// directly in memory from `.fitq`'s `shared_expert.{gate,up,down}_proj.weight`.
    #[allow(clippy::type_complexity)]
    pub fn build_macaq_shq_shard(
        &self,
        layer: u32,
        rank: u32,
        tp: u32,
        hidden: u32,
        inter: u32,
        experts: u32,
    ) -> Result<(Vec<u8>, [(u64, u64); 6]), FitqError> {
        let ih = (inter / tp) as usize;
        let h = hidden as usize;
        let r = rank as usize;
        let (sub, _payload, stride) = record_layout_macaq(u64::from(hidden), u64::from(inter / tp));

        let pre = format!("model.language_model.layers.{layer}.mlp.shared_expert");
        let (gate, gn, gk) = self.decode_matrix_f32(&format!("{pre}.gate_proj.weight"))?;
        let (up, un, uk) = self.decode_matrix_f32(&format!("{pre}.up_proj.weight"))?;
        let (down, dn, dk) = self.decode_matrix_f32(&format!("{pre}.down_proj.weight"))?;
        if gn != inter as usize
            || un != inter as usize
            || gk != h
            || uk != h
            || dn != h
            || dk != inter as usize
        {
            return Err(FitqError::Format {
                path: self.path.display().to_string(),
                what: format!(
                    "L{layer} shared_expert shapes mismatch ({gn}x{gk}, {un}x{uk}, {dn}x{dk})"
                ),
            });
        }

        // gate_up half: rows gate[r*ih .. +ih] ++ up[r*ih .. +ih] -> [2*ih, h]
        let mut gu = Vec::with_capacity(2 * ih * h);
        gu.extend_from_slice(&gate[r * ih * h..(r + 1) * ih * h]);
        gu.extend_from_slice(&up[r * ih * h..(r + 1) * ih * h]);
        let (gu_packed, gu_scales) = macaq_quantize_had32_l17(&mut gu, 2 * ih, h);

        // down: whole-row Hadamard-32 scales across all `inter` columns (both ranks share down.s),
        // then slice columns [r*ih .. +ih] for this rank's Layout-17 codes!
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
        // 0: gate_up.wi4
        let s0 = sub[0].0 as usize;
        rec[s0..s0 + gu_packed.len()].copy_from_slice(&gu_packed);
        // 1: gate_up.wi4s
        let s1 = sub[1].0 as usize;
        for (i, &v) in gu_scales.iter().enumerate() {
            rec[s1 + 4 * i..s1 + 4 * (i + 1)].copy_from_slice(&v.to_le_bytes());
        }
        // 2: meta (layer, expert=experts, part=rank, 0x4D33_0404)
        let s2 = sub[2].0 as usize;
        let meta = [layer, experts, rank, MACAQ_SHQ_META_MAGIC];
        for (i, &w) in meta.iter().enumerate() {
            rec[s2 + 4 * i..s2 + 4 * (i + 1)].copy_from_slice(&w.to_le_bytes());
        }
        // 3: down.wi4
        let s3 = sub[3].0 as usize;
        rec[s3..s3 + dn_packed.len()].copy_from_slice(&dn_packed);
        // 4: down.wi4s
        let s4 = sub[4].0 as usize;
        for (i, &v) in dn_scales.iter().enumerate() {
            rec[s4 + 4 * i..s4 + 4 * (i + 1)].copy_from_slice(&v.to_le_bytes());
        }
        // 5: down.t = ones(ih)
        let s5 = sub[5].0 as usize;
        let one = 1.0f32.to_le_bytes();
        for i in 0..ih {
            rec[s5 + 4 * i..s5 + 4 * (i + 1)].copy_from_slice(&one);
        }

        Ok((rec, sub))
    }
}

// ================================================================================================
// Trellis decode (`FORMAT.md §6.1–6.7`, all 7 codes)
// ================================================================================================

const SY_K: [u32; 4] = [0x229C_08B7, 0x1721_C301, 0x1CBE_79B1, 0xEF93_FDED];
const SY_M: u32 = 0x8787_8787;
const SP_K0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
const SP_K1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

/// Extract an `l`-bit window (oldest bit MSB) ending just before bit `(t + 1) * ks (mod b_bits)`
/// from a big-endian bit-stream of `u32` words (`FORMAT.md §6.2`).
#[inline]
fn extract_window(words: &[u32], b_bits: usize, l: usize, ks: usize, t: usize) -> u32 {
    let end = (t + 1) * ks;
    let start = (end + b_bits - l) % b_bits;
    let mask = if l == 32 { u32::MAX } else { (1u32 << l) - 1 };
    if start + l <= b_bits {
        let wi = start >> 5;
        let bi = start & 31;
        let hi = u64::from(words[wi]);
        let lo = if bi + l > 32 {
            u64::from(words[wi + 1])
        } else {
            0
        };
        return ((((hi << 32) | lo) >> (64 - bi - l)) as u32) & mask;
    }
    if b_bits.is_multiple_of(32) {
        let wc = b_bits >> 5;
        let wi = start >> 5;
        let bi = start & 31;
        let hi = u64::from(words[wi]);
        let lo = u64::from(words[(wi + 1) % wc]);
        return ((((hi << 32) | lo) >> (64 - bi - l)) as u32) & mask;
    }
    let mut acc = 0u32;
    for j in 0..l {
        let idx = (start + j) % b_bits;
        let bit = (words[idx >> 5] >> (31 - (idx & 31))) & 1;
        acc = (acc << 1) | bit;
    }
    acc
}

/// Extract planar fine word `f_t` (4 byte lanes) for step `t` (`FORMAT.md 1.0 §6.3`, `2.0 §3`).
#[inline]
fn extract_fine(wf: &[u32], fine: usize, t: usize) -> u32 {
    match fine {
        1 => (wf[t >> 3] >> (t & 7)) & 0x0101_0101,
        2 => (wf[t >> 2] >> (2 * (t & 3))) & 0x0303_0303,
        4 => (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F_0F0F,
        3 => {
            let g = t >> 3;
            let u0 = wf[3 * g];
            let u1 = wf[3 * g + 1];
            let u2 = wf[3 * g + 2];
            let m7 = 0x0707_0707u32;
            match t & 7 {
                0 => u0 & m7,
                1 => (u0 >> 3) & m7,
                2 => u1 & m7,
                3 => (u1 >> 3) & m7,
                4 => u2 & m7,
                5 => (u2 >> 3) & m7,
                6 => ((u0 >> 6) & 0x0303_0303) | ((u1 >> 4) & 0x0404_0404),
                _ => ((u1 >> 7) & 0x0101_0101) | ((u2 >> 5) & 0x0606_0606),
            }
        }
        _ => 0,
    }
}

/// Return `(total_words, coarse_words)` (`u32` count; `coarse_words == 0` for FITQ 1.0 monolithic
/// `SyAv`, `wc` otherwise) for a trellis ring of `nvals` values (`nvals > 0`, `nvals % 32 == 0`,
/// `nvals <= 256`; `FORMAT.md 1.0 §5.6, §6.1, §6.3`, `2.0 §3`).
#[must_use]
pub const fn ring_words(code: FitqCode, nvals: usize) -> (usize, usize) {
    let sp = code.spec();
    let ns = nvals / sp.v;
    let wc = (ns * sp.ks).div_ceil(32);
    if sp.fam == 0 {
        (wc, 0)
    } else {
        let wf = match sp.fine {
            0 => 0,
            1 => ns.div_ceil(8),
            2 => ns / 4,
            3 => (3 * ns).div_ceil(8),
            4 => ns / 2,
            _ => 0,
        };
        (wc + wf, wc)
    }
}

/// Exact byte length of one `packedrow` row of `row_dim` elements (`row_dim % 32 == 0`;
/// `FORMAT.md §5.6`).
#[must_use]
pub const fn packedrow_row_bytes(code: FitqCode, row_dim: usize) -> usize {
    let sp = code.spec();
    let tail = row_dim % 256;
    let tail_w = if tail != 0 {
        ring_words(code, tail).0
    } else {
        0
    };
    ((row_dim / 256) * sp.w + tail_w) * 4
}

/// Decode one trellis ring of `out.len()` values (`32..=256`, multiple of 32) from `words`
/// (`ring_words(code, out.len()).0` `u32` words) into `out` (all 7 FITQ 1.0 + 15 FITQ 2.0 codes).
pub fn decode_ring_n(code: FitqCode, words: &[u32], out: &mut [u8]) {
    let sp = code.spec();
    let ns = out.len() / sp.v;
    let (_, wc) = ring_words(code, out.len());
    let b_bits = ns * sp.ks;
    if sp.fam == 0 {
        for t in 0..ns {
            let x = extract_window(words, b_bits, sp.l, sp.ks, t);
            let r1 = x.wrapping_mul(SY_K[t & 3]);
            let r = (r1 & SY_M).wrapping_mul(0x11).wrapping_add(r1);
            let b = r.to_le_bytes();
            out[4 * t..4 * t + 4].copy_from_slice(&b);
        }
        return;
    }
    let wf = &words[wc..];
    let nq = sp.v / 4;
    let m = 0x0F0F_0F0Fu32;
    for t in 0..ns {
        let x = extract_window(&words[..wc], b_bits, sp.l, sp.ks, t);
        let a = x.wrapping_mul(SP_K0[t & 3]);
        let b_ = x.wrapping_mul(SP_K1[t & 3]);
        let f = if sp.fine > 0 {
            extract_fine(wf, sp.fine, t)
        } else {
            0
        };
        let step_base = t * sp.v;
        for qi in 0..nq {
            let cc = match sp.fam {
                // Q2 (V=4 or V=8)
                1 => {
                    let src = if qi == 0 { a } else { b_ };
                    (src & m).wrapping_add((src >> 4) & m)
                }
                // Q3 (V=4)
                2 => (a & m)
                    .wrapping_add((a >> 4) & m)
                    .wrapping_add(b_ & m),
                // Q4 (V=4, fq6)
                3 => (a & m)
                    .wrapping_add((a >> 4) & m)
                    .wrapping_add(b_ & m)
                    .wrapping_add((b_ >> 4) & m),
                // V16_LIN (V=16, fq0p5)
                4 => (a >> (2 * qi)) & 0x0303_0303,
                // V16_TERN (V=16, fq0p75)
                5 => {
                    let s = a.wrapping_sub((a >> 1) & 0x5555_5555);
                    (s >> (2 * qi)) & 0x0303_0303
                }
                // U4_V8 (V=8, fq1)
                6 => {
                    if qi == 0 {
                        a & m
                    } else {
                        (a >> 4) & m
                    }
                }
                _ => 0,
            };
            let r = if sp.fine > 0 {
                sp.sc
                    .wrapping_mul(cc)
                    .wrapping_add(sp.delta.wrapping_mul(f))
            } else {
                cc
            };
            let bytes = r.to_le_bytes();
            let dst = step_base + 4 * qi;
            out[dst..dst + 4].copy_from_slice(&bytes);
        }
    }
}

/// Decode one 256-value trellis ring (`spec.w` `u32` words) into 256 `u8` quantized values
/// (`FORMAT.md §6.2–6.3`).
pub fn decode_ring_256(code: FitqCode, words: &[u32], out: &mut [u8; 256]) {
    decode_ring_n(code, words, out);
}

/// Decode one `packedrow` row (`row_bytes` = `packedrow_row_bytes(code, dst_f32.len())`,
/// `scale_f16` = fp16 row scale bits) directly into `f32` (`FORMAT.md §5.6, §6.7`).
pub fn decode_packedrow_f32(
    code: FitqCode,
    unit: f32,
    row_bytes: &[u8],
    scale_f16: u16,
    dst_f32: &mut [f32],
) {
    let sp = code.spec();
    let centre = sp.c256 as f32 / 256.0;
    let scale = f16_to_f32(scale_f16);
    let mut words = [0u32; 48];
    let mut q = [0u8; 256];
    let mut byte_off = 0usize;
    let mut elem_off = 0usize;
    let d = dst_f32.len();
    while elem_off < d {
        let nvals = (d - elem_off).min(256);
        let (nw, _) = ring_words(code, nvals);
        let nb = nw * 4;
        for (wi, c) in row_bytes[byte_off..byte_off + nb]
            .chunks_exact(4)
            .enumerate()
        {
            words[wi] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        decode_ring_n(code, &words[..nw], &mut q[..nvals]);
        for c in 0..nvals {
            dst_f32[elem_off + c] = ((f32::from(q[c]) - centre) * unit) * scale;
        }
        byte_off += nb;
        elem_off += nvals;
    }
}

/// Decode one `packedrow` row (`row_bytes` = `packedrow_row_bytes(code, dst_bf16.len() / 2)`,
/// `scale_f16` = fp16 row scale bits) directly into little-endian `bf16` bytes (`FORMAT.md §5.6,
/// §6.7`, round-to-nearest-even) with zero heap allocation.
pub fn decode_packedrow_bf16(
    code: FitqCode,
    unit: f32,
    row_bytes: &[u8],
    scale_f16: u16,
    dst_bf16: &mut [u8],
) {
    let sp = code.spec();
    let centre = sp.c256 as f32 / 256.0;
    let scale = f16_to_f32(scale_f16);
    let d = dst_bf16.len() / 2;

    // Fast path for T4 (`q in 0..=57`, `l = 32`, `ks = 8`): byte-aligned coarse window +
    // 58-entry bf16 LUT (bit-exact with the general path below).
    if code == FitqCode::T4 {
        let mut lut = [0u16; 64];
        for (qi, slot) in lut.iter_mut().take(58).enumerate() {
            *slot = f32_to_bf16(((qi as f32 - centre) * unit) * scale);
        }
        let mut words = [0u32; 32];
        let mut byte_off = 0usize;
        let mut elem_off = 0usize;
        while elem_off < d {
            let nvals = (d - elem_off).min(256);
            let n = nvals / 4;
            let wc = n / 4; // ks = 8 => n*8/32 = n/4
            let nw = wc * 2; // fine = 2 => wf = n/4 = wc
            let nb = nw * 4;
            for (wi, c) in row_bytes[byte_off..byte_off + nb]
                .chunks_exact(4)
                .enumerate()
            {
                words[wi] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            let wf = &words[wc..nw];
            let dst = &mut dst_bf16[elem_off * 2..(elem_off + nvals) * 2];
            let m = 0x0F0F_0F0Fu32;
            for t in 0..n {
                let wi = t >> 2;
                let w_curr = words[wi];
                let sh = (3 - (t & 3)) << 3;
                let x = if sh == 0 {
                    w_curr
                } else {
                    let w_prev = words[if wi == 0 { wc - 1 } else { wi - 1 }];
                    (w_prev << (32 - sh)) | (w_curr >> sh)
                };
                let a = x.wrapping_mul(SP_K0[t & 3]);
                let cc = (a & m)
                    .wrapping_add((a >> 4) & m)
                    .wrapping_add(x.wrapping_mul(SP_K1[t & 3]) & m);
                let f = (wf[wi] >> (2 * (t & 3))) & 0x0303_0303;
                let r = cc.wrapping_add(f << 2);
                let b0 = lut[(r & 0xFF) as usize].to_le_bytes();
                let b1 = lut[((r >> 8) & 0xFF) as usize].to_le_bytes();
                let b2 = lut[((r >> 16) & 0xFF) as usize].to_le_bytes();
                let b3 = lut[((r >> 24) & 0xFF) as usize].to_le_bytes();
                let base = t * 8;
                dst[base] = b0[0];
                dst[base + 1] = b0[1];
                dst[base + 2] = b1[0];
                dst[base + 3] = b1[1];
                dst[base + 4] = b2[0];
                dst[base + 5] = b2[1];
                dst[base + 6] = b3[0];
                dst[base + 7] = b3[1];
            }
            byte_off += nb;
            elem_off += nvals;
        }
        return;
    }

    let mut words = [0u32; 48];
    let mut q = [0u8; 256];
    let mut byte_off = 0usize;
    let mut elem_off = 0usize;
    while elem_off < d {
        let nvals = (d - elem_off).min(256);
        let (nw, _) = ring_words(code, nvals);
        let nb = nw * 4;
        for (wi, c) in row_bytes[byte_off..byte_off + nb]
            .chunks_exact(4)
            .enumerate()
        {
            words[wi] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        decode_ring_n(code, &words[..nw], &mut q[..nvals]);
        let dst = &mut dst_bf16[elem_off * 2..(elem_off + nvals) * 2];
        for c in 0..nvals {
            let v = ((f32::from(q[c]) - centre) * unit) * scale;
            let b = f32_to_bf16(v).to_le_bytes();
            dst[2 * c] = b[0];
            dst[2 * c + 1] = b[1];
        }
        byte_off += nb;
        elem_off += nvals;
    }
}

/// Decode a `packed` tensor's `streams` + fp32 `s_row` into rotated-domain `f32` `[N, K]`,
/// supporting both FITQ 1.0 `row_major` (`[N/16, K/16, W]`) and FITQ 2.0 `input_major`
/// (`[K/16, N/16, W]`) tile ordering.
pub fn decode_packed_rotated_f32_order(
    code: FitqCode,
    unit: f32,
    streams: &[u8],
    s_row: &[f32],
    n: usize,
    k: usize,
    input_major: bool,
) -> Vec<f32> {
    let sp = code.spec();
    let centre = sp.c256 as f32 / 256.0;
    let nt = n / 16;
    let kt = k / 16;
    let mut out = vec![0f32; n * k];
    let mut words = [0u32; 48];
    let mut q = [0u8; 256];
    let tile_bytes = sp.w * 4;

    for ti in 0..nt {
        for tj in 0..kt {
            let tile_idx = if input_major {
                tj * nt + ti
            } else {
                ti * kt + tj
            };
            let raw = &streams[tile_idx * tile_bytes..(tile_idx + 1) * tile_bytes];
            for (wi, chunk) in raw.chunks_exact(4).enumerate() {
                words[wi] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            decode_ring_256(code, &words[..sp.w], &mut q);
            for r in 0..16 {
                let gr = ti * 16 + r;
                let scale = s_row[gr];
                let dst = &mut out[gr * k + tj * 16..gr * k + tj * 16 + 16];
                let src = &q[r * 16..r * 16 + 16];
                for c in 0..16 {
                    dst[c] = ((f32::from(src[c]) - centre) * unit) * scale;
                }
            }
        }
    }
    out
}

/// Decode a FITQ 1.0 `packed` tensor's tile-row-major `streams` + fp16 `s_row` into rotated-domain
/// `f32` `[N, K]` (`FORMAT.md §5.1, §6.7`).
pub fn decode_packed_rotated_f32(
    code: FitqCode,
    unit: f32,
    streams: &[u8],
    s_row_bytes: &[u8],
    n: usize,
    k: usize,
) -> Vec<f32> {
    let s_row: Vec<f32> = s_row_bytes
        .chunks_exact(2)
        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    decode_packed_rotated_f32_order(code, unit, streams, &s_row, n, k, false)
}

// ================================================================================================
// Rotations, signs, float conversions, and Layout-17 MACaQ int4 helpers
// ================================================================================================

/// Unpack little-endian `u32` sign bit-words into `±1.0f32` (`bit == 1 -> -1.0`, `0 -> +1.0`).
#[must_use]
pub fn unpack_signs_f32(bits: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![1.0f32; n];
    for (wi, c) in bits.chunks_exact(4).enumerate() {
        let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let base = wi * 32;
        let lim = (n - base).min(32);
        for b in 0..lim {
            if (w >> b) & 1 != 0 {
                out[base + b] = -1.0;
            }
        }
    }
    out
}

fn quantize_trunk_row(row: &[f32], dst: &mut [u8]) -> f32 {
    let mut amax = 0f32;
    for &v in row {
        amax = amax.max(v.abs());
    }
    let s = f16_to_f32(f32_to_f16(amax / 127.0));
    if s > 0.0 {
        let inv = 1.0 / s;
        for (q, &v) in dst.iter_mut().zip(row) {
            *q = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
        }
    } else {
        dst.fill(0);
    }
    s
}

/// In-place orthonormal Sylvester FWHT on consecutive blocks of `block` along each row (`K` axis).
pub fn fwht_rows_f32(data: &mut [f32], n: usize, k: usize, block: usize) {
    if block <= 1 {
        return;
    }
    let inv_sqrt = (block as f32).sqrt().recip();
    for r in 0..n {
        let row = &mut data[r * k..(r + 1) * k];
        for blk in row.chunks_exact_mut(block) {
            fwht_1d_f32(blk, inv_sqrt);
        }
    }
}

/// In-place orthonormal Sylvester FWHT on consecutive blocks of `block` along each column (`N` axis).
pub fn fwht_cols_f32(data: &mut [f32], n: usize, k: usize, block: usize) {
    if block <= 1 {
        return;
    }
    let inv_sqrt = (block as f32).sqrt().recip();
    let mut tmp = vec![0f32; block];
    for b0 in (0..n).step_by(block) {
        for c in 0..k {
            for i in 0..block {
                tmp[i] = data[(b0 + i) * k + c];
            }
            fwht_1d_f32(&mut tmp, inv_sqrt);
            for i in 0..block {
                data[(b0 + i) * k + c] = tmp[i];
            }
        }
    }
}

#[inline]
fn fwht_1d_f32(blk: &mut [f32], inv_sqrt: f32) {
    let b = blk.len();
    let mut h = 1usize;
    while h < b {
        let step = h * 2;
        for i in (0..b).step_by(step) {
            for j in 0..h {
                let u = blk[i + j];
                let v = blk[i + j + h];
                blk[i + j] = u + v;
                blk[i + j + h] = u - v;
            }
        }
        h = step;
    }
    for x in blk.iter_mut() {
        *x *= inv_sqrt;
    }
}

/// Quantize `[n, k]` f32 weights with Hadamard-32 along K and per-row symmetric int4 `[-8, 7]`,
/// packed into MACaQ Layout-17 bytes (`[n * k / 2]`).
pub fn macaq_quantize_had32_l17(w: &mut [f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    fwht_rows_f32(w, n, k, 32);
    let mut scales = vec![0f32; n];
    let mut q = vec![0i8; n * k];
    for r in 0..n {
        let row = &w[r * k..(r + 1) * k];
        let mut amax = 0f32;
        for &v in row {
            amax = amax.max(v.abs());
        }
        let s = amax / 7.0;
        scales[r] = s;
        if s > 0.0 {
            let inv = 1.0 / s;
            let qr = &mut q[r * k..(r + 1) * k];
            for c in 0..k {
                qr[c] = (row[c] * inv).round_ties_even().clamp(-8.0, 7.0) as i8;
            }
        }
    }
    let packed = pack_layout17_i4(&q, n, k);
    (packed, scales)
}

/// Quantize `[n, k]` f32 weights with Hadamard-32 along K and per-row symmetric int8 `[-127, 127]`,
/// packed into MACaQ Layout-18 bytes (`[n * k]`).
pub fn macaq_quantize_had32_l18(w: &mut [f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    fwht_rows_f32(w, n, k, 32);
    let mut scales = vec![0f32; n];
    let mut q = vec![0i8; n * k];
    for r in 0..n {
        let row = &w[r * k..(r + 1) * k];
        let mut amax = 0f32;
        for &v in row {
            amax = amax.max(v.abs());
        }
        let s = amax / 127.0;
        scales[r] = s;
        if s > 0.0 {
            let inv = 1.0 / s;
            let qr = &mut q[r * k..(r + 1) * k];
            for c in 0..k {
                qr[c] = (row[c] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    let packed = pack_layout18_i8(&q, n, k);
    (packed, scales)
}

/// Pack signed int8 codes (`[-127, 127]`) `[n, k]` into MACaQ Layout-18 (`i8_row_frag`),
/// matching `tools/capture/macaq21/iu8_ref.py::pack_w8`: `[n/16, k/16, 2, 16, 8]`.
#[must_use]
pub fn pack_layout18_i8(q: &[i8], n: usize, k: usize) -> Vec<u8> {
    let mut out = vec![0u8; n * k];
    let kt = k / 16;
    for r in 0..n {
        let rt = r / 16;
        let rm = r % 16;
        let row = &q[r * k..(r + 1) * k];
        for ct in 0..kt {
            let frag = (rt * kt + ct) * 256;
            let src0 = ct * 16;
            let dst0 = frag + rm * 8;
            let dst1 = frag + 128 + rm * 8;
            for j in 0..8 {
                out[dst0 + j] = row[src0 + j] as u8;
                out[dst1 + j] = row[src0 + 8 + j] as u8;
            }
        }
    }
    out
}

/// Pack signed int4 codes (`[-8, 7]` in `i8`) `[n, k]` into MACaQ Layout-17 (`i4_row_frag`),
/// matching `tools/capture/macfn3/m3check.py::l17_index`.
#[must_use]
pub fn pack_layout17_i4(q: &[i8], n: usize, k: usize) -> Vec<u8> {
    let mut out = vec![0u8; n * k / 2];
    let kt = k / 16;
    for r in 0..n {
        let rt = r / 16;
        let rm = r % 16;
        for c in 0..k {
            let ct = c / 16;
            let cm = c % 16;
            let lane = rm + 16 * (cm / 8);
            let byte = (rt * kt + ct) * 128 + lane * 4 + ((c % 8) % 4);
            let shift = 4 * ((c % 8) / 4);
            let nib = (q[r * k + c] as u8) & 0x0F;
            out[byte] |= nib << shift;
        }
    }
    out
}

fn f8_e4m3_to_f32(v: u8) -> f32 {
    let sign = if (v & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((v >> 3) & 0x0F) as i32;
    let m = (v & 0x07) as f32;
    if e == 15 && (v & 0x07) == 7 {
        f32::NAN
    } else if e == 0 {
        sign * m * (2.0f32).powi(-9)
    } else {
        sign * (1.0 + m / 8.0) * (2.0f32).powi(e - 7)
    }
}

fn f8_e5m2_to_f32(v: u8) -> f32 {
    let sign = if (v & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((v >> 2) & 0x1F) as i32;
    let m = (v & 0x03) as f32;
    if e == 31 {
        if (v & 0x03) == 0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else if e == 0 {
        sign * m * (2.0f32).powi(-16)
    } else {
        sign * (1.0 + m / 4.0) * (2.0f32).powi(e - 15)
    }
}

fn f8_e8m0_to_f32(v: u8) -> f32 {
    if v == 255 {
        f32::NAN
    } else {
        f32::from_bits(u32::from(v) << 23)
    }
}

const FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Convert `exact` raw bytes (`BF16`, `F32`, `F16`, `F8_E4M3`, `F8_E5M2`, `F8_E8M0`) to `f32`.
fn exact_bytes_to_f32(raw: &[u8], dtype: &str) -> Result<Vec<f32>, String> {
    match dtype {
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()),
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        "F16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        "F8_E4M3" => Ok(raw.iter().map(|&b| f8_e4m3_to_f32(b)).collect()),
        "F8_E5M2" => Ok(raw.iter().map(|&b| f8_e5m2_to_f32(b)).collect()),
        "F8_E8M0" => Ok(raw.iter().map(|&b| f8_e8m0_to_f32(b)).collect()),
        other => Err(format!("unsupported exact float dtype {other}")),
    }
}

/// Decode a FITQ 2.0 `exact` tensor with `block_float` (`fp8` or `fp4`) to `[n, out_k]` f32.
fn exact_block_float_to_f32(
    bf: &BlockFloatSpec,
    dtype: &str,
    raw: &[u8],
    n: usize,
    s: usize,
    scale_dtype: &str,
    scale_raw: &[u8],
) -> Result<(Vec<f32>, usize), String> {
    let (mut vals, out_k) = if bf.format == "fp4" {
        let out_k = s * 2;
        let mut out = vec![0f32; n * out_k];
        for (i, &byte) in raw.iter().enumerate() {
            out[2 * i] = FP4_E2M1_LUT[(byte & 0x0F) as usize];
            out[2 * i + 1] = FP4_E2M1_LUT[(byte >> 4) as usize];
        }
        (out, out_k)
    } else if bf.format == "fp8" {
        (exact_bytes_to_f32(raw, dtype)?, s)
    } else {
        return Err(format!("unsupported block_float format '{}'", bf.format));
    };
    let br = bf.block[0] as usize;
    let bc = bf.block[1] as usize;
    if br == 0 || bc == 0 {
        return Err("block_float block dims must be > 0".into());
    }
    let eff_sdt = if scale_dtype == "U8" {
        "F8_E8M0"
    } else {
        scale_dtype
    };
    let scales = exact_bytes_to_f32(scale_raw, eff_sdt)?;
    let nb_r = n.div_ceil(br);
    let nb_c = out_k.div_ceil(bc);
    if scales.len() != nb_r * nb_c {
        return Err(format!(
            "block_float scale count {} != {nb_r}*{nb_c}",
            scales.len()
        ));
    }
    for r in 0..n {
        let sr = r / br;
        let row = &mut vals[r * out_k..(r + 1) * out_k];
        for c in 0..out_k {
            row[c] *= scales[sr * nb_c + (c / bc)];
        }
    }
    Ok((vals, out_k))
}

/// IEEE-754 binary16 -> binary32 (exact).
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(sign | (e << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

/// IEEE-754 binary32 -> binary16 (round to nearest even, saturating finite overflows).
#[must_use]
pub fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 112;
    if e >= 31 {
        return sign | 0x7BFF; // max finite fp16
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let round = m + half - 1 + ((m >> shift) & 1);
        return sign | ((round >> shift) as u16);
    }
    let round = mant + 0x0FFF + ((mant >> 13) & 1);
    if (round & 0x0080_0000) != 0 {
        if e + 1 >= 31 {
            return sign | 0x7BFF;
        }
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | ((round >> 13) as u16)
}

/// Convert `f32` to `bf16` bits (round to nearest even).
#[must_use]
pub fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    let r = b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1);
    (r >> 16) as u16
}

/// Convert `f32` slice to little-endian `bf16` bytes.
#[must_use]
pub fn f32_slice_to_bf16_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

/// INK14 / INK50 group-32 symmetric int8 quantization on `[n, k]` f32 (`k % 32 == 0`), matching
/// `tools/pack/build_ink2_dflash2.py::quant_w8`:
/// - scale = smallest `bf16` `>= amax / 127.0` per 32-element block
/// - code = `round_ties_even(w / scale).clamp(-127, 127) as i8` (0 if scale == 0)
///
/// Returns `(codes [n * k] u8, scales [n * (k / 32) * 2] u8 little-endian bf16)`.
#[must_use]
pub fn quant_ink_w8(w: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let ng = k / 32;
    let mut codes = vec![0u8; n * k];
    let mut scales = vec![0u8; n * ng * 2];
    for r in 0..n {
        for g in 0..ng {
            let base = r * k + g * 32;
            let blk = &w[base..base + 32];
            let mut amax = 0f32;
            for &v in blk {
                amax = amax.max(v.abs());
            }
            let t = amax / 127.0f32;
            let mut s16 = (t.to_bits() >> 16) as u16;
            if f32::from_bits(u32::from(s16) << 16) < t {
                s16 = s16.wrapping_add(1);
            }
            let s = f32::from_bits(u32::from(s16) << 16);
            let so = (r * ng + g) * 2;
            scales[so..so + 2].copy_from_slice(&s16.to_le_bytes());
            if s > 0.0 {
                let inv = 1.0 / s;
                let dst = &mut codes[base..base + 32];
                for i in 0..32 {
                    dst[i] = (blk[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        }
    }
    (codes, scales)
}

/// Convert `f32` to OCP FP8 `e4m3fn` (1 sign, 4 exponent bias 7, 3 mantissa, max finite 448.0).
#[must_use]
pub fn f32_to_f8e4m3(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7F;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = v.abs();
    if a == 0.0 {
        return sign;
    }
    if a >= 448.0 {
        return sign | 0x7E; // max finite = 448.0
    }
    if a < 2.0f32.powi(-6) {
        // Subnormal: step = 2^-9, mantissa in 0..=7 (rounding to nearest even).
        let q = (a * 512.0).round_ties_even() as u32;
        if q >= 8 {
            return sign | 0x08; // smallest normal 2^-6
        }
        return sign | (q as u8);
    }
    let bits = a.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    let e4 = (exp + 7) as u32;
    // Round 23-bit mantissa to 3 bits (round to nearest even).
    let shift = 20u32;
    let half = 1u32 << (shift - 1);
    let lsb = (mant >> shift) & 1;
    let rounded = (mant + half - 1 + lsb) >> shift;
    if rounded >= 8 {
        let e_next = e4 + 1;
        if e_next >= 15 {
            // exponent 15 with mantissa 0..6 is valid (max 15,6 = 448)
            return sign | (15u8 << 3);
        }
        sign | ((e_next as u8) << 3)
    } else {
        let code = (e4 << 3) | rounded;
        if code >= 0x7F {
            sign | 0x7E
        } else {
            sign | (code as u8)
        }
    }
}

/// Encode `[n, k]` f32 (`k % 32 == 0`) into INK6 native `MXFP8_E8M0G32`:
/// - `w`: `[n, k]` row-major OCP FP8 `e4m3fn` bytes
/// - `ws`: `[k / 32, n]` transposed `e8m0` block exponents (power-of-2 scales per 32-element group)
#[must_use]
pub fn encode_mxfp8_e8m0_g32(w: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let ng = k / 32;
    let mut out_w = vec![0u8; n * k];
    let mut out_ws = vec![0u8; ng * n];
    for r in 0..n {
        for g in 0..ng {
            let base = r * k + g * 32;
            let blk = &w[base..base + 32];
            let mut amax = 0f32;
            for &v in blk {
                amax = amax.max(v.abs());
            }
            if amax == 0.0 || !amax.is_finite() {
                out_ws[g * n + r] = 0;
                continue;
            }
            // Smallest power-of-2 scale `2^(exp - 127)` such that `amax / scale <= 448.0`.
            let req = (amax / 448.0).log2().ceil() as i32;
            let e8m0 = (req + 127).clamp(0, 254) as u8;
            let scale = f32::from_bits(u32::from(e8m0) << 23);
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            out_ws[g * n + r] = e8m0;
            let dst = &mut out_w[base..base + 32];
            for i in 0..32 {
                dst[i] = f32_to_f8e4m3(blk[i] * inv);
            }
        }
    }
    (out_w, out_ws)
}

/// Convert `bf16` raw bytes to `f32` raw bytes (exact bit widening).
#[must_use]
pub fn bf16_bytes_to_f32_bytes(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for c in src.chunks_exact(2) {
        let bits = u32::from(u16::from_le_bytes([c[0], c[1]])) << 16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Write;

    /// Build a minimal valid FITQ v1 container in memory/on disk for unit tests.
    #[allow(clippy::type_complexity)]
    pub(crate) fn write_synthetic_fitq(
        path: &Path,
        tensors: Vec<(&str, Value, Vec<(&str, Vec<u8>)>)>,
        meta_extra: serde_json::Map<String, Value>,
    ) {
        let mut sorted = tensors;
        sorted.sort_by(|a, b| a.0.cmp(b.0));
        let mut recs = serde_json::Map::new();
        let mut tsha = serde_json::Map::new();
        let mut blobs: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut off = 0u64;
        for (name, mut rec, mut parts) in sorted {
            parts.sort_by(|a, b| a.0.cmp(b.0));
            let mut pmap = serde_json::Map::new();
            let mut h = Sha256::new();
            for (pn, data) in parts {
                off = off.div_ceil(64) * 64;
                pmap.insert(pn.to_string(), serde_json::json!([off, data.len()]));
                h.update(&data);
                blobs.push((off, data));
                off += blobs.last().unwrap().1.len() as u64;
            }
            rec.as_object_mut()
                .unwrap()
                .insert("parts".into(), Value::Object(pmap));
            tsha.insert(name.to_string(), Value::String(hex::encode(h.finalize())));
            recs.insert(name.to_string(), rec);
        }
        let mut meta = meta_extra;
        let wsha = {
            let mut h = Sha256::new();
            h.update(
                serde_json::to_string(&serde_json::json!({
                    "tensor_sha256": Value::Object(tsha.clone()),
                    "tensors": Value::Object(recs.clone()),
                }))
                .unwrap()
                .as_bytes(),
            );
            hex::encode(h.finalize())
        };
        meta.insert("tensor_sha256".into(), Value::Object(tsha));
        meta.insert("weights_sha256".into(), Value::String(wsha));
        meta.insert("signature".into(), Value::String("0".repeat(64)));
        let hdr = serde_json::json!({
            "format": "FITQ",
            "version": 1,
            "meta": Value::Object(meta),
            "tensors": Value::Object(recs),
        });
        let text = serde_json::to_string(&hdr).unwrap();
        let sig = hex::encode(Sha256::digest(text.as_bytes()));
        let signed = text.replace(
            &format!("\"signature\":\"{}\"", "0".repeat(64)),
            &format!("\"signature\":\"{sig}\""),
        );
        let pad = (64 - ((16 + signed.len()) % 64)) % 64;
        let hlen = (signed.len() + pad) as u64;
        let base = 16 + hlen;
        let mut f = File::create(path).unwrap();
        f.write_all(&FITQ_MAGIC).unwrap();
        f.write_all(&FITQ_VERSION.to_le_bytes()).unwrap();
        f.write_all(&hlen.to_le_bytes()).unwrap();
        f.write_all(signed.as_bytes()).unwrap();
        f.write_all(&vec![b' '; pad]).unwrap();
        let mut cur = base;
        for (o, b) in blobs {
            let target = base + o;
            if target > cur {
                f.write_all(&vec![0u8; (target - cur) as usize]).unwrap();
            }
            f.write_all(&b).unwrap();
            cur = target + b.len() as u64;
        }
    }

    #[test]
    fn trellis_all_zero_ring_invariant() {
        // FORMAT.md §6.8: all-zero stream words decode to all-zero q for every code.
        for code in [
            FitqCode::T2,
            FitqCode::T2p5,
            FitqCode::T3,
            FitqCode::T3p5,
            FitqCode::T4,
            FitqCode::T5,
            FitqCode::T6,
        ] {
            let words = vec![0u32; code.spec().w];
            let mut out = [0xAAu8; 256];
            decode_ring_256(code, &words, &mut out);
            assert!(
                out.iter().all(|&b| b == 0),
                "code {code:?} failed all-zero ring invariant"
            );
        }
    }

    #[test]
    fn trellis_non_zero_determinism_and_ranges() {
        // Non-trivial words decode cleanly within each code's alphabet bounds.
        for (code, max_q) in [
            (FitqCode::T2, 255u8),
            (FitqCode::T2p5, 255u8),
            (FitqCode::T3, 255u8),
            (FitqCode::T3p5, 42u8),
            (FitqCode::T4, 57u8),
            (FitqCode::T5, 229u8),
            (FitqCode::T6, 225u8),
        ] {
            let words: Vec<u32> = (0..code.spec().w)
                .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A)
                .collect();
            let mut out = [0u8; 256];
            decode_ring_256(code, &words, &mut out);
            assert!(out.iter().any(|&v| v > 0));
            assert!(
                out.iter().all(|&v| v <= max_q),
                "code {code:?} exceeded alphabet max {max_q}"
            );
        }
    }

    #[test]
    fn fwht_is_involution_and_orthogonal() {
        let mut x: Vec<f32> = (0..256).map(|i| ((i * 37) % 19) as f32 - 9.0).collect();
        let orig = x.clone();
        let norm0: f32 = orig.iter().map(|v| v * v).sum();
        fwht_rows_f32(&mut x, 2, 128, 128);
        let norm1: f32 = x.iter().map(|v| v * v).sum();
        assert!((norm0 - norm1).abs() < 1e-2);
        fwht_rows_f32(&mut x, 2, 128, 128);
        for (a, b) in orig.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-4, "orig {a} vs roundtrip {b}");
        }
    }

    #[test]
    fn layout17_roundtrip_matches_m3check() {
        let (n, k) = (32usize, 64usize);
        let mut q = vec![0i8; n * k];
        for r in 0..n {
            for c in 0..k {
                q[r * k + c] = (((r * 7 + c * 3) % 15) as i8) - 8;
            }
        }
        let packed = pack_layout17_i4(&q, n, k);
        assert_eq!(packed.len(), n * k / 2);
        let kt = k / 16;
        for r in 0..n {
            for c in 0..k {
                let lane = (r % 16) + 16 * ((c % 16) / 8);
                let byte = ((r / 16) * kt + c / 16) * 128 + lane * 4 + ((c % 8) % 4);
                let shift = 4 * ((c % 8) / 4);
                let v = (packed[byte] >> shift) & 0x0F;
                let dec = if v > 7 { v as i8 - 16 } else { v as i8 };
                assert_eq!(dec, q[r * k + c], "mismatch at ({r},{c})");
            }
        }
    }

    #[test]
    fn parallel_head_matches_matrix_path() {
        let dir = saber_test_scratch::ScratchDir::new("fitq_head");
        let fp = dir.path().join("head.fitq");
        let (n, k) = (4099usize, 128usize);
        let u: Vec<u8> = (0..n * k).map(|i| (i % 251) as u8).collect();
        let scales: Vec<u8> = (0..n)
            .flat_map(|i| f32_to_f16((i % 17) as f32 * 0.01).to_le_bytes())
            .collect();
        let matrix = |role| {
            serde_json::json!({
                "kind": "plain8", "layer": 0, "role": role, "shape": [n, k],
                "rot_in": 128, "rot_out": 1, "sign_in": "S.in"
            })
        };
        write_synthetic_fitq(
            &fp,
            vec![
                (
                    "S.in",
                    serde_json::json!({"kind": "signs", "layer": 0, "role": "signs", "shape": [k], "n": k, "block": 128}),
                    vec![("bits", vec![0xA5; k / 8])],
                ),
                (
                    "head",
                    matrix("head"),
                    vec![("s_row", scales.clone()), ("u8", u.clone())],
                ),
                ("ref", matrix("attn"), vec![("s_row", scales), ("u8", u)]),
            ],
            serde_json::Map::new(),
        );
        let rd = FitqFile::open(&fp).unwrap();
        for signs in [None, Some(&[1.0; 128][..])] {
            let head = rd.read_trunk_i8_aligned("head", signs, 32).unwrap();
            let reference = rd.read_trunk_i8_aligned("ref", signs, 32).unwrap();
            assert!(head == reference);
        }
    }

    #[test]
    fn hc_plain8_layout_and_validation() {
        let dir = saber_test_scratch::ScratchDir::new("fitq_hc");
        let fp = dir.path().join("test.fitq");
        for (rotation, len) in [(128, 512), (1, 512), (128, 510)] {
            write_synthetic_fitq(
                &fp,
                vec![
                    (
                        "S.in",
                        serde_json::json!({"kind":"signs","layer":0,"role":"signs","shape":[8192],"n":8192,"block":8192}),
                        vec![("bits", vec![4; 1024])],
                    ),
                    (
                        "W.weight",
                        serde_json::json!({"kind":"plain8","layer":0,"role":"hc","shape":[256,8192],"rot_in":8192,"rot_out":rotation,"sign_in":"S.in"}),
                        vec![
                            ("s_row", vec![2; len]),
                            ("u8", vec![1; 256 * 8192]),
                            ("out_signs", vec![3; 32]),
                        ],
                    ),
                ],
                serde_json::Map::new(),
            );
            let file = FitqFile::open(&fp).unwrap();
            assert!(file.hc_plain8("W.weight", false).is_err());
            let record = file.hc_plain8("W.weight", true);
            if rotation == 128 && len == 512 {
                assert_eq!(
                    record.unwrap(),
                    [
                        vec![1; 256 * 8192],
                        vec![2; 512],
                        vec![3; 32],
                        vec![4; 1024]
                    ]
                    .concat()
                );
            } else {
                assert!(record.is_err());
            }
        }
    }

    #[test]
    fn synthetic_fitq_open_verify_and_zero_requant_plain8() {
        let dir = saber_test_scratch::ScratchDir::new("fitq_unit");
        let fp = dir.path().join("test.fitq");
        let (n, k) = (16usize, 128usize);
        let u8_data: Vec<u8> = (0..n * k).map(|i| ((i * 13) % 251) as u8).collect();
        let s_row: Vec<u8> = (0..n)
            .flat_map(|i| f32_to_f16(0.01 * (i as f32 + 1.0)).to_le_bytes())
            .collect();
        let sign_bits: Vec<u8> = [0xA55A_1234u32, 0x0F0F_F0F0, 0x1122_3344, 0xDEAD_BEEF]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        write_synthetic_fitq(
            &fp,
            vec![
                (
                    "S.in",
                    serde_json::json!({"kind": "signs", "layer": 0, "role": "signs", "shape": [k], "n": k, "block": 128}),
                    vec![("bits", sign_bits)],
                ),
                (
                    "W.weight",
                    serde_json::json!({"kind": "plain8", "layer": 0, "role": "attn", "shape": [n, k], "rot_in": 128, "rot_out": 1, "sign_in": "S.in"}),
                    vec![("s_row", s_row), ("u8", u8_data.clone())],
                ),
            ],
            serde_json::Map::new(),
        );

        assert_eq!(
            resolve_fitq_target(dir.path()),
            Some((fp.clone(), dir.path().to_path_buf()))
        );
        let rd = FitqFile::open(&fp).unwrap();
        rd.verify_tensor("W.weight").unwrap();
        let (qi, sc, sg, zr) = rd.read_trunk_i8_aligned("W.weight", None, 128).unwrap();
        assert!(zr, "aligned plain8 must take zero-requant fast path");
        assert_eq!(sc.len(), n);
        assert_eq!(sg.len(), k);
        for (a, b) in qi.iter().zip(u8_data.iter()) {
            assert_eq!(*a, *b ^ 0x80);
        }

        // Negative control: tamper with a byte -> tensor_sha256 refusal.
        let mut bytes = std::fs::read(&fp).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        let bad = dir.path().join("bad.fitq");
        std::fs::write(&bad, bytes).unwrap();
        let rd_bad = FitqFile::open(&bad).unwrap();
        assert!(rd_bad.verify_tensor("W.weight").is_err());
    }

    #[test]
    fn layout18_roundtrip_and_decode_tensor_bf16() {
        let (n, k) = (32usize, 64usize);
        let mut q = vec![0i8; n * k];
        for r in 0..n {
            for c in 0..k {
                q[r * k + c] = (((r * 11 + c * 5) % 253) as i32 - 126) as i8;
            }
        }
        let packed = pack_layout18_i8(&q, n, k);
        assert_eq!(packed.len(), n * k);
        let kt = k / 16;
        for r in 0..n {
            for c in 0..k {
                let frag = ((r / 16) * kt + c / 16) * 256;
                let half = (c % 16) / 8;
                let byte = frag + (half * 16 + (r % 16)) * 8 + (c % 8);
                assert_eq!(packed[byte] as i8, q[r * k + c], "mismatch at ({r},{c})");
            }
        }

        // Verify decode_tensor_bf16 on both exact BF16 and int8row tensors.
        let dir = saber_test_scratch::ScratchDir::new("fitq_bf16");
        let fp = dir.path().join("vis.fitq");
        let bias_bf16: Vec<u8> = [1.0f32, -0.5, 2.25, 0.0]
            .iter()
            .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
            .collect();
        let u_row: Vec<u8> = [10i8, -20, 30, -40, 5, -5, 15, -15]
            .iter()
            .map(|&v| (i16::from(v) + 128) as u8)
            .collect();
        let s_row: Vec<u8> = [0.25f32, 0.5f32]
            .iter()
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect();
        write_synthetic_fitq(
            &fp,
            vec![
                (
                    "b",
                    serde_json::json!({"kind": "exact", "dtype": "BF16", "shape": [4]}),
                    vec![("data", bias_bf16.clone())],
                ),
                (
                    "w",
                    serde_json::json!({"kind": "int8row", "shape": [2, 4]}),
                    vec![("scale", s_row), ("u8", u_row)],
                ),
            ],
            serde_json::Map::new(),
        );
        let rd = FitqFile::open(&fp).unwrap();
        assert_eq!(rd.bf16_byte_len("b").unwrap(), 8);
        assert_eq!(rd.bf16_byte_len("w").unwrap(), 16);
        assert_eq!(rd.decode_tensor_bf16("b").unwrap(), bias_bf16);
        let w_bf16 = rd.decode_tensor_bf16("w").unwrap();
        let got: Vec<f32> = w_bf16
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect();
        let want = [2.5f32, -5.0, 7.5, -10.0, 2.5, -2.5, 7.5, -7.5];
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-2, "got {a} want {b}");
        }
    }

    #[test]
    fn ink_w8_and_mxfp8_roundtrip_accuracy() {
        let (n, k) = (8usize, 64usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32 * 0.37).sin()) * 2.5)
            .collect();
        let (codes, scales) = quant_ink_w8(&w, n, k);
        assert_eq!(codes.len(), n * k);
        assert_eq!(scales.len(), n * (k / 32) * 2);
        for r in 0..n {
            for g in 0..(k / 32) {
                let so = (r * (k / 32) + g) * 2;
                let s = f32::from_bits(
                    u32::from(u16::from_le_bytes([scales[so], scales[so + 1]])) << 16,
                );
                for i in 0..32 {
                    let idx = r * k + g * 32 + i;
                    let dec = f32::from(codes[idx] as i8) * s;
                    assert!(
                        (dec - w[idx]).abs() < 0.03,
                        "w8 err at {idx}: {dec} vs {}",
                        w[idx]
                    );
                }
            }
        }

        // Verify f32_to_f8e4m3 edge cases + MXFP8 layout sizes.
        assert_eq!(f32_to_f8e4m3(0.0), 0x00);
        assert_eq!(f32_to_f8e4m3(1.0), 0x38);
        assert_eq!(f32_to_f8e4m3(-1.0), 0xB8);
        assert_eq!(f32_to_f8e4m3(448.0), 0x7E);
        assert_eq!(f32_to_f8e4m3(1000.0), 0x7E);
        let (mxw, mxws) = encode_mxfp8_e8m0_g32(&w, n, k);
        assert_eq!(mxw.len(), n * k);
        assert_eq!(mxws.len(), (k / 32) * n);
    }

    #[test]
    fn packedrow_ring_words_and_decode_roundtrip() {
        // Match FORMAT.md §5.6 / tqdspec.py::ring_words across short and multi-ring rows.
        assert_eq!(ring_words(FitqCode::T4, 128), (16, 8));
        assert_eq!(packedrow_row_bytes(FitqCode::T4, 128), 64);
        assert_eq!(ring_words(FitqCode::T3p5, 160), (18, 8));
        assert_eq!(packedrow_row_bytes(FitqCode::T3p5, 160), 72);
        assert_eq!(packedrow_row_bytes(FitqCode::T3p5, 288), (28 + 4) * 4);
        assert_eq!(ring_words(FitqCode::T2, 128), (8, 0));
        assert_eq!(ring_words(FitqCode::T5, 128), (20, 8));
        assert_eq!(ring_words(FitqCode::T6, 128), (24, 8));

        // Synthetic packedrow (t4, d = 128) + multi-ring (t3p5, d = 288) in a .fitq container.
        let dir = saber_test_scratch::ScratchDir::new("fitq_packedrow");
        let fp = dir.path().join("pr.fitq");
        let unit_t4 = 0.120_198_84_f32;
        let streams_128: Vec<u8> = (0..2 * 16u32)
            .flat_map(|i| {
                let w = if i < 16 {
                    0u32
                } else {
                    i.wrapping_mul(0x9E37_79B9) ^ 0x55AA_33CC
                };
                w.to_le_bytes()
            })
            .collect();
        let scales: Vec<u8> = [1.0f32, 0.5f32]
            .iter()
            .flat_map(|&s| f32_to_f16(s).to_le_bytes())
            .collect();
        write_synthetic_fitq(
            &fp,
            vec![(
                "ple.shard_0",
                serde_json::json!({
                    "kind": "packedrow",
                    "layer": 1,
                    "role": "table",
                    "shape": [2, 128],
                    "code": "t4",
                    "unit": unit_t4,
                    "centre": 28.5,
                    "L": 32,
                    "kS": 16,
                    "V": 4
                }),
                vec![("scale", scales.clone()), ("streams", streams_128.clone())],
            )],
            serde_json::Map::new(),
        );
        let rd = FitqFile::open(&fp).unwrap();
        let (f32_mat, n, k) = rd.decode_matrix_f32("ple.shard_0").unwrap();
        assert_eq!((n, k), (2, 128));
        // Row 0 is all-zero stream -> all q == 0 -> (0 - 28.5) * unit_t4 * 1.0
        let want0 = -28.5f32 * unit_t4;
        for &v in &f32_mat[..128] {
            assert!((v - want0).abs() < 1e-6, "got {v} want {want0}");
        }
        // Row 1 bf16 decode must match decode_matrix_f32 rounded to bf16.
        let mut row1_bf16 = vec![0u8; 256];
        let s1 = u16::from_le_bytes([scales[2], scales[3]]);
        decode_packedrow_bf16(
            FitqCode::T4,
            unit_t4,
            &streams_128[64..128],
            s1,
            &mut row1_bf16,
        );
        let mat_bf16 = rd.decode_tensor_bf16("ple.shard_0").unwrap();
        assert_eq!(&row1_bf16[..], &mat_bf16[256..512]);
    }

    #[test]
    fn gather_tqdmix_supports_rot_in_128_256_512() {
        let dir = saber_test_scratch::ScratchDir::new("fitq_rot");
        let (h, inter) = (64u32, 64u32); // ih = 32 -> supported rot_in: 16, 32, 64
        for (rot_in, want_rc) in [(16u32, Some(1u32)), (32, Some(0)), (64, Some(2)), (8, None)] {
            let fp = dir.path().join(format!("r{rot_in}.fitq"));
            let gu_streams = vec![0x11u8; (2 * inter / 16) as usize * (h / 16) as usize * 32 * 4];
            let gu_srow = vec![0x00u8; (2 * inter * 2) as usize];
            let gu_os = vec![0x00u8; (2 * inter / 8) as usize];
            let dn_streams = vec![0x22u8; (h / 16) as usize * (inter / 16) as usize * 32 * 4];
            let dn_srow = vec![0x00u8; (h * 2) as usize];
            let dn_os = vec![0x00u8; (h / 8) as usize];
            let dn_si = vec![0xA5u8; (inter / 8) as usize];
            write_synthetic_fitq(
                &fp,
                vec![
                    (
                        "L0.in.dn",
                        serde_json::json!({"kind": "signs", "layer": 0, "role": "signs", "shape": [inter], "n": inter, "block": rot_in}),
                        vec![("bits", dn_si)],
                    ),
                    (
                        "model.language_model.layers.0.mlp.experts.0.gate_up",
                        serde_json::json!({
                            "kind": "packed", "layer": 0, "role": "experts",
                            "shape": [2 * inter, h], "code": "t4", "unit": 0.12019884_f32,
                            "rot_in": h, "rot_out": 16, "sign_in": "L0.in.dn"
                        }),
                        vec![
                            ("out_signs", gu_os),
                            ("s_row", gu_srow),
                            ("streams", gu_streams),
                        ],
                    ),
                    (
                        "model.language_model.layers.0.mlp.experts.0.down",
                        serde_json::json!({
                            "kind": "packed", "layer": 0, "role": "experts",
                            "shape": [h, inter], "code": "t4", "unit": 0.12019884_f32,
                            "rot_in": rot_in, "rot_out": 16, "sign_in": "L0.in.dn"
                        }),
                        vec![
                            ("out_signs", dn_os),
                            ("s_row", dn_srow),
                            ("streams", dn_streams),
                        ],
                    ),
                ],
                serde_json::Map::new(),
            );
            let rd = FitqFile::open(&fp).unwrap();
            assert_eq!(rd.routed_down_rot_in(), Some(rot_in));
            let (sub, _, stride) = record_layout_tqdmix(u64::from(h), u64::from(inter / 2));
            let mut dst = vec![0u8; stride as usize];
            let res = rd.gather_tqdmix_half_into(0, 0, 0, h, inter, &mut dst);
            match want_rc {
                Some(rc) => {
                    res.unwrap();
                    let s2 = sub[2].0 as usize;
                    let codes = u32::from_le_bytes([
                        dst[s2 + 12],
                        dst[s2 + 13],
                        dst[s2 + 14],
                        dst[s2 + 15],
                    ]);
                    assert_eq!((codes >> 16) & 0xFF, rc, "rot_in={rot_in}");
                    assert_eq!((codes >> 24) & 0xFF, TQDMIX_CODES_TAG);
                }
                None => assert!(res.is_err(), "rot_in={rot_in} must be refused"),
            }
        }
    }

    #[test]
    fn gather_tqdmix_all_codes_and_plain8_tp1_and_tp2() {
        let dir = saber_test_scratch::ScratchDir::new("fitq_all_codes");
        let (h, inter) = (64u32, 64u32);
        let cases: Vec<(&str, Option<FitqCode>, u32, usize)> = vec![
            ("t2", Some(FitqCode::T2), 0, 16),
            ("t2p5", Some(FitqCode::T2p5), 1, 20),
            ("t3", Some(FitqCode::T3), 2, 24),
            ("t3p5", Some(FitqCode::T3p5), 3, 28),
            ("t4", Some(FitqCode::T4), 4, 32),
            ("t5", Some(FitqCode::T5), 5, 40),
            ("t6", Some(FitqCode::T6), 6, 48),
            ("plain8", None, TQDMIX_CODE_PLAIN8, 64),
        ];

        for &(label, code_opt, want_idx, want_words) in &cases {
            let fp = dir.path().join(format!("{label}.fitq"));
            let gu_srow: Vec<u8> = (0..2 * inter as usize)
                .flat_map(|i| ((i as u16) + 0x3C00).to_le_bytes())
                .collect();
            let dn_srow: Vec<u8> = (0..h as usize)
                .flat_map(|i| ((i as u16) + 0x3C00).to_le_bytes())
                .collect();
            let gu_os = vec![0xAAu8; (2 * inter / 8) as usize];
            let dn_os = vec![0x55u8; (h / 8) as usize];
            let dn_si = vec![0xA5u8; (inter / 8) as usize];

            let (gu_meta, gu_parts, dn_meta, dn_parts) = if code_opt.is_some() {
                let gu_st = vec![0x11u8; (2 * inter / 16) as usize * (h / 16) as usize * want_words * 4];
                let dn_st = vec![0x22u8; (h / 16) as usize * (inter / 16) as usize * want_words * 4];
                let gu_m = serde_json::json!({
                    "kind": "packed", "layer": 0, "role": "experts",
                    "shape": [2 * inter, h], "code": label, "unit": 0.125_f32,
                    "rot_in": h, "rot_out": 16, "sign_in": "L0.in.mlp.experts.gate_up"
                });
                let dn_m = serde_json::json!({
                    "kind": "packed", "layer": 0, "role": "experts",
                    "shape": [h, inter], "code": label, "unit": 0.25_f32,
                    "rot_in": 32, "rot_out": 16, "sign_in": "L0.in.mlp.experts.0.down"
                });
                (
                    gu_m,
                    vec![("out_signs", gu_os), ("s_row", gu_srow), ("streams", gu_st)],
                    dn_m,
                    vec![("out_signs", dn_os), ("s_row", dn_srow), ("streams", dn_st)],
                )
            } else {
                // plain8: row-major u8 [N, K] with distinct byte per (row, col)
                let gu_u8: Vec<u8> = (0..(2 * inter * h) as usize)
                    .map(|idx| ((idx * 7 + 3) & 0xFF) as u8)
                    .collect();
                let dn_u8: Vec<u8> = (0..(h * inter) as usize)
                    .map(|idx| ((idx * 11 + 5) & 0xFF) as u8)
                    .collect();
                let gu_m = serde_json::json!({
                    "kind": "plain8", "layer": 0, "role": "experts",
                    "shape": [2 * inter, h],
                    "rot_in": h, "rot_out": 16, "sign_in": "L0.in.mlp.experts.gate_up"
                });
                let dn_m = serde_json::json!({
                    "kind": "plain8", "layer": 0, "role": "experts",
                    "shape": [h, inter],
                    "rot_in": 32, "rot_out": 16, "sign_in": "L0.in.mlp.experts.0.down"
                });
                (
                    gu_m,
                    vec![("out_signs", gu_os), ("s_row", gu_srow), ("u8", gu_u8)],
                    dn_m,
                    vec![("out_signs", dn_os), ("s_row", dn_srow), ("u8", dn_u8)],
                )
            };

            write_synthetic_fitq(
                &fp,
                vec![
                    (
                        "L0.in.mlp.experts.0.down",
                        serde_json::json!({"kind": "signs", "layer": 0, "role": "signs", "shape": [inter], "n": inter, "block": 32}),
                        vec![("bits", dn_si)],
                    ),
                    (
                        "L0.in.mlp.experts.gate_up",
                        serde_json::json!({"kind": "signs", "layer": 0, "role": "signs", "shape": [h], "n": h, "block": 32}),
                        vec![("bits", vec![0xAAu8; (h / 8) as usize])],
                    ),
                    ("model.language_model.layers.0.mlp.experts.0.gate_up", gu_meta, gu_parts),
                    ("model.language_model.layers.0.mlp.experts.0.down", dn_meta, dn_parts),
                ],
                serde_json::Map::new(),
            );
            let rd = FitqFile::open(&fp).unwrap();
            assert_eq!(rd.routed_has_plain8(), code_opt.is_none(), "{label}");
            assert_eq!(
                rd.routed_codes_subset_t46(),
                matches!(code_opt, Some(FitqCode::T4 | FitqCode::T6)),
                "{label}"
            );

            for tp in [1u32, 2u32] {
                let ih = inter / tp;
                let max_bpw = if rd.routed_has_plain8() { 8 } else { 6 };
                let (psub, _, pstride) =
                    crate::xtier::record_layout_tqdmix_bpw(u64::from(h), u64::from(ih), max_bpw);
                let (plan, total) = rd.compact_tqdmix_plan_tp(1, 1, h, inter, tp).unwrap();
                assert_eq!(plan.len(), 1);
                let (_, csub, clen) = plan[0];
                assert!(total >= clen && clen <= pstride, "{label} tp={tp}");

                for rank in 0..tp {
                    // Compact gather
                    let mut cbuf = vec![0u8; clen as usize];
                    rd.gather_tqdmix_compact_into_tp(0, 0, rank, tp, h, inter, &csub, &mut cbuf)
                        .unwrap();
                    let mo = csub[2].0 as usize;
                    let u32_at = |buf: &[u8], off: usize, k: usize| {
                        u32::from_le_bytes([
                            buf[off + 4 * k],
                            buf[off + 4 * k + 1],
                            buf[off + 4 * k + 2],
                            buf[off + 4 * k + 3],
                        ])
                    };
                    assert_eq!(u32_at(&cbuf, mo, 2), rank | 0x8000_0000, "{label} compact bit");
                    let codes = u32_at(&cbuf, mo, 3);
                    assert_eq!(codes & 0xFF, want_idx, "{label} gu code");
                    assert_eq!((codes >> 8) & 0xFF, want_idx, "{label} dn code");
                    assert_eq!((codes >> 24) & 0xFF, TQDMIX_CODES_TAG);
                    assert_eq!(u32_at(&cbuf, mo, 6), want_words as u32, "{label} gu words");
                    assert_eq!(u32_at(&cbuf, mo, 7), want_words as u32, "{label} dn words");

                    // Padded gather
                    let mut pbuf = vec![0u8; pstride as usize];
                    rd.gather_tqdmix_padded_into_tp(0, 0, rank, tp, h, inter, &psub, &mut pbuf)
                        .unwrap();
                    let pmo = psub[2].0 as usize;
                    let want_split = if max_bpw == 8 { rank | 0x4000_0000 } else { rank };
                    assert_eq!(u32_at(&pbuf, pmo, 2), want_split, "{label} padded split word");

                    // For plain8, verify tile-row-major repacking on rank's down slice matches row-major input
                    if code_opt.is_none() {
                        let dn_off = csub[3].0 as usize;
                        let col0 = (rank * ih) as usize;
                        let kt_shard = (ih / 16) as usize;
                        // Check tile (tr=1, tk=1), local (lr=5, lc=9)
                        let tr = 1usize;
                        let tk = 1usize;
                        let lr = 5usize;
                        let lc = 9usize;
                        let got = cbuf[dn_off + (tr * kt_shard + tk) * 256 + lr * 16 + lc];
                        let row = tr * 16 + lr;
                        let col = col0 + tk * 16 + lc;
                        let want = (((row * inter as usize + col) * 11 + 5) & 0xFF) as u8;
                        assert_eq!(got, want, "plain8 down tile repack mismatch tp={tp} rank={rank}");
                    }
                }
            }
        }
    }

    #[test]
    fn fitq2_all_15_codes_decode_and_invariants() {
        let all_v2 = [
            (FitqCode::Fq0p5, 3u8, 4usize),
            (FitqCode::Fq0p75, 2u8, 6usize),
            (FitqCode::Fq1, 15u8, 8usize),
            (FitqCode::Fq1p25, 30u8, 10usize),
            (FitqCode::Fq1p5, 30u8, 12usize),
            (FitqCode::Fq1p75, 30u8, 14usize),
            (FitqCode::Fq2, 45u8, 16usize),
            (FitqCode::Fq2p5, 45u8, 20usize),
            (FitqCode::Fq3, 38u8, 24usize),
            (FitqCode::Fq3p5, 42u8, 28usize),
            (FitqCode::Fq4, 57u8, 32usize),
            (FitqCode::Fq4p5, 57u8, 36usize),
            (FitqCode::Fq5, 229u8, 40usize),
            (FitqCode::Fq5p5, 195u8, 44usize),
            (FitqCode::Fq6, 240u8, 48usize),
        ];
        for (code, max_q, want_w) in all_v2 {
            assert!(code.is_v2());
            assert_eq!(FitqCode::parse(code.name()), Some(code));
            assert_eq!(code.spec().w, want_w);
            assert_eq!(ring_words(code, 256).0, want_w);

            let zeros = vec![0u32; want_w];
            let mut out = [0xAAu8; 256];
            decode_ring_256(code, &zeros, &mut out);
            assert!(
                out.iter().all(|&b| b == 0),
                "{code:?}: all-zero ring invariant failed"
            );

            let words: Vec<u32> = (0..want_w)
                .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A)
                .collect();
            decode_ring_256(code, &words, &mut out);
            assert!(out.iter().any(|&v| v > 0), "{code:?}: decoded all zeros");
            assert!(
                out.iter().all(|&v| v <= max_q),
                "{code:?}: value exceeded max_q {max_q}"
            );
        }
    }

    #[test]
    fn fitq2_sharded_folder_open_verify_and_decode() {
        let dir = saber_test_scratch::ScratchDir::new("fitq2_sharded");
        let root = dir.path();

        // Build two tiny sharded safetensors files + canonical fitq_manifest.json.
        let sign_bits: Vec<u8> = 0x0000_A55Au32.to_le_bytes().to_vec();
        let u8_mat: Vec<u8> = (0..16 * 16).map(|i| ((i * 7 + 13) % 251) as u8).collect();
        let s_row_f32: Vec<u8> = (0..16)
            .flat_map(|i| (0.05f32 * (i as f32 + 1.0)).to_le_bytes())
            .collect();
        let fq4_streams: Vec<u8> = (0..32u32)
            .flat_map(|i| (i.wrapping_mul(0x1357_9BDF) ^ 0x2468_ACE0).to_le_bytes())
            .collect();
        let fp8_data: Vec<u8> = vec![0x38u8; 16 * 32]; // all +1.0 in F8_E4M3
        let fp8_scale: Vec<u8> = vec![128u8; 16]; // E8M0 = 2^(128-127) = 2.0

        let write_shard = |fname: &str, entries: &[(&str, &str, Vec<u64>, &[u8])]| -> (u64, u64, String) {
            let mut st_hdr = serde_json::Map::new();
            st_hdr.insert(
                "__metadata__".into(),
                serde_json::json!({"format": "fitq", "tile_order": "input_major"}),
            );
            let mut data = Vec::new();
            for &(name, dt, ref shape, bytes) in entries {
                let s0 = data.len();
                data.extend_from_slice(bytes);
                let s1 = data.len();
                st_hdr.insert(
                    name.into(),
                    serde_json::json!({
                        "dtype": dt,
                        "shape": shape,
                        "data_offsets": [s0, s1],
                    }),
                );
            }
            let hjson = serde_json::to_vec(&Value::Object(st_hdr)).unwrap();
            let pad = (256 - ((8 + hjson.len()) % 256)) % 256;
            let hlen = (hjson.len() + pad) as u64;
            let mut file_bytes = Vec::new();
            file_bytes.extend_from_slice(&hlen.to_le_bytes());
            file_bytes.extend_from_slice(&hjson);
            file_bytes.extend_from_slice(&vec![b' '; pad]);
            let doff = file_bytes.len() as u64;
            file_bytes.extend_from_slice(&data);
            let sp = root.join(fname);
            std::fs::write(&sp, &file_bytes).unwrap();
            let sha = hex::encode(Sha256::digest(&file_bytes));
            (file_bytes.len() as u64, doff, sha)
        };

        let (sz0, doff0, sha0) = write_shard(
            "model-00001-of-00002.safetensors",
            &[
                ("L0.in.x.signs", "U32", vec![1], &sign_bits),
                ("layers.0.p8.weight.q", "U8", vec![16, 16], &u8_mat),
                ("layers.0.p8.weight.s_row", "F32", vec![16], &s_row_f32),
            ],
        );
        let (sz1, doff1, sha1) = write_shard(
            "model-00002-of-00002.safetensors",
            &[
                ("layers.0.pk.weight.streams", "U32", vec![1, 1, 32], &fq4_streams),
                ("layers.0.pk.weight.s_row", "F32", vec![16], &s_row_f32),
                ("layers.0.bf.weight", "F8_E4M3", vec![16, 32], &fp8_data),
                ("layers.0.bf.scale", "F8_E8M0", vec![16, 1], &fp8_scale),
            ],
        );

        let unit_fq4 = f32::from_bits(0x3DF6_2ACF);
        let mut tensors = serde_json::Map::new();
        tensors.insert(
            "L0.in.x".into(),
            serde_json::json!({
                "block": 16, "kind": "signs", "layer": 0, "n": 16,
                "parts": {"bits": "L0.in.x.signs"}, "role": "signs", "shape": [16], "shard": 0
            }),
        );
        tensors.insert(
            "layers.0.p8.weight".into(),
            serde_json::json!({
                "kind": "plain8", "layer": 0, "role": "attn", "shape": [16, 16],
                "rot_in": 16, "rot_out": 1, "sign_in": "L0.in.x", "shard": 0,
                "parts": {"s_row": "layers.0.p8.weight.s_row", "u8": "layers.0.p8.weight.q"}
            }),
        );
        tensors.insert(
            "layers.0.pk.weight".into(),
            serde_json::json!({
                "code": "fq4", "effort": "1x", "kind": "packed", "layer": 0,
                "role": "attn", "shape": [16, 16], "rot_in": 16, "rot_out": 1,
                "sign_in": "L0.in.x", "tile_order": "input_major", "unit": unit_fq4, "shard": 1,
                "parts": {"s_row": "layers.0.pk.weight.s_row", "streams": "layers.0.pk.weight.streams"}
            }),
        );
        tensors.insert(
            "layers.0.bf.weight".into(),
            serde_json::json!({
                "kind": "exact", "dtype": "F8_E4M3", "layer": 0, "role": "attn",
                "shape": [16, 32], "shard": 1,
                "block_float": {"format": "fp8", "block": [1, 32], "scale": "layers.0.bf.scale"},
                "parts": {"data": "layers.0.bf.weight"}
            }),
        );
        tensors.insert(
            "layers.0.bf.scale".into(),
            serde_json::json!({
                "kind": "exact", "dtype": "F8_E8M0", "layer": 0, "role": "attn",
                "shape": [16, 1], "shard": 1,
                "parts": {"data": "layers.0.bf.scale"}
            }),
        );

        let sha_cat = |slices: &[&[u8]]| -> String {
            let mut h = Sha256::new();
            for s in slices {
                h.update(s);
            }
            hex::encode(h.finalize())
        };
        let mut tsha = serde_json::Map::new();
        tsha.insert("L0.in.x".into(), Value::String(sha_cat(&[&sign_bits])));
        tsha.insert(
            "layers.0.p8.weight".into(),
            Value::String(sha_cat(&[&s_row_f32, &u8_mat])),
        );
        tsha.insert(
            "layers.0.pk.weight".into(),
            Value::String(sha_cat(&[&s_row_f32, &fq4_streams])),
        );
        tsha.insert("layers.0.bf.weight".into(), Value::String(sha_cat(&[&fp8_data])));
        tsha.insert("layers.0.bf.scale".into(), Value::String(sha_cat(&[&fp8_scale])));

        let wsha = logical_weights_sha256_v2(&tsha, &tensors).unwrap();
        let meta = serde_json::json!({
            "partial": null,
            "required_features": ["exact_block_float"],
            "shards": [
                {"bytes": sz0, "data_offset": doff0, "file": "model-00001-of-00002.safetensors", "sha256": sha0},
                {"bytes": sz1, "data_offset": doff1, "file": "model-00002-of-00002.safetensors", "sha256": sha1}
            ],
            "signature": "0".repeat(64),
            "snapshot": "2.0",
            "tensor_sha256": Value::Object(tsha),
            "weights_sha256": wsha
        });
        let doc = serde_json::json!({
            "format": "FITQ",
            "meta": meta,
            "tensors": Value::Object(tensors),
            "tile_order": "input_major",
            "version": 2
        });
        let text = serde_json::to_string(&doc).unwrap();
        let sig = hex::encode(Sha256::digest(text.as_bytes()));
        let signed = text.replace(
            &format!("\"signature\":\"{}\"", "0".repeat(64)),
            &format!("\"signature\":\"{sig}\""),
        );
        let man_path = root.join(FITQ_MANIFEST_NAME);
        std::fs::write(&man_path, signed).unwrap();

        assert_eq!(
            resolve_fitq_target(root),
            Some((man_path.clone(), root.to_path_buf()))
        );
        let fq = FitqFile::open(root).unwrap();
        assert!(fq.is_v2());
        assert!(fq.tile_order_input_major());
        for k in [
            "L0.in.x",
            "layers.0.p8.weight",
            "layers.0.pk.weight",
            "layers.0.bf.weight",
            "layers.0.bf.scale",
        ] {
            fq.verify_tensor(k).unwrap();
        }
        let sr = fq.read_s_row_f32("layers.0.p8.weight").unwrap();
        assert_eq!(sr.len(), 16);
        assert!((sr[0] - 0.05).abs() < 1e-7);

        let (bf_vals, bn, bk) = fq.decode_matrix_f32("layers.0.bf.weight").unwrap();
        assert_eq!((bn, bk), (16, 32));
        assert!(bf_vals.iter().all(|&v| (v - 2.0).abs() < 1e-6));

        let (pk_vals, pn, pk) = fq.decode_matrix_f32("layers.0.pk.weight").unwrap();
        assert_eq!((pn, pk), (16, 16));
        assert!(pk_vals.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fitq2_sharded_ep_tqdmix_transpose_and_multishard_ple() {
        let dir = saber_test_scratch::ScratchDir::new("fitq2_sharded_ep_ple");
        let root = dir.path();

        let write_shard =
            |fname: &str, entries: &[(&str, &str, Vec<u64>, &[u8])]| -> (u64, u64, String) {
                let mut hdr = serde_json::Map::new();
                let mut body = Vec::new();
                for (k, dt, sh, data) in entries {
                    let s0 = body.len() as u64;
                    body.extend_from_slice(data);
                    let s1 = body.len() as u64;
                    hdr.insert(
                        (*k).to_string(),
                        serde_json::json!({"dtype": dt, "shape": sh, "data_offsets": [s0, s1]}),
                    );
                }
                let mut hbytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
                while !hbytes.len().is_multiple_of(8) {
                    hbytes.push(b' ');
                }
                let mut full = Vec::with_capacity(8 + hbytes.len() + body.len());
                full.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
                full.extend_from_slice(&hbytes);
                full.extend_from_slice(&body);
                let doff = (8 + hbytes.len()) as u64;
                let sha = hex::encode(Sha256::digest(&full));
                let sz = full.len() as u64;
                std::fs::write(root.join(fname), &full).unwrap();
                (sz, doff, sha)
            };

        // Synthetic EP=2 expert: H=32 (2 tiles), I=32 (2 tiles), gate_up [64, 32] in fq3 (W=24),
        // down [32, 32] in fq2p5 (W=20), input_major tile order, plus 2 PLE shards across 2 files.
        let (h, inter) = (32u32, 32u32);
        let gu_w = 24usize; // fq3 -> mix_idx 11
        let dn_w = 20usize; // fq2p5 -> mix_idx 10
                            // gate_up input_major: [K/16=2, N/16=4, W=24]
        let mut gu_st = vec![0u8; 2 * 4 * gu_w * 4];
        for tc in 0..2usize {
            for tr in 0..4usize {
                let tag = (0xA0 + tc * 16 + tr) as u8;
                let off = (tc * 4 + tr) * gu_w * 4;
                gu_st[off..off + gu_w * 4].fill(tag);
            }
        }
        let gu_sr = vec![0x00u8, 0x3Cu8].repeat(2 * inter as usize); // fp16 1.0
        let gu_os = vec![0x55u8; (2 * inter / 8) as usize];
        // down input_major: [K/16=2, N/16=2, W=20]
        let mut dn_st = vec![0u8; 2 * 2 * dn_w * 4];
        for tc in 0..2usize {
            for tr in 0..2usize {
                let tag = (0x30 + tc * 16 + tr) as u8;
                let off = (tc * 2 + tr) * dn_w * 4;
                dn_st[off..off + dn_w * 4].fill(tag);
            }
        }
        let dn_sr = vec![0x00u8, 0x3Cu8].repeat(h as usize);
        let dn_os = vec![0xAAu8; (h / 8) as usize];
        let dn_si = vec![0x33u8; (inter / 8) as usize];

        // Two PLE packedrow shards (fq4, row_dim=32, 4 rows/shard) in separate safetensors files.
        let ple_rb = packedrow_row_bytes(FitqCode::Fq4, 32);
        let ple0_st: Vec<u8> = (0..4 * ple_rb)
            .map(|i| ((i * 13 + 5) % 251) as u8)
            .collect();
        let ple1_st: Vec<u8> = (0..4 * ple_rb)
            .map(|i| ((i * 29 + 11) % 251) as u8)
            .collect();
        let ple0_sc: Vec<u8> = (0..4)
            .flat_map(|r| f32_to_f16(0.5 * (r + 1) as f32).to_le_bytes())
            .collect();
        let ple1_sc: Vec<u8> = (0..4)
            .flat_map(|r| f32_to_f16(0.5 * (r + 5) as f32).to_le_bytes())
            .collect();

        let (sz0, doff0, sha0) = write_shard(
            "model-00001-of-00002.safetensors",
            &[
                ("L0.e0.dn.in.signs", "U32", vec![1], &dn_si),
                ("L0.e0.gu.streams", "U32", vec![2, 4, gu_w as u64], &gu_st),
                ("L0.e0.gu.s_row", "F16", vec![64], &gu_sr),
                ("L0.e0.gu.out_signs", "U8", vec![8], &gu_os),
                ("ple.s0.streams", "U8", vec![4, ple_rb as u64], &ple0_st),
                ("ple.s0.scale", "F16", vec![4], &ple0_sc),
            ],
        );
        let (sz1, doff1, sha1) = write_shard(
            "model-00002-of-00002.safetensors",
            &[
                ("L0.e0.dn.streams", "U32", vec![2, 2, dn_w as u64], &dn_st),
                ("L0.e0.dn.s_row", "F16", vec![32], &dn_sr),
                ("L0.e0.dn.out_signs", "U8", vec![4], &dn_os),
                ("ple.s1.streams", "U8", vec![4, ple_rb as u64], &ple1_st),
                ("ple.s1.scale", "F16", vec![4], &ple1_sc),
            ],
        );

        let ng = "model.language_model.layers.0.mlp.experts.0.gate_up";
        let nd = "model.language_model.layers.0.mlp.experts.0.down";
        let p0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
        let p1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight";
        let mut tensors = serde_json::Map::new();
        tensors.insert(
            "L0.e0.dn.in".into(),
            serde_json::json!({
                "kind": "signs", "layer": 0, "n": 32, "role": "signs", "shape": [32], "shard": 0,
                "parts": {"bits": "L0.e0.dn.in.signs"}
            }),
        );
        tensors.insert(
            ng.into(),
            serde_json::json!({
                "code": "fq3", "kind": "packed", "layer": 0, "role": "experts", "shape": [64, 32],
                "rot_in": 32, "rot_out": 16, "tile_order": "input_major", "unit": 0.125_f32, "shard": 0,
                "parts": {"out_signs": "L0.e0.gu.out_signs", "s_row": "L0.e0.gu.s_row", "streams": "L0.e0.gu.streams"}
            }),
        );
        tensors.insert(
            nd.into(),
            serde_json::json!({
                "code": "fq2p5", "kind": "packed", "layer": 0, "role": "experts", "shape": [32, 32],
                "rot_in": 16, "rot_out": 16, "sign_in": "L0.e0.dn.in", "tile_order": "input_major",
                "unit": 0.25_f32, "shard": 1,
                "parts": {"out_signs": "L0.e0.dn.out_signs", "s_row": "L0.e0.dn.s_row", "streams": "L0.e0.dn.streams"}
            }),
        );
        for (nm, sh, st_k, sc_k) in [
            (p0, 0, "ple.s0.streams", "ple.s0.scale"),
            (p1, 1, "ple.s1.streams", "ple.s1.scale"),
        ] {
            tensors.insert(
                nm.into(),
                serde_json::json!({
                    "code": "fq4", "kind": "packedrow", "layer": 1, "role": "table", "shape": [4, 32],
                    "unit": 0.120_198_84_f32, "shard": sh,
                    "parts": {"scale": sc_k, "streams": st_k}
                }),
            );
        }

        let sha_cat = |slices: &[&[u8]]| -> String {
            let mut hasher = Sha256::new();
            for s in slices {
                hasher.update(s);
            }
            hex::encode(hasher.finalize())
        };
        let mut tsha = serde_json::Map::new();
        tsha.insert("L0.e0.dn.in".into(), Value::String(sha_cat(&[&dn_si])));
        tsha.insert(ng.into(), Value::String(sha_cat(&[&gu_os, &gu_sr, &gu_st])));
        tsha.insert(nd.into(), Value::String(sha_cat(&[&dn_os, &dn_sr, &dn_st])));
        tsha.insert(p0.into(), Value::String(sha_cat(&[&ple0_sc, &ple0_st])));
        tsha.insert(p1.into(), Value::String(sha_cat(&[&ple1_sc, &ple1_st])));

        let wsha = logical_weights_sha256_v2(&tsha, &tensors).unwrap();
        let meta = serde_json::json!({
            "partial": null,
            "shards": [
                {"bytes": sz0, "data_offset": doff0, "file": "model-00001-of-00002.safetensors", "sha256": sha0},
                {"bytes": sz1, "data_offset": doff1, "file": "model-00002-of-00002.safetensors", "sha256": sha1}
            ],
            "signature": "0".repeat(64),
            "snapshot": "2.0",
            "tensor_sha256": Value::Object(tsha),
            "weights_sha256": wsha
        });
        let doc = serde_json::json!({
            "format": "FITQ", "meta": meta, "tensors": Value::Object(tensors),
            "tile_order": "input_major", "version": 2
        });
        let text = serde_json::to_string(&doc).unwrap();
        let sig = hex::encode(Sha256::digest(text.as_bytes()));
        let signed = text.replace(
            &format!("\"signature\":\"{}\"", "0".repeat(64)),
            &format!("\"signature\":\"{sig}\""),
        );
        std::fs::write(root.join(FITQ_MANIFEST_NAME), signed).unwrap();

        let fq = FitqFile::open(root).unwrap();
        let (plan, total) = fq.compact_tqdmix_plan_ep(1, 0, 1, h, inter).unwrap();
        assert_eq!(plan.len(), 1);
        let (_, sub, rlen) = plan[0];
        assert_eq!(total, rlen);
        let mut buf = vec![0u8; rlen as usize];
        fq.gather_tqdmix_compact_into_tp(0, 0, 0, 1, h, inter, &sub, &mut buf)
            .unwrap();
        // Verify code indices in meta[3]: fq3 -> 11, fq2p5 -> 10.
        let m3 = u32::from_le_bytes(
            buf[sub[2].0 as usize + 12..sub[2].0 as usize + 16]
                .try_into()
                .unwrap(),
        );
        assert_eq!(m3 & 0xFF, 11, "fq3 must map to tqdmix code 11");
        assert_eq!((m3 >> 8) & 0xFF, 10, "fq2p5 must map to tqdmix code 10");
        // Verify output-major transposition for gate_up [4, 2, gu_w*4] and down [2, 2, dn_w*4].
        for tr in 0..4usize {
            for tc in 0..2usize {
                let want = (0xA0 + tc * 16 + tr) as u8;
                let off = sub[0].0 as usize + (tr * 2 + tc) * gu_w * 4;
                assert!(buf[off..off + gu_w * 4].iter().all(|&b| b == want));
            }
        }
        for tr in 0..2usize {
            for tc in 0..2usize {
                let want = (0x30 + tc * 16 + tr) as u8;
                let off = sub[3].0 as usize + (tr * 2 + tc) * dn_w * 4;
                assert!(buf[off..off + dn_w * 4].iter().all(|&b| b == want));
            }
        }

        // Verify multi-shard FITQ 2.0 PLE index & tier gather across both .safetensors files.
        let idx = crate::ple_tier::PleIndex::from_fitq(&fq, 2, 2).unwrap();
        assert_eq!(idx.files.len(), 2);
        assert_eq!(idx.shards[0].file, 0);
        assert_eq!(idx.shards[1].file, 1);
        assert_eq!(idx.scale_files, vec![0, 1]);
        let mut tier =
            crate::ple_tier::PleTier::new(idx, crate::dio::OpenMode::Buffered, 1, 16).unwrap();
        let ref0 = fq.decode_tensor_bf16(p0).unwrap();
        let ref1 = fq.decode_tensor_bf16(p1).unwrap();
        let mut out = vec![0u8; 2 * 32 * 2];
        tier.gather(&[2, 5], &mut out).unwrap();
        assert_eq!(&out[..64], &ref0[2 * 64..3 * 64]);
        assert_eq!(&out[64..128], &ref1[64..128]);
    }

    #[test]
    fn fitq2_official_vectors_v2_conformance_when_present() {
        let Ok(vdir) = std::env::var("FITQ_VECTORS_V2_DIR") else {
            return;
        };
        let vpath = Path::new(&vdir);
        let exp: Value =
            serde_json::from_str(&std::fs::read_to_string(vpath.join("EXPECTED.json")).unwrap())
                .unwrap();
        let files = exp["files"].as_object().unwrap();

        let sha_f32 = |vals: &[f32]| -> String {
            let mut h = Sha256::new();
            for &v in vals {
                h.update(v.to_le_bytes());
            }
            hex::encode(h.finalize())
        };

        for (label, want_entry) in files {
            let folder = vpath.join(label);
            let fq = FitqFile::open(&folder)
                .unwrap_or_else(|e| panic!("open {label} failed: {e}"));
            assert!(fq.is_v2());
            assert_eq!(
                fq.weights_sha256,
                want_entry["weights_sha256"].as_str().unwrap(),
                "{label}: weights_sha256 mismatch"
            );
            let want_tensors = want_entry["tensors"].as_object().unwrap();
            assert_eq!(fq.tensors.len(), want_tensors.len(), "{label}: tensor count");
            for (tname, twant) in want_tensors {
                fq.verify_tensor(tname)
                    .unwrap_or_else(|e| panic!("{label}/{tname}: verify_tensor failed: {e}"));
                let t = fq.tensor(tname).unwrap();
                match t.kind {
                    FitqKind::Packed => {
                        let code = t.code.unwrap();
                        let unit = t.unit.unwrap();
                        let streams = fq.read_part(tname, "streams").unwrap();
                        let s_row = fq.read_s_row_f32(tname).unwrap();
                        let rot = decode_packed_rotated_f32_order(
                            code,
                            unit,
                            &streams,
                            &s_row,
                            t.shape[0] as usize,
                            t.shape[1] as usize,
                            true,
                        );
                        assert_eq!(
                            sha_f32(&rot),
                            twant["rotated_f32_sha256"].as_str().unwrap(),
                            "{label}/{tname}: rotated_f32_sha256 mismatch"
                        );
                        let (orig, _, _) = fq.decode_matrix_f32(tname).unwrap();
                        let f16 = twant["first16_orig"].as_array().unwrap();
                        for (i, want_v) in f16.iter().enumerate() {
                            let wv = want_v.as_f64().unwrap() as f32;
                            assert!(
                                (orig[i] - wv).abs() < 1e-5,
                                "{label}/{tname}[{i}]: orig {} != {wv}",
                                orig[i]
                            );
                        }
                    }
                    FitqKind::Plain8 => {
                        let u = fq.read_part(tname, "u8").unwrap();
                        let s_row = fq.read_s_row_f32(tname).unwrap();
                        let (n, k) = (t.shape[0] as usize, t.shape[1] as usize);
                        let mut rot = vec![0f32; n * k];
                        for r in 0..n {
                            for c in 0..k {
                                rot[r * k + c] = (f32::from(u[r * k + c]) - 128.0) * s_row[r];
                            }
                        }
                        assert_eq!(
                            sha_f32(&rot),
                            twant["rotated_f32_sha256"].as_str().unwrap(),
                            "{label}/{tname}: plain8 rotated_f32_sha256 mismatch"
                        );
                    }
                    FitqKind::Int8Row | FitqKind::PackedRow => {
                        let (vals, _, _) = fq.decode_matrix_f32(tname).unwrap();
                        assert_eq!(
                            sha_f32(&vals),
                            twant["values_f32_sha256"].as_str().unwrap(),
                            "{label}/{tname}: table values_f32_sha256 mismatch"
                        );
                    }
                    FitqKind::Exact if t.block_float.is_some() => {
                        let (vals, _, _) = fq.decode_matrix_f32(tname).unwrap();
                        assert_eq!(
                            sha_f32(&vals),
                            twant["values_f32_sha256"].as_str().unwrap(),
                            "{label}/{tname}: block_float values_f32_sha256 mismatch"
                        );
                    }
                    _ => {}
                }
            }
        }
        // Also verify e2e_256x512 opens & verifies all 15 codes cleanly.
        let e2e = FitqFile::open(&vpath.join("e2e_256x512")).unwrap();
        let e2e_exp: Value = serde_json::from_str(
            &std::fs::read_to_string(vpath.join("e2e_256x512/e2e_expected.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            e2e.weights_sha256,
            e2e_exp["weights_sha256"].as_str().unwrap()
        );
        for name in e2e.tensors.keys() {
            e2e.verify_tensor(name).unwrap();
        }
    }
}

/// Group a row-major BF16 projection into consecutive 16x16 WMMA tiles.
pub fn tile_hc_bf16(data: &[u8], k: usize) -> Vec<u8> {
    assert!(matches!(k, 256 | 8192) && data.len() % (32 * k) == 0);
    let mut out = vec![0; data.len()];
    for (panel, dst) in data.chunks_exact(32 * k).zip(out.chunks_exact_mut(32 * k)) {
        for (row, line) in panel.chunks_exact(2 * k).enumerate() {
            for (col, chunk) in line.chunks_exact(32).enumerate() {
                let start = (col * 16 + row) * 32;
                dst[start..start + 32].copy_from_slice(chunk);
            }
        }
    }
    out
}
