//! Native vision support for `Qwen/Qwen4-35B-A3B` (`qwen4-serve`).
//!
//! Qwen4's vision tower (`model_type: qwen4_moe_vision`) shares the exact ViT + merger
//! architecture of Saber's `vision.hsaco` tower (`depth=27, hidden=1152, heads=16,
//! intermediate=4304, patch=16, temporal_patch=2, spatial_merge=2, num_pos_embed=2304`),
//! with `out_hidden_size = 2048` ([`VisionRules::qwen4`]).
//!
//! Two halves:
//! 1. **Packer (`build_from_gguf`):** converts a standalone F32 `mmproj-F32.gguf` (e.g.
//!    `unsloth/Qwen4-35B-A3B-GGUF`) into `vision/rank0.pack`, `vision/rank1.pack`, and
//!    `vision/vision.json` as an added BF16 pack member without touching the main pack.
//! 2. **Executor (`Qwen4Vision`):** boots `saber_engine::vision::boot_vision_with` with
//!    `VisionRules::qwen4()`, runs greedy per-image groups through the tower arena, and
//!    scatters `[tokens, 2048]` BF16 rows directly into `Qwen4Runtime`'s `"emb"` buffer.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{bail, ensure, Context};
use saber_exec::mrope::{mrope_positions, ImageSpan, MropePositions, ScatterRun};
use saber_kernels::manifest::sha256_hex;
use saber_kernels::vision::{Grid, VisionRules, QWEN4_OUT_HIDDEN};
use saber_mem::pack::writer::{write_pack, PackItem};
use saber_mem::pack::{Dtype, ShardKind, LAYOUT_RAW};
use serde_json::json;

/// Added pack member directory.
pub const DIR: &str = "vision";
/// Member manifest file.
pub const ENTRY: &str = "vision.json";
/// Replicated across both TP2/EP2 ranks.
pub const RANKS: u32 = 2;
/// Bytes per output embedding row (`[2048]` BF16).
pub const ROW_BYTES: u64 = (QWEN4_OUT_HIDDEN as u64) * 2;

// ---------------------------------------------------------------------------
// Minimal GGUF v3 reader + mmproj-F32 -> Saber BF16 vision pack converter
// ---------------------------------------------------------------------------

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_BF16: u32 = 30;

#[derive(Debug, Clone)]
struct GgufTensor {
    name: String,
    dims: Vec<u64>, // GGUF order: [ne0, ne1, ...] (fastest dim first)
    ty: u32,
    offset: u64,
}

#[derive(Debug)]
struct GgufFile {
    alignment: u64,
    data_offset: u64,
    kvs_u32: BTreeMap<String, u32>,
    tensors: BTreeMap<String, GgufTensor>,
}

fn read_u8<R: Read>(r: &mut R) -> anyhow::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_u16<R: Read>(r: &mut R) -> anyhow::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32<R: Read>(r: &mut R) -> anyhow::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> anyhow::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_string<R: Read>(r: &mut R) -> anyhow::Result<String> {
    let n = read_u64(r)? as usize;
    ensure!(n <= 64 * 1024 * 1024, "GGUF string too long: {n}");
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8(buf)?)
}

fn skip_gguf_val<R: Read>(r: &mut R, ty: u32) -> anyhow::Result<Option<u32>> {
    Ok(match ty {
        0 => Some(u32::from(read_u8(r)?)),
        1 => {
            let _ = read_u8(r)?;
            None
        }
        2 => Some(u32::from(read_u16(r)?)),
        3 => {
            let _ = read_u16(r)?;
            None
        }
        4 => Some(read_u32(r)?),
        5 => {
            let v = read_u32(r)? as i32;
            u32::try_from(v).ok()
        }
        6 => {
            let _ = read_u32(r)?;
            None
        }
        7 => {
            let _ = read_u8(r)?;
            None
        }
        8 => {
            let _ = read_string(r)?;
            None
        }
        9 => {
            let elem_ty = read_u32(r)?;
            let len = read_u64(r)?;
            for _ in 0..len {
                let _ = skip_gguf_val(r, elem_ty)?;
            }
            None
        }
        10 => u32::try_from(read_u64(r)?).ok(),
        11 | 12 => {
            let _ = read_u64(r)?;
            None
        }
        other => bail!("unsupported GGUF value type {other}"),
    })
}

fn parse_gguf(path: &Path) -> anyhow::Result<GgufFile> {
    let mut r = BufReader::new(File::open(path).with_context(|| path.display().to_string())?);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    ensure!(&magic == GGUF_MAGIC, "{}: not a GGUF file", path.display());
    let ver = read_u32(&mut r)?;
    ensure!(ver == 2 || ver == 3, "unsupported GGUF version {ver}");
    let n_tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;

    let mut kvs_u32 = BTreeMap::new();
    for _ in 0..n_kv {
        let key = read_string(&mut r)?;
        let ty = read_u32(&mut r)?;
        if let Some(v) = skip_gguf_val(&mut r, ty)? {
            kvs_u32.insert(key, v);
        }
    }
    let alignment = u64::from(kvs_u32.get("general.alignment").copied().unwrap_or(32));
    ensure!(alignment > 0 && alignment.is_power_of_two(), "bad GGUF alignment {alignment}");

    let mut tensors = BTreeMap::new();
    for _ in 0..n_tensors {
        let name = read_string(&mut r)?;
        let ndims = read_u32(&mut r)? as usize;
        let mut dims = Vec::with_capacity(ndims);
        for _ in 0..ndims {
            dims.push(read_u64(&mut r)?);
        }
        let ty = read_u32(&mut r)?;
        let offset = read_u64(&mut r)?;
        tensors.insert(name.clone(), GgufTensor { name, dims, ty, offset });
    }
    let pos = r.stream_position()?;
    let data_offset = pos.div_ceil(alignment) * alignment;
    Ok(GgufFile {
        alignment,
        data_offset,
        kvs_u32,
        tensors,
    })
}

/// IEEE 754 round-to-nearest-even `f32 -> bf16`.
#[inline]
pub fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        // NaN: quieten and preserve payload
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from((h >> 15) & 1) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x3FF);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn read_gguf_tensor_bf16(file: &mut File, hdr: &GgufFile, t: &GgufTensor) -> anyhow::Result<Vec<u8>> {
    let nelem: usize = t
        .dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .context("GGUF tensor element count overflow")?;
    file.seek(SeekFrom::Start(hdr.data_offset + t.offset))?;
    match t.ty {
        GGML_TYPE_BF16 => {
            let mut raw = vec![0u8; nelem * 2];
            file.read_exact(&mut raw)?;
            Ok(raw)
        }
        GGML_TYPE_F32 => {
            let mut raw = vec![0u8; nelem * 4];
            file.read_exact(&mut raw)?;
            let mut out = Vec::with_capacity(nelem * 2);
            for chunk in raw.chunks_exact(4) {
                let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.extend_from_slice(&f32_to_bf16_rne(f).to_le_bytes());
            }
            Ok(out)
        }
        GGML_TYPE_F16 => {
            let mut raw = vec![0u8; nelem * 2];
            file.read_exact(&mut raw)?;
            let mut out = Vec::with_capacity(nelem * 2);
            for chunk in raw.chunks_exact(2) {
                let h = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.extend_from_slice(&f32_to_bf16_rne(f16_to_f32(h)).to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("tensor `{}` has unsupported GGUF dtype {other} (expected F32/F16/BF16)", t.name),
    }
}

/// Map one HF `model.visual.*` record name to its GGUF mmproj tensor name.
/// (`model.visual.patch_embed.proj.weight` is special: it merges `v.patch_embd.weight` + `.1`.)
pub fn hf_to_gguf_name(hf: &str) -> anyhow::Result<String> {
    let mapped = match hf {
        "model.visual.patch_embed.proj.bias" => "v.patch_embd.bias".to_owned(),
        "model.visual.pos_embed.weight" => "v.position_embd.weight".to_owned(),
        "model.visual.merger.norm.weight" => "v.post_ln.weight".to_owned(),
        "model.visual.merger.norm.bias" => "v.post_ln.bias".to_owned(),
        "model.visual.merger.linear_fc1.weight" => "mm.0.weight".to_owned(),
        "model.visual.merger.linear_fc1.bias" => "mm.0.bias".to_owned(),
        "model.visual.merger.linear_fc2.weight" => "mm.2.weight".to_owned(),
        "model.visual.merger.linear_fc2.bias" => "mm.2.bias".to_owned(),
        other => {
            let rest = other
                .strip_prefix("model.visual.blocks.")
                .with_context(|| format!("unexpected vision record name `{other}`"))?;
            let (blk, suffix) = rest
                .split_once('.')
                .with_context(|| format!("malformed block vision record `{other}`"))?;
            let g_suffix = match suffix {
                "norm1.weight" => "ln1.weight",
                "norm1.bias" => "ln1.bias",
                "norm2.weight" => "ln2.weight",
                "norm2.bias" => "ln2.bias",
                "attn.qkv.weight" => "attn_qkv.weight",
                "attn.qkv.bias" => "attn_qkv.bias",
                "attn.proj.weight" => "attn_out.weight",
                "attn.proj.bias" => "attn_out.bias",
                "mlp.linear_fc1.weight" => "ffn_up.weight",
                "mlp.linear_fc1.bias" => "ffn_up.bias",
                "mlp.linear_fc2.weight" => "ffn_down.weight",
                "mlp.linear_fc2.bias" => "ffn_down.bias",
                _ => bail!("unrecognized block vision tensor suffix `{suffix}` in `{other}`"),
            };
            format!("v.blk.{blk}.{g_suffix}")
        }
    };
    Ok(mapped)
}

/// Interleave `t=0` (`v.patch_embd.weight`) and `t=1` (`v.patch_embd.weight.1`), each shaped
/// `[out_c, in_c, kh, kw]` in row-major BF16 (GGUF `[kw, kh, in_c, out_c]`), into the HF
/// `[out_c, in_c, 2, kh, kw]` Conv3D kernel layout.
pub fn merge_patch_embed_bf16(
    t0: &[u8],
    t1: &[u8],
    out_c: usize,
    in_c: usize,
    kh: usize,
    kw: usize,
) -> anyhow::Result<Vec<u8>> {
    let slice_bytes = kh * kw * 2;
    let expected = out_c * in_c * slice_bytes;
    ensure!(
        t0.len() == expected && t1.len() == expected,
        "patch_embd byte mismatch: t0={}, t1={}, expected={expected}",
        t0.len(),
        t1.len()
    );
    let mut merged = Vec::with_capacity(expected * 2);
    for idx in 0..(out_c * in_c) {
        let off = idx * slice_bytes;
        merged.extend_from_slice(&t0[off..off + slice_bytes]);
        merged.extend_from_slice(&t1[off..off + slice_bytes]);
    }
    Ok(merged)
}

/// Convert a standalone `mmproj-F32.gguf` into `<pack>/vision/{rank0.pack,rank1.pack,vision.json}`.
/// Refuses to overwrite an existing vision member unless `force` is true.
pub fn build_from_gguf(pack: &Path, gguf_path: &Path, force: bool) -> anyhow::Result<u64> {
    let rules = VisionRules::qwen4()?;
    let m = &rules.model;
    let dir = pack.join(DIR);
    if !force {
        for r in 0..RANKS {
            let f = dir.join(format!("rank{r}.pack"));
            ensure!(
                !f.exists(),
                "{}: vision member already exists (pass --force to overwrite)",
                f.display()
            );
        }
    }

    let hdr = parse_gguf(gguf_path)?;
    // Verify the GGUF matches Qwen4's VisionRules geometry.
    if let Some(&proj) = hdr.kvs_u32.get("clip.vision.projection_dim") {
        ensure!(
            proj == m.out_hidden,
            "GGUF clip.vision.projection_dim={proj} != Qwen4 out_hidden={}",
            m.out_hidden
        );
    }
    if let Some(&depth) = hdr.kvs_u32.get("clip.vision.block_count") {
        ensure!(depth == m.depth, "GGUF block_count={depth} != {}", m.depth);
    }
    if let Some(&hidden) = hdr.kvs_u32.get("clip.vision.embedding_length") {
        ensure!(hidden == m.hidden, "GGUF embedding_length={hidden} != {}", m.hidden);
    }
    if let Some(&ffn) = hdr.kvs_u32.get("clip.vision.feed_forward_length") {
        ensure!(ffn == m.intermediate, "GGUF ffn={ffn} != {}", m.intermediate);
    }
    if let Some(&heads) = hdr.kvs_u32.get("clip.vision.attention.head_count") {
        ensure!(heads == m.heads, "GGUF heads={heads} != {}", m.heads);
    }

    let mut file = File::open(gguf_path)?;
    let names = rules.records();
    let mut recs: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(names.len());
    for hf_name in names {
        if hf_name == "model.visual.patch_embed.proj.weight" {
            let t0_meta = hdr
                .tensors
                .get("v.patch_embd.weight")
                .context("GGUF missing v.patch_embd.weight")?;
            let t1_meta = hdr
                .tensors
                .get("v.patch_embd.weight.1")
                .context("GGUF missing v.patch_embd.weight.1")?;
            let want_gguf = vec![
                u64::from(m.patch),
                u64::from(m.patch),
                u64::from(m.in_channels),
                u64::from(m.hidden),
            ];
            ensure!(
                t0_meta.dims == want_gguf && t1_meta.dims == want_gguf,
                "patch_embd dims mismatch: t0={:?} t1={:?} want={want_gguf:?}",
                t0_meta.dims,
                t1_meta.dims
            );
            let b0 = read_gguf_tensor_bf16(&mut file, &hdr, t0_meta)?;
            let b1 = read_gguf_tensor_bf16(&mut file, &hdr, t1_meta)?;
            let merged = merge_patch_embed_bf16(
                &b0,
                &b1,
                m.hidden as usize,
                m.in_channels as usize,
                m.patch as usize,
                m.patch as usize,
            )?;
            let shape = vec![
                u64::from(m.hidden),
                u64::from(m.in_channels),
                u64::from(m.temporal_patch),
                u64::from(m.patch),
                u64::from(m.patch),
            ];
            recs.push((hf_name, shape, merged));
        } else {
            let gname = hf_to_gguf_name(&hf_name)?;
            let t = hdr
                .tensors
                .get(&gname)
                .with_context(|| format!("GGUF missing `{gname}` (for `{hf_name}`)"))?;
            let mut shape = t.dims.clone();
            shape.reverse(); // GGUF [ne0, ne1, ...] -> HF row-major [..., ne1, ne0]
            let bytes = read_gguf_tensor_bf16(&mut file, &hdr, t)?;
            recs.push((hf_name, shape, bytes));
        }
    }

    if let Some((_, s, _)) = recs
        .iter()
        .find(|(n, _, _)| n == "model.visual.merger.linear_fc2.weight")
    {
        ensure!(
            s.first().copied() == Some(u64::from(m.out_hidden)),
            "merger.linear_fc2.weight shape {s:?} != out_hidden {}",
            m.out_hidden
        );
    }

    std::fs::create_dir_all(&dir)?;
    let items: Vec<PackItem> = recs
        .iter()
        .map(|(n, s, b)| PackItem {
            name: n.clone(),
            dtype: Dtype::BF16,
            shape: s.clone(),
            shard_kind: ShardKind::Replicated,
            layout_id: LAYOUT_RAW,
            data: b.clone(),
        })
        .collect();
    let mut file_bytes = 0u64;
    for r in 0..RANKS {
        let f = dir.join(format!("rank{r}.pack"));
        let tmp = dir.join(format!("rank{r}.pack.tmp"));
        file_bytes = write_pack(&tmp, RANKS, r, [0u8; 32], [0u8; 32], &items)
            .with_context(|| tmp.display().to_string())?;
        std::fs::rename(&tmp, &f)?;
    }

    let payload: u64 = recs.iter().map(|(_, _, b)| b.len() as u64).sum();
    let doc = json!({
        "member": DIR,
        "class": "vision",
        "model": "qwen4_moe",
        "rules": rules.name,
        "out_hidden": m.out_hidden,
        "source_gguf": gguf_path,
        "gguf_alignment": hdr.alignment,
        "dtype": "bf16",
        "replicated": true,
        "records": recs.iter().map(|(n, s, b)| json!({
            "name": n, "shape": s, "length": b.len(), "sha256": sha256_hex(b)
        })).collect::<Vec<_>>(),
        "payload_bytes": payload,
        "file_bytes_per_rank": file_bytes,
        "files": (0..RANKS).map(|r| format!("{DIR}/rank{r}.pack")).collect::<Vec<_>>(),
    });
    std::fs::write(dir.join(ENTRY), serde_json::to_vec_pretty(&doc)?)?;
    println!(
        "qwen4-pack-vision: {} records, payload {:.1} MiB, {:.1} MiB/rank -> {}",
        recs.len(),
        payload as f64 / (1024.0 * 1024.0),
        file_bytes as f64 / (1024.0 * 1024.0),
        dir.display()
    );
    Ok(file_bytes)
}

// ---------------------------------------------------------------------------
// Image metadata + TP2 IPC framing
// ---------------------------------------------------------------------------

/// Per-request image layout sent from rank 0 to rank 1 alongside the pixels.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Qwen4ImgFacts {
    pub prompt_len: u32,
    pub spans: Vec<[u32; 5]>, // [start, tokens, grid_h, grid_w, src_row]
}

impl Qwen4ImgFacts {
    pub fn from_prompt(ids: &[u32], grids: &[[u32; 3]]) -> anyhow::Result<Self> {
        let spans = saber_exec::mrope::image_spans(ids, saber_vision_input::IMAGE_PAD_ID, grids)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Self {
            prompt_len: ids.len() as u32,
            spans: spans
                .iter()
                .map(|s| [s.start, s.tokens, s.grid_h, s.grid_w, s.src_row])
                .collect(),
        })
    }

    #[must_use]
    pub fn mrope(&self) -> MropePositions {
        let spans: Vec<ImageSpan> = self
            .spans
            .iter()
            .map(|s| ImageSpan {
                start: s[0],
                tokens: s[1],
                grid_h: s[2],
                grid_w: s[3],
                src_row: s[4],
            })
            .collect();
        mrope_positions(self.prompt_len, &spans)
    }
}

/// Pack `(facts, grids, pixels)` into a single compact binary frame for rank0 -> rank1 IPC.
pub fn encode_vision_frame(
    facts: &Qwen4ImgFacts,
    grids: &[[u32; 3]],
    pixels: &[f32],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + facts.spans.len() * 20 + grids.len() * 12 + pixels.len() * 4);
    out.extend_from_slice(&facts.prompt_len.to_le_bytes());
    out.extend_from_slice(&(facts.spans.len() as u32).to_le_bytes());
    out.extend_from_slice(&(grids.len() as u32).to_le_bytes());
    out.extend_from_slice(&(pixels.len() as u32).to_le_bytes());
    for s in &facts.spans {
        for &v in s {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for g in grids {
        for &v in g {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for &p in pixels {
        out.extend_from_slice(&p.to_le_bytes());
    }
    out
}

pub fn decode_vision_frame(frame: &[u8]) -> anyhow::Result<(Qwen4ImgFacts, Vec<[u32; 3]>, Vec<f32>)> {
    ensure!(frame.len() >= 16, "vision IPC frame too short: {}", frame.len());
    let prompt_len = u32::from_le_bytes(frame[0..4].try_into()?);
    let n_spans = u32::from_le_bytes(frame[4..8].try_into()?) as usize;
    let n_grids = u32::from_le_bytes(frame[8..12].try_into()?) as usize;
    let n_pixels = u32::from_le_bytes(frame[12..16].try_into()?) as usize;
    let need = 16 + n_spans * 20 + n_grids * 12 + n_pixels * 4;
    ensure!(
        frame.len() == need,
        "vision IPC frame len mismatch: {} vs {need}",
        frame.len()
    );
    let mut off = 16;
    let mut spans = Vec::with_capacity(n_spans);
    for _ in 0..n_spans {
        let mut s = [0u32; 5];
        for slot in &mut s {
            *slot = u32::from_le_bytes(frame[off..off + 4].try_into()?);
            off += 4;
        }
        spans.push(s);
    }
    let mut grids = Vec::with_capacity(n_grids);
    for _ in 0..n_grids {
        let mut g = [0u32; 3];
        for slot in &mut g {
            *slot = u32::from_le_bytes(frame[off..off + 4].try_into()?);
            off += 4;
        }
        grids.push(g);
    }
    let mut pixels = Vec::with_capacity(n_pixels);
    for _ in 0..n_pixels {
        pixels.push(f32::from_le_bytes(frame[off..off + 4].try_into()?));
        off += 4;
    }
    Ok((Qwen4ImgFacts { prompt_len, spans }, grids, pixels))
}

// ---------------------------------------------------------------------------
// Resident Qwen4 vision tower executor
// ---------------------------------------------------------------------------

/// Greedy per-image batching so multi-image prompts never overflow the tower arena.
pub fn tower_groups(grids: &[[u32; 3]], max_patches: u32) -> anyhow::Result<Vec<std::ops::Range<usize>>> {
    let cap = u64::from(max_patches);
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let mut open = 0u64;
    for (i, g) in grids.iter().enumerate() {
        let p = u64::from(g[0]) * u64::from(g[1]) * u64::from(g[2]);
        ensure!(
            p <= cap,
            "vision: image {i} of {p} patches ({}x{}) exceeds tower arena of {max_patches} patches",
            g[1],
            g[2]
        );
        match out.last_mut() {
            Some(r) if open + p <= cap => {
                r.end = i + 1;
                open += p;
            }
            _ => {
                out.push(i..i + 1);
                open = p;
            }
        }
    }
    Ok(out)
}

pub struct Qwen4Vision<'h> {
    pub tier: saber_engine::vision::VisionTier<'h>,
    table: saber_exec::loader::FunctionTable<'h>,
    launcher: saber_exec::Launcher,
    pub epoch: u64,
    out: Option<saber_exec::vision::VisionOut>,
    host: Option<(Vec<u8>, u32)>,
    kin: usize,
}

impl<'h> Qwen4Vision<'h> {
    pub fn pack_has_vision(pack: &Path) -> bool {
        pack.join(DIR).join("rank0.pack").exists() && pack.join(DIR).join("rank1.pack").exists()
    }

    pub fn boot(
        hip: &'h saber_hip::HipThread,
        table: saber_exec::loader::FunctionTable<'h>,
        pack: &Path,
        rank: u32,
        max_patches: u32,
    ) -> anyhow::Result<Self> {
        let rules = VisionRules::qwen4()?;
        ensure!(
            u64::from(rules.model.out_hidden) * 2 == ROW_BYTES,
            "Qwen4 vision out_hidden {} mismatch",
            rules.model.out_hidden
        );
        let f = pack.join(DIR).join(format!("rank{rank}.pack"));
        ensure!(
            f.exists(),
            "{}: missing Qwen4 vision pack (build with `saber qwen4-pack-vision`)",
            f.display()
        );
        let kin = (rules.model.in_channels
            * rules.model.temporal_patch
            * rules.model.patch
            * rules.model.patch) as usize;
        let tier = saber_engine::vision::boot_vision_in(hip, &f, rank, RANKS, max_patches, rules, None)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let counters = saber_exec::LaunchCounters::new();
        Ok(Self {
            tier,
            table,
            launcher: saber_exec::Launcher::new(format!("qwen4.vision.r{rank}"), &counters),
            epoch: 0,
            out: None,
            host: None,
            kin,
        })
    }

    pub fn encode(
        &mut self,
        hip: &saber_hip::HipThread,
        stream: &saber_hip::Stream,
        grids: &[[u32; 3]],
        pixels: &[f32],
    ) -> anyhow::Result<(u64, u32)> {
        self.epoch += 1;
        self.out = None;
        self.host = None;
        let groups = tower_groups(grids, self.tier.exec.layout().max_patches)?;
        if groups.len() > 1 {
            let tokens = self.encode_split(hip, stream, grids, pixels, &groups)?;
            return Ok((self.epoch, tokens));
        }
        let g: Vec<Grid> = grids
            .iter()
            .map(|x| Grid { t: x[0], h: x[1], w: x[2] })
            .collect();
        let ctx = saber_exec::LaunchCtx::new(hip, &self.table);
        let o = self
            .tier
            .exec
            .run(&ctx, &mut self.launcher, stream, &g, pixels, false)
            .map_err(|e| anyhow::anyhow!("qwen4 vision: {e}"))?;
        hip.sync_stream(stream)?;
        let tokens = o.tokens;
        self.out = Some(o);
        Ok((self.epoch, tokens))
    }

    fn encode_split(
        &mut self,
        hip: &saber_hip::HipThread,
        stream: &saber_hip::Stream,
        grids: &[[u32; 3]],
        pixels: &[f32],
        groups: &[std::ops::Range<usize>],
    ) -> anyhow::Result<u32> {
        let g: Vec<Grid> = grids
            .iter()
            .map(|x| Grid { t: x[0], h: x[1], w: x[2] })
            .collect();
        let all: usize = g.iter().map(|x| x.patches() as usize).sum();
        ensure!(
            pixels.len() == all * self.kin,
            "qwen4 vision: {} pixel values for {all} patches x {} (want {})",
            pixels.len(),
            self.kin,
            all * self.kin
        );
        let ctx = saber_exec::LaunchCtx::new(hip, &self.table);
        let mut rows: Vec<u8> = Vec::new();
        let mut tokens = 0u32;
        let mut px0 = 0usize;
        for r in groups {
            let gg = &g[r.clone()];
            let n = gg.iter().map(|x| x.patches() as usize).sum::<usize>() * self.kin;
            let o = self
                .tier
                .exec
                .run(&ctx, &mut self.launcher, stream, gg, &pixels[px0..px0 + n], false)
                .map_err(|e| anyhow::anyhow!("qwen4 vision split: {e}"))?;
            hip.sync_stream(stream)?;
            let at = rows.len();
            rows.resize(at + o.bytes as usize, 0);
            self.tier
                .exec
                .download(hip, stream, o.offset, &mut rows[at..])
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            px0 += n;
            tokens += o.tokens;
        }
        ensure!(
            rows.len() as u64 == u64::from(tokens) * ROW_BYTES,
            "qwen4 vision: split rows {} B != {tokens} * {ROW_BYTES}",
            rows.len()
        );
        self.host = Some((rows, tokens));
        Ok(tokens)
    }

    pub fn scatter(
        &self,
        hip: &saber_hip::HipThread,
        stream: &saber_hip::Stream,
        epoch: u64,
        runs: &[ScatterRun],
        dst: &saber_hip::DevicePtr,
    ) -> anyhow::Result<()> {
        if runs.is_empty() {
            return Ok(());
        }
        if let Some((rows, tokens)) = self.host.as_ref().filter(|_| self.epoch == epoch) {
            for r in runs {
                ensure!(
                    r.src_row + r.rows <= *tokens,
                    "qwen4 vision: rows {}..{} past split run's {tokens} tokens",
                    r.src_row,
                    r.src_row + r.rows
                );
                let a = (u64::from(r.src_row) * ROW_BYTES) as usize;
                let n = (u64::from(r.rows) * ROW_BYTES) as usize;
                hip.memcpy_h2d_at_blocking(
                    dst,
                    u64::from(r.dst_row) * ROW_BYTES,
                    &rows[a..a + n],
                    stream,
                )?;
            }
            return Ok(());
        }
        let o = self.out.filter(|_| self.epoch == epoch).with_context(|| {
            format!(
                "qwen4 vision: chunk wants epoch {epoch}, arena holds {}",
                self.epoch
            )
        })?;
        for r in runs {
            ensure!(
                r.src_row + r.rows <= o.tokens,
                "qwen4 vision: rows {}..{} past run's {} tokens",
                r.src_row,
                r.src_row + r.rows,
                o.tokens
            );
            hip.memcpy_d2d_blocking(
                dst,
                u64::from(r.dst_row) * ROW_BYTES,
                self.tier.exec.arena(),
                o.offset + u64::from(r.src_row) * ROW_BYTES,
                u64::from(r.rows) * ROW_BYTES,
                stream,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_to_gguf_covers_all_qwen4_vision_records() {
        let rules = VisionRules::qwen4().unwrap();
        let records = rules.records();
        assert_eq!(records.len(), 333);
        for name in &records {
            if name == "model.visual.patch_embed.proj.weight" {
                continue;
            }
            let g = hf_to_gguf_name(name).unwrap();
            assert!(!g.is_empty(), "{name}");
        }
        assert_eq!(hf_to_gguf_name("model.visual.merger.linear_fc2.weight").unwrap(), "mm.2.weight");
        assert_eq!(hf_to_gguf_name("model.visual.blocks.26.attn.qkv.weight").unwrap(), "v.blk.26.attn_qkv.weight");
    }

    #[test]
    fn merge_patch_embed_interleaves_temporal_slices_exact() {
        // out_c=2, in_c=1, kh=2, kw=1 -> 2 bf16 values = 4 bytes per (out_c, in_c) slice
        let t0 = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        let t1 = vec![11u8, 12, 13, 14, 15, 16, 17, 18];
        let merged = merge_patch_embed_bf16(&t0, &t1, 2, 1, 2, 1).unwrap();
        assert_eq!(
            merged,
            vec![1, 2, 3, 4, 11, 12, 13, 14, 5, 6, 7, 8, 15, 16, 17, 18]
        );
    }

    #[test]
    fn vision_ipc_frame_and_mrope_roundtrip() {
        let pad = saber_vision_input::IMAGE_PAD_ID;
        let mut ids = vec![10u32, 11, 12];
        ids.extend(std::iter::repeat_n(pad, 16)); // grid 1x8x8 -> 16 tokens
        ids.extend([13, 14]);
        let grids = vec![[1u32, 8, 8]];
        let facts = Qwen4ImgFacts::from_prompt(&ids, &grids).unwrap();
        let pixels = vec![0.25f32; 8];
        let frame = encode_vision_frame(&facts, &grids, &pixels);
        let (f2, g2, p2) = decode_vision_frame(&frame).unwrap();
        assert_eq!(f2, facts);
        assert_eq!(g2, grids);
        assert_eq!(p2, pixels);
        let mr = f2.mrope();
        // Text before image: (0,0,0), (1,1,1), (2,2,2)
        assert_eq!(mr.at(2), [2, 2, 2]);
        // Image token 0 (merged r=0, c=0): (3, 3, 3); token 1 (r=0, c=1): (3, 3, 4)
        assert_eq!(mr.at(3), [3, 3, 3]);
        assert_eq!(mr.at(4), [3, 3, 4]);
        // Text after image (pos 19): delta = 4 - 16 = -12 -> 7
        assert_eq!(mr.at(19), [7, 7, 7]);
        let runs = mr.scatter_runs(0, 21);
        assert_eq!(runs.len(), 1);
        assert_eq!((runs[0].dst_row, runs[0].src_row, runs[0].rows), (3, 0, 16));
    }
}
