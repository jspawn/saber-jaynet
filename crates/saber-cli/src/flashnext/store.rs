//! Weight bytes for the Flash-Next executor: whole checkpoint tensors (TP=1, gate A: the harness
//! reads the checkpoint the same way) and FN2's pack records (TP=2: each rank's `dense.json` +
//! `aliases.json`, then `shared/`), every record checked against its sha256 as FN9b did.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{bail, ensure, Context};
use saber_kernels::manifest::sha256_hex;
use saber_mem::exl3::Exl3Ckpt;
use saber_mem::fitq::{bf16_bytes_to_f32_bytes, FitqFile};
use serde_json::Value;

/// One safetensors tensor: file, absolute byte range, dtype, shape.
#[derive(Debug, Clone)]
pub struct TensorLoc {
    pub file: String,
    pub begin: u64,
    pub end: u64,
    pub dtype: String,
    pub shape: Vec<u64>,
}

/// The checkpoint by tensor name (index + lazily parsed shard headers).
#[derive(Debug)]
pub struct Ckpt {
    pub dir: PathBuf,
    map: HashMap<String, String>,
    shards: Mutex<HashMap<String, HashMap<String, TensorLoc>>>,
}

impl Ckpt {
    pub fn open(dir: &Path) -> anyhow::Result<Ckpt> {
        let idx: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("model.safetensors.index.json"))
                .with_context(|| format!("{}/model.safetensors.index.json", dir.display()))?,
        )?;
        let map = idx["weight_map"]
            .as_object()
            .context("weight_map")?
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
            .collect();
        Ok(Ckpt {
            dir: dir.to_path_buf(),
            map,
            shards: Mutex::new(HashMap::new()),
        })
    }

    fn shard(&self, file: &str) -> anyhow::Result<HashMap<String, TensorLoc>> {
        let mut g = self.shards.lock().expect("shard map");
        if let Some(s) = g.get(file) {
            return Ok(s.clone());
        }
        let f = File::open(self.dir.join(file)).with_context(|| file.to_string())?;
        let mut n = [0u8; 8];
        f.read_exact_at(&mut n, 0)?;
        let hl = u64::from_le_bytes(n);
        let mut h = vec![0u8; hl as usize];
        f.read_exact_at(&mut h, 8)?;
        let v: Value = serde_json::from_slice(&h)?;
        let base = 8 + hl;
        let mut out = HashMap::new();
        for (k, t) in v.as_object().context("safetensors header")? {
            if k == "__metadata__" {
                continue;
            }
            let off = t["data_offsets"].as_array().context("data_offsets")?;
            out.insert(
                k.clone(),
                TensorLoc {
                    file: file.to_string(),
                    begin: base + off[0].as_u64().context("off")?,
                    end: base + off[1].as_u64().context("off")?,
                    dtype: t["dtype"].as_str().unwrap_or_default().to_string(),
                    shape: t["shape"]
                        .as_array()
                        .context("shape")?
                        .iter()
                        .filter_map(Value::as_u64)
                        .collect(),
                },
            );
        }
        g.insert(file.to_string(), out.clone());
        Ok(out)
    }

    pub fn loc(&self, name: &str) -> anyhow::Result<TensorLoc> {
        let file = self
            .map
            .get(name)
            .with_context(|| format!("{name}: not in the checkpoint index"))?;
        self.shard(file)?
            .get(name)
            .cloned()
            .with_context(|| format!("{name}: not in {file}"))
    }

    /// The raw bytes of a tensor.
    pub fn raw(&self, name: &str) -> anyhow::Result<Vec<u8>> {
        let t = self.loc(name)?;
        let f = File::open(self.dir.join(&t.file))?;
        let mut b = vec![0u8; (t.end - t.begin) as usize];
        f.read_exact_at(&mut b, t.begin)?;
        Ok(b)
    }

    /// A bf16 tensor's raw bytes (refuses another dtype).
    pub fn bf16(&self, name: &str) -> anyhow::Result<Vec<u8>> {
        let t = self.loc(name)?;
        ensure!(t.dtype == "BF16", "{name}: {} (want BF16)", t.dtype);
        ensure!(
            t.end - t.begin == 2 * t.shape.iter().product::<u64>(),
            "{name}: extent != shape"
        );
        self.raw(name)
    }

    /// A bf16 tensor widened to f32 bytes (exact), as the harness's `ck.f32` does.
    pub fn f32_from_bf16(&self, name: &str) -> anyhow::Result<Vec<u8>> {
        let b = self.bf16(name)?;
        Ok(b.chunks_exact(2)
            .flat_map(|c| (u32::from(u16::from_le_bytes([c[0], c[1]])) << 16).to_le_bytes())
            .collect())
    }
}

/// FN2's pack records: rank r's `dense.json` + `aliases.json`, and `shared/dense.json`.
#[derive(Debug)]
pub struct PackRecs {
    pub dir: PathBuf,
    pub ckpt_dir: PathBuf,
    ranks: [HashMap<String, Value>; 2],
    shared: HashMap<String, Value>,
    /// FN121 (`--fn-ple-prefetch embed`): the whole token-embedding table in host RAM (the two
    /// ranks' identity records' bytes, rank 0's then rank 1's = row `t` at `t x 5,120`), read once
    /// at boot; [`embed_rows`] copies from it instead of a page-cache read of the checkpoint file.
    emb_ram: EmbRam,
    /// FITQ-I4 (`--fn-ple-fmt int8row`): the FITQ container's int8row embedding in host RAM
    /// (`u` [V][H] + fp16 scale [V]); [`embed_rows`] dequantizes a row on the gather.
    emb_i8: EmbI8,
    /// Native FITQ `packedrow` embedding in host RAM (`streams`, `scale`, `code`, `unit`, `row_bytes`);
    /// [`embed_rows`] decodes rows on the fly across all trellis codes `{t2..t6}`.
    emb_pr: EmbPackedRow,
    /// Native FITQ container (Option A zero-repack direct boot).
    fitq: Option<Arc<FitqFile>>,
    /// Native EXL3 v2 checkpoint directory (zero-repack direct boot).
    exl3: Option<Arc<Exl3Ckpt>>,
    /// Tensor-parallel degree (`2` default, `1` for single-GPU FITQ).
    tp: u32,
}

/// FITQ-I4: the int8row embedding table (its `Debug` prints the size, never the bytes).
#[derive(Default)]
pub struct EmbI8(std::sync::OnceLock<(Vec<u8>, Vec<u16>)>);

impl std::fmt::Debug for EmbI8 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "EmbI8({:?} B)",
            self.0.get().map(|(u, s)| u.len() + 2 * s.len())
        )
    }
}

/// Native FITQ `packedrow` embedding table (`streams`, fp16 `scale`, `code`, `unit`, `row_bytes`).
#[derive(Default)]
pub struct EmbPackedRow(
    std::sync::OnceLock<(Vec<u8>, Vec<u16>, saber_mem::fitq::FitqCode, f32, usize)>,
);

impl std::fmt::Debug for EmbPackedRow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "EmbPackedRow({:?} B)",
            self.0.get().map(|(st, s, _, _, _)| st.len() + 2 * s.len())
        )
    }
}

/// FN121: the host-RAM embedding table (its `Debug` prints the size, never the bytes).
#[derive(Default)]
pub struct EmbRam(std::sync::OnceLock<Vec<u8>>);

impl std::fmt::Debug for EmbRam {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EmbRam({:?} B)", self.0.get().map(Vec::len))
    }
}

/// The embedding table's rows a rank's identity record holds (the vocab half).
pub const EMBED_HALF: u32 = 124_160;
/// QW4-WP6: one embedding row's bytes at the boot hidden (was the const `EMBED_ROW_BYTES` 5,120 =
/// Flash-Next's 2,560 bf16; 4,096 at Qwen4's 2,048).
#[must_use]
pub fn embed_row_bytes() -> u64 {
    super::exec::geo_h() * 2
}

impl PackRecs {
    pub fn open(dir: &Path, ckpt_dir: &Path) -> anyhow::Result<PackRecs> {
        let load = |p: PathBuf| -> anyhow::Result<HashMap<String, Value>> {
            let v: Value = serde_json::from_str(
                &std::fs::read_to_string(&p).with_context(|| p.display().to_string())?,
            )?;
            let mut m = HashMap::new();
            for key in ["records", "aliases"] {
                if let Some(a) = v[key].as_array() {
                    for r in a {
                        m.insert(
                            r["name"].as_str().unwrap_or_default().to_string(),
                            r.clone(),
                        );
                    }
                }
            }
            Ok(m)
        };
        let mut ranks = [HashMap::new(), HashMap::new()];
        for (r, slot) in ranks.iter_mut().enumerate() {
            *slot = load(dir.join(format!("rank{r}/dense.json")))?;
            slot.extend(load(dir.join(format!("rank{r}/aliases.json")))?);
            // FN50: the ADDITIONAL fp8 MTP expert file, when built (`saber flashnext-pack`)
            let f8 = dir.join(format!("rank{r}/{}.json", super::mtp8::STEM));
            if f8.exists() {
                slot.extend(load(f8)?);
            }
            // FN110: the ADDITIONAL MXFP4 MTP expert file, when built (`build_mtp_x4.py`)
            let x4 = dir.join(format!("rank{r}/{}.json", super::mtpx4::STEM));
            if x4.exists() {
                slot.extend(load(x4)?);
            }
            // FN61: the W4 trunk members of a `-trunk4` variant (`saber flashnext-pack --trunk w4`)
            let t4 = dir.join(format!("rank{r}/{}.json", super::trunk4::STEM));
            if t4.exists() {
                slot.extend(load(t4)?);
            }
            // FN61b: the W8 trunk members of a `-trunk8` variant (`saber flashnext-pack --trunk w8`)
            let t8 = dir.join(format!("rank{r}/{}.json", super::trunk8::STEM));
            if t8.exists() {
                slot.extend(load(t8)?);
            }
        }
        let mut shared = load(dir.join("shared/dense.json"))?;
        let t4 = dir.join(format!("shared/{}.json", super::trunk4::STEM));
        if t4.exists() {
            shared.extend(load(t4)?);
        }
        // FN108: the fp8 HC mixing matrices (`saber flashnext-pack --hc8`)
        let h8 = dir.join(format!("shared/{}.json", super::hc8::STEM));
        if h8.exists() {
            shared.extend(load(h8)?);
        }
        Ok(PackRecs {
            dir: dir.to_path_buf(),
            ckpt_dir: ckpt_dir.to_path_buf(),
            ranks,
            shared,
            emb_ram: EmbRam::default(),
            emb_i8: EmbI8::default(),
            emb_pr: EmbPackedRow::default(),
            fitq: None,
            exl3: None,
            tp: 2,
        })
    }

    /// Open a native FITQ container directly as a zero-repack weight store (TP=2 default).
    pub fn open_fitq(fitq: Arc<FitqFile>, model_dir: &Path) -> PackRecs {
        Self::open_fitq_tp(fitq, model_dir, 2)
    }

    /// Open a native FITQ container directly as a zero-repack weight store for `tp ∈ {1, 2}`.
    pub fn open_fitq_tp(fitq: Arc<FitqFile>, model_dir: &Path, tp: u32) -> PackRecs {
        PackRecs {
            dir: model_dir.to_path_buf(),
            ckpt_dir: model_dir.to_path_buf(),
            ranks: [HashMap::new(), HashMap::new()],
            shared: HashMap::new(),
            emb_ram: EmbRam::default(),
            emb_i8: EmbI8::default(),
            emb_pr: EmbPackedRow::default(),
            fitq: Some(fitq),
            exl3: None,
            tp,
        }
    }

    /// Open a native EXL3 v2 checkpoint directory directly as a zero-repack weight store (TP=2 default).
    pub fn open_exl3(exl3: Arc<Exl3Ckpt>, model_dir: &Path) -> PackRecs {
        Self::open_exl3_tp(exl3, model_dir, 2)
    }

    /// Open a native EXL3 v2 checkpoint directory directly as a zero-repack weight store for `tp ∈ {1, 2}`.
    pub fn open_exl3_tp(exl3: Arc<Exl3Ckpt>, model_dir: &Path, tp: u32) -> PackRecs {
        PackRecs {
            dir: model_dir.to_path_buf(),
            ckpt_dir: model_dir.to_path_buf(),
            ranks: [HashMap::new(), HashMap::new()],
            shared: HashMap::new(),
            emb_ram: EmbRam::default(),
            emb_i8: EmbI8::default(),
            emb_pr: EmbPackedRow::default(),
            fitq: None,
            exl3: Some(exl3),
            tp,
        }
    }

    /// Tensor-parallel degree of this pack store (`1` or `2`).
    #[must_use]
    pub fn tp(&self) -> u32 {
        self.tp
    }

    /// The underlying native FITQ container, if this store is FITQ-backed.
    #[must_use]
    pub fn fitq(&self) -> Option<&Arc<FitqFile>> {
        self.fitq.as_ref()
    }

    /// The underlying native EXL3 checkpoint, if this store is EXL3-backed.
    #[must_use]
    pub fn exl3(&self) -> Option<&Arc<Exl3Ckpt>> {
        self.exl3.as_ref()
    }

    /// Load the embedding directly from the opened FITQ container into host RAM, supporting
    /// `int8row` (zero-overhead fast path), `packedrow` (`t2..t6`), and `exact` / `plain8` / `packed`.
    pub fn embed_int8row_from_fitq(&self) -> anyhow::Result<u64> {
        if let Some((u, sc)) = self.emb_i8.0.get() {
            return Ok((u.len() + 2 * sc.len()) as u64);
        }
        if let Some((st, sc, _, _, _)) = self.emb_pr.0.get() {
            return Ok((st.len() + 2 * sc.len()) as u64);
        }
        if let Some(t) = self.emb_ram.0.get() {
            return Ok(t.len() as u64);
        }
        let fq = self
            .fitq
            .as_ref()
            .context("embed_int8row_from_fitq: not a FITQ store")?;
        let nm = "model.language_model.embed_tokens.weight";
        let t = fq.tensor(nm)?;
        ensure!(
            t.shape.len() == 2
                && t.shape[0] == u64::from(2 * EMBED_HALF)
                && t.shape[1] * 2 == embed_row_bytes(),
            "FITQ native: embedding {:?} is not [{}, {}]",
            t.shape,
            2 * EMBED_HALF,
            embed_row_bytes() / 2
        );
        match t.kind {
            saber_mem::fitq::FitqKind::Int8Row => {
                let u = fq.read_part(nm, "u8")?;
                let sb = fq.read_part(nm, "scale")?;
                let sc: Vec<u16> = sb
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                let n = (u.len() + 2 * sc.len()) as u64;
                self.emb_i8
                    .0
                    .set((u, sc))
                    .map_err(|_| anyhow::anyhow!("FITQ native: int8row embedding was set twice"))?;
                Ok(n)
            }
            saber_mem::fitq::FitqKind::PackedRow => {
                let code = t
                    .code
                    .context("FITQ native: packedrow embedding missing code")?;
                let unit = t
                    .unit
                    .context("FITQ native: packedrow embedding missing unit")?;
                let row_bytes = saber_mem::fitq::packedrow_row_bytes(code, t.shape[1] as usize);
                let st = fq.read_part(nm, "streams")?;
                let sb = fq.read_part(nm, "scale")?;
                ensure!(
                    st.len() == t.shape[0] as usize * row_bytes,
                    "FITQ native: packedrow embedding streams {} B != {} * {row_bytes}",
                    st.len(),
                    t.shape[0]
                );
                let sc: Vec<u16> = sb
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                let n = (st.len() + 2 * sc.len()) as u64;
                self.emb_pr
                    .0
                    .set((st, sc, code, unit, row_bytes))
                    .map_err(|_| {
                        anyhow::anyhow!("FITQ native: packedrow embedding was set twice")
                    })?;
                Ok(n)
            }
            saber_mem::fitq::FitqKind::Exact
            | saber_mem::fitq::FitqKind::Plain8
            | saber_mem::fitq::FitqKind::Packed => {
                let raw = fq.decode_tensor_bf16(nm)?;
                let n = raw.len() as u64;
                self.emb_ram
                    .0
                    .set(raw)
                    .map_err(|_| anyhow::anyhow!("FITQ native: RAM embedding was set twice"))?;
                Ok(n)
            }
            saber_mem::fitq::FitqKind::Signs => {
                bail!("FITQ native: unexpected kind=signs for {nm}")
            }
        }
    }

    /// FN121 (`--fn-ple-prefetch embed`): read the whole embedding table into host RAM (once;
    /// a second call is a no-op) and check `probes` rows against the file. Returns the bytes held.
    pub fn embed_to_ram(&self, probes: usize) -> anyhow::Result<u64> {
        if let Some(t) = self.emb_ram.0.get() {
            return Ok(t.len() as u64);
        }
        if self.fitq.is_some() {
            return self.embed_int8row_from_fitq();
        }
        let half = u64::from(EMBED_HALF) * embed_row_bytes();
        if let Some(exl3) = &self.exl3 {
            let (t, _) = exl3.read_bf16_bytes("model.language_model.embed_tokens.weight")?;
            ensure!(
                t.len() as u64 == 2 * half,
                "EXL3 native: embed_tokens.weight is {} B != {}",
                t.len(),
                2 * half
            );
            let n = t.len() as u64;
            self.emb_ram
                .0
                .set(t)
                .map_err(|_| anyhow::anyhow!("EXL3 native: RAM embedding table set twice"))?;
            return Ok(n);
        }
        let mut t = vec![0u8; (2 * half) as usize];
        for r in 0..2u32 {
            let (f, off, len) = self.extent(r, "model.language_model.embed_tokens.weight")?;
            ensure!(len == half, "embed record rank{r}: {len} B");
            let file = File::open(&f).with_context(|| f.display().to_string())?;
            let dst = &mut t[(u64::from(r) * half) as usize..(u64::from(r + 1) * half) as usize];
            for (k, c) in dst.chunks_mut(64 << 20).enumerate() {
                file.read_exact_at(c, off + (k as u64) * (64 << 20))?;
            }
        }
        // the copy law, checked: rows across both halves == the file path's rows
        let vocab = 2 * EMBED_HALF;
        let ids: Vec<u32> = (0..probes as u64)
            .map(|i| ((i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 17) % u64::from(vocab)) as u32)
            .chain([0, EMBED_HALF - 1, EMBED_HALF, vocab - 1])
            .collect();
        let want = embed_rows(self, &ids)?;
        let rb = embed_row_bytes() as usize;
        for (i, &id) in ids.iter().enumerate() {
            ensure!(
                t[id as usize * rb..(id as usize + 1) * rb] == want[i * rb..(i + 1) * rb],
                "FN121: the RAM embedding row {id} differs from the file's"
            );
        }
        let n = t.len() as u64;
        self.emb_ram
            .0
            .set(t)
            .map_err(|_| anyhow::anyhow!("FN121: the RAM embedding table was set twice"))?;
        Ok(n)
    }

    /// FITQ-I4 (`--fn-ple-fmt int8row`): read the FITQ container's int8row embedding (named by
    /// `ple/ple_index.json`'s `sources.fitq_int8row.embedding`: file, u8_offset, scale_offset, rows,
    /// dim) into host RAM. Returns the bytes held. The container's hashes were checked at import.
    pub fn embed_int8row_to_ram(&self, ple_index: &Path) -> anyhow::Result<u64> {
        if let Some((u, sc)) = self.emb_i8.0.get() {
            return Ok((u.len() + 2 * sc.len()) as u64);
        }
        let v: Value = serde_json::from_str(&std::fs::read_to_string(ple_index)?)?;
        let e = &v["sources"]["fitq_int8row"]["embedding"];
        let file = PathBuf::from(e["file"].as_str().context("fitq_int8row.embedding.file")?);
        let num = |k: &str| {
            e[k].as_u64()
                .with_context(|| format!("fitq_int8row.embedding.{k}"))
        };
        let (rows, dim) = (num("rows")?, num("dim")?);
        ensure!(
            rows == u64::from(2 * EMBED_HALF) && dim * 2 == embed_row_bytes(),
            "FITQ-I4: int8row embedding [{rows}, {dim}] is not the boot's [{}, {}]",
            2 * EMBED_HALF,
            embed_row_bytes() / 2
        );
        let fh = File::open(&file).with_context(|| file.display().to_string())?;
        let mut u = vec![0u8; (rows * dim) as usize];
        let off = num("u8_offset")?;
        for (k, c) in u.chunks_mut(64 << 20).enumerate() {
            fh.read_exact_at(c, off + (k as u64) * (64 << 20))?;
        }
        let mut sb = vec![0u8; (rows * 2) as usize];
        fh.read_exact_at(&mut sb, num("scale_offset")?)?;
        let sc: Vec<u16> = sb
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let n = (u.len() + 2 * sc.len()) as u64;
        self.emb_i8
            .0
            .set((u, sc))
            .map_err(|_| anyhow::anyhow!("FITQ-I4: the int8row embedding was set twice"))?;
        Ok(n)
    }

    /// Wave 2B: expose the resident int8row embedding table (`u8 [V * D]`, `fp16 [V]`) for
    /// zero-VRAM pinned UVA GPU dequantization in DFlash2 issue-ahead.
    #[must_use]
    pub fn emb_i8_slices(&self) -> Option<(&[u8], &[u16])> {
        self.emb_i8
            .0
            .get()
            .map(|(u, sc)| (u.as_slice(), sc.as_slice()))
    }

    /// The record `name` for `rank` (the rank's own first, then `shared/`), and where it lives.
    pub fn record(&self, rank: u32, name: &str) -> anyhow::Result<(&Value, PathBuf)> {
        if let Some(r) = self.ranks[rank as usize].get(name) {
            return Ok((r, self.dir.join(format!("rank{rank}"))));
        }
        if let Some(r) = self.shared.get(name) {
            return Ok((r, self.dir.join("shared")));
        }
        bail!("{name}: no record for rank {rank} or shared")
    }

    /// A record's bytes, checked against its sha256 (or sliced directly from the native FITQ
    /// container when FITQ-backed).
    pub fn raw(&self, rank: u32, name: &str) -> anyhow::Result<Vec<u8>> {
        if let Some(fq) = &self.fitq {
            return fitq_dense_record(fq, rank, self.tp, name);
        }
        if let Some(exl3) = &self.exl3 {
            return exl3_dense_record(exl3, rank, self.tp, name);
        }
        let (rec, home) = self.record(rank, name)?;
        let st = &rec["storage"];
        let mut out = Vec::new();
        if let Some(ext) = st["checkpoint"].as_array() {
            for e in ext {
                let f = File::open(self.ckpt_dir.join(e["file"].as_str().context("file")?))?;
                let (off, len, stride, count) = (
                    e["offset"].as_u64().context("offset")?,
                    e["length"].as_u64().context("length")?,
                    e["stride"].as_u64().unwrap_or(0),
                    e["count"].as_u64().unwrap_or(1),
                );
                for i in 0..count {
                    let mut b = vec![0u8; len as usize];
                    f.read_exact_at(&mut b, off + i * stride)?;
                    out.extend_from_slice(&b);
                }
            }
        } else {
            let f = File::open(home.join(st["pack"].as_str().context("pack")?))?;
            let mut b = vec![0u8; st["length"].as_u64().context("length")? as usize];
            f.read_exact_at(&mut b, st["data_off"].as_u64().context("data_off")?)?;
            out = b;
        }
        let want = st["sha256"]
            .as_str()
            .or_else(|| rec["sha256"].as_str())
            .context("sha256")?;
        ensure!(
            sha256_hex(&out) == want,
            "rank{rank} {name}: bytes != the record's sha256"
        );
        Ok(out)
    }

    /// A record's storage extent into the checkpoint (for row gathers of an identity record).
    pub fn extent(&self, rank: u32, name: &str) -> anyhow::Result<(PathBuf, u64, u64)> {
        let (rec, _) = self.record(rank, name)?;
        let e = rec["storage"]["checkpoint"]
            .as_array()
            .and_then(|a| a.first())
            .with_context(|| format!("{name}: not a checkpoint-identity record"))?;
        Ok((
            self.ckpt_dir.join(e["file"].as_str().context("file")?),
            e["offset"].as_u64().context("offset")?,
            e["length"].as_u64().context("length")?,
        ))
    }
}

/// The embedding rows of `ids` from the two ranks' vocab-parallel identity records
/// (`rank0` rows 0..124,160, `rank1` the rest), bf16 `[T, 2560]`. The embedding is a HOST gather
/// at prefill (a copy, not a launch).
pub fn embed_rows(p: &PackRecs, ids: &[u32]) -> anyhow::Result<Vec<u8>> {
    let mut out = vec![0u8; ids.len() * embed_row_bytes() as usize];
    embed_rows_into(p, ids, &mut out)?;
    Ok(out)
}

/// [`embed_rows`] into `out` (`ids.len()` rows of [`embed_row_bytes`]; FN187: a pinned ring slot).
pub fn embed_rows_into(p: &PackRecs, ids: &[u32], out: &mut [u8]) -> anyhow::Result<()> {
    embed_rows_into_pool(p, ids, out, None)
}

/// [`embed_rows_into`] backed by an optional shared persistent [`saber_hip::CpuPool`].
pub fn embed_rows_into_pool(
    p: &PackRecs,
    ids: &[u32],
    out: &mut [u8],
    pool: Option<&saber_hip::CpuPool>,
) -> anyhow::Result<()> {
    const HALF: u32 = EMBED_HALF;
    #[allow(non_snake_case)]
    let RB: u64 = embed_row_bytes();
    ensure!(
        out.len() == ids.len() * RB as usize,
        "embedding rows: {} B for {} rows",
        out.len(),
        ids.len()
    );
    // FITQ-I4 (`--fn-ple-fmt int8row`): one fp16 multiply a row into bf16
    if let Some((u, sc)) = p.emb_i8.0.get() {
        let rb = RB as usize;
        let d = rb / 2;
        let limit = 2 * HALF;
        for &id in ids {
            ensure!(id < limit, "token {id} outside the vocab");
        }
        if ids.len() >= 128 {
            let nthreads = pool.map_or_else(
                || {
                    std::thread::available_parallelism()
                        .map(|n| n.get().min(8))
                        .unwrap_or(4)
                },
                saber_hip::CpuPool::threads,
            );
            let chunk = ids.len().div_ceil(nthreads).max(32);
            let work = |ci: usize, out_chunk: &mut [u8]| {
                let i0 = ci * chunk;
                let id_slice = &ids[i0..i0 + out_chunk.len() / rb];
                for (i, &id) in id_slice.iter().enumerate() {
                    let id = id as usize;
                    saber_mem::ple_tier::dequant_int8row(
                        &u[id * d..(id + 1) * d],
                        sc[id],
                        &mut out_chunk[i * rb..(i + 1) * rb],
                    );
                }
            };
            if let Some(cp) = pool {
                cp.parallel_chunks_mut(out, chunk * rb, work);
            } else {
                std::thread::scope(|s| {
                    for (ci, out_chunk) in out.chunks_mut(chunk * rb).enumerate() {
                        s.spawn(move || work(ci, out_chunk));
                    }
                });
            }
        } else {
            for (i, &id) in ids.iter().enumerate() {
                let id = id as usize;
                saber_mem::ple_tier::dequant_int8row(
                    &u[id * d..(id + 1) * d],
                    sc[id],
                    &mut out[i * rb..(i + 1) * rb],
                );
            }
        }
        return Ok(());
    }
    // Native FITQ `packedrow` (`t2..t6`): decode each requested row directly into bf16
    if let Some((st, sc, code, unit, row_bytes)) = p.emb_pr.0.get() {
        let rb = RB as usize;
        let limit = 2 * HALF;
        for &id in ids {
            ensure!(id < limit, "token {id} outside the vocab");
        }
        let code = *code;
        let unit = *unit;
        let row_bytes = *row_bytes;
        if ids.len() >= 128 {
            let nthreads = pool.map_or_else(
                || {
                    std::thread::available_parallelism()
                        .map(|n| n.get().min(8))
                        .unwrap_or(4)
                },
                saber_hip::CpuPool::threads,
            );
            let chunk = ids.len().div_ceil(nthreads).max(32);
            let work = |ci: usize, out_chunk: &mut [u8]| {
                let i0 = ci * chunk;
                let id_slice = &ids[i0..i0 + out_chunk.len() / rb];
                for (i, &id) in id_slice.iter().enumerate() {
                    let id = id as usize;
                    saber_mem::fitq::decode_packedrow_bf16(
                        code,
                        unit,
                        &st[id * row_bytes..(id + 1) * row_bytes],
                        sc[id],
                        &mut out_chunk[i * rb..(i + 1) * rb],
                    );
                }
            };
            if let Some(cp) = pool {
                cp.parallel_chunks_mut(out, chunk * rb, work);
            } else {
                std::thread::scope(|s| {
                    for (ci, out_chunk) in out.chunks_mut(chunk * rb).enumerate() {
                        s.spawn(move || work(ci, out_chunk));
                    }
                });
            }
        } else {
            for (i, &id) in ids.iter().enumerate() {
                let id = id as usize;
                saber_mem::fitq::decode_packedrow_bf16(
                    code,
                    unit,
                    &st[id * row_bytes..(id + 1) * row_bytes],
                    sc[id],
                    &mut out[i * rb..(i + 1) * rb],
                );
            }
        }
        return Ok(());
    }
    // FN121 (`--fn-ple-prefetch embed`): the same bytes from the host-RAM table
    if let Some(t) = p.emb_ram.0.get() {
        let rb = RB as usize;
        let limit = 2 * HALF;
        for &id in ids {
            ensure!(id < limit, "token {id} outside the vocab");
        }
        if ids.len() >= 256 {
            let nthreads = pool.map_or_else(
                || {
                    std::thread::available_parallelism()
                        .map(|n| n.get().min(8))
                        .unwrap_or(4)
                },
                saber_hip::CpuPool::threads,
            );
            let chunk = ids.len().div_ceil(nthreads).max(64);
            let work = |ci: usize, out_chunk: &mut [u8]| {
                let i0 = ci * chunk;
                let id_slice = &ids[i0..i0 + out_chunk.len() / rb];
                for (i, &id) in id_slice.iter().enumerate() {
                    let id = id as usize;
                    out_chunk[i * rb..(i + 1) * rb]
                        .copy_from_slice(&t[id * rb..(id + 1) * rb]);
                }
            };
            if let Some(cp) = pool {
                cp.parallel_chunks_mut(out, chunk * rb, work);
            } else {
                std::thread::scope(|s| {
                    for (ci, out_chunk) in out.chunks_mut(chunk * rb).enumerate() {
                        s.spawn(move || work(ci, out_chunk));
                    }
                });
            }
        } else {
            for (i, &id) in ids.iter().enumerate() {
                out[i * rb..(i + 1) * rb]
                    .copy_from_slice(&t[id as usize * rb..(id as usize + 1) * rb]);
            }
        }
        return Ok(());
    }
    let mut ext = Vec::new();
    for r in 0..2 {
        let (f, off, len) = p.extent(r, "model.language_model.embed_tokens.weight")?;
        ensure!(len == u64::from(HALF) * RB, "embed record rank{r}: {len} B");
        ext.push((File::open(&f)?, off));
    }
    for (i, &t) in ids.iter().enumerate() {
        let (r, row) = if t < HALF { (0, t) } else { (1, t - HALF) };
        ensure!(row < HALF, "token {t} outside the vocab");
        ext[r].0.read_exact_at(
            &mut out[i * RB as usize..(i + 1) * RB as usize],
            ext[r].1 + u64::from(row) * RB,
        )?;
    }
    Ok(())
}

/// Option A native FITQ dense-record resolver: slices `tp`-sharded exact tensors (`tp ∈ {1, 2}`)
/// and quantizes HC8 mixers on the fly directly from the opened `.fitq` container.
fn fitq_dense_record(fq: &FitqFile, rank: u32, tp: u32, name: &str) -> anyhow::Result<Vec<u8>> {
    let r = rank as usize;
    let tp_u = tp as usize;
    let g = super::boot_geom();

    // 1. HC8 mixer matrices (`<src>.hc8`): quantize exact BF16 mixer on the fly (`hc8::quantize`).
    if let Some(src) = name.strip_suffix(".hc8") {
        let t = fq.tensor(src)?;
        ensure!(
            t.shape.len() == 2,
            "{src}: hc8 expects 2D shape {:?}",
            t.shape
        );
        let raw = fq.decode_tensor_bf16(src)?;
        return super::hc8::quantize(&raw, t.shape[0] as usize, t.shape[1] as usize);
    }

    // 2. Merged GDN `layer.<L>.gdn.in_proj_ba.w`: concat rank r's shard of `in_proj_b` + `in_proj_a`.
    if let Some(rest) = name.strip_prefix("layer.") {
        if let Some(ls) = rest.strip_suffix(".gdn.in_proj_ba.w") {
            let l: u32 = ls.parse().with_context(|| format!("bad layer in {name}"))?;
            let pre = format!("model.language_model.layers.{l}.linear_attn.");
            let vh = g.gdn_v_heads as usize;
            let hh = vh / tp_u;
            let row_bytes = g.hidden as usize * 2;
            let mut out = Vec::with_capacity(2 * hh * row_bytes);
            for suf in ["in_proj_b.weight", "in_proj_a.weight"] {
                let raw = fq.decode_tensor_bf16(&format!("{pre}{suf}"))?;
                ensure!(raw.len() == vh * row_bytes, "{pre}{suf}: {} B", raw.len());
                out.extend_from_slice(&raw[r * hh * row_bytes..(r + 1) * hh * row_bytes]);
            }
            return Ok(out);
        }
    }

    // 3. GDN `linear_attn.conv1d.weight`: `tp` slice of Q, K, V channel ranges.
    if name.ends_with(".linear_attn.conv1d.weight") {
        let raw = fq.decode_tensor_bf16(name)?;
        let kd = (g.gdn_k_heads * g.gdn_k_dim) as usize;
        let vd = (g.gdn_v_heads * g.gdn_v_dim) as usize;
        let ck = g.gdn_conv_kernel as usize;
        let elem = ck * 2; // bf16 [C, 1, K]
        ensure!(
            raw.len() == (2 * kd + vd) * elem,
            "{name}: {} B != {} * {elem}",
            raw.len(),
            2 * kd + vd
        );
        if tp == 1 {
            return Ok(raw);
        }
        let hkd = kd / tp_u;
        let hvd = vd / tp_u;
        let mut out = Vec::with_capacity((2 * hkd + hvd) * elem);
        out.extend_from_slice(&raw[(r * hkd) * elem..((r + 1) * hkd) * elem]);
        out.extend_from_slice(&raw[(kd + r * hkd) * elem..(kd + (r + 1) * hkd) * elem]);
        out.extend_from_slice(&raw[(2 * kd + r * hvd) * elem..(2 * kd + (r + 1) * hvd) * elem]);
        return Ok(out);
    }

    // 4. GDN `linear_attn.A_log` and `dt_bias`: `tp` shard widened BF16 -> F32.
    if name.ends_with(".linear_attn.A_log") || name.ends_with(".linear_attn.dt_bias") {
        let raw = fq.decode_tensor_bf16(name)?;
        let vh = g.gdn_v_heads as usize;
        let hh = vh / tp_u;
        ensure!(raw.len() == vh * 2, "{name}: {} B != {}", raw.len(), vh * 2);
        return Ok(bf16_bytes_to_f32_bytes(&raw[r * hh * 2..(r + 1) * hh * 2]));
    }

    // 4b. Token embedding (`model.language_model.embed_tokens.weight`): rank-sliced BF16 when
    //     requested via `raw()` (e.g. tied `lm_head` or dense embedding fallback).
    if name == "model.language_model.embed_tokens.weight" {
        let raw = fq.decode_tensor_bf16(name)?;
        let half = EMBED_HALF as usize * g.hidden as usize * 2;
        if tp == 1 {
            return Ok(raw);
        }
        ensure!(raw.len() == 2 * half, "{name}: {} B != {}", raw.len(), 2 * half);
        return Ok(raw[r * half..(r + 1) * half].to_vec());
    }

    // 5. All other replicated dense tensors (norms, routers, HC inject/norm, indexer, PLE dense/consts).
    let t = fq.tensor(name)?;
    if t.kind == saber_mem::fitq::FitqKind::Exact {
        return Ok(fq.read_part(name, "data")?);
    }
    Ok(fq.decode_tensor_bf16(name)?)
}

/// Native EXL3 v2 dense-record resolver: reads BF16/F16/F32/trellis tensors directly from the
/// EXL3 checkpoint directory, slicing `tp`-sharded tensors (`tp ∈ {1, 2}`) and quantizing HC8 mixers
/// on the fly.
fn exl3_dense_record(exl3: &Exl3Ckpt, rank: u32, tp: u32, name: &str) -> anyhow::Result<Vec<u8>> {
    let r = if tp == 1 { 0 } else { rank as usize };
    let tp_u = tp as usize;
    let g = super::boot_geom();

    // 1. HC8 mixer matrices (`<src>.hc8`): quantize BF16/F16 mixer on the fly (`hc8::quantize`).
    if let Some(src) = name.strip_suffix(".hc8") {
        let (raw, shape) = exl3.read_bf16_bytes(src)?;
        ensure!(
            shape.len() == 2,
            "{src}: hc8 expects 2D shape {:?}",
            shape
        );
        return super::hc8::quantize(&raw, shape[0] as usize, shape[1] as usize);
    }

    // 2. Merged GDN `layer.<L>.gdn.in_proj_ba.w`: concat rank r's shard of `in_proj_b` + `in_proj_a`.
    if let Some(rest) = name.strip_prefix("layer.") {
        if let Some(ls) = rest.strip_suffix(".gdn.in_proj_ba.w") {
            let l: u32 = ls.parse().with_context(|| format!("bad layer in {name}"))?;
            let pre = format!("model.language_model.layers.{l}.linear_attn.");
            let vh = g.gdn_v_heads as usize;
            let hh = vh / tp_u;
            let row_bytes = g.hidden as usize * 2;
            let mut out = Vec::with_capacity(2 * hh * row_bytes);
            for suf in ["in_proj_b.weight", "in_proj_a.weight"] {
                let (raw, _) = exl3.read_bf16_bytes(&format!("{pre}{suf}"))?;
                ensure!(raw.len() == vh * row_bytes, "{pre}{suf}: {} B", raw.len());
                out.extend_from_slice(&raw[r * hh * row_bytes..(r + 1) * hh * row_bytes]);
            }
            return Ok(out);
        }
    }

    // 3. GDN `linear_attn.conv1d.weight`: `tp` slice of Q, K, V channel ranges.
    if name.ends_with(".linear_attn.conv1d.weight") {
        let (raw, _) = exl3.read_bf16_bytes(name)?;
        let kd = (g.gdn_k_heads * g.gdn_k_dim) as usize;
        let vd = (g.gdn_v_heads * g.gdn_v_dim) as usize;
        let ck = g.gdn_conv_kernel as usize;
        let elem = ck * 2;
        ensure!(
            raw.len() == (2 * kd + vd) * elem,
            "{name}: {} B != {} * {elem}",
            raw.len(),
            2 * kd + vd
        );
        if tp == 1 {
            return Ok(raw);
        }
        let hkd = kd / tp_u;
        let hvd = vd / tp_u;
        let mut out = Vec::with_capacity((2 * hkd + hvd) * elem);
        out.extend_from_slice(&raw[(r * hkd) * elem..((r + 1) * hkd) * elem]);
        out.extend_from_slice(&raw[(kd + r * hkd) * elem..(kd + (r + 1) * hkd) * elem]);
        out.extend_from_slice(&raw[(2 * kd + r * hvd) * elem..(2 * kd + (r + 1) * hvd) * elem]);
        return Ok(out);
    }

    // 4. GDN `linear_attn.A_log` and `dt_bias`: `tp` shard widened to F32.
    if name.ends_with(".linear_attn.A_log") || name.ends_with(".linear_attn.dt_bias") {
        let (vals, _) = exl3.read_f32(name)?;
        let vh = g.gdn_v_heads as usize;
        let hh = vh / tp_u;
        ensure!(vals.len() == vh, "{name}: {} elems != {vh}", vals.len());
        let mut out = Vec::with_capacity(hh * 4);
        for &v in &vals[r * hh..(r + 1) * hh] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        return Ok(out);
    }

    // 5. Token embedding (`embed_tokens.weight`) shard when requested by rank.
    if name == "model.language_model.embed_tokens.weight" {
        let (raw, _) = exl3.read_bf16_bytes(name)?;
        if tp == 1 {
            return Ok(raw);
        }
        let half = (EMBED_HALF as usize) * (embed_row_bytes() as usize);
        ensure!(raw.len() == 2 * half, "{name}: {} B != {}", raw.len(), 2 * half);
        return Ok(raw[r * half..(r + 1) * half].to_vec());
    }

    // 6. All other replicated dense tensors (norms, routers, HC inject/norm, indexer, PLE dense).
    let (raw, _) = exl3.read_bf16_bytes(name)?;
    Ok(raw)
}
