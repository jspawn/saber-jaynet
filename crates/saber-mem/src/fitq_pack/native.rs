//! Native dense FITQ. Each 128-row tile carries its own input signs and codec,
//! including when a merged projection crosses a source tensor boundary.
use super::*;
use crate::fitq::FitqCode;

const HEADER: usize = 32;

#[derive(Clone, Debug)]
pub(super) struct Piece {
    name: String,
    row: usize,
    col: usize,
    rows: usize,
    k: usize,
    stride: usize,
    codec: u32,
    bytes: usize,
    rot: u32,
    unit: f32,
}

impl Piece {
    fn new(
        f: &FitqFile,
        name: &str,
        row: usize,
        col: usize,
        rows: usize,
        k: usize,
    ) -> Result<Self, String> {
        let t = f.tensor(name).map_err(|e| e.to_string())?;
        let bad = || format!("native 27B FITQ: incompatible tensor {name} {:?}", t.shape);
        let [n, width] = dims(f, name)?;
        if rows == 0 || k == 0 || row + rows > n || col + k > width || k % 128 != 0 {
            return Err(bad());
        }
        let (codec, bytes) = match (t.kind, t.code) {
            (FitqKind::Exact, _) => (0, 512),
            (FitqKind::Plain8, _) => (8, 256),
            (
                FitqKind::Packed,
                Some(c @ (FitqCode::T3p5 | FitqCode::T4 | FitqCode::T5 | FitqCode::T6)),
            ) => (c as u32, 4 * c.spec().w),
            _ => return Err(bad()),
        };
        let unit = t.unit.unwrap_or(1.);
        if codec != 0 {
            if t.rot_out != 128
                || rows % 128 != 0
                || row % 128 != 0
                || !matches!(t.rot_in, 128 | 1024)
                || col % t.rot_in as usize != 0
                || k % t.rot_in as usize != 0
                || !unit.is_finite()
                || (codec != 8 && (t.unit.is_none() || unit <= 0.))
            {
                return Err(bad());
            }
            let sign = t.sign_in.as_deref().ok_or_else(bad)?;
            let st = f.tensor(sign).map_err(|e| e.to_string())?;
            if st.kind != FitqKind::Signs || st.shape != [width as u64] {
                return Err(bad());
            }
            for (src, key, size) in [
                (
                    name,
                    if codec == 8 { "u8" } else { "streams" },
                    n * width / 256 * bytes,
                ),
                (name, "s_row", 2 * n),
                (name, "out_signs", n / 8),
                (sign, "bits", width / 8),
            ] {
                if f.part_extent(src, key).map_err(|e| e.to_string())?.1 != size as u64 {
                    return Err(bad());
                }
            }
        }
        Ok(Self {
            name: name.into(),
            row,
            col,
            rows,
            k,
            stride: width,
            codec,
            bytes,
            rot: t.rot_in,
            unit,
        })
    }
    fn len(&self) -> usize {
        self.rows * self.k / 256 * self.bytes
            + if self.codec == 0 {
                0
            } else {
                2 * self.rows + self.rows / 8 + self.k / 8
            }
    }
}

fn dims(f: &FitqFile, name: &str) -> Result<[usize; 2], String> {
    let t = f.tensor(name).map_err(|e| e.to_string())?;
    match t.shape.as_slice() {
        &[n, k] if (1..=65536).contains(&n) && (1..=32768).contains(&k) => {
            Ok([n as usize, k as usize])
        }
        _ => Err(format!("invalid native projection {name}")),
    }
}

fn plan(f: &FitqFile, spec: &RecSpec, r: usize, tp: usize) -> Result<Vec<Piece>, String> {
    let mut p = Vec::new();
    match spec {
        RecSpec::MacaqColWeight { sources, .. } => {
            for (name, segs) in sources {
                let [n, k] = dims(f, name)?;
                let mut base = 0;
                let whole = [n];
                for &size in if segs.is_empty() {
                    &whole[..]
                } else {
                    segs.as_slice()
                } {
                    if size > n || size % tp != 0 {
                        return Err(format!("invalid row split {name}"));
                    }
                    p.push(Piece::new(
                        f,
                        name,
                        base + r * (size / tp),
                        0,
                        size / tp,
                        k,
                    )?);
                    base += size;
                }
                if base != n {
                    return Err(format!("incomplete split {name}"));
                }
            }
        }
        RecSpec::MacaqRowWeight { source, .. } => {
            let [n, k] = dims(f, source)?;
            if k % tp != 0 {
                return Err(format!("invalid column split {source}"));
            }
            p.push(Piece::new(f, source, 0, r * (k / tp), n, k / tp)?);
        }
        _ => {}
    }
    Ok(p)
}

pub(super) fn convert(mut src: FitqPackSource) -> Result<FitqPackSource, PackError> {
    let mut off = src.header.data_off;
    let tp = src.tp_size as usize;
    if !(1..=2).contains(&tp) {
        return Err(PackError::Malformed("native FITQ needs TP1 or TP2".into()));
    }
    for i in 0..src.records.len() {
        let parts =
            plan(&src.fitq, &src.specs[i], src.rank as usize, tp).map_err(PackError::Malformed)?;
        let rec = &mut src.records[i];
        if !parts.is_empty() {
            let n = parts.iter().map(|p| p.rows).sum::<usize>();
            let k = parts[0].k;
            let ba = src.names[i].ends_with(".in_proj_ba.wi4");
            let factor = if rec.layout_id == LAYOUT_IU8_W4 {
                8
            } else {
                16
            };
            if rec.shape != [n as u64 / 16, k as u64 * factor]
                || n % 16 != 0
                || k > 17408
                || parts.iter().any(|p| p.k != k || (p.codec == 0) != ba)
                || (ba && n > 128)
            {
                return Err(PackError::Malformed(format!(
                    "unsupported native projection {}",
                    src.names[i]
                )));
            }
            rec.length =
                (n.div_ceil(128) * HEADER + parts.iter().map(Piece::len).sum::<usize>()) as u64;
            rec.shape = vec![rec.length];
            rec.layout_id = super::DENSE_LAYOUT;
            src.specs[i] = RecSpec::Native(parts);
        } else if matches!(src.specs[i], RecSpec::MacaqScale { .. }) {
            // Existing launch ABI has a separate scale pointer. Native scales live in the blob.
            src.specs[i] = RecSpec::F32Ones {
                count: rec.length as usize / 4,
            };
        }
        rec.data_off = off;
        off += align_up(rec.length);
    }
    src.header.file_bytes = off;
    Ok(src)
}

pub(super) fn gather(f: &FitqFile, parts: &[Piece]) -> Result<Vec<u8>, String> {
    let rows = parts.iter().map(|p| p.rows).sum::<usize>();
    let mut out = vec![0u8; rows.div_ceil(128) * HEADER];
    let mut h = 0;
    for p in parts {
        let name = &p.name;
        let k = p.k;
        if p.codec == 0 {
            let data = f.decode_tensor_bf16(name).map_err(|e| e.to_string())?;
            let first = 2 * p.row * k;
            out.extend_from_slice(
                data.get(first..first + 2 * p.rows * k)
                    .ok_or("short native BA")?,
            );
            continue;
        }
        let data = f
            .read_part(name, if p.codec == 8 { "u8" } else { "streams" })
            .map_err(|e| e.to_string())?;
        let raw = out.len();
        let step = if p.codec == 8 { 1 } else { 16 };
        for row in (p.row..p.row + p.rows).step_by(step) {
            let first = (row * p.stride + step * p.col) * p.bytes / 256;
            let count = step * k * p.bytes / 256;
            out.extend_from_slice(
                data.get(first..first + count)
                    .ok_or("short native weight")?,
            );
        }
        let sign = f
            .tensor(name)
            .map_err(|e| e.to_string())?
            .sign_in
            .as_deref()
            .ok_or("missing sign")?;
        let mut offsets = [0; 3];
        for (idx, (tensor, key, start, len)) in [
            (name.as_str(), "s_row", 2 * p.row, 2 * p.rows),
            (name.as_str(), "out_signs", p.row / 8, p.rows / 8),
            (sign, "bits", p.col / 8, k / 8),
        ]
        .into_iter()
        .enumerate()
        {
            offsets[idx] = out.len();
            let b = f.read_part(tensor, key).map_err(|e| e.to_string())?;
            out.extend_from_slice(b.get(start..start + len).ok_or("short native metadata")?);
        }
        for row in (0..p.rows).step_by(128) {
            for x in [
                p.codec,
                p.rot,
                p.unit.to_bits(),
                p.bytes as u32,
                (raw + row * k / 256 * p.bytes) as u32,
                (offsets[0] + 2 * row) as u32,
                (offsets[1] + row / 8) as u32,
                offsets[2] as u32,
            ] {
                out[h..h + 4].copy_from_slice(&x.to_le_bytes());
                h += 4;
            }
        }
    }
    Ok(out)
}

#[test]
fn native_gather_preserves_sharded_trellis_and_signs() {
    use crate::fitq::tests::write_synthetic_fitq;
    use serde_json::json;
    let dir = saber_test_scratch::ScratchDir::new("native_dense");
    let path = dir.path().join("model.fitq");
    let stream: Vec<u8> = (0..256 * 160).map(|i| (i / 160) as u8).collect();
    let signs: Vec<u8> = (0..32).collect();
    write_synthetic_fitq(
        &path,
        vec![
            (
                "in",
                json!({"kind":"signs","block":128,"n":256,"shape":[256]}),
                vec![("bits", signs.clone())],
            ),
            (
                "w",
                json!({"kind":"packed","code":"t5","shape":[256,256],"rot_in":128,"rot_out":128,"sign_in":"in","unit":0.03125}),
                vec![
                    ("streams", stream),
                    ("s_row", vec![0; 512]),
                    ("out_signs", signs.clone()),
                ],
            ),
        ],
        serde_json::Map::new(),
    );
    let f = FitqFile::open(&path).unwrap();
    let p = Piece::new(&f, "w", 128, 128, 128, 128).unwrap();
    let data = gather(&f, std::slice::from_ref(&p)).unwrap();
    assert_eq!(data.len(), HEADER + p.len());
    assert_eq!(data[0], 5);
    for tile in 0..64 {
        let offset = HEADER + tile * 160;
        let original = 16 * (8 + tile / 8) + 8 + tile % 8;
        assert!(data[offset..offset + 160]
            .iter()
            .all(|&v| v == original as u8));
    }
    assert_eq!(
        &data[data.len() - 32..],
        [&signs[16..], &signs[16..]].concat()
    );
    assert!(Piece::new(&f, "w", 0, 64, 128, 128).is_err());
    assert!(Piece::new(&f, "w", 0, 0, 64, 128).is_err());
}
