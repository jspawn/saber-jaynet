//! Deterministic native packed GEMM fixtures and independent CPU reference products.
//! Pipe stdout to tools/dense_fitq/check.hip through the sibling check.sh.
use saber_mem::fitq::*;
use std::io::{stdout, Write};
fn main() {
    let mut seed = 4385u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let mut out = stdout().lock();
    for (codec, k, n, rot) in [
        (3, 5120, 128, 1024),
        (4, 3072, 128, 128),
        (5, 8704, 128, 128),
        (6, 5120, 128, 1024),
        (8, 3072, 128, 128),
        (0, 5120, 48, 1),
    ] {
        let m = 19;
        let tb = match codec {
            3 => 112,
            4 => 128,
            5 => 160,
            6 => 192,
            8 => 256,
            _ => 512,
        };
        let mut w = vec![0u8; 32];
        let raw: Vec<u8> = (0..n * k / 256 * tb).map(|_| rnd()).collect();
        let scales: Vec<u8> = (0..n)
            .flat_map(|_| (0x3800u16 + rnd() as u16).to_le_bytes())
            .collect();
        let ob: Vec<u8> = (0..n / 8).map(|_| rnd()).collect();
        let ib: Vec<u8> = (0..k / 8).map(|_| rnd()).collect();
        let unit = if codec == 8 { 1.0f32 } else { 0.025 };
        let mut matrix = if codec == 0 {
            (0..n * k)
                .map(|_| {
                    let v = rnd() as i8 as f32;
                    w.extend(f32_to_bf16(v).to_le_bytes());
                    v
                })
                .collect()
        } else {
            let s = 32 + raw.len();
            let o = s + n * 2;
            let a = o + n / 8;
            for (j, x) in [codec, rot, unit.to_bits() as usize, tb, 32, s, o, a]
                .into_iter()
                .enumerate()
            {
                w[j * 4..j * 4 + 4].copy_from_slice(&(x as u32).to_le_bytes());
            }
            w.extend(&raw);
            w.extend(&scales);
            w.extend(&ob);
            w.extend(&ib);
            if codec == 8 {
                raw.iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        (v as f32 - 128.)
                            * f16_to_f32(u16::from_le_bytes([
                                scales[2 * (i / k)],
                                scales[2 * (i / k) + 1],
                            ]))
                    })
                    .collect()
            } else {
                decode_packed_rotated_f32(
                    [FitqCode::T3p5, FitqCode::T4, FitqCode::T5, FitqCode::T6][codec - 3],
                    unit,
                    &raw,
                    &scales,
                    n,
                    k,
                )
            }
        };
        if codec != 0 {
            fwht_cols_f32(&mut matrix, n, k, 128);
            fwht_rows_f32(&mut matrix, n, k, rot);
            let si = unpack_signs_f32(&ib, k);
            let so = unpack_signs_f32(&ob, n);
            for i in 0..n * k {
                matrix[i] *= si[i % k] * so[i / k]
            }
        }
        let mut tiled = vec![0u8; 32 * k];
        let mut v = vec![0f32; m * k];
        for i in 0..m {
            for j in 0..k {
                let x = rnd();
                tiled[(i / 16 * k / 16 + j / 16) * 256 + i % 16 * 8 + j % 16 / 8 * 128 + j % 8] = x;
                v[i * k + j] = x as i8 as f32;
            }
        }
        fwht_rows_f32(&mut v, m, k, 32);
        for x in [m, n, k, w.len()] {
            out.write_all(&(x as u32).to_le_bytes()).unwrap();
        }
        out.write_all(&w).unwrap();
        out.write_all(&tiled).unwrap();
        for row in v.chunks_exact(k) {
            for ww in matrix.chunks_exact(k) {
                let val = ww.iter().zip(row).map(|(&p, &q)| p * q).sum::<f32>();
                out.write_all(&val.to_le_bytes()).unwrap();
            }
        }
    }
}
