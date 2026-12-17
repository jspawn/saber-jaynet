//! FITQ-I4: the `fitq_int8row` PLE source (FITQ by Morrowmake, Apache-2.0; FORMAT §5.3) over a
//! synthetic container laid out like the real one (per-shard `scale` then `u8` parts at 64-aligned,
//! not 512-aligned, offsets so rows straddle blocks): every staged bf16 equals the scalar reference
//! bf16(fl32(scale) x fl32(u - 128)) computed here independently, cache hits re-stage the same
//! bytes, the forced-miss control re-reads, and the staged buffer is bf16-sized.

use std::fmt::Write as _;

use saber_mem::dio::OpenMode;
use saber_mem::ple_tier::{
    dequant_int8row, f16_to_f32, f32_to_bf16_rne, PleError, PleGate, PleIndex, PleSourceKind,
    PleTier,
};
use saber_test_scratch::ScratchDir;

const RPS: u64 = 700;
const SHARDS: u64 = 3;
const DIM: u64 = 128;

fn u_of(row: u64, c: u64) -> u8 {
    let x = row.wrapping_mul(0x9E37_79B9) ^ c.wrapping_mul(0x85EB_CA6B);
    ((x >> 5) ^ (x >> 17)) as u8
}

/// fp16 scale bits for a row: normals over a wide range, a few subnormals (the converter's 2^-14
/// floor and below), one negative.
fn s_of(row: u64) -> u16 {
    match row % 97 {
        0 => 0x0001,
        1 => 0x03ff,
        2 => 0x0400,
        3 => 0x8000 | 0x2e66,
        _ => 0x1000 + (row.wrapping_mul(2_654_435_761) % 0x3000) as u16,
    }
}

/// The scalar reference, written from the spec without the crate's helpers.
fn reference(row: u64) -> Vec<u8> {
    let h = s_of(row);
    let (sgn, e, m) = (h >> 15, i32::from((h >> 10) & 0x1f), f64::from(h & 0x3ff));
    let mag = if e == 0 {
        m * 2f64.powi(-24)
    } else {
        (1.0 + m / 1024.0) * 2f64.powi(e - 15)
    };
    let sc = if sgn == 1 { -mag } else { mag } as f32;
    let mut out = Vec::new();
    for c in 0..DIM {
        let v = sc * (f32::from(u_of(row, c)) - 128.0);
        // RNE to bf16 by the f64 route: exact for finite f32
        let b = v.to_bits();
        let lo = b & 0xffff;
        let mut hi = b >> 16;
        if lo > 0x8000 || (lo == 0x8000 && hi & 1 == 1) {
            hi += 1;
        }
        out.extend_from_slice(&(hi as u16).to_le_bytes());
    }
    out
}

fn fixture() -> (ScratchDir, String) {
    let d = ScratchDir::new("saber-fitqi4-int8row");
    let path = d.path().join("m.fitq");
    let mut bytes = vec![0u8; 14_671_296 % 4096 + 64]; // the real base's misalignment
    let mut sh = String::new();
    for k in 0..SHARDS {
        let so = bytes.len() as u64;
        for l in 0..RPS {
            bytes.extend_from_slice(&s_of(k * RPS + l).to_le_bytes());
        }
        bytes.resize(bytes.len().div_ceil(64) * 64, 0);
        let uo = bytes.len() as u64;
        for l in 0..RPS {
            for c in 0..DIM {
                bytes.push(u_of(k * RPS + l, c));
            }
        }
        bytes.resize(bytes.len().div_ceil(64) * 64, 0);
        if k > 0 {
            sh.push(',');
        }
        write!(
            sh,
            r#"{{"shard": {k}, "offset": {uo}, "scale_offset": {so}, "rows": {RPS}}}"#
        )
        .unwrap();
    }
    std::fs::write(&path, &bytes).unwrap();
    let text = format!(
        r#"{{"table": {{"rows": {}, "rows_per_shard": {RPS}, "shards": {SHARDS}, "row_dim": {DIM}, "rows_per_token": 16}},
            "sources": {{"fitq_int8row": {{"file": "{}", "row_bytes": {DIM}, "shards": [{sh}]}}}}}}"#,
        RPS * SHARDS,
        path.display()
    );
    (d, text)
}

#[test]
fn fitqi4_f16_and_bf16_helpers_are_exact() {
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xc000), -2.0);
    assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(f16_to_f32(0x8001), -(2f32.powi(-24)));
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
    assert!(f16_to_f32(0x7c00).is_infinite());
    // every finite fp16 round-trips through f32 exactly
    for h in 0..0x7c00u16 {
        let f = f16_to_f32(h);
        assert_eq!(f16_to_f32(h | 0x8000), -f);
    }
    assert_eq!(f32_to_bf16_rne(1.0), 0x3f80);
    assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3f80_8000)), 0x3f80); // tie to even
    assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3f81_8000)), 0x3f82);
    assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3f80_8001)), 0x3f81);
}

#[test]
fn fitqi4_int8row_source_stages_the_spec_bf16() {
    let (_d, text) = fixture();
    let idx =
        PleIndex::from_json(&text, PleSourceKind::FitqInt8Row, PleGate::Default, None).unwrap();
    assert_eq!(
        (idx.row_bytes, idx.out_row_bytes(), idx.bytes_per_token()),
        (128, 256, 4096)
    );
    let mut t = PleTier::new(idx, OpenMode::Buffered, 4, 4096).unwrap();
    assert!(t.boot_line().contains("FITQ int8row"));
    let n = RPS * SHARDS;
    let ids: Vec<u64> = (0..16 * 40u64)
        .map(|i| (i.wrapping_mul(0x2545_F491) >> 3) % n)
        .chain(0..97u64)
        .chain([n - 1, RPS - 1, RPS])
        .collect();
    let ids = &ids[..ids.len() / 16 * 16];
    let mut staged = vec![0u8; ids.len() * 256];
    let c = t.gather(ids, &mut staged).unwrap();
    assert!(c.nvme_reads > 0);
    for (p, &r) in ids.iter().enumerate() {
        assert_eq!(
            &staged[p * 256..(p + 1) * 256],
            &reference(r)[..],
            "row {r} at {p}"
        );
    }
    // the cache re-stages the same bytes; the forced-miss control re-reads them
    let mut again = vec![0u8; staged.len()];
    let c2 = t.gather(ids, &mut again).unwrap();
    assert_eq!((c2.nvme_reads, again == staged), (0, true));
    t.evict_all();
    let c3 = t.gather(ids, &mut again).unwrap();
    assert_eq!((c3.nvme_reads, again == staged), (c.distinct, true));
    // a staged buffer at the read row size is refused
    let mut short = vec![0u8; ids.len() * 128];
    assert!(matches!(
        t.gather(ids, &mut short),
        Err(PleError::Staging(_))
    ));
}

#[test]
fn fitqi4_dequant_row_matches_reference_and_a_control_differs() {
    let u: Vec<u8> = (0..DIM).map(|c| u_of(5, c)).collect();
    let mut out = vec![0u8; 256];
    dequant_int8row(&u, s_of(5), &mut out);
    assert_eq!(out, reference(5));
    // control: the neighbour row's scale must not reproduce it
    dequant_int8row(&u, s_of(6), &mut out);
    assert_ne!(out, reference(5));
}

#[test]
fn fitqi4_int8row_index_needs_scale_offsets() {
    let (_d, text) = fixture();
    let bad = text.replace("\"scale_offset\"", "\"scale_off\"");
    assert!(matches!(
        PleIndex::from_json(&bad, PleSourceKind::FitqInt8Row, PleGate::Default, None),
        Err(PleError::Index(_))
    ));
}

#[test]
fn fitqi4b_resident_table_stages_the_same_bytes_with_no_reads() {
    let (_d, text) = fixture();
    let idx =
        PleIndex::from_json(&text, PleSourceKind::FitqInt8Row, PleGate::Default, None).unwrap();
    let mut t = PleTier::new(idx, OpenMode::Buffered, 4, 0).unwrap();
    let (bytes, _) = t.make_resident().unwrap();
    assert!(bytes >= RPS * SHARDS * DIM);
    assert!(t.boot_line().contains("RESIDENT"));
    let n = RPS * SHARDS;
    let ids: Vec<u64> = (0..16 * 40u64)
        .map(|i| (i.wrapping_mul(0x2545_F491) >> 3) % n)
        .chain([n - 1, RPS - 1, RPS])
        .collect();
    let ids = &ids[..ids.len() / 16 * 16];
    assert_eq!(t.resident(ids), ids.len() as u64);
    assert_eq!(t.prefetch(ids).unwrap(), 0);
    let mut staged = vec![0u8; ids.len() * 256];
    let c = t.gather(ids, &mut staged).unwrap();
    assert_eq!(c.cache_hits + c.nvme_reads, c.distinct);
    for (p, &r) in ids.iter().enumerate() {
        assert_eq!(
            &staged[p * 256..(p + 1) * 256],
            &reference(r)[..],
            "row {r} at {p}"
        );
    }
    assert!(matches!(
        t.gather(&[n], &mut [0u8; 256]),
        Err(PleError::Row { .. })
    ));
}
