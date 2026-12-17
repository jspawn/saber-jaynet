//! FITQ-I1 host check (NO GPU): open an imported FITQ expert tier (tag 5, `tools/pack/fitq_import.py`; FITQ by
//! Morrowmake, Apache-2.0, docs/FITQ-IMPORT.md) through the loader's own path -- `XtierFile::open` (header +
//! geometry + the sha256 table's digest + the file length) -- then read EVERY record with one aligned `O_DIRECT`
//! read (the boot's read) and check it against the table, and check each record's meta names its own
//! (layer, expert, rank).
//!
//!   fitqi1_tier <tier dir> [--buffered]
//!
//! Prints `FITQI1 TIER PASS` or the first failure.

use std::path::Path;

use saber_mem::dio::{AlignedBuf, OpenMode};
use saber_mem::xtier::{XtierFile, XtierFormat};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = Path::new(&a[0]);
    let mode = if a.iter().any(|s| s == "--buffered") {
        OpenMode::Buffered
    } else {
        OpenMode::Direct
    };
    let mut ok = true;
    for r in 0..2u32 {
        let p = dir.join(format!("rank{r}/experts.tqdmix.xtier"));
        let f = match XtierFile::open(&p, mode) {
            Ok(f) => f,
            Err(e) => {
                println!("rank {r}: OPEN REFUSED: {e}");
                std::process::exit(1);
            }
        };
        let h = f.header().clone();
        let fmt_ok = h.format == XtierFormat::TqdMix
            && h.split_parts == 2
            && h.split_index == r
            && h.rank == r;
        println!(
            "rank {r}: {} layers {} experts {} stride {} payload {} split {}/{} fmt_ok {fmt_ok}",
            h.format.key(),
            h.layers,
            h.experts,
            h.stride,
            h.payload,
            h.split_index,
            h.split_parts
        );
        ok &= fmt_ok;
        let mut buf = AlignedBuf::zeroed(h.stride as usize);
        let (moff, _) = h.sub[2];
        let mut bad = 0u64;
        for i in 0..h.records() {
            f.read_record(i, &mut buf).expect("read");
            let m = |k: usize| {
                let o = moff as usize + 4 * k;
                u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
            };
            let (layer, expert) = (i / u64::from(h.experts), i % u64::from(h.experts));
            let meta_ok = u64::from(m(0)) == layer
                && u64::from(m(1)) == expert
                && m(2) == r
                && m(3) >> 24 == 0x5D;
            if !f.verify(i, &buf) || !meta_ok {
                if bad < 3 {
                    println!(
                        "rank {r}: record {i} FAIL (table {}, meta {meta_ok})",
                        f.verify(i, &buf)
                    );
                }
                bad += 1;
            }
        }
        println!(
            "rank {r}: {} records read + verified, {bad} bad",
            h.records()
        );
        ok &= bad == 0;
    }
    println!("FITQI1 TIER {}", if ok { "PASS" } else { "FAIL" });
    std::process::exit(i32::from(!ok));
}
