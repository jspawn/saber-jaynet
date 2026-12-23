//! CPU-only preflight for a dense checkpoint. No HIP context or model server.
use saber_mem::fitq_pack::{FitqPackSource, DENSE_LAYOUT};
use std::{path::Path, time::Instant};

fn main() {
    let path = std::env::args().nth(1).expect("checkpoint directory");
    assert!(
        saber_mem::fitq_pack::dense_native(),
        "set SABER_DENSE_FITQ=1"
    );
    let start = Instant::now();
    for rank in 0..2 {
        let src = FitqPackSource::open(Path::new(&path), rank, 2, None).unwrap();
        let mut n = 0;
        let mut size = 0;
        for (i, r) in src.records().iter().enumerate() {
            let bytes = src.materialize_record(i).unwrap();
            assert_eq!(bytes.len() as u64, r.length);
            size += r.length;
            if r.layout_id == DENSE_LAYOUT {
                n += 1;
            }
        }
        assert!(n > 0);
        println!(
            "rank {rank}: {n} native decoder matrices, {size} bytes, cumulative {:?}",
            start.elapsed()
        );
    }
}
