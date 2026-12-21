//! FN-DMA probe (PROBE ONLY, `#[ignore]`d): the time [`saber_hip::DmaWire`] takes to move Flash-Next's
//! TP2 prefill reduce bytes, both ranks in lockstep (the engine's form: each rank pulls the peer's
//! send slot while the peer pulls its own). Rows are Flash-Next's: H = 2,560 elements a row ->
//! the wht6 message is 1,920 payload bytes + 40 bf16 scales (80 bytes) = 2,000 bytes a row, the
//! exact (bf16) message 5,120 bytes a row. Each call: both ranks meet at a host barrier with their
//! compute streams drained, record `e0` on compute, ready every slab, wait each slab's flag on compute
//! and record `e_k` behind it; slab k's arrival = elapsed(e0, e_k). No consumer kernel runs (the bare
//! wire + its CP words). Run in the dev image under the two-card lock:
//! `cargo test --release -p saber-hip --test dma_wire_fn_probe -- --ignored --nocapture`.

use saber_hip::{DmaWire, EventFlags, HipThread, StreamFlags};
use std::sync::{mpsc, Arc, Barrier};

const HIP_LIB: &str = "/opt/rocm/lib/libamdhip64.so.7";
const REPS: usize = 12;

/// (label, row bytes, rows, slabs)
fn cases() -> Vec<(&'static str, u64, u64, u64)> {
    let mut v = Vec::new();
    for &(label, rb) in &[
        ("wht6", 2000u64),
        ("bf16", 5120u64),
        ("qw4-wht6", 1600u64),
        ("qw4-bf16", 4096u64),
    ] {
        for &rows in &[8192u64, 2048] {
            for &k in &[1u64, 2, 4] {
                v.push((label, rb, rows, k));
            }
        }
    }
    v
}

fn rank_main(
    rank: u32,
    tx: mpsc::Sender<(u64, u64)>,
    rx: mpsc::Receiver<(u64, u64)>,
    bar: Arc<Barrier>,
) -> Result<Vec<String>, String> {
    let e = |x: saber_hip::Error| format!("rank {rank}: {x}");
    let hip = HipThread::spawn(HIP_LIB).map_err(e)?;
    let dev = rank as i32;
    hip.set_device(dev).map_err(e)?;
    hip.enable_peer_access(1 - dev).map_err(e)?;
    let compute = hip.create_stream(StreamFlags::NonBlocking).map_err(e)?;
    let mut w = DmaWire::new(&hip, dev, 1 - dev, 8192 * 5120).map_err(e)?;
    tx.send(w.local()).map_err(|x| x.to_string())?;
    let (pw, pk) = rx.recv().map_err(|x| x.to_string())?;
    w.connect(pw, pk);
    let ev: Vec<_> = (0..5)
        .map(|_| hip.create_event(EventFlags::Default))
        .collect::<Result<_, _>>()
        .map_err(e)?;
    let mut out = Vec::new();
    for (label, rb, rows, k) in cases() {
        let slab = rows / k;
        let mut t: Vec<Vec<f32>> = vec![Vec::new(); k as usize];
        for rep in 0..REPS + 2 {
            hip.sync_stream(&compute).map_err(e)?;
            bar.wait();
            hip.record_event(&ev[0], &compute).map_err(e)?;
            let plan = w.send_slabs(&hip, &compute, rb, rows, slab).map_err(e)?;
            let n = plan.slabs.len();
            for i in 0..n {
                w.ready(&hip, &compute, i).map_err(e)?;
            }
            for (i, evi) in ev.iter().skip(1).take(n).enumerate() {
                w.wait_slab(&hip, &compute, i).map_err(e)?;
                hip.record_event(evi, &compute).map_err(e)?;
            }
            w.finish(&hip, &compute, false).map_err(e)?;
            hip.sync_stream(&compute).map_err(e)?;
            if rep >= 2 {
                for (ti, evi) in t.iter_mut().zip(ev.iter().skip(1)) {
                    ti.push(hip.elapsed_ms(&ev[0], evi).map_err(e)? * 1e3);
                }
            }
        }
        let med = |v: &mut Vec<f32>| {
            v.sort_by(|a, b| a.total_cmp(b));
            (v[v.len() / 2], v[0], v[v.len() - 1])
        };
        let mut s = format!(
            "rank {rank} {label} rows {rows} ({} B) slabs {k}:",
            rows * rb
        );
        for (i, ti) in t.iter_mut().enumerate() {
            let (m, lo, hi) = med(ti);
            s += &format!(" s{i} {m:.0} [{lo:.0}..{hi:.0}] us");
        }
        let gbs = (rows * rb) as f64 / f64::from(t[k as usize - 1][REPS / 2]) / 1e3;
        s += &format!(" -> {gbs:.1} GB/s");
        out.push(s);
    }
    hip.sync_stream(&compute).map_err(e)?;
    w.sync(&hip).map_err(e)?;
    Ok(out)
}

#[test]
#[ignore = "needs both cards (dev image, two-card lock): cargo test -p saber-hip --test dma_wire_fn_probe -- --ignored --nocapture"]
fn dma_wire_fn_probe_flashnext_bytes() {
    let bar = Arc::new(Barrier::new(2));
    let (t0, r1) = mpsc::channel();
    let (t1, r0) = mpsc::channel();
    let b1 = bar.clone();
    let h1 = std::thread::spawn(move || rank_main(1, t1, r1, b1));
    let a = rank_main(0, t0, r0, bar).expect("rank 0");
    let b = h1.join().expect("rank 1 panicked").expect("rank 1");
    for l in a.iter().chain(&b) {
        println!("FNDMA {l}");
    }
}
