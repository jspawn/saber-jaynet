//! DMA-WIRE: the two-card byte test of [`saber_hip::DmaWire`] (needs both cards; `#[ignore]`d on
//! the host, run under the two-card lock in the dev image with `-- --ignored`).
//!
//! Both ranks run the same calls in lockstep: every call fills the rank's send slot with a pattern
//! unique to (rank, call, row, byte), sends it in K slabs (K = 1, 2, 4, and odd row counts), the
//! compute stream waits every slab, the host reads the slot back after the COMPUTE stream drains
//! (never the copy stream): a flag that landed before its data, a slot reused before its ack or a
//! slab copied to the wrong rows reads a previous call's / another row's bytes -> a FAIL. The
//! negative control reads the message's tail WITHOUT waiting the flags and must see stale bytes at
//! least once.

use saber_hip::{DmaWire, HipThread, StreamFlags};

const HIP_LIB: &str = "/opt/rocm/lib/libamdhip64.so.7";
use std::sync::mpsc;

const RB: u64 = 4608; // one [*, 2,304] bf16 row
const SLOT_ROWS: u64 = 2048;

/// Peer access on (a second test in the same process finds it already on: not an error).
fn peer_on(hip: &HipThread, dev: i32) -> Result<(), saber_hip::Error> {
    match hip.enable_peer_access(1 - dev) {
        Err(x) if x.to_string().contains("AlreadyEnabled") => Ok(()),
        r => r,
    }
}

fn pattern(rank: u32, call: u32, rows: u64) -> Vec<u8> {
    let mut v = vec![0u8; (rows * RB) as usize];
    for (i, b) in v.iter_mut().enumerate() {
        let x = (i as u64)
            .wrapping_mul(0x9E37_79B9)
            .wrapping_add(u64::from(call) * 0x1F3D_5B79 + u64::from(rank) * 0x7F4A_7C15);
        *b = (x ^ (x >> 13)) as u8;
    }
    v
}

fn rank_main(
    rank: u32,
    tx: mpsc::Sender<(u64, u64)>,
    rx: mpsc::Receiver<(u64, u64)>,
    cases: Vec<(u64, u64, bool)>,
) -> Result<(u64, u64), String> {
    let e = |x: saber_hip::Error| format!("rank {rank}: {x}");
    let hip = HipThread::spawn(HIP_LIB).map_err(e)?;
    let dev = rank as i32;
    hip.set_device(dev).map_err(e)?;
    peer_on(&hip, dev).map_err(e)?;
    let compute = hip.create_stream(StreamFlags::NonBlocking).map_err(e)?;
    let mut w = DmaWire::new(&hip, dev, 1 - dev, SLOT_ROWS * RB).map_err(e)?;
    tx.send(w.local()).map_err(|x| x.to_string())?;
    let (pw, pk) = rx.recv().map_err(|x| x.to_string())?;
    w.connect(pw, pk);
    let mut win = vec![0u8; (2 * SLOT_ROWS * RB + 4096) as usize];
    let (mut checked, mut stale) = (0u64, 0u64);
    for (call, &(rows, slab, control)) in cases.iter().enumerate() {
        let call = call as u32 + 1;
        let plan = w.send_slabs(&hip, &compute, RB, rows, slab).map_err(e)?;
        assert_eq!(plan.s, call);
        // the send slot is free once `compute` passed the pulled wait queued by send_slabs
        hip.sync_stream(&compute).map_err(e)?;
        hip.memcpy_h2d_at_blocking(
            w.send_window(),
            plan.slot * SLOT_ROWS * RB,
            &pattern(rank, call, rows),
            &compute,
        )
        .map_err(e)?;
        let k = plan.slabs.len();
        for i in 0..k {
            w.ready(&hip, &compute, i).map_err(e)?;
        }
        // the control: the message's last 64 KiB read at once, before any flag wait (the pull of the
        // last slab is still crossing) -- it must see stale bytes at least once
        let mut tail = vec![0u8; 65536];
        if control {
            let at = plan.slot * SLOT_ROWS * RB + rows * RB - tail.len() as u64;
            hip.memcpy_d2h_at_blocking(&mut tail, w.window(), at, &compute)
                .map_err(e)?;
        } else {
            for i in 0..k {
                w.wait_slab(&hip, &compute, i).map_err(e)?;
            }
        }
        hip.sync_stream(&compute).map_err(e)?;
        hip.memcpy_d2h_blocking(&mut win, w.window(), &compute)
            .map_err(e)?;
        let off = (plan.slot * SLOT_ROWS * RB) as usize;
        let got = &win[off..off + (rows * RB) as usize];
        let want = pattern(1 - rank, call, rows);
        if control {
            if tail != want[want.len() - tail.len()..] {
                stale += 1;
            }
            for i in 0..k {
                w.wait_slab(&hip, &compute, i).map_err(e)?;
            }
        } else {
            if got != want.as_slice() {
                let first = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
                return Err(format!(
                    "rank {rank} call {call} rows {rows} slab {slab}: byte {first} (row {}) differs",
                    first as u64 / RB
                ));
            }
            checked += 1;
        }
        w.finish(&hip, &compute, false).map_err(e)?;
    }
    hip.sync_stream(&compute).map_err(e)?;
    w.sync(&hip).map_err(e)?;
    Ok((checked, stale))
}

#[test]
#[ignore = "needs both cards (dev image, two-card lock): cargo test -p saber-hip --test dma_wire_two_card -- --ignored"]
fn dma_wire_two_card_bytes_every_slab_count_and_odd_rows() {
    let mut cases = Vec::new();
    for rep in 0..6 {
        for &rows in &[2048u64, 23, 129, 300, 777, 1023, 1999, 2047] {
            for &k in &[1u64, 2, 4] {
                let slab = (rows / k).max(8) / 8 * 8; // 8 x 4,608 = 9 x 4,096 (DW_ALIGN)
                cases.push((rows, slab, false));
            }
        }
        // back-to-back calls with the slot alternating, no host gap: the ack's job
        for _ in 0..4 {
            cases.push((2048, 1024 + 64 * rep, false));
        }
    }
    // the negative control last: a read without the flag waits (large message: the copy is
    // still crossing when the host reads)
    for _ in 0..8 {
        cases.push((2048, 1024, true));
    }
    let (t0, r1) = mpsc::channel();
    let (t1, r0) = mpsc::channel();
    let c1 = cases.clone();
    let h1 = std::thread::spawn(move || rank_main(1, t1, r1, c1));
    let a = rank_main(0, t0, r0, cases.clone());
    let b = h1.join().expect("rank 1 panicked");
    let (ca, sa) = a.expect("rank 0");
    let (cb, sb) = b.expect("rank 1");
    let n = cases.iter().filter(|c| !c.2).count() as u64;
    assert_eq!((ca, cb), (n, n));
    println!("dma wire: {n} calls a rank byte-equal; control stale reads {sa} / {sb} of 8");
    assert!(
        sa + sb > 0,
        "the no-wait control never read a stale slot: the test proves nothing"
    );
}

/// INK-WAVE2: the wavefront's form -- groups of calls run with TWO open calls (`set_max_open(2)`):
/// call n + 1 begins (its slot = the other one) and is readied while call n is still open; then call
/// n is selected, waited, read back and finished (its slot freed for call n + 2). A group of one call
/// runs on the one-call wire (`set_max_open(1)`, as between the engine's pairs). The flag / ack /
/// pulled words are keyed by the global call count (monotonic): a word that went backwards, or a
/// flag of call n + 1 taken for call n's, reads the other slot's or a previous call's bytes -> FAIL.
fn rank_wave(
    rank: u32,
    tx: mpsc::Sender<(u64, u64)>,
    rx: mpsc::Receiver<(u64, u64)>,
    groups: Vec<Vec<(u64, u64)>>,
) -> Result<(u64, u64), String> {
    let e = |x: saber_hip::Error| format!("rank {rank}: {x}");
    let hip = HipThread::spawn(HIP_LIB).map_err(e)?;
    let dev = rank as i32;
    hip.set_device(dev).map_err(e)?;
    peer_on(&hip, dev).map_err(e)?;
    let compute = hip.create_stream(StreamFlags::NonBlocking).map_err(e)?;
    let mut w = DmaWire::new(&hip, dev, 1 - dev, SLOT_ROWS * RB).map_err(e)?;
    tx.send(w.local()).map_err(|x| x.to_string())?;
    let (pw, pk) = rx.recv().map_err(|x| x.to_string())?;
    w.connect(pw, pk);
    let mut win = vec![0u8; (2 * SLOT_ROWS * RB + 4096) as usize];
    let (mut checked, mut both_open) = (0u64, 0u64);
    let mut call = 0u32;
    // (call, rows, slot, slabs) of an open call
    let close = |w: &mut DmaWire,
                 win: &mut Vec<u8>,
                 (s, rows, slot, k): (u32, u64, u64, usize)|
     -> Result<(), String> {
        w.select(s).map_err(e)?;
        assert_eq!(w.open_plan().map(|p| p.s), Some(s));
        for i in 0..k {
            w.wait_slab(&hip, &compute, i).map_err(e)?;
        }
        hip.sync_stream(&compute).map_err(e)?;
        hip.memcpy_d2h_blocking(win, w.window(), &compute)
            .map_err(e)?;
        let off = (slot * SLOT_ROWS * RB) as usize;
        let got = &win[off..off + (rows * RB) as usize];
        let want = pattern(1 - rank, s, rows);
        if got != want.as_slice() {
            let first = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
            return Err(format!(
                "rank {rank} two-open call {s} rows {rows}: byte {first} (row {}) differs",
                first as u64 / RB
            ));
        }
        w.finish(&hip, &compute, false).map_err(e)
    };
    for g in &groups {
        w.set_max_open(if g.len() > 1 { 2 } else { 1 }).map_err(e)?;
        let mut open: std::collections::VecDeque<(u32, u64, u64, usize)> = Default::default();
        for &(rows, slab) in g {
            if open.len() == 2 {
                let o = open.pop_front().expect("open");
                close(&mut w, &mut win, o)?;
                checked += 1;
            }
            call += 1;
            let plan = w.send_slabs(&hip, &compute, RB, rows, slab).map_err(e)?;
            assert_eq!(plan.s, call);
            assert_eq!(
                plan.slot,
                u64::from(call & 1),
                "the slot is the global parity"
            );
            hip.sync_stream(&compute).map_err(e)?;
            hip.memcpy_h2d_at_blocking(
                w.send_window(),
                plan.slot * SLOT_ROWS * RB,
                &pattern(rank, call, rows),
                &compute,
            )
            .map_err(e)?;
            for i in 0..plan.slabs.len() {
                w.ready(&hip, &compute, i).map_err(e)?;
            }
            open.push_back((plan.s, rows, plan.slot, plan.slabs.len()));
            if open.len() == 2 {
                both_open += 1;
                // a third call refuses while two are open
                assert!(w.send_slabs(&hip, &compute, RB, 8, 8).is_err());
            }
        }
        // consumers close in call order (the ack word is monotonic)
        while let Some(o) = open.pop_front() {
            close(&mut w, &mut win, o)?;
            checked += 1;
        }
    }
    hip.sync_stream(&compute).map_err(e)?;
    w.sync(&hip).map_err(e)?;
    Ok((checked, both_open))
}

#[test]
#[ignore = "needs both cards (dev image, two-card lock): cargo test -p saber-hip --test dma_wire_two_card -- --ignored"]
fn dma_wire_two_card_two_open_calls_both_slots_select_monotonic_words() {
    let mut groups: Vec<Vec<(u64, u64)>> = Vec::new();
    for rep in 0..4u64 {
        // a pair's chunk A / B (the engine's 2 slabs a call), then a lone chunk, then a long wave
        for &rows in &[2048u64, 1023, 2047, 777] {
            let slab = (rows / 2).max(8) / 8 * 8;
            groups.push(vec![(rows, slab), (2048, 1024 + 64 * rep)]);
            groups.push(vec![(rows, slab)]);
        }
        groups.push(
            (0..9)
                .map(|i| {
                    let rows = [2048u64, 1999, 300, 2048][i % 4];
                    (rows, (rows / (1 + i as u64 % 3)).max(8) / 8 * 8)
                })
                .collect(),
        );
    }
    let (t0, r1) = mpsc::channel();
    let (t1, r0) = mpsc::channel();
    let g1 = groups.clone();
    let h1 = std::thread::spawn(move || rank_wave(1, t1, r1, g1));
    let a = rank_wave(0, t0, r0, groups.clone());
    let b = h1.join().expect("rank 1 panicked");
    let (ca, oa) = a.expect("rank 0");
    let (cb, ob) = b.expect("rank 1");
    let n = groups.iter().map(|g| g.len() as u64).sum::<u64>();
    assert_eq!((ca, cb), (n, n));
    assert!(
        oa > 0 && oa == ob,
        "two calls were open at once {oa} / {ob} times"
    );
    println!("dma wire two-open: {n} calls a rank byte-equal, two calls open {oa} times");
}
