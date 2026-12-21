//! Exercise the actual BF16 code objects on two cards. Run via tools/p2p_check.sh.
use saber_hip::{DmaWire, HipThread, StreamFlags};
use std::sync::mpsc::{channel, Receiver, Sender};

type Endpoint = (u64, u64);

fn args(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

// Finite BF16 values with unlike signs, exponents and nontrivial rounding.
fn value(rank: i32, call: usize, i: usize) -> u16 {
    let x = (i as u32).wrapping_mul(0x9e3779b9) ^ (call as u32 * 7919);
    let bits = x.rotate_left(rank as u32 * 13);
    ((bits & 0x83ff) as u16) | 0x3c00
}

fn rank(dev: i32, tx: Sender<Endpoint>, rx: Receiver<Endpoint>) {
    let hip = HipThread::spawn("/opt/rocm/lib/libamdhip64.so.7").unwrap();
    hip.set_device(dev).unwrap();
    hip.enable_peer_access(1 - dev).unwrap();
    let stream = hip.create_stream(StreamFlags::NonBlocking).unwrap();
    let image = |stem: &str| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../prebuilt/gfx1201");
        let dir = if path.is_dir() {
            path
        } else {
            "prebuilt/gfx1201".into()
        };
        std::fs::read(dir.join(format!("{stem}.hsaco"))).unwrap()
    };
    let first = image("flashnext_ar_gp");
    let second = image("saber_ar_dw6s");
    let qw = hip.load_module(&first).unwrap();
    let q27 = hip.load_module(&second).unwrap();
    let pack = hip.get_function(&qw, "qw4_ar_sdma_bf16_pack").unwrap();
    let add = hip
        .get_function(&qw, "qw4_ar_sdma_bf16_unpack_add")
        .unwrap();
    let enc = hip.get_function(&q27, "sar_dw6_encode_dw").unwrap();
    let wb = hip.get_function(&q27, "sar_dw6_wb").unwrap();
    let dec = hip.get_function(&q27, "sar_dw6_decode_dw").unwrap();
    let cap = 777 * 10240;
    let mut wire = DmaWire::new(&hip, dev, 1 - dev, cap).unwrap();
    tx.send(wire.local()).unwrap();
    let (base, words) = rx.recv().unwrap();
    wire.connect(base, words);
    let src = hip.malloc(cap).unwrap();
    let local = hip.malloc(cap).unwrap();
    let out = hip.malloc(cap).unwrap();
    hip.memset(wire.window(), 0xa5, &stream).unwrap();
    hip.sync_stream(&stream).unwrap();
    let mut checked = 0;
    for (call, rows) in [
        1, 31, 32, 33, 64, 65, 255, 256, 257, 300, 511, 512, 513, 777,
    ]
    .into_iter()
    .enumerate()
    {
        for hidden in [2048u64, 5120] {
            let rb = hidden * 2;
            let n = (rows * hidden) as usize;
            let bytes: Vec<u8> = (0..n)
                .flat_map(|i| value(dev, call, i).to_le_bytes())
                .collect();
            hip.memcpy_h2d_at_blocking(&src, 0, &bytes, &stream)
                .unwrap();
            wire.send_slabs(&hip, &stream, rb, rows, rows.next_multiple_of(4))
                .unwrap();
            let send = wire.send_slot().unwrap();
            let groups = rows * hidden / 64;
            let own = local.addr().as_u64();
            let input = src.addr().as_u64();
            let output = out.addr().as_u64();
            if hidden == 2048 {
                for dst in [send, own] {
                    hip.launch(
                        &pack,
                        [32, 1, 1],
                        [256, 1, 1],
                        0,
                        &stream,
                        &mut args(&[input, dst, groups | (rows << 32), 0]),
                    )
                    .unwrap();
                }
            } else {
                let (pw, ps) = wire.pulled_word().unwrap().unwrap_or((wire.local().1, 0));
                hip.launch(
                    &enc,
                    [24, 1, 1],
                    [1024, 1, 1],
                    0,
                    &stream,
                    &mut args(&[input, send, own, groups, 0, pw, ps.into()]),
                )
                .unwrap();
                hip.launch(&wb, [1, 1, 1], [32, 1, 1], 0, &stream, &mut [])
                    .unwrap();
            }
            wire.ready(&hip, &stream, 0).unwrap();
            let win = wire.wait_slab(&hip, &stream, 0).unwrap();
            let (flag, seq) = wire.flag_word(0).unwrap();
            let (ctr, ack, s) = wire.ack_ticket().unwrap();
            if hidden == 2048 {
                hip.launch(
                    &add,
                    [32, 1, 1],
                    [256, 1, 1],
                    0,
                    &stream,
                    &mut args(&[
                        win,
                        own,
                        output,
                        flag,
                        ack,
                        ctr,
                        groups | (rows << 32),
                        0,
                        seq.into(),
                    ]),
                )
                .unwrap();
            } else {
                hip.launch(
                    &dec,
                    [24, 1, 1],
                    [1024, 1, 1],
                    0,
                    &stream,
                    &mut args(&[
                        win,
                        own,
                        output,
                        groups,
                        0,
                        flag,
                        seq.into(),
                        ctr,
                        ack,
                        s.into(),
                    ]),
                )
                .unwrap();
            }
            wire.finish(&hip, &stream, true).unwrap();
            let mut got = vec![0; n * 2];
            hip.memcpy_d2h_at_blocking(&mut got, &out, 0, &stream)
                .unwrap();
            for (i, b) in got.chunks_exact(2).enumerate() {
                let f = |r| f32::from_bits(u32::from(value(r, call, i)) << 16);
                let bits = (f(dev) + f(1 - dev)).to_bits();
                let expected = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
                assert_eq!(
                    u16::from_le_bytes([b[0], b[1]]),
                    expected,
                    "rank {dev}, {rows} x {hidden} at {i}"
                );
            }
            checked += n;
        }
    }
    wire.sync(&hip).unwrap();
    let mut guard = [0; 4096];
    hip.memcpy_d2h_at_blocking(&mut guard, wire.window(), 2 * wire.stride(), &stream)
        .unwrap();
    assert!(guard.iter().all(|b| *b == 0xa5));
    tx.send((0, 0)).unwrap();
    rx.recv().unwrap();
    println!(
        "rank {dev}: {checked} BF16 sums, {} padded bytes",
        wire.stats.bytes - wire.stats.payload_bytes
    );
}

#[test]
#[ignore = "two GPUs and rebuilt gfx1201 kernels"]
fn exact_dma_sums_match_rne() {
    let (a, b) = channel();
    let (c, d) = channel();
    let t = std::thread::spawn(move || rank(1, a, d));
    rank(0, c, b);
    t.join().unwrap();
}
