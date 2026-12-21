//! Exercise the shipped FP32 verification kernel, including an accepted-prefix restart.
use saber_hip::{HipThread, StreamFlags};

#[test]
#[ignore = "requires gfx1201 and ROCm"]
fn fp32_window_matches_decode_and_rollback() {
    let hip = HipThread::spawn("/opt/rocm/lib/libamdhip64.so.7").unwrap();
    hip.set_device(0).unwrap();
    let stream = hip.create_stream(StreamFlags::NonBlocking).unwrap();
    let image = std::fs::read("prebuilt/gfx1201/flashnext_gdn_fc.hsaco").unwrap();
    let module = hip.load_module(&image).unwrap();
    let kernel = hip
        .get_function(
            &module,
            "fn_gdn_recurrent_update_fc_f32s_k128_v128_ab1_norm0_vs1",
        )
        .unwrap();
    const N: usize = 8;
    const SLOT: usize = 128 * 128 * 4;
    let input = hip.malloc((N * 256) as u64).unwrap();
    let gates = hip.malloc(256).unwrap();
    let state = hip.malloc(((N + 1) * SLOT) as u64).unwrap();
    let output = hip.malloc((N * 256) as u64).unwrap();
    let indices = hip.malloc(128).unwrap();
    let cu = hip.malloc(8).unwrap();
    hip.memset(&gates, 0, &stream).unwrap();
    // q=k=v=e0, both gates 1/2. The only nonzero state element follows a
    // scalar recurrence that also detects an accidental FP16 round trip.
    let mut rows = vec![0u8; N * 256];
    for row in rows.chunks_mut(256) {
        row[..2].copy_from_slice(&0x3f80u16.to_le_bytes());
    }
    hip.memcpy_h2d_at_blocking(&input, 0, &rows, &stream)
        .unwrap();
    let launch = |start: usize, width: usize| {
        // Read the accepted slot at column width, write one snapshot per row.
        let idx: Vec<_> = (start + 1..=start + width)
            .chain([start.max(1), width + 1])
            .flat_map(|x| (x as u32).to_le_bytes())
            .collect();
        hip.memcpy_h2d_at_blocking(&indices, 0, &idx, &stream)
            .unwrap();
        hip.memcpy_h2d_at_blocking(&cu, 0, &((width as u64) << 32).to_le_bytes(), &stream)
            .unwrap();
        let x = input.addr().as_u64();
        let z = gates.addr().as_u64();
        let ix = indices.addr().as_u64();
        let dim = 128 * 128;
        let scale = (20f32.to_bits() as u64) << 32 | 1f32.to_bits() as u64;
        let mut args: Vec<_> = [
            x,
            x,
            x,
            z,
            z,
            1,
            z,
            z,
            state.addr().as_u64(),
            dim,
            dim,
            output.addr().as_u64() + (start * 256) as u64,
            cu.addr().as_u64(),
            ix,
            16,
            ix + ((width + 1) * 4) as u64,
            0,
            0,
            0,
            1 | (1 << 32),
            scale,
        ]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
        hip.launch(&kernel, [1, 1, 1], [256, 1, 1], 0, &stream, &mut args)
            .unwrap();
    };
    let read = || {
        let mut snapshots = vec![0u8; (N + 1) * SLOT];
        let mut out = vec![0u8; N * 256];
        hip.memcpy_d2h_at_blocking(&mut snapshots, &state, 0, &stream)
            .unwrap();
        hip.memcpy_d2h_at_blocking(&mut out, &output, 0, &stream)
            .unwrap();
        (snapshots, out)
    };
    hip.memset(&state, 0, &stream).unwrap();
    launch(0, N);
    let expected = read();
    let k = 1.0 / (1.0f32 + 1e-6).sqrt();
    let mut h = 0.0f32;
    for slot in expected.0.chunks_exact(SLOT).skip(1) {
        h *= 0.5;
        h += (1.0 - h * k) * 0.5 * k;
        let got = f32::from_le_bytes(slot[..4].try_into().unwrap());
        assert!((got - h).abs() < 2e-7, "{got} vs {h}");
        assert!(slot[4..].iter().all(|x| *x == 0));
    }
    assert!(expected.1.iter().any(|x| *x != 0));
    for accepted in [1, 3, 7] {
        hip.memset(&state, 0, &stream).unwrap();
        hip.memset(&output, 0, &stream).unwrap();
        launch(0, accepted);
        for t in accepted..N {
            launch(t, 1);
        }
        assert!(read() == expected, "restart after {accepted} rows");
    }
}

#[test]
#[ignore = "requires gfx1201 and ROCm"]
fn fp32_tree_commit_only_applies_accepted_ancestors() {
    let hip = HipThread::spawn("/opt/rocm/lib/libamdhip64.so.7").unwrap();
    hip.set_device(0).unwrap();
    let stream = hip.create_stream(StreamFlags::NonBlocking).unwrap();
    let image = std::fs::read("prebuilt/gfx1201/qw4_tree_commit.hsaco").unwrap();
    let module = hip.load_module(&image).unwrap();
    let kernel = hip
        .get_function(&module, "qw4_gdn_tree16_advance_layers_f32s_k128_v128")
        .unwrap();
    const DIM: usize = 128;
    const SLOT: usize = DIM * DIM;
    const K: usize = 16 * DIM;
    const ANCESTORS: usize = 2 * K + 16;
    const RECORD: usize = ANCESTORS + 16;
    let mut rec = vec![0u32; RECORD];
    // Accept node 2 with parent 0. Its rejected sibling must not affect the result.
    for (t, u) in [1.0f32, 1000., 1. / 65536.].into_iter().enumerate() {
        rec[t * DIM + 127] = u.to_bits();
        rec[K + t * DIM + 65] = 1f32.to_bits();
    }
    rec[ANCESTORS + 2] = 0b101;
    let state = hip.malloc((3 * SLOT * 4) as u64).unwrap();
    hip.memset(&state, 0, &stream).unwrap();
    let record = hip.malloc((RECORD * 4) as u64).unwrap();
    let bytes: Vec<_> = rec.into_iter().flat_map(u32::to_le_bytes).collect();
    hip.memcpy_h2d_at_blocking(&record, 0, &bytes, &stream)
        .unwrap();
    let table = hip.malloc(32).unwrap();
    let data: Vec<_> = [
        state.addr().as_u64(),
        record.addr().as_u64(),
        1 | (2 << 32),
        2,
    ]
    .into_iter()
    .flat_map(u64::to_le_bytes)
    .collect();
    hip.memcpy_h2d_at_blocking(&table, 0, &data, &stream)
        .unwrap();
    let p = table.addr().as_u64();
    let mut args: Vec<_> = [
        p,
        p + 8,
        SLOT as u64,
        SLOT as u64,
        p + 16,
        p + 20,
        RECORD as u64,
        RECORD as u64,
        p + 24,
    ]
    .into_iter()
    .flat_map(u64::to_le_bytes)
    .collect();
    hip.launch(&kernel, [1, 1, 1], [256, 1, 1], 0, &stream, &mut args)
        .unwrap();
    let mut got = vec![0u8; 3 * SLOT * 4];
    hip.memcpy_d2h_at_blocking(&mut got, &state, 0, &stream)
        .unwrap();
    for (i, cell) in got.chunks_exact(4).enumerate() {
        let expected = if i == 2 * SLOT + 127 * DIM + 65 {
            1.0 + 1. / 65536.
        } else {
            0.
        };
        assert_eq!(
            f32::from_le_bytes(cell.try_into().unwrap()),
            expected,
            "cell {i}"
        );
    }
}
