//! Check every decoder mixer in a real Qwen4 pack against the CPU FITQ decoder.
use saber_hip::{HipThread, StreamFlags};
use saber_mem::fitq::{FitqFile, HC_ELEMENTS, HC_WORKSPACE};
use std::path::Path;

#[test]
fn tiled_weights_preserve_every_bit() {
    for k in [256, 8192] {
        let raw: Vec<u8> = (0..32 * k)
            .flat_map(|i| ((i * 31337 + i / 65536) as u16).to_le_bytes())
            .collect();
        let tiled = saber_mem::fitq::tile_hc_bf16(&raw, k);
        assert_eq!(raw.len(), tiled.len());
        for (i, pair) in tiled.chunks_exact(2).enumerate() {
            let tile = i / 256;
            let row = tile / (k / 16) * 16 + (i / 16) % 16;
            let col = tile % (k / 16) * 16 + i % 16;
            let offset = 2 * (row * k + col);
            assert_eq!(pair, &raw[offset..offset + 2]);
        }
    }
}

#[test]
#[ignore = "requires gfx1201 and Qwen4 FITQ, run tools/hc_check.sh weights"]
fn mixer_weights_match_cpu() {
    let file = FitqFile::open(Path::new("/pack/model.fitq")).unwrap();
    let hip = HipThread::spawn("/opt/rocm/lib/libamdhip64.so.7").unwrap();
    hip.set_device(0).unwrap();
    let stream = hip.create_stream(StreamFlags::NonBlocking).unwrap();
    let image = std::fs::read("prebuilt/gfx1201/flashnext_hc8p_qw4.hsaco").unwrap();
    let module = hip.load_module(&image).unwrap();
    let col = hip.get_function(&module, "qw4_hc_fitq_cols").unwrap();
    let row = hip.get_function(&module, "qw4_hc_fitq_rows").unwrap();
    let down = hip.malloc(HC_ELEMENTS + 32768).unwrap();
    let up = hip.malloc(HC_ELEMENTS + 32768).unwrap();
    let tmp = hip.malloc(HC_WORKSPACE).unwrap();
    let mut got = vec![0u8; (4 * HC_ELEMENTS) as usize];
    let mut pairs = 0;
    for layer in 0..40 {
        for block in ["attn", "mlp"] {
            let base = format!(
                "model.language_model.layers.{layer}.{block}_hyper_connection.input_mix_weight"
            );
            let mut want = Vec::new();
            for (kind, dst) in [("down", &down), ("up", &up)] {
                let name = format!("{base}_{kind}.weight");
                let rec = file.hc_plain8(&name, kind == "down").unwrap();
                hip.memcpy_h2d_at_blocking(dst, 0, &rec, &stream).unwrap();
                want.extend(file.decode_tensor_bf16(&name).unwrap());
            }
            let buf = tmp.addr().as_u64();
            let mut args: Vec<_> = [
                down.addr().as_u64(),
                up.addr().as_u64(),
                buf,
                buf + HC_ELEMENTS * 8,
            ]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
            hip.launch(&col, [512, 2, 1], [256, 1, 1], 0, &stream, &mut args[..24])
                .unwrap();
            hip.launch(&row, [8448, 1, 1], [256, 1, 1], 0, &stream, &mut args)
                .unwrap();
            hip.memcpy_d2h_at_blocking(&mut got, &tmp, HC_ELEMENTS * 8, &stream)
                .unwrap();
            assert_eq!(want.len(), got.len());
            if let Some(i) = got.iter().zip(&want).position(|(x, y)| x != y) {
                panic!("{base} byte {i}: got {} expected {}", got[i], want[i]);
            }
            pairs += 1;
        }
    }
    println!("{} weights match CPU decode", pairs * 2 * HC_ELEMENTS);
}

/// Compare each fused entry point with the resident BF16 two-kernel path.
/// Include partial tiles on both sides of the verification-width boundaries.
#[test]
#[ignore = "requires gfx1201, run tools/hc_check.sh fused"]
fn fused_bf16_matches_split() {
    let hip = HipThread::spawn("/opt/rocm/lib/libamdhip64.so.7").unwrap();
    hip.set_device(0).unwrap();
    let st = hip.create_stream(StreamFlags::NonBlocking).unwrap();
    let load = |stem| {
        let bytes = std::fs::read(format!("prebuilt/gfx1201/flashnext_{stem}_qw4.hsaco")).unwrap();
        hip.load_module(&bytes).unwrap()
    };
    let split = load("hc");
    let fused = load("hc141");
    let mut seed = 7u32;
    let mut alloc = |n: usize, scale: f32| {
        let buf = hip.malloc(n as u64 * 2).unwrap();
        let mut data = vec![0; n * 2];
        if scale != 0.0 {
            for x in data.chunks_exact_mut(2) {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = (seed as i32 as f32) * (scale / 2147483648.0);
                x.copy_from_slice(&v.to_le_bytes()[2..]);
            }
        }
        hip.memcpy_h2d_at_blocking(&buf, 0, &data, &st).unwrap();
        buf
    };
    // Cycle through 128 MiB of weights so repeated graph replays cannot
    // serve both projections from the last-level cache.
    const PAIRS: usize = 16;
    let inputs = [
        alloc(64 * 8192, 2.),
        alloc(64 * 2048, 1.),
        alloc(64 * 4, 4.),
        alloc(8192, 0.2),
        alloc(PAIRS * 8192 * 256, 0.03125),
        alloc(8192 * 4, 0.03125),
        alloc(PAIRS * 8192 * 256, 0.125),
    ];
    let [src, blk, inj, nw, wdn, wij, wup] = inputs.each_ref().map(|x| x.addr().as_u64());
    let pack = |buf: &saber_hip::DevicePtr, k| {
        let mut src = vec![0u8; PAIRS * 8192 * 256 * 2];
        hip.memcpy_d2h_at_blocking(&mut src, buf, 0, &st).unwrap();
        let dst = saber_mem::fitq::tile_hc_bf16(&src, k);
        let packed = hip.malloc(dst.len() as u64).unwrap();
        hip.memcpy_h2d_at_blocking(&packed, 0, &dst, &st).unwrap();
        packed
    };
    let pd = pack(&inputs[4], 8192);
    let pu = pack(&inputs[6], 256);
    let workspace = [
        alloc(8 * 64 * 272 * 2, 0.),
        alloc(64 * 8, 0.),
        alloc(128, 0.),
        alloc(64 * 256, 0.),
        alloc(64 * 8192, 0.),
        alloc(128, 0.),
    ];
    let [part, rr, cnt, lora, xn, bar] = workspace.each_ref().map(|x| x.addr().as_u64());
    let launch = |module, name: &str, grid, block, ptrs: &[u64], vals: &[u32]| {
        let func = hip.get_function(module, name).unwrap();
        let mut args: Vec<_> = ptrs
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .chain(vals.iter().flat_map(|v| v.to_le_bytes()))
            .collect();
        args.resize(args.len().next_multiple_of(8), 0);
        hip.launch(&func, grid, [block, 1, 1], 0, &st, &mut args)
            .unwrap();
    };
    for (m, width1) in (1u32..=24)
        .chain([28, 30, 32, 33, 40, 48, 56, 57, 64])
        .map(|m| (m, false))
        .chain((2..=16).map(|m| (m, true)))
    {
        let band = if width1 {
            "k16_"
        } else if m <= 16 {
            ""
        } else if m <= 32 {
            "m32_"
        } else {
            "m64_"
        };
        let (cfg, sps, waves, groups) = if m == 1 || width1 {
            ("m1w3t1d", 4, 3, 6)
        } else {
            ("m1w7t1", 2, 7, 3)
        };
        let rows = m.div_ceil(16);
        for op in ["mix", "expand", "combine", "final"] {
            let mut run = |du: bool, tiled: bool| {
                let out = [
                    alloc(64 * 8192, 0.),
                    alloc(64 * 4, 0.),
                    alloc(64 * 2048, 0.),
                ];
                let [hid, injo, bi] = out.each_ref().map(|x| x.addr().as_u64());
                let eps = 1e-6f32.to_bits();
                let wij = if op == "final" { 0 } else { wij };
                // Poison the entire shared scratch separately for each path.
                // A missing store must not inherit the reference activation.
                let poison = vec![if du { 0xff } else { 0x7f }; 64 * 256 * 2];
                hip.memcpy_h2d_at_blocking(&workspace[3], 0, &poison, &st)
                    .unwrap();
                let measure = op == "combine";
                if measure {
                    hip.begin_capture(&st, saber_hip::StreamCaptureMode::ThreadLocal)
                        .unwrap();
                }
                for pair in 0..if measure { PAIRS } else { 1 } {
                    let off = pair as u64 * 8192 * 256 * 2;
                    let (wdn, wup) = (wdn + off, wup + off);
                    if du {
                        let (wdn, wup, layout) = if tiled {
                            (pd.addr().as_u64() + off, pu.addr().as_u64() + off, "tile_")
                        } else {
                            (wdn, wup, "")
                        };
                        launch(
                            &fused,
                            &format!("qw4_hc_du_{layout}{band}{op}_bf16"),
                            [64, 1, 1],
                            256,
                            &[
                                src, blk, inj, hid, nw, wdn, wij, wup, lora, bar, xn, injo, bi,
                            ],
                            &[m, eps],
                        );
                    } else {
                        launch(
                            &split,
                            &format!("fn_hc_down_{op}_v2_{cfg}"),
                            [sps * 4, rows, groups],
                            waves * 32,
                            &[src, blk, inj, hid, nw, wdn, wij, part, rr, cnt, lora, injo],
                            &[m, sps, eps],
                        );
                        launch(
                            &split,
                            "fn_hc_up_bf16_v2_s1d",
                            [128, rows, 1],
                            128,
                            &[
                                if op == "mix" { src } else { hid },
                                rr,
                                nw,
                                lora,
                                wup,
                                bi,
                                0,
                                0,
                                0,
                                0,
                                0,
                            ],
                            &[m],
                        );
                    }
                }
                if measure {
                    let graph = hip.end_capture(&st).unwrap();
                    let exec = hip.instantiate(&graph).unwrap();
                    let event = || hip.create_event(saber_hip::EventFlags::Default).unwrap();
                    let (start, end) = (event(), event());
                    for _ in 0..8 {
                        hip.graph_launch(&exec, &st).unwrap();
                    }
                    let mut times = [0f32; 9];
                    for us in &mut times {
                        hip.record_event(&start, &st).unwrap();
                        for _ in 0..16 {
                            hip.graph_launch(&exec, &st).unwrap();
                        }
                        hip.record_event(&end, &st).unwrap();
                        hip.sync_event(&end).unwrap();
                        *us = hip.elapsed_ms(&start, &end).unwrap() * 1000.0 / (16 * PAIRS) as f32;
                    }
                    times.sort_by(f32::total_cmp);
                    println!(
                        "rows={m} width1={width1} fused={du} tiled={tiled} us/mix={:.3}",
                        times[4]
                    );
                }
                let mut bytes = Vec::new();
                for (buf, n) in out.iter().zip([8192, 4, 2048]) {
                    let mut v = vec![0; 64 * n * 2];
                    hip.memcpy_d2h_at_blocking(&mut v, buf, 0, &st).unwrap();
                    bytes.extend(v);
                }
                let mut activation = vec![0; 64 * 256 * 2];
                hip.memcpy_d2h_at_blocking(&mut activation, &workspace[3], 0, &st)
                    .unwrap();
                let used = m as usize * 256 * 2;
                assert_eq!(&activation[used..], &poison[used..], "activation overrun");
                bytes.extend_from_slice(&activation[..used]);
                bytes
            };
            let expected = run(false, false);
            for &tiled in if m <= 16 {
                &[false, true][..]
            } else {
                &[false][..]
            } {
                let actual = run(true, tiled);
                if let Some(i) = expected.iter().zip(&actual).position(|(a, b)| a != b) {
                    panic!(
                        "{op} tiled={tiled} rows={m} byte {i} expected {} got {}",
                        expected[i], actual[i]
                    );
                }
            }
        }
    }
}

/// Compare the ten-row fused router with the two launches used by TP2.
/// Check every routing table, including padding, ties, and each split-K partial.
#[test]
#[ignore = "requires gfx1201, run tools/hc_check.sh front10"]
fn front10_matches_split() {
    let hip = HipThread::spawn("/opt/rocm/lib/libamdhip64.so.7").unwrap();
    hip.set_device(0).unwrap();
    let st = hip.create_stream(StreamFlags::NonBlocking).unwrap();
    let load = |stem| {
        hip.load_module(&std::fs::read(format!("prebuilt/gfx1201/{stem}.hsaco")).unwrap())
            .unwrap()
    };
    let hc = load("flashnext_hc_qw4");
    let router = load("moe_route_q4");
    let gemm = hip.get_function(&hc, "fn_bgemm_sk_m16").unwrap();
    let route = hip
        .get_function(&router, "moe_route_topk8_sort_e256_lds_dpp")
        .unwrap();
    let front = hip
        .get_function(&router, "moe_front_e256_nw16_s4_dpp")
        .unwrap();
    let alloc = |data: &[u8]| {
        let buf = hip.malloc(data.len() as u64).unwrap();
        hip.memcpy_h2d_at_blocking(&buf, 0, data, &st).unwrap();
        buf
    };
    let mut seed = 77u32;
    let mut random = |n: usize| {
        let mut bytes = vec![0u8; 2 * n];
        for x in bytes.chunks_exact_mut(2) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let f = seed as i32 as f32 / 2147483648.0;
            x.copy_from_slice(&f.to_le_bytes()[2..]);
        }
        alloc(&bytes)
    };
    let w = random(256 * 2048);
    let addr = |d: &saber_hip::DevicePtr| d.addr().as_u64();
    let args = |ptrs: &[u64], vals: &[u32], tail: &[u64]| {
        let mut bytes: Vec<_> = ptrs
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .chain(vals.iter().flat_map(|x| x.to_le_bytes()))
            .collect();
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        bytes.extend(tail.iter().flat_map(|x| x.to_le_bytes()));
        bytes
    };
    for case in 0..24 {
        let a = if case < 4 {
            alloc(&vec![0; 10 * 2048 * 2])
        } else {
            random(10 * 2048)
        };
        let tm = 1 << (case % 3);
        let shared = case % 2;
        let run = |fused: bool| {
            // At most 80 distinct experts padded to 16 rows plus one shared tile.
            let sizes = [
                80,
                80,
                80,
                1296,
                1296,
                81,
                81,
                81,
                256,
                8,
                256,
                80,
                1,
                10 * 256 * 4,
                4,
                10 * 256 / 2,
            ];
            let buffers = sizes.map(|n| alloc(&vec![0; n * 4]));
            let ptrs = buffers.each_ref().map(addr);
            let input = [addr(&a), addr(&w), ptrs[13], ptrs[14], ptrs[15]];
            if fused {
                let mut p = args(&input, &[2048, 10, 0, 256, tm, shared], &ptrs[..10]);
                hip.launch(&front, [1, 1, 4], [512, 1, 1], 0, &st, &mut p)
                    .unwrap();
            } else {
                let mut p = args(&input, &[10, 256, 2048], &[]);
                hip.launch(&gemm, [4, 1, 4], [128, 1, 1], 0, &st, &mut p)
                    .unwrap();
                let mut p = args(&[ptrs[15]], &[10, 0, 256, tm, shared], &ptrs[..13]);
                hip.launch(&route, [1, 1, 1], [256, 1, 1], 0, &st, &mut p)
                    .unwrap();
            }
            (0..10)
                .chain([13, 14, 15])
                .map(|i| {
                    let mut out = vec![0; sizes[i] * 4];
                    hip.memcpy_d2h_at_blocking(&mut out, &buffers[i], 0, &st)
                        .unwrap();
                    out
                })
                .collect::<Vec<_>>()
        };
        let reference = run(false);
        let actual = run(true);
        for (table, (x, y)) in reference.iter().zip(&actual).enumerate() {
            if let Some(i) = x.iter().zip(y).position(|(a, b)| a != b) {
                panic!("case {case} table {table} offset {i}: {} vs {}", x[i], y[i]);
            }
        }
    }
}

/// Only the first grid segment is valid for a dense tree. Repeated RoPE
/// depths must still land in distinct scratch rows and physical KV slots.
#[test]
#[ignore = "requires gfx1201, run tools/hc_check.sh tree-attention"]
fn tree_attention_matches_split() {
    let hip = HipThread::spawn("/opt/rocm/lib/libamdhip64.so.7").unwrap();
    hip.set_device(0).unwrap();
    let st = hip.create_stream(StreamFlags::NonBlocking).unwrap();
    let load = |stem| {
        hip.load_module(&std::fs::read(format!("prebuilt/gfx1201/flashnext_{stem}.hsaco")).unwrap())
            .unwrap()
    };
    let glue = load("glue");
    let append = load("glue_kvi8");
    let front = load("attnfuse_kvi8");
    let alloc = |data: &[u8]| {
        let buf = hip.malloc(data.len() as u64).unwrap();
        hip.memcpy_h2d_at_blocking(&buf, 0, data, &st).unwrap();
        buf
    };
    let addr = |p: &saber_hip::DevicePtr| p.addr().as_u64();
    let longs = |v: &[i64]| alloc(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    let pair = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
    let launch = |module, sym: &str, grid, block, args: &[u64]| {
        let f = hip.get_function(module, sym).unwrap();
        let mut bytes: Vec<_> = args.iter().flat_map(|x| x.to_le_bytes()).collect();
        hip.launch(&f, grid, [block, 1, 1], 0, &st, &mut bytes)
            .unwrap();
    };
    let mut seed = 42u32;
    let mut random = |n: usize| {
        let mut data = vec![0; 2 * n];
        for x in data.chunks_exact_mut(2) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            x.copy_from_slice(&(seed as i32 as f32 / 2147483648.).to_le_bytes()[2..]);
        }
        alloc(&data)
    };
    let qw = random(256);
    let kw = random(256);
    let cs = random(64 * 2048);
    let rslot = longs(&(0..10).collect::<Vec<_>>());
    let slots = longs(&[14, 15, 16, 17, 18, 19, 20, 21, 23, 22]);
    for depth in [0, 511, 2037] {
        let pos = longs(
            &[0, 1, 2, 3, 4, 5, 6, 7, 2, 4]
                .repeat(3)
                .iter()
                .map(|x| depth + x)
                .collect::<Vec<_>>(),
        );
        for nkv in [1u32, 2] {
            let nq = nkv * 8;
            let stride = nq * 512 + 2 * nkv * 256 + 640;
            let input = random(stride as usize * 10);
            let value = addr(&input) + 2 * u64::from(nq * 512 + nkv * 256);
            let ikey = addr(&input) + 2 * u64::from(stride - 128);
            let run = |fused: bool| {
                let sizes = [
                    10 * nq * 512,
                    10 * nkv * 512,
                    2 * nkv * 8704,
                    10 * 256,
                    10 * 24,
                ];
                let out = sizes.map(|n| alloc(&vec![0xaa; n as usize]));
                let [q, k, kv, ring, rpos] = out.each_ref().map(addr);
                let mut norm = vec![
                    addr(&input),
                    addr(&qw),
                    addr(&kw),
                    addr(&cs),
                    addr(&pos),
                    q,
                    k,
                    pair(10, nq),
                    pair(nkv, stride),
                    pair(1e-6f32.to_bits(), 11),
                ];
                let grid = [(10 * (nq + nkv)).div_ceil(8), 1, 1];
                let one = 1f32.to_bits();
                let append_args = [
                    value,
                    u64::from(stride),
                    kv,
                    addr(&slots),
                    8704 * u64::from(nkv),
                    512,
                    8704,
                    ikey,
                    u64::from(stride),
                ];
                if fused {
                    norm.push(10);
                    norm.resize(20, 0); // unused indexer inputs
                    norm.extend([ring, rpos, 12, 0, 0, 0, 0]);
                    norm.extend(append_args);
                    norm.extend([addr(&rslot), pair(one, one)]);
                    launch(&front, "fn_attnfuse_front_h256_i8", grid, 256, &norm);
                } else {
                    norm.push(pair(11, 10));
                    launch(&glue, "fn_qk_norm_rope_h256_rot64_mi1_v2", grid, 256, &norm);
                    let mut args = vec![k, u64::from(nkv) * 256];
                    args.extend(append_args);
                    args.extend([
                        ring,
                        rpos,
                        addr(&rslot),
                        addr(&pos),
                        pair(10, one),
                        u64::from(one),
                    ]);
                    launch(
                        &append,
                        "fn_kv_append_ring_h256_i8",
                        [10, nkv, 1],
                        128,
                        &args,
                    );
                }
                out.iter()
                    .zip(sizes)
                    .map(|(p, n)| {
                        let mut bytes = vec![0; n as usize];
                        hip.memcpy_d2h_at_blocking(&mut bytes, p, 0, &st).unwrap();
                        bytes
                    })
                    .collect::<Vec<_>>()
            };
            let expected = run(false);
            let actual = run(true);
            for (j, (a, b)) in expected.iter().zip(&actual).enumerate() {
                if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
                    panic!(
                        "depth={depth} nkv={nkv} table={j} byte={i}: {} vs {}",
                        a[i], b[i]
                    );
                }
            }
        }
    }
}
