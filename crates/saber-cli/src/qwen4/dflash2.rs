//! Self-contained DFlash2 (`block_size = 8`, 5 causal sliding-window GQA8 layers, `rank = 256`,
//! `top_k = 16`) GPU runner for `Qwen/Qwen4-35B-A3B` (`RadixArk/Qwen4-35B-A3B-Dflash2`).
//!
//! All 5 draft layers (~790 MiB BF16) are replicated on both TP2 ranks so there is zero
//! AllReduce inside the 5-layer draft pass. The final 7 draft hidden states feed the target's
//! vocab-sharded `lm_head` across TP2, then a tiny 7 x 16 top-k merge + `dflash_selector_score`
//! + `dflash_selector_walk_greedy` yields the 7 draft token IDs.

#![allow(clippy::too_many_arguments)]

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{ensure, Context};
use saber_exec::{ArgBindings, LaunchCtx, Launcher, RankPeer};
use saber_hip::{
    DeviceAddr, DevicePtr, Event, EventFlags, HipThread, Job, MemcpyKind, PinnedBuf, Stream,
};
use saber_kernels::abi::{self, SigArg};
use saber_kernels::rules::{ArgValue, LaunchDescriptor, Shape as BindingShape, Slot};
use saber_mem::pack::PackReader;
use saber_model::qwen4_moe::Qwen4Dflash2Config;
use saber_serve::sampler::{NoiseSource, SeededNoise};

/// Parameters for lossless shared-exponential-race coupled drafting (mirroring Flash-Next's LR-N).
/// When provided on a sampled request (`temperature > 0`), rank 0 downloads the 7 KiB selector
/// lattice `df.scores` (`[7, 16, 16]` f32) and walks it using the exact same
/// `SeededNoise(seed, base_out_pos + step, 0)` draws that the target sampler will consume.
#[derive(Clone, Copy, Debug)]
pub struct CoupleParams {
    pub seed: u64,
    pub base_out_pos: u64,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
}

const SEL_STAGE_UNARY: usize = 0; // 7 * 16 * 4 = 448 B
const SEL_STAGE_CAND: usize = 512; // 7 * 16 * 8 = 896 B
const SEL_STAGE_ANCHOR: usize = 1536; // 4 B
const SEL_STAGE_WALK: usize = 1600; // 7 * 8 = 56 B
const SEL_STAGE_SCORES: usize = 2048; // 7 * 16 * 16 * 4 = 7168 B
const SEL_STAGE_INGEST_POS: usize = 9216; // followed by `window * 8` bytes for zero-sync prefill ingest

/// Walk a `[DRAFT_STEPS, SEL_TOPK, SEL_TOPK]` conditioned selector score lattice using the shared
/// exponential race `argmax_i (s_i / T - ln E(seed, base_out_pos + d, tok_i))` with `min_p`,
/// `top_k`, and `top_p` filtering over the 16 candidates at each step.
pub fn coupled_selector_walk(
    scores: &[f32],
    cands: &[i64],
    cp: CoupleParams,
) -> Vec<u32> {
    let mut drafts = Vec::with_capacity(DRAFT_STEPS);
    let inv_t = 1.0f32 / cp.temperature.max(1e-2);
    let mut prev = 0usize;
    let mut scaled = [0.0f32; SEL_TOPK];
    let mut alive = [false; SEL_TOPK];
    let mut probs = [0.0f64; SEL_TOPK];
    let mut order = [0usize; SEL_TOPK];

    for d in 0..DRAFT_STEPS {
        let row = &scores[(d * SEL_TOPK + prev) * SEL_TOPK..(d * SEL_TOPK + prev + 1) * SEL_TOPK];
        let ids = &cands[d * SEL_TOPK..(d + 1) * SEL_TOPK];
        let mut max_s = f32::NEG_INFINITY;
        for i in 0..SEL_TOPK {
            let s = row[i] * inv_t;
            scaled[i] = s;
            alive[i] = s.is_finite();
            if s > max_s {
                max_s = s;
            }
            order[i] = i;
        }
        // Sort candidate indices descending by scaled score (tie-break: lower token id).
        order.sort_by(|&a, &b| {
            scaled[b]
                .total_cmp(&scaled[a])
                .then_with(|| ids[a].cmp(&ids[b]))
        });

        // 1. min_p (applied before top_k / top_p, matching Saber's Sampler::sample order)
        if cp.min_p > 0.0 && max_s.is_finite() {
            let thresh = max_s + cp.min_p.ln();
            for i in 0..SEL_TOPK {
                if scaled[i] < thresh {
                    alive[i] = false;
                }
            }
            alive[order[0]] = true;
        }

        // 2. top_k (keep ties at the k-th value)
        if cp.top_k > 0 && cp.top_k < SEL_TOPK {
            let kth = scaled[order[cp.top_k - 1]];
            for i in 0..SEL_TOPK {
                if scaled[i] < kth {
                    alive[i] = false;
                }
            }
            alive[order[0]] = true;
        }

        // 3. top_p over surviving candidates
        if cp.top_p > 0.0 && cp.top_p < 1.0 && max_s.is_finite() {
            let mut sum = 0.0f64;
            for i in 0..SEL_TOPK {
                if alive[i] {
                    let p = f64::from(scaled[i] - max_s).exp();
                    probs[i] = p;
                    sum += p;
                } else {
                    probs[i] = 0.0;
                }
            }
            if sum > 0.0 {
                let target_mass = f64::from(cp.top_p) * sum;
                let mut cum = 0.0f64;
                let mut reached = false;
                for &idx in &order {
                    if !alive[idx] {
                        continue;
                    }
                    if reached {
                        alive[idx] = false;
                    } else {
                        cum += probs[idx];
                        if cum >= target_mass {
                            reached = true;
                        }
                    }
                }
                alive[order[0]] = true;
            }
        }

        // 4. Shared exponential race: argmax_i (scaled[i] - ln(Exp(1)))
        let mut noise = SeededNoise::new(cp.seed, cp.base_out_pos + d as u64, 0);
        let mut best_i = order[0];
        let mut best_z = f32::NEG_INFINITY;
        let mut best_id = i64::MAX;
        for i in 0..SEL_TOPK {
            if !alive[i] {
                continue;
            }
            let tok = ids[i];
            let e = noise.exponential(tok as usize);
            let z = scaled[i] - e.ln();
            if z > best_z || (z == best_z && tok < best_id) {
                best_z = z;
                best_i = i;
                best_id = tok;
            }
        }
        drafts.push(ids[best_i] as u32);
        prev = best_i;
    }
    drafts
}

const H: usize = 2048;
const NQ: usize = 16;
const NKV: usize = 2;
const HD: usize = 128;
const Q_DIM: usize = NQ * HD; // 2048
const KV_DIM: usize = NKV * HD; // 256
const QKV_DIM: usize = Q_DIM + 2 * KV_DIM; // 2560
const INTER: usize = 6144;
const BLOCK_SIZE: usize = 8;
const DRAFT_STEPS: usize = BLOCK_SIZE - 1; // 7
const CONV_GROUPS: usize = H / 16; // 128
const CONV_PROJ: usize = CONV_GROUPS * 4; // 512
const SEL_RANK: usize = 256;
const SEL_TOPK: usize = 16;

fn buf(name: &str) -> ArgValue {
    ArgValue::Buffer {
        buffer: name.into(),
    }
}

fn scalar(v: i64) -> ArgValue {
    ArgValue::I32 { ival: v }
}

fn f32_arg(v: f32) -> ArgValue {
    ArgValue::F32 { fval: v }
}

fn desc(
    plugin: &str,
    symbol: &str,
    grid: [u32; 3],
    threads: u32,
    sig: &'static [SigArg],
    values: Vec<ArgValue>,
) -> anyhow::Result<LaunchDescriptor> {
    ensure!(
        sig.len() == values.len(),
        "{symbol}: signature expects {} args, got {}",
        sig.len(),
        values.len()
    );
    let (offsets, kernarg_bytes) = abi::pack(sig);
    let args = sig
        .iter()
        .zip(offsets)
        .zip(values)
        .map(|((decl, (offset, size)), value)| Slot {
            name: decl.name.to_string(),
            offset,
            size,
            value,
        })
        .collect();
    Ok(LaunchDescriptor {
        op: symbol.into(),
        plugin: plugin.into(),
        kernel: symbol.into(),
        grid,
        block: [threads, 1, 1],
        shared_bytes: 0,
        kernarg_bytes,
        args,
        workspaces: vec![],
        n_launches: 1,
    })
}

fn build_rope_table_bf16(theta: f64, head_dim: usize, max_pos: usize) -> Vec<u8> {
    let half = head_dim / 2;
    let mut out = Vec::with_capacity(max_pos * head_dim * 2);
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / head_dim as f64))
        .collect();
    let f32_to_bf16 = |v: f32| -> u16 {
        let b = v.to_bits();
        ((b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1)) >> 16) as u16
    };
    for pos in 0..max_pos {
        for &freq in &inv_freq {
            let c = (pos as f64 * freq).cos() as f32;
            out.extend_from_slice(&f32_to_bf16(c).to_le_bytes());
        }
        for &freq in &inv_freq {
            let s = (pos as f64 * freq).sin() as f32;
            out.extend_from_slice(&f32_to_bf16(s).to_le_bytes());
        }
    }
    out
}

pub struct Qwen4Dflash2 {
    pub config: Qwen4Dflash2Config,
    rank: u32,
    window: usize,
    max_ctx_chunk: usize,
    w8_weights: bool,
    stage_done: Event,
    stage_pos: PinnedBuf,
    sel_stage: PinnedBuf,
    stage_recorded: bool,
    bufs: BTreeMap<String, DevicePtr>,
    /// Per-slot cached context length in the DFlash2 sliding-window ring.
    pub ctx_lens: Vec<usize>,
}

fn dflash2_w8_dims(name: &str) -> Option<(usize, usize)> {
    if name.ends_with(".self_attn.qkv.w") {
        Some((QKV_DIM, H))
    } else if name.ends_with(".self_attn.o_proj.weight") {
        Some((H, H))
    } else if name.ends_with(".mlp.gate_up.w") {
        Some((2 * INTER, H))
    } else if name.ends_with(".mlp.down_proj.weight") {
        Some((H, INTER))
    } else {
        None
    }
}

impl Qwen4Dflash2 {
    pub fn load(
        hip: &HipThread,
        stream: &Stream,
        pack_dir: &Path,
        rank: u32,
        slots: usize,
        max_ctx: usize,
        max_ctx_chunk: usize,
        w8_weights: bool,
    ) -> anyhow::Result<Self> {
        let cfg_text = std::fs::read_to_string(pack_dir.join("config.json"))
            .with_context(|| pack_dir.join("config.json").display().to_string())?;
        let config =
            Qwen4Dflash2Config::from_config_json(&cfg_text).map_err(|e| anyhow::anyhow!(e))?;
        let reader = PackReader::open(&pack_dir.join("dflash2.pack"))?;
        let mut bufs = BTreeMap::new();
        let mut weight_bytes = 0u64;
        for index in 0..reader.records().len() {
            let name = reader.name(index).to_string();
            let data = reader.read_record(index)?;
            reader.check_hash(index, &data)?;
            if w8_weights {
                if let Some((n, k)) = dflash2_w8_dims(&name) {
                    let (w_q, ws) = super::macaq_pack::quantize_bf16_hadi8_w8(&data, n, k)?;
                    let pw = hip.malloc(w_q.len().max(4) as u64)?;
                    hip.memcpy_h2d_blocking(&pw, &w_q, stream)?;
                    let ps = hip.malloc(ws.len().max(4) as u64)?;
                    hip.memcpy_h2d_blocking(&ps, &ws, stream)?;
                    weight_bytes += (w_q.len() + ws.len()) as u64;
                    bufs.insert(format!("df.w.{name}"), pw);
                    bufs.insert(format!("df.w.{name}.ws"), ps);
                    continue;
                }
            }
            let ptr = hip.malloc(data.len().max(4) as u64)?;
            hip.memcpy_h2d_blocking(&ptr, &data, stream)?;
            weight_bytes += data.len() as u64;
            bufs.insert(format!("df.w.{name}"), ptr);
        }

        let alloc = |map: &mut BTreeMap<String, DevicePtr>,
                     name: &str,
                     bytes: usize|
         -> anyhow::Result<()> {
            let ptr = hip.malloc(bytes.max(4) as u64)?;
            hip.memset(&ptr, 0, stream)?;
            map.insert(name.into(), ptr);
            Ok(())
        };

        let window = config.sliding_window as usize;
        let max_m = max_ctx_chunk.max(BLOCK_SIZE);
        let n_taps = config.target_layer_ids.len();

        // RoPE table [max_ctx + 32, 128] bf16
        let rope_bytes = build_rope_table_bf16(config.rope_theta, HD, max_ctx + 32);
        let rope_ptr = hip.malloc(rope_bytes.len() as u64)?;
        hip.memcpy_h2d_blocking(&rope_ptr, &rope_bytes, stream)?;
        bufs.insert("df.rope".into(), rope_ptr);

        // Per-slot sliding-window ring KV buffers: [window, NKV, HD] bf16 per layer.
        let ring_bytes = window * NKV * HD * 2;
        for s in 0..slots {
            for l in 0..config.num_hidden_layers {
                alloc(&mut bufs, &format!("df.s{s}.l{l}.k"), ring_bytes)?;
                alloc(&mut bufs, &format!("df.s{s}.l{l}.v"), ring_bytes)?;
            }
        }

        // Scratch buffers for context ingest & 8-token proposal pass.
        alloc(&mut bufs, "df.aux_cat", max_m * n_taps * H * 2)?;
        alloc(&mut bufs, "df.ctx_proj", max_m * H * 2)?;
        alloc(&mut bufs, "df.ctx_normed", max_m * H * 2)?;
        alloc(&mut bufs, "df.ctx_qkv", max_m * QKV_DIM * 2)?;
        alloc(&mut bufs, "df.pos", max_m * 8)?;

        alloc(&mut bufs, "df.res0", BLOCK_SIZE * H * 2)?;
        alloc(&mut bufs, "df.res1", BLOCK_SIZE * H * 2)?;
        alloc(&mut bufs, "df.h", BLOCK_SIZE * H * 2)?;
        alloc(&mut bufs, "df.coeff", BLOCK_SIZE * CONV_PROJ * 2)?;
        alloc(&mut bufs, "df.prep", BLOCK_SIZE * H * 2)?;
        alloc(&mut bufs, "df.qkv", BLOCK_SIZE * QKV_DIM * 2)?;
        alloc(&mut bufs, "df.q", BLOCK_SIZE * Q_DIM * 2)?;
        alloc(&mut bufs, "df.k", BLOCK_SIZE * KV_DIM * 2)?;
        alloc(&mut bufs, "df.v", BLOCK_SIZE * KV_DIM * 2)?;
        alloc(&mut bufs, "df.attn", BLOCK_SIZE * Q_DIM * 2)?;
        alloc(&mut bufs, "df.o", BLOCK_SIZE * H * 2)?;
        alloc(&mut bufs, "df.oconv", BLOCK_SIZE * H * 2)?;
        alloc(&mut bufs, "df.gu", BLOCK_SIZE * 2 * INTER * 2)?;
        alloc(&mut bufs, "df.act", BLOCK_SIZE * INTER * 2)?;
        alloc(&mut bufs, "df.dn", BLOCK_SIZE * H * 2)?;
        alloc(&mut bufs, "df.dnconv", BLOCK_SIZE * H * 2)?;
        alloc(&mut bufs, "df.final_h", DRAFT_STEPS * H * 2)?;

        // Dense split-K GEMM scratch (widest: [max_m, max(QKV_DIM, 2*INTER)] with splits=4).
        let max_n = (2 * INTER).max(QKV_DIM);
        alloc(&mut bufs, "df.gemm_part", 4 * max_m * max_n * 4)?;
        alloc(
            &mut bufs,
            "df.gemm_cnt",
            max_m.div_ceil(16) * max_n.div_ceil(64) * 4,
        )?;
        if w8_weights {
            let max_m_tiled = max_m.div_ceil(16) * 16;
            alloc(&mut bufs, "df.act_q", max_m_tiled * INTER)?;
            alloc(&mut bufs, "df.act_s", max_m * 4)?;
            let ones: Vec<u8> = (0..INTER).flat_map(|_| 1.0f32.to_le_bytes()).collect();
            let p_ones = hip.malloc(ones.len() as u64)?;
            hip.memcpy_h2d_blocking(&p_ones, &ones, stream)?;
            bufs.insert("df.had_t_one".into(), p_ones);
        }

        // Selector + walk buffers.
        alloc(&mut bufs, "df.sel_h", DRAFT_STEPS * SEL_RANK * 2)?;
        alloc(&mut bufs, "df.cand", DRAFT_STEPS * SEL_TOPK * 8)?;
        alloc(&mut bufs, "df.unary", DRAFT_STEPS * SEL_TOPK * 4)?;
        alloc(&mut bufs, "df.anchor", 4)?;
        alloc(
            &mut bufs,
            "df.scores",
            DRAFT_STEPS * SEL_TOPK * SEL_TOPK * 4,
        )?;
        alloc(&mut bufs, "df.req_state", DRAFT_STEPS * 4)?;
        alloc(&mut bufs, "df.walk_toks", DRAFT_STEPS * 8)?;
        alloc(&mut bufs, "df.walk_real", DRAFT_STEPS * SEL_TOPK * 4)?;

        // Initialize req_state to all zeros (>= 0 marks active).
        let zeros = vec![0i32; DRAFT_STEPS];
        let zero_bytes: Vec<u8> = zeros.iter().flat_map(|v| v.to_le_bytes()).collect();
        hip.memcpy_h2d_blocking(&bufs["df.req_state"], &zero_bytes, stream)?;

        hip.sync_stream(stream)?;
        let stage_pos = hip.host_malloc((BLOCK_SIZE * 8) as u64)?;
        let sel_stage_bytes = SEL_STAGE_INGEST_POS + window.max(64) * 8;
        let sel_stage = hip.host_malloc(sel_stage_bytes as u64)?;
        let stage_done = hip.create_event(EventFlags::DisableTiming)?;
        println!(
            "qwen4 rank{rank}: loaded DFlash2 ({} layers, block={}, quant={}, taps={:?}, {:.2} MiB weights)",
            config.num_hidden_layers,
            config.block_size,
            if w8_weights { "w8a8-hadi8" } else { "bf16" },
            config.target_layer_ids,
            weight_bytes as f64 / (1u64 << 20) as f64
        );
        Ok(Self {
            config,
            rank,
            window,
            max_ctx_chunk,
            w8_weights,
            stage_done,
            stage_pos,
            sel_stage,
            stage_recorded: false,
            bufs,
            ctx_lens: vec![0; slots],
        })
    }

    pub fn reset_slot(&mut self, slot: usize) {
        self.ctx_lens[slot] = 0;
    }

    pub fn ring_buf(&self, slot: usize, layer: u32, is_v: bool) -> anyhow::Result<&DevicePtr> {
        let k = if is_v { "v" } else { "k" };
        let name = format!("df.s{slot}.l{layer}.{k}");
        self.bufs
            .get(&name)
            .ok_or_else(|| anyhow::anyhow!("dflash2 missing buffer {name}"))
    }

    fn addr(&self, name: &str) -> anyhow::Result<DeviceAddr> {
        let (base, offset) = name.split_once('@').map_or(Ok((name, 0)), |(b, o)| {
            o.parse::<u64>()
                .map(|off| (b, off))
                .map_err(|e| anyhow::anyhow!("{name}: invalid byte offset: {e}"))
        })?;
        let base_addr = self
            .bufs
            .get(base)
            .map(DevicePtr::addr)
            .ok_or_else(|| anyhow::anyhow!("dflash2 missing buffer {base}"))?;
        base_addr
            .offset(offset)
            .ok_or_else(|| anyhow::anyhow!("dflash2 invalid offset in {name}"))
    }

    fn launch_with(
        &self,
        stream: &Stream,
        ctx: &LaunchCtx,
        launcher: &mut Launcher,
        d: &LaunchDescriptor,
        extra: &[(&str, DeviceAddr)],
    ) -> anyhow::Result<()> {
        let mut bindings = ArgBindings::new(BindingShape::new(0, 0, 0));
        for slot in &d.args {
            if let ArgValue::Buffer { buffer } = &slot.value {
                let addr =
                    if let Some((_, ea)) = extra.iter().find(|(en, _)| *en == buffer.as_str()) {
                        *ea
                    } else {
                        self.addr(buffer)?
                    };
                bindings.bind(buffer, addr);
            }
        }
        launcher.dispatch_one(ctx, d, &bindings, stream)?;
        Ok(())
    }

    fn bf16_gemm(
        &self,
        stream: &Stream,
        ctx: &LaunchCtx,
        launcher: &mut Launcher,
        a: &str,
        w: &str,
        c: &str,
        m: usize,
        n: usize,
        k: usize,
        extra: &[(&str, DeviceAddr)],
    ) -> anyhow::Result<()> {
        let (symbol, rows_tile, cols_tile, threads, splits) = if m <= 16 {
            let sp = if k % 64 == 0 && k >= 256 { 4 } else { 1 };
            ("fn_bgemm_sk_m16", 16usize, 64usize, 128u32, sp)
        } else if m <= 32 {
            let sp = if k % 32 == 0 && k >= 256 { 2 } else { 1 };
            ("fn_bgemm_sk_m32", 32, 64, 128, sp)
        } else if m <= 64 {
            let sp = if k % 32 == 0 && k >= 256 { 2 } else { 1 };
            ("fn_bgemm_sk_m64", 64, 64, 128, sp)
        } else if n % 128 == 0 && k % 32 == 0 {
            ("fn_bgemm_lds_l128x128", 128, 128, 256, 1)
        } else {
            let sp = if k % 32 == 0 && k >= 256 { 2 } else { 1 };
            ("fn_bgemm_sk_m64", 64, 64, 128, sp)
        };
        let grid = [
            n.div_ceil(cols_tile) as u32,
            m.div_ceil(rows_tile) as u32,
            splits as u32,
        ];
        let d = if symbol == "fn_bgemm_lds_l128x128" {
            desc(
                "flashnext_hc",
                symbol,
                grid,
                threads,
                abi::SIG_FN_BGEMM,
                vec![
                    buf(a),
                    buf(w),
                    buf(c),
                    scalar(m as i64),
                    scalar(n as i64),
                    scalar(k as i64),
                ],
            )?
        } else {
            desc(
                "flashnext_hc",
                symbol,
                grid,
                threads,
                abi::SIG_FN_BGEMM_SK,
                vec![
                    buf(a),
                    buf(w),
                    buf("df.gemm_part"),
                    buf("df.gemm_cnt"),
                    buf(c),
                    scalar(m as i64),
                    scalar(n as i64),
                    scalar(k as i64),
                ],
            )?
        };
        self.launch_with(stream, ctx, launcher, &d, extra)
    }

    fn layer_gemm(
        &self,
        stream: &Stream,
        ctx: &LaunchCtx,
        launcher: &mut Launcher,
        input: &str,
        weight: &str,
        output: &str,
        m: usize,
        n: usize,
        k: usize,
        extra: &[(&str, DeviceAddr)],
    ) -> anyhow::Result<()> {
        if !self.w8_weights {
            return self.bf16_gemm(stream, ctx, launcher, input, weight, output, m, n, k, extra);
        }
        ensure!(
            m > 0 && m <= 64 && n % 128 == 0 && (k == H || k == INTER),
            "dflash2 w8_gemm unsupported shape {m}x{n}x{k}"
        );
        let act_sym = if k == H {
            "dflash_hadi8_act_t256g1"
        } else {
            "dflash_hadi8_act_t256g3"
        };
        let q_act = desc(
            "dflash_hadi8",
            act_sym,
            [m as u32, 1, 1],
            256,
            abi::SIG_DFLASH_HADI8_ACT,
            vec![
                buf(input),
                buf("df.act_q"),
                buf("df.act_s"),
                scalar(k as i64),
                buf("df.had_t_one"),
            ],
        )?;
        self.launch_with(stream, ctx, launcher, &q_act, extra)?;

        let tm = m.div_ceil(16);
        let ks: u32 = if tm == 1 {
            if n <= 2560 {
                4
            } else if n <= 6144 {
                2
            } else {
                1
            }
        } else if tm == 2 && n <= 2560 {
            2
        } else {
            1
        };
        let ks = ks.min((k / 128) as u32).max(1);
        let d = desc(
            "macaq_iu8",
            &format!("macaq_iu8_dec_w8_tm{tm}"),
            [(n / 128) as u32, 1, ks],
            256,
            abi::SIG_MACAQ_IU8_DEC,
            vec![
                buf("df.act_q"),
                buf(weight),
                buf("df.act_s"),
                buf(&format!("{weight}.ws")),
                if ks > 1 {
                    buf("df.gemm_part")
                } else {
                    ArgValue::NullBuffer {
                        buffer: "decode_partial".into(),
                    }
                },
                if ks > 1 {
                    buf("df.gemm_cnt")
                } else {
                    ArgValue::NullBuffer {
                        buffer: "decode_counter".into(),
                    }
                },
                buf(output),
                scalar(m as i64),
                scalar(n as i64),
                scalar(k as i64),
            ],
        )?;
        self.launch_with(stream, ctx, launcher, &d, extra)
    }

    pub fn window(&self) -> usize {
        self.window
    }

    /// Advance the tracked context length without ingesting taps (used for intermediate
    /// prefill chunks whose entire range is strictly older than `sliding_window` before the
    /// next capture cut or prompt end, so every ring entry would be overwritten anyway).
    pub fn advance_context_only(&mut self, slot: usize, start_pos: usize, n_tokens: usize) {
        self.ctx_lens[slot] = start_pos + n_tokens;
    }

    /// Ingest `n_tokens` target hidden-state taps `[tap0, ..., tap4]` at positions `start_pos..start_pos+n_tokens`
    /// into slot `slot`'s DFlash2 sliding-window KV cache.
    pub fn ingest_context(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx,
        launcher: &mut Launcher,
        slot: usize,
        start_pos: usize,
        n_tokens: usize,
        tap_ptrs: &[&DevicePtr],
    ) -> anyhow::Result<()> {
        let n_taps = self.config.target_layer_ids.len();
        ensure!(tap_ptrs.len() == n_taps, "expected {n_taps} tap pointers");
        // Only the last `window` tokens survive in the circular sliding-window KV ring.
        let skip = n_tokens.saturating_sub(self.window);
        let keep = n_tokens - skip;
        if keep == 0 {
            self.ctx_lens[slot] = start_pos + n_tokens;
            return Ok(());
        }
        if self.stage_recorded {
            hip.sync_event(&self.stage_done)?;
        }
        {
            let host = &mut self.sel_stage.as_mut_slice()
                [SEL_STAGE_INGEST_POS..SEL_STAGE_INGEST_POS + keep * 8];
            for i in 0..keep {
                host[i * 8..(i + 1) * 8]
                    .copy_from_slice(&((start_pos + skip + i) as i64).to_le_bytes());
            }
        }
        let dst_buf = &self.bufs["df.aux_cat"];
        let row_bytes = (H * 2) as u64;
        let cat_stride = (n_taps * H * 2) as u64;
        let mut done = skip;
        while done < n_tokens {
            let chunk = (n_tokens - done).min(self.max_ctx_chunk).min(64);
            let is_last_sub = done + chunk >= n_tokens;
            let mut jobs = Vec::with_capacity(chunk * n_taps + 2);
            for r in 0..chunk {
                for (t_idx, tap_ptr) in tap_ptrs.iter().enumerate() {
                    jobs.push(Job::MemcpyD2d {
                        dst: dst_buf,
                        dst_offset: r as u64 * cat_stride + t_idx as u64 * row_bytes,
                        src: tap_ptr,
                        src_offset: (done + r) as u64 * row_bytes,
                        bytes: row_bytes,
                        stream,
                    });
                }
            }
            jobs.push(Job::MemcpyPinned {
                dev: &self.bufs["df.pos"],
                dev_offset: 0,
                host: &self.sel_stage,
                host_offset: (SEL_STAGE_INGEST_POS + (done - skip) * 8) as u64,
                bytes: (chunk * 8) as u64,
                kind: MemcpyKind::HostToDevice,
                stream,
            });
            if is_last_sub {
                jobs.push(Job::RecordEvent {
                    event: &self.stage_done,
                    stream,
                });
            }
            hip.run_batch(&jobs)?;
            if is_last_sub {
                self.stage_recorded = true;
            }

            // fc: [chunk, 5*H] -> [chunk, H]
            self.bf16_gemm(
                stream,
                ctx,
                launcher,
                "df.aux_cat",
                "df.w.fc.weight",
                "df.ctx_proj",
                chunk,
                H,
                n_taps * H,
                &[],
            )?;
            // hidden_norm (plain RMSNorm)
            let rms = desc(
                "qwen4_dflash",
                "q4_dflash_rms_bf16",
                [chunk as u32, 1, 1],
                256,
                abi::SIG_Q4_DF_RMS,
                vec![
                    buf("df.ctx_proj"),
                    buf("df.w.hidden_norm.weight"),
                    buf("df.ctx_normed"),
                    scalar(chunk as i64),
                    scalar(H as i64),
                    f32_arg(self.config.rms_norm_eps as f32),
                ],
            )?;
            self.launch_with(stream, ctx, launcher, &rms, &[])?;

            // Store K/V for each of the 5 draft layers into slot's sliding-window ring.
            for l in 0..self.config.num_hidden_layers {
                self.layer_gemm(
                    stream,
                    ctx,
                    launcher,
                    "df.ctx_normed",
                    &format!("df.w.layers.{l}.self_attn.qkv.w"),
                    "df.ctx_qkv",
                    chunk,
                    QKV_DIM,
                    H,
                    &[],
                )?;
                let store = desc(
                    "qwen4_dflash",
                    "q4_dflash_ctx_kv_store_h128",
                    [chunk as u32, NKV as u32, 1],
                    32,
                    abi::SIG_Q4_DF_CTX_KV,
                    vec![
                        buf("df.ctx_qkv"),
                        buf(&format!("df.w.layers.{l}.self_attn.k_norm.weight")),
                        buf("df.rope"),
                        buf("df.pos"),
                        buf(&format!("df.s{slot}.l{l}.k")),
                        buf(&format!("df.s{slot}.l{l}.v")),
                        scalar(chunk as i64),
                        scalar(NQ as i64),
                        scalar(NKV as i64),
                        scalar(self.window as i64),
                        f32_arg(self.config.rms_norm_eps as f32),
                    ],
                )?;
                self.launch_with(stream, ctx, launcher, &store, &[])?;
            }
            done += chunk;
        }
        self.ctx_lens[slot] = start_pos + n_tokens;
        Ok(())
    }

    /// Asynchronously stage the 8 block positions `[ctx_len .. ctx_len + 8)` into `df.pos`
    /// via pinned host memory so `forward_block_body` can be captured and replayed in a HIP Graph.
    pub fn stage_block_pos(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        ctx_len: usize,
    ) -> anyhow::Result<()> {
        if self.stage_recorded {
            hip.sync_event(&self.stage_done)?;
        }
        let slice = self.stage_pos.as_mut_slice();
        for i in 0..BLOCK_SIZE {
            slice[i * 8..(i + 1) * 8].copy_from_slice(&((ctx_len + i) as i64).to_le_bytes());
        }
        hip.run_batch(&[
            Job::MemcpyPinned {
                dev: &self.bufs["df.pos"],
                dev_offset: 0,
                host: &self.stage_pos,
                host_offset: 0,
                bytes: (BLOCK_SIZE * 8) as u64,
                kind: MemcpyKind::HostToDevice,
                stream,
            },
            Job::RecordEvent {
                event: &self.stage_done,
                stream,
            },
        ])?;
        self.stage_recorded = true;
        Ok(())
    }

    /// Run the 5-layer DFlash2 block-8 forward pass starting from `emb_ptr` (`[8, 2048]` BF16
    /// embeddings of `[anchor, mask, mask, mask, mask, mask, mask, mask]`), reading `ctx_len`
    /// from `df.pos[0]` staged by [`Self::stage_block_pos`]. 100% HIP-Graph capturable.
    /// Leaves the 7 final-normed draft hidden states in `df.final_h` (`[7, 2048]` BF16).
    pub fn forward_block_body(
        &self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx,
        launcher: &mut Launcher,
        slot: usize,
        emb_ptr: &DevicePtr,
    ) -> anyhow::Result<&DevicePtr> {
        let eps = self.config.rms_norm_eps as f32;

        hip.run_batch(&[Job::MemcpyD2d {
            dst: &self.bufs["df.res0"],
            dst_offset: 0,
            src: emb_ptr,
            src_offset: 0,
            bytes: (BLOCK_SIZE * H * 2) as u64,
            stream,
        }])?;
        let ln0 = desc(
            "qwen4_dflash",
            "q4_dflash_rms_bf16",
            [BLOCK_SIZE as u32, 1, 1],
            256,
            abi::SIG_Q4_DF_RMS,
            vec![
                buf("df.res0"),
                buf("df.w.layers.0.input_layernorm.weight"),
                buf("df.h"),
                scalar(BLOCK_SIZE as i64),
                scalar(H as i64),
                f32_arg(eps),
            ],
        )?;
        self.launch_with(stream, ctx, launcher, &ln0, &[])?;

        let conv_grid = [(BLOCK_SIZE * H / 4).div_ceil(128) as u32, 1, 1];
        for l in 0..self.config.num_hidden_layers {
            // 1. Attention conv prepare
            self.bf16_gemm(
                stream,
                ctx,
                launcher,
                "df.h",
                &format!("df.w.layers.{l}.attention_conv.kernel_projection.weight"),
                "df.coeff",
                BLOCK_SIZE,
                CONV_PROJ,
                H,
                &[],
            )?;
            let ac_prep = desc(
                "dflash_conv",
                "dflash_grouped_conv_t2g16",
                conv_grid,
                128,
                abi::SIG_DFLASH_CONV,
                vec![
                    buf("df.h"),
                    buf("df.coeff"),
                    buf(&format!("df.w.layers.{l}.attention_conv.base_kernel")),
                    buf("df.prep"),
                    scalar(BLOCK_SIZE as i64),
                    scalar(H as i64),
                    scalar(CONV_GROUPS as i64),
                    scalar(BLOCK_SIZE as i64),
                    scalar(0),
                ],
            )?;
            self.launch_with(stream, ctx, launcher, &ac_prep, &[])?;

            // 2. QKV + QK norm/RoPE + causal sliding-window GQA8 attention + o_proj
            self.layer_gemm(
                stream,
                ctx,
                launcher,
                "df.prep",
                &format!("df.w.layers.{l}.self_attn.qkv.w"),
                "df.qkv",
                BLOCK_SIZE,
                QKV_DIM,
                H,
                &[],
            )?;
            let qk = desc(
                "qwen4_dflash",
                "q4_dflash_qk_rope_h128",
                [BLOCK_SIZE as u32, (NQ + 2 * NKV) as u32, 1],
                32,
                abi::SIG_Q4_DF_QK_ROPE,
                vec![
                    buf("df.qkv"),
                    buf(&format!("df.w.layers.{l}.self_attn.q_norm.weight")),
                    buf(&format!("df.w.layers.{l}.self_attn.k_norm.weight")),
                    buf("df.rope"),
                    buf("df.pos"),
                    buf("df.q"),
                    buf("df.k"),
                    buf("df.v"),
                    scalar(BLOCK_SIZE as i64),
                    scalar(NQ as i64),
                    scalar(NKV as i64),
                    f32_arg(eps),
                ],
            )?;
            self.launch_with(stream, ctx, launcher, &qk, &[])?;
            let attn = desc(
                "qwen4_dflash",
                "q4_dflash_attn_h128_gqa8_causal_w8",
                [BLOCK_SIZE as u32, NQ as u32, 1],
                256,
                abi::SIG_Q4_DF_ATTN,
                vec![
                    buf("df.q"),
                    buf(&format!("df.s{slot}.l{l}.k")),
                    buf(&format!("df.s{slot}.l{l}.v")),
                    buf("df.k"),
                    buf("df.v"),
                    buf("df.attn"),
                    buf("df.pos"),
                    scalar(BLOCK_SIZE as i64),
                    scalar(NQ as i64),
                    scalar(NKV as i64),
                    scalar(self.window as i64),
                ],
            )?;
            self.launch_with(stream, ctx, launcher, &attn, &[])?;
            self.layer_gemm(
                stream,
                ctx,
                launcher,
                "df.attn",
                &format!("df.w.layers.{l}.self_attn.o_proj.weight"),
                "df.o",
                BLOCK_SIZE,
                H,
                Q_DIM,
                &[],
            )?;

            // 3. Attention conv finish + residual add + post_attention_layernorm
            let ac_fin = desc(
                "dflash_conv",
                "dflash_grouped_conv_t2g16",
                conv_grid,
                128,
                abi::SIG_DFLASH_CONV,
                vec![
                    buf("df.o"),
                    buf("df.coeff"),
                    buf(&format!("df.w.layers.{l}.attention_conv.base_kernel")),
                    buf("df.oconv"),
                    scalar(BLOCK_SIZE as i64),
                    scalar(H as i64),
                    scalar(CONV_GROUPS as i64),
                    scalar(BLOCK_SIZE as i64),
                    scalar(1),
                ],
            )?;
            self.launch_with(stream, ctx, launcher, &ac_fin, &[])?;
            let add_ln1 = desc(
                "qwen4_dflash",
                "q4_dflash_add_rms_bf16",
                [BLOCK_SIZE as u32, 1, 1],
                256,
                abi::SIG_Q4_DF_ADD_RMS,
                vec![
                    buf("df.oconv"),
                    buf("df.res0"),
                    buf(&format!("df.w.layers.{l}.post_attention_layernorm.weight")),
                    buf("df.h"),
                    buf("df.res1"),
                    scalar(BLOCK_SIZE as i64),
                    scalar(H as i64),
                    f32_arg(eps),
                ],
            )?;
            self.launch_with(stream, ctx, launcher, &add_ln1, &[])?;

            // 4. MLP conv prepare + SwiGLU MLP + MLP conv finish + residual add + next norm
            self.bf16_gemm(
                stream,
                ctx,
                launcher,
                "df.h",
                &format!("df.w.layers.{l}.mlp_conv.kernel_projection.weight"),
                "df.coeff",
                BLOCK_SIZE,
                CONV_PROJ,
                H,
                &[],
            )?;
            let mc_prep = desc(
                "dflash_conv",
                "dflash_grouped_conv_t2g16",
                conv_grid,
                128,
                abi::SIG_DFLASH_CONV,
                vec![
                    buf("df.h"),
                    buf("df.coeff"),
                    buf(&format!("df.w.layers.{l}.mlp_conv.base_kernel")),
                    buf("df.prep"),
                    scalar(BLOCK_SIZE as i64),
                    scalar(H as i64),
                    scalar(CONV_GROUPS as i64),
                    scalar(BLOCK_SIZE as i64),
                    scalar(0),
                ],
            )?;
            self.launch_with(stream, ctx, launcher, &mc_prep, &[])?;
            self.layer_gemm(
                stream,
                ctx,
                launcher,
                "df.prep",
                &format!("df.w.layers.{l}.mlp.gate_up.w"),
                "df.gu",
                BLOCK_SIZE,
                2 * INTER,
                H,
                &[],
            )?;
            let swiglu = desc(
                "qwen4_dflash",
                "q4_dflash_swiglu_bf16",
                [(BLOCK_SIZE * INTER).div_ceil(256) as u32, 1, 1],
                256,
                abi::SIG_Q4_DF_SWIGLU,
                vec![
                    buf("df.gu"),
                    buf("df.act"),
                    scalar(BLOCK_SIZE as i64),
                    scalar(INTER as i64),
                ],
            )?;
            self.launch_with(stream, ctx, launcher, &swiglu, &[])?;
            self.layer_gemm(
                stream,
                ctx,
                launcher,
                "df.act",
                &format!("df.w.layers.{l}.mlp.down_proj.weight"),
                "df.dn",
                BLOCK_SIZE,
                H,
                INTER,
                &[],
            )?;
            let mc_fin = desc(
                "dflash_conv",
                "dflash_grouped_conv_t2g16",
                conv_grid,
                128,
                abi::SIG_DFLASH_CONV,
                vec![
                    buf("df.dn"),
                    buf("df.coeff"),
                    buf(&format!("df.w.layers.{l}.mlp_conv.base_kernel")),
                    buf("df.dnconv"),
                    scalar(BLOCK_SIZE as i64),
                    scalar(H as i64),
                    scalar(CONV_GROUPS as i64),
                    scalar(BLOCK_SIZE as i64),
                    scalar(1),
                ],
            )?;
            self.launch_with(stream, ctx, launcher, &mc_fin, &[])?;
            let next_ln = if l + 1 < self.config.num_hidden_layers {
                format!("df.w.layers.{}.input_layernorm.weight", l + 1)
            } else {
                "df.w.norm.weight".into()
            };
            let add_ln2 = desc(
                "qwen4_dflash",
                "q4_dflash_add_rms_bf16",
                [BLOCK_SIZE as u32, 1, 1],
                256,
                abi::SIG_Q4_DF_ADD_RMS,
                vec![
                    buf("df.dnconv"),
                    buf("df.res1"),
                    buf(&next_ln),
                    buf("df.h"),
                    buf("df.res0"),
                    scalar(BLOCK_SIZE as i64),
                    scalar(H as i64),
                    f32_arg(eps),
                ],
            )?;
            self.launch_with(stream, ctx, launcher, &add_ln2, &[])?;
        }

        // Copy rows 1..8 (7 draft positions) into df.final_h [7, H].
        hip.run_batch(&[Job::MemcpyD2d {
            dst: &self.bufs["df.final_h"],
            dst_offset: 0,
            src: &self.bufs["df.h"],
            src_offset: (H * 2) as u64,
            bytes: (DRAFT_STEPS * H * 2) as u64,
            stream,
        }])?;
        Ok(&self.bufs["df.final_h"])
    }

    /// Given local-shard top-16 `(vals, global_ids)` for the 7 draft rows from both ranks,
    /// merge to global top-16, run `dflash_selector_score_r256_k16`, and either:
    /// - when `couple` is `None`: run `dflash_selector_walk_greedy` on device (greedy T=0), or
    /// - when `couple` is `Some(cp)`: download the 7 KiB `df.scores` lattice and run the lossless
    ///   shared-exponential-race coupled walk on CPU (`coupled_selector_walk`).
    ///
    /// When `broadcast` is false, rank 0 returns the 7 draft tokens without an extra TCP exchange
    /// (allowing the caller to bundle drafts + PLE bytes in a single IPC round-trip).
    pub fn select_draft_tokens(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx,
        launcher: &mut Launcher,
        peer: &mut RankPeer,
        anchor: u32,
        local_vals: &[f32],
        local_ids: &[i64],
        couple: Option<CoupleParams>,
        broadcast: bool,
    ) -> anyhow::Result<Vec<u32>> {
        ensure!(local_vals.len() == DRAFT_STEPS * SEL_TOPK);
        ensure!(local_ids.len() == DRAFT_STEPS * SEL_TOPK);

        // Exchange local top-16 across TP2 (7 * 16 * 12 = 1,344 bytes).
        let mut frame = Vec::with_capacity(DRAFT_STEPS * SEL_TOPK * 12);
        for (&v, &id) in local_vals.iter().zip(local_ids) {
            frame.extend_from_slice(&v.to_le_bytes());
            frame.extend_from_slice(&id.to_le_bytes());
        }
        let other = peer.exchange().xchg_bytes("qwen4.df.topk", &frame)?;
        if self.rank == 0 {
            let mut merged_ids = Vec::with_capacity(DRAFT_STEPS * SEL_TOPK);
            {
                let host = self.sel_stage.as_mut_slice();
                let mut val_off = SEL_STAGE_UNARY;
                let mut id_off = SEL_STAGE_CAND;
                for step in 0..DRAFT_STEPS {
                    let mut pairs: Vec<(f32, i64)> = Vec::with_capacity(2 * SEL_TOPK);
                    for k in 0..SEL_TOPK {
                        let idx = step * SEL_TOPK + k;
                        pairs.push((local_vals[idx], local_ids[idx]));
                        let off = idx * 12;
                        let ov = f32::from_le_bytes(other[off..off + 4].try_into().unwrap());
                        let oid = i64::from_le_bytes(other[off + 4..off + 12].try_into().unwrap());
                        pairs.push((ov, oid));
                    }
                    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for &(v, id) in pairs.iter().take(SEL_TOPK) {
                        host[val_off..val_off + 4].copy_from_slice(&v.to_le_bytes());
                        host[id_off..id_off + 8].copy_from_slice(&id.to_le_bytes());
                        val_off += 4;
                        id_off += 8;
                        merged_ids.push(id);
                    }
                }
                host[SEL_STAGE_ANCHOR..SEL_STAGE_ANCHOR + 4]
                    .copy_from_slice(&(anchor as i32).to_le_bytes());
            }
            // Batch all three small H2D copies into one async submission (zero blocking syncs).
            hip.run_batch(&[
                Job::MemcpyPinned {
                    dev: &self.bufs["df.unary"],
                    dev_offset: 0,
                    host: &self.sel_stage,
                    host_offset: SEL_STAGE_UNARY as u64,
                    bytes: (DRAFT_STEPS * SEL_TOPK * 4) as u64,
                    kind: MemcpyKind::HostToDevice,
                    stream,
                },
                Job::MemcpyPinned {
                    dev: &self.bufs["df.cand"],
                    dev_offset: 0,
                    host: &self.sel_stage,
                    host_offset: SEL_STAGE_CAND as u64,
                    bytes: (DRAFT_STEPS * SEL_TOPK * 8) as u64,
                    kind: MemcpyKind::HostToDevice,
                    stream,
                },
                Job::MemcpyPinned {
                    dev: &self.bufs["df.anchor"],
                    dev_offset: 0,
                    host: &self.sel_stage,
                    host_offset: SEL_STAGE_ANCHOR as u64,
                    bytes: 4,
                    kind: MemcpyKind::HostToDevice,
                    stream,
                },
            ])?;

            // hidden_projection: [7, 2048] -> [7, 256] bf16
            self.bf16_gemm(
                stream,
                ctx,
                launcher,
                "df.final_h",
                "df.w.candidate_selector.hidden_projection.weight",
                "df.sel_h",
                DRAFT_STEPS,
                SEL_RANK,
                H,
                &[],
            )?;
            let score = desc(
                "dflash_selector",
                "dflash_selector_score_r256_k16",
                [DRAFT_STEPS as u32, 1, 1],
                32,
                abi::SIG_DFLASH_SELECTOR,
                vec![
                    buf("df.w.candidate_selector.predecessor_codebook"),
                    buf("df.w.candidate_selector.successor_codebook"),
                    buf("df.cand"),
                    buf("df.anchor"),
                    buf("df.unary"),
                    buf("df.sel_h"),
                    buf("df.scores"),
                    scalar(DRAFT_STEPS as i64),
                    scalar(DRAFT_STEPS as i64),
                    scalar(SEL_RANK as i64),
                    scalar(SEL_TOPK as i64),
                ],
            )?;
            self.launch_with(stream, ctx, launcher, &score, &[])?;

            let drafts = if let Some(cp) = couple {
                let score_bytes = DRAFT_STEPS * SEL_TOPK * SEL_TOPK * 4;
                hip.run_batch(&[Job::MemcpyPinned {
                    dev: &self.bufs["df.scores"],
                    dev_offset: 0,
                    host: &self.sel_stage,
                    host_offset: SEL_STAGE_SCORES as u64,
                    bytes: score_bytes as u64,
                    kind: MemcpyKind::DeviceToHost,
                    stream,
                }])?;
                hip.sync_stream(stream)?;
                let raw =
                    &self.sel_stage.as_slice()[SEL_STAGE_SCORES..SEL_STAGE_SCORES + score_bytes];
                let scores: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                coupled_selector_walk(&scores, &merged_ids, cp)
            } else {
                let walk = desc(
                    "dflash_walk",
                    "dflash_selector_walk_greedy",
                    [1, 1, 1],
                    32,
                    abi::SIG_DFLASH_WALK,
                    vec![
                        buf("df.scores"),
                        buf("df.cand"),
                        buf("df.req_state"),
                        buf("df.walk_toks"),
                        buf("df.walk_real"),
                        scalar(1),
                        scalar(DRAFT_STEPS as i64),
                        scalar(SEL_TOPK as i64),
                    ],
                )?;
                self.launch_with(stream, ctx, launcher, &walk, &[])?;
                let walk_bytes = DRAFT_STEPS * 8;
                hip.run_batch(&[Job::MemcpyPinned {
                    dev: &self.bufs["df.walk_toks"],
                    dev_offset: 0,
                    host: &self.sel_stage,
                    host_offset: SEL_STAGE_WALK as u64,
                    bytes: walk_bytes as u64,
                    kind: MemcpyKind::DeviceToHost,
                    stream,
                }])?;
                hip.sync_stream(stream)?;
                let raw = &self.sel_stage.as_slice()[SEL_STAGE_WALK..SEL_STAGE_WALK + walk_bytes];
                raw.chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32)
                    .collect()
            };
            if broadcast {
                let reply: Vec<u8> = drafts.iter().flat_map(|t| t.to_le_bytes()).collect();
                let _ = peer.exchange().xchg_bytes("qwen4.df.drafts", &reply)?;
            }
            Ok(drafts)
        } else if broadcast {
            let reply = peer.exchange().xchg_bytes("qwen4.df.drafts", &[])?;
            ensure!(reply.len() == DRAFT_STEPS * 4);
            Ok(reply
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        } else {
            Ok(Vec::new())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coupled_walk_matches_seeded_exponential_race() {
        // Construct a 7x16x16 score lattice where step 0 has two nearly tied candidates and
        // confirm coupled_selector_walk picks the exact same token as SeededNoise::exponential
        // under the same (seed, pos) key, and varies cleanly across seeds.
        let mut scores = vec![-100.0f32; DRAFT_STEPS * SEL_TOPK * SEL_TOPK];
        let mut cands = vec![0i64; DRAFT_STEPS * SEL_TOPK];
        for d in 0..DRAFT_STEPS {
            for i in 0..SEL_TOPK {
                cands[d * SEL_TOPK + i] = (1000 * d + i + 10) as i64;
            }
            for prev in 0..SEL_TOPK {
                let base = (d * SEL_TOPK + prev) * SEL_TOPK;
                scores[base] = 5.0;
                scores[base + 1] = 4.9;
                scores[base + 2] = 4.8;
            }
        }
        let cp = CoupleParams {
            seed: 42,
            base_out_pos: 7,
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
        };
        let d1 = coupled_selector_walk(&scores, &cands, cp);
        let d2 = coupled_selector_walk(&scores, &cands, cp);
        assert_eq!(d1, d2);
        assert_eq!(d1.len(), DRAFT_STEPS);

        // Verify step 0 directly against SeededNoise(42, 7, 0).
        let mut noise = SeededNoise::new(42, 7, 0);
        let mut best_id = 0u32;
        let mut best_z = f32::NEG_INFINITY;
        for i in 0..3 {
            let tok = cands[i] as u32;
            let z = scores[i] - noise.exponential(tok as usize).ln();
            if z > best_z {
                best_z = z;
                best_id = tok;
            }
        }
        assert_eq!(d1[0], best_id);

        // Respect top_k=1 (always picks the top candidate regardless of noise).
        let cp_k1 = CoupleParams { top_k: 1, ..cp };
        let dk1 = coupled_selector_walk(&scores, &cands, cp_k1);
        for d in 0..DRAFT_STEPS {
            assert_eq!(dk1[d], cands[d * SEL_TOPK] as u32);
        }
    }
}
