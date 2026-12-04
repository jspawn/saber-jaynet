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
    stage_done: Event,
    stage_pos: PinnedBuf,
    stage_recorded: bool,
    bufs: BTreeMap<String, DevicePtr>,
    /// Per-slot cached context length in the DFlash2 sliding-window ring.
    pub ctx_lens: Vec<usize>,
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
        let stage_done = hip.create_event(EventFlags::DisableTiming)?;
        println!(
            "qwen4 rank{rank}: loaded DFlash2 ({} layers, block={}, taps={:?}, {:.2} MiB weights)",
            config.num_hidden_layers,
            config.block_size,
            config.target_layer_ids,
            weight_bytes as f64 / (1u64 << 20) as f64
        );
        Ok(Self {
            config,
            rank,
            window,
            max_ctx_chunk,
            stage_done,
            stage_pos,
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
        let mut done = 0usize;
        while done < n_tokens {
            let chunk = (n_tokens - done).min(self.max_ctx_chunk);
            let dst_buf = &self.bufs["df.aux_cat"];
            let row_bytes = (H * 2) as u64;
            let cat_stride = (n_taps * H * 2) as u64;
            for r in 0..chunk {
                for (t_idx, tap_ptr) in tap_ptrs.iter().enumerate() {
                    hip.run_batch(&[Job::MemcpyD2d {
                        dst: dst_buf,
                        dst_offset: r as u64 * cat_stride + t_idx as u64 * row_bytes,
                        src: tap_ptr,
                        src_offset: (done + r) as u64 * row_bytes,
                        bytes: row_bytes,
                        stream,
                    }])?;
                }
            }
            let pos_bytes: Vec<u8> = (0..chunk)
                .flat_map(|i| ((start_pos + done + i) as i64).to_le_bytes())
                .collect();
            hip.memcpy_h2d_blocking(&self.bufs["df.pos"], &pos_bytes, stream)?;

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
                self.bf16_gemm(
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
            self.bf16_gemm(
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
                "q4_dflash_attn_h128_gqa8_causal",
                [BLOCK_SIZE as u32, NQ as u32, 1],
                32,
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
            self.bf16_gemm(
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
            self.bf16_gemm(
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
            self.bf16_gemm(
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
    /// merge to global top-16, run `dflash_selector_score_r256_k16` + `dflash_selector_walk_greedy`,
    /// and return the 7 proposed draft token IDs.
    pub fn select_draft_tokens(
        &self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx,
        launcher: &mut Launcher,
        peer: &mut RankPeer,
        anchor: u32,
        local_vals: &[f32],
        local_ids: &[i64],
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
            let mut merged_vals = Vec::with_capacity(DRAFT_STEPS * SEL_TOPK);
            let mut merged_ids = Vec::with_capacity(DRAFT_STEPS * SEL_TOPK);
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
                    merged_vals.push(v);
                    merged_ids.push(id);
                }
            }
            let val_bytes: Vec<u8> = merged_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let id_bytes: Vec<u8> = merged_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            hip.memcpy_h2d_blocking(&self.bufs["df.unary"], &val_bytes, stream)?;
            hip.memcpy_h2d_blocking(&self.bufs["df.cand"], &id_bytes, stream)?;
            hip.memcpy_h2d_blocking(
                &self.bufs["df.anchor"],
                &(anchor as i32).to_le_bytes(),
                stream,
            )?;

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
            let mut raw = vec![0u8; DRAFT_STEPS * 8];
            hip.memcpy_d2h_blocking(&mut raw, &self.bufs["df.walk_toks"], stream)?;
            let drafts: Vec<u32> = raw
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32)
                .collect();
            let reply: Vec<u8> = drafts.iter().flat_map(|t| t.to_le_bytes()).collect();
            let _ = peer.exchange().xchg_bytes("qwen4.df.drafts", &reply)?;
            Ok(drafts)
        } else {
            let reply = peer.exchange().xchg_bytes("qwen4.df.drafts", &[])?;
            ensure!(reply.len() == DRAFT_STEPS * 4);
            Ok(reply
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        }
    }
}
