//! Resident TP2/EP2 MXFP4 W4A8 executor for `Qwen/Qwen4-35B-A3B` (`qwen4_moe`), with:
//! - 4-stream Hyper-Connections (`qwen4_hc.hsaco`, `H=2048, R=256, W=8192`)
//! - Layer-1 PLE n-gram embedding (`saber_mem::ple_tier::PleTier` + `qwen4_ple.hsaco`)
//! - GDN (`16/32 x 128`, sigmoid gated norm `q4_gdn_norm_quant_sig_t256`, zero-rollback 1..8 verify)
//! - QSA GQA8 (`16/2 x 256`, dense fast-path <= 2050, true sparse top-512 `qwen4_qsa_attn.hsaco` > 2050)
//! - EP2 MXFP4 W4A8 MoE (`256` experts, `128`/rank, top-8, `inter=512`, Rank-0 shared expert)
//! - Optional `RadixArk/Qwen4-35B-A3B-Dflash2` (`block_size=8`, taps `[19, 23, 27, 31, 35]`)
//! - Device-resident LRU prefix caching + batched seam sampling across TP2

#![allow(clippy::too_many_arguments)]

use std::collections::{BTreeMap, BTreeSet};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{ensure, Context};
use saber_exec::{
    ArgBindings, LaunchCounters, LaunchCtx, Launcher, LoadCounters, PluginSet, RankPeer,
    TcpExchange,
};
use saber_hip::{
    DeviceAddr, DevicePtr, Event, EventFlags, GraphExec, HipThread, Job, MallocFlags, MemcpyKind,
    PinnedBuf, Stream, StreamCaptureMode, StreamFlags,
};
use saber_kernels::abi::{self, SigArg};
use saber_kernels::flashnext::sel128 as s128;
use saber_kernels::fn19;
use saber_kernels::head::{self, HeadOp, HeadRules, HeadShape, DEVICE_ROW_K};
use saber_kernels::occamy;
use saber_kernels::qwen4 as q4k;
use saber_kernels::rules::{ArgValue, LaunchDescriptor, Shape as BindingShape, Slot};
use saber_kernels::saber::{resolve, AttnShape, KvDtype, Op, SaberRules, Shape};
use saber_mem::dio::OpenMode;
use saber_mem::pack::PackReader;
use saber_mem::ple_tier::{PleGate, PleIndex, PleSourceKind, PleTier};
use saber_model::qwen4_exp::ple_hash::{PleContext, PleHash};
use saber_model::qwen4_moe::{LayerKind, Qwen4MoeConfig};
use saber_serve::sampler::{merge_shards, DeviceRow, SeamShard};

use super::dflash2::{CoupleParams, Qwen4Dflash2};

pub(super) const H: usize = 2048;
pub(super) const HC_S: usize = 4;
pub(super) const W: usize = H * HC_S; // 8192
pub(super) const HC_R: usize = 256;
pub(super) const HC_PSTR: usize = 272;
pub(super) const NQ: usize = 8;
pub(super) const NKV: usize = 1;
pub(super) const HD: usize = 256;
pub(super) const Q: usize = NQ * 2 * HD; // 4096
pub(super) const KV: usize = NKV * HD; // 256
pub(super) const QKV: usize = Q + 2 * KV; // 4608
pub(super) const IDX_H: usize = 4;
pub(super) const IDX_D: usize = 128;
pub(super) const IDX_QK: usize = (IDX_H + 1) * IDX_D; // 640
pub(super) const RING_ROWS: usize = 16;
pub(super) const HK: usize = 8;
pub(super) const HV: usize = 16;
pub(super) const GHD: usize = 128;
pub(super) const CONV: usize = (2 * HK + HV) * GHD; // 4096
pub(super) const Z: usize = HV * GHD; // 2048
pub(super) const LOCAL_EXPERTS: usize = 128;
pub(super) const TOPK: usize = 8;
pub(super) const INTERMEDIATE: usize = 512;
pub(super) const PLE_HIST: usize = 17; // 9 + 8 (supports up to block_size=8 zero-rollback drop)
pub(super) const DFLASH_BLOCK: usize = 8;
pub(super) const DFLASH_STEPS: usize = DFLASH_BLOCK - 1;
pub(super) const SEL_TOPK: usize = 16;
const AR_MB: u64 = 16 << 20;
const AR_BLOCKS: u64 = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MoeLayout {
    routes: usize,
    row_cap: usize,
    tile_cap: usize,
    route_blocks: usize,
}

fn moe_layout(rows: usize, tile_blocks: usize, topk: usize) -> MoeLayout {
    let routes = rows * topk;
    let active_experts = LOCAL_EXPERTS.min(routes);
    // Exact upper bound on `occamy_moe_route_topk*_sort_e256`:
    // - Routed experts: sum_e ceil(c_e / 16) * 16 <= routes + active_experts * 15 (rounded to 16)
    // - Shared expert (rank 0): ceil(rows / 16) * 16
    let routed_rows = (routes + active_experts * 15).div_ceil(16) * 16;
    let shared_rows = rows.div_ceil(16) * 16;
    let tr = 16 * tile_blocks.max(1);
    let routed_tiles = routes / tr + active_experts;
    let shared_tiles = rows.div_ceil(tr);
    MoeLayout {
        routes,
        row_cap: routed_rows + shared_rows,
        tile_cap: routed_tiles + shared_tiles,
        route_blocks: rows.div_ceil(32),
    }
}

fn moe_route_combine_symbols(topk: usize, eq4: bool) -> anyhow::Result<(&'static str, &'static str)> {
    match (topk, eq4) {
        (8, _) => Ok((occamy::ROUTE_SYMBOL, occamy::COMBINE_SYMBOL)),
        (16, false) => Ok((occamy::ROUTE_TOPK16_SYMBOL, occamy::COMBINE_TOPK16_SYMBOL)),
        (16, true) => Ok((occamy::ROUTE_TOPK16_EQ4_SYMBOL, occamy::COMBINE_TOPK16_SYMBOL)),
        (4, true) => Ok((occamy::ROUTE_TOPK4_EQ4_SYMBOL, occamy::COMBINE_TOPK4_SYMBOL)),
        _ => anyhow::bail!(
            "unsupported --moe-topk={topk} --moe-eq4={eq4} (supported: k=8, k=16, k=16+eq4, k=4+eq4)"
        ),
    }
}

fn moe_dispatch_spec(macaq_iu8: bool, rows: usize) -> (usize, &'static str, String, String, u32, u32) {
    let gu_ks: u32 = if rows == 1 { 4 } else { 1 };
    let dn_ks: u32 = if rows == 1 { 2 } else { 1 };
    if !macaq_iu8 {
        return (
            1,
            "moe_grouped",
            format!("moe_grouped_w4a8_bk128_ks{gu_ks}_tm1_g1_p1"),
            format!("moe_grouped_w4a8_bk128_ks{dn_ks}_tm1_g0_p1"),
            gu_ks,
            dn_ks,
        );
    }
    if rows <= 64 {
        return (
            1,
            "moe_macfn3",
            format!("macfn3_i4_bk128_ks{gu_ks}_tm1_g1_pf"),
            format!("macfn3_i4_bk64_ks{dn_ks}_tm1_g0_pf"),
            gu_ks,
            dn_ks,
        );
    }
    if rows <= 256 {
        return (
            2,
            "moe_macfn3",
            "macfn3_i4_bk128_ks1_tm2_g1".to_string(),
            "macfn3_i4_bk64_ks1_tm2_g0".to_string(),
            1,
            1,
        );
    }
    // Prefill rows > 256: 64-row (TM=4) weight-cached grouped GEMM tiles (`moe_macfn9`).
    (
        4,
        "moe_macfn9",
        "macfn9_i4_bk128_ks1_tm4_g1_wc".to_string(),
        "macfn9_i4_bk64_ks1_tm4_g0_wc".to_string(),
        1,
        1,
    )
}

pub(super) fn accepted_draft_count(target: &[u32], drafts: &[u32]) -> usize {
    assert!(target.len() > drafts.len());
    target
        .iter()
        .zip(drafts)
        .take_while(|(t, d)| t == d)
        .count()
}

#[derive(Debug, Clone)]
pub struct ExecArgs {
    pub pack: PathBuf,
    pub dflash2_pack: Option<PathBuf>,
    pub prebuilt: PathBuf,
    pub tokens: Vec<u32>,
    pub decode: usize,
    pub max_ctx: usize,
    pub max_rows: usize,
    pub max_requests: usize,
    pub devices: [i32; 2],
    pub rank: Option<u32>,
    pub exchange: Option<String>,
    pub quality_reference: Option<PathBuf>,
    pub prefix_cache_mib: usize,
    pub ple_cache_mib: usize,
    pub ple_qd: usize,
    pub ple_direct: bool,
    pub trace_layers: bool,
    pub force_dense_qsa: bool,
    pub no_capture: bool,
    /// Quantize `lm_head.weight` on-the-fly to Hadamard-32 W8A8 (`macaq_iu8_dec_w8_tm1`).
    pub lm_head_w8: bool,
    /// Quantize DFlash2 5-layer weights on-the-fly to Hadamard-32 W8A8 (100% lossless for target).
    pub dflash2_w8: bool,
    /// Frequency-ranked draft vocabulary size for DFlash2 (`0` = full 248,320; 100% lossless).
    pub dflash2_vocab: usize,
    /// Evaluate exact BF16 vs Hadamard-32 W8A8 `lm_head` KL divergence & top-1 match after prefill.
    pub eval_lm_head_kl: bool,
    /// Number of active routed experts per token (`8` stock, `16`, or `4`).
    pub moe_topk: usize,
    /// Apply EMNLP 2026 Eq. 4 token-alpha router normalization (`scale = 1 / sum(top-8)`).
    pub moe_eq4: bool,
}

/// 16-byte-aligned offsets inside one pinned host staging buffer for per-step H2D uploads,
/// eliminating blocking H2D syncs before HIP-Graph replay.
#[derive(Clone, Copy, Debug)]
struct StepStageLayout {
    tokens: usize,
    pos3: usize,
    pos1: usize,
    slots: usize,
    ring_slots: usize,
    row_seq: usize,
    seq_row0: usize,
    seq_rows: usize,
    seq_pos0: usize,
    ring_row0: usize,
    ple_drop: usize,
    ple_has_init: usize,
    seqused: usize,
    cu: usize,
    cache_idx: usize,
    has_init: usize,
    sidx: usize,
    naccept: usize,
    ple_emb: usize,
    df_top_vals: usize,
    df_top_ids: usize,
    pick_ids: usize,
    pick_logits: usize,
    dr_temps: usize,
    dr_top_vals: usize,
    dr_top_ids: usize,
    dr_lse: usize,
    total_bytes: usize,
}

impl StepStageLayout {
    fn new(max_rows: usize, max_verify: usize) -> Self {
        let mut off = 0usize;
        let mut alloc = |bytes: usize| -> usize {
            let aligned = (off + 15) & !15;
            off = aligned + bytes.max(4);
            aligned
        };
        let tokens = alloc(max_rows * 4);
        let pos3 = alloc(3 * max_rows * 8);
        let pos1 = alloc(max_rows * 8);
        let slots = alloc(max_rows * 8);
        let ring_slots = alloc(max_rows * 8);
        let row_seq = alloc(max_rows * 4);
        let seq_row0 = alloc(4);
        let seq_rows = alloc(4);
        let seq_pos0 = alloc(8);
        let ring_row0 = alloc(4);
        let ple_drop = alloc(4);
        let ple_has_init = alloc(4);
        let seqused = alloc(4);
        let cu = alloc(8);
        let cache_idx = alloc(4);
        let has_init = alloc(4);
        let sidx = alloc(max_verify * 4);
        let naccept = alloc(4);
        let ple_emb = alloc(max_rows * H * 2);
        let df_top_vals = alloc(DFLASH_STEPS * SEL_TOPK * 4);
        let df_top_ids = alloc(DFLASH_STEPS * SEL_TOPK * 8);
        let pick_ids = alloc(max_verify * 4);
        let pick_logits = alloc(max_verify * 2);
        let dr_k = DEVICE_ROW_K as usize;
        let dr_temps = alloc(max_verify * 4);
        let dr_top_vals = alloc(max_verify * dr_k * 4);
        let dr_top_ids = alloc(max_verify * dr_k * 4);
        let dr_lse = alloc(max_verify * 8);
        let total_bytes = (off + 15) & !15;
        Self {
            tokens,
            pos3,
            pos1,
            slots,
            ring_slots,
            row_seq,
            seq_row0,
            seq_rows,
            seq_pos0,
            ring_row0,
            ple_drop,
            ple_has_init,
            seqused,
            cu,
            cache_idx,
            has_init,
            sidx,
            naccept,
            ple_emb,
            df_top_vals,
            df_top_ids,
            pick_ids,
            pick_logits,
            dr_temps,
            dr_top_vals,
            dr_top_ids,
            dr_lse,
            total_bytes,
        }
    }
}

fn buffer(spec: &str) -> ArgValue {
    ArgValue::Buffer {
        buffer: spec.into(),
    }
}

fn null_buffer(name: &str) -> ArgValue {
    ArgValue::NullBuffer {
        buffer: name.into(),
    }
}

fn scalar(v: i64) -> ArgValue {
    ArgValue::I32 { ival: v }
}

fn wide(v: i64) -> ArgValue {
    ArgValue::I64 { ival: v }
}

fn f32_arg(v: f32) -> ArgValue {
    ArgValue::F32 { fval: v }
}

fn descriptor(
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

pub(super) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1)) >> 16) as u16
}

fn bf16_pick_better(my_id: u32, my_bits: u16, other_id: u32, other_bits: u16) -> bool {
    match bf16_to_f32(my_bits).total_cmp(&bf16_to_f32(other_bits)) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => my_id < other_id,
    }
}

fn encode_seam_frame(values: &[u8], ids: &[u8], lse: &[u8], pen_values: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() + ids.len() + lse.len() + pen_values.len());
    out.extend_from_slice(values);
    out.extend_from_slice(ids);
    out.extend_from_slice(lse);
    out.extend_from_slice(pen_values);
    out
}

fn decode_seam_shard(
    frame: &[u8],
    base: u32,
    cols: u32,
    k: usize,
    has_temp_lse: bool,
    penalty_ids: &[u32],
) -> anyhow::Result<SeamShard> {
    let want = (2 * k + 2 + penalty_ids.len()) * 4;
    ensure!(
        frame.len() == want,
        "peer seam frame length {} != expected {want}",
        frame.len()
    );
    let mut off = 0usize;
    let read_f32s = |slice: &[u8]| -> Vec<f32> {
        slice
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let top_values = read_f32s(&frame[off..off + k * 4]);
    off += k * 4;
    let top_cols: Vec<u32> = frame[off..off + k * 4]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    off += k * 4;
    let lse = read_f32s(&frame[off..off + 8]);
    off += 8;
    let raw_pen = read_f32s(&frame[off..off + penalty_ids.len() * 4]);
    let penalised = penalty_ids
        .iter()
        .zip(raw_pen)
        .map(|(&id, val)| (id >= base && id < base + cols).then_some(val))
        .collect();
    Ok(SeamShard {
        base,
        cols,
        top_values,
        top_cols,
        logsumexp: lse[0],
        logsumexp_at_temperature: has_temp_lse.then_some(lse[1]),
        penalised,
    })
}

struct Buffers {
    device: BTreeMap<String, DevicePtr>,
    external: BTreeMap<String, DeviceAddr>,
    _pinned: Vec<PinnedBuf>,
}

impl Buffers {
    fn new() -> Self {
        Self {
            device: BTreeMap::new(),
            external: BTreeMap::new(),
            _pinned: Vec::new(),
        }
    }

    fn get(&self, name: &str) -> anyhow::Result<&DevicePtr> {
        let base = name.split_once('@').map_or(name, |(b, _)| b);
        self.device
            .get(base)
            .ok_or_else(|| anyhow::anyhow!("qwen4 missing device buffer {base}"))
    }

    fn addr(&self, name: &str) -> anyhow::Result<DeviceAddr> {
        let (base, offset) = name.split_once('@').map_or(Ok((name, 0u64)), |(b, o)| {
            o.parse::<u64>()
                .map(|off| (b, off))
                .map_err(|e| anyhow::anyhow!("{name}: invalid byte offset: {e}"))
        })?;
        let base_addr = if let Some(d) = self.device.get(base) {
            d.addr()
        } else if let Some(&a) = self.external.get(base) {
            a
        } else {
            anyhow::bail!("qwen4 missing buffer {base}")
        };
        base_addr
            .offset(offset)
            .ok_or_else(|| anyhow::anyhow!("qwen4 invalid device offset in {name}"))
    }

    fn bytes(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        name: String,
        bytes: &[u8],
    ) -> anyhow::Result<()> {
        let ptr = hip.malloc(bytes.len().max(4) as u64)?;
        hip.memcpy_h2d_blocking(&ptr, bytes, stream)?;
        self.device.insert(name, ptr);
        Ok(())
    }

    fn zero(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        name: String,
        bytes: u64,
    ) -> anyhow::Result<()> {
        let ptr = hip.malloc(bytes.max(4))?;
        hip.memset(&ptr, 0, stream)?;
        self.device.insert(name, ptr);
        Ok(())
    }

    fn fill(&self, hip: &HipThread, stream: &Stream, name: &str, value: u8) -> anyhow::Result<()> {
        hip.memset(self.get(name)?, value, stream)?;
        Ok(())
    }

    fn fill_range(
        &self,
        hip: &HipThread,
        stream: &Stream,
        name: &str,
        bytes: u64,
        value: u8,
    ) -> anyhow::Result<()> {
        if bytes > 0 {
            hip.memset_at(self.get(name)?, 0, bytes, value, stream)?;
        }
        Ok(())
    }

    fn upload(
        &self,
        hip: &HipThread,
        stream: &Stream,
        name: &str,
        bytes: &[u8],
    ) -> anyhow::Result<()> {
        hip.memcpy_h2d_blocking(self.get(name)?, bytes, stream)?;
        Ok(())
    }

    fn download(
        &self,
        hip: &HipThread,
        stream: &Stream,
        name: &str,
        bytes: usize,
    ) -> anyhow::Result<Vec<u8>> {
        let mut out = vec![0u8; bytes];
        hip.memcpy_d2h_blocking(&mut out, self.get(name)?, stream)?;
        Ok(out)
    }

    fn copy(
        &self,
        hip: &HipThread,
        stream: &Stream,
        dst: &str,
        dst_offset: u64,
        src: &str,
        src_offset: u64,
        bytes: u64,
    ) -> anyhow::Result<()> {
        hip.run_batch(&[Job::MemcpyD2d {
            dst: self.get(dst)?,
            dst_offset,
            src: self.get(src)?,
            src_offset,
            bytes,
            stream,
        }])?;
        Ok(())
    }

    fn bytes_total(&self) -> u64 {
        self.device.values().map(DevicePtr::len).sum()
    }
}

fn dispatch(
    stream: &Stream,
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    buffers: &Buffers,
    d: &LaunchDescriptor,
    extra: &[(&str, DeviceAddr)],
) -> anyhow::Result<()> {
    let mut bindings = ArgBindings::new(BindingShape::new(0, 0, 0));
    for slot in &d.args {
        if let ArgValue::Buffer { buffer } = &slot.value {
            let addr = if let Some((_, ea)) = extra.iter().find(|(en, _)| *en == buffer.as_str()) {
                *ea
            } else {
                buffers.addr(buffer)?
            };
            bindings.bind(buffer, addr);
        }
    }
    launcher.dispatch_one(ctx, d, &bindings, stream)?;
    Ok(())
}

struct Collective {
    scratch: DevicePtr,
    flags: DevicePtr,
    seq: DevicePtr,
    peer_scratch: DeviceAddr,
    peer_flags: DeviceAddr,
}

impl Collective {
    fn new(hip: &HipThread, stream: &Stream, rank: u32, peer: &RankPeer) -> anyhow::Result<Self> {
        let scratch = hip.malloc_with_flags(2 * AR_MB, MallocFlags::FineGrained)?;
        let flags = hip.malloc_with_flags(AR_BLOCKS * 4, MallocFlags::FineGrained)?;
        let seq = hip.malloc(AR_BLOCKS * 4)?;
        for pointer in [&scratch, &flags, &seq] {
            hip.memset(pointer, 0, stream)?;
        }
        hip.sync_stream(stream)?;
        let peer_scratch =
            hip.ipc_import(peer.swap_handle("qwen4.ar.scratch", hip.ipc_export(&scratch)?)?)?;
        let peer_flags =
            hip.ipc_import(peer.swap_handle("qwen4.ar.flags", hip.ipc_export(&flags)?)?)?;
        ensure!(rank < 2, "Qwen4 TP2 rank must be 0 or 1");
        Ok(Self {
            scratch,
            flags,
            seq,
            peer_scratch,
            peer_flags,
        })
    }

    fn reduce(
        &self,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        buffers: &Buffers,
        input: &str,
        output: &str,
        elements: usize,
    ) -> anyhow::Result<()> {
        let bytes = elements * 2;
        ensure!(
            bytes as u64 <= AR_MB,
            "exact reduce of {bytes} B exceeds the mailbox"
        );
        let n16 = bytes / 16;
        let blocks = (n16 / 1400)
            .clamp(4, 24)
            .min(n16.max(1))
            .min(AR_BLOCKS as usize);
        let launch = descriptor(
            "saber_ar_exact",
            "saber_ar_oneshot_2rank_exact_bf16",
            [blocks as u32, 1, 1],
            1024,
            abi::SIG_SABER_AR_EXACT,
            vec![
                buffer(input),
                buffer("ar.peer_scratch"),
                buffer("ar.my_scratch"),
                buffer(output),
                buffer("ar.peer_flags"),
                buffer("ar.my_flags"),
                buffer("ar.seq"),
                scalar(n16 as i64),
                scalar((AR_MB / 16) as i64),
                scalar(3),
                scalar(0),
            ],
        )?;
        dispatch(
            stream,
            ctx,
            launcher,
            buffers,
            &launch,
            &[
                ("ar.peer_scratch", self.peer_scratch),
                ("ar.my_scratch", self.scratch.addr()),
                ("ar.peer_flags", self.peer_flags),
                ("ar.my_flags", self.flags.addr()),
                ("ar.seq", self.seq.addr()),
            ],
        )
    }
}

struct StateSnapshot {
    tokens: Vec<u32>,
    ple_ctx: PleContext,
    ple_ping: usize,
    dflash_ctx_len: usize,
    entries: Vec<(String, DevicePtr)>,
    df_entries: Vec<((u32, bool), DevicePtr)>,
    bytes: u64,
}

struct PrefixCache {
    budget: u64,
    used: u64,
    entries: Vec<StateSnapshot>,
}

impl PrefixCache {
    fn new(budget: u64) -> Self {
        Self {
            budget,
            used: 0,
            entries: Vec::new(),
        }
    }

    fn make_room(&mut self, bytes: u64) -> bool {
        if bytes > self.budget {
            return false;
        }
        while self.used + bytes > self.budget && !self.entries.is_empty() {
            let removed = self.entries.remove(0);
            self.used = self.used.saturating_sub(removed.bytes);
        }
        self.used + bytes <= self.budget
    }

    fn insert(&mut self, snap: StateSnapshot) {
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == snap.tokens) {
            let old = self.entries.remove(pos);
            self.used = self.used.saturating_sub(old.bytes);
        }
        if !self.make_room(snap.bytes) {
            return;
        }
        self.used += snap.bytes;
        self.entries.push(snap);
    }

    fn best_match(&mut self, prompt: &[u32]) -> Option<usize> {
        if prompt.len() < 2 {
            return None;
        }
        let max_len = prompt.len() - 1; // leave >= 1 fresh token for logits
        let mut best_idx = None;
        let mut best_len = 0usize;
        for (idx, e) in self.entries.iter().enumerate() {
            let n = e.tokens.len();
            if n <= max_len && n > best_len && prompt[..n] == e.tokens[..] {
                best_idx = Some(idx);
                best_len = n;
            }
        }
        if let Some(idx) = best_idx {
            let item = self.entries.remove(idx);
            self.entries.push(item);
            return Some(self.entries.len() - 1);
        }
        None
    }
}

fn build_mrope_cos_sin(config: &Qwen4MoeConfig, max_ctx: usize) -> Vec<u8> {
    let rot_dim = config.rope.rotary_dim(config.attention.head_dim) as usize; // 64
    let half = rot_dim / 2; // 32
    let theta = config.rope.theta;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / rot_dim as f64))
        .collect();
    let mut out = Vec::with_capacity((max_ctx + 32) * rot_dim * 2);
    for pos in 0..(max_ctx + 32) {
        for &f in &inv_freq {
            out.extend_from_slice(&f32_to_bf16((pos as f64 * f).cos() as f32).to_le_bytes());
        }
        for &f in &inv_freq {
            out.extend_from_slice(&f32_to_bf16((pos as f64 * f).sin() as f32).to_le_bytes());
        }
    }
    out
}

pub(super) struct SlotState {
    pub ple_ctx: PleContext,
    pub ple_ping: usize,
    pub ple_has_init: bool,
    pub ple_drop: i32,
    pub gdn_naccept: i32,
    pub mrope: Option<saber_exec::mrope::MropePositions>,
    pub img_epoch: u64,
}

impl SlotState {
    fn new(eos: u32) -> Self {
        Self {
            ple_ctx: PleContext::start(eos),
            ple_ping: 0,
            ple_has_init: false,
            ple_drop: 0,
            gdn_naccept: 1,
            mrope: None,
            img_epoch: 0,
        }
    }

    pub(super) fn reset(&mut self, eos: u32) {
        *self = Self::new(eos);
    }
}

pub(super) struct Qwen4Runtime {
    pub config: Qwen4MoeConfig,
    pub rank: u32,
    pub max_ctx: usize,
    pub max_rows: usize,
    pub max_requests: usize,
    pub nbs: usize,
    pub lm_head_w4: bool,
    pub lm_head_w8: bool,
    pub macaq_iu8: bool,
    pub moe_topk: usize,
    pub moe_eq4: bool,
    df_head_vocab: Option<Vec<i64>>,
    df_head_stem: String,
    pub conv_slots: usize,
    pub conv_bytes: usize,
    pub state_bytes: usize,
    pub force_dense_qsa: bool,
    #[allow(dead_code)]
    pub trace_layers: bool,
    // Drop order: destroy captured graphs, sync event, and pinned buffer BEFORE device buffers!
    decode_graphs: BTreeMap<(usize, usize, usize, usize), GraphExec>,
    dflash_graphs: BTreeMap<usize, GraphExec>,
    stage_done: Event,
    step_stage: PinnedBuf,
    stage_layout: StepStageLayout,
    stage_recorded: bool,
    capture_decode: bool,
    warmed_decode: BTreeSet<(usize, usize)>,
    dflash_warmed: bool,
    buffers: Buffers,
    collective: Collective,
    ple_hash: PleHash,
    ple_tier: Option<PleTier>,
    pub dflash2: Option<Qwen4Dflash2>,
    pub slots: Vec<SlotState>,
    prefix_cache: PrefixCache,
    head_rules: HeadRules,
}

impl Qwen4Runtime {
    pub(super) fn load(
        hip: &HipThread,
        stream: &Stream,
        args: &ExecArgs,
        rank: u32,
        peer: &mut RankPeer,
    ) -> anyhow::Result<Self> {
        let cfg_text = std::fs::read_to_string(args.pack.join("config.json"))
            .with_context(|| args.pack.join("config.json").display().to_string())?;
        let config = Qwen4MoeConfig::from_config_json(&cfg_text).map_err(|e| anyhow::anyhow!(e))?;
        config.validate_tp2().map_err(|e| anyhow::anyhow!(e))?;

        let mut buffers = Buffers::new();
        let rank_pack = PackReader::open(&args.pack.join(format!("rank{rank}/dense.pack")))?;
        let shared_pack = PackReader::open(&args.pack.join("shared/dense.pack"))?;

        let mut lm_head_w4 = false;
        let mut macaq_iu8 = false;
        let mut lm_head_bf16: Option<Vec<u8>> = None;
        let mut ple_mult = Vec::new();
        let mut ple_sizes = Vec::new();
        let mut ple_offs = Vec::new();
        let ple_layer = config.ple.layer_indices()[0];
        let ple_pref = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding");
        let want_df_vocab = args.dflash2_pack.is_some() && args.dflash2_vocab > 0;
        let want_lm_w8 = args.lm_head_w8 || args.eval_lm_head_kl;

        for reader in [&rank_pack, &shared_pack] {
            for index in 0..reader.records().len() {
                let name = reader.name(index).to_string();
                let data = reader.read_record(index)?;
                reader.check_hash(index, &data)?;
                if name == "lm_head.w4.w" {
                    lm_head_w4 = true;
                }
                if name == "layer.0.moe.had_t_gu" {
                    macaq_iu8 = true;
                }
                if name == format!("{ple_pref}.layer_multipliers") {
                    ple_mult = data.to_vec();
                    continue;
                }
                if name == format!("{ple_pref}.ngram_heads_vocab_sizes") {
                    ple_sizes = data.to_vec();
                    continue;
                }
                if name == format!("{ple_pref}.ngram_heads_offsets") {
                    ple_offs = data.to_vec();
                    continue;
                }
                if name == "lm_head.weight" && (want_lm_w8 || want_df_vocab) {
                    lm_head_bf16 = Some(data.to_vec());
                    if args.lm_head_w8 && !args.eval_lm_head_kl {
                        continue;
                    }
                }
                buffers.bytes(hip, stream, name, &data)?;
            }
        }
        ensure!(
            !(macaq_iu8 && lm_head_w4),
            "qwen4 macaq_iu8 packs keep lm_head in BF16 (remove lm_head.w4.*)"
        );
        let lm_head_w8 = args.lm_head_w8 && !lm_head_w4;
        let half_vocab = config.vocab_size as usize / 2;
        let mut df_head_vocab: Option<Vec<i64>> = None;
        let mut df_head_stem = String::new();
        if want_lm_w8 || want_df_vocab {
            let ones: Vec<u8> = (0..H).flat_map(|_| 1.0f32.to_le_bytes()).collect();
            buffers.bytes(hip, stream, "had_t_one".into(), &ones)?;
        }
        let mut lm_w8_host: Option<(Vec<u8>, Vec<u8>)> = None;
        if want_lm_w8 && !lm_head_w4 {
            if let Some(raw_bf16) = lm_head_bf16.as_deref() {
                let (w_q, ws) = super::macaq_pack::quantize_bf16_hadi8_w8(raw_bf16, half_vocab, H)?;
                buffers.bytes(hip, stream, "lm_head.w8.w".into(), &w_q)?;
                buffers.bytes(hip, stream, "lm_head.w8.ws".into(), &ws)?;
                if want_df_vocab && rank == 0 {
                    lm_w8_host = Some((w_q, ws));
                }
            }
        }
        if want_df_vocab && !lm_head_w4 {
            let n_draft = args.dflash2_vocab;
            ensure!(
                n_draft >= 256 && n_draft % 256 == 0 && n_draft <= half_vocab + 128,
                "--dflash2-vocab must be a multiple of 256 in 256..={} (got {n_draft})",
                half_vocab + 128
            );
            let half_df = n_draft / 2;
            let r1_from_r0 = half_df - 128;
            let special_start = 248_044usize;
            ensure!(
                special_start >= half_vocab && special_start + 128 <= config.vocab_size as usize,
                "special token slice out of vocab range"
            );
            if rank == 0 {
                let (r0_w, r0_ws, send_w, send_ws, reuse_lm_w8) =
                    if let Some((w_all, ws_all)) = lm_w8_host.take() {
                        let sw = w_all[half_df * H..(half_df + r1_from_r0) * H].to_vec();
                        let sws = ws_all[half_df * 4..(half_df + r1_from_r0) * 4].to_vec();
                        (Vec::new(), Vec::new(), sw, sws, true)
                    } else {
                        let raw = lm_head_bf16
                            .as_deref()
                            .context("lm_head.weight missing for draft vocab")?;
                        let prefix_rows = half_df + r1_from_r0;
                        let (w_pre, ws_pre) = super::macaq_pack::quantize_bf16_hadi8_w8(
                            &raw[..prefix_rows * H * 2],
                            prefix_rows,
                            H,
                        )?;
                        let r0w = w_pre[..half_df * H].to_vec();
                        let r0s = ws_pre[..half_df * 4].to_vec();
                        let sw = w_pre[half_df * H..prefix_rows * H].to_vec();
                        let sws = ws_pre[half_df * 4..prefix_rows * 4].to_vec();
                        (r0w, r0s, sw, sws, false)
                    };
                let mut payload = Vec::with_capacity(send_w.len() + send_ws.len());
                payload.extend_from_slice(&send_w);
                payload.extend_from_slice(&send_ws);
                let _ = peer.exchange().xchg_bytes("qwen4.df_vocab_w8", &payload)?;
                if reuse_lm_w8 {
                    df_head_stem = "lm_head.w8".into();
                } else {
                    buffers.bytes(hip, stream, "df_lm_head.w8.w".into(), &r0_w)?;
                    buffers.bytes(hip, stream, "df_lm_head.w8.ws".into(), &r0_ws)?;
                    df_head_stem = "df_lm_head.w8".into();
                }
                df_head_vocab = Some((0..half_df as i64).collect());
            } else {
                let payload = peer.exchange().xchg_bytes("qwen4.df_vocab_w8", &[])?;
                let w_bytes = r1_from_r0 * H;
                let ws_bytes = r1_from_r0 * 4;
                ensure!(
                    payload.len() == w_bytes + ws_bytes,
                    "qwen4.df_vocab_w8 IPC mismatch: {} vs {}",
                    payload.len(),
                    w_bytes + ws_bytes
                );
                let raw = lm_head_bf16
                    .as_deref()
                    .context("lm_head.weight missing on rank 1 for special draft tokens")?;
                let sp_local = special_start - half_vocab;
                let (sp_w, sp_ws) = super::macaq_pack::quantize_bf16_hadi8_w8(
                    &raw[sp_local * H * 2..(sp_local + 128) * H * 2],
                    128,
                    H,
                )?;
                let mut full_w = Vec::with_capacity(half_df * H);
                full_w.extend_from_slice(&payload[..w_bytes]);
                full_w.extend_from_slice(&sp_w);
                let mut full_ws = Vec::with_capacity(half_df * 4);
                full_ws.extend_from_slice(&payload[w_bytes..]);
                full_ws.extend_from_slice(&sp_ws);
                buffers.bytes(hip, stream, "df_lm_head.w8.w".into(), &full_w)?;
                buffers.bytes(hip, stream, "df_lm_head.w8.ws".into(), &full_ws)?;
                df_head_stem = "df_lm_head.w8".into();
                let mut ids = Vec::with_capacity(half_df);
                for id in half_df..half_df + r1_from_r0 {
                    ids.push(id as i64);
                }
                for id in special_start..special_start + 128 {
                    ids.push(id as i64);
                }
                df_head_vocab = Some(ids);
            }
        }
        drop(lm_head_bf16);
        let ple_hash = PleHash::from_buffers(
            &config.ple,
            config.eos_token_id,
            &ple_mult,
            &ple_sizes,
            &ple_offs,
        )
        .map_err(|e| anyhow::anyhow!(e))?;

        // Rank 0 owns PleTier (single NVMe pool + single RAM LRU cache); Rank 1 receives staged PLE rows over IPC.
        let ple_tier = if rank == 0 {
            let ple_dir = args.pack.join("ple");
            let idx_text = std::fs::read_to_string(ple_dir.join("ple_index.json"))
                .with_context(|| ple_dir.join("ple_index.json").display().to_string())?;
            let index = PleIndex::from_json(
                &idx_text,
                PleSourceKind::CkptBf16,
                PleGate::Default,
                Some(&ple_dir),
            )
            .map_err(|e| anyhow::anyhow!("ple_index: {e}"))?;
            let row_bytes = index.row_bytes as usize;
            let cache_rows = ((args.ple_cache_mib as u64 * (1 << 20)) / row_bytes as u64)
                .min(u64::from(u32::MAX)) as u32;
            let open_mode = if args.ple_direct {
                OpenMode::Direct
            } else {
                OpenMode::Buffered
            };
            let tier = PleTier::new(index, open_mode, args.ple_qd.max(1), cache_rows)
                .map_err(|e| anyhow::anyhow!("PleTier::new: {e}"))?;
            Some(tier)
        } else {
            None
        };

        let collective = Collective::new(hip, stream, rank, peer)?;
        let dflash2 = match &args.dflash2_pack {
            Some(df_dir) => {
                let df = Qwen4Dflash2::load(
                    hip,
                    stream,
                    df_dir,
                    rank,
                    args.max_requests,
                    args.max_ctx,
                    args.max_rows.min(64),
                    args.dflash2_w8,
                )?;
                df.config
                    .validate_against_target(&config)
                    .map_err(|e| anyhow::anyhow!(e))?;
                Some(df)
            }
            None => None,
        };

        let nbs = args.max_ctx.div_ceil(16);
        let max_verify = if dflash2.is_some() { DFLASH_BLOCK } else { 1 };
        let conv_slots = 2 + max_verify;
        let conv_bytes = conv_slots * CONV * 2;
        let state_bytes = HV * GHD * GHD * 4;

        let head_rules = HeadRules::prod_head().map_err(|e| anyhow::anyhow!("{e}"))?;
        let stage_layout = StepStageLayout::new(args.max_rows.max(DFLASH_BLOCK), max_verify);
        let step_stage = hip.host_malloc(stage_layout.total_bytes as u64)?;
        let stage_done = hip.create_event(EventFlags::DisableTiming)?;
        let capture_decode = !args.no_capture && !args.trace_layers;
        let moe_topk = if args.moe_topk == 0 { TOPK } else { args.moe_topk };
        let _ = moe_route_combine_symbols(moe_topk, args.moe_eq4)?;
        let mut rt = Self {
            slots: (0..args.max_requests)
                .map(|_| SlotState::new(config.eos_token_id))
                .collect(),
            config,
            rank,
            max_ctx: args.max_ctx,
            max_rows: args.max_rows,
            max_requests: args.max_requests,
            nbs,
            lm_head_w4,
            lm_head_w8,
            macaq_iu8,
            moe_topk,
            moe_eq4: args.moe_eq4,
            df_head_vocab,
            df_head_stem,
            conv_slots,
            conv_bytes,
            state_bytes,
            force_dense_qsa: args.force_dense_qsa,
            trace_layers: args.trace_layers,
            decode_graphs: BTreeMap::new(),
            dflash_graphs: BTreeMap::new(),
            stage_done,
            step_stage,
            stage_layout,
            stage_recorded: false,
            capture_decode,
            warmed_decode: BTreeSet::new(),
            dflash_warmed: false,
            buffers,
            collective,
            ple_hash,
            ple_tier,
            dflash2,
            prefix_cache: PrefixCache::new((args.prefix_cache_mib as u64) << 20),
            head_rules,
        };
        rt.make_expert_tables(hip, stream)?;
        rt.allocate_scratch(hip, stream, max_verify)?;
        hip.sync_stream(stream)?;
        println!(
            "qwen4 rank{rank}: loaded {:.2} GiB VRAM (quant={}, max_ctx={}, max_rows={}, slots={}, moe_k={}{}, lm_head={}, dflash2={}, df_vocab={}, graphs={})",
            rt.buffers.bytes_total() as f64 / (1u64 << 30) as f64,
            if rt.macaq_iu8 { "macaq-iu8" } else { "mxfp4" },
            rt.max_ctx,
            rt.max_rows,
            rt.max_requests,
            rt.moe_topk,
            if rt.moe_eq4 { "+eq4" } else { "" },
            if rt.lm_head_w4 {
                "w4"
            } else if rt.lm_head_w8 {
                "w8-hadi8"
            } else {
                "bf16"
            },
            rt.dflash2.is_some(),
            rt.df_head_vocab.as_ref().map_or(0, |v| v.len() * 2),
            rt.capture_decode,
        );
        Ok(rt)
    }

    pub(super) fn max_verify_rows(&self) -> usize {
        if self.dflash2.is_some() {
            DFLASH_BLOCK
        } else {
            1
        }
    }

    fn make_expert_tables(&mut self, hip: &HipThread, stream: &Stream) -> anyhow::Result<()> {
        let base = self.rank as usize * LOCAL_EXPERTS;
        let count = LOCAL_EXPERTS + usize::from(self.rank == 0);
        for layer in 0..self.config.num_layers() {
            let mut xgu = Vec::with_capacity(count * 3 * 8);
            let mut xdn = Vec::with_capacity(count * 3 * 8);
            for local in 0..count {
                let (gu_stem, dn_stem) = if local == LOCAL_EXPERTS {
                    (
                        format!("layer.{layer}.mlp.shared_expert.gate_up.w4"),
                        format!(
                            "model.language_model.layers.{layer}.mlp.shared_expert.down_proj.w4"
                        ),
                    )
                } else {
                    let eid = base + local;
                    (
                        format!("layer.{layer}.expert.{eid}.gate_up.w4"),
                        format!("layer.{layer}.expert.{eid}.down.w4"),
                    )
                };
                if self.macaq_iu8 {
                    let gu_w = self.buffers.addr(&format!("{gu_stem}.w"))?.as_u64();
                    let gu_ws = self.buffers.addr(&format!("{gu_stem}.ws"))?.as_u64();
                    xgu.extend_from_slice(&gu_w.to_le_bytes());
                    xgu.extend_from_slice(&gu_ws.to_le_bytes());
                    xgu.extend_from_slice(&0u64.to_le_bytes());

                    let dn_w = self.buffers.addr(&format!("{dn_stem}.w"))?.as_u64();
                    let dn_ws = self.buffers.addr(&format!("{dn_stem}.ws"))?.as_u64();
                    let dn_tdn = self.buffers.addr(&format!("{dn_stem}.tdn"))?.as_u64();
                    xdn.extend_from_slice(&dn_w.to_le_bytes());
                    xdn.extend_from_slice(&dn_ws.to_le_bytes());
                    xdn.extend_from_slice(&dn_tdn.to_le_bytes());
                } else {
                    for suf in ["w", "ws", "wref"] {
                        let gu_addr = self.buffers.addr(&format!("{gu_stem}.{suf}"))?.as_u64();
                        xgu.extend_from_slice(&gu_addr.to_le_bytes());
                        let dn_addr = self.buffers.addr(&format!("{dn_stem}.{suf}"))?.as_u64();
                        xdn.extend_from_slice(&dn_addr.to_le_bytes());
                    }
                }
            }
            self.buffers
                .bytes(hip, stream, format!("layer.{layer}.xgu"), &xgu)?;
            self.buffers
                .bytes(hip, stream, format!("layer.{layer}.xdn"), &xdn)?;
        }
        Ok(())
    }

    fn allocate_scratch(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        max_verify: usize,
    ) -> anyhow::Result<()> {
        let m = self.max_rows.max(max_verify);
        let half_vocab = self.config.vocab_size as usize / 2;

        // RoPE cos/sin table
        let cos_sin = build_mrope_cos_sin(&self.config, self.max_ctx);
        self.buffers
            .bytes(hip, stream, "cos_sin".into(), &cos_sin)?;

        // Per-slot persistent state
        let kv_block_bytes = (NKV * 16 * 2 * HD * 2) as u64;
        let comp_block_bytes = (4 * IDX_D * 2) as u64;
        for slot in 0..self.max_requests {
            for layer in 0..self.config.num_layers() {
                match self.config.layers[layer as usize] {
                    LayerKind::Gdn => {
                        // conv: 2 copies (decode + prefill offset)
                        self.buffers.zero(
                            hip,
                            stream,
                            format!("state.{slot}.{layer}.conv"),
                            (2 * self.conv_bytes) as u64,
                        )?;
                        // state h0: (max_verify + 1) slots (slots 0..max_verify + prefill slot)
                        self.buffers.zero(
                            hip,
                            stream,
                            format!("state.{slot}.{layer}.h0"),
                            ((max_verify + 1) * self.state_bytes) as u64,
                        )?;
                        self.buffers.zero(
                            hip,
                            stream,
                            format!("state.{slot}.{layer}.h1"),
                            self.state_bytes as u64,
                        )?;
                    }
                    LayerKind::Qsa => {
                        self.buffers.zero(
                            hip,
                            stream,
                            format!("state.{slot}.{layer}.kv"),
                            self.nbs as u64 * kv_block_bytes,
                        )?;
                        self.buffers.zero(
                            hip,
                            stream,
                            format!("state.{slot}.{layer}.comp"),
                            self.nbs as u64 * comp_block_bytes,
                        )?;
                        self.buffers.zero(
                            hip,
                            stream,
                            format!("state.{slot}.{layer}.iring"),
                            (RING_ROWS * IDX_D * 2) as u64,
                        )?;
                        self.buffers.zero(
                            hip,
                            stream,
                            format!("state.{slot}.{layer}.iring_pos"),
                            (RING_ROWS * 3 * 8) as u64,
                        )?;
                    }
                }
            }
            // PLE ping-pong conv state [2, PLE_HIST, W] bf16
            self.buffers.zero(
                hip,
                stream,
                format!("state.{slot}.ple.conv0"),
                (PLE_HIST * W * 2) as u64,
            )?;
            self.buffers.zero(
                hip,
                stream,
                format!("state.{slot}.ple.conv1"),
                (PLE_HIST * W * 2) as u64,
            )?;
        }

        // Core activation buffers (`bi_q` and `gated_q` padded to 16-row A-tile stride for macaq_iu8)
        let m_tiled = m.div_ceil(16) * 16;
        // `hc_down_sps` is 8 for m <= 16, 4 for m <= 64, and 2 for m > 64.
        let hc_part_slices = (HC_S * 8 * m.min(16))
            .max(HC_S * 4 * m.min(64))
            .max(HC_S * 2 * m);
        // `dense_bf16` split-K (`part`) is only used for:
        // - `m <= 64` (up to `W = 8192`, `splits <= 4`),
        // - `lm_head` (`m <= max_verify`, `N = half_vocab`, `splits <= 4`),
        // - `m > 64` with `N % 128 != 0` (`in_proj_ba` N=64, `shared_gate` N=1, `splits <= 2`).
        let bf16_part_bytes = (4 * max_verify * half_vocab * 4)
            .max(4 * m.min(64) * W * 4)
            .max(2 * m * 64 * 4);
        let bf16_cnt_bytes = (max_verify.div_ceil(16) * half_vocab.div_ceil(64))
            .max(m.div_ceil(16) * W.div_ceil(64))
            * 4;
        for (name, bytes) in [
            ("emb_local", m * H * 2),
            ("emb", m * H * 2),
            ("hid0", m * W * 2),
            ("hid1", m * W * 2),
            ("hc_part", hc_part_slices * HC_PSTR * 4),
            ("hc_rr", m * HC_S * 4),
            ("hc_cnt", m.div_ceil(16) * 4),
            ("hc_lora", m * HC_R * 2),
            ("hc_inj0", m * HC_S * 2),
            ("hc_inj1", m * HC_S * 2),
            ("hc_amax", q4k::HC_UP_BLOCKS_X as usize * m * 4),
            ("hc_up_cnt", m.div_ceil(16) * 4),
            ("bi", m * H * 2),
            ("bi_q", m_tiled * H),
            ("bi_s", m * 4),
            ("ple_emb", m * H * 2),
            ("ple_key", m * W * 2),
            ("ple_val", m * H * 2),
            ("ple_gv", m * W * 2),
            ("ple_xc", m * W * 2),
            ("proj", m * (CONV + Z + 2 * HV) * 2),
            ("ba", m * 2 * HV * 2),
            ("q", m * (NQ * HD).max(HK * GHD) * 2),
            ("k", m * (NKV * HD).max(HK * GHD) * 2),
            ("v", m * HV * GHD * 2),
            ("g", m * HV * 4),
            ("beta", m * HV * 4),
            ("a", m * HV * 64 * 4),
            ("core", m * (NQ * HD).max(Z) * 2),
            ("gated_q", m_tiled * (NQ * HD).max(Z)),
            ("gated_s", m * 4),
            ("mixer", m * H * 2),
            ("blk", m * H * 2),
            ("bar", 256),
            // QSA indexer scratch
            ("idx_qk", m * IDX_QK * 2),
            ("idx_q", m * IDX_H * IDX_D * 2),
            (
                "qsa_scores",
                (fn19::SEL_ROWS as usize).min(m)
                    * fn19::score_stride(self.max_ctx as u32) as usize
                    * 4,
            ),
            ("qsa_sel", m * fn19::TOPK as usize * 4),
            (
                "qsa_who",
                m.div_ceil(32).max(1) * fn19::who_stride(self.max_ctx as u32) as usize * 4,
            ),
            // Dense BF16 GEMM split-K scratch
            ("part", bf16_part_bytes),
            ("cnt", bf16_cnt_bytes),
            // Attention split-KV partials (splits up to 64)
            ("attn_part_o", 64 * max_verify * NQ * HD * 4),
            ("attn_part_lse", 64 * max_verify * NQ * 4),
            // MoE scratch
            ("router", m * 256 * 2),
            ("shared_gate", m * 2),
            ("moe", m * H * 2),
        ] {
            self.buffers.zero(hip, stream, name.into(), bytes as u64)?;
        }

        // QSA union key buffers (+64 bytes pad on kbits for inactive GQA8 lanes 32..47)
        let qsa_kstride = fn19::key_stride(self.max_ctx as u32, 32) as usize;
        let qsa_ctas = m.div_ceil(32).max(1);
        self.buffers.zero(
            hip,
            stream,
            "qsa_kslot".into(),
            (qsa_ctas * qsa_kstride * 4) as u64,
        )?;
        self.buffers.zero(
            hip,
            stream,
            "qsa_kmask".into(),
            (qsa_ctas * qsa_kstride * 4) as u64,
        )?;
        self.buffers.zero(
            hip,
            stream,
            "qsa_kbits".into(),
            (qsa_ctas * qsa_kstride * 4 + 64) as u64,
        )?;
        self.buffers
            .zero(hip, stream, "qsa_nkeys".into(), (qsa_ctas * 4) as u64)?;

        // MoE routing & W4A8 scratch buffers sized for max_rows (worst-case tile_blocks = 1).
        // Split-K partials (`moe_part`, `moe_cnt`, `w4_part`, `w4_cnt`) are only used for
        // decode/verify rows (ks > 1), so sizing them for decode avoids wasting >1 GiB VRAM at
        // large prefill `max_rows` (e.g. 2048..4096).
        let ml = moe_layout(m, 1, self.moe_topk);
        let ml_dec = moe_layout(max_verify, 1, self.moe_topk);
        let w4_sk_m = m.min(32);
        let w4_sk_n = W;
        for (name, bytes) in [
            ("route_ids", ml.routes * 4),
            ("route_weights", ml.routes * 4),
            ("route_pos", ml.routes * 4),
            ("row_tok", ml.row_cap * 4),
            ("row_route", ml.row_cap * 4),
            ("tile_expert", ml.tile_cap * 4),
            ("tile_row0", ml.tile_cap * 4),
            ("tile_rows", ml.tile_cap * 4),
            ("expert_cnt", LOCAL_EXPERTS * 4),
            ("meta", 64),
            ("blk_cnt", ml.route_blocks * LOCAL_EXPERTS * 4),
            ("route_rank", ml.routes * 4),
            ("arrive", 4),
            ("gu", ml.row_cap * 2 * INTERMEDIATE * 2),
            ("act_q", ml.row_cap * INTERMEDIATE),
            ("act_s", ml.row_cap * 4),
            ("y", ml.row_cap * H * 2),
            ("moe_part", 4 * ml_dec.row_cap * H * 4),
            ("moe_cnt", ml_dec.tile_cap * (H / 128) * 4),
            // W4A8 split-K decode partials: ks <= 4, only used for m <= 32, N <= W
            ("w4_part", 4 * w4_sk_m * w4_sk_n * 4),
            ("w4_cnt", w4_sk_m.div_ceil(16) * w4_sk_n.div_ceil(64) * 4),
        ] {
            self.buffers.zero(hip, stream, name.into(), bytes as u64)?;
        }

        // Metadata / step buffers
        let seam_pen_max = self.head_rules.knobs.device_row_penalty_max as usize;
        let dr_k = DEVICE_ROW_K as usize;
        for (name, bytes) in [
            ("tokens", m * 4),
            ("pos3", 3 * m * 8),
            ("pos1", m * 8),
            ("slots", m * 8),
            ("ring_slots", m * 8),
            ("row_seq", m * 4),
            ("seq_row0", 4),
            ("seq_rows", 4),
            ("seq_pos0", 8),
            ("ring_row0", 4),
            ("ple_drop", 4),
            ("ple_has_init", 4),
            ("block_table", self.nbs * 4),
            ("seqused", 4),
            ("cu", 8),
            ("cache_idx", 4),
            ("has_init", 4),
            ("sidx", max_verify * 4),
            ("naccept", 4),
            // Head + seam + DFlash2 top-16
            ("head_logits", max_verify * half_vocab * 2),
            ("local_pick", max_verify * 4),
            ("dr_temps", max_verify * 4),
            ("dr_pen_ids", max_verify * seam_pen_max.max(1) * 4),
            ("dr_top_values", max_verify * dr_k * 4),
            ("dr_top_ids", max_verify * dr_k * 4),
            ("dr_lse", max_verify * 8),
            ("dr_pen_values", max_verify * seam_pen_max.max(1) * 4),
            ("df_top_vals", DFLASH_STEPS * SEL_TOPK * 4),
            ("df_top_ids", DFLASH_STEPS * SEL_TOPK * 8),
            // A-tiled INT8 activation scratch for lm_head.w8 & df_lm_head.w8 (16-row padded)
            ("df_q", max_verify.div_ceil(16) * 16 * H),
            ("df_s", max_verify.div_ceil(16) * 16 * 4),
        ] {
            self.buffers.zero(hip, stream, name.into(), bytes as u64)?;
        }

        // Attention decode split-KV workspace (bound as `attn_decode_scratch` by SaberRules::occamy)
        let rules = SaberRules::occamy().map_err(|e| anyhow::anyhow!(e))?;
        let workspace = rules
            .workspace
            .get("attn_decode_scratch")
            .context("attn_decode_scratch workspace")?;
        self.buffers.zero(
            hip,
            stream,
            "attn_decode_scratch".into(),
            workspace.capacity_bytes,
        )?;

        // Constant block_table [0, 1, ..., nbs - 1]
        let bt: Vec<u8> = (0..self.nbs as i32).flat_map(|v| v.to_le_bytes()).collect();
        self.buffers.upload(hip, stream, "block_table", &bt)?;

        // DFlash2 target hidden-state tap buffers
        if let Some(df) = &self.dflash2 {
            for t in 0..df.config.target_layer_ids.len() {
                self.buffers
                    .zero(hip, stream, format!("tap.{t}"), (m * H * 2) as u64)?;
            }
        }
        Ok(())
    }

    fn launch(
        &self,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        d: &LaunchDescriptor,
    ) -> anyhow::Result<()> {
        dispatch(stream, ctx, launcher, &self.buffers, d, &[])
    }

    fn dense_bf16(
        &self,
        _hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        input: &str,
        weight: &str,
        output: &str,
        m: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        // `fn_bgemm_sk_*` unconditionally overwrites `part` across all splits and self-resets
        // `cnt[tile] = 0` on the last-arriving split (allocated zeroed once at startup), so
        // per-call memsets are unnecessary and would add ~184 memset nodes to decode graphs.
        let (symbol, grid, threads, splits) = if m > 64 && n % 128 != 0 {
            let sp = if k % 32 == 0 && k >= 256 { 2u32 } else { 1u32 };
            (
                "fn_bgemm_sk_m64",
                [n.div_ceil(64) as u32, m.div_ceil(64) as u32, sp],
                128u32,
                sp,
            )
        } else {
            let cell = occamy::dense_projection(m as u32, n as u32, k as u32)
                .map_err(|e| anyhow::anyhow!(e))?;
            (cell.symbol, cell.grid, cell.threads, cell.splits)
        };
        let (sig, args) = if symbol.starts_with("fn_bgemm_sk_") {
            (
                abi::SIG_FN_BGEMM_SK,
                vec![
                    buffer(input),
                    buffer(weight),
                    if splits > 1 {
                        buffer("part")
                    } else {
                        null_buffer("part")
                    },
                    if splits > 1 {
                        buffer("cnt")
                    } else {
                        null_buffer("cnt")
                    },
                    buffer(output),
                    scalar(m as i64),
                    scalar(n as i64),
                    scalar(k as i64),
                ],
            )
        } else {
            (
                abi::SIG_FN_BGEMM,
                vec![
                    buffer(input),
                    buffer(weight),
                    buffer(output),
                    scalar(m as i64),
                    scalar(n as i64),
                    scalar(k as i64),
                ],
            )
        };
        let d = descriptor("flashnext_hc", symbol, grid, threads, sig, args)?;
        self.launch(stream, ctx, launcher, &d)
    }

    fn dense_w4a8(
        &self,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        q_in: &str,
        s_in: &str,
        stem: &str,
        out: &str,
        m: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            m > 0 && n % 128 == 0 && k % 128 == 0,
            "W4A8 dense GEMM requires M > 0 and N/K multiples of 128, got {m}x{n}x{k}"
        );
        if self.macaq_iu8 {
            let w_name = format!("{stem}.w");
            let w_bytes = self.buffers.get(&w_name)?.len();
            let is_w8 = if w_bytes == (n * k) as u64 {
                true
            } else if w_bytes == (n * k / 2) as u64 {
                false
            } else {
                anyhow::bail!(
                    "{w_name}: unexpected MACaQ weight size {w_bytes} B for {n}x{k} (expected {} for W4 or {} for W8)",
                    n * k / 2,
                    n * k
                );
            };
            let wtag = if is_w8 { "w8" } else { "w4" };
            if m > 64 {
                let d = descriptor(
                    "macaq_iu8",
                    &format!("macaq_iu8_pf_{wtag}_tn4_lbk64"),
                    [(n / 128) as u32, m.div_ceil(256) as u32, 1],
                    256,
                    abi::SIG_MACAQ_IU8_PF,
                    vec![
                        buffer(q_in),
                        buffer(&w_name),
                        buffer(s_in),
                        buffer(&format!("{stem}.ws")),
                        buffer(out),
                        scalar(m as i64),
                        scalar(n as i64),
                        scalar(k as i64),
                    ],
                )?;
                return self.launch(stream, ctx, launcher, &d);
            }
            let tm = m.div_ceil(16);
            let ks: u32 = if n > 36_864 {
                1
            } else if tm == 1 {
                if n <= 2048 {
                    4
                } else if n <= 6144 {
                    2
                } else {
                    1
                }
            } else if tm == 2 && n <= 2048 {
                2
            } else {
                1
            };
            let ks = ks.min((k / 128) as u32).max(1);
            let d = descriptor(
                "macaq_iu8",
                &format!("macaq_iu8_dec_{wtag}_tm{tm}"),
                [(n / 128) as u32, 1, ks],
                256,
                abi::SIG_MACAQ_IU8_DEC,
                vec![
                    buffer(q_in),
                    buffer(&w_name),
                    buffer(s_in),
                    buffer(&format!("{stem}.ws")),
                    if ks > 1 {
                        buffer("w4_part")
                    } else {
                        null_buffer("decode_partial")
                    },
                    if ks > 1 {
                        buffer("w4_cnt")
                    } else {
                        null_buffer("decode_counter")
                    },
                    buffer(out),
                    scalar(m as i64),
                    scalar(n as i64),
                    scalar(k as i64),
                ],
            )?;
            return self.launch(stream, ctx, launcher, &d);
        }
        if m > 64 {
            // Prefill folded-scale GEMM: BM=256, BN=64 (TN=2 gives 2x more column blocks for
            // M <= 1024 than TN=4, matching mxfp4_gemm_folded.hip's crossover sweep).
            let d = descriptor(
                "mxfp4_gemm_folded",
                "mxfp4_gemm_folded_tn2_wperm1_epifast1",
                [(n / 64) as u32, m.div_ceil(256) as u32, 1],
                256,
                abi::SIG_GEMM_FOLDED,
                vec![
                    buffer(q_in),
                    buffer(&format!("{stem}.w")),
                    buffer(&format!("{stem}.ws")),
                    buffer(&format!("{stem}.wref")),
                    buffer(s_in),
                    buffer(out),
                    scalar(m as i64),
                    scalar(n as i64),
                    scalar(k as i64),
                    scalar(1 << 30),
                    scalar(1 << 30),
                    wide(0),
                ],
            )?;
            return self.launch(stream, ctx, launcher, &d);
        }
        let tm = m.div_ceil(16);
        let ks: u32 = if n > 36_864 {
            1
        } else if tm == 1 {
            if n <= 2048 {
                4
            } else if n <= 6144 {
                2
            } else {
                1
            }
        } else if tm == 2 && n <= 2048 {
            2
        } else {
            1
        };
        let ks = ks.min((k / 128) as u32).max(1);
        let symbol = format!("mxfp4_gemm_decode_bk128_ks{ks}_tm{tm}_wperm1_nt1");
        let d = descriptor(
            "mxfp4_gemm_decode",
            &symbol,
            [(n / 128) as u32, 1, ks],
            256,
            abi::SIG_GEMM_DECODE,
            vec![
                buffer(q_in),
                buffer(&format!("{stem}.w")),
                buffer(&format!("{stem}.ws")),
                buffer(&format!("{stem}.wref")),
                buffer(s_in),
                if ks > 1 {
                    buffer("w4_part")
                } else {
                    null_buffer("w4_part")
                },
                if ks > 1 {
                    buffer("w4_cnt")
                } else {
                    null_buffer("w4_cnt")
                },
                buffer(out),
                scalar(m as i64),
                scalar(n as i64),
                scalar(k as i64),
                scalar(1 << 30),
                scalar(1 << 30),
                wide(0),
            ],
        )?;
        self.launch(stream, ctx, launcher, &d)
    }

    fn stage_tokens_pinned(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        tokens: &[u32],
    ) -> anyhow::Result<()> {
        if self.stage_recorded {
            hip.sync_event(&self.stage_done)?;
        }
        let l = self.stage_layout;
        let bytes = tokens.len() * 4;
        let dst = &mut self.step_stage.as_mut_slice()[l.tokens..l.tokens + bytes];
        for (i, &t) in tokens.iter().enumerate() {
            dst[i * 4..(i + 1) * 4].copy_from_slice(&t.to_le_bytes());
        }
        hip.run_batch(&[
            Job::MemcpyPinned {
                dev: self.buffers.get("tokens")?,
                dev_offset: 0,
                host: &self.step_stage,
                host_offset: l.tokens as u64,
                bytes: bytes as u64,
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

    fn embed_tokens_body(
        &self,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        rows: usize,
        dst: &str,
    ) -> anyhow::Result<()> {
        let half = self.config.vocab_size as usize / 2;
        let d = descriptor(
            "head",
            "saber_embed_bf16",
            [rows as u32, 1, 1],
            256,
            abi::SIG_EMBED,
            vec![
                buffer("model.language_model.embed_tokens.weight"),
                buffer("tokens"),
                buffer("emb_local"),
                scalar(H as i64),
                scalar((self.rank as usize * half) as i64),
                scalar(((self.rank as usize + 1) * half) as i64),
            ],
        )?;
        self.launch(stream, ctx, launcher, &d)?;
        self.collective.reduce(
            stream,
            ctx,
            launcher,
            &self.buffers,
            "emb_local",
            dst,
            rows * H,
        )
    }

    /// Gather PLE rows on rank 0 without an IPC exchange (caller bundles or sends).
    fn gather_ple_local(
        &mut self,
        slot: usize,
        tokens: &[u32],
        advance_ctx: bool,
    ) -> anyhow::Result<Vec<u8>> {
        let rows = tokens.len();
        let bytes = rows * H * 2;
        let mut ctx = self.slots[slot].ple_ctx;
        let row_ids = self.ple_hash.ids(ctx, tokens);
        if advance_ctx {
            ctx.advance(tokens);
            self.slots[slot].ple_ctx = ctx;
        }
        let mut buf = vec![0u8; bytes];
        self.ple_tier
            .as_mut()
            .expect("rank0 owns PleTier")
            .gather(&row_ids, &mut buf)
            .map_err(|e| anyhow::anyhow!("PleTier::gather: {e}"))?;
        Ok(buf)
    }

    fn gather_ple_bytes(
        &mut self,
        peer: &mut RankPeer,
        slot: usize,
        tokens: &[u32],
        advance_ctx: bool,
    ) -> anyhow::Result<Vec<u8>> {
        let rows = tokens.len();
        let bytes = rows * H * 2;
        if self.rank == 0 {
            let buf = self.gather_ple_local(slot, tokens, advance_ctx)?;
            let _ = peer.exchange().xchg_bytes("qwen4.ple", &buf)?;
            Ok(buf)
        } else {
            if advance_ctx {
                self.slots[slot].ple_ctx.advance(tokens);
            }
            let buf = peer.exchange().xchg_bytes("qwen4.ple", &[])?;
            ensure!(
                buf.len() == bytes,
                "PLE IPC byte mismatch: {} vs {bytes}",
                buf.len()
            );
            Ok(buf)
        }
    }

    fn hc_mix(
        &self,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        prefix: &str,
        mode: &str, // "expand" | "mix" | "combine" | "final"
        src: &str,
        blk: &str,
        inj_in: &str,
        hid_out: &str,
        inj_out: &str,
        quant: bool,
        m: usize,
    ) -> anyhow::Result<()> {
        let mf = q4k::hc_mf(m as u32);
        let sps = q4k::hc_down_sps(m as u32);
        let is_final = mode == "final";
        let down = descriptor(
            "qwen4_hc",
            &format!("q4_hc_down_{mode}_mf{mf}"),
            q4k::hc_down_grid(m as u32, sps, mf),
            q4k::HC_DOWN_THREADS,
            abi::SIG_FN_HC_DOWN,
            vec![
                buffer(src),
                if mode == "combine" || is_final {
                    buffer(blk)
                } else {
                    null_buffer("blk")
                },
                if mode == "combine" || is_final {
                    buffer(inj_in)
                } else {
                    null_buffer("inj")
                },
                if mode == "mix" {
                    null_buffer("hid")
                } else {
                    buffer(hid_out)
                },
                buffer(&format!("{prefix}.hc_norm.weight")),
                buffer(&format!("{prefix}.input_mix_weight_down.weight")),
                if is_final {
                    null_buffer("wij")
                } else {
                    buffer(&format!("{prefix}.block_inject_weight.weight"))
                },
                buffer("hc_part"),
                buffer("hc_rr"),
                buffer("hc_cnt"),
                buffer("hc_lora"),
                if is_final {
                    null_buffer("inj_out")
                } else {
                    buffer(inj_out)
                },
                scalar(m as i64),
                scalar(sps as i64),
                f32_arg(self.config.rms_norm_eps as f32),
            ],
        )?;
        self.launch(stream, ctx, launcher, &down)?;

        let quant = quant && !self.macaq_iu8;
        let up_hid = if mode == "mix" { src } else { hid_out };
        let up_sym = if quant {
            format!("q4_hc_up_q8_mf{mf}")
        } else {
            format!("q4_hc_up_bf16_mf{mf}")
        };
        let up = descriptor(
            "qwen4_hc",
            &up_sym,
            q4k::hc_up_grid(m as u32, mf),
            q4k::HC_UP_THREADS,
            abi::SIG_FN_HC_UP,
            vec![
                buffer(up_hid),
                buffer("hc_rr"),
                buffer(&format!("{prefix}.hc_norm.weight")),
                buffer("hc_lora"),
                buffer(&format!("{prefix}.input_mix_weight_up.weight")),
                buffer("bi"),
                if quant {
                    buffer("bi_q")
                } else {
                    null_buffer("q8")
                },
                if quant {
                    buffer("bi_s")
                } else {
                    null_buffer("scale")
                },
                if quant {
                    buffer("hc_amax")
                } else {
                    null_buffer("amax")
                },
                if quant {
                    buffer("hc_up_cnt")
                } else {
                    null_buffer("cnt")
                },
                null_buffer("gdbg"),
                scalar(m as i64),
            ],
        )?;
        self.launch(stream, ctx, launcher, &up)
    }

    fn stage_step(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        slot: usize,
        tokens: &[u32],
        ple_bytes: &[u8],
        position: usize,
        decode: bool,
    ) -> anyhow::Result<()> {
        let rows = tokens.len();
        if self.stage_recorded {
            hip.sync_event(&self.stage_done)?;
        }
        let l = self.stage_layout;
        let sidx_len = if decode { self.max_verify_rows() } else { 1 };
        let ple_drop = self.slots[slot].ple_drop;
        let ple_has_init = i32::from(self.slots[slot].ple_has_init);
        let naccept = if decode {
            self.slots[slot].gdn_naccept
        } else {
            1
        };
        {
            let buf = self.step_stage.as_mut_slice();
            for (i, &t) in tokens.iter().enumerate() {
                buf[l.tokens + i * 4..l.tokens + (i + 1) * 4].copy_from_slice(&t.to_le_bytes());
            }
            let mrope = self.slots[slot].mrope.as_ref();
            for r in 0..rows {
                let p3 = mrope.map_or([(position + r) as i64; 3], |mr| {
                    mr.at((position + r) as u32)
                });
                for s in 0..3 {
                    let off = l.pos3 + (s * rows + r) * 8;
                    buf[off..off + 8].copy_from_slice(&p3[s].to_le_bytes());
                }
            }
            let ring_start = rows.saturating_sub(RING_ROWS);
            for r in 0..rows {
                let p = (position + r) as i64;
                buf[l.pos1 + r * 8..l.pos1 + (r + 1) * 8].copy_from_slice(&p.to_le_bytes());
                buf[l.slots + r * 8..l.slots + (r + 1) * 8].copy_from_slice(&p.to_le_bytes());
                let ring_slot = if r >= ring_start {
                    p % RING_ROWS as i64
                } else {
                    -1i64
                };
                buf[l.ring_slots + r * 8..l.ring_slots + (r + 1) * 8]
                    .copy_from_slice(&ring_slot.to_le_bytes());
                buf[l.row_seq + r * 4..l.row_seq + (r + 1) * 4]
                    .copy_from_slice(&0i32.to_le_bytes());
            }
            buf[l.seq_row0..l.seq_row0 + 4].copy_from_slice(&0i32.to_le_bytes());
            buf[l.seq_rows..l.seq_rows + 4].copy_from_slice(&(rows as i32).to_le_bytes());
            buf[l.seq_pos0..l.seq_pos0 + 8].copy_from_slice(&(position as i64).to_le_bytes());
            buf[l.ring_row0..l.ring_row0 + 4].copy_from_slice(&0i32.to_le_bytes());
            buf[l.ple_drop..l.ple_drop + 4].copy_from_slice(&ple_drop.to_le_bytes());
            buf[l.ple_has_init..l.ple_has_init + 4].copy_from_slice(&ple_has_init.to_le_bytes());
            buf[l.seqused..l.seqused + 4]
                .copy_from_slice(&((position + rows) as i32).to_le_bytes());
            buf[l.cu..l.cu + 4].copy_from_slice(&0i32.to_le_bytes());
            buf[l.cu + 4..l.cu + 8].copy_from_slice(&(rows as i32).to_le_bytes());
            buf[l.cache_idx..l.cache_idx + 4].copy_from_slice(&i32::from(decode).to_le_bytes());
            buf[l.has_init] = u8::from(position > 0);
            if decode {
                for i in 0..sidx_len {
                    buf[l.sidx + i * 4..l.sidx + (i + 1) * 4]
                        .copy_from_slice(&((i + 1) as i32).to_le_bytes());
                }
            } else {
                buf[l.sidx..l.sidx + 4].copy_from_slice(&0i32.to_le_bytes());
            }
            buf[l.naccept..l.naccept + 4].copy_from_slice(&naccept.to_le_bytes());
            buf[l.ple_emb..l.ple_emb + ple_bytes.len()].copy_from_slice(ple_bytes);
        }
        let copy = |name: &str, host_off: usize, bytes: usize| -> anyhow::Result<Job<'_>> {
            Ok(Job::MemcpyPinned {
                dev: self.buffers.get(name)?,
                dev_offset: 0,
                host: &self.step_stage,
                host_offset: host_off as u64,
                bytes: bytes as u64,
                kind: MemcpyKind::HostToDevice,
                stream,
            })
        };
        let jobs = [
            copy("tokens", l.tokens, rows * 4)?,
            copy("pos3", l.pos3, 3 * rows * 8)?,
            copy("pos1", l.pos1, rows * 8)?,
            copy("slots", l.slots, rows * 8)?,
            copy("ring_slots", l.ring_slots, rows * 8)?,
            copy("row_seq", l.row_seq, rows * 4)?,
            copy("seq_row0", l.seq_row0, 4)?,
            copy("seq_rows", l.seq_rows, 4)?,
            copy("seq_pos0", l.seq_pos0, 8)?,
            copy("ring_row0", l.ring_row0, 4)?,
            copy("ple_drop", l.ple_drop, 4)?,
            copy("ple_has_init", l.ple_has_init, 4)?,
            copy("seqused", l.seqused, 4)?,
            copy("cu", l.cu, 8)?,
            copy("cache_idx", l.cache_idx, 4)?,
            copy("has_init", l.has_init, 1)?,
            copy("sidx", l.sidx, sidx_len * 4)?,
            copy("naccept", l.naccept, 4)?,
            copy("ple_emb", l.ple_emb, ple_bytes.len())?,
            Job::RecordEvent {
                event: &self.stage_done,
                stream,
            },
        ];
        hip.run_batch(&jobs)?;
        self.stage_recorded = true;
        Ok(())
    }

    fn ple_block(
        &self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        slot: usize,
        ple_ping: usize,
        layer: u32,
        rows: usize,
        res_buf: &str,
        blk_buf: &str,
        inj_buf: &str,
        out_hid: &str,
        combine: bool,
    ) -> anyhow::Result<()> {
        let p = format!("model.language_model.layers.{layer}.ple");
        self.dense_bf16(
            hip,
            stream,
            ctx,
            launcher,
            "ple_emb",
            &format!("{p}.key_proj.weight"),
            "ple_key",
            rows,
            W,
            H,
        )?;
        self.dense_bf16(
            hip,
            stream,
            ctx,
            launcher,
            "ple_emb",
            &format!("{p}.value_proj.weight"),
            "ple_val",
            rows,
            H,
            H,
        )?;
        if combine {
            let g = descriptor(
                "qwen4_ple",
                q4k::PLE_GATE_COMBINE,
                [rows as u32, 1, 1],
                256,
                abi::SIG_FN_PLE_GATE_COMBINE,
                vec![
                    buffer(res_buf),
                    buffer(blk_buf),
                    buffer(inj_buf),
                    buffer("ple_key"),
                    buffer("ple_val"),
                    buffer(&format!("{p}.norm_key.weight")),
                    buffer(&format!("{p}.norm_query.weight")),
                    buffer(&format!("{p}.norm_conv.weight")),
                    buffer(out_hid),
                    buffer("ple_gv"),
                    buffer("ple_xc"),
                ],
            )?;
            self.launch(stream, ctx, launcher, &g)?;
        } else {
            let g = descriptor(
                "qwen4_ple",
                q4k::PLE_GATE_X,
                [rows as u32, 1, 1],
                256,
                abi::SIG_FN_PLE_GATE_X,
                vec![
                    buffer(res_buf),
                    buffer("ple_key"),
                    buffer("ple_val"),
                    buffer(&format!("{p}.norm_key.weight")),
                    buffer(&format!("{p}.norm_query.weight")),
                    buffer(&format!("{p}.norm_conv.weight")),
                    buffer("ple_gv"),
                    buffer("ple_xc"),
                ],
            )?;
            self.launch(stream, ctx, launcher, &g)?;
        }
        let st_in = format!("state.{slot}.ple.conv{ple_ping}");
        let next_ping = 1 - ple_ping;
        let st_out = format!("state.{slot}.ple.conv{next_ping}");
        let xs_buf = if combine { out_hid } else { res_buf };
        let conv = descriptor(
            "qwen4_ple",
            q4k::PLE_CONV,
            q4k::ple_conv_grid(rows as u32),
            256,
            abi::SIG_FN_PLE_CONV,
            vec![
                buffer("ple_xc"),
                buffer("ple_gv"),
                buffer(xs_buf),
                buffer(&format!("{p}.conv1d.weight")),
                buffer("row_seq"),
                buffer("seq_row0"),
                buffer("seq_rows"),
                buffer(&st_in),
                buffer(&st_out),
                buffer("ple_drop"),
                buffer("ple_has_init"),
                scalar(PLE_HIST as i64),
                buffer(out_hid),
                null_buffer("ple"),
            ],
        )?;
        self.launch(stream, ctx, launcher, &conv)?;
        Ok(())
    }

    fn gdn_block(
        &self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        slot: usize,
        layer: u32,
        rows: usize,
        decode: bool,
    ) -> anyhow::Result<()> {
        let prefix = format!("model.language_model.layers.{layer}.linear_attn");
        if self.macaq_iu8 {
            let q = descriptor(
                "dflash_hadi8",
                "dflash_hadi8_act_t256g1",
                [rows as u32, 1, 1],
                256,
                abi::SIG_DFLASH_HADI8_ACT,
                vec![
                    buffer("bi"),
                    buffer("bi_q"),
                    buffer("bi_s"),
                    scalar(H as i64),
                    buffer(&format!("layer.{layer}.had_t_in")),
                ],
            )?;
            self.launch(stream, ctx, launcher, &q)?;
        }
        self.dense_w4a8(
            stream,
            ctx,
            launcher,
            "bi_q",
            "bi_s",
            &format!("layer.{layer}.gdn.in_proj_qkvz.w4"),
            "proj",
            rows,
            CONV + Z,
            H,
        )?;
        self.dense_bf16(
            hip,
            stream,
            ctx,
            launcher,
            "bi",
            &format!("layer.{layer}.gdn.in_proj_ba.w"),
            "ba",
            rows,
            2 * HV,
            H,
        )?;

        let qkvz_stride = CONV + Z;
        let ba_stride = 2 * HV;
        let conv_state = if decode {
            format!("state.{slot}.{layer}.conv")
        } else {
            format!("state.{slot}.{layer}.conv@{}", self.conv_bytes)
        };
        let state = format!("state.{slot}.{layer}.h0");
        let maxq = self.max_verify_rows();

        if decode {
            let fused = descriptor(
                "saber_gdn_fused_update",
                "saber_gdn_fused_update_w4k128v128_ab1",
                [HV as u32, 1, 1],
                256,
                abi::SIG_SABER_GDN_FUSED_UPDATE,
                vec![
                    buffer("proj"),
                    wide(qkvz_stride as i64),
                    buffer(&format!("{prefix}.conv1d.weight")),
                    null_buffer("bias"),
                    buffer(&conv_state),
                    wide((self.conv_slots * CONV) as i64),
                    wide(self.conv_slots as i64),
                    wide(1),
                    scalar(self.conv_slots as i64),
                    buffer("cache_idx"),
                    wide(1),
                    buffer("naccept"),
                    buffer("cu"),
                    scalar(1),
                    scalar(HV as i64),
                    scalar(HK as i64),
                    scalar(maxq as i64),
                    buffer("q"),
                    buffer("k"),
                    buffer("v"),
                    buffer(&format!("ba@{}", HV * 2)),
                    buffer("ba"),
                    wide(ba_stride as i64),
                    buffer(&format!("{prefix}.A_log")),
                    buffer(&format!("{prefix}.dt_bias")),
                    buffer(&state),
                    wide((HV * GHD * GHD) as i64),
                    wide((GHD * GHD) as i64),
                    buffer("core"),
                    buffer("sidx"),
                    wide(maxq as i64),
                    f32_arg(1.0 / (GHD as f32).sqrt()),
                    f32_arg(20.0),
                    buffer("bar"),
                    scalar(HV as i64),
                    scalar(rows as i64),
                ],
            )?;
            self.launch(stream, ctx, launcher, &fused)?;
        } else {
            let prep = descriptor(
                "saber_gdn_conv",
                "saber_gdn_conv_prep_w4_h128_hpb8_ab1",
                [(rows.div_ceil(64) + 1) as u32, (CONV / 1024) as u32, 1],
                256,
                abi::SIG_SABER_GDN_CONV_PREP,
                vec![
                    buffer("proj"),
                    wide(qkvz_stride as i64),
                    buffer(&format!("{prefix}.conv1d.weight")),
                    null_buffer("bias"),
                    buffer(&conv_state),
                    wide((self.conv_slots * CONV) as i64),
                    wide(self.conv_slots as i64),
                    wide(1),
                    buffer("cache_idx"),
                    wide(1),
                    buffer("has_init"),
                    buffer(&format!("ba@{}", HV * 2)),
                    buffer("ba"),
                    wide(ba_stride as i64),
                    buffer(&format!("{prefix}.A_log")),
                    buffer(&format!("{prefix}.dt_bias")),
                    buffer("q"),
                    buffer("k"),
                    buffer("v"),
                    buffer("g"),
                    buffer("beta"),
                    buffer("cu"),
                    scalar(1),
                    scalar(HV as i64),
                    scalar(HK as i64),
                    f32_arg(20.0),
                ],
            )?;
            self.launch(stream, ctx, launcher, &prep)?;
            let solve = descriptor(
                "saber_gdn_kkt_solve",
                occamy::GDN_KKT_SYMBOL,
                [(rows.div_ceil(64) + 1) as u32, HK as u32, 1],
                128,
                abi::SIG_SABER_GDN_KKT,
                vec![
                    buffer("k"),
                    buffer("beta"),
                    buffer("g"),
                    buffer("a"),
                    buffer("cu"),
                    scalar(1),
                    scalar(HV as i64),
                    scalar(HK as i64),
                ],
            )?;
            self.launch(stream, ctx, launcher, &solve)?;
            let next_state = format!("state.{slot}.{layer}.h1");
            let scan = descriptor(
                "flashnext_gdn",
                "fn_gdn_chunk_scan_xg_k128_v128_c64",
                [2, HV as u32, 1],
                256,
                abi::SIG_SABER_GDN_CHUNK_SCAN,
                vec![
                    buffer("q"),
                    buffer("k"),
                    buffer("v"),
                    buffer("a"),
                    buffer("g"),
                    buffer("beta"),
                    buffer(&format!("{state}@{}", self.state_bytes)),
                    buffer("core"),
                    buffer(&next_state),
                    buffer("cu"),
                    scalar(HV as i64),
                    scalar(HK as i64),
                    f32_arg(1.0 / (GHD as f32).sqrt()),
                ],
            )?;
            self.launch(stream, ctx, launcher, &scan)?;
            self.buffers.copy(
                hip,
                stream,
                &state,
                self.state_bytes as u64,
                &next_state,
                0,
                self.state_bytes as u64,
            )?;
        }

        // Sigmoid-gated GDN norm + per-token quant (MACaQ Had32+INT8 or E4M3).
        let norm = if self.macaq_iu8 {
            descriptor(
                "qwen4_hc",
                q4k::GDN_NORM_QUANT_SIG_HADI8,
                [rows as u32, 1, 1],
                256,
                abi::SIG_GDN_NORM_QUANT_HAD,
                vec![
                    buffer("core"),
                    buffer(&format!("proj@{}", CONV * 2)),
                    wide(qkvz_stride as i64),
                    buffer(&format!("{prefix}.norm.weight")),
                    buffer("gated_q"),
                    buffer("gated_s"),
                    scalar(Z as i64),
                    f32_arg(self.config.rms_norm_eps as f32),
                    buffer(&format!("layer.{layer}.had_t_out")),
                ],
            )?
        } else {
            descriptor(
                "qwen4_hc",
                q4k::GDN_NORM_QUANT_SIG,
                [rows as u32, 1, 1],
                256,
                abi::SIG_GDN_NORM_QUANT,
                vec![
                    buffer("core"),
                    buffer(&format!("proj@{}", CONV * 2)),
                    wide(qkvz_stride as i64),
                    buffer(&format!("{prefix}.norm.weight")),
                    buffer("gated_q"),
                    buffer("gated_s"),
                    scalar(Z as i64),
                    f32_arg(self.config.rms_norm_eps as f32),
                ],
            )?
        };
        self.launch(stream, ctx, launcher, &norm)?;
        self.dense_w4a8(
            stream,
            ctx,
            launcher,
            "gated_q",
            "gated_s",
            &format!("{prefix}.out_proj.w4"),
            "mixer",
            rows,
            H,
            Z,
        )?;
        self.collective.reduce(
            stream,
            ctx,
            launcher,
            &self.buffers,
            "mixer",
            "blk",
            rows * H,
        )
    }

    fn sparse_qsa_band(&self, end_pos: usize) -> usize {
        if self.force_dense_qsa || (end_pos as u32 <= fn19::DENSE_MAX_POS + 1) {
            0
        } else {
            end_pos.next_power_of_two().max(4096).min(self.max_ctx)
        }
    }

    fn qsa_block(
        &self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        slot: usize,
        layer: u32,
        rows: usize,
        position: usize,
        decode: bool,
        qsa_band: usize,
    ) -> anyhow::Result<()> {
        let prefix = format!("model.language_model.layers.{layer}.self_attn");
        if self.macaq_iu8 {
            let q = descriptor(
                "dflash_hadi8",
                "dflash_hadi8_act_t256g1",
                [rows as u32, 1, 1],
                256,
                abi::SIG_DFLASH_HADI8_ACT,
                vec![
                    buffer("bi"),
                    buffer("bi_q"),
                    buffer("bi_s"),
                    scalar(H as i64),
                    buffer(&format!("layer.{layer}.had_t_in")),
                ],
            )?;
            self.launch(stream, ctx, launcher, &q)?;
        }
        self.dense_w4a8(
            stream,
            ctx,
            launcher,
            "bi_q",
            "bi_s",
            &format!("layer.{layer}.self_attn.qkv.w4"),
            "proj",
            rows,
            QKV,
            H,
        )?;
        let rope = descriptor(
            "flashnext_glue",
            "fn_qk_norm_rope_h256_rot64_mi1_v2",
            [((rows * (NQ + NKV)) as u32).div_ceil(8), 1, 1],
            256,
            abi::SIG_QK_NORM_ROPE,
            vec![
                buffer("proj"),
                buffer(&format!("{prefix}.q_norm.weight")),
                buffer(&format!("{prefix}.k_norm.weight")),
                buffer("cos_sin"),
                buffer("pos3"),
                buffer("q"),
                buffer("k"),
                scalar(rows as i64),
                scalar(NQ as i64),
                scalar(NKV as i64),
                scalar(QKV as i64),
                f32_arg(self.config.rms_norm_eps as f32),
                scalar(11),
                scalar(11),
                scalar(10),
            ],
        )?;
        self.launch(stream, ctx, launcher, &rope)?;

        // QSA indexer projection + query norm/RoPE + compressed K update
        let idx_pref = format!("{prefix}.indexer");
        self.dense_bf16(
            hip,
            stream,
            ctx,
            launcher,
            "bi",
            &format!("{idx_pref}.index_qk_proj.weight"),
            "idx_qk",
            rows,
            IDX_QK,
            H,
        )?;
        let comp_name = format!("state.{slot}.{layer}.comp");
        let iring_name = format!("state.{slot}.{layer}.iring");
        let iring_pos_name = format!("state.{slot}.{layer}.iring_pos");
        let idx_q_comp = descriptor(
            "flashnext_glue",
            "fn_idx_q_compress_h128",
            [rows as u32, 1, 1],
            160,
            abi::SIG_FN_IDX_Q_COMPRESS,
            vec![
                buffer("idx_qk"),
                wide(IDX_QK as i64),
                buffer(&format!("{idx_pref}.q_layernorm.weight")),
                buffer(&format!("{idx_pref}.k_layernorm.weight")),
                buffer("cos_sin"),
                buffer("pos3"),
                buffer("row_seq"),
                buffer("pos1"),
                buffer("seq_row0"),
                buffer("seq_pos0"),
                buffer("ring_row0"),
                buffer(&iring_name),
                buffer(&iring_pos_name),
                scalar(RING_ROWS as i64),
                buffer("block_table"),
                scalar(self.nbs as i64),
                buffer("idx_q"),
                buffer(&comp_name),
                scalar(rows as i64),
                scalar(11),
                scalar(10),
            ],
        )?;
        self.launch(stream, ctx, launcher, &idx_q_comp)?;

        // Append paged KV + raw indexer key ring
        let kv_name = format!("state.{slot}.{layer}.kv");
        let block_elements = NKV * 16 * 2 * HD;
        let append = descriptor(
            "flashnext_glue",
            occamy::KV_APPEND_SYMBOL,
            [rows as u32, NKV as u32, 1],
            128,
            abi::SIG_FN_KV_APPEND_RING,
            vec![
                buffer("k"),
                wide((NKV * HD) as i64),
                buffer(&format!("proj@{}", (Q + KV) * 2)),
                wide(QKV as i64),
                buffer(&kv_name),
                buffer("slots"),
                wide(block_elements as i64),
                wide((2 * HD) as i64),
                wide(block_elements as i64),
                buffer(&format!("idx_qk@{}", IDX_H * IDX_D * 2)),
                wide(IDX_QK as i64),
                buffer(&iring_name),
                buffer(&iring_pos_name),
                buffer("ring_slots"),
                buffer("pos3"),
                scalar(rows as i64),
            ],
        )?;
        self.launch(stream, ctx, launcher, &append)?;

        let end_pos = position + rows;
        let use_sparse = if decode {
            qsa_band > 0
        } else {
            !self.force_dense_qsa && (end_pos as u32 > fn19::DENSE_MAX_POS + 1)
        };
        let band_end = if decode && qsa_band > 0 {
            qsa_band
        } else {
            end_pos
        };
        let rules = SaberRules::occamy().map_err(|e| anyhow::anyhow!(e))?;
        let splits = if decode {
            if use_sparse {
                16u32
            } else {
                64.min((self.max_ctx as u32).div_ceil(16)).max(1)
            }
        } else {
            0
        };
        let shape = AttnShape {
            num_seqs: 1,
            q_len: rows as u32,
            live_rows: rows as u32,
            q_heads: NQ as u32,
            kv_heads: NKV as u32,
            head_dim: HD as u32,
            block_size: 16,
            max_blocks: self.nbs as u32,
            max_ctx: if decode {
                self.max_ctx as u32
            } else {
                end_pos as u32
            },
            splits,
            kv_dtype: KvDtype::Bf16,
            kv_block_stride: block_elements as i64,
            kv_head_stride: (16 * 2 * HD) as i64,
            scale_bits: (1.0f32 / 16.0).to_bits(),
            has_descales: false,
            ragged_rows: 0,
        };

        if !use_sparse {
            let op = if decode {
                Op::AttnDecode
            } else {
                Op::AttnPrefill { fp8_mode: 0 }
            };
            let attn = resolve(op, Shape::Attn(shape), &rules).map_err(|e| anyhow::anyhow!(e))?;
            let rebound = self.rebind_attention(attn, &kv_name, "q", "core", "seqused")?;
            self.launch(stream, ctx, launcher, &rebound)?;
            if decode {
                let combine = saber_kernels::saber::attn_decode_combine(shape, &rules)
                    .map_err(|e| anyhow::anyhow!(e))?;
                let rebound = self.rebind_attention(combine, &kv_name, "q", "core", "seqused")?;
                self.launch(stream, ctx, launcher, &rebound)?;
            }
        } else {
            // Sparse QSA selection (exact top-512 groups of 4 tokens + open tail).
            // Decode/verify (rows <= 8) uses Flash-Next's FN128 register-resident top-512 and
            // rank-based union (`flashnext_qsa128`, byte-identical to `flashnext_qsa`).
            // Prefill supports arbitrary chunk rows via `SEL_ROWS` (256) score/topk slicing and
            // multi-CTA `[ncta, NKV, 1]` `q4_qsa_attn_prefill_h256_gqa8_bf16kv_bq32`.
            let max_p = (band_end - 1) as u32;
            let sstride = fn19::score_stride(max_p) as usize;
            let wstride = fn19::who_stride(max_p) as usize;
            let r_cta = if decode { rows } else { 32 };
            let ncta = rows.div_ceil(r_cta);
            let kstride = fn19::key_stride(band_end as u32, r_cta as u32) as usize;
            let vis_max = fn19::visible(max_p).max(1);
            let use_sel128 = decode && rows <= s128::MAX_ROWS as usize;
            let (topk_plugin, topk_sym, topk_thr) = if use_sel128 {
                match s128::topk_cell(sstride as u64) {
                    Some((sym, nt)) => ("flashnext_qsa128", sym, nt),
                    None => ("flashnext_qsa", fn19::TOPK_SYMBOL, 256),
                }
            } else {
                ("flashnext_qsa", fn19::TOPK_SYMBOL, 256)
            };
            let (union_plugin, union_sym, union_thr) = if use_sel128 {
                ("flashnext_qsa128", s128::UNION_SYMBOL, s128::UNION_THREADS)
            } else {
                ("flashnext_qsa", fn19::UNION_SYMBOL, 256)
            };
            let sel_slice = fn19::SEL_ROWS as usize;
            let mut r0 = 0usize;
            while r0 < rows {
                let srows = (rows - r0).min(sel_slice);
                let rt = srows.min(fn19::SCORE_TILE_ROWS as usize);
                let iq_buf = if r0 == 0 {
                    "idx_q".to_string()
                } else {
                    format!("idx_q@{}", r0 * IDX_H * IDX_D * 2)
                };
                let pos_buf = if r0 == 0 {
                    "pos1".to_string()
                } else {
                    format!("pos1@{}", r0 * 8)
                };
                let sel_buf = if r0 == 0 {
                    "qsa_sel".to_string()
                } else {
                    format!("qsa_sel@{}", r0 * fn19::TOPK as usize * 4)
                };
                let score = descriptor(
                    "flashnext_qsa",
                    fn19::SCORE_SYMBOL,
                    [
                        vis_max.div_ceil(fn19::SCORE_TILE_GROUPS),
                        (srows as u32).div_ceil(rt as u32),
                        1,
                    ],
                    256,
                    abi::SIG_FN_QSA_SCORE,
                    vec![
                        buffer(&iq_buf),
                        buffer(&comp_name),
                        buffer("block_table"),
                        scalar(self.nbs as i64),
                        buffer(&pos_buf),
                        buffer("qsa_scores"),
                        wide(sstride as i64),
                        scalar(srows as i64),
                        scalar(srows as i64),
                        scalar(rt as i64),
                    ],
                )?;
                self.launch(stream, ctx, launcher, &score)?;
                let topk = descriptor(
                    topk_plugin,
                    topk_sym,
                    [srows as u32, 1, 1],
                    topk_thr,
                    abi::SIG_FN_QSA_TOPK,
                    vec![
                        buffer("qsa_scores"),
                        wide(sstride as i64),
                        buffer(&pos_buf),
                        buffer(&sel_buf),
                        scalar(srows as i64),
                    ],
                )?;
                self.launch(stream, ctx, launcher, &topk)?;
                r0 += srows;
            }
            let uni = descriptor(
                union_plugin,
                union_sym,
                [ncta as u32, 1, 1],
                union_thr,
                abi::SIG_FN_QSA_UNION,
                vec![
                    buffer("qsa_sel"),
                    buffer("pos1"),
                    scalar(rows as i64),
                    scalar(r_cta as i64),
                    scalar(ncta as i64),
                    buffer("block_table"),
                    scalar(self.nbs as i64),
                    buffer("qsa_who"),
                    wide(wstride as i64),
                    buffer("qsa_kslot"),
                    buffer("qsa_kmask"),
                    buffer("qsa_kbits"),
                    buffer("qsa_nkeys"),
                    wide(kstride as i64),
                ],
            )?;
            self.launch(stream, ctx, launcher, &uni)?;

            // Build SABERArgs + UnionKeys LaunchDescriptor by extending Saber's dense attention descriptor.
            let op = if decode {
                Op::AttnDecode
            } else {
                Op::AttnPrefill { fp8_mode: 0 }
            };
            let base = resolve(op, Shape::Attn(shape), &rules).map_err(|e| anyhow::anyhow!(e))?;
            let sparse_seqused = if decode { "qsa_nkeys" } else { "seqused" };
            let mut sparse_d =
                self.rebind_attention(base, &kv_name, "q", "core", sparse_seqused)?;
            let (qa_off, sig) = if decode {
                let (offs, bytes) = abi::pack(abi::SIG_FN_QSA_ATTN_DECODE);
                sparse_d.plugin = "qwen4_qsa_attn".into();
                sparse_d.kernel = q4k::QSA_ATTN_DECODE_NW4.into();
                sparse_d.op = q4k::QSA_ATTN_DECODE_NW4.into();
                sparse_d.block = [128, 1, 1];
                sparse_d.kernarg_bytes = bytes;
                (offs[2].0, abi::SIG_FN_QSA_ATTN_DECODE)
            } else {
                let (offs, bytes) = abi::pack(abi::SIG_FN_QSA_ATTN_PREFILL);
                sparse_d.plugin = "qwen4_qsa_attn".into();
                sparse_d.kernel = q4k::QSA_ATTN_PREFILL_BQ32.into();
                sparse_d.op = q4k::QSA_ATTN_PREFILL_BQ32.into();
                sparse_d.grid = [ncta as u32, NKV as u32, 1];
                sparse_d.block = [768, 1, 1];
                sparse_d.kernarg_bytes = bytes;
                (offs[1].0, abi::SIG_FN_QSA_ATTN_PREFILL)
            };
            let _ = sig;
            sparse_d.args.extend([
                Slot {
                    name: "qa.kslot".into(),
                    offset: qa_off,
                    size: 8,
                    value: buffer("qsa_kslot"),
                },
                Slot {
                    name: "qa.kbits".into(),
                    offset: qa_off + 8,
                    size: 8,
                    value: buffer("qsa_kbits"),
                },
                Slot {
                    name: "qa.nkeys".into(),
                    offset: qa_off + 16,
                    size: 8,
                    value: buffer("qsa_nkeys"),
                },
                Slot {
                    name: "qa.kstride".into(),
                    offset: qa_off + 24,
                    size: 8,
                    value: wide(kstride as i64),
                },
            ]);
            self.launch(stream, ctx, launcher, &sparse_d)?;
            if decode {
                let combine = saber_kernels::saber::attn_decode_combine(shape, &rules)
                    .map_err(|e| anyhow::anyhow!(e))?;
                let rebound = self.rebind_attention(combine, &kv_name, "q", "core", "qsa_nkeys")?;
                self.launch(stream, ctx, launcher, &rebound)?;
            }
        }

        let gate = if self.macaq_iu8 {
            descriptor(
                "attn_glue_hadi8",
                "attn_gate_quant_hadi8_t256_tiled1",
                [rows as u32, 1, 1],
                256,
                abi::SIG_ATTN_GATE_QUANT_HAD,
                vec![
                    buffer("core"),
                    buffer("proj"),
                    buffer("gated_q"),
                    buffer("gated_s"),
                    scalar((NQ * HD) as i64),
                    scalar(HD as i64),
                    scalar(QKV as i64),
                    buffer(&format!("layer.{layer}.had_t_o")),
                ],
            )?
        } else {
            descriptor(
                "attn_glue",
                "attn_gate_quant_t256_tiled0",
                [rows as u32, 1, 1],
                256,
                abi::SIG_ATTN_GATE_QUANT,
                vec![
                    buffer("core"),
                    buffer("proj"),
                    buffer("gated_q"),
                    buffer("gated_s"),
                    scalar((NQ * HD) as i64),
                    scalar(HD as i64),
                    scalar(QKV as i64),
                ],
            )?
        };
        self.launch(stream, ctx, launcher, &gate)?;
        self.dense_w4a8(
            stream,
            ctx,
            launcher,
            "gated_q",
            "gated_s",
            &format!("{prefix}.o_proj.w4"),
            "mixer",
            rows,
            H,
            NQ * HD,
        )?;
        self.collective.reduce(
            stream,
            ctx,
            launcher,
            &self.buffers,
            "mixer",
            "blk",
            rows * H,
        )
    }

    fn rebind_attention(
        &self,
        mut d: LaunchDescriptor,
        kv_name: &str,
        q_name: &str,
        out_name: &str,
        seqused_name: &str,
    ) -> anyhow::Result<LaunchDescriptor> {
        let mut repl = BTreeMap::new();
        repl.insert("q", q_name);
        repl.insert("kv", kv_name);
        repl.insert("kv_cache", kv_name);
        repl.insert("o", out_name);
        repl.insert("out", out_name);
        repl.insert("block_table", "block_table");
        repl.insert("seqused_k", seqused_name);
        repl.insert("partial_o", "attn_part_o");
        repl.insert("partial_lse", "attn_part_lse");
        for slot in &mut d.args {
            if let ArgValue::Buffer { buffer } = &mut slot.value {
                if let Some(&dst) = repl.get(buffer.as_str()) {
                    *buffer = dst.to_string();
                }
            }
        }
        Ok(d)
    }

    fn moe_block(
        &self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        layer: u32,
        rows: usize,
    ) -> anyhow::Result<()> {
        let m = format!("model.language_model.layers.{layer}.mlp");
        self.dense_bf16(
            hip,
            stream,
            ctx,
            launcher,
            "bi",
            &format!("{m}.gate.weight"),
            "router",
            rows,
            256,
            H,
        )?;
        self.dense_bf16(
            hip,
            stream,
            ctx,
            launcher,
            "bi",
            &format!("{m}.shared_expert_gate.weight"),
            "shared_gate",
            rows,
            1,
            H,
        )?;
        let (tile_blocks, moe_plugin, gu_sym, dn_sym, gu_ks, dn_ks) =
            moe_dispatch_spec(self.macaq_iu8, rows);
        let (route_sym, combine_sym) = moe_route_combine_symbols(self.moe_topk, self.moe_eq4)?;
        let ml = moe_layout(rows, tile_blocks, self.moe_topk);
        self.buffers
            .fill_range(hip, stream, "row_tok", (ml.row_cap * 4) as u64, 0xff)?;
        for name in ["expert_cnt", "meta", "blk_cnt", "arrive"] {
            self.buffers.fill(hip, stream, name, 0)?;
        }
        let route = descriptor(
            "occamy_moe",
            route_sym,
            occamy::route_grid(rows as u32),
            256,
            abi::SIG_MOE_ROUTE,
            vec![
                buffer("router"),
                scalar(rows as i64),
                scalar((self.rank as usize * LOCAL_EXPERTS) as i64),
                scalar(LOCAL_EXPERTS as i64),
                scalar(tile_blocks as i64),
                scalar(i64::from(self.rank == 0)),
                buffer("route_ids"),
                buffer("route_weights"),
                buffer("route_pos"),
                buffer("row_tok"),
                buffer("row_route"),
                buffer("tile_expert"),
                buffer("tile_row0"),
                buffer("tile_rows"),
                buffer("expert_cnt"),
                buffer("meta"),
                buffer("blk_cnt"),
                buffer("route_rank"),
                buffer("arrive"),
            ],
        )?;
        self.launch(stream, ctx, launcher, &route)?;

        if self.macaq_iu8 {
            let tok = descriptor(
                "moe_macfn3",
                saber_kernels::moe::MACFN3_TOK_SYMBOL,
                [rows as u32, 1, 1],
                256,
                abi::SIG_MACFN3_TOK,
                vec![
                    buffer("bi"),
                    buffer(&format!("layer.{layer}.moe.had_t_gu")),
                    buffer("bi_q"),
                    buffer("bi_s"),
                    scalar(H as i64),
                ],
            )?;
            self.launch(stream, ctx, launcher, &tok)?;
        }
        let gate_up = descriptor(
            moe_plugin,
            &gu_sym,
            [(2 * INTERMEDIATE / 128) as u32, ml.tile_cap as u32, gu_ks],
            256,
            abi::SIG_MOE_GROUPED,
            vec![
                buffer("bi_q"),
                buffer(&format!("layer.{layer}.xgu")),
                buffer("tile_expert"),
                buffer("tile_row0"),
                buffer("tile_rows"),
                buffer("row_tok"),
                buffer("meta"),
                buffer("bi_s"),
                if gu_ks > 1 {
                    buffer("moe_part")
                } else {
                    null_buffer("moe_part")
                },
                if gu_ks > 1 {
                    buffer("moe_cnt")
                } else {
                    null_buffer("moe_cnt")
                },
                buffer("gu"),
                scalar((2 * INTERMEDIATE) as i64),
                scalar(H as i64),
                scalar(ml.row_cap as i64),
            ],
        )?;
        let silu = if self.macaq_iu8 {
            descriptor(
                "moe_macfn3",
                saber_kernels::moe::MACFN3_SILU_SYMBOL,
                [ml.tile_cap as u32, 1, 1],
                64,
                abi::SIG_MACFN3_SILU,
                vec![
                    buffer("gu"),
                    buffer(&format!("layer.{layer}.xdn")),
                    buffer("tile_expert"),
                    buffer("tile_row0"),
                    buffer("tile_rows"),
                    buffer("meta"),
                    buffer("act_q"),
                    buffer("act_s"),
                    null_buffer("vdbg"),
                    scalar(INTERMEDIATE as i64),
                ],
            )?
        } else {
            descriptor(
                "moe_grouped",
                "moe_silu_mul_quant_t256",
                [ml.row_cap as u32, 1, 1],
                256,
                abi::SIG_MOE_SILU,
                vec![
                    buffer("gu"),
                    buffer("act_q"),
                    buffer("act_s"),
                    scalar(INTERMEDIATE as i64),
                    buffer("row_tok"),
                    buffer("meta"),
                ],
            )?
        };
        let down = descriptor(
            moe_plugin,
            &dn_sym,
            [(H / 128) as u32, ml.tile_cap as u32, dn_ks],
            256,
            abi::SIG_MOE_GROUPED,
            vec![
                buffer("act_q"),
                buffer(&format!("layer.{layer}.xdn")),
                buffer("tile_expert"),
                buffer("tile_row0"),
                buffer("tile_rows"),
                buffer("row_tok"),
                buffer("meta"),
                buffer("act_s"),
                if dn_ks > 1 {
                    buffer("moe_part")
                } else {
                    null_buffer("moe_part")
                },
                if dn_ks > 1 {
                    buffer("moe_cnt")
                } else {
                    null_buffer("moe_cnt")
                },
                buffer("y"),
                scalar(H as i64),
                scalar(INTERMEDIATE as i64),
                scalar(ml.row_cap as i64),
            ],
        )?;
        let combine = descriptor(
            "occamy_moe",
            combine_sym,
            [rows as u32, 1, 1],
            256,
            abi::SIG_MOE_COMBINE,
            vec![
                buffer("y"),
                buffer("route_weights"),
                buffer("route_pos"),
                buffer("shared_gate"),
                buffer("meta"),
                buffer("moe"),
                scalar(H as i64),
            ],
        )?;
        for launch in [&gate_up, &silu, &down, &combine] {
            self.launch(stream, ctx, launcher, launch)?;
        }
        self.collective
            .reduce(stream, ctx, launcher, &self.buffers, "moe", "blk", rows * H)
    }

    pub(super) fn set_slot_vision(
        &mut self,
        slot: usize,
        mrope: saber_exec::mrope::MropePositions,
        img_epoch: u64,
    ) {
        self.slots[slot].mrope = Some(mrope);
        self.slots[slot].img_epoch = img_epoch;
    }

    /// Execute one target forward step over `tokens` at `position` (`decode = true` for 1..=8 verify/decode).
    /// When `with_head` is true, also runs `head_rows(0, rows)` inside the same captured HIP Graph
    /// so decode/verify + `lm_head` + `argmax` execute as a single `hipGraphLaunch`.
    pub(super) fn forward_step(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        peer: &mut RankPeer,
        slot: usize,
        tokens: &[u32],
        position: usize,
        decode: bool,
        advance_ple_ctx: bool,
        with_head: bool,
        vision: Option<&super::vision::Qwen4Vision<'_>>,
        quality_traces: Option<&mut Vec<Vec<u8>>>,
    ) -> anyhow::Result<()> {
        let ple_bytes = self.gather_ple_bytes(peer, slot, tokens, advance_ple_ctx)?;
        self.forward_step_inner(
            hip,
            stream,
            ctx,
            launcher,
            slot,
            tokens,
            &ple_bytes,
            position,
            decode,
            with_head,
            false,
            vision,
            quality_traces,
        )
    }

    /// Execute one prefill chunk, optionally skipping DFlash2 tap copies & KV ingestion when
    /// the entire chunk lies strictly earlier than DFlash2's sliding window before the next
    /// capture cut or prompt end (100% bit-exact because the ring overwrites those slots).
    pub(super) fn forward_prefill_step(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        peer: &mut RankPeer,
        slot: usize,
        tokens: &[u32],
        position: usize,
        skip_dflash: bool,
        vision: Option<&super::vision::Qwen4Vision<'_>>,
        quality_traces: Option<&mut Vec<Vec<u8>>>,
    ) -> anyhow::Result<()> {
        let ple_bytes = self.gather_ple_bytes(peer, slot, tokens, true)?;
        self.forward_step_inner(
            hip,
            stream,
            ctx,
            launcher,
            slot,
            tokens,
            &ple_bytes,
            position,
            false,
            false,
            skip_dflash,
            vision,
            quality_traces,
        )
    }

    pub(super) fn forward_step_with_ple(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        slot: usize,
        tokens: &[u32],
        ple_bytes: &[u8],
        position: usize,
        decode: bool,
        with_head: bool,
        vision: Option<&super::vision::Qwen4Vision<'_>>,
        quality_traces: Option<&mut Vec<Vec<u8>>>,
    ) -> anyhow::Result<()> {
        self.forward_step_inner(
            hip,
            stream,
            ctx,
            launcher,
            slot,
            tokens,
            ple_bytes,
            position,
            decode,
            with_head,
            false,
            vision,
            quality_traces,
        )
    }

    fn forward_step_inner(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        slot: usize,
        tokens: &[u32],
        ple_bytes: &[u8],
        position: usize,
        decode: bool,
        with_head: bool,
        skip_dflash: bool,
        vision: Option<&super::vision::Qwen4Vision<'_>>,
        mut quality_traces: Option<&mut Vec<Vec<u8>>>,
    ) -> anyhow::Result<()> {
        let rows = tokens.len();
        ensure!(
            rows > 0 && rows <= self.max_rows,
            "invalid step rows {rows}"
        );
        if !decode {
            self.slots[slot].gdn_naccept = 1;
        }
        self.stage_step(hip, stream, slot, tokens, ple_bytes, position, decode)?;

        let ple_ping = self.slots[slot].ple_ping;
        let tap_layers: Vec<u32> = if skip_dflash {
            Vec::new()
        } else {
            self.dflash2
                .as_ref()
                .map(|d| d.config.target_layer_ids.clone())
                .unwrap_or_default()
        };
        let qsa_band = if decode {
            self.sparse_qsa_band(position + rows)
        } else {
            0
        };

        let use_graph = decode && with_head && quality_traces.is_none() && self.capture_decode;
        if use_graph {
            let warm_key = (rows, qsa_band);
            if !self.warmed_decode.contains(&warm_key) {
                self.forward_body(
                    hip,
                    stream,
                    ctx,
                    launcher,
                    slot,
                    ple_ping,
                    rows,
                    position,
                    true,
                    qsa_band,
                    true,
                    &tap_layers,
                    None,
                    None,
                )?;
                self.warmed_decode.insert(warm_key);
            } else {
                let graph_key = (slot, rows, ple_ping, qsa_band);
                if !self.decode_graphs.contains_key(&graph_key) {
                    hip.sync_stream(stream)?;
                    hip.begin_capture(stream, StreamCaptureMode::ThreadLocal)?;
                    let body_res = self.forward_body(
                        hip,
                        stream,
                        ctx,
                        launcher,
                        slot,
                        ple_ping,
                        rows,
                        position,
                        true,
                        qsa_band,
                        true,
                        &tap_layers,
                        None,
                        None,
                    );
                    let graph = match hip.end_capture(stream) {
                        Ok(g) => g,
                        Err(cap_err) => {
                            body_res?;
                            return Err(cap_err.into());
                        }
                    };
                    body_res?;
                    let exec = hip.instantiate(&graph)?;
                    self.decode_graphs.insert(graph_key, exec);
                }
                let exec = self
                    .decode_graphs
                    .get(&graph_key)
                    .context("captured qwen4 decode graph missing")?;
                hip.graph_launch(exec, stream)?;
            }
        } else {
            self.forward_body(
                hip,
                stream,
                ctx,
                launcher,
                slot,
                ple_ping,
                rows,
                position,
                decode,
                qsa_band,
                with_head,
                &tap_layers,
                vision,
                quality_traces.as_deref_mut(),
            )?;
        }

        // Advance host-side PLE state once per executed step (graph capture itself does not run).
        self.slots[slot].ple_ping = 1 - ple_ping;
        self.slots[slot].ple_has_init = true;
        self.slots[slot].ple_drop = 0;

        // Ingest target taps into DFlash2 during prefill (verify ingestion is done only for accepted rows).
        if !decode {
            if let Some(df) = self.dflash2.as_mut() {
                if skip_dflash {
                    df.advance_context_only(slot, position, rows);
                } else {
                    let n_taps = tap_layers.len();
                    let tap_ptrs: Vec<&DevicePtr> = (0..n_taps)
                        .map(|t| self.buffers.get(&format!("tap.{t}")))
                        .collect::<anyhow::Result<_>>()?;
                    df.ingest_context(hip, stream, ctx, launcher, slot, position, rows, &tap_ptrs)?;
                }
            }
        }
        Ok(())
    }

    fn forward_body(
        &self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        slot: usize,
        ple_ping: usize,
        rows: usize,
        position: usize,
        decode: bool,
        qsa_band: usize,
        with_head: bool,
        tap_layers: &[u32],
        vision: Option<&super::vision::Qwen4Vision<'_>>,
        mut quality_traces: Option<&mut Vec<Vec<u8>>>,
    ) -> anyhow::Result<()> {
        self.embed_tokens_body(stream, ctx, launcher, rows, "emb")?;
        if !decode {
            if let Some(mrope) = &self.slots[slot].mrope {
                let runs = mrope.scatter_runs(position as u32, rows as u32);
                if !runs.is_empty() {
                    let vis = vision.context("qwen4 vision tower missing for image prompt")?;
                    let emb_ptr = self.buffers.get("emb")?;
                    vis.scatter(hip, stream, self.slots[slot].img_epoch, &runs, emb_ptr)?;
                }
            }
        }

        // Ping-pong hid0 / hid1 and hc_inj0 / hc_inj1.
        let mut cur_hid = "hid0";
        let mut alt_hid = "hid1";
        let mut cur_inj = "hc_inj0";
        let mut alt_inj = "hc_inj1";
        let mut pending_combine = false;

        for layer in 0..self.config.num_layers() {
            let p = format!("model.language_model.layers.{layer}");

            if self.config.is_ple_layer(layer) {
                self.ple_block(
                    hip,
                    stream,
                    ctx,
                    launcher,
                    slot,
                    ple_ping,
                    layer,
                    rows,
                    cur_hid,
                    "blk",
                    cur_inj,
                    alt_hid,
                    pending_combine,
                )?;
                std::mem::swap(&mut cur_hid, &mut alt_hid);
                pending_combine = false;
            }

            // Attention HC mix
            let attn_mode = if layer == 0 {
                "expand"
            } else if pending_combine {
                "combine"
            } else {
                "mix"
            };
            let attn_src = if layer == 0 { "emb" } else { cur_hid };
            self.hc_mix(
                stream,
                ctx,
                launcher,
                &format!("{p}.attn_hyper_connection"),
                attn_mode,
                attn_src,
                "blk",
                cur_inj,
                alt_hid,
                alt_inj,
                true,
                rows,
            )?;
            if attn_mode != "mix" {
                std::mem::swap(&mut cur_hid, &mut alt_hid);
            }
            std::mem::swap(&mut cur_inj, &mut alt_inj);

            match self.config.layers[layer as usize] {
                LayerKind::Gdn => {
                    self.gdn_block(hip, stream, ctx, launcher, slot, layer, rows, decode)?;
                }
                LayerKind::Qsa => {
                    self.qsa_block(
                        hip, stream, ctx, launcher, slot, layer, rows, position, decode, qsa_band,
                    )?;
                }
            }

            // MLP HC mix (fuses attention residual combine into mlp_hc!)
            self.hc_mix(
                stream,
                ctx,
                launcher,
                &format!("{p}.mlp_hyper_connection"),
                "combine",
                cur_hid,
                "blk",
                cur_inj,
                alt_hid,
                alt_inj,
                true,
                rows,
            )?;
            std::mem::swap(&mut cur_hid, &mut alt_hid);
            std::mem::swap(&mut cur_inj, &mut alt_inj);

            self.moe_block(hip, stream, ctx, launcher, layer, rows)?;
            pending_combine = true;

            // Materialize layer output if needed for DFlash2 tap (completed 4-stream mean,
            // matching SGLang PR #45142 `hc_contract`) or quality trace.
            let tap_pos = tap_layers.iter().position(|&id| id == layer);
            if tap_pos.is_some() || quality_traces.is_some() {
                let comb = descriptor(
                    "qwen4_hc",
                    q4k::HC_COMBINE,
                    [rows as u32, HC_S as u32, 1],
                    256,
                    abi::SIG_FN_HC_COMBINE,
                    vec![
                        buffer(cur_hid),
                        buffer("blk"),
                        buffer(cur_inj),
                        buffer(alt_hid),
                        scalar(rows as i64),
                    ],
                )?;
                self.launch(stream, ctx, launcher, &comb)?;
                std::mem::swap(&mut cur_hid, &mut alt_hid);
                pending_combine = false;

                if let Some(t_idx) = tap_pos {
                    let mean = descriptor(
                        "qwen4_hc",
                        q4k::HC_STREAM_MEAN,
                        [rows as u32, 1, 1],
                        256,
                        abi::SIG_Q4_HC_STREAM_MEAN,
                        vec![
                            buffer(cur_hid),
                            buffer(&format!("tap.{t_idx}")),
                            scalar(rows as i64),
                        ],
                    )?;
                    self.launch(stream, ctx, launcher, &mean)?;
                }
                if let Some(ref mut traces) = quality_traces {
                    hip.sync_stream(stream)?;
                    let full = self.buffers.download(hip, stream, cur_hid, rows * W * 2)?;
                    traces.push(full[(rows - 1) * W * 2..rows * W * 2].to_vec());
                }
            }
        }

        // Final hyper_connection_mixer
        let final_mode = if pending_combine { "final" } else { "mix" };
        if final_mode == "final" {
            self.hc_mix(
                stream,
                ctx,
                launcher,
                "model.language_model.hyper_connection_mixer",
                "final",
                cur_hid,
                "blk",
                cur_inj,
                alt_hid,
                alt_inj,
                self.lm_head_w4,
                rows,
            )?;
        } else {
            self.buffers
                .fill_range(hip, stream, "blk", (rows * H * 2) as u64, 0)?;
            self.hc_mix(
                stream,
                ctx,
                launcher,
                "model.language_model.hyper_connection_mixer",
                "final",
                cur_hid,
                "blk",
                cur_inj,
                alt_hid,
                alt_inj,
                self.lm_head_w4,
                rows,
            )?;
        }

        if with_head {
            self.head_rows(hip, stream, ctx, launcher, 0, rows)?;
        }
        Ok(())
    }

    fn head_logits_w8(
        &self,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        in_buf: &str,
        stem: &str,
        rows: usize,
        n_cols: usize,
    ) -> anyhow::Result<()> {
        let q = descriptor(
            "dflash_hadi8",
            "dflash_hadi8_act_t256g1",
            [rows as u32, 1, 1],
            256,
            abi::SIG_DFLASH_HADI8_ACT,
            vec![
                buffer(in_buf),
                buffer("df_q"),
                buffer("df_s"),
                scalar(H as i64),
                buffer("had_t_one"),
            ],
        )?;
        self.launch(stream, ctx, launcher, &q)?;
        let tm = rows.div_ceil(16);
        let d = descriptor(
            "macaq_iu8",
            &format!("macaq_iu8_dec_w8_tm{tm}"),
            [(n_cols / 128) as u32, 1, 1],
            256,
            abi::SIG_MACAQ_IU8_DEC,
            vec![
                buffer("df_q"),
                buffer(&format!("{stem}.w")),
                buffer("df_s"),
                buffer(&format!("{stem}.ws")),
                null_buffer("decode_partial"),
                null_buffer("decode_counter"),
                buffer("head_logits"),
                scalar(rows as i64),
                scalar(n_cols as i64),
                scalar(H as i64),
            ],
        )?;
        self.launch(stream, ctx, launcher, &d)
    }

    pub(super) fn head_rows(
        &self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        start_row: usize,
        rows: usize,
    ) -> anyhow::Result<()> {
        let half = self.config.vocab_size as usize / 2;
        if self.lm_head_w4 {
            self.dense_w4a8(
                stream,
                ctx,
                launcher,
                &format!("bi_q@{}", start_row * H),
                &format!("bi_s@{}", start_row * 4),
                "lm_head.w4",
                "head_logits",
                rows,
                half,
                H,
            )?;
        } else if self.lm_head_w8 {
            self.head_logits_w8(
                stream,
                ctx,
                launcher,
                &format!("bi@{}", start_row * H * 2),
                "lm_head.w8",
                rows,
                half,
            )?;
        } else {
            self.dense_bf16(
                hip,
                stream,
                ctx,
                launcher,
                &format!("bi@{}", start_row * H * 2),
                "lm_head.weight",
                "head_logits",
                rows,
                half,
                H,
            )?;
        }
        let argmax = descriptor(
            "head",
            "saber_argmax_bf16",
            [rows as u32, 1, 1],
            256,
            abi::SIG_ARGMAX,
            vec![
                buffer("head_logits"),
                buffer("local_pick"),
                scalar(half as i64),
                wide(half as i64),
            ],
        )?;
        self.launch(stream, ctx, launcher, &argmax)
    }

    pub(super) fn pick_greedy_rows(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        peer: &mut RankPeer,
        rows: usize,
    ) -> anyhow::Result<Vec<u32>> {
        let half = self.config.vocab_size / 2;
        let l = self.stage_layout;
        // Stage 1: async pinned D2H of local argmax ids (1 sync instead of 1 + rows).
        hip.run_batch(&[Job::MemcpyPinned {
            dev: self.buffers.get("local_pick")?,
            dev_offset: 0,
            host: &self.step_stage,
            host_offset: l.pick_ids as u64,
            bytes: (rows * 4) as u64,
            kind: MemcpyKind::DeviceToHost,
            stream,
        }])?;
        hip.sync_stream(stream)?;
        let local_ids: Vec<u32> = self.step_stage.as_slice()[l.pick_ids..l.pick_ids + rows * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        // Stage 2: batch all `rows` 2-byte logit reads into a single run_batch + 1 sync.
        let head_buf = self.buffers.get("head_logits")?;
        let mut jobs = Vec::with_capacity(rows);
        for (row, &local) in local_ids.iter().enumerate() {
            let byte_off = (row as u64 * u64::from(half) + u64::from(local)) * 2;
            jobs.push(Job::MemcpyPinned {
                dev: head_buf,
                dev_offset: byte_off,
                host: &self.step_stage,
                host_offset: (l.pick_logits + row * 2) as u64,
                bytes: 2,
                kind: MemcpyKind::DeviceToHost,
                stream,
            });
        }
        hip.run_batch(&jobs)?;
        hip.sync_stream(stream)?;
        let logit_slice = &self.step_stage.as_slice()[l.pick_logits..l.pick_logits + rows * 2];
        let mut mine = Vec::with_capacity(rows * 8);
        let mut my_ids = Vec::with_capacity(rows);
        let mut my_bits = Vec::with_capacity(rows);
        for (row, &local) in local_ids.iter().enumerate() {
            let logit = u16::from_le_bytes([logit_slice[row * 2], logit_slice[row * 2 + 1]]);
            let id = local + self.rank * half;
            my_ids.push(id);
            my_bits.push(logit);
            mine.extend_from_slice(&id.to_le_bytes());
            mine.extend_from_slice(&logit.to_le_bytes());
            mine.extend_from_slice(&[0, 0]);
        }
        let theirs = peer.exchange().xchg_bytes("qwen4.pick_rows", &mine)?;
        ensure!(theirs.len() == rows * 8, "peer pick_rows frame");
        let mut out = Vec::with_capacity(rows);
        for (row, frame) in theirs.chunks_exact(8).enumerate() {
            let other_id = u32::from_le_bytes(frame[0..4].try_into().unwrap());
            let other_logit = u16::from_le_bytes([frame[4], frame[5]]);
            let mine_better = bf16_pick_better(my_ids[row], my_bits[row], other_id, other_logit);
            out.push(if mine_better { my_ids[row] } else { other_id });
        }
        Ok(out)
    }

    pub(super) fn download_logits_row(
        &self,
        hip: &HipThread,
        stream: &Stream,
        peer: &mut RankPeer,
        row: usize,
    ) -> anyhow::Result<Vec<f32>> {
        let half = self.config.vocab_size as usize / 2;
        hip.sync_stream(stream)?;
        let mut local = vec![0u8; half * 2];
        hip.memcpy_d2h_at_blocking(
            &mut local,
            self.buffers.get("head_logits")?,
            (row * half * 2) as u64,
            stream,
        )?;
        let other = peer.exchange().xchg_bytes("qwen4.logits", &local)?;
        if self.rank == 0 {
            ensure!(other.len() == local.len(), "peer logits frame");
            let mut full = Vec::with_capacity(self.config.vocab_size as usize);
            for c in local.chunks_exact(2) {
                full.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            for c in other.chunks_exact(2) {
                full.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(full)
        } else {
            Ok(Vec::new())
        }
    }

    /// Run seam-top64 extraction on `rows` rows of `head_logits` and merge across TP2 on rank 0.
    pub(super) fn sample_seam_rows(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        peer: &mut RankPeer,
        rows: usize,
        temp: f32,
        row_penalties: &[Vec<u32>],
    ) -> anyhow::Result<Vec<DeviceRow>> {
        ensure!(rows == row_penalties.len() && rows > 0 && rows <= self.max_verify_rows());
        let half = self.config.vocab_size / 2;
        let base = self.rank * half;
        let pen_stride = row_penalties.iter().map(Vec::len).max().unwrap_or(0);
        let l = self.stage_layout;
        {
            let host = &mut self.step_stage.as_mut_slice()[l.dr_temps..l.dr_temps + rows * 4];
            let tb = temp.to_le_bytes();
            for chunk in host.chunks_exact_mut(4) {
                chunk.copy_from_slice(&tb);
            }
        }
        hip.run_batch(&[Job::MemcpyPinned {
            dev: self.buffers.get("dr_temps")?,
            dev_offset: 0,
            host: &self.step_stage,
            host_offset: l.dr_temps as u64,
            bytes: (rows * 4) as u64,
            kind: MemcpyKind::HostToDevice,
            stream,
        }])?;
        if pen_stride > 0 {
            let mut pen_bytes = Vec::with_capacity(rows * pen_stride * 4);
            for pens in row_penalties {
                for i in 0..pen_stride {
                    let local_col: i32 = match pens.get(i).copied() {
                        Some(id) if id >= base && id < base + half => (id - base) as i32,
                        _ => -1,
                    };
                    pen_bytes.extend_from_slice(&local_col.to_le_bytes());
                }
            }
            self.buffers.upload(hip, stream, "dr_pen_ids", &pen_bytes)?;
        }
        let shape = HeadShape {
            rows: rows as u32,
            cols: half,
            src_stride: i64::from(half),
            vocab: (0, 0),
        };
        let desc = head::resolve(
            HeadOp::DeviceRow {
                penalties: pen_stride as u32,
            },
            shape,
            &self.head_rules,
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut binds = ArgBindings::new(BindingShape::new(0, 0, 0));
        binds.bind("logits", self.buffers.addr("head_logits")?);
        binds.bind("temps", self.buffers.addr("dr_temps")?);
        binds.bind("pen_ids", self.buffers.addr("dr_pen_ids")?);
        binds.bind("top_values", self.buffers.addr("dr_top_values")?);
        binds.bind("top_ids", self.buffers.addr("dr_top_ids")?);
        binds.bind("lse", self.buffers.addr("dr_lse")?);
        binds.bind("pen_values", self.buffers.addr("dr_pen_values")?);
        launcher.dispatch_one(ctx, &desc, &binds, stream)?;

        let k = DEVICE_ROW_K as usize;
        let top_bytes = rows * k * 4;
        let lse_bytes = rows * 8;
        // Batch all 3 D2H seam downloads into ONE async submission + ONE stream sync.
        hip.run_batch(&[
            Job::MemcpyPinned {
                dev: self.buffers.get("dr_top_values")?,
                dev_offset: 0,
                host: &self.step_stage,
                host_offset: l.dr_top_vals as u64,
                bytes: top_bytes as u64,
                kind: MemcpyKind::DeviceToHost,
                stream,
            },
            Job::MemcpyPinned {
                dev: self.buffers.get("dr_top_ids")?,
                dev_offset: 0,
                host: &self.step_stage,
                host_offset: l.dr_top_ids as u64,
                bytes: top_bytes as u64,
                kind: MemcpyKind::DeviceToHost,
                stream,
            },
            Job::MemcpyPinned {
                dev: self.buffers.get("dr_lse")?,
                dev_offset: 0,
                host: &self.step_stage,
                host_offset: l.dr_lse as u64,
                bytes: lse_bytes as u64,
                kind: MemcpyKind::DeviceToHost,
                stream,
            },
        ])?;
        hip.sync_stream(stream)?;
        let pen_vals = if pen_stride > 0 {
            self.buffers
                .download(hip, stream, "dr_pen_values", rows * pen_stride * 4)?
        } else {
            Vec::new()
        };
        let host = self.step_stage.as_slice();
        let vals = &host[l.dr_top_vals..l.dr_top_vals + top_bytes];
        let ids = &host[l.dr_top_ids..l.dr_top_ids + top_bytes];
        let lse = &host[l.dr_lse..l.dr_lse + lse_bytes];
        let mut mine = Vec::with_capacity(rows * (2 * k + 2 + pen_stride) * 4);
        for (row, pens) in row_penalties.iter().enumerate() {
            let p_bytes = if pens.is_empty() {
                &[][..]
            } else {
                &pen_vals[row * pen_stride * 4..(row * pen_stride + pens.len()) * 4]
            };
            mine.extend_from_slice(&encode_seam_frame(
                &vals[row * k * 4..(row + 1) * k * 4],
                &ids[row * k * 4..(row + 1) * k * 4],
                &lse[row * 8..(row + 1) * 8],
                p_bytes,
            ));
        }
        let theirs = peer.exchange().xchg_bytes("qwen4.seam_rows", &mine)?;
        if self.rank != 0 {
            return Ok(Vec::new());
        }
        ensure!(
            theirs.len() == mine.len(),
            "peer seam_rows frame length mismatch"
        );
        let has_temp_lse = temp > 0.0;
        let mut out = Vec::with_capacity(rows);
        let mut off = 0usize;
        for pens in row_penalties {
            let len = (2 * k + 2 + pens.len()) * 4;
            let s0 = decode_seam_shard(&mine[off..off + len], 0, half, k, has_temp_lse, pens)?;
            let s1 = decode_seam_shard(&theirs[off..off + len], half, half, k, has_temp_lse, pens)?;
            let row = merge_shards(&[s0, s1], pens, k, self.config.vocab_size as usize)
                .map_err(|e| anyhow::anyhow!(e))?;
            out.push(row);
            off += len;
        }
        Ok(out)
    }

    fn propose_dflash2_body(
        &self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        slot: usize,
    ) -> anyhow::Result<()> {
        self.embed_tokens_body(stream, ctx, launcher, DFLASH_BLOCK, "emb")?;

        let emb_ptr = self.buffers.get("emb")?;
        let final_h_ptr = self
            .dflash2
            .as_ref()
            .unwrap()
            .forward_block_body(hip, stream, ctx, launcher, slot, emb_ptr)?;

        // Copy final_h [7, H] into target `bi` and run sharded target `lm_head` -> local top-16.
        hip.run_batch(&[Job::MemcpyD2d {
            dst: self.buffers.get("bi")?,
            dst_offset: 0,
            src: final_h_ptr,
            src_offset: 0,
            bytes: (DFLASH_STEPS * H * 2) as u64,
            stream,
        }])?;
        let half = self.config.vocab_size as usize / 2;
        let topk_cols = if let Some(vocab) = &self.df_head_vocab {
            let n_cols = vocab.len();
            self.head_logits_w8(
                stream,
                ctx,
                launcher,
                "bi",
                &self.df_head_stem,
                DFLASH_STEPS,
                n_cols,
            )?;
            n_cols
        } else if self.lm_head_w4 {
            let quant = descriptor(
                "qwen4_dflash",
                "q4_dflash_act_quant_bf16",
                [DFLASH_STEPS as u32, 1, 1],
                256,
                abi::SIG_Q4_DF_ACT_QUANT,
                vec![
                    buffer("bi"),
                    buffer("df_q"),
                    buffer("df_s"),
                    scalar(H as i64),
                ],
            )?;
            self.launch(stream, ctx, launcher, &quant)?;
            self.dense_w4a8(
                stream,
                ctx,
                launcher,
                "df_q",
                "df_s",
                "lm_head.w4",
                "head_logits",
                DFLASH_STEPS,
                half,
                H,
            )?;
            half
        } else if self.lm_head_w8 {
            self.head_logits_w8(
                stream,
                ctx,
                launcher,
                "bi",
                "lm_head.w8",
                DFLASH_STEPS,
                half,
            )?;
            half
        } else {
            self.dense_bf16(
                hip,
                stream,
                ctx,
                launcher,
                "bi",
                "lm_head.weight",
                "head_logits",
                DFLASH_STEPS,
                half,
                H,
            )?;
            half
        };
        let topk = descriptor(
            "dflash_topk",
            "dflash_topk_bf16_k16",
            [DFLASH_STEPS as u32, 1, 1],
            256,
            abi::SIG_DFLASH_TOPK,
            vec![
                buffer("head_logits"),
                buffer("df_top_vals"),
                buffer("df_top_ids"),
                scalar(DFLASH_STEPS as i64),
                scalar(topk_cols as i64),
                scalar(SEL_TOPK as i64),
            ],
        )?;
        self.launch(stream, ctx, launcher, &topk)
    }

    /// Run one DFlash2 proposal round to generate `verify_width - 1` draft token IDs from `anchor`,
    /// returning `(drafts, verify_ple_bytes)` in a single bundled TP2 exchange (eliminating a
    /// separate `qwen4.ple` round-trip before verification).
    ///
    /// `verify_width` must be in `2..=DFLASH_BLOCK`: verifying fewer draft tokens on sampled
    /// requests cuts unique active MoE experts loaded per verify step and halves PLE I/O while
    /// preserving exact target output distribution.
    pub(super) fn propose_dflash2_with_ple(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        peer: &mut RankPeer,
        slot: usize,
        ctx_len: usize,
        anchor: u32,
        verify_width: usize,
        couple: Option<CoupleParams>,
    ) -> anyhow::Result<(Vec<u32>, Vec<u8>)> {
        ensure!(
            (2..=DFLASH_BLOCK).contains(&verify_width),
            "invalid verify_width {verify_width}"
        );
        let n_drafts = verify_width - 1;
        let prof = self.rank == 0 && std::env::var("SABER_QWEN4_PROFILE").as_deref() == Ok("1");
        let tp0 = if prof { Some(Instant::now()) } else { None };
        let mask_id = self
            .dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DFlash2 not loaded"))?
            .config
            .mask_token_id;
        let mut block = [mask_id; DFLASH_BLOCK];
        block[0] = anchor;
        self.stage_tokens_pinned(hip, stream, &block)?;
        self.dflash2
            .as_mut()
            .unwrap()
            .stage_block_pos(hip, stream, ctx_len)?;

        // Overlap the anchor token's 16 PLE row reads with the 2.6 ms DFlash2 GPU pass.
        if self.rank == 0 {
            let anchor_rows = self.ple_hash.ids(self.slots[slot].ple_ctx, &[anchor]);
            if let Some(tier) = self.ple_tier.as_mut() {
                let _ = tier.prefetch(&anchor_rows);
            }
        }

        if self.capture_decode {
            if !self.dflash_warmed {
                self.propose_dflash2_body(hip, stream, ctx, launcher, slot)?;
                self.dflash_warmed = true;
            } else {
                if !self.dflash_graphs.contains_key(&slot) {
                    hip.sync_stream(stream)?;
                    hip.begin_capture(stream, StreamCaptureMode::ThreadLocal)?;
                    let body_res = self.propose_dflash2_body(hip, stream, ctx, launcher, slot);
                    let graph = match hip.end_capture(stream) {
                        Ok(g) => g,
                        Err(cap_err) => {
                            body_res?;
                            return Err(cap_err.into());
                        }
                    };
                    body_res?;
                    let exec = hip.instantiate(&graph)?;
                    self.dflash_graphs.insert(slot, exec);
                }
                let exec = self
                    .dflash_graphs
                    .get(&slot)
                    .context("captured dflash2 proposal graph missing")?;
                hip.graph_launch(exec, stream)?;
            }
        } else {
            self.propose_dflash2_body(hip, stream, ctx, launcher, slot)?;
        }

        let half = self.config.vocab_size as usize / 2;
        let l = self.stage_layout;
        let vals_bytes = DFLASH_STEPS * SEL_TOPK * 4;
        let ids_bytes = DFLASH_STEPS * SEL_TOPK * 8;
        hip.run_batch(&[
            Job::MemcpyPinned {
                dev: self.buffers.get("df_top_vals")?,
                dev_offset: 0,
                host: &self.step_stage,
                host_offset: l.df_top_vals as u64,
                bytes: vals_bytes as u64,
                kind: MemcpyKind::DeviceToHost,
                stream,
            },
            Job::MemcpyPinned {
                dev: self.buffers.get("df_top_ids")?,
                dev_offset: 0,
                host: &self.step_stage,
                host_offset: l.df_top_ids as u64,
                bytes: ids_bytes as u64,
                kind: MemcpyKind::DeviceToHost,
                stream,
            },
        ])?;
        hip.sync_stream(stream)?;
        let df_gpu_us = tp0.map_or(0, |t| t.elapsed().as_micros() as u64);
        let tp1 = if prof { Some(Instant::now()) } else { None };
        let offset_id = (self.rank as usize * half) as i64;
        let host = self.step_stage.as_slice();
        let vals: Vec<f32> = host[l.df_top_vals..l.df_top_vals + vals_bytes]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let ids: Vec<i64> = host[l.df_top_ids..l.df_top_ids + ids_bytes]
            .chunks_exact(8)
            .map(|c| {
                let local = i64::from_le_bytes(c.try_into().unwrap());
                if let Some(vocab) = &self.df_head_vocab {
                    vocab[local as usize]
                } else {
                    local + offset_id
                }
            })
            .collect();

        let mut drafts_r0 = self.dflash2.as_mut().unwrap().select_draft_tokens(
            hip, stream, ctx, launcher, peer, anchor, &vals, &ids, couple, false,
        )?;
        let df_sel_us = tp1.map_or(0, |t| t.elapsed().as_micros() as u64);
        let ple_len = verify_width * H * 2;
        if self.rank == 0 {
            drafts_r0.truncate(n_drafts);
            let tp2 = if prof { Some(Instant::now()) } else { None };
            let mut verify_in = Vec::with_capacity(verify_width);
            verify_in.push(anchor);
            verify_in.extend_from_slice(&drafts_r0);
            let ple_bytes = self.gather_ple_local(slot, &verify_in, false)?;
            let ple_g_us = tp2.map_or(0, |t| t.elapsed().as_micros() as u64);
            let tp3 = if prof { Some(Instant::now()) } else { None };
            let mut bundle = Vec::with_capacity(n_drafts * 4 + ple_len);
            for &t in &drafts_r0 {
                bundle.extend_from_slice(&t.to_le_bytes());
            }
            bundle.extend_from_slice(&ple_bytes);
            let _ = peer.exchange().xchg_bytes("qwen4.df.drafts_ple", &bundle)?;
            if prof {
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n % 64 == 10 {
                    let ple_ipc_us = tp3.map_or(0, |t| t.elapsed().as_micros() as u64);
                    println!(
                        "qwen4-propose-detail ctx={ctx_len} w={verify_width}: df_gpu={:.2}ms df_sel={:.2}ms ple_gather={:.2}ms ple_ipc={:.2}ms",
                        df_gpu_us as f64 / 1000.0,
                        df_sel_us as f64 / 1000.0,
                        ple_g_us as f64 / 1000.0,
                        ple_ipc_us as f64 / 1000.0,
                    );
                }
            }
            Ok((drafts_r0, ple_bytes))
        } else {
            let bundle = peer.exchange().xchg_bytes("qwen4.df.drafts_ple", &[])?;
            ensure!(
                bundle.len() == n_drafts * 4 + ple_len,
                "drafts_ple IPC byte mismatch: {} vs {}",
                bundle.len(),
                n_drafts * 4 + ple_len
            );
            let drafts: Vec<u32> = bundle[..n_drafts * 4]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let ple_bytes = bundle[n_drafts * 4..].to_vec();
            Ok((drafts, ple_bytes))
        }
    }

    /// Commit `accepted` tokens (1..=8) from the last block-8 verify step at `position`:
    /// - Updates `gdn_sidx` & `gdn_naccept` (zero-rollback!)
    /// - Updates `ple_ctx` & `ple_drop` (zero-rollback!)
    /// - Ingests the `accepted` target hidden-state taps into DFlash2's sliding-window KV!
    pub(super) fn commit_verify(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        slot: usize,
        position: usize,
        verified_tokens: &[u32],
        accepted: usize,
    ) -> anyhow::Result<()> {
        let total = verified_tokens.len();
        ensure!(accepted >= 1 && accepted <= total);
        self.slots[slot].gdn_naccept = accepted as i32;
        self.slots[slot].ple_drop = (total - accepted) as i32;
        self.slots[slot]
            .ple_ctx
            .advance(&verified_tokens[..accepted]);

        if let Some(df) = &mut self.dflash2 {
            let n_taps = df.config.target_layer_ids.len();
            let tap_ptrs: Vec<&DevicePtr> = (0..n_taps)
                .map(|t| self.buffers.get(&format!("tap.{t}")))
                .collect::<anyhow::Result<_>>()?;
            df.ingest_context(
                hip, stream, ctx, launcher, slot, position, accepted, &tap_ptrs,
            )?;
        }
        Ok(())
    }

    pub(super) fn reset_slot(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        slot: usize,
    ) -> anyhow::Result<()> {
        for layer in 0..self.config.num_layers() {
            match self.config.layers[layer as usize] {
                LayerKind::Gdn => {
                    self.buffers
                        .fill(hip, stream, &format!("state.{slot}.{layer}.conv"), 0)?;
                    self.buffers
                        .fill(hip, stream, &format!("state.{slot}.{layer}.h0"), 0)?;
                    self.buffers
                        .fill(hip, stream, &format!("state.{slot}.{layer}.h1"), 0)?;
                }
                LayerKind::Qsa => {
                    self.buffers
                        .fill(hip, stream, &format!("state.{slot}.{layer}.kv"), 0)?;
                    self.buffers
                        .fill(hip, stream, &format!("state.{slot}.{layer}.comp"), 0)?;
                    self.buffers
                        .fill(hip, stream, &format!("state.{slot}.{layer}.iring"), 0)?;
                    self.buffers.fill(
                        hip,
                        stream,
                        &format!("state.{slot}.{layer}.iring_pos"),
                        0,
                    )?;
                }
            }
        }
        self.buffers
            .fill(hip, stream, &format!("state.{slot}.ple.conv0"), 0)?;
        self.buffers
            .fill(hip, stream, &format!("state.{slot}.ple.conv1"), 0)?;
        self.buffers.fill(hip, stream, "bar", 0)?;
        self.slots[slot].reset(self.config.eos_token_id);
        if let Some(df) = &mut self.dflash2 {
            df.reset_slot(slot);
        }
        hip.sync_stream(stream)?;
        Ok(())
    }

    fn snapshot_keys(&self, slot: usize, tokens: usize) -> Vec<(String, u64)> {
        let blocks = tokens.div_ceil(16) as u64;
        let kv_bytes = blocks * (NKV * 16 * 2 * HD * 2) as u64;
        let comp_bytes = blocks * (4 * IDX_D * 2) as u64;
        let mut out = Vec::new();
        for layer in 0..self.config.num_layers() {
            match self.config.layers[layer as usize] {
                LayerKind::Gdn => {
                    out.push((format!("{layer}.conv"), (2 * self.conv_bytes) as u64));
                    out.push((
                        format!("{layer}.h0"),
                        ((self.max_verify_rows() + 1) * self.state_bytes) as u64,
                    ));
                }
                LayerKind::Qsa => {
                    out.push((format!("{layer}.kv"), kv_bytes));
                    out.push((format!("{layer}.comp"), comp_bytes));
                    out.push((format!("{layer}.iring"), (RING_ROWS * IDX_D * 2) as u64));
                    out.push((format!("{layer}.iring_pos"), (RING_ROWS * 3 * 8) as u64));
                }
            }
        }
        let ping = self.slots[slot].ple_ping;
        out.push((format!("ple.conv{ping}"), (PLE_HIST * W * 2) as u64));
        out
    }

    pub(super) fn capture_prefix(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        slot: usize,
        tokens: &[u32],
    ) -> anyhow::Result<()> {
        if self.prefix_cache.budget == 0 || tokens.is_empty() {
            return Ok(());
        }
        let layout = self.snapshot_keys(slot, tokens.len());
        let df_bytes: u64 = self.dflash2.as_ref().map_or(0, |df| {
            let ring_b = (df.config.sliding_window as u64) * 2 * 128 * 2;
            u64::from(df.config.num_hidden_layers) * 2 * ring_b
        });
        let total: u64 = layout.iter().map(|(_, b)| *b).sum::<u64>() + df_bytes;
        if !self.prefix_cache.make_room(total) {
            return Ok(());
        }
        let mut entries = Vec::with_capacity(layout.len());
        for (rel, bytes) in layout {
            if bytes == 0 {
                continue;
            }
            let src_name = format!("state.{slot}.{rel}");
            let dst = hip.malloc(bytes)?;
            hip.run_batch(&[Job::MemcpyD2d {
                dst: &dst,
                dst_offset: 0,
                src: self.buffers.get(&src_name)?,
                src_offset: 0,
                bytes,
                stream,
            }])?;
            entries.push((rel, dst));
        }
        let mut df_entries = Vec::new();
        let dflash_ctx_len = if let Some(df) = &self.dflash2 {
            for l in 0..df.config.num_hidden_layers {
                for is_v in [false, true] {
                    let src = df.ring_buf(slot, l, is_v)?;
                    let dst = hip.malloc(src.len())?;
                    hip.run_batch(&[Job::MemcpyD2d {
                        dst: &dst,
                        dst_offset: 0,
                        src,
                        src_offset: 0,
                        bytes: src.len(),
                        stream,
                    }])?;
                    df_entries.push(((l, is_v), dst));
                }
            }
            df.ctx_lens[slot]
        } else {
            0
        };
        hip.sync_stream(stream)?;
        self.prefix_cache.insert(StateSnapshot {
            tokens: tokens.to_vec(),
            ple_ctx: self.slots[slot].ple_ctx,
            ple_ping: self.slots[slot].ple_ping,
            dflash_ctx_len,
            entries,
            df_entries,
            bytes: total,
        });
        Ok(())
    }

    pub(super) fn restore_prefix(
        &mut self,
        hip: &HipThread,
        stream: &Stream,
        slot: usize,
        prompt: &[u32],
    ) -> anyhow::Result<usize> {
        self.slots[slot].mrope = None;
        self.slots[slot].img_epoch = 0;
        let Some(idx) = self.prefix_cache.best_match(prompt) else {
            return Ok(0);
        };
        let snap = &self.prefix_cache.entries[idx];
        let matched = snap.tokens.len();
        for (rel, src) in &snap.entries {
            let dst_name = format!("state.{slot}.{rel}");
            hip.run_batch(&[Job::MemcpyD2d {
                dst: self.buffers.get(&dst_name)?,
                dst_offset: 0,
                src,
                src_offset: 0,
                bytes: src.len(),
                stream,
            }])?;
        }
        self.slots[slot].ple_ctx = snap.ple_ctx;
        self.slots[slot].ple_ping = snap.ple_ping;
        self.slots[slot].ple_has_init = true;
        self.slots[slot].ple_drop = 0;
        self.slots[slot].gdn_naccept = 1;
        if let Some(df) = &mut self.dflash2 {
            for ((l, is_v), src) in &snap.df_entries {
                let dst = df.ring_buf(slot, *l, *is_v)?;
                hip.run_batch(&[Job::MemcpyD2d {
                    dst,
                    dst_offset: 0,
                    src,
                    src_offset: 0,
                    bytes: src.len(),
                    stream,
                }])?;
            }
            df.ctx_lens[slot] = snap.dflash_ctx_len;
        }
        hip.sync_stream(stream)?;
        Ok(matched)
    }
}

pub(super) struct Child(
    Option<std::process::Child>,
    Option<saber_serve::fatal::RankWatch>,
);
impl Drop for Child {
    fn drop(&mut self) {
        if let Some(watch) = self.1.take() {
            watch.disarm();
        }
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

pub(super) fn spawn_rank1(devices: [i32; 2]) -> anyhow::Result<(TcpListener, Child)> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let exe = std::env::current_exe()?;
    let mut raw: Vec<String> = std::env::args().skip(1).collect();
    // Strip any existing --rank / --exchange / --device flags before forwarding
    let mut forwarded = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let a = &raw[i];
        if a == "--rank" || a == "--exchange" || a == "--device" {
            i += 2;
            continue;
        }
        if a.starts_with("--rank=") || a.starts_with("--exchange=") || a.starts_with("--device=") {
            i += 1;
            continue;
        }
        forwarded.push(std::mem::take(&mut raw[i]));
        i += 1;
    }
    forwarded.push("--rank".into());
    forwarded.push("1".into());
    forwarded.push("--exchange".into());
    forwarded.push(addr.to_string());
    forwarded.push("--device".into());
    forwarded.push(devices[1].to_string());
    let child = std::process::Command::new(exe).args(forwarded).spawn()?;
    let watch =
        saber_serve::fatal::RankWatch::start(child.id(), 1, None::<std::process::ChildStderr>);
    Ok((listener, Child(Some(child), Some(watch))))
}

pub(super) fn connect_peer(
    rank: u32,
    devices: [i32; 2],
    exchange: Option<&str>,
) -> anyhow::Result<(RankPeer, Arc<TcpExchange>, Option<Child>)> {
    if rank == 0 {
        let (listener, child) = spawn_rank1(devices)?;
        let x = Arc::new(TcpExchange::accept(&listener, Duration::from_secs(300))?);
        Ok((RankPeer::new(x.clone()), x, Some(child)))
    } else {
        let addr = exchange.ok_or_else(|| anyhow::anyhow!("rank 1 requires --exchange"))?;
        let port: u16 = addr
            .rsplit(':')
            .next()
            .unwrap_or(addr)
            .parse()
            .with_context(|| format!("invalid --exchange port in {addr}"))?;
        let x = Arc::new(TcpExchange::connect(port, Duration::from_secs(300))?);
        Ok((RankPeer::new(x.clone()), x, None))
    }
}

pub(super) fn load_plugins(hip: &HipThread, prebuilt: &Path) -> anyhow::Result<PluginSet> {
    let counters = LoadCounters::new();
    PluginSet::load_dir(hip, prebuilt, &counters).map_err(|e| anyhow::anyhow!("{e}"))
}

fn compare_quality(
    ref_dir: &Path,
    traces: &[Vec<u8>],
    final_hidden: &[u8],
    generated: &[u32],
) -> anyhow::Result<()> {
    let summary_text = std::fs::read_to_string(ref_dir.join("summary.json"))?;
    let summary: serde_json::Value = serde_json::from_str(&summary_text)?;
    let ref_gen: Vec<u32> = summary["generated"]
        .as_array()
        .context("summary.generated")?
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    for (idx, got) in traces.iter().enumerate() {
        let path = ref_dir.join(format!("layer_{idx:02}.bf16"));
        if !path.is_file() {
            continue;
        }
        let want = std::fs::read(&path)?;
        let mut sq = 0.0f64;
        let mut max_abs = 0.0f32;
        for (a, b) in got.chunks_exact(2).zip(want.chunks_exact(2)) {
            let fa = bf16_to_f32(u16::from_le_bytes([a[0], a[1]]));
            let fb = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            let d = (fa - fb).abs();
            max_abs = max_abs.max(d);
            sq += f64::from(d) * f64::from(d);
        }
        let rms = (sq / (got.len() / 2) as f64).sqrt();
        if idx < 4 || idx + 2 >= traces.len() || idx % 10 == 0 {
            println!("qwen4-quality layer {idx:02}: rms={rms:.5} max={max_abs:.5}");
        }
    }
    let want_final = std::fs::read(ref_dir.join("final_hidden.bf16"))?;
    let mut sq = 0.0f64;
    for (a, b) in final_hidden.chunks_exact(2).zip(want_final.chunks_exact(2)) {
        let d = bf16_to_f32(u16::from_le_bytes([a[0], a[1]]))
            - bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        sq += f64::from(d) * f64::from(d);
    }
    let final_rms = (sq / (final_hidden.len() / 2) as f64).sqrt();
    println!(
        "qwen4-quality final_hidden rms={final_rms:.5} generated={generated:?} reference={ref_gen:?}"
    );
    Ok(())
}

pub fn run(hip: &HipThread, args: &ExecArgs) -> anyhow::Result<Vec<u32>> {
    let rank = args.rank.unwrap_or(0);
    let (mut peer, _exchange, _child) = connect_peer(rank, args.devices, args.exchange.as_deref())?;
    let stream = hip.create_stream(StreamFlags::NonBlocking)?;
    let plugins = load_plugins(hip, &args.prebuilt)?;
    let functions = plugins.functions(hip)?;
    let ctx = LaunchCtx::new(hip, &functions);
    let launch_counters = LaunchCounters::new();
    let mut launcher = Launcher::new("qwen4-exec", &launch_counters);
    let mut rt = Qwen4Runtime::load(hip, &stream, args, rank, &mut peer)?;

    ensure!(!args.tokens.is_empty(), "qwen4-exec requires --tokens");
    let t0 = Instant::now();
    let mut traces = if args.quality_reference.is_some() && rank == 0 {
        Some(Vec::new())
    } else {
        None
    };

    // Prefill in chunks of max_rows
    let mut pos = 0usize;
    let total_prompt = args.tokens.len();
    let dflash_window = rt.dflash2.as_ref().map_or(0, |d| d.window());
    while pos < total_prompt {
        let chunk = (total_prompt - pos).min(args.max_rows);
        let is_last = pos + chunk == total_prompt;
        let skip_dflash = dflash_window > 0 && (pos + chunk + dflash_window <= total_prompt);
        rt.forward_prefill_step(
            hip,
            &stream,
            &ctx,
            &mut launcher,
            &mut peer,
            0,
            &args.tokens[pos..pos + chunk],
            pos,
            skip_dflash,
            None,
            if is_last { traces.as_mut() } else { None },
        )?;
        pos += chunk;
    }
    let last_chunk_rows = ((total_prompt - 1) % args.max_rows) + 1;
    if args.eval_lm_head_kl {
        eval_lm_head_kl_report(
            hip,
            &stream,
            &ctx,
            &mut launcher,
            &mut peer,
            &rt,
            last_chunk_rows,
        )?;
        return Ok(Vec::new());
    }
    let final_hidden_bytes = if args.quality_reference.is_some() && rank == 0 {
        hip.sync_stream(&stream)?;
        let all = rt
            .buffers
            .download(hip, &stream, "bi", last_chunk_rows * H * 2)?;
        Some(all[(last_chunk_rows - 1) * H * 2..].to_vec())
    } else {
        None
    };

    rt.head_rows(hip, &stream, &ctx, &mut launcher, last_chunk_rows - 1, 1)?;
    let first = rt.pick_greedy_rows(hip, &stream, &mut peer, 1)?[0];
    hip.sync_stream(&stream)?;
    let prefill_s = t0.elapsed().as_secs_f64();

    let mut generated = vec![first];
    let mut cur_tok = first;
    let t_dec = Instant::now();
    let mut verify_steps = 0usize;

    if rt.dflash2.is_some() {
        let verify_w = std::env::var("SABER_QWEN4_VERIFY_WIDTH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&w| (2..=DFLASH_BLOCK).contains(&w))
            .unwrap_or(DFLASH_BLOCK);
        while generated.len() < args.decode {
            let (drafts, ple_bytes) = rt.propose_dflash2_with_ple(
                hip,
                &stream,
                &ctx,
                &mut launcher,
                &mut peer,
                0,
                pos,
                cur_tok,
                verify_w,
                None,
            )?;
            let mut verify_in = Vec::with_capacity(verify_w);
            verify_in.push(cur_tok);
            verify_in.extend_from_slice(&drafts);

            rt.forward_step_with_ple(
                hip,
                &stream,
                &ctx,
                &mut launcher,
                0,
                &verify_in,
                &ple_bytes,
                pos,
                true,
                true,
                None,
                None,
            )?;
            let target_toks = rt.pick_greedy_rows(hip, &stream, &mut peer, verify_w)?;
            let acc_drafts = accepted_draft_count(&target_toks, &drafts);
            let committed = acc_drafts + 1;
            rt.commit_verify(
                hip,
                &stream,
                &ctx,
                &mut launcher,
                0,
                pos,
                &verify_in,
                committed,
            )?;
            pos += committed;
            verify_steps += 1;

            for &d in &drafts[..acc_drafts] {
                if generated.len() < args.decode {
                    generated.push(d);
                }
            }
            let bonus = target_toks[acc_drafts];
            if generated.len() < args.decode {
                generated.push(bonus);
            }
            cur_tok = bonus;
        }
    } else {
        while generated.len() < args.decode {
            rt.forward_step(
                hip,
                &stream,
                &ctx,
                &mut launcher,
                &mut peer,
                0,
                &[cur_tok],
                pos,
                true,
                true,
                true,
                None,
                None,
            )?;
            rt.slots[0].gdn_naccept = 1;
            cur_tok = rt.pick_greedy_rows(hip, &stream, &mut peer, 1)?[0];
            generated.push(cur_tok);
            pos += 1;
            verify_steps += 1;
        }
    }
    hip.sync_stream(&stream)?;
    let dec_s = t_dec.elapsed().as_secs_f64();

    if rank == 0 {
        let dec_toks = generated.len().saturating_sub(1);
        let al = if verify_steps > 0 {
            dec_toks as f64 / verify_steps as f64
        } else {
            0.0
        };
        println!(
            "qwen4-exec: prompt={total_prompt} ({:.1} tok/s), decode={dec_toks} ({:.1} tok/s, steps={verify_steps}, AL={al:.2}), generated={generated:?}",
            total_prompt as f64 / prefill_s.max(1e-6),
            dec_toks as f64 / dec_s.max(1e-6),
        );
        if let (Some(ref_dir), Some(tr), Some(fh)) =
            (&args.quality_reference, &traces, &final_hidden_bytes)
        {
            compare_quality(ref_dir, tr, fh, &generated)?;
        }
    }
    Ok(generated)
}

fn eval_lm_head_kl_report(
    hip: &HipThread,
    stream: &Stream,
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    peer: &mut RankPeer,
    rt: &Qwen4Runtime,
    last_chunk_rows: usize,
) -> anyhow::Result<()> {
    let half = rt.config.vocab_size as usize / 2;
    let n_eval = last_chunk_rows.min(256);
    let mut kl_fulls = Vec::with_capacity(n_eval);
    let mut kl_top5s = Vec::with_capacity(n_eval);
    let mut top1_hits = 0usize;
    let mut top5_hits = 0usize;
    let mut sq_sum = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut total_elems = 0usize;

    for r in 0..n_eval {
        rt.dense_bf16(
            hip,
            stream,
            ctx,
            launcher,
            &format!("bi@{}", r * H * 2),
            "lm_head.weight",
            "head_logits",
            1,
            half,
            H,
        )?;
        let bf16_logits = rt.download_logits_row(hip, stream, peer, 0)?;

        rt.head_logits_w8(
            stream,
            ctx,
            launcher,
            &format!("bi@{}", r * H * 2),
            "lm_head.w8",
            1,
            half,
        )?;
        let w8_logits = rt.download_logits_row(hip, stream, peer, 0)?;

        if rt.rank == 0 {
            let v = bf16_logits.len();
            let max_p = bf16_logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max) as f64;
            let max_q = w8_logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut sum_p = 0.0f64;
            let mut sum_q = 0.0f64;
            let mut top5_p: [(f32, usize); 5] = [(f32::NEG_INFINITY, 0); 5];
            let mut argmax_q = 0usize;
            let mut best_q = f32::NEG_INFINITY;
            for i in 0..v {
                let lp = bf16_logits[i];
                let lq = w8_logits[i];
                let d = (lp - lq).abs();
                if d > max_abs {
                    max_abs = d;
                }
                sq_sum += f64::from(d) * f64::from(d);
                sum_p += (f64::from(lp) - max_p).exp();
                sum_q += (f64::from(lq) - max_q).exp();
                if lq > best_q {
                    best_q = lq;
                    argmax_q = i;
                }
                if lp > top5_p[4].0 {
                    top5_p[4] = (lp, i);
                    for j in (1..5).rev() {
                        if top5_p[j].0 > top5_p[j - 1].0 {
                            top5_p.swap(j, j - 1);
                        }
                    }
                }
            }
            total_elems += v;
            let lse_p = max_p + sum_p.ln();
            let lse_q = max_q + sum_q.ln();
            let mut kl_full = 0.0f64;
            for i in 0..v {
                let log_p = f64::from(bf16_logits[i]) - lse_p;
                let log_q = f64::from(w8_logits[i]) - lse_q;
                let p = log_p.exp();
                if p > 0.0 {
                    kl_full += p * (log_p - log_q);
                }
            }
            // Renormalized top-5 KL (exact same metric as MACaQ quality gate)
            let p5_max = f64::from(top5_p[0].0);
            let mut p5_sum = 0.0f64;
            let mut q5_max = f64::NEG_INFINITY;
            for &(_, idx) in &top5_p {
                q5_max = q5_max.max(f64::from(w8_logits[idx]));
            }
            let mut q5_sum = 0.0f64;
            for &(lp, idx) in &top5_p {
                p5_sum += (f64::from(lp) - p5_max).exp();
                q5_sum += (f64::from(w8_logits[idx]) - q5_max).exp();
            }
            let p5_lse = p5_max + p5_sum.ln();
            let q5_lse = q5_max + q5_sum.ln();
            let mut kl_top5 = 0.0f64;
            for &(lp, idx) in &top5_p {
                let log_p = f64::from(lp) - p5_lse;
                let log_q = f64::from(w8_logits[idx]) - q5_lse;
                kl_top5 += log_p.exp() * (log_p - log_q);
            }
            kl_fulls.push(kl_full);
            kl_top5s.push(kl_top5);
            if argmax_q == top5_p[0].1 {
                top1_hits += 1;
            }
            if top5_p.iter().any(|&(_, idx)| idx == argmax_q) {
                top5_hits += 1;
            }
        }
    }

    // GPU microbenchmark: 8-row verify lm_head (BF16 vs Hadamard-32 W8A8)
    let bench_rows = last_chunk_rows.min(DFLASH_BLOCK);
    let iters = 50usize;
    for _ in 0..5 {
        rt.dense_bf16(hip, stream, ctx, launcher, "bi", "lm_head.weight", "head_logits", bench_rows, half, H)?;
    }
    hip.sync_stream(stream)?;
    let t_bf = Instant::now();
    for _ in 0..iters {
        rt.dense_bf16(hip, stream, ctx, launcher, "bi", "lm_head.weight", "head_logits", bench_rows, half, H)?;
    }
    hip.sync_stream(stream)?;
    let bf16_ms = t_bf.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    for _ in 0..5 {
        rt.head_logits_w8(stream, ctx, launcher, "bi", "lm_head.w8", bench_rows, half)?;
    }
    hip.sync_stream(stream)?;
    let t_w8 = Instant::now();
    for _ in 0..iters {
        rt.head_logits_w8(stream, ctx, launcher, "bi", "lm_head.w8", bench_rows, half)?;
    }
    hip.sync_stream(stream)?;
    let w8_ms = t_w8.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    if rt.rank == 0 {
        kl_fulls.sort_by(|a, b| a.total_cmp(b));
        kl_top5s.sort_by(|a, b| a.total_cmp(b));
        let mean_full = kl_fulls.iter().sum::<f64>() / n_eval as f64;
        let p50_full = kl_fulls[n_eval / 2];
        let p95_full = kl_fulls[(n_eval * 95) / 100];
        let max_full = *kl_fulls.last().unwrap_or(&0.0);
        let mean_top5 = kl_top5s.iter().sum::<f64>() / n_eval as f64;
        let rmse = (sq_sum / total_elems.max(1) as f64).sqrt();
        println!(
            "qwen4-lm-head-kl (n={n_eval}, V=248320): full_KL mean={mean_full:.6} p50={p50_full:.6} p95={p95_full:.6} max={max_full:.6} | top5_KL mean={mean_top5:.6} | top1={:.2}% ({top1_hits}/{n_eval}) top5={:.2}% ({top5_hits}/{n_eval}) | logit_rmse={rmse:.5} max_abs={max_abs:.4}",
            100.0 * top1_hits as f64 / n_eval as f64,
            100.0 * top5_hits as f64 / n_eval as f64,
        );
        println!(
            "qwen4-lm-head-speed (rows={bench_rows}): bf16={bf16_ms:.3}ms vs w8-hadi8={w8_ms:.3}ms ({:.2}x, saves {:.3}ms/call)",
            bf16_ms / w8_ms.max(1e-6),
            bf16_ms - w8_ms,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_layout_bounds_all_distributions() {
        for topk in [4usize, 8, 16] {
            for rows in [1usize, 8, 16, 64, 256, 1024, 2048, 4096] {
                for tile_blocks in [1usize, 2, 4, 8] {
                    let ml = moe_layout(rows, tile_blocks, topk);
                    let tr = 16 * tile_blocks;
                    let routes = rows * topk;
                    let k = LOCAL_EXPERTS.min(routes);
                    let base = routes / k.max(1);
                    let rem = routes % k.max(1);
                    let mut worst_rows = 0usize;
                    let mut worst_tiles = 0usize;
                    for i in 0..k {
                        let c = base + usize::from(i < rem);
                        let nb = c.div_ceil(16);
                        worst_rows += nb * 16;
                        worst_tiles += c.div_ceil(tr);
                    }
                    worst_rows += rows.div_ceil(16) * 16;
                    worst_tiles += rows.div_ceil(tr);
                    assert!(
                        ml.row_cap >= worst_rows,
                        "topk={topk} rows={rows} G={tile_blocks}: row_cap {} < worst_rows {worst_rows}",
                        ml.row_cap
                    );
                    assert!(
                        ml.tile_cap >= worst_tiles,
                        "topk={topk} rows={rows} G={tile_blocks}: tile_cap {} < worst_tiles {worst_tiles}",
                        ml.tile_cap
                    );
                    let conc_rows = routes.div_ceil(16) * 16 + rows.div_ceil(16) * 16;
                    let conc_tiles = routes.div_ceil(tr) + rows.div_ceil(tr);
                    assert!(ml.row_cap >= conc_rows);
                    assert!(ml.tile_cap >= conc_tiles);
                }
            }
        }
        // Tightness sanity: 4096 rows must stay compact (< 40K rows, not old 524K).
        let ml4k = moe_layout(4096, 4, 8);
        assert!(ml4k.row_cap <= 40_000, "row_cap={}", ml4k.row_cap);
        assert!(ml4k.tile_cap <= 720, "tile_cap={}", ml4k.tile_cap);
    }

    #[test]
    fn moe_dispatch_selects_macfn9_for_prefill_and_preserves_decode() {
        let (tb1, plug1, gu1, dn1, gks1, dks1) = moe_dispatch_spec(true, 1);
        assert_eq!((tb1, plug1, gks1, dks1), (1, "moe_macfn3", 4, 2));
        assert_eq!(gu1, "macfn3_i4_bk128_ks4_tm1_g1_pf");
        assert_eq!(dn1, "macfn3_i4_bk64_ks2_tm1_g0_pf");

        let (tb8, plug8, _, _, gks8, dks8) = moe_dispatch_spec(true, 8);
        assert_eq!((tb8, plug8, gks8, dks8), (1, "moe_macfn3", 1, 1));

        let (tb256, plug256, _, _, _, _) = moe_dispatch_spec(true, 256);
        assert_eq!((tb256, plug256), (2, "moe_macfn3"));

        let (tb2k, plug2k, gu2k, dn2k, _, _) = moe_dispatch_spec(true, 2048);
        assert_eq!((tb2k, plug2k), (4, "moe_macfn9"));
        assert_eq!(gu2k, "macfn9_i4_bk128_ks1_tm4_g1_wc");
        assert_eq!(dn2k, "macfn9_i4_bk64_ks1_tm4_g0_wc");

        // MXFP4 packs keep moe_grouped unchanged.
        let (tb_mx, plug_mx, _, _, _, _) = moe_dispatch_spec(false, 2048);
        assert_eq!((tb_mx, plug_mx), (1, "moe_grouped"));
    }
}
