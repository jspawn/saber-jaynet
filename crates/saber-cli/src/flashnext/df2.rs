//! QW4-DFP-A2 (docs/QW4-DFLASH2.md section 4): the incoai Qwen4 DFlash2 drafter ON THE CARD -- the
//! Qwen4 twin of Inkling's `inkling2_df2.rs` (the same op list: the context store fc -> hidden_norm ->
//! each layer's k / v -> k_norm + rope into a 2,048-row ring; the block = [anchor embedding ; the MASK
//! row x 7] through 5 layers of grouped two-tap convs around a symmetric-window attention and the
//! MLP; the head's top 16, the selector's edge scores, the greedy walk) at Qwen4's geometry: hidden
//! 2,048, 16 q / 2 KV heads (GQA 8), FF 6,144, rope theta 1e7, mask 248,077, five taps (19 / 23 / 27 /
//! 31 / 35, shift 1), selector rank 256 / top 16. Kernels `qw4_df2` (`tools/gen_qw4_df2.py`, generated
//! from `ink_df2.hip`), the iu8 projections on INK50's law (`ink_act_q8_b32_v2` + `qw4_df2_i8_w8` on
//! the pack's w8 records), the 27B selector `dflash_selector_score_r256_k16`.
//!
//! Numerics follow the oracle `tools/capture/qw4/qw4df2_oracle.py --quant iu8` (the gate's reference):
//! fc / q / k / v / o / gate / up / down = W8A8 (iu8); the conv kernel projections, the selector's
//! hidden projection and the CONTEXT k / v (the oracle's `kc` / `vc`) unquantized (bf16 weights, f32
//! activations, `qw4_df2_mv_bf16`); the head = the target checkpoint's bf16 `lm_head` (A2's harness
//! form: one card holds the whole vocabulary; round B uses the served W8 head split across ranks). Two
//! documented deviations from the f32 oracle sit in the 27B selector: the hidden projection is rounded
//! to bf16 and the edge dot to bf16 before the unary is added -> a draft can differ at a near-tie.
//!
//! This round is the drafter alone + gate (b) (`saber qw4-df2gate`): the reference taps
//! (`qw4df2_oracle.py rec --taps-out`) are appended up to every anchor and the card's chain-7 drafts
//! compared with `rec --drafts`; the round's device time is measured on a captured graph (b1).

use anyhow::{ensure, Context};
use saber_exec::loader::{FunctionTable, PluginSet};
use saber_exec::{LoadCounters, RankPeer};
use saber_hip::{
    DevicePtr, Event, EventFlags, HipError, HipThread, ImportedPtr, MallocFlags, PinnedBuf,
    PinnedSlice, PinnedSliceMut, Stream, StreamCaptureMode, StreamFlags,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Qwen4 drafter geometry (checked against the pack's config at load).
pub const D: u64 = 2048;
pub const HQ: u64 = 16;
pub const KVH: u64 = 2;
pub const HD: u64 = 128;
pub const FF: u64 = 6144;
pub const NL: usize = 5;
pub const NTAP: u64 = 5;
pub const CP: u64 = 512;
pub const RANK: u64 = 256;
pub const TOPK: u64 = 16;
pub const BLOCK: u64 = 8;
pub const WINDOW: u64 = 2048;
pub const MASK_ID: u32 = 248_077;
pub const VOCAB: u64 = 248_320;
pub const THETA: f32 = 1e7;
/// The walk's softcap: the drafter has none (`final_logit_softcapping` null); `cap x tanh(s / cap)`
/// at this cap is the identity's order (the walk is an argmax; the oracle's `chain` takes raw scores).
pub const CAP: f32 = 1e6;
/// Context rows a store launch set (the iu8 scratch is sized for it).
pub const APR: u64 = 64;
/// QW4-DFP-B2: the sequences a batched round drafts at once (the serve plane's MAX_SEQS).
pub const MB: u64 = 8;
/// QW4-DFP-B2: the block rows of the widest batched round (the layer scratch is sized for it).
pub const RMAX: u64 = MB * BLOCK;
/// QW4-DFP-B2 / QW4-DF2-P1 / WS-5: the batched round's / append's table bytes: positions [MB] ;
/// slots [MB] ; ptoks [MB][16] ; couple [MB][5] ; anchors [MB] ; append positions [APR] ; append
/// slots [APR] ; compacted append source tap rows [APR] (u32/i32 words).
const BTAB: u64 = 4 * (MB + MB + MB * 16 + MB * 5 + MB + APR + APR + APR);
/// QW4-DF2-P1: captured append graph row buckets (compacted kept rows padded to the smallest bucket).
pub const APPEND_BUCKETS: [u64; 9] = [1, 2, 4, 8, 16, 24, 32, 48, 64];

/// QW4-DF2-P1: smallest captured append bucket `>= kept` (`1..=APR`).
#[must_use]
pub fn append_bucket(kept: u64) -> u64 {
    let k = kept.clamp(1, APR);
    APPEND_BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= k)
        .unwrap_or(APR)
}
/// The plugins the drafter launches.
pub const PLUGINS: [&str; 13] = [
    "qw4_df2",
    "qw4_df2_tp2",
    "ink_i8",
    "ink_draft",
    "dflash_selector",
    "dflash_head",
    "dflash_topk",
    "dflash_gemm",
    "dflash_mlp",
    "flashnext_trunk8p",
    "flashnext_trunk8i",
    "flashnext_trunk8ip",
    "flashnext_trunk8i_b128",
];
/// QW4-DF2 Phase 2 (WS-3 + WS-4): half-vocab / local TP=2 dimensions.
pub const HALF_VOCAB: u64 = VOCAB / 2;
pub const HQ_TP2: u64 = HQ / 2;
pub const KVH_TP2: u64 = KVH / 2;
pub const FF_TP2: u64 = FF / 2;
const IPC_BYTES: u64 = 4 << 20;
#[allow(dead_code)]
const IPC_AR_SLOT_FLOATS: u64 = RMAX * D; // legacy Qwen4 slot size; TP2 uses `RMAX * self.d`
const IPC_CAND_OFF: u64 = 2 << 20; // 2 * RMAX * 16 * 8 = 16 KiB (leaves 2 MiB for 2 AR slots up to D=4096)
const IPC_UNARY_OFF: u64 = IPC_CAND_OFF + 2 * RMAX * TOPK * 8; // 2 * RMAX * 16 * 4 = 8 KiB
const IPC_FLAGS_OFF: u64 = IPC_UNARY_OFF + 32_768; // 128 u32 flags (0..16 AR, 64 top16, 65 ptoks)
const IPC_PTOKS_OFF: u64 = IPC_FLAGS_OFF + 4096; // 2 slots * MB * 16 * 4 = 1,024 B (P2P ptoks)

/// Drafter plugin list for a given drafter `hidden_size` (`2048` = Qwen4, `2560` = Flash-Next).
#[must_use]
pub fn plugins_for_hidden(hidden: u64) -> [&'static str; 13] {
    let mut p = PLUGINS;
    if hidden == 2560 {
        p[0] = "fn_df2";
        p[1] = "fn_df2_tp2";
    }
    p
}

/// Peek a drafter pack/FITQ directory's `hidden_size` before loading HIP plugins.
fn peek_drafter_hidden(pack: &Path) -> u64 {
    if let Some((fp, mdir)) = saber_mem::fitq::resolve_fitq_target(pack) {
        if let Ok(fq) = saber_mem::fitq::FitqFile::open(&fp) {
            if let Some(h) = fq
                .meta
                .pointer("/drafter/source/config/hidden_size")
                .and_then(Value::as_u64)
            {
                return h;
            }
        }
        if let Ok(s) = std::fs::read_to_string(mdir.join("config.json")) {
            if let Ok(v) = serde_json::from_str::<Value>(&s) {
                if let Some(h) = v["hidden_size"].as_u64() {
                    return h;
                }
            }
        }
    }
    if let Ok(m) = manifest(pack) {
        if let Some(h) = m["config"]["hidden_size"].as_u64() {
            return h;
        }
    }
    if let Ok(s) = std::fs::read_to_string(pack.join("config.json")) {
        if let Ok(v) = serde_json::from_str::<Value>(&s) {
            if let Some(h) = v["hidden_size"].as_u64() {
                return h;
            }
        }
    }
    D
}
/// A2b: the int2 screen's candidates a draft row (FN33's K: `dflash_topk_f32_*_k80`).
pub const SCREEN_K: u64 = 80;
/// A2c: the W8 screen's candidates a row (`qw4_df2_gather128`; the rerank's cap).
pub const W8_SCREEN_K: u64 = 128;
/// A2c: the W8 screen's candidates a 64-column block (16: a block can hold the whole true top 16 --
/// the digit tokens of block 0 overflowed FN33's 8 on ~15 % of rows).
pub const W8_KC: u64 = 16;
/// The int2 scorer's padded rows (one WMMA M tile).
const XR: u64 = saber_kernels::fn33::XROWS as u64;

/// `--head`: the drafter head's form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum HeadForm {
    /// A2's control: the bf16 GEMV over the whole vocabulary + `qw4_df2_top16`.
    Bf16,
    /// A2b: FN33's int2 screen (built from the bf16 head at load) -> top 80 -> the EXACT bf16 rerank
    /// (`qw4_df2_rerank16`: each score == the whole-vocab GEMV's bit for bit) -> top 16. A2c: the
    /// screen's recall FAILS (int2 vs exact logits corr 0.85-0.88 = 2-bit / 128-group noise; the true
    /// top 16 sit at int2 ranks into the thousands): kept as the control.
    Int2,
    /// A2c: a W8A8 screen (the head quantized at load by the pack's w8 law, int8 / 32-k bf16 scales;
    /// `ink_act_q8_b32_v2` + `qw4_df2_i8_w8` over the whole vocabulary) -> `qw4_df2_blk8` -> top 80
    /// -> the same exact bf16 rerank -> top 16.
    W8,
}

/// The int2 screen's pack + scratch (A2b).
struct I2 {
    wq: u64,
    s: u64,
    zs: u64,
    xb: u64,
    xs: u64,
    y: u64,
    bmax: u64,
    bidx: u64,
    thresh: u64,
    vals: u64,
    pos: u64,
    cid: u64,
    /// A2c: the W8 screen's head (W8 form; the int2 pack fields are 0 then).
    w8: Option<W>,
}

/// A kernel argument.
#[derive(Debug, Clone, Copy)]
pub enum A {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

/// INK50's wave split for a K (the pack's `iu8` table is checked against it): the largest divisor
/// of K / 128 at or below 16.
pub fn iu8_waves(k: u64) -> u64 {
    let g = (k / 128).max(1);
    (1..=16).rev().find(|d| g % d == 0).unwrap_or(1)
}

fn i(v: u64) -> anyhow::Result<A> {
    Ok(A::I(i32::try_from(v)?))
}

/// One card's HIP state: the stream, the function table, every allocation (kept alive).
pub struct Dev<'h, 'm> {
    pub hip: &'h HipThread,
    pub st: Stream,
    table: FunctionTable<'m>,
    plugin_of: BTreeMap<String, String>,
    mem: Vec<DevicePtr>,
    pub bytes: u64,
    pub launches: u64,
}

impl<'h, 'm> Dev<'h, 'm> {
    pub fn new(hip: &'h HipThread, ps: &'m PluginSet) -> anyhow::Result<Self> {
        let mut plugin_of = BTreeMap::new();
        for p in ps.plugins() {
            for k in &p.manifest.kernel {
                plugin_of.insert(k.name.clone(), p.facts.plugin.clone());
            }
        }
        Ok(Self {
            hip,
            st: hip.create_stream(StreamFlags::NonBlocking)?,
            table: ps.functions(hip)?,
            plugin_of,
            mem: Vec::new(),
            bytes: 0,
            launches: 0,
        })
    }

    pub fn plugin_of(&self, sym: &str) -> Option<&str> {
        self.plugin_of.get(sym).map(String::as_str)
    }

    /// A zeroed device allocation (256-byte aligned by the runtime); its address.
    pub fn alloc(&mut self, bytes: u64) -> anyhow::Result<u64> {
        let p = self.hip.malloc(bytes.max(256))?;
        self.hip.memset(&p, 0, &self.st)?;
        let a = p.addr().as_u64();
        self.bytes += p.len();
        self.mem.push(p);
        Ok(a)
    }

    fn find_opt(&self, addr: u64, len: u64) -> Option<(&DevicePtr, u64)> {
        for d in &self.mem {
            let b = d.addr().as_u64();
            if addr >= b && addr + len <= b + d.len() {
                return Some((d, addr - b));
            }
        }
        None
    }

    fn find(&self, addr: u64, len: u64) -> anyhow::Result<(&DevicePtr, u64)> {
        self.find_opt(addr, len).with_context(|| {
            format!("df2: {addr:#x} (+{len}) in none of the drafter's allocations")
        })
    }

    pub fn write(&self, addr: u64, bytes: &[u8]) -> anyhow::Result<()> {
        let (d, off) = self.find(addr, bytes.len() as u64)?;
        self.hip.memcpy_h2d_at_blocking(d, off, bytes, &self.st)?;
        Ok(())
    }

    /// QW4-DF2-P1: asynchronous H2D from a pinned staging slice onto the drafter's stream.
    pub fn write_async(&self, addr: u64, src: PinnedSlice<'_>) -> anyhow::Result<()> {
        let (d, off) = self.find(addr, src.len() as u64)?;
        self.hip.memcpy_h2d_at(d, off, src, &self.st)?;
        Ok(())
    }

    /// QW4-DF2-P1: asynchronous D2H into a pinned staging slice from the drafter's stream.
    pub fn read_async(&self, addr: u64, dst: PinnedSliceMut<'_>) -> anyhow::Result<()> {
        let (d, off) = self.find(addr, dst.len() as u64)?;
        let da = d.sub_addr(off).context("df2: sub_addr")?;
        self.hip.memcpy_d2h_addr(dst, da, &self.st)?;
        Ok(())
    }

    pub fn read(&self, addr: u64, len: u64) -> anyhow::Result<Vec<u8>> {
        let (d, off) = self.find(addr, len)?;
        let mut v = vec![0u8; usize::try_from(len)?];
        self.hip.memcpy_d2h_at_blocking(&mut v, d, off, &self.st)?;
        Ok(v)
    }

    /// Upload `bytes` into a fresh allocation.
    pub fn upload(&mut self, bytes: &[u8]) -> anyhow::Result<u64> {
        let a = self.alloc(bytes.len() as u64)?;
        self.write(a, bytes)?;
        Ok(a)
    }

    pub fn launch_on(
        &mut self,
        stream: &Stream,
        sym: &str,
        grid: [u64; 3],
        block: u32,
        args: &[A],
    ) -> anyhow::Result<()> {
        let plugin = self
            .plugin_of
            .get(sym)
            .with_context(|| format!("{sym}: in none of {PLUGINS:?}"))?;
        let (f, d) = self.table.get(plugin, sym).context("table")?;
        let exp: Vec<_> = d
            .arg
            .iter()
            .filter(|a| !a.value_kind.starts_with("hidden"))
            .collect();
        ensure!(
            exp.len() == args.len(),
            "{sym}: {} explicit args declared, {} given",
            exp.len(),
            args.len()
        );
        let mut img = vec![0u8; d.kernarg_segment_size as usize];
        for (a, v) in exp.iter().zip(args) {
            let o = a.offset as usize;
            let b: Vec<u8> = match v {
                A::P(x) => x.to_le_bytes().to_vec(),
                A::I(x) => x.to_le_bytes().to_vec(),
                A::L(x) => x.to_le_bytes().to_vec(),
                A::F(x) => x.to_le_bytes().to_vec(),
            };
            ensure!(
                b.len() == a.size as usize && o + b.len() <= img.len(),
                "{sym}: arg {:?} is {} B, given {} B",
                a.name,
                a.size,
                b.len()
            );
            img[o..o + b.len()].copy_from_slice(&b);
        }
        let g = grid.map(|x| u32::try_from(x).expect("grid"));
        self.hip
            .launch(f, g, [block, 1, 1], 0, stream, &mut img)?;
        self.launches += 1;
        Ok(())
    }

    pub fn launch(
        &mut self,
        sym: &str,
        grid: [u64; 3],
        block: u32,
        args: &[A],
    ) -> anyhow::Result<()> {
        let plugin = self
            .plugin_of
            .get(sym)
            .with_context(|| format!("{sym}: in none of {PLUGINS:?}"))?;
        let (f, d) = self.table.get(plugin, sym).context("table")?;
        let exp: Vec<_> = d
            .arg
            .iter()
            .filter(|a| !a.value_kind.starts_with("hidden"))
            .collect();
        ensure!(
            exp.len() == args.len(),
            "{sym}: {} explicit args declared, {} given",
            exp.len(),
            args.len()
        );
        let mut img = vec![0u8; d.kernarg_segment_size as usize];
        for (a, v) in exp.iter().zip(args) {
            let o = a.offset as usize;
            let b: Vec<u8> = match v {
                A::P(x) => x.to_le_bytes().to_vec(),
                A::I(x) => x.to_le_bytes().to_vec(),
                A::L(x) => x.to_le_bytes().to_vec(),
                A::F(x) => x.to_le_bytes().to_vec(),
            };
            ensure!(
                b.len() == a.size as usize && o + b.len() <= img.len(),
                "{sym}: arg {:?} is {} B, given {} B",
                a.name,
                a.size,
                b.len()
            );
            img[o..o + b.len()].copy_from_slice(&b);
        }
        let g = grid.map(|x| u32::try_from(x).expect("grid"));
        self.hip
            .launch(f, g, [block, 1, 1], 0, &self.st, &mut img)?;
        self.launches += 1;
        Ok(())
    }
}

/// A projection weight: bf16 rows `[n, k]` (`sc` 0) or INK14's 8-bit record (int8 codes `[n, k]`
/// at `addr`, bf16 scales `[n, k / 32]` at `sc`) with its iu8 wave split.
#[derive(Debug, Clone, Copy)]
pub struct W {
    pub addr: u64,
    pub sc: u64,
    pub n: u64,
    pub k: u64,
    pub waves: u64,
}

struct Layer {
    ln1: u64,
    ln2: u64,
    qn: u64,
    kn: u64,
    q: W,
    k: W,
    v: W,
    kb: W,
    vb: W,
    o: W,
    gate: W,
    up: W,
    down: W,
    kpa: W,
    kpm: W,
    ba: u64,
    bm: u64,
}

/// QW4-DF2 Phase 2 (WS-3 + WS-4): fine-grained P2P IPC mailbox between rank 0 and rank 1.
struct Df2Ipc {
    _my: DevicePtr,
    _peer: Option<ImportedPtr>,
    my_addr: u64,
    peer_addr: u64,
    ctr: u64,
    rank: u32,
}

impl Df2Ipc {
    fn open(c: &mut Dev<'_, '_>, peer: &RankPeer, rank: u32) -> anyhow::Result<Self> {
        let my = c
            .hip
            .malloc_with_flags(IPC_BYTES, MallocFlags::FineGrained)?;
        c.hip.memset(&my, 0, &c.st)?;
        c.hip.sync_stream(&c.st)?;
        match c.hip.enable_peer_access(peer.peer_rank() as i32) {
            Ok(()) => {}
            Err(e) if e.hip_status() == Some(HipError::PeerAccessAlreadyEnabled) => {}
            Err(e) => return Err(e.into()),
        }
        let my_addr = my.addr().as_u64();
        let (peer_ptr, peer_addr) = if peer.is_in_process() {
            let addr = peer.swap_addr("qw4df2.ipc.addr", my_addr)?;
            (None, addr)
        } else {
            let handle = c.hip.ipc_export(&my)?;
            let theirs = peer.swap_handle("qw4df2.ipc", handle)?;
            let ptr = c.hip.ipc_open(theirs)?;
            let addr = ptr.addr().as_u64();
            (Some(ptr), addr)
        };
        let ctr = c.alloc(512)?;
        c.bytes += my.len();
        Ok(Self {
            _my: my,
            _peer: peer_ptr,
            my_addr,
            peer_addr,
            ctr,
            rank,
        })
    }
}

/// Phase 5: native FITQ packed `{t4, t6}` weight on GPU (`rot_in = 128`, `rot_out = 1`).
#[derive(Debug, Clone, Copy)]
struct TqW {
    streams: u64,   // [N/16, K/16, tb] packed bytes (tb = 128 for t4, 192 for t6)
    s_eff: u64,     // [N] f32 = f16_to_f32(s_row[n]) * (unit / 256.0)
    sig: [u64; 3],  // up to 3 independent sign_in bitmask device pointers (K/8 bytes each)
    split1: u64,    // bank 0 -> bank 1 N split (N for single-bank)
    split2: u64,    // bank 1 -> bank 2 N split (N for 1- or 2-bank)
    is_t6: bool,
    n: u64,
    k: u64,
}

struct Tp2LayerTq {
    qkv: TqW,
    o: TqW,
    gu: TqW,
    down: TqW,
}

struct Tp2Layer {
    qkv: W,  // [1280, 2048] i8 + bf16 scales (merged Q[1024] + K[128] + V[128])
    o: W,    // [2048, 1024] i8 + bf16 scales (row-parallel)
    gu: W,   // [6144, 2048] i8 + bf16 scales (merged gate[3072] + up[3072])
    down: W, // [2048, 3072] i8 + bf16 scales (row-parallel)
    tq: Option<Tp2LayerTq>,
}

struct Tp2State {
    tp: u32,
    body_tp: u32,
    rank: u32,
    hq_loc: u64,
    kvh_loc: u64,
    ff_loc: u64,
    ipc: Option<Df2Ipc>,
    layers: Vec<Tp2Layer>,
    fc_tq: Option<TqW>,
    tq_qa: u64, // max(3 * RMAX * D, APR * NTAP * D) i8 rotated activations
    tq_sx: u64, // 3 * RMAX f32 per-row scales
    tq_sa: u64, // 3 * RMAX i32 per-row code sums
    kv5: W,           // [1280, 2048] bf16 (merged 5-layer local K+V for append)
    kn5: u64,         // [5 * 128] bf16
    kc_all: u64,      // [5][nslots][WINDOW][128] bf16
    vc_all: u64,      // [5][nslots][WINDOW][128] bf16
    lstride_u16: i64, // nslots * WINDOW * HD
    kv5_buf: u64,     // [APR][1280] f32
    qkv_buf: u64,     // [RMAX][1280] f32
    gu_buf: u64,      // [RMAX][6144] f32
    t_part: u64,      // [RMAX][D] f32
    t8_hw: u64,       // borrowed target W8/plain8 lm_head weights (or sliced hot-vocab head)
    t8_hs: u64,       // borrowed target W8/plain8 lm_head scales (or sliced hot-vocab scales)
    t8_hsg: u64,      // WS-7: when non-zero, borrowed `signs.head.in` for FitQ plain8 lm_head
    t8_h_b128: bool,  // WS-7: true = had_128 (`fn_i8r_rot_q8_b128`), false = had_2048
    head_n_loc: u64,  // local vocab rows per rank (HALF_VOCAB or hot_vocab K / 2)
    hot_ids: u64,     // 0 = full vocab, else `[head_n_loc]` u32 global token IDs on GPU
    out_bf16: u64,    // [RMAX][D] bf16
    hq_fp8: u64,      // [RMAX][D] fp8
    hs_fp8: u64,      // [RMAX][D/128] f32
    lg_half: u64,     // [RMAX][HALF_VOCAB] bf16
    cand_s1: u64,     // [RMAX][8 * 16] i64 (split-V top-16 stage 1)
    unary_s1: u64,    // [RMAX][8 * 16] f32
    cand0: u64,       // [RMAX][16] i64
    unary0: u64,      // [RMAX][16] f32
    attn_part_o: u64, // [RMAX * HQ_TP2 * 8][HD] f32 (WMMA split-S partial output, covers B<=4 s=16 & B<=8 s=8)
    attn_part_ml: u64,// [RMAX * HQ_TP2 * 8][2] f32 (WMMA split-S partial max/sum)
}

/// The drafter on one card: weights, the context ring, the fixed buffers.
pub struct Df2 {
    l: Vec<Layer>,
    fc: W,
    hn: u64,
    norm: u64,
    hp: W,
    pcb: u64,
    scb: u64,
    head: W,
    i2: Option<I2>,
    /// QW4-DF2 Phase 2 (WS-3 + WS-4): TP=2 shared-head + fused drafter state (`None` on single-card).
    tp2: Option<Tp2State>,
    /// Runtime drafter geometry (Qwen4 `H=2048` or Flash-Next `H=2560`).
    d: u64,
    hq: u64,
    kvh: u64,
    ff: u64,
    cp: u64,
    vocab: u64,
    mask_id: u32,
    theta: f32,
    tap_layers: Vec<u32>,
    stream_mean: bool,
    /// Local KV heads stored in this rank's rings (`1`/`2` for Qwen4, `4` for Flash-Next TP=2).
    kvh_loc: u64,
    /// Current single-sequence context index (set by `point`).
    cur_ctx: u64,
    /// A2b's layer kernels (`qw4_df2_attn4`, `qw4_df2_mv_ks` for the kernel / selector projections);
    /// false = A2's (`qw4_df2_attn`, `qw4_df2_mv_bf16`), the control.
    pub fast: bool,
    /// QW4-DF2-P2: store context KV rings in bf16 (`qw4_df2_ring_bf16` + `qw4_df2_attn4_bf16`),
    /// halving KV VRAM (10 MiB/slot vs 20 MiB/slot), attention bandwidth, and pcache snapshots.
    pub kv_bf16: bool,
    eps: f32,
    // context ring: per layer K, V [WINDOW][KVH * HD] f32 (the current context's)
    kc: Vec<u64>,
    vc: Vec<u64>,
    /// QW4-DFP-B2: per layer the rings of all `nslots` contexts (context s at + s x `cstride`)
    kc0: Vec<u64>,
    vc0: Vec<u64>,
    cstride: u64,
    nslots: u64,
    /// QW4-DFP-B2: the batched round's / append's tables (`BTAB`)
    pub btab: u64,
    /// Wave 2B: host-staged per-sequence metadata `[MB][8]` u32 (`pos0, ctx_slot, couple[5], 0`)
    /// consumed by `qw4_df2_prep_ahead`.
    pub ahead_meta: u64,
    /// QW4-DF2-P1: resident MASK row `[D]` f32 on card + staged anchor bf16 rows `[MB][D]` bf16
    /// consumed by `qw4_df2_emb_fill` inside the captured round graph.
    pub mask_dev: u64,
    pub anch_bf16: u64,
    /// tap rows staged for a store, [NTAP][APR][D] f32
    pub taps: u64,
    // scratch
    acat: u64,
    ax: u64,
    axn: u64,
    ak: u64,
    av: u64,
    iqa: u64,
    isa: u64,
    /// the block's residual [BLOCK][D] (row 0 = the anchor's embedding, rows 1.. the mask row's)
    pub hres: u64,
    n1: u64,
    ca: u64,
    a: u64,
    q: u64,
    kk: u64,
    vv: u64,
    o: u64,
    t: u64,
    g: u64,
    u: u64,
    out: u64,
    pub lg: u64,
    cand: u64,
    unary: u64,
    hpf: u64,
    hpb: u64,
    pub scores: u64,
    /// [0] = the context store's first position; [1] = the block's anchor position
    pub ppos: u64,
    /// word 0 = the anchor id; the walk's ids in words 1..7, f32 top-1 probabilities in 9..15
    pub ptoks: u64,
    pub mask_row: Vec<u8>,
}

fn manifest(dir: &Path) -> anyhow::Result<Value> {
    Ok(serde_json::from_str(
        &std::fs::read_to_string(dir.join("manifest.json"))
            .with_context(|| format!("{}: no drafter pack manifest", dir.display()))?,
    )?)
}

fn rec_bytes(dir: &Path, man: &Value, name: &str, es: u64) -> anyhow::Result<(Vec<u8>, Vec<u64>)> {
    let r = &man["records"][name];
    let f = r["file"]
        .as_str()
        .with_context(|| format!("pack record {name}"))?;
    let shape: Vec<u64> = r["shape"]
        .as_array()
        .context("shape")?
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    let b = std::fs::read(dir.join(f)).with_context(|| format!("{name}: {f}"))?;
    ensure!(
        b.len() as u64 == shape.iter().product::<u64>() * es,
        "{name}: {} B for shape {shape:?}",
        b.len()
    );
    Ok((b, shape))
}

/// A safetensors tensor's bytes (`rows` = an optional row range of a 2-D tensor).
pub fn st_tensor(ck: &Path, name: &str, rows: Option<(u64, u64)>) -> anyhow::Result<Vec<u8>> {
    let idx: Value = serde_json::from_str(&std::fs::read_to_string(
        ck.join("model.safetensors.index.json"),
    )?)?;
    let file = idx["weight_map"][name]
        .as_str()
        .with_context(|| format!("{name}: not in the checkpoint index"))?;
    let mut f = std::fs::File::open(ck.join(file))?;
    let mut h8 = [0u8; 8];
    f.read_exact(&mut h8)?;
    let hl = u64::from_le_bytes(h8);
    let mut hb = vec![0u8; usize::try_from(hl)?];
    f.read_exact(&mut hb)?;
    let h: Value = serde_json::from_slice(&hb)?;
    let t = &h[name];
    ensure!(
        t["dtype"].as_str() == Some("BF16"),
        "{name}: {:?}",
        t["dtype"]
    );
    let off: Vec<u64> = t["data_offsets"]
        .as_array()
        .context("data_offsets")?
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    let shape: Vec<u64> = t["shape"]
        .as_array()
        .context("shape")?
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    let (mut a, mut n) = (off[0], off[1] - off[0]);
    if let Some((r0, r1)) = rows {
        ensure!(
            shape.len() == 2 && r1 <= shape[0] && r0 < r1,
            "{name}: rows {r0}..{r1}"
        );
        let rb = shape[1] * 2;
        a += r0 * rb;
        n = (r1 - r0) * rb;
    }
    f.seek(SeekFrom::Start(8 + hl + a))?;
    let mut v = vec![0u8; usize::try_from(n)?];
    f.read_exact(&mut v)?;
    Ok(v)
}

/// Embedding rows as f32 bytes (one header parse, one seek a row).
pub fn embed_rows(ck: &Path, ids: &[u32]) -> anyhow::Result<BTreeMap<u32, Vec<u8>>> {
    let name = "model.language_model.embed_tokens.weight";
    let idx: Value = serde_json::from_str(&std::fs::read_to_string(
        ck.join("model.safetensors.index.json"),
    )?)?;
    let file = idx["weight_map"][name]
        .as_str()
        .context("embedding not in the index")?;
    let mut f = std::fs::File::open(ck.join(file))?;
    let mut h8 = [0u8; 8];
    f.read_exact(&mut h8)?;
    let hl = u64::from_le_bytes(h8);
    let mut hb = vec![0u8; usize::try_from(hl)?];
    f.read_exact(&mut hb)?;
    let h: Value = serde_json::from_slice(&hb)?;
    ensure!(h[name]["dtype"].as_str() == Some("BF16"), "embedding dtype");
    ensure!(
        h[name]["shape"] == serde_json::json!([VOCAB, D]),
        "embedding shape {:?}",
        h[name]["shape"]
    );
    let base = 8
        + hl
        + h[name]["data_offsets"][0]
            .as_u64()
            .context("data_offsets")?;
    let mut out = BTreeMap::new();
    let mut b = vec![0u8; (D * 2) as usize];
    for &id in ids {
        if out.contains_key(&id) {
            continue;
        }
        ensure!(u64::from(id) < VOCAB, "token {id}");
        f.seek(SeekFrom::Start(base + u64::from(id) * D * 2))?;
        f.read_exact(&mut b)?;
        let mut o = Vec::with_capacity(b.len() * 2);
        for c in b.chunks_exact(2) {
            o.extend_from_slice(&[0, 0, c[0], c[1]]);
        }
        out.insert(id, o);
    }
    Ok(out)
}

impl Df2 {
    /// Load the `ink2-dflash2/1` pack (iu8 form) + the target checkpoint's bf16 head and MASK row.
    #[allow(clippy::too_many_lines)]
    pub fn load(
        c: &mut Dev<'_, '_>,
        pack: &Path,
        ck: &Path,
        form: HeadForm,
        nslots: u64,
        kv_bf16: bool,
    ) -> anyhow::Result<Self> {
        let man = manifest(pack)?;
        ensure!(
            man["format"].as_str() == Some(super::df2spec::PACK_FORMAT),
            "{}: not an {} pack",
            pack.display(),
            super::df2spec::PACK_FORMAT
        );
        let geo = super::df2spec::parse_manifest(&man)?;
        ensure!(
            geo.hidden == D
                && geo.heads == HQ
                && geo.kv_heads == KVH
                && geo.head_dim == HD
                && geo.ffn == FF
                && geo.layers == NL as u64
                && geo.taps.len() as u64 == NTAP
                && geo.mask_id == u64::from(MASK_ID)
                && geo.selector_rank == RANK
                && geo.selector_top_k == TOPK
                && geo.window == WINDOW
                && (geo.rope_theta - f64::from(THETA)).abs() < 1.0,
            "drafter geometry {geo:?} is not the Qwen4 runtime's"
        );
        let eps = man["config"]["rms_norm_eps"]
            .as_f64()
            .context("rms_norm_eps")? as f32;
        let iu8 = &man["iu8"];
        ensure!(
            iu8["law"]
                .as_str()
                .is_some_and(|l| l.starts_with("ink50-iu8/1")),
            "pack has no iu8 section"
        );
        let bf = |c: &mut Dev<'_, '_>, name: &str| -> anyhow::Result<W> {
            let (b, s) = rec_bytes(pack, &man, name, 2)?;
            ensure!(s.len() == 2, "{name}: {s:?}");
            Ok(W {
                addr: c.upload(&b)?,
                sc: 0,
                n: s[0],
                k: s[1],
                waves: 0,
            })
        };
        let vec_ = |c: &mut Dev<'_, '_>, name: &str| -> anyhow::Result<u64> {
            let (b, _) = rec_bytes(pack, &man, name, 2)?;
            c.upload(&b)
        };
        let w8 = |c: &mut Dev<'_, '_>, name: &str| -> anyhow::Result<W> {
            let (b, s) = rec_bytes(pack, &man, &format!("{name}.w8"), 1)?;
            let (bs, ss) = rec_bytes(pack, &man, &format!("{name}.w8s"), 2)?;
            ensure!(
                s.len() == 2 && ss == vec![s[0], s[1] / 32],
                "{name}: w8 {s:?} / {ss:?}"
            );
            let waves = iu8["records"][name]["waves"]
                .as_u64()
                .with_context(|| format!("{name}: no iu8 wave split"))?;
            ensure!(waves == iu8_waves(s[1]), "{name}: waves {waves}");
            Ok(W {
                addr: c.upload(&b)?,
                sc: c.upload(&bs)?,
                n: s[0],
                k: s[1],
                waves,
            })
        };
        let mut l = Vec::new();
        for li in 0..NL {
            let p = format!("layers.{li}.");
            let g = |s: &str| format!("{p}{s}");
            l.push(Layer {
                ln1: vec_(c, &g("input_layernorm.weight"))?,
                ln2: vec_(c, &g("post_attention_layernorm.weight"))?,
                qn: vec_(c, &g("self_attn.q_norm.weight"))?,
                kn: vec_(c, &g("self_attn.k_norm.weight"))?,
                q: w8(c, &g("self_attn.q_proj.weight"))?,
                k: w8(c, &g("self_attn.k_proj.weight"))?,
                v: w8(c, &g("self_attn.v_proj.weight"))?,
                kb: bf(c, &g("self_attn.k_proj.weight"))?,
                vb: bf(c, &g("self_attn.v_proj.weight"))?,
                o: w8(c, &g("self_attn.o_proj.weight"))?,
                gate: w8(c, &g("mlp.gate_proj.weight"))?,
                up: w8(c, &g("mlp.up_proj.weight"))?,
                down: w8(c, &g("mlp.down_proj.weight"))?,
                kpa: bf(c, &g("attention_conv.kernel_projection.weight"))?,
                kpm: bf(c, &g("mlp_conv.kernel_projection.weight"))?,
                ba: vec_(c, &g("attention_conv.base_kernel"))?,
                bm: vec_(c, &g("mlp_conv.base_kernel"))?,
            });
            ensure!(
                l[li].kpa.n == CP && l[li].q.n == HQ * HD && l[li].k.n == KVH * HD,
                "layer {li} shapes"
            );
        }
        let fc = w8(c, "fc.weight")?;
        ensure!(fc.k == NTAP * D && fc.n == D, "fc {fc:?}");
        let hn = vec_(c, "hidden_norm.weight")?;
        let norm = vec_(c, "norm.weight")?;
        let hp = bf(c, "candidate_selector.hidden_projection.weight")?;
        let pcb = vec_(c, "candidate_selector.predecessor_codebook")?;
        let scb = vec_(c, "candidate_selector.successor_codebook")?;
        let hb = st_tensor(ck, "lm_head.weight", None)?;
        ensure!(hb.len() as u64 == VOCAB * D * 2, "lm_head {} B", hb.len());
        let head = W {
            addr: c.upload(&hb)?,
            sc: 0,
            n: VOCAB,
            k: D,
            waves: 0,
        };
        let i2 = if form == HeadForm::W8 {
            // A2c: the pack's w8 law (build_ink2_dflash2.py `quant_w8`) on every head row: per 32 k
            // the smallest bf16 scale >= amax / 127, code = round-half-even(w / scale) clamped +-127
            let n = (VOCAB * D) as usize;
            let (mut q, mut sv) = (vec![0u8; n], Vec::with_capacity(n / 32 * 2));
            for (blk, qb) in hb.chunks_exact(64).zip(q.chunks_exact_mut(32)) {
                let w: Vec<f32> = blk
                    .chunks_exact(2)
                    .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                    .collect();
                let t = w.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                let mut s16 = (t.to_bits() >> 16) as u16;
                if f32::from_bits(u32::from(s16) << 16) < t {
                    s16 += 1;
                }
                let sc = f32::from_bits(u32::from(s16) << 16);
                for (o, &v) in qb.iter_mut().zip(&w) {
                    let c = if sc == 0.0 {
                        0.0
                    } else {
                        (v / sc).round_ties_even().clamp(-127.0, 127.0)
                    };
                    *o = (c as i8) as u8;
                }
                sv.extend_from_slice(&s16.to_le_bytes());
            }
            let nbk = u64::from(saber_kernels::fn33::nblk(VOCAB as u32)) * W8_KC;
            Some(I2 {
                wq: 0,
                s: 0,
                zs: 0,
                xb: 0,
                xs: 0,
                y: 0,
                bmax: c.alloc(RMAX * nbk * 4)?,
                bidx: c.alloc(RMAX * nbk * 4)?,
                thresh: c.alloc(RMAX * 8)?,
                vals: c.alloc(RMAX * W8_SCREEN_K * 4)?,
                pos: c.alloc(RMAX * W8_SCREEN_K * 4)?,
                cid: c.alloc(RMAX * W8_SCREEN_K * 4)?,
                w8: Some(W {
                    addr: c.upload(&q)?,
                    sc: c.upload(&sv)?,
                    n: VOCAB,
                    k: D,
                    waves: iu8_waves(D),
                }),
            })
        } else if form == HeadForm::Int2 {
            // FN33's host law (`fn33::quant_row_at`, asymmetric 2-bit per (row, 128 group)) on every row
            use saber_kernels::fn33::{nblk, ng_at, quant_row_at, row_bytes_at, KC};
            let (ng, rb) = (ng_at(D as usize), row_bytes_at(D as usize));
            let n = VOCAB as usize;
            let (mut wq, mut sv, mut zv) = (
                Vec::with_capacity(n * rb),
                Vec::with_capacity(n * ng * 2),
                Vec::with_capacity(n * ng * 2),
            );
            let mut row = vec![0u16; D as usize];
            for r in 0..n {
                for (j, w) in row.iter_mut().enumerate() {
                    let o = (r * D as usize + j) * 2;
                    *w = u16::from_le_bytes([hb[o], hb[o + 1]]);
                }
                let (q, s_, z) = quant_row_at(&row);
                wq.extend_from_slice(&q);
                sv.extend(s_.iter().flat_map(|v| v.to_le_bytes()));
                zv.extend(z.iter().flat_map(|v| v.to_le_bytes()));
            }
            let nbk = u64::from(nblk(VOCAB as u32) * KC);
            Some(I2 {
                wq: c.upload(&wq)?,
                s: c.upload(&sv)?,
                zs: c.upload(&zv)?,
                xb: c.alloc(XR * D * 2)?,
                xs: c.alloc(XR * ng as u64 * 4)?,
                y: c.alloc(XR * VOCAB * 2)?,
                bmax: c.alloc(XR * nbk * 4)?,
                bidx: c.alloc(XR * nbk * 4)?,
                thresh: c.alloc(BLOCK * 8)?,
                vals: c.alloc(BLOCK * SCREEN_K * 4)?,
                pos: c.alloc(BLOCK * SCREEN_K * 4)?,
                cid: c.alloc(BLOCK * SCREEN_K * 4)?,
                w8: None,
            })
        } else {
            None
        };
        drop(hb);
        let mask_row = embed_rows(ck, &[MASK_ID])?
            .remove(&MASK_ID)
            .context("mask row")?;
        let mask_dev = c.upload(&mask_row)?;
        let anch_bf16 = c.alloc(MB * D * 2)?;
        let f = 4u64;
        // QW4-DFP-B2 / QW4-DF2-P2: every layer's rings of all `nslots` contexts in one strided
        // buffer (bf16 = 2 B/elem = 10 MiB/slot; f32 control = 4 B/elem = 20 MiB/slot).
        let nslots = nslots.max(1);
        let kv_es = if kv_bf16 { 2u64 } else { 4u64 };
        let cstride = WINDOW * KVH * HD * kv_es;
        let mut kc = Vec::new();
        let mut vc = Vec::new();
        for _ in 0..NL {
            kc.push(c.alloc(nslots * cstride)?);
            vc.push(c.alloc(nslots * cstride)?);
        }
        let m = if form == HeadForm::W8 { RMAX } else { BLOCK };
        Ok(Self {
            fc,
            hn,
            norm,
            hp,
            pcb,
            scb,
            head,
            i2,
            tp2: None,
            d: D,
            hq: HQ,
            kvh: KVH,
            ff: FF,
            cp: CP,
            vocab: VOCAB,
            mask_id: MASK_ID,
            theta: THETA,
            tap_layers: geo.tap_layers(),
            stream_mean: geo.stream_mean,
            kvh_loc: KVH,
            cur_ctx: 0,
            fast: true,
            kv_bf16,
            eps,
            kc0: kc.clone(),
            vc0: vc.clone(),
            cstride,
            nslots,
            btab: c.alloc(BTAB)?,
            ahead_meta: c.alloc(256)?,
            mask_dev,
            anch_bf16,
            kc,
            vc,
            taps: c.alloc(NTAP * APR * D * f)?,
            acat: c.alloc(APR * NTAP * D * f)?,
            ax: c.alloc(APR * D * f)?,
            axn: c.alloc(APR * D * f)?,
            ak: c.alloc(APR * KVH * HD * f)?,
            av: c.alloc(APR * KVH * HD * f)?,
            iqa: c.alloc(APR * FF.max(NTAP * D))?,
            isa: c.alloc(APR * FF.max(NTAP * D) / 32 * f)?,
            hres: c.alloc(m * D * f)?,
            n1: c.alloc(m * D * f)?,
            ca: c.alloc(m * CP * f)?,
            a: c.alloc(m * D * f)?,
            q: c.alloc(m * HQ * HD * f)?,
            kk: c.alloc(m * KVH * HD * f)?,
            vv: c.alloc(m * KVH * HD * f)?,
            o: c.alloc(m * HQ * HD * f)?,
            t: c.alloc(m * D * f)?,
            g: c.alloc(m * FF * f)?,
            u: c.alloc(m * FF * f)?,
            out: c.alloc(m * D * f)?,
            lg: c.alloc(m * VOCAB * f)?,
            cand: c.alloc(m * TOPK * 8)?,
            unary: c.alloc(m * TOPK * f)?,
            hpf: c.alloc(m * RANK * f)?,
            hpb: c.alloc(m * RANK * 2)?,
            scores: c.alloc(m * TOPK * TOPK * f)?,
            ppos: c.alloc(64)?,
            ptoks: c.alloc(64)?,
            mask_row,
            l,
        })
    }

    /// QW4-DF2 Phase 2 (WS-3 + WS-4): load this rank's TP=2 slice of the `ink2-dflash2/1` pack
    /// (merged column-parallel `qkv` / `gu` / `kv5`, row-parallel `o` / `down`, `kvh_loc = 1` bf16
    /// KV rings, borrowed target `t8_head` with ZERO duplicate lm_head bytes, and fine-grained P2P
    /// IPC mailbox). Selector codebooks live on rank 0 only.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn load_tp2(
        c: &mut Dev<'_, '_>,
        pack: &Path,
        peer: &RankPeer,
        rank: u32,
        t8_head: (u64, u64),
        t8_head_sg: Option<(u64, bool)>,
        target_fitq: Option<&std::sync::Arc<saber_mem::fitq::FitqFile>>,
        target_exl3: Option<&std::sync::Arc<saber_mem::exl3::Exl3Ckpt>>,
        hot_vocab_spec: &str,
        nslots: u64,
    ) -> anyhow::Result<Self> {
        Self::load_tp(
            c,
            pack,
            Some(peer),
            rank,
            2,
            t8_head,
            t8_head_sg,
            target_fitq.map(super::trunk8i::FitqHead::new).as_ref(),
            target_exl3,
            hot_vocab_spec,
            nslots,
        )
    }

    /// Unified TP=1 / TP=2 D-Flash 2 loader (`tp ∈ {1, 2}`): shares target `t8_head` with zero
    /// duplicate lm_head bytes; uses fused `kvh=2` / `ff=6144` kernels with no IPC when `tp == 1`.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn load_tp(
        c: &mut Dev<'_, '_>,
        pack: &Path,
        peer: Option<&RankPeer>,
        rank: u32,
        tp: u32,
        t8_head: (u64, u64),
        t8_head_sg: Option<(u64, bool)>,
        target_fitq: Option<&super::trunk8i::FitqHead>,
        target_exl3: Option<&std::sync::Arc<saber_mem::exl3::Exl3Ckpt>>,
        hot_vocab_spec: &str,
        nslots: u64,
    ) -> anyhow::Result<Self> {
        ensure!(
            (tp == 1 && rank == 0) || (tp == 2 && rank < 2),
            "df2 load_tp: invalid tp={tp} rank={rank}"
        );
        let r = rank as usize;
        let tp_u = tp as usize;
        let rep_body = tp == 2 && std::env::var("SABER_DF2_REP_BODY").as_deref() == Ok("1");
        let body_tp = if rep_body { 1u32 } else { tp };
        let body_tp_u = body_tp as usize;
        let body_r = if body_tp == 1 { 0usize } else { r };
        enum Df2Source {
            Pack { pack: PathBuf, man: Value },
            Fitq(saber_mem::fitq::FitqFile),
            Safetensors(BTreeMap<String, (PathBuf, u64, u64, Vec<u64>)>),
        }
        let load_st_index =
            |dir: &Path| -> anyhow::Result<BTreeMap<String, (PathBuf, u64, u64, Vec<u64>)>> {
                let files: Vec<PathBuf> = if dir.join("model.safetensors").is_file() {
                    vec![dir.join("model.safetensors")]
                } else {
                    let idx: Value = serde_json::from_str(&std::fs::read_to_string(
                        dir.join("model.safetensors.index.json"),
                    )?)?;
                    let wm = idx["weight_map"]
                        .as_object()
                        .context("safetensors index missing weight_map")?;
                    let mut uniq: std::collections::BTreeSet<String> =
                        std::collections::BTreeSet::new();
                    for v in wm.values() {
                        if let Some(s) = v.as_str() {
                            uniq.insert(s.to_string());
                        }
                    }
                    uniq.into_iter().map(|f| dir.join(f)).collect()
                };
                let mut map = BTreeMap::new();
                for fp in files {
                    let mut f = std::fs::File::open(&fp)?;
                    let mut h8 = [0u8; 8];
                    f.read_exact(&mut h8)?;
                    let hl = u64::from_le_bytes(h8);
                    let mut hb = vec![0u8; usize::try_from(hl)?];
                    f.read_exact(&mut hb)?;
                    let hdr: Value = serde_json::from_slice(&hb)?;
                    let obj = hdr.as_object().context("safetensors header not object")?;
                    for (k, v) in obj {
                        if k == "__metadata__" {
                            continue;
                        }
                        ensure!(
                            v["dtype"].as_str() == Some("BF16"),
                            "{k}: expected BF16 in raw DFlash2 safetensors, got {:?}",
                            v["dtype"]
                        );
                        let offs = v["data_offsets"].as_array().context("data_offsets")?;
                        let a = offs[0].as_u64().context("data_offsets[0]")?;
                        let b = offs[1].as_u64().context("data_offsets[1]")?;
                        let shape: Vec<u64> = v["shape"]
                            .as_array()
                            .context("shape")?
                            .iter()
                            .filter_map(Value::as_u64)
                            .collect();
                        map.insert(k.clone(), (fp.clone(), 8 + hl + a, b - a, shape));
                    }
                }
                Ok(map)
            };
        let (src, geo, eps) = if let Some((fp, mdir)) = saber_mem::fitq::resolve_fitq_target(pack) {
            let fq = saber_mem::fitq::FitqFile::open(&fp)?;
            let cfg: Value = if let Some(c) = fq.meta.pointer("/drafter/source/config") {
                c.clone()
            } else {
                serde_json::from_str(&std::fs::read_to_string(mdir.join("config.json"))?)?
            };
            let geo = super::df2spec::parse_config(&cfg)?;
            let eps = cfg["rms_norm_eps"].as_f64().context("rms_norm_eps")? as f32;
            (Df2Source::Fitq(fq), geo, eps)
        } else if !pack.join("manifest.json").is_file()
            && pack.join("config.json").is_file()
            && (pack.join("model.safetensors").is_file()
                || pack.join("model.safetensors.index.json").is_file())
        {
            let cfg: Value =
                serde_json::from_str(&std::fs::read_to_string(pack.join("config.json"))?)?;
            let geo = super::df2spec::parse_config(&cfg)?;
            let eps = cfg["rms_norm_eps"].as_f64().context("rms_norm_eps")? as f32;
            let st_map = load_st_index(pack)?;
            (Df2Source::Safetensors(st_map), geo, eps)
        } else {
            let man = manifest(pack)?;
            ensure!(
                man["format"].as_str() == Some(super::df2spec::PACK_FORMAT),
                "{}: not an {} pack",
                pack.display(),
                super::df2spec::PACK_FORMAT
            );
            let geo = super::df2spec::parse_manifest(&man)?;
            let eps = man["config"]["rms_norm_eps"]
                .as_f64()
                .context("rms_norm_eps")? as f32;
            let iu8 = &man["iu8"];
            ensure!(
                iu8["law"]
                    .as_str()
                    .is_some_and(|l| l.starts_with("ink50-iu8/1")),
                "pack has no iu8 section"
            );
            (
                Df2Source::Pack {
                    pack: pack.to_path_buf(),
                    man,
                },
                geo,
                eps,
            )
        };
        ensure!(
            matches!(geo.hidden, 2048 | 2560)
                && geo.head_dim == HD
                && geo.layers == NL as u64
                && geo.taps.len() as u64 == NTAP
                && geo.selector_rank == RANK
                && geo.selector_top_k == TOPK
                && geo.window == WINDOW
                && geo.block == BLOCK
                && geo.conv_group == 16
                && geo.heads % u64::from(body_tp) == 0
                && geo.kv_heads % u64::from(body_tp) == 0
                && geo.ffn % u64::from(body_tp) == 0
                && geo.vocab % u64::from(tp) == 0,
            "drafter geometry {geo:?} is not supported by load_tp (tp={tp}, body_tp={body_tp})"
        );
        let d_h = geo.hidden;
        let hq = geo.heads;
        let kvh = geo.kv_heads;
        let ff = geo.ffn;
        let cp = 4 * (d_h / geo.conv_group);
        let vocab = geo.vocab;
        let mask_id = u32::try_from(geo.mask_id)?;
        let theta = geo.rope_theta as f32;
        let hq_loc = hq / u64::from(body_tp);
        let kvh_loc = kvh / u64::from(body_tp);
        let ff_loc = ff / u64::from(body_tp);
        let v_loc = vocab / u64::from(tp);
        let read_bf16 = |name: &str| -> anyhow::Result<(Vec<u8>, Vec<u64>)> {
            match &src {
                Df2Source::Pack { pack, man } => rec_bytes(pack, man, name, 2),
                Df2Source::Fitq(fq) => {
                    let t = fq.tensor(name)?;
                    Ok((fq.decode_tensor_bf16(name)?, t.shape.clone()))
                }
                Df2Source::Safetensors(map) => {
                    let (fp, off, len, shape) = map
                        .get(name)
                        .with_context(|| format!("{name}: missing from raw DFlash2 safetensors"))?;
                    let mut f = std::fs::File::open(fp)?;
                    f.seek(SeekFrom::Start(*off))?;
                    let mut b = vec![0u8; usize::try_from(*len)?];
                    f.read_exact(&mut b)?;
                    Ok((b, shape.clone()))
                }
            }
        };
        let bf = |c: &mut Dev<'_, '_>, name: &str| -> anyhow::Result<W> {
            let (b, s) = read_bf16(name)?;
            ensure!(s.len() == 2, "{name}: {s:?}");
            Ok(W {
                addr: c.upload(&b)?,
                sc: 0,
                n: s[0],
                k: s[1],
                waves: 0,
            })
        };
        let vec_ = |c: &mut Dev<'_, '_>, name: &str| -> anyhow::Result<u64> {
            let (b, _) = read_bf16(name)?;
            c.upload(&b)
        };
        let w8_raw = |name: &str| -> anyhow::Result<(Vec<u8>, Vec<u8>, u64, u64)> {
            match &src {
                Df2Source::Pack { pack, man } => {
                    let (b, s) = rec_bytes(pack, man, &format!("{name}.w8"), 1)?;
                    let (bs, ss) = rec_bytes(pack, man, &format!("{name}.w8s"), 2)?;
                    ensure!(
                        s.len() == 2 && ss == vec![s[0], s[1] / 32],
                        "{name}: w8 {s:?} / {ss:?}"
                    );
                    Ok((b, bs, s[0], s[1]))
                }
                Df2Source::Fitq(fq) => {
                    let t = fq.tensor(name)?;
                    ensure!(t.shape.len() == 2, "{name}: shape {:?}", t.shape);
                    let (n, k) = (t.shape[0] as usize, t.shape[1] as usize);
                    ensure!(k % 32 == 0, "{name}: K {k} % 32 != 0");
                    let ng = k / 32;
                    // Fast zero-requant path for unrotated plain8 (e.g. 8.00bpw DFlash2 .fitq)
                    if t.kind == saber_mem::fitq::FitqKind::Plain8
                        && t.rot_in == 1
                        && t.rot_out == 1
                    {
                        let mut q = fq.read_part(name, "u8")?;
                        for b in &mut q {
                            *b ^= 0x80;
                        }
                        let sr = fq.read_part(name, "s_row")?;
                        let mut bs = Vec::with_capacity(n * ng * 2);
                        for row in 0..n {
                            let f = saber_mem::fitq::f16_to_f32(u16::from_le_bytes([
                                sr[2 * row],
                                sr[2 * row + 1],
                            ]));
                            let bf16 = saber_mem::fitq::f32_to_bf16(f).to_le_bytes();
                            for _ in 0..ng {
                                bs.extend_from_slice(&bf16);
                            }
                        }
                        return Ok((q, bs, n as u64, k as u64));
                    }
                    // Universal path for packed (e.g. t6 6.00bpw) or rotated plain8 DFlash2 .fitq
                    let (w, _, _) = fq.decode_matrix_f32(name)?;
                    let mut q = vec![0u8; n * k];
                    let mut bs = Vec::with_capacity(n * ng * 2);
                    for row in 0..n {
                        for g in 0..ng {
                            let c0 = row * k + g * 32;
                            let mut amax = 0f32;
                            for c in 0..32 {
                                amax = amax.max(w[c0 + c].abs());
                            }
                            let s_bf16 = saber_mem::fitq::f32_to_bf16(amax / 127.0);
                            bs.extend_from_slice(&s_bf16.to_le_bytes());
                            let s = f32::from_bits(u32::from(s_bf16) << 16);
                            if s > 0.0 {
                                let inv = 1.0 / s;
                                for c in 0..32 {
                                    let qi =
                                        (w[c0 + c] * inv).round_ties_even().clamp(-127.0, 127.0)
                                            as i8;
                                    q[c0 + c] = qi as u8;
                                }
                            }
                        }
                    }
                    Ok((q, bs, n as u64, k as u64))
                }
                Df2Source::Safetensors(_) => {
                    let (raw, shape) = read_bf16(name)?;
                    ensure!(shape.len() == 2, "{name}: shape {shape:?}");
                    let (n, k) = (shape[0] as usize, shape[1] as usize);
                    ensure!(k % 32 == 0, "{name}: K {k} % 32 != 0");
                    let ng = k / 32;
                    let mut q = vec![0u8; n * k];
                    let mut bs = Vec::with_capacity(n * ng * 2);
                    let mut w_row = vec![0f32; k];
                    for row in 0..n {
                        let rb = &raw[row * k * 2..(row + 1) * k * 2];
                        for c in 0..k {
                            let bits = u16::from_le_bytes([rb[2 * c], rb[2 * c + 1]]);
                            w_row[c] = f32::from_bits(u32::from(bits) << 16);
                        }
                        for g in 0..ng {
                            let c0 = g * 32;
                            let mut amax = 0f32;
                            for c in 0..32 {
                                amax = amax.max(w_row[c0 + c].abs());
                            }
                            let s_bf16 = saber_mem::fitq::f32_to_bf16(amax / 127.0);
                            bs.extend_from_slice(&s_bf16.to_le_bytes());
                            let s = f32::from_bits(u32::from(s_bf16) << 16);
                            if s > 0.0 {
                                let inv = 1.0 / s;
                                for c in 0..32 {
                                    let qi = (w_row[c0 + c] * inv)
                                        .round_ties_even()
                                        .clamp(-127.0, 127.0)
                                        as i8;
                                    q[row * k + c0 + c] = qi as u8;
                                }
                            }
                        }
                    }
                    Ok((q, bs, n as u64, k as u64))
                }
            }
        };
        let slice_col_w8 = |b: &[u8], bs: &[u8], n: u64, k: u64| -> (Vec<u8>, Vec<u8>) {
            let hn = (n as usize) / body_tp_u;
            let ku = k as usize;
            let ks = ku / 32 * 2;
            let b0 = body_r * hn * ku;
            let s0 = body_r * hn * ks;
            (b[b0..b0 + hn * ku].to_vec(), bs[s0..s0 + hn * ks].to_vec())
        };
        let slice_row_w8 = |b: &[u8], bs: &[u8], n: u64, k: u64| -> (Vec<u8>, Vec<u8>) {
            if body_tp == 1 {
                return (b.to_vec(), bs.to_vec());
            }
            let nu = n as usize;
            let ku = k as usize;
            let hk = ku / body_tp_u;
            let ks = ku / 32 * 2;
            let hks = ks / body_tp_u;
            let mut ob = Vec::with_capacity(nu * hk);
            let mut os = Vec::with_capacity(nu * hks);
            for row in 0..nu {
                let b0 = row * ku + body_r * hk;
                ob.extend_from_slice(&b[b0..b0 + hk]);
                let s0 = row * ks + body_r * hks;
                os.extend_from_slice(&bs[s0..s0 + hks]);
            }
            (ob, os)
        };
        let zero_w = W {
            addr: 0,
            sc: 0,
            n: 0,
            k: 0,
            waves: 0,
        };
        // Phase 5: detect native FITQ packed {t4, t6} with rot_in == 128 && rot_out == 1 (TP=2 native).
        let native_tq_ok = |fq: &saber_mem::fitq::FitqFile, name: &str| -> bool {
            fq.tensor(name).is_ok_and(|t| {
                t.kind == saber_mem::fitq::FitqKind::Packed
                    && matches!(
                        t.code,
                        Some(saber_mem::fitq::FitqCode::T4 | saber_mem::fitq::FitqCode::T6)
                    )
                    && t.rot_in == 128
                    && t.rot_out == 1
            })
        };
        let tq_read_raw = |fq: &saber_mem::fitq::FitqFile,
                           name: &str|
         -> anyhow::Result<(Vec<u8>, Vec<f32>, Vec<u8>, bool, u64, u64)> {
            let t = fq.tensor(name)?;
            let code = t.code.context("fitq packed missing code")?;
            let is_t6 = code == saber_mem::fitq::FitqCode::T6;
            let unit = t.unit.context("fitq packed missing unit")?;
            let ku = unit / 256.0f32;
            let (n, k) = (t.shape[0], t.shape[1]);
            let streams = fq.read_part(name, "streams")?;
            let sr = fq.read_part(name, "s_row")?;
            let mut s_eff = Vec::with_capacity(n as usize);
            for row in 0..n as usize {
                let f = saber_mem::fitq::f16_to_f32(u16::from_le_bytes([
                    sr[2 * row],
                    sr[2 * row + 1],
                ]));
                s_eff.push(f * ku);
            }
            let sig_bits = if let Some(sk) = t.sign_in.as_deref() {
                fq.read_part(sk, "bits")?
            } else {
                Vec::new()
            };
            Ok((streams, s_eff, sig_bits, is_t6, n, k))
        };
        let f32_as_bytes = |v: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(v.len() * 4);
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        };
        let slice_col_tq =
            |st: &[u8], se: &[f32], is_t6: bool, n: u64, k: u64| -> (Vec<u8>, Vec<f32>) {
                if body_tp == 1 {
                    return (st.to_vec(), se.to_vec());
                }
                let tb = if is_t6 { 192usize } else { 128usize };
                let row_tile_bytes = (k as usize / 16) * tb;
                let half_nt = (n as usize / 16) / body_tp_u;
                let st0 = body_r * half_nt * row_tile_bytes;
                let hn = (n as usize) / body_tp_u;
                let se0 = body_r * hn;
                (
                    st[st0..st0 + half_nt * row_tile_bytes].to_vec(),
                    se[se0..se0 + hn].to_vec(),
                )
            };
        let slice_row_tq = |st: &[u8],
                            sig: &[u8],
                            is_t6: bool,
                            n: u64,
                            k: u64|
         -> (Vec<u8>, Vec<u8>) {
            if body_tp == 1 {
                return (st.to_vec(), sig.to_vec());
            }
            let tb = if is_t6 { 192usize } else { 128usize };
            let kt = k as usize / 16;
            let hkt = kt / body_tp_u;
            let nt = n as usize / 16;
            let mut out = Vec::with_capacity(nt * hkt * tb);
            for tr in 0..nt {
                let base = (tr * kt + body_r * hkt) * tb;
                out.extend_from_slice(&st[base..base + hkt * tb]);
            }
            let out_sig = if sig.is_empty() {
                Vec::new()
            } else {
                let hsb = (k as usize / 8) / body_tp_u;
                sig[body_r * hsb..(body_r + 1) * hsb].to_vec()
            };
            (out, out_sig)
        };
        let mut l = Vec::with_capacity(NL);
        let mut tp2_layers = Vec::with_capacity(NL);
        let mut kv5_bytes = Vec::with_capacity((NL as u64 * 2 * kvh_loc * HD * d_h * 2) as usize);
        let mut kn5_bytes = Vec::with_capacity((NL as u64 * HD * 2) as usize);
        let mut any_tq = false;
        for li in 0..NL {
            let p = format!("layers.{li}.");
            let g = |s: &str| format!("{p}{s}");
            let layer_native_tq = match &src {
                Df2Source::Fitq(fq) => {
                    let all_ok = [
                        "self_attn.q_proj.weight",
                        "self_attn.k_proj.weight",
                        "self_attn.v_proj.weight",
                        "self_attn.o_proj.weight",
                        "mlp.gate_proj.weight",
                        "mlp.up_proj.weight",
                        "mlp.down_proj.weight",
                    ]
                    .iter()
                    .all(|s| native_tq_ok(fq, &g(s)));
                    let code_of = |s: &str| fq.tensor(&g(s)).ok().and_then(|t| t.code);
                    all_ok
                        && code_of("self_attn.q_proj.weight") == code_of("self_attn.k_proj.weight")
                        && code_of("self_attn.q_proj.weight") == code_of("self_attn.v_proj.weight")
                        && code_of("mlp.gate_proj.weight") == code_of("mlp.up_proj.weight")
                }
                Df2Source::Pack { .. } | Df2Source::Safetensors(_) => false,
            };
            let (qkv, o, gu, down, layer_tq) = if layer_native_tq {
                let Df2Source::Fitq(fq) = &src else {
                    unreachable!()
                };
                any_tq = true;
                let (qs, qse, qsg, qt6, qn_d, qk_d) = tq_read_raw(fq, &g("self_attn.q_proj.weight"))?;
                let (ks, kse, ksg, kt6, kn_d, kk_d) = tq_read_raw(fq, &g("self_attn.k_proj.weight"))?;
                let (vs, vse, vsg, vt6, vn_d, vk_d) = tq_read_raw(fq, &g("self_attn.v_proj.weight"))?;
                ensure!(
                    qt6 == kt6 && qt6 == vt6 && qn_d == hq * HD && kn_d == kvh * HD && vn_d == kvh * HD
                        && qk_d == d_h && kk_d == d_h && vk_d == d_h,
                    "layer {li} tq qkv shapes/codes"
                );
                let (qh, qsh) = slice_col_tq(&qs, &qse, qt6, qn_d, d_h);
                let (kh, ksh) = slice_col_tq(&ks, &kse, kt6, kn_d, d_h);
                let (vh, vsh) = slice_col_tq(&vs, &vse, vt6, vn_d, d_h);
                let mut qkv_st = Vec::with_capacity(qh.len() + kh.len() + vh.len());
                qkv_st.extend_from_slice(&qh);
                qkv_st.extend_from_slice(&kh);
                qkv_st.extend_from_slice(&vh);
                let mut qkv_se = Vec::with_capacity(qsh.len() + ksh.len() + vsh.len());
                qkv_se.extend_from_slice(&qsh);
                qkv_se.extend_from_slice(&ksh);
                qkv_se.extend_from_slice(&vsh);
                let qkv_tq = TqW {
                    streams: c.upload(&qkv_st)?,
                    s_eff: c.upload(&f32_as_bytes(&qkv_se))?,
                    sig: [
                        if qsg.is_empty() { 0 } else { c.upload(&qsg)? },
                        if ksg.is_empty() { 0 } else { c.upload(&ksg)? },
                        if vsg.is_empty() { 0 } else { c.upload(&vsg)? },
                    ],
                    split1: hq_loc * HD,
                    split2: (hq_loc + kvh_loc) * HD,
                    is_t6: qt6,
                    n: (hq_loc + 2 * kvh_loc) * HD,
                    k: d_h,
                };
                let (os, ose, osg, ot6, on_d, ok_d) = tq_read_raw(fq, &g("self_attn.o_proj.weight"))?;
                ensure!(on_d == d_h && ok_d == hq * HD, "layer {li} tq o shapes");
                let (oh, osgh) = slice_row_tq(&os, &osg, ot6, on_d, ok_d);
                let o_tq = TqW {
                    streams: c.upload(&oh)?,
                    s_eff: c.upload(&f32_as_bytes(&ose))?,
                    sig: [if osgh.is_empty() { 0 } else { c.upload(&osgh)? }, 0, 0],
                    split1: d_h,
                    split2: d_h,
                    is_t6: ot6,
                    n: d_h,
                    k: hq_loc * HD,
                };
                let (gs, gse, gsg, gt6, gn_d, gk_d) = tq_read_raw(fq, &g("mlp.gate_proj.weight"))?;
                let (us, use_, usg, ut6, un_d, uk_d) = tq_read_raw(fq, &g("mlp.up_proj.weight"))?;
                ensure!(
                    gt6 == ut6 && gn_d == ff && un_d == ff && gk_d == d_h && uk_d == d_h,
                    "layer {li} tq gu shapes/codes"
                );
                let (gh, gsh) = slice_col_tq(&gs, &gse, gt6, ff, d_h);
                let (uh, ush) = slice_col_tq(&us, &use_, ut6, ff, d_h);
                let mut gu_st = Vec::with_capacity(gh.len() + uh.len());
                gu_st.extend_from_slice(&gh);
                gu_st.extend_from_slice(&uh);
                let mut gu_se = Vec::with_capacity(gsh.len() + ush.len());
                gu_se.extend_from_slice(&gsh);
                gu_se.extend_from_slice(&ush);
                let gu_tq = TqW {
                    streams: c.upload(&gu_st)?,
                    s_eff: c.upload(&f32_as_bytes(&gu_se))?,
                    sig: [
                        if gsg.is_empty() { 0 } else { c.upload(&gsg)? },
                        if usg.is_empty() { 0 } else { c.upload(&usg)? },
                        0,
                    ],
                    split1: ff_loc,
                    split2: 2 * ff_loc,
                    is_t6: gt6,
                    n: 2 * ff_loc,
                    k: d_h,
                };
                let (ds, dse, dsg, dt6, dn_d, dk_d) = tq_read_raw(fq, &g("mlp.down_proj.weight"))?;
                ensure!(dn_d == d_h && dk_d == ff, "layer {li} tq down shapes");
                let (dh, dsgh) = slice_row_tq(&ds, &dsg, dt6, dn_d, dk_d);
                let down_tq = TqW {
                    streams: c.upload(&dh)?,
                    s_eff: c.upload(&f32_as_bytes(&dse))?,
                    sig: [if dsgh.is_empty() { 0 } else { c.upload(&dsgh)? }, 0, 0],
                    split1: d_h,
                    split2: d_h,
                    is_t6: dt6,
                    n: d_h,
                    k: ff_loc,
                };
                (
                    zero_w,
                    zero_w,
                    zero_w,
                    zero_w,
                    Some(Tp2LayerTq {
                        qkv: qkv_tq,
                        o: o_tq,
                        gu: gu_tq,
                        down: down_tq,
                    }),
                )
            } else {
                let (qb, qs, qn_d, qk_d) = w8_raw(&g("self_attn.q_proj.weight"))?;
                let (kb, ks, kn_d, kk_d) = w8_raw(&g("self_attn.k_proj.weight"))?;
                let (vb, vs, vn_d, vk_d) = w8_raw(&g("self_attn.v_proj.weight"))?;
                ensure!(
                    qn_d == hq * HD
                        && kn_d == kvh * HD
                        && vn_d == kvh * HD
                        && qk_d == d_h
                        && kk_d == d_h
                        && vk_d == d_h,
                    "layer {li} qkv shapes"
                );
                let (qh, qsh) = slice_col_w8(&qb, &qs, qn_d, d_h);
                let (kh, ksh) = slice_col_w8(&kb, &ks, kn_d, d_h);
                let (vh, vsh) = slice_col_w8(&vb, &vs, vn_d, d_h);
                let mut qkv_b = Vec::with_capacity(qh.len() + kh.len() + vh.len());
                qkv_b.extend_from_slice(&qh);
                qkv_b.extend_from_slice(&kh);
                qkv_b.extend_from_slice(&vh);
                let mut qkv_s = Vec::with_capacity(qsh.len() + ksh.len() + vsh.len());
                qkv_s.extend_from_slice(&qsh);
                qkv_s.extend_from_slice(&ksh);
                qkv_s.extend_from_slice(&vsh);
                let qkv = W {
                    addr: c.upload(&qkv_b)?,
                    sc: c.upload(&qkv_s)?,
                    n: (hq_loc + 2 * kvh_loc) * HD,
                    k: d_h,
                    waves: iu8_waves(d_h),
                };
                let (ob, os, on_d, ok_d) = w8_raw(&g("self_attn.o_proj.weight"))?;
                ensure!(on_d == d_h && ok_d == hq * HD, "layer {li} o shapes");
                let (oh, osh) = slice_row_w8(&ob, &os, on_d, ok_d);
                let o = W {
                    addr: c.upload(&oh)?,
                    sc: c.upload(&osh)?,
                    n: d_h,
                    k: hq_loc * HD,
                    waves: iu8_waves(hq_loc * HD),
                };
                let (gb, gs, gn_d, gk_d) = w8_raw(&g("mlp.gate_proj.weight"))?;
                let (ub, us, un_d, uk_d) = w8_raw(&g("mlp.up_proj.weight"))?;
                ensure!(
                    gn_d == ff && un_d == ff && gk_d == d_h && uk_d == d_h,
                    "layer {li} gu shapes"
                );
                let (gh, gsh) = slice_col_w8(&gb, &gs, ff, d_h);
                let (uh, ush) = slice_col_w8(&ub, &us, ff, d_h);
                let mut gu_b = Vec::with_capacity(gh.len() + uh.len());
                gu_b.extend_from_slice(&gh);
                gu_b.extend_from_slice(&uh);
                let mut gu_s = Vec::with_capacity(gsh.len() + ush.len());
                gu_s.extend_from_slice(&gsh);
                gu_s.extend_from_slice(&ush);
                let gu = W {
                    addr: c.upload(&gu_b)?,
                    sc: c.upload(&gu_s)?,
                    n: 2 * ff_loc,
                    k: d_h,
                    waves: iu8_waves(d_h),
                };
                let (db, ds, dn_d, dk_d) = w8_raw(&g("mlp.down_proj.weight"))?;
                ensure!(dn_d == d_h && dk_d == ff, "layer {li} down shapes");
                let (dh, dsh) = slice_row_w8(&db, &ds, dn_d, dk_d);
                let down = W {
                    addr: c.upload(&dh)?,
                    sc: c.upload(&dsh)?,
                    n: d_h,
                    k: ff_loc,
                    waves: iu8_waves(ff_loc),
                };
                (qkv, o, gu, down, None)
            };
            tp2_layers.push(Tp2Layer {
                qkv,
                o,
                gu,
                down,
                tq: layer_tq,
            });
            // Merged 5-layer local bf16 K+V for context append
            let (kbf, ks_bf) = read_bf16(&g("self_attn.k_proj.weight"))?;
            let (vbf, vs_bf) = read_bf16(&g("self_attn.v_proj.weight"))?;
            ensure!(
                ks_bf == vec![kvh * HD, d_h] && vs_bf == vec![kvh * HD, d_h],
                "layer {li} kv bf16 shapes"
            );
            let shard_kv_b = (kvh_loc * HD * d_h * 2) as usize;
            kv5_bytes.extend_from_slice(&kbf[body_r * shard_kv_b..(body_r + 1) * shard_kv_b]);
            kv5_bytes.extend_from_slice(&vbf[body_r * shard_kv_b..(body_r + 1) * shard_kv_b]);
            let (knb, _) = read_bf16(&g("self_attn.k_norm.weight"))?;
            kn5_bytes.extend_from_slice(&knb);
            let kn_dev = c.upload(&knb)?;
            l.push(Layer {
                ln1: vec_(c, &g("input_layernorm.weight"))?,
                ln2: vec_(c, &g("post_attention_layernorm.weight"))?,
                qn: vec_(c, &g("self_attn.q_norm.weight"))?,
                kn: kn_dev,
                q: zero_w,
                k: zero_w,
                v: zero_w,
                kb: zero_w,
                vb: zero_w,
                o: zero_w,
                gate: zero_w,
                up: zero_w,
                down: zero_w,
                kpa: bf(c, &g("attention_conv.kernel_projection.weight"))?,
                kpm: bf(c, &g("mlp_conv.kernel_projection.weight"))?,
                ba: vec_(c, &g("attention_conv.base_kernel"))?,
                bm: vec_(c, &g("mlp_conv.base_kernel"))?,
            });
        }
        let kv5 = W {
            addr: c.upload(&kv5_bytes)?,
            sc: 0,
            n: NL as u64 * 2 * kvh_loc * HD,
            k: d_h,
            waves: 0,
        };
        let kn5 = c.upload(&kn5_bytes)?;
        let (fc, fc_tq) = match &src {
            Df2Source::Fitq(fq) if native_tq_ok(fq, "fc.weight") => {
                any_tq = true;
                let (fcs, fcse, fcsg, fct6, fcn, fck) = tq_read_raw(fq, "fc.weight")?;
                ensure!(fcn == d_h && fck == NTAP * d_h, "fc tq {fcn}x{fck}");
                (
                    zero_w,
                    Some(TqW {
                        streams: c.upload(&fcs)?,
                        s_eff: c.upload(&f32_as_bytes(&fcse))?,
                        sig: [if fcsg.is_empty() { 0 } else { c.upload(&fcsg)? }, 0, 0],
                        split1: d_h,
                        split2: d_h,
                        is_t6: fct6,
                        n: d_h,
                        k: NTAP * d_h,
                    }),
                )
            }
            _ => {
                let (fcb, fcs, fcn, fck) = w8_raw("fc.weight")?;
                ensure!(fcn == d_h && fck == NTAP * d_h, "fc {fcn}x{fck}");
                (
                    W {
                        addr: c.upload(&fcb)?,
                        sc: c.upload(&fcs)?,
                        n: d_h,
                        k: NTAP * d_h,
                        waves: iu8_waves(NTAP * d_h),
                    },
                    None,
                )
            }
        };
        let hn = vec_(c, "hidden_norm.weight")?;
        let norm = vec_(c, "norm.weight")?;
        // Selector codebooks + hidden_projection live on rank 0 only (saves 243 MiB on rank 1!)
        let (hp, pcb, scb) = if rank == 0 {
            (
                bf(c, "candidate_selector.hidden_projection.weight")?,
                vec_(c, "candidate_selector.predecessor_codebook")?,
                vec_(c, "candidate_selector.successor_codebook")?,
            )
        } else {
            (zero_w, 0, 0)
        };
        let ipc = if tp == 2 {
            let p = peer.context("df2 tp2: missing RankPeer")?;
            Some(Df2Ipc::open(c, p, rank)?)
        } else {
            None
        };
        let mask_dev = c.alloc(d_h * 4)?;
        let anch_bf16 = c.alloc(MB * d_h * 2)?;
        let f = 4u64;
        let nslots = nslots.max(1);
        let cstride = WINDOW * kvh_loc * HD * 2; // 512 KiB/slot/layer at Qwen4 TP=2, 2 MiB at Flash-Next TP=2
        let lstride_bytes = nslots * cstride;
        let kc_all = c.alloc(NL as u64 * lstride_bytes)?;
        let vc_all = c.alloc(NL as u64 * lstride_bytes)?;
        let mut kc0 = Vec::with_capacity(NL);
        let mut vc0 = Vec::with_capacity(NL);
        for li in 0..NL {
            kc0.push(kc_all + li as u64 * lstride_bytes);
            vc0.push(vc_all + li as u64 * lstride_bytes);
        }
        let (tq_qa, tq_sx, tq_sa) = if any_tq {
            (
                c.alloc((3 * RMAX * d_h).max(APR * NTAP * d_h).max(RMAX * ff_loc))?,
                c.alloc(3 * RMAX * f)?,
                c.alloc(3 * RMAX * f)?,
            )
        } else {
            (0, 0, 0)
        };
        // Wave 1: optional hot-vocab drafter head pruning (evenly interleaved across rank 0 / rank 1,
        // bit-exact slice of target FitQ plain8 `lm_head.weight` — zero requant, zero target quality impact).
        let (head_w, head_s, head_n_loc, hot_ids_dev) = {
            let spec = hot_vocab_spec.trim();
            let off = spec.is_empty() || spec == "0" || spec.eq_ignore_ascii_case("off");
            let mut ids_all: Option<Vec<u32>> = None;
            if !off && t8_head_sg.is_some() && (target_fitq.is_some() || target_exl3.is_some()) {
                if let Df2Source::Fitq(fq) = &src {
                    if let Ok(raw) = fq.read_part("hot_vocab", "data") {
                        let v: Vec<u32> = raw
                            .chunks_exact(4)
                            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            .collect();
                        if !v.is_empty() && v.len() % 256 == 0 {
                            ids_all = Some(v);
                        }
                    }
                }
                if ids_all.is_none() {
                    if let Ok(k) = spec.parse::<usize>() {
                        if k >= 256 && k < vocab as usize {
                            let k = (k / 256) * 256;
                            let mut v = Vec::with_capacity(k);
                            v.extend(0..(k - 256) as u32);
                            v.extend(248_000u32..248_256u32);
                            ids_all = Some(v);
                        }
                    } else if Path::new(spec).is_file() {
                        let raw = std::fs::read(spec)?;
                        ensure!(
                            !raw.is_empty() && raw.len() % (256 * 4) == 0,
                            "hot-vocab {spec}: byte len {} not a positive multiple of 1024",
                            raw.len()
                        );
                        ids_all = Some(
                            raw.chunks_exact(4)
                                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                                .collect(),
                        );
                    }
                }
            }
            if let (Some(ids), Some((_, b128))) = (ids_all, t8_head_sg) {
                let hk: u32 = if b128 { 128 } else { 2048 };
                let exl_head;
                let (qi, sc) = if let Some(tfq) = target_fitq {
                    let (qi, sc, _, _) = tfq.get(hk)?;
                    (qi, sc)
                } else if let Some(texl) = target_exl3 {
                    exl_head = texl.read_trunk_i8_aligned("lm_head.weight", None, hk)?;
                    (&exl_head.0, &exl_head.1)
                } else {
                    unreachable!()
                };
                let my_ids: Vec<u32> = ids.iter().copied().skip(r).step_by(tp_u).collect();
                let k_loc = my_ids.len();
                ensure!(k_loc % 128 == 0, "hot_vocab k_loc {k_loc} % 128 != 0");
                let h = d_h as usize;
                let mut w_hot = Vec::with_capacity(k_loc * h);
                let mut s_hot = Vec::with_capacity(k_loc * 4);
                let mut id_bytes = Vec::with_capacity(k_loc * 4);
                for &id in &my_ids {
                    let row = id as usize;
                    ensure!(row < sc.len(), "hot_vocab id {row} >= vocab {}", sc.len());
                    w_hot.extend_from_slice(&qi[row * h..(row + 1) * h]);
                    s_hot.extend_from_slice(&sc[row].to_le_bytes());
                    id_bytes.extend_from_slice(&id.to_le_bytes());
                }
                let w_shuf = super::mtp8::preshuffle(&w_hot, k_loc, h);
                (
                    c.upload(&w_shuf)?,
                    c.upload(&s_hot)?,
                    k_loc as u64,
                    c.upload(&id_bytes)?,
                )
            } else {
                (t8_head.0, t8_head.1, v_loc, 0u64)
            }
        };
        let tp2 = Tp2State {
            tp,
            body_tp,
            rank,
            hq_loc,
            kvh_loc,
            ff_loc,
            ipc,
            layers: tp2_layers,
            fc_tq,
            tq_qa,
            tq_sx,
            tq_sa,
            kv5,
            kn5,
            kc_all,
            vc_all,
            lstride_u16: i64::try_from(lstride_bytes / 2)?,
            kv5_buf: c.alloc(APR * NL as u64 * 2 * kvh_loc * HD * f)?,
            qkv_buf: c.alloc(RMAX * (hq_loc + 2 * kvh_loc) * HD * f)?,
            gu_buf: c.alloc(RMAX * 2 * ff_loc * f)?,
            t_part: c.alloc(RMAX * d_h * f)?,
            t8_hw: head_w,
            t8_hs: head_s,
            t8_hsg: t8_head_sg.map_or(0, |(sg, _)| sg),
            t8_h_b128: t8_head_sg.is_some_and(|(_, b128)| b128),
            head_n_loc,
            hot_ids: hot_ids_dev,
            out_bf16: c.alloc(RMAX * d_h * 2)?,
            hq_fp8: c.alloc(RMAX * d_h)?,
            hs_fp8: c.alloc(RMAX * (d_h / 128) * f)?,
            lg_half: c.alloc(RMAX * head_n_loc * 2)?,
            cand_s1: c.alloc(RMAX * 8 * TOPK * 8)?,
            unary_s1: c.alloc(RMAX * 8 * TOPK * f)?,
            cand0: c.alloc(RMAX * TOPK * 8)?,
            unary0: c.alloc(RMAX * TOPK * f)?,
            attn_part_o: c.alloc(RMAX * hq_loc * 8 * HD * f)?,
            attn_part_ml: c.alloc(RMAX * hq_loc * 8 * 2 * f)?,
        };
        let (cand, unary, hpf, hpb, scores) = if rank == 0 {
            (
                c.alloc(RMAX * TOPK * 8)?,
                c.alloc(RMAX * TOPK * f)?,
                c.alloc(RMAX * RANK * f)?,
                c.alloc(RMAX * RANK * 2)?,
                c.alloc(RMAX * TOPK * TOPK * f)?,
            )
        } else {
            (0, 0, 0, 0, 0)
        };
        Ok(Self {
            fc,
            hn,
            norm,
            hp,
            pcb,
            scb,
            head: zero_w,
            i2: None,
            tp2: Some(tp2),
            d: d_h,
            hq,
            kvh,
            ff,
            cp,
            vocab,
            mask_id,
            theta,
            tap_layers: geo.tap_layers(),
            stream_mean: geo.stream_mean,
            kvh_loc,
            cur_ctx: 0,
            fast: true,
            kv_bf16: true,
            eps,
            kc: kc0.clone(),
            vc: vc0.clone(),
            kc0,
            vc0,
            cstride,
            nslots,
            btab: c.alloc(BTAB)?,
            ahead_meta: c.alloc(256)?,
            mask_dev,
            anch_bf16,
            taps: 0,
            acat: c.alloc(APR * NTAP * d_h * f)?,
            ax: c.alloc(APR * d_h * f)?,
            axn: c.alloc(APR * d_h * f)?,
            ak: 0,
            av: 0,
            iqa: c.alloc(APR * ff_loc.max(NTAP * d_h))?,
            isa: c.alloc(APR * ff_loc.max(NTAP * d_h) / 32 * f)?,
            hres: c.alloc(RMAX * d_h * f)?,
            n1: c.alloc(RMAX * d_h * f)?,
            ca: c.alloc(RMAX * cp * f)?,
            a: 0,
            q: 0,
            kk: 0,
            vv: 0,
            o: c.alloc(RMAX * hq_loc * HD * f)?,
            t: c.alloc(RMAX * d_h * f)?,
            g: 0,
            u: 0,
            out: c.alloc(RMAX * d_h * f)?,
            lg: 0,
            cand,
            unary,
            hpf,
            hpb,
            scores,
            ppos: c.alloc(64)?,
            ptoks: c.alloc(64)?,
            mask_row: Vec::new(),
            l,
        })
    }

    /// `out[m][n] = a[m][k] x w^T` -- bf16 weights on `qw4_df2_mv_bf16`.
    #[allow(clippy::too_many_arguments)]
    fn mv(
        &self,
        c: &mut Dev<'_, '_>,
        a: u64,
        lda: u64,
        m: u64,
        w: &W,
        out: u64,
        ldo: u64,
    ) -> anyhow::Result<()> {
        ensure!(w.sc == 0 && w.k % 256 == 0, "mv {w:?}");
        c.launch(
            "qw4_df2_mv_bf16",
            [w.n.div_ceil(8), m.div_ceil(8), 1],
            256,
            &[
                A::P(a),
                i(lda)?,
                A::P(w.addr),
                i(w.k)?,
                A::P(out),
                i(ldo)?,
                i(m)?,
                i(w.n)?,
            ],
        )
    }

    /// A small-N projection: `qw4_df2_mv_bf16_m16` at batched `m >= 16` (2x fewer DRAM reads for
    /// `kpa`/`kpm` at b8), `qw4_df2_mv_ks` (K split 4 ways) at `m < 16` under `fast`, else [`Self::mv`].
    #[allow(clippy::too_many_arguments)]
    fn mvp(
        &self,
        c: &mut Dev<'_, '_>,
        a: u64,
        lda: u64,
        m: u64,
        w: &W,
        out: u64,
        ldo: u64,
    ) -> anyhow::Result<()> {
        if !self.fast {
            return self.mv(c, a, lda, m, w, out, ldo);
        }
        if self.tp2.is_some() && w.k % 256 == 0 && w.n % 16 == 0 {
            ensure!(w.sc == 0, "mvp_wmma {w:?}");
            let (sym, grid) = if m > 16 {
                ("qw4_df2_mvp_wmma_m4", [w.n / 16, m.div_ceil(64), 1])
            } else {
                ("qw4_df2_mvp_wmma_m1", [w.n / 16, m.div_ceil(16), 1])
            };
            return c.launch(
                sym,
                grid,
                512,
                &[
                    A::P(a),
                    i(lda)?,
                    A::P(w.addr),
                    i(w.k)?,
                    A::P(out),
                    i(ldo)?,
                    i(m)?,
                    i(w.n)?,
                ],
            );
        }
        ensure!(w.sc == 0 && w.k % 1024 == 0, "mv_ks {w:?}");
        c.launch(
            "qw4_df2_mv_ks",
            [w.n.div_ceil(2), m.div_ceil(8), 1],
            256,
            &[
                A::P(a),
                i(lda)?,
                A::P(w.addr),
                i(w.k)?,
                A::P(out),
                i(ldo)?,
                i(m)?,
                i(w.n)?,
            ],
        )
    }

    /// INK50's W8A8: the rows' int8 codes a 32-k block once, then `qw4_df2_i8_w8` on each record.
    fn gl(
        &self,
        c: &mut Dev<'_, '_>,
        a: u64,
        m: u64,
        k: u64,
        ws: &[(&W, u64, u64)],
    ) -> anyhow::Result<()> {
        ensure!(
            m <= APR && k % 128 == 0 && k <= self.ff.max(NTAP * self.d),
            "iu8: {m} rows (k {k})"
        );
        c.launch(
            "ink_act_q8_b32_v2",
            [(m * (k / 32) * 4).div_ceil(256), 1, 1],
            256,
            &[A::P(a), i(k)?, A::P(self.iqa), A::P(self.isa), i(m)?, i(k)?],
        )?;
        for &(w, out, ldc) in ws {
            self.gl_q(c, m, k, w, out, ldc)?;
        }
        Ok(())
    }

    /// QW4-DF2 Phase 2: launch `qw4_df2_i8_w8` / `w8m` on already-quantized `(iqa, isa)` (used by
    /// fused `qw4_df2_conv_q8` / `qw4_df2_silu_q8` and by [`Self::gl`]).
    fn gl_q(
        &self,
        c: &mut Dev<'_, '_>,
        m: u64,
        k: u64,
        w: &W,
        out: u64,
        ldc: u64,
    ) -> anyhow::Result<()> {
        ensure!(
            w.sc != 0 && w.k == k && w.addr % 16 == 0,
            "iu8: {w:?} (k {k})"
        );
        let mt_ok = (k / 128) % 8 == 0 || (self.d == 2560 && k / 128 >= 8);
        let (sym, grid, block) = if m > 32 && self.tp2.is_some() && mt_ok {
            (
                "qw4_df2_i8_w8_mt4",
                [w.n.div_ceil(16), m.div_ceil(64), 1],
                256u32,
            )
        } else if m > 16 && self.tp2.is_some() && mt_ok {
            (
                "qw4_df2_i8_w8_mt2",
                [w.n.div_ceil(16), m.div_ceil(32), 1],
                256u32,
            )
        } else if m > 16 {
            (
                "qw4_df2_i8_w8m",
                [m.div_ceil(16), w.n.div_ceil(16), 1],
                u32::try_from(32 * w.waves)?,
            )
        } else {
            (
                "qw4_df2_i8_w8",
                [w.n.div_ceil(16), m.div_ceil(16), 1],
                u32::try_from(32 * w.waves)?,
            )
        };
        c.launch(
            sym,
            grid,
            block,
            &[
                A::P(self.iqa),
                A::P(self.isa),
                A::P(w.addr),
                i(k)?,
                A::P(w.sc),
                i(k / 32)?,
                A::P(out),
                i(ldc)?,
                i(m)?,
                i(w.n)?,
                i(k)?,
                A::I(0),
            ],
        )
    }

    /// Phase 5: launch native FITQ packed `{t4, t6}` WMMA GEMM on rotated `(tq_qa, tq_sx, tq_sa)`.
    fn tq_gemm(
        &self,
        c: &mut Dev<'_, '_>,
        tp2: &Tp2State,
        m: u64,
        w: &TqW,
        out: u64,
        ldc: u64,
    ) -> anyhow::Result<()> {
        let (sym, mt) = if m > 32 {
            ("qw4_df2_tq_mt4", 4u64)
        } else if m > 16 {
            ("qw4_df2_tq_mt2", 2u64)
        } else {
            ("qw4_df2_tq_mt1", 1u64)
        };
        c.launch(
            sym,
            [w.n / 16, m.div_ceil(16 * mt), 1],
            256,
            &[
                A::P(tp2.tq_qa),
                A::P(tp2.tq_sx),
                A::P(tp2.tq_sa),
                A::L(i64::try_from(RMAX * self.d)?),
                i(RMAX)?,
                i(w.split1)?,
                i(w.split2)?,
                A::P(w.streams),
                A::P(w.s_eff),
                A::I(i32::from(w.is_t6)),
                A::P(out),
                i(ldc)?,
                i(m)?,
                i(w.n)?,
                i(w.k)?,
            ],
        )
    }

    /// The context store of `m` (<= APR) tap rows staged at `taps` (plane stride APR x D) at
    /// positions ppos[0] + r: fc -> hidden_norm -> per layer K = rope(k_norm(k x)), V = v x (the
    /// unquantized k / v, the oracle's `kc` / `vc`) into the ring.
    pub fn store(&self, c: &mut Dev<'_, '_>, m: u64) -> anyhow::Result<()> {
        self.store_from(c, m, None)
    }

    /// [`Self::store`] whose tap rows come from `src` = (a bf16 [NTAP][rows][D] buffer, rows, row0)
    /// (QW4-DFP-A4: the engine's tap buffer read in place by `qw4_df2_cat5h`, no host stage); `None`
    /// = the f32 rows staged at `taps` (A2's gate, A3's append).
    pub fn store_from(
        &self,
        c: &mut Dev<'_, '_>,
        m: u64,
        src: Option<(u64, u64, u64)>,
    ) -> anyhow::Result<()> {
        self.store_impl(c, m, src, false)
    }

    /// QW4-DFP-B2: the batched append -- the `m` tap rows of `src` (as [`Self::store_from`]), row r
    /// at position `btab` append-position r into context `btab` append-slot r (< 0: skipped; the
    /// rows a verify rejected). Every row's math is [`Self::store_from`]'s (row-independent).
    #[allow(dead_code)]
    pub fn store_batch(
        &self,
        c: &mut Dev<'_, '_>,
        m: u64,
        src: Option<(u64, u64, u64)>,
    ) -> anyhow::Result<()> {
        self.store_impl(c, m, src, true)
    }

    /// QW4-DF2-P2: bytes per context KV ring element (2 = bf16, 4 = f32 control).
    #[must_use]
    pub fn kv_elem_bytes(&self) -> u64 {
        if self.kv_bf16 {
            2
        } else {
            4
        }
    }

    /// QW4-DF2-P2: maximum bytes across all layers' K+V rings for one context (used to size
    /// `pcache`'s snapshot buffer).
    #[must_use]
    pub fn kv_ring_total_bytes(&self) -> u64 {
        2 * NL as u64 * self.cstride
    }

    /// Target layer indices whose attention-side mixer outputs feed this drafter (`t + 1`).
    #[must_use]
    pub fn tap_layers(&self) -> &[u32] {
        &self.tap_layers
    }

    /// Whether this drafter expects the 4-stream HyperConn unweighted mean (`stream_mean = 1`).
    #[must_use]
    pub fn stream_mean(&self) -> bool {
        self.stream_mean
    }

    /// Drafter hidden dimension (`2048` Qwen4, `2560` Flash-Next).
    #[must_use]
    pub fn hidden(&self) -> u64 {
        self.d
    }

    /// QW4-DF2-P2: the `2 * NL` logical device regions holding context `ctx`'s live KV ring rows
    /// for a sequence of length `len` (`min(len, WINDOW)` rows per K/V ring).
    #[must_use]
    pub fn kv_regions(&self, ctx: usize, len: u32) -> Vec<Vec<(u64, u64)>> {
        let rows = u64::from(len).min(WINDOW);
        let elem = self.kv_elem_bytes();
        let off = ctx as u64 * self.cstride;
        let mut out = Vec::with_capacity(2 * NL);
        // TP2 rings with kvh_loc > 1 store heads contiguously as `[kvh_loc][WINDOW][HD]`.
        let head_major = self.tp2.is_some() && self.kvh_loc > 1 && rows < WINDOW;
        for li in 0..NL {
            if rows == 0 {
                out.push(Vec::new());
                out.push(Vec::new());
            } else if head_major {
                let head_stride = WINDOW * HD * elem;
                let head_bytes = rows * HD * elem;
                let mut kr = Vec::with_capacity(self.kvh_loc as usize);
                let mut vr = Vec::with_capacity(self.kvh_loc as usize);
                for h in 0..self.kvh_loc {
                    kr.push((self.kc0[li] + off + h * head_stride, head_bytes));
                    vr.push((self.vc0[li] + off + h * head_stride, head_bytes));
                }
                out.push(kr);
                out.push(vr);
            } else {
                let bytes = rows * self.kvh_loc * HD * elem;
                out.push(vec![(self.kc0[li] + off, bytes)]);
                out.push(vec![(self.vc0[li] + off, bytes)]);
            }
        }
        out
    }

    /// QW4-DF2-P1: compacted batched append for graph capture -- reads `m` rows (padded to an
    /// [`APPEND_BUCKETS`] bucket) via `qw4_df2_cat5h_c` using `btab`'s `T_AROW` source tap row
    /// indices and `T_ASLOT` (< 0 skipped).
    pub fn store_batch_compact(
        &self,
        c: &mut Dev<'_, '_>,
        m: u64,
        taps: u64,
        rows: u64,
    ) -> anyhow::Result<()> {
        self.store_impl_compact(c, m, taps, rows)
    }

    fn store_impl_compact(
        &self,
        c: &mut Dev<'_, '_>,
        m: u64,
        taps: u64,
        rows: u64,
    ) -> anyhow::Result<()> {
        ensure!((1..=APR).contains(&m), "compact store of {m} rows");
        let kv_es = self.kv_elem_bytes();
        let ring_sym = if self.kv_bf16 {
            "qw4_df2_ring_bf16"
        } else {
            "qw4_df2_ring"
        };
        let (ppos, div, slots, arow, sstride) = (
            self.btab + Self::T_APOS,
            1i32,
            self.btab + Self::T_ASLOT,
            self.btab + Self::T_AROW,
            i64::try_from(self.cstride / kv_es)?,
        );
        let d_h = self.d;
        c.launch(
            "qw4_df2_cat5h_c",
            [m, NTAP * d_h / 256, 1],
            256,
            &[
                A::P(taps),
                A::L(i64::try_from(rows * d_h)?),
                A::P(arow),
                A::P(slots),
                A::P(self.acat),
            ],
        )?;
        if let Some((tp2, fc_tq)) = self
            .tp2
            .as_ref()
            .and_then(|t| t.fc_tq.as_ref().map(|w| (t, w)))
        {
            c.launch(
                "qw4_df2_rot128_q8",
                [m, 1, 1],
                256,
                &[
                    A::P(self.acat),
                    i(NTAP * d_h)?,
                    i(NTAP * d_h)?,
                    A::P(fc_tq.sig[0]),
                    A::P(tp2.tq_qa),
                    A::P(tp2.tq_sx),
                    A::P(tp2.tq_sa),
                ],
            )?;
            self.tq_gemm(c, tp2, m, fc_tq, self.ax, d_h)?;
        } else {
            self.gl(c, self.acat, m, NTAP * d_h, &[(&self.fc, self.ax, d_h)])?;
        }
        c.launch(
            "qw4_df2_rms",
            [m, 1, 1],
            256,
            &[
                A::P(self.ax),
                i(d_h)?,
                A::P(self.hn),
                A::P(self.axn),
                i(d_h)?,
                A::F(self.eps),
            ],
        )?;
        if let Some(tp2) = self.tp2.as_ref() {
            let kv_n = NL as u64 * 2 * tp2.kvh_loc * HD;
            self.mv(c, self.axn, d_h, m, &tp2.kv5, tp2.kv5_buf, kv_n)?;
            let (ring5_sym, ring5_z) = if tp2.kvh_loc == 1 {
                ("qw4_df2_hnr_ring5_bf16", 1u64)
            } else if tp2.kvh_loc == 2 {
                ("qw4_df2_hnr_ring5_bf16_kvh2", 2u64)
            } else {
                ("qw4_df2_hnr_ring5_bf16", tp2.kvh_loc)
            };
            return c.launch(
                ring5_sym,
                [m, NL as u64, ring5_z],
                64,
                &[
                    A::P(tp2.kv5_buf),
                    A::P(tp2.kn5),
                    A::P(tp2.kc_all),
                    A::P(tp2.vc_all),
                    A::L(tp2.lstride_u16),
                    A::L(sstride),
                    A::P(ppos),
                    A::I(div),
                    A::P(slots),
                    A::F(self.theta),
                    A::F(self.eps),
                ],
            );
        }
        let row = self.kvh * HD;
        for (li, lw) in self.l.iter().enumerate() {
            self.mv(c, self.axn, d_h, m, &lw.kb, self.ak, row)?;
            self.mv(c, self.axn, d_h, m, &lw.vb, self.av, row)?;
            c.launch(
                "qw4_df2_hnr",
                [m, self.kvh, 1],
                64,
                &[
                    A::P(self.ak),
                    i(row)?,
                    A::P(lw.kn),
                    A::P(ppos),
                    A::I(div),
                    A::I(0),
                    A::F(self.theta),
                    A::F(self.eps),
                ],
            )?;
            for (src, dst) in [(self.ak, self.kc0[li]), (self.av, self.vc0[li])] {
                c.launch(
                    ring_sym,
                    [m, row / 256, 1],
                    256,
                    &[
                        A::P(src),
                        i(row)?,
                        A::P(dst),
                        A::L(sstride),
                        i(row)?,
                        A::P(ppos),
                        A::I(div),
                        A::I(0),
                        A::P(slots),
                    ],
                )?;
            }
        }
        Ok(())
    }

    fn store_impl(
        &self,
        c: &mut Dev<'_, '_>,
        m: u64,
        src: Option<(u64, u64, u64)>,
        batch: bool,
    ) -> anyhow::Result<()> {
        ensure!((1..=APR).contains(&m), "store of {m} rows");
        let kv_es = self.kv_elem_bytes();
        let ring_sym = if self.kv_bf16 {
            "qw4_df2_ring_bf16"
        } else {
            "qw4_df2_ring"
        };
        // (positions, div, slots, the ring bases, the context stride in elements)
        let (ppos, div, slots, sstride) = if batch {
            (
                self.btab + Self::T_APOS,
                1i32,
                self.btab + Self::T_ASLOT,
                i64::try_from(self.cstride / kv_es)?,
            )
        } else {
            (self.ppos, 1 << 30, 0, 0)
        };
        let d_h = self.d;
        if let Some(tp2) = self.tp2.as_ref() {
            if let Some(fc_tq) = tp2.fc_tq.as_ref() {
                let (taps_bf16, taps_f32, plane, row0) = match src {
                    Some((b, rows, r0)) => (b, 0u64, rows * d_h, r0),
                    None => (0u64, self.taps, APR * d_h, 0),
                };
                c.launch(
                    "qw4_df2_cat5_rot128_q8",
                    [m, 1, 1],
                    256,
                    &[
                        A::P(taps_bf16),
                        A::P(taps_f32),
                        A::L(i64::try_from(plane)?),
                        A::I(i32::try_from(row0)?),
                        A::P(fc_tq.sig[0]),
                        A::P(tp2.tq_qa),
                        A::P(tp2.tq_sx),
                        A::P(tp2.tq_sa),
                    ],
                )?;
                self.tq_gemm(c, tp2, m, fc_tq, self.ax, d_h)?;
            } else {
                let (sym, taps, plane, row0) = match src {
                    Some((b, rows, r0)) => ("qw4_df2_cat5h", b, rows * d_h, r0),
                    None => ("qw4_df2_cat5", self.taps, APR * d_h, 0),
                };
                c.launch(
                    sym,
                    [m, NTAP * d_h / 256, 1],
                    256,
                    &[
                        A::P(taps),
                        A::L(i64::try_from(plane)?),
                        A::I(i32::try_from(row0)?),
                        A::P(self.acat),
                    ],
                )?;
                self.gl(c, self.acat, m, NTAP * d_h, &[(&self.fc, self.ax, d_h)])?;
            }
        } else {
            let (sym, taps, plane, row0) = match src {
                Some((b, rows, r0)) => ("qw4_df2_cat5h", b, rows * d_h, r0),
                None => ("qw4_df2_cat5", self.taps, APR * d_h, 0),
            };
            c.launch(
                sym,
                [m, NTAP * d_h / 256, 1],
                256,
                &[
                    A::P(taps),
                    A::L(i64::try_from(plane)?),
                    A::I(i32::try_from(row0)?),
                    A::P(self.acat),
                ],
            )?;
            self.gl(c, self.acat, m, NTAP * d_h, &[(&self.fc, self.ax, d_h)])?;
        }
        c.launch(
            "qw4_df2_rms",
            [m, 1, 1],
            256,
            &[
                A::P(self.ax),
                i(d_h)?,
                A::P(self.hn),
                A::P(self.axn),
                i(d_h)?,
                A::F(self.eps),
            ],
        )?;
        if let Some(tp2) = self.tp2.as_ref() {
            let kv_n = NL as u64 * 2 * tp2.kvh_loc * HD;
            self.mv(c, self.axn, d_h, m, &tp2.kv5, tp2.kv5_buf, kv_n)?;
            let (kc_base, vc_base) = if batch {
                (tp2.kc_all, tp2.vc_all)
            } else {
                (
                    tp2.kc_all + self.cur_ctx * self.cstride,
                    tp2.vc_all + self.cur_ctx * self.cstride,
                )
            };
            let (ring5_sym, ring5_z) = if tp2.kvh_loc == 1 {
                ("qw4_df2_hnr_ring5_bf16", 1u64)
            } else if tp2.kvh_loc == 2 {
                ("qw4_df2_hnr_ring5_bf16_kvh2", 2u64)
            } else {
                ("qw4_df2_hnr_ring5_bf16", tp2.kvh_loc)
            };
            return c.launch(
                ring5_sym,
                [m, NL as u64, ring5_z],
                64,
                &[
                    A::P(tp2.kv5_buf),
                    A::P(tp2.kn5),
                    A::P(kc_base),
                    A::P(vc_base),
                    A::L(tp2.lstride_u16),
                    A::L(sstride),
                    A::P(ppos),
                    A::I(div),
                    A::P(slots),
                    A::F(self.theta),
                    A::F(self.eps),
                ],
            );
        }
        let row = self.kvh * HD;
        for (li, lw) in self.l.iter().enumerate() {
            self.mv(c, self.axn, d_h, m, &lw.kb, self.ak, row)?;
            self.mv(c, self.axn, d_h, m, &lw.vb, self.av, row)?;
            c.launch(
                "qw4_df2_hnr",
                [m, self.kvh, 1],
                64,
                &[
                    A::P(self.ak),
                    i(row)?,
                    A::P(lw.kn),
                    A::P(ppos),
                    A::I(div),
                    A::I(0),
                    A::F(self.theta),
                    A::F(self.eps),
                ],
            )?;
            let (kd, vd) = if batch {
                (self.kc0[li], self.vc0[li])
            } else {
                (self.kc[li], self.vc[li])
            };
            for (src, dst) in [(self.ak, kd), (self.av, vd)] {
                c.launch(
                    ring_sym,
                    [m, row / 256, 1],
                    256,
                    &[
                        A::P(src),
                        i(row)?,
                        A::P(dst),
                        A::L(sstride),
                        i(row)?,
                        A::P(ppos),
                        A::I(div),
                        A::I(0),
                        A::P(slots),
                    ],
                )?;
            }
        }
        Ok(())
    }

    /// The head of `k` draft rows (`out`): the candidates + unary scores of each row's top 16 into
    /// `cand` / `unary`. `int2` = A2b's screen + exact rerank; else A2's whole-vocab bf16 GEMV.
    pub fn head(&self, c: &mut Dev<'_, '_>, k: u64, int2: bool) -> anyhow::Result<()> {
        if !int2 {
            self.mv(c, self.out, D, k, &self.head, self.lg, VOCAB)?;
            return c.launch(
                "qw4_df2_top16",
                [k, 1, 1],
                256,
                &[
                    A::P(self.lg),
                    i(VOCAB)?,
                    i(VOCAB)?,
                    A::P(0),
                    A::P(self.cand),
                    A::P(self.unary),
                ],
            );
        }
        use saber_kernels::fn33::{nblk, KC};
        let h = self.i2.as_ref().context("the int2 screen is not loaded")?;
        let nb = u64::from(nblk(VOCAB as u32));
        let nbk = nb * u64::from(KC);
        if let Some(w8) = &h.w8 {
            ensure!(k <= RMAX, "{k} rows past the W8 screen's scratch");
            // A2c: the W8A8 screen's logits into `lg`, then each 64-column block's top 8
            self.gl(c, self.out, k, D, &[(w8, self.lg, VOCAB)])?;
            c.launch(
                "qw4_df2_blk8",
                [nb, k, 1],
                32,
                &[
                    A::P(self.lg),
                    i(VOCAB)?,
                    i(VOCAB)?,
                    i(nb)?,
                    A::P(h.bmax),
                    A::P(h.bidx),
                    i(W8_KC)?,
                ],
            )?;
            return self.screen_tail(c, k, nb * W8_KC);
        }
        ensure!(k <= XR, "{k} rows past the screen's tile");
        self.int2_screen(c, k)?;
        self.screen_tail(c, k, nbk)
    }

    /// A2b's int2 screen of `k` rows: bf16 rows, group sums, the scorer's block top 8 (bmax / bidx).
    fn int2_screen(&self, c: &mut Dev<'_, '_>, k: u64) -> anyhow::Result<()> {
        use saber_kernels::fn33::{nblk, ng_at, row_bytes_at};
        let h = self.i2.as_ref().context("the int2 screen is not loaded")?;
        let ng = ng_at(D as usize) as u64;
        let nb = u64::from(nblk(VOCAB as u32));
        c.launch(
            "qw4_df2_f2bf",
            [(k * D).div_ceil(256), 1, 1],
            256,
            &[A::P(self.out), A::P(h.xb), i(k * D)?],
        )?;
        c.launch(
            "dflash_head_group_sum_g128",
            [(XR * ng).div_ceil(8), 1, 1],
            256,
            &[A::P(h.xb), A::P(h.xs), i(XR)?, i(D)?, i(ng)?],
        )?;
        c.launch(
            "dflash_draft_head_int2_m16n64x2g128_lx_topk",
            [nb.div_ceil(2), 1, 1],
            128,
            &[
                A::P(h.xb),
                A::P(h.xs),
                A::P(h.wq),
                A::P(h.s),
                A::P(h.zs),
                A::P(h.y),
                A::P(h.bmax),
                A::P(h.bidx),
                i(XR)?,
                i(VOCAB)?,
                i(D)?,
                i(row_bytes_at(D as usize) as u64)?,
                i(ng)?,
                i(ng)?,
                i(nb)?,
            ],
        )
    }

    /// The screen's tail (both forms): the top 80 block maxima -> their columns -> the exact bf16
    /// rerank -> top 16 into `cand` / `unary`.
    fn screen_tail(&self, c: &mut Dev<'_, '_>, k: u64, nbk: u64) -> anyhow::Result<()> {
        let h = self.i2.as_ref().context("the screen is not loaded")?;
        // A2c: the W8 screen keeps 128 candidates (its 80 missed the true top 16 on ~4 % of rows)
        let (kk, gather) = if h.w8.is_some() {
            (W8_SCREEN_K, "qw4_df2_gather128")
        } else {
            (SCREEN_K, "dflash_topk_f32_gather_k80")
        };
        c.launch(
            "dflash_topk_f32_thresh_k80",
            [k, 1, 1],
            1024,
            &[A::P(h.bmax), A::P(h.thresh), i(k)?, i(nbk)?, i(kk)?],
        )?;
        c.launch(
            gather,
            [k, 1, 1],
            1024,
            &[
                A::P(h.bmax),
                A::P(h.thresh),
                A::P(h.vals),
                A::P(h.pos),
                i(k)?,
                i(nbk)?,
                i(kk)?,
            ],
        )?;
        c.launch(
            "dflash_head_cand_gather",
            [(k * kk).div_ceil(256), 1, 1],
            256,
            &[
                A::P(h.bidx),
                A::P(h.pos),
                A::P(h.cid),
                i(k)?,
                i(nbk)?,
                i(kk)?,
            ],
        )?;
        c.launch(
            "qw4_df2_rerank16",
            [k, 1, 1],
            256,
            &[
                A::P(self.out),
                i(D)?,
                A::P(self.head.addr),
                i(D)?,
                A::P(h.cid),
                i(kk)?,
                A::P(self.cand),
                A::P(self.unary),
            ],
        )
    }

    /// A2c diagnostic: the int2 screen's FULL scores (`..._lx`, not `_topk`) of the `k` rows of
    /// `h.xb` (the last int2 [`Self::head`]'s inputs) as f32, rows of VOCAB; + the screen's 80
    /// candidate ids a row.
    fn screen_diag(&self, c: &mut Dev<'_, '_>, k: u64) -> anyhow::Result<(Vec<f32>, Vec<i32>)> {
        use saber_kernels::fn33::{nblk, ng_at, row_bytes_at};
        let h = self.i2.as_ref().context("the int2 screen is not loaded")?;
        let cid: Vec<i32> = c
            .read(h.cid, k * SCREEN_K * 4)?
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let ng = ng_at(D as usize) as u64;
        let nb = u64::from(nblk(VOCAB as u32));
        c.launch(
            "dflash_draft_head_int2_m16n64x2g128_lx",
            [nb.div_ceil(2), 1, 1],
            128,
            &[
                A::P(h.xb),
                A::P(h.xs),
                A::P(h.wq),
                A::P(h.s),
                A::P(h.zs),
                A::P(h.y),
                A::P(h.bmax),
                A::P(h.bidx),
                i(XR)?,
                i(VOCAB)?,
                i(D)?,
                i(row_bytes_at(D as usize) as u64)?,
                i(ng)?,
                i(ng)?,
                i(nb)?,
            ],
        )?;
        let y: Vec<f32> = c
            .read(h.y, k * VOCAB * 2)?
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect();
        Ok((y, cid))
    }

    /// The block pass at b1 (anchor position = ppos[1], anchor id = ptoks[0], `hres` written): the
    /// 7 drafts + their top-1 probabilities into `ptoks`. `marks` = events recorded after the layers
    /// and after the head GEMM (the timing split).
    #[allow(clippy::too_many_lines)]
    pub fn round(
        &self,
        c: &mut Dev<'_, '_>,
        marks: Option<(&Event, &Event)>,
    ) -> anyhow::Result<()> {
        let m = BLOCK;
        let k = BLOCK - 1;
        let pp = self.ppos + 4;
        let (kstride, scale) = (0i64, (HD as f32).powf(-0.5));
        for (li, lw) in self.l.iter().enumerate() {
            c.launch(
                "qw4_df2_rms",
                [m, 1, 1],
                256,
                &[
                    A::P(self.hres),
                    i(D)?,
                    A::P(lw.ln1),
                    A::P(self.n1),
                    i(D)?,
                    A::F(self.eps),
                ],
            )?;
            self.mvp(c, self.n1, D, m, &lw.kpa, self.ca, CP)?;
            let conv =
                |c: &mut Dev<'_, '_>, x: u64, cf: u64, base: u64, side: i32, out: u64, acc: i32| {
                    c.launch(
                        "qw4_df2_conv",
                        [m, D / 256, 1],
                        256,
                        &[
                            A::P(x),
                            i(D)?,
                            A::P(cf),
                            A::P(base),
                            A::I(side),
                            A::P(out),
                            i(D)?,
                            A::I(acc),
                        ],
                    )
                };
            conv(c, self.n1, self.ca, lw.ba, 0, self.a, 0)?;
            self.gl(
                c,
                self.a,
                m,
                D,
                &[
                    (&lw.q, self.q, HQ * HD),
                    (&lw.k, self.kk, KVH * HD),
                    (&lw.v, self.vv, KVH * HD),
                ],
            )?;
            for (buf, nh, g) in [(self.q, HQ, lw.qn), (self.kk, KVH, lw.kn)] {
                c.launch(
                    "qw4_df2_hnr",
                    [m, nh, 1],
                    64,
                    &[
                        A::P(buf),
                        i(nh * HD)?,
                        A::P(g),
                        A::P(pp),
                        i(BLOCK)?,
                        A::I(0),
                        A::F(THETA),
                        A::F(self.eps),
                    ],
                )?;
            }
            c.launch(
                if self.kv_bf16 {
                    "qw4_df2_attn4_bf16"
                } else if self.fast {
                    "qw4_df2_attn4"
                } else {
                    "qw4_df2_attn"
                },
                [m, HQ, 1],
                256,
                &[
                    A::P(self.q),
                    i(HQ * HD)?,
                    A::P(self.kc[li]),
                    A::P(self.vc[li]),
                    A::L(kstride),
                    A::P(self.kk),
                    A::P(self.vv),
                    i(KVH * HD)?,
                    A::P(pp),
                    A::P(0),
                    A::P(self.o),
                    i(HQ * HD)?,
                    A::F(scale),
                ],
            )?;
            self.gl(c, self.o, m, HQ * HD, &[(&lw.o, self.t, D)])?;
            conv(c, self.t, self.ca, lw.ba, 1, self.hres, 1)?;
            c.launch(
                "qw4_df2_rms",
                [m, 1, 1],
                256,
                &[
                    A::P(self.hres),
                    i(D)?,
                    A::P(lw.ln2),
                    A::P(self.n1),
                    i(D)?,
                    A::F(self.eps),
                ],
            )?;
            self.mvp(c, self.n1, D, m, &lw.kpm, self.ca, CP)?;
            conv(c, self.n1, self.ca, lw.bm, 0, self.a, 0)?;
            self.gl(
                c,
                self.a,
                m,
                D,
                &[(&lw.gate, self.g, FF), (&lw.up, self.u, FF)],
            )?;
            c.launch(
                "ink_dr_silu_mul",
                [256, 1, 1],
                256,
                &[A::P(self.g), A::P(self.u), A::L(i64::try_from(m * FF)?)],
            )?;
            self.gl(c, self.g, m, FF, &[(&lw.down, self.t, D)])?;
            conv(c, self.t, self.ca, lw.bm, 1, self.hres, 1)?;
        }
        // the draft rows 1..7, final norm, head, top 16, the selector, the walk
        c.launch(
            "qw4_df2_rms",
            [k, 1, 1],
            256,
            &[
                A::P(self.hres + D * 4),
                i(D)?,
                A::P(self.norm),
                A::P(self.out),
                i(D)?,
                A::F(self.eps),
            ],
        )?;
        if let Some((e, _)) = marks {
            c.hip.record_event(e, &c.st)?;
        }
        self.head(c, k, self.i2.is_some())?;
        if let Some((_, e)) = marks {
            c.hip.record_event(e, &c.st)?;
        }
        self.mvp(c, self.out, D, k, &self.hp, self.hpf, RANK)?;
        c.launch(
            "qw4_df2_f2bf",
            [(k * RANK).div_ceil(256), 1, 1],
            256,
            &[A::P(self.hpf), A::P(self.hpb), i(k * RANK)?],
        )?;
        c.launch(
            "dflash_selector_score_r256_k16",
            [k, 1, 1],
            32,
            &[
                A::P(self.pcb),
                A::P(self.scb),
                A::P(self.cand),
                A::P(self.ptoks),
                A::P(self.unary),
                A::P(self.hpb),
                A::P(self.scores),
                i(k)?,
                i(k)?,
                i(RANK)?,
                i(TOPK)?,
            ],
        )?;
        c.launch(
            "qw4_df2_walk",
            [1, 1, 1],
            32,
            &[
                A::P(self.scores),
                A::P(self.cand),
                i(k)?,
                A::F(CAP),
                A::P(self.ptoks),
                A::I(16),
            ],
        )
    }
}

impl Df2 {
    /// QW4-DFP-B2 / WS-5 table offsets in `btab` (bytes).
    pub const T_POS: u64 = 0;
    pub const T_SLOT: u64 = 4 * MB;
    pub const T_PTOKS: u64 = 8 * MB;
    pub const T_COUPLE: u64 = 4 * (MB + MB + MB * 16);
    pub const T_ANCH: u64 = Self::T_COUPLE + 4 * MB * 5;
    pub const T_APOS: u64 = Self::T_ANCH + 4 * MB;
    pub const T_ASLOT: u64 = Self::T_APOS + 4 * APR;
    pub const T_AROW: u64 = Self::T_ASLOT + 4 * APR;

    /// QW4-DFP-B2: the single-sequence paths (`store`, `round`) read / write context `s`.
    pub fn point(&mut self, s: u64) -> anyhow::Result<()> {
        ensure!(s < self.nslots, "df2: context {s} past {}", self.nslots);
        self.cur_ctx = s;
        for li in 0..NL {
            self.kc[li] = self.kc0[li] + s * self.cstride;
            self.vc[li] = self.vc0[li] + s * self.cstride;
        }
        Ok(())
    }

    /// QW4-DFP-B2: the batched round of `nseq` sequences (<= `MB`) drafting all `BLOCK - 1` tokens.
    #[allow(dead_code)]
    pub fn round_b(&self, c: &mut Dev<'_, '_>, nseq: u64) -> anyhow::Result<()> {
        self.round_b_k(c, nseq, BLOCK - 1, false)
    }

    /// QW4-DF2-P1: [`Self::round_b`] trimmed to `k_out` (`1..=BLOCK - 1`) draft positions for the
    /// head, selector and walk (bit-exact for `1..=k_out` because `qw4_df2_walk` is left-to-right
    /// greedy), with optional on-card `qw4_df2_emb_fill` from `anch_bf16` + `mask_dev`.
    #[allow(clippy::too_many_lines)]
    pub fn round_b_k(
        &self,
        c: &mut Dev<'_, '_>,
        nseq: u64,
        k_out: u64,
        emb_on_card: bool,
    ) -> anyhow::Result<()> {
        if let Some(tp2) = self.tp2.as_ref() {
            return self.round_b_k_tp2(c, tp2, nseq, k_out, emb_on_card);
        }
        ensure!(
            (1..=MB).contains(&nseq) && (1..=BLOCK - 1).contains(&k_out) && self.lg != 0,
            "df2: a batched round of {nseq} x k {k_out}"
        );
        let m = nseq * BLOCK;
        let k = k_out;
        let rows = nseq * k;
        let (pp, slots, ptoks, anch) = (
            self.btab + Self::T_POS,
            self.btab + Self::T_SLOT,
            self.btab + Self::T_PTOKS,
            self.btab + Self::T_ANCH,
        );
        if emb_on_card {
            c.launch(
                "qw4_df2_emb_fill",
                [m, D / 256, 1],
                256,
                &[A::P(self.anch_bf16), A::P(self.mask_dev), A::P(self.hres)],
            )?;
        }
        let scale = (HD as f32).powf(-0.5);
        let sstride = i64::try_from(self.cstride / self.kv_elem_bytes())?;
        let attn_sym = if self.kv_bf16 {
            "qw4_df2_attn4_bf16"
        } else {
            "qw4_df2_attn4"
        };
        for (li, lw) in self.l.iter().enumerate() {
            c.launch(
                "qw4_df2_rms",
                [m, 1, 1],
                256,
                &[
                    A::P(self.hres),
                    i(D)?,
                    A::P(lw.ln1),
                    A::P(self.n1),
                    i(D)?,
                    A::F(self.eps),
                ],
            )?;
            self.mvp(c, self.n1, D, m, &lw.kpa, self.ca, CP)?;
            let conv =
                |c: &mut Dev<'_, '_>, x: u64, cf: u64, base: u64, side: i32, out: u64, acc: i32| {
                    c.launch(
                        "qw4_df2_conv",
                        [m, D / 256, 1],
                        256,
                        &[
                            A::P(x),
                            i(D)?,
                            A::P(cf),
                            A::P(base),
                            A::I(side),
                            A::P(out),
                            i(D)?,
                            A::I(acc),
                        ],
                    )
                };
            conv(c, self.n1, self.ca, lw.ba, 0, self.a, 0)?;
            self.gl(
                c,
                self.a,
                m,
                D,
                &[
                    (&lw.q, self.q, HQ * HD),
                    (&lw.k, self.kk, KVH * HD),
                    (&lw.v, self.vv, KVH * HD),
                ],
            )?;
            for (buf, nh, g) in [(self.q, HQ, lw.qn), (self.kk, KVH, lw.kn)] {
                c.launch(
                    "qw4_df2_hnr",
                    [m, nh, 1],
                    64,
                    &[
                        A::P(buf),
                        i(nh * HD)?,
                        A::P(g),
                        A::P(pp),
                        i(BLOCK)?,
                        A::I(0),
                        A::F(THETA),
                        A::F(self.eps),
                    ],
                )?;
            }
            ensure!(self.fast, "df2: the batched round runs A2b's layer kernels");
            c.launch(
                attn_sym,
                [m, HQ, 1],
                256,
                &[
                    A::P(self.q),
                    i(HQ * HD)?,
                    A::P(self.kc0[li]),
                    A::P(self.vc0[li]),
                    A::L(sstride),
                    A::P(self.kk),
                    A::P(self.vv),
                    i(KVH * HD)?,
                    A::P(pp),
                    A::P(slots),
                    A::P(self.o),
                    i(HQ * HD)?,
                    A::F(scale),
                ],
            )?;
            self.gl(c, self.o, m, HQ * HD, &[(&lw.o, self.t, D)])?;
            conv(c, self.t, self.ca, lw.ba, 1, self.hres, 1)?;
            c.launch(
                "qw4_df2_rms",
                [m, 1, 1],
                256,
                &[
                    A::P(self.hres),
                    i(D)?,
                    A::P(lw.ln2),
                    A::P(self.n1),
                    i(D)?,
                    A::F(self.eps),
                ],
            )?;
            self.mvp(c, self.n1, D, m, &lw.kpm, self.ca, CP)?;
            conv(c, self.n1, self.ca, lw.bm, 0, self.a, 0)?;
            self.gl(
                c,
                self.a,
                m,
                D,
                &[(&lw.gate, self.g, FF), (&lw.up, self.u, FF)],
            )?;
            c.launch(
                "ink_dr_silu_mul",
                [256, 1, 1],
                256,
                &[A::P(self.g), A::P(self.u), A::L(i64::try_from(m * FF)?)],
            )?;
            self.gl(c, self.g, m, FF, &[(&lw.down, self.t, D)])?;
            conv(c, self.t, self.ca, lw.bm, 1, self.hres, 1)?;
        }
        // every block's draft rows 1..7 -> `t`, final norm -> `out`
        c.launch(
            "qw4_df2_rows",
            [rows, D / 256, 1],
            256,
            &[A::P(self.hres), A::P(self.t), i(k)?],
        )?;
        c.launch(
            "qw4_df2_rms",
            [rows, 1, 1],
            256,
            &[
                A::P(self.t),
                i(D)?,
                A::P(self.norm),
                A::P(self.out),
                i(D)?,
                A::F(self.eps),
            ],
        )?;
        self.head(c, rows, self.i2.is_some())?;
        self.mvp(c, self.out, self.d, rows, &self.hp, self.hpf, RANK)?;
        c.launch(
            "qw4_df2_f2bf",
            [(rows * RANK).div_ceil(256), 1, 1],
            256,
            &[A::P(self.hpf), A::P(self.hpb), i(rows * RANK)?],
        )?;
        c.launch(
            "qw4_df2_pick",
            [1, 1, 1],
            64,
            &[A::P(ptoks), A::I(16), A::P(anch), i(nseq)?],
        )?;
        c.launch(
            "dflash_selector_score_r256_k16",
            [rows, 1, 1],
            32,
            &[
                A::P(self.pcb),
                A::P(self.scb),
                A::P(self.cand),
                A::P(anch),
                A::P(self.unary),
                A::P(self.hpb),
                A::P(self.scores),
                i(rows)?,
                i(k)?,
                i(RANK)?,
                i(TOPK)?,
            ],
        )?;
        c.launch(
            "qw4_df2_walk",
            [nseq, 1, 1],
            32,
            &[
                A::P(self.scores),
                A::P(self.cand),
                i(k)?,
                A::F(CAP),
                A::P(ptoks),
                A::I(16),
            ],
        )
    }

    /// QW4-DF2 Phase 2 (WS-3 + WS-4): TP=2 fused drafter layers + shared target FP8 `t8_head` +
    /// fine-grained P2P top-16 merge. Rank 1 stops after `qw4_df2_top16_p2p_send`; Rank 0 merges
    /// top-16 and runs the selector + greedy walk.
    #[allow(clippy::too_many_lines)]
    fn round_b_k_tp2(
        &self,
        c: &mut Dev<'_, '_>,
        tp2: &Tp2State,
        nseq: u64,
        k_out: u64,
        emb_on_card: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=MB).contains(&nseq) && (1..=BLOCK - 1).contains(&k_out),
            "df2 tp2: a batched round of {nseq} x k {k_out}"
        );
        let m = nseq * BLOCK;
        let k = k_out;
        let rows = nseq * k;
        let (pp, slots, ptoks, anch) = (
            self.btab + Self::T_POS,
            self.btab + Self::T_SLOT,
            self.btab + Self::T_PTOKS,
            self.btab + Self::T_ANCH,
        );
        let d_h = self.d;
        let cp = self.cp;
        if emb_on_card {
            c.launch(
                "qw4_df2_emb_fill",
                [m, d_h / 256, 1],
                256,
                &[A::P(self.anch_bf16), A::P(self.mask_dev), A::P(self.hres)],
            )?;
        }
        let scale = (HD as f32).powf(-0.5);
        let sstride = i64::try_from(self.cstride / 2)?;
        let hq_loc = tp2.hq_loc;
        let kvh_loc = tp2.kvh_loc;
        let ff_loc = tp2.ff_loc;
        let qkv_ld = (hq_loc + 2 * kvh_loc) * HD;
        let ar_slot_u32 = i64::try_from(RMAX * d_h / 2)?;
        let ar_conv = |c: &mut Dev<'_, '_>,
                       src: u64,
                       cf: u64,
                       base: u64,
                       gain: u64,
                       out: u64|
         -> anyhow::Result<()> {
            if tp2.body_tp == 2 {
                let ipc = tp2.ipc.as_ref().context("df2 tp2: missing ipc for body_tp=2")?;
                c.launch(
                    "qw4_df2_ar_conv_rms",
                    [m, 1, 1],
                    256,
                    &[
                        A::P(src),
                        A::P(ipc.peer_addr),
                        A::P(ipc.my_addr),
                        A::P(ipc.peer_addr + IPC_FLAGS_OFF),
                        A::P(ipc.my_addr + IPC_FLAGS_OFF),
                        A::P(ipc.ctr),
                        A::L(ar_slot_u32),
                        A::I(ipc.rank as i32),
                        A::P(cf),
                        A::P(base),
                        A::P(self.hres),
                        A::P(gain),
                        A::P(out),
                        A::F(self.eps),
                    ],
                )
            } else {
                c.launch(
                    "qw4_df2_conv_rms",
                    [m, 1, 1],
                    256,
                    &[
                        A::P(src),
                        A::P(cf),
                        A::P(base),
                        A::P(self.hres),
                        A::P(gain),
                        A::P(out),
                        A::F(self.eps),
                    ],
                )
            }
        };
        // Layer 0 input RMSNorm; layers 1..NL fuse previous layer's `conv(side=1, acc=1) + rms`.
        c.launch(
            "qw4_df2_rms",
            [m, 1, 1],
            256,
            &[
                A::P(self.hres),
                i(d_h)?,
                A::P(self.l[0].ln1),
                A::P(self.n1),
                i(d_h)?,
                A::F(self.eps),
            ],
        )?;
        for (li, (lw, tl)) in self.l.iter().zip(&tp2.layers).enumerate() {
            self.mvp(c, self.n1, d_h, m, &lw.kpa, self.ca, cp)?;
            if let Some(tq) = tl.tq.as_ref() {
                c.launch(
                    "qw4_df2_conv_rot128_q8_n",
                    [m, 1, 1],
                    256,
                    &[
                        A::P(self.n1),
                        i(d_h)?,
                        A::P(self.ca),
                        A::P(lw.ba),
                        A::P(tq.qkv.sig[0]),
                        A::P(tq.qkv.sig[1]),
                        A::P(tq.qkv.sig[2]),
                        A::I(3),
                        A::P(tp2.tq_qa),
                        A::P(tp2.tq_sx),
                        A::P(tp2.tq_sa),
                        A::L(i64::try_from(RMAX * d_h)?),
                        i(RMAX)?,
                    ],
                )?;
                self.tq_gemm(c, tp2, m, &tq.qkv, tp2.qkv_buf, qkv_ld)?;
            } else {
                c.launch(
                    "qw4_df2_conv_q8",
                    [m, d_h / 256, 1],
                    256,
                    &[
                        A::P(self.n1),
                        i(d_h)?,
                        A::P(self.ca),
                        A::P(lw.ba),
                        A::P(self.iqa),
                        A::P(self.isa),
                    ],
                )?;
                self.gl_q(c, m, d_h, &tl.qkv, tp2.qkv_buf, qkv_ld)?;
            }
            c.launch(
                "qw4_df2_qkv_hnr",
                [m, hq_loc + kvh_loc, 1],
                64,
                &[
                    A::P(tp2.qkv_buf),
                    i(qkv_ld)?,
                    i(hq_loc)?,
                    A::P(lw.qn),
                    A::P(lw.kn),
                    A::P(pp),
                    i(BLOCK)?,
                    A::F(self.theta),
                    A::F(self.eps),
                ],
            )?;
            let bk = tp2.qkv_buf + hq_loc * HD * 4;
            let bv = bk + kvh_loc * HD * 4;
            // QW4-W8c: WMMA BF16 split-S attention (GQA-8 128 lanes for Qwen4; GQA-4 64 lanes for Flash-Next).
            let attn_splits: u64 = if nseq <= 4 { 16 } else { 8 };
            let (split_sym, split_z, split_thr, red_rot_sym, red_sym) = if d_h == 2560 {
                ensure!(
                    kvh_loc == 4 && hq_loc == 16,
                    "Flash-Next DF2 WMMA attention requires TP=2 (hq_loc=16, kvh_loc=4), got {hq_loc}/{kvh_loc}"
                );
                (
                    "qw4_df2_attn_wmma_split",
                    4u64,
                    64u32,
                    "qw4_df2_attn_wmma_reduce_rot128_q8",
                    "qw4_df2_attn_wmma_reduce",
                )
            } else if tp2.body_tp == 1 {
                (
                    "qw4_df2_attn_wmma_split_kvh2",
                    2u64,
                    128u32,
                    "qw4_df2_attn_wmma_reduce_rot128_q8_kvh2",
                    "qw4_df2_attn_wmma_reduce_kvh2",
                )
            } else {
                (
                    "qw4_df2_attn_wmma_split",
                    1u64,
                    128u32,
                    "qw4_df2_attn_wmma_reduce_rot128_q8",
                    "qw4_df2_attn_wmma_reduce",
                )
            };
            c.launch(
                split_sym,
                [nseq, attn_splits, split_z],
                split_thr,
                &[
                    A::P(tp2.qkv_buf),
                    i(qkv_ld)?,
                    A::P(self.kc0[li]),
                    A::P(self.vc0[li]),
                    A::L(sstride),
                    A::P(bk),
                    A::P(bv),
                    i(qkv_ld)?,
                    A::P(pp),
                    A::P(slots),
                    A::P(tp2.attn_part_o),
                    A::P(tp2.attn_part_ml),
                    i(attn_splits)?,
                    A::F(scale),
                ],
            )?;
            if let Some(tq) = tl.tq.as_ref() {
                // QW4-W10a: Fused attn_wmma_reduce + rot128_q8 (saves 5 launches & 5 global round-trips).
                c.launch(
                    red_rot_sym,
                    [m, 1, 1],
                    256,
                    &[
                        A::P(tp2.attn_part_o),
                        A::P(tp2.attn_part_ml),
                        i(attn_splits)?,
                        A::P(tq.o.sig[0]),
                        A::P(tp2.tq_qa),
                        A::P(tp2.tq_sx),
                        A::P(tp2.tq_sa),
                    ],
                )?;
                self.tq_gemm(c, tp2, m, &tq.o, tp2.t_part, d_h)?;
            } else {
                c.launch(
                    red_sym,
                    [m, 1, 1],
                    256,
                    &[
                        A::P(tp2.attn_part_o),
                        A::P(tp2.attn_part_ml),
                        A::P(self.o),
                        i(hq_loc * HD)?,
                        i(attn_splits)?,
                    ],
                )?;
                self.gl(c, self.o, m, hq_loc * HD, &[(&tl.o, tp2.t_part, d_h)])?;
            }
            ar_conv(c, tp2.t_part, self.ca, lw.ba, lw.ln2, self.n1)?;
            self.mvp(c, self.n1, d_h, m, &lw.kpm, self.ca, cp)?;
            if let Some(tq) = tl.tq.as_ref() {
                c.launch(
                    "qw4_df2_conv_rot128_q8_n",
                    [m, 1, 1],
                    256,
                    &[
                        A::P(self.n1),
                        i(d_h)?,
                        A::P(self.ca),
                        A::P(lw.bm),
                        A::P(tq.gu.sig[0]),
                        A::P(tq.gu.sig[1]),
                        A::P(0),
                        A::I(2),
                        A::P(tp2.tq_qa),
                        A::P(tp2.tq_sx),
                        A::P(tp2.tq_sa),
                        A::L(i64::try_from(RMAX * d_h)?),
                        i(RMAX)?,
                    ],
                )?;
                self.tq_gemm(c, tp2, m, &tq.gu, tp2.gu_buf, 2 * ff_loc)?;
                let silu_sym = if tp2.body_tp == 1 {
                    "qw4_df2_silu_rot128_q8_tp1"
                } else {
                    "qw4_df2_silu_rot128_q8"
                };
                c.launch(
                    silu_sym,
                    [m, 1, 1],
                    256,
                    &[
                        A::P(tp2.gu_buf),
                        i(ff_loc)?,
                        A::P(tq.down.sig[0]),
                        A::P(tp2.tq_qa),
                        A::P(tp2.tq_sx),
                        A::P(tp2.tq_sa),
                    ],
                )?;
                self.tq_gemm(c, tp2, m, &tq.down, tp2.t_part, d_h)?;
            } else {
                c.launch(
                    "qw4_df2_conv_q8",
                    [m, d_h / 256, 1],
                    256,
                    &[
                        A::P(self.n1),
                        i(d_h)?,
                        A::P(self.ca),
                        A::P(lw.bm),
                        A::P(self.iqa),
                        A::P(self.isa),
                    ],
                )?;
                self.gl_q(c, m, d_h, &tl.gu, tp2.gu_buf, 2 * ff_loc)?;
                c.launch(
                    "qw4_df2_silu_q8",
                    [m, ff_loc / 256, 1],
                    256,
                    &[A::P(tp2.gu_buf), i(ff_loc)?, A::P(self.iqa), A::P(self.isa)],
                )?;
                self.gl_q(c, m, ff_loc, &tl.down, tp2.t_part, d_h)?;
            }
            if li + 1 < NL {
                ar_conv(c, tp2.t_part, self.ca, lw.bm, self.l[li + 1].ln1, self.n1)?;
            } else {
                ar_conv(c, tp2.t_part, self.ca, lw.bm, 0, 0)?;
            }
        }
        // Draft rows 1..=k -> final norm -> shared target `t8_head`.
        // QW4-W8c: fuse rows + rms + f2bf + rot128_q8 into ONE launch on had_128 plain8 head!
        if tp2.t8_hsg != 0 && tp2.t8_h_b128 {
            c.launch(
                "qw4_df2_rows_rms_rot128_q8",
                [rows, 1, 1],
                256,
                &[
                    A::P(self.hres),
                    i(k)?,
                    A::P(self.norm),
                    A::F(self.eps),
                    A::P(tp2.t8_hsg),
                    A::P(if tp2.rank == 0 { self.out } else { 0 }),
                    A::P(tp2.hq_fp8),
                    A::P(tp2.hs_fp8),
                ],
            )?;
        } else {
            c.launch(
                "qw4_df2_rows",
                [rows, d_h / 256, 1],
                256,
                &[A::P(self.hres), A::P(self.t), i(k)?],
            )?;
            c.launch(
                "qw4_df2_rms",
                [rows, 1, 1],
                256,
                &[
                    A::P(self.t),
                    i(d_h)?,
                    A::P(self.norm),
                    A::P(self.out),
                    i(d_h)?,
                    A::F(self.eps),
                ],
            )?;
            c.launch(
                "qw4_df2_f2bf",
                [(rows * d_h).div_ceil(256), 1, 1],
                256,
                &[A::P(self.out), A::P(tp2.out_bf16), i(rows * d_h)?],
            )?;
            if tp2.t8_hsg != 0 {
                c.launch(
                    super::exec::I8R_ROT_Q8,
                    [d_h / 2048, rows, 1],
                    256,
                    &[
                        A::P(tp2.out_bf16),
                        A::P(tp2.t8_hsg),
                        A::P(tp2.hq_fp8),
                        A::P(tp2.hs_fp8),
                        A::P(0),
                        i(d_h)?,
                    ],
                )?;
            }
        }
        if tp2.t8_hsg != 0 {
            let (hsym, hgrid) = if rows > 32 {
                ("fn_t8ip_a8w8_d4w4_ldc", [tp2.head_n_loc / 64, rows.div_ceil(64), 1])
            } else if rows > 16 {
                ("fn_t8ip_a8w8_d2w4_ldc", [tp2.head_n_loc / 64, 1, 1])
            } else {
                (super::exec::I8R_GEMM_N128, [tp2.head_n_loc / 128, 1, 1])
            };
            c.launch(
                hsym,
                hgrid,
                128,
                &[
                    A::P(tp2.hq_fp8),
                    A::P(tp2.t8_hw),
                    A::P(tp2.hs_fp8),
                    A::P(tp2.t8_hs),
                    A::P(tp2.lg_half),
                    i(rows)?,
                    i(tp2.head_n_loc)?,
                    i(d_h)?,
                    i(tp2.head_n_loc)?,
                ],
            )?;
        } else {
            c.launch(
                saber_kernels::fn50::ACT_QUANT_SYMBOL,
                [saber_kernels::fn50::act_quant_blocks(rows, d_h), 1, 1],
                u32::try_from(saber_kernels::fn50::ACT_QUANT_THREADS)?,
                &[
                    A::P(tp2.out_bf16),
                    A::P(tp2.hq_fp8),
                    A::P(tp2.hs_fp8),
                    i(rows)?,
                    i(d_h)?,
                ],
            )?;
            let (hsym, hgrid, hthr, with_ldc) =
                super::exec::t8_cell(rows, tp2.head_n_loc, tp2.head_n_loc);
            let mut hargs = vec![
                A::P(tp2.hq_fp8),
                A::P(tp2.t8_hw),
                A::P(tp2.hs_fp8),
                A::P(tp2.t8_hs),
                A::P(tp2.lg_half),
                i(rows)?,
                i(tp2.head_n_loc)?,
                i(d_h)?,
            ];
            if with_ldc {
                hargs.push(i(tp2.head_n_loc)?);
            }
            c.launch(hsym, hgrid, u32::try_from(hthr)?, &hargs)?;
        }
        if tp2.hot_ids != 0 {
            c.launch(
                "qw4_df2_top16_bf16_s1_hot",
                [rows, 8, 1],
                256,
                &[
                    A::P(tp2.lg_half),
                    i(tp2.head_n_loc)?,
                    i(tp2.head_n_loc)?,
                    A::P(tp2.hot_ids),
                    A::P(tp2.cand_s1),
                    A::P(tp2.unary_s1),
                ],
            )?;
        } else {
            c.launch(
                "qw4_df2_top16_bf16_s1",
                [rows, 8, 1],
                256,
                &[
                    A::P(tp2.lg_half),
                    i(tp2.head_n_loc)?,
                    i(tp2.head_n_loc)?,
                    i(u64::from(tp2.rank) * tp2.head_n_loc)?,
                    A::P(tp2.cand_s1),
                    A::P(tp2.unary_s1),
                ],
            )?;
        }
        let (s2_cand, s2_unary) = if tp2.tp == 1 {
            (self.cand, self.unary)
        } else {
            (tp2.cand0, tp2.unary0)
        };
        c.launch(
            "qw4_df2_top16_bf16_s2",
            [rows, 1, 1],
            128,
            &[
                A::P(tp2.cand_s1),
                A::P(tp2.unary_s1),
                A::P(s2_cand),
                A::P(s2_unary),
            ],
        )?;
        if let Some(ipc) = tp2.ipc.as_ref() {
            if tp2.rank == 1 {
                c.launch(
                    "qw4_df2_top16_p2p_send",
                    [1, 1, 1],
                    256,
                    &[
                        A::P(tp2.cand0),
                        A::P(tp2.unary0),
                        A::P(ipc.peer_addr + IPC_CAND_OFF),
                        A::P(ipc.peer_addr + IPC_UNARY_OFF),
                        A::P(ipc.peer_addr + IPC_FLAGS_OFF),
                        A::P(ipc.ctr),
                        i(rows)?,
                        i(RMAX)?,
                    ],
                )?;
                return c.launch(
                    "qw4_df2_ptoks_p2p_recv",
                    [1, 1, 1],
                    128,
                    &[
                        A::P(ipc.my_addr + IPC_PTOKS_OFF),
                        A::P(ipc.my_addr + IPC_FLAGS_OFF),
                        A::P(ipc.ctr),
                        A::P(ptoks),
                        i(nseq)?,
                        A::I(16),
                    ],
                );
            }
            c.launch(
                "qw4_df2_top16_p2p_merge",
                [1, 1, 1],
                256,
                &[
                    A::P(tp2.cand0),
                    A::P(tp2.unary0),
                    A::P(ipc.my_addr + IPC_CAND_OFF),
                    A::P(ipc.my_addr + IPC_UNARY_OFF),
                    A::P(ipc.my_addr + IPC_FLAGS_OFF),
                    A::P(ipc.ctr),
                    A::P(self.cand),
                    A::P(self.unary),
                    i(rows)?,
                    i(RMAX)?,
                ],
            )?;
        }
        self.mvp(c, self.out, self.d, rows, &self.hp, self.hpf, RANK)?;
        c.launch(
            "qw4_df2_f2bf",
            [(rows * RANK).div_ceil(256), 1, 1],
            256,
            &[A::P(self.hpf), A::P(self.hpb), i(rows * RANK)?],
        )?;
        c.launch(
            "qw4_df2_pick",
            [1, 1, 1],
            64,
            &[A::P(ptoks), A::I(16), A::P(anch), i(nseq)?],
        )?;
        c.launch(
            "dflash_selector_score_r256_k16",
            [rows, 1, 1],
            32,
            &[
                A::P(self.pcb),
                A::P(self.scb),
                A::P(self.cand),
                A::P(anch),
                A::P(self.unary),
                A::P(self.hpb),
                A::P(self.scores),
                i(rows)?,
                i(k)?,
                i(RANK)?,
                i(TOPK)?,
            ],
        )?;
        if let Some(ipc) = tp2.ipc.as_ref() {
            c.launch(
                "qw4_df2_walk_couple_p2p",
                [1, 1, 1],
                256,
                &[
                    A::P(self.scores),
                    A::P(self.cand),
                    i(nseq)?,
                    i(k)?,
                    A::F(CAP),
                    A::P(self.btab + Self::T_COUPLE),
                    A::P(ptoks),
                    A::I(16),
                    A::P(ipc.peer_addr + IPC_PTOKS_OFF),
                    A::P(ipc.peer_addr + IPC_FLAGS_OFF),
                    A::P(ipc.ctr),
                ],
            )
        } else {
            c.launch(
                "qw4_df2_walk_couple",
                [nseq, 1, 1],
                32,
                &[
                    A::P(self.scores),
                    A::P(self.cand),
                    i(k)?,
                    A::F(CAP),
                    A::P(self.btab + Self::T_COUPLE),
                    A::P(ptoks),
                    A::I(16),
                ],
            )
        }
    }
}

/// `saber qw4-df2gate`: gate (b) of QW4-DFP-A2 + the drafter round's measured device time.
#[derive(Debug, clap::Args)]
pub struct GateArgs {
    /// The drafter pack (`ink2-dflash2/1`, iu8 section).
    #[arg(long, default_value = "/mnt/nvme/saber-packs/qwen4-dflash2-incoai-w8")]
    pub pack: PathBuf,
    /// The target checkpoint (bf16 `lm_head`, the embedding).
    #[arg(long, default_value = "/mnt/nvme/models/Qwen4-35B-A3B")]
    pub checkpoint: PathBuf,
    /// The oracle's taps (`qw4df2_oracle.py rec --taps-out`: `<pid>.taps.{f32,json}`).
    #[arg(long)]
    pub taps: PathBuf,
    /// The oracle's rec dir (`rec --drafts`: `<pid>.json` with `drafts`).
    #[arg(long)]
    pub rec: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
    /// Comma-separated prompt ids (default: every rec file).
    #[arg(long, default_value = "")]
    pub only: String,
    #[arg(long, default_value = "/work/prebuilt/gfx1201")]
    pub prebuilt: PathBuf,
    #[arg(long, default_value = "/opt/rocm/lib/libamdhip64.so.7")]
    pub hip_lib: String,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Timed rounds (captured graph, b1) after the gate; 0 = none.
    #[arg(long, default_value_t = 200)]
    pub time_rounds: u32,
    /// The head's form (A2b: int2 screen + exact rerank; bf16 = A2's whole-vocab GEMV, the control).
    #[arg(long, value_enum, default_value = "w8")]
    pub head: HeadForm,
    /// Anchors a prompt whose int2 top 16 are checked against the whole-vocab bf16 top 16 (ids +
    /// score bits); 0 = none. Screen forms (int2 / w8) only.
    #[arg(long, default_value_t = 40)]
    pub head_check: u32,
    /// A2's layer kernels (`qw4_df2_attn`, `qw4_df2_mv_bf16`): the control of A2b's.
    #[arg(long)]
    pub layers_a2: bool,
    /// QW4-DF2-P2 control: keep DF2 context KV rings in f32 instead of bf16.
    #[arg(long)]
    pub kv_f32: bool,
    /// A2c: print the int2 screen's full scores vs the exact logits (correlation, the int2 ranks of
    /// the bf16 top 16, screen recall) on the first head-checked anchor of each prompt.
    #[arg(long)]
    pub screen_diag: bool,
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_u64().map(|x| x as u32))
                .collect()
        })
        .unwrap_or_default()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn pctl(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// Run gate (b).
#[allow(clippy::too_many_lines)]
pub fn gate(a: &GateArgs) -> anyhow::Result<()> {
    std::fs::create_dir_all(&a.out)?;
    let t0 = std::time::Instant::now();
    let hip = HipThread::spawn(&a.hip_lib)?;
    hip.set_device(a.device)?;
    let lc = LoadCounters::new();
    let ps = PluginSet::load_named(&hip, &a.prebuilt, &PLUGINS, &lc)?;
    let mut c = Dev::new(&hip, &ps)?;
    let mut dr = Df2::load(&mut c, &a.pack, &a.checkpoint, a.head, 1, !a.kv_f32)?;
    dr.fast = !a.layers_a2;
    println!(
        "QW4DF2 load: {:.1} s, {:.1} MiB on the card",
        t0.elapsed().as_secs_f64(),
        c.bytes as f64 / 1048576.0
    );
    let mut pids: Vec<String> = if a.only.is_empty() {
        std::fs::read_dir(&a.rec)?
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter_map(|n| n.strip_suffix(".json").map(String::from))
            .collect()
    } else {
        a.only.split(',').map(String::from).collect()
    };
    pids.sort();
    let (mut tok_eq, mut tok_n, mut blk_eq, mut blk_n, mut pre_eq) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut hchk_rows, mut hchk_eq) = (0u64, 0u64);
    let mut worst = Vec::new();
    let mut rep = serde_json::Map::new();
    let rows_b = (D * 4) as usize;
    let mut last: Option<(Vec<u8>, u64)> = None;
    for pid in &pids {
        let mut hp_n = 0u64;
        let rec: Value =
            serde_json::from_str(&std::fs::read_to_string(a.rec.join(format!("{pid}.json")))?)?;
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(
            a.taps.join(format!("{pid}.taps.json")),
        )?)?;
        let seq = ids(&rec["seq"]);
        let rows = meta["rows"].as_u64().context("rows")?;
        ensure!(
            meta["planes"].as_u64() == Some(NTAP) && rows as usize == seq.len(),
            "{pid}: taps meta"
        );
        let tb = std::fs::read(a.taps.join(format!("{pid}.taps.f32")))?;
        ensure!(
            tb.len() as u64 == NTAP * rows * D * 4,
            "{pid}: taps {} B",
            tb.len()
        );
        let dm = rec["drafts"]
            .as_object()
            .context("rec has no drafts (rec --drafts)")?;
        let emb = embed_rows(&a.checkpoint, &seq)?;
        let mut ps_: Vec<u64> = dm.keys().filter_map(|k| k.parse().ok()).collect();
        ps_.sort_unstable();
        let mut nctx = 0u64;
        let (mut pe, mut pn) = (0u64, 0u64);
        for &p in &ps_ {
            while nctx < p {
                let t = (p - nctx).min(APR);
                let mut stage = vec![0u8; (NTAP * APR * D * 4) as usize];
                for q in 0..NTAP {
                    let src = ((q * rows + nctx) * D * 4) as usize;
                    let dst = (q * APR * D * 4) as usize;
                    stage[dst..dst + t as usize * rows_b]
                        .copy_from_slice(&tb[src..src + t as usize * rows_b]);
                }
                c.write(dr.taps, &stage)?;
                c.write(dr.ppos, &u32::try_from(nctx)?.to_le_bytes())?;
                dr.store(&mut c, t)?;
                nctx += t;
            }
            let anchor = seq[p as usize];
            let er = emb[&anchor].clone();
            let mut x = er;
            for _ in 1..BLOCK {
                x.extend_from_slice(&dr.mask_row);
            }
            c.write(dr.hres, &x)?;
            let xin = x;
            c.write(dr.ppos + 4, &u32::try_from(p)?.to_le_bytes())?;
            c.write(dr.ptoks, &anchor.to_le_bytes())?;
            dr.round(&mut c, None)?;
            let w = c.read(dr.ptoks, 64)?;
            let d: Vec<u32> = (1..BLOCK as usize)
                .map(|j| u32::from_le_bytes([w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]]))
                .collect();
            let rd = ids(&dm[&p.to_string()]);
            ensure!(rd.len() == 7, "{pid}@{p}: ref drafts {rd:?}");
            let eq = d.iter().zip(&rd).filter(|(x, y)| x == y).count() as u64;
            let pre = d.iter().zip(&rd).take_while(|(x, y)| x == y).count() as u64;
            tok_eq += eq;
            pre_eq += pre;
            tok_n += 7;
            pe += u64::from(d == rd);
            pn += 1;
            if d != rd {
                // the card's own margin at the first differing step: its walk's row (prev) top-1 - top-2
                let j = pre as usize;
                let sc = f32s(&c.read(dr.scores, (BLOCK - 1) * TOPK * TOPK * 4)?);
                let cand: Vec<i64> = c
                    .read(dr.cand, (BLOCK - 1) * TOPK * 8)?
                    .chunks_exact(8)
                    .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                let prev = if j == 0 {
                    0
                } else {
                    (0..TOPK as usize)
                        .find(|&ci| cand[(j - 1) * 16 + ci] == i64::from(d[j - 1]))
                        .unwrap_or(0)
                };
                let mut row: Vec<f32> = (0..16).map(|ci| sc[(j * 16 + prev) * 16 + ci]).collect();
                row.sort_by(|x, y| y.total_cmp(x));
                let ref_ci = (0..16).find(|&ci| cand[j * 16 + ci] == i64::from(rd[j]));
                let ref_in = ref_ci.is_some();
                // A2b: the card's own score gap between its pick and the ref's token on the same row
                let ref_gap = ref_ci.map(|ci| row[0] - sc[(j * 16 + prev) * 16 + ci]);
                worst.push(
                    serde_json::json!({"pid": pid, "pos": p, "at": j, "card": d, "ref": rd,
                    "card_margin": row[0] - row[1], "ref_tok_in_card_top16": ref_in,
                    "card_gap_to_ref": ref_gap}),
                );
            }
            if a.head != HeadForm::Bf16 && hp_n < u64::from(a.head_check) {
                // the int2 head's top 16 (this round) vs the whole-vocab bf16 GEMV's on the same rows
                let ci2 = c.read(dr.cand, (BLOCK - 1) * TOPK * 8)?;
                let ui2 = c.read(dr.unary, (BLOCK - 1) * TOPK * 4)?;
                let diag = hp_n == 0 && a.screen_diag && a.head == HeadForm::Int2;
                let scr = if diag {
                    Some(dr.screen_diag(&mut c, BLOCK - 1)?)
                } else {
                    None
                };
                dr.head(&mut c, BLOCK - 1, false)?;
                let cbf = c.read(dr.cand, (BLOCK - 1) * TOPK * 8)?;
                let ubf = c.read(dr.unary, (BLOCK - 1) * TOPK * 4)?;
                if let Some((y, cid)) = scr {
                    // A2c: the screen vs the exact logits, row by row (`--screen-diag`)
                    let lg = f32s(&c.read(dr.lg, (BLOCK - 1) * VOCAB * 4)?);
                    let v = VOCAB as usize;
                    for r in 0..(BLOCK - 1) as usize {
                        let (yr, lr) = (&y[r * v..(r + 1) * v], &lg[r * v..(r + 1) * v]);
                        let n = v as f64;
                        let (my, ml) = (
                            yr.iter().map(|&x| f64::from(x)).sum::<f64>() / n,
                            lr.iter().map(|&x| f64::from(x)).sum::<f64>() / n,
                        );
                        let (mut sxy, mut sxx, mut syy) = (0f64, 0f64, 0f64);
                        for (&a_, &b_) in yr.iter().zip(lr) {
                            let (dx, dy) = (f64::from(a_) - my, f64::from(b_) - ml);
                            sxy += dx * dy;
                            sxx += dx * dx;
                            syy += dy * dy;
                        }
                        let corr = sxy / (sxx * syy).sqrt();
                        let mut oi: Vec<usize> = (0..v).collect();
                        oi.sort_by(|&p, &q| yr[q].total_cmp(&yr[p]));
                        let mut rank = vec![0usize; v];
                        for (rk, &id) in oi.iter().enumerate() {
                            rank[id] = rk;
                        }
                        let tops: Vec<i64> = cbf[r * 128..r * 128 + 128]
                            .chunks_exact(8)
                            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                            .collect();
                        let rk: Vec<usize> = tops.iter().map(|&t| rank[t as usize]).collect();
                        let cr = &cid[r * SCREEN_K as usize..(r + 1) * SCREEN_K as usize];
                        let rec = tops.iter().filter(|&&t| cr.contains(&(t as i32))).count();
                        let y_top: Vec<(usize, f32, f32)> =
                            oi[..4].iter().map(|&id| (id, yr[id], lr[id])).collect();
                        println!(
                            "QW4DF2DIAG row {r}: corr(int2, bf16) {corr:.4}; bf16 top16 int2 ranks {rk:?}; \
                             in screen 80: {rec}/16; int2 top4 (id, int2, bf16) {y_top:?}; \
                             cid[..6] {:?}",
                            &cr[..6]
                        );
                    }
                }
                for r in 0..(BLOCK - 1) as usize {
                    let (a8, b8) = (r * 128, r * 128 + 128);
                    let (a4, b4) = (r * 64, r * 64 + 64);
                    hchk_rows += 1;
                    if ci2[a8..b8] == cbf[a8..b8] && ui2[a4..b4] == ubf[a4..b4] {
                        hchk_eq += 1;
                    } else if a.screen_diag && hchk_rows - hchk_eq <= 6 {
                        // A2c: what differs on a mismatched row (ids / scores)
                        let id = |b: &[u8]| -> Vec<i64> {
                            b.chunks_exact(8)
                                .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
                                .collect()
                        };
                        println!(
                            "QW4DF2DIFF row {r}: screen {:?} {:?}\n  bf16 {:?} {:?}",
                            id(&ci2[a8..b8]),
                            f32s(&ui2[a4..b4]),
                            id(&cbf[a8..b8]),
                            f32s(&ubf[a4..b4])
                        );
                    }
                }
                hp_n += 1;
            }
            last = Some((xin, p));
        }
        blk_eq += pe;
        blk_n += pn;
        println!(
            "QW4DF2GATE {pid} blocks {pe}/{pn} equal ({:.0} s)",
            t0.elapsed().as_secs_f64()
        );
        rep.insert(
            pid.clone(),
            serde_json::json!({"blocks_equal": pe, "blocks": pn}),
        );
    }
    let frac = tok_eq as f64 / tok_n.max(1) as f64;
    let mut margins: Vec<f64> = worst
        .iter()
        .filter_map(|w| w["card_margin"].as_f64())
        .collect();
    let mmax = margins.iter().copied().fold(0.0f64, f64::max);
    let mp50 = if margins.is_empty() {
        0.0
    } else {
        pctl(&mut margins, 0.5)
    };
    println!(
        "QW4DF2GATE ALL tokens {tok_eq}/{tok_n} = {frac:.4} equal, blocks {blk_eq}/{blk_n}, \
         prefix-equal tokens {pre_eq}/{tok_n}; mismatches {} (card margin p50 {mp50:.4} max {mmax:.4})",
        worst.len()
    );
    println!(
        "QW4DF2HEAD form {:?}: the screened top 16 == the whole-vocab bf16 top 16 (ids + score bits) on {hchk_eq}/{hchk_rows} rows checked",
        a.head
    );
    // ---- timing: the b1 round as one captured graph (the anchor / position of the last block)
    let mut tim = serde_json::Map::new();
    if a.time_rounds > 0 {
        let (x0, p) = last.take().context("no anchor ran")?;
        let ev: Vec<Event> = (0..4)
            .map(|_| hip.create_event(EventFlags::Default))
            .collect::<Result<_, _>>()?;
        // eager split: layers | head GEMM | top16 + selector + walk
        let (mut tl, mut th, mut tt, mut te) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for r in 0..a.time_rounds.min(100) + 5 {
            c.write(dr.hres, &x0)?;
            hip.record_event(&ev[0], &c.st)?;
            dr.round(&mut c, Some((&ev[1], &ev[2])))?;
            hip.record_event(&ev[3], &c.st)?;
            hip.sync_event(&ev[3])?;
            if r >= 5 {
                let l_ = f64::from(hip.elapsed_ms(&ev[0], &ev[1])?);
                let h_ = f64::from(hip.elapsed_ms(&ev[1], &ev[2])?);
                let s_ = f64::from(hip.elapsed_ms(&ev[2], &ev[3])?);
                tl.push(l_);
                th.push(h_);
                tt.push(s_);
                te.push(l_ + h_ + s_);
            }
        }
        // store of 1..8 rows (the per-commit append), eager
        let mut ts = BTreeMap::new();
        for rows in [1u64, 4, 8] {
            let mut v = Vec::new();
            for r in 0..25 {
                c.write(dr.ppos, &u32::try_from(p)?.to_le_bytes())?;
                hip.record_event(&ev[0], &c.st)?;
                dr.store(&mut c, rows)?;
                hip.record_event(&ev[3], &c.st)?;
                hip.sync_event(&ev[3])?;
                if r >= 5 {
                    v.push(f64::from(hip.elapsed_ms(&ev[0], &ev[3])?));
                }
            }
            ts.insert(rows, pctl(&mut v, 0.5));
        }
        // captured graph of the round
        let lc0 = c.launches;
        hip.begin_capture(&c.st, StreamCaptureMode::ThreadLocal)?;
        dr.round(&mut c, None)?;
        let gr = hip.end_capture(&c.st)?;
        let nodes = c.launches - lc0;
        let ex = hip.instantiate(&gr)?;
        let mut tg = Vec::new();
        for r in 0..a.time_rounds + 10 {
            c.write(dr.hres, &x0)?;
            hip.record_event(&ev[0], &c.st)?;
            hip.graph_launch(&ex, &c.st)?;
            hip.record_event(&ev[3], &c.st)?;
            hip.sync_event(&ev[3])?;
            if r >= 10 {
                tg.push(f64::from(hip.elapsed_ms(&ev[0], &ev[3])?));
            }
        }
        let g50 = pctl(&mut tg, 0.5);
        let (l50, h50, s50, e50) = (
            pctl(&mut tl, 0.5),
            pctl(&mut th, 0.5),
            pctl(&mut tt, 0.5),
            pctl(&mut te, 0.5),
        );
        println!(
            "QW4DF2TIME b1 round (graph, {nodes} launches): p50 {g50:.3} ms (p10 {:.3} p90 {:.3}); eager split p50: \
             layers {l50:.3} + head ({:?}, to its top 16) {h50:.3} + selector/walk {s50:.3} = {e50:.3} ms; \
             store 1 / 4 / 8 rows p50 {:.3} / {:.3} / {:.3} ms (eager)",
            pctl(&mut tg, 0.1),
            pctl(&mut tg, 0.9),
            a.head,
            ts[&1],
            ts[&4],
            ts[&8]
        );
        tim = serde_json::json!({"graph_p50_ms": g50, "graph_p10_ms": pctl(&mut tg, 0.1),
            "graph_p90_ms": pctl(&mut tg, 0.9), "launches": nodes, "eager_layers_p50_ms": l50,
            "head": format!("{:?}", a.head), "eager_head_p50_ms": h50, "eager_tail_p50_ms": s50, "eager_total_p50_ms": e50,
            "store_p50_ms": {"1": ts[&1], "4": ts[&4], "8": ts[&8]}, "anchor_pos": p})
        .as_object()
        .cloned()
        .unwrap_or_default();
    }
    let r = serde_json::json!({"tokens_equal": tok_eq, "tokens": tok_n, "frac": frac,
        "prefix_equal_tokens": pre_eq, "blocks_equal": blk_eq, "blocks": blk_n,
        "mismatch_card_margin_p50": mp50, "mismatch_card_margin_max": mmax,
        "head_check_rows": hchk_rows, "head_check_equal": hchk_eq,
        "timing": tim, "prompts": rep, "mismatch": worst});
    std::fs::write(
        a.out.join("qw4df2gate.json"),
        serde_json::to_string_pretty(&r)?,
    )?;
    Ok(())
}

// ------------------------------------------------------------------------- QW4-DFP-A3 / QW4-DF2-P1
/// QW4-DF2-P1: pinned staging layout for `Df2Rank` (64 KiB total, disjoint ranges so async
/// `append_b` and `draft_b` can chain on `c.st` without an intermediate host sync).
/// Item 2: max concurrent decode slots supporting adaptive speculation tree (`b=1` and `b=2`).
pub const TREE_MAX_B: usize = 2;

#[must_use]
pub fn tree_b2_enabled() -> bool {
    std::env::var("SABER_TREE_B2")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

#[must_use]
fn tree_b2_thresh() -> f64 {
    std::env::var("SABER_TREE_B2_THRESH")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|&v| v.is_finite() && v > 0.5 && v < 2.0)
        .unwrap_or(1.07)
}

const STG_BYTES: u64 = 131_072;
const STG_APP: usize = 0; // 3 * APR * 4 = 768 B (apos, aslot, arow)
const STG_TAB: usize = 1024; // T_ANCH = 736 B (pos, slot, ptoks, couple)
const STG_ANCH: usize = 2048; // MB * D * 2 <= 61,440 B (up to D=3840)
const STG_OUT: usize = 65_536; // MB * 64 = 512 B (ptoks readback)
const STG_CAND: usize = 66_560; // TREE_MAX_B * (BLOCK - 1) * TOPK * 8 = 1,792 B (tree lattice cand64)
const STG_SCORES: usize = 68_608; // TREE_MAX_B * (BLOCK - 1) * TOPK * TOPK * 4 = 14,336 B (tree lattice scores)
const STG_AHEAD_META: usize = 83_968; // MB * 8 * 4 = 256 B (Wave 2B issue-ahead metadata)

/// QW4-DFP-A3 / QW4-DF2-P1: the drafter inside the engine (rank 0): its own stream / table on the
/// rank's HIP thread, the tap buffer the target's layers copy into (`Emitter::df2_tap`), captured
/// compacted append graphs (`agraphs`) and `(nseq, k_out)` round graphs (`bgraphs`), and pinned
/// async staging (`stg`).
pub struct Df2Rank<'h> {
    pub c: Dev<'h, 'static>,
    pub dr: Df2,
    /// [NTAP][rows][D] bf16: plane q = tap layer `df2spec::TAP_LAYERS[q]`'s block input, row r = the
    /// pass's row r.
    pub tap: u64,
    pub rows: u64,
    /// QW4-DF2-P1: pinned async staging (`STG_BYTES`) for `append_b` + `draft_b`.
    stg: PinnedBuf,
    /// QW4-DFP-B1/B2/P1: one drafter context a pool slot: `map[pool slot]` = its context in the
    /// strided rings (`Ready` / `Leave` moves trade map entries); captured single rounds (control),
    /// captured `(nseq, k_out)` batched rounds, and captured compacted append buckets.
    map: Vec<usize>,
    graphs: Vec<Option<saber_hip::GraphExec>>,
    bgraphs: BTreeMap<(usize, usize), saber_hip::GraphExec>,
    agraphs: BTreeMap<usize, saber_hip::GraphExec>,
    cur: usize,
    ev: [Event; 2],
    aev: [Event; 2],
    verify_ev: Event,
    done_ev: Event,
    /// the last round's / append's device ms (events on the drafter's stream)
    pub round_dev_ms: f64,
    pub append_dev_ms: f64,
    pub rounds: u64,
    pub appended: u64,
    /// QW4-W6b: when true, `build_tree_plan` returns `None` (chain8) on high-confidence steps
    /// where the 2 bonus tree branches add less expected token gain than the W=10 step cost.
    pub adaptive_tree: bool,
    /// QW4-DFP-B2 self-check (`QW4DFP_B2_CHECK=1`): every batched round re-drafted one sequence at
    /// a time on the single round; (sequences, drafts, drafts equal)
    pub check: Option<(u64, u64, u64)>,
    /// QW4-DFP-B3: an append left in flight (`append_b` with `wait` Some): the next host write
    /// to `STG_APP` waits for `aev[1]` first.
    inflight: bool,
    /// QW4-DF2-P1: an append chained into `draft_b` on `c.st` (its timing is read once `draft_b`
    /// syncs `ev[1]`, avoiding an intermediate host sync).
    app_chained: bool,
}

/// QW4-DF2-P2: whether the DF2 context KV ring uses bf16 (default `true`; `QW4DF2_KV_F32=1` is
/// the f32 control). Both ranks read this so `Pcache::open`'s `model` key agrees across TP=2.
#[must_use]
pub fn kv_bf16_enabled() -> bool {
    !std::env::var("QW4DF2_KV_F32").is_ok_and(|v| v == "1")
}

/// QW4-DF2 Phase 2 (WS-3 + WS-4): whether TP=2 shared-head + fused drafter layers are enabled
/// (default `true` on TP=2 with `t8_head`; `QW4DF2_SINGLE=1` is the single-card rank-0 control).
#[must_use]
pub fn tp2_enabled() -> bool {
    !std::env::var("QW4DF2_SINGLE").is_ok_and(|v| v == "1")
}

impl<'h> Df2Rank<'h> {
    /// QW4-DF2 Phase 2 (WS-3 + WS-4): boot this rank's TP=2 slice of the DFlash2 drafter sharing
    /// the target's already-resident `t8_head` (0 duplicate head VRAM) over a fine-grained IPC
    /// mailbox. Both rank 0 and rank 1 call this symmetrically.
    #[allow(clippy::too_many_arguments)]
    pub fn boot_tp2(
        hip: &'h HipThread,
        prebuilt: &Path,
        pack: &Path,
        recs: &super::store::PackRecs,
        peer: &RankPeer,
        rank: u32,
        t8_head: (u64, u64),
        t8_head_sg: Option<(u64, bool)>,
        target_fitq: Option<&std::sync::Arc<saber_mem::fitq::FitqFile>>,
        hot_vocab_spec: &str,
        rows: u64,
        slots: usize,
    ) -> anyhow::Result<Self> {
        Self::boot_tp(
            hip,
            prebuilt,
            pack,
            recs,
            Some(peer),
            rank,
            2,
            t8_head,
            t8_head_sg,
            target_fitq.map(super::trunk8i::FitqHead::new).as_ref(),
            hot_vocab_spec,
            rows,
            slots,
        )
    }

    /// Unified TP=1 / TP=2 D-Flash 2 rank boot (`tp ∈ {1, 2}`).
    #[allow(clippy::too_many_arguments)]
    pub fn boot_tp(
        hip: &'h HipThread,
        prebuilt: &Path,
        pack: &Path,
        recs: &super::store::PackRecs,
        peer: Option<&RankPeer>,
        rank: u32,
        tp: u32,
        t8_head: (u64, u64),
        t8_head_sg: Option<(u64, bool)>,
        target_fitq: Option<&super::trunk8i::FitqHead>,
        hot_vocab_spec: &str,
        rows: u64,
        slots: usize,
    ) -> anyhow::Result<Self> {
        let t0 = std::time::Instant::now();
        let lc = LoadCounters::new();
        let plugins = plugins_for_hidden(peek_drafter_hidden(pack));
        let ps: &'static PluginSet = Box::leak(Box::new(PluginSet::load_named(
            hip, prebuilt, &plugins, &lc,
        )?));
        let mut c = Dev::new(hip, ps)?;
        let slots = slots.max(1);
        let mut dr = Df2::load_tp(
            &mut c,
            pack,
            peer,
            rank,
            tp,
            t8_head,
            t8_head_sg,
            target_fitq,
            recs.exl3(),
            hot_vocab_spec,
            slots as u64,
        )?;
        let d_h = dr.d;
        let mask_bf16 = super::store::embed_rows(recs, &[dr.mask_id])?;
        let mut mask_f32 = Vec::with_capacity((d_h * 4) as usize);
        for pair in mask_bf16.chunks_exact(2) {
            mask_f32.extend_from_slice(&[0, 0, pair[0], pair[1]]);
        }
        c.write(dr.mask_dev, &mask_f32)?;
        dr.mask_row = mask_f32;
        let tap = c.alloc(NTAP * rows * d_h * 2)?;
        let stg = hip.host_malloc(STG_BYTES)?;
        let ctx_mib = ((slots as u64 - 1) * dr.cstride * 2 * NL as u64) as f64 / 1048576.0;
        let ev = [
            hip.create_event(EventFlags::Default)?,
            hip.create_event(EventFlags::Default)?,
        ];
        let aev = [
            hip.create_event(EventFlags::Default)?,
            hip.create_event(EventFlags::Default)?,
        ];
        let verify_ev = hip.create_event(EventFlags::DisableTiming)?;
        let done_ev = hip.create_event(EventFlags::DisableTiming)?;
        let layer_kind = dr
            .tp2
            .as_ref()
            .and_then(|t| t.layers.first()?.tq.as_ref())
            .map_or(format!("fused iu8 TP={tp} layers"), |tq| {
                if tq.qkv.is_t6 {
                    format!("native FITQ packed t6 TP={tp} layers")
                } else {
                    format!("native FITQ packed t4 TP={tp} layers")
                }
            });
        let head_desc = match dr.tp2.as_ref() {
            Some(t) if t.hot_ids != 0 => format!(
                "hot-vocab {} ({}/rank) plain8 int8 lm_head",
                t.head_n_loc * u64::from(tp),
                t.head_n_loc
            ),
            _ if t8_head_sg.is_some() => "shared target plain8 int8 lm_head".to_string(),
            _ => "shared target FP8 lm_head".to_string(),
        };
        let body_desc = match dr.tp2.as_ref() {
            Some(t) if t.body_tp != t.tp => format!("TP={tp} rep-body"),
            _ => format!("TP={tp}"),
        };
        println!(
            "fndf2 rank{rank}: {body_desc} drafter resident {:.1} MiB ({layer_kind} + {head_desc} \
             + bf16 kvh={} KV rings + tap buffer {} rows + {} slot contexts \
             {:.1} MiB) in {:.1} s",
            c.bytes as f64 / 1048576.0,
            dr.kvh_loc,
            rows,
            slots - 1,
            ctx_mib,
            t0.elapsed().as_secs_f64()
        );
        let graphs = (0..slots).map(|_| None).collect();
        Ok(Self {
            c,
            dr,
            tap,
            rows,
            stg,
            map: (0..slots).collect(),
            graphs,
            bgraphs: BTreeMap::new(),
            agraphs: BTreeMap::new(),
            cur: 0,
            ev,
            aev,
            verify_ev,
            done_ev,
            round_dev_ms: 0.0,
            append_dev_ms: 0.0,
            rounds: 0,
            appended: 0,
            adaptive_tree: false,
            check: None,
            inflight: false,
            app_chained: false,
        })
    }

    /// Load the drafter (the W8 head screen, A2c's gate form) on `hip`'s device.
    pub fn boot(
        hip: &'h HipThread,
        prebuilt: &Path,
        pack: &Path,
        ck: &Path,
        recs: &super::store::PackRecs,
        rows: u64,
        slots: usize,
    ) -> anyhow::Result<Self> {
        let t0 = std::time::Instant::now();
        let lc = LoadCounters::new();
        // the plugin set lives for the process (the drafter's table borrows it)
        let ps: &'static PluginSet = Box::leak(Box::new(PluginSet::load_named(
            hip, prebuilt, &PLUGINS, &lc,
        )?));
        let mut c = Dev::new(hip, ps)?;
        let slots = slots.max(1);
        let kv_bf16 = kv_bf16_enabled();
        let mut dr = Df2::load(&mut c, pack, ck, HeadForm::W8, slots as u64, kv_bf16)?;
        // QW4-DF2-P1: source MASK_ID from `recs` (supports both bf16 and FITQ-I4 int8row embeddings)
        let mask_bf16 = super::store::embed_rows(recs, &[MASK_ID])?;
        let mut mask_f32 = Vec::with_capacity((D * 4) as usize);
        for pair in mask_bf16.chunks_exact(2) {
            mask_f32.extend_from_slice(&[0, 0, pair[0], pair[1]]);
        }
        c.write(dr.mask_dev, &mask_f32)?;
        dr.mask_row = mask_f32;
        let tap = c.alloc(NTAP * rows * D * 2)?;
        let stg = hip.host_malloc(STG_BYTES)?;
        let ctx_mib = ((slots as u64 - 1) * dr.cstride * 2 * NL as u64) as f64 / 1048576.0;
        let ev = [
            hip.create_event(EventFlags::Default)?,
            hip.create_event(EventFlags::Default)?,
        ];
        let aev = [
            hip.create_event(EventFlags::Default)?,
            hip.create_event(EventFlags::Default)?,
        ];
        let verify_ev = hip.create_event(EventFlags::DisableTiming)?;
        let done_ev = hip.create_event(EventFlags::DisableTiming)?;
        println!(
            "fndf2 rank0: drafter resident {:.1} MiB (iu8 layers + W8 head screen + bf16 rerank + \
             {} KV rings + the tap buffer {} rows + {} more slot contexts {:.1} MiB) in {:.1} s",
            c.bytes as f64 / 1048576.0,
            if kv_bf16 { "bf16" } else { "f32" },
            rows,
            slots - 1,
            ctx_mib,
            t0.elapsed().as_secs_f64()
        );
        let graphs = (0..slots).map(|_| None).collect();
        Ok(Self {
            c,
            dr,
            tap,
            rows,
            stg,
            map: (0..slots).collect(),
            graphs,
            bgraphs: BTreeMap::new(),
            agraphs: BTreeMap::new(),
            cur: 0,
            ev,
            aev,
            verify_ev,
            done_ev,
            round_dev_ms: 0.0,
            append_dev_ms: 0.0,
            rounds: 0,
            appended: 0,
            adaptive_tree: false,
            check: std::env::var("QW4DFP_B2_CHECK")
                .is_ok_and(|v| v == "1")
                .then_some((0, 0, 0)),
            inflight: false,
            app_chained: false,
        })
    }

    /// QW4-DF2 Phase 2: true when this rank runs the TP=2 shared-head + fused drafter.
    #[must_use]
    pub fn is_tp2(&self) -> bool {
        self.dr.tp2.is_some()
    }

    /// Wave 2B: event recorded on the target stream once `fn119a_walk_w8` + verify taps are ready.
    #[must_use]
    pub fn verify_ev(&self) -> &Event {
        &self.verify_ev
    }

    /// Wave 2B Phase 3: launch `qw4_df2_vemb_i8` on `stream` (the target verify stream) reading
    /// `dr.btab + Df2::T_PTOKS` directly from GPU memory and dequantizing `bucket * w` verify
    /// rows from pinned UVA `emb_i8` into `out_bf16` (`rk.emb`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_vemb_i8(
        &self,
        stream: &Stream,
        emb_q_dev: u64,
        emb_sc_dev: u64,
        out_bf16: u64,
        n: usize,
        bucket: u32,
        w: u32,
    ) -> anyhow::Result<()> {
        let rows = u64::from(bucket) * u64::from(w);
        let plug = self
            .c
            .plugin_of("qw4_df2_vemb_i8")
            .unwrap_or("qw4_df2_tp2");
        let (f, d) = self
            .c
            .table
            .get(plug, "qw4_df2_vemb_i8")
            .with_context(|| format!("{plug}::qw4_df2_vemb_i8 not loaded"))?;
        let args = [
            A::P(self.dr.btab + Df2::T_PTOKS),
            A::P(emb_q_dev),
            A::P(emb_sc_dev),
            A::P(out_bf16),
            i(n as u64)?,
            i(u64::from(bucket))?,
            i(u64::from(w))?,
        ];
        ensure!(
            args.len() == d.arg.len(),
            "qw4_df2_vemb_i8: {} args (manifest {})",
            args.len(),
            d.arg.len()
        );
        let mut img = vec![0u8; d.kernarg_segment_size as usize];
        for (a, desc) in args.iter().zip(&d.arg) {
            let o = desc.offset as usize;
            match *a {
                A::P(v) => img[o..o + 8].copy_from_slice(&v.to_le_bytes()),
                A::I(v) => img[o..o + 4].copy_from_slice(&v.to_le_bytes()),
                A::L(v) => img[o..o + 8].copy_from_slice(&v.to_le_bytes()),
                A::F(v) => img[o..o + 4].copy_from_slice(&v.to_le_bytes()),
            }
        }
        self.c.hip.launch(
            f,
            [u32::try_from(rows)?, 1, 1],
            [256, 1, 1],
            0,
            stream,
            &mut img,
        )?;
        Ok(())
    }

    /// Wave 2B: boot self-test proving GPU `qw4_df2_anch_emb_i8` (pinned UVA int8row dequant)
    /// matches host `store::embed_rows` bit-for-bit across 64 tokens spanning the full vocab.
    pub fn self_test_emb_i8(
        &mut self,
        recs: &super::store::PackRecs,
        emb_q_dev: u64,
        emb_sc_dev: u64,
    ) -> anyhow::Result<()> {
        let vocab = self.dr.vocab as u32;
        let mut ids: Vec<u32> = (0..58u64)
            .map(|i| ((i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 17) % u64::from(vocab)) as u32)
            .collect();
        ids.extend_from_slice(&[0, 1, self.dr.mask_id, 124_159, 124_160, vocab - 1]);
        ensure!(ids.len() == 64, "df2 emb self-test size");
        let row_bytes = (self.dr.d * 2) as usize;
        for chunk in ids.chunks(MB as usize) {
            let n = chunk.len();
            let mut tb = vec![0u8; n * 4];
            for (j, &tok) in chunk.iter().enumerate() {
                tb[4 * j..4 * j + 4].copy_from_slice(&tok.to_le_bytes());
            }
            self.c.write(self.dr.btab + Df2::T_ANCH, &tb)?;
            self.c.launch(
                "qw4_df2_anch_emb_i8",
                [n as u64, 1, 1],
                256,
                &[
                    A::P(self.dr.btab + Df2::T_ANCH),
                    A::P(emb_q_dev),
                    A::P(emb_sc_dev),
                    A::P(self.dr.anch_bf16),
                    i(n as u64)?,
                ],
            )?;
            let got = self.c.read(self.dr.anch_bf16, (n * row_bytes) as u64)?;
            let want = super::store::embed_rows(recs, chunk)?;
            ensure!(
                got == want,
                "Wave 2B: qw4_df2_anch_emb_i8 differs from host embed_rows on {chunk:?}"
            );
        }
        Ok(())
    }

    /// Track C1: TP=2 device draw+walk with GPU presence_penalty bitset (`qw4_df2_walk_w8_pen`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_walk_pen_tp2(
        &mut self,
        stream: &Stream,
        n: usize,
        seam: u64,
        win_own: u64,
        ctr: u64,
        rp: u64,
        sq: u64,
        pen_bits: u64,
        out: u64,
        rowout: u64,
        rows_max: i32,
    ) -> anyhow::Result<()> {
        self.c.launch_on(
            stream,
            "qw4_df2_walk_w8_pen",
            [n as u64, 1, 1],
            256,
            &[
                A::P(seam),
                A::P(win_own),
                A::P(ctr),
                A::P(rp),
                A::P(sq),
                A::P(pen_bits),
                A::P(out),
                A::P(rowout),
                A::I(n as i32),
                A::I(rows_max),
            ],
        )
    }

    /// Track C1: TP=1 device draw+walk with GPU presence_penalty bitset (`qw4_df2_draw_walk_w8_pen`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_walk_pen_tp1(
        &mut self,
        stream: &Stream,
        n: usize,
        seam_a: u64,
        seam_b: u64,
        rp: u64,
        sq: u64,
        pen_bits: u64,
        out: u64,
        rowout: u64,
    ) -> anyhow::Result<()> {
        self.c.launch_on(
            stream,
            "qw4_df2_draw_walk_w8_pen",
            [n as u64, 1, 1],
            256,
            &[
                A::P(seam_a),
                A::P(seam_b),
                A::P(rp),
                A::P(sq),
                A::P(pen_bits),
                A::P(out),
                A::P(rowout),
                A::I(n as i32),
            ],
        )
    }

    /// Item 5: pre-capture all compacted append buckets (`APPEND_BUCKETS`) and `(n, k_out)`
    /// batched round graphs at boot so live concurrency bursts (`c=1..8`) never pay lazy HIP
    /// graph capture stalls mid-request. Stream-independent and does not execute kernels during
    /// capture.
    pub fn precapture(&mut self, pairs: &[(usize, usize)]) -> anyhow::Result<(usize, usize)> {
        if self.check.is_some() {
            return Ok((0, 0));
        }
        let hip = self.c.hip;
        let mut na = 0usize;
        for &m_app_u64 in &APPEND_BUCKETS {
            let m_app = m_app_u64 as usize;
            if self.agraphs.contains_key(&m_app) {
                continue;
            }
            hip.begin_capture(&self.c.st, StreamCaptureMode::ThreadLocal)?;
            self.dr
                .store_batch_compact(&mut self.c, m_app_u64, self.tap, self.rows)?;
            let g = hip.end_capture(&self.c.st)?;
            self.agraphs.insert(m_app, hip.instantiate(&g)?);
            na += 1;
        }
        let mut nb = 0usize;
        for &(n, k_out) in pairs {
            if !(1..=MB as usize).contains(&n) || !(1..BLOCK as usize).contains(&k_out) {
                continue;
            }
            let key = (n, k_out);
            if self.bgraphs.contains_key(&key) {
                continue;
            }
            hip.begin_capture(&self.c.st, StreamCaptureMode::ThreadLocal)?;
            self.dr
                .round_b_k(&mut self.c, n as u64, k_out as u64, true)?;
            let g = hip.end_capture(&self.c.st)?;
            self.bgraphs.insert(key, hip.instantiate(&g)?);
            nb += 1;
        }
        Ok((na, nb))
    }

    /// Wave 2B: issue the entire DFlash2 append + draft round directly on `target_stream`
    /// right behind `fn119a_walk_w8` BEFORE the host waits for verify! Keeping everything on
    /// `target_stream` avoids cross-stream `StreamWaitEvent` HW queue contention during the
    /// 40-layer target verify graph. Zero host syncs.
    #[allow(clippy::too_many_arguments)]
    pub fn issue_ahead(
        &mut self,
        target_stream: &Stream,
        walk_out_dev: u64,
        emb_q_dev: u64,
        emb_sc_dev: u64,
        pos0: &[u32],
        couple: &[super::couple::CoupleRow],
        w: u32,
        k_out: usize,
        tree_rows: u32,
    ) -> anyhow::Result<bool> {
        if self.check.is_some() {
            return Ok(false);
        }
        self.settle()?;
        let n = pos0.len();
        let nw = n as u64 * u64::from(w);
        if !(1..=MB as usize).contains(&n)
            || !(1..BLOCK as usize).contains(&k_out)
            || !(1..=APR).contains(&nw)
        {
            return Ok(false);
        }
        let m_app = append_bucket(nw) as usize;
        let key = (n, k_out);
        let hip = self.c.hip;
        // Capture missing append / round graphs on `c.st` (graph execs are stream-independent).
        if !self.agraphs.contains_key(&m_app) {
            hip.begin_capture(&self.c.st, StreamCaptureMode::ThreadLocal)?;
            self.dr
                .store_batch_compact(&mut self.c, m_app as u64, self.tap, self.rows)?;
            let g = hip.end_capture(&self.c.st)?;
            self.agraphs.insert(m_app, hip.instantiate(&g)?);
        }
        if !self.bgraphs.contains_key(&key) {
            hip.begin_capture(&self.c.st, StreamCaptureMode::ThreadLocal)?;
            self.dr
                .round_b_k(&mut self.c, n as u64, k_out as u64, true)?;
            let g = hip.end_capture(&self.c.st)?;
            self.bgraphs.insert(key, hip.instantiate(&g)?);
        }
        let meta_bytes = n * 32;
        {
            let dst = &mut self.stg.as_mut_slice()[STG_AHEAD_META..STG_AHEAD_META + meta_bytes];
            dst.fill(0);
            for (s, &p0) in pos0.iter().enumerate() {
                ensure!(s < self.map.len(), "df2 ahead: slot {s}");
                let o = s * 32;
                let ctx = u32::try_from(self.map[s])?;
                dst[o..o + 4].copy_from_slice(&p0.to_le_bytes());
                dst[o + 4..o + 8].copy_from_slice(&ctx.to_le_bytes());
                if let Some(&cr) = couple.get(s) {
                    for (q, wv) in cr.into_iter().enumerate() {
                        dst[o + 8 + 4 * q..o + 12 + 4 * q].copy_from_slice(&wv.to_le_bytes());
                    }
                }
            }
        }
        // 1. H2D `ahead_meta` directly on `target_stream` (already strictly ordered behind walk).
        let (meta_dev, meta_off) = self.c.find(self.dr.ahead_meta, meta_bytes as u64)?;
        hip.run_batch(&[saber_hip::Job::MemcpyPinned {
            dev: meta_dev,
            dev_offset: meta_off,
            host: &self.stg,
            host_offset: STG_AHEAD_META as u64,
            bytes: meta_bytes as u64,
            kind: saber_hip::MemcpyKind::HostToDevice,
            stream: target_stream,
        }])?;
        // 2. Populate `btab` from `walk_out` + `ahead_meta`, then dequant anchor embeddings via UVA.
        self.c.launch_on(
            target_stream,
            "qw4_df2_prep_ahead",
            [1, 1, 1],
            256,
            &[
                A::P(walk_out_dev),
                A::P(self.dr.ahead_meta),
                A::P(self.dr.btab),
                i(n as u64)?,
                i(u64::from(w))?,
            ],
        )?;
        self.c.launch_on(
            target_stream,
            "qw4_df2_anch_emb_i8",
            [n as u64, 1, 1],
            256,
            &[
                A::P(self.dr.btab + Df2::T_ANCH),
                A::P(emb_q_dev),
                A::P(emb_sc_dev),
                A::P(self.dr.anch_bf16),
                i(n as u64)?,
            ],
        )?;
        // 3. Batch append graph + draft graph + async D2H of `ptoks` (+ lattice for b1/b2 tree) + `done_ev`.
        let out_bytes = 64 * n;
        let is_rank1 = self.dr.tp2.as_ref().is_some_and(|t| t.rank == 1);
        let max_tree_n = if tree_b2_enabled() { TREE_MAX_B } else { 1 };
        let want_tree = !is_rank1
            && tree_rows >= 2
            && (1..=max_tree_n).contains(&n)
            && k_out == (BLOCK - 1) as usize;
        let cand_bytes = n * ((BLOCK - 1) * TOPK * 8) as usize;
        let scores_bytes = n * ((BLOCK - 1) * TOPK * TOPK * 4) as usize;
        let (out_dev, out_off) = self.c.find(self.dr.btab + Df2::T_PTOKS, out_bytes as u64)?;
        let mut jobs = Vec::with_capacity(11);
        jobs.push(saber_hip::Job::RecordEvent {
            event: &self.aev[0],
            stream: target_stream,
        });
        jobs.push(saber_hip::Job::GraphLaunch {
            exec: &self.agraphs[&m_app],
            stream: target_stream,
        });
        jobs.push(saber_hip::Job::RecordEvent {
            event: &self.aev[1],
            stream: target_stream,
        });
        jobs.push(saber_hip::Job::RecordEvent {
            event: &self.ev[0],
            stream: target_stream,
        });
        jobs.push(saber_hip::Job::GraphLaunch {
            exec: &self.bgraphs[&key],
            stream: target_stream,
        });
        jobs.push(saber_hip::Job::RecordEvent {
            event: &self.ev[1],
            stream: target_stream,
        });
        jobs.push(saber_hip::Job::MemcpyPinned {
            dev: out_dev,
            dev_offset: out_off,
            host: &self.stg,
            host_offset: STG_OUT as u64,
            bytes: out_bytes as u64,
            kind: saber_hip::MemcpyKind::DeviceToHost,
            stream: target_stream,
        });
        if want_tree {
            let (cand_dev, cand_off) = self.c.find(self.dr.cand, cand_bytes as u64)?;
            let (scores_dev, scores_off) = self.c.find(self.dr.scores, scores_bytes as u64)?;
            jobs.push(saber_hip::Job::MemcpyPinned {
                dev: cand_dev,
                dev_offset: cand_off,
                host: &self.stg,
                host_offset: STG_CAND as u64,
                bytes: cand_bytes as u64,
                kind: saber_hip::MemcpyKind::DeviceToHost,
                stream: target_stream,
            });
            jobs.push(saber_hip::Job::MemcpyPinned {
                dev: scores_dev,
                dev_offset: scores_off,
                host: &self.stg,
                host_offset: STG_SCORES as u64,
                bytes: scores_bytes as u64,
                kind: saber_hip::MemcpyKind::DeviceToHost,
                stream: target_stream,
            });
        }
        jobs.push(saber_hip::Job::RecordEvent {
            event: &self.done_ev,
            stream: target_stream,
        });
        hip.run_batch(&jobs)?;
        Ok(true)
    }

    /// Wave 2B + Item 2: complete an in-flight `issue_ahead` round, hiding `on_inflight` (PLE
    /// pregather) before syncing `done_ev`, then reading `ptoks` and optional per-slot `TreePlan`s.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_ahead<F>(
        &mut self,
        n: usize,
        k_out: usize,
        kept_rows: u64,
        anchors: &[u32],
        couple: &[super::couple::CoupleRow],
        tree_rows: u32,
        on_inflight: F,
    ) -> anyhow::Result<(Vec<Vec<u32>>, Vec<Option<saber_engine::spec_tree::TreePlan>>)>
    where
        F: FnOnce() -> anyhow::Result<()>,
    {
        on_inflight()?;
        self.sync_and_read_ahead(n, k_out, kept_rows, anchors, couple, tree_rows)
    }

    /// Completed TP2 append and draft. Both streams are on the same GPU.
    /// The gaps include host scheduling and other work, including the walk.
    /// Read only after done_ev has completed and before reusing the events.
    pub(super) fn round_spans_ms(&self, target_end: &Event) -> anyhow::Result<[f64; 4]> {
        let hip = self.c.hip;
        Ok([
            f64::from(hip.elapsed_ms(target_end, &self.aev[0])?),
            f64::from(hip.elapsed_ms(&self.aev[0], &self.aev[1])?),
            f64::from(hip.elapsed_ms(&self.aev[1], &self.ev[0])?),
            f64::from(hip.elapsed_ms(&self.ev[0], &self.ev[1])?),
        ])
    }

    /// Wave 2B + Item 2: sync `done_ev` and parse completed `issue_ahead` drafts (+ optional trees).
    pub fn sync_and_read_ahead(
        &mut self,
        n: usize,
        k_out: usize,
        kept_rows: u64,
        anchors: &[u32],
        couple: &[super::couple::CoupleRow],
        tree_rows: u32,
    ) -> anyhow::Result<(Vec<Vec<u32>>, Vec<Option<saber_engine::spec_tree::TreePlan>>)> {
        let hip = self.c.hip;
        hip.sync_event(&self.done_ev)?;
        if self.rounds % 64 == 0 {
            self.append_dev_ms = f64::from(hip.elapsed_ms(&self.aev[0], &self.aev[1])?);
            self.round_dev_ms = f64::from(hip.elapsed_ms(&self.ev[0], &self.ev[1])?);
        }
        self.rounds += 1;
        self.appended += kept_rows;
        let out_bytes = 64 * n;
        let is_rank1 = self.dr.tp2.as_ref().is_some_and(|t| t.rank == 1);
        let max_tree_n = if tree_b2_enabled() { TREE_MAX_B } else { 1 };
        let want_tree = !is_rank1
            && tree_rows >= 2
            && (1..=max_tree_n).contains(&n)
            && k_out == (BLOCK - 1) as usize;
        let cand_seq = ((BLOCK - 1) * TOPK * 8) as usize;
        let scores_seq = ((BLOCK - 1) * TOPK * TOPK * 4) as usize;
        let stg_buf = self.stg.as_slice();
        let w = &stg_buf[STG_OUT..STG_OUT + out_bytes];
        let out: Vec<Vec<u32>> = (0..n)
            .map(|q| {
                (1..=k_out)
                    .map(|j| {
                        let o = 64 * q + 4 * j;
                        u32::from_le_bytes([w[o], w[o + 1], w[o + 2], w[o + 3]])
                    })
                    .collect()
            })
            .collect();
        let plans = if want_tree && anchors.len() >= n {
            let cand_b = &stg_buf[STG_CAND..STG_CAND + n * cand_seq];
            let scores_b = &stg_buf[STG_SCORES..STG_SCORES + n * scores_seq];
            Self::build_tree_plans(
                n,
                tree_rows,
                self.adaptive_tree,
                &anchors[..n],
                cand_b,
                scores_b,
                couple,
            )
        } else {
            vec![None; n]
        };
        Ok((out, plans))
    }

    /// Wave 2B: drain a refused `issue_ahead` dummy round (`T_ASLOT` was all -1, zero KV mutation).
    pub fn drain_ahead(&mut self) -> anyhow::Result<()> {
        self.c.hip.sync_event(&self.done_ev)?;
        Ok(())
    }

    /// QW4-DF2-P2: the device allocation owning `addr` inside the drafter's buffers (for `pcache`
    /// D2H/H2D of DF2 context KV rings).
    pub fn owner(&self, addr: u64) -> Option<(&DevicePtr, u64)> {
        self.c.find_opt(addr, 1)
    }

    /// QW4-DF2-P2: the `2 * NL` logical device regions holding `slot`'s live DF2 context KV rings
    /// at sequence length `len` (`<= WINDOW` rows per K/V ring).
    pub fn kv_regions(&self, slot: u32, len: u32) -> anyhow::Result<Vec<Vec<(u64, u64)>>> {
        let s = slot as usize;
        ensure!(
            s < self.map.len(),
            "df2: slot {s} past {} contexts",
            self.map.len()
        );
        Ok(self.dr.kv_regions(self.map[s], len))
    }

    /// QW4-DFP-B1: point the drafter at pool slot `s`'s context (its rings + its round graph).
    pub fn select(&mut self, s: usize) -> anyhow::Result<()> {
        ensure!(
            s < self.map.len(),
            "df2: slot {s} past {} contexts",
            self.map.len()
        );
        self.cur = s;
        self.dr.point(self.map[s] as u64)
    }

    /// QW4-DFP-B1: two pool slots traded their sequences (`Ready` / `Leave` moves): their
    /// contexts trade too.
    pub fn swap(&mut self, a: usize, b: usize) {
        if a < self.map.len() && b < self.map.len() && a != b {
            self.map.swap(a, b);
            let c = self.map[self.cur] as u64;
            // a context index below `nslots` by construction
            let _ = self.dr.point(c);
        }
    }

    /// Append the taps of the last target pass's rows `r0..r0 + n` (positions `pos0..`) to the
    /// drafter's context. When `target_stream` is `Some(ts)`, orders `c.st` behind `ts` on the GPU
    /// (zero host sync!) and orders `ts` behind the finished append so prefill never stalls the host.
    pub fn append_after(
        &mut self,
        pos0: u64,
        r0: u64,
        n: u64,
        target_stream: Option<&saber_hip::Stream>,
    ) -> anyhow::Result<()> {
        ensure!(r0 + n <= self.rows, "taps {r0}+{n} past {} rows", self.rows);
        self.settle()?;
        let hip = self.c.hip;
        if let Some(ts) = target_stream {
            hip.record_event(&self.verify_ev, ts)?;
            hip.stream_wait_event(&self.c.st, &self.verify_ev)?;
        }
        // Only the last `WINDOW` rows affect the drafter's sliding window ring!
        let skip = n.saturating_sub(WINDOW);
        let mut done = skip;
        if target_stream.is_some() {
            hip.record_event(&self.aev[0], &self.c.st)?;
            // Pre-fill all <= 32 chunk `ppos` words in STG_APP (0..128 B) so zero host sync_stream
            // is needed between consecutive `store_from` chunks on the same stream `c.st`.
            let mut ci = 0usize;
            {
                let mut d = done;
                let buf = self.stg.as_mut_slice();
                while d < n {
                    let t = (n - d).min(APR);
                    let off = STG_APP + 4 * ci;
                    buf[off..off + 4].copy_from_slice(&u32::try_from(pos0 + d)?.to_le_bytes());
                    d += t;
                    ci += 1;
                }
            }
            let mut idx = 0usize;
            while done < n {
                let t = (n - done).min(APR);
                let sl = self
                    .stg
                    .slice(STG_APP + 4 * idx, 4)
                    .context("stg ppos slice")?;
                self.c.write_async(self.dr.ppos, sl)?;
                self.dr
                    .store_from(&mut self.c, t, Some((self.tap, self.rows, r0 + done)))?;
                done += t;
                idx += 1;
            }
            hip.record_event(&self.aev[1], &self.c.st)?;
            if let Some(ts) = target_stream {
                hip.stream_wait_event(ts, &self.aev[1])?;
            }
            self.inflight = true;
            self.appended += n - skip;
            return Ok(());
        }
        let mut dev = 0.0;
        while done < n {
            let t = (n - done).min(APR);
            self.c
                .write(self.dr.ppos, &u32::try_from(pos0 + done)?.to_le_bytes())?;
            hip.record_event(&self.aev[0], &self.c.st)?;
            // A4: the bf16 taps read in place (A3 staged them through the host, 0.69 ms a step)
            self.dr
                .store_from(&mut self.c, t, Some((self.tap, self.rows, r0 + done)))?;
            hip.record_event(&self.aev[1], &self.c.st)?;
            hip.sync_event(&self.aev[1])?;
            dev += f64::from(hip.elapsed_ms(&self.aev[0], &self.aev[1])?);
            done += t;
        }
        self.append_dev_ms = dev;
        self.appended += n - skip;
        Ok(())
    }

    /// Append the taps of the last target pass's rows `r0..r0 + n` (positions `pos0..`) to the
    /// drafter's context. The pass must have finished on the target's stream.
    #[allow(dead_code)]
    pub fn append(&mut self, pos0: u64, r0: u64, n: u64) -> anyhow::Result<()> {
        self.append_after(pos0, r0, n, None)
    }

    /// QW4-DFP-B2 / QW4-DF2-P1: compacted, graph-captured batched append after a verify of `nrows`
    /// rows (<= APR): `e` = (pool slot, first row position, first verify row, rows kept).
    /// - `after_verify`: if `Some(s)`, orders `c.st` behind `s` on the GPU via `verify_ev` (no host
    ///   `sync_stream`!).
    /// - `wait`: if `Some(t)`, leaves the append in flight and orders `t` behind `aev[1]`.
    /// - `chain_round`: if `true`, returns without syncing `aev[1]` because `draft_b` runs next on
    ///   the same stream `c.st` and will sync `ev[1]`.
    pub fn append_b(
        &mut self,
        nrows: u64,
        e: &[(usize, u32, u64, u64)],
        after_verify: Option<&saber_hip::Stream>,
        wait: Option<&saber_hip::Stream>,
        chain_round: bool,
    ) -> anyhow::Result<()> {
        self.settle()?;
        ensure!(
            (1..=APR).contains(&nrows) && nrows <= self.rows,
            "df2: a batched append of {nrows} rows"
        );
        let mut pos = [0i32; APR as usize];
        let mut sl = [-1i32; APR as usize];
        let mut row_idx = [0i32; APR as usize];
        let mut kept = 0usize;
        for &(s, p0, r0, n) in e {
            ensure!(
                r0 + n <= nrows && s < self.map.len(),
                "df2: append {s} {r0}+{n}"
            );
            let ctx = i32::try_from(self.map[s])?;
            for j in 0..n {
                ensure!(kept < APR as usize, "df2: kept rows past {APR}");
                pos[kept] = i32::try_from(u64::from(p0) + j)?;
                sl[kept] = ctx;
                row_idx[kept] = i32::try_from(r0 + j)?;
                kept += 1;
            }
        }
        self.append_b_inner(nrows, &pos, &sl, &row_idx, kept, after_verify, wait, chain_round)
    }

    /// QW4-W4: batched append for arbitrary non-contiguous verify row indices (e.g. a tree's
    /// accepted `path_rows[0..=depth]`). `e` = (pool slot, first position `pos0`, `row_indices`).
    pub fn append_b_rows(
        &mut self,
        nrows: u64,
        e: &[(usize, u32, &[usize])],
        after_verify: Option<&saber_hip::Stream>,
        wait: Option<&saber_hip::Stream>,
        chain_round: bool,
    ) -> anyhow::Result<()> {
        self.settle()?;
        ensure!(
            (1..=APR).contains(&nrows) && nrows <= self.rows,
            "df2: a batched row append of {nrows} rows"
        );
        let mut pos = [0i32; APR as usize];
        let mut sl = [-1i32; APR as usize];
        let mut row_idx = [0i32; APR as usize];
        let mut kept = 0usize;
        for &(s, p0, rows) in e {
            ensure!(s < self.map.len(), "df2: append_rows slot {s}");
            let ctx = i32::try_from(self.map[s])?;
            for (j, &r) in rows.iter().enumerate() {
                ensure!(
                    (r as u64) < nrows && kept < APR as usize,
                    "df2: append_rows {s} row {r} / {nrows}"
                );
                pos[kept] = i32::try_from(u64::from(p0) + j as u64)?;
                sl[kept] = ctx;
                row_idx[kept] = i32::try_from(r)?;
                kept += 1;
            }
        }
        self.append_b_inner(nrows, &pos, &sl, &row_idx, kept, after_verify, wait, chain_round)
    }

    #[allow(clippy::too_many_arguments)]
    fn append_b_inner(
        &mut self,
        _nrows: u64,
        pos: &[i32; APR as usize],
        sl: &[i32; APR as usize],
        row_idx: &[i32; APR as usize],
        kept: usize,
        after_verify: Option<&saber_hip::Stream>,
        wait: Option<&saber_hip::Stream>,
        chain_round: bool,
    ) -> anyhow::Result<()> {
        ensure!(kept >= 1, "df2: empty batched append");
        let m_app = append_bucket(kept as u64) as usize;
        let hip = self.c.hip;
        {
            let dst = &mut self.stg.as_mut_slice()[STG_APP..STG_APP + (3 * APR * 4) as usize];
            let mut o = 0usize;
            for arr in [pos, sl, row_idx] {
                for &v in arr {
                    dst[o..o + 4].copy_from_slice(&v.to_le_bytes());
                    o += 4;
                }
            }
        }
        if !self.agraphs.contains_key(&m_app) {
            if let Some(vs) = after_verify {
                hip.record_event(&self.verify_ev, vs)?;
                hip.stream_wait_event(&self.c.st, &self.verify_ev)?;
            }
            let slice = self
                .stg
                .slice(STG_APP, (3 * APR * 4) as usize)
                .context("stg app slice")?;
            self.c.write_async(self.dr.btab + Df2::T_APOS, slice)?;
            hip.begin_capture(&self.c.st, StreamCaptureMode::ThreadLocal)?;
            self.dr
                .store_batch_compact(&mut self.c, m_app as u64, self.tap, self.rows)?;
            let g = hip.end_capture(&self.c.st)?;
            self.agraphs.insert(m_app, hip.instantiate(&g)?);
            let mut jobs = vec![
                saber_hip::Job::RecordEvent {
                    event: &self.aev[0],
                    stream: &self.c.st,
                },
                saber_hip::Job::GraphLaunch {
                    exec: &self.agraphs[&m_app],
                    stream: &self.c.st,
                },
                saber_hip::Job::RecordEvent {
                    event: &self.aev[1],
                    stream: &self.c.st,
                },
            ];
            if let Some(t) = wait {
                jobs.push(saber_hip::Job::StreamWaitEvent {
                    stream: t,
                    event: &self.aev[1],
                });
            }
            hip.run_batch(&jobs)?;
        } else {
            // Steady state: submit verify handoff + H2D + graph launch + events in 1 HipThread batch.
            let (btab_dev, btab_off) = self.c.find(self.dr.btab + Df2::T_APOS, 3 * APR * 4)?;
            let mut jobs = Vec::with_capacity(7);
            if let Some(vs) = after_verify {
                jobs.push(saber_hip::Job::RecordEvent {
                    event: &self.verify_ev,
                    stream: vs,
                });
                jobs.push(saber_hip::Job::StreamWaitEvent {
                    stream: &self.c.st,
                    event: &self.verify_ev,
                });
            }
            jobs.push(saber_hip::Job::MemcpyPinned {
                dev: btab_dev,
                dev_offset: btab_off,
                host: &self.stg,
                host_offset: STG_APP as u64,
                bytes: 3 * APR * 4,
                kind: saber_hip::MemcpyKind::HostToDevice,
                stream: &self.c.st,
            });
            jobs.push(saber_hip::Job::RecordEvent {
                event: &self.aev[0],
                stream: &self.c.st,
            });
            jobs.push(saber_hip::Job::GraphLaunch {
                exec: &self.agraphs[&m_app],
                stream: &self.c.st,
            });
            jobs.push(saber_hip::Job::RecordEvent {
                event: &self.aev[1],
                stream: &self.c.st,
            });
            if let Some(t) = wait {
                jobs.push(saber_hip::Job::StreamWaitEvent {
                    stream: t,
                    event: &self.aev[1],
                });
            }
            hip.run_batch(&jobs)?;
        }
        self.appended += kept as u64;
        if wait.is_some() {
            // QW4-DFP-B3: left in flight; the target's stream (its next pass rewrites the taps)
            // waits for it on the card, the host does not
            self.inflight = true;
            return Ok(());
        }
        if chain_round {
            self.app_chained = true;
            return Ok(());
        }
        hip.sync_event(&self.aev[1])?;
        self.append_dev_ms = f64::from(hip.elapsed_ms(&self.aev[0], &self.aev[1])?);
        Ok(())
    }

    /// QW4-DFP-B3: an append left in flight finished (its device ms recorded).
    fn settle(&mut self) -> anyhow::Result<()> {
        if self.inflight {
            let hip = self.c.hip;
            hip.sync_event(&self.aev[1])?;
            self.append_dev_ms = f64::from(hip.elapsed_ms(&self.aev[0], &self.aev[1])?);
            self.inflight = false;
        }
        Ok(())
    }

    /// QW4-DFP-B2 / QW4-DF2-P1: one batched round for `e` = (pool slot, anchor, anchor position),
    /// <= MB sequences, drafting `k_out` (`1..=BLOCK - 1`) tokens per sequence (bit-exact prefix
    /// of [`Self::draft`]). Uses `recs` for bf16 anchor gather + on-card `qw4_df2_emb_fill` +
    /// pinned async H2D/D2H.
    pub fn draft_b(
        &mut self,
        recs: &super::store::PackRecs,
        e: &[(usize, u32, u64)],
        k_out: usize,
        couple: &[super::couple::CoupleRow],
    ) -> anyhow::Result<Vec<Vec<u32>>> {
        self.draft_b_hook(recs, e, k_out, couple, || Ok(()))
    }

/// QW4-W4: exact host mirror of `qw4_df2_tp2.hip::df_fnc_mix` + `df_fnc_noise` for coupled
/// exponential-race tree expansion (100% lossless: tree still verified by exact `drawn_verdict`).
#[inline]
fn df_fnc_mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn df_fnc_noise(key: u64, id: u32) -> f32 {
    let bits = Self::df_fnc_mix(key ^ Self::df_fnc_mix(u64::from(id)));
    let u = ((bits >> 11) + 1) as f64 * f64::from_bits(0x3ca0_0000_0000_0000);
    (-u.ln()) as f32
}

/// Build a best-first `TreePlan` of `tree_rows` (`2..=16`) and its `(e_tree, e_chain)` expected
/// accepted token counts from one sequence's raw `cand` (`[7][16]` i64 LE) and `scores`
/// (`[7][16][16]` f32 LE), applying coupled Gumbel-race scores when `couple` has `invt_bits != 0`.
fn build_tree_plan_scored(
    tree_rows: u32,
    compute_scores: bool,
    anchor: u32,
    cand_b: &[u8],
    scores_b: &[u8],
    couple: Option<super::couple::CoupleRow>,
) -> Option<(saber_engine::spec_tree::TreePlan, f64, f64)> {
    use saber_engine::spec_tree::{
        best_first, LatticeView, TreePlan, BEST_FIRST_CHILDREN, BEST_FIRST_TEMPERATURE,
    };
    let steps = (BLOCK - 1) as usize;
    let k = TOPK as usize;
    if tree_rows < 2
        || cand_b.len() < steps * k * 8
        || scores_b.len() < steps * k * k * 4
    {
        return None;
    }
    let cand: Vec<i64> = cand_b[..steps * k * 8]
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect();
    let mut scores: Vec<f32> = scores_b[..steps * k * k * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let raw_sv: Vec<f32> = if compute_scores {
        scores.iter().map(|&v| CAP * (v / CAP).tanh()).collect()
    } else {
        Vec::new()
    };
    if let Some([lo, hi, p1, invt_bits, tk]) = couple.filter(|c| c[3] != 0) {
        let base = (u64::from(hi) << 32) | u64::from(lo);
        let invt = f32::from_bits(invt_bits);
        for j in 0..steps {
            let key = base ^ Self::df_fnc_mix(u64::from(p1.wrapping_add(j as u32)).wrapping_mul(0x00FF_51AF_D7ED_558D));
            let c_row = &cand[j * k..(j + 1) * k];
            let mut g_bonus = [0.0f32; 16];
            for c in 0..k {
                let e = Self::df_fnc_noise(key, c_row[c] as u32);
                g_bonus[c] = -e.ln();
            }
            let preds = if j == 0 { 1 } else { k };
            for p in 0..preds {
                let row = &mut scores[(j * k + p) * k..(j * k + p + 1) * k];
                let mut sv = [0.0f32; 16];
                for c in 0..k {
                    sv[c] = CAP * (row[c] / CAP).tanh();
                }
                for c in 0..k {
                    let allow = if tk != 0 && tk < k as u32 {
                        let mut rnk = 0u32;
                        for o in 0..k {
                            if sv[o] > sv[c] || (sv[o] == sv[c] && c_row[o] < c_row[c]) {
                                rnk += 1;
                            }
                        }
                        rnk < tk
                    } else {
                        true
                    };
                    row[c] = if allow {
                        sv[c] + g_bonus[c] / invt
                    } else {
                        -1e30
                    };
                }
            }
        }
    }
    let lat = LatticeView {
        cand: &cand,
        scores: &scores,
        steps,
        k,
    };
    let nodes = (tree_rows - 1) as usize;
    let tree = best_first(&lat, nodes, BEST_FIRST_CHILDREN, BEST_FIRST_TEMPERATURE).ok()?;
    let (mut e_tree, mut e_chain) = (1.0f64, 1.0f64);
    if compute_scores {
        let sm_prob = |row: &[f32], idx: usize| -> f64 {
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f64;
            for &v in row {
                sum += f64::from((v - mx).exp());
            }
            if sum > 0.0 {
                f64::from((row[idx] - mx).exp()) / sum
            } else {
                0.0
            }
        };
        let raw_row = |depth: usize, prev_c: usize| -> &[f32] {
            let p = if depth == 1 { 0 } else { prev_c };
            &raw_sv[((depth - 1) * k + p) * k..((depth - 1) * k + p + 1) * k]
        };
        let mut p_c = 1.0f64;
        let mut prev_c = 0usize;
        for d in 1..=steps {
            let p = if d == 1 { 0 } else { prev_c };
            let lrow = &scores[((d - 1) * k + p) * k..((d - 1) * k + p + 1) * k];
            let best_c = lrow
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i);
            p_c *= sm_prob(raw_row(d, prev_c), best_c);
            e_chain += p_c;
            prev_c = best_c;
        }
        let nodes = tree.nodes();
        let mut p_node = vec![0.0f64; nodes.len()];
        for (i, n) in nodes.iter().enumerate() {
            let (pp, prev) = match n.parent {
                None => (1.0f64, 0usize),
                Some(pi) => (p_node[pi], nodes[pi].cand as usize),
            };
            let pr = pp * sm_prob(raw_row(n.depth as usize, prev), n.cand as usize);
            p_node[i] = pr;
            e_tree += pr;
        }
    }
    let plan = TreePlan::new(tree, i64::from(anchor), |n| {
        lat.token(n.depth as usize, n.cand as usize)
    })
    .ok()?;
    Some((plan, e_tree, e_chain))
}

/// Item 2: build per-sequence `TreePlan`s for `n <= TREE_MAX_B` slots with joint batch adaptive
/// gating when `adaptive == true` (`b=1` threshold `1.065`, `b=2` threshold `SABER_TREE_B2_THRESH`).
fn build_tree_plans(
    n: usize,
    tree_rows: u32,
    adaptive: bool,
    anchors: &[u32],
    cand_b: &[u8],
    scores_b: &[u8],
    couple: &[super::couple::CoupleRow],
) -> Vec<Option<saber_engine::spec_tree::TreePlan>> {
    let cand_seq = ((BLOCK - 1) * TOPK * 8) as usize;
    let scores_seq = ((BLOCK - 1) * TOPK * TOPK * 4) as usize;
    let mut built = Vec::with_capacity(n);
    let (mut tot_tree, mut tot_chain) = (0.0f64, 0.0f64);
    for q in 0..n {
        let Some((p, et, ec)) = Self::build_tree_plan_scored(
            tree_rows,
            adaptive,
            anchors[q],
            &cand_b[q * cand_seq..(q + 1) * cand_seq],
            &scores_b[q * scores_seq..(q + 1) * scores_seq],
            couple.get(q).copied(),
        ) else {
            return vec![None; n];
        };
        tot_tree += et;
        tot_chain += ec;
        built.push(Some(p));
    }
    if adaptive {
        let thresh = if n == 1 { 1.065 } else { tree_b2_thresh() };
        if tot_tree <= tot_chain * thresh {
            return vec![None; n];
        }
    }
    built
}

/// [`Self::draft_b`] with an `on_inflight` host hook executed AFTER launching the captured
    /// DF2 GPU graph and BEFORE waiting on `c.st` (hides committed-token PLE pregather under the
    /// drafter round).
    pub fn draft_b_hook<F>(
        &mut self,
        recs: &super::store::PackRecs,
        e: &[(usize, u32, u64)],
        k_out: usize,
        couple: &[super::couple::CoupleRow],
        on_inflight: F,
    ) -> anyhow::Result<Vec<Vec<u32>>>
    where
        F: FnOnce() -> anyhow::Result<()>,
    {
        Ok(self
            .draft_b_tree_hook(recs, e, k_out, couple, 0, on_inflight)?
            .0)
    }

    /// QW4-W4: [`Self::draft_b_hook`] that ALSO reads the b1 selector lattice (`cand` 896 B +
    /// `scores` 7,168 B) async on rank 0 when `tree_rows > 0 && n == 1 && k_out == BLOCK - 1`
    /// and builds a (coupled when `couple[0][3] != 0`) `TreePlan` for the next b1 verify step.
    pub fn draft_b_tree_hook<F>(
        &mut self,
        recs: &super::store::PackRecs,
        e: &[(usize, u32, u64)],
        k_out: usize,
        couple: &[super::couple::CoupleRow],
        tree_rows: u32,
        on_inflight: F,
    ) -> anyhow::Result<(Vec<Vec<u32>>, Vec<Option<saber_engine::spec_tree::TreePlan>>)>
    where
        F: FnOnce() -> anyhow::Result<()>,
    {
        self.settle()?;
        let n = e.len();
        ensure!(
            (1..=MB as usize).contains(&n) && (1..BLOCK as usize).contains(&k_out),
            "df2: a batched round of {n} x k {k_out}"
        );
        let hip = self.c.hip;
        let anchors: Vec<u32> = e.iter().map(|&(_, a, _)| a).collect();
        let anch_bytes = n * (self.dr.d * 2) as usize;
        {
            let buf = self.stg.as_mut_slice();
            super::store::embed_rows_into(
                recs,
                &anchors,
                &mut buf[STG_ANCH..STG_ANCH + anch_bytes],
            )?;
            let tab_len = Df2::T_ANCH as usize;
            let tab_dst = &mut buf[STG_TAB..STG_TAB + tab_len];
            tab_dst.fill(0);
            for (j, &(s, anchor, pos)) in e.iter().enumerate() {
                ensure!(s < self.map.len(), "df2: slot {s}");
                let p_off = 4 * j;
                let s_off = 4 * (MB as usize + j);
                let a_off = 4 * (2 * MB as usize + 16 * j);
                tab_dst[p_off..p_off + 4].copy_from_slice(&i32::try_from(pos)?.to_le_bytes());
                tab_dst[s_off..s_off + 4]
                    .copy_from_slice(&i32::try_from(self.map[s])?.to_le_bytes());
                tab_dst[a_off..a_off + 4].copy_from_slice(&(anchor as i32).to_le_bytes());
                if let Some(&cr) = couple.get(j) {
                    let c_off = Df2::T_COUPLE as usize + 20 * j;
                    for (q, w) in cr.into_iter().enumerate() {
                        tab_dst[c_off + 4 * q..c_off + 4 * q + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
            }
        }
        let key = (n, k_out);
        let out_bytes = 64 * n;
        let is_rank1 = self.dr.tp2.as_ref().is_some_and(|t| t.rank == 1);
        let max_tree_n = if tree_b2_enabled() { TREE_MAX_B } else { 1 };
        let want_tree = !is_rank1
            && tree_rows >= 2
            && (1..=max_tree_n).contains(&n)
            && k_out == (BLOCK - 1) as usize;
        let cand_bytes = n * ((BLOCK - 1) * TOPK * 8) as usize;
        let scores_bytes = n * ((BLOCK - 1) * TOPK * TOPK * 4) as usize;
        if !self.bgraphs.contains_key(&key) {
            let tab_sl = self
                .stg
                .slice(STG_TAB, Df2::T_ANCH as usize)
                .context("stg tab slice")?;
            let anch_sl = self
                .stg
                .slice(STG_ANCH, anch_bytes)
                .context("stg anch slice")?;
            self.c.write_async(self.dr.btab, tab_sl)?;
            self.c.write_async(self.dr.anch_bf16, anch_sl)?;
            hip.begin_capture(&self.c.st, StreamCaptureMode::ThreadLocal)?;
            self.dr
                .round_b_k(&mut self.c, n as u64, k_out as u64, true)?;
            let g = hip.end_capture(&self.c.st)?;
            self.bgraphs.insert(key, hip.instantiate(&g)?);
            hip.record_event(&self.ev[0], &self.c.st)?;
            hip.graph_launch(&self.bgraphs[&key], &self.c.st)?;
            hip.record_event(&self.ev[1], &self.c.st)?;
            let out_sl = self
                .stg
                .slice_mut(STG_OUT, out_bytes)
                .context("stg out slice")?;
            self.c.read_async(self.dr.btab + Df2::T_PTOKS, out_sl)?;
            if want_tree {
                let cand_sl = self
                    .stg
                    .slice_mut(STG_CAND, cand_bytes)
                    .context("stg cand slice")?;
                self.c.read_async(self.dr.cand, cand_sl)?;
                let scores_sl = self
                    .stg
                    .slice_mut(STG_SCORES, scores_bytes)
                    .context("stg scores slice")?;
                self.c.read_async(self.dr.scores, scores_sl)?;
            }
            hip.record_event(&self.done_ev, &self.c.st)?;
        } else {
            // Steady state: batch 2 H2Ds + event + graph launch + event + 1..3 D2Hs into 1 HipThread call.
            let (tab_dev, tab_off) = self.c.find(self.dr.btab, Df2::T_ANCH)?;
            let (anch_dev, anch_off) = self.c.find(self.dr.anch_bf16, anch_bytes as u64)?;
            let (out_dev, out_off) = self.c.find(self.dr.btab + Df2::T_PTOKS, out_bytes as u64)?;
            let mut jobs = Vec::with_capacity(8);
            jobs.push(saber_hip::Job::MemcpyPinned {
                dev: tab_dev,
                dev_offset: tab_off,
                host: &self.stg,
                host_offset: STG_TAB as u64,
                bytes: Df2::T_ANCH,
                kind: saber_hip::MemcpyKind::HostToDevice,
                stream: &self.c.st,
            });
            jobs.push(saber_hip::Job::MemcpyPinned {
                dev: anch_dev,
                dev_offset: anch_off,
                host: &self.stg,
                host_offset: STG_ANCH as u64,
                bytes: anch_bytes as u64,
                kind: saber_hip::MemcpyKind::HostToDevice,
                stream: &self.c.st,
            });
            jobs.push(saber_hip::Job::RecordEvent {
                event: &self.ev[0],
                stream: &self.c.st,
            });
            jobs.push(saber_hip::Job::GraphLaunch {
                exec: &self.bgraphs[&key],
                stream: &self.c.st,
            });
            jobs.push(saber_hip::Job::RecordEvent {
                event: &self.ev[1],
                stream: &self.c.st,
            });
            jobs.push(saber_hip::Job::MemcpyPinned {
                dev: out_dev,
                dev_offset: out_off,
                host: &self.stg,
                host_offset: STG_OUT as u64,
                bytes: out_bytes as u64,
                kind: saber_hip::MemcpyKind::DeviceToHost,
                stream: &self.c.st,
            });
            if want_tree {
                let (cand_dev, cand_off) = self.c.find(self.dr.cand, cand_bytes as u64)?;
                let (scores_dev, scores_off) = self.c.find(self.dr.scores, scores_bytes as u64)?;
                jobs.push(saber_hip::Job::MemcpyPinned {
                    dev: cand_dev,
                    dev_offset: cand_off,
                    host: &self.stg,
                    host_offset: STG_CAND as u64,
                    bytes: cand_bytes as u64,
                    kind: saber_hip::MemcpyKind::DeviceToHost,
                    stream: &self.c.st,
                });
                jobs.push(saber_hip::Job::MemcpyPinned {
                    dev: scores_dev,
                    dev_offset: scores_off,
                    host: &self.stg,
                    host_offset: STG_SCORES as u64,
                    bytes: scores_bytes as u64,
                    kind: saber_hip::MemcpyKind::DeviceToHost,
                    stream: &self.c.st,
                });
            }
            jobs.push(saber_hip::Job::RecordEvent {
                event: &self.done_ev,
                stream: &self.c.st,
            });
            hip.run_batch(&jobs)?;
        }
        on_inflight()?;
        hip.sync_event(&self.done_ev)?;
        // Sample GPU event timings every 64 rounds (saves 2 synchronous HipThread IPCs/step).
        let sample_ms = self.rounds % 64 == 0;
        if self.app_chained {
            if sample_ms {
                self.append_dev_ms = f64::from(hip.elapsed_ms(&self.aev[0], &self.aev[1])?);
            }
            self.app_chained = false;
        }
        if sample_ms {
            self.round_dev_ms = f64::from(hip.elapsed_ms(&self.ev[0], &self.ev[1])?);
        }
        self.rounds += 1;
        let stg_buf = self.stg.as_slice();
        let w = &stg_buf[STG_OUT..STG_OUT + out_bytes];
        let out: Vec<Vec<u32>> = (0..n)
            .map(|q| {
                (1..=k_out)
                    .map(|j| {
                        let o = 64 * q + 4 * j;
                        u32::from_le_bytes([w[o], w[o + 1], w[o + 2], w[o + 3]])
                    })
                    .collect()
            })
            .collect();
        let plans = if want_tree {
            let cand_b = &stg_buf[STG_CAND..STG_CAND + cand_bytes];
            let scores_b = &stg_buf[STG_SCORES..STG_SCORES + scores_bytes];
            Self::build_tree_plans(
                n,
                tree_rows,
                self.adaptive_tree,
                &anchors,
                cand_b,
                scores_b,
                couple,
            )
        } else {
            vec![None; n]
        };
        if is_rank1 {
            return Ok((out, vec![None; n]));
        }
        if self.check.is_some() {
            let cur = self.cur;
            let (mut seqs, mut tot, mut eq) = (0u64, 0u64, 0u64);
            for (j, &(s, anchor, pos)) in e.iter().enumerate() {
                self.select(s)?;
                let v = self.draft(recs, anchor, pos)?;
                let same = v[..k_out]
                    .iter()
                    .zip(&out[j])
                    .filter(|(a, b)| a == b)
                    .count() as u64;
                if same != k_out as u64 {
                    println!(
                        "fndf2 b2check MISMATCH: n {n} k {k_out} seq {j} slot {s} pos {pos}: single {:?} batched {:?}",
                        &v[..k_out],
                        out[j]
                    );
                }
                seqs += 1;
                tot += k_out as u64;
                eq += same;
            }
            self.select(cur)?;
            if let Some(c) = self.check.as_mut() {
                c.0 += seqs;
                c.1 += tot;
                c.2 += eq;
                if c.0 % 512 < seqs {
                    println!(
                        "fndf2 b2check: sequences {} drafts equal {} / {}",
                        c.0, c.2, c.1
                    );
                }
            }
        }
        Ok((out, plans))
    }

    /// The block round at `anchor` (position `pos`): the 7 drafts (chain7).
    pub fn draft(
        &mut self,
        recs: &super::store::PackRecs,
        anchor: u32,
        pos: u64,
    ) -> anyhow::Result<Vec<u32>> {
        self.settle()?;
        let hip = self.c.hip;
        let ab = super::store::embed_rows(recs, &[anchor])?;
        let mut x = Vec::with_capacity((BLOCK * self.dr.d * 4) as usize);
        for pair in ab.chunks_exact(2) {
            x.extend_from_slice(&[0, 0, pair[0], pair[1]]);
        }
        for _ in 1..BLOCK {
            x.extend_from_slice(&self.dr.mask_row);
        }
        self.c.write(self.dr.hres, &x)?;
        self.c
            .write(self.dr.ppos + 4, &u32::try_from(pos)?.to_le_bytes())?;
        self.c.write(self.dr.ptoks, &anchor.to_le_bytes())?;
        let s = self.map[self.cur];
        if self.graphs[s].is_none() {
            hip.begin_capture(&self.c.st, StreamCaptureMode::ThreadLocal)?;
            self.dr.round(&mut self.c, None)?;
            let g = hip.end_capture(&self.c.st)?;
            self.graphs[s] = Some(hip.instantiate(&g)?);
        }
        hip.record_event(&self.ev[0], &self.c.st)?;
        hip.graph_launch(
            self.graphs[s].as_ref().context("the round graph")?,
            &self.c.st,
        )?;
        hip.record_event(&self.ev[1], &self.c.st)?;
        let w = self.c.read(self.dr.ptoks, 64)?;
        hip.sync_event(&self.ev[1])?;
        self.round_dev_ms = f64::from(hip.elapsed_ms(&self.ev[0], &self.ev[1])?);
        self.rounds += 1;
        Ok((1..BLOCK as usize)
            .map(|j| u32::from_le_bytes([w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]]))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The runtime's consts are the drafter's checked geometry (A1's flag law / design note).
    #[test]
    fn qw4dfp_a2_consts_are_the_incoai_geometry() {
        assert_eq!(D, 2048);
        assert_eq!(HQ / KVH, 8);
        assert_eq!(CP, 2 * 2 * (D / 16));
        assert_eq!(super::super::df2spec::BLOCK, BLOCK);
        assert_eq!(super::super::df2spec::WINDOW, WINDOW);
        assert_eq!(super::super::df2spec::TAPS.len() as u64, NTAP);
        assert_eq!(PLUGINS[0], "qw4_df2");
    }

    /// QW4-DF2-P1: append bucket law and BTAB disjointness.
    #[test]
    fn qw4df2_p1_append_buckets_and_btab_layout() {
        assert_eq!(append_bucket(1), 1);
        assert_eq!(append_bucket(3), 4);
        assert_eq!(append_bucket(7), 8);
        assert_eq!(append_bucket(14), 16);
        assert_eq!(append_bucket(17), 24);
        assert_eq!(append_bucket(64), 64);
        const { assert!(Df2::T_ANCH < Df2::T_APOS) };
        const { assert!(Df2::T_AROW + 4 * APR == BTAB) };
        const { assert!(STG_CAND + TREE_MAX_B * ((BLOCK - 1) * TOPK * 8) as usize <= STG_SCORES) };
        const { assert!(STG_SCORES + TREE_MAX_B * ((BLOCK - 1) * TOPK * TOPK * 4) as usize <= STG_BYTES as usize) };
        const { assert!(STG_SCORES + TREE_MAX_B * ((BLOCK - 1) * TOPK * TOPK * 4) as usize <= STG_AHEAD_META) };
        const { assert!(STG_AHEAD_META + 256 <= STG_BYTES as usize) };
    }

    /// QW4-DF2-P2: bf16 context KV ring sizing (10 MiB max/slot, 5 KiB/row, 2*NL regions).
    #[test]
    fn qw4df2_p2_kv_ring_geometry() {
        let bf16_ring = WINDOW * KVH * HD * 2;
        let f32_ring = WINDOW * KVH * HD * 4;
        assert_eq!(bf16_ring, 1 << 20); // 1 MiB per layer per K or V
        assert_eq!(2 * NL as u64 * bf16_ring, 10 << 20); // 10 MiB max per slot
        assert_eq!(2 * NL as u64 * f32_ring, 20 << 20); // 20 MiB f32 control
        assert_eq!(2 * NL as u64 * KVH * HD * 2, 5120); // 5 KiB/token
    }
}
