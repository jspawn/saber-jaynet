#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context};
use saber_exec::{ArgBindings, LaunchCounters, LaunchCtx, Launcher, LoadCounters, PluginSet};
use saber_hip::{DeviceAddr, DevicePtr, HipThread, Job, Stream, StreamFlags};
use saber_kernels::abi::{self, SigArg};
use saber_kernels::rules::{ArgValue, LaunchDescriptor, Shape, Slot};
use saber_mem::fitq::{
    f16_to_f32, f32_to_bf16, resolve_fitq_target, FitqFile, FitqKind, TQDMIX_CODE_PLAIN8,
};
use saber_model::nemochonk::{special, FfnKind, MixerKind, NemoChonkConfig, TekkenBpe};
use saber_serve::engine::SampledLogprobs;
use saber_serve::sampler::{
    EntropyNoise, NoiseSource, PenaltyContext, RowParams, Sampler, SeededNoise,
};
use saber_serve::sampling::SamplingParams;

use super::dflash2::{CoupleParams, NemoChonkDflash2, TapCapture, DFLASH2_PLUGINS};
use super::serve;

mod prefix;

pub enum Mode {
    Serve {
        host: String,
        port: u16,
        served_name: String,
    },
    OneShot {
        prompt: String,
        decode: usize,
    },
}

pub struct ExecArgs {
    pub model_dir: PathBuf,
    pub dflash2_dir: Option<PathBuf>,
    pub prebuilt: PathBuf,
    pub hip_lib: String,
    pub devices: Vec<i32>,
    pub max_ctx: usize,
    pub max_chunk: usize,
    pub mode: Mode,
}

#[derive(Debug, Clone)]
pub struct SamplingSpec {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    pub logprobs: Option<i32>,
}

impl Default for SamplingSpec {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
            logprobs: None,
        }
    }
}

impl SamplingSpec {
    fn params(&self) -> SamplingParams {
        SamplingParams {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            repetition_penalty: self.repetition_penalty,
            seed: self.seed,
            logprobs: self.logprobs,
            ..SamplingParams::default()
        }
    }

    fn row_params(&self, vocab: usize) -> RowParams {
        RowParams::resolve(&self.params(), vocab)
    }
}

#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub id: u64,
    pub tokens: Vec<u32>,
    pub decode: usize,
    pub ignore_eos: bool,
    pub sampling: SamplingSpec,
    pub forced_prefix: Option<saber_serve::sampling::ForcedPrefix>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationFinish {
    Stop,
    Length,
    Abort,
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn align64(n: usize) -> usize {
    (n + 63) & !63
}

fn div_ceil(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

fn f32_slice_as_bytes(s: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 4);
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u64_slice_as_bytes(s: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 8);
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i32_slice_as_bytes(s: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 4);
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Host-RAM embedding table (`tok_embeddings.weight`, 0 VRAM). Supports `int8row`, `exact`, and `packedrow`.
enum EmbedTable {
    Int8Row {
        u8_data: Vec<u8>,
        scales: Vec<f32>,
        vocab: usize,
        dim: usize,
    },
    Bf16 {
        data: Vec<u8>,
        vocab: usize,
        dim: usize,
    },
}

impl EmbedTable {
    fn load(fitq: &FitqFile, name: &str) -> anyhow::Result<Self> {
        let t = fitq.tensor(name)?;
        ensure!(t.shape.len() == 2, "{name}: expected 2D embedding");
        let vocab = t.shape[0] as usize;
        let dim = t.shape[1] as usize;
        if t.kind == FitqKind::Int8Row {
            let u8_data = fitq.read_part(name, "u8")?;
            let sr = fitq.read_part(name, "scale")?;
            ensure!(u8_data.len() == vocab * dim && sr.len() == vocab * 2);
            let scales: Vec<f32> = sr
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            return Ok(Self::Int8Row {
                u8_data,
                scales,
                vocab,
                dim,
            });
        }
        let data = fitq.decode_tensor_bf16(name)?;
        ensure!(data.len() == vocab * dim * 2);
        Ok(Self::Bf16 { data, vocab, dim })
    }

    fn lookup_bf16_bytes(&self, tokens: &[u32], out: &mut Vec<u8>) {
        out.clear();
        match self {
            Self::Int8Row {
                u8_data,
                scales,
                vocab,
                dim,
            } => {
                out.reserve(tokens.len() * dim * 2);
                for &tok in tokens {
                    let row_idx = (tok as usize).min(vocab - 1);
                    let sc = scales[row_idx];
                    let row = &u8_data[row_idx * dim..(row_idx + 1) * dim];
                    for &u in row {
                        let b = f32_to_bf16((f32::from(u) - 128.0) * sc);
                        out.extend_from_slice(&b.to_le_bytes());
                    }
                }
            }
            Self::Bf16 { data, vocab, dim } => {
                let row_b = dim * 2;
                out.reserve(tokens.len() * row_b);
                for &tok in tokens {
                    let row_idx = (tok as usize).min(vocab - 1);
                    out.extend_from_slice(&data[row_idx * row_b..(row_idx + 1) * row_b]);
                }
            }
        }
    }
}

/// Reusable rendezvous. A failed rank permanently breaks the entire group:
/// it is unsafe to reuse a partial reduction for the next request.
#[derive(Default)]
struct Round {
    generation: u64,
    arrived: usize,
    failure: Option<String>,
}

#[derive(Default)]
struct Rendezvous {
    state: Mutex<Round>,
    wake: Condvar,
}

impl Rendezvous {
    fn fail(&self, reason: String) {
        self.state.lock().unwrap().failure.get_or_insert(reason);
        self.wake.notify_all();
    }

    fn wait(&self, ranks: usize, timeout: Duration) -> anyhow::Result<()> {
        if ranks == 1 {
            return Ok(());
        }
        let mut state = self.state.lock().unwrap();
        let generation = state.generation;
        state.arrived += 1;
        if state.arrived == ranks {
            state.arrived = 0;
            state.generation += 1;
            self.wake.notify_all();
        } else {
            let (next, timeout) = self
                .wake
                .wait_timeout_while(state, timeout, |s| {
                    s.generation == generation && s.failure.is_none()
                })
                .unwrap();
            state = next;
            if timeout.timed_out() && state.generation == generation {
                state
                    .failure
                    .get_or_insert_with(|| "rank rendezvous timed out".into());
                self.wake.notify_all();
            }
        }
        if let Some(reason) = &state.failure {
            bail!("NemoChonk rank group failed: {reason}");
        }
        Ok(())
    }
}

/// Wake peers on any early return or panic, including during model load.
struct RankGuard<'a> {
    group: &'a Rendezvous,
    rank: usize,
    finished: bool,
}

impl Drop for RankGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.group
                .fail(format!("rank {} exited unexpectedly", self.rank));
        }
    }
}

/// Deterministic host-RAM AllReduce across EP ranks (28 x [M, 768] f32 per step).
struct EpAllReduce {
    world_size: usize,
    slots: Vec<Mutex<Vec<f32>>>,
    cache_disabled: std::sync::atomic::AtomicBool,
    barrier: Rendezvous,
}

impl EpAllReduce {
    fn new(world_size: usize) -> Self {
        let slots = (0..world_size).map(|_| Mutex::new(Vec::new())).collect();
        Self {
            world_size,
            slots,
            cache_disabled: Default::default(),
            barrier: Rendezvous::default(),
        }
    }

    fn sum_inplace(&self, rank: usize, data: &mut [f32]) -> anyhow::Result<()> {
        if self.world_size <= 1 {
            return Ok(());
        }
        {
            let mut slot = self.slots[rank].lock().unwrap();
            slot.clear();
            slot.extend_from_slice(data);
        }
        self.barrier
            .wait(self.world_size, Duration::from_secs(60))?;
        // Deterministic sum order 0..world_size so all ranks get bit-identical results.
        let guards: Vec<_> = self.slots.iter().map(|m| m.lock().unwrap()).collect();
        for (i, dst) in data.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for g in &guards {
                acc += g[i];
            }
            *dst = acc;
        }
        drop(guards);
        self.barrier.wait(self.world_size, Duration::from_secs(60))
    }
}

/// Command broadcast from rank 0 driver to worker ranks (rank 1..world_size).
#[derive(Debug, Clone)]
enum WorkerCmd {
    Prefix {
        slot: usize,
        pos: usize,
        restore: bool,
    },
    ResetState,
    VerifySnapshot,
    ReplayGdp {
        commit_len: usize,
    },
    ForwardChunk {
        tokens: Vec<u32>,
        pos0: usize,
        compute_logits: bool,
        stash_gdp: bool,
    },
    Shutdown,
}

#[derive(Debug, Clone, Copy)]
struct WideConn {
    read: [f32; 3],
    write: [f32; 3],
    ret: [f32; 3],
}

fn read_bf16_3(fitq: &FitqFile, name: &str) -> anyhow::Result<[f32; 3]> {
    let raw = fitq.decode_tensor_bf16(name)?;
    ensure!(raw.len() == 6, "{name}: expected 3 bf16 values, got {} B", raw.len());
    Ok([
        bf16_to_f32(u16::from_le_bytes([raw[0], raw[1]])),
        bf16_to_f32(u16::from_le_bytes([raw[2], raw[3]])),
        bf16_to_f32(u16::from_le_bytes([raw[4], raw[5]])),
    ])
}

fn load_wide_read(fitq: &FitqFile, name: &str) -> anyhow::Result<[f32; 3]> {
    let l = read_bf16_3(fitq, name)?;
    Ok([sigmoid_f32(l[0]), sigmoid_f32(l[1]), sigmoid_f32(l[2])])
}

fn load_wide_conn(fitq: &FitqFile, prefix: &str, max_forget: f32) -> anyhow::Result<WideConn> {
    let r = read_bf16_3(fitq, &format!("{prefix}.reader.read_logit"))?;
    let w = read_bf16_3(fitq, &format!("{prefix}.writer.write_logit"))?;
    let ret = read_bf16_3(fitq, &format!("{prefix}.writer.discount.retention_logit"))?;
    Ok(WideConn {
        read: [sigmoid_f32(r[0]), sigmoid_f32(r[1]), sigmoid_f32(r[2])],
        write: [
            2.0 * sigmoid_f32(w[0]),
            2.0 * sigmoid_f32(w[1]),
            2.0 * sigmoid_f32(w[2]),
        ],
        ret: [
            1.0 - max_forget * sigmoid_f32(-ret[0]),
            1.0 - max_forget * sigmoid_f32(-ret[1]),
            1.0 - max_forget * sigmoid_f32(-ret[2]),
        ],
    })
}

fn upload_bytes(hip: &HipThread, stream: &Stream, bytes: &[u8]) -> anyhow::Result<DevicePtr> {
    let ptr = hip.malloc(bytes.len().max(4) as u64)?;
    if !bytes.is_empty() {
        hip.memcpy_h2d_blocking(&ptr, bytes, stream)?;
    }
    Ok(ptr)
}

enum LinearKind {
    Plain8 {
        u8_buf: DevicePtr,
        s_row_buf: DevicePtr, // FP32 [N]
    },
    Packed {
        streams_buf: DevicePtr,
        s_row_buf: DevicePtr, // FP32 [N]
        unit: f32,
        code: i32,
        input_major: bool,
    },
    ExactBf16 {
        w_bf16: DevicePtr,
    },
}

/// Unified linear projection weight supporting FITQ 1.0 & 2.0 `plain8`, `packed` (all 22 codes,
/// `row_major` or `input_major`, FP32 `s_row`), and `exact` (`BF16`/`F16`/`F32`/`block_float`).
struct LinearWeight {
    kind: LinearKind,
    out_signs_buf: Option<DevicePtr>,
    in_signs_addr: Option<DeviceAddr>,
    sign_in_key: Option<String>,
    n: usize,
    k: usize,
    rot_in: u32,
    rot_out: u32,
}

impl LinearWeight {
    fn load(
        fitq: &FitqFile,
        hip: &HipThread,
        stream: &Stream,
        signs_cache: &mut HashMap<String, DevicePtr>,
        name: &str,
    ) -> anyhow::Result<Self> {
        let t = fitq.tensor(name)?;
        ensure!(t.shape.len() == 2, "{name}: expected 2D weight, got {:?}", t.shape);
        let n = t.shape[0] as usize;
        let k = if let Some(bf) = &t.block_float {
            if bf.format == "fp4" {
                (t.shape[1] as usize) * 2
            } else {
                t.shape[1] as usize
            }
        } else {
            t.shape[1] as usize
        };

        if t.kind == FitqKind::Exact {
            let bf16 = fitq.decode_tensor_bf16(name)?;
            let w_bf16 = upload_bytes(hip, stream, &bf16)?;
            return Ok(Self {
                kind: LinearKind::ExactBf16 { w_bf16 },
                out_signs_buf: None,
                in_signs_addr: None,
                sign_in_key: None,
                n,
                k,
                rot_in: 1,
                rot_out: 1,
            });
        }

        let s_row_f32 = fitq.read_s_row_f32(name)?;
        let s_row_buf = upload_bytes(hip, stream, &f32_slice_as_bytes(&s_row_f32))?;
        let out_signs_buf = if t.rot_out > 1 {
            let ob = fitq.read_part(name, "out_signs")?;
            Some(upload_bytes(hip, stream, &ob)?)
        } else {
            None
        };
        let (in_signs_addr, sign_in_key) = if t.rot_in > 1 {
            let sign_name = t
                .sign_in
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("{name}: rot_in={} missing sign_in", t.rot_in))?;
            let addr = if let Some(existing) = signs_cache.get(sign_name) {
                existing.addr()
            } else {
                let sb = fitq.read_part(sign_name, "bits")?;
                let ptr = upload_bytes(hip, stream, &sb)?;
                let a = ptr.addr();
                signs_cache.insert(sign_name.to_owned(), ptr);
                a
            };
            (Some(addr), Some(sign_name.to_owned()))
        } else {
            (None, None)
        };

        let kind = match t.kind {
            FitqKind::Plain8 => {
                let u8_bytes = fitq.read_part(name, "u8")?;
                let u8_buf = upload_bytes(hip, stream, &u8_bytes)?;
                LinearKind::Plain8 { u8_buf, s_row_buf }
            }
            FitqKind::Packed => {
                let code = t
                    .code
                    .ok_or_else(|| anyhow::anyhow!("{name}: packed missing code"))?;
                let unit = t
                    .unit
                    .ok_or_else(|| anyhow::anyhow!("{name}: packed missing unit"))?;
                let st_bytes = fitq.read_part(name, "streams")?;
                let streams_buf = upload_bytes(hip, stream, &st_bytes)?;
                LinearKind::Packed {
                    streams_buf,
                    s_row_buf,
                    unit,
                    code: code as i32,
                    input_major: t.tile_order_input_major,
                }
            }
            other => bail!("{name}: unsupported linear weight kind {other:?}"),
        };

        Ok(Self {
            kind,
            out_signs_buf,
            in_signs_addr,
            sign_in_key,
            n,
            k,
            rot_in: t.rot_in,
            rot_out: t.rot_out,
        })
    }

    fn shares_input_transform(&self, other: &Self) -> bool {
        !matches!(self.kind, LinearKind::ExactBf16 { .. })
            && !matches!(other.kind, LinearKind::ExactBf16 { .. })
            && self.rot_in == other.rot_in
            && self.sign_in_key == other.sign_in_key
    }
}

/// Optional snapshot + stashed-input buffers per GDP layer for exact O(1ms) DFlash2 rollback.
struct GdpVerifyBufs {
    // Snapshot of pre-verify recurrent + conv state
    snap_q_conv: DevicePtr,
    snap_k_conv: DevicePtr,
    snap_v_conv: DevicePtr,
    snap_state: DevicePtr,
    // Stashed inputs [max_verify, ...] from the verify forward pass for instant partial replay
    stash_q: DevicePtr,
    stash_k: DevicePtr,
    stash_v: DevicePtr,
    stash_decay: DevicePtr,
    stash_beta: DevicePtr,
}

impl GdpVerifyBufs {
    fn alloc(hip: &HipThread, max_verify: usize) -> anyhow::Result<Self> {
        Ok(Self {
            snap_q_conv: hip.malloc((3 * 3072 * 2) as u64)?,
            snap_k_conv: hip.malloc((3 * 9216 * 2) as u64)?,
            snap_v_conv: hip.malloc((3 * 4608 * 2) as u64)?,
            snap_state: hip.malloc((24 * 128 * 64 * 4) as u64)?,
            stash_q: hip.malloc((max_verify * 3072 * 2) as u64)?,
            stash_k: hip.malloc((max_verify * 9216 * 2) as u64)?,
            stash_v: hip.malloc((max_verify * 4608 * 2) as u64)?,
            stash_decay: hip.malloc((max_verify * 24 * 4) as u64)?,
            stash_beta: hip.malloc((max_verify * 72 * 4) as u64)?,
        })
    }
}

struct GdpLayer {
    wq: LinearWeight,
    wk: LinearWeight,
    wv: LinearWeight,
    wo_gate: LinearWeight,
    wo: LinearWeight,
    w_decay: DevicePtr,
    w_beta: DevicePtr,
    q_conv_w: DevicePtr,
    k_conv_w: DevicePtr,
    v_conv_w: DevicePtr,
    a_neg_exp: DevicePtr,
    dt_bias: DevicePtr,
    o_norm: DevicePtr,
    // Mutable recurrent state (reset on new request):
    q_conv_state: DevicePtr,
    k_conv_state: DevicePtr,
    v_conv_state: DevicePtr,
    state: DevicePtr,
    verify: Option<GdpVerifyBufs>,
}

struct DsaLayer {
    wq: LinearWeight,
    wo: LinearWeight,
    wk: LinearWeight,
    wv: LinearWeight,
    idx_k_norm_w: DevicePtr,
    idx_k_norm_b: DevicePtr,
    idx_q_norm_w: DevicePtr,
    idx_q_norm_b: DevicePtr,
    idx_wk: LinearWeight,
    idx_wq_b: LinearWeight,
    idx_w_proj: DevicePtr,
    // Mutable KV + indexer caches:
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    k_idx_cache: DevicePtr,
}

enum MixerWeights {
    Gdp(GdpLayer),
    Dsa(DsaLayer),
}

struct DenseFfnLayer {
    w1: LinearWeight,
    w2: LinearWeight,
}

struct MoeFfnLayer {
    shortcut_norm: DevicePtr,
    shortcut_read_w: [f32; 3],
    gate: DevicePtr,
    router_biases: DevicePtr,
    down_proj: LinearWeight,
    up_proj: LinearWeight,
    routed_norm: DevicePtr,
    shared_w1: LinearWeight,
    shared_w2: LinearWeight,
    gu_in_signs_addr: Option<DeviceAddr>,
    gu_rot_in: u32,
    gu_rot_out: u32,
    dn_rot_in: u32,
    dn_rot_out: u32,
    input_major: bool,
    // Single contiguous slab holding all local experts' streams/u8 + FP32 s_row + signs:
    _slab: DevicePtr,
    gu_streams_ptrs: DevicePtr,
    gu_srow_ptrs: DevicePtr,
    gu_out_signs_ptrs: DevicePtr,
    gu_units: DevicePtr,
    gu_codes: DevicePtr,
    dn_streams_ptrs: DevicePtr,
    dn_srow_ptrs: DevicePtr,
    dn_out_signs_ptrs: DevicePtr,
    dn_in_signs_ptrs: DevicePtr,
    dn_units: DevicePtr,
    dn_codes: DevicePtr,
}

enum FfnWeights {
    None,
    Dense(DenseFfnLayer),
    Moe(MoeFfnLayer),
}

struct LayerWeights {
    mixer_sublayer: usize,
    attn_norm: DevicePtr,
    attn_conn: WideConn,
    mixer: MixerWeights,
    ffn_norm: Option<DevicePtr>,
    ffn_conn: Option<WideConn>,
    ffn: FfnWeights,
}

struct Scratch {
    dummy_buf: DevicePtr,      // 16-byte dummy for optional null sign pointers
    embed_bf16: DevicePtr,
    streams_bf16: DevicePtr,
    cur_bf16: DevicePtr,
    shortcut_bf16: DevicePtr,
    rot_in_f32: DevicePtr,     // max(M * 12288) f32
    gemm_out_f32: DevicePtr,   // max(M * 12288) f32
    attn_out_bf16: DevicePtr,  // M * 4096 bf16
    update_bf16: DevicePtr,    // M * 3072 bf16
    // GDP scratch
    gdp_q: DevicePtr,          // M * 3072 bf16
    gdp_k: DevicePtr,          // M * 9216 bf16
    gdp_v: DevicePtr,          // M * 4608 bf16
    gdp_q_conv: DevicePtr,     // M * 3072 bf16
    gdp_k_conv: DevicePtr,     // M * 9216 bf16
    gdp_v_conv: DevicePtr,     // M * 4608 bf16
    gdp_gate: DevicePtr,       // M * 1536 bf16
    gdp_decay_f32: DevicePtr,  // M * 24 f32
    gdp_beta_f32: DevicePtr,   // M * 72 f32
    // DSA scratch
    dsa_q: DevicePtr,          // M * 4096 bf16
    dsa_k: DevicePtr,          // M * 256 bf16
    dsa_v: DevicePtr,          // M * 256 bf16
    dsa_k_idx_raw: DevicePtr,  // M * 128 bf16
    dsa_k_idx: DevicePtr,      // M * 128 bf16
    dsa_q_norm: DevicePtr,     // M * 3072 bf16
    dsa_q_idx_f32: DevicePtr,  // M * 512 f32
    dsa_w_idx_f32: DevicePtr,  // M * 4 f32
    dsa_scores_f32: DevicePtr, // M * max_ctx f32
    dsa_topk_i32: DevicePtr,   // M * topk i32
    // FFN / MoE scratch
    ffn_mid_bf16: DevicePtr,   // M * 12288 bf16
    shared_out_bf16: DevicePtr,// M * 3072 bf16
    moe_logits_f32: DevicePtr, // M * 512 f32
    moe_top_ids: DevicePtr,    // M * 10 i32
    moe_top_w: DevicePtr,      // M * 10 f32
    moe_act_tok: DevicePtr,    // (M*10) i32
    moe_act_exp: DevicePtr,    // (M*10) i32
    moe_act_w: DevicePtr,      // (M*10) f32
    moe_act_cnt: DevicePtr,    // 1 i32
    moe_latent_bf16: DevicePtr,// M * 768 bf16
    moe_gu_y_f32: DevicePtr,   // (M*10) * 4096 f32
    moe_mid_rot_f32: DevicePtr,// (M*10) * 4096 f32
    moe_dn_y_f32: DevicePtr,   // (M*10) * 768 f32
    moe_latent_sum_f32: DevicePtr, // M * 768 f32
    moe_routed_bf16: DevicePtr,// M * 3072 bf16
    // LM head (rank 0 only; [max_logits_rows, vocab_size] f32)
    logits_f32: Option<DevicePtr>,
    max_logits_rows: usize,
}

impl Scratch {
    fn alloc(
        hip: &HipThread,
        cfg: &NemoChonkConfig,
        max_chunk: usize,
        max_ctx: usize,
        is_rank0: bool,
        max_logits_rows: usize,
    ) -> anyhow::Result<Self> {
        let m = max_chunk;
        let max_act = m * cfg.moe_top_k;
        let alloc = |bytes: usize| hip.malloc(bytes.max(16) as u64);
        Ok(Self {
            dummy_buf: alloc(16)?,
            embed_bf16: alloc(m * cfg.dim * 2)?,
            streams_bf16: alloc(m * cfg.wide_residual_streams * cfg.dim * 2)?,
            cur_bf16: alloc(m * cfg.dim * 2)?,
            shortcut_bf16: alloc(m * cfg.dim * 2)?,
            rot_in_f32: alloc(m * cfg.dense_hidden_dim * 4)?,
            gemm_out_f32: alloc(m * cfg.dense_hidden_dim * 4)?,
            attn_out_bf16: alloc(m * (cfg.attn_n_heads * cfg.attn_head_dim).max(cfg.dim) * 2)?,
            update_bf16: alloc(m * cfg.dim * 2)?,
            gdp_q: alloc(m * 3072 * 2)?,
            gdp_k: alloc(m * 9216 * 2)?,
            gdp_v: alloc(m * 4608 * 2)?,
            gdp_q_conv: alloc(m * 3072 * 2)?,
            gdp_k_conv: alloc(m * 9216 * 2)?,
            gdp_v_conv: alloc(m * 4608 * 2)?,
            gdp_gate: alloc(m * 1536 * 2)?,
            gdp_decay_f32: alloc(m * 24 * 4)?,
            gdp_beta_f32: alloc(m * 72 * 4)?,
            dsa_q: alloc(m * 4096 * 2)?,
            dsa_k: alloc(m * 256 * 2)?,
            dsa_v: alloc(m * 256 * 2)?,
            dsa_k_idx_raw: alloc(m * 128 * 2)?,
            dsa_k_idx: alloc(m * 128 * 2)?,
            dsa_q_norm: alloc(m * 3072 * 2)?,
            dsa_q_idx_f32: alloc(m * 512 * 4)?,
            dsa_w_idx_f32: alloc(m * 4 * 4)?,
            dsa_scores_f32: alloc(m * max_ctx * 4)?,
            dsa_topk_i32: alloc(m * cfg.dsa_topk * 4)?,
            ffn_mid_bf16: alloc(m * cfg.dense_hidden_dim * 2)?,
            shared_out_bf16: alloc(m * cfg.dim * 2)?,
            moe_logits_f32: alloc(m * cfg.moe_num_experts * 4)?,
            moe_top_ids: alloc(m * cfg.moe_top_k * 4)?,
            moe_top_w: alloc(m * cfg.moe_top_k * 4)?,
            moe_act_tok: alloc(max_act * 4)?,
            moe_act_exp: alloc(max_act * 4)?,
            moe_act_w: alloc(max_act * 4)?,
            moe_act_cnt: alloc(4)?,
            moe_latent_bf16: alloc(m * cfg.moe_latent_dim * 2)?,
            moe_gu_y_f32: alloc(max_act * cfg.moe_expert_hidden_dim * 4)?,
            moe_mid_rot_f32: alloc(max_act * cfg.moe_expert_hidden_dim * 4)?,
            moe_dn_y_f32: alloc(max_act * cfg.moe_latent_dim * 4)?,
            moe_latent_sum_f32: alloc(m * cfg.moe_latent_dim * 4)?,
            moe_routed_bf16: alloc(m * cfg.dim * 2)?,
            logits_f32: if is_rank0 {
                Some(alloc(max_logits_rows * cfg.vocab_size * 4)?)
            } else {
                None
            },
            max_logits_rows,
        })
    }
}

struct RankModel {
    rank: usize,
    rank_e0: usize,
    rank_e1: usize,
    cfg: NemoChonkConfig,
    max_ctx: usize,
    max_chunk: usize,
    _signs_cache: HashMap<String, DevicePtr>,
    layers: Vec<LayerWeights>,
    head_read_w: [f32; 3],
    head_norm: DevicePtr,
    lm_head: Option<LinearWeight>,
    scratch: Scratch,
}

impl RankModel {
    fn load(
        fitq: &FitqFile,
        hip: &HipThread,
        stream: &Stream,
        cfg: &NemoChonkConfig,
        rank: usize,
        world_size: usize,
        max_ctx: usize,
        max_chunk: usize,
        dflash_verify_block: Option<usize>,
    ) -> anyhow::Result<Self> {
        let t0 = Instant::now();
        let per_rank = cfg.moe_num_experts / world_size;
        ensure!(
            cfg.moe_num_experts % world_size == 0,
            "moe_num_experts ({}) must divide world_size ({world_size})",
            cfg.moe_num_experts
        );
        let rank_e0 = rank * per_rank;
        let rank_e1 = rank_e0 + per_rank;
        let mut signs_cache: HashMap<String, DevicePtr> = HashMap::new();
        let mut layers = Vec::with_capacity(cfg.blocks.len());

        // Auto-detect FITQ 2.0 / Mistral consolidated 72-sublayer indexing vs FITQ 1.0 40-block indexing.
        let sublayer_layout =
            !fitq.has("layers.0.ffn.ffn.w1.weight") && fitq.has("layers.1.ffn.ffn.w1.weight");

        for blk in &cfg.blocks {
            let mp = format!(
                "layers.{}",
                if sublayer_layout {
                    blk.mixer_sublayer
                } else {
                    blk.index
                }
            );
            let fp = format!(
                "layers.{}",
                if sublayer_layout {
                    blk.ffn_sublayer.unwrap_or(blk.mixer_sublayer)
                } else {
                    blk.index
                }
            );
            let attn_norm = upload_bytes(
                hip,
                stream,
                &fitq.decode_tensor_bf16(&format!("{mp}.attention_norm.weight"))?,
            )?;
            let attn_conn = load_wide_conn(
                fitq,
                &format!("{mp}.attention_connection"),
                cfg.wide_residual_max_forget,
            )?;

            let mixer = match blk.mixer {
                MixerKind::Gdp => {
                    let wq = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{mp}.attention.wq.weight"),
                    )?;
                    let wk = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{mp}.attention.wk.weight"),
                    )?;
                    let wv = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{mp}.attention.wv.weight"),
                    )?;
                    let wo_gate = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{mp}.attention.wo_gate.weight"),
                    )?;
                    let wo = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{mp}.attention.wo.weight"),
                    )?;
                    let w_decay = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!("{mp}.attention.w_decay.weight"))?,
                    )?;
                    let w_beta = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!("{mp}.attention.w_beta.weight"))?,
                    )?;
                    let q_conv_w = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!("{mp}.attention.q_conv1d.weight"))?,
                    )?;
                    let k_conv_w = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!("{mp}.attention.k_conv1d.weight"))?,
                    )?;
                    let v_conv_w = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!("{mp}.attention.v_conv1d.weight"))?,
                    )?;
                    let o_norm = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!("{mp}.attention.o_norm.weight"))?,
                    )?;
                    let a_raw = fitq.decode_tensor_bf16(&format!("{mp}.attention.decay.A_log"))?;
                    let a_neg: Vec<f32> = a_raw
                        .chunks_exact(2)
                        .map(|c| -(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])).exp()))
                        .collect();
                    let a_neg_exp = upload_bytes(hip, stream, &f32_slice_as_bytes(&a_neg))?;
                    let dt_raw = fitq.decode_tensor_bf16(&format!("{mp}.attention.decay.dt_bias"))?;
                    let dt_f32: Vec<f32> = dt_raw
                        .chunks_exact(2)
                        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                        .collect();
                    let dt_bias = upload_bytes(hip, stream, &f32_slice_as_bytes(&dt_f32))?;

                    let q_conv_state = hip.malloc((3 * 3072 * 2) as u64)?;
                    let k_conv_state = hip.malloc((3 * 9216 * 2) as u64)?;
                    let v_conv_state = hip.malloc((3 * 4608 * 2) as u64)?;
                    let state = hip.malloc((24 * 128 * 64 * 4) as u64)?;
                    let verify = match dflash_verify_block {
                        Some(bs) => Some(GdpVerifyBufs::alloc(hip, bs)?),
                        None => None,
                    };

                    MixerWeights::Gdp(GdpLayer {
                        wq,
                        wk,
                        wv,
                        wo_gate,
                        wo,
                        w_decay,
                        w_beta,
                        q_conv_w,
                        k_conv_w,
                        v_conv_w,
                        a_neg_exp,
                        dt_bias,
                        o_norm,
                        q_conv_state,
                        k_conv_state,
                        v_conv_state,
                        state,
                        verify,
                    })
                }
                MixerKind::Dsa => {
                    let wq = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{mp}.attention.wq.weight"),
                    )?;
                    let wo = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{mp}.attention.wo.weight"),
                    )?;
                    let wk = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{mp}.attention.wk.weight"),
                    )?;
                    let wv = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{mp}.attention.wv.weight"),
                    )?;
                    let idx_k_norm_w = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!(
                            "{mp}.attention.indexer.k_norm.weight"
                        ))?,
                    )?;
                    let idx_k_norm_b = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!("{mp}.attention.indexer.k_norm.bias"))?,
                    )?;
                    let idx_q_norm_w = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!(
                            "{mp}.attention.indexer.q_input_norm.weight"
                        ))?,
                    )?;
                    let idx_q_norm_b = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!(
                            "{mp}.attention.indexer.q_input_norm.bias"
                        ))?,
                    )?;
                    let idx_wk = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{mp}.attention.indexer.wk.weight"),
                    )?;
                    let idx_wq_b = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{mp}.attention.indexer.wq_b.weight"),
                    )?;
                    let idx_w_proj = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!(
                            "{mp}.attention.indexer.weights_proj.weight"
                        ))?,
                    )?;
                    let k_cache = hip.malloc((max_ctx * 256 * 2) as u64)?;
                    let v_cache = hip.malloc((max_ctx * 256 * 2) as u64)?;
                    let k_idx_cache = hip.malloc((max_ctx * 128 * 2) as u64)?;
                    MixerWeights::Dsa(DsaLayer {
                        wq,
                        wo,
                        wk,
                        wv,
                        idx_k_norm_w,
                        idx_k_norm_b,
                        idx_q_norm_w,
                        idx_q_norm_b,
                        idx_wk,
                        idx_wq_b,
                        idx_w_proj,
                        k_cache,
                        v_cache,
                        k_idx_cache,
                    })
                }
            };

            let (ffn_norm, ffn_conn, ffn) = match blk.ffn {
                FfnKind::None => (None, None, FfnWeights::None),
                FfnKind::Dense => {
                    let norm = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!("{fp}.ffn_norm.weight"))?,
                    )?;
                    let conn = load_wide_conn(
                        fitq,
                        &format!("{fp}.ffn_connection"),
                        cfg.wide_residual_max_forget,
                    )?;
                    let w1 = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{fp}.ffn.ffn.w1.weight"),
                    )?;
                    let w2 = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{fp}.ffn.ffn.w2.weight"),
                    )?;
                    (Some(norm), Some(conn), FfnWeights::Dense(DenseFfnLayer { w1, w2 }))
                }
                FfnKind::Moe => {
                    let norm = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!("{fp}.ffn_norm.weight"))?,
                    )?;
                    let conn = load_wide_conn(
                        fitq,
                        &format!("{fp}.ffn_connection"),
                        cfg.wide_residual_max_forget,
                    )?;
                    let shortcut_norm = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!("{fp}.shortcut_moe_pre_norm.weight"))?,
                    )?;
                    let shortcut_read_w =
                        load_wide_read(fitq, &format!("{fp}.shortcut_moe_reader.read_logit"))?;
                    let gate = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!("{fp}.gate.weight"))?,
                    )?;
                    let rb_name = if fitq.has(&format!("{fp}.router_biases")) {
                        format!("{fp}.router_biases")
                    } else {
                        format!("{fp}.gate.router_biases")
                    };
                    let rb_raw = fitq.read_part(&rb_name, "data")?;
                    let rb_t = fitq.tensor(&rb_name)?;
                    let rb_f32_bytes = match rb_t.dtype.as_deref().unwrap_or("F32") {
                        "F32" => rb_raw,
                        "BF16" => {
                            let f: Vec<f32> = rb_raw
                                .chunks_exact(2)
                                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                                .collect();
                            f32_slice_as_bytes(&f)
                        }
                        "F16" => {
                            let f: Vec<f32> = rb_raw
                                .chunks_exact(2)
                                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                                .collect();
                            f32_slice_as_bytes(&f)
                        }
                        other => bail!("{rb_name}: unsupported dtype {other}"),
                    };
                    let router_biases = upload_bytes(hip, stream, &rb_f32_bytes)?;
                    let down_proj = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{fp}.routed_expert_down_proj.weight"),
                    )?;
                    let up_proj = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{fp}.routed_expert_up_proj.weight"),
                    )?;
                    let routed_norm = upload_bytes(
                        hip,
                        stream,
                        &fitq.decode_tensor_bf16(&format!("{fp}.routed_expert_norm.weight"))?,
                    )?;
                    let shared_w1 = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{fp}.shared_experts.w1.weight"),
                    )?;
                    let shared_w2 = LinearWeight::load(
                        fitq,
                        hip,
                        stream,
                        &mut signs_cache,
                        &format!("{fp}.shared_experts.w2.weight"),
                    )?;

                    // Inspect first local expert to determine layer-wide rotation & tile order.
                    let first_gu = fitq.tensor(&format!("{fp}.experts.{rank_e0}.gate_up"))?;
                    let first_dn = fitq.tensor(&format!("{fp}.experts.{rank_e0}.down"))?;
                    let gu_rot_in = first_gu.rot_in;
                    let gu_rot_out = first_gu.rot_out;
                    let dn_rot_in = first_dn.rot_in;
                    let dn_rot_out = first_dn.rot_out;
                    let input_major = first_gu.tile_order_input_major;
                    let gu_in_signs_addr = if gu_rot_in > 1 {
                        let gu_sign_name = first_gu.sign_in.as_deref().ok_or_else(|| {
                            anyhow::anyhow!("{fp}.experts.{rank_e0}.gate_up missing sign_in")
                        })?;
                        if let Some(ex) = signs_cache.get(gu_sign_name) {
                            Some(ex.addr())
                        } else {
                            let sb = fitq.read_part(gu_sign_name, "bits")?;
                            let ptr = upload_bytes(hip, stream, &sb)?;
                            let addr = ptr.addr();
                            signs_cache.insert(gu_sign_name.to_owned(), ptr);
                            Some(addr)
                        }
                    } else {
                        None
                    };

                    // Compute contiguous VRAM slab for local experts [rank_e0..rank_e1).
                    // Stores FP32 s_row universally (exact for FITQ 2.0, lossless for FITQ 1.0).
                    let n_loc = rank_e1 - rank_e0;
                    let mut total_bytes = 0usize;
                    let mut layout = Vec::with_capacity(n_loc);
                    for e in rank_e0..rank_e1 {
                        let gu_name = format!("{fp}.experts.{e}.gate_up");
                        let dn_name = format!("{fp}.experts.{e}.down");
                        let gu_t = fitq.tensor(&gu_name)?;
                        let dn_t = fitq.tensor(&dn_name)?;
                        ensure!(
                            gu_t.rot_out == gu_rot_out
                                && dn_t.rot_in == dn_rot_in
                                && dn_t.rot_out == dn_rot_out
                                && gu_t.tile_order_input_major == input_major
                                && dn_t.tile_order_input_major == input_major,
                            "{gu_name}/{dn_name}: inconsistent expert rotation/tile_order within layer"
                        );
                        let (gu_code, gu_unit, gu_w_part) = match gu_t.kind {
                            FitqKind::Packed => (
                                gu_t.code
                                    .ok_or_else(|| anyhow::anyhow!("{gu_name}: missing code"))?
                                    as i32,
                                gu_t.unit.unwrap_or(1.0),
                                "streams",
                            ),
                            FitqKind::Plain8 => (TQDMIX_CODE_PLAIN8 as i32, 1.0f32, "u8"),
                            other => bail!("{gu_name}: unsupported expert kind {other:?}"),
                        };
                        let (dn_code, dn_unit, dn_w_part) = match dn_t.kind {
                            FitqKind::Packed => (
                                dn_t.code
                                    .ok_or_else(|| anyhow::anyhow!("{dn_name}: missing code"))?
                                    as i32,
                                dn_t.unit.unwrap_or(1.0),
                                "streams",
                            ),
                            FitqKind::Plain8 => (TQDMIX_CODE_PLAIN8 as i32, 1.0f32, "u8"),
                            other => bail!("{dn_name}: unsupported expert kind {other:?}"),
                        };

                        let gu_st_len = fitq.part_extent(&gu_name, gu_w_part)?.1 as usize;
                        let gu_sr_len = (gu_t.shape[0] as usize) * 4;
                        let gu_os_len = if gu_rot_out > 1 {
                            fitq.part_extent(&gu_name, "out_signs")?.1 as usize
                        } else {
                            0
                        };
                        let dn_st_len = fitq.part_extent(&dn_name, dn_w_part)?.1 as usize;
                        let dn_sr_len = (dn_t.shape[0] as usize) * 4;
                        let dn_os_len = if dn_rot_out > 1 {
                            fitq.part_extent(&dn_name, "out_signs")?.1 as usize
                        } else {
                            0
                        };
                        let (dn_sign_name, dn_is_len) = if dn_rot_in > 1 {
                            let sn = dn_t
                                .sign_in
                                .as_deref()
                                .ok_or_else(|| anyhow::anyhow!("{dn_name}: missing sign_in"))?
                                .to_owned();
                            let len = fitq.part_extent(&sn, "bits")?.1 as usize;
                            (Some(sn), len)
                        } else {
                            (None, 0)
                        };

                        let o_gu_st = total_bytes;
                        total_bytes += align64(gu_st_len);
                        let o_gu_sr = total_bytes;
                        total_bytes += align64(gu_sr_len);
                        let o_gu_os = total_bytes;
                        total_bytes += align64(gu_os_len);
                        let o_dn_st = total_bytes;
                        total_bytes += align64(dn_st_len);
                        let o_dn_sr = total_bytes;
                        total_bytes += align64(dn_sr_len);
                        let o_dn_os = total_bytes;
                        total_bytes += align64(dn_os_len);
                        let o_dn_is = total_bytes;
                        total_bytes += align64(dn_is_len);

                        layout.push((
                            gu_name,
                            gu_w_part,
                            dn_name,
                            dn_w_part,
                            dn_sign_name,
                            gu_st_len,
                            gu_sr_len,
                            gu_os_len,
                            dn_st_len,
                            dn_sr_len,
                            dn_os_len,
                            dn_is_len,
                            o_gu_st,
                            o_gu_sr,
                            o_gu_os,
                            o_dn_st,
                            o_dn_sr,
                            o_dn_os,
                            o_dn_is,
                            gu_unit,
                            gu_code,
                            dn_unit,
                            dn_code,
                        ));
                    }

                    let mut host_slab = vec![0u8; total_bytes.max(64)];
                    let slab = hip.malloc(total_bytes.max(64) as u64)?;
                    let base_addr = slab.addr().as_u64();

                    let mut gu_streams_ptrs = Vec::with_capacity(n_loc);
                    let mut gu_srow_ptrs = Vec::with_capacity(n_loc);
                    let mut gu_out_signs_ptrs = Vec::with_capacity(n_loc);
                    let mut gu_units = Vec::with_capacity(n_loc);
                    let mut gu_codes = Vec::with_capacity(n_loc);
                    let mut dn_streams_ptrs = Vec::with_capacity(n_loc);
                    let mut dn_srow_ptrs = Vec::with_capacity(n_loc);
                    let mut dn_out_signs_ptrs = Vec::with_capacity(n_loc);
                    let mut dn_in_signs_ptrs = Vec::with_capacity(n_loc);
                    let mut dn_units = Vec::with_capacity(n_loc);
                    let mut dn_codes = Vec::with_capacity(n_loc);

                    for (
                        gu_name,
                        gu_w_part,
                        dn_name,
                        dn_w_part,
                        dn_sign_name,
                        gu_st_len,
                        gu_sr_len,
                        gu_os_len,
                        dn_st_len,
                        dn_sr_len,
                        dn_os_len,
                        dn_is_len,
                        o_gu_st,
                        o_gu_sr,
                        o_gu_os,
                        o_dn_st,
                        o_dn_sr,
                        o_dn_os,
                        o_dn_is,
                        gu_u,
                        gu_c,
                        dn_u,
                        dn_c,
                    ) in layout
                    {
                        fitq.read_part_into(
                            &gu_name,
                            gu_w_part,
                            &mut host_slab[o_gu_st..o_gu_st + gu_st_len],
                        )?;
                        let gu_sr_f32 = fitq.read_s_row_f32(&gu_name)?;
                        host_slab[o_gu_sr..o_gu_sr + gu_sr_len]
                            .copy_from_slice(&f32_slice_as_bytes(&gu_sr_f32));
                        if gu_os_len > 0 {
                            fitq.read_part_into(
                                &gu_name,
                                "out_signs",
                                &mut host_slab[o_gu_os..o_gu_os + gu_os_len],
                            )?;
                        }
                        fitq.read_part_into(
                            &dn_name,
                            dn_w_part,
                            &mut host_slab[o_dn_st..o_dn_st + dn_st_len],
                        )?;
                        let dn_sr_f32 = fitq.read_s_row_f32(&dn_name)?;
                        host_slab[o_dn_sr..o_dn_sr + dn_sr_len]
                            .copy_from_slice(&f32_slice_as_bytes(&dn_sr_f32));
                        if dn_os_len > 0 {
                            fitq.read_part_into(
                                &dn_name,
                                "out_signs",
                                &mut host_slab[o_dn_os..o_dn_os + dn_os_len],
                            )?;
                        }
                        if let Some(sn) = &dn_sign_name {
                            fitq.read_part_into(
                                sn,
                                "bits",
                                &mut host_slab[o_dn_is..o_dn_is + dn_is_len],
                            )?;
                        }

                        gu_streams_ptrs.push(base_addr + o_gu_st as u64);
                        gu_srow_ptrs.push(base_addr + o_gu_sr as u64);
                        gu_out_signs_ptrs.push(if gu_os_len > 0 {
                            base_addr + o_gu_os as u64
                        } else {
                            0
                        });
                        gu_units.push(gu_u);
                        gu_codes.push(gu_c);
                        dn_streams_ptrs.push(base_addr + o_dn_st as u64);
                        dn_srow_ptrs.push(base_addr + o_dn_sr as u64);
                        dn_out_signs_ptrs.push(if dn_os_len > 0 {
                            base_addr + o_dn_os as u64
                        } else {
                            0
                        });
                        dn_in_signs_ptrs.push(if dn_is_len > 0 {
                            base_addr + o_dn_is as u64
                        } else {
                            0
                        });
                        dn_units.push(dn_u);
                        dn_codes.push(dn_c);
                    }

                    hip.memcpy_h2d_blocking(&slab, &host_slab, stream)?;
                    drop(host_slab);

                    let moe = MoeFfnLayer {
                        shortcut_norm,
                        shortcut_read_w,
                        gate,
                        router_biases,
                        down_proj,
                        up_proj,
                        routed_norm,
                        shared_w1,
                        shared_w2,
                        gu_in_signs_addr,
                        gu_rot_in,
                        gu_rot_out,
                        dn_rot_in,
                        dn_rot_out,
                        input_major,
                        _slab: slab,
                        gu_streams_ptrs: upload_bytes(
                            hip,
                            stream,
                            &u64_slice_as_bytes(&gu_streams_ptrs),
                        )?,
                        gu_srow_ptrs: upload_bytes(
                            hip,
                            stream,
                            &u64_slice_as_bytes(&gu_srow_ptrs),
                        )?,
                        gu_out_signs_ptrs: upload_bytes(
                            hip,
                            stream,
                            &u64_slice_as_bytes(&gu_out_signs_ptrs),
                        )?,
                        gu_units: upload_bytes(hip, stream, &f32_slice_as_bytes(&gu_units))?,
                        gu_codes: upload_bytes(hip, stream, &i32_slice_as_bytes(&gu_codes))?,
                        dn_streams_ptrs: upload_bytes(
                            hip,
                            stream,
                            &u64_slice_as_bytes(&dn_streams_ptrs),
                        )?,
                        dn_srow_ptrs: upload_bytes(
                            hip,
                            stream,
                            &u64_slice_as_bytes(&dn_srow_ptrs),
                        )?,
                        dn_out_signs_ptrs: upload_bytes(
                            hip,
                            stream,
                            &u64_slice_as_bytes(&dn_out_signs_ptrs),
                        )?,
                        dn_in_signs_ptrs: upload_bytes(
                            hip,
                            stream,
                            &u64_slice_as_bytes(&dn_in_signs_ptrs),
                        )?,
                        dn_units: upload_bytes(hip, stream, &f32_slice_as_bytes(&dn_units))?,
                        dn_codes: upload_bytes(hip, stream, &i32_slice_as_bytes(&dn_codes))?,
                    };
                    (Some(norm), Some(conn), FfnWeights::Moe(moe))
                }
            };

            layers.push(LayerWeights {
                mixer_sublayer: blk.mixer_sublayer,
                attn_norm,
                attn_conn,
                mixer,
                ffn_norm,
                ffn_conn,
                ffn,
            });
        }

        let head_read_w = load_wide_read(fitq, "wide_residual_readout.read_logit")?;
        let head_norm = upload_bytes(hip, stream, &fitq.decode_tensor_bf16("norm.weight")?)?;
        let lm_head = if rank == 0 {
            let lm = LinearWeight::load(fitq, hip, stream, &mut signs_cache, "output.weight")?;
            ensure!(
                lm.rot_out == 1,
                "output.weight rot_out={} is not supported (expected 1)",
                lm.rot_out
            );
            Some(lm)
        } else {
            None
        };
        let max_logits_rows = dflash_verify_block.unwrap_or(1);
        let scratch = Scratch::alloc(hip, cfg, max_chunk, max_ctx, rank == 0, max_logits_rows)?;
        let (free_b, total_b) = hip.mem_info()?;
        eprintln!(
            "nemochonk rank{rank}: loaded 40 layers (FITQ v{}, layout={}, experts {rank_e0}..{rank_e1}, max_ctx {max_ctx}) in {:.2}s | VRAM free {:.2} / {:.2} GiB",
            fitq.version(),
            if sublayer_layout { "72-sublayer" } else { "40-block" },
            t0.elapsed().as_secs_f64(),
            free_b as f64 / (1024.0 * 1024.0 * 1024.0),
            total_b as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        Ok(Self {
            rank,
            rank_e0,
            rank_e1,
            cfg: cfg.clone(),
            max_ctx,
            max_chunk,
            _signs_cache: signs_cache,
            layers,
            head_read_w,
            head_norm,
            lm_head,
            scratch,
        })
    }

    fn reset_state(&self, hip: &HipThread, stream: &Stream) -> anyhow::Result<()> {
        for layer in &self.layers {
            if let MixerWeights::Gdp(g) = &layer.mixer {
                hip.memset(&g.q_conv_state, 0, stream)?;
                hip.memset(&g.k_conv_state, 0, stream)?;
                hip.memset(&g.v_conv_state, 0, stream)?;
                hip.memset(&g.state, 0, stream)?;
            }
        }
        Ok(())
    }

    /// Snapshot all 32 GDP layers' recurrent & conv states before a speculative verify step (~0.3 ms D2D).
    fn snapshot_gdp(&self, hip: &HipThread, stream: &Stream) -> anyhow::Result<()> {
        let mut jobs = Vec::with_capacity(128);
        for layer in &self.layers {
            if let MixerWeights::Gdp(g) = &layer.mixer {
                let v = g
                    .verify
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("GDP verify buffers not allocated"))?;
                jobs.push(Job::MemcpyD2d {
                    dst: &v.snap_q_conv,
                    dst_offset: 0,
                    src: &g.q_conv_state,
                    src_offset: 0,
                    bytes: (3 * 3072 * 2) as u64,
                    stream,
                });
                jobs.push(Job::MemcpyD2d {
                    dst: &v.snap_k_conv,
                    dst_offset: 0,
                    src: &g.k_conv_state,
                    src_offset: 0,
                    bytes: (3 * 9216 * 2) as u64,
                    stream,
                });
                jobs.push(Job::MemcpyD2d {
                    dst: &v.snap_v_conv,
                    dst_offset: 0,
                    src: &g.v_conv_state,
                    src_offset: 0,
                    bytes: (3 * 4608 * 2) as u64,
                    stream,
                });
                jobs.push(Job::MemcpyD2d {
                    dst: &v.snap_state,
                    dst_offset: 0,
                    src: &g.state,
                    src_offset: 0,
                    bytes: (24 * 128 * 64 * 4) as u64,
                    stream,
                });
            }
        }
        hip.run_batch(&jobs)?;
        Ok(())
    }

    /// Restore pre-verify GDP snapshot and replay ONLY the 32 GDP conv+recurrence updates for the
    /// `commit_len` accepted tokens (~0.8 ms total, 100% bit-exact!).
    fn replay_gdp(
        &self,
        hip: &HipThread,
        stream: &Stream,
        ctx: &LaunchCtx<'_>,
        launcher: &mut Launcher,
        commit_len: usize,
    ) -> anyhow::Result<()> {
        let s = &self.scratch;
        let eps = self.cfg.rms_norm_eps;
        let decay_min = self.cfg.gdp_decay_lower_bound.unwrap_or(0.0);
        for layer in &self.layers {
            if let MixerWeights::Gdp(g) = &layer.mixer {
                let v = g
                    .verify
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("GDP verify buffers not allocated"))?;
                hip.run_batch(&[
                    Job::MemcpyD2d {
                        dst: &g.q_conv_state,
                        dst_offset: 0,
                        src: &v.snap_q_conv,
                        src_offset: 0,
                        bytes: (3 * 3072 * 2) as u64,
                        stream,
                    },
                    Job::MemcpyD2d {
                        dst: &g.k_conv_state,
                        dst_offset: 0,
                        src: &v.snap_k_conv,
                        src_offset: 0,
                        bytes: (3 * 9216 * 2) as u64,
                        stream,
                    },
                    Job::MemcpyD2d {
                        dst: &g.v_conv_state,
                        dst_offset: 0,
                        src: &v.snap_v_conv,
                        src_offset: 0,
                        bytes: (3 * 4608 * 2) as u64,
                        stream,
                    },
                    Job::MemcpyD2d {
                        dst: &g.state,
                        dst_offset: 0,
                        src: &v.snap_state,
                        src_offset: 0,
                        bytes: (24 * 128 * 64 * 4) as u64,
                        stream,
                    },
                ])?;
                if commit_len == 0 {
                    continue;
                }
                for (inp, st, cw, out, ch) in [
                    (v.stash_q.addr(), g.q_conv_state.addr(), g.q_conv_w.addr(), s.gdp_q_conv.addr(), 3072usize),
                    (v.stash_k.addr(), g.k_conv_state.addr(), g.k_conv_w.addr(), s.gdp_k_conv.addr(), 9216usize),
                    (v.stash_v.addr(), g.v_conv_state.addr(), g.v_conv_w.addr(), s.gdp_v_conv.addr(), 4608usize),
                ] {
                    launch_nc(
                        ctx, launcher, stream, "nc_gdp_conv_silu_bf16",
                        [div_ceil(ch, 256), 1, 1], 256,
                        abi::SIG_NC_GDP_CONV_SILU,
                        vec![buf("x"), buf("st"), buf("cw"), buf("out"), i32v(commit_len as i64), i32v(ch as i64)],
                        &[("x", inp), ("st", st), ("cw", cw), ("out", out)],
                    )?;
                }
                launch_nc(
                    ctx, launcher, stream, "nc_gdp_recur_bf16",
                    [24, 1, 1], 256,
                    abi::SIG_NC_GDP_RECUR,
                    vec![
                        buf("q"), buf("k"), buf("v"), buf("gate"),
                        buf("dr"), buf("br"), buf("an"), buf("db"),
                        buf("on"), buf("st"), buf("out"),
                        i32v(commit_len as i64), f32v(decay_min), f32v(eps),
                    ],
                    &[
                        ("q", s.gdp_q_conv.addr()),
                        ("k", s.gdp_k_conv.addr()),
                        ("v", s.gdp_v_conv.addr()),
                        ("gate", s.gdp_gate.addr()),
                        ("dr", v.stash_decay.addr()),
                        ("br", v.stash_beta.addr()),
                        ("an", g.a_neg_exp.addr()),
                        ("db", g.dt_bias.addr()),
                        ("on", g.o_norm.addr()),
                        ("st", g.state.addr()),
                        ("out", s.attn_out_bf16.addr()),
                    ],
                )?;
            }
        }
        Ok(())
    }
}

fn launch_nc(
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    stream: &Stream,
    kernel: &'static str,
    grid: [u32; 3],
    block: u32,
    sig: &'static [SigArg],
    values: Vec<ArgValue>,
    addrs: &[(&str, DeviceAddr)],
) -> anyhow::Result<()> {
    ensure!(sig.len() == values.len(), "{kernel}: sig len mismatch");
    let (offsets, kernarg_bytes) = abi::pack(sig);
    let args = sig
        .iter()
        .zip(offsets)
        .zip(values)
        .map(|((arg, (offset, size)), value)| Slot {
            name: arg.name.to_string(),
            offset,
            size,
            value,
        })
        .collect();
    let desc = LaunchDescriptor {
        op: kernel.into(),
        plugin: "nemochonk_ops".into(),
        kernel: kernel.into(),
        grid,
        block: [block, 1, 1],
        shared_bytes: 0,
        kernarg_bytes,
        args,
        workspaces: vec![],
        n_launches: 1,
    };
    let mut bindings = ArgBindings::new(Shape::new(0, 0, 0));
    for &(name, addr) in addrs {
        bindings.bind(name, addr);
    }
    launcher.launch(ctx, &desc, &bindings, stream)?;
    Ok(())
}

fn buf(name: &str) -> ArgValue {
    ArgValue::Buffer {
        buffer: name.into(),
    }
}
fn i32v(v: i64) -> ArgValue {
    ArgValue::I32 { ival: v }
}
fn f32v(v: f32) -> ArgValue {
    ArgValue::F32 { fval: v }
}

/// Run a `LinearWeight` (`ExactBf16`, `Plain8`, or `Packed`) to BF16 output, with optional
/// squared-ReLU tanh clamp (`act_clamp > 0.0`). When `reuse_rot_in` is true, skips the input
/// Hadamard transform (caller must have verified `shares_input_transform`).
fn run_linear_bf16(
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    stream: &Stream,
    w: &LinearWeight,
    x_bf16: DeviceAddr,
    reuse_rot_in: bool,
    out_bf16: DeviceAddr,
    rot_in_f32: DeviceAddr,
    gemm_out_f32: DeviceAddr,
    dummy_addr: DeviceAddr,
    m: usize,
    act_clamp: f32,
) -> anyhow::Result<()> {
    match &w.kind {
        LinearKind::ExactBf16 { w_bf16 } => {
            if act_clamp > 0.0 {
                launch_nc(
                    ctx,
                    launcher,
                    stream,
                    "nc_bf16_gemm_f32",
                    [div_ceil(w.n, 8), div_ceil(m, 4), 1],
                    256,
                    abi::SIG_NC_BF16_GEMM_F32,
                    vec![
                        buf("x"),
                        buf("w"),
                        buf("y"),
                        i32v(m as i64),
                        i32v(w.n as i64),
                        i32v(w.k as i64),
                        f32v(1.0),
                    ],
                    &[("x", x_bf16), ("w", w_bf16.addr()), ("y", gemm_out_f32)],
                )?;
                launch_nc(
                    ctx,
                    launcher,
                    stream,
                    "nc_had_sign_out_bf16",
                    [div_ceil(w.n, 128), m as u32, 1],
                    128,
                    abi::SIG_NC_HAD_SIGN_OUT,
                    vec![
                        buf("yf"),
                        buf("so"),
                        buf("out"),
                        i32v(m as i64),
                        i32v(w.n as i64),
                        i32v(1),
                        f32v(act_clamp),
                    ],
                    &[("yf", gemm_out_f32), ("so", dummy_addr), ("out", out_bf16)],
                )?;
            } else {
                launch_nc(
                    ctx,
                    launcher,
                    stream,
                    "nc_bf16_gemm_bf16",
                    [div_ceil(w.n, 8), div_ceil(m, 4), 1],
                    256,
                    abi::SIG_NC_BF16_GEMM_BF16,
                    vec![
                        buf("x"),
                        buf("w"),
                        buf("y"),
                        i32v(m as i64),
                        i32v(w.n as i64),
                        i32v(w.k as i64),
                    ],
                    &[("x", x_bf16), ("w", w_bf16.addr()), ("y", out_bf16)],
                )?;
            }
            return Ok(());
        }
        LinearKind::Plain8 { u8_buf, s_row_buf } => {
            if !reuse_rot_in {
                let grid_x = if w.rot_in > 1 {
                    div_ceil(w.k, w.rot_in as usize)
                } else {
                    div_ceil(w.k, 256)
                };
                launch_nc(
                    ctx,
                    launcher,
                    stream,
                    "nc_had_sign_in_f32",
                    [grid_x, m as u32, 1],
                    256,
                    abi::SIG_NC_HAD_SIGN_IN,
                    vec![
                        buf("x"),
                        buf("si"),
                        buf("xr"),
                        i32v(m as i64),
                        i32v(w.k as i64),
                        i32v(w.rot_in as i64),
                    ],
                    &[
                        ("x", x_bf16),
                        ("si", w.in_signs_addr.unwrap_or(dummy_addr)),
                        ("xr", rot_in_f32),
                    ],
                )?;
            }
            let (sym, gy) = if m > 4 {
                ("nc_plain8_gemm_m16_f32", div_ceil(m, 16))
            } else {
                ("nc_plain8_gemm_f32", div_ceil(m, 4))
            };
            launch_nc(
                ctx,
                launcher,
                stream,
                sym,
                [div_ceil(w.n, 8), gy, 1],
                256,
                abi::SIG_NC_PLAIN8_GEMM,
                vec![
                    buf("xr"),
                    buf("wu"),
                    buf("sr"),
                    buf("yf"),
                    i32v(m as i64),
                    i32v(w.n as i64),
                    i32v(w.k as i64),
                ],
                &[
                    ("xr", rot_in_f32),
                    ("wu", u8_buf.addr()),
                    ("sr", s_row_buf.addr()),
                    ("yf", gemm_out_f32),
                ],
            )?;
        }
        LinearKind::Packed {
            streams_buf,
            s_row_buf,
            unit,
            code,
            input_major,
        } => {
            if !reuse_rot_in {
                let grid_x = if w.rot_in > 1 {
                    div_ceil(w.k, w.rot_in as usize)
                } else {
                    div_ceil(w.k, 256)
                };
                launch_nc(
                    ctx,
                    launcher,
                    stream,
                    "nc_had_sign_in_f32",
                    [grid_x, m as u32, 1],
                    256,
                    abi::SIG_NC_HAD_SIGN_IN,
                    vec![
                        buf("x"),
                        buf("si"),
                        buf("xr"),
                        i32v(m as i64),
                        i32v(w.k as i64),
                        i32v(w.rot_in as i64),
                    ],
                    &[
                        ("x", x_bf16),
                        ("si", w.in_signs_addr.unwrap_or(dummy_addr)),
                        ("xr", rot_in_f32),
                    ],
                )?;
            }
            let (sym, gy) = if m > 4 {
                ("nc_packed_gemm_m16_f32", div_ceil(m, 16))
            } else {
                ("nc_packed_gemm_f32", div_ceil(m, 4))
            };
            launch_nc(
                ctx,
                launcher,
                stream,
                sym,
                [div_ceil(w.n, 16), gy, 1],
                128,
                abi::SIG_NC_PACKED_GEMM,
                vec![
                    buf("xr"),
                    buf("st"),
                    buf("sr"),
                    buf("yf"),
                    i32v(m as i64),
                    i32v(w.n as i64),
                    i32v(w.k as i64),
                    f32v(*unit),
                    i32v(i64::from(*code)),
                    i32v(i64::from(*input_major)),
                ],
                &[
                    ("xr", rot_in_f32),
                    ("st", streams_buf.addr()),
                    ("sr", s_row_buf.addr()),
                    ("yf", gemm_out_f32),
                ],
            )?;
        }
    }

    let out_grid_x = if w.rot_out > 1 {
        div_ceil(w.n, w.rot_out as usize)
    } else {
        div_ceil(w.n, 128)
    };
    let out_signs = w
        .out_signs_buf
        .as_ref()
        .map(DevicePtr::addr)
        .unwrap_or(dummy_addr);
    launch_nc(
        ctx,
        launcher,
        stream,
        "nc_had_sign_out_bf16",
        [out_grid_x, m as u32, 1],
        128,
        abi::SIG_NC_HAD_SIGN_OUT,
        vec![
            buf("yf"),
            buf("so"),
            buf("out"),
            i32v(m as i64),
            i32v(w.n as i64),
            i32v(w.rot_out as i64),
            f32v(act_clamp),
        ],
        &[("yf", gemm_out_f32), ("so", out_signs), ("out", out_bf16)],
    )
}

/// Run a `LinearWeight` with `rot_out == 1` directly to FP32 output (used by `lm_head` and `idx_wq_b`).
fn run_linear_f32(
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    stream: &Stream,
    w: &LinearWeight,
    x_bf16: DeviceAddr,
    out_f32: DeviceAddr,
    rot_in_f32: DeviceAddr,
    dummy_addr: DeviceAddr,
    m: usize,
) -> anyhow::Result<()> {
    ensure!(
        w.rot_out == 1,
        "run_linear_f32 requires rot_out == 1, got {}",
        w.rot_out
    );
    match &w.kind {
        LinearKind::ExactBf16 { w_bf16 } => launch_nc(
            ctx,
            launcher,
            stream,
            "nc_bf16_gemm_f32",
            [div_ceil(w.n, 8), div_ceil(m, 4), 1],
            256,
            abi::SIG_NC_BF16_GEMM_F32,
            vec![
                buf("x"),
                buf("w"),
                buf("y"),
                i32v(m as i64),
                i32v(w.n as i64),
                i32v(w.k as i64),
                f32v(1.0),
            ],
            &[("x", x_bf16), ("w", w_bf16.addr()), ("y", out_f32)],
        ),
        LinearKind::Plain8 { u8_buf, s_row_buf } => {
            let grid_x = if w.rot_in > 1 {
                div_ceil(w.k, w.rot_in as usize)
            } else {
                div_ceil(w.k, 256)
            };
            launch_nc(
                ctx,
                launcher,
                stream,
                "nc_had_sign_in_f32",
                [grid_x, m as u32, 1],
                256,
                abi::SIG_NC_HAD_SIGN_IN,
                vec![
                    buf("x"),
                    buf("si"),
                    buf("xr"),
                    i32v(m as i64),
                    i32v(w.k as i64),
                    i32v(w.rot_in as i64),
                ],
                &[
                    ("x", x_bf16),
                    ("si", w.in_signs_addr.unwrap_or(dummy_addr)),
                    ("xr", rot_in_f32),
                ],
            )?;
            let (sym, gy) = if m > 4 {
                ("nc_plain8_gemm_m16_f32", div_ceil(m, 16))
            } else {
                ("nc_plain8_gemm_f32", div_ceil(m, 4))
            };
            launch_nc(
                ctx,
                launcher,
                stream,
                sym,
                [div_ceil(w.n, 8), gy, 1],
                256,
                abi::SIG_NC_PLAIN8_GEMM,
                vec![
                    buf("xr"),
                    buf("wu"),
                    buf("sr"),
                    buf("yf"),
                    i32v(m as i64),
                    i32v(w.n as i64),
                    i32v(w.k as i64),
                ],
                &[
                    ("xr", rot_in_f32),
                    ("wu", u8_buf.addr()),
                    ("sr", s_row_buf.addr()),
                    ("yf", out_f32),
                ],
            )
        }
        LinearKind::Packed {
            streams_buf,
            s_row_buf,
            unit,
            code,
            input_major,
        } => {
            let grid_x = if w.rot_in > 1 {
                div_ceil(w.k, w.rot_in as usize)
            } else {
                div_ceil(w.k, 256)
            };
            launch_nc(
                ctx,
                launcher,
                stream,
                "nc_had_sign_in_f32",
                [grid_x, m as u32, 1],
                256,
                abi::SIG_NC_HAD_SIGN_IN,
                vec![
                    buf("x"),
                    buf("si"),
                    buf("xr"),
                    i32v(m as i64),
                    i32v(w.k as i64),
                    i32v(w.rot_in as i64),
                ],
                &[
                    ("x", x_bf16),
                    ("si", w.in_signs_addr.unwrap_or(dummy_addr)),
                    ("xr", rot_in_f32),
                ],
            )?;
            let (sym, gy) = if m > 4 {
                ("nc_packed_gemm_m16_f32", div_ceil(m, 16))
            } else {
                ("nc_packed_gemm_f32", div_ceil(m, 4))
            };
            launch_nc(
                ctx,
                launcher,
                stream,
                sym,
                [div_ceil(w.n, 16), gy, 1],
                128,
                abi::SIG_NC_PACKED_GEMM,
                vec![
                    buf("xr"),
                    buf("st"),
                    buf("sr"),
                    buf("yf"),
                    i32v(m as i64),
                    i32v(w.n as i64),
                    i32v(w.k as i64),
                    f32v(*unit),
                    i32v(i64::from(*code)),
                    i32v(i64::from(*input_major)),
                ],
                &[
                    ("xr", rot_in_f32),
                    ("st", streams_buf.addr()),
                    ("sr", s_row_buf.addr()),
                    ("yf", out_f32),
                ],
            )
        }
    }
}

fn forward_chunk(
    hip: &HipThread,
    stream: &Stream,
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    model: &RankModel,
    embed: &EmbedTable,
    ep: &EpAllReduce,
    tokens: &[u32],
    pos0: usize,
    compute_logits: bool,
    compute_all_logits: bool,
    stash_gdp: bool,
    tap_capture: Option<&TapCapture>,
    embed_host_buf: &mut Vec<u8>,
    ar_host_bytes: &mut Vec<u8>,
    logits_out: Option<&mut Vec<f32>>,
) -> anyhow::Result<()> {
    let m = tokens.len();
    ensure!(m > 0 && m <= model.max_chunk, "chunk size {m} out of range");
    ensure!(
        pos0 + m <= model.max_ctx,
        "pos0+m={} > max_ctx={}",
        pos0 + m,
        model.max_ctx
    );
    let d = model.cfg.dim;
    let eps = model.cfg.rms_norm_eps;
    let s = &model.scratch;
    let dummy = s.dummy_buf.addr();

    // 1. Lookup embeddings on host and init 3 wide-residual streams on GPU.
    embed.lookup_bf16_bytes(tokens, embed_host_buf);
    hip.memcpy_h2d_at_blocking(&s.embed_bf16, 0, embed_host_buf, stream)?;
    launch_nc(
        ctx,
        launcher,
        stream,
        "nc_wide_init_bf16",
        [div_ceil(m * d, 256), 1, 1],
        256,
        abi::SIG_NC_WIDE_INIT,
        vec![buf("e"), buf("s"), i32v(m as i64), i32v(d as i64)],
        &[("e", s.embed_bf16.addr()), ("s", s.streams_bf16.addr())],
    )?;

    // 2. Run all 40 NemoChonk blocks.
    for layer in &model.layers {
        // CRITICAL shortcut_moe_pos1: read MoE shortcut BEFORE mixer mutates streams!
        if let FfnWeights::Moe(moe) = &layer.ffn {
            if model.cfg.moe_shortcut_pos1 {
                launch_nc(
                    ctx,
                    launcher,
                    stream,
                    "nc_wide_read_rms_bf16",
                    [m as u32, 1, 1],
                    256,
                    abi::SIG_NC_WIDE_READ_RMS,
                    vec![
                        buf("s"),
                        f32v(moe.shortcut_read_w[0]),
                        f32v(moe.shortcut_read_w[1]),
                        f32v(moe.shortcut_read_w[2]),
                        buf("nw"),
                        buf("out"),
                        i32v(m as i64),
                        i32v(d as i64),
                        f32v(eps),
                    ],
                    &[
                        ("s", s.streams_bf16.addr()),
                        ("nw", moe.shortcut_norm.addr()),
                        ("out", s.shortcut_bf16.addr()),
                    ],
                )?;
            }
        }

        // Mixer pre-read + RMSNorm -> s.cur_bf16.
        launch_nc(
            ctx,
            launcher,
            stream,
            "nc_wide_read_rms_bf16",
            [m as u32, 1, 1],
            256,
            abi::SIG_NC_WIDE_READ_RMS,
            vec![
                buf("s"),
                f32v(layer.attn_conn.read[0]),
                f32v(layer.attn_conn.read[1]),
                f32v(layer.attn_conn.read[2]),
                buf("nw"),
                buf("out"),
                i32v(m as i64),
                i32v(d as i64),
                f32v(eps),
            ],
            &[
                ("s", s.streams_bf16.addr()),
                ("nw", layer.attn_norm.addr()),
                ("out", s.cur_bf16.addr()),
            ],
        )?;

        // DFlash2 tap_mode == "readout": capture normalized mixer input for target_layer_ids (e.g. 5, 21, 39, 57).
        if let Some(tc) = tap_capture {
            if let Some(slot) = tc.slot_for_sublayer(layer.mixer_sublayer) {
                tc.record_tap(hip, stream, slot, &s.cur_bf16, m)?;
            }
        }

        match &layer.mixer {
            MixerWeights::Gdp(g) => {
                // Share input transform across wq/wk/wv/wo_gate when their (rot_in, sign_in) match.
                run_linear_bf16(
                    ctx, launcher, stream, &g.wq, s.cur_bf16.addr(), false,
                    s.gdp_q.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy, m, 0.0,
                )?;
                let reuse_k = g.wk.shares_input_transform(&g.wq);
                run_linear_bf16(
                    ctx, launcher, stream, &g.wk, s.cur_bf16.addr(), reuse_k,
                    s.gdp_k.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy, m, 0.0,
                )?;
                let reuse_v = g.wv.shares_input_transform(&g.wq) && reuse_k;
                run_linear_bf16(
                    ctx, launcher, stream, &g.wv, s.cur_bf16.addr(), reuse_v,
                    s.gdp_v.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy, m, 0.0,
                )?;
                let reuse_g = g.wo_gate.shares_input_transform(&g.wq) && reuse_v;
                run_linear_bf16(
                    ctx, launcher, stream, &g.wo_gate, s.cur_bf16.addr(), reuse_g,
                    s.gdp_gate.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy, m, 0.0,
                )?;

                // Exact BF16 w_decay [24, 3072] and w_beta [72, 3072].
                launch_nc(
                    ctx, launcher, stream, "nc_bf16_gemm_f32",
                    [div_ceil(24, 8), div_ceil(m, 4), 1], 256,
                    abi::SIG_NC_BF16_GEMM_F32,
                    vec![buf("x"), buf("w"), buf("y"), i32v(m as i64), i32v(24), i32v(d as i64), f32v(1.0)],
                    &[("x", s.cur_bf16.addr()), ("w", g.w_decay.addr()), ("y", s.gdp_decay_f32.addr())],
                )?;
                launch_nc(
                    ctx, launcher, stream, "nc_bf16_gemm_f32",
                    [div_ceil(72, 8), div_ceil(m, 4), 1], 256,
                    abi::SIG_NC_BF16_GEMM_F32,
                    vec![buf("x"), buf("w"), buf("y"), i32v(m as i64), i32v(72), i32v(d as i64), f32v(1.0)],
                    &[("x", s.cur_bf16.addr()), ("w", g.w_beta.addr()), ("y", s.gdp_beta_f32.addr())],
                )?;

                // Stash pre-conv q/k/v/decay/beta if this is a speculative verify step (for instant partial replay).
                if stash_gdp {
                    if let Some(v) = &g.verify {
                        hip.run_batch(&[
                            Job::MemcpyD2d {
                                dst: &v.stash_q,
                                dst_offset: 0,
                                src: &s.gdp_q,
                                src_offset: 0,
                                bytes: (m * 3072 * 2) as u64,
                                stream,
                            },
                            Job::MemcpyD2d {
                                dst: &v.stash_k,
                                dst_offset: 0,
                                src: &s.gdp_k,
                                src_offset: 0,
                                bytes: (m * 9216 * 2) as u64,
                                stream,
                            },
                            Job::MemcpyD2d {
                                dst: &v.stash_v,
                                dst_offset: 0,
                                src: &s.gdp_v,
                                src_offset: 0,
                                bytes: (m * 4608 * 2) as u64,
                                stream,
                            },
                            Job::MemcpyD2d {
                                dst: &v.stash_decay,
                                dst_offset: 0,
                                src: &s.gdp_decay_f32,
                                src_offset: 0,
                                bytes: (m * 24 * 4) as u64,
                                stream,
                            },
                            Job::MemcpyD2d {
                                dst: &v.stash_beta,
                                dst_offset: 0,
                                src: &s.gdp_beta_f32,
                                src_offset: 0,
                                bytes: (m * 72 * 4) as u64,
                                stream,
                            },
                        ])?;
                    }
                }

                // Depthwise causal conv1d (k=4) + SiLU on q, k, v.
                for (inp, st, cw, out, ch) in [
                    (s.gdp_q.addr(), g.q_conv_state.addr(), g.q_conv_w.addr(), s.gdp_q_conv.addr(), 3072usize),
                    (s.gdp_k.addr(), g.k_conv_state.addr(), g.k_conv_w.addr(), s.gdp_k_conv.addr(), 9216usize),
                    (s.gdp_v.addr(), g.v_conv_state.addr(), g.v_conv_w.addr(), s.gdp_v_conv.addr(), 4608usize),
                ] {
                    launch_nc(
                        ctx, launcher, stream, "nc_gdp_conv_silu_bf16",
                        [div_ceil(ch, 256), 1, 1], 256,
                        abi::SIG_NC_GDP_CONV_SILU,
                        vec![buf("x"), buf("st"), buf("cw"), buf("out"), i32v(m as i64), i32v(ch as i64)],
                        &[("x", inp), ("st", st), ("cw", cw), ("out", out)],
                    )?;
                }

                // Fused register-resident 3-Householder GDP + Mamba2 gate + per-head RMSNorm.
                let decay_min = model.cfg.gdp_decay_lower_bound.unwrap_or(0.0);
                launch_nc(
                    ctx, launcher, stream, "nc_gdp_recur_bf16",
                    [24, 1, 1], 256,
                    abi::SIG_NC_GDP_RECUR,
                    vec![
                        buf("q"), buf("k"), buf("v"), buf("gate"),
                        buf("dr"), buf("br"), buf("an"), buf("db"),
                        buf("on"), buf("st"), buf("out"),
                        i32v(m as i64), f32v(decay_min), f32v(eps),
                    ],
                    &[
                        ("q", s.gdp_q_conv.addr()),
                        ("k", s.gdp_k_conv.addr()),
                        ("v", s.gdp_v_conv.addr()),
                        ("gate", s.gdp_gate.addr()),
                        ("dr", s.gdp_decay_f32.addr()),
                        ("br", s.gdp_beta_f32.addr()),
                        ("an", g.a_neg_exp.addr()),
                        ("db", g.dt_bias.addr()),
                        ("on", g.o_norm.addr()),
                        ("st", g.state.addr()),
                        ("out", s.attn_out_bf16.addr()),
                    ],
                )?;

                // wo [3072, 1536] -> update_bf16.
                run_linear_bf16(
                    ctx, launcher, stream, &g.wo, s.attn_out_bf16.addr(), false,
                    s.update_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy, m, 0.0,
                )?;
            }
            MixerWeights::Dsa(dsa) => {
                // q [4096, 3072], k [256, 3072], v [256, 3072] (plain8, packed, or exact).
                run_linear_bf16(
                    ctx, launcher, stream, &dsa.wq, s.cur_bf16.addr(), false,
                    s.dsa_q.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy, m, 0.0,
                )?;
                let reuse_k = dsa.wk.shares_input_transform(&dsa.wq);
                run_linear_bf16(
                    ctx, launcher, stream, &dsa.wk, s.cur_bf16.addr(), reuse_k,
                    s.dsa_k.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy, m, 0.0,
                )?;
                let reuse_v = dsa.wv.shares_input_transform(&dsa.wq) && reuse_k;
                run_linear_bf16(
                    ctx, launcher, stream, &dsa.wv, s.cur_bf16.addr(), reuse_v,
                    s.dsa_v.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy, m, 0.0,
                )?;

                // Indexer k_idx = LayerNorm(indexer.wk(cur), k_norm, eps=1e-6).
                run_linear_bf16(
                    ctx, launcher, stream, &dsa.idx_wk, s.cur_bf16.addr(), false,
                    s.dsa_k_idx_raw.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy, m, 0.0,
                )?;
                launch_nc(
                    ctx, launcher, stream, "nc_layernorm_bf16",
                    [m as u32, 1, 1], 256,
                    abi::SIG_NC_LAYERNORM_BF16,
                    vec![
                        buf("x"), buf("w"), buf("b"), buf("out"),
                        i32v(m as i64), i32v(128), f32v(model.cfg.dsa_norm_eps),
                    ],
                    &[
                        ("x", s.dsa_k_idx_raw.addr()),
                        ("w", dsa.idx_k_norm_w.addr()),
                        ("b", dsa.idx_k_norm_b.addr()),
                        ("out", s.dsa_k_idx.addr()),
                    ],
                )?;

                // Append k, v, k_idx into caches.
                launch_nc(
                    ctx, launcher, stream, "nc_dsa_kv_append_bf16",
                    [m as u32, 1, 1], 256,
                    abi::SIG_NC_DSA_KV_APPEND,
                    vec![
                        buf("k"), buf("v"), buf("ki"),
                        buf("kc"), buf("vc"), buf("kic"),
                        i32v(pos0 as i64), i32v(m as i64),
                    ],
                    &[
                        ("k", s.dsa_k.addr()),
                        ("v", s.dsa_v.addr()),
                        ("ki", s.dsa_k_idx.addr()),
                        ("kc", dsa.k_cache.addr()),
                        ("vc", dsa.v_cache.addr()),
                        ("kic", dsa.k_idx_cache.addr()),
                    ],
                )?;

                let kv_len = pos0 + m;
                let use_sparse = kv_len > model.cfg.dsa_topk;
                if use_sparse {
                    // q_idx = indexer.wq_b(LayerNorm(cur, q_input_norm, 1e-6)) [M, 512] F32
                    launch_nc(
                        ctx, launcher, stream, "nc_layernorm_bf16",
                        [m as u32, 1, 1], 256,
                        abi::SIG_NC_LAYERNORM_BF16,
                        vec![
                            buf("x"), buf("w"), buf("b"), buf("out"),
                            i32v(m as i64), i32v(d as i64), f32v(model.cfg.dsa_norm_eps),
                        ],
                        &[
                            ("x", s.cur_bf16.addr()),
                            ("w", dsa.idx_q_norm_w.addr()),
                            ("b", dsa.idx_q_norm_b.addr()),
                            ("out", s.dsa_q_norm.addr()),
                        ],
                    )?;
                    run_linear_f32(
                        ctx, launcher, stream, &dsa.idx_wq_b,
                        s.dsa_q_norm.addr(), s.dsa_q_idx_f32.addr(),
                        s.rot_in_f32.addr(), dummy, m,
                    )?;
                    let w_scale = 1.0f32 / ((model.cfg.dsa_head_dim * model.cfg.dsa_n_heads) as f32).sqrt();
                    launch_nc(
                        ctx, launcher, stream, "nc_bf16_gemm_f32",
                        [div_ceil(4, 8), div_ceil(m, 4), 1], 256,
                        abi::SIG_NC_BF16_GEMM_F32,
                        vec![buf("x"), buf("w"), buf("y"), i32v(m as i64), i32v(4), i32v(d as i64), f32v(w_scale)],
                        &[("x", s.cur_bf16.addr()), ("w", dsa.idx_w_proj.addr()), ("y", s.dsa_w_idx_f32.addr())],
                    )?;
                    launch_nc(
                        ctx, launcher, stream, "nc_dsa_index_scores_f32",
                        [div_ceil(kv_len, 8), m as u32, 1], 256,
                        abi::SIG_NC_DSA_INDEX_SCORES,
                        vec![
                            buf("qi"), buf("kic"), buf("wi"), buf("sc"),
                            i32v(pos0 as i64), i32v(m as i64), i32v(kv_len as i64),
                        ],
                        &[
                            ("qi", s.dsa_q_idx_f32.addr()),
                            ("kic", dsa.k_idx_cache.addr()),
                            ("wi", s.dsa_w_idx_f32.addr()),
                            ("sc", s.dsa_scores_f32.addr()),
                        ],
                    )?;
                    launch_nc(
                        ctx, launcher, stream, "nc_dsa_topk_2048",
                        [m as u32, 1, 1], 256,
                        abi::SIG_NC_DSA_TOPK,
                        vec![
                            buf("sc"), buf("idx"),
                            i32v(pos0 as i64), i32v(m as i64), i32v(kv_len as i64),
                            i32v(model.cfg.dsa_topk as i64),
                        ],
                        &[("sc", s.dsa_scores_f32.addr()), ("idx", s.dsa_topk_i32.addr())],
                    )?;
                }

                // NoPE MQA attention (16 heads, 1 KV head, head_dim 256).
                launch_nc(
                    ctx, launcher, stream, "nc_dsa_mqa_attn_bf16",
                    [16, m as u32, 1], 256,
                    abi::SIG_NC_DSA_MQA_ATTN,
                    vec![
                        buf("q"), buf("kc"), buf("vc"), buf("idx"), buf("out"),
                        i32v(pos0 as i64), i32v(m as i64), i32v(kv_len as i64),
                        i32v(i64::from(use_sparse)), i32v(model.cfg.dsa_topk as i64),
                    ],
                    &[
                        ("q", s.dsa_q.addr()),
                        ("kc", dsa.k_cache.addr()),
                        ("vc", dsa.v_cache.addr()),
                        ("idx", s.dsa_topk_i32.addr()),
                        ("out", s.attn_out_bf16.addr()),
                    ],
                )?;

                // wo [3072, 4096] -> update_bf16.
                run_linear_bf16(
                    ctx, launcher, stream, &dsa.wo, s.attn_out_bf16.addr(), false,
                    s.update_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy, m, 0.0,
                )?;
            }
        }

        // Write mixer output into 3 wide-residual streams.
        launch_nc(
            ctx, launcher, stream, "nc_wide_write_bf16",
            [div_ceil(m * d, 256), 1, 1], 256,
            abi::SIG_NC_WIDE_WRITE,
            vec![
                buf("s"), buf("u"),
                f32v(layer.attn_conn.ret[0]), f32v(layer.attn_conn.ret[1]), f32v(layer.attn_conn.ret[2]),
                f32v(layer.attn_conn.write[0]), f32v(layer.attn_conn.write[1]), f32v(layer.attn_conn.write[2]),
                i32v(m as i64), i32v(d as i64),
            ],
            &[("s", s.streams_bf16.addr()), ("u", s.update_bf16.addr())],
        )?;

        // FFN (None / Dense / Latent-Bottleneck MoE).
        if let (Some(ffn_norm), Some(ffn_conn)) = (&layer.ffn_norm, &layer.ffn_conn) {
            launch_nc(
                ctx, launcher, stream, "nc_wide_read_rms_bf16",
                [m as u32, 1, 1], 256,
                abi::SIG_NC_WIDE_READ_RMS,
                vec![
                    buf("s"),
                    f32v(ffn_conn.read[0]), f32v(ffn_conn.read[1]), f32v(ffn_conn.read[2]),
                    buf("nw"), buf("out"),
                    i32v(m as i64), i32v(d as i64), f32v(eps),
                ],
                &[("s", s.streams_bf16.addr()), ("nw", ffn_norm.addr()), ("out", s.cur_bf16.addr())],
            )?;

            match &layer.ffn {
                FfnWeights::None => {}
                FfnWeights::Dense(dense) => {
                    run_linear_bf16(
                        ctx, launcher, stream, &dense.w1, s.cur_bf16.addr(), false,
                        s.ffn_mid_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy,
                        m, model.cfg.squared_relu_clamp,
                    )?;
                    run_linear_bf16(
                        ctx, launcher, stream, &dense.w2, s.ffn_mid_bf16.addr(), false,
                        s.update_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy,
                        m, 0.0,
                    )?;
                }
                FfnWeights::Moe(moe) => {
                    let moe_inp = if model.cfg.moe_shortcut_pos1 {
                        s.shortcut_bf16.addr()
                    } else {
                        s.cur_bf16.addr()
                    };

                    // 1. Shared expert on `cur`: w1 (fused sqrelu_clamp) -> w2 -> shared_out_bf16.
                    run_linear_bf16(
                        ctx, launcher, stream, &moe.shared_w1, s.cur_bf16.addr(), false,
                        s.ffn_mid_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy,
                        m, model.cfg.squared_relu_clamp,
                    )?;
                    run_linear_bf16(
                        ctx, launcher, stream, &moe.shared_w2, s.ffn_mid_bf16.addr(), false,
                        s.shared_out_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy,
                        m, 0.0,
                    )?;

                    // 2. Router logits [M, 512] F32 from `moe_inp` + top-10 selection.
                    launch_nc(
                        ctx, launcher, stream, "nc_bf16_gemm_f32",
                        [div_ceil(model.cfg.moe_num_experts, 8), div_ceil(m, 4), 1], 256,
                        abi::SIG_NC_BF16_GEMM_F32,
                        vec![
                            buf("x"), buf("w"), buf("y"),
                            i32v(m as i64), i32v(model.cfg.moe_num_experts as i64), i32v(d as i64),
                            f32v(1.0),
                        ],
                        &[("x", moe_inp), ("w", moe.gate.addr()), ("y", s.moe_logits_f32.addr())],
                    )?;
                    launch_nc(
                        ctx, launcher, stream, "nc_moe_router_f32",
                        [m as u32, 1, 1], 256,
                        abi::SIG_NC_MOE_ROUTER,
                        vec![
                            buf("lg"), buf("b"), buf("ids"), buf("ws"),
                            i32v(m as i64),
                            i32v(model.cfg.moe_num_experts as i64),
                            i32v(model.cfg.moe_top_k as i64),
                            f32v(model.cfg.moe_routed_scale),
                            i32v(i64::from(model.cfg.moe_renorm_normalized)),
                            i32v(i64::from(model.cfg.moe_router_bias_on_logits)),
                        ],
                        &[
                            ("lg", s.moe_logits_f32.addr()),
                            ("b", moe.router_biases.addr()),
                            ("ids", s.moe_top_ids.addr()),
                            ("ws", s.moe_top_w.addr()),
                        ],
                    )?;
                    launch_nc(
                        ctx, launcher, stream, "nc_moe_filter_local",
                        [1, 1, 1], 64,
                        abi::SIG_NC_MOE_FILTER,
                        vec![
                            buf("ids"), buf("ws"),
                            i32v(m as i64), i32v(model.cfg.moe_top_k as i64),
                            i32v(model.rank_e0 as i64), i32v(model.rank_e1 as i64),
                            buf("at"), buf("ae"), buf("aw"), buf("ac"),
                        ],
                        &[
                            ("ids", s.moe_top_ids.addr()),
                            ("ws", s.moe_top_w.addr()),
                            ("at", s.moe_act_tok.addr()),
                            ("ae", s.moe_act_exp.addr()),
                            ("aw", s.moe_act_w.addr()),
                            ("ac", s.moe_act_cnt.addr()),
                        ],
                    )?;

                    // 3. Latent down-projection [768, 3072] + shared gate_up input transform.
                    let ld = model.cfg.moe_latent_dim;
                    run_linear_bf16(
                        ctx, launcher, stream, &moe.down_proj, moe_inp, false,
                        s.moe_latent_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy,
                        m, 0.0,
                    )?;
                    let gu_in_grid_x = if moe.gu_rot_in > 1 {
                        div_ceil(ld, moe.gu_rot_in as usize)
                    } else {
                        div_ceil(ld, 256)
                    };
                    launch_nc(
                        ctx, launcher, stream, "nc_had_sign_in_f32",
                        [gu_in_grid_x, m as u32, 1], 256,
                        abi::SIG_NC_HAD_SIGN_IN,
                        vec![
                            buf("x"), buf("si"), buf("xr"),
                            i32v(m as i64), i32v(ld as i64), i32v(moe.gu_rot_in as i64),
                        ],
                        &[
                            ("x", s.moe_latent_bf16.addr()),
                            ("si", moe.gu_in_signs_addr.unwrap_or(dummy)),
                            ("xr", s.rot_in_f32.addr()),
                        ],
                    )?;

                    // Zero local latent_sum_f32 [M, 768].
                    hip.memset_at(&s.moe_latent_sum_f32, 0, (m * ld * 4) as u64, 0, stream)?;

                    // 4. Local FITQ experts: gate_up -> mid_had_act_had -> down -> down_had_accum.
                    let max_act = (m * model.cfg.moe_top_k) as u32;
                    launch_nc(
                        ctx, launcher, stream, "nc_fitq_expert_gate_up_f32",
                        [256, max_act, 1], 128,
                        abi::SIG_NC_FITQ_GATE_UP,
                        vec![
                            buf("xr"), buf("sp"), buf("sr"), buf("un"), buf("cd"),
                            buf("at"), buf("ae"), buf("ac"), buf("y"),
                            i32v(i64::from(moe.input_major)),
                        ],
                        &[
                            ("xr", s.rot_in_f32.addr()),
                            ("sp", moe.gu_streams_ptrs.addr()),
                            ("sr", moe.gu_srow_ptrs.addr()),
                            ("un", moe.gu_units.addr()),
                            ("cd", moe.gu_codes.addr()),
                            ("at", s.moe_act_tok.addr()),
                            ("ae", s.moe_act_exp.addr()),
                            ("ac", s.moe_act_cnt.addr()),
                            ("y", s.moe_gu_y_f32.addr()),
                        ],
                    )?;
                    launch_nc(
                        ctx, launcher, stream, "nc_moe_mid_had_act_had_f32",
                        [4, max_act, 1], 256,
                        abi::SIG_NC_MOE_MID_HAD,
                        vec![
                            buf("y"), buf("gos"), buf("dis"),
                            buf("ae"), buf("ac"), buf("mid"),
                            f32v(model.cfg.squared_relu_clamp),
                            i32v(moe.gu_rot_out as i64),
                            i32v(moe.dn_rot_in as i64),
                        ],
                        &[
                            ("y", s.moe_gu_y_f32.addr()),
                            ("gos", moe.gu_out_signs_ptrs.addr()),
                            ("dis", moe.dn_in_signs_ptrs.addr()),
                            ("ae", s.moe_act_exp.addr()),
                            ("ac", s.moe_act_cnt.addr()),
                            ("mid", s.moe_mid_rot_f32.addr()),
                        ],
                    )?;
                    launch_nc(
                        ctx, launcher, stream, "nc_fitq_expert_down_f32",
                        [48, max_act, 1], 256,
                        abi::SIG_NC_FITQ_DOWN,
                        vec![
                            buf("mid"), buf("sp"), buf("sr"), buf("un"), buf("cd"),
                            buf("ae"), buf("ac"), buf("dn"),
                            i32v(i64::from(moe.input_major)),
                        ],
                        &[
                            ("mid", s.moe_mid_rot_f32.addr()),
                            ("sp", moe.dn_streams_ptrs.addr()),
                            ("sr", moe.dn_srow_ptrs.addr()),
                            ("un", moe.dn_units.addr()),
                            ("cd", moe.dn_codes.addr()),
                            ("ae", s.moe_act_exp.addr()),
                            ("ac", s.moe_act_cnt.addr()),
                            ("dn", s.moe_dn_y_f32.addr()),
                        ],
                    )?;
                    let dn_out_grid_x = div_ceil(ld, moe.dn_rot_out.max(128) as usize);
                    launch_nc(
                        ctx, launcher, stream, "nc_moe_down_had_accum_f32",
                        [dn_out_grid_x, max_act, 1], 128,
                        abi::SIG_NC_MOE_DOWN_ACCUM,
                        vec![
                            buf("dn"), buf("dos"), buf("at"), buf("ae"), buf("aw"), buf("ac"), buf("sum"),
                            i32v(moe.dn_rot_out as i64),
                        ],
                        &[
                            ("dn", s.moe_dn_y_f32.addr()),
                            ("dos", moe.dn_out_signs_ptrs.addr()),
                            ("at", s.moe_act_tok.addr()),
                            ("ae", s.moe_act_exp.addr()),
                            ("aw", s.moe_act_w.addr()),
                            ("ac", s.moe_act_cnt.addr()),
                            ("sum", s.moe_latent_sum_f32.addr()),
                        ],
                    )?;

                    // 5. EP AllReduce on latent_sum_f32 [M, 768].
                    if ep.world_size > 1 {
                        let nbytes = m * ld * 4;
                        ar_host_bytes.resize(nbytes, 0);
                        hip.memcpy_d2h_at_blocking(ar_host_bytes, &s.moe_latent_sum_f32, 0, stream)?;
                        let mut f32_vals = bytes_to_f32_vec(ar_host_bytes);
                        ep.sum_inplace(model.rank, &mut f32_vals)?;
                        let reduced_bytes = f32_slice_as_bytes(&f32_vals);
                        hip.memcpy_h2d_at_blocking(&s.moe_latent_sum_f32, 0, &reduced_bytes, stream)?;
                    }

                    // 6. RMSNorm(latent_sum, routed_norm) -> up_proj [3072, 768] + shared_out.
                    launch_nc(
                        ctx, launcher, stream, "nc_rmsnorm_f32_to_bf16",
                        [m as u32, 1, 1], 256,
                        abi::SIG_NC_RMSNORM_F32_BF16,
                        vec![buf("x"), buf("nw"), buf("out"), i32v(m as i64), i32v(ld as i64), f32v(eps)],
                        &[
                            ("x", s.moe_latent_sum_f32.addr()),
                            ("nw", moe.routed_norm.addr()),
                            ("out", s.moe_latent_bf16.addr()),
                        ],
                    )?;
                    run_linear_bf16(
                        ctx, launcher, stream, &moe.up_proj, s.moe_latent_bf16.addr(), false,
                        s.moe_routed_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), dummy,
                        m, 0.0,
                    )?;
                    launch_nc(
                        ctx, launcher, stream, "nc_bf16_add_bf16",
                        [div_ceil(m * d, 256), 1, 1], 256,
                        abi::SIG_NC_BF16_ADD,
                        vec![buf("a"), buf("b"), buf("out"), i32v((m * d) as i64)],
                        &[
                            ("a", s.shared_out_bf16.addr()),
                            ("b", s.moe_routed_bf16.addr()),
                            ("out", s.update_bf16.addr()),
                        ],
                    )?;
                }
            }

            // Write FFN output into 3 wide-residual streams.
            launch_nc(
                ctx, launcher, stream, "nc_wide_write_bf16",
                [div_ceil(m * d, 256), 1, 1], 256,
                abi::SIG_NC_WIDE_WRITE,
                vec![
                    buf("s"), buf("u"),
                    f32v(ffn_conn.ret[0]), f32v(ffn_conn.ret[1]), f32v(ffn_conn.ret[2]),
                    f32v(ffn_conn.write[0]), f32v(ffn_conn.write[1]), f32v(ffn_conn.write[2]),
                    i32v(m as i64), i32v(d as i64),
                ],
                &[("s", s.streams_bf16.addr()), ("u", s.update_bf16.addr())],
            )?;
        }
    }

    // 3. Final readout (all m rows if capturing DFlash2 final tap or computing all logits; else last row only).
    let need_final_all = tap_capture.is_some() || compute_all_logits;
    if need_final_all {
        launch_nc(
            ctx, launcher, stream, "nc_wide_read_rms_bf16",
            [m as u32, 1, 1], 256,
            abi::SIG_NC_WIDE_READ_RMS,
            vec![
                buf("s"),
                f32v(model.head_read_w[0]), f32v(model.head_read_w[1]), f32v(model.head_read_w[2]),
                buf("nw"), buf("out"),
                i32v(m as i64), i32v(d as i64), f32v(eps),
            ],
            &[("s", s.streams_bf16.addr()), ("nw", model.head_norm.addr()), ("out", s.cur_bf16.addr())],
        )?;
        if let Some(tc) = tap_capture {
            if let Some(slot) = tc.slot_for_sublayer(tc.final_sublayer_id) {
                tc.record_tap(hip, stream, slot, &s.cur_bf16, m)?;
            }
        }
    }

    // 4. LM head (rank 0 only).
    if compute_logits || compute_all_logits {
        if let (Some(lm), Some(logits_dev), Some(logits_host)) =
            (&model.lm_head, &s.logits_f32, logits_out)
        {
            let (head_in, n_rows) = if compute_all_logits {
                ensure!(
                    m <= s.max_logits_rows,
                    "compute_all_logits m={m} > max_logits_rows={}",
                    s.max_logits_rows
                );
                (s.cur_bf16.addr(), m)
            } else if need_final_all {
                let last_cur = s
                    .cur_bf16
                    .addr()
                    .offset(((m - 1) * d * 2) as u64)
                    .ok_or_else(|| anyhow::anyhow!("cur_bf16 offset overflow"))?;
                (last_cur, 1)
            } else {
                let last_streams = s
                    .streams_bf16
                    .addr()
                    .offset(((m - 1) * model.cfg.wide_residual_streams * d * 2) as u64)
                    .ok_or_else(|| anyhow::anyhow!("streams offset overflow"))?;
                launch_nc(
                    ctx, launcher, stream, "nc_wide_read_rms_bf16",
                    [1, 1, 1], 256,
                    abi::SIG_NC_WIDE_READ_RMS,
                    vec![
                        buf("s"),
                        f32v(model.head_read_w[0]), f32v(model.head_read_w[1]), f32v(model.head_read_w[2]),
                        buf("nw"), buf("out"),
                        i32v(1), i32v(d as i64), f32v(eps),
                    ],
                    &[("s", last_streams), ("nw", model.head_norm.addr()), ("out", s.cur_bf16.addr())],
                )?;
                (s.cur_bf16.addr(), 1)
            };

            run_linear_f32(
                ctx, launcher, stream, lm, head_in, logits_dev.addr(),
                s.rot_in_f32.addr(), dummy, n_rows,
            )?;
            let mut raw = vec![0u8; n_rows * lm.n * 4];
            hip.memcpy_d2h_at_blocking(&mut raw, logits_dev, 0, stream)?;
            *logits_host = bytes_to_f32_vec(&raw);
        }
    }

    // Do not report a finished chunk until all peers passed the last layer.
    ep.barrier.wait(ep.world_size, Duration::from_secs(60))
}

fn generate_one(
    hip: &HipThread,
    stream: &Stream,
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    model: &RankModel,
    embed: &EmbedTable,
    ep: &EpAllReduce,
    worker_txs: &[mpsc::Sender<WorkerCmd>],
    mut dflash2: Option<&mut NemoChonkDflash2>,
    cache: &mut prefix::Cache,
    hit: Option<(usize, usize)>,
    request: &GenerateRequest,
    cancelled: impl Fn() -> bool,
    mut on_step: impl FnMut(&[u32], &[SampledLogprobs], u32, Option<GenerationFinish>) -> bool,
    mut on_spec_round: impl FnMut(usize, usize),
) -> anyhow::Result<Vec<u32>> {
    ensure!(!request.tokens.is_empty(), "empty prompt");
    let max_decode = request
        .decode
        .min(model.max_ctx.saturating_sub(request.tokens.len()));
    ensure!(max_decode > 0, "prompt fills max_ctx");

    let t_pf = Instant::now();
    let cached = hit.map_or(0, |(_, pos)| pos);
    if let Some((slot, pos)) = hit {
        cache.transfer(
            hip,
            stream,
            model,
            ep,
            dflash2.as_deref_mut(),
            worker_txs,
            &request.tokens,
            pos,
            Some(slot),
        )?;
    } else {
        for tx in worker_txs {
            tx.send(WorkerCmd::ResetState)
                .map_err(|_| anyhow::anyhow!("rank lost during reset"))?;
        }
        model.reset_state(hip, stream)?;
        if let Some(df) = dflash2.as_deref_mut() {
            df.reset();
        }
    }

    let mut embed_buf = Vec::new();
    let mut ar_buf = Vec::new();
    let mut logits = Vec::new();

    // Prefill in chunks of `model.max_chunk`.
    let prompt_len = request.tokens.len();
    let mut pos = cached;
    while pos < prompt_len {
        if cancelled() {
            on_step(&[], &[], 0, Some(GenerationFinish::Abort));
            return Ok(Vec::new());
        }
        let end = (pos + model.max_chunk).min(prompt_len);
        let chunk = &request.tokens[pos..end];
        let last_chunk = end == prompt_len;
        for tx in worker_txs {
            tx.send(WorkerCmd::ForwardChunk {
                tokens: chunk.to_vec(),
                pos0: pos,
                compute_logits: last_chunk,
                stash_gdp: false,
            })
            .map_err(|_| anyhow::anyhow!("rank lost during forward pass"))?;
        }
        forward_chunk(
            hip,
            stream,
            ctx,
            launcher,
            model,
            embed,
            ep,
            chunk,
            pos,
            last_chunk,
            false,
            false,
            dflash2.as_deref().map(|df| &df.tap_capture),
            &mut embed_buf,
            &mut ar_buf,
            if last_chunk { Some(&mut logits) } else { None },
        )?;
        if let Some(df) = dflash2.as_deref_mut() {
            df.ingest_captured(hip, stream, ctx, launcher, pos, chunk.len())?;
        }
        pos = end;
        cache.transfer(
            hip,
            stream,
            model,
            ep,
            dflash2.as_deref_mut(),
            worker_txs,
            &request.tokens,
            pos,
            None,
        )?;
    }
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;

    let row_params = request.sampling.row_params(model.cfg.vocab_size);
    let sampler = Sampler::new();
    // Deterministic per-request seed when DFlash2 coupled drafting is active with T > 0.
    let req_seed = request.sampling.seed.unwrap_or_else(|| {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        RandomState::new().build_hasher().finish()
    });
    let mut noise: Box<dyn NoiseSource> = match request.sampling.seed {
        Some(seed) => Box::new(SeededNoise::new(seed, 0, 0)),
        None => Box::new(EntropyNoise::new()),
    };

    let mut output = Vec::with_capacity(max_decode);
    let t_dec = Instant::now();
    let mut spec_rounds = 0usize;
    let mut spec_drafted = 0usize;
    let mut spec_accepted = 0usize;

    // Sample token 0 from prefill logits.
    let sample_one = |logits_slice: &mut [f32],
                      out_so_far: &[u32],
                      noise_src: &mut dyn NoiseSource|
     -> anyhow::Result<(u32, Vec<SampledLogprobs>)> {
        let forced = request
            .forced_prefix
            .as_ref()
            .and_then(|p| p.step_for(out_so_far).token());
        if let Some(tok) = forced {
            ensure!((tok as usize) < logits_slice.len(), "invalid forced token {tok}");
            Ok((
                tok,
                sampler
                    .dense_logprobs_at(logits_slice, &row_params, tok)
                    .into_iter()
                    .collect(),
            ))
        } else {
            let sampled = sampler
                .sample_dense(
                    logits_slice,
                    &row_params,
                    &PenaltyContext {
                        prompt: &request.tokens,
                        output: out_so_far,
                    },
                    noise_src,
                )
                .map_err(|e| anyhow::anyhow!("sampling failed: {e}"))?;
            Ok((sampled.token_id, sampled.logprobs.into_iter().collect()))
        }
    };

    if let Some(df) = dflash2 {
        // ---- Speculative decoding loop with DFlash2 ----
        let mut s0_noise = SeededNoise::new(req_seed, 0, 0);
        let (first_tok, first_lp) = sample_one(&mut logits, &output, &mut s0_noise)?;
        output.push(first_tok);
        let is_eos = !request.ignore_eos && first_tok == special::EOS;
        let finish0 = if is_eos {
            Some(GenerationFinish::Stop)
        } else if max_decode == 1 {
            Some(GenerationFinish::Length)
        } else {
            None
        };
        let keep0 = on_step(&[first_tok], &first_lp, 0, finish0);
        let mut anchor = first_tok;
        let mut step_idx = 1u32;

        if finish0.is_none() && keep0 {
            let lm = model
                .lm_head
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("rank 0 missing lm_head"))?;
            let dummy = model.scratch.dummy_buf.addr();
            let vocab = model.cfg.vocab_size;

            // Default max_draft=6 (k_ver=7) hits the optimal throughput sweet spot on dual-GPU EP=2
            // (~64 tok/s on 2x R9700, balancing MoE unique-expert fanout vs AL); override via env.
            let max_draft_cap = std::env::var("NEMOCHONK_DFLASH2_MAX_DRAFT")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| v >= 1)
                .unwrap_or(6)
                .min(df.draft_steps());
            let prof_on = std::env::var("NEMOCHONK_PROFILE").ok().as_deref() == Some("1");
            let (mut t_df_fwd, mut t_df_lm, mut t_df_sel, mut t_snap, mut t_ver, mut t_samp, mut t_gdp, mut t_ing) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);

            while output.len() < max_decode {
                if cancelled() {
                    on_step(&[], &[], step_idx, Some(GenerationFinish::Abort));
                    break;
                }
                let rem = max_decode - output.len();
                let ctx_rem = model.max_ctx.saturating_sub(pos);
                let has_forced = request
                    .forced_prefix
                    .as_ref()
                    .and_then(|p| p.step_for(&output).token())
                    .is_some();
                let n_draft = if rem <= 1 || ctx_rem <= 1 || has_forced {
                    0
                } else {
                    max_draft_cap.min(rem - 1).min(ctx_rem - 1)
                };

                if n_draft == 0 {
                    // Single-token fallback for final token or forced prefix.
                    let tok_slice = [anchor];
                    for tx in worker_txs {
                        tx.send(WorkerCmd::ForwardChunk {
                            tokens: vec![anchor],
                            pos0: pos,
                            compute_logits: true,
                            stash_gdp: false,
                        })
                        .map_err(|_| anyhow::anyhow!("rank lost during forward pass"))?;
                    }
                    forward_chunk(
                        hip, stream, ctx, launcher, model, embed, ep,
                        &tok_slice, pos, true, false, false, Some(&df.tap_capture),
                        &mut embed_buf, &mut ar_buf, Some(&mut logits),
                    )?;
                    df.ingest_captured(hip, stream, ctx, launcher, pos, 1)?;
                    pos += 1;

                    let mut n_src = SeededNoise::new(req_seed, output.len() as u64, 0);
                    let (tok, lp) = sample_one(&mut logits, &output, &mut n_src)?;
                    output.push(tok);
                    let is_eos = !request.ignore_eos && tok == special::EOS;
                    let fin = if is_eos {
                        Some(GenerationFinish::Stop)
                    } else if output.len() == max_decode {
                        Some(GenerationFinish::Length)
                    } else {
                        None
                    };
                    let keep = on_step(&[tok], &lp, step_idx, fin);
                    step_idx += 1;
                    anchor = tok;
                    if fin.is_some() || !keep {
                        break;
                    }
                    continue;
                }

                // 1. Propose `df.draft_steps()` tokens with DFlash2.
                let tp0 = Instant::now();
                let mut block_ids = vec![df.mask_token_id(); df.block_size()];
                block_ids[0] = anchor;
                embed.lookup_bf16_bytes(&block_ids, &mut embed_buf);
                df.forward_block(hip, stream, ctx, launcher, &embed_buf)?;
                if prof_on {
                    hip.device_synchronize()?;
                    t_df_fwd += tp0.elapsed().as_secs_f64() * 1e3;
                }

                // Project draft hidden states through target lm_head -> df.draft_logits.
                let tp1 = Instant::now();
                run_linear_f32(
                    ctx,
                    launcher,
                    stream,
                    lm,
                    df.final_h_addr(),
                    df.draft_logits_addr(),
                    model.scratch.rot_in_f32.addr(),
                    dummy,
                    df.draft_steps(),
                )?;
                if prof_on {
                    hip.device_synchronize()?;
                    t_df_lm += tp1.elapsed().as_secs_f64() * 1e3;
                }

                let tp2 = Instant::now();
                let couple = if request.sampling.temperature > 0.0 {
                    Some(CoupleParams {
                        seed: req_seed,
                        base_out_pos: output.len() as u64,
                        temperature: request.sampling.temperature,
                        top_k: request.sampling.top_k.max(0) as usize,
                        top_p: request.sampling.top_p,
                        min_p: request.sampling.min_p,
                    })
                } else {
                    None
                };
                let mut drafts = df.select_drafts(hip, stream, ctx, launcher, anchor, couple)?;
                drafts.truncate(n_draft);
                if prof_on {
                    t_df_sel += tp2.elapsed().as_secs_f64() * 1e3;
                }

                // 2. Snapshot GDP state on all ranks, then verify [anchor, drafts...] in one target pass.
                let tp3 = Instant::now();
                for tx in worker_txs {
                    tx.send(WorkerCmd::VerifySnapshot)
                        .map_err(|_| anyhow::anyhow!("rank lost during verify snapshot"))?;
                }
                model.snapshot_gdp(hip, stream)?;
                if prof_on {
                    hip.device_synchronize()?;
                    t_snap += tp3.elapsed().as_secs_f64() * 1e3;
                }

                let tp4 = Instant::now();
                let mut verify_tokens = Vec::with_capacity(1 + n_draft);
                verify_tokens.push(anchor);
                verify_tokens.extend_from_slice(&drafts);
                let k_ver = verify_tokens.len();

                for tx in worker_txs {
                    tx.send(WorkerCmd::ForwardChunk {
                        tokens: verify_tokens.clone(),
                        pos0: pos,
                        compute_logits: false,
                        stash_gdp: true,
                    })
                    .map_err(|_| anyhow::anyhow!("rank lost during verify forward"))?;
                }
                forward_chunk(
                    hip,
                    stream,
                    ctx,
                    launcher,
                    model,
                    embed,
                    ep,
                    &verify_tokens,
                    pos,
                    false,
                    true,
                    true,
                    Some(&df.tap_capture),
                    &mut embed_buf,
                    &mut ar_buf,
                    Some(&mut logits),
                )?;
                if prof_on {
                    t_ver += tp4.elapsed().as_secs_f64() * 1e3;
                }

                // 3. Exact target acceptance loop across positions 0..k_ver.
                let tp5 = Instant::now();
                let mut emitted_toks = Vec::with_capacity(k_ver);
                let mut emitted_lps = Vec::with_capacity(k_ver);
                let mut accepted = 0usize;
                let mut commit_len = k_ver;
                let mut next_anchor = anchor;
                let mut done_fin: Option<GenerationFinish> = None;

                for j in 0..k_ver {
                    let row = &mut logits[j * vocab..(j + 1) * vocab];
                    let mut n_src = SeededNoise::new(req_seed, output.len() as u64, 0);
                    let (target_tok, lp) = sample_one(row, &output, &mut n_src)?;
                    output.push(target_tok);
                    emitted_toks.push(target_tok);
                    emitted_lps.extend(lp);

                    let is_eos = !request.ignore_eos && target_tok == special::EOS;
                    if is_eos {
                        done_fin = Some(GenerationFinish::Stop);
                        commit_len = j + 1;
                        next_anchor = target_tok;
                        break;
                    }
                    if output.len() == max_decode {
                        done_fin = Some(GenerationFinish::Length);
                        commit_len = j + 1;
                        next_anchor = target_tok;
                        break;
                    }
                    if j < n_draft && target_tok == drafts[j] {
                        accepted += 1;
                    } else {
                        commit_len = j + 1;
                        next_anchor = target_tok;
                        break;
                    }
                }
                if prof_on {
                    t_samp += tp5.elapsed().as_secs_f64() * 1e3;
                }

                spec_rounds += 1;
                spec_drafted += n_draft;
                spec_accepted += accepted;
                on_spec_round(n_draft, accepted);

                let keep = on_step(&emitted_toks, &emitted_lps, step_idx, done_fin);
                step_idx += 1;
                if done_fin.is_some() || !keep {
                    break;
                }

                // 4. Exact GDP rollback + replay if fewer than k_ver tokens were committed.
                let tp6 = Instant::now();
                if commit_len < k_ver {
                    for tx in worker_txs {
                        tx.send(WorkerCmd::ReplayGdp { commit_len })
                            .map_err(|_| anyhow::anyhow!("rank lost during GDP replay"))?;
                    }
                    model.replay_gdp(hip, stream, ctx, launcher, commit_len)?;
                }
                if prof_on {
                    hip.device_synchronize()?;
                    t_gdp += tp6.elapsed().as_secs_f64() * 1e3;
                }

                // 5. Ingest only the `commit_len` accepted taps into DFlash2 and advance pos.
                let tp7 = Instant::now();
                df.ingest_captured(hip, stream, ctx, launcher, pos, commit_len)?;
                if prof_on {
                    hip.device_synchronize()?;
                    t_ing += tp7.elapsed().as_secs_f64() * 1e3;
                }
                pos += commit_len;
                anchor = next_anchor;
            }
            if prof_on && spec_rounds > 0 {
                let r = spec_rounds as f64;
                eprintln!(
                    "nemochonk profile ({spec_rounds} rounds, max_draft={max_draft_cap}): df_fwd={:.2}ms df_lm={:.2}ms df_sel={:.2}ms snap={:.2}ms verify={:.2}ms sample={:.2}ms gdp_replay={:.2}ms df_ingest={:.2}ms total={:.2}ms/round",
                    t_df_fwd / r, t_df_lm / r, t_df_sel / r, t_snap / r,
                    t_ver / r, t_samp / r, t_gdp / r, t_ing / r,
                    (t_df_fwd + t_df_lm + t_df_sel + t_snap + t_ver + t_samp + t_gdp + t_ing) / r
                );
            }
        }
    } else {
        // ---- Standard single-token autoregressive decode loop ----
        for step in 0..max_decode {
            if cancelled() {
                on_step(&[], &[], step as u32, Some(GenerationFinish::Abort));
                break;
            }
            let (tok, lp) = sample_one(&mut logits, &output, noise.as_mut())?;
            output.push(tok);

            let is_eos = !request.ignore_eos && tok == special::EOS;
            let finish = if is_eos {
                Some(GenerationFinish::Stop)
            } else if step + 1 == max_decode {
                Some(GenerationFinish::Length)
            } else {
                None
            };
            let keep_going = on_step(&[tok], &lp, step as u32, finish);
            if finish.is_some() || !keep_going {
                break;
            }

            let tok_slice = [tok];
            for tx in worker_txs {
                tx.send(WorkerCmd::ForwardChunk {
                    tokens: vec![tok],
                    pos0: pos,
                    compute_logits: true,
                    stash_gdp: false,
                })
                .map_err(|_| anyhow::anyhow!("rank lost during forward pass"))?;
            }
            forward_chunk(
                hip,
                stream,
                ctx,
                launcher,
                model,
                embed,
                ep,
                &tok_slice,
                pos,
                true,
                false,
                false,
                None,
                &mut embed_buf,
                &mut ar_buf,
                Some(&mut logits),
            )?;
            pos += 1;
        }
    }

    let dec_s = t_dec.elapsed().as_secs_f64();
    let dec_tps = if output.len() > 1 && dec_s > 0.0 {
        (output.len() - 1) as f64 / dec_s
    } else {
        0.0
    };
    if spec_rounds > 0 {
        let al = 1.0 + (spec_accepted as f64 / spec_rounds as f64);
        eprintln!(
            "nemochonk req {}: prompt={} cached={cached} ({:.1} ms, {:.0} tok/s), gen={} ({:.1} tok/s) | dflash2 rounds={} drafted={} accepted={} AL={:.2}",
            request.id,
            prompt_len,
            pf_ms,
            if pf_ms > 0.0 { (prompt_len - cached) as f64 / (pf_ms * 1e-3) } else { 0.0 },
            output.len(),
            dec_tps,
            spec_rounds,
            spec_drafted,
            spec_accepted,
            al,
        );
    } else {
        eprintln!(
            "nemochonk req {}: prompt={} cached={cached} ({:.1} ms, {:.0} tok/s), gen={} ({:.1} tok/s)",
            request.id,
            prompt_len,
            pf_ms,
            if pf_ms > 0.0 { (prompt_len - cached) as f64 / (pf_ms * 1e-3) } else { 0.0 },
            output.len(),
            dec_tps,
        );
    }

    Ok(output)
}

pub fn run(args: &ExecArgs) -> anyhow::Result<()> {
    ensure!(
        !args.devices.is_empty(),
        "--devices must list at least one GPU"
    );
    ensure!(
        args.max_ctx > 1 && args.max_chunk > 0,
        "invalid context or chunk size"
    );
    let world_size = args.devices.len();
    let cache_enabled = matches!(&args.mode, Mode::Serve { .. })
        && std::env::var("SABER_NEMO_PREFIX_CACHE").as_deref() != Ok("0");
    let cfg = NemoChonkConfig::from_dir(&args.model_dir)
        .with_context(|| format!("loading NemoChonk config from {}", args.model_dir.display()))?;
    let (fitq_path, _) = resolve_fitq_target(&args.model_dir).unwrap_or_else(|| {
        (args.model_dir.join("model.fitq"), args.model_dir.clone())
    });
    let t_open = Instant::now();
    let fitq = Arc::new(
        FitqFile::open(&fitq_path).with_context(|| format!("opening {}", fitq_path.display()))?,
    );
    eprintln!(
        "nemochonk: opened {} (FITQ v{}, {} tensors) in {} ms",
        fitq_path.display(),
        fitq.version(),
        fitq.tensors.len(),
        t_open.elapsed().as_millis()
    );
    let embed = Arc::new(EmbedTable::load(&fitq, "tok_embeddings.weight")?);
    let ep = Arc::new(EpAllReduce::new(world_size));

    let dflash_block = match &args.dflash2_dir {
        Some(dir) => {
            let df_cfg = saber_model::nemochonk::NemoChonkDflash2Config::from_dir(dir)
                .with_context(|| format!("loading DFlash2 config from {}", dir.display()))?;
            Some(df_cfg.block_size)
        }
        None => None,
    };

    // Spawn worker threads for ranks 1..world_size (parallel weight loading!).
    let mut worker_txs = Vec::with_capacity(world_size - 1);
    let mut worker_joins = Vec::with_capacity(world_size - 1);
    let mut main_guard = RankGuard {
        group: &ep.barrier,
        rank: 0,
        finished: false,
    };

    for rank in 1..world_size {
        let (tx, rx) = mpsc::channel::<WorkerCmd>();
        worker_txs.push(tx);
        let fitq_c = Arc::clone(&fitq);
        let embed_c = Arc::clone(&embed);
        let ep_c = Arc::clone(&ep);
        let cfg_c = cfg.clone();
        let prebuilt_c = args.prebuilt.clone();
        let hip_lib_c = args.hip_lib.clone();
        let device = args.devices[rank];
        let max_ctx = args.max_ctx;
        let max_chunk = args.max_chunk;

        let join = std::thread::Builder::new()
            .name(format!("nc-rank{rank}"))
            .spawn(move || -> anyhow::Result<()> {
                let mut guard = RankGuard {
                    group: &ep_c.barrier,
                    rank,
                    finished: false,
                };
                let hip = HipThread::spawn_named(&hip_lib_c, &format!("hip-nc-r{rank}"))?;
                hip.set_device(device)?;
                let load_counters = LoadCounters::new();
                let plugins =
                    PluginSet::load_named(&hip, &prebuilt_c, &["nemochonk_ops"], &load_counters)?;
                let functions = plugins.functions(&hip)?;
                let ctx = LaunchCtx::new(&hip, &functions);
                let stream = hip.create_stream(StreamFlags::NonBlocking)?;
                let launch_counters = LaunchCounters::new();
                let mut launcher = Launcher::new("nemochonk", &launch_counters);

                let model = RankModel::load(
                    &fitq_c,
                    &hip,
                    &stream,
                    &cfg_c,
                    rank,
                    world_size,
                    max_ctx,
                    max_chunk,
                    dflash_block,
                )?;
                let mut cache = prefix::Cache::init(&hip, &model, None, &ep_c, cache_enabled)?;

                let mut embed_buf = Vec::new();
                let mut ar_buf = Vec::new();
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        WorkerCmd::Prefix { slot, pos, restore } => {
                            cache.copy(&hip, &stream, &model, &ep_c, None, slot, pos, restore)?;
                        }
                        WorkerCmd::ResetState => {
                            model.reset_state(&hip, &stream)?;
                        }
                        WorkerCmd::VerifySnapshot => {
                            model.snapshot_gdp(&hip, &stream)?;
                        }
                        WorkerCmd::ReplayGdp { commit_len } => {
                            model.replay_gdp(&hip, &stream, &ctx, &mut launcher, commit_len)?;
                        }
                        WorkerCmd::ForwardChunk {
                            tokens,
                            pos0,
                            compute_logits,
                            stash_gdp,
                        } => {
                            forward_chunk(
                                &hip,
                                &stream,
                                &ctx,
                                &mut launcher,
                                &model,
                                &embed_c,
                                &ep_c,
                                &tokens,
                                pos0,
                                compute_logits,
                                false,
                                stash_gdp,
                                None,
                                &mut embed_buf,
                                &mut ar_buf,
                                None,
                            )?;
                        }
                        WorkerCmd::Shutdown => {
                            guard.finished = true;
                            break;
                        }
                    }
                }
                Ok(())
            })?;
        worker_joins.push(join);
    }

    // Load rank 0 on current thread in parallel with workers.
    let hip = HipThread::spawn_named(&args.hip_lib, "hip-nc-r0")?;
    hip.set_device(args.devices[0])?;
    let load_counters = LoadCounters::new();
    let plugin_names: &[&str] = if args.dflash2_dir.is_some() {
        DFLASH2_PLUGINS
    } else {
        &["nemochonk_ops"]
    };
    let plugins = PluginSet::load_named(&hip, &args.prebuilt, plugin_names, &load_counters)?;
    let functions = plugins.functions(&hip)?;
    let ctx = LaunchCtx::new(&hip, &functions);
    let stream = hip.create_stream(StreamFlags::NonBlocking)?;
    let launch_counters = LaunchCounters::new();
    let mut launcher = Launcher::new("nemochonk", &launch_counters);

    let model = RankModel::load(
        &fitq,
        &hip,
        &stream,
        &cfg,
        0,
        world_size,
        args.max_ctx,
        args.max_chunk,
        dflash_block,
    )?;
    let mut dflash2 = match &args.dflash2_dir {
        Some(dir) => Some(NemoChonkDflash2::load(
            &hip,
            &stream,
            dir,
            args.max_ctx,
            args.max_chunk,
        )?),
        None => None,
    };
    let mut cache = prefix::Cache::init(&hip, &model, dflash2.as_ref(), &ep, cache_enabled)?;

    // Drop OS page cache on backing FITQ container after all weights are resident in VRAM.
    let dropped = fitq.drop_non_ple_page_cache();
    if dropped > 0 {
        eprintln!(
            "nemochonk: released {:.2} GiB page cache after boot",
            dropped as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }

    let run_res = match &args.mode {
        Mode::OneShot { prompt, decode } => {
            let bpe = TekkenBpe::from_file(&args.model_dir)?;
            let mut tokens = vec![special::BOS, special::INST_OPEN];
            tokens.extend(bpe.encode_ordinary(prompt)?);
            tokens.push(special::INST_CLOSE);
            let req = GenerateRequest {
                id: 1,
                tokens,
                decode: *decode,
                ignore_eos: false,
                sampling: SamplingSpec::default(),
                forced_prefix: None,
            };
            let out_ids = generate_one(
                &hip,
                &stream,
                &ctx,
                &mut launcher,
                &model,
                &embed,
                &ep,
                &worker_txs,
                dflash2.as_mut(),
                &mut cache,
                None,
                &req,
                || false,
                |_, _, _, _| true,
                |_, _| {},
            )?;
            println!("{}", bpe.decode(&out_ids, false));
            Ok(())
        }
        Mode::Serve {
            host,
            port,
            served_name,
        } => {
            let server = serve::start(
                host,
                *port,
                served_name,
                &args.model_dir,
                args.max_ctx,
                cfg.vocab_size,
            )?;
            while let Ok(job) = server.jobs.recv() {
                if job.is_aborted() {
                    job.cancel_before_start();
                    continue;
                }
                job.begin();
                let mut next_step = 0;
                let hit = cache.lookup(&job.request.tokens);
                let cached = hit.map_or(0, |(_, pos)| pos);
                let mut completed = false;
                let res = generate_one(
                    &hip,
                    &stream,
                    &ctx,
                    &mut launcher,
                    &model,
                    &embed,
                    &ep,
                    &worker_txs,
                    dflash2.as_mut(),
                    &mut cache,
                    hit,
                    &job.request,
                    || job.is_aborted(),
                    |toks, lp, step, finish| {
                        next_step = step + 1;
                        let sent = job.emit(toks, lp, step, finish, cached);
                        completed = sent
                            && matches!(
                                finish,
                                Some(GenerationFinish::Stop | GenerationFinish::Length)
                            );
                        sent
                    },
                    |drafted, accepted| job.record_spec_round(drafted, accepted),
                );
                cache.finish(res.is_ok() && completed);
                if let Err(err) = res {
                    eprintln!("nemochonk req {} error: {err:#}", job.request.id);
                    ep.barrier.fail(format!("{err:#}"));
                    job.fail_group(next_step, &server.jobs);
                    let _ = server.shutdown.send(());
                    drop(server.jobs);
                    let started = Instant::now();
                    while !server.join.is_finished() && started.elapsed() < Duration::from_secs(2) {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    return Err(err);
                }
                job.complete();
            }
            server
                .join
                .join()
                .map_err(|_| anyhow::anyhow!("HTTP thread panicked"))??;
            Ok(())
        }
    };

    for tx in &worker_txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for j in worker_joins {
        j.join()
            .map_err(|_| anyhow::anyhow!("rank thread panicked"))??;
    }
    main_guard.finished = true;
    run_res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_rank_releases_peers_before_timeout() {
        let group = Rendezvous::default();
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| group.wait(2, Duration::from_secs(3)));
            drop(RankGuard {
                group: &group,
                rank: 1,
                finished: false,
            });
            assert!(waiter
                .join()
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("rank 1"));
        });
        assert!(group.wait(2, Duration::ZERO).is_err());
    }

    #[test]
    fn timed_out_group_cannot_resume() {
        let group = Rendezvous::default();
        assert!(group.wait(2, Duration::ZERO).is_err());
        assert!(group.wait(2, Duration::ZERO).is_err());
    }

    #[test]
    fn all_reduce_reuses_only_completed_rounds() {
        let ep = EpAllReduce::new(2);
        std::thread::scope(|scope| {
            for rank in 0..2 {
                let group = &ep;
                scope.spawn(move || {
                    for i in 0..64 {
                        let mut data = [rank as f32, i as f32];
                        group.sum_inplace(rank, &mut data).unwrap();
                        assert_eq!(data, [1.0, 2.0 * i as f32]);
                    }
                });
            }
        });
    }
}
