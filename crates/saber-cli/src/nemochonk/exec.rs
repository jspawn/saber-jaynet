#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context};
use saber_exec::{ArgBindings, LaunchCounters, LaunchCtx, Launcher, LoadCounters, PluginSet};
use saber_hip::{DeviceAddr, DevicePtr, HipThread, Stream, StreamFlags};
use saber_kernels::abi::{self, SigArg};
use saber_kernels::rules::{ArgValue, LaunchDescriptor, Shape, Slot};
use saber_mem::fitq::{f16_to_f32, f32_to_bf16, FitqCode, FitqFile, FitqKind};
use saber_model::nemochonk::{special, FfnKind, MixerKind, NemoChonkConfig, TekkenBpe};
use saber_serve::engine::SampledLogprobs;
use saber_serve::sampler::{
    EntropyNoise, NoiseSource, PenaltyContext, RowParams, Sampler, SeededNoise,
};
use saber_serve::sampling::SamplingParams;

use super::serve;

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

/// Host-RAM int8row embedding table (`tok_embeddings.weight`, 0 VRAM).
struct EmbedTable {
    u8_data: Vec<u8>,
    scales: Vec<f32>,
    vocab: usize,
    dim: usize,
}

impl EmbedTable {
    fn load(fitq: &FitqFile, name: &str) -> anyhow::Result<Self> {
        let t = fitq.tensor(name)?;
        ensure!(
            t.kind == FitqKind::Int8Row && t.shape.len() == 2,
            "{name}: expected 2D int8row embedding"
        );
        let vocab = t.shape[0] as usize;
        let dim = t.shape[1] as usize;
        let u8_data = fitq.read_part(name, "u8")?;
        let sr = fitq.read_part(name, "scale")?;
        ensure!(u8_data.len() == vocab * dim && sr.len() == vocab * 2);
        let scales: Vec<f32> = sr
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        Ok(Self {
            u8_data,
            scales,
            vocab,
            dim,
        })
    }

    fn lookup_bf16_bytes(&self, tokens: &[u32], out: &mut Vec<u8>) {
        out.clear();
        out.reserve(tokens.len() * self.dim * 2);
        for &tok in tokens {
            let row_idx = (tok as usize).min(self.vocab - 1);
            let sc = self.scales[row_idx];
            let row = &self.u8_data[row_idx * self.dim..(row_idx + 1) * self.dim];
            for &u in row {
                let b = f32_to_bf16((f32::from(u) - 128.0) * sc);
                out.extend_from_slice(&b.to_le_bytes());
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
    barrier: Rendezvous,
}

impl EpAllReduce {
    fn new(world_size: usize) -> Self {
        let slots = (0..world_size).map(|_| Mutex::new(Vec::new())).collect();
        Self {
            world_size,
            slots,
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
    ResetState,
    ForwardChunk {
        tokens: Vec<u32>,
        pos0: usize,
        compute_logits: bool,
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

struct Plain8Weight {
    u8_buf: DevicePtr,
    s_row_buf: DevicePtr,
    out_signs_buf: Option<DevicePtr>,
    in_signs_addr: DeviceAddr,
    n: usize,
    k: usize,
    rot_in: u32,
    rot_out: u32,
}

impl Plain8Weight {
    fn load(
        fitq: &FitqFile,
        hip: &HipThread,
        stream: &Stream,
        signs_cache: &mut HashMap<String, DevicePtr>,
        name: &str,
    ) -> anyhow::Result<Self> {
        let t = fitq.tensor(name)?;
        ensure!(
            t.kind == FitqKind::Plain8 && t.shape.len() == 2,
            "{name}: expected 2D plain8"
        );
        let n = t.shape[0] as usize;
        let k = t.shape[1] as usize;
        let u8_bytes = fitq.read_part(name, "u8")?;
        let s_row_bytes = fitq.read_part(name, "s_row")?;
        let u8_buf = upload_bytes(hip, stream, &u8_bytes)?;
        let s_row_buf = upload_bytes(hip, stream, &s_row_bytes)?;
        let out_signs_buf = if t.rot_out > 1 {
            let ob = fitq.read_part(name, "out_signs")?;
            Some(upload_bytes(hip, stream, &ob)?)
        } else {
            None
        };
        let sign_name = t
            .sign_in
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("{name}: plain8 missing sign_in"))?;
        let in_signs_addr = if let Some(existing) = signs_cache.get(sign_name) {
            existing.addr()
        } else {
            let sb = fitq.read_part(sign_name, "bits")?;
            let ptr = upload_bytes(hip, stream, &sb)?;
            let addr = ptr.addr();
            signs_cache.insert(sign_name.to_owned(), ptr);
            addr
        };
        Ok(Self {
            u8_buf,
            s_row_buf,
            out_signs_buf,
            in_signs_addr,
            n,
            k,
            rot_in: t.rot_in,
            rot_out: t.rot_out,
        })
    }
}

struct GdpLayer {
    wq: Plain8Weight,
    wk: Plain8Weight,
    wv: Plain8Weight,
    wo_gate: Plain8Weight,
    wo: Plain8Weight,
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
}

struct DsaLayer {
    wq: Plain8Weight,
    wo: Plain8Weight,
    wk: DevicePtr,
    wv: DevicePtr,
    idx_k_norm_w: DevicePtr,
    idx_k_norm_b: DevicePtr,
    idx_q_norm_w: DevicePtr,
    idx_q_norm_b: DevicePtr,
    idx_wk: DevicePtr,
    idx_wq_b: DevicePtr,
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
    w1: Plain8Weight,
    w2: Plain8Weight,
}

struct MoeFfnLayer {
    shortcut_norm: DevicePtr,
    shortcut_read_w: [f32; 3],
    gate: DevicePtr,
    router_biases: DevicePtr,
    down_proj: DevicePtr,
    up_proj: DevicePtr,
    routed_norm: DevicePtr,
    shared_w1: Plain8Weight,
    shared_w2: Plain8Weight,
    gu_in_signs_addr: DeviceAddr,
    // Single contiguous slab holding all local experts' packed FITQ streams + scales + signs:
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
    attn_norm: DevicePtr,
    attn_conn: WideConn,
    mixer: MixerWeights,
    ffn_norm: Option<DevicePtr>,
    ffn_conn: Option<WideConn>,
    ffn: FfnWeights,
}

struct Scratch {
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
    // LM head (rank 0 only)
    logits_f32: Option<DevicePtr>,
}

impl Scratch {
    fn alloc(
        hip: &HipThread,
        cfg: &NemoChonkConfig,
        max_chunk: usize,
        max_ctx: usize,
        is_rank0: bool,
    ) -> anyhow::Result<Self> {
        let m = max_chunk;
        let max_act = m * cfg.moe_top_k;
        let alloc = |bytes: usize| hip.malloc(bytes.max(16) as u64);
        Ok(Self {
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
                Some(alloc(cfg.vocab_size * 4)?)
            } else {
                None
            },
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
    lm_head: Option<Plain8Weight>,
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

        for blk in &cfg.blocks {
            let l = blk.index;
            let p = format!("layers.{l}");
            let attn_norm =
                upload_bytes(hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention_norm.weight"))?)?;
            let attn_conn = load_wide_conn(
                fitq,
                &format!("{p}.attention_connection"),
                cfg.wide_residual_max_forget,
            )?;

            let mixer = match blk.mixer {
                MixerKind::Gdp => {
                    let wq = Plain8Weight::load(
                        fitq, hip, stream, &mut signs_cache, &format!("{p}.attention.wq.weight"),
                    )?;
                    let wk = Plain8Weight::load(
                        fitq, hip, stream, &mut signs_cache, &format!("{p}.attention.wk.weight"),
                    )?;
                    let wv = Plain8Weight::load(
                        fitq, hip, stream, &mut signs_cache, &format!("{p}.attention.wv.weight"),
                    )?;
                    let wo_gate = Plain8Weight::load(
                        fitq, hip, stream, &mut signs_cache, &format!("{p}.attention.wo_gate.weight"),
                    )?;
                    let wo = Plain8Weight::load(
                        fitq, hip, stream, &mut signs_cache, &format!("{p}.attention.wo.weight"),
                    )?;
                    let w_decay = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.w_decay.weight"))?,
                    )?;
                    let w_beta = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.w_beta.weight"))?,
                    )?;
                    let q_conv_w = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.q_conv1d.weight"))?,
                    )?;
                    let k_conv_w = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.k_conv1d.weight"))?,
                    )?;
                    let v_conv_w = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.v_conv1d.weight"))?,
                    )?;
                    let o_norm = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.o_norm.weight"))?,
                    )?;
                    let a_raw = fitq.decode_tensor_bf16(&format!("{p}.attention.decay.A_log"))?;
                    let a_neg: Vec<f32> = a_raw
                        .chunks_exact(2)
                        .map(|c| -(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])).exp()))
                        .collect();
                    let a_neg_exp = upload_bytes(hip, stream, &f32_slice_as_bytes(&a_neg))?;
                    let dt_raw = fitq.decode_tensor_bf16(&format!("{p}.attention.decay.dt_bias"))?;
                    let dt_f32: Vec<f32> = dt_raw
                        .chunks_exact(2)
                        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                        .collect();
                    let dt_bias = upload_bytes(hip, stream, &f32_slice_as_bytes(&dt_f32))?;

                    let q_conv_state = hip.malloc((3 * 3072 * 2) as u64)?;
                    let k_conv_state = hip.malloc((3 * 9216 * 2) as u64)?;
                    let v_conv_state = hip.malloc((3 * 4608 * 2) as u64)?;
                    let state = hip.malloc((24 * 128 * 64 * 4) as u64)?;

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
                    })
                }
                MixerKind::Dsa => {
                    let wq = Plain8Weight::load(
                        fitq, hip, stream, &mut signs_cache, &format!("{p}.attention.wq.weight"),
                    )?;
                    let wo = Plain8Weight::load(
                        fitq, hip, stream, &mut signs_cache, &format!("{p}.attention.wo.weight"),
                    )?;
                    let wk = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.wk.weight"))?,
                    )?;
                    let wv = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.wv.weight"))?,
                    )?;
                    let idx_k_norm_w = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.indexer.k_norm.weight"))?,
                    )?;
                    let idx_k_norm_b = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.indexer.k_norm.bias"))?,
                    )?;
                    let idx_q_norm_w = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.indexer.q_input_norm.weight"))?,
                    )?;
                    let idx_q_norm_b = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.indexer.q_input_norm.bias"))?,
                    )?;
                    let idx_wk = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.indexer.wk.weight"))?,
                    )?;
                    let idx_wq_b = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.indexer.wq_b.weight"))?,
                    )?;
                    let idx_w_proj = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.attention.indexer.weights_proj.weight"))?,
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
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.ffn_norm.weight"))?,
                    )?;
                    let conn = load_wide_conn(
                        fitq,
                        &format!("{p}.ffn_connection"),
                        cfg.wide_residual_max_forget,
                    )?;
                    let w1 = Plain8Weight::load(
                        fitq, hip, stream, &mut signs_cache, &format!("{p}.ffn.ffn.w1.weight"),
                    )?;
                    let w2 = Plain8Weight::load(
                        fitq, hip, stream, &mut signs_cache, &format!("{p}.ffn.ffn.w2.weight"),
                    )?;
                    (Some(norm), Some(conn), FfnWeights::Dense(DenseFfnLayer { w1, w2 }))
                }
                FfnKind::Moe => {
                    let norm = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.ffn_norm.weight"))?,
                    )?;
                    let conn = load_wide_conn(
                        fitq,
                        &format!("{p}.ffn_connection"),
                        cfg.wide_residual_max_forget,
                    )?;
                    let shortcut_norm = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.shortcut_moe_pre_norm.weight"))?,
                    )?;
                    let shortcut_read_w =
                        load_wide_read(fitq, &format!("{p}.shortcut_moe_reader.read_logit"))?;
                    let gate = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.gate.weight"))?,
                    )?;
                    let rb_raw = fitq.read_part(&format!("{p}.router_biases"), "data")?;
                    let rb_t = fitq.tensor(&format!("{p}.router_biases"))?;
                    let rb_f32_bytes = match rb_t.dtype.as_deref().unwrap_or("F32") {
                        "F32" => rb_raw,
                        "BF16" => {
                            let f: Vec<f32> = rb_raw
                                .chunks_exact(2)
                                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                                .collect();
                            f32_slice_as_bytes(&f)
                        }
                        other => bail!("{p}.router_biases: unsupported dtype {other}"),
                    };
                    let router_biases = upload_bytes(hip, stream, &rb_f32_bytes)?;
                    let down_proj = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.routed_expert_down_proj.weight"))?,
                    )?;
                    let up_proj = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.routed_expert_up_proj.weight"))?,
                    )?;
                    let routed_norm = upload_bytes(
                        hip, stream, &fitq.decode_tensor_bf16(&format!("{p}.routed_expert_norm.weight"))?,
                    )?;
                    let shared_w1 = Plain8Weight::load(
                        fitq, hip, stream, &mut signs_cache, &format!("{p}.shared_experts.w1.weight"),
                    )?;
                    let shared_w2 = Plain8Weight::load(
                        fitq, hip, stream, &mut signs_cache, &format!("{p}.shared_experts.w2.weight"),
                    )?;

                    // Shared gate_up input signs for this layer.
                    let first_gu = fitq.tensor(&format!("{p}.experts.{rank_e0}.gate_up"))?;
                    let gu_sign_name = first_gu
                        .sign_in
                        .as_deref()
                        .ok_or_else(|| anyhow::anyhow!("{p}.experts.{rank_e0}.gate_up missing sign_in"))?;
                    let gu_in_signs_addr = if let Some(ex) = signs_cache.get(gu_sign_name) {
                        ex.addr()
                    } else {
                        let sb = fitq.read_part(gu_sign_name, "bits")?;
                        let ptr = upload_bytes(hip, stream, &sb)?;
                        let addr = ptr.addr();
                        signs_cache.insert(gu_sign_name.to_owned(), ptr);
                        addr
                    };

                    // Compute total slab size for local experts [rank_e0..rank_e1) and gather sequentially.
                    let n_loc = rank_e1 - rank_e0;
                    let mut total_bytes = 0usize;
                    let mut layout = Vec::with_capacity(n_loc);
                    for e in rank_e0..rank_e1 {
                        let gu_name = format!("{p}.experts.{e}.gate_up");
                        let dn_name = format!("{p}.experts.{e}.down");
                        let gu_t = fitq.tensor(&gu_name)?;
                        let dn_t = fitq.tensor(&dn_name)?;
                        let gu_code = match gu_t.code {
                            Some(FitqCode::T3p5) => 3i32,
                            Some(FitqCode::T4) => 4i32,
                            other => bail!("{gu_name}: unsupported code {other:?} (need t3p5 or t4)"),
                        };
                        let dn_code = match dn_t.code {
                            Some(FitqCode::T3p5) => 3i32,
                            Some(FitqCode::T4) => 4i32,
                            other => bail!("{dn_name}: unsupported code {other:?} (need t3p5 or t4)"),
                        };
                        let dn_sign_name = dn_t
                            .sign_in
                            .as_deref()
                            .ok_or_else(|| anyhow::anyhow!("{dn_name}: missing sign_in"))?
                            .to_owned();

                        let gu_st = fitq.part_extent(&gu_name, "streams")?;
                        let gu_sr = fitq.part_extent(&gu_name, "s_row")?;
                        let gu_os = fitq.part_extent(&gu_name, "out_signs")?;
                        let dn_st = fitq.part_extent(&dn_name, "streams")?;
                        let dn_sr = fitq.part_extent(&dn_name, "s_row")?;
                        let dn_os = fitq.part_extent(&dn_name, "out_signs")?;
                        let dn_is = fitq.part_extent(&dn_sign_name, "bits")?;

                        let o_gu_st = total_bytes;
                        total_bytes += align64(gu_st.1 as usize);
                        let o_gu_sr = total_bytes;
                        total_bytes += align64(gu_sr.1 as usize);
                        let o_gu_os = total_bytes;
                        total_bytes += align64(gu_os.1 as usize);
                        let o_dn_st = total_bytes;
                        total_bytes += align64(dn_st.1 as usize);
                        let o_dn_sr = total_bytes;
                        total_bytes += align64(dn_sr.1 as usize);
                        let o_dn_os = total_bytes;
                        total_bytes += align64(dn_os.1 as usize);
                        let o_dn_is = total_bytes;
                        total_bytes += align64(dn_is.1 as usize);

                        layout.push((
                            gu_st, gu_sr, gu_os, dn_st, dn_sr, dn_os, dn_is,
                            o_gu_st, o_gu_sr, o_gu_os, o_dn_st, o_dn_sr, o_dn_os, o_dn_is,
                            gu_t.unit.unwrap_or(1.0), gu_code,
                            dn_t.unit.unwrap_or(1.0), dn_code,
                        ));
                    }

                    let mut host_slab = vec![0u8; total_bytes];
                    let slab = hip.malloc(total_bytes as u64)?;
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
                        gu_st, gu_sr, gu_os, dn_st, dn_sr, dn_os, dn_is,
                        o_gu_st, o_gu_sr, o_gu_os, o_dn_st, o_dn_sr, o_dn_os, o_dn_is,
                        gu_u, gu_c, dn_u, dn_c,
                    ) in layout
                    {
                        fitq.read_exact_at(&mut host_slab[o_gu_st..o_gu_st + gu_st.1 as usize], gu_st.0)?;
                        fitq.read_exact_at(&mut host_slab[o_gu_sr..o_gu_sr + gu_sr.1 as usize], gu_sr.0)?;
                        fitq.read_exact_at(&mut host_slab[o_gu_os..o_gu_os + gu_os.1 as usize], gu_os.0)?;
                        fitq.read_exact_at(&mut host_slab[o_dn_st..o_dn_st + dn_st.1 as usize], dn_st.0)?;
                        fitq.read_exact_at(&mut host_slab[o_dn_sr..o_dn_sr + dn_sr.1 as usize], dn_sr.0)?;
                        fitq.read_exact_at(&mut host_slab[o_dn_os..o_dn_os + dn_os.1 as usize], dn_os.0)?;
                        fitq.read_exact_at(&mut host_slab[o_dn_is..o_dn_is + dn_is.1 as usize], dn_is.0)?;

                        gu_streams_ptrs.push(base_addr + o_gu_st as u64);
                        gu_srow_ptrs.push(base_addr + o_gu_sr as u64);
                        gu_out_signs_ptrs.push(base_addr + o_gu_os as u64);
                        gu_units.push(gu_u);
                        gu_codes.push(gu_c);
                        dn_streams_ptrs.push(base_addr + o_dn_st as u64);
                        dn_srow_ptrs.push(base_addr + o_dn_sr as u64);
                        dn_out_signs_ptrs.push(base_addr + o_dn_os as u64);
                        dn_in_signs_ptrs.push(base_addr + o_dn_is as u64);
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
                        _slab: slab,
                        gu_streams_ptrs: upload_bytes(hip, stream, &u64_slice_as_bytes(&gu_streams_ptrs))?,
                        gu_srow_ptrs: upload_bytes(hip, stream, &u64_slice_as_bytes(&gu_srow_ptrs))?,
                        gu_out_signs_ptrs: upload_bytes(hip, stream, &u64_slice_as_bytes(&gu_out_signs_ptrs))?,
                        gu_units: upload_bytes(hip, stream, &f32_slice_as_bytes(&gu_units))?,
                        gu_codes: upload_bytes(hip, stream, &i32_slice_as_bytes(&gu_codes))?,
                        dn_streams_ptrs: upload_bytes(hip, stream, &u64_slice_as_bytes(&dn_streams_ptrs))?,
                        dn_srow_ptrs: upload_bytes(hip, stream, &u64_slice_as_bytes(&dn_srow_ptrs))?,
                        dn_out_signs_ptrs: upload_bytes(hip, stream, &u64_slice_as_bytes(&dn_out_signs_ptrs))?,
                        dn_in_signs_ptrs: upload_bytes(hip, stream, &u64_slice_as_bytes(&dn_in_signs_ptrs))?,
                        dn_units: upload_bytes(hip, stream, &f32_slice_as_bytes(&dn_units))?,
                        dn_codes: upload_bytes(hip, stream, &i32_slice_as_bytes(&dn_codes))?,
                    };
                    (Some(norm), Some(conn), FfnWeights::Moe(moe))
                }
            };

            layers.push(LayerWeights {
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
            Some(Plain8Weight::load(
                fitq, hip, stream, &mut signs_cache, "output.weight",
            )?)
        } else {
            None
        };
        let scratch = Scratch::alloc(hip, cfg, max_chunk, max_ctx, rank == 0)?;
        let (free_b, total_b) = hip.mem_info()?;
        eprintln!(
            "nemochonk rank{rank}: loaded 40 layers (experts {rank_e0}..{rank_e1}, max_ctx {max_ctx}) in {:.2}s | VRAM free {:.2} / {:.2} GiB",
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

fn run_plain8_linear(
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    stream: &Stream,
    w: &Plain8Weight,
    x_bf16: Option<DeviceAddr>, // None => reuse scratch.rot_in_f32!
    out_bf16: DeviceAddr,
    rot_in_f32: DeviceAddr,
    gemm_out_f32: DeviceAddr,
    m: usize,
    act_clamp: f32,
) -> anyhow::Result<()> {
    if let Some(x_addr) = x_bf16 {
        launch_nc(
            ctx,
            launcher,
            stream,
            "nc_had_sign_in_f32",
            [div_ceil(w.k, w.rot_in as usize), m as u32, 1],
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
            &[("x", x_addr), ("si", w.in_signs_addr), ("xr", rot_in_f32)],
        )?;
    }
    launch_nc(
        ctx,
        launcher,
        stream,
        "nc_plain8_gemm_f32",
        [div_ceil(w.n, 8), div_ceil(m, 4), 1],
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
            ("wu", w.u8_buf.addr()),
            ("sr", w.s_row_buf.addr()),
            ("yf", gemm_out_f32),
        ],
    )?;
    if let Some(os) = &w.out_signs_buf {
        launch_nc(
            ctx,
            launcher,
            stream,
            "nc_had_sign_out_bf16",
            [div_ceil(w.n, w.rot_out as usize), m as u32, 1],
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
            &[("yf", gemm_out_f32), ("so", os.addr()), ("out", out_bf16)],
        )?;
    }
    Ok(())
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
    embed_host_buf: &mut Vec<u8>,
    ar_host_bytes: &mut Vec<u8>,
    logits_out: Option<&mut Vec<f32>>,
) -> anyhow::Result<()> {
    let m = tokens.len();
    ensure!(m > 0 && m <= model.max_chunk, "chunk size {m} out of range");
    ensure!(pos0 + m <= model.max_ctx, "pos0+m={} > max_ctx={}", pos0 + m, model.max_ctx);
    let d = model.cfg.dim;
    let eps = model.cfg.rms_norm_eps;
    let s = &model.scratch;

    // 1. Lookup embeddings on host (int8row -> BF16) and init 3 wide-residual streams on GPU.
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

        // Mixer pre-read + RMSNorm.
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

        match &layer.mixer {
            MixerWeights::Gdp(g) => {
                // wq, wk, wv, wo_gate ALL share L{l}.in.attention.wq -> transform cur ONCE!
                run_plain8_linear(
                    ctx, launcher, stream, &g.wq, Some(s.cur_bf16.addr()),
                    s.gdp_q.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), m, 0.0,
                )?;
                run_plain8_linear(
                    ctx, launcher, stream, &g.wk, None,
                    s.gdp_k.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), m, 0.0,
                )?;
                run_plain8_linear(
                    ctx, launcher, stream, &g.wv, None,
                    s.gdp_v.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), m, 0.0,
                )?;
                run_plain8_linear(
                    ctx, launcher, stream, &g.wo_gate, None,
                    s.gdp_gate.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), m, 0.0,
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

                // wo [3072, 1536] plain8 -> update_bf16.
                run_plain8_linear(
                    ctx, launcher, stream, &g.wo, Some(s.attn_out_bf16.addr()),
                    s.update_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), m, 0.0,
                )?;
            }
            MixerWeights::Dsa(dsa) => {
                // q [4096, 3072] plain8, k [256, 3072] exact BF16, v [256, 3072] exact BF16.
                run_plain8_linear(
                    ctx, launcher, stream, &dsa.wq, Some(s.cur_bf16.addr()),
                    s.dsa_q.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), m, 0.0,
                )?;
                launch_nc(
                    ctx, launcher, stream, "nc_bf16_gemm_bf16",
                    [div_ceil(256, 8), div_ceil(m, 4), 1], 256,
                    abi::SIG_NC_BF16_GEMM_BF16,
                    vec![buf("x"), buf("w"), buf("y"), i32v(m as i64), i32v(256), i32v(d as i64)],
                    &[("x", s.cur_bf16.addr()), ("w", dsa.wk.addr()), ("y", s.dsa_k.addr())],
                )?;
                launch_nc(
                    ctx, launcher, stream, "nc_bf16_gemm_bf16",
                    [div_ceil(256, 8), div_ceil(m, 4), 1], 256,
                    abi::SIG_NC_BF16_GEMM_BF16,
                    vec![buf("x"), buf("w"), buf("y"), i32v(m as i64), i32v(256), i32v(d as i64)],
                    &[("x", s.cur_bf16.addr()), ("w", dsa.wv.addr()), ("y", s.dsa_v.addr())],
                )?;

                // Indexer k_idx = LayerNorm(indexer.wk(cur), k_norm, eps=1e-6).
                launch_nc(
                    ctx, launcher, stream, "nc_bf16_gemm_bf16",
                    [div_ceil(128, 8), div_ceil(m, 4), 1], 256,
                    abi::SIG_NC_BF16_GEMM_BF16,
                    vec![buf("x"), buf("w"), buf("y"), i32v(m as i64), i32v(128), i32v(d as i64)],
                    &[("x", s.cur_bf16.addr()), ("w", dsa.idx_wk.addr()), ("y", s.dsa_k_idx_raw.addr())],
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
                    launch_nc(
                        ctx, launcher, stream, "nc_bf16_gemm_f32",
                        [div_ceil(512, 8), div_ceil(m, 4), 1], 256,
                        abi::SIG_NC_BF16_GEMM_F32,
                        vec![buf("x"), buf("w"), buf("y"), i32v(m as i64), i32v(512), i32v(d as i64), f32v(1.0)],
                        &[("x", s.dsa_q_norm.addr()), ("w", dsa.idx_wq_b.addr()), ("y", s.dsa_q_idx_f32.addr())],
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

                // wo [3072, 4096] plain8 -> update_bf16.
                run_plain8_linear(
                    ctx, launcher, stream, &dsa.wo, Some(s.attn_out_bf16.addr()),
                    s.update_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(), m, 0.0,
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
                    run_plain8_linear(
                        ctx, launcher, stream, &dense.w1, Some(s.cur_bf16.addr()),
                        s.ffn_mid_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(),
                        m, model.cfg.squared_relu_clamp,
                    )?;
                    run_plain8_linear(
                        ctx, launcher, stream, &dense.w2, Some(s.ffn_mid_bf16.addr()),
                        s.update_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(),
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
                    run_plain8_linear(
                        ctx, launcher, stream, &moe.shared_w1, Some(s.cur_bf16.addr()),
                        s.ffn_mid_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(),
                        m, model.cfg.squared_relu_clamp,
                    )?;
                    run_plain8_linear(
                        ctx, launcher, stream, &moe.shared_w2, Some(s.ffn_mid_bf16.addr()),
                        s.shared_out_bf16.addr(), s.rot_in_f32.addr(), s.gemm_out_f32.addr(),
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

                    // 3. Latent down-projection [768, 3072] + shared gate_up H_256 input transform.
                    let ld = model.cfg.moe_latent_dim;
                    launch_nc(
                        ctx, launcher, stream, "nc_bf16_gemm_bf16",
                        [div_ceil(ld, 8), div_ceil(m, 4), 1], 256,
                        abi::SIG_NC_BF16_GEMM_BF16,
                        vec![buf("x"), buf("w"), buf("y"), i32v(m as i64), i32v(ld as i64), i32v(d as i64)],
                        &[("x", moe_inp), ("w", moe.down_proj.addr()), ("y", s.moe_latent_bf16.addr())],
                    )?;
                    launch_nc(
                        ctx, launcher, stream, "nc_had_sign_in_f32",
                        [div_ceil(ld, 256), m as u32, 1], 256,
                        abi::SIG_NC_HAD_SIGN_IN,
                        vec![
                            buf("x"), buf("si"), buf("xr"),
                            i32v(m as i64), i32v(ld as i64), i32v(256),
                        ],
                        &[
                            ("x", s.moe_latent_bf16.addr()),
                            ("si", moe.gu_in_signs_addr),
                            ("xr", s.rot_in_f32.addr()),
                        ],
                    )?;

                    // Zero local latent_sum_f32 [M, 768].
                    hip.memset_at(&s.moe_latent_sum_f32, 0, (m * ld * 4) as u64, 0, stream)?;

                    // 4. Local FITQ experts: gate_up -> H_128 + sqrelu_clamp + H_1024 -> down -> H_128 + weighted accum.
                    let max_act = (m * model.cfg.moe_top_k) as u32;
                    launch_nc(
                        ctx, launcher, stream, "nc_fitq_expert_gate_up_f32",
                        [256, max_act, 1], 128,
                        abi::SIG_NC_FITQ_GATE_UP,
                        vec![
                            buf("xr"), buf("sp"), buf("sr"), buf("un"), buf("cd"),
                            buf("at"), buf("ae"), buf("ac"), buf("y"),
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
                    launch_nc(
                        ctx, launcher, stream, "nc_moe_down_had_accum_f32",
                        [6, max_act, 1], 128,
                        abi::SIG_NC_MOE_DOWN_ACCUM,
                        vec![
                            buf("dn"), buf("dos"), buf("at"), buf("ae"), buf("aw"), buf("ac"), buf("sum"),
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

                    // 5. EP AllReduce on latent_sum_f32 [M, 768] (only 3 KiB for M=1!).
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
                    launch_nc(
                        ctx, launcher, stream, "nc_bf16_gemm_bf16",
                        [div_ceil(d, 8), div_ceil(m, 4), 1], 256,
                        abi::SIG_NC_BF16_GEMM_BF16,
                        vec![buf("x"), buf("w"), buf("y"), i32v(m as i64), i32v(d as i64), i32v(ld as i64)],
                        &[
                            ("x", s.moe_latent_bf16.addr()),
                            ("w", moe.up_proj.addr()),
                            ("y", s.moe_routed_bf16.addr()),
                        ],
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

    // 3. Final readout + LM head (rank 0 only, last token of chunk only).
    if compute_logits {
        if let (Some(lm), Some(logits_dev), Some(logits_host)) =
            (&model.lm_head, &s.logits_f32, logits_out)
        {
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
            launch_nc(
                ctx, launcher, stream, "nc_had_sign_in_f32",
                [div_ceil(lm.k, lm.rot_in as usize), 1, 1], 256,
                abi::SIG_NC_HAD_SIGN_IN,
                vec![
                    buf("x"), buf("si"), buf("xr"),
                    i32v(1), i32v(lm.k as i64), i32v(lm.rot_in as i64),
                ],
                &[("x", s.cur_bf16.addr()), ("si", lm.in_signs_addr), ("xr", s.rot_in_f32.addr())],
            )?;
            launch_nc(
                ctx, launcher, stream, "nc_plain8_gemm_f32",
                [div_ceil(lm.n, 8), 1, 1], 256,
                abi::SIG_NC_PLAIN8_GEMM,
                vec![
                    buf("xr"), buf("wu"), buf("sr"), buf("yf"),
                    i32v(1), i32v(lm.n as i64), i32v(lm.k as i64),
                ],
                &[
                    ("xr", s.rot_in_f32.addr()),
                    ("wu", lm.u8_buf.addr()),
                    ("sr", lm.s_row_buf.addr()),
                    ("yf", logits_dev.addr()),
                ],
            )?;
            let mut raw = vec![0u8; lm.n * 4];
            hip.memcpy_d2h_blocking(&mut raw, logits_dev, stream)?;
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
    request: &GenerateRequest,
    cancelled: impl Fn() -> bool,
    mut on_step: impl FnMut(&[u32], &[SampledLogprobs], u32, Option<GenerationFinish>) -> bool,
) -> anyhow::Result<Vec<u32>> {
    ensure!(!request.tokens.is_empty(), "empty prompt");
    let max_decode = request
        .decode
        .min(model.max_ctx.saturating_sub(request.tokens.len()));
    ensure!(max_decode > 0, "prompt fills max_ctx");

    for tx in worker_txs {
        tx.send(WorkerCmd::ResetState)
            .map_err(|_| anyhow::anyhow!("rank lost during reset"))?;
    }
    model.reset_state(hip, stream)?;

    let mut embed_buf = Vec::new();
    let mut ar_buf = Vec::new();
    let mut logits = Vec::new();

    // Prefill in chunks of `model.max_chunk`.
    let t_pf = Instant::now();
    let prompt_len = request.tokens.len();
    let mut pos = 0usize;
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
            &mut embed_buf,
            &mut ar_buf,
            if last_chunk { Some(&mut logits) } else { None },
        )?;
        pos = end;
    }
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;

    let row_params = request.sampling.row_params(model.cfg.vocab_size);
    let mut noise: Box<dyn NoiseSource> = match request.sampling.seed {
        Some(seed) => Box::new(SeededNoise::new(seed, 0, 0)),
        None => Box::new(EntropyNoise::new()),
    };
    let sampler = Sampler::new();

    let mut output = Vec::with_capacity(max_decode);
    let t_dec = Instant::now();

    for step in 0..max_decode {
        if cancelled() {
            on_step(&[], &[], step as u32, Some(GenerationFinish::Abort));
            break;
        }
        let forced = request
            .forced_prefix
            .as_ref()
            .and_then(|p| p.step_for(&output).token());
        let (tok, lp) = if let Some(tok) = forced {
            ensure!((tok as usize) < logits.len(), "invalid forced token {tok}");
            (tok, sampler.dense_logprobs_at(&logits, &row_params, tok))
        } else {
            let sampled = sampler
                .sample_dense(
                    &mut logits,
                    &row_params,
                    &PenaltyContext {
                        prompt: &request.tokens,
                        output: &output,
                    },
                    noise.as_mut(),
                )
                .map_err(|e| anyhow::anyhow!("sampling failed: {e}"))?;
            (sampled.token_id, sampled.logprobs)
        };
        let lp: Vec<SampledLogprobs> = lp.into_iter().collect();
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

        // Decode step for next token.
        let tok_slice = [tok];
        for tx in worker_txs {
            tx.send(WorkerCmd::ForwardChunk {
                tokens: vec![tok],
                pos0: pos,
                compute_logits: true,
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
            &mut embed_buf,
            &mut ar_buf,
            Some(&mut logits),
        )?;
        pos += 1;
    }

    let dec_s = t_dec.elapsed().as_secs_f64();
    let dec_tps = if output.len() > 1 && dec_s > 0.0 {
        (output.len() - 1) as f64 / dec_s
    } else {
        0.0
    };
    eprintln!(
        "nemochonk req {}: prompt={} ({:.1} ms, {:.0} tok/s), gen={} ({:.1} tok/s)",
        request.id,
        prompt_len,
        pf_ms,
        if pf_ms > 0.0 {
            prompt_len as f64 / (pf_ms * 1e-3)
        } else {
            0.0
        },
        output.len(),
        dec_tps,
    );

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
    let cfg = NemoChonkConfig::from_dir(&args.model_dir)
        .with_context(|| format!("loading NemoChonk config from {}", args.model_dir.display()))?;
    let fitq_path = args.model_dir.join("model.fitq");
    let t_open = Instant::now();
    let fitq = Arc::new(
        FitqFile::open(&fitq_path).with_context(|| format!("opening {}", fitq_path.display()))?,
    );
    eprintln!(
        "nemochonk: opened {} ({} tensors) in {} ms",
        fitq_path.display(),
        fitq.tensors.len(),
        t_open.elapsed().as_millis()
    );
    let embed = Arc::new(EmbedTable::load(&fitq, "tok_embeddings.weight")?);
    let ep = Arc::new(EpAllReduce::new(world_size));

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
                    &fitq_c, &hip, &stream, &cfg_c, rank, world_size, max_ctx, max_chunk,
                )?;
                ep_c.barrier.wait(world_size, Duration::from_secs(300))?;

                let mut embed_buf = Vec::new();
                let mut ar_buf = Vec::new();
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        WorkerCmd::ResetState => {
                            model.reset_state(&hip, &stream)?;
                        }
                        WorkerCmd::ForwardChunk {
                            tokens,
                            pos0,
                            compute_logits,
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
    let plugins = PluginSet::load_named(&hip, &args.prebuilt, &["nemochonk_ops"], &load_counters)?;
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
    )?;
    ep.barrier.wait(world_size, Duration::from_secs(300))?;

    // Drop OS page cache on model.fitq after all weights are resident in VRAM.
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
                &req,
                || false,
                |_, _, _, _| true,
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
                let res = generate_one(
                    &hip,
                    &stream,
                    &ctx,
                    &mut launcher,
                    &model,
                    &embed,
                    &ep,
                    &worker_txs,
                    &job.request,
                    || job.is_aborted(),
                    |toks, lp, step, finish| {
                        next_step = step + 1;
                        job.emit(toks, lp, step, finish)
                    },
                );
                if let Err(err) = res {
                    eprintln!("nemochonk req {} error: {err:#}", job.request.id);
                    // A rank may be mid-collective. Never reuse that group.
                    ep.barrier.fail(format!("{err:#}"));
                    job.fail_group(next_step, &server.jobs);
                    let _ = server.shutdown.send(());
                    drop(server.jobs);
                    // Give HTTP time to flush the terminal event even on fatal errors.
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
