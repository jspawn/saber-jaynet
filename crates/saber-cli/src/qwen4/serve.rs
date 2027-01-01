//! OpenAI-compatible TP2 HTTP server for `Qwen/Qwen4-35B-A3B` (`saber qwen4-serve`)
//! with DFlash2 block-8 speculative decoding, boundary-cut prefix caching, `cached_tokens`
//! telemetry, Qwen3 reasoning + XML tool-call parsing, and coordinated TP2 shutdown.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{ensure, Context};
use saber_exec::{LaunchCounters, LaunchCtx, Launcher, RankPeer};
use saber_hip::{HipThread, Stream, StreamFlags};
use saber_serve::detok::ModelCodec;
use saber_serve::engine::{
    Engine, EngineError, EngineRequest, EngineStats, FinishReason, ImageBatch, ModelInfo,
    RequestId, SampledLogprobs, StepEvent, Submission, TEXT_ONLY_REFUSAL,
};
use saber_serve::sampler::{PenaltyContext, RowParams, Sampler, SeededNoise};
use saber_serve::sampling::{DefaultSampling, SamplingParams};
use saber_serve::state::{
    ReasoningParserKind, ServerState, TemplateRenderer, ToolArguments, ToolParserKind,
};

use super::dflash2::CoupleParams;
use super::exec::{
    accepted_draft_count, connect_peer, load_plugins, ExecArgs, Qwen4Runtime, DFLASH_BLOCK,
};
use super::vision::{
    decode_vision_frame, encode_vision_frame, tower_groups, Qwen4ImgFacts, Qwen4Vision,
};

#[derive(Debug, Clone)]
pub struct ServeArgs {
    pub exec: ExecArgs,
    pub host: String,
    pub port: u16,
    pub served_name: String,
    pub chat_template: Option<PathBuf>,
    pub spec_couple: bool,
    pub spec_verify_width: usize,
    pub spec_sampled_width: usize,
    pub no_vision: bool,
    pub vision_max_patches: u32,
}

const COMMIT_TAG: u32 = 0x8000_0000;

fn next_random_seed() -> u64 {
    static TICK: AtomicU64 = AtomicU64::new(1);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let tick = TICK.fetch_add(1, Ordering::Relaxed);
    let mut x = nanos ^ tick.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

const CMD_STOP: u8 = 0;
const CMD_RESET: u8 = 1;
const CMD_RESTORE: u8 = 2;
const CMD_CAPTURE: u8 = 3;
const CMD_PREFILL: u8 = 4;
const CMD_DECODE_STEP: u8 = 5;
const CMD_SPEC_STEP: u8 = 6;
const CMD_ENCODE_VISION: u8 = 7;

#[derive(Debug)]
struct Job {
    id: RequestId,
    request: EngineRequest,
    images: Option<(ImageBatch, Qwen4ImgFacts)>,
    events: tokio::sync::mpsc::UnboundedSender<StepEvent>,
}

#[derive(Debug)]
struct Qwen4Engine {
    tx: std::sync::mpsc::Sender<Job>,
    model: ModelInfo,
    next_id: AtomicU64,
    running: Arc<AtomicU64>,
    waiting: Arc<AtomicU64>,
    aborted: Arc<Mutex<BTreeMap<RequestId, bool>>>,
    has_vision: bool,
    vision_max_patches: u32,
}

impl Qwen4Engine {
    fn new(
        tx: std::sync::mpsc::Sender<Job>,
        model: ModelInfo,
        running: Arc<AtomicU64>,
        waiting: Arc<AtomicU64>,
        aborted: Arc<Mutex<BTreeMap<RequestId, bool>>>,
        has_vision: bool,
        vision_max_patches: u32,
    ) -> Self {
        Self {
            tx,
            model,
            next_id: AtomicU64::new(1),
            running,
            waiting,
            aborted,
            has_vision,
            vision_max_patches,
        }
    }

    fn validate_request(&self, request: &EngineRequest) -> Result<(), EngineError> {
        if request.prompt_token_ids.is_empty() {
            return Err(EngineError::Other("empty prompts are not supported".into()));
        }
        if request.prompt_token_ids.len() > self.model.max_model_len {
            return Err(EngineError::PromptTooLong {
                got: request.prompt_token_ids.len(),
                max: self.model.max_model_len,
            });
        }
        if request.params.n != 1 {
            return Err(EngineError::Unsupported {
                param: "n",
                message: "Qwen4 currently serves one choice per request (n=1)".into(),
            });
        }
        if request.params.prompt_logprobs.is_some() {
            return Err(EngineError::Unsupported {
                param: "prompt_logprobs",
                message: "Qwen4 does not expose prompt logprobs".into(),
            });
        }
        Ok(())
    }

    fn enqueue(
        &self,
        request: EngineRequest,
        images: Option<(ImageBatch, Qwen4ImgFacts)>,
    ) -> Result<Submission, EngineError> {
        let id = RequestId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let (events, receiver) = tokio::sync::mpsc::unbounded_channel();
        self.aborted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id, false);
        self.waiting.fetch_add(1, Ordering::AcqRel);
        if self
            .tx
            .send(Job {
                id,
                request,
                images,
                events,
            })
            .is_err()
        {
            self.waiting.fetch_sub(1, Ordering::AcqRel);
            self.aborted
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&id);
            return Err(EngineError::ShuttingDown);
        }
        let stream = futures_util::stream::unfold(receiver, |mut receiver| async move {
            receiver.recv().await.map(|ev| (ev, receiver))
        });
        Ok(Submission {
            id,
            events: Box::pin(stream),
        })
    }
}

impl Engine for Qwen4Engine {
    fn submit(&self, request: EngineRequest) -> Result<Submission, EngineError> {
        self.validate_request(&request)?;
        self.enqueue(request, None)
    }

    fn submit_with_images(
        &self,
        request: EngineRequest,
        images: ImageBatch,
    ) -> Result<Submission, EngineError> {
        if !self.has_vision {
            return Err(EngineError::Unsupported {
                param: "image",
                message: TEXT_ONLY_REFUSAL.to_owned(),
            });
        }
        self.validate_request(&request)?;
        let facts = Qwen4ImgFacts::from_prompt(&request.prompt_token_ids, &images.grids)
            .map_err(|e| EngineError::Other(e.to_string()))?;
        tower_groups(&images.grids, self.vision_max_patches)
            .map_err(|e| EngineError::Other(e.to_string()))?;
        self.enqueue(request, Some((images, facts)))
    }

    fn abort(&self, id: RequestId) {
        if let Some(value) = self
            .aborted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&id)
        {
            *value = true;
        }
    }

    fn stats(&self) -> EngineStats {
        EngineStats {
            num_requests_running: self.running.load(Ordering::Acquire),
            num_requests_waiting: self.waiting.load(Ordering::Acquire),
            ..EngineStats::default()
        }
    }

    fn model(&self) -> &ModelInfo {
        &self.model
    }
}

/// Retire any pending jobs that were cancelled before admission: decrement
/// `waiting`, drop their cancellation entry once, and send an `Abort` event
/// without allocating a slot or issuing rank/vision commands.
fn retire_aborted_pending(
    pending: &mut VecDeque<Job>,
    aborted: &Mutex<BTreeMap<RequestId, bool>>,
    waiting: &AtomicU64,
) -> usize {
    let mut retired = 0usize;
    let mut keep = VecDeque::with_capacity(pending.len());
    while let Some(job) = pending.pop_front() {
        let is_aborted = {
            let mut map = aborted
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if map.get(&job.id).copied().unwrap_or(false) {
                map.remove(&job.id);
                true
            } else {
                false
            }
        };
        if is_aborted {
            waiting.fetch_sub(1, Ordering::AcqRel);
            let _ = job.events.send(StepEvent {
                request_id: job.id,
                choice_index: 0,
                step_index: 0,
                new_tokens: Vec::new(),
                finished: Some(FinishReason::Abort),
                logprobs: None,
                prompt_logprobs: None,
                error: None,
                cached_tokens: None,
            });
            retired += 1;
        } else {
            keep.push_back(job);
        }
    }
    *pending = keep;
    retired
}

/// Select and pop the next admissible non-aborted job from `pending`,
/// retiring any cancelled jobs encountered before taking a slot or moving
/// `waiting` -> `running`.
fn pop_next_admissible(
    pending: &mut VecDeque<Job>,
    vision_busy: bool,
    aborted: &Mutex<BTreeMap<RequestId, bool>>,
    waiting: &AtomicU64,
    running: &AtomicU64,
) -> Option<Job> {
    retire_aborted_pending(pending, aborted, waiting);
    loop {
        let index = pending
            .iter()
            .position(|j| !vision_busy || j.images.is_none())?;
        let job = pending.remove(index).unwrap();
        let is_aborted = {
            let mut map = aborted
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if map.get(&job.id).copied().unwrap_or(false) {
                map.remove(&job.id);
                true
            } else {
                false
            }
        };
        if is_aborted {
            waiting.fetch_sub(1, Ordering::AcqRel);
            let _ = job.events.send(StepEvent {
                request_id: job.id,
                choice_index: 0,
                step_index: 0,
                new_tokens: Vec::new(),
                finished: Some(FinishReason::Abort),
                logprobs: None,
                prompt_logprobs: None,
                error: None,
                cached_tokens: None,
            });
            continue;
        }
        waiting.fetch_sub(1, Ordering::AcqRel);
        running.fetch_add(1, Ordering::AcqRel);
        return Some(job);
    }
}

struct PrefixCutMarkers {
    sys_head: Vec<u32>,
    msg_end: Vec<u32>,
}

fn find_subslice(haystack: &[u32], needle: &[u32], from: usize) -> Option<usize> {
    if needle.is_empty() || haystack.len() < from + needle.len() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|i| from + i)
}

fn prefix_capture_points(
    prompt: &[u32],
    prefilled: usize,
    markers: &PrefixCutMarkers,
) -> Vec<usize> {
    let mut cuts = Vec::new();
    let max_cut = prompt.len().saturating_sub(1);
    if !markers.sys_head.is_empty()
        && prompt.starts_with(&markers.sys_head)
        && !markers.msg_end.is_empty()
    {
        if let Some(pos) = find_subslice(prompt, &markers.msg_end, markers.sys_head.len()) {
            let end = pos + markers.msg_end.len();
            if end > prefilled && end <= max_cut {
                cuts.push(end);
            }
        }
    }
    if !markers.msg_end.is_empty() {
        let mut msg_ends = Vec::new();
        let mut cursor = 0;
        while let Some(pos) = find_subslice(prompt, &markers.msg_end, cursor) {
            let end = pos + markers.msg_end.len();
            if end <= max_cut {
                msg_ends.push(end);
            }
            cursor = end;
        }
        for &end in msg_ends.iter().rev().take(2).rev() {
            if end > prefilled && !cuts.contains(&end) {
                cuts.push(end);
            }
        }
    }
    cuts.sort_unstable();
    cuts
}

struct RequestState {
    id: RequestId,
    slot: usize,
    prompt: Vec<u32>,
    params: SamplingParams,
    /// Per-request seed for schedule-invariant `SeededNoise` (explicit `params.seed` if set,
    /// else a fresh random u64 per request so unseeded requests stay independent while enabling
    /// lossless coupled speculative drafting).
    sample_seed: u64,
    events: tokio::sync::mpsc::UnboundedSender<StepEvent>,
    max_tokens: usize,
    prefilled: usize,
    initial_cached: usize,
    capture_cuts: Vec<usize>,
    next_cut: usize,
    generated: Vec<u32>,
    pending_tok: Option<u32>,
    cached_tokens: Option<u32>,
    started: std::time::Instant,
    decode_started: Option<std::time::Instant>,
    spec_steps: usize,
    spec_tokens: usize,
    prof_propose_us: u64,
    prof_verify_us: u64,
    prof_sample_us: u64,
    prof_commit_us: u64,
}

impl RequestState {
    fn new(job: Job, slot: usize, max_ctx: usize) -> Self {
        let prompt = job.request.prompt_token_ids;
        let room = max_ctx.saturating_sub(prompt.len());
        let max_tokens = job.request.params.max_tokens.unwrap_or(room).min(room);
        let sample_seed = job.request.params.seed.unwrap_or_else(next_random_seed);
        Self {
            id: job.id,
            slot,
            prompt,
            params: job.request.params,
            sample_seed,
            events: job.events,
            max_tokens,
            prefilled: 0,
            initial_cached: 0,
            capture_cuts: Vec::new(),
            next_cut: 0,
            generated: Vec::new(),
            pending_tok: None,
            cached_tokens: None,
            started: std::time::Instant::now(),
            decode_started: None,
            spec_steps: 0,
            spec_tokens: 0,
            prof_propose_us: 0,
            prof_verify_us: 0,
            prof_sample_us: 0,
            prof_commit_us: 0,
        }
    }
}

fn encode_cmd(
    cmd: u8,
    slot: usize,
    pos: usize,
    flag: u8,
    temp: f32,
    tokens: &[u32],
) -> Vec<u8> {
    let mut b = Vec::with_capacity(18 + tokens.len() * 4);
    b.push(cmd);
    b.push(flag);
    b.extend_from_slice(&(slot as u32).to_le_bytes());
    b.extend_from_slice(&(pos as u32).to_le_bytes());
    b.extend_from_slice(&temp.to_le_bytes());
    b.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for &t in tokens {
        b.extend_from_slice(&t.to_le_bytes());
    }
    b
}

fn decode_cmd(frame: &[u8]) -> anyhow::Result<(u8, u8, usize, usize, f32, Vec<u32>)> {
    ensure!(frame.len() >= 18, "short cmd frame");
    let cmd = frame[0];
    let flag = frame[1];
    let slot = u32::from_le_bytes(frame[2..6].try_into()?) as usize;
    let pos = u32::from_le_bytes(frame[6..10].try_into()?) as usize;
    let temp = f32::from_le_bytes(frame[10..14].try_into()?);
    let len = u32::from_le_bytes(frame[14..18].try_into()?) as usize;
    ensure!(frame.len() == 18 + len * 4, "truncated cmd tokens");
    let mut toks = Vec::with_capacity(len);
    for c in frame[18..].chunks_exact(4) {
        toks.push(u32::from_le_bytes(c.try_into()?));
    }
    Ok((cmd, flag, slot, pos, temp, toks))
}

fn sample_logits(
    vocab_size: usize,
    mut logits: Vec<f32>,
    params: &SamplingParams,
    sample_seed: u64,
    prompt: &[u32],
    output: &[u32],
    step_offset: u64,
) -> anyhow::Result<(u32, Option<SampledLogprobs>)> {
    let row = RowParams::resolve(params, vocab_size);
    let penalty = PenaltyContext { prompt, output };
    let mut noise = SeededNoise::new(sample_seed, step_offset, 0);
    let sampled = Sampler::new()
        .sample_dense(&mut logits, &row, &penalty, &mut noise)
        .map_err(|e| anyhow::anyhow!(e))?;
    Ok((sampled.token_id, sampled.logprobs))
}

fn is_fast_greedy(params: &SamplingParams) -> bool {
    params.temperature == 0.0
        && params.logprobs.is_none()
        && params.frequency_penalty == 0.0
        && params.presence_penalty == 0.0
        && (params.repetition_penalty - 1.0).abs() < 1e-6
}

fn can_use_seam(params: &SamplingParams) -> bool {
    params.frequency_penalty == 0.0
        && params.presence_penalty == 0.0
        && (params.repetition_penalty - 1.0).abs() < 1e-6
}

/// Sample `rows` rows via GPU top-64 seam extraction on both ranks.
/// When `drafts` is non-empty (speculative verify), stops early on the first draft mismatch so
/// rejected tail rows never incur fallback logit downloads, and leaves the closing `seam_fb`
/// message for the caller to send `COMMIT_TAG | committed` (saving one full TCP RTT).
fn sample_rows_seam(
    hip: &HipThread,
    stream: &Stream,
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    peer: &mut RankPeer,
    rt: &mut Qwen4Runtime,
    rows: usize,
    vocab_size: usize,
    params: &SamplingParams,
    sample_seed: u64,
    prompt: &[u32],
    base_generated: &[u32],
    drafts: &[u32],
    send_done: bool,
) -> anyhow::Result<(Vec<u32>, Vec<Option<SampledLogprobs>>)> {
    let row_params = RowParams::resolve(params, vocab_size);
    let temp = row_params.temperature;
    let empty_pens = vec![Vec::new(); rows];
    let device_rows =
        rt.sample_seam_rows(hip, stream, ctx, launcher, peer, rows, temp, &empty_pens)?;
    let mut toks = Vec::with_capacity(rows);
    let mut lps = Vec::with_capacity(rows);
    let mut hist = base_generated.to_vec();
    for (r, drow) in device_rows.iter().enumerate() {
        let penalty = PenaltyContext {
            prompt,
            output: &hist,
        };
        let mut noise = SeededNoise::new(sample_seed, hist.len() as u64, 0);
        let (t, lp) = match Sampler::new().sample(drow, &row_params, &penalty, &mut noise) {
            Ok(s) => (s.token_id, s.logprobs),
            Err(_) => {
                let _ = peer
                    .exchange()
                    .xchg_bytes("qwen4.serve.seam_fb", &(r as u32).to_le_bytes())?;
                let logits = rt.download_logits_row(hip, stream, peer, r)?;
                sample_logits(
                    vocab_size,
                    logits,
                    params,
                    sample_seed,
                    prompt,
                    &hist,
                    hist.len() as u64,
                )?
            }
        };
        toks.push(t);
        lps.push(lp);
        if r < drafts.len() {
            if t != drafts[r] {
                break;
            }
            hist.push(drafts[r]);
        }
    }
    if send_done {
        let _ = peer
            .exchange()
            .xchg_bytes("qwen4.serve.seam_fb", &u32::MAX.to_le_bytes())?;
    }
    Ok((toks, lps))
}

/// Follower counterpart of `sample_rows_seam`. Returns `Some(committed)` when the closing
/// `seam_fb` frame carries `COMMIT_TAG | committed` (speculative verify), or `None` on
/// `u32::MAX` (prefill / single-row decode).
fn follower_seam_rows(
    hip: &HipThread,
    stream: &Stream,
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    peer: &mut RankPeer,
    rt: &mut Qwen4Runtime,
    rows: usize,
    temp: f32,
) -> anyhow::Result<Option<usize>> {
    let empty_pens = vec![Vec::new(); rows];
    let _ = rt.sample_seam_rows(hip, stream, ctx, launcher, peer, rows, temp, &empty_pens)?;
    loop {
        let fb = peer.exchange().xchg_bytes("qwen4.serve.seam_fb", &[])?;
        ensure!(fb.len() == 4, "short seam_fb frame");
        let code = u32::from_le_bytes(fb[0..4].try_into()?);
        if code == u32::MAX {
            return Ok(None);
        }
        if (code & COMMIT_TAG) != 0 {
            return Ok(Some((code & !COMMIT_TAG) as usize));
        }
        let _ = rt.download_logits_row(hip, stream, peer, code as usize)?;
    }
}

fn spawn_http(
    host: String,
    port: u16,
    state: Arc<ServerState>,
) -> anyhow::Result<std::thread::JoinHandle<anyhow::Result<()>>> {
    std::thread::Builder::new()
        .name("qwen4-http".into())
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .context("tokio runtime")?;
            rt.block_on(async move {
                let addr = format!("{host}:{port}");
                let listener = tokio::net::TcpListener::bind(&addr)
                    .await
                    .with_context(|| format!("binding {addr}"))?;
                println!(
                    "qwen4 listening http://{}/v1 (SIGINT to stop)",
                    listener.local_addr()?
                );
                saber_serve::server::serve_with_shutdown(state, listener, async {
                    let mut term =
                        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                            .expect("install SIGTERM handler");
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => (),
                        _ = term.recv() => (),
                        _ = saber_serve::fatal::wait() => (),
                    }
                })
                .await
                .context("serving")
            })?;
            Ok(())
        })
        .context("spawning HTTP thread")
}

fn follower_loop(
    hip: &HipThread,
    stream: &Stream,
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    peer: &mut RankPeer,
    rt: &mut Qwen4Runtime,
    mut vision: Option<Qwen4Vision<'_>>,
) -> anyhow::Result<()> {
    loop {
        let frame = match peer.exchange().xchg_bytes("qwen4.serve.cmd", &[]) {
            Ok(f) => f,
            Err(_) => return Ok(()),
        };
        if frame.is_empty() {
            return Ok(());
        }
        let (cmd, flag, slot, pos, temp, toks) = decode_cmd(&frame)?;
        match cmd {
            CMD_STOP => return Ok(()),
            CMD_RESET => rt.reset_slot(hip, stream, slot)?,
            CMD_ENCODE_VISION => {
                let vframe = peer.exchange().xchg_bytes("qwen4.vision", &[])?;
                let (facts, grids, pixels) = decode_vision_frame(&vframe)?;
                let vis = vision
                    .as_mut()
                    .context("qwen4 follower received CMD_ENCODE_VISION without vision tower")?;
                let (epoch, _toks) = vis.encode(hip, stream, &grids, &pixels)?;
                rt.set_slot_vision(slot, facts.mrope(), epoch);
            }
            CMD_RESTORE => {
                let _ = rt.restore_prefix(hip, stream, slot, &toks)?;
            }
            CMD_CAPTURE => {
                rt.capture_prefix(hip, stream, slot, &toks)?;
            }
            CMD_PREFILL => {
                let need_head = (flag & 1) != 0;
                let fast_greedy = (flag & 2) != 0;
                let use_seam = (flag & 4) != 0;
                let skip_dflash = (flag & 8) != 0;
                rt.forward_prefill_step(
                    hip,
                    stream,
                    ctx,
                    launcher,
                    peer,
                    slot,
                    &toks,
                    pos,
                    skip_dflash,
                    vision.as_ref(),
                    None,
                )?;
                if need_head {
                    rt.head_rows(hip, stream, ctx, launcher, toks.len() - 1, 1)?;
                    if fast_greedy {
                        let _ = rt.pick_greedy_rows(hip, stream, peer, 1)?;
                    } else if use_seam {
                        let _ =
                            follower_seam_rows(hip, stream, ctx, launcher, peer, rt, 1, temp)?;
                    } else {
                        let _ = rt.download_logits_row(hip, stream, peer, 0)?;
                    }
                }
            }
            CMD_DECODE_STEP => {
                let fast_greedy = (flag & 2) != 0;
                let use_seam = (flag & 4) != 0;
                rt.forward_step(
                    hip, stream, ctx, launcher, peer, slot, &toks, pos, true, true, true, None,
                    None,
                )?;
                rt.slots[slot].gdn_naccept = 1;
                if fast_greedy {
                    let _ = rt.pick_greedy_rows(hip, stream, peer, 1)?;
                } else if use_seam {
                    let _ = follower_seam_rows(hip, stream, ctx, launcher, peer, rt, 1, temp)?;
                } else {
                    let _ = rt.download_logits_row(hip, stream, peer, 0)?;
                }
            }
            CMD_SPEC_STEP => {
                let fast_greedy = (flag & 2) != 0;
                let use_seam = (flag & 4) != 0;
                let verify_w = ((flag >> 3) & 0x0f) as usize;
                let verify_w = if (2..=DFLASH_BLOCK).contains(&verify_w) {
                    verify_w
                } else {
                    DFLASH_BLOCK
                };
                let anchor = toks[0];
                let (drafts, ple_bytes) = rt.propose_dflash2_with_ple(
                    hip, stream, ctx, launcher, peer, slot, pos, anchor, verify_w, None,
                )?;
                let mut verify_in = Vec::with_capacity(verify_w);
                verify_in.push(anchor);
                verify_in.extend_from_slice(&drafts);
                rt.forward_step_with_ple(
                    hip, stream, ctx, launcher, slot, &verify_in, &ple_bytes, pos, true, true,
                    None, None,
                )?;
                let committed = if fast_greedy {
                    let _ = rt.pick_greedy_rows(hip, stream, peer, verify_w)?;
                    let commit_frame = peer.exchange().xchg_bytes("qwen4.serve.commit", &[])?;
                    ensure!(commit_frame.len() == 4);
                    u32::from_le_bytes(commit_frame[0..4].try_into()?) as usize
                } else if use_seam {
                    follower_seam_rows(
                        hip, stream, ctx, launcher, peer, rt, verify_w, temp,
                    )?
                    .context("missing commit code in seam_fb")?
                } else {
                    for r in 0..verify_w {
                        let _ = rt.download_logits_row(hip, stream, peer, r)?;
                    }
                    let commit_frame = peer.exchange().xchg_bytes("qwen4.serve.commit", &[])?;
                    ensure!(commit_frame.len() == 4);
                    u32::from_le_bytes(commit_frame[0..4].try_into()?) as usize
                };
                rt.commit_verify(hip, stream, ctx, launcher, slot, pos, &verify_in, committed)?;
            }
            other => anyhow::bail!("qwen4 follower: unknown cmd {other}"),
        }
    }
}

fn chat_template_path(pack: &Path, override_path: Option<&Path>) -> PathBuf {
    override_path.map_or_else(|| pack.join("chat_template.jinja"), Path::to_path_buf)
}

pub fn run(hip: &HipThread, args: &ServeArgs) -> anyhow::Result<()> {
    let rank = args.exec.rank.unwrap_or(0);
    let (mut peer, exchange, _child) =
        connect_peer(rank, args.exec.devices, args.exec.exchange.as_deref())?;
    let stream = hip.create_stream(StreamFlags::NonBlocking)?;
    let plugins = load_plugins(hip, &args.exec.prebuilt)?;
    let functions = plugins.functions(hip)?;
    let ctx = LaunchCtx::new(hip, &functions);
    let launch_counters = LaunchCounters::new();
    let mut launcher = Launcher::new("qwen4-serve", &launch_counters);
    let mut rt = Qwen4Runtime::load(hip, &stream, &args.exec, rank, &mut peer)?;
    let mut vision = if !args.no_vision && Qwen4Vision::pack_has_vision(&args.exec.pack) {
        let vis_table = plugins.functions(hip)?;
        let v = Qwen4Vision::boot(hip, vis_table, &args.exec.pack, rank, args.vision_max_patches)?;
        if rank == 0 {
            eprintln!(
                "qwen4-serve: native vision enabled (out_hidden=2048, max_patches={})",
                args.vision_max_patches
            );
        }
        Some(v)
    } else {
        None
    };
    exchange.set_read_timeout(None)?;

    if rank != 0 {
        return follower_loop(hip, &stream, &ctx, &mut launcher, &mut peer, &mut rt, vision);
    }

    let tokenizer = Arc::new(
        saber_model::Tokenizer::from_model_dir(&args.exec.pack).map_err(|e| anyhow::anyhow!(e))?,
    );
    let renderer = Arc::new(
        TemplateRenderer::from_file(chat_template_path(
            &args.exec.pack,
            args.chat_template.as_deref(),
        ))
        .map_err(|e| anyhow::anyhow!(e))?,
    );
    let im_end = tokenizer
        .token_to_id("<|im_end|>")
        .context("Qwen4 tokenizer missing <|im_end|>")?;
    let prefix_markers = PrefixCutMarkers {
        sys_head: tokenizer.encode("<|im_start|>system\n").unwrap_or_default(),
        msg_end: tokenizer.encode("<|im_end|>\n").unwrap_or_default(),
    };
    let eos_token_ids = vec![rt.config.eos_token_id, im_end];

    let (tx, rx) = std::sync::mpsc::channel::<Job>();
    let running = Arc::new(AtomicU64::new(0));
    let waiting = Arc::new(AtomicU64::new(0));
    let aborted = Arc::new(Mutex::new(BTreeMap::<RequestId, bool>::new()));
    let mut aliases = vec!["qwen4".to_string()];
    if args.served_name != "qwen4-35b-a3b" {
        aliases.push("qwen4-35b-a3b".to_string());
    }
    let info = ModelInfo {
        served_model_name: args.served_name.clone(),
        aliases,
        max_model_len: args.exec.max_ctx,
        root: args.exec.pack.display().to_string(),
        eos_token_ids: eos_token_ids.clone(),
    };
    let has_vision = vision.is_some();
    let engine = Arc::new(Qwen4Engine::new(
        tx.clone(),
        info,
        Arc::clone(&running),
        Arc::clone(&waiting),
        Arc::clone(&aborted),
        has_vision,
        args.vision_max_patches,
    ));
    let mut state_builder = ServerState::builder(engine, Arc::new(ModelCodec::new(tokenizer)), renderer)
        .reasoning_parser(ReasoningParserKind::Qwen3)
        .tool_parser(ToolParserKind::Qwen3Coder)
        .enable_auto_tool_choice(true)
        .tool_arguments(ToolArguments::ObjectsStrict)
        .default_sampling(DefaultSampling {
            temperature: 0.0,
            ..DefaultSampling::STOCK
        })
        .vocab_size(rt.config.vocab_size as usize);
    if has_vision {
        state_builder = state_builder.vision(args.vision_max_patches, 16);
    }
    let state = state_builder.build();
    let http = spawn_http(args.host.clone(), args.port, state)?;
    drop(tx);

    let mut active = BTreeMap::<RequestId, RequestState>::new();
    let mut vision_owner: Option<RequestId> = None;
    let mut pending = VecDeque::<Job>::new();
    let mut free_slots: Vec<usize> = (0..args.exec.max_requests).rev().collect();
    let mut closed = false;
    let prefix_enabled = args.exec.prefix_cache_mib > 0;
    let vocab_size = rt.config.vocab_size as usize;
    let profile_steps = std::env::var("SABER_QWEN4_PROFILE").as_deref() == Ok("1");

    let is_stop = |tok: u32, params: &SamplingParams| -> bool {
        (!params.ignore_eos && eos_token_ids.contains(&tok)) || params.stop_token_ids.contains(&tok)
    };

    loop {
        while !closed {
            match rx.try_recv() {
                Ok(j) => pending.push_back(j),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => closed = true,
            }
        }
        retire_aborted_pending(&mut pending, &aborted, &waiting);
        while !free_slots.is_empty() && !pending.is_empty() {
            // The tower output belongs to one request until its last image scatter.
            let busy = vision_owner
                .and_then(|id| active.get(&id))
                .is_some_and(|s| s.prefilled < s.prompt.len());
            let Some(mut job) =
                pop_next_admissible(&mut pending, busy, &aborted, &waiting, &running)
            else {
                break;
            };
            let slot = free_slots.pop().unwrap();
            let job_images = job.images.take();
            let has_job_images = job_images.is_some();
            let prefilled = if prefix_enabled && !has_job_images {
                let _ = peer.exchange().xchg_bytes(
                    "qwen4.serve.cmd",
                    &encode_cmd(CMD_RESTORE, slot, 0, 0, 0.0, &job.request.prompt_token_ids),
                )?;
                rt.restore_prefix(hip, &stream, slot, &job.request.prompt_token_ids)?
            } else {
                0
            };
            if prefilled == 0 {
                let _ = peer.exchange().xchg_bytes(
                    "qwen4.serve.cmd",
                    &encode_cmd(CMD_RESET, slot, 0, 0, 0.0, &[]),
                )?;
                rt.reset_slot(hip, &stream, slot)?;
            }
            if let Some((batch, facts)) = job_images {
                let vframe = encode_vision_frame(&facts, &batch.grids, &batch.pixel_values);
                let _ = peer.exchange().xchg_bytes(
                    "qwen4.serve.cmd",
                    &encode_cmd(CMD_ENCODE_VISION, slot, 0, 0, 0.0, &[]),
                )?;
                let _ = peer.exchange().xchg_bytes("qwen4.vision", &vframe)?;
                let vis = vision
                    .as_mut()
                    .context("qwen4 rank0 vision tower missing for image request")?;
                let (epoch, _toks) = vis.encode(hip, &stream, &batch.grids, &batch.pixel_values)?;
                rt.set_slot_vision(slot, facts.mrope(), epoch);
            }
            let id = job.id;
            let mut st = RequestState::new(job, slot, args.exec.max_ctx);
            st.prefilled = prefilled;
            st.initial_cached = prefilled;
            if prefix_enabled && !has_job_images {
                st.capture_cuts = prefix_capture_points(&st.prompt, prefilled, &prefix_markers);
                st.cached_tokens = Some(prefilled as u32);
            }
            if has_job_images {
                vision_owner = Some(id);
            }
            active.insert(id, st);
        }
        if active.is_empty() {
            if closed {
                break;
            }
            match rx.recv() {
                Ok(j) => pending.push_back(j),
                Err(_) => closed = true,
            }
            continue;
        }

        let ids: Vec<RequestId> = active.keys().copied().collect();
        for id in ids {
            let is_aborted = aborted
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&id)
                .copied()
                .unwrap_or(false);
            let finished = {
                let st = active.get_mut(&id).unwrap();
                if is_aborted {
                    let _ = st.events.send(StepEvent {
                        request_id: st.id,
                        choice_index: 0,
                        step_index: st.generated.len().saturating_sub(1) as u32,
                        new_tokens: Vec::new(),
                        finished: Some(FinishReason::Abort),
                        logprobs: None,
                        prompt_logprobs: None,
                        error: None,
                        cached_tokens: st.cached_tokens.take(),
                    });
                    true
                } else if st.prefilled < st.prompt.len() {
                    let start = st.prefilled;
                    let mut end = (start + rt.max_rows).min(st.prompt.len());
                    if let Some(&cut) = st.capture_cuts.get(st.next_cut) {
                        if cut > start && cut < end {
                            end = cut;
                        }
                    }
                    let is_last = end == st.prompt.len();
                    let next_stop = st
                        .capture_cuts
                        .get(st.next_cut)
                        .copied()
                        .unwrap_or(st.prompt.len());
                    let dflash_window = rt.dflash2.as_ref().map_or(0, |d| d.window());
                    let skip_dflash = dflash_window > 0 && (end + dflash_window <= next_stop);
                    let greedy = is_fast_greedy(&st.params);
                    let seam = !greedy && can_use_seam(&st.params);
                    let flag = u8::from(is_last)
                        | (u8::from(greedy) << 1)
                        | (u8::from(seam) << 2)
                        | (u8::from(skip_dflash) << 3);
                    let temp = if is_last && seam {
                        RowParams::resolve(&st.params, vocab_size).temperature
                    } else {
                        0.0
                    };
                    let slice = &st.prompt[start..end];
                    let _ = peer.exchange().xchg_bytes(
                        "qwen4.serve.cmd",
                        &encode_cmd(CMD_PREFILL, st.slot, start, flag, temp, slice),
                    )?;
                    rt.forward_prefill_step(
                        hip,
                        &stream,
                        &ctx,
                        &mut launcher,
                        &mut peer,
                        st.slot,
                        slice,
                        start,
                        skip_dflash,
                        vision.as_ref(),
                        None,
                    )?;
                    st.prefilled = end;
                    if let Some(&cut) = st.capture_cuts.get(st.next_cut) {
                        if end == cut && !is_last {
                            let _ = peer.exchange().xchg_bytes(
                                "qwen4.serve.cmd",
                                &encode_cmd(CMD_CAPTURE, st.slot, 0, 0, 0.0, &st.prompt[..cut]),
                            )?;
                            rt.capture_prefix(hip, &stream, st.slot, &st.prompt[..cut])?;
                            st.next_cut += 1;
                        }
                    }
                    if is_last {
                        rt.head_rows(hip, &stream, &ctx, &mut launcher, slice.len() - 1, 1)?;
                        let (mut tok, mut lp) = if greedy {
                            let t = rt.pick_greedy_rows(hip, &stream, &mut peer, 1)?[0];
                            (t, None)
                        } else if seam {
                            let (toks, lps) = sample_rows_seam(
                                hip,
                                &stream,
                                &ctx,
                                &mut launcher,
                                &mut peer,
                                &mut rt,
                                1,
                                vocab_size,
                                &st.params,
                                st.sample_seed,
                                &st.prompt,
                                &st.generated,
                                &[],
                                true,
                            )?;
                            (toks[0], lps[0].clone())
                        } else {
                            let logits = rt.download_logits_row(hip, &stream, &mut peer, 0)?;
                            sample_logits(
                                vocab_size,
                                logits,
                                &st.params,
                                st.sample_seed,
                                &st.prompt,
                                &st.generated,
                                0,
                            )?
                        };
                        if let Some(prefix) = &st.params.forced_prefix {
                            prefix.step_for(&st.generated).apply(&mut tok, lp.as_mut());
                        }
                        st.generated.push(tok);
                        st.decode_started = Some(std::time::Instant::now());
                        let stop = is_stop(tok, &st.params);
                        let done_reason = if stop {
                            Some(FinishReason::Stop)
                        } else if st.generated.len() >= st.max_tokens {
                            Some(FinishReason::Length)
                        } else {
                            st.pending_tok = Some(tok);
                            None
                        };
                        let send = st.events.send(StepEvent {
                            request_id: st.id,
                            choice_index: 0,
                            step_index: 0,
                            new_tokens: vec![tok],
                            finished: done_reason,
                            logprobs: lp.map(|l| vec![l]),
                            prompt_logprobs: None,
                            error: None,
                            cached_tokens: st.cached_tokens.take(),
                        });
                        send.is_err() || done_reason.is_some()
                    } else {
                        false
                    }
                } else {
                    let cur_tok = st.pending_tok.take().expect("pending token");
                    let cur_pos = st.prompt.len() + st.generated.len() - 1;
                    let greedy = is_fast_greedy(&st.params);
                    let seam = !greedy && can_use_seam(&st.params);
                    let remaining = st.max_tokens.saturating_sub(st.generated.len());
                    let verify_w = {
                        let env_w = std::env::var("SABER_QWEN4_VERIFY_WIDTH")
                            .ok()
                            .and_then(|s| s.parse::<usize>().ok())
                            .filter(|&w| (2..=DFLASH_BLOCK).contains(&w));
                        let configured = if greedy {
                            args.spec_verify_width
                        } else {
                            args.spec_sampled_width
                        };
                        let base_w = env_w.unwrap_or(configured).clamp(2, DFLASH_BLOCK);
                        base_w.min(args.exec.max_ctx.saturating_sub(cur_pos))
                    };
                    let use_spec = rt.dflash2.is_some()
                        && remaining >= 2
                        && verify_w >= 2
                        && !st
                            .params
                            .forced_prefix
                            .as_ref()
                            .is_some_and(|p| p.step_for(&st.generated).is_active());

                    if use_spec {
                        let t_s0 = if profile_steps {
                            Some(std::time::Instant::now())
                        } else {
                            None
                        };
                        let row_params = RowParams::resolve(&st.params, vocab_size);
                        let flag = (u8::from(greedy) << 1)
                            | (u8::from(seam) << 2)
                            | ((verify_w as u8) << 3);
                        let _ = peer.exchange().xchg_bytes(
                            "qwen4.serve.cmd",
                            &encode_cmd(
                                CMD_SPEC_STEP,
                                st.slot,
                                cur_pos,
                                flag,
                                row_params.temperature,
                                &[cur_tok],
                            ),
                        )?;
                        let couple = if args.spec_couple && !row_params.is_greedy() {
                            Some(CoupleParams {
                                seed: st.sample_seed,
                                base_out_pos: st.generated.len() as u64,
                                temperature: row_params.temperature,
                                top_k: row_params.top_k,
                                top_p: row_params.top_p,
                                min_p: row_params.min_p,
                            })
                        } else {
                            None
                        };
                        let (drafts, ple_bytes) = rt.propose_dflash2_with_ple(
                            hip,
                            &stream,
                            &ctx,
                            &mut launcher,
                            &mut peer,
                            st.slot,
                            cur_pos,
                            cur_tok,
                            verify_w,
                            couple,
                        )?;
                        let t_s1 = t_s0.map(|t0| {
                            st.prof_propose_us += t0.elapsed().as_micros() as u64;
                            std::time::Instant::now()
                        });
                        let mut verify_in = Vec::with_capacity(verify_w);
                        verify_in.push(cur_tok);
                        verify_in.extend_from_slice(&drafts);
                        rt.forward_step_with_ple(
                            hip,
                            &stream,
                            &ctx,
                            &mut launcher,
                            st.slot,
                            &verify_in,
                            &ple_bytes,
                            cur_pos,
                            true,
                            true,
                            None,
                            None,
                        )?;
                        let t_s2 = if let Some(t1) = t_s1 {
                            hip.sync_stream(&stream)?;
                            st.prof_verify_us += t1.elapsed().as_micros() as u64;
                            Some(std::time::Instant::now())
                        } else {
                            None
                        };
                        let (target_toks, target_lps) = if greedy {
                            let toks =
                                rt.pick_greedy_rows(hip, &stream, &mut peer, verify_w)?;
                            (toks, vec![None; verify_w])
                        } else if seam {
                            sample_rows_seam(
                                hip,
                                &stream,
                                &ctx,
                                &mut launcher,
                                &mut peer,
                                &mut rt,
                                verify_w,
                                vocab_size,
                                &st.params,
                                st.sample_seed,
                                &st.prompt,
                                &st.generated,
                                &drafts,
                                false,
                            )?
                        } else {
                            let mut toks = Vec::with_capacity(verify_w);
                            let mut lps = Vec::with_capacity(verify_w);
                            let mut hist = st.generated.clone();
                            for r in 0..verify_w {
                                let logits = rt.download_logits_row(hip, &stream, &mut peer, r)?;
                                let (t, lp) = sample_logits(
                                    vocab_size,
                                    logits,
                                    &st.params,
                                    st.sample_seed,
                                    &st.prompt,
                                    &hist,
                                    hist.len() as u64,
                                )?;
                                toks.push(t);
                                lps.push(lp);
                                if r < drafts.len() {
                                    hist.push(drafts[r]);
                                }
                            }
                            (toks, lps)
                        };
                        let acc_drafts = if seam {
                            target_toks
                                .iter()
                                .zip(&drafts)
                                .take_while(|(t, d)| t == d)
                                .count()
                        } else {
                            accepted_draft_count(&target_toks, &drafts)
                        };
                        let committed = acc_drafts + 1;
                        st.spec_steps += 1;
                        st.spec_tokens += committed;
                        if seam {
                            let code = COMMIT_TAG | (committed as u32);
                            let _ = peer
                                .exchange()
                                .xchg_bytes("qwen4.serve.seam_fb", &code.to_le_bytes())?;
                        } else {
                            let _ = peer.exchange().xchg_bytes(
                                "qwen4.serve.commit",
                                &(committed as u32).to_le_bytes(),
                            )?;
                        }
                        let t_s3 = t_s2.map(|t2| {
                            st.prof_sample_us += t2.elapsed().as_micros() as u64;
                            std::time::Instant::now()
                        });
                        rt.commit_verify(
                            hip,
                            &stream,
                            &ctx,
                            &mut launcher,
                            st.slot,
                            cur_pos,
                            &verify_in,
                            committed,
                        )?;
                        if let Some(t3) = t_s3 {
                            hip.sync_stream(&stream)?;
                            st.prof_commit_us += t3.elapsed().as_micros() as u64;
                        }

                        let mut req_done = false;
                        for step_i in 0..committed {
                            let tok = target_toks[step_i];
                            let lp = target_lps[step_i].clone();
                            st.generated.push(tok);
                            let stop = is_stop(tok, &st.params);
                            let done_reason = if stop {
                                Some(FinishReason::Stop)
                            } else if st.generated.len() >= st.max_tokens {
                                Some(FinishReason::Length)
                            } else {
                                None
                            };
                            let send = st.events.send(StepEvent {
                                request_id: st.id,
                                choice_index: 0,
                                step_index: (st.generated.len() - 1) as u32,
                                new_tokens: vec![tok],
                                finished: done_reason,
                                logprobs: lp.map(|l| vec![l]),
                                prompt_logprobs: None,
                                error: None,
                                cached_tokens: None,
                            });
                            if send.is_err() || done_reason.is_some() {
                                req_done = true;
                                break;
                            }
                            if step_i + 1 == committed {
                                st.pending_tok = Some(tok);
                            }
                        }
                        req_done
                    } else {
                        let flag = (u8::from(greedy) << 1) | (u8::from(seam) << 2);
                        let temp = if seam {
                            RowParams::resolve(&st.params, vocab_size).temperature
                        } else {
                            0.0
                        };
                        let _ = peer.exchange().xchg_bytes(
                            "qwen4.serve.cmd",
                            &encode_cmd(CMD_DECODE_STEP, st.slot, cur_pos, flag, temp, &[cur_tok]),
                        )?;
                        rt.forward_step(
                            hip,
                            &stream,
                            &ctx,
                            &mut launcher,
                            &mut peer,
                            st.slot,
                            &[cur_tok],
                            cur_pos,
                            true,
                            true,
                            true,
                            None,
                            None,
                        )?;
                        rt.slots[st.slot].gdn_naccept = 1;
                        let (mut tok, mut lp) = if greedy {
                            (rt.pick_greedy_rows(hip, &stream, &mut peer, 1)?[0], None)
                        } else if seam {
                            let (toks, lps) = sample_rows_seam(
                                hip,
                                &stream,
                                &ctx,
                                &mut launcher,
                                &mut peer,
                                &mut rt,
                                1,
                                vocab_size,
                                &st.params,
                                st.sample_seed,
                                &st.prompt,
                                &st.generated,
                                &[],
                                true,
                            )?;
                            (toks[0], lps[0].clone())
                        } else {
                            let logits = rt.download_logits_row(hip, &stream, &mut peer, 0)?;
                            sample_logits(
                                vocab_size,
                                logits,
                                &st.params,
                                st.sample_seed,
                                &st.prompt,
                                &st.generated,
                                st.generated.len() as u64,
                            )?
                        };
                        if let Some(prefix) = &st.params.forced_prefix {
                            prefix.step_for(&st.generated).apply(&mut tok, lp.as_mut());
                        }
                        st.generated.push(tok);
                        let stop = is_stop(tok, &st.params);
                        let done_reason = if stop {
                            Some(FinishReason::Stop)
                        } else if st.generated.len() >= st.max_tokens {
                            Some(FinishReason::Length)
                        } else {
                            st.pending_tok = Some(tok);
                            None
                        };
                        let send = st.events.send(StepEvent {
                            request_id: st.id,
                            choice_index: 0,
                            step_index: (st.generated.len() - 1) as u32,
                            new_tokens: vec![tok],
                            finished: done_reason,
                            logprobs: lp.map(|l| vec![l]),
                            prompt_logprobs: None,
                            error: None,
                            cached_tokens: None,
                        });
                        send.is_err() || done_reason.is_some()
                    }
                }
            };
            if finished {
                let st = active.remove(&id).unwrap();
                let total_s = st.started.elapsed().as_secs_f64().max(1e-6);
                let dec_toks = st.generated.len().saturating_sub(1);
                let dec_s = st
                    .decode_started
                    .map_or(total_s, |t| t.elapsed().as_secs_f64().max(1e-6));
                let al = if st.spec_steps > 0 {
                    st.spec_tokens as f64 / st.spec_steps as f64
                } else {
                    0.0
                };
                println!(
                    "qwen4-serve req={}: prompt={} cached={} gen={} ({:.1} tok/s dec, total={:.2}s, spec_steps={}, AL={:.2})",
                    st.id.0,
                    st.prompt.len(),
                    st.initial_cached,
                    st.generated.len(),
                    dec_toks as f64 / dec_s,
                    total_s,
                    st.spec_steps,
                    al,
                );
                if profile_steps && st.spec_steps > 0 {
                    let n = st.spec_steps as f64 * 1000.0;
                    println!(
                        "qwen4-profile req={}: propose={:.2}ms verify={:.2}ms sample={:.2}ms commit={:.2}ms (sum={:.2}ms/step)",
                        st.id.0,
                        st.prof_propose_us as f64 / n,
                        st.prof_verify_us as f64 / n,
                        st.prof_sample_us as f64 / n,
                        st.prof_commit_us as f64 / n,
                        (st.prof_propose_us + st.prof_verify_us + st.prof_sample_us + st.prof_commit_us) as f64 / n,
                    );
                }
                free_slots.push(st.slot);
                aborted
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&id);
                running.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }

    let _ = peer
        .exchange()
        .xchg_bytes("qwen4.serve.cmd", &encode_cmd(CMD_STOP, 0, 0, 0, 0.0, &[]));
    http.join()
        .map_err(|_| anyhow::anyhow!("HTTP thread panicked"))??;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_cmd_roundtrips_temp_flag_and_tokens() {
        let flag = (1u8 << 2) | (5u8 << 3);
        let frame = encode_cmd(CMD_SPEC_STEP, 1, 8192, flag, 0.95, &[42, 100, 999]);
        let (cmd, got_flag, slot, pos, temp, toks) = decode_cmd(&frame).expect("decode_cmd");
        assert_eq!(cmd, CMD_SPEC_STEP);
        assert_eq!(got_flag, flag);
        assert_eq!((got_flag >> 3) & 0x0f, 5);
        assert_eq!(slot, 1);
        assert_eq!(pos, 8192);
        assert!((temp - 0.95).abs() < 1e-6);
        assert_eq!(toks, vec![42, 100, 999]);
    }

    fn test_engine() -> (
        Qwen4Engine,
        std::sync::mpsc::Receiver<Job>,
        Arc<AtomicU64>,
        Arc<AtomicU64>,
        Arc<Mutex<BTreeMap<RequestId, bool>>>,
    ) {
        let (tx, rx) = std::sync::mpsc::channel();
        let running = Arc::new(AtomicU64::new(0));
        let waiting = Arc::new(AtomicU64::new(0));
        let aborted = Arc::new(Mutex::new(BTreeMap::new()));
        let info = ModelInfo {
            served_model_name: "qwen4-test".into(),
            aliases: vec![],
            max_model_len: 4096,
            root: "/tmp".into(),
            eos_token_ids: vec![1],
        };
        let eng = Qwen4Engine::new(
            tx,
            info,
            Arc::clone(&running),
            Arc::clone(&waiting),
            Arc::clone(&aborted),
            true,
            1024,
        );
        (eng, rx, running, waiting, aborted)
    }

    fn text_req() -> EngineRequest {
        EngineRequest {
            prompt_token_ids: vec![10, 11, 12],
            params: SamplingParams::default(),
        }
    }

    #[test]
    fn queued_cancellation_and_running_vs_waiting_accounting() {
        let (eng, rx, running, waiting, aborted) = test_engine();
        let mut pending = VecDeque::new();

        // Submit 3 requests: 1 active, 1 queued image-carrying job (cancelled before admission),
        // and 1 following text job.
        let sub1 = eng.submit(text_req()).expect("sub1");
        let mut img_job = rx.recv().unwrap();
        pending.push_back(img_job);
        let sub2 = eng.submit(text_req()).expect("sub2");
        img_job = rx.recv().unwrap();
        // Attach synthetic image metadata to represent a queued image job.
        img_job.images = Some((
            ImageBatch {
                grids: vec![[1, 2, 2]],
                pixel_values: vec![0.0f32; 16],
            },
            Qwen4ImgFacts {
                prompt_len: 3,
                spans: vec![[1, 1, 2, 2, 0]],
            },
        ));
        pending.push_back(img_job);
        let sub3 = eng.submit(text_req()).expect("sub3");
        pending.push_back(rx.recv().unwrap());

        // Before admission: all 3 are waiting, 0 running.
        let s = eng.stats();
        assert_eq!((s.num_requests_running, s.num_requests_waiting), (0, 3));

        // Admit first job into the single busy slot.
        let first = pop_next_admissible(&mut pending, false, &aborted, &waiting, &running)
            .expect("first admitted");
        assert_eq!(first.id, sub1.id);
        let s = eng.stats();
        assert_eq!((s.num_requests_running, s.num_requests_waiting), (1, 2));

        // Cancel the queued image job while slot 0 is busy.
        eng.abort(sub2.id);
        let retired = retire_aborted_pending(&mut pending, &aborted, &waiting);
        assert_eq!(retired, 1);
        let s = eng.stats();
        assert_eq!((s.num_requests_running, s.num_requests_waiting), (1, 1));
        assert!(!aborted.lock().unwrap().contains_key(&sub2.id));

        // When slot frees, the following text job is admitted with zero image jobs admitted.
        let next = pop_next_admissible(&mut pending, false, &aborted, &waiting, &running)
            .expect("third admitted");
        assert_eq!(next.id, sub3.id);
        assert!(next.images.is_none());
        let s = eng.stats();
        assert_eq!((s.num_requests_running, s.num_requests_waiting), (2, 0));

        // Complete both active jobs.
        running.fetch_sub(2, Ordering::AcqRel);
        let s = eng.stats();
        assert_eq!((s.num_requests_running, s.num_requests_waiting), (0, 0));
    }
}
