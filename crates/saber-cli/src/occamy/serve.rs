use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{ensure, Context};
use saber_exec::{LaunchCtx, Launcher, RankPeer};
use saber_hip::{HipThread, Stream};
use saber_serve::detok::ModelCodec;
use saber_serve::engine::{
    Engine, EngineError, EngineRequest, EngineStats, FinishReason, ModelInfo, RequestId,
    SampledLogprobs, StepEvent, Submission,
};
use saber_serve::sampler::{
    EntropyNoise, NoiseSource, PenaltyContext, RowParams, Sampler, SeededNoise,
};
use saber_serve::sampling::DefaultSampling;
use saber_serve::state::{
    ReasoningParserKind, ServerState, TemplateRenderer, ToolArguments, ToolParserKind,
};

use super::exec::{Collective, ExecArgs, Model, SpecSample};

#[derive(Debug)]
struct Job {
    id: RequestId,
    request: EngineRequest,
    events: tokio::sync::mpsc::UnboundedSender<StepEvent>,
}

#[derive(Debug)]
struct OccamyEngine {
    tx: std::sync::mpsc::Sender<Job>,
    model: ModelInfo,
    next_id: AtomicU64,
    running: Arc<AtomicU64>,
    aborted: Arc<Mutex<BTreeMap<RequestId, bool>>>,
}

impl OccamyEngine {
    fn new(
        tx: std::sync::mpsc::Sender<Job>,
        model: ModelInfo,
        running: Arc<AtomicU64>,
        aborted: Arc<Mutex<BTreeMap<RequestId, bool>>>,
    ) -> Self {
        Self {
            tx,
            model,
            next_id: AtomicU64::new(1),
            running,
            aborted,
        }
    }
}

impl Engine for OccamyEngine {
    fn submit(&self, request: EngineRequest) -> Result<Submission, EngineError> {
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
                message: "Occamy currently serves one choice per request (n=1)".into(),
            });
        }
        if request.params.prompt_logprobs.is_some() {
            return Err(EngineError::Unsupported {
                param: "prompt_logprobs",
                message: "Occamy does not yet expose prompt logprobs".into(),
            });
        }
        let id = RequestId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let (events, receiver) = tokio::sync::mpsc::unbounded_channel();
        self.aborted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id, false);
        self.running.fetch_add(1, Ordering::AcqRel);
        if self
            .tx
            .send(Job {
                id,
                request: request.clone(),
                events,
            })
            .is_err()
        {
            self.running.fetch_sub(1, Ordering::AcqRel);
            self.aborted
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&id);
            return Err(EngineError::ShuttingDown);
        }
        let stream = futures_util::stream::unfold(receiver, |mut receiver| async move {
            receiver.recv().await.map(|event| (event, receiver))
        });
        Ok(Submission {
            id,
            events: Box::pin(stream),
        })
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
            ..EngineStats::default()
        }
    }

    fn model(&self) -> &ModelInfo {
        &self.model
    }
}

struct Leader<'a, 'h> {
    hip: &'h HipThread,
    model: &'a mut Model,
    collective: &'a Collective,
    ctx: &'a LaunchCtx<'h>,
    launcher: &'a mut Launcher,
    stream: &'h Stream,
    peer: &'a RankPeer,
    step: u32,
    max_ctx: usize,
    eos_token_ids: Vec<u32>,
    running: Arc<AtomicU64>,
    aborted: Arc<Mutex<BTreeMap<RequestId, bool>>>,
}

#[derive(Debug, Clone, Default)]
struct PrefixCutMarkers {
    sys_head: Vec<u32>,
    msg_end: Vec<u32>,
}

const PREFIX_SYS_MIN_TOKENS: usize = 64;

/// Select boundary snapshot positions strictly in `(prefilled, prompt.len())` so Occamy's
/// prefix cache hits both across sessions (leading system+tools block) and across multi-turn
/// iterations (penultimate and last message ends, avoiding ephemeral trailing budget notes
/// and `<think>\n` generation suffixes). Falls back to `prompt.len() - 1` for raw non-chat prompts.
fn prefix_capture_points(
    prompt: &[u32],
    prefilled: usize,
    markers: &PrefixCutMarkers,
) -> Vec<usize> {
    if prompt.len() < 3 {
        return Vec::new();
    }
    let mut cuts = Vec::new();
    if !markers.msg_end.is_empty() && prompt.len() > markers.msg_end.len() {
        let pat = &markers.msg_end;
        let mut msg_ends = Vec::new();
        let mut i = 0usize;
        while i + pat.len() < prompt.len() {
            if prompt[i..i + pat.len()] == *pat {
                let end = i + pat.len();
                if end >= 2 {
                    msg_ends.push(end);
                }
                i = end;
            } else {
                i += 1;
            }
        }
        if !msg_ends.is_empty() {
            if !markers.sys_head.is_empty()
                && prompt.starts_with(&markers.sys_head)
                && msg_ends[0] >= PREFIX_SYS_MIN_TOKENS
            {
                cuts.push(msg_ends[0]);
            }
            if msg_ends.len() >= 2 {
                cuts.push(msg_ends[msg_ends.len() - 2]);
            }
            cuts.push(*msg_ends.last().unwrap());
        }
    }
    if cuts.is_empty() {
        cuts.push(prompt.len() - 1);
    }
    cuts.retain(|&c| c >= 2 && c > prefilled && c < prompt.len());
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

struct RequestState {
    id: RequestId,
    slot: usize,
    prompt: Vec<u32>,
    params: saber_serve::sampling::SamplingParams,
    events: tokio::sync::mpsc::UnboundedSender<StepEvent>,
    prefilled: usize,
    capture_cuts: Vec<usize>,
    next_cut: usize,
    cached_tokens: Option<u32>,
    generated: Vec<u32>,
    next: Option<u32>,
    logprobs: Option<SampledLogprobs>,
    max_tokens: usize,
}

impl RequestState {
    fn new(job: Job, slot: usize, max_ctx: usize) -> Self {
        let max_tokens = job
            .request
            .params
            .max_tokens
            .unwrap_or(max_ctx)
            .min(max_ctx.saturating_sub(job.request.prompt_token_ids.len()));
        Self {
            id: job.id,
            slot,
            prompt: job.request.prompt_token_ids,
            params: job.request.params,
            events: job.events,
            prefilled: 0,
            capture_cuts: Vec::new(),
            next_cut: 0,
            cached_tokens: None,
            generated: Vec::new(),
            next: None,
            logprobs: None,
            max_tokens,
        }
    }
}

const CMD_SEAM_PREFILL: u8 = 192;
const CMD_SEAM_DECODE: u8 = 193;
const CMD_READ_LOGITS: u8 = 194;
const CMD_SPEC_SEAM: u8 = 195;
const CMD_SPEC_SEAM_PEN: u8 = 196;

fn encode_seam_args(temp: f32, penalty_ids: &[u32]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(4 + penalty_ids.len() * 4);
    frame.extend_from_slice(&temp.to_le_bytes());
    for &id in penalty_ids {
        frame.extend_from_slice(&id.to_le_bytes());
    }
    frame
}

fn decode_seam_args(frame: &[u8]) -> anyhow::Result<(f32, Vec<u32>)> {
    ensure!(
        frame.len() >= 4 && (frame.len() - 4) % 4 == 0,
        "invalid seam args frame"
    );
    let temp = f32::from_le_bytes(frame[0..4].try_into().unwrap());
    let penalty_ids = frame[4..]
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    Ok((temp, penalty_ids))
}

impl Leader<'_, '_> {
    fn rpc(
        &mut self,
        slot: usize,
        flags: u8,
        tokens: &[u32],
        position: usize,
    ) -> anyhow::Result<()> {
        let mut frame = Vec::with_capacity(18 + tokens.len() * 4);
        frame.push(flags);
        frame.push(slot as u8);
        frame.extend_from_slice(&(position as u64).to_le_bytes());
        frame.extend_from_slice(&self.step.to_le_bytes());
        frame.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        for token in tokens {
            frame.extend_from_slice(&token.to_le_bytes());
        }
        self.peer
            .exchange()
            .xchg_bytes("occamy.serve.command", &frame)?;
        Ok(())
    }

    fn command(
        &mut self,
        slot: usize,
        flags: u8,
        tokens: &[u32],
        position: usize,
    ) -> anyhow::Result<Option<Vec<f32>>> {
        let decode = flags & 1 != 0;
        let with_head = flags & 2 != 0;
        let reset = flags & 4 != 0;
        self.rpc(slot, flags, tokens, position)?;
        if reset {
            self.model.reset_slot(self.hip, self.stream, slot)?;
            self.step += 1;
            return Ok(None);
        }
        self.model.forward_slot(
            self.hip,
            self.stream,
            self.ctx,
            self.launcher,
            self.collective,
            slot,
            tokens,
            position,
            decode,
            with_head,
        )?;
        let logits = if with_head {
            Some(
                self.model
                    .logits(self.hip, self.stream, self.peer, self.step)?,
            )
        } else {
            None
        };
        self.step += 1;
        Ok(logits)
    }

    fn forward_and_sample(
        &mut self,
        state: &RequestState,
        tokens: &[u32],
        position: usize,
        decode: bool,
    ) -> anyhow::Result<(u32, Option<SampledLogprobs>)> {
        let vocab_size = self.model.config.vocab_size as usize;
        let row_params = RowParams::resolve(&state.params, vocab_size);
        // Fast path 1: pure greedy without penalties or logprobs -> 6-byte pick().
        if row_params.is_greedy() && row_params.no_penalties() && row_params.logprobs.is_none() {
            let flags = u8::from(decode) | 2 | 32;
            self.rpc(state.slot, flags, tokens, position)?;
            self.model.forward_slot(
                self.hip,
                self.stream,
                self.ctx,
                self.launcher,
                self.collective,
                state.slot,
                tokens,
                position,
                decode,
                true,
            )?;
            let token = self
                .model
                .pick(self.hip, self.stream, self.peer, self.step)?;
            self.step += 1;
            return Ok((token, None));
        }

        let context = PenaltyContext {
            prompt: &state.prompt,
            output: &state.generated,
        };
        let penalty_ids = row_params.penalty_ids(&context);
        // Fast path 2: device-row top-64 seam (~520 B D2H + TCP), with dense fallback on the
        // already-computed `head_logits` buffer if K is too narrow for the row's truncation.
        if penalty_ids.len() <= self.model.seam_penalty_max() {
            let flags = if decode {
                CMD_SEAM_DECODE
            } else {
                CMD_SEAM_PREFILL
            };
            let temp = if row_params.is_greedy() {
                0.0
            } else {
                row_params.temperature
            };
            self.rpc(state.slot, flags, tokens, position)?;
            let seam_args = encode_seam_args(temp, &penalty_ids);
            self.peer
                .exchange()
                .xchg_bytes("occamy.serve.seam_args", &seam_args)?;
            self.model.forward_slot(
                self.hip,
                self.stream,
                self.ctx,
                self.launcher,
                self.collective,
                state.slot,
                tokens,
                position,
                decode,
                true,
            )?;
            let device_row = self
                .model
                .sample_seam(
                    self.hip,
                    self.stream,
                    self.ctx,
                    self.launcher,
                    self.peer,
                    self.step,
                    temp,
                    &penalty_ids,
                )?
                .context("rank 0 expected merged DeviceRow")?;
            self.step += 1;
            let mut noise: Box<dyn NoiseSource> = match state.params.seed {
                Some(seed) => Box::new(SeededNoise::new(seed, state.generated.len() as u64, 0)),
                None => Box::new(EntropyNoise::new()),
            };
            if let Ok(sampled) = Sampler::new().sample(
                &device_row,
                &row_params,
                &context,
                noise.as_mut(),
            ) {
                return Ok((sampled.token_id, sampled.logprobs));
            }
            // Rare fallback: read the already-computed dense `head_logits` without re-running the
            // forward pass.
            self.rpc(state.slot, CMD_READ_LOGITS, &[], position)?;
            let logits = self
                .model
                .logits(self.hip, self.stream, self.peer, self.step)?;
            self.step += 1;
            return self.sample(logits, &state.params, &state.prompt, &state.generated);
        }

        // Oversized penalty list (> device_row_penalty_max): dense logits directly.
        let flags = u8::from(decode) | 2;
        let logits = self
            .command(state.slot, flags, tokens, position)?
            .context("forward_and_sample produced no logits")?;
        self.sample(logits, &state.params, &state.prompt, &state.generated)
    }

    fn mtp_prefill(
        &mut self,
        slot: usize,
        shifted_tokens: &[u32],
        position: usize,
        make_drafts: bool,
    ) -> anyhow::Result<()> {
        let flags = 16 | if make_drafts { 32 } else { 0 };
        self.rpc(slot, flags, shifted_tokens, position)?;
        self.model.mtp_prefill_chunk(
            self.hip,
            self.stream,
            self.ctx,
            self.launcher,
            self.collective,
            self.peer,
            slot,
            shifted_tokens,
            position,
            make_drafts,
            self.step,
        )?;
        self.step += 1;
        Ok(())
    }

    fn speculative(
        &mut self,
        state: &RequestState,
    ) -> anyhow::Result<Vec<super::exec::SpeculativeToken>> {
        let next = state.next.context("decode has no input token")?;
        let position = state.prompt.len() + state.generated.len() - 1;
        let vocab_size = self.model.config.vocab_size as usize;
        let row_params = RowParams::resolve(&state.params, vocab_size);
        let sample_target =
            !row_params.is_greedy() || !row_params.no_penalties() || row_params.logprobs.is_some();
        let output_position = state.generated.len();

        if !sample_target {
            self.rpc(state.slot, 8, &[next], position)?;
            let committed = self.model.speculative_round(
                self.hip,
                self.stream,
                self.ctx,
                self.launcher,
                self.collective,
                self.peer,
                state.slot,
                next,
                position,
                self.step * 256,
                SpecSample::Greedy,
            )?;
            self.step += 1;
            return Ok(committed);
        }

        let base_context = PenaltyContext {
            prompt: &state.prompt,
            output: &state.generated,
        };
        let base_penalties = row_params.penalty_ids(&base_context);
        let apply_penalties = !row_params.no_penalties();
        let can_seam = !row_params.is_greedy()
            && base_penalties.len() + self.model.spec_depth <= self.model.seam_penalty_max();

        let mut decide_dense = |row: usize, drafts: &[u32], logits: Vec<f32>| {
            let history = if !apply_penalties {
                None
            } else {
                let mut history = Vec::with_capacity(output_position + row);
                history.extend_from_slice(&state.generated);
                history.extend_from_slice(&drafts[..row]);
                Some(history)
            };
            let output = history.as_deref().unwrap_or(&state.generated);
            let (token, logprobs) = Self::sample_at(
                vocab_size,
                logits,
                &state.params,
                &state.prompt,
                output,
                (output_position + row) as u64,
            )?;
            Ok(super::exec::SpeculativeToken { token, logprobs })
        };

        if can_seam {
            let temp = row_params.temperature;
            let flags = if apply_penalties {
                CMD_SPEC_SEAM_PEN
            } else {
                CMD_SPEC_SEAM
            };
            self.rpc(state.slot, flags, &[next], position)?;
            let seam_args = encode_seam_args(temp, &base_penalties);
            self.peer
                .exchange()
                .xchg_bytes("occamy.serve.seam_args", &seam_args)?;
            let mut decide_seam =
                |row: usize, drafts: &[u32], device_row: &saber_serve::sampler::DeviceRow| {
                    let history = if !apply_penalties {
                        None
                    } else {
                        let mut history = Vec::with_capacity(output_position + row);
                        history.extend_from_slice(&state.generated);
                        history.extend_from_slice(&drafts[..row]);
                        Some(history)
                    };
                    let output = history.as_deref().unwrap_or(&state.generated);
                    let context = PenaltyContext {
                        prompt: &state.prompt,
                        output,
                    };
                    let mut noise: Box<dyn NoiseSource> = match state.params.seed {
                        Some(seed) => {
                            Box::new(SeededNoise::new(seed, (output_position + row) as u64, 0))
                        }
                        None => Box::new(EntropyNoise::new()),
                    };
                    match Sampler::new().sample(device_row, &row_params, &context, noise.as_mut()) {
                        Ok(sampled) => Ok(Some(super::exec::SpeculativeToken {
                            token: sampled.token_id,
                            logprobs: sampled.logprobs,
                        })),
                        Err(_) => Ok(None),
                    }
                };
            let committed = self.model.speculative_round(
                self.hip,
                self.stream,
                self.ctx,
                self.launcher,
                self.collective,
                self.peer,
                state.slot,
                next,
                position,
                self.step * 256,
                SpecSample::Seam {
                    temp,
                    base_penalties,
                    apply_penalties,
                    decide_seam: &mut decide_seam,
                    decide_dense: &mut decide_dense,
                },
            )?;
            self.step += 1;
            return Ok(committed);
        }

        self.rpc(state.slot, 8 | 32, &[next], position)?;
        let committed = self.model.speculative_round(
            self.hip,
            self.stream,
            self.ctx,
            self.launcher,
            self.collective,
            self.peer,
            state.slot,
            next,
            position,
            self.step * 256,
            SpecSample::Dense(&mut decide_dense),
        )?;
        self.step += 1;
        Ok(committed)
    }

    fn restore_prefix(
        &mut self,
        slot: usize,
        prompt: &[u32],
        use_mtp: bool,
    ) -> anyhow::Result<usize> {
        self.rpc(slot, 128 | if use_mtp { 32 } else { 0 }, prompt, 0)?;
        let prefix = self
            .model
            .restore_prefix(self.hip, self.stream, slot, prompt, use_mtp)?;
        self.step += 1;
        Ok(prefix)
    }

    fn capture_prefix(
        &mut self,
        slot: usize,
        prompt: &[u32],
        next_token: Option<u32>,
        mtp_ready: bool,
    ) -> anyhow::Result<()> {
        let pos = next_token.map_or(0, |token| token as usize);
        self.rpc(slot, 64 | if mtp_ready { 32 } else { 0 }, prompt, pos)?;
        self.model
            .capture_prefix(self.hip, self.stream, slot, prompt, next_token, mtp_ready)?;
        self.step += 1;
        Ok(())
    }

    fn use_mtp(&self, params: &saber_serve::sampling::SamplingParams) -> bool {
        self.model.mtp && params.forced_prefix.is_none()
    }

    fn sample_at(
        vocab_size: usize,
        mut logits: Vec<f32>,
        params: &saber_serve::sampling::SamplingParams,
        prompt: &[u32],
        output: &[u32],
        output_position: u64,
    ) -> anyhow::Result<(u32, Option<SampledLogprobs>)> {
        let row = RowParams::resolve(params, vocab_size);
        let context = PenaltyContext { prompt, output };
        let mut noise: Box<dyn NoiseSource> = match params.seed {
            Some(seed) => Box::new(SeededNoise::new(seed, output_position, 0)),
            None => Box::new(EntropyNoise::new()),
        };
        let sampled = Sampler::new()
            .sample_dense(&mut logits, &row, &context, noise.as_mut())
            .map_err(|error| anyhow::anyhow!(error))?;
        Ok((sampled.token_id, sampled.logprobs))
    }

    fn sample(
        &self,
        logits: Vec<f32>,
        params: &saber_serve::sampling::SamplingParams,
        prompt: &[u32],
        output: &[u32],
    ) -> anyhow::Result<(u32, Option<SampledLogprobs>)> {
        Self::sample_at(
            self.model.config.vocab_size as usize,
            logits,
            params,
            prompt,
            output,
            output.len() as u64,
        )
    }

    fn aborted(&self, id: RequestId) -> bool {
        self.aborted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&id)
            .copied()
            .unwrap_or(false)
    }

    fn emit(&self, state: &mut RequestState, aborted: bool) -> anyhow::Result<bool> {
        let stop = state.next.is_some_and(|token| {
            (!state.params.ignore_eos && self.eos_token_ids.contains(&token))
                || state.params.stop_token_ids.contains(&token)
        });
        let new_tokens = state.next.into_iter().collect();
        let finished = if aborted {
            Some(FinishReason::Abort)
        } else if stop {
            Some(FinishReason::Stop)
        } else if state.generated.len() >= state.max_tokens {
            Some(FinishReason::Length)
        } else {
            None
        };
        let send = state.events.send(StepEvent {
            request_id: state.id,
            choice_index: 0,
            step_index: state.generated.len().saturating_sub(1) as u32,
            new_tokens,
            finished,
            logprobs: state.logprobs.clone().map(|logprobs| vec![logprobs]),
            prompt_logprobs: None,
            error: None,
            cached_tokens: state.cached_tokens.take(),
        });
        Ok(send.is_err() || finished.is_some())
    }

    fn advance(&mut self, state: &mut RequestState) -> anyhow::Result<bool> {
        let aborted = self.aborted(state.id);
        if !aborted && state.prefilled < state.prompt.len() {
            let start = state.prefilled;
            let mut end = (start + self.model.max_rows).min(state.prompt.len());
            if let Some(&cut) = state.capture_cuts.get(state.next_cut) {
                if cut > start && cut < end {
                    end = cut;
                }
            }
            if end == state.prompt.len() && end - start > 1 {
                end -= 1;
            }
            let last = end == state.prompt.len();
            if last && state.max_tokens > 0 {
                let (token, logprobs) =
                    self.forward_and_sample(state, &state.prompt[start..end], start, false)?;
                state.prefilled = end;
                let (mut token, mut logprobs) = (token, logprobs);
                if let Some(prefix) = &state.params.forced_prefix {
                    prefix
                        .step_for(&state.generated)
                        .apply(&mut token, logprobs.as_mut());
                }
                state.next = Some(token);
                state.logprobs = logprobs;
                state.generated.push(token);
            } else {
                self.command(state.slot, 0, &state.prompt[start..end], start)?;
                state.prefilled = end;
            }
            if self.use_mtp(&state.params) && (!last || state.next.is_some()) {
                let mut shifted = state.prompt[start + 1..end].to_vec();
                shifted.push(if last {
                    state.next.unwrap()
                } else {
                    state.prompt[end]
                });
                self.mtp_prefill(state.slot, &shifted, start, last)?;
            }
            if !last {
                if state.capture_cuts.get(state.next_cut) == Some(&end) {
                    let mtp_ready = self.use_mtp(&state.params);
                    let next_token = mtp_ready.then_some(state.prompt[end]);
                    self.capture_prefix(state.slot, &state.prompt[..end], next_token, mtp_ready)?;
                    state.next_cut += 1;
                }
                return Ok(false);
            }
        }
        if self.emit(state, aborted)? {
            return Ok(true);
        }
        let token = state.next.context("decode has no input token")?;
        let position = state.prompt.len() + state.generated.len() - 1;
        if self.use_mtp(&state.params) && position + 2 * self.model.spec_depth <= self.max_ctx {
            let committed = self.speculative(state)?;
            let pending = committed.len() - 1;
            for (index, decision) in committed.into_iter().enumerate() {
                state.next = Some(decision.token);
                state.logprobs = decision.logprobs;
                state.generated.push(decision.token);
                if index < pending && self.emit(state, aborted)? {
                    return Ok(true);
                }
            }
        } else {
            let (token, logprobs) = self.forward_and_sample(state, &[token], position, true)?;
            let (mut token, mut logprobs) = (token, logprobs);
            if let Some(prefix) = &state.params.forced_prefix {
                prefix
                    .step_for(&state.generated)
                    .apply(&mut token, logprobs.as_mut());
            }
            state.next = Some(token);
            state.logprobs = logprobs;
            state.generated.push(token);
        }
        Ok(false)
    }
}

fn follower(
    hip: &HipThread,
    model: &mut Model,
    collective: &Collective,
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    stream: &Stream,
    peer: &RankPeer,
) -> anyhow::Result<()> {
    loop {
        let frame = peer.exchange().xchg_bytes("occamy.serve.command", &[])?;
        if frame.is_empty() {
            return Ok(());
        }
        ensure!(
            frame.len() >= 18 && (frame.len() - 18) % 4 == 0,
            "invalid serve command"
        );
        let flags = frame[0];
        let slot = frame[1] as usize;
        let position = u64::from_le_bytes(frame[2..10].try_into().unwrap()) as usize;
        let step = u32::from_le_bytes(frame[10..14].try_into().unwrap());
        let count = u32::from_le_bytes(frame[14..18].try_into().unwrap()) as usize;
        ensure!(frame.len() == 18 + count * 4, "serve command token count");
        let tokens: Vec<u32> = frame[18..]
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        if flags == CMD_READ_LOGITS {
            model.logits(hip, stream, peer, step)?;
            continue;
        }
        if flags == CMD_SEAM_PREFILL || flags == CMD_SEAM_DECODE {
            let seam_frame = peer.exchange().xchg_bytes("occamy.serve.seam_args", &[])?;
            let (temp, penalty_ids) = decode_seam_args(&seam_frame)?;
            model.forward_slot(
                hip,
                stream,
                ctx,
                launcher,
                collective,
                slot,
                &tokens,
                position,
                flags == CMD_SEAM_DECODE,
                true,
            )?;
            model.sample_seam(
                hip,
                stream,
                ctx,
                launcher,
                peer,
                step,
                temp,
                &penalty_ids,
            )?;
            continue;
        }
        if flags == CMD_SPEC_SEAM || flags == CMD_SPEC_SEAM_PEN {
            ensure!(
                tokens.len() == 1,
                "speculative seam command needs one root token"
            );
            let seam_frame = peer.exchange().xchg_bytes("occamy.serve.seam_args", &[])?;
            let (temp, base_penalties) = decode_seam_args(&seam_frame)?;
            let mut decide_seam =
                |_: usize, _: &[u32], _: &saber_serve::sampler::DeviceRow| {
                    unreachable!("rank 1 waits for rank 0's seam decision")
                };
            let mut decide_dense = |_: usize, _: &[u32], _: Vec<f32>| {
                unreachable!("rank 1 waits for rank 0's dense decision")
            };
            model.speculative_round(
                hip,
                stream,
                ctx,
                launcher,
                collective,
                peer,
                slot,
                tokens[0],
                position,
                step * 256,
                SpecSample::Seam {
                    temp,
                    base_penalties,
                    apply_penalties: flags == CMD_SPEC_SEAM_PEN,
                    decide_seam: &mut decide_seam,
                    decide_dense: &mut decide_dense,
                },
            )?;
            continue;
        }
        if flags & 4 != 0 {
            model.reset_slot(hip, stream, slot)?;
            continue;
        }
        if flags & 128 != 0 {
            model.restore_prefix(hip, stream, slot, &tokens, flags & 32 != 0)?;
            continue;
        }
        if flags & 64 != 0 {
            let mtp_ready = flags & 32 != 0;
            let next_token = mtp_ready.then_some(position as u32);
            model.capture_prefix(hip, stream, slot, &tokens, next_token, mtp_ready)?;
            continue;
        }
        if flags & 16 != 0 {
            model.mtp_prefill_chunk(
                hip,
                stream,
                ctx,
                launcher,
                collective,
                peer,
                slot,
                &tokens,
                position,
                flags & 32 != 0,
                step,
            )?;
            continue;
        }
        if flags & 8 != 0 {
            ensure!(
                tokens.len() == 1,
                "speculative command needs one root token"
            );
            let mut decide = |_: usize, _: &[u32], _: Vec<f32>| {
                unreachable!("rank 1 waits for rank 0's target decision")
            };
            let sample = if flags & 32 != 0 {
                SpecSample::Dense(&mut decide)
            } else {
                SpecSample::Greedy
            };
            model.speculative_round(
                hip,
                stream,
                ctx,
                launcher,
                collective,
                peer,
                slot,
                tokens[0],
                position,
                step * 256,
                sample,
            )?;
            continue;
        }
        model.forward_slot(
            hip,
            stream,
            ctx,
            launcher,
            collective,
            slot,
            &tokens,
            position,
            flags & 1 != 0,
            flags & 2 != 0,
        )?;
        if flags & 2 != 0 {
            if flags & 32 != 0 {
                model.pick(hip, stream, peer, step)?;
            } else {
                model.logits(hip, stream, peer, step)?;
            }
        }
    }
}

fn spawn_http(
    host: String,
    port: u16,
    state: Arc<ServerState>,
) -> anyhow::Result<std::thread::JoinHandle<anyhow::Result<()>>> {
    std::thread::Builder::new()
        .name("occamy-http".into())
        .spawn(move || {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .context("building the tokio runtime")?;
            runtime.block_on(async move {
                let addr = format!("{host}:{port}");
                let listener = tokio::net::TcpListener::bind(&addr)
                    .await
                    .with_context(|| format!("binding {addr}"))?;
                println!(
                    "occamy listening http://{}/v1 (SIGINT to stop)",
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
        .context("spawning the HTTP thread")
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    hip: &HipThread,
    model: &mut Model,
    collective: &Collective,
    ctx: &LaunchCtx<'_>,
    launcher: &mut Launcher,
    stream: &Stream,
    peer: &RankPeer,
    args: &ExecArgs,
) -> anyhow::Result<()> {
    let port = args.serve.context("serve port")?;
    if args.rank != 0 {
        return follower(hip, model, collective, ctx, launcher, stream, peer);
    }
    let tokenizer = Arc::new(
        saber_model::Tokenizer::from_model_dir(&args.checkpoint)
            .map_err(|error| anyhow::anyhow!(error))?,
    );
    let renderer = Arc::new(
        TemplateRenderer::from_file(chat_template(
            &args.checkpoint,
            args.chat_template.as_deref(),
        ))
        .map_err(|error| anyhow::anyhow!(error))?,
    );
    // config.json names <|endoftext|>; chat generation actually ends with the tokenizer's <|im_end|>.
    let im_end = tokenizer
        .token_to_id("<|im_end|>")
        .context("Occamy tokenizer is missing <|im_end|>")?;
    let prefix_markers = PrefixCutMarkers {
        sys_head: tokenizer.encode("<|im_start|>system\n").unwrap_or_default(),
        msg_end: tokenizer.encode("<|im_end|>\n").unwrap_or_default(),
    };
    let eos_token_ids = vec![model.config.eos_token_id, im_end];
    let (tx, rx) = std::sync::mpsc::channel::<Job>();
    let running = Arc::new(AtomicU64::new(0));
    let aborted = Arc::new(Mutex::new(BTreeMap::new()));
    let info = ModelInfo {
        served_model_name: args.served_name.clone(),
        aliases: vec!["occamy".into()],
        max_model_len: args.max_ctx as usize,
        root: args.checkpoint.display().to_string(),
        eos_token_ids: eos_token_ids.clone(),
    };
    let engine = Arc::new(OccamyEngine::new(
        tx.clone(),
        info,
        Arc::clone(&running),
        Arc::clone(&aborted),
    ));
    let state = ServerState::builder(engine, Arc::new(ModelCodec::new(tokenizer)), renderer)
        .reasoning_parser(ReasoningParserKind::Qwen3)
        .tool_parser(ToolParserKind::Qwen3Coder)
        .enable_auto_tool_choice(true)
        // OpenAI history carries tool arguments as a JSON string; Occamy's template iterates an object.
        .tool_arguments(ToolArguments::ObjectsStrict)
        .default_sampling(DefaultSampling {
            temperature: 0.0,
            ..DefaultSampling::STOCK
        })
        .vocab_size(model.config.vocab_size as usize)
        .build();
    let http = spawn_http(args.host.clone(), port, state)?;
    drop(tx);
    let mut leader = Leader {
        hip,
        model,
        collective,
        ctx,
        launcher,
        stream,
        peer,
        step: 0,
        max_ctx: args.max_ctx as usize,
        eos_token_ids,
        running,
        aborted,
    };
    let mut active = std::collections::BTreeMap::<RequestId, RequestState>::new();
    let mut pending = std::collections::VecDeque::<Job>::new();
    let mut free_slots: Vec<usize> = (0..args.max_requests).rev().collect();
    let mut closed = false;
    loop {
        while !closed {
            match rx.try_recv() {
                Ok(job) => pending.push_back(job),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => closed = true,
            }
        }
        while !free_slots.is_empty() && !pending.is_empty() {
            let job = pending.pop_front().unwrap();
            let slot = free_slots.pop().unwrap();
            let use_mtp = leader.use_mtp(&job.request.params);
            let prefilled = leader.restore_prefix(slot, &job.request.prompt_token_ids, use_mtp)?;
            if prefilled == 0 {
                leader.command(slot, 4, &[], 0)?;
            }
            let id = job.id;
            let mut state = RequestState::new(job, slot, leader.max_ctx);
            state.prefilled = prefilled;
            if leader.model.prefix_cache_enabled {
                state.capture_cuts =
                    prefix_capture_points(&state.prompt, prefilled, &prefix_markers);
            }
            state.cached_tokens = leader
                .model
                .prefix_cache_enabled
                .then_some(prefilled as u32);
            active.insert(id, state);
        }
        if active.is_empty() {
            if closed {
                break;
            }
            match rx.recv() {
                Ok(job) => pending.push_back(job),
                Err(_) => closed = true,
            }
            continue;
        }
        let ids: Vec<RequestId> = active.keys().copied().collect();
        for id in ids {
            let finished = {
                let state = active.get_mut(&id).unwrap();
                leader.advance(state)?
            };
            if finished {
                let state = active.remove(&id).unwrap();
                free_slots.push(state.slot);
                leader
                    .aborted
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&id);
                leader.running.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }
    peer.exchange().xchg_bytes("occamy.serve.command", &[])?;
    http.join()
        .map_err(|_| anyhow::anyhow!("HTTP thread panicked"))??;
    Ok(())
}

fn chat_template(checkpoint: &Path, override_path: Option<&Path>) -> std::path::PathBuf {
    override_path.map_or_else(
        || checkpoint.join("chat_template.jinja"),
        Path::to_path_buf,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_first_sampling_reuses_ordinary_positions_histories_and_logprobs() {
        let params = saber_serve::sampling::SamplingParams {
            temperature: 0.73,
            top_p: 0.95,
            top_k: 4,
            min_p: 0.01,
            seed: Some(91),
            logprobs: Some(3),
            presence_penalty: 0.2,
            frequency_penalty: 0.3,
            repetition_penalty: 1.1,
            ..saber_serve::sampling::SamplingParams::default()
        };
        let prompt = [1, 2, 1];
        let mut ordinary = vec![4];
        let mut rows = Vec::new();
        for row in 0..5 {
            let logits = (0..8)
                .map(|token| ((token * 7 + row * 3) % 11) as f32 * 0.37 - 2.0)
                .collect::<Vec<f32>>();
            let position = ordinary.len();
            let (token, logprobs) = Leader::sample_at(
                8,
                logits.clone(),
                &params,
                &prompt,
                &ordinary,
                position as u64,
            )
            .unwrap();
            ordinary.push(token);
            rows.push((logits, token, logprobs));
        }

        let drafts: Vec<u32> = rows.iter().take(3).map(|row| row.1).collect();
        for row in 0..=drafts.len() {
            let mut history = vec![ordinary[0]];
            history.extend_from_slice(&drafts[..row]);
            let (token, logprobs) = Leader::sample_at(
                8,
                rows[row].0.clone(),
                &params,
                &prompt,
                &history,
                (row + 1) as u64,
            )
            .unwrap();
            assert_eq!(token, rows[row].1);
            assert_eq!(logprobs, rows[row].2);
        }

        let rejected = [drafts[0], (drafts[1] + 1) % 8];
        let history = [ordinary[0], rejected[0]];
        let (token, logprobs) =
            Leader::sample_at(8, rows[1].0.clone(), &params, &prompt, &history, 2).unwrap();
        assert_eq!(token, ordinary[2]);
        assert_eq!(logprobs, rows[1].2);
        assert_ne!(token, rejected[1]);
    }

    #[test]
    fn seam_args_frame_round_trips_and_chat_template_override_wins() {
        let frame = encode_seam_args(0.75, &[10, 42, 248_000]);
        let (temp, ids) = decode_seam_args(&frame).unwrap();
        assert!((temp - 0.75).abs() < 1e-6);
        assert_eq!(ids, vec![10, 42, 248_000]);

        let ckpt = Path::new("/models/occamy");
        assert_eq!(
            chat_template(ckpt, None),
            Path::new("/models/occamy/chat_template.jinja")
        );
        let custom = Path::new("/tmp/custom.jinja");
        assert_eq!(chat_template(ckpt, Some(custom)), custom);
    }

    #[test]
    fn prefix_capture_points_cut_system_penultimate_and_last_messages() {
        const IM_START: u32 = 248_045;
        const IM_END: u32 = 248_046;
        const SYS: u32 = 8_678;
        const USER: u32 = 882;
        const ASST: u32 = 74_455;
        const NL: u32 = 198;
        const THINK: u32 = 248_068;

        let markers = PrefixCutMarkers {
            sys_head: vec![IM_START, SYS, NL],
            msg_end: vec![IM_END, NL],
        };

        // Turn 1: [system(70 tok)] [datetime] [user] [ephemeral budget] [asst+think]
        let mut t1 = vec![IM_START, SYS, NL];
        t1.extend(std::iter::repeat_n(10u32, 70));
        t1.extend([IM_END, NL]);
        let sys_end = t1.len();

        t1.extend([IM_START, USER, NL, 20, 21, IM_END, NL]); // datetime
        t1.extend([IM_START, USER, NL, 30, 31, 32, IM_END, NL]); // user query
        let user_end = t1.len();

        t1.extend([IM_START, USER, NL, 40, 41, IM_END, NL]); // ephemeral budget 1/25
        let budget_end = t1.len();

        t1.extend([IM_START, ASST, NL, THINK, NL]); // generation prompt

        assert_eq!(
            prefix_capture_points(&t1, 0, &markers),
            vec![sys_end, user_end, budget_end]
        );
        // Every cut's lookahead token is IM_START so MTP lookahead matches across turns!
        assert_eq!(t1[sys_end], IM_START);
        assert_eq!(t1[user_end], IM_START);
        assert_eq!(t1[budget_end], IM_START);

        // Turn 2: restores at user_end, appends [asst(tool)] [tool_res] [budget 2/25] [asst+think]
        let mut t2 = t1[..user_end].to_vec();
        t2.extend([IM_START, ASST, NL, 50, 51, IM_END, NL]);
        t2.extend([IM_START, USER, NL, 60, 61, 62, IM_END, NL]);
        let tool_end = t2.len();
        t2.extend([IM_START, USER, NL, 40, 42, IM_END, NL]);
        let budget2_end = t2.len();
        t2.extend([IM_START, ASST, NL, THINK, NL]);

        assert!(t2.starts_with(&t1[..user_end]));
        assert_eq!(t2[user_end], t1[user_end]); // IM_START matches for MTP
        assert_eq!(
            prefix_capture_points(&t2, user_end, &markers),
            vec![tool_end, budget2_end]
        );

        // Raw non-chat prompt without <|im_end|>\n falls back to len - 1
        let raw = vec![1, 2, 3, 4, 5, 6];
        assert_eq!(prefix_capture_points(&raw, 0, &markers), vec![5]);
        assert_eq!(prefix_capture_points(&raw, 5, &markers), Vec::<usize>::new());
    }
}
