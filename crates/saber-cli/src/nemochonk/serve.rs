use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use anyhow::Context;
use saber_model::nemochonk::{special, TekkenBpe};
use saber_serve::engine::{
    Engine, EngineError, EngineRequest, EngineStats, FinishReason, ModelInfo, RequestId,
    SampledLogprobs, StepEvent, Submission,
};
use saber_serve::nemochonk::{NemoChonkRenderer, TekkenCodec};
use saber_serve::sampling::DefaultSampling;
use saber_serve::state::{ReasoningParserKind, ToolParserKind};

use super::exec::{GenerateRequest, GenerationFinish, SamplingSpec};

#[derive(Debug, Default)]
struct Counters {
    running: u64,
    // Only live IDs may be aborted. Late disconnects must not accumulate.
    active: BTreeMap<u64, bool>,
    stopping: bool,
    steps: saber_serve::hist::StepHistograms,
    spec_drafts: u64,
    spec_draft_tokens: u64,
    spec_accepted_tokens: u64,
    spec_accepted_per_pos: Vec<u64>,
}

#[derive(Debug)]
pub struct HostJob {
    pub request: GenerateRequest,
    pub events: tokio::sync::mpsc::UnboundedSender<StepEvent>,
    counters: Arc<Mutex<Counters>>,
    submitted: Instant,
    last_step: Mutex<Instant>,
}

impl HostJob {
    pub fn begin(&self) {
        let mut counters = self.counters.lock().unwrap();
        counters.running += 1;
        counters.steps.record_queue_us(&[self
            .submitted
            .elapsed()
            .as_micros()
            .min(u128::from(u32::MAX)) as u32]);
        *self.last_step.lock().unwrap() = Instant::now();
    }

    pub fn is_aborted(&self) -> bool {
        let c = self.counters.lock().unwrap();
        c.stopping || self.events.is_closed() || c.active.get(&self.request.id) != Some(&false)
    }

    pub fn emit(
        &self,
        tokens: &[u32],
        logprobs: &[SampledLogprobs],
        step_index: u32,
        finish: Option<GenerationFinish>,
        cached: usize,
    ) -> bool {
        let aborted = self.is_aborted();
        let finish = if aborted {
            Some(FinishReason::Abort)
        } else {
            finish.map(|reason| match reason {
                GenerationFinish::Stop => FinishReason::Stop,
                GenerationFinish::Length => FinishReason::Length,
                GenerationFinish::Abort => FinishReason::Abort,
            })
        };
        let mut last = self.last_step.lock().unwrap();
        let elapsed = last.elapsed();
        *last = Instant::now();
        drop(last);
        self.counters
            .lock()
            .unwrap()
            .steps
            .record_step_ms(elapsed.as_secs_f64() * 1e3, step_index == 0);
        let event = StepEvent {
            request_id: RequestId(self.request.id),
            choice_index: 0,
            step_index,
            new_tokens: if aborted { Vec::new() } else { tokens.to_vec() },
            finished: finish,
            logprobs: (!aborted && !logprobs.is_empty()).then(|| logprobs.to_vec()),
            prompt_logprobs: None,
            error: None,
            cached_tokens: (step_index == 0).then_some(cached as u32),
        };
        let sent = self.events.send(event).is_ok();
        !aborted && sent
    }

    pub fn record_spec_round(&self, drafted: usize, accepted: usize) {
        let mut c = self.counters.lock().unwrap();
        c.spec_drafts += 1;
        c.spec_draft_tokens += drafted as u64;
        c.spec_accepted_tokens += accepted as u64;
        if c.spec_accepted_per_pos.len() < drafted {
            c.spec_accepted_per_pos.resize(drafted, 0);
        }
        for i in 0..accepted.min(drafted) {
            c.spec_accepted_per_pos[i] += 1;
        }
    }

    pub fn complete(&self) {
        let mut counters = self.counters.lock().unwrap();
        counters.running -= 1;
        counters.active.remove(&self.request.id);
    }

    pub fn cancel_before_start(&self) {
        self.emit(&[], &[], 0, Some(GenerationFinish::Abort), 0);
        self.counters
            .lock()
            .unwrap()
            .active
            .remove(&self.request.id);
    }

    // Close admission under the same lock used by try_send before draining
    // the queue. No accepted HTTP stream should disappear without a reason.
    pub fn fail_group(&self, step_index: u32, jobs: &mpsc::Receiver<HostJob>) {
        self.counters.lock().unwrap().stopping = true;
        self.send_error(step_index);
        self.complete();
        while let Ok(queued) = jobs.try_recv() {
            queued.send_error(0);
            self.counters
                .lock()
                .unwrap()
                .active
                .remove(&queued.request.id);
        }
    }

    fn send_error(&self, step_index: u32) {
        let _ = self.events.send(StepEvent {
            request_id: RequestId(self.request.id),
            choice_index: 0,
            step_index,
            new_tokens: Vec::new(),
            finished: Some(FinishReason::Abort),
            logprobs: None,
            prompt_logprobs: None,
            error: Some("NemoChonk generation failed. Check the engine log.".into()),
            cached_tokens: None,
        });
    }
}

#[derive(Debug)]
struct SingleEngine {
    tx: mpsc::SyncSender<HostJob>,
    model: ModelInfo,
    next_id: AtomicU64,
    counters: Arc<Mutex<Counters>>,
}

impl SingleEngine {
    fn unsupported(param: &'static str, detail: &str) -> EngineError {
        EngineError::Unsupported {
            param,
            message: format!(
                "nemochonk-serve runs one text request at a time; {detail} (parameter={param})"
            ),
        }
    }
}

impl Engine for SingleEngine {
    fn submit(&self, request: EngineRequest) -> Result<Submission, EngineError> {
        let params = &request.params;
        if params.n != 1 {
            return Err(Self::unsupported("n", "n must be 1"));
        }
        if params.prompt_logprobs.is_some() {
            return Err(Self::unsupported(
                "prompt_logprobs",
                "prompt logprobs are not implemented",
            ));
        }
        let prompt = request.prompt_token_ids.len();
        if prompt == 0 {
            return Err(EngineError::Other(
                "an empty prompt is not supported".into(),
            ));
        }
        if prompt >= self.model.max_model_len {
            return Err(EngineError::PromptTooLong {
                got: prompt,
                max: self.model.max_model_len - 1,
            });
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (events, rx) = tokio::sync::mpsc::unbounded_channel();
        let decode = params
            .max_tokens
            .unwrap_or(self.model.max_model_len - prompt)
            .min(self.model.max_model_len - prompt);
        if decode == 0
            || params
                .forced_prefix
                .as_ref()
                .is_some_and(|p| decode <= p.tokens.len())
        {
            return Err(Self::unsupported(
                "max_tokens",
                "insufficient space for the requested output",
            ));
        }
        let request = GenerateRequest {
            forced_prefix: params.forced_prefix.clone(),
            id,
            tokens: request.prompt_token_ids,
            decode,
            ignore_eos: params.ignore_eos,
            sampling: SamplingSpec {
                temperature: params.temperature,
                top_p: params.top_p,
                top_k: params.top_k,
                min_p: params.min_p,
                presence_penalty: params.presence_penalty,
                frequency_penalty: params.frequency_penalty,
                repetition_penalty: params.repetition_penalty,
                seed: params.seed,
                logprobs: params.logprobs,
            },
        };
        let job = HostJob {
            request,
            events,
            counters: Arc::clone(&self.counters),
            submitted: Instant::now(),
            last_step: Mutex::new(Instant::now()),
        };
        {
            let mut counters = self.counters.lock().unwrap();
            if counters.stopping {
                return Err(EngineError::ShuttingDown);
            }
            counters.active.insert(id, false);
            if let Err(err) = self.tx.try_send(job) {
                counters.active.remove(&id);
                return Err(match err {
                    mpsc::TrySendError::Full(_) => EngineError::AtCapacity,
                    mpsc::TrySendError::Disconnected(_) => EngineError::ShuttingDown,
                });
            }
        }
        let stream = futures_util::stream::unfold(rx, |mut rx| async {
            rx.recv().await.map(|event| (event, rx))
        });
        Ok(Submission {
            id: RequestId(id),
            events: Box::pin(stream),
        })
    }

    fn abort(&self, id: RequestId) {
        if let Some(flag) = self.counters.lock().unwrap().active.get_mut(&id.0) {
            *flag = true;
        }
    }

    fn stats(&self) -> EngineStats {
        let counters = self.counters.lock().unwrap();
        EngineStats {
            step_time: Some(counters.steps.step.snapshot()),
            queue_wait: Some(counters.steps.queue.snapshot()),
            num_requests_running: counters.running,
            num_requests_waiting: counters.active.len() as u64 - counters.running,
            spec_decode_num_drafts: counters.spec_drafts,
            spec_decode_num_draft_tokens: counters.spec_draft_tokens,
            spec_decode_num_accepted_tokens: counters.spec_accepted_tokens,
            spec_decode_accepted_per_pos: counters.spec_accepted_per_pos.clone(),
            census: Vec::new(),
            memory_plane: String::new(),
        }
    }

    fn model(&self) -> &ModelInfo {
        &self.model
    }
}

#[derive(Debug)]
pub struct HttpServer {
    pub jobs: mpsc::Receiver<HostJob>,
    pub shutdown: tokio::sync::oneshot::Sender<()>,
    pub join: std::thread::JoinHandle<anyhow::Result<()>>,
}

fn with_mistral_parsers(
    builder: saber_serve::state::ServerStateBuilder,
) -> saber_serve::state::ServerStateBuilder {
    builder
        .reasoning_parser(ReasoningParserKind::Mistral5)
        .tool_parser(ToolParserKind::Mistral5)
        .enable_auto_tool_choice(true)
}

pub fn start(
    host: &str,
    port: u16,
    served_name: &str,
    model_dir: &Path,
    max_context: usize,
    vocab_size: usize,
) -> anyhow::Result<HttpServer> {
    let bpe = Arc::new(
        TekkenBpe::from_file(model_dir)
            .with_context(|| format!("loading tekken.json from {}", model_dir.display()))?,
    );
    let codec = Arc::new(TekkenCodec::new(Arc::clone(&bpe)));
    let renderer = Arc::new(NemoChonkRenderer::new(bpe));

    let (tx, jobs) = mpsc::sync_channel(16);
    let (shutdown, failure) = tokio::sync::oneshot::channel();
    let counters = Arc::new(Mutex::new(Counters::default()));
    let engine = Arc::new(SingleEngine {
        tx,
        model: ModelInfo {
            served_model_name: served_name.to_owned(),
            aliases: vec![
                "nemochonk".into(),
                "nemochonk-nano".into(),
                "mistral-5-nano".into(),
            ],
            max_model_len: max_context,
            root: model_dir.display().to_string(),
            eos_token_ids: vec![special::EOS],
        },
        next_id: AtomicU64::new(1),
        counters: Arc::clone(&counters),
    });

    let state = with_mistral_parsers(saber_serve::state::ServerState::builder(
        engine, codec, renderer,
    ))
    .default_sampling(DefaultSampling {
        temperature: 0.7,
        top_p: 0.95,
        top_k: 0,
        min_p: 0.0,
        repetition_penalty: 1.0,
    })
    .vocab_size(vocab_size)
    .build();

    let listener = std::net::TcpListener::bind((host, port))
        .with_context(|| format!("binding {host}:{port}"))?;
    listener.set_nonblocking(true)?;
    let address = listener.local_addr()?;

    let join = std::thread::Builder::new()
        .name("nemochonk-http".into())
        .spawn(move || -> anyhow::Result<()> {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            runtime.block_on(async move {
                let listener = tokio::net::TcpListener::from_std(listener)?;
                println!(
                    "nemochonk-serve listening http://{address}/v1  (max ctx {max_context}, parser mistral5)"
                );
                let stop = async move {
                    tokio::select! {
                        _ = shutdown_signal() => {},
                        _ = failure => {},
                    }
                    counters.lock().unwrap().stopping = true;
                };
                saber_serve::server::serve_with_shutdown(state, listener, stop)
                    .await
                    .context("serving NemoChonk")
            })?;
            Ok(())
        })?;
    Ok(HttpServer {
        jobs,
        join,
        shutdown,
    })
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("installing SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = terminate.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;

    fn fixture() -> (SingleEngine, mpsc::Receiver<HostJob>) {
        let (tx, rx) = mpsc::sync_channel(1);
        (
            SingleEngine {
                tx,
                model: ModelInfo {
                    served_model_name: "test".into(),
                    aliases: vec![],
                    max_model_len: 100,
                    root: String::new(),
                    eos_token_ids: vec![special::EOS],
                },
                next_id: AtomicU64::new(1),
                counters: Arc::default(),
            },
            rx,
        )
    }

    #[test]
    fn http_profile_enables_native_tool_parsing() {
        let (engine, _rx) = fixture();
        let state = with_mistral_parsers(saber_serve::state::ServerState::builder(
            Arc::new(engine),
            Arc::new(saber_serve::detok::ByteCodec),
            Arc::new(saber_serve::state::MinimalChatRenderer),
        ))
        .build();
        assert_eq!(state.parser_profile().tool, Some(ToolParserKind::Mistral5));
    }

    fn request() -> EngineRequest {
        EngineRequest {
            prompt_token_ids: vec![1],
            params: Default::default(),
        }
    }

    #[tokio::test]
    async fn cancelled_queue_entry_and_late_abort_leave_no_state() {
        let (engine, rx) = fixture();
        let mut sub = engine.submit(request()).unwrap();
        assert!(matches!(
            engine.submit(request()),
            Err(EngineError::AtCapacity)
        ));
        assert_eq!(engine.stats().num_requests_waiting, 1);
        engine.abort(sub.id);
        let job = rx.recv().unwrap();
        assert!(job.is_aborted());
        job.cancel_before_start();
        assert_eq!(
            sub.events.next().await.unwrap().finished,
            Some(FinishReason::Abort)
        );
        engine.abort(sub.id);
        assert_eq!(engine.stats().num_requests_waiting, 0);
        assert_eq!(engine.stats().num_requests_running, 0);
        assert!(engine.counters.lock().unwrap().active.is_empty());
    }

    #[tokio::test]
    async fn failures_are_terminal_even_after_partial_output() {
        let (engine, rx) = fixture();
        let mut sub = engine.submit(request()).unwrap();
        let job = rx.recv().unwrap();
        job.begin();
        assert_eq!(engine.stats().num_requests_waiting, 0);
        assert_eq!(engine.stats().num_requests_running, 1);
        assert!(job.emit(&[42], &[], 0, None, 1));
        let mut queued = engine.submit(request()).unwrap();
        job.fail_group(1, &rx);
        assert!(matches!(
            engine.submit(request()),
            Err(EngineError::ShuttingDown)
        ));
        let failed = queued.events.next().await.unwrap();
        assert_eq!(failed.finished, Some(FinishReason::Abort));
        assert!(failed.error.is_some());
        assert_eq!(engine.stats().num_requests_waiting, 0);
        drop(job);
        let first = sub.events.next().await.unwrap();
        assert_eq!(first.new_tokens, vec![42]);
        assert_eq!(first.cached_tokens, Some(1));
        let terminal = sub.events.next().await.unwrap();
        assert_eq!(terminal.step_index, 1);
        assert_eq!(terminal.finished, Some(FinishReason::Abort));
        assert!(terminal.error.is_some());
        assert!(sub.events.next().await.is_none());
        assert_eq!(engine.stats().num_requests_running, 0);
    }

    #[test]
    fn prefix_survives_admission_and_must_fit() {
        let (engine, rx) = fixture();
        let mut req = request();
        let prefix = saber_serve::sampling::ForcedPrefix {
            tokens: vec![special::TOOL_CALLS],
            after_tokens: vec![],
        };
        req.params.forced_prefix = Some(prefix.clone());
        req.params.max_tokens = Some(1);
        assert!(matches!(
            engine.submit(req.clone()),
            Err(EngineError::Unsupported { .. })
        ));
        req.params.max_tokens = Some(20);
        let sub = engine.submit(req).unwrap();
        let job = rx.recv().unwrap();
        assert_eq!(job.request.forced_prefix, Some(prefix));
        assert!(!job.is_aborted());
        drop(sub);
        assert!(job.is_aborted());
    }
}
