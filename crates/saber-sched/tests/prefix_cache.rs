//! FN52: prefix (conversation) caching through the scheduler, on a HOST MODEL whose every output
//! is a function of the whole history — so an adopted prefix that was wrong, overwritten, or
//! restored at the wrong position shows up as a different token.
//!
//! The model: a recurrent state folded over every fed token (the GDN half) and a KV page entry per
//! position holding the state at that position (the attention half); a sampled token reads the
//! state AND every resident KV entry through the block table. A page that two holders share and
//! one rewrites is counted (`overwrites`), never silently accepted.

mod common;

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use common::{boot_ledger, decode_buckets, plan_with_prefill, GIB};
use saber_sched::{
    AdmittedSeq, ArenaBytes, KvGeometry, PrefixCachePolicy, Scheduler, SchedulerConfig,
    SchedulerError, ScriptExecutor, SeqId, SeqStep, StepBatch, StepExecutor, StepResult,
};
use saber_serve::engine::{Engine, EngineRequest, StepEvent, TokenId};
use saber_serve::sampling::SamplingParams;

const EOS: TokenId = 255;
const BT: usize = 16;
const PREFILL: [(u32, u32); 2] = [(2048, 65536), (8192, 65536)];

fn mix(h: u64, v: u64) -> u64 {
    (h ^ v.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .rotate_left(17)
        .wrapping_mul(0xbf58_476d_1ce4_e5b9)
}

#[derive(Debug, Clone)]
struct Session {
    blocks: Vec<u32>,
    done: u32,
    state: u64,
}

#[derive(Debug, Default)]
struct Toy {
    kv: HashMap<u32, [Option<u64>; BT]>,
    sessions: BTreeMap<SeqId, Session>,
    snaps: HashMap<u32, (u32, u64)>,
    overwrites: u64,
    /// Prompt rows fed, per sequence.
    fed: BTreeMap<SeqId, u32>,
    drops: u64,
    /// every prefill chunk folds a marker into the state before its rows, so the state
    /// depends on WHERE the chunks started -- the real engine's chunk class (the GDN chunk scan's
    /// cut, the GEMM row band), which the plain toy is blind to.
    chunk_marks: bool,
    report_cached: Option<u32>,
    fail_nonfinal: Option<String>,
    prefill_attempts: BTreeMap<SeqId, u32>,
}

impl Toy {
    fn feed(&mut self, seq: SeqId, tokens: &[TokenId], at: u32) -> u64 {
        let s = self.sessions.get_mut(&seq).expect("admitted");
        assert_eq!(s.done, at, "{seq}: fed at {at}, resident {}", s.done);
        for (i, t) in tokens.iter().enumerate() {
            s.state = mix(s.state, u64::from(*t));
            let p = at as usize + i;
            let b = s.blocks[p / BT];
            let page = self.kv.entry(b).or_insert([None; BT]);
            if let Some(old) = page[p % BT] {
                if old != s.state {
                    self.overwrites += 1;
                }
            }
            page[p % BT] = Some(s.state);
        }
        s.done += tokens.len() as u32;
        // The sample reads the state and every resident page entry.
        let mut h = s.state;
        for p in 0..s.done as usize {
            let v = self.kv[&s.blocks[p / BT]][p % BT].expect("resident");
            h = mix(h, v);
        }
        h
    }
}

impl StepExecutor for Toy {
    fn execute(&mut self, batch: &StepBatch<'_>) -> StepResult {
        let mut out = Vec::new();
        for slot in batch.slots {
            if let Some(chunk) = slot.chunk {
                *self.prefill_attempts.entry(slot.seq_id).or_default() += 1;
                if !chunk.last {
                    if let Some(reason) = self.fail_nonfinal.clone() {
                        return StepResult {
                            seqs: vec![SeqStep {
                                seq_id: slot.seq_id,
                                tokens: Vec::new(),
                                draft_tokens: 0,
                                accepted_tokens: 0,
                                logprobs: None,
                                prompt_logprobs: None,
                                cached_tokens: None,
                            }],
                            error: Some(reason),
                        };
                    }
                }
            }
            if self.chunk_marks && slot.chunk.is_some() {
                let s = self.sessions.get_mut(&slot.seq_id).expect("admitted");
                s.state = mix(s.state, 0xC0FF_EE00 ^ u64::from(slot.context_len));
            }
            let h = self.feed(slot.seq_id, &slot.input_tokens, slot.context_len);
            if let Some(c) = slot.chunk {
                *self.fed.entry(slot.seq_id).or_default() += c.prompt_tokens;
                if !c.last {
                    out.push(SeqStep {
                        seq_id: slot.seq_id,
                        tokens: Vec::new(),
                        draft_tokens: 0,
                        accepted_tokens: 0,
                        logprobs: None,
                        prompt_logprobs: None,
                        cached_tokens: if slot.first_step {
                            self.report_cached
                        } else {
                            None
                        },
                    });
                    continue;
                }
            }
            let cached = if slot.first_step {
                self.report_cached
            } else {
                None
            };
            out.push(
                SeqStep::single(slot.seq_id, (h % 200) as TokenId + 1).with_cached_tokens(cached),
            );
        }
        StepResult::new(out)
    }

    fn admit(&mut self, seq: &AdmittedSeq) {
        // A block this sequence owns outright starts empty (it may be one an evicted entry or a
        // finished sequence held); the adopted prefix's blocks keep their pages.
        for b in &seq.kv_blocks[seq.shared_prefix_blocks as usize..] {
            self.kv.remove(b);
        }
        self.sessions.insert(
            seq.seq_id,
            Session {
                blocks: seq.kv_blocks.clone(),
                done: 0,
                state: 0,
            },
        );
    }

    fn release(&mut self, seq: SeqId) {
        self.sessions.remove(&seq);
    }

    fn prefix_cache_supported(&self) -> bool {
        true
    }

    fn prefix_save(&mut self, seq: SeqId, entry: u32, tokens: u32) -> Result<u64, String> {
        let s = &self.sessions[&seq];
        assert_eq!(s.done, tokens, "a snapshot is taken exactly at its cut");
        self.snaps.insert(entry, (tokens, s.state));
        Ok(100)
    }

    fn prefix_load(&mut self, seq: &AdmittedSeq, entry: u32, tokens: u32) -> Result<(), String> {
        let (t, state) = *self.snaps.get(&entry).ok_or("no such entry")?;
        assert_eq!(t, tokens);
        let s = self.sessions.get_mut(&seq.seq_id).ok_or("not admitted")?;
        s.done = tokens;
        s.state = state;
        Ok(())
    }

    fn prefix_drop(&mut self, entry: u32) {
        self.snaps.remove(&entry);
        self.drops += 1;
    }

    fn prefix_verify(
        &mut self,
        seq: SeqId,
        entry: u32,
        tokens: u32,
        entry_blocks: &[u32],
    ) -> Result<bool, String> {
        let (t, state) = *self.snaps.get(&entry).ok_or("no such entry")?;
        let s = &self.sessions[&seq];
        let pages = (tokens as usize) / BT;
        let same_pages =
            (0..pages).all(|i| self.kv.get(&s.blocks[i]) == self.kv.get(&entry_blocks[i]));
        Ok(t == tokens && s.state == state && s.done == tokens && same_pages)
    }
}

fn config(policy: PrefixCachePolicy, kv_bytes: u64) -> SchedulerConfig {
    let decode: Vec<(u32, u32, u32)> = decode_buckets()
        .into_iter()
        .filter(|(_, _, band)| *band == 65536)
        .collect();
    let plan = plan_with_prefill(&decode, &PREFILL, 2);
    let mut c = SchedulerConfig::from_plan(
        &plan,
        KvGeometry::PROD_FP8,
        ArenaBytes {
            kv_per_rank: kv_bytes,
            gdn_state_per_rank: 8 * GIB,
        },
        262_144,
    )
    .expect("config");
    c.prefix_cache = policy;
    c
}

fn sched(policy: PrefixCachePolicy, kv_bytes: u64) -> Arc<Scheduler<Toy>> {
    sched_with(policy, kv_bytes, false)
}

fn sched_with(policy: PrefixCachePolicy, kv_bytes: u64, chunk_marks: bool) -> Arc<Scheduler<Toy>> {
    let config = config(policy, kv_bytes);
    let model =
        saber_sched::mock_model_info("Qwen3.8", "/models/mock", EOS, config.max_context_tokens);
    let toy = Toy {
        chunk_marks,
        ..Toy::default()
    };
    Arc::new(Scheduler::new(config, toy, model, boot_ledger()).expect("arenas fit"))
}

fn on() -> PrefixCachePolicy {
    PrefixCachePolicy::on()
}

fn ids(seed: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32)
        .map(|i| (i.wrapping_mul(31) ^ seed) % 200 + 1)
        .collect()
}

async fn turn(s: &Arc<Scheduler<Toy>>, prompt: &[TokenId], max_tokens: usize) -> Vec<TokenId> {
    use futures_util::StreamExt;
    let sub = s
        .submit(EngineRequest {
            prompt_token_ids: prompt.to_vec(),
            params: SamplingParams {
                max_tokens: Some(max_tokens),
                ..SamplingParams::default()
            },
        })
        .expect("submit");
    s.run_steps(4000);
    let events: Vec<StepEvent> = sub.events.collect().await;
    events.iter().flat_map(|e| e.new_tokens.clone()).collect()
}

async fn chat_turn(
    s: &Arc<Scheduler<Toy>>,
    prompt: &[TokenId],
    conversation_len: usize,
    max_tokens: usize,
) -> Vec<TokenId> {
    use futures_util::StreamExt;
    let sub = s
        .submit_with_conversation_len(
            EngineRequest {
                prompt_token_ids: prompt.to_vec(),
                params: SamplingParams {
                    max_tokens: Some(max_tokens),
                    ..SamplingParams::default()
                },
            },
            conversation_len,
        )
        .expect("submit");
    s.run_steps(4000);
    let events: Vec<StepEvent> = sub.events.collect().await;
    events.iter().flat_map(|e| e.new_tokens.clone()).collect()
}

#[tokio::test]
async fn a_generation_suffix_never_enters_the_next_turns_cached_prefix() {
    for alignment in 0..BT {
        let conversation = ids(7, 700 + alignment);
        let suffix = ids(99, 13);
        let mut full = conversation.clone();
        full.extend(&suffix);

        let control = sched(on(), 8 * GIB);
        let answer = turn(&control, &full, 8).await;
        let mut next = conversation.clone();
        next.extend(answer);
        next.extend(ids(100 + alignment as u32, 50));
        turn(&control, &next, 8).await;
        let old_cut = (full.len() - 1) / BT * BT;
        let old_hit = (old_cut <= conversation.len()).then_some(old_cut as u64);
        assert_eq!(
            control.prefix_counters().0.hit_tokens,
            old_hit.unwrap_or(0),
            "alignment {alignment}: the full-prompt control reproduces the old boundary"
        );

        let cached = sched(on(), 8 * GIB);
        let answer = chat_turn(&cached, &full, conversation.len(), 8).await;
        let mut next = conversation.clone();
        next.extend(answer);
        next.extend(ids(100 + alignment as u32, 50));
        let next_conversation_len = next.len();
        next.extend(&suffix);
        chat_turn(&cached, &next, next_conversation_len, 8).await;
        let want = (conversation.len() / BT * BT) as u64;
        let (c, _, _) = cached.prefix_counters();
        assert_eq!(
            (c.hits, c.adopted, c.hit_tokens),
            (1, 1, want),
            "alignment {alignment}: the next turn reuses only conversation tokens"
        );
    }
}

/// Two turns of a conversation: turn 2's prompt is turn 1's + its answer + a new message.
async fn conversation(s: &Arc<Scheduler<Toy>>, p1: &[TokenId], extra: &[TokenId]) -> Vec<TokenId> {
    let a1 = turn(s, p1, 24).await;
    let mut p2 = p1.to_vec();
    p2.extend(&a1);
    p2.extend(extra);
    let mut out = a1;
    out.extend(turn(s, &p2, 24).await);
    out
}

#[tokio::test]
async fn an_adopted_prefix_answers_exactly_what_a_fresh_prefill_answers() {
    for len in [700usize, 3000, 9000] {
        let p1 = ids(7, len);
        let extra = ids(9, 333);
        let off = sched(PrefixCachePolicy::OFF, 8 * GIB);
        let want = conversation(&off, &p1, &extra).await;
        let cached = sched(on(), 8 * GIB);
        let got = conversation(&cached, &p1, &extra).await;
        assert_eq!(
            got, want,
            "{len}: the cached turn answers what the fresh one does"
        );
        let (c, entries, _) = cached.prefix_counters();
        let a = ((len - 1) / BT * BT) as u64;
        assert_eq!((c.hits, c.adopted, c.hit_tokens), (1, 1, a), "{len}: {c:?}");
        assert_eq!(
            entries, 2,
            "turn 1's and turn 2's prefixes are both retained"
        );
        cached.with_executor(|e| {
            assert_eq!(e.overwrites, 0, "an adopted page is never rewritten");
            // Turn 2 fed only what follows the adopted prefix.
            let fed: Vec<u32> = e.fed.values().copied().collect();
            assert_eq!(fed[0] as usize, len, "turn 1 fed its whole prompt");
            assert_eq!(
                fed[1] as u64,
                (len + 24 + 333) as u64 - a,
                "turn 2 fed the tail only"
            );
        });
        off.with_executor(|e| assert_eq!(e.overwrites, 0));
        assert_eq!(off.prefix_counters().0.lookups, 0, "off never looks");
    }
}

/// `turns` turns of one conversation: each turn's prompt is the last one's + its answer + a new
/// message (`mt.py`'s chain).
async fn chain(s: &Arc<Scheduler<Toy>>, p1: &[TokenId], turns: u32) -> Vec<Vec<TokenId>> {
    let mut p = p1.to_vec();
    let mut out = Vec::new();
    for t in 0..turns {
        let a = turn(s, &p, 24).await;
        p.extend(&a);
        p.extend(ids(100 + t, 250));
        out.push(a);
    }
    out
}

/// The cut-lineage fix: on a 4-turn chain the verify arm's fresh prefill must
/// restart its chunks at the compared entry's whole cut lineage. Before the fix it cut only at the
/// hit, so turn 3's reference was `[0, c2)` against the entry's `[0, c1) + [c1, c2)` and turns 3
/// and 4 reported `fresh != entry` on the chunk class alone (the real engine: GDN 95/96 buffers,
/// exactly the KV pages in `[c1, c2)`).
#[tokio::test]
async fn the_verify_arm_cuts_at_the_entrys_lineage_on_a_four_turn_chain() {
    for len in [700usize, 3000] {
        let verify = PrefixCachePolicy {
            verify: true,
            ..on()
        };
        let v = sched_with(verify, 8 * GIB, true);
        let got_v = chain(&v, &ids(7, len), 4).await;
        let (c, _, _) = v.prefix_counters();
        assert_eq!(
            (
                c.hits,
                c.adopted,
                c.verify_match,
                c.verify_mismatch,
                c.verify_skipped
            ),
            (3, 0, 3, 0, 0),
            "{len}: every turn >= 2 compares IDENTICAL: {c:?}"
        );
        // The adopted chain runs the same schedule: its answers are the verify chain's, turn by
        // turn, chunk marks and all.
        let a = sched_with(on(), 8 * GIB, true);
        let got_a = chain(&a, &ids(7, len), 4).await;
        assert_eq!(got_a, got_v, "{len}: adopted == its verify arm, every turn");
        let (c, _, _) = a.prefix_counters();
        assert_eq!((c.hits, c.adopted), (3, 3), "{len}: {c:?}");
        a.with_executor(|e| assert_eq!(e.overwrites, 0));
        v.with_executor(|e| assert_eq!(e.overwrites, 0));
    }
}

#[tokio::test]
async fn a_one_token_difference_in_the_prefix_misses() {
    let s = sched(on(), 8 * GIB);
    let p1 = ids(7, 3000);
    turn(&s, &p1, 8).await;
    let mut p2 = p1.clone();
    p2[5] ^= 1;
    p2.extend(ids(3, 100));
    turn(&s, &p2, 8).await;
    let (c, _, _) = s.prefix_counters();
    assert_eq!((c.lookups, c.hits), (2, 0), "{c:?}");
    // ...and the last token of the cached prefix differing misses too (no partial-block hit).
    let a = (3000 - 1) / BT * BT;
    let mut p3 = p1.clone();
    p3[a - 1] ^= 1;
    p3.extend(ids(4, 100));
    turn(&s, &p3, 8).await;
    let (c, _, _) = s.prefix_counters();
    assert_eq!(c.hits, 0, "{c:?}");
}

#[tokio::test]
async fn retained_prefixes_never_block_an_admission() {
    // A KV arena of 700 blocks (11,200 tokens): two retained 4,000-token prefixes leave too
    // little for a 9,000-token request, which must evict rather than wait.
    let kv = 700 * KvGeometry::PROD_FP8.block_bytes();
    let s = sched(on(), kv);
    turn(&s, &ids(1, 4000), 8).await;
    turn(&s, &ids(2, 4000), 8).await;
    let (c, entries, _) = s.prefix_counters();
    assert_eq!((c.saves, entries), (2, 2));
    let (held, total) = s.kv_blocks_held();
    assert_eq!(total, 700);
    assert_eq!(held, 2 * 249, "only the retained prefixes hold blocks");
    let got = turn(&s, &ids(3, 9000), 8).await;
    assert_eq!(got.len(), 8, "admitted and answered");
    let (c, _, _) = s.prefix_counters();
    assert!(c.evictions_pressure >= 1, "{c:?}");
    s.with_executor(|e| {
        assert_eq!(e.overwrites, 0);
        assert!(e.drops >= 1, "an evicted entry's snapshot is dropped");
    });
}

#[tokio::test]
async fn the_verify_arm_compares_and_adopts_nothing() {
    let s = sched(
        PrefixCachePolicy {
            verify: true,
            ..on()
        },
        8 * GIB,
    );
    let p1 = ids(7, 3000);
    let extra = ids(9, 50);
    let got = conversation(&s, &p1, &extra).await;
    let off = sched(PrefixCachePolicy::OFF, 8 * GIB);
    assert_eq!(got, conversation(&off, &p1, &extra).await);
    let (c, _, _) = s.prefix_counters();
    assert_eq!(
        (c.hits, c.adopted, c.verify_match, c.verify_mismatch),
        (1, 0, 1, 0),
        "{c:?}"
    );
}

#[tokio::test]
async fn an_executors_cache_count_is_carried_on_only_the_first_event() {
    use futures_util::StreamExt;

    let config = config(PrefixCachePolicy::OFF, 8 * GIB);
    let model = saber_sched::mock_model_info("Inkling", "/m", EOS, config.max_context_tokens);
    let toy = Toy {
        report_cached: Some(37),
        ..Toy::default()
    };
    let s = Arc::new(Scheduler::new(config, toy, model, boot_ledger()).expect("boot"));
    let sub = s
        .submit(EngineRequest {
            prompt_token_ids: ids(7, 32),
            params: SamplingParams {
                max_tokens: Some(3),
                ..SamplingParams::default()
            },
        })
        .expect("submit");
    s.run_steps(20);
    let events: Vec<StepEvent> = sub.events.collect().await;
    assert_eq!(events.first().and_then(|e| e.cached_tokens), Some(37));
    assert!(events.iter().skip(1).all(|e| e.cached_tokens.is_none()));
}

#[tokio::test]
async fn a_failed_nonfinal_prefill_aborts_without_advancing_or_snapshotting() {
    use futures_util::StreamExt;

    let reason = "injected non-final prefill failure";
    let config = config(on(), 8 * GIB);
    let model = saber_sched::mock_model_info("Qwen3.8", "/m", EOS, config.max_context_tokens);
    let toy = Toy {
        fail_nonfinal: Some(reason.to_owned()),
        ..Toy::default()
    };
    let s = Arc::new(Scheduler::new(config, toy, model, boot_ledger()).expect("boot"));
    let sub = s
        .submit(EngineRequest {
            prompt_token_ids: ids(7, 12_000),
            params: SamplingParams {
                max_tokens: Some(8),
                ..SamplingParams::default()
            },
        })
        .expect("submit");

    s.step();
    let events: Vec<StepEvent> = sub.events.collect().await;
    assert_eq!(events.len(), 1, "{events:?}");
    assert!(events[0].new_tokens.is_empty());
    assert_eq!(events[0].error.as_deref(), Some(reason));
    assert!(!s.has_work(), "the failed sequence was retired");
    assert_eq!(s.counters().executor_token_count_errors, 0);
    assert_eq!(s.counters().prefill_steps, 1, "no second chunk ran");
    let (c, _, _) = s.prefix_counters();
    assert_eq!((c.saves, c.save_failures), (0, 0), "{c:?}");
    s.with_executor(|e| {
        assert_eq!(e.prefill_attempts.values().sum::<u32>(), 1);
        assert!(e.fed.is_empty(), "the failed chunk was not fed");
        assert!(e.snaps.is_empty(), "no snapshot was attempted");
    });
}

#[test]
fn an_executor_that_cannot_snapshot_is_refused_at_boot() {
    let config = config(on(), 8 * GIB);
    let model = saber_sched::mock_model_info("Qwen3.8", "/m", EOS, config.max_context_tokens);
    let r = Scheduler::new(
        config,
        ScriptExecutor::new(vec![vec![1, EOS]], 1, EOS),
        model,
        boot_ledger(),
    );
    assert!(matches!(r, Err(SchedulerError::PrefixCacheUnsupported)));
}

async fn chat_turn_with_boundaries(
    s: &Arc<Scheduler<Toy>>,
    prompt: &[TokenId],
    system_len: Option<usize>,
    conversation_len: Option<usize>,
    max_tokens: usize,
) -> (Vec<TokenId>, Option<u32>) {
    use futures_util::StreamExt;
    let sub = s
        .submit_with_boundaries(
            EngineRequest {
                prompt_token_ids: prompt.to_vec(),
                params: SamplingParams {
                    max_tokens: Some(max_tokens),
                    ..SamplingParams::default()
                },
            },
            system_len,
            conversation_len,
        )
        .expect("submit");
    s.run_steps(4000);
    let events: Vec<StepEvent> = sub.events.collect().await;
    let cached = events.first().and_then(|e| e.cached_tokens);
    let toks = events.into_iter().flat_map(|e| e.new_tokens).collect();
    (toks, cached)
}

#[tokio::test]
async fn leading_system_snapshot_enables_cross_session_turn_one_hits_and_verify_parity() {
    let sys = ids(11, 600);
    let suffix = ids(99, 13);

    // Session A Turn 1: saves BOTH the system prefix (592) and the conversation end.
    let mut s1 = sys.clone();
    s1.extend(ids(21, 200));
    let s1_conv = s1.len();
    s1.extend(&suffix);

    // Session B Turn 1: identical system prompt, completely different user message.
    let mut s2 = sys.clone();
    s2.extend(ids(42, 220));
    let s2_conv = s2.len();
    s2.extend(&suffix);

    let sys_cut = (sys.len() / BT * BT) as u32;

    let cached = sched_with(on(), 8 * GIB, true);
    let (a1, c1) = chat_turn_with_boundaries(&cached, &s1, Some(sys.len()), Some(s1_conv), 8).await;
    assert_eq!(c1, Some(0));
    let (c, entries, _) = cached.prefix_counters();
    assert_eq!((c.saves, entries), (2, 2), "saved Sys + conversation");

    let (a2, c2) = chat_turn_with_boundaries(&cached, &s2, Some(sys.len()), Some(s2_conv), 8).await;
    assert_eq!(c2, Some(sys_cut), "fresh session Turn 1 adopts Sys prefix");

    // Session A Turn 2 continues after Turn 1: hits Turn 1's conversation snapshot (whose
    // lineage includes `sys_cut`), and verifies byte-for-byte under `chunk_marks = true`.
    let mut s1_t2 = s1[..s1_conv].to_vec();
    s1_t2.extend(&a1);
    s1_t2.extend(ids(77, 180));
    let s1_t2_conv = s1_t2.len();
    s1_t2.extend(&suffix);
    let (a1_t2, c1_t2) =
        chat_turn_with_boundaries(&cached, &s1_t2, Some(sys.len()), Some(s1_t2_conv), 8).await;
    assert_eq!(c1_t2, Some((s1_conv / BT * BT) as u32));

    let verify = sched_with(
        PrefixCachePolicy {
            verify: true,
            ..on()
        },
        8 * GIB,
        true,
    );
    let (v1, _) = chat_turn_with_boundaries(&verify, &s1, Some(sys.len()), Some(s1_conv), 8).await;
    let (v2, _) = chat_turn_with_boundaries(&verify, &s2, Some(sys.len()), Some(s2_conv), 8).await;
    let (v1_t2, _) =
        chat_turn_with_boundaries(&verify, &s1_t2, Some(sys.len()), Some(s1_t2_conv), 8).await;
    assert_eq!((a1, a2, a1_t2), (v1, v2, v1_t2));
    let (vc, _, _) = verify.prefix_counters();
    assert_eq!(
        (vc.hits, vc.verify_match, vc.verify_mismatch, vc.verify_skipped),
        (2, 2, 0, 0),
        "both Sys hit and dual-cut Turn 2 verify byte-for-byte: {vc:?}"
    );
}

#[tokio::test]
async fn shared_system_root_survives_multi_turn_cap_eviction() {
    let policy = PrefixCachePolicy {
        max_entries: 4,
        ..on()
    };
    let s = sched(policy, 8 * GIB);
    let sys = ids(15, 600);
    let suffix = ids(99, 10);
    let mut conv = sys.clone();
    // Run 6 turns (> max_entries = 4); every turn hits its parent and refreshes the shared root.
    for t in 0..6u32 {
        conv.extend(ids(200 + t, 100));
        let mut full = conv.clone();
        full.extend(&suffix);
        let (ans, _) =
            chat_turn_with_boundaries(&s, &full, Some(sys.len()), Some(conv.len()), 4).await;
        conv.extend(ans);
    }
    // A brand-new session with the same system prompt must STILL hit the Sys root!
    let mut fresh = sys.clone();
    fresh.extend(ids(999, 120));
    let fresh_conv = fresh.len();
    fresh.extend(&suffix);
    let (_, cached) =
        chat_turn_with_boundaries(&s, &fresh, Some(sys.len()), Some(fresh_conv), 4).await;
    assert_eq!(
        cached,
        Some((sys.len() / BT * BT) as u32),
        "shared system root survived cap evictions"
    );
}
