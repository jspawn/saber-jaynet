//! Mistral 5 / NemoChonk serving codec, segment renderer, and streaming parser.
//!
//! Handles Tekken v15 tokenization ([`TekkenCodec`]), segment-by-segment chat rendering
//! ([`NemoChonkRenderer`]), and Mistral 5 `[THINK]...[/THINK]` + `[TOOL_CALLS]name[ARGS]{...}`
//! parsing ([`Mistral5Parse`]).

use std::sync::Arc;

use serde_json::{Map, Value};

use saber_model::nemochonk::{self, TekkenBpe};

use crate::detok::TextCodec;
use crate::engine::TokenId;
use crate::parse::{DeltaMessage, DeltaToolCall, IdSource, RandomIds, ToolCall};
use crate::protocol::ApiError;
use crate::state::ChatRenderer;

const THINK_OPEN: &str = "[THINK]";
const THINK_CLOSE: &str = "[/THINK]";
const TOOL_CALLS_TAG: &str = "[TOOL_CALLS]";
const ARGS_TAG: &str = "[ARGS]";

/// Start a required call immediately. Waiting for a closing THINK token would
/// silently skip enforcement when the model answers without a reasoning block.
pub(crate) fn forced_prefix(
    choice: Option<&Value>,
    tools: Option<&[Value]>,
    codec: &dyn TextCodec,
) -> Result<Option<crate::sampling::ForcedPrefix>, ApiError> {
    use saber_model::nemochonk::special;
    let invalid = || {
        ApiError::bad_request(
            "tool_choice requires a declared function with a valid name".to_owned(),
            Some("tool_choice"),
        )
    };
    let requested = match choice {
        Some(Value::String(s)) if s == "required" => None,
        Some(Value::Object(obj)) => Some(
            obj.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .ok_or_else(invalid)?,
        ),
        _ => return Ok(None),
    };
    let tools = tools.filter(|ts| !ts.is_empty()).ok_or_else(invalid)?;
    let names = tools
        .iter()
        .map(|t| {
            t.pointer("/function/name")
                .and_then(Value::as_str)
                .filter(|name| {
                    !name.is_empty()
                        && !name.contains(['[', ']'])
                        && !name.chars().any(char::is_whitespace)
                })
                .ok_or_else(invalid)
        })
        .collect::<Result<Vec<_>, _>>()?;
    if requested.is_some_and(|name| !names.contains(&name)) {
        return Err(invalid());
    }
    let mut tokens = vec![special::TOOL_CALLS];
    if let Some(name) = requested.or_else(|| (names.len() == 1).then_some(names[0])) {
        tokens.extend(codec.encode(name)?);
        tokens.push(special::ARGS);
    }
    Ok(Some(crate::sampling::ForcedPrefix {
        after_tokens: Vec::new(),
        tokens,
    }))
}

/// Tekken v15 tokenizer adapter for `saber-serve`.
#[derive(Debug, Clone)]
pub struct TekkenCodec {
    bpe: Arc<TekkenBpe>,
}

impl TekkenCodec {
    #[must_use]
    pub fn new(bpe: Arc<TekkenBpe>) -> Self {
        Self { bpe }
    }
}

impl TextCodec for TekkenCodec {
    fn encode(&self, text: &str) -> Result<Vec<TokenId>, ApiError> {
        self.bpe
            .encode_with_specials(text)
            .map_err(|e| ApiError::internal(format!("tekken encode: {e}")))
    }

    fn decode(&self, ids: &[TokenId], skip_special_tokens: bool) -> String {
        self.bpe.decode(ids, skip_special_tokens)
    }

    fn id_to_piece(&self, id: TokenId) -> String {
        self.bpe.id_to_piece(id)
    }
}

/// Segment-by-segment Mistral 5 prompt renderer for `saber-serve`.
#[derive(Debug, Clone)]
pub struct NemoChonkRenderer {
    bpe: Arc<TekkenBpe>,
}

impl NemoChonkRenderer {
    #[must_use]
    pub fn new(bpe: Arc<TekkenBpe>) -> Self {
        Self { bpe }
    }
}

impl ChatRenderer for NemoChonkRenderer {
    fn render(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, ApiError> {
        nemochonk::render_chat_string_with_generation(
            messages,
            tools,
            add_generation_prompt,
            kwargs,
        )
        .map_err(|e| ApiError::bad_request(e.to_string(), None))
    }

    fn render_ids(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Option<Result<Vec<TokenId>, ApiError>> {
        Some(
            nemochonk::encode_chat_ids_with_generation(
                &self.bpe,
                messages,
                tools,
                add_generation_prompt,
                kwargs,
            )
            .map_err(|e| ApiError::bad_request(e.to_string(), None)),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Before seeing the first non-whitespace token (watching for `[THINK]`).
    Start,
    /// Inside `[THINK]...[/THINK]`.
    Reasoning,
    /// Normal content after optional reasoning (watching for `[TOOL_CALLS]`).
    Content,
    /// Inside `[TOOL_CALLS]...` (buffering tool call payloads until end or next call).
    Tools,
}

/// Streaming and non-streaming parser for Mistral 5 `[THINK]...[/THINK]` reasoning and
/// `[TOOL_CALLS]name[ARGS]{...}` tool calls.
#[derive(Debug)]
pub struct Mistral5Parse {
    parse_reasoning: bool,
    parse_tools: bool,
    strip_calls: bool,
    phase: Phase,
    pending: String,
    tool_buf: String,
    call_ids: Vec<String>,
    ids: Box<dyn IdSource>,
}

impl Mistral5Parse {
    #[must_use]
    pub fn new(parse_reasoning: bool, parse_tools: bool, strip_calls: bool) -> Self {
        Self {
            parse_reasoning,
            parse_tools,
            strip_calls,
            phase: if parse_reasoning {
                Phase::Start
            } else {
                Phase::Content
            },
            pending: String::new(),
            tool_buf: String::new(),
            call_ids: Vec::new(),
            ids: Box::new(RandomIds),
        }
    }

    fn call_id(&mut self, index: usize) -> String {
        while self.call_ids.len() <= index {
            self.call_ids.push(self.ids.tool_call_id());
        }
        self.call_ids[index].clone()
    }

    /// Parse a complete reply into `(reasoning, content, tool_calls)`.
    pub fn parse(&mut self, text: &str) -> (Option<String>, Option<String>, Vec<ToolCall>) {
        let mut rest = text;
        let reasoning = if self.parse_reasoning {
            let trimmed = rest.trim_start();
            if let Some(after_open) = trimmed.strip_prefix(THINK_OPEN) {
                if let Some(end) = after_open.find(THINK_CLOSE) {
                    let r = after_open[..end].to_owned();
                    rest = &after_open[end + THINK_CLOSE.len()..];
                    (!r.is_empty()).then_some(r)
                } else {
                    rest = "";
                    (!after_open.is_empty()).then(|| after_open.to_owned())
                }
            } else {
                None
            }
        } else {
            None
        };

        if !self.parse_tools {
            let content = (!rest.is_empty()).then(|| rest.to_owned());
            return (reasoning, content, Vec::new());
        }

        let (normal, raw_calls) = split_tool_calls(rest);
        let calls: Vec<ToolCall> = if self.strip_calls {
            Vec::new()
        } else {
            raw_calls
                .into_iter()
                .enumerate()
                .map(|(i, (name, arguments))| ToolCall {
                    id: self.call_id(i),
                    name,
                    arguments,
                })
                .collect()
        };
        let content = (!normal.is_empty()).then_some(normal);
        (reasoning, content, calls)
    }

    /// Feed one streaming chunk; `finished` is true on the final chunk.
    pub fn parse_delta(&mut self, delta_text: &str, finished: bool) -> Option<DeltaMessage> {
        let mut out = DeltaMessage::default();
        self.pending.push_str(delta_text);

        loop {
            match self.phase {
                Phase::Start => {
                    let trimmed_off = self.pending.len() - self.pending.trim_start().len();
                    let rest = &self.pending[trimmed_off..];
                    if rest.starts_with(THINK_OPEN) {
                        self.pending.drain(..trimmed_off + THINK_OPEN.len());
                        self.phase = Phase::Reasoning;
                        continue;
                    }
                    if !finished && !rest.is_empty() && THINK_OPEN.starts_with(rest) {
                        break;
                    }
                    if !finished && rest.is_empty() {
                        break;
                    }
                    self.phase = Phase::Content;
                }
                Phase::Reasoning => {
                    if let Some(pos) = self.pending.find(THINK_CLOSE) {
                        let r = self.pending[..pos].to_owned();
                        self.pending.drain(..pos + THINK_CLOSE.len());
                        self.phase = Phase::Content;
                        if !r.is_empty() {
                            push_opt(&mut out.reasoning, &r);
                        }
                        continue;
                    }
                    let keep = if finished {
                        0
                    } else {
                        held_tail(&self.pending, THINK_CLOSE)
                    };
                    let cut = self.pending.len() - keep;
                    if cut > 0 {
                        let r: String = self.pending.drain(..cut).collect();
                        push_opt(&mut out.reasoning, &r);
                    }
                    break;
                }
                Phase::Content => {
                    if !self.parse_tools {
                        if !self.pending.is_empty() {
                            let c = std::mem::take(&mut self.pending);
                            push_opt(&mut out.content, &c);
                        }
                        break;
                    }
                    if let Some(pos) = self.pending.find(TOOL_CALLS_TAG) {
                        let c = self.pending[..pos].to_owned();
                        self.tool_buf.push_str(&self.pending[pos..]);
                        self.pending.clear();
                        self.phase = Phase::Tools;
                        if !c.is_empty() {
                            push_opt(&mut out.content, &c);
                        }
                        continue;
                    }
                    let keep = if finished {
                        0
                    } else {
                        held_tail(&self.pending, TOOL_CALLS_TAG)
                    };
                    let cut = self.pending.len() - keep;
                    if cut > 0 {
                        let c: String = self.pending.drain(..cut).collect();
                        push_opt(&mut out.content, &c);
                    }
                    break;
                }
                Phase::Tools => {
                    if !self.pending.is_empty() {
                        self.tool_buf.push_str(&self.pending);
                        self.pending.clear();
                    }
                    if finished {
                        let (_, raw_calls) = split_tool_calls(&self.tool_buf);
                        self.tool_buf.clear();
                        if !self.strip_calls {
                            for (i, (name, args)) in raw_calls.into_iter().enumerate() {
                                let id = self.call_id(i);
                                out.tool_calls.push(DeltaToolCall {
                                    index: i as i32,
                                    id: Some(id),
                                    kind: Some("function"),
                                    name: Some(name),
                                    arguments: Some(args),
                                });
                            }
                        }
                    }
                    break;
                }
            }
        }

        (!out.is_empty()).then_some(out)
    }
}

fn push_opt(slot: &mut Option<String>, s: &str) {
    slot.get_or_insert_with(String::new).push_str(s);
}

/// Length of the longest suffix of `haystack` that is a proper prefix of `needle`.
fn held_tail(haystack: &str, needle: &str) -> usize {
    let max_len = (needle.len() - 1).min(haystack.len());
    for len in (1..=max_len).rev() {
        let start = haystack.len() - len;
        if haystack.is_char_boundary(start) && needle.starts_with(&haystack[start..]) {
            return len;
        }
    }
    0
}

/// Split content before the first `[TOOL_CALLS]` and parse one or more
/// `[TOOL_CALLS]name[ARGS]{...}` segments (also accepts legacy Mistral JSON-array `[TOOL_CALLS][{...}]`).
fn split_tool_calls(text: &str) -> (String, Vec<(String, String)>) {
    let Some(first) = text.find(TOOL_CALLS_TAG) else {
        return (text.to_owned(), Vec::new());
    };
    let normal = text[..first].to_owned();
    let tail = &text[first..];
    let mut calls = Vec::new();
    for seg in tail.split(TOOL_CALLS_TAG).skip(1) {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        if let Some((name, args)) = seg.split_once(ARGS_TAG) {
            let name = name.trim().to_owned();
            let args = args.trim();
            let args = if args.is_empty() {
                "{}".to_owned()
            } else {
                args.to_owned()
            };
            if !name.is_empty() {
                calls.push((name, args));
            }
        } else if seg.starts_with('[') {
            if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(seg) {
                for item in arr {
                    if let Some(name) = item.get("name").and_then(Value::as_str) {
                        let args = match item.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => v.to_string(),
                            None => "{}".to_owned(),
                        };
                        calls.push((name.to_owned(), args));
                    }
                }
            }
        }
    }
    (normal, calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forced_tools_use_native_tokens_and_declared_names() {
        use crate::detok::ByteCodec;
        use saber_model::nemochonk::special;
        use serde_json::json;
        let tools = [
            json!({"function":{"name":"a"}}),
            json!({"function":{"name":"b"}}),
        ];
        let prefix =
            |choice: Value, ts: &[Value]| forced_prefix(Some(&choice), Some(ts), &ByteCodec);
        let required = json!("required");
        let one = prefix(required.clone(), &tools[..1]).unwrap().unwrap();
        assert!(one.after_tokens.is_empty());
        assert_eq!(
            one.tokens,
            [special::TOOL_CALLS, b'a' as u32, special::ARGS]
        );
        assert_eq!(
            prefix(required.clone(), &tools).unwrap().unwrap().tokens,
            [special::TOOL_CALLS]
        );
        let named = json!({"type":"function","function":{"name":"b"}});
        assert_eq!(
            prefix(named.clone(), &tools).unwrap().unwrap().tokens,
            [special::TOOL_CALLS, b'b' as u32, special::ARGS]
        );
        assert!(prefix(named, &tools[..1]).is_err());
        assert!(prefix(required, &[]).is_err());
        assert!(prefix(json!("auto"), &tools).unwrap().is_none());
        assert!(prefix(json!("none"), &tools).unwrap().is_none());
    }

    const SAMPLE: &str =
        "[THINK]step 1\nstep 2[/THINK]Sure![TOOL_CALLS]get_weather[ARGS]{\"city\":\"Berlin\"}[TOOL_CALLS]get_time[ARGS]{\"tz\":\"CET\"}";

    #[test]
    fn non_streaming_parses_think_content_and_multi_tools() {
        let mut p = Mistral5Parse::new(true, true, false);
        let (r, c, calls) = p.parse(SAMPLE);
        assert_eq!(r.as_deref(), Some("step 1\nstep 2"));
        assert_eq!(c.as_deref(), Some("Sure!"));
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"city":"Berlin"}"#);
        assert_eq!(calls[1].name, "get_time");
        assert_eq!(calls[1].arguments, r#"{"tz":"CET"}"#);
    }

    #[test]
    fn streaming_matches_non_streaming_for_all_chunk_sizes() {
        let mut whole = Mistral5Parse::new(true, true, false);
        let (r0, c0, k0) = whole.parse(SAMPLE);
        for step in 1..=9 {
            let mut p = Mistral5Parse::new(true, true, false);
            let (mut r, mut c, mut k) = (String::new(), String::new(), Vec::new());
            let chars: Vec<char> = SAMPLE.chars().collect();
            let pieces: Vec<String> = chars.chunks(step).map(|w| w.iter().collect()).collect();
            for (i, piece) in pieces.iter().enumerate() {
                if let Some(d) = p.parse_delta(piece, i + 1 == pieces.len()) {
                    r.push_str(d.reasoning.as_deref().unwrap_or(""));
                    c.push_str(d.content.as_deref().unwrap_or(""));
                    k.extend(d.tool_calls);
                }
            }
            assert_eq!(Some(r), r0.clone(), "reasoning mismatch at step {step}");
            assert_eq!(Some(c), c0.clone(), "content mismatch at step {step}");
            assert_eq!(k.len(), k0.len(), "tool count mismatch at step {step}");
            for (got, want) in k.iter().zip(k0.iter()) {
                assert_eq!(got.name.as_deref(), Some(want.name.as_str()));
                assert_eq!(got.arguments.as_deref(), Some(want.arguments.as_str()));
            }
        }
    }

    #[test]
    fn no_think_block_passes_content_straight_through() {
        let mut p = Mistral5Parse::new(true, true, false);
        let (r, c, calls) = p.parse("Plain answer without thinking.");
        assert_eq!(r, None);
        assert_eq!(c.as_deref(), Some("Plain answer without thinking."));
        assert!(calls.is_empty());
    }

    #[test]
    fn truncated_reasoning_never_reaches_content_or_tools() {
        let mut p = Mistral5Parse::new(true, true, false);
        let partial = "[THINK]unfinished[TOOL_CALLS]lookup[ARGS]{}[/TH";
        let (reasoning, content, calls) = p.parse(partial);
        assert!(reasoning.is_some());
        assert!(content.is_none() && calls.is_empty());
        for (part, done) in [("[TH", false), (&partial[3..], true)] {
            if let Some(delta) = p.parse_delta(part, done) {
                assert!(delta.content.is_none() && delta.tool_calls.is_empty());
            }
        }
    }

    #[test]
    fn preclosed_generation_accepts_immediate_tool_calls() {
        let mut p = Mistral5Parse::new(true, true, false);
        let (reasoning, content, calls) = p.parse("[TOOL_CALLS]lookup[ARGS]{}");
        assert!(reasoning.is_none() && content.is_none());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "lookup");
    }
}
