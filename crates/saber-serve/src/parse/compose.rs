//! What a SERVER does with the two parsers, per flag profile (workstream V9).
//!
//! The parsers in this module's parent are the classes; which of them a request meets is decided
//! one level up, by the server's flags. The reference server 0.27.1 composes them in
//! `upstream.parser.ParserManager.get_parser(tool_parser_name, reasoning_parser_name,
//! enable_auto_tools)`: the tool parser exists only with `--enable-auto-tool-choice` (a named
//! `--tool-call-parser` without it is never even looked up), the reasoning parser only with
//! `--reasoning-parser`, and a `DelegatingParser` runs whichever of the two there is. Before any of
//! that, `OnlineRenderer.render_chat_request` refuses a `tool_choice` the flags cannot serve.
//!
//! [`ServeParser`] is that composition, and the serve path calls nothing else. The four profiles:
//!
//! | profile | reasoning | tool parsing | non-streaming | streaming |
//! |---|---|---|---|---|
//! | prod (both) | `qwen3` | on | `extract_reasoning`, then `extract_tool_calls` on its content | the reasoning adapter until `</think>`, then the tool adapter on what follows |
//! | tool only | — | on | `extract_tool_calls` from CONTENT | the tool adapter from the first token |
//! | reasoning only | `qwen3` | off | `extract_reasoning` | the reasoning adapter, then the raw text |
//! | none | — | off | the raw text | the raw text |
//!
//! Before V9 the serve path ran the engine's SINGLE pass (`Qwen3Parser::parse` / `parse_delta`,
//! views A/B of `serve_corpus.py`) for prod's profile. Prod does not: it composes the two adapters,
//! and over this corpus that differs on 432 no-`tools` replies carrying tool markup (prod strips the
//! markup from `content`; the single pass left it in) and on 12 streamed replies (text after a tool
//! call, and where a malformed call's name and arguments are cut). The composition is what is
//! served now, for every profile.
//!
//! Gated case for case against prod's own composition by `tests/parser_config_corpus.rs` over the
//! corpus `the internal reference harness` records inside the prod image.

use serde_json::Value;

use super::{DeltaMessage, ParserOptions, Qwen3Parser, ToolCall, ToolChoice};
use crate::state::{ReasoningParserKind, ToolParserKind};

/// The server's parser flags, resolved (see `crate::state::ParserFlags`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParserProfile {
    pub reasoning: Option<ReasoningParserKind>,
    /// The tool parser the server CONSTRUCTS: `None` unless `--enable-auto-tool-choice`, as in
    /// the reference server, whatever `--tool-call-parser` says.
    pub tool: Option<ToolParserKind>,
}

impl ParserProfile {
    /// Prod's unit: `--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3`.
    pub const PROD: Self = Self {
        reasoning: Some(ReasoningParserKind::Qwen3),
        tool: Some(ToolParserKind::Qwen3Coder),
    };

    /// No parser at all — the reference server's own defaults.
    pub const NONE: Self = Self {
        reasoning: None,
        tool: None,
    };

    /// Whether tool calls are parsed at all (the reference server's `tool_parser_cls is not None`).
    pub fn tool_parsing(&self) -> bool {
        self.tool.is_some()
    }

    /// Whether any parser runs — the reference server's `parser_cls is not None`. Without one the detokenizer
    /// keeps the request's `skip_special_tokens` (default `true`); with one, the engine adapters'
    /// `adjust_request` sets it `false`.
    pub fn any(&self) -> bool {
        self.reasoning.is_some() || self.tool.is_some()
    }
}

/// The part of a request the parsers read.
#[derive(Debug, Clone, Copy)]
pub struct RequestShape<'a> {
    /// The request's `tools`, if it sent any.
    pub tools: Option<&'a [Value]>,
    /// The request's `tool_choice`, as sent (absent = `None`).
    pub tool_choice: Option<&'a Value>,
    /// `chat_template_kwargs.enable_thinking`, or the server's default when the request is silent.
    pub enable_thinking: bool,
    pub drop_tokens: &'a [String],
}

impl RequestShape<'_> {
    fn has_tools(&self) -> bool {
        self.tools.is_some_and(|t| !t.is_empty())
    }

    /// The protocol's own default: `tool_choice` absent with tools present is `"auto"`.
    fn effective_choice(&self) -> Option<&Value> {
        match self.tool_choice {
            Some(Value::Null) | None => None,
            Some(v) => Some(v),
        }
    }

    fn choice_is_none(&self) -> bool {
        self.effective_choice().and_then(Value::as_str) == Some("none")
    }
    /// Tool calls never reach the client when `tool_choice: "none"` or the request sent no `tools`.
    /// `"auto"`, `"required"`, and named function choices all allow parsed calls through.
    fn strips_tool_calls(&self) -> bool {
        self.choice_is_none() || !self.has_tools()
    }
}

/// `OnlineRenderer.render_chat_request`'s refusal of a `tool_choice` the flags cannot serve, with
/// The reference server's text (a 400 `BadRequestError`, no `param`).
///
/// Only when NO tool parser was constructed. `tool_choice` absent with `tools` present is the
/// protocol's `"auto"`, so a server without `--enable-auto-tool-choice` refuses every request that
/// sends tools and does not say `"none"`.
pub fn tool_choice_refusal(profile: &ParserProfile, shape: &RequestShape<'_>) -> Option<String> {
    if profile.tool_parsing() {
        return None;
    }
    let choice = match shape.effective_choice() {
        None if shape.has_tools() => Value::String("auto".to_owned()),
        None => return None,
        Some(v) => v.clone(),
    };
    match &choice {
        Value::String(s) if s == "none" => None,
        // `profile.tool` is `None` exactly when `--enable-auto-tool-choice` is off (the flags'
        // resolution guarantees a parser whenever it is on), so "auto" is always this refusal.
        Value::String(s) if s == "auto" => Some(
            "\"auto\" tool choice requires --enable-auto-tool-choice and --tool-call-parser to \
             be set"
                .to_owned(),
        ),
        Value::Object(o) => {
            let name = o
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or_default();
            Some(format!(
                "tool_choice=function \"{name}\" requires --tool-call-parser to be set"
            ))
        }
        Value::String(s) => Some(format!(
            "tool_choice=\"{s}\" requires --tool-call-parser to be set"
        )),
        other => Some(format!(
            "tool_choice={other} requires --tool-call-parser to be set"
        )),
    }
}

/// One choice's parser, as the server composes it for a profile and a request — the reference server's
/// `DelegatingParser` over the reasoning adapter and the tool adapter, either of which may be
/// absent.
#[derive(Debug)]
pub struct ServeParser {
    /// Inkling's typed blocks are parsed together non-streaming, preserving the
    /// delimiters between a JSON tool body and a following text block.
    single: Option<Qwen3Parser>,
    /// The reasoning adapter, with `skip_tool_parsing`, in the request's initial state.
    reasoning: Option<Qwen3Parser>,
    /// The tool adapter: the engine started in CONTENT state, fed what the reasoning phase left.
    tool: Option<Qwen3Parser>,
    /// `StreamState.reasoning_ended`. True from the start when there is no reasoning parser or the
    /// generation prompt already closed the think block (`enable_thinking: false`), which is what
    /// `parse_delta`'s one prompt check decides.
    ended: bool,
    /// `StreamState.tool_call_text_started`.
    tool_started: bool,
    /// Tool calls never reach the client: `tool_choice: "none"`, or a request without `tools` (the
    /// adapter still parses the markup out of `content`; the calls are dropped).
    strip_calls: bool,
    /// QW4-WP5: the Qwen4-35B-A3B plane's parser; when set it answers every call (the qwen3
    /// adapters above are not constructed).
    qwen4: Option<crate::qwen4::Qwen4Parse>,
    /// Mistral 5 / NemoChonk parser (`[THINK]...[/THINK]` + `[TOOL_CALLS]name[ARGS]{...}`).
    mistral5: Option<crate::nemochonk::Mistral5Parse>,
}

impl ServeParser {
    /// QW4-WP5: the Qwen4 plane's composition. The profile's flags still decide which phase runs
    /// (a reasoning parser -> the reasoning phase unless the effort is `off`; a tool parser -> the
    /// model's detector), with the same `tool_choice` / no-`tools` stripping.
    pub fn new_qwen4(profile: &ParserProfile, shape: &RequestShape<'_>) -> Option<Self> {
        if !profile.any() {
            return None;
        }
        let tools: Vec<Value> = shape.tools.map(<[Value]>::to_vec).unwrap_or_default();
        let strip_calls = shape.strips_tool_calls();
        Some(Self {
            single: None,
            reasoning: None,
            tool: None,
            ended: true,
            tool_started: true,
            strip_calls,
            qwen4: Some(crate::qwen4::Qwen4Parse::new(
                profile.reasoning.is_some() && shape.enable_thinking,
                profile.tool.is_some(),
                tools,
                strip_calls,
            )),
            mistral5: None,
        })
    }

    /// `None` when the profile has no parser: the reply is the raw text.
    pub fn new(profile: &ParserProfile, shape: &RequestShape<'_>) -> Option<Self> {
        if !profile.any() {
            return None;
        }
        if profile.reasoning == Some(ReasoningParserKind::Mistral5)
            || profile.tool == Some(ToolParserKind::Mistral5)
        {
            let strip_calls = shape.strips_tool_calls();
            return Some(Self {
                single: None,
                reasoning: None,
                tool: None,
                ended: true,
                tool_started: true,
                strip_calls,
                qwen4: None,
                mistral5: Some(crate::nemochonk::Mistral5Parse::new(
                    profile.reasoning == Some(ReasoningParserKind::Mistral5),
                    profile.tool == Some(ToolParserKind::Mistral5),
                    strip_calls,
                )),
            });
        }
        let tools: Vec<Value> = shape.tools.map(<[Value]>::to_vec).unwrap_or_default();
        let choice = if shape.choice_is_none() {
            ToolChoice::None
        } else {
            ToolChoice::Auto
        };
        let single = (profile.reasoning == Some(ReasoningParserKind::Inkling)
            && profile.tool == Some(ToolParserKind::Inkling))
        .then(|| {
            Qwen3Parser::inkling(ParserOptions {
                enable_thinking: true,
                tools: tools.clone(),
                tool_choice: choice,
                drop_tokens: shape.drop_tokens.to_vec(),
                skip_tool_parsing: false,
            })
        });
        let reasoning = profile.reasoning.map(|kind| {
            let options = ParserOptions {
                enable_thinking: shape.enable_thinking,
                tools: Vec::new(),
                tool_choice: ToolChoice::Auto,
                drop_tokens: shape.drop_tokens.to_vec(),
                skip_tool_parsing: true,
            };
            match kind {
                ReasoningParserKind::Qwen3 => Qwen3Parser::new(options),
                ReasoningParserKind::Inkling | ReasoningParserKind::Mistral5 => {
                    Qwen3Parser::inkling(options)
                }
            }
        });
        let tool = profile.tool.map(|kind| {
            let options = ParserOptions {
                enable_thinking: false,
                tools,
                tool_choice: choice,
                drop_tokens: shape.drop_tokens.to_vec(),
                skip_tool_parsing: false,
            };
            match kind {
                ToolParserKind::Qwen3Coder => Qwen3Parser::new(options),
                ToolParserKind::Inkling | ToolParserKind::Mistral5 => {
                    Qwen3Parser::inkling(options)
                }
            }
        });
        Some(Self {
            single,
            ended: reasoning.is_none()
                || (!shape.enable_thinking
                    && profile.reasoning == Some(ReasoningParserKind::Qwen3)),
            reasoning,
            tool,
            tool_started: false,
            strip_calls: shape.strips_tool_calls(),
            qwen4: None,
            mistral5: None,
        })
    }

    /// The non-streaming reply: `(reasoning, content, tool_calls)` after the reference server's
    /// `DelegatingParser.parse` AND the message branch of `chat_completion_full_generator`.
    pub fn parse(&mut self, text: &str) -> (Option<String>, Option<String>, Vec<ToolCall>) {
        if let Some(q) = self.qwen4.as_mut() {
            return q.parse(text);
        }
        if let Some(m) = self.mistral5.as_mut() {
            return m.parse(text);
        }
        if let Some(single) = self.single.as_mut() {
            let (reasoning, content, calls) = single.parse(text);
            let calls = if self.strip_calls { Vec::new() } else { calls };
            let content = content.filter(|c| !c.trim().is_empty() || calls.is_empty());
            return (reasoning, content, calls);
        }
        let (reasoning, content) = match self.reasoning.as_mut() {
            Some(r) => r.extract_reasoning(text),
            None => (None, Some(text.to_owned())),
        };
        let Some(tool) = self.tool.as_mut() else {
            return (reasoning, content, Vec::new());
        };
        let info = tool.extract_tool_calls(content.as_deref().unwrap_or_default());
        if !info.tools_called {
            return (reasoning, info.content, Vec::new());
        }
        let content = info.content.filter(|c| !c.trim().is_empty());
        let calls = if self.strip_calls {
            Vec::new()
        } else {
            info.tool_calls
        };
        (reasoning, content, calls)
    }

    /// One engine step's text, streaming (the reference server's `DelegatingParser.parse_delta`); `finished` on the
    /// last step.
    pub fn parse_delta(&mut self, delta_text: &str, finished: bool) -> Option<DeltaMessage> {
        if let Some(q) = self.qwen4.as_mut() {
            return q.parse_delta(delta_text, finished);
        }
        if let Some(m) = self.mistral5.as_mut() {
            return m.parse_delta(delta_text, finished);
        }
        let mut delta: Option<DeltaMessage> = None;
        let mut transitioned = false;
        // What the tool phase is fed if it starts in this step: the whole text so far when there
        // was no reasoning phase, the reasoning phase's content (plus its flush) when it just ended.
        let mut tool_text = delta_text.to_owned();

        if !self.ended {
            if let Some(r) = self.reasoning.as_mut() {
                delta = r.extract_reasoning_streaming(delta_text);
                if r.reasoning_ended() {
                    self.ended = true;
                    transitioned = true;
                    let flush = r.finish_streaming();
                    if self.tool.is_some() {
                        tool_text = delta
                            .as_ref()
                            .and_then(|d| d.content.clone())
                            .unwrap_or_default()
                            + &flush.and_then(|f| f.content).unwrap_or_default();
                        if let Some(d) = delta.as_mut() {
                            d.content = None;
                        }
                    } else {
                        delta = merge(delta, flush);
                    }
                }
            }
        }

        if self.ended {
            if let Some(tool) = self.tool.as_mut() {
                let fed = if self.tool_started {
                    delta_text.to_owned()
                } else {
                    self.tool_started = true;
                    tool_text
                };
                let reasoning_from_batch = delta.as_ref().and_then(|d| d.reasoning.clone());
                let mut tool_delta = tool.extract_tool_calls_streaming(&fed);
                if self.strip_calls {
                    if let Some(d) = tool_delta.as_mut() {
                        d.tool_calls.clear();
                    }
                }
                if let Some(r) = reasoning_from_batch {
                    match tool_delta.as_mut() {
                        None => {
                            tool_delta = Some(DeltaMessage {
                                reasoning: Some(r),
                                ..DeltaMessage::default()
                            });
                        }
                        Some(d) if d.reasoning.is_none() => d.reasoning = Some(r),
                        Some(_) => {}
                    }
                }
                delta = tool_delta;
            } else if !transitioned {
                // No phase active: the raw text, as content.
                delta = Some(DeltaMessage {
                    content: Some(delta_text.to_owned()),
                    ..DeltaMessage::default()
                });
            }
        }

        if finished {
            if !self.ended {
                if let Some(r) = self.reasoning.as_mut() {
                    delta = merge(delta, r.finish_streaming());
                }
            }
            if let Some(tool) = self.tool.as_mut() {
                // `finalize_generation`'s `_append_unstreamed_tool_args`: the step's last tool
                // call gets `arguments or ""` (the engine adapters stream every argument, so the
                // remainder is empty) — which is how a name-only delta reaches the wire as `""`.
                if let Some(last) = delta.as_mut().and_then(|d| d.tool_calls.last_mut()) {
                    last.arguments = Some(last.arguments.take().unwrap_or_default());
                }
                // The flush is merged as it comes: prod strips a no-`tools` request's calls from
                // the steps' deltas but not from `_flush_engine_parsers`' (measured, V9 corpus).
                delta = merge(delta, tool.finish_streaming());
            }
        }
        delta
    }
}

/// `_flush_engine_parsers`' merge of a flush into the step's own delta.
fn merge(delta: Option<DeltaMessage>, flush: Option<DeltaMessage>) -> Option<DeltaMessage> {
    let Some(flush) = flush else {
        return delta;
    };
    let Some(mut delta) = delta else {
        return Some(flush);
    };
    if let Some(c) = flush.content {
        delta.content = Some(delta.content.unwrap_or_default() + &c);
    }
    if let Some(r) = flush.reasoning {
        delta.reasoning = Some(delta.reasoning.unwrap_or_default() + &r);
    }
    delta.tool_calls.extend(flush.tool_calls);
    Some(delta)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;

    use super::*;

    fn inkling_profile() -> ParserProfile {
        ParserProfile {
            reasoning: Some(ReasoningParserKind::Inkling),
            tool: Some(ToolParserKind::Inkling),
        }
    }

    fn tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    }
                }
            }
        })]
    }

    fn calc_tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "calculator",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}}
                }
            }
        })]
    }

    fn shape(tools: &[Value], enable_thinking: bool) -> RequestShape<'_> {
        RequestShape {
            tools: Some(tools),
            tool_choice: None,
            enable_thinking,
            drop_tokens: &[],
        }
    }

    const OUTPUT: &str = concat!(
        "<|message_model|><|content_thinking|>Think.<|end_message|>",
        "<|message_model|><|content_text|>Before<|end_message|>",
        "<|message_model|>get_weather<|content_invoke_tool_json|>",
        "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"days\":2}}",
        "<|end_message|>",
        "<|message_model|><|content_text|>After<|end_message|>",
        "<|content_model_end_sampling|>"
    );

    #[test]
    fn inkling_nonstreaming_splits_reasoning_text_and_typed_tool_args() {
        let tools = tools();
        let mut parser = ServeParser::new(&inkling_profile(), &shape(&tools, true)).unwrap();
        let (reasoning, content, calls) = parser.parse(OUTPUT);
        assert_eq!(reasoning.as_deref(), Some("Think."));
        assert_eq!(content.as_deref(), Some("BeforeAfter"));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].arguments).unwrap(),
            json!({"city": "Paris", "days": 2})
        );
    }

    #[test]
    fn inkling_streaming_matches_nonstreaming_across_marker_splits() {
        let tools = tools();
        let mut parser = ServeParser::new(&inkling_profile(), &shape(&tools, true)).unwrap();
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls: BTreeMap<i32, (Option<String>, String)> = BTreeMap::new();
        for chunk in OUTPUT.as_bytes().chunks(7) {
            let text = std::str::from_utf8(chunk).unwrap();
            let finished = text.ends_with("<|content_model_end_sampling|>");
            let Some(delta) = parser.parse_delta(text, finished) else {
                continue;
            };
            reasoning.push_str(&delta.reasoning.unwrap_or_default());
            content.push_str(&delta.content.unwrap_or_default());
            for call in delta.tool_calls {
                let entry = calls.entry(call.index).or_default();
                if call.name.is_some() {
                    entry.0 = call.name;
                }
                entry.1.push_str(&call.arguments.unwrap_or_default());
            }
        }
        assert_eq!(reasoning, "Think.");
        assert_eq!(content, "BeforeAfter");
        assert_eq!(calls.len(), 1);
        let (name, arguments) = calls.remove(&0).unwrap();
        assert_eq!(name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&arguments).unwrap(),
            json!({"city": "Paris", "days": 2})
        );
    }

    #[test]
    fn inkling_still_parses_explicit_blocks_when_thinking_is_disabled() {
        let tools = tools();
        let mut parser = ServeParser::new(&inkling_profile(), &shape(&tools, false)).unwrap();
        let (reasoning, content, calls) = parser.parse(concat!(
            "<|message_model|><|content_thinking|>Unexpected but framed.<|end_message|>",
            "<|message_model|><|content_text|>Answer<|end_message|>",
            "<|content_model_end_sampling|>"
        ));
        assert_eq!(reasoning.as_deref(), Some("Unexpected but framed."));
        assert_eq!(content.as_deref(), Some("Answer"));
        assert!(calls.is_empty());
    }

    const REPLY: &str = "Simple: 56.</think><tool_call>\n<function=calculator>\n<parameter=expression>\n7 * 8\n</parameter>\n</function>\n</tool_call>";

    #[test]
    fn required_and_named_tool_choice_do_not_strip_calls() {
        let ts = calc_tools();
        let named = json!({"type": "function", "function": {"name": "calculator"}});
        let required = json!("required");
        let auto = json!("auto");
        let none = json!("none");

        for (label, tc, expect_calls) in [
            ("auto", Some(&auto), 1usize),
            ("required", Some(&required), 1),
            ("named", Some(&named), 1),
            ("none", Some(&none), 0),
        ] {
            let shape = RequestShape {
                tools: Some(&ts),
                tool_choice: tc,
                enable_thinking: true,
                drop_tokens: &[],
            };
            // Qwen3Coder plane
            let mut p3 = ServeParser::new(&ParserProfile::PROD, &shape).expect("parser");
            let (_, _, calls3) = p3.parse(REPLY);
            assert_eq!(calls3.len(), expect_calls, "qwen3 non-stream {label}");
            let mut p3s = ServeParser::new(&ParserProfile::PROD, &shape).expect("parser");
            let d3 = p3s.parse_delta(REPLY, true).unwrap_or_default();
            assert_eq!(d3.tool_calls.len(), expect_calls, "qwen3 stream {label}");

            // Qwen4 plane
            let mut p4 = ServeParser::new_qwen4(&ParserProfile::PROD, &shape).expect("parser");
            let (_, _, calls4) = p4.parse(REPLY);
            assert_eq!(calls4.len(), expect_calls, "qwen4 non-stream {label}");
            let mut p4s = ServeParser::new_qwen4(&ParserProfile::PROD, &shape).expect("parser");
            let d4 = p4s.parse_delta(REPLY, true).unwrap_or_default();
            assert_eq!(d4.tool_calls.len(), expect_calls, "qwen4 stream {label}");
        }
    }
}
