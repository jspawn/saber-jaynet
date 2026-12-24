//! QW4-WP5: the Qwen4-35B-A3B serve plane (`model_type: qwen4_moe`).
//!
//! Selected by the CHECKPOINT (`saber_model::qwen4chat::is_qwen4_checkpoint`), never by a flag; a
//! Flash-Next or 27B boot never constructs any of this, so their planes are unchanged byte for byte
//! (their `ServerState::qwen4` is `None`, the default).
//!
//! * [`Qwen4Renderer`] -- the prompt ids come from the model's own segment encoding
//!   (`saber_model::qwen4chat`), not from a rendered string: [`crate::state::ChatRenderer::render_ids`].
//! * [`Qwen4Codec`] -- `tiktoken.model`, no normalizer; `/v1/completions` prompts recognize special
//!   names (the model tokenizer's `encode` default), decode replaces invalid UTF-8.
//! * [`Qwen4Plane`] -- the card's sampling defaults by mode (thinking 1.0 / 0.95 / 20, presence 0;
//!   effort `off` 0.7 / 0.8 / 20, presence 1.5) and output budgets (reasoning 262,144 + response
//!   131,072 when a request names none).
//! * [`Qwen4Parse`] -- the reply: reasoning up to `</think>` (the generation prompt already opened
//!   `<think>`; effort `off` closed it), then the model's tool-call detector on the rest (calls whole,
//!   typed by the request's schema, content = the text before the first `<tool_call>`).

use std::sync::Arc;

use serde_json::{Map, Value};

use saber_model::qwen4chat::{self, Effort, EncodeOptions, Qwen4Bpe, ToolStream};

use crate::detok::TextCodec;
use crate::engine::TokenId;
use crate::parse::{DeltaMessage, DeltaToolCall, IdSource, RandomIds, ToolCall};
use crate::protocol::ApiError;
use crate::sampling::DefaultSampling;
use crate::state::ChatRenderer;

/// The model card's recommended output budget for the reasoning (`README.md`, "Adequate Output
/// Length").
pub const MAX_REASONING_TOKENS: usize = 262_144;
/// ... and for the final response.
pub const MAX_RESPONSE_TOKENS: usize = 131_072;

/// The plane's per-mode defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen4Plane {
    pub thinking: DefaultSampling,
    pub thinking_presence_penalty: f32,
    pub off: DefaultSampling,
    pub off_presence_penalty: f32,
    /// The implicit `max_tokens` with thinking on (reasoning + response) and off (response).
    pub max_output_thinking: usize,
    pub max_output_off: usize,
}

impl Qwen4Plane {
    /// The card's values; `thinking` is `generation_config.json`'s (1.0 / 0.95 / 20).
    #[must_use]
    pub fn card(thinking: DefaultSampling) -> Self {
        Self {
            thinking,
            thinking_presence_penalty: 0.0,
            off: DefaultSampling {
                temperature: 0.7,
                top_p: 0.8,
                top_k: 20,
                min_p: 0.0,
                repetition_penalty: 1.0,
            },
            off_presence_penalty: 1.5,
            max_output_thinking: MAX_REASONING_TOKENS + MAX_RESPONSE_TOKENS,
            max_output_off: MAX_RESPONSE_TOKENS,
        }
    }

    /// `(defaults, presence penalty, implicit max_tokens)` for an effort.
    #[must_use]
    pub fn for_effort(&self, effort: Effort) -> (DefaultSampling, f32, usize) {
        if effort == Effort::Off {
            (self.off, self.off_presence_penalty, self.max_output_off)
        } else {
            (
                self.thinking,
                self.thinking_presence_penalty,
                self.max_output_thinking,
            )
        }
    }
}

/// The request's effort from its template kwargs (`chat_template_kwargs` + the top-level
/// `reasoning_effort`); an invalid pair is the request's 400.
pub fn effort_of(kwargs: &Map<String, Value>) -> Result<Effort, ApiError> {
    qwen4chat::effective_effort(
        kwargs.get("enable_thinking"),
        kwargs.get("reasoning_effort"),
    )
    .map_err(|e| ApiError::bad_request(e.to_string(), None))
}

/// The prompt encoder.
#[derive(Debug, Clone)]
pub struct Qwen4Renderer {
    bpe: Arc<Qwen4Bpe>,
}

impl Qwen4Renderer {
    #[must_use]
    pub fn new(bpe: Arc<Qwen4Bpe>) -> Self {
        Self { bpe }
    }
}

impl ChatRenderer for Qwen4Renderer {
    fn render(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, ApiError> {
        qwen4chat::render_string(
            messages,
            tools,
            &EncodeOptions::from_kwargs(kwargs, add_generation_prompt),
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
            qwen4chat::render_ids(
                &self.bpe,
                messages,
                tools,
                &EncodeOptions::from_kwargs(kwargs, add_generation_prompt),
            )
            .map_err(|e| ApiError::bad_request(e.to_string(), None)),
        )
    }
}

/// The text codec.
#[derive(Debug, Clone)]
pub struct Qwen4Codec {
    bpe: Arc<Qwen4Bpe>,
}

impl Qwen4Codec {
    #[must_use]
    pub fn new(bpe: Arc<Qwen4Bpe>) -> Self {
        Self { bpe }
    }
}

impl TextCodec for Qwen4Codec {
    fn encode(&self, text: &str) -> Result<Vec<TokenId>, ApiError> {
        self.bpe
            .encode_with_specials(text)
            .map_err(|e| ApiError::internal(format!("tokenizer: {e}")))
    }

    fn decode(&self, ids: &[TokenId], skip_special_tokens: bool) -> String {
        self.bpe.decode(ids, skip_special_tokens)
    }
}

/// The longest tail of `text` that is a proper prefix of `tag`.
fn held_tail(text: &str, tag: &str) -> usize {
    let max = (tag.len() - 1).min(text.len());
    (1..=max)
        .rev()
        .find(|&n| {
            text.is_char_boundary(text.len() - n) && tag.starts_with(&text[text.len() - n..])
        })
        .unwrap_or(0)
}

/// One choice's reply parser on the Qwen4 plane.
#[derive(Debug)]
pub struct Qwen4Parse {
    /// The reasoning phase runs (a reasoning parser is on and the effort is not `off`).
    reasoning: bool,
    /// The tool detector runs (a tool parser is constructed).
    tool: bool,
    tools: Vec<Value>,
    /// Calls never reach the client (`tool_choice: "none"` or no `tools`); markup still cut.
    strip_calls: bool,
    // streaming state
    in_reasoning: bool,
    pending: String,
    stream: ToolStream,
    ids: Vec<String>,
}

impl Qwen4Parse {
    #[must_use]
    pub fn new(reasoning: bool, tool: bool, tools: Vec<Value>, strip_calls: bool) -> Self {
        Self {
            reasoning,
            tool,
            tools,
            strip_calls,
            in_reasoning: reasoning,
            pending: String::new(),
            stream: ToolStream::new(),
            ids: Vec::new(),
        }
    }

    fn call_id(&mut self, index: usize) -> String {
        while self.ids.len() <= index {
            self.ids.push(RandomIds.tool_call_id());
        }
        self.ids[index].clone()
    }

    /// The non-streaming reply: `(reasoning, content, tool_calls)`.
    pub fn parse(&mut self, text: &str) -> (Option<String>, Option<String>, Vec<ToolCall>) {
        let (reasoning, rest) = if self.reasoning {
            match text.find(qwen4chat::encoder::THINK_C) {
                Some(p) => (
                    Some(text[..p].to_owned()),
                    &text[p + qwen4chat::encoder::THINK_C.len()..],
                ),
                None => (Some(text.to_owned()), ""),
            }
        } else {
            (None, text)
        };
        let reasoning = reasoning.filter(|r| !r.is_empty());
        if !self.tool {
            return (
                reasoning,
                (!rest.is_empty()).then(|| rest.to_owned()),
                Vec::new(),
            );
        }
        let (normal, calls) = qwen4chat::detect(rest, &self.tools);
        if calls.is_empty() || self.strip_calls {
            return (
                reasoning,
                (!normal.is_empty()).then_some(normal),
                Vec::new(),
            );
        }
        let content = (!normal.trim().is_empty()).then_some(normal);
        let calls = calls
            .iter()
            .enumerate()
            .map(|(i, c)| ToolCall {
                id: self.call_id(i),
                name: c.name.clone(),
                arguments: c.arguments_json(),
            })
            .collect();
        (reasoning, content, calls)
    }

    fn content_delta(&mut self, text: &str, finished: bool, out: &mut DeltaMessage) {
        if !self.tool {
            if !text.is_empty() {
                push(&mut out.content, text);
            }
            return;
        }
        let mut d = self.stream.push(text, &self.tools);
        if finished {
            let f = self.stream.finish(&self.tools);
            d.normal_text.push_str(&f.normal_text);
            d.calls.extend(f.calls);
        }
        if !d.normal_text.is_empty() {
            push(&mut out.content, &d.normal_text);
        }
        if !self.strip_calls {
            for (i, c) in d.calls {
                let id = self.call_id(i);
                out.tool_calls.push(DeltaToolCall {
                    index: i as i32,
                    id: Some(id),
                    kind: Some("function"),
                    name: Some(c.name.clone()),
                    arguments: Some(c.arguments_json()),
                });
            }
        }
    }

    /// One step's text, streaming; `finished` on the last step.
    pub fn parse_delta(&mut self, delta_text: &str, finished: bool) -> Option<DeltaMessage> {
        let mut out = DeltaMessage::default();
        let mut text = delta_text.to_owned();
        if self.in_reasoning {
            self.pending.push_str(&text);
            text = String::new();
            let tag = qwen4chat::encoder::THINK_C;
            if let Some(p) = self.pending.find(tag) {
                let r = self.pending[..p].to_owned();
                text = self.pending[p + tag.len()..].to_owned();
                self.pending.clear();
                self.in_reasoning = false;
                if !r.is_empty() {
                    push(&mut out.reasoning, &r);
                }
            } else {
                let keep = if finished {
                    0
                } else {
                    held_tail(&self.pending, tag)
                };
                let cut = self.pending.len() - keep;
                if cut > 0 {
                    let r: String = self.pending.drain(..cut).collect();
                    push(&mut out.reasoning, &r);
                }
            }
        }
        if !self.in_reasoning {
            self.content_delta(&text, finished, &mut out);
        }
        (!out.is_empty()).then_some(out)
    }
}

fn push(slot: &mut Option<String>, s: &str) {
    slot.get_or_insert_with(String::new).push_str(s);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Vec<Value> {
        vec![
            json!({"type": "function", "function": {"name": "f", "parameters": {
            "properties": {"n": {"type": "integer"}, "s": {"type": "string"}}}}}),
        ]
    }

    const REPLY: &str = "plan it</think>Calling.<tool_call>\n<function=f>\n<parameter=n>\n5.0\n</parameter>\n<parameter=s>\n007\n</parameter>\n</function>\n</tool_call>";

    #[test]
    fn non_streaming_splits_reasoning_content_and_typed_calls() {
        let mut p = Qwen4Parse::new(true, true, tools(), false);
        let (r, c, calls) = p.parse(REPLY);
        assert_eq!(r.as_deref(), Some("plan it"));
        assert_eq!(c.as_deref(), Some("Calling."));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, r#"{"n": 5, "s": "007"}"#);
        // effort off: no reasoning phase, all of it is the content half
        let mut off = Qwen4Parse::new(false, true, tools(), false);
        let (r, c, _) = off.parse("hello");
        assert_eq!((r, c.as_deref()), (None, Some("hello")));
        // strip: markup cut, no calls
        let mut s = Qwen4Parse::new(true, true, Vec::new(), true);
        let (_, c, calls) = s.parse(REPLY);
        assert!(calls.is_empty());
        assert_eq!(c.as_deref(), Some("Calling."));
    }

    #[test]
    fn streaming_equals_non_streaming_at_every_cut() {
        let mut whole = Qwen4Parse::new(true, true, tools(), false);
        let (r0, c0, k0) = whole.parse(REPLY);
        for step in 1..9 {
            let mut p = Qwen4Parse::new(true, true, tools(), false);
            let (mut r, mut c, mut k) = (String::new(), String::new(), Vec::new());
            let chars: Vec<char> = REPLY.chars().collect();
            let pieces: Vec<String> = chars.chunks(step).map(|w| w.iter().collect()).collect();
            for (i, piece) in pieces.iter().enumerate() {
                if let Some(d) = p.parse_delta(piece, i + 1 == pieces.len()) {
                    r.push_str(d.reasoning.as_deref().unwrap_or(""));
                    c.push_str(d.content.as_deref().unwrap_or(""));
                    k.extend(d.tool_calls);
                }
            }
            assert_eq!(Some(r), r0.clone(), "step {step}");
            assert_eq!(Some(c), c0.clone(), "step {step}");
            assert_eq!(k.len(), k0.len());
            assert_eq!(k[0].arguments.as_deref(), Some(k0[0].arguments.as_str()));
        }
    }

    #[test]
    fn qwen4_boolean_arguments_require_explicit_boolean_schema() {
        let tools = vec![json!({"type": "function", "function": {
            "name": "bfcl.github_star",
            "parameters": {"type": "object", "properties": {
                "aligned": {"type": "boolean"},
                "text": {"type": "string"},
                "union": {"type": ["boolean", "string"]},
                "choice": {"anyOf": [{"type": "boolean"}, {"type": "string"}]},
                "enum_only": {"enum": [true, false]}
            }}
        }})];
        for (name, raw, expected) in [
            ("aligned", "True", json!(true)),
            ("aligned", "False", json!(false)),
            ("aligned", "true", json!(true)),
            ("aligned", "false", json!(false)),
            ("aligned", r#""True""#, json!(r#""True""#)),
            ("aligned", "1", json!("1")),
            ("aligned", "TRUE", json!("TRUE")),
            ("text", "True", json!("True")),
            ("union", "False", json!("False")),
            ("choice", "True", json!("True")),
            ("enum_only", "True", json!("True")),
            ("unknown", "True", json!("True")),
        ] {
            let reply = format!(
                "<tool_call>\n<function=bfcl.github_star>\n<parameter={name}>\n{raw}\n</parameter>\n</function>\n</tool_call>"
            );
            let mut parser = Qwen4Parse::new(false, true, tools.clone(), false);
            let (_, _, calls) = parser.parse(&reply);
            assert_eq!(calls.len(), 1);
            let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
            assert_eq!(args[name], expected, "{name}={raw}");
            let mut stream = Qwen4Parse::new(false, true, tools.clone(), false);
            let mut emitted = Vec::new();
            for (i, ch) in reply.chars().enumerate() {
                if let Some(delta) = stream.parse_delta(&ch.to_string(), i + 1 == reply.len()) {
                    emitted.extend(delta.tool_calls);
                }
            }
            assert_eq!(emitted.len(), 1);
            assert_eq!(emitted[0].arguments.as_ref(), Some(&calls[0].arguments));
        }
    }

    #[test]
    fn the_plane_defaults_follow_the_effort() {
        let p = Qwen4Plane::card(DefaultSampling {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            repetition_penalty: 1.0,
        });
        let (d, pres, max) = p.for_effort(Effort::Off);
        assert_eq!(
            (d.temperature, d.top_p, d.top_k, pres, max),
            (0.7, 0.8, 20, 1.5, 131_072)
        );
        let (d, pres, max) = p.for_effort(Effort::High);
        assert_eq!(
            (d.temperature, d.top_p, d.top_k, pres, max),
            (1.0, 0.95, 20, 0.0, 393_216)
        );
    }
}
