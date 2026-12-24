//! Parsing what Qwen4-35B-A3B generates: the id-level assistant parser and the tool-call
//! detector (text level, non-streaming and streaming).
//!
//! **Id level** ([`parse_response_ids`]): the body after the generation prompt's
//! `<|im_start|>assistant\n` (the `<think>` prefill included, or not). Boundaries are CONTROL IDS,
//! never text: ids after the first `<|im_end|>` are dropped; a leading `<think>` id opens the
//! reasoning, closed by the first `</think>` id (absent = refused); the content is the text up to
//! the first `<tool_call>` id (empty = none); each call runs to the next `</tool_call>` id (absent =
//! refused) and its decoded inner text must be exactly
//! `\n<function=NAME>\n BODY </function>\n` (`\r\n` allowed); its parameters are
//! `<parameter=K>\nV\n</parameter>` blocks, each V JSON-decoded when it parses and kept as text
//! otherwise; text between calls is dropped.
//!
//! **Detector** ([`detect`], [`ToolStream`]): the same call grammar found in TEXT (`finditer`, not
//! anchored); the content is the text before the first `<tool_call>`; a parameter is typed by the
//! request's tool schema (`string` keeps the raw text; `integer` / `number` / `boolean` / `object`
//! / `array` / `null` keep the decoded JSON only when it has that type, else the raw text; no
//! schema = the decoded JSON when it parses); a call whose stripped name is empty is dropped.
//! Streaming emits each call once, whole, when its `</tool_call>` arrives, and holds back a tail
//! that could still become `<tool_call>`.

use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{Map, Value};

use crate::template::pysem::{py_str, py_strip};

use super::bpe::Qwen4Bpe;
use super::encoder::{IM_END, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O};
use super::pyjson::{self, PyJ};

static CALL_FULL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)\A<tool_call>\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n</tool_call>\z")
        .expect("CALL_FULL compiles")
});
static CALL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<tool_call>\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n</tool_call>")
        .expect("CALL compiles")
});
static PARAM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)(?:\A|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>")
        .expect("PARAM compiles")
});

/// A parsed call.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

/// A parsed assistant body.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedCall>,
}

/// A body the parser refuses.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("qwen4 response: {0}")]
pub struct ParseError(pub String);

/// `json.loads` or the raw text.
fn loads_or_raw(raw: &str) -> PyJ {
    pyjson::loads(raw).unwrap_or_else(|| PyJ::Str(raw.to_owned()))
}

/// The parameters in Python dict order (a repeated key keeps its first place, takes the last value).
fn parameters(body: &str, mut decode: impl FnMut(&str, &str) -> PyJ) -> Vec<(String, PyJ)> {
    let mut args: Vec<(String, PyJ)> = Vec::new();
    for c in PARAM.captures_iter(body) {
        let Ok(c) = c else { break };
        let key = c.get(1).map_or("", |m| m.as_str());
        let value = c.get(2).map_or("", |m| m.as_str());
        let v = decode(key, value);
        match args.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = v,
            None => args.push((key.to_owned(), v)),
        }
    }
    args
}

fn to_map(args: &[(String, PyJ)]) -> Map<String, Value> {
    args.iter()
        .map(|(k, v)| (k.clone(), pyjson::to_value(v)))
        .collect()
}

/// The id-level parser.
pub fn parse_response_ids(bpe: &Qwen4Bpe, ids: &[u32]) -> Result<ParsedResponse, ParseError> {
    let id = |name: &str| {
        bpe.special_id(name)
            .ok_or_else(|| ParseError(format!("{name} is not a control id")))
    };
    let (think_o, think_c, call_o, call_c, im_end) = (
        id(THINK_O)?,
        id(THINK_C)?,
        id(TOOL_CALL_O)?,
        id(TOOL_CALL_C)?,
        id(IM_END)?,
    );
    let ids = match ids.iter().position(|&i| i == im_end) {
        Some(p) => &ids[..p],
        None => ids,
    };
    let decode = |a: usize, b: usize| bpe.decode(&ids[a..b], false);
    let close_after = |tag: u32, name: &str, from: usize| {
        ids[from..]
            .iter()
            .position(|&i| i == tag)
            .map(|p| p + from)
            .ok_or_else(|| {
                ParseError(format!(
                    "incomplete assistant block: missing {name} control ID"
                ))
            })
    };
    let mut reasoning = None;
    let mut start = 0;
    if ids.first() == Some(&think_o) {
        let close = close_after(think_c, THINK_C, 1)?;
        reasoning = Some(decode(1, close));
        start = close + 1;
    }
    let next_open = |from: usize| {
        ids[from..]
            .iter()
            .position(|&i| i == call_o)
            .map_or(ids.len(), |p| p + from)
    };
    let first = next_open(start);
    let prefix = decode(start, first);
    let mut out = ParsedResponse {
        reasoning_content: reasoning,
        content: (!prefix.is_empty()).then_some(prefix),
        tool_calls: Vec::new(),
    };
    let mut pos = first;
    while pos < ids.len() {
        let close = close_after(call_c, TOOL_CALL_C, pos + 1)?;
        let text = format!("{TOOL_CALL_O}{}{TOOL_CALL_C}", decode(pos + 1, close));
        let c = CALL_FULL
            .captures(&text)
            .ok()
            .flatten()
            .ok_or_else(|| ParseError("invalid tool-call function/parameter markup".into()))?;
        let name = c.get(1).map_or("", |m| m.as_str()).to_owned();
        let body = c.get(2).map_or("", |m| m.as_str());
        out.tool_calls.push(ParsedCall {
            name,
            arguments: to_map(&parameters(body, |_, v| loads_or_raw(v))),
        });
        pos = next_open(close + 1);
    }
    Ok(out)
}

// ---- the detector ------------------------------------------------------------------------

/// A small JSON-Schema type inference (the detector's `_schema_type`).
fn schema_type(schema: Option<&Value>) -> Option<String> {
    let Some(Value::Object(s)) = schema else {
        return None;
    };
    match s.get("type") {
        Some(Value::String(t)) => return Some(t.to_lowercase()),
        Some(Value::Array(items)) => {
            return Some(
                items
                    .iter()
                    .find(|i| i.as_str() != Some("null"))
                    .map_or_else(|| "null".to_owned(), |i| py_str(i).to_lowercase()),
            )
        }
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(choices)) = s.get(key) {
            return choices
                .iter()
                .filter_map(|c| schema_type(Some(c)))
                .find(|t| !t.is_empty() && t != "null");
        }
    }
    if s.contains_key("properties") {
        return Some("object".into());
    }
    if s.contains_key("items") {
        return Some("array".into());
    }
    if let Some(Value::Array(e)) = s.get("enum") {
        let vals: Vec<&Value> = e.iter().filter(|v| !v.is_null()).collect();
        if vals.is_empty() {
            return Some("null".into());
        }
        if vals.iter().all(|v| v.is_string()) {
            return Some("string".into());
        }
        if vals.iter().all(|v| v.is_boolean()) {
            return Some("boolean".into());
        }
        if vals.iter().all(|v| v.is_i64() || v.is_u64()) {
            return Some("integer".into());
        }
        if vals.iter().all(|v| v.is_number()) {
            return Some("number".into());
        }
    }
    None
}

/// The detector's `_decode_value`.
fn decode_value(raw: &str, schema: Option<&Value>) -> PyJ {
    let kind = schema_type(schema);
    let raw_v = || PyJ::Str(raw.to_owned());
    if kind.as_deref() == Some("string") {
        return raw_v();
    }
    let Some(v) = pyjson::loads(raw) else {
        // Qwen4 sometimes emits bare Python booleans in XML parameters.
        // Only accept them for an explicit boolean, never an inferred union
        // branch. Quoted strings and other non-JSON values stay untouched.
        if schema.and_then(|s| s.get("type")?.as_str()) == Some("boolean") {
            match raw.trim() {
                "True" => return PyJ::Bool(true),
                "False" => return PyJ::Bool(false),
                _ => {}
            }
        }
        return raw_v();
    };
    let keep = match kind.as_deref() {
        Some("integer") => match v {
            PyJ::Int(_) => true,
            PyJ::Float(f) if f.is_finite() && f.fract() == 0.0 => {
                let digits = format!("{f:.0}");
                return PyJ::Int(if digits == "-0" {
                    "0".to_owned()
                } else {
                    digits
                });
            }
            _ => false,
        },
        Some("number") => matches!(v, PyJ::Int(_) | PyJ::Float(_)),
        Some("boolean") => matches!(v, PyJ::Bool(_)),
        Some("object") => matches!(v, PyJ::Dict(_)),
        Some("array") => matches!(v, PyJ::List(_)),
        Some("null") => matches!(v, PyJ::Null),
        _ => true,
    };
    if keep {
        v
    } else {
        raw_v()
    }
}

/// The tool's `parameters.properties` for a function name (first matching `type: function` tool).
fn properties<'a>(name: &str, tools: &'a [Value]) -> Option<&'a Map<String, Value>> {
    for t in tools {
        if t.get("type").and_then(Value::as_str) != Some("function") {
            continue;
        }
        let Some(f) = t.get("function") else { continue };
        if f.get("name").and_then(Value::as_str) != Some(name) {
            continue;
        }
        return f
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object);
    }
    None
}

/// A detected call: the parameters in the reference's dict order, Python's values.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectedCall {
    pub name: String,
    pub arguments: Vec<(String, PyJ)>,
}

impl DetectedCall {
    /// The OpenAI `arguments` string (`json.dumps(arguments, ensure_ascii=False)`).
    #[must_use]
    pub fn arguments_json(&self) -> String {
        pyjson::dumps(&PyJ::Dict(self.arguments.clone()))
    }
}

fn calls(text: &str, tools: &[Value]) -> Vec<DetectedCall> {
    let mut out = Vec::new();
    for c in CALL.captures_iter(text) {
        let Ok(c) = c else { break };
        let name = py_strip(c.get(1).map_or("", |m| m.as_str()), None).to_owned();
        if name.is_empty() {
            continue;
        }
        let body = c.get(2).map_or("", |m| m.as_str()).replace("\r\n", "\n");
        let props = properties(&name, tools);
        let arguments = parameters(&body, |k, v| decode_value(v, props.and_then(|p| p.get(k))));
        out.push(DetectedCall { name, arguments });
    }
    out
}

/// Non-streaming detection: `(content before the first <tool_call>, calls)`.
#[must_use]
pub fn detect(text: &str, tools: &[Value]) -> (String, Vec<DetectedCall>) {
    match text.find(TOOL_CALL_O) {
        None => (text.to_owned(), Vec::new()),
        Some(open) => (text[..open].to_owned(), calls(text, tools)),
    }
}

/// How many trailing bytes of `text` could still grow into `<tool_call>`.
fn partial_open_suffix(text: &str) -> usize {
    let max = (TOOL_CALL_O.len() - 1).min(text.len());
    for size in (1..=max).rev() {
        let start = text.len() - size;
        if text.is_char_boundary(start) && TOOL_CALL_O.starts_with(&text[start..]) {
            return size;
        }
    }
    0
}

/// One streaming increment.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StreamDelta {
    pub normal_text: String,
    /// `(index, call)` -- each call exactly once, whole.
    pub calls: Vec<(usize, DetectedCall)>,
}

/// The streaming detector.
#[derive(Debug, Clone, Default)]
pub struct ToolStream {
    buffer: String,
    normal_pos: usize,
    emitted: usize,
}

impl ToolStream {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn normal(&mut self, limit: Option<usize>) -> String {
        let limit = limit.unwrap_or_else(|| self.buffer.len() - partial_open_suffix(&self.buffer));
        if limit <= self.normal_pos {
            return String::new();
        }
        let t = self.buffer[self.normal_pos..limit].to_owned();
        self.normal_pos = limit;
        t
    }

    /// Feed generated text.
    pub fn push(&mut self, text: &str, tools: &[Value]) -> StreamDelta {
        self.buffer.push_str(text);
        let Some(open) = self.buffer.find(TOOL_CALL_O) else {
            return StreamDelta {
                normal_text: self.normal(None),
                calls: Vec::new(),
            };
        };
        let normal_text = self.normal(Some(open));
        let parsed = calls(&self.buffer[open..], tools);
        let mut out = Vec::new();
        for call in parsed.into_iter().skip(self.emitted) {
            out.push((self.emitted, call));
            self.emitted += 1;
        }
        StreamDelta {
            normal_text,
            calls: out,
        }
    }

    /// The end of the stream: without any `<tool_call>`, the held-back tail is content.
    pub fn finish(&mut self, tools: &[Value]) -> StreamDelta {
        let mut d = self.push("", tools);
        if !self.buffer.contains(TOOL_CALL_O) {
            d.normal_text.push_str(&self.buffer[self.normal_pos..]);
            self.normal_pos = self.buffer.len();
        }
        d
    }
}
