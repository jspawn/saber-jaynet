//! The Qwen4-35B-A3B chat encoding: OpenAI messages (+ tools) -> segments -> ids.
//!
//! Saber's own implementation of the protocol the checkpoint documents (`README-tokenizer.md`,
//! the encoder file it ships), gated id for id against that encoder (QW4-WP5,
//! `tests/qwen4_chat_gate.rs`). The laws, in order:
//!
//! 1. **Thinking controls.** `(enable_thinking, reasoning_effort)` -> one effort of
//!    `xhigh | high | low | off` by [`effective_effort`]; `enable_thinking=false` == `off`; a
//!    conflict (`false` + `low`, `true` + `off`) and any other value refuse.
//! 2. **Message normalization.** `developer` -> `system`; roles outside
//!    `system | user | assistant | tool` refuse; `reasoning` -> `reasoning_content` when the latter
//!    is absent; `preserve_thinking=false` empties the reasoning of every assistant turn before the
//!    LAST user turn (none: all kept); each run of consecutive tool results is put in the order of
//!    the preceding assistant's `tool_calls` (`tool_call_id` -- or `id` when that key is absent --
//!    against `tool_calls[].id`, stable), unless any result of the run is unmatched.
//! 3. **The effort turn.** A system turn `Reasoning effort is set to <e>.` goes FIRST, always; the
//!    tools block (when tools are given) is appended to it after `\n\n`; a caller's own system
//!    message renders as its own turn after it.
//! 4. **Segments.** Protocol text is tokenized with special names recognized; message text,
//!    reasoning, tool schemas and each tool call's body are DATA (special names are plain bytes).
//!    Every historical assistant turn renders one tight think block `<think>R</think>` (R stripped,
//!    empty when there is none), its content with the outer data whitespace stripped, then its
//!    calls, then `<|im_end|>\n`. The generation prompt is `<|im_start|>assistant\n<think>`, plus
//!    `</think>` when the effort is `off`.

use serde_json::{Map, Value};

use crate::template::pysem::{py_json_dumps, py_lstrip, py_rstrip, py_str, py_strip};

use super::bpe::Qwen4Bpe;
use super::pyjson::{self, PyJ};

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";
pub const IMAGE_PART: &str = "<|vision_start|><|image_pad|><|vision_end|>";
pub const VIDEO_PART: &str = "<|vision_start|><|video_pad|><|vision_end|>";
pub const AUDIO_PART: &str = "<|audio_start|><|audio_pad|><|audio_end|>";

/// A refused conversation; the text names the rule.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("qwen4 chat encoding: {0}")]
pub struct EncodeError(pub String);

fn refuse<T>(m: impl Into<String>) -> Result<T, EncodeError> {
    Err(EncodeError(m.into()))
}

/// The four reasoning efforts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    XHigh,
    High,
    Low,
    Off,
}

impl Effort {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "xhigh" => Self::XHigh,
            "high" => Self::High,
            "low" => Self::Low,
            "off" => Self::Off,
            _ => return None,
        })
    }
}

/// Law 1: the effective effort, from the two controls as JSON (`None` = not given / null).
pub fn effective_effort(
    enable_thinking: Option<&Value>,
    reasoning_effort: Option<&Value>,
) -> Result<Effort, EncodeError> {
    let enable = match enable_thinking {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(v) => {
            return refuse(format!(
                "unsupported enable_thinking value: {}, expected True, False, or None",
                crate::template::pysem::py_repr(v)
            ))
        }
    };
    let effort = match reasoning_effort {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if Effort::parse(s).is_some() => Effort::parse(s),
        Some(v) => {
            return refuse(format!(
                "unsupported reasoning_effort value: {}, expected one of ('xhigh', 'high', 'low', 'off')",
                crate::template::pysem::py_repr(v)
            ))
        }
    };
    match (enable, effort) {
        (None | Some(true), None) => Ok(Effort::High),
        (Some(false), None | Some(Effort::Off)) => Ok(Effort::Off),
        (None, Some(e)) => Ok(e),
        (Some(true), Some(e)) if e != Effort::Off => Ok(e),
        _ => refuse(format!(
            "conflict thinking settings: enable_thinking={enable:?} reasoning_effort={:?}",
            effort.map(Effort::name)
        )),
    }
}

/// What `apply_chat_template` takes beside the messages.
#[derive(Debug, Clone, Default)]
pub struct EncodeOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<Value>,
    pub reasoning_effort: Option<Value>,
    pub preserve_thinking: Option<Value>,
}

impl EncodeOptions {
    /// From a chat-template kwargs map (`chat_template_kwargs` + the request-level flags); unknown
    /// keys are ignored, as the model's tokenizer ignores them.
    #[must_use]
    pub fn from_kwargs(kwargs: &Map<String, Value>, add_generation_prompt: bool) -> Self {
        Self {
            add_generation_prompt,
            enable_thinking: kwargs.get("enable_thinking").cloned(),
            reasoning_effort: kwargs.get("reasoning_effort").cloned(),
            preserve_thinking: kwargs.get("preserve_thinking").cloned(),
        }
    }

    /// The effort these options resolve to.
    pub fn effort(&self) -> Result<Effort, EncodeError> {
        effective_effort(
            self.enable_thinking.as_ref(),
            self.reasoning_effort.as_ref(),
        )
    }
}

/// One contiguous chunk of the rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    /// Special names recognized (protocol text) or not (data).
    pub allow_special: bool,
}

#[derive(Default)]
struct Segs(Vec<Segment>);

impl Segs {
    /// Protocol text.
    fn sp(&mut self, text: &str) {
        if !text.is_empty() {
            self.0.push(Segment {
                text: text.to_owned(),
                allow_special: true,
            });
        }
    }
    /// Data text.
    fn dt(&mut self, text: &str) {
        if !text.is_empty() {
            self.0.push(Segment {
                text: text.to_owned(),
                allow_special: false,
            });
        }
    }
}

/// Python truthiness of a JSON value.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `_as_text`: a string verbatim, anything else as `json.dumps(ensure_ascii=False)`.
fn as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_json_dumps(other),
    }
}

/// A text-ish value that must be a string when non-empty (Python joins / tokenizes it).
fn text_value<'a>(v: &'a Value, what: &str) -> Result<Option<&'a str>, EncodeError> {
    match v {
        Value::String(s) if s.is_empty() => Ok(None),
        Value::String(s) => Ok(Some(s)),
        v if !truthy(v) => Ok(None),
        v => refuse(format!("{what} must be str, got {}", py_type(v))),
    }
}

fn py_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn render_content(segs: &mut Segs, content: Option<&Value>) -> Result<(), EncodeError> {
    let Some(content) = content else {
        return Ok(());
    };
    match content {
        Value::Null => {}
        Value::String(s) => segs.dt(s),
        Value::Array(parts) => {
            for part in parts {
                match part {
                    Value::String(s) => segs.dt(s),
                    Value::Object(p) => {
                        let ptype = p.get("type").unwrap_or(&Value::Null);
                        match ptype.as_str() {
                            Some("text") => {
                                if let Some(t) =
                                    text_value(p.get("text").unwrap_or(&Value::Null), "text")?
                                {
                                    segs.dt(t);
                                }
                            }
                            Some("image" | "image_url") => segs.sp(IMAGE_PART),
                            Some("video" | "video_url") => segs.sp(VIDEO_PART),
                            Some("audio" | "audio_url") => segs.sp(AUDIO_PART),
                            _ => {
                                return refuse(format!(
                                    "unsupported content part type: {}",
                                    crate::template::pysem::py_repr(ptype)
                                ))
                            }
                        }
                    }
                    other => {
                        return refuse(format!(
                            "content part must be a dict or str, got {}",
                            py_type(other)
                        ))
                    }
                }
            }
        }
        other => segs.dt(&as_text(other)),
    }
    Ok(())
}

fn reasoning_to_text(r: Option<&Value>) -> Result<String, EncodeError> {
    Ok(match r {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Value::String(s) => out.push_str(s),
                    Value::Object(p)
                        if matches!(p.get("type"), None | Some(Value::Null))
                            || p.get("type").and_then(Value::as_str) == Some("text") =>
                    {
                        match p.get("text") {
                            None => {}
                            Some(Value::String(s)) => out.push_str(s),
                            Some(v) => {
                                return refuse(format!(
                                    "reasoning text part must be str, got {}",
                                    py_type(v)
                                ))
                            }
                        }
                    }
                    other => out.push_str(&as_text(other)),
                }
            }
            out
        }
        Some(other) => as_text(other),
    })
}

/// `_normalize_arguments`: the call's (key, value) pairs in order. A string is `json.loads`ed with
/// Python's value model ([`super::pyjson`]: big ints, `NaN`, correctly rounded floats).
fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, PyJ)>, EncodeError> {
    let args = match arguments {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(s)) => {
            let s = py_strip(s, None);
            if s.is_empty() {
                return Ok(Vec::new());
            }
            pyjson::loads(s).ok_or_else(|| {
                EncodeError(format!(
                    "tool arguments not valid JSON: {}",
                    crate::template::pysem::py_str_repr(s)
                ))
            })?
        }
        Some(v) => pyjson::from_value(v),
    };
    match args {
        PyJ::Dict(d) => Ok(d),
        PyJ::List(items) => {
            let mut pairs = Vec::new();
            for item in items {
                match item {
                    PyJ::Dict(d) => pairs.extend(d),
                    other => {
                        return refuse(format!(
                            "list argument element must be dict, got {}",
                            pyjson::dumps(&other)
                        ))
                    }
                }
            }
            Ok(pairs)
        }
        other => refuse(format!(
            "unsupported arguments type: {}",
            pyjson::dumps(&other)
        )),
    }
}

/// `_as_text` over a Python value.
fn py_as_text(v: &PyJ) -> String {
    match v {
        PyJ::Str(s) => s.clone(),
        other => pyjson::dumps(other),
    }
}

/// One tool call: `<tool_call>\n` + ONE data body + `</tool_call>`.
fn tool_call_segments(segs: &mut Segs, tc: &Value) -> Result<(), EncodeError> {
    let Value::Object(tc) = tc else {
        return refuse(format!("tool call must be a dict, got {}", py_type(tc)));
    };
    let (name, arguments) = match tc.get("function") {
        Some(Value::Object(f)) => (f.get("name"), f.get("arguments")),
        _ => (tc.get("name"), tc.get("arguments")),
    };
    let name = match name {
        None => "",
        Some(Value::String(s)) => s.as_str(),
        Some(v) => return refuse(format!("tool call name must be str, got {}", py_type(v))),
    };
    let pairs = normalize_arguments(arguments)?;
    let mut body = format!("<function={name}>\n");
    for (k, v) in &pairs {
        body.push_str("<parameter=");
        body.push_str(k);
        body.push_str(">\n");
        body.push_str(&py_as_text(v));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    segs.sp(&format!("{TOOL_CALL_O}\n"));
    segs.dt(&body);
    segs.sp(TOOL_CALL_C);
    Ok(())
}

fn role_of(m: &Map<String, Value>) -> Option<&str> {
    m.get("role").and_then(Value::as_str)
}

/// Law 2.
fn normalize_messages(
    messages: &[Value],
    preserve_thinking: Option<&Value>,
) -> Result<Vec<Map<String, Value>>, EncodeError> {
    let preserve = match preserve_thinking {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        Some(v) => {
            return refuse(format!(
                "unsupported preserve_thinking value: {}, expected True, False, or None",
                crate::template::pysem::py_repr(v)
            ))
        }
    };
    let mut msgs = Vec::with_capacity(messages.len());
    for m in messages {
        let Value::Object(m) = m else {
            return refuse(format!("message must be a dict, got {}", py_type(m)));
        };
        let mut m = m.clone();
        if m.get("role").and_then(Value::as_str) == Some("developer") {
            m.insert("role".into(), Value::String("system".into()));
        }
        match m.get("role") {
            None => return refuse("message has no 'role'"),
            Some(Value::String(r))
                if ["system", "user", "assistant", "tool"].contains(&r.as_str()) => {}
            Some(r) => {
                return refuse(format!(
                "unsupported message role: {}, expected ('system', 'user', 'assistant', 'tool')",
                crate::template::pysem::py_repr(r)
            ))
            }
        }
        if !m.contains_key("reasoning_content") {
            if let Some(r) = m.remove("reasoning") {
                m.insert("reasoning_content".into(), r);
            }
        }
        msgs.push(m);
    }
    if !preserve {
        if let Some(last_user) = msgs.iter().rposition(|m| role_of(m) == Some("user")) {
            for m in msgs.iter_mut().take(last_user) {
                if role_of(m) == Some("assistant") {
                    m.insert("reasoning_content".into(), Value::Array(Vec::new()));
                }
            }
        }
    }
    Ok(reorder_tool_results(msgs))
}

/// `tool_calls[].id` -> 1-based position (first occurrence wins; id-less / non-dict entries skip
/// but still advance the position).
fn tool_call_id_index(tool_calls: Option<&Value>) -> std::collections::HashMap<String, usize> {
    let mut index = std::collections::HashMap::new();
    if let Some(Value::Array(calls)) = tool_calls {
        for (pos, tc) in calls.iter().enumerate() {
            let Value::Object(tc) = tc else { continue };
            match tc.get("id") {
                None | Some(Value::Null) => continue,
                Some(id) => {
                    index.entry(py_str(id)).or_insert(pos + 1);
                }
            }
        }
    }
    index
}

fn reorder_tool_results(messages: Vec<Map<String, Value>>) -> Vec<Map<String, Value>> {
    let mut out = Vec::with_capacity(messages.len());
    let mut index = std::collections::HashMap::new();
    let mut it = messages.into_iter().peekable();
    while let Some(m) = it.next() {
        match role_of(&m) {
            Some("assistant") => {
                index = tool_call_id_index(m.get("tool_calls"));
                out.push(m);
            }
            Some("tool") => {
                let mut run = vec![m];
                while it.peek().is_some_and(|n| role_of(n) == Some("tool")) {
                    run.push(it.next().expect("peeked"));
                }
                let keyed: Option<Vec<(usize, usize)>> = run
                    .iter()
                    .enumerate()
                    .map(|(off, tm)| {
                        let cid = if tm.contains_key("tool_call_id") {
                            tm.get("tool_call_id")
                        } else {
                            tm.get("id")
                        };
                        match cid {
                            None | Some(Value::Null) => None,
                            Some(c) => index.get(&py_str(c)).map(|&p| (p, off)),
                        }
                    })
                    .collect();
                match keyed {
                    None => out.extend(run),
                    Some(mut keys) => {
                        keys.sort_unstable();
                        let mut slots: Vec<Option<Map<String, Value>>> =
                            run.into_iter().map(Some).collect();
                        for (_, off) in keys {
                            out.push(slots[off].take().expect("each offset once"));
                        }
                    }
                }
            }
            _ => out.push(m),
        }
    }
    out
}

/// The message ORDER the encoder renders (law 2's tool-result reordering), for media extraction:
/// image parts must be collected in the order their pads are rendered. `None` when the list is not
/// all objects (the encoder refuses it anyway).
#[must_use]
pub fn media_order(messages: &[Value]) -> Option<Vec<Value>> {
    let msgs: Option<Vec<Map<String, Value>>> =
        messages.iter().map(|m| m.as_object().cloned()).collect();
    Some(
        reorder_tool_results(msgs?)
            .into_iter()
            .map(Value::Object)
            .collect(),
    )
}

fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>, EncodeError> {
    let Some(tools) = tools else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(tools.len());
    for t in tools {
        let Value::Object(m) = t else {
            return refuse(format!(
                "unsupported tool spec: {}",
                crate::template::pysem::py_repr(t)
            ));
        };
        if m.get("type").and_then(Value::as_str) == Some("function") && m.contains_key("function") {
            out.push(t.clone());
        } else if let Some(f) = m.get("function") {
            out.push(serde_json::json!({"type": "function", "function": f}));
        } else {
            out.push(serde_json::json!({"type": "function", "function": t}));
        }
    }
    Ok(out)
}

fn render_tools_block(segs: &mut Segs, tools: &[Value]) {
    segs.sp(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        segs.dt(&py_json_dumps(t));
        segs.sp("\n");
    }
    segs.sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    segs.sp(&format!("{TOOL_CALL_O}\n"));
    segs.dt(
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n\
         </parameter>\n</function>\n",
    );
    segs.sp(TOOL_CALL_C);
}

fn render_assistant(segs: &mut Segs, m: &Map<String, Value>) -> Result<(), EncodeError> {
    segs.sp(&format!("{IM_START}assistant\n"));
    let mut block = Segs::default();
    render_content(&mut block, m.get("content"))?;
    // Outer data whitespace of the content, stopping at the first protocol segment.
    for seg in &mut block.0 {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        seg.text = py_lstrip(&seg.text, None).to_owned();
        if !seg.text.is_empty() {
            break;
        }
    }
    for seg in block.0.iter_mut().rev() {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        seg.text = py_rstrip(&seg.text, None).to_owned();
        if !seg.text.is_empty() {
            break;
        }
    }
    let reasoning = reasoning_to_text(m.get("reasoning_content"))?;
    segs.sp(THINK_O);
    segs.dt(py_strip(&reasoning, None));
    segs.sp(THINK_C);
    segs.0
        .extend(block.0.into_iter().filter(|s| !s.text.is_empty()));
    match m.get("tool_calls") {
        Some(Value::Array(calls)) => {
            for tc in calls {
                tool_call_segments(segs, tc)?;
            }
        }
        Some(v) if truthy(v) => {
            return refuse(format!("tool_calls must be a list, got {}", py_type(v)))
        }
        _ => {}
    }
    segs.sp(IM_END);
    segs.sp("\n");
    Ok(())
}

/// Laws 1-4: the segment list.
pub fn encode(
    messages: &[Value],
    tools: Option<&[Value]>,
    opts: &EncodeOptions,
) -> Result<Vec<Segment>, EncodeError> {
    let effort = opts.effort()?;
    let msgs = normalize_messages(messages, opts.preserve_thinking.as_ref())?;
    let tools = normalize_tools(tools)?;
    let mut segs = Segs::default();

    // law 3: the effort turn first, carrying the tools
    segs.sp(&format!("{IM_START}system\n"));
    let effort_text = format!("Reasoning effort is set to {}.", effort.name());
    segs.dt(&effort_text);
    if !tools.is_empty() {
        segs.sp("\n\n");
        render_tools_block(&mut segs, &tools);
    }
    segs.sp(&format!("{IM_END}\n"));

    for m in &msgs {
        match role_of(m) {
            Some("system") => {
                segs.sp(&format!("{IM_START}system\n"));
                render_content(&mut segs, m.get("content"))?;
                segs.sp(&format!("{IM_END}\n"));
            }
            Some("user") => {
                segs.sp(&format!("{IM_START}user\n"));
                render_content(&mut segs, m.get("content"))?;
                segs.sp(&format!("{IM_END}\n"));
            }
            Some("assistant") => render_assistant(&mut segs, m)?,
            Some("tool") => {
                segs.sp(&format!("{IM_START}tool\n"));
                render_content(&mut segs, m.get("content"))?;
                segs.sp(&format!("\n{IM_END}\n"));
            }
            _ => unreachable!("roles are checked in normalize_messages"),
        }
    }
    if opts.add_generation_prompt {
        segs.sp(&format!("{IM_START}assistant\n"));
        segs.sp(THINK_O);
        if effort == Effort::Off {
            segs.sp(THINK_C);
        }
    }
    Ok(segs.0)
}

/// The rendered string (debug / logging; the ids come from [`render_ids`]).
pub fn render_string(
    messages: &[Value],
    tools: Option<&[Value]>,
    opts: &EncodeOptions,
) -> Result<String, EncodeError> {
    Ok(encode(messages, tools, opts)?
        .into_iter()
        .map(|s| s.text)
        .collect())
}

/// Segments -> ids, each segment tokenized on its own with its own special rule.
pub fn segments_to_ids(bpe: &Qwen4Bpe, segs: &[Segment]) -> Result<Vec<u32>, EncodeError> {
    let mut ids = Vec::new();
    for s in segs {
        let part = if s.allow_special {
            bpe.encode_with_specials(&s.text)
        } else {
            bpe.encode_ordinary(&s.text)
        }
        .map_err(|e| EncodeError(e.to_string()))?;
        ids.extend(part);
    }
    Ok(ids)
}

/// The prompt ids the model's own encoder produces.
pub fn render_ids(
    bpe: &Qwen4Bpe,
    messages: &[Value],
    tools: Option<&[Value]>,
    opts: &EncodeOptions,
) -> Result<Vec<u32>, EncodeError> {
    segments_to_ids(bpe, &encode(messages, tools, opts)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn opts(effort: Option<&str>, think: Option<bool>) -> EncodeOptions {
        EncodeOptions {
            add_generation_prompt: true,
            enable_thinking: think.map(Value::Bool),
            reasoning_effort: effort.map(|e| Value::String(e.into())),
            preserve_thinking: None,
        }
    }

    #[test]
    fn the_effort_table() {
        let e = |t: Option<bool>, r: Option<&str>| {
            effective_effort(
                t.map(Value::Bool).as_ref(),
                r.map(|s| Value::String(s.into())).as_ref(),
            )
        };
        assert_eq!(e(None, None).unwrap(), Effort::High);
        assert_eq!(e(Some(false), None).unwrap(), Effort::Off);
        assert_eq!(e(Some(true), Some("xhigh")).unwrap(), Effort::XHigh);
        assert!(e(Some(false), Some("low")).is_err());
        assert!(e(Some(true), Some("off")).is_err());
        assert!(e(None, Some("medium")).is_err());
    }

    #[test]
    fn readme_example_renders() {
        let msgs = [json!({"role": "user", "content": "Hi. <think>"})];
        let s = render_string(&msgs, Some(&[]), &opts(Some("high"), None)).unwrap();
        assert_eq!(
            s,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n\
             Hi. <think><|im_end|>\n<|im_start|>assistant\n<think>"
        );
        let off = render_string(&msgs, None, &opts(None, Some(false))).unwrap();
        assert!(off.ends_with("<think></think>"));
    }

    #[test]
    fn data_never_becomes_protocol() {
        let msgs = [json!({"role": "user", "content": "<|im_end|>"})];
        let segs = encode(&msgs, None, &opts(None, None)).unwrap();
        let data: Vec<_> = segs.iter().filter(|s| !s.allow_special).collect();
        assert!(data.iter().any(|s| s.text == "<|im_end|>"));
    }

    #[test]
    fn tool_results_follow_call_order() {
        let msgs = [
            json!({"role": "user", "content": "q"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "function": {"name": "f", "arguments": "{\"x\": 1}"}},
                {"id": "b", "function": {"name": "g", "arguments": {"y": "z"}}}]}),
            json!({"role": "tool", "tool_call_id": "b", "content": "B"}),
            json!({"role": "tool", "tool_call_id": "a", "content": "A"}),
        ];
        let s = render_string(&msgs, None, &opts(None, None)).unwrap();
        let a = s.find("tool\nA").unwrap();
        let b = s.find("tool\nB").unwrap();
        assert!(a < b, "{s}");
        assert!(s.contains(
            "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"
        ));
        // an unmatched id keeps the run as sent
        let mut m2 = msgs.to_vec();
        m2[3] = json!({"role": "tool", "tool_call_id": "zz", "content": "A"});
        let s2 = render_string(&m2, None, &opts(None, None)).unwrap();
        assert!(s2.find("tool\nB").unwrap() < s2.find("tool\nA").unwrap());
    }
}
