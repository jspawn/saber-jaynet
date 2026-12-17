//! QW4-WP5: the serve-plane text protocol of Qwen4-35B-A3B (`model_type: qwen4_moe`).
//!
//! Qwen4 ships its chat encoding as code, not as a Jinja template: message text is tokenized
//! segment by segment with special names recognized only in the protocol's own scaffolding, so no
//! user / tool / assistant text can become a control id, and the BPE runs with NO normalizer. The
//! checkpoint's `tokenizer-compat/` Jinja renders the same STRING but tokenizing that string does
//! not give the model's ids (a literal `<think>` in a message becomes a control id; the compat
//! tokenizer splits differently), so this plane never renders Jinja.
//!
//! * [`bpe`] -- the tokenizer (`tiktoken.model` + the special table);
//! * [`encoder`] -- messages + tools + the thinking controls -> segments -> ids;
//! * [`response`] -- the id-level assistant parser and the text-level tool-call detector.
//!
//! Gate: `tests/qwen4_chat_gate.rs` (ids == the model's own encoder over FN25 / FN27 / FN28's
//! corpora + Qwen4 cases; parser / detector outputs == the reference's), docs/QWEN4-35B.md §8.wp5.
//!
//! Clean room: written from the checkpoint's documented behaviour; no third-party code.

pub mod bpe;
pub mod encoder;
pub mod pyjson;
pub mod response;

pub use bpe::Qwen4Bpe;
pub use encoder::{
    effective_effort, encode, render_ids, render_string, Effort, EncodeError, EncodeOptions,
    Segment,
};
pub use response::{
    detect, parse_response_ids, DetectedCall, ParseError, ParsedCall, ParsedResponse, StreamDelta,
    ToolStream,
};

/// The `model_type` whose serve plane this is.
pub const MODEL_TYPE: &str = "qwen4_moe";

/// Whether a checkpoint directory is Qwen4-35B-A3B's (config `model_type` == [`MODEL_TYPE`] and
/// the vocabulary file is present).
#[must_use]
pub fn is_qwen4_checkpoint(dir: &std::path::Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    v.get("model_type").and_then(serde_json::Value::as_str) == Some(MODEL_TYPE)
        && dir.join("tiktoken.model").is_file()
}
