//! QW4-WP5 gate: Saber's Qwen4-35B-A3B chat plane (`saber_model::qwen4chat`) == the model's own
//! encoder, tokenizer, response parser and tool detector.
//!
//! Reference: `saber-cache/ws-qw4wp5/ref/qw4_ref.py`, run in a scratch python container OUTSIDE
//! the repo over the checkpoint's own files (`Qwen4Tokenizer` via `trust_remote_code`, the
//! shipped detector over a stand-in for its framework base class). It records:
//!
//! * `enc`  -- every FN25 (flashnext + base template corpora), FN27 / FN28 (prod_wire bodies)
//!   conversation and the Qwen4 cases (efforts x enable_thinking x preserve_thinking, tool calls in
//!   every argument form, tool-result reordering, media parts, data that spells control tokens,
//!   whitespace / unicode edges, refusals, 120 seeded random conversations): the ids, or the refusal;
//! * `tok`  -- FN2's tokenize strings + extras, ordinary and with specials;
//! * `resp` -- assistant bodies (full / no `<|im_end|>` / no `<think>` / cut) through the id-level
//!   parser, or its refusal;
//! * `det`  -- the decoded content through the detector, non-streaming and in seeded chunks.
//!
//! THE LAW: every `enc` record refused by the reference is refused here and every accepted one has
//! the SAME ids; `tok`, `resp` (refusal parity + equal fields) and `det` (every step's normal text
//! and calls) equal. Controls (must differ): the Flash-Next pre-tokenizer pattern on the `tok` set,
//! and a render that tokenizes the whole string with specials (the compat path).
//!
//! Absent reference or checkpoint: skips LOUDLY.

use std::path::Path;

use saber_model::qwen4chat::{self, bpe::Qwen4Bpe, EncodeOptions, ToolStream};
use serde_json::Value;

const MODEL: &str = "/mnt/nvme/models/Qwen4-35B-A3B";
const REF: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../saber-cache/ws-qw4wp5/ref/qw4_ref.jsonl"
);

fn load() -> Option<(Qwen4Bpe, Vec<Value>)> {
    if !Path::new(REF).exists() || !Path::new(MODEL).join("tiktoken.model").exists() {
        eprintln!(
            "=== SKIP qwen4_chat_gate: {REF} or {MODEL}/tiktoken.model absent (run qw4_ref.py) ==="
        );
        return None;
    }
    let bpe = Qwen4Bpe::from_model_dir(MODEL).expect("load the Qwen4 vocabulary");
    let rows = std::fs::read_to_string(REF)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    Some((bpe, rows))
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn opts(r: &Value) -> EncodeOptions {
    let o = r["opts"].as_object().cloned().unwrap_or_default();
    EncodeOptions::from_kwargs(&o, r["agp"].as_bool().unwrap_or(true))
}

fn enc(bpe: &Qwen4Bpe, r: &Value) -> Result<Vec<u32>, String> {
    let Some(msgs) = r["messages"].as_array() else {
        return Err("messages is not a list".into());
    };
    let tools = r["tools"].as_array().map(Vec::as_slice);
    qwen4chat::render_ids(bpe, msgs, tools, &opts(r)).map_err(|e| e.to_string())
}

#[test]
fn qw4_encoder_ids_equal_the_models_encoder() {
    let Some((bpe, rows)) = load() else { return };
    assert_eq!(bpe.vocab_size(), 248_320);
    let (mut n, mut accepted, mut refused, mut bad) = (0, 0, 0, Vec::new());
    for r in rows.iter().filter(|r| r["kind"] == "enc") {
        n += 1;
        let got = enc(&bpe, r);
        match (r["ok"].as_bool().unwrap(), got) {
            (true, Ok(g)) if g == ids(&r["ids"]) => accepted += 1,
            (false, Err(_)) => refused += 1,
            (ok, g) => {
                let want = if ok {
                    "ids".to_owned()
                } else {
                    r["error"].to_string()
                };
                let got = match &g {
                    Ok(g) => {
                        let w = if ok { ids(&r["ids"]) } else { Vec::new() };
                        let at = g.iter().zip(&w).position(|(a, b)| a != b);
                        format!(
                            "ids len {} (want {}), first diff at {at:?}",
                            g.len(),
                            w.len()
                        )
                    }
                    Err(e) => format!("refused: {e}"),
                };
                bad.push(format!("{}: want {want}, got {got}", r["id"]));
            }
        }
    }
    eprintln!(
        "qw4 enc: {n} records, {accepted} ids equal, {refused} refused by both, {} differ",
        bad.len()
    );
    for b in bad.iter().take(25) {
        eprintln!("  {b}");
    }
    assert!(n > 4000, "the corpus is smaller than recorded ({n})");
    assert!(
        bad.is_empty(),
        "{} records differ from the model's encoder",
        bad.len()
    );
}

#[test]
fn qw4_tokenizer_equals_the_models_and_the_controls_differ() {
    let Some((bpe, rows)) = load() else { return };
    let toks: Vec<&Value> = rows.iter().filter(|r| r["kind"] == "tok").collect();
    assert!(toks.len() > 200);
    for r in &toks {
        let t = r["text"].as_str().unwrap();
        assert_eq!(
            bpe.encode_ordinary(t).unwrap(),
            ids(&r["ordinary"]),
            "{}",
            r["id"]
        );
        assert_eq!(
            bpe.encode_with_specials(t).unwrap(),
            ids(&r["special"]),
            "{}",
            r["id"]
        );
        assert_eq!(
            bpe.decode(&ids(&r["special"]), false),
            t,
            "round trip {}",
            r["id"]
        );
    }
    // control 1: Flash-Next's pre-tokenizer (no \p{M} in letter runs) must move some ids
    let vocab = std::fs::read_to_string(Path::new(MODEL).join("tiktoken.model")).unwrap();
    let cfg: Value = serde_json::from_str(
        &std::fs::read_to_string(Path::new(MODEL).join("tokenizer_config.json")).unwrap(),
    )
    .unwrap();
    let fnpat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let ctl = Qwen4Bpe::from_parts_with_pattern(&vocab, &cfg, fnpat).unwrap();
    let moved = toks
        .iter()
        .filter(|r| {
            ctl.encode_ordinary(r["text"].as_str().unwrap()).unwrap() != ids(&r["ordinary"])
        })
        .count();
    eprintln!(
        "qw4 tok: {} strings equal; control (Flash-Next pattern) moves {moved}",
        toks.len()
    );
    assert!(moved > 0, "the control must differ");
}

#[test]
fn qw4_compat_path_control_differs() {
    // control 2: render the string and tokenize it whole with specials (the compat path): must
    // differ wherever data spells a control token
    let Some((bpe, rows)) = load() else { return };
    let mut moved = 0;
    for r in rows
        .iter()
        .filter(|r| r["kind"] == "enc" && r["ok"] == true)
    {
        let msgs = r["messages"].as_array().unwrap();
        let s = qwen4chat::render_string(msgs, r["tools"].as_array().map(Vec::as_slice), &opts(r))
            .unwrap();
        if bpe.encode_with_specials(&s).unwrap() != ids(&r["ids"]) {
            moved += 1;
        }
    }
    eprintln!("qw4 control: whole-string tokenization differs on {moved} records");
    assert!(moved > 0);
}

fn call_json(c: &qwen4chat::ParsedCall) -> Value {
    serde_json::json!({"name": c.name, "arguments": Value::Object(c.arguments.clone())})
}

#[test]
fn qw4_response_parser_equals_the_models() {
    let Some((bpe, rows)) = load() else { return };
    let (mut n, mut bad) = (0, Vec::new());
    for r in rows.iter().filter(|r| r["kind"] == "resp") {
        n += 1;
        let got = qwen4chat::parse_response_ids(&bpe, &ids(&r["ids"]));
        match (r["ok"].as_bool().unwrap(), got) {
            (true, Ok(p)) => {
                let o = &r["out"];
                let same = o["reasoning_content"].as_str() == p.reasoning_content.as_deref()
                    && o["content"].as_str() == p.content.as_deref()
                    && o["tool_calls"].as_array().unwrap().clone()
                        == p.tool_calls.iter().map(call_json).collect::<Vec<_>>();
                if !same {
                    bad.push(format!("{}: {o} vs {p:?}", r["id"]));
                }
            }
            (false, Err(_)) => {}
            (ok, g) => bad.push(format!("{}: ok {ok} vs {g:?}", r["id"])),
        }
    }
    eprintln!("qw4 resp: {n} bodies, {} differ", bad.len());
    for b in bad.iter().take(10) {
        eprintln!("  {}", &b[..b.len().min(600)]);
    }
    assert!(n > 1000);
    assert!(bad.is_empty());
}

fn calls_json(cs: &[(usize, qwen4chat::DetectedCall)]) -> Vec<Value> {
    cs.iter()
        .map(|(i, c)| serde_json::json!([i, c.name, c.arguments_json()]))
        .collect()
}

#[test]
fn qw4_tool_detector_equals_the_models() {
    let Some((_bpe, rows)) = load() else { return };
    let (mut n, mut bad) = (0, Vec::new());
    for r in rows.iter().filter(|r| r["kind"] == "det") {
        n += 1;
        let text = r["text"].as_str().unwrap();
        let tools = r["tools"].as_array().cloned().unwrap_or_default();
        let (normal, calls) = qwen4chat::detect(text, &tools);
        let got: Vec<_> = calls.into_iter().enumerate().collect();
        if normal != r["normal"].as_str().unwrap()
            || calls_json(&got) != *r["calls"].as_array().unwrap()
        {
            bad.push(format!("{} (non-streaming)", r["id"]));
            continue;
        }
        let mut s = ToolStream::new();
        let chunks = r["chunks"].as_array().unwrap();
        let steps = r["steps"].as_array().unwrap();
        for (k, step) in steps.iter().enumerate() {
            let d = match chunks.get(k) {
                Some(c) => s.push(c.as_str().unwrap(), &tools),
                None => s.finish(&tools),
            };
            let want = step.as_array().unwrap();
            if d.normal_text != want[0].as_str().unwrap()
                || calls_json(&d.calls) != *want[1].as_array().unwrap()
            {
                bad.push(format!("{} step {k}", r["id"]));
                break;
            }
        }
    }
    eprintln!("qw4 det: {n} texts, {} differ", bad.len());
    for b in bad.iter().take(10) {
        eprintln!("  {b}");
    }
    assert!(n > 300);
    assert!(bad.is_empty());
}

/// QW4-WP6c: the serve plane's chat forms, each byte-compared against the model's own encoder
/// (the same reference rows as the gate above, classified): plain chat, a system prompt,
/// multi-turn, tool definitions, assistant tool calls, tool results, reasoning on and off. Every
/// class must hold records and every record's ids must equal the reference. Control: each class's
/// first record re-encoded at the OTHER thinking state (on <-> off) must change its ids.
#[test]
fn qw4wp6c_serve_forms_equal_the_models_encoder() {
    let Some((bpe, rows)) = load() else { return };
    let classes = [
        "plain",
        "system",
        "multi",
        "tools",
        "calls",
        "results",
        "think_on",
        "think_off",
    ];
    let mut count = [0usize; 8];
    let mut first: [Option<&Value>; 8] = [None; 8];
    let mut bad = Vec::new();
    for r in rows
        .iter()
        .filter(|r| r["kind"] == "enc" && r["ok"] == true)
    {
        let msgs = r["messages"].as_array().unwrap();
        let role = |m: &Value| m["role"].as_str().unwrap_or("").to_owned();
        let users = msgs.iter().filter(|m| role(m) == "user").count();
        let off = opts(r).effort().map(|e| e.name() == "off").unwrap_or(false);
        let has = [
            msgs.iter().all(|m| role(m) == "user") && users == 1,
            msgs.iter().any(|m| role(m) == "system"),
            users >= 2,
            r["tools"].as_array().is_some_and(|t| !t.is_empty()),
            msgs.iter()
                .any(|m| m["tool_calls"].as_array().is_some_and(|c| !c.is_empty())),
            msgs.iter().any(|m| role(m) == "tool"),
            !off,
            off,
        ];
        let ok = enc(&bpe, r).ok() == Some(ids(&r["ids"]));
        for (i, h) in has.iter().enumerate() {
            if *h {
                count[i] += 1;
                first[i].get_or_insert(r);
                if !ok {
                    bad.push(format!("{} {}", classes[i], r["id"]));
                }
            }
        }
    }
    for (i, c) in classes.iter().enumerate() {
        eprintln!("qw4wp6c {c}: {} records ids equal", count[i]);
        assert!(count[i] >= 10, "class {c}: only {} records", count[i]);
        // control: the other thinking state moves the ids
        let r = first[i].unwrap();
        let mut o = r["opts"].as_object().cloned().unwrap_or_default();
        o.remove("enable_thinking");
        let was_off = opts(r).effort().map(|e| e.name() == "off").unwrap();
        o.insert(
            "reasoning_effort".into(),
            Value::from(if was_off { "high" } else { "off" }),
        );
        let msgs = r["messages"].as_array().unwrap();
        let tools = r["tools"].as_array().map(Vec::as_slice);
        let flip = qwen4chat::render_ids(
            &bpe,
            msgs,
            tools,
            &EncodeOptions::from_kwargs(&o, r["agp"].as_bool().unwrap_or(true)),
        )
        .unwrap();
        assert_ne!(flip, ids(&r["ids"]), "control: class {c} did not move");
    }
    assert!(
        bad.is_empty(),
        "{} differ: {:?}",
        bad.len(),
        &bad[..bad.len().min(10)]
    );
}
