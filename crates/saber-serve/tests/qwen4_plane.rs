//! QW4-WP5: the Qwen4-35B-A3B serve plane over HTTP (MockEngine, host only).
//!
//! * **prompt ids**: every FN27 / FN28 wire body (as the reference recorder replayed it into the
//!   model's own encoder, `saber-cache/ws-qw4wp5/ref/qw4_ref.py`) posted to the plane -- a 200 carries
//!   EXACTLY the model encoder's ids, a request the encoder refuses is a 400, and the only other
//!   class allowed is the plane's own request-schema 400 (counted, printed);
//! * **reply**: reasoning to `</think>`, content before the first `<tool_call>`, the call typed by
//!   the request's schema, streaming == non-streaming;
//! * **defaults**: the card's sampling by effort (`off`: 0.7 / 0.8 / 20, presence 1.5) and the
//!   implicit budget.
//!
//! Absent checkpoint / reference: skips LOUDLY.

use std::path::Path;
use std::sync::Arc;

use saber_model::qwen4chat::Qwen4Bpe;
use saber_serve::engine::{FinishReason, MockEngine, MockScript, ModelInfo};
use saber_serve::qwen4::{Qwen4Codec, Qwen4Plane, Qwen4Renderer};
use saber_serve::sampling::DefaultSampling;
use saber_serve::state::{ParserFlags, ServerState};
use serde_json::{json, Value};

const MODEL: &str = "/mnt/nvme/models/Qwen4-35B-A3B";
const REF: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../saber-cache/ws-qw4wp5/ref/qw4_ref.jsonl"
);

struct Plane {
    engine: Arc<MockEngine>,
    addr: std::net::SocketAddr,
}

fn bpe() -> Option<Arc<Qwen4Bpe>> {
    if !Path::new(MODEL).join("tiktoken.model").exists() {
        eprintln!("=== SKIP qwen4_plane: {MODEL}/tiktoken.model absent ===");
        return None;
    }
    Some(Arc::new(
        Qwen4Bpe::from_model_dir(MODEL).expect("vocabulary"),
    ))
}

async fn plane(bpe: Arc<Qwen4Bpe>, max_model_len: usize, thinking: bool) -> Plane {
    let engine = Arc::new(MockEngine::new(ModelInfo {
        served_model_name: "Qwen4-35B-A3B".to_owned(),
        aliases: Vec::new(),
        max_model_len,
        root: MODEL.to_owned(),
        eos_token_ids: vec![248_046, 248_044],
    }));
    let card = DefaultSampling {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        min_p: 0.0,
        repetition_penalty: 1.0,
    };
    let state = ServerState::builder(
        Arc::clone(&engine) as Arc<dyn saber_serve::engine::Engine>,
        Arc::new(Qwen4Codec::new(Arc::clone(&bpe))),
        Arc::new(Qwen4Renderer::new(Arc::clone(&bpe))),
    )
    .parsers(&ParserFlags::default().resolve().expect("flags"))
    .default_sampling(card)
    .default_enable_thinking(thinking)
    .max_logprobs(20)
    .qwen4(Qwen4Plane::card(card))
    .build();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        saber_serve::server::serve(state, listener)
            .await
            .expect("serve")
    });
    Plane { engine, addr }
}

async fn post(p: &Plane, body: &Value, reply: &[u32]) -> (u16, Value, Option<Vec<u32>>) {
    let before = p.engine.submitted().len();
    p.engine.push_script(MockScript::per_token(
        reply.iter().copied(),
        FinishReason::Stop,
    ));
    let resp = reqwest::Client::new()
        .post(format!("http://{}/v1/chat/completions", p.addr))
        .json(body)
        .send()
        .await
        .expect("request");
    let status = resp.status().as_u16();
    let text = resp.text().await.expect("body");
    let v = serde_json::from_str::<Value>(&text).unwrap_or(json!(text));
    let sub = p.engine.submitted();
    let ids = (sub.len() == before + 1).then(|| sub[before].prompt_token_ids.clone());
    (status, v, ids)
}

#[tokio::test]
async fn qw4_wire_bodies_get_the_models_ids() {
    let Some(bpe) = bpe() else { return };
    if !Path::new(REF).exists() {
        eprintln!("=== SKIP qwen4_plane corpus: {REF} absent ===");
        return;
    }
    let p = plane(bpe, 1 << 20, true).await;
    let eos = [248_046u32];
    let (mut same, mut both_refuse, mut schema_400, mut bad) = (0, 0, 0, Vec::new());
    let rows: Vec<Value> = std::fs::read_to_string(REF)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .filter(|r: &Value| {
            r["kind"] == "enc" && r["id"].as_str().is_some_and(|s| s.starts_with("ws-fn28:"))
        })
        .collect();
    assert!(rows.len() > 1500, "{} FN28 bodies", rows.len());
    for r in &rows {
        let mut body = json!({"model": "Qwen4-35B-A3B", "messages": r["messages"], "max_tokens": 4,
            "add_generation_prompt": r["agp"]});
        if !r["tools"].is_null() {
            body["tools"] = r["tools"].clone();
        }
        if r["opts"].as_object().is_some_and(|o| !o.is_empty()) {
            body["chat_template_kwargs"] = r["opts"].clone();
        }
        // a refused request leaves its script queued; every script is the same one-token reply
        let accepted_before = p.engine.submitted().len();
        let resp = reqwest::Client::new()
            .post(format!("http://{}/v1/chat/completions", p.addr))
            .json(&body);
        p.engine.push_script(MockScript::per_token(
            eos.iter().copied(),
            FinishReason::Stop,
        ));
        let resp = resp.send().await.expect("request");
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        let sub = p.engine.submitted();
        let got = (sub.len() == accepted_before + 1)
            .then(|| sub[accepted_before].prompt_token_ids.clone());
        let want_ok = r["ok"].as_bool().unwrap();
        match (status, want_ok, got) {
            (200, true, Some(g)) => {
                let want: Vec<u32> = r["ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect();
                if g == want {
                    same += 1;
                } else {
                    bad.push(format!("{}: 200 with different ids", r["id"]));
                }
            }
            (400, false, None) => both_refuse += 1,
            (400, true, None) => {
                schema_400 += 1;
                if schema_400 <= 5 {
                    eprintln!(
                        "  plane-schema 400 {}: {}",
                        r["id"],
                        &text[..text.len().min(200)]
                    );
                }
            }
            (s, ok, _) => bad.push(format!(
                "{}: status {s}, encoder ok {ok}: {}",
                r["id"],
                &text[..text.len().min(200)]
            )),
        }
    }
    eprintln!(
        "qw4 plane: {} FN28 bodies: {same} accepted with the model's ids, {both_refuse} refused by both, \
         {schema_400} refused by the plane's request schema only, {} defects",
        rows.len(),
        bad.len()
    );
    for b in bad.iter().take(20) {
        eprintln!("  {b}");
    }
    assert!(bad.is_empty());
    assert!(same > 1000);
}

fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}])
}

const REPLY: &str = "Check the tool.</think>Calling it.<tool_call>\n<function=get_weather>\n<parameter=city>\n75001\n</parameter>\n<parameter=days>\n3.0\n</parameter>\n</function>\n</tool_call><|im_end|>";

#[tokio::test]
async fn qw4_reply_is_parsed_and_streaming_agrees() {
    let Some(bpe) = bpe() else { return };
    let p = plane(Arc::clone(&bpe), 32_768, true).await;
    let reply = bpe.encode_with_specials(REPLY).unwrap();
    let body = json!({"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": "weather?"}],
        "tools": tools(), "max_tokens": 64});
    let (status, v, ids) = post(&p, &body, &reply).await;
    assert_eq!(status, 200, "{v}");
    let ids = ids.unwrap();
    assert_eq!(
        &ids[ids.len() - 4..],
        &[248_045, 74_455, 198, 248_068],
        "ends <|im_start|>assistant\\n<think>"
    );
    let msg = &v["choices"][0]["message"];
    assert_eq!(msg["reasoning"], "Check the tool.", "{v}");
    assert_eq!(msg["content"], "Calling it.");
    let call = &msg["tool_calls"][0]["function"];
    assert_eq!(call["name"], "get_weather");
    assert_eq!(call["arguments"], r#"{"city": "75001", "days": 3}"#);

    // streaming: the same three fields assembled from the deltas
    let mut sbody = body.clone();
    sbody["stream"] = json!(true);
    p.engine.push_script(MockScript::per_token(
        reply.iter().copied(),
        FinishReason::Stop,
    ));
    let text = reqwest::Client::new()
        .post(format!("http://{}/v1/chat/completions", p.addr))
        .json(&sbody)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let (mut r, mut c, mut a) = (String::new(), String::new(), String::new());
    for line in text.lines().filter_map(|l| l.strip_prefix("data: ")) {
        let Ok(e) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let d = &e["choices"][0]["delta"];
        r.push_str(d["reasoning"].as_str().unwrap_or(""));
        c.push_str(d["content"].as_str().unwrap_or(""));
        if let Some(tc) = d["tool_calls"].as_array() {
            for t in tc {
                a.push_str(t["function"]["arguments"].as_str().unwrap_or(""));
            }
        }
    }
    assert_eq!(
        (r.as_str(), c.as_str(), a.as_str()),
        (
            "Check the tool.",
            "Calling it.",
            r#"{"city": "75001", "days": 3}"#
        )
    );
}

#[tokio::test]
async fn qw4_defaults_follow_the_effort() {
    let Some(bpe) = bpe() else { return };
    let p = plane(Arc::clone(&bpe), 1 << 20, true).await;
    let eos = [248_046u32];
    let m = json!([{"role": "user", "content": "hi"}]);
    // thinking (the default effort high): the card's thinking set, budget 262,144 + 131,072
    let (s, _, ids) = post(&p, &json!({"model": "Qwen4-35B-A3B", "messages": m}), &eos).await;
    assert_eq!(s, 200);
    let sub = p.engine.submitted();
    let sp = &sub.last().unwrap().params;
    assert_eq!(
        (sp.temperature, sp.top_p, sp.top_k, sp.presence_penalty),
        (1.0, 0.95, 20, 0.0)
    );
    assert_eq!(sp.max_tokens, Some(393_216));
    assert_eq!(ids.unwrap().last(), Some(&248_068));
    // off: the non-thinking set, budget 131,072, the prompt closes the think block
    let (s, _, ids) = post(
        &p,
        &json!({"model": "Qwen4-35B-A3B", "messages": m, "chat_template_kwargs": {"enable_thinking": false}}),
        &eos,
    )
    .await;
    assert_eq!(s, 200);
    let sub = p.engine.submitted();
    let sp = &sub.last().unwrap().params;
    assert_eq!(
        (sp.temperature, sp.top_p, sp.top_k, sp.presence_penalty),
        (0.7, 0.8, 20, 1.5)
    );
    assert_eq!(sp.max_tokens, Some(131_072));
    assert_eq!(&ids.unwrap()[..].ends_with(&[248_068, 248_069]), &true);
    // a request's own values win; a conflict is a 400
    let (s, _, _) = post(
        &p,
        &json!({"model": "Qwen4-35B-A3B", "messages": m, "temperature": 0.2, "presence_penalty": 0.0,
                "max_tokens": 10, "reasoning_effort": "off"}),
        &eos,
    )
    .await;
    assert_eq!(s, 200);
    let sub = p.engine.submitted();
    let sp = &sub.last().unwrap().params;
    assert_eq!(
        (sp.temperature, sp.presence_penalty, sp.max_tokens),
        (0.2, 0.0, Some(10))
    );
    let (s, v, _) = post(
        &p,
        &json!({"model": "Qwen4-35B-A3B", "messages": m,
                "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}),
        &eos,
    )
    .await;
    assert_eq!(s, 400, "{v}");
    // a thinking-off SERVER default is the effort off, and a request's effort still wins
    let q = plane(bpe, 1 << 20, false).await;
    let (_, _, ids) = post(&q, &json!({"model": "Qwen4-35B-A3B", "messages": m}), &eos).await;
    assert!(ids.unwrap().ends_with(&[248_068, 248_069]));
    let (s, _, ids) = post(
        &q,
        &json!({"model": "Qwen4-35B-A3B", "messages": m, "reasoning_effort": "low"}),
        &eos,
    )
    .await;
    assert_eq!(s, 200);
    assert_eq!(ids.unwrap().last(), Some(&248_068));
}
