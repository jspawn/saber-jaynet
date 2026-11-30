use saber_model::template::{ChatRequest, Renderer};

const TEMPLATE: &str = include_str!("../../../tools/templates/daisyrose_trailing_system.jinja");

fn render_with_thinking(
    messages: Vec<serde_json::Value>,
    tools: Option<Vec<serde_json::Value>>,
    enable_thinking: bool,
) -> String {
    let renderer = Renderer::from_source(TEMPLATE).unwrap();
    let mut extra = serde_json::Map::new();
    extra.insert(
        "enable_thinking".into(),
        serde_json::Value::Bool(enable_thinking),
    );
    renderer
        .render(&ChatRequest {
            messages,
            tools,
            documents: None,
            add_generation_prompt: true,
            extra,
        })
        .unwrap()
}

fn render(messages: Vec<serde_json::Value>, tools: Option<Vec<serde_json::Value>>) -> String {
    render_with_thinking(messages, tools, false)
}

#[test]
fn leading_system_rendering_keeps_reasoning_header_when_thinking_disabled() {
    let rendered = render(
        vec![
            serde_json::json!({"role": "system", "content": "base instructions"}),
            serde_json::json!({"role": "user", "content": "work"}),
        ],
        None,
    );
    assert_eq!(
        rendered,
        "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\nbase instructions<|im_end|>\n\
         <|im_start|>user\nwork<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

#[test]
fn trailing_system_messages_render_after_tool_history() {
    let rendered = render(
        vec![
            serde_json::json!({"role": "system", "content": "base instructions"}),
            serde_json::json!({"role": "user", "content": "weather?"}),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{"function": {
                    "name": "get_weather",
                    "arguments": {"city": "Berlin"}
                }}]
            }),
            serde_json::json!({"role": "tool", "content": "18 C"}),
            serde_json::json!({"role": "system", "content": "budget: iteration 2/8"}),
        ],
        None,
    );
    assert!(rendered.starts_with(
        "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\nbase instructions<|im_end|>\n\
         <|im_start|>user\nweather?<|im_end|>\n"
    ));
    assert!(rendered.contains(
        "<|im_start|>user\n<tool_response>\n18 C\n</tool_response><|im_end|>\n\
         <|im_start|>system\nbudget: iteration 2/8<|im_end|>\n\
         <|im_start|>assistant\n"
    ));
}

#[test]
fn tool_prefix_stays_stable_when_only_the_trailing_anchor_changes() {
    let messages = vec![
        serde_json::json!({"role": "system", "content": "base instructions"}),
        serde_json::json!({"role": "user", "content": "work"}),
    ];
    let tools = Some(vec![serde_json::json!({
        "type": "function",
        "function": {"name": "code.run", "parameters": {"type": "object"}}
    })]);
    let first = render(messages.clone(), tools.clone());
    let mut anchored_messages = messages;
    anchored_messages.push(serde_json::json!({
        "role": "system", "content": "budget: iteration 1/8"
    }));
    let anchored = render(anchored_messages, tools);
    let prefix = first
        .strip_suffix("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        .unwrap();
    assert_eq!(
        anchored,
        format!(
            "{prefix}<|im_start|>system\nbudget: iteration 1/8<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    );
}

#[test]
fn thinking_retry_changes_only_the_generation_suffix() {
    let messages = vec![
        serde_json::json!({"role": "system", "content": "base instructions"}),
        serde_json::json!({"role": "user", "content": "work"}),
    ];
    let tools = Some(vec![serde_json::json!({
        "type": "function",
        "function": {"name": "code.run", "parameters": {"type": "object"}}
    })]);
    let thinking = render_with_thinking(messages.clone(), tools.clone(), true);
    let no_thinking = render_with_thinking(messages, tools, false);
    let thinking_conversation = thinking
        .strip_suffix("<|im_start|>assistant\n<think>\n")
        .unwrap();
    let no_thinking_conversation = no_thinking
        .strip_suffix("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        .unwrap();
    assert_eq!(no_thinking_conversation, thinking_conversation);
}

#[test]
fn reasoning_effort_none_preserves_prefix_and_disables_thinking_suffix() {
    let renderer = Renderer::from_source(TEMPLATE).unwrap();
    let messages = vec![
        serde_json::json!({"role": "system", "content": "base instructions"}),
        serde_json::json!({"role": "user", "content": "work"}),
    ];
    let mut extra = serde_json::Map::new();
    extra.insert("reasoning_effort".into(), serde_json::json!("none"));
    let rendered = renderer
        .render(&ChatRequest {
            messages: messages.clone(),
            tools: None,
            documents: None,
            add_generation_prompt: true,
            extra,
        })
        .unwrap();
    assert_eq!(rendered, render_with_thinking(messages, None, false));
}

#[test]
fn reasoning_effort_null_defaults_to_xhigh() {
    let renderer = Renderer::from_source(TEMPLATE).unwrap();
    let messages = vec![
        serde_json::json!({"role": "system", "content": "base instructions"}),
        serde_json::json!({"role": "user", "content": "work"}),
    ];
    let mut extra = serde_json::Map::new();
    extra.insert("reasoning_effort".into(), serde_json::Value::Null);
    let rendered = renderer
        .render(&ChatRequest {
            messages: messages.clone(),
            tools: None,
            documents: None,
            add_generation_prompt: true,
            extra,
        })
        .unwrap();
    assert_eq!(rendered, render_with_thinking(messages, None, true));
}

#[test]
fn trailing_system_rejects_images_and_leading_tool_opens_user_turn() {
    let renderer = Renderer::from_source(TEMPLATE).unwrap();
    let bad = renderer.render(&ChatRequest {
        messages: vec![
            serde_json::json!({"role": "user", "content": "hi"}),
            serde_json::json!({"role": "system", "content": [{"type": "image", "image": "x"}]}),
        ],
        tools: None,
        documents: None,
        add_generation_prompt: true,
        extra: serde_json::Map::new(),
    });
    assert!(bad.is_err());

    let leading_tool = render(
        vec![
            serde_json::json!({"role": "tool", "content": "18 C"}),
            serde_json::json!({"role": "user", "content": "thanks"}),
        ],
        None,
    );
    assert!(leading_tool
        .contains("<|im_start|>user\n<tool_response>\n18 C\n</tool_response><|im_end|>\n"));
}
