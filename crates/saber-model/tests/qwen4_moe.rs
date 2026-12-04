use saber_model::qwen4_exp::ple_hash::PleHash;
use saber_model::qwen4_moe::pack_plan::{PackPlan, Placement, WeightClass};
use saber_model::qwen4_moe::{LayerKind, Qwen4Dflash2Config, Qwen4MoeConfig};

const QWEN4_35B_A3B_CONFIG: &str = r#"{
  "architectures": ["Qwen4MoeForConditionalGeneration"],
  "image_token_id": 248056,
  "language_model_only": false,
  "model_type": "qwen4_moe",
  "text_config": {
    "attention_bias": false,
    "attention_dropout": 0.0,
    "bos_token_id": 248044,
    "dtype": "bfloat16",
    "eos_token_id": 248044,
    "full_attention_interval": 4,
    "hc_count": 4,
    "hc_lowrank": 256,
    "head_dim": 256,
    "heads_per_ngram": 8,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": 128,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 4,
    "initializer_range": 0.02,
    "layer_types": [
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention"
    ],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "make_ngram_vocab_size_divisible_by": 512,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 1048576,
    "model_type": "qwen4_moe_text",
    "moe_intermediate_size": 512,
    "mtp": {
      "hybrid": true,
      "layer_types": ["full_attention"],
      "mtp_use_hidden_state_from_layer": null,
      "num_hidden_layers": 1,
      "rope_theta": 10000000
    },
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": false,
    "ngram_size": 3,
    "ngram_vocab_size_base": 10000000,
    "num_attention_heads": 16,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 40,
    "num_key_value_heads": 2,
    "output_gate_type": "sigmoid",
    "output_router_logits": false,
    "pad_token_id": null,
    "partial_rotary_factor": 0.25,
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 2048,
    "ple_layer_ids": [2],
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
      "mrope_interleaved": true,
      "mrope_section": [11, 11, 10],
      "partial_rotary_factor": 0.25,
      "rope_theta": 10000000,
      "rope_type": "default"
    },
    "router_aux_loss_coef": 0.001,
    "shared_expert_intermediate_size": 512,
    "split_ngram_parts": 128,
    "tie_word_embeddings": false,
    "use_cache": true,
    "vocab_size": 248320
  },
  "tie_word_embeddings": false,
  "transformers_version": "5.26.0.dev0",
  "video_token_id": 248057,
  "vision_config": {
    "deepstack_visual_indexes": [],
    "depth": 27,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 4304,
    "model_type": "qwen4_moe_vision",
    "num_heads": 16,
    "num_position_embeddings": 2304,
    "out_hidden_size": 2048,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2
  },
  "vision_end_token_id": 248054,
  "vision_start_token_id": 248053
}"#;

const QWEN4_DFLASH2_CONFIG: &str = r#"{
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "initializer_range": 0.02,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "attention_dropout": 0.0,
  "is_causal": true,
  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "max_window_layers": 5,
  "rope_theta": 10000000,
  "partial_rotary_factor": 1.0,
  "rope_scaling": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
  "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
  "rope_is_neox_style": true,
  "is_neox_style": true,
  "attention_sink_bias": false,
  "pad_token_id": null,
  "bos_token_id": null,
  "eos_token_id": null,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [19, 23, 27, 31, 35],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": ["DFlash2DraftModel"],
  "torch_dtype": "bfloat16",
  "specforge_artifact": {"format": "sglang", "version": 1, "converter_version": 1, "sglang_commit": "c19e9c7d"},
  "dtype": "bfloat16"
}"#;

#[test]
fn parses_qwen4_35b_a3b_config_and_validates_tp2() {
    let cfg = Qwen4MoeConfig::from_config_json(QWEN4_35B_A3B_CONFIG).expect("parse config");
    cfg.validate_tp2().expect("validate tp2");
    assert_eq!(cfg.num_layers(), 40);
    assert_eq!(cfg.layers[0], LayerKind::Gdn);
    assert_eq!(cfg.layers[3], LayerKind::Qsa);
    assert!(cfg.is_ple_layer(1));
    assert!(!cfg.is_ple_layer(0));
    assert_eq!(cfg.hc_width(), 8192);
    assert_eq!(cfg.q_proj_rows(), 8192);
    assert_eq!(cfg.kv_proj_rows(), 512);
    assert_eq!(cfg.qsa.block_topk(), 512);
    assert_eq!(cfg.qsa.qk_proj_rows(), 640);
    assert_eq!(cfg.ple.ngram_heads(), 16);
    assert_eq!(cfg.ple.row_dim(), 128);
    assert_eq!(cfg.ple_padded_rows(), 160_003_584);
    assert_eq!(cfg.ple_rows_per_shard(), 1_250_028);

    let hash = PleHash::derive(&cfg.ple, cfg.vocab_size, cfg.eos_token_id, 0);
    assert_eq!(hash.heads(), 16);
    assert_eq!(hash.multipliers.len(), 3);
}

#[test]
fn parses_and_validates_dflash2_config() {
    let target = Qwen4MoeConfig::from_config_json(QWEN4_35B_A3B_CONFIG).expect("target");
    let df = Qwen4Dflash2Config::from_config_json(QWEN4_DFLASH2_CONFIG).expect("dflash2");
    df.validate_against_target(&target).expect("compatible");
    assert_eq!(df.fc_in_dim(), 10240);
    assert_eq!(df.target_layer_ids, vec![19, 23, 27, 31, 35]);
    assert!(!df.use_gemma_norm);
}

#[test]
fn pack_plan_covers_all_layers_and_globals() {
    let cfg = Qwen4MoeConfig::from_config_json(QWEN4_35B_A3B_CONFIG).expect("config");
    let layers = PackPlan::all_layers(&cfg).expect("all_layers");
    let globals = PackPlan::globals(&cfg).expect("globals");

    let ple_recs: Vec<_> = layers
        .records
        .iter()
        .filter(|r| r.class == WeightClass::Ple)
        .collect();
    assert_eq!(ple_recs.len(), 9);

    let r0_experts = layers
        .records
        .iter()
        .filter(|r| r.class == WeightClass::RoutedExpert && r.placement == Placement::Rank(0))
        .count();
    let r1_experts = layers
        .records
        .iter()
        .filter(|r| r.class == WeightClass::RoutedExpert && r.placement == Placement::Rank(1))
        .count();
    assert_eq!(r0_experts, 40 * 128 * 2);
    assert_eq!(r1_experts, 40 * 128 * 2);

    let qsa_idx = layers
        .records
        .iter()
        .filter(|r| r.class == WeightClass::QsaIndexer)
        .count();
    assert_eq!(qsa_idx, 10 * 3);

    assert_eq!(globals.records.len(), 2 + 2 + 3);
}

#[test]
fn qwen4_chat_template_renders_if_provided() {
    let Ok(path) = std::env::var("QWEN4_CHAT_TEMPLATE") else {
        return;
    };
    let renderer = saber_model::Renderer::from_file(&path).expect("compile qwen4 template");
    let req = saber_model::ChatRequest {
        messages: vec![
            serde_json::json!({"role": "user", "content": "Weather in Munich?"}),
            serde_json::json!({
                "role": "assistant",
                "reasoning_content": "Let me check.",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Munich"}}
                }]
            }),
            serde_json::json!({
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "get_weather",
                "content": "{\"temp_c\": 14}"
            }),
        ],
        tools: Some(vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        })]),
        add_generation_prompt: true,
        ..Default::default()
    };
    let out = renderer.render(&req).expect("render qwen4 tool flow");
    assert!(out.contains("Reasoning effort is set to high."), "{out}");
    assert!(out.contains("<function=get_weather>"), "{out}");
    assert!(out.contains("<|im_start|>tool\n"), "{out}");
    assert!(out.ends_with("<|im_start|>assistant\n<think>"), "{out}");
}
