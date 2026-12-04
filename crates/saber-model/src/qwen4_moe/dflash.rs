//! Strict `config.json` parser for `RadixArk/Qwen4-35B-A3B-Dflash2` (`DFlash2DraftModel`).

use serde_json::{json, Value};

use crate::qwen4_exp::fields::Fields;
use crate::qwen4_moe::Qwen4MoeConfig;
use crate::ModelError;

fn err(msg: impl Into<String>) -> ModelError {
    ModelError::Config(msg.into())
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4Dflash2Config {
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub draft_vocab_size: u32,
    pub num_hidden_layers: u32,
    pub intermediate_size: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub sliding_window: u32,
    pub rms_norm_eps: f64,
    pub use_gemma_norm: bool,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub block_size: u32,
    pub target_layer_ids: Vec<u32>,
    pub mask_token_id: u32,
    pub conv_kernel_size: u32,
    pub conv_group_size: u32,
    pub selector_rank: u32,
    pub selector_top_k: u32,
    pub output_multiplier: f64,
}

impl Qwen4Dflash2Config {
    pub fn from_config_json(text: &str) -> Result<Self, ModelError> {
        let root: Value = serde_json::from_str(text)?;
        let mut f = Fields::new("", &root)?;
        f.expect("architectures", &json!(["DFlash2DraftModel"]))?;
        let hidden_size = f.u32("hidden_size")?;
        let vocab_size = f.u32("vocab_size")?;
        let draft_vocab_size = f.u32("draft_vocab_size")?;
        let num_hidden_layers = f.u32("num_hidden_layers")?;
        let intermediate_size = f.u32("intermediate_size")?;
        let num_attention_heads = f.u32("num_attention_heads")?;
        let num_key_value_heads = f.u32("num_key_value_heads")?;
        let head_dim = f.u32("head_dim")?;
        let sliding_window = f.u32("sliding_window")?;
        let rms_norm_eps = f.f64("rms_norm_eps")?;
        let use_gemma_norm = f.bool("use_gemma_norm")?;
        let rope_theta = f.f64("rope_theta")?;
        let partial_rotary_factor = f.f64("partial_rotary_factor")?;
        let block_size = f.u32("block_size")?;
        f.expect("is_causal", &json!(true))?;
        f.expect("hidden_act", &json!("silu"))?;
        f.expect("attention_bias", &json!(false))?;
        f.expect("has_embed_tokens", &json!(false))?;
        f.expect("tie_word_embeddings", &json!(false))?;
        f.ack("model_type");
        f.ack("max_position_embeddings");
        f.ack("initializer_range");
        f.ack("attention_dropout");
        f.ack("layer_types");
        f.ack("use_sliding_window");
        f.ack("max_window_layers");
        f.ack("rope_scaling");
        f.ack("rope_parameters");
        f.ack("rope_is_neox_style");
        f.ack("is_neox_style");
        f.ack("attention_sink_bias");
        f.ack("pad_token_id");
        f.ack("bos_token_id");
        f.ack("eos_token_id");
        f.ack("num_target_layers");
        f.ack("torch_dtype");
        f.ack("dtype");
        f.ack("specforge_artifact");

        let mut dc = f.object("dflash_config")?;
        f.finish()?;

        let dc_block_size = dc.u32("block_size")?;
        if dc_block_size != block_size {
            return Err(err(format!(
                "dflash_config.block_size ({dc_block_size}) != block_size ({block_size})"
            )));
        }
        let target_layer_ids = dc.u32_array("target_layer_ids")?;
        let mask_token_id = dc.u32("mask_token_id")?;
        dc.expect("attention_mode", &json!("gqa"))?;
        let conv_kernel_size = dc.u32("conv_kernel_size")?;
        let conv_group_size = dc.u32("conv_group_size")?;
        let selector_rank = dc.u32("selector_rank")?;
        let selector_top_k = dc.u32("selector_top_k")?;
        let output_multiplier = dc.f64("output_multiplier")?;
        dc.ack("num_target_layers");
        dc.ack("mask_token");
        dc.ack("final_logit_softcapping");
        dc.ack("projector_type");
        dc.ack("attention_sink_bias");
        dc.ack("attention_value_scale");
        dc.finish()?;

        Ok(Self {
            hidden_size,
            vocab_size,
            draft_vocab_size,
            num_hidden_layers,
            intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            sliding_window,
            rms_norm_eps,
            use_gemma_norm,
            rope_theta,
            partial_rotary_factor,
            block_size,
            target_layer_ids,
            mask_token_id,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            output_multiplier,
        })
    }

    pub fn validate_against_target(&self, target: &Qwen4MoeConfig) -> Result<(), ModelError> {
        if self.hidden_size != target.hidden_size {
            return Err(err(format!(
                "dflash2 hidden_size {} != target {}",
                self.hidden_size, target.hidden_size
            )));
        }
        if self.vocab_size != target.vocab_size || self.draft_vocab_size != target.vocab_size {
            return Err(err(format!(
                "dflash2 vocab {}/{} != target {}",
                self.vocab_size, self.draft_vocab_size, target.vocab_size
            )));
        }
        if self.target_layer_ids.is_empty() {
            return Err(err("dflash2 target_layer_ids must not be empty"));
        }
        for &layer in &self.target_layer_ids {
            if layer >= target.num_layers() {
                return Err(err(format!(
                    "dflash2 target_layer_id {layer} >= num_layers {}",
                    target.num_layers()
                )));
            }
        }
        if self.block_size != 8 {
            return Err(err(format!("dflash2 block_size {} != 8", self.block_size)));
        }
        if self.selector_rank != 256 || self.selector_top_k != 16 {
            return Err(err(format!(
                "dflash2 selector ({}, {}) != (256, 16)",
                self.selector_rank, self.selector_top_k
            )));
        }
        if self.conv_kernel_size != 2 || self.conv_group_size != 16 {
            return Err(err(format!(
                "dflash2 conv ({}, {}) != (2, 16)",
                self.conv_kernel_size, self.conv_group_size
            )));
        }
        Ok(())
    }

    #[must_use]
    pub fn fc_in_dim(&self) -> u32 {
        self.hidden_size * self.target_layer_ids.len() as u32
    }
}
