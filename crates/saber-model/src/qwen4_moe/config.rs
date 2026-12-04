//! Strict `config.json` parser for `Qwen/Qwen4-35B-A3B` (`model_type: "qwen4_moe"`).
//!
//! Refuses unknown or missing fields by dotted path and validates the TP2/EP2 runtime geometry
//! (40 layers, `H=2048`, 4-stream HC with `hc_lowrank=256`, layer-1 PLE with `ple_embed_dim=2048`,
//! GQA8 QSA with `4/1 x 128` indexer, GDN `16/32 x 128` with sigmoid gate, 256 experts top-8).

use serde_json::{json, Value};

use crate::qwen4_exp::config::PleConfig;
use crate::qwen4_exp::fields::Fields;
use crate::ModelError;

fn err(msg: impl Into<String>) -> ModelError {
    ModelError::Config(msg.into())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Gdn,
    Qsa,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttentionConfig {
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub output_gate_sigmoid: bool,
    pub bias: bool,
    pub max_position_embeddings: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QsaConfig {
    pub n_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub budget: u32,
    pub compress_ratio: u32,
}

impl QsaConfig {
    #[must_use]
    pub const fn block_topk(&self) -> u32 {
        self.budget / self.compress_ratio
    }

    #[must_use]
    pub const fn qk_proj_rows(&self) -> u32 {
        (self.n_heads + self.kv_heads) * self.head_dim
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RopeConfig {
    pub theta: f64,
    pub partial_rotary_factor: f64,
    pub mrope_section: Vec<u32>,
    pub mrope_interleaved: bool,
}

impl RopeConfig {
    #[must_use]
    pub fn rotary_dim(&self, head_dim: u32) -> u32 {
        (f64::from(head_dim) * self.partial_rotary_factor).round() as u32
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GdnConfig {
    pub num_key_heads: u32,
    pub num_value_heads: u32,
    pub key_head_dim: u32,
    pub value_head_dim: u32,
    pub conv_kernel: u32,
    pub ssm_dtype_f32: bool,
}

impl GdnConfig {
    #[must_use]
    pub const fn key_dim(&self) -> u32 {
        self.num_key_heads * self.key_head_dim
    }

    #[must_use]
    pub const fn value_dim(&self) -> u32 {
        self.num_value_heads * self.value_head_dim
    }

    #[must_use]
    pub const fn qkv_rows(&self) -> u32 {
        2 * self.key_dim() + self.value_dim()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MoeConfig {
    pub num_experts: u32,
    pub top_k: u32,
    pub intermediate: u32,
    pub shared_intermediate: u32,
    pub norm_topk_prob: bool,
    pub act_silu: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HcConfig {
    pub count: u32,
    pub lowrank: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MtpConfig {
    pub num_layers: u32,
    pub dedicated_embeddings: bool,
    pub hybrid: bool,
    pub layer_types: Vec<LayerKind>,
    pub rope_theta: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub depth: u32,
    pub hidden_size: u32,
    pub num_heads: u32,
    pub intermediate_size: u32,
    pub out_hidden_size: u32,
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub spatial_merge_size: u32,
    pub in_channels: u32,
    pub num_position_embeddings: u32,
    pub deepstack_visual_indexes: Vec<u32>,
    pub act_gelu_tanh: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4MoeConfig {
    pub hidden_size: u32,
    pub layers: Vec<LayerKind>,
    pub full_attention_interval: u32,
    pub vocab_size: u32,
    pub tie_word_embeddings: bool,
    pub rms_norm_eps: f64,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub attention: AttentionConfig,
    pub qsa: QsaConfig,
    pub rope: RopeConfig,
    pub gdn: GdnConfig,
    pub moe: MoeConfig,
    pub hc: HcConfig,
    pub ple: PleConfig,
    pub mtp: Option<MtpConfig>,
    pub vision: Option<VisionConfig>,
}

fn str_vec(f: &mut Fields<'_>, key: &str, path: &str) -> Result<Vec<String>, ModelError> {
    f.array(key)?
        .iter()
        .map(|v| {
            v.as_str()
                .map(ToOwned::to_owned)
                .ok_or_else(|| err(format!("{path}: expected string array, got {v}")))
        })
        .collect()
}

fn parse_layer_kind(raw: &str, path: &str) -> Result<LayerKind, ModelError> {
    match raw {
        "linear_attention" => Ok(LayerKind::Gdn),
        "full_attention" => Ok(LayerKind::Qsa),
        other => Err(err(format!("{path}: unsupported layer type {other:?}"))),
    }
}

fn parse_vision(value: &Value) -> Result<VisionConfig, ModelError> {
    let mut f = Fields::new("vision_config", value)?;
    f.expect("model_type", &json!("qwen4_moe_vision"))?;
    f.expect("hidden_act", &json!("gelu_pytorch_tanh"))?;
    let out = VisionConfig {
        depth: f.u32("depth")?,
        hidden_size: f.u32("hidden_size")?,
        num_heads: f.u32("num_heads")?,
        intermediate_size: f.u32("intermediate_size")?,
        out_hidden_size: f.u32("out_hidden_size")?,
        patch_size: f.u32("patch_size")?,
        temporal_patch_size: f.u32("temporal_patch_size")?,
        spatial_merge_size: f.u32("spatial_merge_size")?,
        in_channels: f.u32("in_channels")?,
        num_position_embeddings: f.u32("num_position_embeddings")?,
        deepstack_visual_indexes: f.u32_array("deepstack_visual_indexes")?,
        act_gelu_tanh: true,
    };
    f.ack("initializer_range");
    f.finish()?;
    Ok(out)
}

fn parse_mtp(
    value: &Value,
    num_layers_outer: u32,
    dedicated_embeddings: bool,
) -> Result<MtpConfig, ModelError> {
    let mut f = Fields::new("text_config.mtp", value)?;
    let hybrid = f.bool("hybrid")?;
    let num_layers = f.u32("num_hidden_layers")?;
    if num_layers != num_layers_outer {
        return Err(err(format!(
            "text_config.mtp.num_hidden_layers ({num_layers}) != mtp_num_hidden_layers ({num_layers_outer})"
        )));
    }
    let raw_types = str_vec(&mut f, "layer_types", "text_config.mtp.layer_types")?;
    let mut layer_types = Vec::with_capacity(raw_types.len());
    for (i, t) in raw_types.iter().enumerate() {
        layer_types.push(parse_layer_kind(
            t,
            &format!("text_config.mtp.layer_types[{i}]"),
        )?);
    }
    if layer_types.len() != num_layers as usize {
        return Err(err(format!(
            "text_config.mtp.layer_types len {} != num_hidden_layers {num_layers}",
            layer_types.len()
        )));
    }
    let rope_theta = f.f64("rope_theta")?;
    f.ack("mtp_use_hidden_state_from_layer");
    f.finish()?;
    Ok(MtpConfig {
        num_layers,
        dedicated_embeddings,
        hybrid,
        layer_types,
        rope_theta,
    })
}

impl Qwen4MoeConfig {
    /// Parse a Hugging Face `config.json` string strictly.
    pub fn from_config_json(text: &str) -> Result<Self, ModelError> {
        let root: Value = serde_json::from_str(text)?;
        let mut top = Fields::new("", &root)?;
        top.expect("model_type", &json!("qwen4_moe"))?;
        let archs = str_vec(&mut top, "architectures", "architectures")?;
        if archs != ["Qwen4MoeForConditionalGeneration"] {
            return Err(err(format!(
                "architectures: expected [\"Qwen4MoeForConditionalGeneration\"], got {archs:?}"
            )));
        }
        let tie_top = top.bool("tie_word_embeddings")?;
        top.ack("language_model_only");
        top.ack("image_token_id");
        top.ack("video_token_id");
        top.ack("vision_start_token_id");
        top.ack("vision_end_token_id");
        top.ack("transformers_version");
        let vision = top
            .optional("vision_config")
            .map(parse_vision)
            .transpose()?;
        let mut tc = top.object("text_config")?;
        top.finish()?;

        tc.expect("model_type", &json!("qwen4_moe_text"))?;
        tc.expect("dtype", &json!("bfloat16"))?;
        let hidden_size = tc.u32("hidden_size")?;
        let num_hidden_layers = tc.u32("num_hidden_layers")?;
        let full_attention_interval = tc.u32("full_attention_interval")?;
        let raw_layer_types = str_vec(&mut tc, "layer_types", "text_config.layer_types")?;
        if raw_layer_types.len() != num_hidden_layers as usize {
            return Err(err(format!(
                "text_config.layer_types len {} != num_hidden_layers {num_hidden_layers}",
                raw_layer_types.len()
            )));
        }
        let mut layers = Vec::with_capacity(raw_layer_types.len());
        for (i, t) in raw_layer_types.iter().enumerate() {
            let kind = parse_layer_kind(t, &format!("text_config.layer_types[{i}]"))?;
            let expected = if (i as u32 + 1) % full_attention_interval == 0 {
                LayerKind::Qsa
            } else {
                LayerKind::Gdn
            };
            if kind != expected {
                return Err(err(format!(
                    "text_config.layer_types[{i}]: got {kind:?}, expected {expected:?} for full_attention_interval={full_attention_interval}"
                )));
            }
            layers.push(kind);
        }

        let tie_text = tc.bool("tie_word_embeddings")?;
        if tie_text != tie_top {
            return Err(err(format!(
                "tie_word_embeddings mismatch: top={tie_top}, text_config={tie_text}"
            )));
        }
        if tie_text {
            return Err(err("tie_word_embeddings=true is not supported"));
        }

        tc.expect("output_gate_type", &json!("sigmoid"))?;
        let attention = AttentionConfig {
            num_heads: tc.u32("num_attention_heads")?,
            num_kv_heads: tc.u32("num_key_value_heads")?,
            head_dim: tc.u32("head_dim")?,
            output_gate_sigmoid: true,
            bias: tc.bool("attention_bias")?,
            max_position_embeddings: tc.u32("max_position_embeddings")?,
        };
        if attention.bias {
            return Err(err("text_config.attention_bias=true is not supported"));
        }
        tc.ack("attention_dropout");

        let qsa = QsaConfig {
            n_heads: tc.u32("indexer_n_heads")?,
            kv_heads: tc.u32("indexer_kv_heads")?,
            head_dim: tc.u32("indexer_head_dim")?,
            budget: tc.u32("indexer_budget")?,
            compress_ratio: tc.u32("indexer_compress_ratio")?,
        };
        if qsa.kv_heads != 1 || qsa.compress_ratio == 0 || qsa.budget % qsa.compress_ratio != 0 {
            return Err(err(format!("text_config: unsupported QSA config {qsa:?}")));
        }

        let outer_partial = tc.f64("partial_rotary_factor")?;
        let mut rf = tc.object("rope_parameters")?;
        rf.expect("rope_type", &json!("default"))?;
        let rope = RopeConfig {
            theta: rf.f64("rope_theta")?,
            partial_rotary_factor: rf.f64("partial_rotary_factor")?,
            mrope_section: rf.u32_array("mrope_section")?,
            mrope_interleaved: rf.bool("mrope_interleaved")?,
        };
        rf.finish()?;
        if (rope.partial_rotary_factor - outer_partial).abs() > 1e-9 {
            return Err(err(format!(
                "partial_rotary_factor mismatch: {} vs {}",
                outer_partial, rope.partial_rotary_factor
            )));
        }
        let rot_dim = rope.rotary_dim(attention.head_dim);
        let section_sum: u32 = rope.mrope_section.iter().sum();
        if section_sum * 2 != rot_dim {
            return Err(err(format!(
                "mrope_section sum {section_sum} * 2 != rotary_dim {rot_dim}"
            )));
        }

        tc.expect("mamba_ssm_dtype", &json!("float32"))?;
        let gdn = GdnConfig {
            num_key_heads: tc.u32("linear_num_key_heads")?,
            num_value_heads: tc.u32("linear_num_value_heads")?,
            key_head_dim: tc.u32("linear_key_head_dim")?,
            value_head_dim: tc.u32("linear_value_head_dim")?,
            conv_kernel: tc.u32("linear_conv_kernel_dim")?,
            ssm_dtype_f32: true,
        };

        tc.expect("hidden_act", &json!("silu"))?;
        let norm_topk_prob = match tc.optional("norm_topk_prob") {
            Some(v) => v.as_bool().ok_or_else(|| {
                err(format!(
                    "text_config.norm_topk_prob: expected bool, got {v}"
                ))
            })?,
            None => true,
        };
        let moe = MoeConfig {
            num_experts: tc.u32("num_experts")?,
            top_k: tc.u32("num_experts_per_tok")?,
            intermediate: tc.u32("moe_intermediate_size")?,
            shared_intermediate: tc.u32("shared_expert_intermediate_size")?,
            norm_topk_prob,
            act_silu: true,
        };
        tc.ack("router_aux_loss_coef");
        tc.ack("output_router_logits");

        let hc = HcConfig {
            count: tc.u32("hc_count")?,
            lowrank: tc.u32("hc_lowrank")?,
        };
        if hc.count == 0 || hc.lowrank == 0 {
            return Err(err(format!("text_config: invalid HC config {hc:?}")));
        }

        let ple_layer_ids = tc.u32_array("ple_layer_ids")?;
        for &id in &ple_layer_ids {
            if id == 0 || id > num_hidden_layers {
                return Err(err(format!(
                    "text_config.ple_layer_ids: {id} out of 1..={num_hidden_layers}"
                )));
            }
        }
        let hash_seed = match tc.optional("seed") {
            Some(v) => v
                .as_u64()
                .ok_or_else(|| err(format!("text_config.seed: expected u64, got {v}")))?,
            None => 1234,
        };
        let ple = PleConfig {
            layer_ids_one_based: ple_layer_ids,
            embed_dim: tc.u32("ple_embed_dim")?,
            conv_kernel: tc.u32("ple_conv_kernel_size")?,
            ngram_size: tc.u32("ngram_size")?,
            heads_per_ngram: tc.u32("heads_per_ngram")?,
            ngram_vocab_size_base: tc.u64("ngram_vocab_size_base")?,
            vocab_divisible_by: tc.u64("make_ngram_vocab_size_divisible_by")?,
            split_parts: tc.u32("split_ngram_parts")?,
            hash_seed,
        };
        if ple.embed_dim % ple.ngram_heads() != 0 {
            return Err(err(format!(
                "text_config.ple_embed_dim {} not divisible by ngram_heads {}",
                ple.embed_dim,
                ple.ngram_heads()
            )));
        }

        let mtp_num = match tc.optional("mtp_num_hidden_layers") {
            Some(v) => v
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| {
                    err(format!(
                        "text_config.mtp_num_hidden_layers: expected u32, got {v}"
                    ))
                })?,
            None => 0,
        };
        let mtp_ded = match tc.optional("mtp_use_dedicated_embeddings") {
            Some(v) => v.as_bool().ok_or_else(|| {
                err(format!(
                    "text_config.mtp_use_dedicated_embeddings: expected bool, got {v}"
                ))
            })?,
            None => false,
        };
        let mtp = tc
            .optional("mtp")
            .map(|v| parse_mtp(v, mtp_num, mtp_ded))
            .transpose()?;

        let vocab_size = tc.u32("vocab_size")?;
        let rms_norm_eps = tc.f64("rms_norm_eps")?;
        let bos_token_id = tc.u32("bos_token_id")?;
        let eos_token_id = tc.u32("eos_token_id")?;
        tc.ack("pad_token_id");
        tc.ack("use_cache");
        tc.ack("initializer_range");
        tc.finish()?;

        Ok(Self {
            hidden_size,
            layers,
            full_attention_interval,
            vocab_size,
            tie_word_embeddings: tie_text,
            rms_norm_eps,
            bos_token_id,
            eos_token_id,
            attention,
            qsa,
            rope,
            gdn,
            moe,
            hc,
            ple,
            mtp,
            vision,
        })
    }

    #[must_use]
    pub fn num_layers(&self) -> u32 {
        self.layers.len() as u32
    }

    #[must_use]
    pub const fn hc_width(&self) -> u32 {
        self.hc.count * self.hidden_size
    }

    #[must_use]
    pub const fn q_proj_rows(&self) -> u32 {
        let factor = if self.attention.output_gate_sigmoid {
            2
        } else {
            1
        };
        self.attention.num_heads * self.attention.head_dim * factor
    }

    #[must_use]
    pub const fn kv_proj_rows(&self) -> u32 {
        self.attention.num_kv_heads * self.attention.head_dim
    }

    #[must_use]
    pub fn is_ple_layer(&self, layer: u32) -> bool {
        self.ple.layer_indices().contains(&layer)
    }

    #[must_use]
    pub fn ple_padded_rows(&self) -> u64 {
        let h = crate::qwen4_exp::ple_hash::PleHash::derive(
            &self.ple,
            self.vocab_size,
            self.eos_token_id,
            0,
        );
        let raw: u64 = h.sizes.iter().map(|&s| s as u64).sum();
        let div = self.ple.vocab_divisible_by.max(1);
        raw.div_ceil(div) * div
    }

    #[must_use]
    pub fn ple_rows_per_shard(&self) -> u64 {
        self.ple_padded_rows() / u64::from(self.ple.split_parts)
    }

    /// Validate that this config matches the supported TP2/EP2 Qwen4-35B-A3B kernel geometry.
    pub fn validate_tp2(&self) -> Result<(), ModelError> {
        if self.hidden_size != 2048 {
            return Err(err(format!(
                "qwen4_moe TP2 requires hidden_size=2048, got {}",
                self.hidden_size
            )));
        }
        if self.hc.count != 4 || self.hc.lowrank != 256 {
            return Err(err(format!(
                "qwen4_moe TP2 requires hc_count=4 and hc_lowrank=256, got {:?}",
                self.hc
            )));
        }
        if self.attention.num_heads != 16
            || self.attention.num_kv_heads != 2
            || self.attention.head_dim != 256
        {
            return Err(err(format!(
                "qwen4_moe TP2 requires GQA8 (16/2 x 256), got {:?}",
                self.attention
            )));
        }
        if self.qsa.n_heads != 4
            || self.qsa.kv_heads != 1
            || self.qsa.head_dim != 128
            || self.qsa.budget != 2048
            || self.qsa.compress_ratio != 4
        {
            return Err(err(format!(
                "qwen4_moe TP2 requires QSA 4/1x128 budget 2048 compress 4, got {:?}",
                self.qsa
            )));
        }
        if self.gdn.num_key_heads != 16
            || self.gdn.num_value_heads != 32
            || self.gdn.key_head_dim != 128
            || self.gdn.value_head_dim != 128
            || self.gdn.conv_kernel != 4
        {
            return Err(err(format!(
                "qwen4_moe TP2 requires GDN 16/32 x 128 conv 4, got {:?}",
                self.gdn
            )));
        }
        if self.moe.num_experts != 256
            || self.moe.top_k != 8
            || self.moe.intermediate != 512
            || self.moe.shared_intermediate != 512
        {
            return Err(err(format!(
                "qwen4_moe TP2 requires 256 experts top-8 inter 512, got {:?}",
                self.moe
            )));
        }
        if self.ple.embed_dim != 2048
            || self.ple.conv_kernel != 4
            || self.ple.ngram_size != 3
            || self.ple.heads_per_ngram != 8
        {
            return Err(err(format!(
                "qwen4_moe TP2 requires PLE embed_dim=2048 conv=4 ngram=3 heads=8, got {:?}",
                self.ple
            )));
        }
        if self.vocab_size % 2 != 0 {
            return Err(err(format!(
                "vocab_size {} is not divisible by TP2",
                self.vocab_size
            )));
        }
        Ok(())
    }
}
