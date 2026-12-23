//! NemoChonk (Mistral 5) architecture configuration, Tekken v15 BPE tokenizer,
//! and segment-by-segment chat prompt encoder.

use std::collections::HashMap;
use std::path::Path;

use base64::Engine as _;
use fancy_regex::Regex;
use serde_json::{Map, Value};

use crate::ModelError;

/// Special token IDs for Mistral Tekken v15 (`tekken.json`).
pub mod special {
    pub const UNK: u32 = 0;
    pub const BOS: u32 = 1;
    pub const EOS: u32 = 2;
    pub const INST_OPEN: u32 = 3;
    pub const INST_CLOSE: u32 = 4;
    pub const TOOLS_OPEN: u32 = 5;
    pub const TOOLS_CLOSE: u32 = 6;
    pub const TOOL_RESULTS_OPEN: u32 = 7;
    pub const TOOL_RESULTS_CLOSE: u32 = 8;
    pub const TOOL_CALLS: u32 = 9;
    pub const PAD: u32 = 11;
    pub const SYSTEM_OPEN: u32 = 17;
    pub const SYSTEM_CLOSE: u32 = 18;
    pub const ARGS: u32 = 32;
    pub const CALL_ID: u32 = 33;
    pub const THINK_OPEN: u32 = 34;
    pub const THINK_CLOSE: u32 = 35;
    pub const SETTINGS_OPEN: u32 = 36;
    pub const SETTINGS_CLOSE: u32 = 37;
}

/// Mixer type for one NemoChonk transformer block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    /// Gated Delta Product linear attention (`M` in `hybrid_layer_pattern`).
    Gdp,
    /// DeepSeek Sparse Attention MQA (`*` in `hybrid_layer_pattern`).
    Dsa,
}

/// FFN type for one NemoChonk transformer block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    /// Mixer-only block (no FFN).
    None,
    /// Dense squared-ReLU FFN (`-` in `hybrid_layer_pattern`).
    Dense,
    /// Latent-bottleneck MoE (`E` in `hybrid_layer_pattern`).
    Moe,
}

/// One logical block in the 40-layer NemoChonk stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSpec {
    pub index: usize,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
}

/// Parsed NemoChonk model hyperparameters (`params.json` or `config.json`).
#[derive(Debug, Clone)]
pub struct NemoChonkConfig {
    pub dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub dense_hidden_dim: usize,
    pub squared_relu_clamp: f32,
    pub wide_residual_streams: usize,
    pub wide_residual_max_forget: f32,
    // DSA full attention
    pub attn_n_heads: usize,
    pub attn_n_kv_heads: usize,
    pub attn_head_dim: usize,
    pub dsa_topk: usize,
    pub dsa_n_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_norm_eps: f32,
    // GDP linear attention
    pub gdp_n_qk_heads: usize,
    pub gdp_n_v_heads: usize,
    pub gdp_qk_head_dim: usize,
    pub gdp_v_head_dim: usize,
    pub gdp_conv_kernel: usize,
    pub gdp_num_householder: usize,
    pub gdp_decay_lower_bound: Option<f32>,
    // Latent-bottleneck MoE
    pub moe_num_experts: usize,
    pub moe_top_k: usize,
    pub moe_routed_scale: f32,
    pub moe_expert_hidden_dim: usize,
    pub moe_latent_dim: usize,
    pub moe_renorm_normalized: bool,
    pub moe_router_bias_on_logits: bool,
    pub moe_shortcut_pos1: bool,
    pub hybrid_layer_pattern: String,
    pub blocks: Vec<BlockSpec>,
}

/// Parse `hybrid_layer_pattern` (e.g. `"M-M-M*EM..."`) into grouped `[M*][-E]?` blocks.
pub fn parse_layer_pattern(pattern: &str) -> Result<Vec<BlockSpec>, ModelError> {
    let bytes = pattern.as_bytes();
    let mut i = 0;
    let mut blocks = Vec::new();
    while i < bytes.len() {
        let mixer = match bytes[i] {
            b'M' => MixerKind::Gdp,
            b'*' => MixerKind::Dsa,
            other => {
                return Err(ModelError::Config(format!(
                    "unexpected char '{}' at offset {i} in hybrid_layer_pattern",
                    other as char
                )));
            }
        };
        i += 1;
        let ffn = if i < bytes.len() {
            match bytes[i] {
                b'-' => {
                    i += 1;
                    FfnKind::Dense
                }
                b'E' => {
                    i += 1;
                    FfnKind::Moe
                }
                _ => FfnKind::None,
            }
        } else {
            FfnKind::None
        };
        blocks.push(BlockSpec {
            index: blocks.len(),
            mixer,
            ffn,
        });
    }
    if blocks.is_empty() {
        return Err(ModelError::Config("empty hybrid_layer_pattern".into()));
    }
    Ok(blocks)
}

impl NemoChonkConfig {
    /// Load configuration from a checkpoint directory (`params.json` preferred, falling back to `config.json`).
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, ModelError> {
        let dir = dir.as_ref();
        let params_path = dir.join("params.json");
        if params_path.is_file() {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(&params_path)?)?;
            return Self::from_params_json(&v);
        }
        let cfg_path = dir.join("config.json");
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
        Self::from_config_json(&v)
    }

    /// Parse Mistral's `params.json`.
    pub fn from_params_json(v: &Value) -> Result<Self, ModelError> {
        let req_usize = |ptr: &str| -> Result<usize, ModelError> {
            v.pointer(ptr)
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| ModelError::Config(format!("missing u64 {ptr}")))
        };
        let req_f32 = |ptr: &str| -> Result<f32, ModelError> {
            v.pointer(ptr)
                .and_then(Value::as_f64)
                .map(|x| x as f32)
                .ok_or_else(|| ModelError::Config(format!("missing f64 {ptr}")))
        };
        let pattern = v
            .get("hybrid_layer_pattern")
            .and_then(Value::as_str)
            .ok_or_else(|| ModelError::Config("missing hybrid_layer_pattern".into()))?
            .to_owned();
        let blocks = parse_layer_pattern(&pattern)?;
        let renorm = v
            .pointer("/moe/renorm_strategy")
            .and_then(Value::as_str)
            .unwrap_or("NORMALIZED_SIGMOID");
        let bias_space = v
            .pointer("/moe/router_bias_space")
            .and_then(Value::as_str)
            .unwrap_or("score");
        Ok(Self {
            dim: req_usize("/dim")?,
            vocab_size: req_usize("/vocab_size")?,
            max_position_embeddings: req_usize("/max_position_embeddings")?,
            rms_norm_eps: req_f32("/norm_eps")?,
            dense_hidden_dim: req_usize("/hidden_dim")?,
            squared_relu_clamp: v
                .pointer("/squared_relu_tanh_clamp_scale")
                .and_then(Value::as_f64)
                .unwrap_or(16.0) as f32,
            wide_residual_streams: req_usize("/residual/wide_residual/num_residuals")?,
            wide_residual_max_forget: req_f32("/residual/wide_residual/retention/max_forget")?,
            attn_n_heads: req_usize("/n_heads")?,
            attn_n_kv_heads: req_usize("/n_kv_heads")?,
            attn_head_dim: req_usize("/head_dim")?,
            dsa_topk: req_usize("/dsa/topk")?,
            dsa_n_heads: req_usize("/dsa/n_heads")?,
            dsa_head_dim: req_usize("/dsa/head_dim")?,
            dsa_norm_eps: req_f32("/dsa/norm_eps")?,
            gdp_n_qk_heads: req_usize("/gdp/n_qk_heads")?,
            gdp_n_v_heads: req_usize("/gdp/n_v_heads")?,
            gdp_qk_head_dim: req_usize("/gdp/qk_head_dim")?,
            gdp_v_head_dim: req_usize("/gdp/v_head_dim")?,
            gdp_conv_kernel: req_usize("/gdp/conv_kernel_size")?,
            gdp_num_householder: req_usize("/gdp/num_householder")?,
            gdp_decay_lower_bound: v
                .pointer("/gdp/decay/lower_bound")
                .and_then(Value::as_f64)
                .map(|x| x as f32),
            moe_num_experts: req_usize("/moe/num_experts")?,
            moe_top_k: req_usize("/moe/num_experts_per_tok")?,
            moe_routed_scale: req_f32("/moe/routed_scale")?,
            moe_expert_hidden_dim: req_usize("/moe/expert_hidden_dim")?,
            moe_latent_dim: req_usize("/moe/expert_latent_dim")?,
            moe_renorm_normalized: renorm == "NORMALIZED_SIGMOID",
            moe_router_bias_on_logits: bias_space == "logit",
            moe_shortcut_pos1: v
                .pointer("/moe/shortcut_moe_pos1")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            hybrid_layer_pattern: pattern,
            blocks,
        })
    }

    /// Parse HF-style `config.json` (with nested `text_config`).
    pub fn from_config_json(v: &Value) -> Result<Self, ModelError> {
        let tc = v.get("text_config").unwrap_or(v);
        let req_usize = |k: &str| -> Result<usize, ModelError> {
            tc.get(k)
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| ModelError::Config(format!("missing text_config.{k}")))
        };
        let req_f32 = |k: &str| -> Result<f32, ModelError> {
            tc.get(k)
                .and_then(Value::as_f64)
                .map(|x| x as f32)
                .ok_or_else(|| ModelError::Config(format!("missing text_config.{k}")))
        };
        let pattern = tc
            .get("hybrid_layer_pattern")
            .and_then(Value::as_str)
            .ok_or_else(|| ModelError::Config("missing text_config.hybrid_layer_pattern".into()))?
            .to_owned();
        let blocks = parse_layer_pattern(&pattern)?;
        let bias_space = tc
            .get("moe_router_bias_space")
            .and_then(Value::as_str)
            .unwrap_or("score");
        Ok(Self {
            dim: req_usize("hidden_size")?,
            vocab_size: req_usize("vocab_size")?,
            max_position_embeddings: req_usize("max_position_embeddings")?,
            rms_norm_eps: req_f32("rms_norm_eps")?,
            dense_hidden_dim: req_usize("intermediate_size")?,
            squared_relu_clamp: tc
                .get("squared_relu_tanh_clamp_scale")
                .and_then(Value::as_f64)
                .unwrap_or(16.0) as f32,
            wide_residual_streams: req_usize("wide_residual_num_streams")?,
            wide_residual_max_forget: req_f32("wide_residual_max_forget")?,
            attn_n_heads: req_usize("num_attention_heads")?,
            attn_n_kv_heads: req_usize("num_key_value_heads")?,
            attn_head_dim: req_usize("head_dim")?,
            dsa_topk: req_usize("dsa_topk")?,
            dsa_n_heads: req_usize("dsa_n_heads")?,
            dsa_head_dim: req_usize("dsa_head_dim")?,
            dsa_norm_eps: req_f32("dsa_norm_eps")?,
            gdp_n_qk_heads: req_usize("gdp_n_qk_heads")?,
            gdp_n_v_heads: req_usize("gdp_n_v_heads")?,
            gdp_qk_head_dim: req_usize("gdp_qk_head_dim")?,
            gdp_v_head_dim: req_usize("gdp_v_head_dim")?,
            gdp_conv_kernel: req_usize("gdp_conv_kernel_size")?,
            gdp_num_householder: req_usize("gdp_num_householder")?,
            gdp_decay_lower_bound: tc
                .get("gdp_decay_lower_bound")
                .and_then(Value::as_f64)
                .map(|x| x as f32),
            moe_num_experts: req_usize("moe_num_experts")?,
            moe_top_k: req_usize("moe_num_experts_per_tok")?,
            moe_routed_scale: req_f32("moe_routed_scale")?,
            moe_expert_hidden_dim: req_usize("moe_expert_hidden_dim")?,
            moe_latent_dim: req_usize("moe_expert_latent_dim")?,
            moe_renorm_normalized: true,
            moe_router_bias_on_logits: bias_space == "logit",
            moe_shortcut_pos1: tc
                .get("moe_shortcut_pos1")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            hybrid_layer_pattern: pattern,
            blocks,
        })
    }

    /// Number of GDP linear-attention blocks.
    #[must_use]
    pub fn num_gdp_layers(&self) -> usize {
        self.blocks.iter().filter(|b| b.mixer == MixerKind::Gdp).count()
    }

    /// Number of DSA full-attention blocks.
    #[must_use]
    pub fn num_dsa_layers(&self) -> usize {
        self.blocks.iter().filter(|b| b.mixer == MixerKind::Dsa).count()
    }

    /// Number of MoE blocks.
    #[must_use]
    pub fn num_moe_layers(&self) -> usize {
        self.blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count()
    }
}

/// Mistral Tekken v15 byte-level BPE tokenizer (`tekken.json`).
///
/// Layout:
/// * `0..num_special_tokens` (`1000`): special/control tokens (`<unk>`, `<s>`, `</s>`, `[INST]`,
///   `[THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[MODEL_SETTINGS]`, ...).
/// * `num_special_tokens..vocab_size`: base BPE vocabulary (`token_id = num_special + rank`),
///   with ranks `0..256` equal to raw single bytes `0x00..=0xFF`.
pub struct TekkenBpe {
    /// Bytes -> BPE merge rank (`0..vocab.len()`). Token ID = `num_special + rank`.
    ranks: HashMap<Vec<u8>, u32>,
    /// Token ID (`0..vocab_size`) -> raw bytes (UTF-8 name for specials, raw bytes for BPE).
    decoder: Vec<Vec<u8>>,
    /// Number of special token slots (`1000` for Tekken v15).
    num_special: u32,
    /// Special token string -> token ID.
    specials: HashMap<String, u32>,
    /// Special token strings sorted longest-first for greedy matching.
    special_names_desc: Vec<(String, u32)>,
    /// Whether token ID is skipped when `skip_special_tokens = true` (`is_control` in `tekken.json`).
    skip: Vec<bool>,
    /// Pre-tokenizer regex (`config.pattern`).
    pat: Regex,
}

impl std::fmt::Debug for TekkenBpe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TekkenBpe")
            .field("num_special", &self.num_special)
            .field("vocab_size", &self.decoder.len())
            .finish_non_exhaustive()
    }
}

impl TekkenBpe {
    /// Load `tekken.json` from a checkpoint directory or file path.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let path = path.as_ref();
        let file_path = if path.is_dir() {
            path.join("tekken.json")
        } else {
            path.to_path_buf()
        };
        let text = std::fs::read_to_string(&file_path)?;
        let json: Value = serde_json::from_str(&text)?;
        Self::from_json(&json)
    }

    /// Construct from a parsed `tekken.json` value.
    pub fn from_json(json: &Value) -> Result<Self, ModelError> {
        let err = |m: String| ModelError::Tokenizer(m);
        let cfg = json
            .get("config")
            .ok_or_else(|| err("tekken.json missing config".into()))?;
        let pattern = cfg
            .get("pattern")
            .and_then(Value::as_str)
            .ok_or_else(|| err("tekken.json missing config.pattern".into()))?;
        let num_special = cfg
            .get("default_num_special_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(1000) as u32;
        let pat = Regex::new(pattern)
            .map_err(|e| err(format!("tekken pattern compile failed: {e}")))?;

        let special_arr = json
            .get("special_tokens")
            .and_then(Value::as_array)
            .ok_or_else(|| err("tekken.json missing special_tokens".into()))?;
        let vocab_arr = json
            .get("vocab")
            .and_then(Value::as_array)
            .ok_or_else(|| err("tekken.json missing vocab".into()))?;

        let total = num_special as usize + vocab_arr.len();
        let mut decoder: Vec<Vec<u8>> = vec![Vec::new(); total];
        let mut skip: Vec<bool> = vec![false; total];
        let mut specials: HashMap<String, u32> = HashMap::with_capacity(special_arr.len());

        for entry in special_arr {
            let rank = entry
                .get("rank")
                .and_then(Value::as_u64)
                .ok_or_else(|| err("special_tokens entry missing rank".into()))?
                as u32;
            let token_str = entry
                .get("token_str")
                .and_then(Value::as_str)
                .ok_or_else(|| err(format!("special_tokens[{rank}] missing token_str")))?;
            let is_control = entry
                .get("is_control")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            if (rank as usize) < (num_special as usize) {
                decoder[rank as usize] = token_str.as_bytes().to_vec();
                skip[rank as usize] = is_control;
                if !token_str.starts_with("<SPECIAL_") {
                    specials.insert(token_str.to_owned(), rank);
                }
            }
        }

        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab_arr.len());
        for (idx, entry) in vocab_arr.iter().enumerate() {
            let rank = entry
                .get("rank")
                .and_then(Value::as_u64)
                .ok_or_else(|| err(format!("vocab[{idx}] missing rank")))?
                as u32;
            let b64 = entry
                .get("token_bytes")
                .and_then(Value::as_str)
                .ok_or_else(|| err(format!("vocab[{idx}] missing token_bytes")))?;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .map_err(|e| err(format!("vocab[{idx}] base64: {e}")))?;
            let id = num_special + rank;
            if (id as usize) >= decoder.len() {
                return Err(err(format!("vocab rank {rank} out of bounds")));
            }
            decoder[id as usize] = bytes.clone();
            ranks.insert(bytes, rank);
        }

        let mut special_names_desc: Vec<(String, u32)> =
            specials.iter().map(|(k, &v)| (k.clone(), v)).collect();
        special_names_desc.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        Ok(Self {
            ranks,
            decoder,
            num_special,
            specials,
            special_names_desc,
            skip,
            pat,
        })
    }

    /// Total vocabulary size (`num_special + bpe_vocab`).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    /// Number of reserved special token IDs (`1000` for Tekken v15).
    #[must_use]
    pub fn num_special_tokens(&self) -> u32 {
        self.num_special
    }

    /// Look up a named special token ID.
    #[must_use]
    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.specials.get(name).copied()
    }

    /// Encode plain text WITHOUT recognizing any special tokens (ordinary BPE bytes only).
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, ModelError> {
        let mut out = Vec::new();
        if text.is_empty() {
            return Ok(out);
        }
        let mut start = 0;
        while start < text.len() {
            let m = self
                .pat
                .find_from_pos(text, start)
                .map_err(|e| ModelError::Tokenizer(format!("regex match failed: {e}")))?;
            let Some(m) = m else {
                self.encode_piece(&text.as_bytes()[start..], &mut out);
                break;
            };
            if m.start() > start {
                self.encode_piece(&text.as_bytes()[start..m.start()], &mut out);
            }
            let end = m.end().max(m.start() + 1);
            self.encode_piece(&text.as_bytes()[m.start()..end], &mut out);
            start = end;
        }
        Ok(out)
    }

    /// Encode text while recognizing named special tokens first, encoding gaps as ordinary BPE.
    pub fn encode_with_specials(&self, text: &str) -> Result<Vec<u32>, ModelError> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            // Find earliest matching special token starting at or after `pos`.
            let mut best: Option<(usize, usize, u32)> = None;
            let rest = &text[pos..];
            for (name, id) in &self.special_names_desc {
                if let Some(rel) = rest.find(name.as_str()) {
                    let abs = pos + rel;
                    let replace = match best {
                        None => true,
                        Some((b_pos, b_len, _)) => {
                            abs < b_pos || (abs == b_pos && name.len() > b_len)
                        }
                    };
                    if replace {
                        best = Some((abs, name.len(), *id));
                    }
                }
            }
            if let Some((abs, len, id)) = best {
                if abs > pos {
                    out.extend(self.encode_ordinary(&text[pos..abs])?);
                }
                out.push(id);
                pos = abs + len;
            } else {
                out.extend(self.encode_ordinary(&text[pos..])?);
                break;
            }
        }
        Ok(out)
    }

    fn encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&rank) = self.ranks.get(piece) {
            out.push(self.num_special + rank);
            return;
        }
        if piece.len() == 1 {
            out.push(self.num_special + u32::from(piece[0]));
            return;
        }
        // Standard tiktoken BPE merge: parts[i] = (start_byte_offset, merge_rank_with_next).
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            let r = if i + 1 < piece.len() {
                self.ranks
                    .get(&piece[i..i + 2])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, r));
        }
        parts.push((piece.len(), u32::MAX));

        loop {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for (i, &(_, r)) in parts[..parts.len() - 2].iter().enumerate() {
                if r < min_rank {
                    min_rank = r;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            // Merge parts[min_idx] and parts[min_idx + 1].
            parts.remove(min_idx + 1);
            // Recompute merge rank at min_idx (with its new successor) and min_idx - 1.
            if min_idx + 2 < parts.len() {
                let s = parts[min_idx].0;
                let e = parts[min_idx + 2].0;
                parts[min_idx].1 = self.ranks.get(&piece[s..e]).copied().unwrap_or(u32::MAX);
            } else {
                parts[min_idx].1 = u32::MAX;
            }
            if min_idx > 0 {
                let s = parts[min_idx - 1].0;
                let e = parts[min_idx + 1].0;
                parts[min_idx - 1].1 = self.ranks.get(&piece[s..e]).copied().unwrap_or(u32::MAX);
            }
        }

        for w in parts.windows(2) {
            let slice = &piece[w[0].0..w[1].0];
            if let Some(&rank) = self.ranks.get(slice) {
                out.push(self.num_special + rank);
            } else {
                for &b in slice {
                    out.push(self.num_special + u32::from(b));
                }
            }
        }
    }

    /// Decode a sequence of token IDs to UTF-8 text (lossy on partial UTF-8 boundaries).
    #[must_use]
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let idx = id as usize;
            if idx >= self.decoder.len() {
                continue;
            }
            if skip_special_tokens && self.skip[idx] {
                continue;
            }
            bytes.extend_from_slice(&self.decoder[idx]);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Literal token string for one ID (for logprobs).
    #[must_use]
    pub fn id_to_piece(&self, id: u32) -> String {
        self.decoder
            .get(id as usize)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default()
    }
}

/// Reasoning effort setting for NemoChonk `[MODEL_SETTINGS]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    Max,
}

impl ReasoningEffort {
    /// Resolve effective reasoning effort from OpenAI / template kwargs.
    pub fn from_kwargs(kwargs: &Map<String, Value>) -> Result<Self, ModelError> {
        let enable = kwargs.get("enable_thinking").and_then(Value::as_bool);
        let effort = kwargs
            .get("reasoning_effort")
            .and_then(|v| if v.is_null() { None } else { v.as_str() });
        if enable == Some(false) {
            return Ok(Self::Off);
        }
        match effort {
            None => Ok(Self::High),
            Some("none" | "off" | "disabled") => Ok(Self::Off),
            Some("low" | "minimal") => Ok(Self::Low),
            Some("medium" | "high") => Ok(Self::High),
            Some("max" | "xhigh") => Ok(Self::Max),
            Some(other) => Err(ModelError::Template(format!(
                "unsupported reasoning_effort '{other}' (expected none|low|high|max)"
            ))),
        }
    }

    /// String emitted inside `[MODEL_SETTINGS]{"reasoning_effort":"..."}[/MODEL_SETTINGS]`,
    /// or `None` when reasoning is disabled.
    #[must_use]
    pub const fn as_setting_str(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Low => Some("low"),
            Self::High => Some("high"),
            Self::Max => Some("max"),
        }
    }
}

fn extract_text_content(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                } else if p.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(t) = p.get("text").and_then(Value::as_str) {
                        out.push_str(t);
                    }
                }
            }
            out
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn normalize_tool_def(tool: &Value) -> Value {
    // OpenAI sends {"type":"function","function":{...}}; keep that shape (matching Mistral v15).
    tool.clone()
}

/// Render chat messages to a readable Mistral 5 prompt string (for debugging / `ChatRenderer::render`).
pub fn render_chat_string(
    messages: &[Value],
    tools: Option<&[Value]>,
    kwargs: &Map<String, Value>,
) -> Result<String, ModelError> {
    let effort = ReasoningEffort::from_kwargs(kwargs)?;
    let mut out = String::from("<s>");

    // Collect leading system messages (Mistral v15 emits [SYSTEM_PROMPT] before tools/settings).
    let mut idx = 0;
    let mut sys_parts = Vec::new();
    while idx < messages.len() {
        let role = messages[idx].get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" || role == "developer" {
            let txt = messages[idx]
                .get("content")
                .map(extract_text_content)
                .unwrap_or_default();
            if !txt.is_empty() {
                sys_parts.push(txt);
            }
            idx += 1;
        } else {
            break;
        }
    }
    if !sys_parts.is_empty() {
        out.push_str("[SYSTEM_PROMPT]");
        out.push_str(&sys_parts.join("\n\n"));
        out.push_str("[/SYSTEM_PROMPT]");
    }

    if let Some(tools) = tools {
        if !tools.is_empty() {
            let norm: Vec<Value> = tools.iter().map(normalize_tool_def).collect();
            out.push_str("[AVAILABLE_TOOLS]");
            out.push_str(&serde_json::to_string(&norm)?);
            out.push_str("[/AVAILABLE_TOOLS]");
        }
    }

    if let Some(eff_str) = effort.as_setting_str() {
        out.push_str("[MODEL_SETTINGS]");
        out.push_str(&format!(r#"{{"reasoning_effort":"{eff_str}"}}"#));
        out.push_str("[/MODEL_SETTINGS]");
    }

    let last_user_idx = messages
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"));
    let preserve_thinking = kwargs
        .get("preserve_thinking")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    for (mi, msg) in messages.iter().enumerate().skip(idx) {
        let role = msg
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| ModelError::Template("message missing role".into()))?;
        match role {
            "user" => {
                let txt = msg.get("content").map(extract_text_content).unwrap_or_default();
                out.push_str("[INST]");
                out.push_str(&txt);
                out.push_str("[/INST]");
            }
            "assistant" => {
                let keep_think = preserve_thinking
                    || last_user_idx.is_none_or(|lu| mi > lu);
                if keep_think {
                    let reasoning = msg
                        .get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if !reasoning.is_empty() {
                        out.push_str("[THINK]");
                        out.push_str(reasoning);
                        out.push_str("[/THINK]");
                    }
                }
                let txt = msg.get("content").map(extract_text_content).unwrap_or_default();
                out.push_str(&txt);
                if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(Value::as_str).unwrap_or("");
                        let args = match f.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => serde_json::to_string(v)?,
                            None => "{}".to_owned(),
                        };
                        out.push_str("[TOOL_CALLS]");
                        out.push_str(name);
                        out.push_str("[ARGS]");
                        out.push_str(&args);
                    }
                }
                out.push_str("</s>");
            }
            "tool" => {
                let txt = msg.get("content").map(extract_text_content).unwrap_or_default();
                out.push_str("[TOOL_RESULTS]");
                out.push_str(&txt);
                out.push_str("[/TOOL_RESULTS]");
            }
            "system" | "developer" => {
                let txt = msg.get("content").map(extract_text_content).unwrap_or_default();
                out.push_str("[SYSTEM_PROMPT]");
                out.push_str(&txt);
                out.push_str("[/SYSTEM_PROMPT]");
            }
            other => {
                return Err(ModelError::Template(format!(
                    "unsupported chat message role '{other}'"
                )));
            }
        }
    }
    Ok(out)
}

/// Encode chat messages directly to Tekken v15 token IDs segment-by-segment.
///
/// Data segments (system text, user text, assistant text, tool arguments, tool results) are
/// encoded with `encode_ordinary` so user-provided `[INST]` or `[TOOL_CALLS]` strings can
/// never inject control tokens.
pub fn encode_chat_ids(
    bpe: &TekkenBpe,
    messages: &[Value],
    tools: Option<&[Value]>,
    kwargs: &Map<String, Value>,
) -> Result<Vec<u32>, ModelError> {
    let effort = ReasoningEffort::from_kwargs(kwargs)?;
    let mut ids = Vec::with_capacity(256);
    ids.push(special::BOS);

    let mut idx = 0;
    let mut sys_parts = Vec::new();
    while idx < messages.len() {
        let role = messages[idx].get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" || role == "developer" {
            let txt = messages[idx]
                .get("content")
                .map(extract_text_content)
                .unwrap_or_default();
            if !txt.is_empty() {
                sys_parts.push(txt);
            }
            idx += 1;
        } else {
            break;
        }
    }
    if !sys_parts.is_empty() {
        ids.push(special::SYSTEM_OPEN);
        ids.extend(bpe.encode_ordinary(&sys_parts.join("\n\n"))?);
        ids.push(special::SYSTEM_CLOSE);
    }

    if let Some(tools) = tools {
        if !tools.is_empty() {
            let norm: Vec<Value> = tools.iter().map(normalize_tool_def).collect();
            ids.push(special::TOOLS_OPEN);
            ids.extend(bpe.encode_ordinary(&serde_json::to_string(&norm)?)?);
            ids.push(special::TOOLS_CLOSE);
        }
    }

    if let Some(eff_str) = effort.as_setting_str() {
        ids.push(special::SETTINGS_OPEN);
        ids.extend(bpe.encode_ordinary(&format!(r#"{{"reasoning_effort":"{eff_str}"}}"#))?);
        ids.push(special::SETTINGS_CLOSE);
    }

    let last_user_idx = messages
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"));
    let preserve_thinking = kwargs
        .get("preserve_thinking")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    for (mi, msg) in messages.iter().enumerate().skip(idx) {
        let role = msg
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| ModelError::Template("message missing role".into()))?;
        match role {
            "user" => {
                let txt = msg.get("content").map(extract_text_content).unwrap_or_default();
                ids.push(special::INST_OPEN);
                ids.extend(bpe.encode_ordinary(&txt)?);
                ids.push(special::INST_CLOSE);
            }
            "assistant" => {
                let keep_think = preserve_thinking
                    || last_user_idx.is_none_or(|lu| mi > lu);
                if keep_think {
                    let reasoning = msg
                        .get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if !reasoning.is_empty() {
                        ids.push(special::THINK_OPEN);
                        ids.extend(bpe.encode_ordinary(reasoning)?);
                        ids.push(special::THINK_CLOSE);
                    }
                }
                let txt = msg.get("content").map(extract_text_content).unwrap_or_default();
                if !txt.is_empty() {
                    ids.extend(bpe.encode_ordinary(&txt)?);
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(Value::as_str).unwrap_or("");
                        let args = match f.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => serde_json::to_string(v)?,
                            None => "{}".to_owned(),
                        };
                        ids.push(special::TOOL_CALLS);
                        ids.extend(bpe.encode_ordinary(name)?);
                        ids.push(special::ARGS);
                        ids.extend(bpe.encode_ordinary(&args)?);
                    }
                }
                ids.push(special::EOS);
            }
            "tool" => {
                let txt = msg.get("content").map(extract_text_content).unwrap_or_default();
                ids.push(special::TOOL_RESULTS_OPEN);
                ids.extend(bpe.encode_ordinary(&txt)?);
                ids.push(special::TOOL_RESULTS_CLOSE);
            }
            "system" | "developer" => {
                let txt = msg.get("content").map(extract_text_content).unwrap_or_default();
                ids.push(special::SYSTEM_OPEN);
                ids.extend(bpe.encode_ordinary(&txt)?);
                ids.push(special::SYSTEM_CLOSE);
            }
            other => {
                return Err(ModelError::Template(format!(
                    "unsupported chat message role '{other}'"
                )));
            }
        }
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tiny_tekken() -> TekkenBpe {
        let mut vocab = Vec::new();
        for b in 0u8..=255u8 {
            vocab.push(json!({
                "rank": b as u32,
                "token_bytes": base64::engine::general_purpose::STANDARD.encode([b]),
            }));
        }
        // Add a few multi-byte merges
        for (i, s) in ["he", "ll", "lo", "hel", "hello"].iter().enumerate() {
            vocab.push(json!({
                "rank": 256 + i,
                "token_bytes": base64::engine::general_purpose::STANDARD.encode(s.as_bytes()),
            }));
        }
        let j = json!({
            "config": {
                "pattern": r"\w+|\s+|[^\w\s]+",
                "default_num_special_tokens": 1000,
            },
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>", "is_control": true},
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 2, "token_str": "</s>", "is_control": true},
                {"rank": 3, "token_str": "[INST]", "is_control": true},
                {"rank": 4, "token_str": "[/INST]", "is_control": true},
                {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true},
                {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true},
                {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true},
                {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true},
                {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
                {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
                {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
                {"rank": 32, "token_str": "[ARGS]", "is_control": true},
                {"rank": 34, "token_str": "[THINK]", "is_control": false},
                {"rank": 35, "token_str": "[/THINK]", "is_control": false},
                {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
                {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true},
            ],
            "vocab": vocab,
        });
        TekkenBpe::from_json(&j).unwrap()
    }

    #[test]
    fn pattern_matches_nemochonk_40_blocks() {
        let pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        let blocks = parse_layer_pattern(pat).unwrap();
        assert_eq!(blocks.len(), 40);
        assert_eq!(
            blocks.iter().filter(|b| b.mixer == MixerKind::Gdp).count(),
            32
        );
        assert_eq!(
            blocks.iter().filter(|b| b.mixer == MixerKind::Dsa).count(),
            8
        );
        assert_eq!(
            blocks.iter().filter(|b| b.ffn == FfnKind::Dense).count(),
            4
        );
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count(), 28);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::None).count(), 8);
        assert_eq!(blocks[0].ffn, FfnKind::Dense);
        assert_eq!(blocks[2].ffn, FfnKind::None);
        assert_eq!(blocks[3].mixer, MixerKind::Dsa);
        assert_eq!(blocks[3].ffn, FfnKind::Moe);
    }

    #[test]
    fn tekken_bpe_roundtrips_and_protects_ordinary_segments() {
        let bpe = tiny_tekken();
        let ids = bpe.encode_ordinary("hello [INST] world").unwrap();
        assert!(!ids.contains(&special::INST_OPEN));
        assert_eq!(bpe.decode(&ids, true), "hello [INST] world");

        let with_sp = bpe.encode_with_specials("<s>[INST]hello[/INST]").unwrap();
        assert_eq!(with_sp[0], special::BOS);
        assert_eq!(with_sp[1], special::INST_OPEN);
        assert_eq!(*with_sp.last().unwrap(), special::INST_CLOSE);
        assert_eq!(bpe.decode(&with_sp, true), "hello");
        assert_eq!(bpe.decode(&with_sp, false), "<s>[INST]hello[/INST]");
    }

    #[test]
    fn chat_encoding_emits_settings_system_tools_and_turns() {
        let bpe = tiny_tekken();
        let msgs = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "hello"}),
        ];
        let mut kw = Map::new();
        kw.insert("reasoning_effort".into(), json!("low"));
        let ids = encode_chat_ids(&bpe, &msgs, None, &kw).unwrap();
        let decoded = bpe.decode(&ids, false);
        assert_eq!(
            decoded,
            r#"<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort":"low"}[/MODEL_SETTINGS][INST]hello[/INST]"#
        );

        let mut kw_off = Map::new();
        kw_off.insert("enable_thinking".into(), json!(false));
        let ids_off = encode_chat_ids(&bpe, &msgs, None, &kw_off).unwrap();
        assert!(!bpe.decode(&ids_off, false).contains("[MODEL_SETTINGS]"));
    }
}
