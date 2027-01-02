//! QW4-WP1: `QwGeom`, the ONE runtime geometry of the Flash-Next family (Qwen3.8 Flash-Next,
//! `qwen4_exp`; Qwen4-35B-A3B, `qwen4_moe`).
//!
//! The family shares every class and tensor name; only the dims differ (docs/QWEN4-35B.md §1). The
//! engine's serving path pinned Flash-Next's dims in consts (`exec::H` / `W`, `Dims::new`,
//! `plan::LAYERS`, the ledger consts, the verify-width tables, GQA 12); this struct is what they
//! read instead. It is built from the checkpoint's `config.json` ([`QwGeom::from_config`]) and
//! carried in the pack manifest as the `dims` block ([`QwGeom::to_manifest_dims`] /
//! [`QwGeom::from_manifest`]). **A Flash-Next manifest WITHOUT the block resolves to today's
//! Flash-Next dims** ([`QwGeom::flashnext`]), so every existing pack boots unchanged; a `qwen4_moe`
//! manifest without the block is refused by name.
//!
//! Shape-specialised kernels: a symbol whose name carries a Flash-Next shape token (`e512`,
//! `topk10`, `gqa12`, `h2560`, ... -- [`SHAPE_TOKENS`]) is resolved for a geometry by
//! [`QwGeom::resolve_symbol`]: the Flash-Next geometry returns the name unchanged (byte-identical
//! boots), any other geometry gets every token re-spelled at its own value, and a re-spelled symbol
//! the prebuilt set does not carry is REFUSED BY NAME -- never a silent fall back to the Flash-Next
//! body. WP2a / WP2b name their new instantiations by this convention.

use serde_json::{Map, Value};

use super::config::{LayerKind, ModelFamily, Qwen4ExpConfig, RopeType};
use crate::ModelError;

fn err(msg: impl Into<String>) -> ModelError {
    ModelError::Config(msg.into())
}

/// The manifest block's schema tag (`dims.schema`).
pub const DIMS_SCHEMA: &str = "qwgeom/1";

/// One family member's dims. Every field is a checkpoint fact (TP=1, whole model); per-rank shards
/// are methods.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QwGeom {
    /// The family member.
    pub family: ModelFamily,
    /// `hidden_size`: 2560 / 2048.
    pub hidden: u32,
    /// `num_hidden_layers`: 48 / 40.
    pub layers: u32,
    /// `full_attention_interval`: 4 (layer `l` is QSA when `(l + 1) % interval == 0`).
    pub full_attention_interval: u32,
    /// GDN key heads: 16.
    pub gdn_k_heads: u32,
    /// GDN value heads: 48 / 32.
    pub gdn_v_heads: u32,
    /// GDN key head dim: 128.
    pub gdn_k_dim: u32,
    /// GDN value head dim: 128.
    pub gdn_v_dim: u32,
    /// GDN short conv kernel: 4.
    pub gdn_conv_kernel: u32,
    /// Attention heads: 24 / 16.
    pub attn_heads: u32,
    /// KV heads: 2.
    pub attn_kv_heads: u32,
    /// Attention head dim: 256.
    pub head_dim: u32,
    /// Rotary dims of a head: 64.
    pub rotary_dim: u32,
    /// QSA indexer query heads: 4.
    pub idx_heads: u32,
    /// QSA indexer head dim: 128.
    pub idx_head_dim: u32,
    /// QSA selected blocks a row (budget / compress ratio): 512.
    pub idx_block_topk: u32,
    /// QSA compress ratio: 4.
    pub idx_compress: u32,
    /// Routed experts: 512 / 256.
    pub experts: u32,
    /// Experts a token: 10 / 8.
    pub top_k: u32,
    /// `moe_intermediate_size`: 640 / 512.
    pub moe_inter: u32,
    /// `shared_expert_intermediate_size`: 640 / 512.
    pub shared_inter: u32,
    /// `hc_count`: 4.
    pub hc_count: u32,
    /// `hc_lowrank`: 320 / 256.
    pub hc_lowrank: u32,
    /// `ple_embed_dim` (= hidden): 2560 / 2048.
    pub ple_embed_dim: u32,
    /// PLE table row dim (embed / heads): 160 / 128.
    pub ple_row_dim: u32,
    /// PLE n-gram heads: 16.
    pub ple_heads: u32,
    /// PLE layers, 0-based: [1].
    pub ple_layers: Vec<u32>,
    /// PLE short conv kernel: 4.
    pub ple_conv_kernel: u32,
    /// PLE table rows (padded): 320,001,536 / 160,003,584.
    pub ple_table_rows: u64,
    /// PLE rows a checkpoint shard: 2,500,012 / 1,250,028.
    pub ple_shard_rows: u64,
    /// Vocabulary: 248,320.
    pub vocab: u32,
    /// `max_position_embeddings`: 262,144 / 1,048,576.
    pub max_positions: u32,
    /// MTP layers: 1.
    pub mtp_layers: u32,
    /// `vision_config.out_hidden_size` (= hidden).
    pub vision_out: u32,
    /// RoPE base `theta` stored as IEEE-754 bits (default `1e7`).
    pub rope_theta_bits: u64,
    /// YaRN extension factor stored as IEEE-754 bits (`1.0` = unscaled default RoPE).
    pub rope_yarn_factor_bits: u64,
    /// YaRN `original_max_position_embeddings` (`0` = unscaled default RoPE).
    pub rope_yarn_orig_max_pos: u32,
    /// YaRN `beta_fast` bits (default `32.0`).
    pub rope_yarn_beta_fast_bits: u64,
    /// YaRN `beta_slow` bits (default `1.0`).
    pub rope_yarn_beta_slow_bits: u64,
}

/// A geometry error that names the thing refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum GeomError {
    /// A shape-specialised kernel symbol has no instantiation at this geometry.
    #[error(
        "no kernel `{wanted}` for the {family} geometry (the Flash-Next parent is `{parent}`): \
         the prebuilt set does not carry this shape -- refused, never the parent's body"
    )]
    MissingSymbol {
        /// The re-spelled symbol the geometry needs.
        wanted: String,
        /// The Flash-Next symbol it derives from.
        parent: String,
        /// The family's model type.
        family: &'static str,
    },
    /// A site that is still Flash-Next-only was reached with another geometry.
    #[error("{site}: pinned to Flash-Next's {what}; the {family} geometry needs {need} (QW4-WP1)")]
    Pinned {
        /// The site (file::item).
        site: &'static str,
        /// What it pins.
        what: String,
        /// What this geometry needs.
        need: String,
        /// The family's model type.
        family: &'static str,
    },
}

/// The Flash-Next shape tokens a kernel symbol may carry: `(prefix, value of)`. A symbol token
/// (split on `_`) equal to `prefix` + the Flash-Next value is re-spelled `prefix` + the geometry's
/// value. Nothing else in a name is touched (`h256` = head dim, `k128` = GDN dims, `nw8` = waves
/// stay as they are).
/// A geometry's value of one shape axis.
pub type GeomAxis = fn(&QwGeom) -> u64;

/// See [`SHAPE_TOKENS`].
pub const SHAPE_TOKENS: &[(&str, GeomAxis)] = &[
    ("e", |g| u64::from(g.experts)),
    ("topk", |g| u64::from(g.top_k)),
    ("gqa", |g| u64::from(g.gqa())),
    ("h", |g| u64::from(g.hidden)),
    ("k", |g| u64::from(g.hidden)),
    ("r", |g| u64::from(g.hc_lowrank)),
    ("ih", |g| u64::from(g.moe_inter / 2)),
    ("i", |g| u64::from(g.moe_inter)),
];

impl QwGeom {
    /// Qwen3.8 Flash-Next's dims, exactly the consts the engine pinned before QW4-WP1. A
    /// `qwen4_exp` manifest without a `dims` block resolves here.
    #[must_use]
    pub fn flashnext() -> QwGeom {
        QwGeom {
            family: ModelFamily::Qwen4Exp,
            hidden: 2560,
            layers: 48,
            full_attention_interval: 4,
            gdn_k_heads: 16,
            gdn_v_heads: 48,
            gdn_k_dim: 128,
            gdn_v_dim: 128,
            gdn_conv_kernel: 4,
            attn_heads: 24,
            attn_kv_heads: 2,
            head_dim: 256,
            rotary_dim: 64,
            idx_heads: 4,
            idx_head_dim: 128,
            idx_block_topk: 512,
            idx_compress: 4,
            experts: 512,
            top_k: 10,
            moe_inter: 640,
            shared_inter: 640,
            hc_count: 4,
            hc_lowrank: 320,
            ple_embed_dim: 2560,
            ple_row_dim: 160,
            ple_heads: 16,
            ple_layers: vec![1],
            ple_conv_kernel: 4,
            ple_table_rows: 320_001_536,
            ple_shard_rows: 2_500_012,
            vocab: 248_320,
            max_positions: 262_144,
            mtp_layers: 1,
            vision_out: 2560,
            rope_theta_bits: 1.0e7_f64.to_bits(),
            rope_yarn_factor_bits: 1.0_f64.to_bits(),
            rope_yarn_orig_max_pos: 0,
            rope_yarn_beta_fast_bits: 32.0_f64.to_bits(),
            rope_yarn_beta_slow_bits: 1.0_f64.to_bits(),
        }
    }

    /// The geometry of a parsed `config.json`.
    #[must_use]
    pub fn from_config(c: &Qwen4ExpConfig) -> QwGeom {
        let (yf, yorig, ybf, ybs) = match c.rope.rope_type {
            RopeType::Default => (1.0, 0, 32.0, 1.0),
            RopeType::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                ..
            } => (
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
            ),
        };
        QwGeom {
            family: c.family,
            hidden: c.hidden_size,
            layers: c.num_layers(),
            full_attention_interval: c.full_attention_interval,
            gdn_k_heads: c.gdn.num_key_heads,
            gdn_v_heads: c.gdn.num_value_heads,
            gdn_k_dim: c.gdn.key_head_dim,
            gdn_v_dim: c.gdn.value_head_dim,
            gdn_conv_kernel: c.gdn.conv_kernel,
            attn_heads: c.attention.num_heads,
            attn_kv_heads: c.attention.num_kv_heads,
            head_dim: c.attention.head_dim,
            rotary_dim: c.rope.rotary_dim(c.attention.head_dim),
            idx_heads: c.qsa.n_heads,
            idx_head_dim: c.qsa.head_dim,
            idx_block_topk: c.qsa.block_topk(),
            idx_compress: c.qsa.compress_ratio,
            experts: c.moe.num_experts,
            top_k: c.moe.top_k,
            moe_inter: c.moe.intermediate,
            shared_inter: c.moe.shared_intermediate,
            hc_count: c.hc.count,
            hc_lowrank: c.hc.lowrank,
            ple_embed_dim: c.ple.embed_dim,
            ple_row_dim: c.ple.row_dim(),
            ple_heads: c.ple.ngram_heads(),
            ple_layers: c.ple.layer_indices(),
            ple_conv_kernel: c.ple.conv_kernel,
            ple_table_rows: c.ple_table_rows(),
            ple_shard_rows: c.ple_rows_per_shard(),
            vocab: c.vocab_size,
            max_positions: c.attention.max_position_embeddings,
            mtp_layers: c.mtp.num_layers,
            vision_out: c.vision.out_hidden_size,
            rope_theta_bits: c.rope.theta.to_bits(),
            rope_yarn_factor_bits: yf.to_bits(),
            rope_yarn_orig_max_pos: yorig,
            rope_yarn_beta_fast_bits: ybf.to_bits(),
            rope_yarn_beta_slow_bits: ybs.to_bits(),
        }
    }

    /// Reconstruct a [`super::config::RopeConfig`] for rotary table construction.
    #[must_use]
    pub fn rope_config(&self) -> super::config::RopeConfig {
        let yf = f64::from_bits(self.rope_yarn_factor_bits);
        let rope_type = if self.rope_yarn_orig_max_pos > 0 && yf > 1.0 {
            RopeType::Yarn {
                factor: yf,
                original_max_position_embeddings: self.rope_yarn_orig_max_pos,
                beta_fast: f64::from_bits(self.rope_yarn_beta_fast_bits),
                beta_slow: f64::from_bits(self.rope_yarn_beta_slow_bits),
                attention_factor: None,
                mscale: None,
                mscale_all_dim: None,
                truncate: true,
            }
        } else {
            RopeType::Default
        };
        super::config::RopeConfig {
            theta: f64::from_bits(self.rope_theta_bits),
            partial_rotary_factor: f64::from(self.rotary_dim) / f64::from(self.head_dim),
            mrope_section: vec![11, 11, 10],
            mrope_interleaved: true,
            rope_type,
        }
    }

    /// Whether this is Flash-Next's geometry (every pinned site's old value holds).
    #[must_use]
    pub fn is_flashnext(&self) -> bool {
        *self == QwGeom::flashnext()
    }

    /// Whether this geometry shares Flash-Next's per-layer kernel shapes (`H=2560, I=640, E=512,
    /// topk=10, GQA=12, HC=4x320, GDN=16/48x128`) — true for both `qwen4_exp` (48L) and
    /// `agnes_pro` (56L).
    #[must_use]
    pub fn is_flashnext_shape(&self) -> bool {
        let f = QwGeom::flashnext();
        self.hidden == f.hidden
            && self.gdn_k_heads == f.gdn_k_heads
            && self.gdn_v_heads == f.gdn_v_heads
            && self.gdn_k_dim == f.gdn_k_dim
            && self.gdn_v_dim == f.gdn_v_dim
            && self.attn_heads == f.attn_heads
            && self.attn_kv_heads == f.attn_kv_heads
            && self.head_dim == f.head_dim
            && self.rotary_dim == f.rotary_dim
            && self.experts == f.experts
            && self.top_k == f.top_k
            && self.moe_inter == f.moe_inter
            && self.shared_inter == f.shared_inter
            && self.hc_count == f.hc_count
            && self.hc_lowrank == f.hc_lowrank
            && self.ple_row_dim == f.ple_row_dim
            && self.ple_heads == f.ple_heads
    }

    // ---- derived, whole model --------------------------------------------------------------

    /// The HC stream width: hidden x hc_count (10,240 / 8,192).
    #[must_use]
    pub fn hc_width(&self) -> u32 {
        self.hidden * self.hc_count
    }
    /// Query heads a KV head (12 / 8).
    #[must_use]
    pub fn gqa(&self) -> u32 {
        self.attn_heads / self.attn_kv_heads
    }
    /// The layer kind of target layer `l`.
    #[must_use]
    pub fn kind(&self, l: u32) -> LayerKind {
        if (l + 1) % self.full_attention_interval == 0 {
            LayerKind::Qsa
        } else {
            LayerKind::Gdn
        }
    }
    /// GDN layers (36 / 30).
    #[must_use]
    pub fn gdn_layers(&self) -> u32 {
        self.layers - self.qsa_layers()
    }
    /// QSA (full attention) target layers (12 / 10).
    #[must_use]
    pub fn qsa_layers(&self) -> u32 {
        self.layers / self.full_attention_interval
    }
    /// Attention layers holding KV: the target's QSA layers + the MTP layers (13 / 11).
    #[must_use]
    pub fn kv_layers(&self) -> u32 {
        self.qsa_layers() + self.mtp_layers
    }
    /// The MTP layer's index in the layer-indexed tables (48 / 40); slots = `layers + mtp` (49 / 41).
    #[must_use]
    pub fn mtp_index(&self) -> u32 {
        self.layers
    }
    /// Layer slots including the MTP layers (49 / 41).
    #[must_use]
    pub fn layer_slots(&self) -> u32 {
        self.layers + self.mtp_layers
    }
    /// Target HC mixing matrices: attn + mlp mixer down / up per layer + the final mixer's pair
    /// (194 / 162).
    #[must_use]
    pub fn hc_mixers(&self) -> u32 {
        self.layers * 4 + 2
    }
    /// `in_proj_qkv` rows = the GDN conv dim (10,240 / 8,192).
    #[must_use]
    pub fn gdn_qkv_rows(&self) -> u32 {
        2 * self.gdn_k_heads * self.gdn_k_dim + self.gdn_v_heads * self.gdn_v_dim
    }
    /// `in_proj_z` rows = `out_proj` K (6,144 / 4,096).
    #[must_use]
    pub fn gdn_z_rows(&self) -> u32 {
        self.gdn_v_heads * self.gdn_v_dim
    }
    /// `q_proj` rows: heads x head_dim x 2 (q + the sigmoid gate) (12,288 / 8,192).
    #[must_use]
    pub fn q_proj_rows(&self) -> u32 {
        self.attn_heads * self.head_dim * 2
    }
    /// `index_qk_proj` rows ((heads + 1) x dim, 640).
    #[must_use]
    pub fn idx_proj_rows(&self) -> u32 {
        (self.idx_heads + 1) * self.idx_head_dim
    }
    /// The QSA merged projection's rows at TP=1: q + gate, k, v, indexer (13,952 / 9,856).
    #[must_use]
    pub fn qsa_proj_rows(&self) -> u32 {
        self.q_proj_rows() + 2 * self.attn_kv_heads * self.head_dim + self.idx_proj_rows()
    }
    /// A GDN layer's recurrent state, f32 bytes a sequence (whole model: heads x k x v x 4).
    #[must_use]
    pub fn gdn_state_elems(&self) -> u64 {
        u64::from(self.gdn_v_heads) * u64::from(self.gdn_k_dim) * u64::from(self.gdn_v_dim)
    }

    // ---- per rank -------------------------------------------------------------------------

    /// The per-rank shard of the dense dims at `tp` (1 or 2). Refuses a `tp` that does not divide
    /// a head count.
    ///
    /// # Errors
    /// [`ModelError::Config`] naming the head count that does not divide.
    pub fn shard(&self, tp: u32) -> Result<RankDims, ModelError> {
        for (what, n) in [
            ("GDN key heads", self.gdn_k_heads),
            ("GDN value heads", self.gdn_v_heads),
            ("attention heads", self.attn_heads),
            ("KV heads", self.attn_kv_heads),
            ("experts", self.experts),
        ] {
            if tp == 0 || n % tp != 0 {
                return Err(err(format!("geometry: tp {tp} does not divide {what} {n}")));
            }
        }
        Ok(RankDims {
            hk: self.gdn_k_heads / tp,
            hv: self.gdn_v_heads / tp,
            conv: self.gdn_qkv_rows() / tp,
            zn: self.gdn_z_rows() / tp,
            nq: self.attn_heads / tp,
            nkv: self.attn_kv_heads / tp,
            idx_rows: self.idx_proj_rows(),
            eloc: self.experts / tp,
        })
    }

    // ---- symbols --------------------------------------------------------------------------

    /// The Flash-Next symbol `parent` re-spelled at this geometry (every [`SHAPE_TOKENS`] token
    /// equal to Flash-Next's value takes this geometry's). The Flash-Next geometry returns it
    /// unchanged.
    #[must_use]
    pub fn respell_symbol(&self, parent: &str) -> String {
        if self.is_flashnext() {
            return parent.to_string();
        }
        let fnx = QwGeom::flashnext();
        parent
            .split('_')
            .map(|tok| {
                for (prefix, of) in SHAPE_TOKENS {
                    if let Some(num) = tok.strip_prefix(prefix) {
                        if !num.is_empty()
                            && num.bytes().all(|b| b.is_ascii_digit())
                            && num.parse::<u64>().ok() == Some(of(&fnx))
                        {
                            return format!("{prefix}{}", of(self));
                        }
                    }
                }
                tok.to_string()
            })
            .collect::<Vec<_>>()
            .join("_")
    }

    /// The symbol to launch for the Flash-Next parent `parent` at this geometry: the parent itself
    /// on Flash-Next; otherwise the re-spelled name, which `has` (the prebuilt set) must carry.
    ///
    /// # Errors
    /// [`GeomError::MissingSymbol`] naming the wanted symbol and its parent -- never the parent.
    pub fn resolve_symbol(
        &self,
        parent: &str,
        has: impl Fn(&str) -> bool,
    ) -> Result<String, GeomError> {
        if self.is_flashnext() {
            return Ok(parent.to_string());
        }
        let wanted = self.respell_symbol(parent);
        if has(&wanted) {
            Ok(wanted)
        } else {
            Err(GeomError::MissingSymbol {
                wanted,
                parent: parent.to_string(),
                family: self.family.model_type(),
            })
        }
    }

    /// Refuse a site still pinned to Flash-Next's value `fn_value` when this geometry needs
    /// `need`; `Ok` when they agree (every Flash-Next boot).
    ///
    /// # Errors
    /// [`GeomError::Pinned`] naming the site.
    pub fn pinned<T: PartialEq + std::fmt::Display>(
        &self,
        site: &'static str,
        what: &str,
        fn_value: T,
        need: T,
    ) -> Result<(), GeomError> {
        if fn_value == need {
            Ok(())
        } else {
            Err(GeomError::Pinned {
                site,
                what: format!("{what} {fn_value}"),
                need: format!("{need}"),
                family: self.family.model_type(),
            })
        }
    }

    // ---- the manifest block ---------------------------------------------------------------

    /// The pack manifest's `dims` block (key order = the struct's).
    #[must_use]
    pub fn to_manifest_dims(&self) -> Value {
        let mut m = Map::new();
        m.insert("schema".into(), Value::from(DIMS_SCHEMA));
        m.insert("model".into(), Value::from(self.family.model_type()));
        for (k, v) in self.u32_fields() {
            m.insert(k.into(), Value::from(v));
        }
        m.insert("ple_layers".into(), Value::from(self.ple_layers.clone()));
        m.insert("ple_table_rows".into(), Value::from(self.ple_table_rows));
        m.insert("ple_shard_rows".into(), Value::from(self.ple_shard_rows));
        if self.rope_yarn_orig_max_pos > 0 && f64::from_bits(self.rope_yarn_factor_bits) > 1.0 {
            m.insert(
                "rope_theta".into(),
                Value::from(f64::from_bits(self.rope_theta_bits)),
            );
            m.insert(
                "rope_yarn_factor".into(),
                Value::from(f64::from_bits(self.rope_yarn_factor_bits)),
            );
            m.insert(
                "rope_yarn_orig_max_pos".into(),
                Value::from(self.rope_yarn_orig_max_pos),
            );
            m.insert(
                "rope_yarn_beta_fast".into(),
                Value::from(f64::from_bits(self.rope_yarn_beta_fast_bits)),
            );
            m.insert(
                "rope_yarn_beta_slow".into(),
                Value::from(f64::from_bits(self.rope_yarn_beta_slow_bits)),
            );
        }
        Value::Object(m)
    }

    fn u32_fields(&self) -> [(&'static str, u32); 31] {
        [
            ("hidden", self.hidden),
            ("layers", self.layers),
            ("full_attention_interval", self.full_attention_interval),
            ("gdn_k_heads", self.gdn_k_heads),
            ("gdn_v_heads", self.gdn_v_heads),
            ("gdn_k_dim", self.gdn_k_dim),
            ("gdn_v_dim", self.gdn_v_dim),
            ("gdn_conv_kernel", self.gdn_conv_kernel),
            ("attn_heads", self.attn_heads),
            ("attn_kv_heads", self.attn_kv_heads),
            ("head_dim", self.head_dim),
            ("rotary_dim", self.rotary_dim),
            ("idx_heads", self.idx_heads),
            ("idx_head_dim", self.idx_head_dim),
            ("idx_block_topk", self.idx_block_topk),
            ("idx_compress", self.idx_compress),
            ("experts", self.experts),
            ("top_k", self.top_k),
            ("moe_inter", self.moe_inter),
            ("shared_inter", self.shared_inter),
            ("hc_count", self.hc_count),
            ("hc_lowrank", self.hc_lowrank),
            ("ple_embed_dim", self.ple_embed_dim),
            ("ple_row_dim", self.ple_row_dim),
            ("ple_heads", self.ple_heads),
            ("ple_conv_kernel", self.ple_conv_kernel),
            ("vocab", self.vocab),
            ("max_positions", self.max_positions),
            ("mtp_layers", self.mtp_layers),
            ("vision_out", self.vision_out),
            // Derived, carried for readers that never parse the rest (checked on read).
            ("hc_width", self.hc_width()),
        ]
    }

    /// The geometry a pack manifest names: its `dims` block when present (strict: unknown and
    /// missing keys refused, `model` must agree, `hc_width` must be hidden x hc_count); else, for
    /// a `qwen4_exp` manifest, Flash-Next's dims.
    ///
    /// # Errors
    /// [`ModelError::Config`] naming the key: a manifest that is not of the family, a `qwen4_moe`
    /// manifest without the block, or a malformed block.
    pub fn from_manifest(manifest: &Value) -> Result<QwGeom, ModelError> {
        let model = manifest
            .get("model")
            .and_then(Value::as_str)
            .ok_or_else(|| err("manifest: no `model` (not a Flash-Next family pack)"))?;
        let family = ModelFamily::from_model_type(model).ok_or_else(|| {
            err(format!(
                "manifest.model: `{model}` is not of the Flash-Next family"
            ))
        })?;
        let Some(dims) = manifest.get("dims") else {
            return match family {
                ModelFamily::Qwen4Exp => Ok(QwGeom::flashnext()),
                ModelFamily::Qwen4Moe | ModelFamily::AgnesPro => Err(err(format!(
                    "manifest: a {} pack must carry a `dims` block (QW4-WP1)",
                    family.model_type()
                ))),
            };
        };
        let o = dims
            .as_object()
            .ok_or_else(|| err("manifest.dims: not an object"))?;
        let s = |k: &str| -> Result<&Value, ModelError> {
            o.get(k)
                .ok_or_else(|| err(format!("manifest.dims.{k}: missing")))
        };
        if s("schema")?.as_str() != Some(DIMS_SCHEMA) {
            return Err(err(format!(
                "manifest.dims.schema: {} (this binary reads {DIMS_SCHEMA})",
                s("schema")?
            )));
        }
        if s("model")?.as_str() != Some(model) {
            return Err(err(format!(
                "manifest.dims.model: {} but the manifest's model is `{model}`",
                s("model")?
            )));
        }
        let u32_of = |k: &str| -> Result<u32, ModelError> {
            s(k)?
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| err(format!("manifest.dims.{k}: not a u32")))
        };
        let u64_of = |k: &str| -> Result<u64, ModelError> {
            s(k)?
                .as_u64()
                .ok_or_else(|| err(format!("manifest.dims.{k}: not a u64")))
        };
        let ple_layers = s("ple_layers")?
            .as_array()
            .and_then(|a| {
                a.iter()
                    .map(|v| v.as_u64().and_then(|x| u32::try_from(x).ok()))
                    .collect::<Option<Vec<u32>>>()
            })
            .ok_or_else(|| err("manifest.dims.ple_layers: not a u32 array"))?;
        let g = QwGeom {
            family,
            hidden: u32_of("hidden")?,
            layers: u32_of("layers")?,
            full_attention_interval: u32_of("full_attention_interval")?,
            gdn_k_heads: u32_of("gdn_k_heads")?,
            gdn_v_heads: u32_of("gdn_v_heads")?,
            gdn_k_dim: u32_of("gdn_k_dim")?,
            gdn_v_dim: u32_of("gdn_v_dim")?,
            gdn_conv_kernel: u32_of("gdn_conv_kernel")?,
            attn_heads: u32_of("attn_heads")?,
            attn_kv_heads: u32_of("attn_kv_heads")?,
            head_dim: u32_of("head_dim")?,
            rotary_dim: u32_of("rotary_dim")?,
            idx_heads: u32_of("idx_heads")?,
            idx_head_dim: u32_of("idx_head_dim")?,
            idx_block_topk: u32_of("idx_block_topk")?,
            idx_compress: u32_of("idx_compress")?,
            experts: u32_of("experts")?,
            top_k: u32_of("top_k")?,
            moe_inter: u32_of("moe_inter")?,
            shared_inter: u32_of("shared_inter")?,
            hc_count: u32_of("hc_count")?,
            hc_lowrank: u32_of("hc_lowrank")?,
            ple_embed_dim: u32_of("ple_embed_dim")?,
            ple_row_dim: u32_of("ple_row_dim")?,
            ple_heads: u32_of("ple_heads")?,
            ple_layers,
            ple_conv_kernel: u32_of("ple_conv_kernel")?,
            ple_table_rows: u64_of("ple_table_rows")?,
            ple_shard_rows: u64_of("ple_shard_rows")?,
            vocab: u32_of("vocab")?,
            max_positions: u32_of("max_positions")?,
            mtp_layers: u32_of("mtp_layers")?,
            vision_out: u32_of("vision_out")?,
            rope_theta_bits: o
                .get("rope_theta")
                .and_then(Value::as_f64)
                .unwrap_or(1.0e7)
                .to_bits(),
            rope_yarn_factor_bits: o
                .get("rope_yarn_factor")
                .and_then(Value::as_f64)
                .unwrap_or(1.0)
                .to_bits(),
            rope_yarn_orig_max_pos: o
                .get("rope_yarn_orig_max_pos")
                .and_then(Value::as_u64)
                .and_then(|x| u32::try_from(x).ok())
                .unwrap_or(0),
            rope_yarn_beta_fast_bits: o
                .get("rope_yarn_beta_fast")
                .and_then(Value::as_f64)
                .unwrap_or(32.0)
                .to_bits(),
            rope_yarn_beta_slow_bits: o
                .get("rope_yarn_beta_slow")
                .and_then(Value::as_f64)
                .unwrap_or(1.0)
                .to_bits(),
        };
        let known: Vec<&str> = g
            .u32_fields()
            .iter()
            .map(|(k, _)| *k)
            .chain([
                "schema",
                "model",
                "ple_layers",
                "ple_table_rows",
                "ple_shard_rows",
                "rope_theta",
                "rope_yarn_factor",
                "rope_yarn_orig_max_pos",
                "rope_yarn_beta_fast",
                "rope_yarn_beta_slow",
            ])
            .collect();
        if let Some(k) = o.keys().find(|k| !known.contains(&k.as_str())) {
            return Err(err(format!("manifest.dims.{k}: unknown key")));
        }
        if u32_of("hc_width")? != g.hc_width() {
            return Err(err(format!(
                "manifest.dims.hc_width: {} but hidden x hc_count is {}",
                u32_of("hc_width")?,
                g.hc_width()
            )));
        }
        g.validate()?;
        Ok(g)
    }

    /// The structural invariants every consumer relies on.
    ///
    /// # Errors
    /// [`ModelError::Config`] naming the broken invariant.
    pub fn validate(&self) -> Result<(), ModelError> {
        let checks: [(bool, &str); 9] = [
            (self.layers > 0, "layers > 0"),
            (
                self.full_attention_interval > 0 && self.layers % self.full_attention_interval == 0,
                "layers a multiple of full_attention_interval",
            ),
            (
                self.attn_kv_heads > 0 && self.attn_heads % self.attn_kv_heads == 0,
                "kv heads divide attention heads",
            ),
            (
                self.top_k > 0 && self.top_k <= self.experts,
                "0 < top_k <= experts",
            ),
            (
                self.ple_heads > 0 && self.ple_row_dim * self.ple_heads == self.ple_embed_dim,
                "ple_row_dim x ple_heads == ple_embed_dim",
            ),
            (self.ple_embed_dim == self.hidden, "ple_embed_dim == hidden"),
            (self.vision_out == self.hidden, "vision_out == hidden"),
            (
                self.hc_count > 1 && self.hc_lowrank > 0,
                "hc_count > 1, hc_lowrank > 0",
            ),
            (
                self.ple_layers.iter().all(|&l| l < self.layers),
                "ple_layers inside the stack",
            ),
        ];
        match checks.iter().find(|(ok, _)| !ok) {
            Some((_, what)) => Err(err(format!("geometry: {what} fails ({self:?})"))),
            None => Ok(()),
        }
    }

    /// Refuse a pack whose `dims` disagree with its checkpoint's `config.json`, naming the first
    /// differing field.
    ///
    /// # Errors
    /// [`ModelError::Config`] naming the field.
    pub fn check_against_config(&self, c: &Qwen4ExpConfig) -> Result<(), ModelError> {
        let want = QwGeom::from_config(c);
        if *self == want {
            return Ok(());
        }
        let a = self.to_manifest_dims();
        let b = want.to_manifest_dims();
        let k = a
            .as_object()
            .unwrap()
            .iter()
            .find(|(k, v)| b.get(k.as_str()) != Some(v))
            .map(|(k, _)| k.clone())
            .unwrap_or_default();
        Err(err(format!(
            "manifest.dims.{k}: {} but the checkpoint's config says {}",
            a[&k], b[&k]
        )))
    }
}

/// The per-rank dense dims (the `Dims::new` constants of the engine, from the geometry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankDims {
    /// GDN key heads a rank (16 / t).
    pub hk: u32,
    /// GDN value heads a rank (48 / t, 32 / t).
    pub hv: u32,
    /// GDN conv dim a rank (10,240 / t, 8,192 / t).
    pub conv: u32,
    /// GDN z rows a rank (6,144 / t, 4,096 / t).
    pub zn: u32,
    /// Query heads a rank (24 / t, 16 / t).
    pub nq: u32,
    /// KV heads a rank (2 / t).
    pub nkv: u32,
    /// Indexer projection rows (replicated, 640).
    pub idx_rows: u32,
    /// Experts a rank under EP (512 / t, 256 / t).
    pub eloc: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flashnext_geometry_reproduces_every_pinned_const() {
        let g = QwGeom::flashnext();
        g.validate().unwrap();
        assert_eq!(g.hc_width(), 10_240);
        assert_eq!(g.gqa(), 12);
        assert_eq!(
            (g.gdn_layers(), g.qsa_layers(), g.kv_layers()),
            (36, 12, 13)
        );
        assert_eq!(
            (g.layer_slots(), g.mtp_index(), g.hc_mixers()),
            (49, 48, 194)
        );
        assert_eq!((g.gdn_qkv_rows(), g.gdn_z_rows()), (10_240, 6_144));
        assert_eq!((g.q_proj_rows(), g.qsa_proj_rows()), (12_288, 13_952));
        // exec::Dims::new(2, r)'s constants.
        let r = g.shard(2).unwrap();
        assert_eq!(
            (r.hk, r.hv, r.conv, r.zn, r.nq, r.nkv, r.idx_rows, r.eloc),
            (8, 24, 5120, 3072, 12, 1, 640, 256)
        );
        assert!(g.shard(3).is_err(), "tp 3 does not divide 16 GDN key heads");
    }

    #[test]
    fn respelling_touches_only_flashnext_shape_tokens() {
        let fnx = QwGeom::flashnext();
        let mut q = fnx.clone();
        q.family = ModelFamily::Qwen4Moe;
        q.experts = 256;
        q.top_k = 8;
        q.attn_heads = 16;
        q.hidden = 2048;
        q.hc_lowrank = 256;
        q.moe_inter = 512;
        for (parent, want) in [
            (
                "moe_route_topk10_sort_e512_lds_dpp",
                "moe_route_topk8_sort_e256_lds_dpp",
            ),
            ("moe_front_e512_nw8_s2_dpp", "moe_front_e256_nw8_s2_dpp"),
            (
                "fn_qk_norm_rope_h256_rot64_mi1_v2",
                "fn_qk_norm_rope_h256_rot64_mi1_v2",
            ),
            ("fn6_attn_gqa12_decode", "fn6_attn_gqa8_decode"),
            (
                "x_h2560_k2560_r320_i640_ih320",
                "x_h2048_k2048_r256_i512_ih256",
            ),
            ("e5120_topk100", "e5120_topk100"),
        ] {
            assert_eq!(
                fnx.respell_symbol(parent),
                parent,
                "Flash-Next keeps {parent}"
            );
            assert_eq!(q.respell_symbol(parent), want);
        }
    }
}
