//! TP2/EP2 pack plan for `Qwen/Qwen4-35B-A3B` (`qwen4_moe`).
//!
//! Layout mirrors Occamy's TP2/EP2 dense+MoE sharding while adding:
//! - Hyper-Connection (`hc_norm`, `input_mix_weight_{down,up}`, `block_inject_weight`) records
//! - Layer-1 PLE (`key_proj`, `value_proj`, `norm_{key,query,conv}`, `conv1d`, hash buffers)
//!   plus the self-contained NVMe PLE table (`ple/ple_table.bin` + `ple/ple_index.json`)
//! - QSA indexer (`index_qk_proj`, `{q,k}_layernorm`) on full-attention layers
//! - Stacked 3D routed expert slicing from `mlp.experts.{gate_up_proj,down_proj}`

use serde_json::{json, Value};

use super::config::{LayerKind, Qwen4MoeConfig};

pub const TP: u32 = 2;
pub const EP: u32 = 2;
pub const SPIKE_LAYERS: [u32; 3] = [0, 1, 3];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Placement {
    Rank(u32),
    Shared,
}

impl Placement {
    #[must_use]
    pub fn dir(self) -> String {
        match self {
            Self::Rank(rank) => format!("rank{rank}"),
            Self::Shared => "shared".into(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightClass {
    HyperConnection,
    Ple,
    Gdn,
    Attention,
    QsaIndexer,
    Router,
    SharedExpert,
    RoutedExpert,
    Global,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    Bf16,
    Bf16Merged,
    F32FromBf16,
    I64,
    /// Slice a single expert `expert_idx` from a 3D `[num_experts, rows, cols]` BF16 tensor.
    Expert3dBf16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shard {
    Replicated,
    Dim0,
    Dim1,
    Dim0Segments,
    ExpertSplit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slice {
    pub tensor: String,
    pub shape: Vec<u64>,
    pub rows: (u64, u64),
    pub cols: (u64, u64),
    /// For 3D stacked expert tensors `[E, R, C]`, selects expert index `e`.
    pub expert_idx: Option<u64>,
}

impl Slice {
    fn whole(tensor: String, shape: &[u64]) -> Self {
        Self {
            tensor,
            shape: shape.to_vec(),
            rows: (0, shape[0]),
            cols: (0, shape[1..].iter().product::<u64>().max(1)),
            expert_idx: None,
        }
    }

    fn rows(tensor: String, shape: &[u64], start: u64, end: u64) -> Self {
        let mut s = Self::whole(tensor, shape);
        s.rows = (start, end);
        s
    }

    fn cols(tensor: String, shape: &[u64], start: u64, end: u64) -> Self {
        let mut s = Self::whole(tensor, shape);
        s.cols = (start, end);
        s
    }

    fn expert3d(tensor: String, shape: &[u64], expert_idx: u64) -> Self {
        assert_eq!(shape.len(), 3, "{tensor}: expected 3D expert tensor");
        Self {
            tensor,
            shape: shape.to_vec(),
            rows: (0, shape[1]),
            cols: (0, shape[2]),
            expert_idx: Some(expert_idx),
        }
    }

    #[must_use]
    pub fn elems(&self) -> u64 {
        (self.rows.1 - self.rows.0) * (self.cols.1 - self.cols.0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub name: String,
    pub class: WeightClass,
    pub placement: Placement,
    pub kind: SourceKind,
    pub shard: Shard,
    pub dtype: &'static str,
    pub shape: Vec<u64>,
    pub sources: Vec<Slice>,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackPlan {
    pub layers: Vec<u32>,
    pub records: Vec<Record>,
}

struct Builder<'a> {
    config: &'a Qwen4MoeConfig,
    records: Vec<Record>,
}

impl Builder<'_> {
    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        name: String,
        class: WeightClass,
        placement: Placement,
        kind: SourceKind,
        shard: Shard,
        dtype: &'static str,
        shape: Vec<u64>,
        sources: Vec<Slice>,
    ) {
        let elem_bytes: u64 = match dtype {
            "BF16" => 2,
            "F32" => 4,
            "I64" => 8,
            other => panic!("unsupported qwen4_moe dtype {other}"),
        };
        let bytes = shape.iter().product::<u64>() * elem_bytes;
        let src_elems: u64 = sources.iter().map(Slice::elems).sum();
        assert_eq!(
            bytes,
            src_elems * elem_bytes,
            "{name}: output bytes do not match source extents"
        );
        self.records.push(Record {
            name,
            class,
            placement,
            kind,
            shard,
            dtype,
            shape,
            sources,
            bytes,
        });
    }

    fn shared_bf16(&mut self, name: &str, class: WeightClass, shape: &[u64]) {
        self.push(
            name.into(),
            class,
            Placement::Shared,
            SourceKind::Bf16,
            Shard::Replicated,
            "BF16",
            shape.to_vec(),
            vec![Slice::whole(name.into(), shape)],
        );
    }

    fn shared_i64(&mut self, name: &str, class: WeightClass, shape: &[u64]) {
        self.push(
            name.into(),
            class,
            Placement::Shared,
            SourceKind::I64,
            Shard::Replicated,
            "I64",
            shape.to_vec(),
            vec![Slice::whole(name.into(), shape)],
        );
    }

    fn dim0(&mut self, name: &str, class: WeightClass, shape: &[u64]) {
        let per = shape[0] / u64::from(TP);
        for rank in 0..TP {
            let start = u64::from(rank) * per;
            let mut local = shape.to_vec();
            local[0] = per;
            self.push(
                name.into(),
                class,
                Placement::Rank(rank),
                SourceKind::Bf16,
                Shard::Dim0,
                "BF16",
                local,
                vec![Slice::rows(name.into(), shape, start, start + per)],
            );
        }
    }

    fn dim1(&mut self, name: &str, class: WeightClass, shape: &[u64]) {
        assert_eq!(shape.len(), 2, "{name}: dim1 records are matrices");
        let per = shape[1] / u64::from(TP);
        for rank in 0..TP {
            let start = u64::from(rank) * per;
            self.push(
                name.into(),
                class,
                Placement::Rank(rank),
                SourceKind::Bf16,
                Shard::Dim1,
                "BF16",
                vec![shape[0], per],
                vec![Slice::cols(name.into(), shape, start, start + per)],
            );
        }
    }

    fn merged(&mut self, name: &str, class: WeightClass, parts: &[(String, Vec<u64>, Vec<u64>)]) {
        for rank in 0..TP {
            let mut sources = Vec::new();
            let mut rows = 0;
            for (tensor, shape, segments) in parts {
                let mut base = 0;
                for &segment in segments {
                    let per = segment / u64::from(TP);
                    let start = base + u64::from(rank) * per;
                    sources.push(Slice::rows(tensor.clone(), shape, start, start + per));
                    rows += per;
                    base += segment;
                }
            }
            let mut shape = vec![rows];
            shape.extend(&parts[0].1[1..]);
            self.push(
                name.into(),
                class,
                Placement::Rank(rank),
                if sources.len() == 1 {
                    SourceKind::Bf16
                } else {
                    SourceKind::Bf16Merged
                },
                Shard::Dim0Segments,
                "BF16",
                shape,
                sources,
            );
        }
    }

    fn hc_block(&mut self, prefix: &str, has_inject: bool) {
        let w = u64::from(self.config.hc_width());
        let r = u64::from(self.config.hc.lowrank);
        let s = u64::from(self.config.hc.count);
        self.shared_bf16(
            &format!("{prefix}.hc_norm.weight"),
            WeightClass::HyperConnection,
            &[w],
        );
        self.shared_bf16(
            &format!("{prefix}.input_mix_weight_down.weight"),
            WeightClass::HyperConnection,
            &[r, w],
        );
        self.shared_bf16(
            &format!("{prefix}.input_mix_weight_up.weight"),
            WeightClass::HyperConnection,
            &[w, r],
        );
        if has_inject {
            self.shared_bf16(
                &format!("{prefix}.block_inject_weight.weight"),
                WeightClass::HyperConnection,
                &[s, w],
            );
        }
    }

    fn layer(&mut self, layer: u32) {
        let c = self.config;
        let h = u64::from(c.hidden_size);
        let w = u64::from(c.hc_width());
        let p = format!("model.language_model.layers.{layer}");

        if c.is_ple_layer(layer) {
            let ple = format!("{p}.ple");
            let emb_dim = u64::from(c.ple.embed_dim);
            self.shared_bf16(
                &format!("{ple}.key_proj.weight"),
                WeightClass::Ple,
                &[w, emb_dim],
            );
            self.shared_bf16(
                &format!("{ple}.value_proj.weight"),
                WeightClass::Ple,
                &[h, emb_dim],
            );
            for norm in ["norm_key", "norm_query", "norm_conv"] {
                self.shared_bf16(&format!("{ple}.{norm}.weight"), WeightClass::Ple, &[w]);
            }
            self.shared_bf16(
                &format!("{ple}.conv1d.weight"),
                WeightClass::Ple,
                &[w, 1, u64::from(c.ple.conv_kernel)],
            );
            self.shared_i64(
                &format!("{ple}.ple_embedding.layer_multipliers"),
                WeightClass::Ple,
                &[u64::from(c.ple.ngram_size)],
            );
            self.shared_i64(
                &format!("{ple}.ple_embedding.ngram_heads_offsets"),
                WeightClass::Ple,
                &[u64::from(c.ple.ngram_heads())],
            );
            self.shared_i64(
                &format!("{ple}.ple_embedding.ngram_heads_vocab_sizes"),
                WeightClass::Ple,
                &[u64::from(c.ple.ngram_heads())],
            );
        }

        self.hc_block(&format!("{p}.attn_hyper_connection"), true);
        self.hc_block(&format!("{p}.mlp_hyper_connection"), true);

        match c.layers[layer as usize] {
            LayerKind::Gdn => {
                let g = &c.gdn;
                let a = format!("{p}.linear_attn");
                let (kd, vd) = (u64::from(g.key_dim()), u64::from(g.value_dim()));
                let qkv = u64::from(g.qkv_rows());
                let nv = u64::from(g.num_value_heads);
                self.merged(
                    &format!("layer.{layer}.gdn.in_proj_qkvz.w"),
                    WeightClass::Gdn,
                    &[
                        (
                            format!("{a}.in_proj_qkv.weight"),
                            vec![qkv, h],
                            vec![kd, kd, vd],
                        ),
                        (format!("{a}.in_proj_z.weight"), vec![vd, h], vec![vd]),
                    ],
                );
                self.merged(
                    &format!("layer.{layer}.gdn.in_proj_ba.w"),
                    WeightClass::Gdn,
                    &[
                        (format!("{a}.in_proj_b.weight"), vec![nv, h], vec![nv]),
                        (format!("{a}.in_proj_a.weight"), vec![nv, h], vec![nv]),
                    ],
                );
                self.merged(
                    &format!("{a}.conv1d.weight"),
                    WeightClass::Gdn,
                    &[(
                        format!("{a}.conv1d.weight"),
                        vec![qkv, 1, u64::from(g.conv_kernel)],
                        vec![kd, kd, vd],
                    )],
                );
                for tensor in ["A_log", "dt_bias"] {
                    let name = format!("{a}.{tensor}");
                    let per = nv / u64::from(TP);
                    for rank in 0..TP {
                        let start = u64::from(rank) * per;
                        self.push(
                            name.clone(),
                            WeightClass::Gdn,
                            Placement::Rank(rank),
                            SourceKind::F32FromBf16,
                            Shard::Dim0,
                            "F32",
                            vec![per],
                            vec![Slice::rows(name.clone(), &[nv], start, start + per)],
                        );
                    }
                }
                self.shared_bf16(
                    &format!("{a}.norm.weight"),
                    WeightClass::Gdn,
                    &[u64::from(g.value_head_dim)],
                );
                self.dim1(&format!("{a}.out_proj.weight"), WeightClass::Gdn, &[h, vd]);
            }
            LayerKind::Qsa => {
                let a = format!("{p}.self_attn");
                let q_rows = u64::from(c.q_proj_rows());
                let kv_rows = u64::from(c.kv_proj_rows());
                self.dim0(
                    &format!("{a}.q_proj.weight"),
                    WeightClass::Attention,
                    &[q_rows, h],
                );
                for proj in ["k_proj", "v_proj"] {
                    self.dim0(
                        &format!("{a}.{proj}.weight"),
                        WeightClass::Attention,
                        &[kv_rows, h],
                    );
                }
                self.dim1(
                    &format!("{a}.o_proj.weight"),
                    WeightClass::Attention,
                    &[
                        h,
                        u64::from(c.attention.num_heads) * u64::from(c.attention.head_dim),
                    ],
                );
                for norm in ["q_norm", "k_norm"] {
                    self.shared_bf16(
                        &format!("{a}.{norm}.weight"),
                        WeightClass::Attention,
                        &[u64::from(c.attention.head_dim)],
                    );
                }
                let idx = format!("{a}.indexer");
                self.shared_bf16(
                    &format!("{idx}.index_qk_proj.weight"),
                    WeightClass::QsaIndexer,
                    &[u64::from(c.qsa.qk_proj_rows()), h],
                );
                for norm in ["q_layernorm", "k_layernorm"] {
                    self.shared_bf16(
                        &format!("{idx}.{norm}.weight"),
                        WeightClass::QsaIndexer,
                        &[u64::from(c.qsa.head_dim)],
                    );
                }
            }
        }

        let m = format!("{p}.mlp");
        self.shared_bf16(
            &format!("{m}.gate.weight"),
            WeightClass::Router,
            &[u64::from(c.moe.num_experts), h],
        );
        self.shared_bf16(
            &format!("{m}.shared_expert_gate.weight"),
            WeightClass::Router,
            &[1, h],
        );
        let shared = format!("{m}.shared_expert");
        let s_inter = u64::from(c.moe.shared_intermediate);
        self.push(
            format!("layer.{layer}.mlp.shared_expert.gate_up.w"),
            WeightClass::SharedExpert,
            Placement::Shared,
            SourceKind::Bf16Merged,
            Shard::Replicated,
            "BF16",
            vec![2 * s_inter, h],
            vec![
                Slice::whole(format!("{shared}.gate_proj.weight"), &[s_inter, h]),
                Slice::whole(format!("{shared}.up_proj.weight"), &[s_inter, h]),
            ],
        );
        self.shared_bf16(
            &format!("{shared}.down_proj.weight"),
            WeightClass::SharedExpert,
            &[h, s_inter],
        );

        let n_exp = u64::from(c.moe.num_experts);
        let inter = u64::from(c.moe.intermediate);
        let per = c.moe.num_experts / EP;
        let gu_tensor = format!("{m}.experts.gate_up_proj");
        let dn_tensor = format!("{m}.experts.down_proj");
        let gu_shape = [n_exp, 2 * inter, h];
        let dn_shape = [n_exp, h, inter];
        for rank in 0..EP {
            for expert in rank * per..(rank + 1) * per {
                self.push(
                    format!("layer.{layer}.expert.{expert}.gate_up.w"),
                    WeightClass::RoutedExpert,
                    Placement::Rank(rank),
                    SourceKind::Expert3dBf16,
                    Shard::ExpertSplit,
                    "BF16",
                    vec![2 * inter, h],
                    vec![Slice::expert3d(
                        gu_tensor.clone(),
                        &gu_shape,
                        u64::from(expert),
                    )],
                );
                self.push(
                    format!("layer.{layer}.expert.{expert}.down.w"),
                    WeightClass::RoutedExpert,
                    Placement::Rank(rank),
                    SourceKind::Expert3dBf16,
                    Shard::ExpertSplit,
                    "BF16",
                    vec![h, inter],
                    vec![Slice::expert3d(
                        dn_tensor.clone(),
                        &dn_shape,
                        u64::from(expert),
                    )],
                );
            }
        }
    }
}

impl PackPlan {
    fn for_layers(config: &Qwen4MoeConfig, layers: Vec<u32>) -> Result<Self, String> {
        config.validate_tp2().map_err(|e| e.to_string())?;
        let mut builder = Builder {
            config,
            records: Vec::new(),
        };
        for &layer in &layers {
            builder.layer(layer);
        }
        Ok(Self {
            layers,
            records: builder.records,
        })
    }

    pub fn spike(config: &Qwen4MoeConfig) -> Result<Self, String> {
        Self::for_layers(config, SPIKE_LAYERS.to_vec())
    }

    pub fn all_layers(config: &Qwen4MoeConfig) -> Result<Self, String> {
        Self::for_layers(config, (0..config.num_layers()).collect())
    }

    pub fn globals(config: &Qwen4MoeConfig) -> Result<Self, String> {
        config.validate_tp2().map_err(|e| e.to_string())?;
        let mut builder = Builder {
            config,
            records: Vec::new(),
        };
        let vocab = u64::from(config.vocab_size);
        let h = u64::from(config.hidden_size);
        builder.dim0(
            "model.language_model.embed_tokens.weight",
            WeightClass::Global,
            &[vocab, h],
        );
        builder.dim0("lm_head.weight", WeightClass::Global, &[vocab, h]);
        builder.hc_block("model.language_model.hyper_connection_mixer", false);
        Ok(Self {
            layers: Vec::new(),
            records: builder.records,
        })
    }

    #[must_use]
    pub fn summary(&self) -> Value {
        let mut rank0 = 0u64;
        let mut rank1 = 0u64;
        let mut shared = 0u64;
        for rec in &self.records {
            match rec.placement {
                Placement::Rank(0) => rank0 += rec.bytes,
                Placement::Rank(1) => rank1 += rec.bytes,
                Placement::Shared => shared += rec.bytes,
                Placement::Rank(_) => {}
            }
        }
        json!({
            "layers": self.layers,
            "records": self.records.len(),
            "bf16_bytes": {
                "rank0": rank0,
                "rank1": rank1,
                "shared": shared,
            }
        })
    }
}
