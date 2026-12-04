//! Independent CPU BF16 reference for `Qwen/Qwen4-35B-A3B` (`saber qwen4-quality`).
//!
//! Reads directly from the Hugging Face safetensors checkpoint and writes per-layer last-token
//! residuals + greedy generated token IDs so `qwen4-exec --quality-reference` can verify exact
//! layer-by-layer and end-to-end parity.

#![allow(clippy::too_many_arguments)]

use std::path::Path;

use anyhow::{ensure, Context};
use saber_model::qwen4_exp::ple_hash::{PleContext, PleHash};
use saber_model::qwen4_exp::st::ShardSet;
use saber_model::qwen4_moe::{LayerKind, Qwen4MoeConfig};
use serde_json::json;

const H: usize = 2048;
const S: usize = 4;
const W: usize = H * S; // 8192
const R: usize = 256;
const GKH: usize = 16;
const GVH: usize = 32;
const GD: usize = 128;
const CONV: usize = (2 * GKH + GVH) * GD; // 8192
const Z: usize = GVH * GD; // 4096
const AH: usize = 16;
const AKVH: usize = 2;
const AD: usize = 256;
const ROT: usize = 64;
const IDX_H: usize = 4;
const IDX_D: usize = 128;
const IDX_TOPK: usize = 512;
const INTER: usize = 512;
const EPS: f32 = 1e-6;

fn bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1)) >> 16) as u16
}

fn f32v(v: u16) -> f32 {
    f32::from_bits(u32::from(v) << 16)
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn to_bytes(vals: &[u16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn linear(input: &[u16], rows: usize, k: usize, weight: &[u16], n: usize) -> Vec<u16> {
    assert_eq!(input.len(), rows * k);
    assert_eq!(weight.len(), n * k);
    let mut out = vec![0u16; rows * n];
    for r in 0..rows {
        let a = &input[r * k..(r + 1) * k];
        for c in 0..n {
            let b = &weight[c * k..(c + 1) * k];
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += f32v(a[i]) * f32v(b[i]);
            }
            out[r * n + c] = bf16(acc);
        }
    }
    out
}

fn grouped_rms_gemma(input: &[u16], weight: &[u16], groups: usize, group_dim: usize) -> Vec<u16> {
    let width = groups * group_dim;
    let rows = input.len() / width;
    let mut out = vec![0u16; input.len()];
    for r in 0..rows {
        for g in 0..groups {
            let base = r * width + g * group_dim;
            let wbase = g * group_dim;
            let ss: f32 = input[base..base + group_dim]
                .iter()
                .map(|&v| {
                    let x = f32v(v);
                    x * x
                })
                .sum();
            let inv = 1.0 / (ss / group_dim as f32 + EPS).sqrt();
            for i in 0..group_dim {
                out[base + i] = bf16(f32v(input[base + i]) * inv * (1.0 + f32v(weight[wbase + i])));
            }
        }
    }
    out
}

fn apply_rope_neox(vec: &mut [u16], pos: usize, head_dim: usize, rot_dim: usize, theta: f64) {
    let half = rot_dim / 2;
    for i in 0..half {
        let inv_freq = 1.0 / theta.powf((2 * i) as f64 / rot_dim as f64);
        let angle = pos as f64 * inv_freq;
        let c = angle.cos() as f32;
        let s = angle.sin() as f32;
        let x0 = f32v(vec[i]);
        let x1 = f32v(vec[i + half]);
        vec[i] = bf16(x0 * c - x1 * s);
        vec[i + half] = bf16(x1 * c + x0 * s);
    }
    let _ = head_dim;
}

struct GdnState {
    history: Vec<u16>,   // [3, CONV]
    recurrent: Vec<f32>, // [GVH, GD, GD]
}

struct QsaState {
    keys: Vec<u16>,       // [t, AKVH, AD]
    values: Vec<u16>,     // [t, AKVH, AD]
    raw_idx_k: Vec<u16>,  // [t, IDX_D]
    comp_idx_k: Vec<u16>, // [g, IDX_D]
}

struct PleState {
    ctx: PleContext,
    conv_hist: Vec<u16>, // [9, W]
}

enum LayerState {
    Gdn(GdnState),
    Qsa(QsaState),
}

struct Reference {
    shards: ShardSet,
    config: Qwen4MoeConfig,
    ple_hash: PleHash,
    ple_state: PleState,
    states: Vec<LayerState>,
    pos: usize,
}

impl Reference {
    fn new(checkpoint: &Path) -> anyhow::Result<Self> {
        let cfg_text = std::fs::read_to_string(checkpoint.join("config.json"))
            .with_context(|| checkpoint.join("config.json").display().to_string())?;
        let config = Qwen4MoeConfig::from_config_json(&cfg_text).map_err(|e| anyhow::anyhow!(e))?;
        config.validate_tp2().map_err(|e| anyhow::anyhow!(e))?;
        let mut shards = ShardSet::open(checkpoint).map_err(|e| anyhow::anyhow!(e))?;

        let ple_layer = config.ple.layer_indices()[0];
        let p = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding");
        let (_, mult) = shards
            .read(&format!("{p}.layer_multipliers"))
            .map_err(|e| anyhow::anyhow!(e))?;
        let (_, sizes) = shards
            .read(&format!("{p}.ngram_heads_vocab_sizes"))
            .map_err(|e| anyhow::anyhow!(e))?;
        let (_, offs) = shards
            .read(&format!("{p}.ngram_heads_offsets"))
            .map_err(|e| anyhow::anyhow!(e))?;
        let ple_hash =
            PleHash::from_buffers(&config.ple, config.eos_token_id, &mult, &sizes, &offs)
                .map_err(|e| anyhow::anyhow!(e))?;

        let states = config
            .layers
            .iter()
            .map(|kind| match kind {
                LayerKind::Gdn => LayerState::Gdn(GdnState {
                    history: vec![0; 3 * CONV],
                    recurrent: vec![0.0; GVH * GD * GD],
                }),
                LayerKind::Qsa => LayerState::Qsa(QsaState {
                    keys: Vec::new(),
                    values: Vec::new(),
                    raw_idx_k: Vec::new(),
                    comp_idx_k: Vec::new(),
                }),
            })
            .collect();

        Ok(Self {
            shards,
            ple_state: PleState {
                ctx: PleContext::start(config.eos_token_id),
                conv_hist: vec![0; 9 * W],
            },
            config,
            ple_hash,
            states,
            pos: 0,
        })
    }

    fn bf16_tensor(&mut self, name: &str) -> anyhow::Result<Vec<u16>> {
        let (info, raw) = self.shards.read(name).map_err(|e| anyhow::anyhow!(e))?;
        ensure!(
            info.dtype == "BF16",
            "{name}: expected BF16, got {}",
            info.dtype
        );
        Ok(u16s(&raw))
    }

    fn embed_rows(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<u16>> {
        let emb = self.bf16_tensor("model.language_model.embed_tokens.weight")?;
        let mut out = Vec::with_capacity(tokens.len() * H);
        for &tok in tokens {
            let base = tok as usize * H;
            out.extend_from_slice(&emb[base..base + H]);
        }
        Ok(out)
    }

    fn hc_mix(
        &mut self,
        prefix: &str,
        hidden: &[u16],
        rows: usize,
        has_inject: bool,
    ) -> anyhow::Result<(Vec<u16>, Vec<u16>)> {
        let nw = self.bf16_tensor(&format!("{prefix}.hc_norm.weight"))?;
        let wdn = self.bf16_tensor(&format!("{prefix}.input_mix_weight_down.weight"))?;
        let wup = self.bf16_tensor(&format!("{prefix}.input_mix_weight_up.weight"))?;
        let xn = grouped_rms_gemma(hidden, &nw, S, H);
        let d = linear(&xn, rows, W, &wdn, R);
        let lora: Vec<u16> = d.iter().map(|&v| bf16(silu(f32v(v) * 0.25))).collect();
        let g = linear(&lora, rows, R, &wup, W);
        let mut mixed = vec![0u16; rows * H];
        for r in 0..rows {
            for c in 0..H {
                let mut acc = 0.0f32;
                for s in 0..S {
                    let idx = r * W + s * H + c;
                    acc += sigmoid(f32v(g[idx])) * f32v(xn[idx]);
                }
                mixed[r * H + c] = bf16(acc * 0.25);
            }
        }
        let inj = if has_inject {
            let wij = self.bf16_tensor(&format!("{prefix}.block_inject_weight.weight"))?;
            linear(&xn, rows, W, &wij, S)
        } else {
            Vec::new()
        };
        Ok((mixed, inj))
    }

    fn hc_combine(res: &[u16], blk: &[u16], inj: &[u16], rows: usize) -> Vec<u16> {
        let mut out = vec![0u16; rows * W];
        for r in 0..rows {
            for s in 0..S {
                let gain = 2.0 * sigmoid(f32v(inj[r * S + s]) * 0.25);
                for c in 0..H {
                    let idx = r * W + s * H + c;
                    out[idx] = bf16(f32v(res[idx]) + f32v(blk[r * H + c]) * gain);
                }
            }
        }
        out
    }

    fn ple_gather(&mut self, layer: usize, tokens: &[u32]) -> anyhow::Result<Vec<u16>> {
        let rows = tokens.len();
        let ids = self.ple_hash.ids_step(&mut self.ple_state.ctx, tokens);
        let rows_per_shard = self.config.ple_rows_per_shard();
        let row_dim = self.config.ple.row_dim() as usize;
        let heads = self.ple_hash.heads();
        // Group needed rows by shard to minimize shard reads.
        let mut out = vec![0u16; rows * H];
        let mut by_shard: std::collections::BTreeMap<u64, Vec<(usize, usize, u64)>> =
            std::collections::BTreeMap::new();
        for t in 0..rows {
            for h_idx in 0..heads {
                let row_id = ids[t * heads + h_idx] as u64;
                let shard_id = row_id / rows_per_shard;
                let local = row_id % rows_per_shard;
                by_shard
                    .entry(shard_id)
                    .or_default()
                    .push((t, h_idx, local));
            }
        }
        for (shard_id, entries) in by_shard {
            let tensor = format!(
                "model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{shard_id}.weight"
            );
            let raw = self.bf16_tensor(&tensor)?;
            for (t, h_idx, local) in entries {
                let src = local as usize * row_dim;
                let dst = t * H + h_idx * row_dim;
                out[dst..dst + row_dim].copy_from_slice(&raw[src..src + row_dim]);
            }
        }
        Ok(out)
    }

    fn ple_step(
        &mut self,
        layer: usize,
        hidden: &[u16],
        tokens: &[u32],
    ) -> anyhow::Result<Vec<u16>> {
        let rows = tokens.len();
        let emb = self.ple_gather(layer, tokens)?;
        let p = format!("model.language_model.layers.{layer}.ple");
        let w_key = self.bf16_tensor(&format!("{p}.key_proj.weight"))?;
        let w_val = self.bf16_tensor(&format!("{p}.value_proj.weight"))?;
        let wk = self.bf16_tensor(&format!("{p}.norm_key.weight"))?;
        let wq = self.bf16_tensor(&format!("{p}.norm_query.weight"))?;
        let wc = self.bf16_tensor(&format!("{p}.norm_conv.weight"))?;
        let cw = self.bf16_tensor(&format!("{p}.conv1d.weight"))?;

        let key = linear(&emb, rows, H, &w_key, W);
        let val = linear(&emb, rows, H, &w_val, H);
        let kn = grouped_rms_gemma(&key, &wk, S, H);
        let qn = grouped_rms_gemma(hidden, &wq, S, H);

        let inv_sqrt_h = 1.0 / (H as f32).sqrt();
        let mut gv = vec![0u16; rows * W];
        for r in 0..rows {
            for s in 0..S {
                let base = r * W + s * H;
                let mut dot = 0.0f32;
                for c in 0..H {
                    dot += f32v(bf16(f32v(kn[base + c]) * f32v(qn[base + c])));
                }
                let g = f32v(bf16(dot));
                let g2 = f32v(bf16(g * inv_sqrt_h));
                let mag = f32v(bf16(g2.abs().max(f32v(bf16(1e-6))).sqrt()));
                let sgn = if g2 > 0.0 {
                    1.0
                } else if g2 < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let gate = f32v(bf16(sigmoid(sgn * mag)));
                for c in 0..H {
                    gv[base + c] = bf16(gate * f32v(val[r * H + c]));
                }
            }
        }
        let xc = grouped_rms_gemma(&gv, &wc, S, H);

        // Dilated causal short conv (kernel=4, dilation=3, history=9).
        let mut out = vec![0u16; rows * W];
        for r in 0..rows {
            for ch in 0..W {
                let mut acc = 0.0f32;
                for j in 0..4 {
                    let lag = 3 * (3 - j);
                    let xval = if r >= lag {
                        f32v(xc[(r - lag) * W + ch])
                    } else {
                        let hidx = 9 - (lag - r);
                        f32v(self.ple_state.conv_hist[hidx * W + ch])
                    };
                    acc += f32v(cw[ch * 4 + j]) * xval;
                }
                let c = f32v(bf16(acc));
                let p_val = bf16(f32v(gv[r * W + ch]) + f32v(bf16(silu(c))));
                out[r * W + ch] = bf16(f32v(hidden[r * W + ch]) + f32v(p_val));
            }
        }
        // Update 9-row conv history.
        let mut next_hist = vec![0u16; 9 * W];
        if rows >= 9 {
            next_hist.copy_from_slice(&xc[(rows - 9) * W..rows * W]);
        } else {
            let keep = 9 - rows;
            next_hist[..keep * W].copy_from_slice(&self.ple_state.conv_hist[rows * W..]);
            next_hist[keep * W..].copy_from_slice(&xc);
        }
        self.ple_state.conv_hist = next_hist;
        Ok(out)
    }

    fn gdn_step(&mut self, layer: usize, input: &[u16], rows: usize) -> anyhow::Result<Vec<u16>> {
        let a = format!("model.language_model.layers.{layer}.linear_attn");
        let w_qkv = self.bf16_tensor(&format!("{a}.in_proj_qkv.weight"))?;
        let w_z = self.bf16_tensor(&format!("{a}.in_proj_z.weight"))?;
        let w_b = self.bf16_tensor(&format!("{a}.in_proj_b.weight"))?;
        let w_a = self.bf16_tensor(&format!("{a}.in_proj_a.weight"))?;
        let conv_w = self.bf16_tensor(&format!("{a}.conv1d.weight"))?;
        let a_log = self.bf16_tensor(&format!("{a}.A_log"))?;
        let dt_bias = self.bf16_tensor(&format!("{a}.dt_bias"))?;
        let norm_w = self.bf16_tensor(&format!("{a}.norm.weight"))?;
        let w_out = self.bf16_tensor(&format!("{a}.out_proj.weight"))?;

        let qkv = linear(input, rows, H, &w_qkv, CONV);
        let z = linear(input, rows, H, &w_z, Z);
        let b_proj = linear(input, rows, H, &w_b, GVH);
        let a_proj = linear(input, rows, H, &w_a, GVH);

        let LayerState::Gdn(st) = &mut self.states[layer] else {
            unreachable!();
        };
        let mut conv_out = vec![0u16; rows * CONV];
        for r in 0..rows {
            for ch in 0..CONV {
                let mut acc = 0.0f32;
                for j in 0..4 {
                    let lag = 3 - j;
                    let xv = if r >= lag {
                        f32v(qkv[(r - lag) * CONV + ch])
                    } else {
                        f32v(st.history[(3 - (lag - r)) * CONV + ch])
                    };
                    acc += f32v(conv_w[ch * 4 + j]) * xv;
                }
                conv_out[r * CONV + ch] = bf16(silu(acc));
            }
        }
        let mut next_hist = vec![0u16; 3 * CONV];
        if rows >= 3 {
            next_hist.copy_from_slice(&qkv[(rows - 3) * CONV..rows * CONV]);
        } else {
            let keep = 3 - rows;
            next_hist[..keep * CONV].copy_from_slice(&st.history[rows * CONV..]);
            next_hist[keep * CONV..].copy_from_slice(&qkv);
        }
        st.history = next_hist;

        let kd = GKH * GD;
        let inv_sqrt_d = 1.0 / (GD as f32).sqrt();
        let mut y_raw = vec![0u16; rows * Z];
        for r in 0..rows {
            let q_row = &conv_out[r * CONV..r * CONV + kd];
            let k_row = &conv_out[r * CONV + kd..r * CONV + 2 * kd];
            let v_row = &conv_out[r * CONV + 2 * kd..r * CONV + CONV];
            for vh in 0..GVH {
                let kh = vh / 2;
                let mut qh = [0.0f32; GD];
                let mut khv = [0.0f32; GD];
                let mut q_ss = 0.0f32;
                let mut k_ss = 0.0f32;
                for d in 0..GD {
                    qh[d] = f32v(q_row[kh * GD + d]);
                    khv[d] = f32v(k_row[kh * GD + d]);
                    q_ss += qh[d] * qh[d];
                    k_ss += khv[d] * khv[d];
                }
                let q_inv = (1.0 / (q_ss + EPS).sqrt()) * inv_sqrt_d;
                let k_inv = 1.0 / (k_ss + EPS).sqrt();
                for d in 0..GD {
                    qh[d] *= q_inv;
                    khv[d] *= k_inv;
                }
                let beta = sigmoid(f32v(b_proj[r * GVH + vh]));
                let g = -f32v(a_log[vh]).exp()
                    * softplus(f32v(a_proj[r * GVH + vh]) + f32v(dt_bias[vh]));
                let decay = g.exp();
                let sbase = vh * GD * GD;
                for d in 0..GD * GD {
                    st.recurrent[sbase + d] *= decay;
                }
                let mut pred = [0.0f32; GD];
                for vi in 0..GD {
                    let mut s = 0.0f32;
                    for ki in 0..GD {
                        s += st.recurrent[sbase + ki * GD + vi] * khv[ki];
                    }
                    pred[vi] = s;
                }
                for ki in 0..GD {
                    let kv = khv[ki];
                    for vi in 0..GD {
                        let delta = (f32v(v_row[vh * GD + vi]) - pred[vi]) * beta;
                        st.recurrent[sbase + ki * GD + vi] += kv * delta;
                    }
                }
                for vi in 0..GD {
                    let mut outv = 0.0f32;
                    for ki in 0..GD {
                        outv += st.recurrent[sbase + ki * GD + vi] * qh[ki];
                    }
                    y_raw[r * Z + vh * GD + vi] = bf16(outv);
                }
            }
        }
        // Sigmoid-gated RMSNorm (plain weight, NOT 1+weight).
        let mut y_norm = vec![0u16; rows * Z];
        for r in 0..rows {
            for vh in 0..GVH {
                let base = r * Z + vh * GD;
                let ss: f32 = y_raw[base..base + GD]
                    .iter()
                    .map(|&v| {
                        let x = f32v(v);
                        x * x
                    })
                    .sum();
                let inv = 1.0 / (ss / GD as f32 + EPS).sqrt();
                for d in 0..GD {
                    let nv = f32v(y_raw[base + d]) * inv * f32v(norm_w[d]);
                    let gate = sigmoid(f32v(z[base + d]));
                    y_norm[base + d] = bf16(nv * gate);
                }
            }
        }
        Ok(linear(&y_norm, rows, Z, &w_out, H))
    }

    fn qsa_step(&mut self, layer: usize, input: &[u16], rows: usize) -> anyhow::Result<Vec<u16>> {
        let a = format!("model.language_model.layers.{layer}.self_attn");
        let w_q = self.bf16_tensor(&format!("{a}.q_proj.weight"))?;
        let w_k = self.bf16_tensor(&format!("{a}.k_proj.weight"))?;
        let w_v = self.bf16_tensor(&format!("{a}.v_proj.weight"))?;
        let w_o = self.bf16_tensor(&format!("{a}.o_proj.weight"))?;
        let q_norm = self.bf16_tensor(&format!("{a}.q_norm.weight"))?;
        let k_norm = self.bf16_tensor(&format!("{a}.k_norm.weight"))?;
        let w_iqk = self.bf16_tensor(&format!("{a}.indexer.index_qk_proj.weight"))?;
        let iq_norm = self.bf16_tensor(&format!("{a}.indexer.q_layernorm.weight"))?;
        let ik_norm = self.bf16_tensor(&format!("{a}.indexer.k_layernorm.weight"))?;

        let qg = linear(input, rows, H, &w_q, AH * 2 * AD);
        let k_proj = linear(input, rows, H, &w_k, AKVH * AD);
        let v_proj = linear(input, rows, H, &w_v, AKVH * AD);
        let iqk = linear(input, rows, H, &w_iqk, (IDX_H + 1) * IDX_D);
        let theta = self.config.rope.theta;

        let LayerState::Qsa(st) = &mut self.states[layer] else {
            unreachable!();
        };
        let pos0 = self.pos;
        let mut q_all = vec![0u16; rows * AH * AD];
        let mut gate_all = vec![0u16; rows * AH * AD];
        let mut iq_all = vec![0u16; rows * IDX_H * IDX_D];

        for r in 0..rows {
            let p = pos0 + r;
            for h_idx in 0..AH {
                let src = r * AH * 2 * AD + h_idx * 2 * AD;
                let dst = r * AH * AD + h_idx * AD;
                let mut qh = grouped_rms_gemma(&qg[src..src + AD], &q_norm, 1, AD);
                apply_rope_neox(&mut qh, p, AD, ROT, theta);
                q_all[dst..dst + AD].copy_from_slice(&qh);
                gate_all[dst..dst + AD].copy_from_slice(&qg[src + AD..src + 2 * AD]);
            }
            for kv_idx in 0..AKVH {
                let src = r * AKVH * AD + kv_idx * AD;
                let mut kh = grouped_rms_gemma(&k_proj[src..src + AD], &k_norm, 1, AD);
                apply_rope_neox(&mut kh, p, AD, ROT, theta);
                st.keys.extend_from_slice(&kh);
                st.values.extend_from_slice(&v_proj[src..src + AD]);
            }
            // Indexer Q and raw/compressed K.
            for ih in 0..IDX_H {
                let src = r * (IDX_H + 1) * IDX_D + ih * IDX_D;
                let mut qih = grouped_rms_gemma(&iqk[src..src + IDX_D], &iq_norm, 1, IDX_D);
                apply_rope_neox(&mut qih, p, IDX_D, ROT, theta);
                let dst = r * IDX_H * IDX_D + ih * IDX_D;
                iq_all[dst..dst + IDX_D].copy_from_slice(&qih);
            }
            let ik_src = r * (IDX_H + 1) * IDX_D + IDX_H * IDX_D;
            st.raw_idx_k.extend_from_slice(&iqk[ik_src..ik_src + IDX_D]);
            if (p + 1) % 4 == 0 {
                let g_start = p - 3;
                let mut pooled = vec![0u16; IDX_D];
                for d in 0..IDX_D {
                    let mut sum = 0.0f32;
                    for j in 0..4 {
                        sum += f32v(st.raw_idx_k[(g_start + j) * IDX_D + d]);
                    }
                    pooled[d] = bf16(sum * 0.25);
                }
                let mut ck = grouped_rms_gemma(&pooled, &ik_norm, 1, IDX_D);
                apply_rope_neox(&mut ck, g_start, IDX_D, ROT, theta);
                st.comp_idx_k.extend_from_slice(&ck);
            }
        }

        let inv_sqrt_ad = 1.0 / (AD as f32).sqrt();
        let inv_sqrt_id = 1.0 / (IDX_D as f32).sqrt();
        let mut attn_out = vec![0u16; rows * AH * AD];
        for r in 0..rows {
            let p = pos0 + r;
            let vis_groups = (p + 1) / 4;
            let selected_groups: Vec<usize> = if vis_groups <= IDX_TOPK {
                (0..vis_groups).collect()
            } else {
                let mut scored: Vec<(f32, usize)> = (0..vis_groups)
                    .map(|g| {
                        let ck = &st.comp_idx_k[g * IDX_D..(g + 1) * IDX_D];
                        let mut s = 0.0f32;
                        for ih in 0..IDX_H {
                            let qi =
                                &iq_all[(r * IDX_H + ih) * IDX_D..(r * IDX_H + ih + 1) * IDX_D];
                            let mut dot = 0.0f32;
                            for d in 0..IDX_D {
                                dot += f32v(qi[d]) * f32v(ck[d]);
                            }
                            s += dot.max(0.0);
                        }
                        (s * inv_sqrt_id, g)
                    })
                    .collect();
                scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut sel: Vec<usize> =
                    scored.into_iter().take(IDX_TOPK).map(|(_, g)| g).collect();
                sel.sort_unstable();
                sel
            };
            let mut key_positions: Vec<usize> = Vec::with_capacity(selected_groups.len() * 4 + 4);
            for g in selected_groups {
                for j in 0..4 {
                    key_positions.push(g * 4 + j);
                }
            }
            for t in (vis_groups * 4)..=p {
                key_positions.push(t);
            }

            for h_idx in 0..AH {
                let kv_idx = h_idx / (AH / AKVH);
                let q = &q_all[(r * AH + h_idx) * AD..(r * AH + h_idx + 1) * AD];
                let mut logits = Vec::with_capacity(key_positions.len());
                let mut max_l = f32::NEG_INFINITY;
                for &t in &key_positions {
                    let k = &st.keys[(t * AKVH + kv_idx) * AD..(t * AKVH + kv_idx + 1) * AD];
                    let mut dot = 0.0f32;
                    for d in 0..AD {
                        dot += f32v(q[d]) * f32v(k[d]);
                    }
                    let l = dot * inv_sqrt_ad;
                    max_l = max_l.max(l);
                    logits.push(l);
                }
                let mut sum_exp = 0.0f32;
                for l in &mut logits {
                    *l = (*l - max_l).exp();
                    sum_exp += *l;
                }
                let dst = (r * AH + h_idx) * AD;
                for d in 0..AD {
                    let mut acc = 0.0f32;
                    for (idx, &t) in key_positions.iter().enumerate() {
                        let v = st.values[(t * AKVH + kv_idx) * AD + d];
                        acc += (logits[idx] / sum_exp) * f32v(v);
                    }
                    let g = sigmoid(f32v(gate_all[dst + d]));
                    attn_out[dst + d] = bf16(f32v(bf16(acc)) * g);
                }
            }
        }
        Ok(linear(&attn_out, rows, AH * AD, &w_o, H))
    }

    fn moe_step(&mut self, layer: usize, input: &[u16], rows: usize) -> anyhow::Result<Vec<u16>> {
        let m = format!("model.language_model.layers.{layer}.mlp");
        let w_router = self.bf16_tensor(&format!("{m}.gate.weight"))?;
        let w_sg = self.bf16_tensor(&format!("{m}.shared_expert_gate.weight"))?;
        let w_s_gate = self.bf16_tensor(&format!("{m}.shared_expert.gate_proj.weight"))?;
        let w_s_up = self.bf16_tensor(&format!("{m}.shared_expert.up_proj.weight"))?;
        let w_s_dn = self.bf16_tensor(&format!("{m}.shared_expert.down_proj.weight"))?;
        let e_gu = self.bf16_tensor(&format!("{m}.experts.gate_up_proj"))?;
        let e_dn = self.bf16_tensor(&format!("{m}.experts.down_proj"))?;

        let router_logits = linear(input, rows, H, &w_router, 256);
        let shared_gate_raw = linear(input, rows, H, &w_sg, 1);
        let s_gate = linear(input, rows, H, &w_s_gate, INTER);
        let s_up = linear(input, rows, H, &w_s_up, INTER);
        let mut s_act = vec![0u16; rows * INTER];
        for i in 0..rows * INTER {
            s_act[i] = bf16(silu(f32v(s_gate[i])) * f32v(s_up[i]));
        }
        let s_out = linear(&s_act, rows, INTER, &w_s_dn, H);

        let gu_plane = 2 * INTER * H;
        let dn_plane = H * INTER;
        let mut out = vec![0u16; rows * H];
        for r in 0..rows {
            let logits = &router_logits[r * 256..(r + 1) * 256];
            let max_l = logits
                .iter()
                .map(|&v| f32v(v))
                .fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<(f32, usize)> = logits
                .iter()
                .enumerate()
                .map(|(i, &v)| ((f32v(v) - max_l).exp(), i))
                .collect();
            let sum_p: f32 = probs.iter().map(|(p, _)| *p).sum();
            for (p, _) in &mut probs {
                *p /= sum_p;
            }
            probs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let topk = &mut probs[..8];
            let topk_sum: f32 = topk.iter().map(|(p, _)| *p).sum();
            let x_row = &input[r * H..(r + 1) * H];
            let mut acc = vec![0.0f32; H];
            for &(prob, eid) in topk.iter() {
                let w = f32v(bf16(prob / topk_sum));
                let gu_w = &e_gu[eid * gu_plane..(eid + 1) * gu_plane];
                let dn_w = &e_dn[eid * dn_plane..(eid + 1) * dn_plane];
                let gu = linear(x_row, 1, H, gu_w, 2 * INTER);
                let mut act = vec![0u16; INTER];
                for i in 0..INTER {
                    act[i] = bf16(silu(f32v(gu[i])) * f32v(gu[INTER + i]));
                }
                let eo = linear(&act, 1, INTER, dn_w, H);
                for c in 0..H {
                    acc[c] += f32v(eo[c]) * w;
                }
            }
            let sg = sigmoid(f32v(shared_gate_raw[r]));
            for c in 0..H {
                out[r * H + c] = bf16(acc[c] + f32v(s_out[r * H + c]) * sg);
            }
        }
        Ok(out)
    }

    fn forward_step(
        &mut self,
        tokens: &[u32],
        max_layers: usize,
        record_layers: bool,
    ) -> anyhow::Result<(Vec<u16>, Vec<Vec<u16>>)> {
        let rows = tokens.len();
        let emb = self.embed_rows(tokens)?;
        let mut hidden = vec![0u16; rows * W];
        for r in 0..rows {
            for s in 0..S {
                hidden[r * W + s * H..r * W + (s + 1) * H]
                    .copy_from_slice(&emb[r * H..(r + 1) * H]);
            }
        }
        let nlayers = max_layers.min(self.config.num_layers() as usize);
        let mut traces = Vec::new();
        for layer in 0..nlayers {
            if self.config.is_ple_layer(layer as u32) {
                hidden = self.ple_step(layer, &hidden, tokens)?;
            }
            let p = format!("model.language_model.layers.{layer}");
            let (attn_in, attn_inj) =
                self.hc_mix(&format!("{p}.attn_hyper_connection"), &hidden, rows, true)?;
            let attn_out = match self.config.layers[layer] {
                LayerKind::Gdn => self.gdn_step(layer, &attn_in, rows)?,
                LayerKind::Qsa => self.qsa_step(layer, &attn_in, rows)?,
            };
            hidden = Self::hc_combine(&hidden, &attn_out, &attn_inj, rows);

            let (mlp_in, mlp_inj) =
                self.hc_mix(&format!("{p}.mlp_hyper_connection"), &hidden, rows, true)?;
            let mlp_out = self.moe_step(layer, &mlp_in, rows)?;
            hidden = Self::hc_combine(&hidden, &mlp_out, &mlp_inj, rows);

            if record_layers {
                traces.push(hidden[(rows - 1) * W..rows * W].to_vec());
            }
        }
        self.pos += rows;
        let (final_h, _) = self.hc_mix(
            "model.language_model.hyper_connection_mixer",
            &hidden,
            rows,
            false,
        )?;
        Ok((final_h[(rows - 1) * H..rows * H].to_vec(), traces))
    }

    fn greedy_next(&mut self, last_hidden: &[u16]) -> anyhow::Result<(u32, f32)> {
        let lm_head = self.bf16_tensor("lm_head.weight")?;
        let vocab = self.config.vocab_size as usize;
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for v in 0..vocab {
            let row = &lm_head[v * H..(v + 1) * H];
            let mut acc = 0.0f32;
            for i in 0..H {
                acc += f32v(last_hidden[i]) * f32v(row[i]);
            }
            if acc > best_val {
                best_val = acc;
                best_id = v as u32;
            }
        }
        Ok((best_id, best_val))
    }
}

pub fn run(
    checkpoint: &Path,
    tokens: &[u32],
    decode: usize,
    out: &Path,
    max_layers: Option<usize>,
) -> anyhow::Result<()> {
    ensure!(
        !tokens.is_empty(),
        "qwen4-quality requires at least one prompt token"
    );
    let mut reference = Reference::new(checkpoint)?;
    let nlayers = max_layers.unwrap_or(reference.config.num_layers() as usize);
    std::fs::create_dir_all(out)?;

    let (mut last_hidden, traces) = reference.forward_step(tokens, nlayers, true)?;
    for (idx, trace) in traces.iter().enumerate() {
        std::fs::write(out.join(format!("layer_{idx:02}.bf16")), to_bytes(trace))?;
    }
    std::fs::write(out.join("final_hidden.bf16"), to_bytes(&last_hidden))?;

    let mut generated = Vec::new();
    for step in 0..decode {
        let (tok, logit) = reference.greedy_next(&last_hidden)?;
        println!("qwen4-quality decode[{step}]: token={tok} logit={logit:.4}");
        generated.push(tok);
        if step + 1 < decode {
            let (next_h, _) = reference.forward_step(&[tok], nlayers, false)?;
            last_hidden = next_h;
        }
    }
    std::fs::write(
        out.join("summary.json"),
        serde_json::to_vec_pretty(&json!({
            "model": "qwen4_moe",
            "checkpoint": checkpoint,
            "prompt_tokens": tokens,
            "layers": nlayers,
            "generated": generated,
        }))?,
    )?;
    println!("qwen4-quality: wrote reference traces -> {}", out.display());
    Ok(())
}
