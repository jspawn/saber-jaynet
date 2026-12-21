# Saber–FitQ Release Profile Specification (Qwen 4 + Pure D-Flash 2)

Status: **Approved target profile (2026-12-09)** for aligning Morrowmake `.fitq` releases with Saber Engine's native gfx1201 (RDNA4) execution plane.

**Format conformance:** Every setting below is 100% legal under FitQ `FORMAT.md 1.0` (`§4.2.4`, `§5`, `§7`, `§8`, `§9.2`, Apache-2.0, `github.com/Morrowmake/fitq`). No container or format extension is required.

---

## 1. Tensor-Role Profile (`Qwen4-35B-A3B`)

| Tensor Role (`FORMAT.md §8`) | Storage Kind & Code | `rot_in` / `rot_out` | TP=2 (`tp_safe=2`) & Saber Kernel Mapping |
|---|---|---|---|
| **Routed experts** (`experts.gate_up_proj`, `experts.down_proj`) | `packed` (`t3`..`t6`):<br>- **Performance tier:** ~4.2–4.4 bpw (`t3p5`/`t4`/`t5` sensitivity-allocated)<br>- **Quality tier:** 5.00 bpw (`t3`..`t6`) | `gate_up`: `2048 / 128` (layer-shared `sign_in`)<br>`down`: **`256 / 128`** (`tp_safe=2`) | Maps 1:1 to Saber's `XtierFormat::TqdMix` (zero decode/re-encode at import; byte-gather TP=2 split). Keeping each `(layer, proj)` cell uniform (1 code) or `<= 2` adjacent codes lets Saber dispatch specialized 10-wave bodies with zero spills. |
| **Shared expert** (`shared_expert.{gate,up,down}_proj`) | `packed` (`t4`/`t5`/`t6`) in the layer's `experts.gate_up` input group (`§7.3`), or `exact` bf16 | `gate_up`: `2048 / 128` (same `sign_in` as routed `gate_up`)<br>`down`: **`256 / 128`** | Sharing `sign_in` with routed `gate_up` removes MACaQ SHQ (`experts.shq.xtier` + `.tsh`) and halves token-quantization tickets inside `tqd4_back` / `tqdmix_back`. |
| **Trunk linears** (GDN `in_proj_qkvz` / `out_proj`, QSA `q`/`k`/`v`/`o`) | **All `plain8`** (no `t5`/`t6` on dense trunk) | **`rot_in = 128`**<br>**`rot_out = 1`** | Maps **1:1** to Saber's `I8-TRUNK-B7` (`flashnext_trunk8i_s128`, in-staging BN-128, `u ^ 0x80` per `§9.2`): speed-neutral (`b1 +0.6%`, `b8 0.0%`), `-6.77%` std76 KL vs. e4m3, and automatically `tp_safe=2` (`128 \| K/2`). Avoids `had2048`'s cross-wave LDS barriers (`+6.5%` b8) and `rot_out=128`'s extra pre-AR inverse-Hadamard epilogue (`<= 2%` weight-error difference). |
| **Output head** (`lm_head`, `head` role) | `plain8` | **`rot_in = 128`**<br>**`rot_out = 1`** | Already `plain8, rot_out=1` in `§8`; `rot_in = 128` shares final-norm register rotation and lets the TP=2 DFlash2 drafter reuse the target's vocab-split `lm_head` directly (**-1.49 GiB VRAM** on Rank 0). |
| **HC mixers, norms, router, GDN `ba`/conv/`A_log`/`dt_bias`, indexer, PLE projections** | `exact` bf16 (or `hc8` side-imported by Saber) | `1 / 1` | This is the target profile. Qwen4 SaberOpt ships two-sided `plain8` decoder mixers and a BF16 final pair. See [mixer precision](QWEN4-HC.md). |
| **PLE n-gram table + `embed_tokens`** | `int8row` (`u8` `q = u - 128` + `fp16` row scale) | `1 / 1` | **Already shipped & verified** (`FITQ-I4`, `--fn-ple-fmt int8row --fn-ple-resident`): `20.48 GB` RAM-resident on a 60 GB host, `0` NVMe reads/step, KL-neutral (`-0.4..-1.3%`), `b8 -2.9%`, idle-gap first token `14.6 → 7.4 ms`. |
| **MTP layer** | **`--mtp omit`** (`§8`) | — | Saber serves **pure D-Flash 2** across all concurrencies (b1..b8), eliminating MTP weights and dual-drafter overhead. |
| **Vision tower** | `exact` bf16 or `int8row` | `1 / 1` | Loaded on demand when `--fn-vision` is enabled. |

---

## 2. D-Flash 2 Drafter `.fitq` File Profile (`FORMAT.md §4.2.4`)

Target drafter checkpoint: `incoai/Qwen4-35B-A3B-DFlash2` (Apache-2.0; 5 layers, `D=2048`, `HQ=16`, `KVH=2`, `HD=128`, `FF=6144`, block 8, window 2048, taps `[19, 23, 27, 31, 35]` shift 1, selector rank 256 top-16).

| Field / Role | Requirement | Rationale |
|---|---|---|
| `meta.drafter.target` | `model_type` + `config_sha256` required; optional `weights_sha256` when target-pinned | Enforces Saber's drafter/target pairing invariant at boot (`ARCHITECTURE.md`). |
| `fc`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | `packed` **`t4`** (default for peak speed) or **`t5`** / `plain8` | `t4` cuts drafter linear weight traffic **2×** vs. `plain8`/W8 and **4×/rank** when TP=2-split. |
| Rotations (`tp_safe = 2`) | `rot_in \| (K / 2)` for row-parallel `o_proj` (`K=2048 → rot_in <= 1024`, recommend `128` or `256`) and `down_proj` (`K=6144 → rot_in <= 256`, recommend `128` or `256`); `rot_out \| (N / 2)` (recommend `128` or `1`) | Enables native TP=2 sharding of the 5-layer drafter without cross-rank input exchange or re-quantization. |
| Context `k`/`v`, conv kernel projections, norms, selector projection & codebooks (`pcb`/`scb`) | `exact` bf16 (or `int8row` codebooks once gated) | Keeps context-store and selector numerics lossless (`FITQ-M`: 0.00 acceptance loss). |

---

## 3. Compatibility with Existing Morrowmake Releases

Existing already-published `Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake` checkpoints already match the routed-expert (`rot_in=2048`/`256`, `rot_out=128`) and `int8row` PLE/embedding sections above and continue to import via `tools/pack/fitq_import.py`. Releases produced with the aligned profile above additionally unlock native zero-fallback speed on trunk, `lm_head`, shared expert, and the TP=2 D-Flash 2 drafter with zero safetensors dependency.
