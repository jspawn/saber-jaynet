# Qwen4 GDN precision

Run `tools/serve_qwen4.sh --fn-gdn-state-f32` for FP32 recurrent state. Omit the flag for FP16, the default. Both options use the same P2P policy. Rebuild when changing versions so the executable and gfx1201 code objects agree.

## What changes

* Prefill stores the state in FP32. Qwen4 TP2's 32-row value tiles represent each state operand as a rounded BF16 value plus a rounded BF16 residual for the key and query products. The gate calculation and the rest of the chunk scan retain their previous precision.
* Decode and verification use the fused FP32 variants, including the rotated INT8 projection tails. Multi-token updates carry FP32 values between rows. Tree verification reads FP32 state and commits the accepted ancestor chain to FP32 storage.
* Ranks check that they agree on precision. The pool and snapshot code uses the state byte count for copies and the cache key already includes the state precision. Each GDN matrix now costs 64 KiB per head instead of 32 KiB. In the 8192-token non-speculative test the per-rank pools grew from 641.7 to 1177.7 MiB.
* The FITQ projections and BF16 activations remain quantized. FP32 state does not make the model lossless. In the SaberOpt pack the recorded median weighted mean squared errors across 30 GDN layers were 8.44e-5 for QKV, 8.45e-5 for Z and 1.15e-4 for the output projection. These pack statistics do not measure answer quality.

## Quality checks

Build the release CLI and run `tools/gdn_check.sh 8192` with NumPy, the ROCm container and the GPU lock helper (`SABER_GPU_IDLE_SH`). The check uses a seeded sequence of synthetic token IDs in 512-token chunks. It retains layer 0 rank 0 taps, the final prompt logits and greedy tokens under a unique directory in `.cache`. The script accepts a local FITQ directory via `P2P_PACK`.

The independent reference replays the recurrence in NumPy FP32 with the same normalized BF16 keys, values and FP32 gate inputs from the GPU. It checks the state handoff at each chunk boundary. Across 16 boundaries the mean relative L2 error was 0.002102 with FP16 and 0.002005 with FP32. At the final boundary it fell from 0.001959 to 0.001832 (6.5%). This is a first-layer result on one prompt.

The final prompt distribution changed by KL(FP32 state || FP16 state) = 0.01737 nats. Greedy selection changed from token 17394 to 290. Neither distribution is an independent full-model teacher.

For device tests build `cargo test --release -p saber-hip --test gdn_state --no-run` and run `tools/gdn_check.sh replay`. The tests check a known FP32 recurrence, state and output bytes across accepted-prefix restarts, and a tree commit that must exclude a rejected sibling while preserving a sub-FP16 increment.

A separate FP32 D-Flash 2 cache check repeated a 5411-token chat prompt at temperature zero. Rank 0 reported 5391 reloaded tokens and 20 computed rows on the second pass. Returned text matched for the 64-token outputs. The immediate metrics scrape still showed zero reloads, so this check used the worker log. Drive eviction and reload were not exercised.

## BetterBench quick

Qwen4-35B-A3B FITQ SaberOpt, D-Flash 2 t6, two R9700 GPUs, TP2, SDMA enabled, cold prefix cache. Both runs used the same release binary and completed 192 of 192 concurrency requests. Depth labels are BetterBench targets.

| Metric | FP16 state | FP32 state |
| --- | ---: | ---: |
| Weighted single-stream median, tok/s | 416.4 | 431.6 |
| Concurrent aggregate at 8, tok/s | 979.2 | 906.8 |
| Median time to first token, ms | 41 | 43 |
| Draft tokens accepted | 42.54% | 42.08% |
| 8K prefill, tok/s | 16,615 | 16,194 |
| 32K prefill, tok/s | 16,127 | 15,924 |
| 64K prefill, tok/s | 15,408 | 15,235 |

Quick runs use five measured passes per category. The single-stream difference needs more samples. Concurrent throughput fell 7.4% at eight requests, so FP32 remains opt-in.
