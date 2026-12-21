# Qwen4 FITQ hyperconnection mixers

Use `tools/serve_qwen4.sh --fn-hc-backend bf16` to preserve the FITQ decoder's BF16 weights while keeping the rotated INT8 trunk and head. Check the server's `fnmix rank0` line for the decoder and final mixer formats. Explicit modes require the Qwen4 MoE FITQ worker with the rotated INT8 trunk. Other models should keep `auto`.

| Mode | Decoder storage | Final pair | Mixer MiB per rank including scratch |
| --- | --- | --- | ---: |
| auto | Follows trunk selection, HC8 on the FITQ launcher | HC8 on that launcher | 339.2 |
| hc8 | Decode and requantize to scaled FP8 | HC8 | 339.2 |
| bf16 | Decode once and retain BF16 | BF16 | 648 |
| native | Original plain8 codes, scales and signs | BF16 | 353.5 |

The Qwen4-35B-A3B-FITQ-SaberOpt pack contains 80 decoder pairs with input rotation widths 8192 and 256 and output rotation width 128. Native mode validates those layouts. On each invocation it undoes both signed Hadamard transforms in FP32, rounds to BF16 and uses the BF16 mixer with FP32 accumulation. A 24 MiB workspace is shared by successive pairs on the compute stream. The two reconstruction kernels per pair add 160 launches per full decoder pass. Resident BF16 avoids that repeated work.

## Precision checks

On gfx1201, all 335,544,320 decoder weights matched the CPU FITQ BF16 decoder bit for bit. On TP2 with exact reductions, native and resident BF16 also agreed on generated tokens and all checked logits for fixed 512 and 2,048 token inputs with both default and FP32 GDN state. These checks measure preservation of the packed model. The original FITQ quantization remains.

On one 512-token prompt, KL(BF16 || HC8) was 0.00939 nats for the final prefill distribution. KL(BF16 || native) was zero. HC8 also uses a different sigmoid implementation, so this comparison includes the whole mixer path. A single prompt cannot establish task accuracy.

At 2,048 input tokens without speculation, median warm decode time was 6.34 ms/step for HC8, 7.67 for BF16 and 18.95 for native. Each result used three measured passes after one warmup.

## Reproduction

On the dual GPU ROCm benchmark host with the Saber GPU lock helper, Podman, BetterBench and the SaberOpt pack installed, run the following from the repository root. Override the model directory with `P2P_PACK`. Results go under `.cache`.

```bash
cargo build --release -p saber-cli --bin saber
cargo test --release -p saber-mem --test hc_fitq --no-run
tools/hc_check.sh weights
tools/hc_check.sh 512
tools/hc_check.sh 2048
for mode in hc8 bf16 native native_f32; do tools/hc_bench.sh "$mode"; done
```

The suffix `_f32` enables FP32 GDN state. The 512-token check dumps logits, which inflates its prefill timings.

## BetterBench quick decode

Single-client Qwen4-35B-A3B-FITQ-SaberOpt, two Radeon AI PRO R9700 GPUs, TP2, D-Flash 2 and SDMA. BetterBench 26.12.1.1 used one warmup and five measured passes per category. These are weighted quick-run estimates. Some host-side Rust builds and tests overlapped the measurements.

| Mixer | GDN state | Decode tokens/s | Median time to first token |
| --- | --- | ---: | ---: |
| HC8 | FP16 | 427.0 | 41 ms |
| BF16 | FP16 | 364.8 | 41 ms |
| Native | FP16 | 184.2 | 54 ms |
| Native | FP32 | 178.7 | 52 ms |

BF16 is the fastest measured mode that preserves decoded mixer weights. The launcher keeps HC8 as its speed default.

## Experimental fused resident BF16 decode

```bash
SABER_QW4_BF16_DU=1 tools/serve_qwen4.sh --fn-hc-backend bf16
```

The switch defaults to off. The launcher forwards it into the ROCm container. Look for `fnmix fused BF16 rows=` at graph construction. Each message identifies a selected row width, not a runtime launch count. Omitting the switch restores split BF16. The existing `SABER_QW4_HC_DU=0` master switch in the engine also disables fusion.

The gfx1201 implementation in `qw4_hc_bf16.h` shares the existing HC8 path's requirement that 64 workgroups can run together at grid barriers. It was tested on Radeon AI PRO R9700. Do not enable it on a device or partition with insufficient concurrent workgroups. It covers BF16 output with the standard Qwen4 INT8 trunk, split down and K141 up settings, no producer or peer-reduction prologue and 1–24 rows. Above 24 rows, the direct kernel timing sweep showed inconsistent gains, so the engine selects the split implementation. Other shapes and native FITQ reconstruction retain their existing paths.

One launch performs normalization, both projections, activation and stream mixing. It preserves the one-wave norm and accumulates the original K slices in order (16 at one row, 8 otherwise). Each workgroup owns a 16-column output tile and reduces its eight waves in local data share (LDS). The kernel preloads the next eight operand pairs while processing the current tile, writes the activated BF16 tile once and reuses up weights for successive groups of 16 rows. A vectorized load brings those activations into each up workgroup. At 10 rows this reduces global scratch for the intermediate from 87,040 bytes of FP32 partials to 5,120 bytes of BF16 activations per invocation. The BF16 rounding point is unchanged. The dependency between projections still requires synchronization. Larger prefill continues to use the existing SDMA overlap path.

After the release builds above, run these checks on an idle test host.

```bash
tools/hc_check.sh fused
tools/hc_check.sh 512 fused
tools/hc_check.sh 2048 fused
tools/hc_bench.sh bf16
tools/hc_bench.sh fused
```

The direct GPU test compares hidden, injection, activation and mixed output buffers against the two reference kernels for mix, expand, combine and final. It poisons unused activation storage and checks its boundary. The combine benchmark cycles through 16 weight pairs (128 MiB) in a HIP graph. Timings are median GPU event durations for nine samples of 256 mixers after warmup. The wider kernels remain in the test to check where dispatch should change.

### Optimization experiments

At 10 rows, the original fused path took 32.35 µs per combine. Moving the repeated split-K sum into a single producer with an extra grid barrier took 28.86 µs. Reducing in LDS within the producing workgroup brought that to 27.44 µs. Compact BF16 storage and vector loads brought it to 26.61 µs, compared with 29.36 µs split. Explicitly holding down weights across row tiles and fetching up weights earlier did not give consistent gains, so neither variant ships. These timings measure individual GPU kernels with synthetic inputs.

### Compact BF16 validation

All four operations matched byte for byte across 33 row counts, including every width from 1 to 24 and nine wider cases. No activation buffer overrun was detected. The final GPU timing sweep measured the following combine latencies.

| Rows | Split µs | Fused µs |
| ---: | ---: | ---: |
| 1 | 28.30 | 23.87 |
| 10 | 29.31 | 26.53 |
| 16 | 31.55 | 27.92 |
| 24 | 31.99 | 31.02 |
| 64 | 46.15 | 46.56 |

On Qwen4-35B-A3B-FITQ-SaberOpt, TP2 with exact reductions, generated IDs and 184 full logit row hashes matched across 512 and 2,048 token prompts and both GDN precisions. The two saved 512-token prefill distributions also matched byte for byte. The 2,048-token runs recorded 308 SDMA calls on rank 0 and zero WHT6 calls.

| Input tokens | GDN state | Split ms/step | Fused ms/step |
| ---: | --- | ---: | ---: |
| 512 | FP16 | 7.75 | 7.36 |
| 512 | FP32 | 7.88 | 7.44 |
| 2,048 | FP16 | 7.70 | 7.40 |
| 2,048 | FP32 | 7.73 | 7.37 |

These fixed-prompt decode timings exclude speculation and use the median of three warm passes. The tests establish equality for the checked inputs, with no claim about every possible model input.

### Earlier D-Flash 2 runs before verification dispatch was fixed

BetterBench quick decode, weighted median tokens/s per run, with the same release binary and one client.

| Order | Split | Fusion requested |
| --- | ---: | ---: |
| Split first | 349.6 | 367.9 |
| Fused first | 354.8 | 342.9 |
| Mean of run medians | 352.2 | 355.4 |

The difference of 0.9% is smaller than the variation between runs. These historical runs enabled fusion, but the decoder fell back to split BF16 for single-request verification. A startup message identifies a planned kernel and cannot establish which graph a request replayed.

### D-Flash 2 verification dispatch

The default width-one verification class keeps single-token reduction order even when the physical input has 8 chain rows or 10 tree rows. The original BF16 selector inferred the slice count from physical rows and only allowed 8 slices at those widths. The new `qw4_hc_du_k16_*` variant preserves all 16 slices for 2–16 physical rows using the reference accumulation order. Other unsupported shapes continue through the split implementation. HC8 and the launcher defaults are unchanged.

The additional direct GPU tests cover four operations at 15 widths, for 192 comparisons including the original cases. They matched the reference buffers byte for byte. With the width-one partition, combine took 26.69 µs fused versus 30.38 µs split at 8 rows and 27.09 versus 32.80 µs at 10 rows.

Run both orders on an idle TP2 host with the release binary and matching gfx1201 objects.

```bash
tools/df2_profile.sh
tools/df2_profile.sh fused-first
```

The tool starts a fresh server per mode, sends a warmup and four greedy chat requests, then validates the generated token ID hashes, selected widths and draft acceptance step by step. Both cases use resident BF16 on Qwen4-35B-A3B-FITQ-SaberOpt. One request ran to 309 tokens and three ran to 512. Each of the 510 measured cycles runs from rank-zero job pickup until the next pickup within the same request. The last step has no such successor. Warmup, prefill and inter-request pauses are excluded.

`--fn-step-trace` reads the existing HIP events on rank zero every step for D-Flash 2. Normal serving retains its sampling interval. For synchronous TP2 tree and issue-ahead rounds, `df2_setup` spans target completion to append start, `df2_append` times the append graph, `df2_gap` covers the interval between graphs and `df2_draft` times draft generation. The gaps can contain host scheduling and GPU work. The remaining cycle time includes transfers, synchronization, scheduling and tracing overhead. Host waits, scheduler handoff and post-reply work overlap GPU execution and must not be added to the GPU spans. The trace also counts the fused BF16 calls in replayed lazy graphs and the number of target launches. Deferred rounds have no timing fields.

The output directory under `.cache/df2-profile.*` includes each server log, request digests, step traces and a paired `summary.json`. Use `python3 tools/df2_profile.py report DIRECTORY` to repeat the comparison.

### Verification results after the width-one fix

Each order produced identical token IDs for the 1,845 measured tokens and the 128-token warmup across the two modes. Acceptance was 36.89% with identical per-step widths and acceptance counts. Each replay used 81 fused mixers, dropping target kernel launches from 393 to 312 at width 8 and 473 to 392 at width 10.

| Run order | Split median cycle | Fused median cycle | Split median target GPU | Fused median target GPU |
| --- | ---: | ---: | ---: | ---: |
| Split first | 11.218 ms | 10.552 ms | 9.486 ms | 8.858 ms |
| Fused first | 11.151 ms | 10.576 ms | 9.478 ms | 8.928 ms |

One split-first target span lasted 245.975 ms. The medians include that observation. In the reverse-order run the fused cycle averaged 10.578 ms, including 8.925 ms for the target, 0.312 ms from target end to append, 0.139 ms append, 0.009 ms between graphs, 0.847 ms draft generation and 0.347 ms outside these intervals. Most of the savings came from the target.

A separate untraced BetterBench quick decode pair measured 346.3 tokens/s split and 366.3 fused, with median time to first token of 42 and 43 ms respectively. This single pair is a smoke test. Its sampling and output lengths vary. The fixed-prompt trace provides the controlled comparison.

## Paired HC8 quality benchmark

The 16-bit reference is `--fn-hc-backend bf16`. Both modes use the same Qwen4 FITQ checkpoint, rotated INT8 trunk and head, TP2, default GDN precision and exact reductions. BF16 preserves the decoded FITQ mixer weights. This comparison cannot measure quality relative to the original unquantized model.

On the ROCm benchmark host, set `HC_CORPUS` to a directory containing `gsm8k_test.parquet`, `wikitext2_test.txt` and `code_test.txt` (default `~/pibench-local/corpus`). The local code corpus is Python source. The Python tools require NumPy and PyArrow.

```bash
cargo build --release -p saber-cli --bin saber
cargo build --release -p saber-model --example hc_corpus
tools/hc_quality.sh
tools/hc_distributions.sh
```

The task run uses D-Flash 2, greedy chat, low reasoning effort, a 2,048-token cap and seed 42. The GSM8K subset uses 64 sampled test indices. The Python set uses 12 fixed expressions with four input values each. These cases measure output prediction, not code generation or software engineering. The scorer compares the last number in the final answer with the reference integer, with no conversion of units. Neither backend hit the cap.

| Task | BF16 correct | HC8 correct | BF16 only | HC8 only | Exact paired p |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K | 61/64 | 60/64 | 1 | 0 | 1.000 |
| Python output prediction | 43/48 | 45/48 | 2 | 4 | 0.688 |

These exploratory paired tests have limited power, especially because the Python inputs repeat expression families. On GSM8K item 466 both models returned 100 and the answer key expected 1. The BF16 explanation expressed the difference in cents. Both were graded incorrect under the same numeric rule.

The distribution run disables speculation. The offline `--fn-teacher-dir` diagnostic uses 257 supplied IDs per case. Each decode step consumes one reference ID and saves both ranks' BF16 logits for the next reference ID. The scorer joins the vocabulary shards, checks the argmax against the engine and uses all 248,320 logits in float64 for log probabilities. Each run leaves roughly 5.3 GiB of raw output under `.cache/hc-distributions.*`. The short-context sample uses eight 256-token spans per corpus, each starting with 512 tokens of context. For the context comparison, the first span of each corpus is scored again with increasingly long preceding text, keeping the same target tokens. These repeated spans are excluded from the short-context aggregate.

| Corpus | Predictions | BF16 perplexity | HC8 perplexity | HC8 change | Mean KL(BF16 ‖ HC8), nats | Top-1 agreement | Mean top-5 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WikiText-2 | 2,048 | 7.8905 | 7.8557 | −0.44% | 0.02329 | 93.51% | 91.69% |
| Python | 2,048 | 2.3290 | 2.3453 | +0.70% | 0.01848 | 96.68% | 90.52% |
| Combined | 4,096 | 4.2868 | 4.2923 | +0.13% | 0.02088 | 95.09% | 91.10% |

Lower perplexity is better. Top-5 overlap counts the fraction of five candidates shared, ignoring order. The entire top-five set matched on 59.59% of short-context positions. Top-1 disagreement measures how often the preferred token changed when given the same prefix. It does not directly measure wrong answers.

| Starting context | Matched positions | HC8 perplexity change | Mean KL in nats | Top-1 agreement |
| --- | ---: | ---: | ---: | ---: |
| 512 | 512 | −0.31% | 0.01116 | 96.29% |
| 8,192 | 512 | −1.08% | 0.00902 | 95.90% |
| 32,768 | 512 | −0.05% | 0.01146 | 96.29% |
| 65,536 | 512 | −0.88% | 0.01028 | 97.07% |

There is no consistent increase in divergence with length in these two matched spans. This narrow test does not establish long-context retrieval or generation quality. HC8 changed the predicted distributions but showed no clear task accuracy regression in this sample.

## Optional tiled BF16 decode on gfx1201

```bash
SABER_QW4_BF16_DU=1 SABER_QW4_BF16_TILE=1 tools/serve_qwen4.sh --fn-hc-backend bf16
```

This uses the same 64-workgroup residency requirement as fused BF16. The Qwen4 FITQ worker makes a second device copy of each decoded down and up projection in 16×16 BF16 tiles at startup. Each wave can read a contiguous weight tile. The source pack stays unchanged. This supports the existing 8192×256 and 256×8192 Qwen4 projections. FITQ files for other architectures still require their own engine support.

The extra 81 pairs cost 648 MiB per rank. The original layout remains available for prefill, wider batches and fallback. Verify that the server reports `qw4_hc_du_tile_` for widths up to 16. Unset `SABER_QW4_BF16_TILE` to avoid the extra allocations. The 16-slice verification path now holds all 16 partials in LDS before one ordered FP32 sum, saving a workgroup barrier between halves. Single-row decode retains the previous two-pass sum.

### Measurements and reproduction

```bash
tools/hc_check.sh fused
tools/hc_check.sh 512 tiled
tools/hc_check.sh 2048 tiled
tools/df2_profile.sh tiled
tools/df2_profile.sh tiled-first
```

Direct combine measurements on R9700 in µs per mixer for single-request verification follow. The tiled test compares outputs against the split reference across all four operations. It uses independent storage for the tiled weights.

| Rows | Split | Original fused | Two groups per tile | Fused with 16 LDS slices | 16 LDS slices and tiled weights |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 30.34 | 26.58 | 28.61 | 26.02 | 24.38 |
| 10 | 32.62 | 26.98 | 28.98 | 26.48 | 24.88 |

The two-group experiment exchanged the first eight partials' sum through global memory and added a grid barrier. It passed the byte comparisons but lost time, so it was discarded.

### Verification launches

The profile script sets `SABER_GRAPH_SYMBOLS=1` to count kernel names during rank-zero graph capture. The report writes `width_delta.json` for complete graphs matching the measured launch counts. At widths 8 and 10 the fused target issued 312 and 392 launches respectively.

| Subsystem | Additional launches at width 10 | Explanation |
| --- | ---: | --- |
| MoE | 40 | Router GEMM and top-k sorting run separately above eight rows. |
| GDN | 30 | Tree convolution and tree update replace one fused update per GDN layer. |
| Attention | 10 | QK normalization with RoPE and KV append replace one front kernel. |

The eight-wave MoE front serializes a second token on some waves above eight rows. Prior measurements in `FrontTrain::MAX_TOKENS` found a slowdown at 12 rows. Extending the threshold blindly risks a regression. GDN and attention also need tree-specific ancestry and state handling. These counts alone cannot predict time saved by fusion.

### TP2 feasibility

A column partition can preserve the projection arithmetic. Each rank could compute 128 down outputs and exchange the activated BF16 halves. Both ranks would compute the four injection coefficients. Each rank would then compute all four streams for 1,024 output columns, sum them in the original order and exchange the resulting BF16 halves. This assumes the next block needs replicated mixer output.

At width 10 this adds 2,560 and 20,480 bytes per direction per mixer, or 1,866,240 bytes and 162 dependent exchange phases per 81-mixer verification pass. A 24.88 µs combine gives only about 12.44 µs for both exchanges together under ideal two-way scaling. Replicated normalization and lower occupancy shrink that allowance. Measure exposed synchronization and link time before changing the replicated path. This is an estimate, not a measured TP2 speedup.

### RDNA 4 code generation check

Rebuild the changed object into a fresh directory under the repository and compare the emitted sections with the same compiler. The comparison must report one identical object, zero differences and zero compiler skips. Unrelated objects are counted as missing from this targeted rebuild. A reproducible build can still have a compiler bug, so run the CPU permutation test and the GPU reference comparisons too.

```bash
mkdir -p .cache
rebuilt=$(mktemp -d "$PWD/.cache/hc-verify.XXXXXXXX")
target/debug/saber-kbuild --out "$rebuilt" flashnext_hc141_qw4
python3 tools/verify_prebuilt.py --rebuilt "$rebuilt"
cargo test -p saber-mem --test hc_fitq tiled_weights_preserve_every_bit
tools/hc_check.sh fused
```

### Served results with tiled weights

Both run orders matched all generated token IDs, verification widths and draft acceptance counts over four measured prompts and warmup. Each mode contributed 510 measured cycles per run. The baseline here already includes the 16-slice LDS change.

| Order | Layout | Median target GPU ms | Median cycle ms | Max cycle ms | Traced tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Tiled first | Row-major | 8.862 | 10.529 | 120.64 | 333.4 |
| Tiled first | Tiled | 8.761 | 10.494 | 150.67 | 325.2 |
| Row-major first | Row-major | 8.856 | 10.554 | 11.85 | 339.4 |
| Row-major first | Tiled | 8.784 | 10.464 | 20.83 | 333.2 |

Median target time improved by 0.8–1.1%. Total traced throughput fell by 1.8–2.5%. Some host compilation overlapped the profiling runs. Timing outliers were retained. These results do not establish a serving throughput gain, so tiling remains opt-in.

The targeted rebuild of `flashnext_hc141_qw4` matched all compared sections (one identical, zero different, zero compiler skips, 224 unrelated objects outside the rebuild). The CPU layout test passed. The 512 and 2,048 token comparisons matched all 184 full logit row hashes across both GDN precisions, generated IDs and both saved prefill distributions. With the final memory reservation enabled, both ranks billed 648 MiB extra, all 10,240 expert records remained in VRAM and each 2,048-token run used 308 rank-zero SDMA calls. With speculation off, split versus tiled fused decode took 7.67 versus 7.14 ms/step with FP16 GDN and 7.77 versus 7.25 with FP32 GDN. These comparisons include fusion as well as tiling.

## Width-10 verification experiments

These opt-in settings leave speculation policy, weight precision and the model files unchanged. Both were tested with resident fused BF16, row-major weights, Qwen4-35B-A3B-FITQ-SaberOpt, TP2 and INT8 KV on two R9700 GPUs. Set either flag independently or use both.

```bash
SABER_QW4_BF16_DU=1 SABER_QW4_FRONT10=1 SABER_QW4_TREE_FRONT=1 \
  tools/serve_qwen4.sh --fn-hc-backend bf16
```

* `SABER_QW4_FRONT10` uses a 512-thread workgroup per K slice for the Qwen4 256-expert router at ten physical rows with the single-row verification class. The final group has enough waves to route each row in parallel. This retains four K slices, their addition order, BF16 rounding, DPP top-k and tie handling. It saves one launch per layer. Older kernel sets without the new symbol keep the separate route.
* `SABER_QW4_TREE_FRONT` reuses the INT8 attention front for ten dense tree rows. It runs only the normalization, RoPE and KV append portion of the grid. The copy uses sequential tree scratch slots and records true depth positions. The committed ring stays untouched until path acceptance. This saves one launch per attention layer. Sparse verification retains its separate indexer query and append.

### Validation

```bash
cargo build --release -p saber-cli --bin saber
cargo test --release -p saber-mem --test hc_fitq --no-run
tools/hc_check.sh front10
tools/hc_check.sh tree-attention
tools/df2_profile.sh front10-first
tools/df2_profile.sh front10
tools/df2_profile.sh attention-first
tools/df2_profile.sh both-first
tools/df2_profile.sh both
```

All 24 routing cases matched the split launches byte for byte, including ties, partial sums, logits, top-k weights and indices, placement, counts, padding and metadata. The six dense attention cases covered one and two KV heads, repeated depths, nonmonotonic slots and a page crossing. Q, K, KV pages with scales, scratch keys and scratch positions matched byte for byte. The targeted RDNA 4 rebuild comparison covered `moe_route_q4`, `flashnext_attnfuse_kvi8` and `qw4_tree_commit`. All three matched with zero compiler skips.

### Discarded GDN experiment

Joining tree convolution and the GDN update into one 32-workgroup kernel passed direct byte comparisons on linear and branched inputs in both state precisions. It required synchronization across the four groups sharing each key head. Median width-10 target time rose from 8.948 to 9.609 ms, and traced throughput fell from 339.5 to 325.3 tokens/s. Combining all three experiments cut width-10 launches from 392 to 312 but increased target time by about 5% in both run orders. The engine retains separate tree convolution and update launches.

### Paired results with the existing GDN path

Each side used 510 measured cycles (397 at width 10 and 113 at width 8) after warmup. The baseline uses fused resident BF16 without tiling. Throughput covers both widths and retains all measured stalls. Each pair matched all 1,845 generated tokens plus the 128-token warmup, per-step widths and draft acceptance counts. The direct tests compare intermediate buffers. The server test checks token IDs and does not compare every vocabulary logit.

| Candidate | First run | Width-10 launches | Median width-10 target ms, baseline → candidate | Traced tokens/s, baseline → candidate |
| --- | --- | ---: | ---: | ---: |
| Routing | Candidate | 352 | 8.912 → 8.673 | 335.9 → 339.4 |
| Routing | Baseline | 352 | 8.939 → 8.741 | 325.9 → 341.3 |
| Attention | Candidate | 382 | 8.934 → 8.876 | 325.2 → 333.7 |
| Routing and attention | Candidate | 342 | 8.942 → 8.709 | 326.8 → 322.5 |
| Routing and attention | Baseline | 342 | 8.950 → 8.701 | 325.5 → 345.9 |

The two retained changes reduced width-10 target GPU time by 2.6–2.8% and reduced median cycle time across widths by 2.3–2.4%. Width 8 stayed at 312 launches. Maximum cycle times were 218.6 → 245.7 ms in the candidate-first pair and 238.3 → 11.7 ms in the baseline-first pair. Some individual experiments overlapped host compilation. The two final pairs ran after the engine build. The throughput effect varies with stalls, so both options remain disabled by default.

### Launch-time stalls on two R9700s

Across 28 complete Qwen4 FITQ profiles, 13 of 15,120 decode steps exceeded 35 ms. All 13 occurred within one second of the first decode step. The largest later step was 24.24 ms. Nine outliers showed long target device spans. These historical traces lack queue counters, so their individual causes remain unverified.

With fused BF16 and both experimental options off, a 298.66 ms decode step spent 284.92 ms in handoff and 10.00 ms on the target device. AMD KFD recorded 283 ms of queue eviction on each GPU concurrently. Linux migrated 85,222 pages system-wide during the estimated window, with no major faults or swap out. In a paired run with four seconds of idle time before requests, a 250 ms eviction finished 3.27 s before decode and the slowest decode step took 16.05 ms. A second pair showed an 82.39 ms step with 72–73 ms of eviction and a delayed maximum of 15.79 ms.

Host memory compaction and migration are plausible triggers given the registered memory behavior documented in saber-hip's pinned.rs. System counters cannot identify the mapping. Forcing huge-page collapse still overlapped a 607 ms prefill with 276–277 ms of eviction. Single comparisons using shmem or a smaller prefix cache are insufficient to select a new default.

There is also a separate readiness issue. Rank 0 can start listening before rank 1 completes prefix cache initialization. One launch logged rank 1 cache readiness 1.825 s after listen and a 126 ms command exchange wait. A rank rendezvous after cache initialization would address that wait. The 299 ms decode case had both caches initialized before listen, so the rendezvous alone would leave queue eviction unresolved.

Run `tools/df2_profile.sh stalls` to compare immediate requests with a four-second delay. Use `stall-size`, `stall-shmem` or `stall-collapse` for memory comparisons. The delay is diagnostic only. Each pair checks token hashes and measured speculation signatures. The profiler samples KFD counters roughly every 10 ms, retains warmup and writes `stalls.json` alongside the paired traces. Eviction windows are estimates from cumulative counters. Multiple events can share one interval. Negative event end times precede first decode. Simultaneous GPU durations must not be summed.

A third immediate launch reproduced a long target span directly. Step 11 took 270.73 ms, including 268.66 ms on the target device. The two KFD counters increased by 257 and 258 ms in adjacent samples overlapping that step. Linux recorded 58,490 page migrations over the overlapping windows. This shows why a long device span by itself cannot identify a kernel regression. The paired delayed launch peaked at 15.92 ms wall and 9.98 ms target time.

### Cache startup controls

Both TP ranks now rendezvous after cache setup. With a prefix tree each rank records and waits for a compute stream event, then rendezvous completes before the command loop or listener starts. This confirms that each queue can execute work at that instant. Later evictions remain possible.

The Qwen4 launcher forwards two independent experiment settings.

* `SABER_TREE_SHMEM=1` allocates just the prefix tree RAM slab via hipHostMalloc. The configured page policy still applies to the expert cache and other buffers. The slab has the same size, data and lifetime.
* `SABER_TREE_SETTLE=1` samples the compute stream about every 20 ms until one second passes without a probe taking 10 ms or longer. It stops retrying after three seconds and proceeds after the last successful probe. Each event wait has a separate 30-second failure timeout. This adds startup latency and does not run on the decode path.

Run `tools/df2_profile.sh stall-tree` or `tools/df2_profile.sh stall-settle` for isolated comparisons against the single-probe path. Ordinary paired profiles also collect KFD samples and warn about overlap with steps over 35 ms. Set `SABER_DF2_MONITOR=0` to skip monitoring on ordinary profiles if KFD counters are inaccessible. Stall comparisons always require counters.

In four post-change launches both ranks logged cache setup before listen, first handoff took 1.005–1.441 ms and no monitored KFD counter increment reached 10 ms during requests. Maximum decode wall times were 14.58 and 14.72 ms with the single probe, 16.32 ms with the shared slab and 24.57 ms with extended probing. The extended probes took 1.59 s and encountered a 233–234 ms pause before listen. KFD monitoring started after listen, so its cause is unknown. A later 41.26 ms prefill had no detected eviction. Output hashes and measured speculation signatures matched the earlier immediate launch, including all five request hashes. Both experiments remain opt-in given the small sample and absence of a measured decode improvement.

## Phase-overlapped nontemporal BF16 decode kernel

`crates/saber-kernels/hip/qw4_hc_bf16.h` (rebuilt into `prebuilt/gfx1201/flashnext_hc141_qw4.hsaco`) retains the exact 64-workgroup ABI, two grid barriers, one-wave norm reduction, ordered split-K FP32 sums, exact `fn_silu` / `fn_sigmoid`, and BF16 rounding points while applying five gfx1201 optimizations across both row-major and tiled layouts:

* **Batched Phase 1 norm loads**: hoists all 8 `src`, 8 `blk` (in combine/final), and 8 `nw` `uint4` loads before the reduction loop, overlapping `fn_sigmoid(inj)` with global L2 reads while preserving exact `(c, j)` sum order (cut Phase 1 + barrier from 6.26 to 4.45 µs).
* **Nontemporal weight loads**: uses `__builtin_nontemporal_load` (`global_load_b128 th:TH_LOAD_NT`) for `wdn` and `wup` so the 648 MiB of streaming BF16 mixer weights do not evict `xnorm`, `activated`, KV cache, GDN state, or active experts from L2/MALL.
* **48-WG concurrent up-weight preloading (`MF == 1`)**: places Phase 1 norm waves on `wg >= tiles`, allowing the 47 idle groups (plus `wg == 16` after writing the 4-row `wij` injection output) to preload all 16 `wup` weight vectors nontemporally during Phase 2 concurrently with the 16 `wdn` groups, saturating GDDR6 across all 64 CUs with zero extra barriers.
* **Pipelined Phase 3 (`MF == 1`)**: the remaining 16 groups split their `wup` loads into two 8-vector halves around the `lora` LDS copy and preload `xnorm` before the WMMA loop.
* **Bank-conflict-free union LDS**: unions Phase 2 `partial[ks][16][17]` with Phase 3 `lora[16][FN_R + 8]` and `up[4][16][33]`, cutting LDS from 32 KiB to 16.9–17.4 KiB with zero scratch spills (`private_segment_fixed_size = 0`, 163–237 VGPRs across all 24 BF16 kernels).

### Verification and isolated combine timings

Two independent `saber-kbuild` builds matched section-for-section via `tools/verify_prebuilt.py` (1 identical, 0 differs, 0 compiler skips). ROCm `llvm-objdump` confirmed 64 `th:TH_LOAD_NT` 128-bit loads and zero scratch spills in `qw4_hc_du_k16_combine_bf16` and `qw4_hc_du_tile_k16_combine_bf16`. All 192 GPU byte-for-byte comparisons in `tools/hc_check.sh fused` passed with zero activation overruns.

Direct combine timings on R9700 (`tools/hc_check.sh fused`, µs/mixer):

| Case | Split | Previous fused RM | New fused RM | Previous fused tiled | New fused tiled |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 row | 27.87 | 23.87 | 21.95 | 21.88 | 19.14 |
| 8 rows (`k16`) | 30.42 | 26.01 | 22.22 | 24.37 | 19.96 |
| 10 rows (`k16`) | 32.71 | 26.45 | 22.35 | 24.87 | 20.26 |
| 16 rows (`k16`) | 34.95 | 27.73 | 22.59 | 26.29 | 20.41 |
| 24 rows (`m32`) | 31.89 | 31.02 | 24.39 | — | — |
| 64 rows (`m64`) | 45.68 | 46.56 | 35.02 | — | — |

On TP2 with exact reductions (`tools/hc_check.sh 512` and `2048` for both `fused` and `tiled`), all 184 full logit row hashes matched split BF16 byte for byte across FP16 and FP32 GDN states, with 308 rank-zero SDMA calls at 2,048 tokens. At 2,048 tokens without speculation, warm decode improved from 7.71 ms/step (split) to 7.10 ms/step (new fused RM) and 6.87 ms/step (new fused tiled) with FP16 GDN (7.18 and 6.94 ms/step with FP32 GDN).

### Served D-Flash 2 and BetterBench results

In paired fixed-prompt D-Flash 2 traces (`tools/df2_profile.sh optimized` in `.cache/df2-profile.Pog3BWD6` and `optimized-first` in `.cache/df2-profile.SnnY3oBv`), all five request token hashes and 510 per-step acceptance signatures (36.89%) matched split BF16. Median target GPU time dropped from 9.49 ms (split) and 8.70 ms (prior optimized BF16) to **8.23–8.25 ms** (new row-major optimized BF16: 8.15 ms at width 8, 8.26–8.29 ms at width 10), raising clean paired throughput from 313.7 to 351.2 tok/s (+12.0%, median cycle 11.19 → 9.96 ms).

In a matched three-way D-Flash 2 trace (`.cache/df2-compare-new.uNCVoset`, strict hash/signature match between row-major and tiled BF16):

| Config | Median cycle ms | Median target GPU ms | Width-8 target ms | Width-10 target ms | Target launches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default HC8 | 9.769 | 7.901 | 7.640 | 7.972 | 374.7 |
| New optimized BF16 (row-major) | 10.035 | 8.209 | 8.124 | 8.230 | 335.4 |
| New optimized BF16 (tiled) | 9.783 | 8.110 | 8.006 | 8.156 | 335.4 |

BetterBench Quick decode (`--quick --decode`, five unseeded passes per category):

| Config | Cache dir | Weighted decode med tok/s | Update p50 (ms) | Update p99 (ms) | Server `d1` wall ms/step | Server `d1` `job - pre_ple` ms/step |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HC8 baseline | `.cache/bb-1018799` | 425.5 | 9.5 | 10.5 | 9.715 | 8.440 |
| Standard BF16 | `.cache/bb-1037578` | 365.4 | 11.1 | 20.7 | 11.328 | 9.939 |
| Prior optimized BF16 | `.cache/hc-bb-optimized.Wc7hIvXp` | 374.6 | 10.3 | 19.9 | 10.622 | 9.138 |
| New optimized BF16 (row-major) | `.cache/hc-bb-optimized.DFLstP6q` | **422.2** | **9.9** | 19.3 | 10.202 | 8.717 |
| New optimized BF16 (tiled) | `.cache/hc-bb-opt-tiled.AETLbHE1` | **415.9** | **9.8** | **10.6** | **9.768** | **8.534** |

### Defaults promoted and `m <= 64` fusion enabled

`SABER_QW4_BF16_DU`, `SABER_QW4_FRONT10`, and `SABER_QW4_TREE_FRONT` now default to on (opt out with `=0`) in `crates/saber-cli/src/flashnext/exec.rs`, `run.rs`, and `tools/serve_qwen4.sh`. `SABER_QW4_BF16_TILE` remains opt-in (`0`) because row-major uses zero extra VRAM and avoids extra host page-cache pressure. Fused resident BF16 now covers `m = 1..=64` (previously capped at `m <= 24`), enabling `qw4_hc_du_m32_*_bf16` and `qw4_hc_du_m64_*_bf16` at concurrency 8. All 329 `saber-cli` `flashnext` unit tests passed.

Full BetterBench Quick (`--quick`: decode, prefill, concurrency 1–8) with plain `tools/serve_qwen4.sh --fn-hc-backend bf16` (no extra env flags) vs prior runs:

| Config | Decode med tok/s | C=1 agg | C=2 agg | C=4 agg | C=8 agg | `d8` `job - pre_ple` (ms) | Peak prefill PP tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HC8 baseline (`.cache/bb-1018799`) | 425.5 | 366.0 | 535.7 | 727.1 | 993.6 | 16.645 | 16,598 |
| Standard BF16 (`.cache/bb-1037578`) | 365.4 | 316.4 | 503.5 | 695.8 | 901.3 | 17.536 | 16,386 |
| Opt BF16 RM `m<=24` (`.cache/hc-bbfull-opt-rm.FAvJHN2O`) | 417.5 | 354.3 | **537.7** | **751.5** | 964.4 | 17.457 | **16,623** |
| Opt BF16 tiled `m<=24` (`.cache/hc-bbfull-opt-tiled.wmcLvUfY`) | 410.0 | 365.0 | 520.4 | 737.6 | 942.1 | 17.415 | 16,359 |
| **Default BF16 RM `m<=64`** (`.cache/hc-bbfull-default-bf16.sJEpW9dL`) | 401.1 | 352.1 | 522.2 | 730.8 | **995.6** | **16.373** | 16,338 |
