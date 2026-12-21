# Saber GPU peer-to-peer review

Reviewed the working tree on 2026-12-15. Scope covers TP2 GPU traffic, separate from host IPC and NVMe staging. The findings below describe the original design. See the implementation and qualification results at the end for the current status.

## Decision

Use the existing exact all-reduce as the numerical baseline. Keep the global-parity one-shot path for small messages. For large eager prefills, prototype an uncompressed BF16 peer pull overlapped with compute. Select the fastest passing implementation per geometry and operation. Keep quantized communication an explicit quality tradeoff.

Lossless means identical bytes to the same model, weights, dtype, accumulation order and rounding points with synchronized exact TP2 reductions. A byte-perfect transfer of compressed values can still change logits. This definition excludes changing weight quantization and does not assert equivalence to a differently partitioned model.

## Findings

### 1. High — default reductions can change the model result

[Production rules](../crates/saber-kernels/rules/saber_gfx1201.toml#L132) select six-bit WHT compression from 131,072 bytes. [FlashNext](../crates/saber-cli/src/flashnext/dev.rs#L449) exempts decode forms through 64 rows by default. That exemption does not cover prefill. With H=2048, 32 BF16 rows reach the threshold. With H=2560 it takes 26 rows. Prefill differences can persist in cached state even if every subsequent decode reduction is exact.

Use [--fn-ar-exact](../crates/saber-cli/src/flashnext/worker.rs#L3204) for FlashNext/Qwen4 and [--ar-exact](../crates/saber-cli/src/engine.rs#L735) for the 27B engine as baseline controls. Keep FlashNext's default gp implementation. Its optional ll path has a [bounded payload window](../crates/saber-cli/src/flashnext/dev.rs#L595). Verify the resolved kernel list including graph replays and fused paths. Require zero quantized collective launches in a strict profile.

### 2. High — a missed peer deadline can produce output

[signal_wait](../crates/saber-kernels/hip/sar_prims.h#L111) exits on spin exhaustion. [The exact kernel](../crates/saber-kernels/hip/sar_exact.h#L89) checks diagnostics only in checked variants, then reads peer scratch. [The fused MoE path](../crates/saber-kernels/hip/flashnext_t8far_h2048.hip#L731) increments a timeout counter and continues reducing. [The worker reports that counter](../crates/saber-cli/src/flashnext/worker.rs#L16356). The host command acknowledgment cannot establish validity of GPU data.

Latch the first fault with rank, operation, sequence, expected and observed value. Use a uniform workgroup failure path that preserves required barriers. Propagate invalidity through dependent operations and include status in the existing result readback before publishing tokens or reusable cache state. Abort the pair on failure. Test a deliberately missing writer with a reduced test spin bound. Require no successful result and no cache reuse.

### 3. High — the DMA slot contract permits overlap

[DmaWire::new](../crates/saber-hip/src/dma_wire.rs#L304) accepts 256-byte multiples, allocates two slots with one trailing page and uses the unpadded size as stride. [send_slabs](../crates/saber-hip/src/dma_wire.rs#L434) permits a rounded transfer up to slot size plus 4096. [ready](../crates/saber-hip/src/dma_wire.rs#L516) rounds each copy to 4096. A 4352-byte slot with 17 rows of 256 bytes and a 16-row slab passes these checks. Slot zero copies 8192 bytes, overlapping slot one by 3840 bytes. Even a 4096-byte slot currently accepts that oversized example. This is an API defect. No failing served shape was established.

Separate logical capacity from aligned physical stride, use checked arithmetic, validate actual base alignment, and reject logical oversize. Check every padded copy remains inside its selected slot. Put canaries around both slots in tests.

### 4. High — two open DMA calls can regress shared control words

[WireSeq](../crates/saber-hip/src/dma_wire.rs#L179) checks slab order within one call. READY and FLAG are indexed by slab, while PULLED and ACK are shared across calls. The protocol assumes monotonically increasing values. A host reproducer opened calls 1 and 2 with 256 rows and 128-row slabs, selected 2, readied and waited both slabs, finished 2, then did the same for 1. The API accepted both finishes in order 2, 1. This can publish a newer value for the wrong slot or regress a wait word. The [two-card test](../crates/saber-hip/tests/dma_wire_two_card.rs#L207) closes oldest first. The reproducer establishes missing validation, not corruption in the deployed schedule.

Enforce monotonic publication and completion per shared word or use independent per-slot words. Test reverse completion, interleaved slabs, and asymmetric rank delays. Separately, [FlashNext SDMA](../crates/saber-cli/src/flashnext/dev.rs#L980) wraps a u32 sequence to 1, repeating odd parity after u32::MAX. Drain both ranks and reset all related words together before rollover or refuse the next call. Test from a near-wrap seed.

## Where to recover speed

| Path | Recommendation |
| --- | --- |
| Small decode and verification | Keep global parity and direct peer writes. Measure launch count and peer wait time. Fuse only with byte-equal rounding and fault propagation. |
| Qwen4 large prefill | [Current sliced SDMA](../crates/saber-cli/src/flashnext/dev.rs#L945) requires the lossy band. Build a BF16 reduce-scatter variant retaining the existing row partition, peer-first production, local completion and BF16 all-gather. Recalculate scratch capacity and slice boundaries. |
| 27B prefill | [q27dw](../crates/saber-engine/src/q27dw.rs#L1) preserves WHT6 arithmetic. Test direct BF16 slabs against exact one-shot, including overlap with following compute. |
| Inkling prefill | Reuse the [BF16 pull design](../crates/saber-cli/src/inkling2_exec.rs#L4347) where the baseline already rounds there. Preserve the minimum consumer rows. An alternate split can select different arithmetic. |

A full BF16 partial uses 4096 bytes per H=2048 row versus 1600 packed bytes including scales. For H=2560 the corresponding values are 5120 and 2000. Both ratios are 2.56x before padding. This is a payload ratio, not a predicted slowdown. Prioritize overlap and eliminating redundant transfers. Preserve system-scope publication, receiver-local completion, and both send and receive reuse guards. Do not move the eager DMA sequence mechanism into captured graphs without replay-safe counters.

## Qualification plan

1. Record GPU pair, PCIe topology and negotiated link, peer access both ways, queue count, clocks, runtime, kernel build and process mode. Separate pure peer traffic from concurrent KV and expert transfers.
2. Run the existing [two-card byte tests](../crates/saber-hip/tests/dma_wire_two_card.rs) followed by [FlashNext](../crates/saber-hip/tests/dma_wire_fn_probe.rs) and [27B](../crates/saber-hip/tests/dma_wire_q27_probe.rs) probes. Add H=2048 to the FlashNext probe. The current H=2560 probe times a drained wire without consumer kernels. Add single-direction and simultaneous bidirectional runs.
3. Sweep payloads just below, at and above 128 KiB, decode rows 1–65, prefill rows 255/256/257, 300, 511/512/513, 777, 2048 and the maximum supported chunk. Alternate short and long calls, inject skew and repeat across slot reuse, eager execution and graph replay where supported.
4. Compare raw peer bytes, reduced tensors, KV state, full logits hashes and seeded tokens on both ranks against synchronized exact TP2. Use identical inputs and batch schedules. Require zero mismatches and zero protocol faults. Include interrupted transfers and late writers.
5. For passing candidates measure useful and padded GB/s per direction, exposed wait, compute slowdown during overlap, time to first token, p50/p99 inter-token latency and tokens/s at fixed concurrency. Select by end-to-end results. Keep exact one-shot as fallback if gains are inconsistent.

## Implementation and qualification

Qwen4 TP2 defaults to single-process execution and `SABER_P2P_MODE=sdma` in both the engine and launchers. This enables peer-first sliced BF16 reduce-scatter and BF16 all-gather on eligible eager prefills of at least 1152 rows with the default tiles (each partition needs at least 513 rows and the first is rounded down to a multiple of 64). Each partial uses 4096 bytes per row. Decode, captures and incompatible scratch layouts retain exact reductions. `band` permits the old WHT6 policy. Set `SABER_P2P_MODE=exact` for the one-shot baseline or `SABER_ONE_PROC=0` for separate rank processes. The legacy FN12 prefill diagnostic retains its original policy.

The DMA wire checks alignment, padded bounds, publication and acknowledgement order. A peer spin deadline traps on device to prevent consuming stale data. This can terminate the worker. Device timeout recovery remains untested.

On two gfx1201 cards, the wire byte tests passed 252 transfers per rank. The stale-data negative control detected all eight cases. The BF16 kernel checks matched the CPU rounding reference. Run `tools/p2p_check.sh` for transport tests and `tools/p2p_model_check.sh 2048` after building the release saber binary for Qwen4. Both scripts require the GPU lock helper, configurable with `SABER_GPU_IDLE_SH`. The model check uses the local FITQ pack (override with `P2P_PACK`), TP2 in one process, INT8 KV, concurrency one and no speculative decoding.

### Qwen4-35B-A3B FITQ results

Release build, fixed synthetic token IDs, four passes per mode, 12 output positions per pass. The table shows medians of the three warm passes. The harness reads logits for hashing, so the decode timings include instrumentation. The SDMA column refers to the selected mode. At 512 tokens both modes use the same exact fallback.

| Prompt tokens | Exact prefill ms | SDMA prefill ms | Exact decode ms/step | SDMA decode ms/step | Rank 0 SDMA calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 55.47 | 55.73 | 6.09 | 6.03 | 0 |
| 1152 | 86.01 | 86.32 | 6.18 | 6.14 | 308 |
| 2048 | 132.51 | 122.53 | 6.39 | 6.33 | 308 |
| 2048 repeat | 132.15 | 122.65 | 6.37 | 6.30 | 308 |

All 192 paired logits row hashes and generated token sequences matched. Rank 0 reported zero WHT6 calls. At 2048 tokens the two comparisons showed 7.5% and 7.2% lower median prefill latency. At 1152 tokens the measured difference was under 0.4%. These measurements do not establish a decode improvement or cover speculative decoding, concurrent requests, longer contexts or fault recovery.
