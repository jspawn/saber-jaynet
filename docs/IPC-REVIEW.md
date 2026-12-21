# Saber TP2 IPC architecture review

Reviewed the working tree on 2026-12-15, focusing on rank traffic and the FlashNext serving path. The delivery target assumed here is ordered, byte-exact exchange within a live session. On uncertainty, fail affected work explicitly and discard the session. Recovery of accepted requests across a process crash would additionally require durable request IDs, input and sampling state, and a client resume or deduplication protocol.

## Implementation update

Both ranks must use the same binary. The command envelope and TCP rendezvous kind changed. Each new pair of endpoints starts a session with sequence zero. Recovery creates fresh endpoints.

- Thread exchanges use two bounded slots per direction, tagged phases and owned command buffers. A timeout invalidates the pair. Active serving exchanges have a 300-second deadline. The older engine.step follower still waits for work or channel disconnect while idle.
- TCP validates frame kind and expected name length before reading the name, bounds variable bodies at 256 MiB with smaller operation-specific limits, and shuts down on malformed frame reads. Socket timeouts apply per I/O operation.
- [FlashNext commands](../crates/saber-cli/src/flashnext/command_wire.rs) carry an eight-byte little-endian sequence followed by JSON. The next exchange acknowledges the previous successful follower host apply. Stop checks the final acknowledgment and waits for follower receipt. This preserves asynchronous token emission. An error discovered later cannot retract a token already streamed. There is no durable replay or per-token GPU completion guarantee.
- The serving watchdog treats five minutes without command progress as fatal, including a single long command. Idle service sends a heartbeat every minute. Linux binds the follower lifetime to its launching thread and parks idle shared-memory readers with a shared futex. Wide picks now signal fallback on the mapped line.
- On clean stop, fncmd reports total calls, encoded bytes, fallback count and a base-2 nanosecond histogram for encode plus exchange. Bucket 31 includes all larger values.

### Host validation

191 transport and HIP library tests, 29 engine tests filtered by tp2 and five command tests passed. These include timeout invalidation, asymmetric fallback, malformed lengths, process lifetime, stale acknowledgments and a manual timing run. Reproduce the latter with `cargo test --offline -p saber-cli --bin saber command_wire::tests::command_latency -- --ignored --nocapture`. One debug run of 20,000 in-process Noop sends measured 1.14 µs median, 4.81 µs p99 and 10.89 µs p99.9. This is a host sanity check without a before/after baseline. Dual-GPU validation remains outstanding.

## Original traffic map before changes

| Path | Current behavior | Preserve |
| --- | --- | --- |
| Launcher default single process | Two rank threads exchange named messages through channels and share GPU addresses. FlashNext skips S6 mappings even when requested. | Direct GPU access and bounded outstanding work through lockstep |
| Two processes | Loopback TCP carries setup, commands and picks. Large transfers use rank-ordered reads and writes. HIP handles expose GPU buffers. | Explicit frame checks and large-transfer ordering |
| Two processes with S6 | Separate two-slot mappings carry commands and picks. Empty command signals socket fallback. Picks over 256 KiB go directly to TCP. | Release/acquire publication, global parity, copy-before-reuse acknowledgments |
| DMA wire where enabled | Peer pulls into local receive slots. READY, PULLED, FLAG and ACK protect different dependencies. | Keep both source and destination lifetime checks and kernel visibility checks |

See [launcher defaults](../README.md), [transport](../crates/saber-exec/src/peer.rs), [S6 setup](../crates/saber-cli/src/flashnext/worker.rs), [shared memory](../crates/saber-hip/src/shmline.rs) and [DMA ordering history](../crates/saber-hip/src/dma_wire.rs). No silent frame loss was demonstrated in the host tests.

## Original findings in priority order

1. **High — single-process phase mismatch can hang or pass silently.** [ThreadPairExchange](../crates/saber-exec/src/peer.rs) ignores the rendezvous tag and waits on a barrier without cancellation. Different tags can release each other. A barrier opposite a byte exchange can strand both live threads because [production receives have no deadline](../crates/saber-exec/src/peer.rs). Even the timed pair cannot release a lone barrier waiter on disconnect. The [fatal watchdog](../crates/saber-serve/src/fatal.rs) starts after a reported fault. A live stall may never report one. Replace the barrier with a typed, tagged channel exchange. Give active phases deadlines and keep idle command waits separately cancellable. Report both expected and observed phases. On failure terminate the pair together, preserving GPU allocations until peer accesses stop.

2. **High — an idle S6 follower can retain GPU resources after leader death.** [cmd_recv](../crates/saber-cli/src/flashnext/worker.rs) passes true to [exchange_var](../crates/saber-hip/src/shmline.rs), disabling the deadline and polling mapped memory indefinitely. A dead leader cannot close a mapping held by the follower. [Periodic Noop](../crates/saber-cli/src/flashnext/worker.rs) already exists but missing heartbeats are ignored here. Monitor leader lifetime independently, for example with a Linux pidfd registered at startup. Wake parked readers on death. Also bound active stalls with a progress watchdog independent of blocked HIP queues. Verify with a leader kill outside any supervisor that kills the process group.

3. **High if completion must survive peer failure — transport success does not certify application.** The [follower](../crates/saber-cli/src/flashnext/worker.rs) exchanges its empty response before decoding or applying the command. The [leader](../crates/saber-cli/src/flashnext/worker.rs) applies locally after exchange. [Step replies](../crates/saber-cli/src/flashnext/worker.rs) can precede deferred draft work. This ordering alone does not invalidate a sampled token. Define which operations must complete before each externally visible success. Piggyback the last successfully applied sequence and session ID on existing return traffic. Distinguish GPU submission from verified completion. Fence only required dependencies, including a final drain when no next exchange exists. Fail uncertain work and never blindly replay a state mutation.

4. **Medium — TCP trusts allocation sizes before validation.** [Fixed frames](../crates/saber-exec/src/peer.rs) allocate the remote name length and [variable frames](../crates/saber-exec/src/peer.rs) also allocate the declared body. Reject unexpected kind and name length immediately, cap bodies per operation before allocation, and close the session on malformed or partial frames. [accept](../crates/saber-exec/src/peer.rs) also needs a startup deadline covering the wait for a connection.

5. **Medium — hot-path costs are poorly resolved.** [Thread exchanges](../crates/saber-exec/src/peer.rs) allocate a name and copy the payload each turn. [Command timing](../crates/saber-cli/src/flashnext/worker.rs) counts waits above 20 ms, mixing peer work and transport delay. S6 idle polling sleeps 200 µs after 2 ms, which can delay the first command after a gap. Measure before changing transport. Start with owned buffer transfer and static operation IDs on the default path. Test brief spinning followed by event-driven wakeup for S6. Keep backpressure and avoid adding a round trip per token.

## Acceptance tests

- Inject mismatched tags, barrier versus bytes, dropped endpoints, rank panic, a live stalled rank and leader death during idle. Require bounded termination, explicit failure for pending requests and release of both GPUs.
- Send deterministic sequence-stamped payloads at slot capacity minus one, capacity and capacity plus one. Alternate fallback and mapped frames under skew. Force unequal pick lengths across the threshold to test the [local route decision](../crates/saber-cli/src/flashnext/worker.rs). Normal picks expect equal widths. Require exact bytes and order or prompt session failure on disagreement.
- Kill the follower after receipt, after submission and before verified completion. Check the success boundary for each command class. Test malformed lengths and mid-frame EOF under a memory limit.
- Compare identical seeded workloads on single process, TCP and S6. Separate idle wakeup, steady decode and mixed prefill. Record per-operation bytes, allocations, peer-ready delay, transport latency p50/p99/p99.9, CPU time, tokens/s and first-token latency. Use per-rank counters and sampled traces off the hot path.
- On dual GPUs compare raw slab bytes against synchronized reference transfers over repeated slot reuse, varying row counts, asymmetric delays and overlapping compute. Check timeout counters and deterministic output equality. Require zero missing, duplicate, stale or torn frames before accepting a throughput gain.

Host verification ran 126 saber-exec and 59 saber-hip library tests successfully with Cargo offline. The environment lacked /dev/kfd. GPU behavior, crash injection and performance percentiles remain unverified.
