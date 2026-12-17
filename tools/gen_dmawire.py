#!/usr/bin/env python3
"""DMA-WIRE: derive the DMA wire's Inkling consumer kernels (`hip/ink_dw.hip`) from their parents' source.

The wire (saber_hip::DmaWire) moves the bf16 own partial to the peer on the SDMA engines in row slabs;
the c16 law of the shipped reduce (`ink_xw55_c16`, hip/ink_xw55.hip MODE 3) is
    out = f32(bf16(own)) + f32(bf16(peer))        (xw_bf16: round to nearest even, NaN kept quiet)
and these kernels keep it byte for byte:

  ink_dw_round   own f32 rows [r0, r1) -> bf16 (xw55's `xw_bf16`, the same function).
  ink_dw_fold    the fold alone: out = f32(own16) + f32(peer16) (xw55's fold expression, own first) --
                 the oracle's reduced rows and a stand-alone consumer.
  ink_dw_sconv   `ink_sconv_resid` (hip/ink_loop.hip) over rows [r0, r1) of the full chunk with every
                 x read replaced by the fold of (own16, peer16) at that row: the slab-aware c16 consumer.
                 Rows < 0 read the conv state as the parent does; slab 1 reads slab 0's last 3 rows from
                 the window (landed: its flag was waited first). st_out is passed on the LAST slab only.

Coherence (DMA-WIRE2): the wire PULLS (saber_hip::DmaWire): every slot byte a consumer reads was written by
its own card's SDMA engine -- into memory, BEHIND the GFX L2, which may still hold the slot's lines from its
use two calls back. The slab consumer waits the slab's flag itself: wave 0 of every workgroup spins at
system scope and takes a SYSTEM-scope acquire (global_inv scope:SCOPE_SYS, a cache-wide drop), then every
thread an agent-scope one. Agent scope alone read stale slot rows (hold r14: c300 / c1023 every row moved;
r13 had passed -- a race); a system-scope fence in EVERY wave plus a system release in the round cost the
served prefill 9 % (holds r11 / r12). The round's rows reach the copy engine through the CP-written ready
word behind the round (DMA-WIRE's pushed form measured byte-equal 2,048-row chunks the same way).

The parents are read from the repo; `--check` = the committed file == this derivation (a change to
`xw_bf16`, xw55's fold expression, `bf2f` or `ink_sconv_resid` fails it: re-derive and re-run the oracle
tools/capture/dmawire/dw_probe.py). Its own translation unit.
  tools/gen_dmawire.py [--check]
"""
import os
import re
import sys

HIP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "crates", "saber-kernels", "hip")
OUT = os.path.join(HIP, "ink_dw.hip")


def rd(n):
    return open(os.path.join(HIP, n)).read()


def func(src, head):
    """The text of the function whose definition starts with `head` (through its closing brace)."""
    i = src.index(head)
    j = src.index("{", i)
    d = 0
    for k in range(j, len(src)):
        if src[k] == "{":
            d += 1
        elif src[k] == "}":
            d -= 1
            if d == 0:
                return src[i:k + 1]
    raise SystemExit(f"unbalanced {head}")


# DMA-WIRE2: the fold's acquire (agent scope, see the docstring)
ACQ = '''
  // DMA-WIRE2: the slab landed (flag waited by the stream) -- acquire before reading it
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");'''

# DMA-WIRE2: the slab consumer also waits its slab's flag ITSELF (system-scope spin by wave 0, then every
# thread acquires at agent scope) -- a second wait behind the stream's hipStreamWaitValue32, one load a slab
SPIN = '''
  // DMA-WIRE2: wait this slab's flag (written by our copy stream after the slab's pull), wave 0 acquires
  // at system scope, then every thread at agent scope
  if (flag) {
    if (__builtin_amdgcn_readfirstlane(threadIdx.x >> 5) == 0) {
      while ((int)(__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) - fs) < 0)
        __builtin_amdgcn_s_sleep(2);
      // the slot's lines from its previous use sit in L2 (our copy engine wrote memory behind it):
      // ONE wave a workgroup drops them (system scope; a cache-wide op)
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    }
    __syncthreads();
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");'''

# DMA-WIRE2: the receive slot's ack from the LAST workgroup of the call's last slab consumer (every thread's
# reads of the slot are done at its barrier; C % 256 == 0 so no thread returned early) -- the stream's
# CP-written ack did not order the copy engine's next pull behind the consumer's reads (hold r17 d300:
# 6 / 35 rows moved after every L2 fix)
TICKET = '''  // DMA-WIRE2: the last workgroup out acks the receive slot (system scope: the copy stream's CP reads it)
  if (ack) {
    __syncthreads();
    if (threadIdx.x == 0) {
      const unsigned n = gridDim.x * gridDim.y;
      if (__hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == n - 1) {
        __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(ack, as, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
      }
    }
  }
'''


def derive():
    xw = rd("ink_xw55.hip")
    loop = rd("ink_loop.hip")
    bf16 = func(xw, "__device__ __forceinline__ unsigned xw_bf16(unsigned u)")
    bf2f = func(loop, "__device__ __forceinline__ float bf2f(unsigned short u)")
    # xw55's fold expression (the add's operand order: own first)
    fold_expr = "v[k] = __uint_as_float(a) + __uint_as_float(c);"
    assert fold_expr in xw, "xw55's fold expression moved: re-derive"
    sc = func(loop, 'extern "C" __global__ __launch_bounds__(256) void ink_sconv_resid(')
    body = sc[sc.index("{"):]
    body = "{" + SPIN + body[1:]
    reps = [
        ("const int t0 = blockIdx.y * 64, t1 = min(T, t0 + 64);",
         "const int t0 = r0 + blockIdx.y * 64, t1 = min(T, t0 + 64);"),
        ("const float v = s >= 0 ? x[(long)s * ld_x + c] : st_in[(long)(3 + s) * C + c];",
         "const float v = s >= 0 ? dw_x(own, peer, (long)s * ld_x + c) : st_in[(long)(3 + s) * C + c];"),
        ("float y = (acc + x[(long)t * ld_x + c]) / 2.2360679774997898f;",
         "float y = (acc + dw_x(own, peer, (long)t * ld_x + c)) / 2.2360679774997898f;"),
        ("st_out[(long)j * C + c] = s >= 0 ? x[(long)s * ld_x + c] : st_in[(long)(3 + s) * C + c];",
         "st_out[(long)j * C + c] = s >= 0 ? dw_x(own, peer, (long)s * ld_x + c) : st_in[(long)(3 + s) * C + c];"),
    ]
    for a, b in reps:
        assert body.count(a) == 1, f"ink_sconv_resid moved: {a}"
        body = body.replace(a, b)
    assert not re.search(r"\bx\[", body), "an x read the twin did not fold"
    assert body.rstrip().endswith("}")
    body = body.rstrip()[:-1] + TICKET + "}"
    return f"""// GENERATED by tools/gen_dmawire.py from hip/ink_xw55.hip (xw_bf16, the c16 fold) and hip/ink_loop.hip
// (bf2f, ink_sconv_resid). Do not edit: re-derive (`--check` in CI-adjacent gates). Saber's own.
//
// DMA-WIRE (docs/INKLING2.md DMA-WIRE): the consumer kernels of the engine's DMA wire (saber_hip::DmaWire)
// for Inkling's TP2 prefill reduces. The own partial is rounded to bf16 (ink_dw_round), the SDMA engines
// carry it to the peer in row slabs, and the consumer folds f32(bf16(own)) + f32(bf16(peer)) in the same
// order as ink_xw55_c16 -- every reduced value byte-equal to the shipped wire's.
#include <hip/hip_runtime.h>

{bf16}

{bf2f}

// the reduced value of element i: xw55 MODE 3's fold (own first)
__device__ __forceinline__ float dw_x(const unsigned short* __restrict__ own,
                                      const unsigned short* __restrict__ peer, long i) {{
  const unsigned a = (unsigned)own[i] << 16, c = (unsigned)peer[i] << 16;
  return __uint_as_float(a) + __uint_as_float(c);
}}

// own f32 [n] (n = rows x cols of a contiguous slab, n % 8 == 0, 16-byte aligned) -> bf16
// pulled / ps: the send slot's pulled word and the value the peer's last pull of this slot wrote (null: free)
extern "C" __global__ __launch_bounds__(256) void ink_dw_round(const float* __restrict__ x,
                                                               unsigned short* __restrict__ y, long n,
                                                               unsigned* pulled, unsigned ps) {{
  // DMA-WIRE2: the peer's copy engine pulled this send slot's previous call before we overwrite it
  if (pulled) {{
    if (__builtin_amdgcn_readfirstlane(threadIdx.x >> 5) == 0) {{
      while ((int)(__hip_atomic_load(pulled, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) - ps) < 0)
        __builtin_amdgcn_s_sleep(2);
    }}
    __syncthreads();
  }}
  for (long i = ((long)blockIdx.x * 256 + threadIdx.x) * 8; i < n; i += (long)gridDim.x * 256 * 8) {{
    const uint4 a = *(const uint4*)&x[i];
    const uint4 b = *(const uint4*)&x[i + 4];
    const unsigned u[8] = {{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}};
    unsigned p[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) p[k] = xw_bf16(u[2 * k]) | (xw_bf16(u[2 * k + 1]) << 16);
    *(uint4*)&y[i] = make_uint4(p[0], p[1], p[2], p[3]);
  }}
}}

// DMA-WIRE2: one wave, launched behind a slab's round: write the round's rows back past L2 (system-scope
// release, a cache-wide op) before the CP-written ready word lets the peer's copy engine read them
extern "C" __global__ __launch_bounds__(32) void ink_dw_wb() {{
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
}}

// out f32 [n] = f32(own16) + f32(peer16)   (n % 8 == 0, 16-byte aligned)
extern "C" __global__ __launch_bounds__(256) void ink_dw_fold(const unsigned short* __restrict__ own,
                                                              const unsigned short* __restrict__ peer,
                                                              float* __restrict__ out, long n) {{{ACQ}
  for (long i = ((long)blockIdx.x * 256 + threadIdx.x) * 8; i < n; i += (long)gridDim.x * 256 * 8) {{
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = dw_x(own, peer, i + k);
    *(float4*)&out[i] = make_float4(v[0], v[1], v[2], v[3]);
    *(float4*)&out[i + 4] = make_float4(v[4], v[5], v[6], v[7]);
  }}
}}

// ink_sconv_resid over rows [r0, T) of the chunk (grid.y = ceil((T - r0) / 64)), x = the fold of
// (own, peer) (both [rows, ld_x] bf16 at the chunk's row 0: own = this rank's rounded partial, peer = the
// wire slot)
extern "C" __global__ __launch_bounds__(256) void ink_dw_sconv(
    const unsigned short* __restrict__ own, const unsigned short* __restrict__ peer, int ld_x,
    const unsigned short* __restrict__ w,   // [C, 4]
    const float* __restrict__ st_in,   // [3, C], oldest first
    float* __restrict__ st_out,        // [3, C] (may be null; the LAST slab only)
    const float* __restrict__ resid, int ld_r,   // may be null
    float* __restrict__ o, int ld_o, int r0, int T, int C,
    unsigned* flag /* the slab's flag word (null: landed already) */, unsigned fs /* its value */,
    unsigned* ctr /* the ack ticket */, unsigned* ack /* the ack word (null: no ack) */, unsigned as) {body}
"""


def main():
    text = derive()
    if "--check" in sys.argv:
        cur = open(OUT).read() if os.path.exists(OUT) else ""
        if cur != text:
            print("ink_dw.hip is STALE: run tools/gen_dmawire.py")
            sys.exit(1)
        print("ink_dw.hip == the derivation")
        return
    open(OUT, "w").write(text)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
