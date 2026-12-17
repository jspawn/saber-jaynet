#!/usr/bin/env python3
"""TQD-B: the BUILDER-FREE checker of a `tqd4` routed tier (tag 4; docs/QWEN4-35B.md §8.tqdb). Numpy only, CPU.
Shares no code with the quantizer (tools/capture/tqdq/tqd.py) or the packer (tools/capture/tqdb/tqdpack.py): the
header / record geometry is derived HERE from (H, I/2), the decode is TQD-P's spec-vector-checked host reference
(tools/capture/tqdp/tqdref.py, selftest run first), the rotations are written here from the spec's §7 text.

Rules (a failure raises Fail naming the rule; T = the tqd4 tier):
  T.H  header: magic, v2, tag 4, rank == split index == its directory, layers, experts 256 from id 0, (hidden,
       inter) == (H, I/2), stride / payload / sub-records == the layout derived here, table at 4096, file length
  T.T  table: sha256(table) == the header's; with --rehash every record's sha256 over its stride (the pad zero)
  T.R  records (every record, or --every N): meta == (layer, expert, rank, 0x3DF62ACF); every s_row finite and
       non-zero; the pad bytes zero; down.s_row and the signs part byte-equal across the two ranks; the signs == the
       documented seed law (tqd4/routed-plan.json `seed_law`, re-derived here); experts.tqs == its json sha256 and
       equal across ranks, == the seed law
  T.N  numerics on --numerics-layers: both ranks' halves re-assembled to the whole expert, decoded (tqdref), the
       value law w~ = (q - c) unit s_row, R_out^-1 / R_in^-1 by the stored signs -> original basis; per-expert
       relative Frobenius error vs the checkpoint's bf16 gate_up / down under the bar (default 0.2), and the
       layer's median inside [0.02, 0.15] (t4s1's measured band: TQD-Q weight err 0.0068 = rel ~0.08)
  python3 tools/pack/tqd4check.py --tier DIR [--ckpt CK] [--numerics-layers 0,39] [--every 1] [--rehash]
      [--controls SCRATCH]
Controls (forged views in SCRATCH; never a write to a tier inode): a flipped stream byte (T.T with --rehash), expert
1's gate_up streams in expert 0's record (T.N), the ranks swapped (T.H), a flipped down sign bit in rank 0's record (T.R), the tqs of another layer (T.R).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tools", "capture", "tqdp"))
import tqdref  # noqa: E402

H, I, E = 2048, 512, 256
IH = I // 2
UNIT = 0x3DF62ACF
C256 = 7296


class Fail(Exception):
    pass


def need(c, msg):
    if not c:
        raise Fail(msg)


def layout(hidden, inter):
    """derived here from the §8.tqdb table (not imported from the packer)."""
    names = [("gate_up.streams", (2 * inter // 16) * (hidden // 16) * 128), ("gate_up.s_row", 2 * inter * 2),
             ("meta", 16), ("down.streams", (hidden // 16) * (inter // 16) * 128), ("down.s_row", hidden * 2),
             ("signs", 4 * inter // 8 + hidden // 8 + 2 * inter // 8)]
    sub, off = [], 0
    for _, ln in names:
        sub.append((off, ln))
        off = (off + ln + 255) // 256 * 256
    payload = sub[-1][0] + sub[-1][1]
    return sub, payload, (payload + 4095) // 4096 * 4096


def seed_signs(seed, n):
    g = np.random.default_rng(seed)
    return np.where(g.random(n) < 0.5, -1.0, 1.0)


def law_signs(L, k, n, e=None):
    return seed_signs(1_000_003 * L + 17 * k + (0 if e is None else 7_919 * (e + 1)), n)


def bits_of(sig):
    b = (np.asarray(sig) < 0).astype(np.uint64).reshape(-1, 32)
    return (b << np.arange(32, dtype=np.uint64)).sum(-1).astype("<u4")


def signs_from_bits(words, n):
    w = np.asarray(words, np.uint32)
    b = (w[:, None] >> np.arange(32, dtype=np.uint32)) & 1
    return np.where(b.reshape(-1)[:n] == 1, -1.0, 1.0)


def had(x, b, axis):
    """the spec's §7.1 H_b (Sylvester, orthonormal) on consecutive blocks of `b` along `axis` (float64)."""
    x = np.moveaxis(np.asarray(x, np.float64), axis, -1)
    s = x.shape
    y = x.reshape(-1, s[-1] // b, b)
    h = 1
    while h < b:
        y = y.reshape(-1, s[-1] // b, b // (2 * h), 2, h)
        y = np.concatenate([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], -1)
        h *= 2
    return np.moveaxis(y.reshape(s) / np.sqrt(b), -1, axis)


class Tier:
    def __init__(self, d):
        self.d = d
        self.f, self.h = {}, {}
        for r in (0, 1):
            p = os.path.join(d, f"rank{r}", "experts.tqd4.xtier")
            self.f[r] = open(p, "rb")
            self.h[r] = self.f[r].read(4096)

    def hdr(self, r):
        b = self.h[r]
        u32 = lambda o: struct.unpack_from("<I", b, o)[0]  # noqa: E731
        u64 = lambda o: struct.unpack_from("<Q", b, o)[0]  # noqa: E731
        return b, u32, u64

    def rec(self, r, L, e):
        _, _, u64 = self.hdr(r)
        st = u64(32)
        self.f[r].seek(u64(168) + (L * E + e) * st)
        return np.frombuffer(self.f[r].read(st), np.uint8)


def check_header(t, NL):
    sub, payload, stride = layout(H, IH)
    out = {}
    for r in (0, 1):
        b, u32, u64 = t.hdr(r)
        need(b[:8] == b"SBRXPRT1" and u32(8) == 2 and u32(12) == 4096 and u32(256) == 4, f"T.H rank{r} magic / v2 / tag 4")
        need((u32(16), u32(252), u32(248)) == (r, r, 2), f"T.H rank{r} rank / split ({u32(16)}, {u32(252)}, {u32(248)})")
        need((u32(20), u32(24), u32(28), u32(144), u32(148)) == (NL, 0, E, H, IH), f"T.H rank{r} layers / experts / dims")
        need((u64(32), u64(40)) == (stride, payload), f"T.H rank{r} stride / payload {u64(32)} / {u64(40)}")
        need([(u64(48 + 16 * i), u64(56 + 16 * i)) for i in range(6)] == sub, f"T.H rank{r} sub-records")
        recs = NL * E
        doff = (4096 + recs * 32 + 4095) // 4096 * 4096
        need((u64(152), u64(160), u64(168), u64(176)) == (4096, recs * 32, doff, doff + recs * stride), f"T.H rank{r} table / data")
        need(os.fstat(t.f[r].fileno()).st_size == u64(176), f"T.H rank{r} file length")
        out[r] = {"stride": stride, "pages": stride // 4096}
    return out


def check_table(t, NL, rehash):
    for r in (0, 1):
        b, _, u64 = t.hdr(r)
        t.f[r].seek(4096)
        tab = t.f[r].read(NL * E * 32)
        need(hashlib.sha256(tab).digest() == b[184:216], f"T.T rank{r} table sha256")
        if rehash:
            for i in range(NL * E):
                rec = t.rec(r, i // E, i % E)
                need(hashlib.sha256(rec.tobytes()).digest() == tab[32 * i: 32 * i + 32], f"T.T rank{r} record {i} sha256")
    return {"rehash": bool(rehash)}


def check_records(t, NL, every):
    sub, payload, stride = layout(H, IH)
    tqs = {}
    for r in (0, 1):
        d = os.path.join(t.d, f"rank{r}")
        tb = open(os.path.join(d, "experts.tqs"), "rb").read()
        tj = json.load(open(os.path.join(d, "experts.tqs.json")))
        need(hashlib.sha256(tb).hexdigest() == tj["sha256"] and len(tb) == NL * H // 8, f"T.R rank{r} experts.tqs sha256 / size")
        tqs[r] = np.frombuffer(tb, "<u4").reshape(NL, H // 32)
    need((tqs[0] == tqs[1]).all(), "T.R experts.tqs differs across ranks")
    n = 0
    for L in range(NL):
        need((tqs[0][L] == bits_of(law_signs(L, 1, H))).all(), f"T.R L{L} experts.tqs != the seed law (gu_in)")
        want_sig = np.concatenate([bits_of(law_signs(L, 2, 2 * I)), bits_of(law_signs(L, 3, H))])
        for e in range(0, E, every):
            recs = [t.rec(r, L, e) for r in (0, 1)]
            for r, rec in enumerate(recs):
                need(struct.unpack_from("<4I", rec.tobytes(), sub[2][0]) == (L, e, r, UNIT), f"T.R rank{r} L{L} e{e} meta")
                for k in (1, 4):
                    s = rec[sub[k][0]: sub[k][0] + sub[k][1]].view("<f2").astype(np.float32)
                    need(np.isfinite(s).all() and (s != 0).all(), f"T.R rank{r} L{L} e{e} s_row {k}")
                mask = np.ones(stride, bool)
                for o, ln in sub:
                    mask[o:o + ln] = False
                need(not rec[mask].any(), f"T.R rank{r} L{L} e{e} pad bytes")
            for k in (4, 5):
                a, b = (x[sub[k][0]: sub[k][0] + sub[k][1]] for x in recs)
                need((a == b).all(), f"T.R L{L} e{e} {'down.s_row' if k == 4 else 'signs'} differ across ranks")
            sig = recs[0][sub[5][0]: sub[5][0] + sub[5][1]].view("<u4")
            want = np.concatenate([want_sig, bits_of(law_signs(L, 4, I, e))])
            need((sig == want).all(), f"T.R L{L} e{e} signs != the seed law")
            n += 1
    return {"records_checked": n * 2, "every": every}


def whole_expert(t, L, e):
    """-> (gate_up W~ q [2I, H] u8, s [2I], down q [H, I], s [H], signs) assembled from both ranks' halves."""
    sub, _, _ = layout(H, IH)
    gq = np.zeros((2 * I, H), np.int64)
    gs = np.zeros(2 * I, np.float32)
    dq = np.zeros((H, I), np.int64)
    for r in (0, 1):
        rec = t.rec(r, L, e)
        part = lambda k: rec[sub[k][0]: sub[k][0] + sub[k][1]]  # noqa: E731
        q = tqdref.decode("t4", part(0).view("<u4").reshape(-1, 32))  # tiles row-major [2 IH / 16, H / 16]
        q = q.reshape(2 * IH // 16, H // 16, 16, 16).transpose(0, 2, 1, 3).reshape(2 * IH, H)
        rows = np.r_[IH * r: IH * (r + 1), I + IH * r: I + IH * (r + 1)]
        gq[rows] = q
        gs[rows] = part(1).view("<f2").astype(np.float32)
        q = tqdref.decode("t4", part(3).view("<u4").reshape(-1, 32))
        dq[:, IH * r: IH * (r + 1)] = q.reshape(H // 16, IH // 16, 16, 16).transpose(0, 2, 1, 3).reshape(H, IH)
        ds = part(4).view("<f2").astype(np.float32)
        sig = part(5).view("<u4")
    return gq, gs, dq, ds, sig


def deq(q, s):
    """§6.7 left to right in fp32."""
    c = np.float32(C256 / 256)
    unit = np.frombuffer(struct.pack("<I", UNIT), "<f4")[0]
    return ((q.astype(np.float32) - c) * unit) * s[:, None]


def original(wt, sig_out, bo, sig_in, bi):
    """W = diag(s_out) had_out W~ had_in diag(s_in) (§7.2, float64)."""
    w = sig_out[:, None] * had(wt, bo, 0)
    return had(w, bi, 1) * sig_in[None, :]


def check_numerics(t, ck, layers, bar, estep=1):
    sys.path.insert(0, HERE)
    from check_qw4_pack import bf16_f32  # noqa: E402  (the checker's own bf16 widening)
    res = {}
    tqs = np.frombuffer(open(os.path.join(t.d, "rank0", "experts.tqs"), "rb").read(), "<u4").reshape(-1, H // 32)
    for L in layers:
        P = f"model.language_model.layers.{L}.mlp.experts."
        GU, _ = ck.arr(P + "gate_up_proj")
        DN, _ = ck.arr(P + "down_proj")
        sg_in = signs_from_bits(tqs[L], H)
        eg, ed = [], []
        for e in range(0, E, estep):
            gq, gs, dq, ds, sig = whole_expert(t, L, e)
            s_go = signs_from_bits(sig[:2 * I // 32], 2 * I)
            s_do = signs_from_bits(sig[2 * I // 32: 2 * I // 32 + H // 32], H)
            s_di = signs_from_bits(sig[2 * I // 32 + H // 32:], I)
            Wg = original(deq(gq, gs), s_go, 128, sg_in, H)
            Wd = original(deq(dq, ds), s_do, 128, s_di, 256)
            rg, rd = (bf16_f32(np.asarray(x[e])).astype(np.float64) for x in (GU, DN))
            eg.append(np.linalg.norm(Wg - rg) / np.linalg.norm(rg))
            ed.append(np.linalg.norm(Wd - rd) / np.linalg.norm(rd))
            need(eg[-1] < bar and ed[-1] < bar, f"T.N L{L} e{e}: rel gate_up {eg[-1]:.3f} / down {ed[-1]:.3f} over {bar}")
        eg, ed = np.array(eg), np.array(ed)
        mg, md = float(np.median(eg)), float(np.median(ed))
        need(eg.max() < bar and ed.max() < bar, f"T.N L{L}: worst rel gate_up {eg.max():.3f} (e{eg.argmax()}) / down "
             f"{ed.max():.3f} (e{ed.argmax()}) over {bar}")
        need(0.02 < mg < 0.15 and 0.02 < md < 0.15, f"T.N L{L}: median rel {mg:.3f} / {md:.3f} outside [0.02, 0.15]")
        res[L] = {"gate_up": [round(mg, 4), round(float(eg.max()), 4)], "down": [round(md, 4), round(float(ed.max()), 4)]}
        print(f"T.N L{L} median / worst rel: gate_up {res[L]['gate_up']} down {res[L]['down']}", flush=True)
    return res


def check_tier(d, ckpt=None, layers=(), every=1, rehash=False, bar=0.2, estep=1):
    need(tqdref.selftest(), "T tqdref self-test (the spec vectors)")
    t = Tier(d)
    NL = struct.unpack_from("<I", t.h[0], 20)[0]
    out = {"H": check_header(t, NL), "T": check_table(t, NL, rehash), "R": check_records(t, NL, every)}
    if layers:
        sys.path.insert(0, HERE)
        from check_qw4_pack import Ckpt  # noqa: E402
        out["N"] = check_numerics(t, Ckpt(ckpt), layers, bar, estep)
    return out


def controls(d, scratch, ckpt, layers):
    res = {}
    d = os.path.abspath(d)

    def view(name):
        v = os.path.join(scratch, name)
        subprocess.run(["rm", "-rf", v], check=True)
        for r in (0, 1):
            os.makedirs(os.path.join(v, f"rank{r}"))
            for f in os.listdir(os.path.join(d, f"rank{r}")):
                os.symlink(os.path.join(d, f"rank{r}", f), os.path.join(v, f"rank{r}", f))
        return v

    def copy(v, rel):
        dst = os.path.join(v, rel)
        os.unlink(dst)
        subprocess.run(["cp", "--reflink=auto", os.path.join(d, rel), dst], check=True)
        return dst

    def flip(path, off, mask):
        with open(path, "r+b") as f:
            f.seek(off)
            x = f.read(1)
            f.seek(off)
            f.write(bytes([x[0] ^ mask]))

    def expect(name, rule, v, **kw):
        try:
            check_tier(v, ckpt, **kw)
            res[name] = "ESCAPED"
        except Fail as e:
            res[name] = ("FIRED " if str(e).startswith(rule) else "WRONG-RULE ") + str(e)[:160]
        print("control", name, res[name], flush=True)

    sub, _, stride = layout(H, IH)
    hb = open(os.path.join(d, "rank0", "experts.tqd4.xtier"), "rb").read(4096)
    doff = struct.unpack_from("<Q", hb, 168)[0]
    L0 = layers[0] if layers else 0
    v = view("c1_flip")
    flip(copy(v, "rank0/experts.tqd4.xtier"), doff + L0 * E * stride + 4096 + 3, 0x40)
    expect("flipped_stream_byte_rehash", "T.T", v, rehash=True, every=E)
    v = view("c1b_swap")  # expert 1's gate_up streams in expert 0's record (both ranks, table untouched): T.N's law
    for r in (0, 1):
        p = copy(v, f"rank{r}/experts.tqd4.xtier")
        with open(p, "r+b") as f:
            f.seek(doff + (L0 * E + 1) * stride)
            g1 = f.read(sub[0][1])
            f.seek(doff + L0 * E * stride)
            f.write(g1)
    expect("another_experts_streams_numerics", "T.N", v, layers=[L0], every=E, estep=E)
    v = view("c2_rank")
    os.rename(os.path.join(v, "rank0"), os.path.join(v, "tmp"))
    os.rename(os.path.join(v, "rank1"), os.path.join(v, "rank0"))
    os.rename(os.path.join(v, "tmp"), os.path.join(v, "rank1"))
    expect("ranks_swapped", "T.H", v)
    v = view("c3_sign")  # the same forged bit in BOTH ranks (cross-rank equality holds): only the seed law sees it
    for r in (0, 1):
        flip(copy(v, f"rank{r}/experts.tqd4.xtier"), doff + L0 * E * stride + sub[5][0] + 200, 0x01)
    expect("down_sign_bit", "T.R", v, every=E)
    v = view("c4_tqs")  # both ranks, a consistent forged sha: only the law can catch it
    for r in (0, 1):
        p = copy(v, f"rank{r}/experts.tqs")
        b = bytearray(open(p, "rb").read())
        if len(b) // (H // 8) > 1:
            b[:H // 8] = b[H // 8: 2 * (H // 8)]
        else:
            b[0] ^= 1
        open(p, "wb").write(bytes(b))
        tj = json.load(open(os.path.join(d, f"rank{r}", "experts.tqs.json")))
        tj["sha256"] = hashlib.sha256(bytes(b)).hexdigest()
        os.unlink(os.path.join(v, f"rank{r}", "experts.tqs.json"))
        json.dump(tj, open(os.path.join(v, f"rank{r}", "experts.tqs.json"), "w"))
    expect("tqs_of_another_layer", "T.R", v, every=E)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", required=True, help="a tier dir or a pack (rank<r>/experts.tqd4.xtier)")
    ap.add_argument("--ckpt", default="/mnt/nvme/models/Qwen4-35B-A3B")
    ap.add_argument("--numerics-layers", default="")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--rehash", action="store_true")
    ap.add_argument("--bar", type=float, default=0.2)
    ap.add_argument("--numerics-estep", type=int, default=1, help="T.N on every N-th expert")
    ap.add_argument("--controls", metavar="SCRATCH")
    ap.add_argument("--json")
    a = ap.parse_args()
    layers = [int(x) for x in a.numerics_layers.split(",") if x]
    res = {}
    try:
        res["tier"] = check_tier(a.tier, a.ckpt, layers, a.every, a.rehash, a.bar, a.numerics_estep)
    except Fail as e:
        print("TQD4 CHECK FAIL:", e, flush=True)
        return 1
    ok = True
    if a.controls:
        res["controls"] = controls(a.tier, a.controls, a.ckpt, layers)
        ok = all(v.startswith("FIRED") for v in res["controls"].values())
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=str)
    print("TQD4 CHECK " + ("PASS" if ok else "FAIL (a control did not fire)"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
