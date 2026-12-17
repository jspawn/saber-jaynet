#!/usr/bin/env python3
"""FITQ-I1 checker (host, numpy): every tp2 HALF record the importer gathers decodes == the WHOLE record's half.

Reference = FITQ's own decoder (Morrowmake's reader2 `fitq_codec`, Apache-2.0, imported by path from its clone
`--reader2 DIR`, run in a podman container) on the WHOLE record from the .fitq file. Ours = Saber's spec decoder
(`tqdspec.py`) on the HALF record: `fitq_import.gather` (or, for layers present in `--tier`, the bytes read back
from the written tier, checked == the gather first). Comparison: the rotated-space fp32 weights (spec 6.7), BIT for
bit -- gate_up: half rows [256 r, +256) + [512 + 256 r, +256) of the whole [1024, 2048]; down: columns
[256 r, +256) of the whole [2048, 512] with the whole row scale. Signs: the half's sign sub-record == the whole
expert's gate_up out_signs + down out_signs + down sign_in bytes; the tier's `experts.tqs` == the layer's group.

  fitq_import_check.py FITQ --reader2 DIR [--layers 0-39] [--tier DIR] [--jobs 8] [--controls] [--out JSON]

Controls (each MUST fail; `--controls`, on layers 0 / 20 / 39): ranks swapped (rank 1's half vs rank 0's rows), a
flipped stream byte in a gathered half, the half decoded as a neighbouring code, a forged down rot_in 512 (the
importer must refuse it BY NAME), a flipped tier byte (the record's table sha256 must mismatch).
Prints `FITQI CHECK PASS` only when every record passes and every control fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitq_import as FI  # noqa: E402

S = FI.S
H, I, IH, E = FI.H, FI.I, FI.IH, FI.E
CODE_OF = {v: k for k, v in FI.CODE_IDX.items()}
G = {}


def init(fitq, reader2, tier):
    sys.path.insert(0, reader2)
    import fitq_codec  # noqa: F401  (FITQ's reference decoder)
    G["fc"] = fitq_codec
    G["rd"], _ = FI.open_file(fitq, True)
    G["tier"] = tier


def ref_whole(nm):
    """FITQ reader2's rotated fp32 W~ of the whole record."""
    fc, rd = G["fc"], G["rd"]
    r = rd.hdr["tensors"][nm]
    ct = fc.CODE_TYPES[r["code"]]
    N, K = r["shape"]
    q = fc.decode_rings(np.frombuffer(rd.part(nm, "streams"), "<u4").reshape(-1, ct.W), 256, ct)
    srow = fc.f16_bits_to_f32(np.frombuffer(rd.part(nm, "s_row"), "<u2"))
    return fc.q_to_weight(fc.tiles_to_matrix(q, N, K), ct, r["unit"], srow)


def ours_half(parts, which, code=None):
    """Saber's decode (tqdspec) of a half record's gate_up ('g') or down ('d')."""
    m = struct.unpack("<8I", parts["meta"])
    ci, ui = (m[3] & 0xFF, 4) if which == "g" else ((m[3] >> 8) & 0xFF, 5)
    cd = code or CODE_OF[ci]
    unit = struct.unpack("<f", struct.pack("<I", m[ui]))[0]
    W = S.CODES[cd]["W"]
    st = parts["gate_up.streams" if which == "g" else "down.streams"]
    sr = parts["gate_up.s_row" if which == "g" else "down.s_row"]
    N, K = (2 * IH, H) if which == "g" else (H, IH)
    words = np.frombuffer(st, "<u4")[: (N // 16) * (K // 16) * W].reshape(-1, W)
    q = S.decode_ring(cd, words)
    return S.values_f32(S.tiles_to_matrix(q, N, K), cd, unit, np.frombuffer(sr, "<f2"))


def half_rows(Wg, r):
    return np.concatenate([Wg[IH * r: IH * r + IH], Wg[I + IH * r: I + IH * r + IH]])


def beq(a, b):
    return a.shape == b.shape and np.array_equal(np.ascontiguousarray(a, np.float32).view(np.uint32),
                                                 np.ascontiguousarray(b, np.float32).view(np.uint32))


def tier_reader(L):
    """-> (fn(r, e) -> parts from the tier file, table check fn) or None when the tier lacks layer L."""
    t = G["tier"]
    if not t:
        return None
    hs = []
    for r in (0, 1):
        f = open(os.path.join(t, f"rank{r}", "experts.tqdmix.xtier"), "rb")
        hb = f.read(4096)
        layers, = struct.unpack_from("<I", hb, 20)
        stride, = struct.unpack_from("<Q", hb, 32)
        sub = [struct.unpack_from("<QQ", hb, 48 + 16 * i) for i in range(6)]
        toff, _, doff = struct.unpack_from("<QQQ", hb, 152)
        hs.append((f, layers, stride, sub, toff, doff))
    if L >= hs[0][1]:
        return None

    def get(r, e):
        f, _, stride, sub, toff, doff = hs[r]
        i = L * E + e
        f.seek(doff + i * stride)
        rec = f.read(stride)
        f.seek(toff + 32 * i)
        tsha = f.read(32)
        return rec, tsha, {k: rec[o: o + ln] for (o, ln), k in zip(sub, FI.SUBS)}
    return get


def check_layer(L):
    t0 = time.time()
    rd = G["rd"]
    get = tier_reader(L)
    sub, _, stride = FI.layout()
    T = rd.hdr["tensors"]
    fails, codes, ntier = [], {}, 0
    if G["tier"] and get:
        tqs = np.fromfile(os.path.join(G["tier"], "rank0", "experts.tqs"), "<u4").reshape(-1, H // 32)
        if bytes(tqs[L]) != bytes(rd.part(FI.names(L, 0)[2], "bits")):
            fails.append(f"L{L}: experts.tqs != the layer's input group")
    for e in range(E):
        ng, nd, _ = FI.names(L, e)
        Wg, Wd = ref_whole(ng), ref_whole(nd)
        sig = bytes(rd.part(ng, "out_signs")) + bytes(rd.part(nd, "out_signs")) + \
            bytes(rd.part(T[nd]["sign_in"], "bits"))
        k = (T[ng]["code"], T[nd]["code"])
        codes[f"{k[0]}/{k[1]}"] = codes.get(f"{k[0]}/{k[1]}", 0) + 1
        for r in (0, 1):
            parts = FI.gather(rd, L, e, r)
            if get:
                rec, tsha, tparts = get(r, e)
                if rec != FI.record_bytes(parts, sub, stride):
                    fails.append(f"L{L} e{e} r{r}: tier record != the gather")
                if hashlib.sha256(rec).digest() != tsha:
                    fails.append(f"L{L} e{e} r{r}: tier record != its table sha256")
                parts = tparts
                ntier += 1
            if not beq(ours_half(parts, "g"), half_rows(Wg, r)):
                fails.append(f"L{L} e{e} r{r}: gate_up half != FITQ's whole[rows]")
            if not beq(ours_half(parts, "d"), Wd[:, IH * r: IH * r + IH]):
                fails.append(f"L{L} e{e} r{r}: down half != FITQ's whole[:, cols]")
            if bytes(parts["signs"][: len(sig)]) != sig:
                fails.append(f"L{L} e{e} r{r}: signs != the whole expert's")
    return {"layer": L, "experts": E, "halves": 2 * E, "from_tier": ntier, "fails": fails[:8], "nfail": len(fails),
            "codes": codes, "s": round(time.time() - t0, 1)}


def controls(L):
    """each entry: (name, failed_as_required)."""
    rd = G["rd"]
    out = []
    e = 7
    ng, nd, _ = FI.names(L, e)
    Wg, Wd = ref_whole(ng), ref_whole(nd)
    p1 = FI.gather(rd, L, e, 1)
    out.append(("ranks swapped", not beq(ours_half(p1, "g"), half_rows(Wg, 0))))
    p0 = FI.gather(rd, L, e, 0)
    fl = dict(p0)
    b = bytearray(fl["down.streams"])
    b[1000] ^= 0x10
    fl["down.streams"] = bytes(b)
    out.append(("flipped stream byte", not beq(ours_half(fl, "d"), Wd[:, :IH])))
    cd = rd.hdr["tensors"][ng]["code"]
    other = {"t3": "t3p5", "t3p5": "t4", "t4": "t5", "t5": "t4", "t6": "t5"}[cd]
    try:
        wrong = not beq(ours_half(p0, "g", code=other), half_rows(Wg, 0))
    except Exception:  # noqa: BLE001  (a word-count refusal is a failure too)
        wrong = True
    out.append((f"decoded as {other} (is {cd})", wrong))
    rec = rd.hdr["tensors"][nd]
    keep = rec["rot_in"]
    rec["rot_in"] = 512
    try:
        FI.check_cell(rd, L, e)
        out.append(("down rot_in 512 refused by name", False))
    except FI.Refuse as x:
        out.append(("down rot_in 512 refused by name", "down rot_in 512 > 256" in str(x)))
    finally:
        rec["rot_in"] = keep
    get = tier_reader(L)
    if get:
        rec_b, tsha, _ = get(0, e)
        bb = bytearray(rec_b)
        bb[500] ^= 1
        out.append(("flipped tier byte vs its table sha256", hashlib.sha256(bytes(bb)).digest() != tsha))
    return {"layer": L, "controls": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fitq")
    ap.add_argument("--reader2", required=True)
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--tier", default="")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--controls-only", action="store_true", help="skip the layer pass (re-run the controls)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    lo, _, hi = a.layers.partition("-")
    layers = list(range(int(lo), int(hi or lo) + 1))
    t0 = time.time()
    ok = True
    res = {"layers": [], "controls": []}
    with mp.get_context("fork").Pool(a.jobs, init, (a.fitq, a.reader2, a.tier)) as pool:
        for r in pool.imap(check_layer, [] if a.controls_only else layers):
            res["layers"].append(r)
            ok &= r["nfail"] == 0
            print(f"L{r['layer']:02d}: {r['halves']} halves, {r['from_tier']} from the tier, fails {r['nfail']} "
                  f"codes {r['codes']} ({r['s']} s) {r['fails'][:2]}", flush=True)
        if a.controls or a.controls_only:
            for c in pool.map(controls, [x for x in (0, 20, 39) if x in layers]):
                res["controls"].append(c)
                for name, failed in c["controls"]:
                    ok &= failed
                    print(f"control L{c['layer']} {name}: {'FAILS as required' if failed else 'DID NOT FAIL'}")
    n = sum(r["halves"] for r in res["layers"])
    res["ok"] = ok
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print(f"{n} halves over {len(layers)} layers in {time.time() - t0:.0f} s")
    print(f"FITQI CHECK {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
