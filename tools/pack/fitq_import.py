#!/usr/bin/env python3
"""FITQ-I1: import a .fitq file's routed experts into a Saber tp2 expert tier (tag 5, `TQD_MIX`; docs/FITQ-IMPORT.md).

FITQ (format, converter, reader2) is by Morrowmake, Apache-2.0 (github.com/Morrowmake/fitq); FITQ-OFFICIAL
(2026-12-07). This file is Saber's own code: it reads the container with Saber's spec reader (`tqdspec.py`, via
`fitqm/fqdec.py`'s mmap open) and re-splits each WHOLE expert record into the two tp2 HALF records by a byte gather
(the inverse of `tqdspec.py export`); nothing is decoded or re-encoded. It runs at IMPORT, never at boot.

The half record (tag 5, `record_layout_tqdmix(H, I/2)` in saber_mem::xtier; tqd4's record with the stream
sub-records sized at the WIDEST code, t6 = 48 words a 16 x 16 tile, and a 32 B meta):
  gate_up.streams  rank r's gate tile rows [16 r, 16 r + 16) then up tile rows [32 + 16 r, ..) of the whole [2I, H]
                   record's tile-row-major streams, at the record's own code (W words a tile); the rest of the
                   sub-record is zero (a hole on disk)
  gate_up.s_row    fp16 rows [256 r, +256) and [512 + 256 r, +256) (the HALF)
  meta             <8I layer, expert, rank, codes (gu idx | dn idx << 8 | 0x5D << 24), gu unit f32 bits, dn unit
                   f32 bits, gu W, dn W  (idx: t2 0, t2p5 1, t3 2, t3p5 3, t4 4, t5 5, t6 6)
  down.streams     rank r's tile columns [16 r, 16 r + 16) of every tile row of the whole [H, I] record
  down.s_row       fp16 [H], the WHOLE row's scale (the rank sum's partials share it), byte-equal in both ranks
  signs            gate_up out_signs [2I] + down out_signs [H] + down sign_in [I]: the WHOLE expert's bits (tqd4's
                   sub-record; the half a rank applies is a slice: gate_up rows as above, down sign_in [256 r, ..))
Side files (both ranks, identical): `experts.tqs` [layers][H/32] u32 = each layer's gate_up input-group signs
(`L<l>.in.mlp.experts.gate_up`, rot_in H), and `tqdmix/plan.json` (codes a cell, units, the source) whose sha256 is
the header's plan digest.

Mixed codes: the tier is fixed-stride (one stride a file: VRAM / P2P pool / RAM L2 slots hold any layer's record), so
every record is padded to the file's widest code (t6) -- the pad is never read (a body reads its record's W from
meta) and is written as a HOLE (sparse), so disk holds the real bytes.

  fitq_import.py plan   FITQ                          the per-(layer, projection) code table + the padded-slot costs
  fitq_import.py ple    FITQ OUT [--base-index J] [--fast]
                        FITQ-I4: OUT/ple_index.json = J + `sources.fitq_int8row` (the int8row n-gram table and the
                        embedding served IN PLACE from FITQ: no copy; the served records' hashes checked here)
  fitq_import.py import FITQ OUT [--layers N] [--ceiling 93] [--fast]
                        write layers 0..N-1 (default all) of both ranks; refuses above the /mnt/nvme ceiling
Refusals (by name): a down with rot_in > 256 (`FITQI refuse: ... down rot_in 512 > 256`), a gate_up rot_in != H,
rot_out != 128, a shape other than Qwen4's, an unknown code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tools", "capture", "fitqm"))
sys.path.insert(0, os.path.join(REPO, "tools", "capture", "tqdx"))
import fqdec  # noqa: E402
import tqdspec as S  # noqa: E402

MAGIC = b"SBRXPRT1"
HDR = 4096
TAG_TQDMIX = 5
H, I, E = 2048, 512, 256
IH = I // 2
CODE_IDX = {"t2": 0, "t2p5": 1, "t3": 2, "t3p5": 3, "t4": 4, "t5": 5, "t6": 6}
W_MAX = 48
CODES_TAG = 0x5D
PRE = "model.language_model.layers.{L}.mlp.experts"


class Refuse(Exception):
    pass


def need(c, msg):
    if not c:
        raise Refuse("FITQI refuse: " + msg)


def layout(hidden=H, inter=IH, wmax=W_MAX):
    """(sub, payload, stride) of a tag-5 record == saber_mem::xtier::record_layout_tqdmix."""
    lens = [(2 * inter // 16) * (hidden // 16) * wmax * 4, 2 * inter * 2, 32,
            (hidden // 16) * (inter // 16) * wmax * 4, hidden * 2,
            -(-4 * inter // 32) * 4 + -(-hidden // 32) * 4 + -(-2 * inter // 32) * 4]
    sub, off = [], 0
    for ln in lens:
        sub.append((off, ln))
        off = (off + ln + 255) // 256 * 256
    payload = sub[-1][0] + sub[-1][1]
    return sub, payload, (payload + 4095) // 4096 * 4096


def names(L, e):
    p = PRE.format(L=L)
    return f"{p}.{e}.gate_up", f"{p}.{e}.down", f"L{L}.in.mlp.experts.gate_up"


def check_cell(rd, L, e):
    """per-record 11.1 checks (tqdspec) + the importer's tp2 law; -> (gate_up rec, down rec)."""
    ng, nd, _ = names(L, e)
    T = rd.hdr["tensors"]
    need(ng in T and nd in T, f"L{L} e{e}: expert records missing")
    # the tp2 law first, on the raw header entry (before the spec's own record checks, so a single-card file is
    # refused by THIS name, not by a downstream sign-block mismatch)
    rin = T[nd].get("rot_in")
    need(isinstance(rin, int) and rin <= IH and IH % rin == 0,
         f"{nd}: down rot_in {rin} > {IH} (a tp2 rank's 256 inputs cannot take whole blocks; "
         "a single-card file -- re-convert with the converter's n-card rule)")
    g, d = rd.record(ng), rd.record(nd)
    for nm, r, shape, rin in ((ng, g, [2 * I, H], H), (nd, d, [H, I], None)):
        need(r["kind"] == "packed" and r["code"] in CODE_IDX, f"{nm}: kind {r['kind']} code {r.get('code')}")
        need(r["shape"] == shape, f"{nm}: shape {r['shape']} != {shape}")
        need(r["rot_out"] == 128, f"{nm}: rot_out {r['rot_out']} != 128")
        if rin:
            need(r["rot_in"] == rin, f"{nm}: gate_up rot_in {r['rot_in']} != {rin}")
    need(g["sign_in"] == names(L, e)[2], f"{ng}: sign_in {g['sign_in']} is not the layer's input group")
    return g, d


def gather(rd, L, e, r):
    """-> {sub name: bytes} of rank r's half record (byte gather, no decode)."""
    ng, nd, _ = names(L, e)
    g, d = check_cell(rd, L, e)
    Wg, Wd = S.CODES[g["code"]]["W"], S.CODES[d["code"]]["W"]
    gs = np.frombuffer(rd.part(ng, "streams"), "<u4").reshape(2 * I // 16, H // 16, Wg)
    gs_h = np.concatenate([gs[16 * r: 16 * r + 16], gs[32 + 16 * r: 32 + 16 * r + 16]])
    gr = np.frombuffer(rd.part(ng, "s_row"), "<u2")
    gr_h = np.concatenate([gr[IH * r: IH * r + IH], gr[I + IH * r: I + IH * r + IH]])
    ds = np.frombuffer(rd.part(nd, "streams"), "<u4").reshape(H // 16, I // 16, Wd)
    ds_h = ds[:, 16 * r: 16 * r + 16]
    sig = (bytes(rd.part(ng, "out_signs")) + bytes(rd.part(nd, "out_signs")) + bytes(rd.part(d["sign_in"], "bits")))
    meta = struct.pack("<8I", L, e, r, CODE_IDX[g["code"]] | CODE_IDX[d["code"]] << 8 | CODES_TAG << 24,
                       struct.unpack("<I", struct.pack("<f", g["unit"]))[0],
                       struct.unpack("<I", struct.pack("<f", d["unit"]))[0], Wg, Wd)
    return {"gate_up.streams": np.ascontiguousarray(gs_h).tobytes(), "gate_up.s_row": gr_h.tobytes(), "meta": meta,
            "down.streams": np.ascontiguousarray(ds_h).tobytes(), "down.s_row": bytes(rd.part(nd, "s_row")),
            "signs": sig}


SUBS = ("gate_up.streams", "gate_up.s_row", "meta", "down.streams", "down.s_row", "signs")


def record_bytes(parts, sub, stride):
    b = bytearray(stride)
    for (o, ln), k in zip(sub, SUBS):
        v = parts[k]
        need(len(v) <= ln, f"{k}: {len(v)} B > sub-record {ln}")
        b[o: o + len(v)] = v
    return bytes(b)


def header(rank, layers, stride, payload, sub, table_sha, plan_sha, file_bytes, data_off):
    hb = bytearray(HDR)
    hb[0:8] = MAGIC
    struct.pack_into("<IIIIII", hb, 8, 2, HDR, rank, layers, 0, E)
    struct.pack_into("<QQ", hb, 32, stride, payload)
    for i, (o, ln) in enumerate(sub):
        struct.pack_into("<QQ", hb, 48 + 16 * i, o, ln)
    struct.pack_into("<II", hb, 144, H, IH)
    struct.pack_into("<QQQQ", hb, 152, HDR, layers * E * 32, data_off, file_bytes)
    hb[184:216] = table_sha
    hb[216:248] = plan_sha
    struct.pack_into("<III", hb, 248, 2, rank, TAG_TQDMIX)
    return bytes(hb)


def cell_codes(rd, layers):
    T = rd.hdr["tensors"]
    out = {}
    for L in layers:
        for proj in ("gate_up", "down"):
            c = {}
            for e in range(E):
                k = T[f"{PRE.format(L=L)}.{e}.{proj}"]["code"]
                c[k] = c.get(k, 0) + 1
            out[f"L{L:02d}.{proj}"] = dict(sorted(c.items(), key=lambda kv: CODE_IDX[kv[0]]))
    return out


def costs(cells):
    """real / per-cell-max / file-max expert stream bytes (both ranks; streams only)."""
    tiles = {"gate_up": (2 * I // 16) * (H // 16), "down": (H // 16) * (I // 16)}
    real = cell = 0
    for k, c in cells.items():
        t = tiles[k.split(".")[1]]
        real += sum(n * S.CODES[cd]["W"] * 4 * t for cd, n in c.items())
        cell += E * max(S.CODES[cd]["W"] for cd in c) * 4 * t
    filemax = len(cells) // 2 * E * (tiles["gate_up"] + tiles["down"]) * W_MAX * 4
    return real, cell, filemax


def open_file(path, fast):
    p = path
    if os.path.isdir(p):
        fs = [f for f in os.listdir(p) if f.endswith(".fitq")]
        need(len(fs) == 1, f"{p}: {len(fs)} .fitq files")
        p = os.path.join(p, fs[0])
    rd = fqdec.open_fast(p) if fast else fqdec.open_reader(p)
    return rd, p


def cmd_plan(a):
    rd, p = open_file(a.fitq, True)
    nl = rd.hdr["meta"]["model"]["config"].get("text_config", {}).get("num_hidden_layers", 40) \
        if isinstance(rd.hdr["meta"].get("model"), dict) else 40
    cells = cell_codes(rd, range(nl))
    for k, c in cells.items():
        print(f"  {k:<12} " + " ".join(f"{cd}:{n}" for cd, n in c.items()))
    real, cell, fm = costs(cells)
    sub, payload, stride = layout()
    print(f"streams real {real / 2**30:.2f} GiB; padded to the cell max {cell / 2**30:.2f} GiB "
          f"(+{100 * (cell / real - 1):.1f} %); padded to the file max (t6) {fm / 2**30:.2f} GiB "
          f"(+{100 * (fm / real - 1):.1f} %)")
    print(f"tag-5 record: payload {payload} B, stride {stride} B = {stride // 4096} pages; tier a rank "
          f"{nl * E * stride / 2**30:.2f} GiB of slots")


def df_used_after(path, extra):
    st = os.statvfs(path)
    tot, free = st.f_blocks * st.f_frsize, st.f_bavail * st.f_frsize
    return 100.0 * (tot - free + extra) / tot


def cmd_import(a):
    rd, p = open_file(a.fitq, a.fast)
    nl = a.layers
    sub, payload, stride = layout()
    layers = list(range(nl))
    cells = cell_codes(rd, layers)
    real, _, _ = costs(cells)
    est = real + nl * E * 2 * (5 * 4096 + 4096 + 4096)    # + s_rows / meta / signs + 4 KiB rounding a region
    os.makedirs(a.out, exist_ok=True)
    pct = df_used_after(a.out, est)
    print(f"import {p} layers 0..{nl - 1}: ~{est / 2**30:.2f} GiB on disk; fs use after {pct:.1f} % "
          f"(ceiling {a.ceiling} %)", flush=True)
    need(pct <= a.ceiling, f"the tier would put {a.out} at {pct:.1f} % > the {a.ceiling} % ceiling")
    # every cell is checked before a byte is written (a refusal leaves no partial tier)
    for L in layers:
        for e in range(E):
            check_cell(rd, L, e)
    T = rd.hdr["tensors"]
    tqs = np.zeros((nl, H // 32), "<u4")
    for L in layers:
        gname = names(L, 0)[2]
        need(T[gname]["kind"] == "signs" and T[gname]["n"] == H and T[gname]["block"] == H, f"{gname}: not H signs")
        tqs[L] = np.frombuffer(rd.part(gname, "bits"), "<u4")
    plan = {"format": "tqdmix-plan/1", "tag": TAG_TQDMIX, "key": "TQD_MIX", "hidden": H, "inter_half": IH,
            "experts": E, "layers": nl, "split": "tp2", "w_max": W_MAX, "code_idx": CODE_IDX,
            "units": {c: float(S.f32_of_bits(S.CODES[c]["unit"])) for c in CODE_IDX},
            "file_units": sorted({(T[n]["code"], T[n]["unit"]) for L in layers for n in names(L, 0)[:2]}),
            "cells": cells, "rot": {"gate_up": {"rot_in": H, "rot_out": 128, "sign_in": "experts.tqs"},
                                    "down": {"rot_in": 256, "rot_out": 128, "sign_in": "record signs"}},
            "source": {"file": os.path.basename(p), "bytes": os.path.getsize(p),
                       "weights_sha256": rd.hdr["meta"]["weights_sha256"]},
            "credit": "FITQ by Morrowmake, Apache-2.0 (github.com/Morrowmake/fitq); see docs/FITQ-IMPORT.md"}
    pj = json.dumps(plan, indent=1, sort_keys=True).encode()
    plan_sha = hashlib.sha256(pj).digest()
    os.makedirs(os.path.join(a.out, "tqdmix"), exist_ok=True)
    open(os.path.join(a.out, "tqdmix", "plan.json"), "wb").write(pj)
    data_off = HDR + (nl * E * 32 + 4095) // 4096 * 4096
    file_bytes = data_off + nl * E * stride
    man = {"format": "tqdmix-tier/1", "members": {}, "plan_sha256": plan_sha.hex()}
    for r in (0, 1):
        d = os.path.join(a.out, f"rank{r}")
        os.makedirs(d, exist_ok=True)
        fn = os.path.join(d, "experts.tqdmix.xtier")
        table = bytearray()
        with open(fn, "wb") as f:
            f.truncate(file_bytes)
            fd = f.fileno()
            for L in layers:
                for e in range(E):
                    parts = gather(rd, L, e, r)
                    rec = record_bytes(parts, sub, stride)
                    table += hashlib.sha256(rec).digest()
                    base = data_off + (L * E + e) * stride
                    for (o, _), k in zip(sub, SUBS):       # only the real bytes: pads stay holes
                        os.pwrite(fd, parts[k], base + o)
                if r == 0 or L == nl - 1:
                    print(f"  rank {r} L{L} done", flush=True)
            os.pwrite(fd, bytes(table), HDR)
            os.pwrite(fd, header(r, nl, stride, payload, sub, hashlib.sha256(table).digest(), plan_sha,
                                 file_bytes, data_off), 0)
        open(os.path.join(d, "experts.tqs"), "wb").write(tqs.tobytes())
        man["members"][f"rank{r}/experts.tqdmix.xtier"] = {"bytes": file_bytes,
                                                           "table_sha256": hashlib.sha256(table).hexdigest()}
        man["members"][f"rank{r}/experts.tqs"] = {"bytes": tqs.nbytes, "sha256": hashlib.sha256(tqs).hexdigest()}
    for f in ("LICENSE", "NOTICE"):
        src = os.path.join(os.path.dirname(p), f)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(a.out, f"FITQ-{f}"))
    open(os.path.join(a.out, "MANIFEST.json"), "w").write(json.dumps(man, indent=1, sort_keys=True))
    du = sum(os.stat(os.path.join(a.out, f"rank{r}", "experts.tqdmix.xtier")).st_blocks * 512 for r in (0, 1))
    print(f"FITQI IMPORT DONE {a.out}: {nl} layers, stride {stride}, file {file_bytes} B a rank, "
          f"on disk {du / 2**30:.2f} GiB (sparse)")


# ------------------------------------------------------------------------------------------------ FITQ-I4: PLE / embed
PLE_T = "model.language_model.layers.{L}.ple.ple_embedding.ngram_embedding.shard_{k}.weight"
EMB_T = "model.language_model.embed_tokens.weight"


def int8row_bf16(u, scale_bits):
    """FITQ FORMAT 5.3 + the table cast: bf16 bits of fl32(fl32(scale) * fl32(u - 128)), RNE (numpy reference)."""
    sc = np.asarray(scale_bits, "<u2").view("<f2").astype(np.float32)
    v = (sc.reshape(-1, 1) * (np.asarray(u, np.uint8).astype(np.float32) - np.float32(128))).astype(np.float32)
    b = v.view("<u4").astype(np.uint64)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype("<u2")


def cmd_ple(a):
    """the int8row PLE table + embedding served IN PLACE from the .fitq: no copy; writes OUT/ple_index.json
    (the base index + `sources.fitq_int8row`) and OUT/FITQ-LICENSE. Hashes of the served records are checked here."""
    rd, path = open_file(a.fitq, True)  # header checks; the served records' sha256 below
    T, base = rd.hdr["tensors"], rd.base
    bidx = json.load(open(a.base_index))
    tb = bidx["table"]
    ck = bidx["sources"]["ckpt_bf16"]
    shards = ck["shards"]
    layer = None
    for L in range(64):
        if PLE_T.format(L=L, k=0) in T:
            layer = L
    need(layer is not None, "no int8row PLE table in the file")
    need(len(shards) == tb["shards"], "base index shards")
    out_sh = []
    rng = np.random.default_rng(4)
    worst = 0.0
    for k in range(tb["shards"]):
        nm = PLE_T.format(L=layer, k=k)
        need(nm in T, f"{nm} missing")
        r = rd.record(nm)
        need(r["kind"] == "int8row" and r["shape"] == [tb["rows_per_shard"], tb["row_dim"]], f"{nm}: {r['kind']} {r['shape']}")
        need(shards[k]["tensor"].endswith(f"shard_{k}.weight"), f"base shard {k} tensor name")
        so, sn = r["parts"]["scale"]
        uo, un = r["parts"]["u8"]
        if not a.fast:
            h = hashlib.sha256()
            for pn in sorted(r["parts"]):
                h.update(rd.part(nm, pn))
            need(h.hexdigest() == rd.hdr["meta"]["tensor_sha256"][nm], f"{nm}: tensor_sha256 mismatch")
        # the row order law: 4 rows a shard dequantize to the checkpoint's bf16 rows within the int8 step
        f = os.path.join(ck["checkpoint"], shards[k]["file"])
        rows = rng.integers(0, tb["rows_per_shard"], 4)
        with open(f, "rb") as fh:
            for lr in rows.tolist():
                fh.seek(shards[k]["offset"] + lr * tb["row_dim"] * 2)
                ref = np.frombuffer(fh.read(tb["row_dim"] * 2), "<u2").astype(np.uint32) << 16
                ref = ref.view(np.float32)
                u = np.frombuffer(rd.part(nm, "u8")[lr * tb["row_dim"]:(lr + 1) * tb["row_dim"]], np.uint8)
                sb = np.frombuffer(rd.part(nm, "scale")[2 * lr:2 * lr + 2], "<u2")
                got = (int8row_bf16(u[None, :], sb).astype(np.uint32) << 16).view(np.float32)[0]
                amax = float(np.abs(ref).max()) or 1.0
                err = float(np.abs(got - ref).max()) / amax
                worst = max(worst, err)
                need(err <= 1.0 / 127 + 1e-2, f"{nm} row {lr}: int8row vs ckpt bf16 rel err {err:.4f} (row order?)")
        out_sh.append({"shard": k, "tensor": nm, "offset": base + uo, "scale_offset": base + so, "rows": tb["rows_per_shard"],
                       "u8_bytes": un, "scale_bytes": sn, "sha256": rd.hdr["meta"]["tensor_sha256"][nm]})
    er = rd.record(EMB_T)
    need(er["kind"] == "int8row" and er["shape"][1] == 2048, f"embedding {er['kind']} {er['shape']}")
    if not a.fast:
        h = hashlib.sha256()
        for pn in sorted(er["parts"]):
            h.update(rd.part(EMB_T, pn))
        need(h.hexdigest() == rd.hdr["meta"]["tensor_sha256"][EMB_T], "embedding tensor_sha256 mismatch")
    so, _ = er["parts"]["scale"]
    uo, _ = er["parts"]["u8"]
    fpath = os.path.abspath(path)
    bidx["sources"]["fitq_int8row"] = {
        "default": False,
        "file": fpath,
        "dtype": "FITQ int8row (u8 q = u - 128, fp16 scale a row; FORMAT 5.3)",
        "row_bytes": tb["row_dim"],
        "staged_row_bytes": tb["row_dim"] * 2,
        "credit": "FITQ by Morrowmake, Apache-2.0 (github.com/Morrowmake/fitq); see FITQ-LICENSE",
        "fitq_weights_sha256": rd.hdr["meta"]["weights_sha256"],
        "read_law": "row r -> shard r // rows_per_shard, local l; u8 at offset + l * row_bytes (one O_DIRECT read of the "
                    "512-aligned span); scale = fp16 at scale_offset + 2 l (held in RAM); staged bf16(fl32(scale) * (u - 128))",
        "shards": out_sh,
        "embedding": {"file": fpath, "tensor": EMB_T, "rows": er["shape"][0], "dim": er["shape"][1],
                      "u8_offset": base + uo, "scale_offset": base + so,
                      "sha256": rd.hdr["meta"]["tensor_sha256"][EMB_T]},
    }
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "ple_index.json"), "w") as fo:
        json.dump(bidx, fo, indent=1)
    lic = os.path.join(os.path.dirname(fpath), "LICENSE")
    if os.path.exists(lic):
        shutil.copyfile(lic, os.path.join(a.out, "FITQ-LICENSE"))
    print(f"FITQI4 PLE OK: layer {layer}, {len(out_sh)} shards in place, embedding {er['shape']}, "
          f"hashes {'SKIPPED (--fast)' if a.fast else 'ok'}, row-order probe worst rel err {worst:.5f} -> {a.out}")


# ------------------------------------------------------------------------------------------------ WS-7: plain8 trunk + head
def _signs_from_bits(bits_bytes, n):
    """Unpack FitQ packed sign bitmask ([n/32] u32, bit 1 = -1.0, bit 0 = +1.0) -> f32 [n]."""
    u = np.frombuffer(bits_bytes, "<u4")
    idx = np.arange(n, dtype=np.uint32)
    neg = ((u[idx >> 5] >> (idx & 31)) & 1).astype(np.bool_)
    return np.where(neg, np.float32(-1.0), np.float32(1.0))


def _fwht_last(x, blk):
    """Normalized blockwise Walsh-Hadamard transform along the last axis (numpy, f32)."""
    orig = x.shape
    y = x.astype(np.float32, copy=True).reshape(-1, blk)
    h = 1
    while h < blk:
        y = y.reshape(-1, blk // (2 * h), 2, h)
        a, b = y[:, :, 0, :].copy(), y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h <<= 1
    return (y.reshape(orig) * np.float32(blk ** -0.5)).astype(np.float32)


def _preshuffle_i8(qi):
    """Saber mtp8/i8r preshuffle for int8 [N, K] (N % 16 == 0, K % 32 == 0) -> u8 [N/16, K*16]."""
    sys.path.insert(0, os.path.join(REPO, "tools", "capture", "i8tb"))
    import i8tb_ref as R
    return R.preshuffle(np.ascontiguousarray(qi, dtype=np.int8).view(np.uint8)).reshape(qi.shape[0] // 16, -1)


def _read_plain8_or_exact(rd, name, target_sg, hk, allow_unrot_out):
    """Read a FitQ `plain8` (or `exact` bf16) weight -> `(qi int8 [N,K], s_row f32 [N], sg_in f32 [K])`.
    Fast path: `plain8` with `rot_out == 1`, `rot_in == hk`, and matching `sign_in` -> ZERO re-quantization."""
    r = rd.record(name)
    N, K = r["shape"]
    if r["kind"] == "plain8":
        sg = _signs_from_bits(rd.part(r["sign_in"], "bits"), K)
        u8 = np.frombuffer(rd.part(name, "u8"), np.uint8).reshape(N, K)
        qi = (u8.astype(np.int16) - 128).astype(np.int8)
        s = np.frombuffer(rd.part(name, "s_row"), "<u2").view("<f2").astype(np.float32)
        if r["rot_out"] == 1 and r["rot_in"] == hk and (target_sg is None or np.array_equal(sg, target_sg)):
            return qi, s, sg, True
        need(allow_unrot_out or r["rot_out"] == 1,
             f"{name}: plain8 has rot_out={r['rot_out']} (aligned releases use rot_out=1; pass --unrot-out to convert)")
        # Reconstruct rotated-in or unrotated matrix and re-align to `(target_sg, hk, rot_out=1)`.
        w = qi.astype(np.float32) * s[:, None]
        if r["rot_out"] > 1:
            out_sg = _signs_from_bits(rd.part(name, "out_signs"), N)
            w = (_fwht_last(w.T, r["rot_out"]) * out_sg[None, :]).T
        if r["rot_in"] != hk or (target_sg is not None and not np.array_equal(sg, target_sg)):
            w = _fwht_last(w, r["rot_in"]) * sg[None, :]
            sg = target_sg if target_sg is not None else sg
            w = _fwht_last(w * sg[None, :], hk)
        s_new = (np.abs(w).max(axis=1) / 127.0).astype(np.float16).astype(np.float32)
        safe = np.where(s_new > 0, s_new, 1.0).astype(np.float32)
        qi_new = np.clip(np.rint(np.where(s_new[:, None] > 0, w / safe[:, None], 0.0)), -127, 127).astype(np.int8)
        return qi_new, s_new, sg, False
    need(r["kind"] == "exact", f"{name}: expected plain8 or exact, got {r['kind']}")
    raw = np.frombuffer(rd.part(name, "raw"), "<u2").reshape(N, K)
    w = (raw.astype(np.uint32) << 16).view(np.float32)
    need(target_sg is not None, f"{name}: exact tensor needs a shared input sign group")
    wr = _fwht_last(w * target_sg[None, :], hk)
    s_new = (np.abs(wr).max(axis=1) / 127.0).astype(np.float16).astype(np.float32)
    safe = np.where(s_new > 0, s_new, 1.0).astype(np.float32)
    qi_new = np.clip(np.rint(np.where(s_new[:, None] > 0, wr / safe[:, None], 0.0)), -127, 127).astype(np.int8)
    return qi_new, s_new, target_sg, False


def cmd_trunk(a):
    """WS-7: import a `.fitq` file's `plain8` trunk + `lm_head` directly into `rank{0,1}/trunk8i.{pack,json}`
    (zero re-quantization when `rot_out == 1` and `rot_in == hk`; `--unrot-out` converts legacy `rot_out == 128`)."""
    rd, path = open_file(a.fitq, a.fast)
    T = rd.hdr["tensors"]
    hk = 128 if a.rot == "had128" else 2048
    nl = a.layers
    os.makedirs(a.out, exist_ok=True)
    for r in (0, 1):
        os.makedirs(os.path.join(a.out, f"rank{r}"), exist_ok=True)
    fs = [open(os.path.join(a.out, f"rank{r}", "trunk8i.pack"), "wb") for r in (0, 1)]
    idx = [[], []]
    signs_done = set()
    zero_req = 0
    total_rec = 0

    def put(r, name, src, arr, cls):
        b = np.ascontiguousarray(arr).tobytes()
        off = fs[r].tell()
        fs[r].write(b)
        fs[r].write(b"\0" * ((-fs[r].tell()) % 4096))
        idx[r].append({
            "name": name, "source": src, "class": cls, "shape": list(arr.shape), "dtype": str(arr.dtype),
            "storage": {"pack": "trunk8i.pack", "data_off": off, "length": len(b),
                        "sha256": hashlib.sha256(b).hexdigest()},
        })

    # 1. lm_head.weight (col-parallel vocab halves)
    qi, s, sg, zr = _read_plain8_or_exact(rd, "lm_head.weight", None, hk, a.unrot_out)
    zero_req += int(zr)
    total_rec += 1
    half_v = qi.shape[0] // 2
    for r in (0, 1):
        put(r, "lm_head.weight.i8r.w", "lm_head.weight", _preshuffle_i8(qi[r * half_v:(r + 1) * half_v]), "trunk8i")
        put(r, "lm_head.weight.i8r.ws", "lm_head.weight", s[r * half_v:(r + 1) * half_v], "trunk8i")
        put(r, "signs.head.in", "lm_head.weight", sg, "trunk8i.signs")
        signs_done.add((r, "head.in"))

    # 2. Per-layer GDN (3:1) and QSA trunk projections
    for L in range(nl):
        pre = f"model.language_model.layers.{L}"
        qkv_nm = f"{pre}.linear_attn.in_proj_qkv.weight"
        if qkv_nm in T:
            z_nm = f"{pre}.linear_attn.in_proj_z.weight"
            out_nm = f"{pre}.linear_attn.out_proj.weight"
            qkv_i, qkv_s, sg_in, zr1 = _read_plain8_or_exact(rd, qkv_nm, None, hk, a.unrot_out)
            z_i, z_s, _, zr2 = _read_plain8_or_exact(rd, z_nm, sg_in, hk, a.unrot_out)
            zero_req += int(zr1) + int(zr2)
            total_rec += 2
            # Qwen4 GDN Q[2048] + K[2048] + V[4096] + Z[4096] -> per-rank [Q/2, K/2, V/2, Z/2]
            src_m = f"layer.{L}.gdn.in_proj_qkvz.w"
            for r in (0, 1):
                qi_r = np.concatenate([
                    qkv_i[r * 1024:(r + 1) * 1024],
                    qkv_i[2048 + r * 1024:2048 + (r + 1) * 1024],
                    qkv_i[4096 + r * 2048:4096 + (r + 1) * 2048],
                    z_i[r * 2048:(r + 1) * 2048],
                ], axis=0)
                s_r = np.concatenate([
                    qkv_s[r * 1024:(r + 1) * 1024],
                    qkv_s[2048 + r * 1024:2048 + (r + 1) * 1024],
                    qkv_s[4096 + r * 2048:4096 + (r + 1) * 2048],
                    z_s[r * 2048:(r + 1) * 2048],
                ], axis=0)
                put(r, f"{src_m}.i8r.w", src_m, _preshuffle_i8(qi_r), "trunk8i")
                put(r, f"{src_m}.i8r.ws", src_m, s_r, "trunk8i")
                put(r, f"signs.L{L}.gdn.in", src_m, sg_in, "trunk8i.signs")
            oi, os_, sg_out, zr3 = _read_plain8_or_exact(rd, out_nm, None, hk, a.unrot_out)
            zero_req += int(zr3)
            total_rec += 1
            hk_r = oi.shape[1] // 2
            for r in (0, 1):
                put(r, f"{out_nm}.i8r.w", out_nm, _preshuffle_i8(oi[:, r * hk_r:(r + 1) * hk_r]), "trunk8i")
                put(r, f"{out_nm}.i8r.ws", out_nm, os_, "trunk8i")
                put(r, f"signs.L{L}.gdn.out", out_nm, sg_out[r * hk_r:(r + 1) * hk_r], "trunk8i.signs")
        else:
            q_nm = f"{pre}.self_attn.q_proj.weight"
            k_nm = f"{pre}.self_attn.k_proj.weight"
            v_nm = f"{pre}.self_attn.v_proj.weight"
            o_nm = f"{pre}.self_attn.o_proj.weight"
            qi_q, qs_q, sg_in, zrq = _read_plain8_or_exact(rd, q_nm, None, hk, a.unrot_out)
            qi_k, qs_k, _, zrk = _read_plain8_or_exact(rd, k_nm, sg_in, hk, a.unrot_out)
            qi_v, qs_v, _, zrv = _read_plain8_or_exact(rd, v_nm, sg_in, hk, a.unrot_out)
            zero_req += int(zrq) + int(zrk) + int(zrv)
            total_rec += 3
            for nm, qm, sm in ((q_nm, qi_q, qs_q), (k_nm, qi_k, qs_k), (v_nm, qi_v, qs_v)):
                hn = qm.shape[0] // 2
                for r in (0, 1):
                    put(r, f"{nm}.i8r.w", nm, _preshuffle_i8(qm[r * hn:(r + 1) * hn]), "trunk8i")
                    put(r, f"{nm}.i8r.ws", nm, sm[r * hn:(r + 1) * hn], "trunk8i")
            for r in (0, 1):
                put(r, f"signs.L{L}.qsa.in", q_nm, sg_in, "trunk8i.signs")
            oi, os_, sg_out, zro = _read_plain8_or_exact(rd, o_nm, None, hk, a.unrot_out)
            zero_req += int(zro)
            total_rec += 1
            hk_r = oi.shape[1] // 2
            for r in (0, 1):
                put(r, f"{o_nm}.i8r.w", o_nm, _preshuffle_i8(oi[:, r * hk_r:(r + 1) * hk_r]), "trunk8i")
                put(r, f"{o_nm}.i8r.ws", o_nm, os_, "trunk8i")
                put(r, f"signs.L{L}.qsa.o", o_nm, sg_out[r * hk_r:(r + 1) * hk_r], "trunk8i.signs")
        if L % 10 == 0 or L == nl - 1:
            print(f"  trunk L{L}/{nl} done", flush=True)

    for r in (0, 1):
        fs[r].close()
        json.dump({
            "format": "i8tb-trunk8i/1",
            "source_pack": "",
            "fitq_source": os.path.basename(path),
            "fitq_weights_sha256": rd.hdr["meta"]["weights_sha256"],
            "rot": a.rot,
            "credit": "FITQ by Morrowmake, Apache-2.0 (github.com/Morrowmake/fitq); see FITQ-LICENSE",
            "bytes": os.path.getsize(os.path.join(a.out, f"rank{r}", "trunk8i.pack")),
            "records": idx[r],
        }, open(os.path.join(a.out, f"rank{r}", "trunk8i.json"), "w"), indent=1)
    lic = os.path.join(os.path.dirname(os.path.abspath(path)), "LICENSE")
    if os.path.exists(lic):
        shutil.copyfile(lic, os.path.join(a.out, "FITQ-LICENSE"))
    print(f"FITQ TRUNK OK: {nl} layers + lm_head -> {a.out} (rot {a.rot}, zero-requant {zero_req}/{total_rec})")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p1 = sp.add_parser("plan")
    p1.add_argument("fitq")
    p2 = sp.add_parser("import")
    p2.add_argument("fitq")
    p2.add_argument("out")
    p2.add_argument("--layers", type=int, default=40)
    p2.add_argument("--ceiling", type=float, default=93.0)
    p2.add_argument("--fast", action="store_true", help="skip the per-part sha256 (only after `fqdec.py check`)")
    p3 = sp.add_parser("ple", help="FITQ-I4: the int8row PLE table + embedding as an in-place ple_index source")
    p3.add_argument("fitq")
    p3.add_argument("out")
    p3.add_argument("--base-index", default="/mnt/nvme/saber-packs/qwen4-35b-base/ple/ple_index.json")
    p3.add_argument("--fast", action="store_true", help="skip the served records' sha256")
    p4 = sp.add_parser("trunk", help="WS-7: import FitQ plain8 trunk + lm_head into trunk8i.{pack,json}")
    p4.add_argument("fitq")
    p4.add_argument("out")
    p4.add_argument("--layers", type=int, default=40)
    p4.add_argument("--rot", choices=["had128", "had2048"], default="had128")
    p4.add_argument("--unrot-out", action="store_true", help="convert legacy rot_out=128 plain8 records to rot_out=1")
    p4.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    try:
        {"plan": cmd_plan, "import": cmd_import, "ple": cmd_ple, "trunk": cmd_trunk}[a.cmd](a)
    except (Refuse, S.Refuse) as e:
        print(str(e), file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
