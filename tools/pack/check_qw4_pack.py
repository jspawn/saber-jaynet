#!/usr/bin/env python3
"""QW4-WP3: the INDEPENDENT checker of a Qwen4-35B-A3B Saber pack (`qwen4-35b-macaq-tp2-trunk8`). Numpy only, CPU.
It shares no code with the builders (`build_flashnext_pack.py`, `saber flashnext-pack`, `build_mtp_x4.py`,
`q4quant.py` / `q4pack.py`): its own safetensors header reader, its own slicing of every source from the checkpoint
(np.memmap rows / cols of the tensor, never the builder's extents), its own e4m3 / e2m1 decode tables and layout
inverses, its own geometry from config.json. The routed MACaQ tier goes to MACFN3's builder-free `m3check.py`.

Checks (a failure names its letter and exits 1):
  P  the parent: manifest `model` == config's model_type, the `dims` block == the dims derived HERE from config.json
     (every key), the checkpoint the manifest names == --ckpt and every shard's size on disk == the manifest's,
     plan.json's sha256 == the manifest's
  D  every dense record (3 placements): the bytes sliced HERE from the checkpoint per plan.json's sources (TP rows /
     cols, merges in order, f32 widening) -> sha256 == dense.json's (identity extents) or == the dense.pack record's
     bytes (written); the dense.pack header's rank == its directory's; aliases.json likewise
  W  written members, full re-hash (every record's bytes vs its json sha256) + the value law HERE:
     trunk8 (e4m3 bs128, un-preshuffled, scale = amax/448 a block exactly, |deq - w| <= e4m3's half step),
     hc8 (row groups 128 / K/4, the same law), mtp_x4 (MXFP4 decode == RTN bound vs the bf16 source),
     vision (every record == the checkpoint tensor byte for byte; the pack header rank)
  L  the PLE index: every shard's offset / rows == the checkpoint header's; with --ple-hash the 128 shards re-hashed
  M  the routed tier: pack v2 (TQD-B) = tag-4 tqd4 records -> tools/pack/tqd4check.py's T.H / T.T / T.R (+ T.N on
     --numerics-layers); pack v1 = the MACaQ members: m3check H/T/R over every record (+ N numerics on --numerics-layers, vs the fused bf16 experts);
     experts.shq.xtier H/T/R here (+ the shared expert's dequant vs bf16 in the int4 band)
  --controls: forged VIEWS of the pack (symlinks + one reflink copy; never a write to a pack inode) that must FAIL
     with the named letter: a flipped byte in a written record (W), the ranks swapped (D), a parent whose dims
     disagree with the config (P), the Flash-Next config as the parent (P).

  python3 tools/pack/check_qw4_pack.py --pack /mnt/nvme/saber-packs/qwen4-35b-macaq-tp2-trunk8 \\
      --ckpt /mnt/nvme/models/Qwen4-35B-A3B [--numerics-layers 0,39] [--ple-hash] [--controls SCRATCH] [--json OUT]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FN_CONFIG = "/mnt/nvme/models/Qwen3.8-Flash-Next-Quark-MXFP4/config.json"


class Fail(Exception):
    pass


def need(c, msg):
    if not c:
        raise Fail(msg)


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------- the checkpoint, read here
class Ckpt:
    def __init__(self, root):
        self.root = root
        self.map = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
        self.hdr = {}

    def meta(self, name):
        fn = os.path.join(self.root, self.map[name])
        if fn not in self.hdr:
            with open(fn, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.hdr[fn] = (8 + n, json.loads(f.read(n)))
        base, h = self.hdr[fn]
        return fn, base, h[name]

    def arr(self, name):
        fn, base, m = self.meta(name)
        dt = {"BF16": np.uint16, "F32": np.float32, "I64": np.int64}[m["dtype"]]
        a, b = m["data_offsets"]
        return np.memmap(fn, dt, "r", offset=base + a, shape=tuple(m["shape"])), m


def bf16_f32(u16):
    return (np.asarray(u16, np.uint32) << 16).view(np.float32)


def slice_bytes(ck, s):
    """A plan source sliced HERE: rows / cols of the tensor viewed [dim0, prod(rest)]."""
    a, m = ck.arr(s["tensor"])
    need(list(m["shape"]) == [int(x) for x in s["shape"]], f"D {s['tensor']}: shape {m['shape']} vs {s['shape']}")
    a2 = a.reshape(a.shape[0], -1) if a.ndim > 1 else a.reshape(-1, 1)
    r0, r1 = s["rows"]
    c0, c1 = s["cols"]
    return np.ascontiguousarray(a2[r0:r1, c0:c1]).tobytes()


# ------------------------------------------------------------------------------- P: the parent
def dims_from_config(cfg):
    """The geometry derived HERE (the manifest's `dims` keys), from config.json."""
    t, v = cfg["text_config"], cfg["vision_config"]
    hidden, hc = t["hidden_size"], t["hc_count"]
    lt = t["layer_types"]
    ple_dim = t["ple_embed_dim"]
    return {
        "model": cfg["model_type"], "hidden": hidden, "layers": t["num_hidden_layers"],
        "experts": t["num_experts"], "top_k": t["num_experts_per_tok"], "moe_inter": t["moe_intermediate_size"],
        "shared_inter": t["shared_expert_intermediate_size"], "attn_heads": t["num_attention_heads"],
        "attn_kv_heads": t["num_key_value_heads"], "head_dim": t["head_dim"],
        "gdn_v_heads": t["linear_num_value_heads"], "gdn_k_heads": t["linear_num_key_heads"],
        "hc_lowrank": t["hc_lowrank"], "hc_width": hidden * hc, "vocab": t["vocab_size"],
        "max_positions": t["max_position_embeddings"], "vision_out": v["out_hidden_size"],
        "ple_embed_dim": ple_dim, "full_attention_interval": t["full_attention_interval"],
        "hc_count": hc, "gdn_k_dim": t["linear_key_head_dim"], "gdn_v_dim": t["linear_value_head_dim"],
        "gdn_conv_kernel": t["linear_conv_kernel_dim"], "ple_conv_kernel": t["ple_conv_kernel_size"],
        "ple_layers": [x - 1 for x in t["ple_layer_ids"]],
        "_qsa_layers": sum(1 for x in lt if x == "full_attention"),
    }


def check_parent(pack, ckpt, cfg_path=None):
    man = json.load(open(os.path.join(pack, "manifest.json")))
    cfg = json.load(open(cfg_path or os.path.join(ckpt, "config.json")))
    want = dims_from_config(cfg)
    d = man.get("dims")
    need(isinstance(d, dict), "P manifest has no dims block")
    need(man["model"] == want["model"] == d["model"], f"P model {man['model']} / dims {d['model']} vs config {want['model']}")
    need(d.get("schema") == "qwgeom/1", f"P dims schema {d.get('schema')}")
    for k, v in want.items():
        if not k.startswith("_"):
            need(d.get(k) == v, f"P dims.{k} = {d.get(k)} but the config says {v}")
    need(d["layers"] // d["full_attention_interval"] == want["_qsa_layers"], "P QSA layer count")
    need(os.path.realpath(man["checkpoint"]["dir"]) == os.path.realpath(ckpt), f"P checkpoint {man['checkpoint']['dir']}")
    shards = man["checkpoint"]["shards"]
    need(len(shards) == len(set(json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"].values())),
         "P shard count")
    for s in shards:
        fn = os.path.join(ckpt, s["name"])
        need(os.path.getsize(fn) == s["size_bytes"], f"P shard {s['name']} size")
    plan_raw = open(os.path.join(pack, "plan.json"), "rb").read()
    need(hashlib.sha256(plan_raw).hexdigest() == man["plan_sha256"], "P plan.json sha256 != the manifest's")
    plan = json.loads(plan_raw)
    need(plan["model"] == want["model"] and plan["dims"] == d, "P plan model / dims != the manifest's")
    return man, plan, d


# ------------------------------------------------------------------------------- D: dense records
def check_dense(pack, plan, ck, out):
    by = {}
    for r in plan["dense"]:
        by.setdefault(r["placement"], {})[r["name"]] = r
    n_id = n_wr = 0
    for place, recs in sorted(by.items()):
        doc = json.load(open(os.path.join(pack, place, "dense.json")))
        need(doc["placement"] == place, f"D {place}/dense.json placement {doc['placement']}")
        got = {e["name"]: e for e in doc["records"]}
        need(set(got) == set(recs), f"D {place}: record set differs from the plan ({len(got)} vs {len(recs)})")
        pf = None
        for name, r in recs.items():
            data = b"".join(slice_bytes(ck, s) for s in r["sources"])
            if r["kind"] == "f32_from_bf16":
                data = bf16_f32(np.frombuffer(data, np.uint16)).tobytes()
            need(len(data) == int(r["bytes"]), f"D {place} {name}: {len(data)} B vs plan {r['bytes']}")
            st = got[name]["storage"]
            if "checkpoint" in st:
                need(hashlib.sha256(data).hexdigest() == st["sha256"], f"D {place} {name}: sliced bytes != dense.json sha256")
                n_id += 1
            else:
                pf = pf or open(os.path.join(pack, place, st["pack"]), "rb")
                pf.seek(st["data_off"])
                b = pf.read(st["length"])
                need(b == data, f"D {place} {name}: dense.pack bytes != the bytes sliced here")
                need(hashlib.sha256(b).hexdigest() == st["sha256"], f"D {place} {name}: dense.pack sha256")
                n_wr += 1
        if pf:
            pf.seek(0)
            hb = pf.read(64)
            need(hb[:8] == b"SBRPACK1", f"D {place}/dense.pack magic")
    # aliases (rank dirs)
    n_al = 0
    for a in plan.get("aliases", []):
        p = os.path.join(pack, a["placement"], "aliases.json")
        doc = {e["name"]: e for e in json.load(open(p))["aliases"]}
        e = doc.get(a["name"])
        need(e is not None, f"D {a['placement']} alias {a['name']} missing")
        data = b"".join(slice_bytes(ck, s) for s in a["sources"])
        sha = e["storage"]["sha256"]
        need(hashlib.sha256(data).hexdigest() == sha, f"D {a['placement']} alias {a['name']}: sha256")
        n_al += 1
    out["D"] = {"identity": n_id, "written": n_wr, "aliases": n_al}
    log("D PASS", out["D"])


# ------------------------------------------------------------------------------- W: written members
def e4m3_table():
    t = np.zeros(256, np.float64)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        v = (m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = np.nan if (e == 15 and m == 7) else (-v if s else v)
    return t


E4M3 = e4m3_table()
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float64)


def member(pack, rel):
    doc = json.load(open(os.path.join(pack, rel)))
    return doc, {r["name"]: r for r in doc["records"]}


def rec_bytes(f, st):
    f.seek(st["data_off"])
    b = f.read(st["length"])
    need(len(b) == st["length"] and hashlib.sha256(b).hexdigest() == st["sha256"], f"W record sha256 at {st['data_off']}")
    return b


def e4m3_law(w, deq, scale_of_elem, what):
    """|deq - w| <= half an e4m3 step at |w / s| (3 mantissa bits; subnormal step 2^-9) x s."""
    x = np.abs(w) / np.where(scale_of_elem > 0, scale_of_elem, 1)
    ex = np.floor(np.log2(np.maximum(x, 2.0 ** -6)))
    half = 2.0 ** (ex - 4) * scale_of_elem
    bad = np.abs(deq - w) > half * (1 + 1e-6) + 1e-30
    need(not bad.any(), f"W {what}: {int(bad.sum())} elements off the e4m3 grid of their scale")


def dense_src(pack, place, name, ck, plan_by):
    r = plan_by[(place, name)]
    return bf16_f32(np.frombuffer(b"".join(slice_bytes(ck, s) for s in r["sources"]), np.uint16)).astype(np.float64) \
        .reshape([int(x) for x in r["shape"]])


def check_trunk8(pack, ck, plan_by, out, every=1):
    n = 0
    for d in ("rank0", "rank1"):
        doc, recs = member(pack, f"{d}/trunk8.json")
        f = open(os.path.join(pack, d, "trunk8.pack"), "rb")
        for r in recs.values():
            rec_bytes(f, r["storage"])
        srcs = sorted({r["source"] for r in recs.values()})
        for i, s in enumerate(srcs):
            need("hyper_connection" not in s, f"W {d} trunk8 carries an HC mixer {s} (hc8's member)")
            if i % every:
                continue
            r = plan_by[(d, s)]
            wraw = np.frombuffer(b"".join(slice_bytes(ck, x) for x in r["sources"]), np.uint16)
            N, K = (int(x) for x in r["shape"])
            wraw = wraw.reshape(N, K)
            q = np.frombuffer(rec_bytes(f, recs[s + ".w8.w"]["storage"]), np.uint8)
            q = q.reshape(N // 16, K // 16, 16, 16).transpose(0, 2, 1, 3).reshape(N, K)
            sc = np.frombuffer(rec_bytes(f, recs[s + ".w8.ws"]["storage"]), np.float32).reshape(N // 128, K // 128)
            for r0 in range(0, N, 4096):  # row blocks (the head is [124160, 2048])
                w = bf16_f32(wraw[r0:r0 + 4096]).astype(np.float64)
                nb = w.shape[0] // 128
                amax = np.abs(w).reshape(nb, 128, K // 128, 128).max((1, 3))
                scb = sc[r0 // 128: r0 // 128 + nb]
                need(np.array_equal(scb, (amax / 448.0).astype(np.float32)), f"W {d} {s}: block scale != amax / 448")
                se = np.repeat(np.repeat(scb.astype(np.float64), 128, 0), 128, 1)
                e4m3_law(w, E4M3[q[r0:r0 + 4096]] * se, se, f"{d} {s} rows {r0}")
            n += 1
    out["W.trunk8"] = n
    log("W trunk8 PASS", n, "sources")


def check_hc8(pack, ck, plan_by, d, out):
    doc, recs = member(pack, "shared/hc8.json")
    f = open(os.path.join(pack, "shared", "hc8.pack"), "rb")
    need(len(recs) == 4 * d["layers"] + 2, f"W hc8 {len(recs)} records (want {4 * d['layers'] + 2})")
    for r in recs.values():
        b = np.frombuffer(rec_bytes(f, r["storage"]), np.uint8)
        N, K = r["shape"]
        G = 128 if K >= 1024 else K // 4
        need(r["group"] == G, f"W hc8 {r['name']} group {r['group']} (want {G})")
        q = b[: N * K].reshape(N, K)
        sc = b[N * K:].view(np.float32).reshape(N, K // G)
        w = dense_src(pack, "shared", r["source"], ck, plan_by)
        amax = np.abs(w).reshape(N, K // G, G).max(2)
        need(np.array_equal(sc, (amax / 448.0).astype(np.float32)), f"W hc8 {r['name']}: scale != amax / 448")
        se = np.repeat(sc.astype(np.float64), G, 1)
        e4m3_law(w, E4M3[q] * se, se, r["name"])
    out["W.hc8"] = len(recs)
    log("W hc8 PASS", len(recs))


def unpermute(perm, n, k):
    nt, ks = n // 16, k // 16
    return perm.reshape(nt, ks, 2, 16, 4).transpose(0, 3, 1, 2, 4).reshape(n, k // 2)


def mx_deq(wb, ws, n, k):
    p = unpermute(np.frombuffer(wb, np.uint8), n, k)
    v = np.stack([E2M1[p & 15], E2M1[p >> 4]], -1).reshape(n, k)
    e = np.frombuffer(ws, np.uint8).reshape(k // 32, n).T.astype(np.float64) - 127
    return v * np.repeat(2.0 ** e, 32, 1)


def check_mtpx4(pack, ck, d, out):
    H, I, E = d["hidden"], d["moe_inter"], d["experts"]
    gu_all, _ = ck.arr("mtp.layers.0.mlp.experts.gate_up_proj")
    dn_all, _ = ck.arr("mtp.layers.0.mlp.experts.down_proj")
    worst = 0.0
    n = 0
    for r in (0, 1):
        doc, recs = member(pack, f"rank{r}/mtp_x4.json")
        f = open(os.path.join(pack, f"rank{r}", "mtp_x4.pack"), "rb")
        for x in recs.values():
            rec_bytes(f, x["storage"])
        items = [(f"mtp.layer.0.expert.{e}.x4", e) for e in range(r * E // 2, (r + 1) * E // 2)]
        if r == 0:
            items.append(("mtp.layer.0.shared_expert.x4", -1))
        for name, e in items:
            if e >= 0:
                gu, dn = bf16_f32(gu_all[e]).astype(np.float64), bf16_f32(dn_all[e]).astype(np.float64)
            else:
                sh = [bf16_f32(ck.arr(f"mtp.layers.0.mlp.shared_expert.{p}_proj.weight")[0]).astype(np.float64)
                      for p in ("gate", "up", "down")]
                gu, dn = np.concatenate(sh[:2]), sh[2]
            for part, w, nn, kk in (("gate_up", gu, 2 * I, H), ("down", dn, H, I)):
                g = lambda s: rec_bytes(f, recs[f"{name}.{part}.{s}"]["storage"])  # noqa: E731
                dq = mx_deq(g("w"), g("ws"), nn, kk)
                ws = np.frombuffer(g("ws"), np.uint8).reshape(kk // 32, nn)
                need(np.array_equal(np.frombuffer(g("wref"), np.uint8), ws.max(0)), f"W {name}.{part}: wref != row max")
                # RTN bound: |dq - w| <= half the e2m1 step at the element's magnitude x 2^e, saturating at 6
                se = np.repeat(2.0 ** (ws.T.astype(np.float64) - 127), 32, 1)
                a = np.minimum(np.abs(w) / se, 6.0)
                step = np.where(a < 2, 0.5, np.where(a < 4, 1.0, 2.0))
                need(np.all(np.abs(np.abs(dq) / se - a) <= step / 2 + 1e-9), f"W {name}.{part}: off the RTN grid")
                rel = np.linalg.norm(dq - w) / np.linalg.norm(w)
                worst = max(worst, rel)
                need(rel < 0.2, f"W {name}.{part}: rel {rel:.3f}")
            n += 1
    out["W.mtp_x4"] = {"experts": n, "worst_rel": worst}
    log("W mtp_x4 PASS", out["W.mtp_x4"])


def check_vision(pack, ck, out):
    doc = json.load(open(os.path.join(pack, "vision", "vision.json")))
    n = 0
    for r in (0, 1):
        f = open(os.path.join(pack, "vision", f"rank{r}.pack"), "rb")
        need(f.read(8) == b"SBRPACK1", f"W vision rank{r} magic")
    for x in doc["records"]:
        a, m = ck.arr(x["name"])
        b = np.ascontiguousarray(a).tobytes()
        need(hashlib.sha256(b).hexdigest() == x["sha256"] and len(b) == x["length"], f"W vision {x['name']} != checkpoint")
        n += 1
    need(doc["out_hidden"] == json.load(open(os.path.join(ck.root, "config.json")))["vision_config"]["out_hidden_size"],
         "W vision out_hidden")
    out["W.vision"] = n
    log("W vision PASS", n)


# ------------------------------------------------------------------------------- L: PLE
def check_ple(pack, ck, d, out, rehash):
    idx = json.load(open(os.path.join(pack, "ple", "ple_index.json")))
    src = idx["sources"]["ckpt_bf16"]
    need(idx["table"]["rows"] == d["ple_table_rows"] and idx["table"]["rows_per_shard"] == d["ple_shard_rows"],
         "L table rows")
    need(src["row_bytes"] == 2 * d["ple_row_dim"], "L row bytes")
    for s in src["shards"]:
        fn, base, m = ck.meta(s["tensor"])
        need(base + m["data_offsets"][0] == s["offset"] and m["shape"] == [s["rows"], d["ple_row_dim"]],
             f"L shard {s['shard']} offset / shape")
        if rehash:
            h = hashlib.sha256()
            with open(fn, "rb") as f:
                f.seek(s["offset"])
                left = s["bytes"]
                while left:
                    b = f.read(min(left, 64 << 20))
                    h.update(b)
                    left -= len(b)
            need(h.hexdigest() == s["sha256"], f"L shard {s['shard']} sha256")
    out["L"] = {"shards": len(src["shards"]), "rehash": rehash}
    log("L PASS", out["L"])


# ------------------------------------------------------------------------------- M: MACaQ
def check_macaq(pack, ck, d, out, num_layers):
    sys.path.insert(0, os.path.join(REPO, "tools", "capture", "macfn3"))
    import m3check  # noqa: E402  (builder-free, MACFN3)
    try:
        r = m3check.check_pack(pack, None, False, quiet=True)
        if num_layers:
            r2 = m3check.check_pack(pack, num_layers, True, bf16=ck.root, quiet=True)
            r["numerics"] = r2["numerics"]
    except m3check.Fail as e:
        raise Fail(f"M routed: {e}")
    out["M.routed"] = r
    log("M routed PASS", json.dumps(r["numerics"]))
    # experts.shq.xtier: H / T / R here, N vs the bf16 shared expert
    H, I, E, NL = d["hidden"], d["shared_inter"], d["experts"], d["layers"]
    IH = I // 2
    tsh = np.frombuffer(open(os.path.join(pack, "rank0", "experts.tsh"), "rb").read(), "<f4").reshape(NL, H)
    rels = []
    for r in (0, 1):
        b = open(os.path.join(pack, f"rank{r}", "experts.shq.xtier"), "rb").read()
        u32 = lambda o: struct.unpack_from("<I", b, o)[0]  # noqa: E731
        u64 = lambda o: struct.unpack_from("<Q", b, o)[0]  # noqa: E731
        need(b[:8] == b"SBRXPRT1" and u32(8) == 2 and u32(256) == 3, f"M shq rank{r} header magic / tag")
        need((u32(16), u32(252), u32(248), u32(20), u32(24), u32(28), u32(144), u32(148)) == (r, r, 2, NL, E, 1, H, IH),
             f"M shq rank{r} header rank / layers / expert id / dims")
        stride, sub = u64(32), [(u64(48 + 16 * i), u64(56 + 16 * i)) for i in range(6)]
        table, doff = b[u64(152): u64(152) + u64(160)], u64(168)
        need(hashlib.sha256(table).digest() == b[184:216], f"M shq rank{r} table sha256")
        need(len(b) == u64(176) == doff + NL * stride, f"M shq rank{r} file length")
        for L in range(NL):
            rec = b[doff + L * stride: doff + (L + 1) * stride]
            need(hashlib.sha256(rec).digest() == table[32 * L: 32 * L + 32], f"M shq rank{r} L{L} sha256")
            need(struct.unpack_from("<4I", rec, sub[2][0]) == (L, E, r, 0x4D330404), f"M shq rank{r} L{L} meta")
    sys.path.insert(0, os.path.join(REPO, "tools", "capture", "macfn3"))
    for L in num_layers or []:
        g = np.zeros((2 * I, H)); dd = np.zeros((H, I)); td = np.zeros(I); sdn = None
        for r in (0, 1):
            b = open(os.path.join(pack, f"rank{r}", "experts.shq.xtier"), "rb")
            hb = b.read(4096)
            stride, doff = struct.unpack_from("<Q", hb, 32)[0], struct.unpack_from("<Q", hb, 168)[0]
            sub = [struct.unpack_from("<QQ", hb, 48 + 16 * i) for i in range(6)]
            b.seek(doff + L * stride)
            rec = np.frombuffer(b.read(stride), np.uint8)
            s_ = lambda i: rec[sub[i][0]: sub[i][0] + sub[i][1]]  # noqa: E731
            rows = np.r_[IH * r: IH * (r + 1), I + IH * r: I + IH * (r + 1)]
            cg = m3check.l17_decode(s_(0), 2 * IH, H)
            g[rows] = m3check.deq(cg, np.frombuffer(s_(1).tobytes(), "<f4"), tsh[L])
            tdr = np.frombuffer(s_(5).tobytes(), "<f4")
            td[IH * r: IH * (r + 1)] = tdr
            sdn = np.frombuffer(s_(4).tobytes(), "<f4")
            cd = m3check.l17_decode(s_(3), H, IH)
            dd[:, IH * r: IH * (r + 1)] = m3check.deq(cd, sdn, tdr)
        P = f"model.language_model.layers.{L}.mlp.shared_expert."
        sh = [bf16_f32(ck.arr(P + f"{p}_proj.weight")[0]).astype(np.float64) for p in ("gate", "up", "down")]
        eg = np.linalg.norm(g - np.concatenate(sh[:2])) / np.linalg.norm(np.concatenate(sh[:2]))
        ed = np.linalg.norm(dd - sh[2]) / np.linalg.norm(sh[2])
        need(eg < 0.2 and ed < 0.3, f"M shq L{L}: rel {eg:.3f} / {ed:.3f}")
        rels.append((L, round(eg, 4), round(ed, 4)))
    out["M.shq"] = {"layers": NL, "numerics": rels}
    log("M shq PASS", out["M.shq"])


# ------------------------------------------------------------------------------- driver
def run(pack, ckpt, a, cfg_path=None):
    out = {}
    t0 = time.time()
    man, plan, d = check_parent(pack, ckpt, cfg_path)
    out["P"] = {"model": d["model"], "plan_sha256": man["plan_sha256"]}
    log("P PASS", out["P"])
    if a.only_parent:
        return out
    ck = Ckpt(ckpt)
    plan_by = {(r["placement"], r["name"]): r for r in plan["dense"]}
    sec = set(getattr(a, "sections", "DWLM"))
    if "D" in sec:
        check_dense(pack, plan, ck, out)
    have = lambda rel: os.path.exists(os.path.join(pack, rel)) and "W" in sec  # noqa: E731
    missing = []
    if have("rank0/trunk8.json"):
        check_trunk8(pack, ck, plan_by, out, a.every)
    else:
        missing.append("trunk8")
    if have("shared/hc8.json"):
        check_hc8(pack, ck, plan_by, d, out)
    else:
        missing.append("hc8")
    if have("rank0/mtp_x4.json"):
        check_mtpx4(pack, ck, d, out)
    else:
        missing.append("mtp_x4")
    if have("vision/vision.json"):
        check_vision(pack, ck, out)
    else:
        missing.append("vision")
    if "L" in sec:
        check_ple(pack, ck, d, out, a.ple_hash)
    if "M" not in sec:
        pass
    elif os.path.exists(os.path.join(pack, "rank0/experts.macaq.xtier")):
        check_macaq(pack, ck, d, out, [int(x) for x in a.numerics_layers.split(",") if x])
    elif os.path.exists(os.path.join(pack, "rank0/experts.tqd4.xtier")):
        # TQD-B pack v2: the routed tier is tag-4 tqd t4 (builder-free tools/pack/tqd4check.py, rules T.*)
        import tqd4check  # noqa: E402
        try:
            out["T.routed"] = tqd4check.check_tier(pack, ckpt, [int(x) for x in a.numerics_layers.split(",") if x],
                                                   every=1, rehash=False)
        except tqd4check.Fail as e:
            raise Fail(f"M tqd4 {e}")
        log("M tqd4 PASS", json.dumps(out["T.routed"].get("N", {})))
    else:
        missing.append("macaq")
    out["missing_members"] = missing
    out["sections"] = "".join(sorted(sec))
    need(not missing or a.allow_missing, f"W members missing: {missing}")
    out["seconds"] = round(time.time() - t0, 1)
    return out


def controls(pack, ckpt, scratch, a):
    """Each forged view must FAIL with its letter. Views are symlink trees; the one modified file is a reflink copy."""
    res = {}

    def view(name):
        v = os.path.join(scratch, name)
        shutil.rmtree(v, ignore_errors=True)
        os.makedirs(v)
        for e in os.listdir(pack):
            s = os.path.join(pack, e)
            if e in ("rank0", "rank1", "shared"):
                os.makedirs(os.path.join(v, e))
                for f in os.listdir(s):
                    os.symlink(os.path.join(s, f), os.path.join(v, e, f))
            else:
                os.symlink(s, os.path.join(v, e))
        return v

    def expect(name, letter, v, cfg=None, member_args=None):
        sub = argparse.Namespace(**vars(a))
        sub.ple_hash, sub.numerics_layers, sub.allow_missing, sub.every = False, "", True, 1
        sub.sections = "DW"
        for k, val in (member_args or {}).items():
            setattr(sub, k, val)
        try:
            run(v, ckpt, sub, cfg)
            res[name] = "ESCAPED"
        except Fail as e:
            res[name] = ("FIRED " if str(e).startswith(letter) else "WRONG-LETTER ") + str(e)[:160]
        log("control", name, res[name])

    # C1 a flipped byte in a written record (the first written member found)
    v = view("c1_flip")
    for rel in ("rank0/trunk8.pack", "shared/hc8.pack", "rank0/mtp_x4.pack", "rank0/dense.pack"):
        if os.path.exists(os.path.join(pack, rel)):
            dst = os.path.join(v, rel)
            os.unlink(dst)
            subprocess.run(["cp", "--reflink=auto", os.path.join(pack, rel), dst], check=True)
            js = json.load(open(os.path.join(pack, rel.replace(".pack", ".json"))))
            off = js["records"][0]["storage"]["data_off"] + 7
            with open(dst, "r+b") as f:
                f.seek(off)
                x = f.read(1)
                f.seek(off)
                f.write(bytes([x[0] ^ 0x10]))
            expect("flipped_byte:" + rel, "W" if "dense" not in rel else "D", v)
            break
    # C2 the ranks swapped
    v = view("c2_rank")
    os.rename(os.path.join(v, "rank0"), os.path.join(v, "tmp"))
    os.rename(os.path.join(v, "rank1"), os.path.join(v, "rank0"))
    os.rename(os.path.join(v, "tmp"), os.path.join(v, "rank1"))
    expect("ranks_swapped", "D", v)
    # C3 a parent whose dims disagree with the config (layers + 1, plan + manifest consistent)
    v = view("c3_dims")
    man = json.load(open(os.path.join(pack, "manifest.json")))
    man["dims"]["layers"] += 1
    os.unlink(os.path.join(v, "manifest.json"))
    json.dump(man, open(os.path.join(v, "manifest.json"), "w"))
    expect("dims_vs_config", "P", v)
    # C4 the Flash-Next checkpoint's config as the parent
    if os.path.exists(FN_CONFIG):
        expect("flashnext_parent", "P", view("c4_fn"), FN_CONFIG)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ckpt", default="/mnt/nvme/models/Qwen4-35B-A3B")
    ap.add_argument("--numerics-layers", default="")
    ap.add_argument("--ple-hash", action="store_true")
    ap.add_argument("--every", type=int, default=1, help="trunk8 value law on every N-th source (re-hash is always full)")
    ap.add_argument("--allow-missing", action="store_true", help="a partial pack (members not built yet)")
    ap.add_argument("--only-parent", action="store_true")
    ap.add_argument("--sections", default="DWLM", help="the letters to run after P (one locked job a section)")
    ap.add_argument("--controls", metavar="SCRATCH")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = {}
    try:
        res["pack"] = run(a.pack, a.ckpt, a)
    except Fail as e:
        print("QW4 PACK CHECK FAIL:", e, flush=True)
        return 1
    ok = True
    if a.controls and a.controls != "-":
        res["controls"] = controls(a.pack, a.ckpt, a.controls, a)
        ok = all(v.startswith("FIRED") for v in res["controls"].values())
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=str)
    print("QW4 PACK CHECK " + ("PASS" if ok else "FAIL (a control did not fire)"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
