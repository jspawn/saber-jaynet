"""I8-TRUNK-B1: the rotated int8 trunk overlay (FITQ plain8 form = I8-TRUNK A's `r8`) beside a Qwen4 pack.

  build  --pack P --out O   for every record pair `<src>.w8.{w,ws}` in P/rank<r>/trunk8.json (the w8-hc8-head
                            trunk: GDN in_proj_qkvz / out_proj, QSA q / k / v / o, lm_head) read the bf16 source
                            rows from the base pack's dense.json gather (sha256 checked), rebuild the FULL-K
                            matrix of a row-parallel record (out / o: rank 0 columns | rank 1 columns), rotate
                            along K with i8tq.rot (had_2048 blockwise, signs = i8tq.signs(<input group>, K_full)),
                            quantize with i8tq.w_i8r (int8 per FULL row, fp16-valued scale), split back to the
                            rank's columns, and write O/rank<r>/trunk8i.{pack,json}:
                              <src>.i8r.w    int8 [N, K_rank] preshuffled (mtp8::preshuffle)
                              <src>.i8r.ws   f32 [N] row scale (fp16-exact values)
                              signs.<group>  f32 [K_rank], the rank's slice of the group's signs
                            One signs vector per INPUT (the projections that share an input share its rotation,
                            so the producer rotates once): L<l>.gdn.in, L<l>.qsa.in, L<l>.gdn.out, L<l>.qsa.o,
                            head.in. (I8-TRUNK A's host arm drew signs per matrix name: same law, other draws.)
  check  --pack P --out O   independent re-read: every overlay record's sha256, unshuffle, and codes x scale ==
                            i8tq.w_i8r(i8tq.rot(W_full, signs)) bit for bit (the r8 weights), rank slices of the
                            signs == i8tq.signs; CONTROLS (must fail): rank 0 <-> rank 1 records swapped, one
                            flipped code byte, the signs of the neighbouring group.
  --rot had2048|had128|had256 (I8-TRUNK-B6): the Hadamard block along K (default had2048 = plain8's rot_in; had128 /
                            had256 = a block rotation local to the 1 x 128 activation group, same signs, same int8 per-row
                            weight + fp16 scale form). build writes it as the manifest's "rot"; check re-reads it from
                            there (a --rot that disagrees with the manifest is refused).
Run in the dev image (torch, CPU). Bytes: ~0.9 GB a rank (= trunk8's).
"""
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "capture", "i8t"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "capture", "i8tb"))
import i8tb_ref as R  # noqa: E402

ROWPAR = ("out_proj.weight", "o_proj.weight")


def group_of(src):
    if src == "lm_head.weight":
        return "head.in"
    m = re.search(r"layers?\.(\d+)\.", src)
    L = int(m.group(1))
    if "in_proj_qkvz" in src:
        return f"L{L}.gdn.in"
    if "linear_attn.out_proj" in src:
        return f"L{L}.gdn.out"
    if re.search(r"self_attn\.[qkv]_proj", src):
        return f"L{L}.qsa.in"
    if "self_attn.o_proj" in src:
        return f"L{L}.qsa.o"
    raise ValueError(src)


class Base:
    def __init__(self, pack):
        man = json.load(open(os.path.join(pack, "manifest.json")))
        self.ckpt = man["checkpoint"] if isinstance(man["checkpoint"], str) else man["checkpoint"]["dir"]
        self.recs = [{x["name"]: x for x in json.load(open(os.path.join(pack, f"rank{r}", "dense.json")))["records"]}
                     for r in (0, 1)]

    def bf16(self, r, name):
        x = self.recs[r][name]
        out = bytearray()
        for s in x["storage"]["checkpoint"]:
            with open(os.path.join(self.ckpt, s["file"]), "rb") as f:
                for i in range(s["count"]):
                    f.seek(s["offset"] + i * s["stride"])
                    out += f.read(s["length"])
        assert hashlib.sha256(out).hexdigest() == x["storage"]["sha256"], name
        N, K = x["shape"]
        return R.bf16_to_f32(np.frombuffer(bytes(out), np.uint16).reshape(N, K)), x["storage"]["checkpoint"][0]["offset"]


def full(base, src):
    """(W_full f32 [N, K_full], per-rank K slices) for src."""
    if src.endswith(ROWPAR):
        (w0, o0), (w1, o1) = base.bf16(0, src), base.bf16(1, src)
        assert o0 < o1, src   # rank 0 = the low columns
        K = w0.shape[1]
        return np.concatenate([w0, w1], 1), [(0, K), (K, 2 * K)], True
    return None, None, False


HKS = {"had2048": 2048, "had256": 256, "had128": 128}


def quant(W, group, hk):
    import torch
    import i8tq as Q
    sg = Q.signs(group, W.shape[1], "cpu")
    Wq = Q.w_i8r(Q.rot(torch.from_numpy(W), sg, hk)).numpy()
    # the exact scale: w_i8r's s = fp16(amax / 127) of the ROTATED row; codes = Wq / s exactly
    Wr = Q.rot(torch.from_numpy(W), sg, hk)
    s = (Wr.abs().amax(-1) / 127.0).half().float().numpy()
    safe = np.where(s > 0, s, 1.0).astype(np.float32)
    q = np.where(s[:, None] > 0, Wq / safe[:, None], 0)
    qi = np.rint(q).astype(np.int8)
    assert np.array_equal(qi.astype(np.float32) * s[:, None], Wq), group
    return qi, s.astype(np.float32), sg.numpy().astype(np.float32), Wq


def plan(pack):
    t8 = json.load(open(os.path.join(pack, "rank0", "trunk8.json")))
    return [x["source"] for x in t8["records"] if x["name"].endswith(".w8.w")]


def build(a):
    base = Base(a.pack)
    srcs = plan(a.pack)
    os.makedirs(a.out, exist_ok=True)
    for r in (0, 1):
        os.makedirs(os.path.join(a.out, f"rank{r}"), exist_ok=True)
    fs = [open(os.path.join(a.out, f"rank{r}", "trunk8i.pack"), "wb") for r in (0, 1)]
    idx = [[], []]
    signs_done = set()

    def put(r, name, src, arr, cls):
        b = np.ascontiguousarray(arr).tobytes()
        off = fs[r].tell()
        fs[r].write(b)
        pad = (-fs[r].tell()) % 4096
        fs[r].write(b"\0" * pad)
        idx[r].append({"name": name, "source": src, "class": cls, "shape": list(arr.shape), "dtype": str(arr.dtype),
                       "storage": {"pack": "trunk8i.pack", "data_off": off, "length": len(b),
                                   "sha256": hashlib.sha256(b).hexdigest()}})

    for i, src in enumerate(srcs):
        g = group_of(src)
        Wf, sl, rowpar = full(base, src)
        if rowpar:
            qi, s, sg, _ = quant(Wf, g, HKS[a.rot])
            parts = [(qi[:, a0:a1], s, sg[a0:a1]) for a0, a1 in sl]
        else:
            parts = []
            for r in (0, 1):
                W, _ = base.bf16(r, src)
                qi, s, sg, _ = quant(W, g, HKS[a.rot])
                parts.append((qi, s, sg))
        for r, (qi, s, sg) in enumerate(parts):
            put(r, f"{src}.i8r.w", src, R.preshuffle(qi.view(np.uint8)).reshape(qi.shape[0] // 16, -1), "trunk8i")
            put(r, f"{src}.i8r.ws", src, s, "trunk8i")
            if (r, g) not in signs_done:
                put(r, f"signs.{g}", src, sg, "trunk8i.signs")
                signs_done.add((r, g))
        print(f"[{i + 1}/{len(srcs)}] {src} -> {g}{' (row-parallel, full K)' if rowpar else ''}", flush=True)
    for r in (0, 1):
        fs[r].close()
        json.dump({"format": "i8tb-trunk8i/1", "source_pack": os.path.realpath(a.pack), "rot": a.rot,
                   "layout": "int8 [N, K] preshuffled (mtp8::preshuffle) + f32 [N] row scale (fp16 values), "
                             f"W' = (W * signs) @ H_{HKS[a.rot]} blockwise along the FULL K (i8tq r8); signs per input group",
                   "bytes": os.path.getsize(os.path.join(a.out, f"rank{r}", "trunk8i.pack")), "records": idx[r]},
                  open(os.path.join(a.out, f"rank{r}", "trunk8i.json"), "w"), indent=1)


def check(a):
    import torch
    import i8tq as Q
    base = Base(a.pack)
    ov = [json.load(open(os.path.join(a.out, f"rank{r}", "trunk8i.json"))) for r in (0, 1)]
    rec = [{x["name"]: x for x in o["records"]} for o in ov]
    rot = ov[0].get("rot", "had2048")
    assert all(o.get("rot", "had2048") == rot for o in ov), "ranks disagree on rot"
    assert a.rot in (None, rot), f"--rot {a.rot} but the overlay was built {rot}"
    hk = HKS[rot]
    print(f"overlay rot {rot} (H block {hk})", flush=True)
    mm = [np.memmap(os.path.join(a.out, f"rank{r}", "trunk8i.pack"), np.uint8, "r") for r in (0, 1)]

    def load(r, name, dt):
        x = rec[r][name]
        st = x["storage"]
        b = np.asarray(mm[r][st["data_off"]:st["data_off"] + st["length"]])
        assert hashlib.sha256(b.tobytes()).hexdigest() == st["sha256"], name
        return b.view(dt).reshape(x["shape"])

    fails, n, srcs = [], 0, plan(a.pack)
    ctl = {"swap": 0, "flip": 0, "signs": 0, "rot": 0}
    for i, src in enumerate(srcs):
        g = group_of(src)
        if src.endswith(ROWPAR):
            Wf = np.concatenate([base.bf16(0, src)[0], base.bf16(1, src)[0]], 1)
            Wq = Q.w_i8r(Q.rot(torch.from_numpy(Wf), Q.signs(g, Wf.shape[1], "cpu"), hk)).numpy()
            K = Wf.shape[1] // 2
            want = [Wq[:, :K], Wq[:, K:]]
        else:
            want = [Q.w_i8r(Q.rot(torch.from_numpy(base.bf16(r, src)[0]),
                                  Q.signs(g, 2048, "cpu"), hk)).numpy() for r in (0, 1)]
        got = []
        for r in (0, 1):
            N, K = want[r].shape
            qi = R.unshuffle(load(r, f"{src}.i8r.w", np.int8).reshape(-1), N, K)
            s = load(r, f"{src}.i8r.ws", np.float32)
            got.append((qi, s))
            ok = np.array_equal(qi.astype(np.float32) * s[:, None], want[r])
            n += 1
            if not ok:
                fails.append(f"{src} rank{r}")
        # controls on every 10th record (each must FAIL the law)
        if i % 10 == 0:
            q0, s0 = got[0]
            if want[1].shape == want[0].shape:
                ctl["swap"] += int(not np.array_equal(got[1][0].astype(np.float32) * got[1][1][:, None], want[0]))
            qf = q0.copy()
            qf[0, 0] = qf[0, 0] + 1 if qf[0, 0] < 127 else 126
            ctl["flip"] += int(not np.array_equal(qf.astype(np.float32) * s0[:, None], want[0]))
            Kf = want[0].shape[1] * (2 if src.endswith(ROWPAR) else 1)
            alt = Q.w_i8r(Q.rot(torch.from_numpy(base.bf16(0, src)[0] if not src.endswith(ROWPAR) else Wf),
                                Q.signs(g + "x", Kf, "cpu"), hk)).numpy()[:, :want[0].shape[1]]
            ctl["signs"] += int(not np.array_equal(alt, want[0]))
            # I8-TRUNK-B6: the other block law (had2048 <-> had128) must fail too
            W0 = base.bf16(0, src)[0] if not src.endswith(ROWPAR) else Wf
            alt2 = Q.w_i8r(Q.rot(torch.from_numpy(W0), Q.signs(g, Kf, "cpu"),
                                 128 if hk == 2048 else 2048)).numpy()[:, :want[0].shape[1]]
            ctl["rot"] += int(not np.array_equal(alt2, want[0]))
        print(f"[{i + 1}/{len(srcs)}] {src}: {'ok' if not fails or not fails[-1].startswith(src) else 'FAIL'}", flush=True)
    for r in (0, 1):
        for name, x in rec[r].items():
            if name.startswith("signs."):
                g = name[6:]
                sg = load(r, name, np.float32)
                full_k = sg.size * (2 if g.endswith((".gdn.out", ".qsa.o")) else 1)
                want_sg = Q.signs(g, full_k, "cpu").numpy()
                want_sg = want_sg[r * sg.size:(r + 1) * sg.size] if full_k > sg.size else want_sg
                n += 1
                if not np.array_equal(sg, want_sg):
                    fails.append(name)
    nctl = (len(srcs) + 9) // 10
    print(json.dumps({"records_checked": n, "fails": fails, "controls_failed_as_required": ctl, "of": nctl}))
    print("I8R PACK CHECK " + ("PASS" if not fails and ctl["flip"] == nctl and ctl["signs"] == nctl and ctl["rot"] == nctl else "FAIL"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "check"])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rot", choices=sorted(HKS), default=None,
                    help="build: default had2048; check: must match the manifest's rot (default: read it)")
    a = ap.parse_args()
    if a.mode == "build" and a.rot is None:
        a.rot = "had2048"
    {"build": build, "check": check}[a.mode](a)
