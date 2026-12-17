#!/usr/bin/env python3
"""INK-ROT: the requantized trunk overlays of the per-row W8A8 prefill arms (`--ink-num`), beside the served
trunk8 overlay (never loaded by the default: the engine reads one only under `--ink-num i8c` / `r<B>`).

For the TILE projections the per-row GEMM runs (the 20 local layers' q / r / gate / k / v / o_proj, each rank's
record; the sink and the global layers keep the served overlay / bf16) it reads the bf16 source through the
base pack's extents (sha256-bound, as INK14's `--trunk8`), applies the K-axis transform

    W' = (W o sg) H_B / sqrt(B)   per B-wide block of K   (`--rot h128 | h256`; `none` = W)

with sg = +-1 a channel from `--seed` (written to the overlay: the quantizer reads the same vector), and writes
  form b: int8 RNE a (column, 32-k block) + bf16 scale = the smallest bf16 >= amax / 127 (INK14's law);
  form c: int8 RNE a column over the whole K + one f32 scale amax / 127 (INK-NUM `_c`).
Format `inkrot-overlay/1`: manifest.json {rot, block, forms, seed, signs: {K: file offset}, tensors: [...]},
rank<r>/inkrot.bin. Each record: codes_b / scales_b / codes_c / scales_c offsets + sha256s, and the relative
dequant error of each form vs the TRANSFORMED f32 weight.

  build_inkrot_overlay.py --checkpoint /mnt/nvme/models/Inkling-2-Mini-nvfp4 --base /mnt/nvme/models/ink2-pack-nv \\
      --out /mnt/nvme/saber-packs/ink2-inkrot-h256 --rot h256 [--forms b,c] [--seed 1234]
"""
import argparse, hashlib, json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_inkling2_pack import Ckpt, bf16_f32, quant_trunk8  # noqa: E402

FORMAT = "inkrot-overlay/1"
F32 = np.float32
TILE = ("q_proj", "r_proj", "gate_proj", "k_proj", "v_proj", "o_proj")
GLOBAL = (5, 11, 17, 23)


def signs(K, seed):
    """+-1 a channel (f32), the same law the analysis used: numpy PCG64(seed + K)"""
    r = np.random.Generator(np.random.PCG64(seed + K))
    return (r.integers(0, 2, K) * 2 - 1).astype(F32)


def hadamard(B):
    H = np.ones((1, 1))
    while H.shape[0] < B:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(B)


def transform(w, rot, sg):
    if rot == "none":
        return w.astype(np.float64)
    B = int(rot[1:])
    rows, K = w.shape
    x = (w.astype(np.float64) * sg[None, :]).reshape(rows, K // B, B)
    return (x @ hadamard(B)).reshape(rows, K)


def quant_col(w):
    am = np.abs(w).max(axis=1)
    s = np.maximum(am / 127.0, 1e-30).astype(F32)
    q = np.clip(np.rint(w / s.astype(np.float64)[:, None]), -127, 127).astype(np.int8)
    return q, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--base", required=True, help="the base pack (its rank<r>/dense.json extents)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rot", choices=("none", "h128", "h256"), required=True)
    ap.add_argument("--forms", default="b,c")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    if not os.path.realpath(a.out).startswith("/mnt/nvme/saber-packs/"):
        raise SystemExit("--out: overlays go under /mnt/nvme/saber-packs/")
    forms = a.forms.split(",")
    ck = Ckpt(a.checkpoint)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    recs, sgn = [], {}
    for K in (2304, 1536):
        sgn[K] = signs(K, a.seed)
    for r in (0, 1):
        os.makedirs(os.path.join(a.out, f"rank{r}"), exist_ok=True)
        dense = json.load(open(os.path.join(a.base, f"rank{r}", "dense.json")))
        path = os.path.join(a.out, f"rank{r}", "inkrot.bin")
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        off = 0

        def put(b):
            nonlocal off
            o = off
            os.pwrite(fd, b, o)
            off = o + ((len(b) + 4095) // 4096) * 4096
            return o, hashlib.sha256(b).hexdigest()

        sg_off = {}
        for K in (2304, 1536):
            sg_off[str(K)] = put(sgn[K].tobytes())[0]
        for d in dense:
            name = d["tensor"]
            if ".self_attn." not in name or not name.endswith(".weight"):
                continue
            tail = name.split(".self_attn.", 1)[1][: -len(".weight")]
            L = int(name.split(".layers.", 1)[1].split(".")[0])
            if tail not in TILE or L in GLOBAL:
                continue
            fdc = ck.fds[d["file"]]
            h = hashlib.sha256()
            parts = []
            for i in range(d["count"]):
                bb = os.pread(fdc, d["length"], d["offset"] + i * d["stride"])
                h.update(bb)
                parts.append(bb)
            if h.hexdigest() != d["sha256"]:
                raise SystemExit(f"{name} rank {r}: the base extent's sha256 does not match")
            raw = np.frombuffer(b"".join(parts), np.uint16)
            shape = ck.t[name][3]
            rows = shape[0] // 2 if d["count"] == 1 else d["count"]
            cols = raw.size // rows
            w = bf16_f32(raw).reshape(rows, cols)
            wt = transform(w, a.rot, sgn[cols])
            rec = {"tensor": name, "rank": r, "rows": rows, "cols": cols, "src_sha256": d["sha256"]}
            nrm = max(float((wt ** 2).sum()), 1e-30)
            if "b" in forms:
                codes, sbits = quant_trunk8(wt)
                deq = codes.astype(np.float64) * bf16_f32(sbits).astype(np.float64).repeat(32, axis=1)
                rec["relrms_b"] = float((((deq - wt) ** 2).sum() / nrm) ** 0.5)
                rec["codes_b"], rec["codes_b_sha256"] = put(codes.tobytes())
                rec["scales_b"], rec["scales_b_sha256"] = put(sbits.astype("<u2").tobytes())
            if "c" in forms:
                qc, sc = quant_col(wt)
                deq = qc.astype(np.float64) * sc.astype(np.float64)[:, None]
                rec["relrms_c"] = float((((deq - wt) ** 2).sum() / nrm) ** 0.5)
                rec["codes_c"], rec["codes_c_sha256"] = put(qc.tobytes())
                rec["scales_c"], rec["scales_c_sha256"] = put(sc.astype("<f4").tobytes())
            recs.append(rec)
        os.ftruncate(fd, off)
        os.close(fd)
        print(f"rank {r}: {sum(1 for x in recs if x['rank'] == r)} tensors, {off / 1e9:.3f} GB, {time.time() - t0:.0f}s",
              flush=True)
    summ = {f: {"mean": float(np.mean([x[f"relrms_{f}"] for x in recs])),
                "max": float(np.max([x[f"relrms_{f}"] for x in recs]))} for f in forms}
    man = {"model": "inkling2_loop", "format": FORMAT, "rot": a.rot, "block": 0 if a.rot == "none" else int(a.rot[1:]),
           "forms": forms, "seed": a.seed, "signs": sg_off, "base_pack": os.path.realpath(a.base),
           "checkpoint": a.checkpoint, "tensors": recs, "relrms": summ,
           "built": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1)}
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(json.dumps({"tensors": len(recs), "relrms": summ}), flush=True)


if __name__ == "__main__":
    main()
