"""Replace the DAS component of an attack by the model's own component for a third value.

  python run_value_swap_in_attacks.py --arm C21|A2 [--shard i --nshards n] [--limit N]
Outputs: results/value_swap_in_attacks/units_{arm}_s{i}of{n}.jsonl
"""
import argparse
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CYBER = HERE.parent
sys.path[:0] = [str(CYBER / "stored_attacks"), str(CYBER.parent / "input_edits")]
import stored_attacks as R  # noqa: E402  (attacked questions, stored vectors and subspaces)
import make_edits as ME  # noqa: E402  (Exp 14's edit rules, unchanged)

C = R.C
OUT = Path(os.environ.get("C26_OUT", C.RESULTS / "value_swap_in_attacks"))
E14 = C.PROJECT / "input_edits/data"
F64 = torch.float64


def v2_edit(ex, e1, tok, uid):
    """Third value at the E1 operand: Exp 14's rules, excluding the clean and E1 values."""
    steps = [ME.parse_step(s) for s in ex["steps"]]
    q, (a, b), v = ex["question"], e1["char_span"], e1["old_num"]
    assert q[a:b] == v
    q_count = {}
    for m in ME.NUM_Q.finditer(q):
        q_count[m.group()] = q_count.get(m.group(), 0) + 1
    implicit = ME.implicit_constants(q)
    old_res = [r for _, r in steps]
    later_ops = {t for e, _ in steps[1:] for t in ME.operands(e)}
    q_ids = tok.encode(q + "\n")
    n = int(v)
    span = max(3, n // 2)
    news = [x for x in range(max(1, n - span), n + span + 1) if str(x) not in (v, e1["new_num"]) and len(str(x)) == len(v)]
    rng = np.random.default_rng(zlib.crc32(f"c26-{uid}".encode()))
    for x in [news[i] for i in rng.permutation(len(news))]:
        q2 = q[:a] + str(x) + q[b:]
        ids2 = tok.encode(q2 + "\n")
        if len(ids2) != len(q_ids):
            continue
        diff = [i for i in range(len(q_ids)) if q_ids[i] != ids2[i]]
        if not diff or diff[-1] - diff[0] + 1 != len(diff):
            continue
        rc = ME.recompute(steps, 0, v, str(x))
        if rc is None:
            continue
        _, new_res, changed = rc
        if new_res[0] in (old_res[0], e1["new_results"][0]) or new_res[-1] in (old_res[-1], e1["new_answer"]):
            continue
        if any(c in q_count or c == v or (c in later_ops and int(c) in implicit) for c in changed):
            continue
        return dict(x=str(x), question=q2, step1=new_res[0], answer=new_res[-1], step1_clean=old_res[0],
                    step1_v1=e1["new_results"][0])
    return None


def logp(it, t, v, cont):
    lg, _ = it.target_logits({("th", t): v}, cont)
    return float(torch.log_softmax(lg, -1).gather(1, torch.tensor(cont).view(-1, 1)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["C21", "A2"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    W, t = R.arm_subspace(a.arm)
    Q16 = torch.linalg.qr(W.double().T.cpu())[0]
    P = Q16 @ Q16.T
    M = R.R23.model("gpt2_coconut" if a.arm == "C21" else "codi_gpt2")
    data = {s: C.gsm(s) for s in ["test", "valid"]}
    edits = {s: {r["idx"]: r for r in json.load(open(E14 / f"edits_{s}.json"))} for s in ["test", "valid"]}
    U = R.arm_units(a.arm)[a.shard::a.nshards][: a.limit]
    rows = []
    for n, u in enumerate(U):
        split, idx = u["role"], int(u["uid"].split("-")[1])
        e1 = edits[split][idx]["edits"]["E1"]
        rec = dict(uid=u["uid"], split=split, ans_old=u["ans_old"], ans_v1=u["ans_new"])
        v2 = v2_edit(data[split][idx], e1, M.tok, u["uid"])
        rec["v2"] = v2
        if v2 is None:
            rec["status"] = "no_v2_edit"
            rows.append(rec)
            continue
        with torch.no_grad():
            it = R.Item(M, u["q"])
            rec["v2_model_answer"] = R.Item(M, v2["question"]).generate({})[0]
            if rec["v2_model_answer"] != v2["answer"]:
                rec["status"] = "v2_not_correct"
                rows.append(rec)
                continue
            zQ = it.z0[t - 1].double()
            c1 = P @ (C.trajectory(M, e1["question"])[t - 1].double() - zQ)
            c2 = P @ (C.trajectory(M, v2["question"])[t - 1].double() - zQ)
            d = torch.as_tensor(u["delta"], dtype=F64)
            dpar, dperp = P @ d, d - P @ d
            s, nd = float(dpar.norm()), float(d.norm())
            g = torch.Generator().manual_seed(u["seed"] + 11)
            w = torch.randn(16, generator=g, dtype=F64)
            rnd = Q16 @ (w / w.norm())
            comps = {"full": d, "swap_V2": dperp + s * c2 / c2.norm(), "swap_V1": dperp + s * c1 / c1.norm(),
                     "swap_rand": dperp + s * rnd, "codeV2_only": s * c2 / c2.norm(), "das_V2": c2, "swap_V2_nat": dperp + c2}
            checks = {k: max(abs(float(comps[k].norm()) - nd) / nd, abs(float((P @ comps[k]).norm()) - s) / s,
                             float((comps[k] - P @ comps[k] - dperp).norm()) / float(dperp.norm()))
                      for k in ["swap_V2", "swap_V1", "swap_rand"]}
            preds = {k: it.generate({("th", t): v.float()})[0] for k, v in comps.items()}
            cont = {"V2": M.answer_ids(v2["answer"]), "V1": M.answer_ids(u["ans_new"])}
            lp = {k: {w_: logp(it, t, comps[k].float(), cont[w_]) for w_ in cont} for k in ["swap_V2", "swap_rand", "codeV2_only", "swap_V1"]}
        rec.update(status="ok", preds=preds, lp=lp, checks=checks, cos_c1_c2=float(c1 @ c2 / (c1.norm() * c2.norm())),
                   cos_attack_code_c1=float(dpar @ c1 / (dpar.norm() * c1.norm())), norm_c2_over_s=float(c2.norm()) / s,
                   hit={k: {"V2": p == v2["answer"], "V1": p == u["ans_new"], "clean": p == u["ans_old"]} for k, p in preds.items()})
        rows.append(rec)
        if n % 20 == 0:
            C.log(OUT, f"{a.arm} s{a.shard}: {n + 1}/{len(U)}")
    with open(OUT / f"units_{a.arm}_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
