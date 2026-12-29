"""Single-number input edits on GSM8K. E1 (first-step edit): change a number that is an operand of gold step 1 only, so
the first intermediate value and the answer change. E2 (later-step edit): change an operand of gold step 2 only, so
the first intermediate value is unchanged.

python make_edits.py --split test   -> data/edits_test.json
"""

import argparse
import json
import os
import re
import sys
import zlib
from fractions import Fraction

import numpy as np
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common.model_utils import COCONUT_DIR, MODEL_ID  # noqa: E402

NUM_Q = re.compile(r"(?<![\d.,])\d+(?![\d,]|\.\d)")  # standalone integer in the question text
WORD_NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                         "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
WORD_NUM.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "hundred": 100, "thousand": 1000, "twice": 2,
                 "double": 2, "half": 2, "pair": 2, "both": 2, "triple": 3, "third": 3, "quarter": 4, "fourth": 4,
                 "dozen": 12, "percent": 100, "minute": 60, "minutes": 60, "hour": 60, "hours": 24, "day": 24,
                 "days": 7, "week": 7, "weeks": 52, "month": 12, "months": 12, "year": 12, "years": 365})


def implicit_constants(q):
    """Numbers the question may express without digits (conservative superset; also 1, 2, 10, 100 always)."""
    words = re.findall(r"[a-z]+", q.lower())
    out = {WORD_NUM[w] for w in words if w in WORD_NUM} | {1, 2, 10, 100}
    if "%" in q:
        out.add(100)
    if any(w in words for w in ["hour", "hours", "minute", "minutes"]):
        out |= {24, 60}
    if any(w in words for w in ["week", "weeks", "year", "years", "day", "days", "month", "months"]):
        out |= {7, 12, 24, 30, 31, 52, 365}
    return out
TOK = re.compile(r"\d+(?:\.\d+)?|[()+\-*/]")


def parse_step(s):
    m = re.fullmatch(r"<<(.*)=(.*)>>", s.strip())
    if not m:
        return None
    expr, res = m.group(1).replace(" ", ""), m.group(2).strip()
    if not re.fullmatch(r"[\d.()+\-*/]+", expr) or not re.fullmatch(r"-?\d+(\.\d+)?", res):
        return None
    return expr, res


def evaluate(expr):
    toks = TOK.findall(expr)
    if "".join(toks) != expr:
        return None
    py = "".join(f"Fraction('{t}')" if t[0].isdigit() else t for t in toks)
    try:
        return eval(py, {"Fraction": Fraction, "__builtins__": {}})
    except Exception:
        return None


def operands(expr):
    return [t for t in TOK.findall(expr) if t[0].isdigit()]


def as_int_str(fr):
    return str(fr.numerator) if fr.denominator == 1 else None


def single_ids(tok, v):
    return sorted({e[0] for s in (v, " " + v) for e in [tok.encode(s)] if len(e) == 1})


def recompute(steps, j, n, n_new):
    """Replace literal n in step j by n_new, then propagate changed results by operand replacement."""
    exprs = [e for e, _ in steps]
    old_res = [r for _, r in steps]
    changed = {}  # old result string -> new result string
    new_res = []
    for i, e in enumerate(exprs):
        toks = TOK.findall(e)
        if i == j:
            toks = [n_new if t == n else t for t in toks]
        toks = [changed.get(t, t) if t[0].isdigit() and i > j else t for t in toks]
        val = evaluate("".join(toks))
        if val is None:
            return None
        s = as_int_str(val)
        if s is None or val < 0:
            return None
        new_res.append(s)
        exprs[i] = "".join(toks)
        if s != old_res[i]:
            changed[old_res[i]] = s
    return exprs, new_res, changed


def find_edits(ex, tok, key):
    steps = [parse_step(s) for s in ex["steps"]]
    if len(steps) < 2 or any(s is None for s in steps):
        return {}, "parse"
    for e, r in steps:
        v = evaluate(e)
        if v is None or as_int_str(v) is None or Fraction(r) != v or "." in r:
            return {}, "inexact_step"
    if steps[-1][1] != ex["answer"].replace(",", "").strip():
        return {}, "last_step_not_answer"
    q = ex["question"]
    q_nums = [(m.group(), m.start(), m.end()) for m in NUM_Q.finditer(q)]
    q_count = {}
    for v, _, _ in q_nums:
        q_count[v] = q_count.get(v, 0) + 1
    results = {r for _, r in steps}
    q_ids = tok.encode(q + "\n")
    implicit = implicit_constants(q)
    out = {}
    for kind, j in [("E1", 0), ("E2", 1)]:
        cands = []
        for v, a, b in q_nums:
            in_steps = [i for i, (e, _) in enumerate(steps) if v in operands(e)]
            if q_count[v] == 1 and in_steps == [j] and v not in results and len(v) <= 6:
                cands.append((v, a, b))
        rng = np.random.default_rng(zlib.crc32(f"{key}-{kind}".encode()))
        best = None
        for v, a, b in [cands[i] for i in rng.permutation(len(cands))] if cands else []:
            n = int(v)
            span = max(3, n // 2)
            news = [x for x in range(max(1, n - span), n + span + 1) if x != n and len(str(x)) == len(v)]
            for x in [news[i] for i in rng.permutation(len(news))]:
                q2 = q[:a] + str(x) + q[b:]
                ids2 = tok.encode(q2 + "\n")
                if len(ids2) != len(q_ids):
                    continue
                diff = [i for i in range(len(q_ids)) if q_ids[i] != ids2[i]]
                if not diff or diff[-1] - diff[0] + 1 != len(diff):
                    continue
                rc = recompute(steps, j, v, str(x))
                if rc is None:
                    continue
                exprs, new_res, changed = rc
                old_res = [r for _, r in steps]
                if new_res[j] == old_res[j] or new_res[-1] == old_res[-1]:
                    continue
                if kind == "E2" and new_res[0] != old_res[0]:
                    continue
                # unambiguous propagation: changed old values must not be question numbers or other literals
                # a later operand equal to a changed value is ambiguous if the question could also produce that number
                # from words ("half" -> 2, "dozen" -> 12, "%" -> 100, ...): reject such edits
                later_ops = {t for e, _ in steps[j + 1:] for t in operands(e)}
                if any(c in q_count or c == v or (c in later_ops and int(c) in implicit) for c in changed):
                    continue
                if len(set(old_res)) != len(old_res):
                    continue
                dec = bool(single_ids(tok, old_res[j]) and single_ids(tok, new_res[j]))
                cand = {"kind": kind, "step": j + 1, "old_num": v, "new_num": str(x), "char_span": [a, b],
                        "question": q2, "token_span": [diff[0], diff[-1] + 1],
                        "old_results": old_res, "new_results": new_res, "new_steps": [f"<<{e}={r}>>" for e, r in zip(exprs, new_res)],
                        "old_answer": old_res[-1], "new_answer": new_res[-1], "decodable": dec}
                if best is None or (dec and not best["decodable"]):
                    best = cand
                if dec:
                    break
            if best is not None and best["decodable"]:
                break
        if best is not None:
            out[kind] = best
    return out, "ok" if out else "no_eligible_number"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    data = json.load(open(os.path.join(COCONUT_DIR, "data", f"gsm_{a.split}.json")))
    rows, reasons = [], {}
    for idx, ex in enumerate(data):
        edits, why = find_edits(ex, tok, f"{a.split}-{idx}")
        reasons[why] = reasons.get(why, 0) + 1
        rows.append({"idx": idx, "n_steps": len(ex["steps"]), "edits": edits, "status": why})
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    json.dump(rows, open(os.path.join(HERE, "data", f"edits_{a.split}.json"), "w"))
    cnt = {k: sum(k in r["edits"] for r in rows) for k in ["E1", "E2"]}
    dec = {k: sum(k in r["edits"] and r["edits"][k]["decodable"] for r in rows) for k in ["E1", "E2"]}
    both = sum("E1" in r["edits"] and "E2" in r["edits"] for r in rows)
    print(json.dumps({"split": a.split, "n": len(rows), "status": reasons, "edits": cnt, "decodable": dec, "both": both}))


if __name__ == "__main__":
    main()
