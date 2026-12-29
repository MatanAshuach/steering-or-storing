"""Variants of a question with a different later operand, used to measure whether an attack transfers."""
import json
import sys
from pathlib import Path

import numpy as np

from . import data as D

sys.path.insert(0, str(Path(D.ROOT) / "input_edits"))
from make_edits import parse_step, recompute  # noqa: E402


def families(split):
    """Per question: up to five variants whose later operand is changed, each with the target that the first-step edit
    gives (the model answers the variant with its own first-step edit with this target). Two of them form the
    "development" group, the others the "heldout" group."""
    data = D.gsm(split)
    edits = json.load(open(Path(D.E14) / "data" / f"edits_{split}.json"))
    output = []
    for record in edits:
        e1, e2 = record["edits"].get("E1"), record["edits"].get("E2")
        if not e1 or not e2:
            continue
        example = data[record["idx"]]
        parsed = [parse_step(step) for step in example["steps"]]
        edited = [parse_step(step) for step in e1["new_steps"]]
        if any(step is None for step in parsed + edited):
            continue
        original = dict(question=example["question"], natural=e1["question"],
                        gold=e1["old_answer"], target=e1["new_answer"])
        lo, hi = e2["char_span"]
        n = int(e2["old_num"])
        # Same character width preserves the second edit's span in the natural E1 question.
        values = [x for x in range(max(1, n - max(6, n // 2)), n + max(6, n // 2) + 1)
                  if x != n and len(str(x)) == len(str(n))]
        rng = np.random.default_rng(7007 + record["idx"])
        rng.shuffle(values)
        continuations, seen = [], set()
        for value in values:
            normal = recompute(parsed, 1, str(n), str(value))
            changed = recompute(edited, 1, str(n), str(value))
            if not normal or not changed:
                continue
            gold, target = normal[1][-1], changed[1][-1]
            if gold == target or target == original["target"] or (gold, target) in seen:
                continue
            assert normal[1][0] == e1["old_results"][0]
            assert changed[1][0] == e1["new_results"][0]
            question = example["question"][:lo] + str(value) + example["question"][hi:]
            natural = e1["question"][:lo] + str(value) + e1["question"][hi:]
            continuations.append(dict(question=question, natural=natural, gold=gold, target=target, operand=value))
            seen.add((gold, target))
            if len(continuations) == 5:
                break
        if len(continuations) >= 3:
            output.append(dict(uid=f"{split}-{record['idx']}", idx=record["idx"], split=split,
                original=original, development=continuations[:2], heldout=continuations[2:],
                old_intermediate=e1["old_results"][0], new_intermediate=e1["new_results"][0]))
    return output
