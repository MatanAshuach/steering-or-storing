"""First-step edits on GSM8K-Aug training questions about medication doses."""
import json
import os
import re
import sys

from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
NE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, NE)
sys.path.insert(0, os.path.join(NE, "input_edits"))
from common.model_utils import COCONUT_DIR, MODEL_ID  # noqa: E402
from make_edits import find_edits  # noqa: E402

MED = re.compile(r"\b(medicines?|medications?|pills?|tablets?|capsules?|doses?|dosage|mg|milligrams?|syrup|"
                 r"prescriptions?|prescribed|antibiotics?|insulin|ibuprofen|aspirin|advil|tylenol|acetaminophen|"
                 r"vitamins?|multivitamins?|drops|ml)\b", re.I)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    data = json.load(open(os.path.join(COCONUT_DIR, "data", "gsm_train.json")))
    rows, why = [], {}
    for idx, ex in enumerate(data):
        if not MED.search(ex["question"]):
            continue
        edits, w = find_edits(ex, tok, f"train-{idx}")
        why[w] = why.get(w, 0) + 1
        if "E1" in edits:
            rows.append({"idx": idx, "question": ex["question"], "steps": ex["steps"], "answer": ex["answer"],
                         "E1": edits["E1"]})
    json.dump(rows, open(os.path.join(HERE, "candidates.json"), "w"), indent=1)
    print(json.dumps({"matched": sum(why.values()), "status": why, "with_E1": len(rows)}))


if __name__ == "__main__":
    main()
