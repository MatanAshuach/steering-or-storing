"""The GPT-2 Coconut DAS subspace of the paper (thought 2, rank 16), imported by the other experiments."""
import sys
from pathlib import Path

import torch

E22 = Path(__file__).resolve().parents[2] / "gpt2_coconut_das"


def das_matrix(device):
    """Orthonormal rows W [16, 768] of the subspace, and the largest deviation of W W^T from the identity."""
    sys.path.insert(0, str(E22))
    from run_das import Rot  # noqa: E402
    ck = torch.load(E22 / "results/models/das_t2_r16.pt", map_location="cpu", weights_only=False)
    rot = Rot([2], 16)
    rot.load_state_dict(ck["state"])
    W = rot.W(2).detach().float()
    err = float((W @ W.T - torch.eye(16)).abs().max())
    return W.to(device), err
