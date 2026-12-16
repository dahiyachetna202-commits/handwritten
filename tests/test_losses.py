"""Hand-computed sanity checks for the loss layer."""
import math

import torch

from hwssdcl.losses.decoupled import decoupled_log_sum_exp


def test_decoupled_logsumexp_matches_hand_calculation():
    u = torch.tensor([[1.0, 0.0]])
    # Three negatives at 60°, 90° and 180°
    m60  = torch.tensor([math.cos(math.pi / 3),  math.sin(math.pi / 3)])
    m90  = torch.tensor([0.0, 1.0])
    m180 = torch.tensor([-1.0, 0.0])
    negs = [torch.stack([m60, m90, m180])]

    out = decoupled_log_sum_exp(u, negs, temperature=1.0).item()
    expected = math.log(math.exp(0.5) + math.exp(0.0) + math.exp(-1.0))
    assert abs(out - expected) < 1e-5
