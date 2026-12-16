"""Proposition 2: the repulsion gradient reaches neighbours through
aggregation with zero mass under the split-space objective."""
import torch

from hwssdcl.losses.split_space import SplitSpaceLoss


def test_repulsion_gradient_does_not_flow_through_propagator():
    torch.manual_seed(0)
    # Four ego anchors and their negatives, in a 6-dim space, all unit norm.
    U = torch.nn.functional.normalize(torch.randn(4, 6, requires_grad=True), dim=-1)
    # Positives are the propagated views; by Proposition 2 these must
    # receive no repulsion-gradient.
    P1 = torch.nn.functional.normalize(torch.randn(4, 6, requires_grad=True), dim=-1)
    P2 = torch.nn.functional.normalize(torch.randn(4, 6, requires_grad=True), dim=-1)

    negs = [U[torch.arange(4) != i] for i in range(4)]
    loss = SplitSpaceLoss(tau_r=0.5, lam=1.0)
    out = loss(P1, P2, U, negs)
    # Backward through repulsion ONLY (manually recompute and inspect)
    rep = out.repulsion
    grads = torch.autograd.grad(rep, [U, P1, P2], retain_graph=True,
                                allow_unused=True)
    grad_U, grad_P1, grad_P2 = grads
    assert grad_U is not None and grad_U.abs().sum() > 0
    # Propagated-space tensors receive NO repulsion gradient:
    assert grad_P1 is None or grad_P1.abs().sum() == 0
    assert grad_P2 is None or grad_P2.abs().sum() == 0
