"""StripBlock must start as identity AND be able to learn.
Run: python -m pytest tests/test_strip_block.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.model.neck import StripBlock


def test_identity_at_init():
    torch.manual_seed(0)
    blk = StripBlock(32, k=5)
    x = torch.randn(2, 32, 16, 16)
    assert torch.allclose(blk(x), x)


def test_gradients_reach_branch_at_init():
    # Bug: with ReLU on the branch, out == 0 at init and ReLU'(0) == 0, so these grads were all 0.
    torch.manual_seed(0)
    blk = StripBlock(32, k=5)
    x = torch.randn(2, 32, 16, 16)
    (blk(x) * torch.randn_like(x)).sum().backward()
    for name in ("norm_h", "norm_v"):
        norm = getattr(blk, name)
        assert norm.weight.grad.abs().sum() > 0, name
        assert norm.bias.grad.abs().sum() > 0, name


def test_one_step_moves_off_identity():
    torch.manual_seed(0)
    blk = StripBlock(32, k=5)
    x = torch.randn(2, 32, 16, 16)
    opt = torch.optim.SGD(blk.parameters(), lr=0.1)
    (blk(x) * torch.randn_like(x)).sum().backward()
    opt.step()
    assert not torch.allclose(blk(x), x)


def test_no_relu_on_branch():
    assert not any(isinstance(m, torch.nn.ReLU) for m in StripBlock(32).modules())
