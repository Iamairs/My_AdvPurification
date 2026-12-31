import torch
from torch import nn
from torch.nn import functional as F

from advpur.research.agdm import trades


def test_inner_training_does_not_use_labels_or_accumulate_param_grads():
    model = nn.Sequential(nn.Flatten(), nn.Linear(64, 3)).eval()
    x = torch.rand(9, 1, 8, 8)
    y = torch.arange(9) % 3
    plan = dict(epsilon=8/255, step_size=2/255)
    torch.manual_seed(51)
    a = trades.pgd(model, x, y, plan, kl=True, steps=5)
    torch.manual_seed(51)
    b = trades.pgd(model, x, (y+1)%3, plan, kl=True, steps=5)
    assert torch.equal(a, b)
    clean, paired = trades.translate(x, a, 2)
    for view in (paired, trades.mixed(model, clean, paired, y, 8/255),
                 trades.pgd(model, clean, y, plan, kl=False, steps=5)):
        assert view.min() >= 0 and view.max() <= 1 and not view.requires_grad
        assert 0 < (view-clean).abs().max() <= 8/255+1e-6
    assert all(p.grad is None for p in model.parameters())


def test_outer_kl_uses_clean_distribution_as_first_argument():
    x, a, b = (torch.randn(7, 3, requires_grad=True) for _ in range(3))
    y = torch.arange(7) % 3
    total, parts = trades.objective(x, a, b, y, 6, 0.2)
    p = x.softmax(1)
    expected = F.cross_entropy(x, y)+6*(p*(p.log()-.8*a.log_softmax(1)-.2*b.log_softmax(1))).sum(1).mean()
    torch.testing.assert_close(total, expected)
    assert not parts.requires_grad
    for grad, expected_grad in zip(torch.autograd.grad(total, (x, a, b), retain_graph=True),
                                   torch.autograd.grad(expected, (x, a, b))):
        torch.testing.assert_close(grad, expected_grad)
