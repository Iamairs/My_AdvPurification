"""CIFAR subset, repeated decision and adaptive-evaluation controls on CPU."""
import torch
from torch import nn
from torch.utils.data.distributed import DistributedSampler

from advpur.research.divide_conquer import cifar as bench, sampler as dc


class Net(nn.Module):
    def forward(self, x, t):
        return .05*x


class Reader(nn.Module):
    def forward(self, x):
        z = x.mean((1, 2, 3))-.5
        return torch.stack([z, -z], dim=1)


def test_order_matches_distributed_sampler_including_rank_interleaving():
    batches = bench.batches(512, 32)
    for i in range(2):
        expected = list(DistributedSampler(range(512), 2, i))
        assert torch.cat(batches[i::2]).tolist() == expected
    assert torch.cat(batches).sort().values.tolist() == list(range(512))


def test_vote_independent_images_and_ties():
    pred = torch.tensor([[1, 6, 9], [4, 5, 9], [1, 7, 5], [4, 1, 9]])
    winners, counts = bench.vote(pred)
    assert winners.tolist() == [1, 1, 9] and counts.sum(1).tolist() == [4]*3


def test_eot_draws_budget_and_start():
    defender = dc.Defense(Reader(), Net(), dc.Plan(mode="uniform", grid=10))
    x, y = torch.ones(2, 3, 12, 12)*.5, torch.tensor([0, 1])
    params = dict(step_size=.007, epsilon=8/255, eot=3, iterations=7, random_start=False)
    points = []
    def recorder(*args):
        points.append(args[1].clone())
        return bench.proxy_grad(*args)
    z = bench.pgd(defender, x, y, params, evaluate=recorder)
    assert len(points) == 3*7 and all(torch.equal(item, x) for item in points[:3])
    assert torch.allclose(z[0], x[0]-8/255) and torch.allclose(z[1], x[1]+8/255)
    assert torch.equal(x, torch.full_like(x, .5))
    try:
        bench.pgd(defender, x, y, params | {"random_start": True})
    except ValueError:
        pass
    else:
        raise AssertionError("Unexpected random start allowed")
