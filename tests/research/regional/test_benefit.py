import pytest
import torch

from advpur.research.regional.benefit import (
    allocation,
    design,
    estimate,
    fit,
    normalized,
    score,
    targets,
    windows,
)


def test_patch_labels_against_additive_ground_truth():
    x = torch.rand(3, 1, 32, 32)
    y = torch.rand_like(x)
    labels = torch.tensor([0, 1, 0])

    def clf(u):
        s = u.flatten(1).mean(1)
        return torch.stack((s, -s), 1)

    masks = windows(x, 4, 4)
    torch.testing.assert_close(masks.sum(0), torch.ones_like(x[0]))
    torch.testing.assert_close(masks.flatten(1).sum(1), torch.full((16,), 64.0))
    r = targets(clf, x, y, labels, grid=4, seam=4, blur=5, tile_batch=3)
    torch.testing.assert_close(r["first"], r["last"])
    torch.testing.assert_close(
        r["benefit"].flatten(1).sum(1), score(clf(x), labels) - score(clf(y), labels)
    )
    same = targets(clf, x, x, labels, grid=4, seam=4, blur=5, tile_batch=3)
    torch.testing.assert_close(same["benefit"], torch.zeros_like(same["benefit"]))
    with pytest.raises(ValueError):
        windows(x, 3, 1)


def test_paired_regression_has_single_image_gradients():
    torch.manual_seed(919)
    s, a = [normalized(torch.randn(20, n, 8, 8)) for n in (3, 2)]
    labels = torch.cat([s[:, 1:2], s[:, :1] * a[:, :1]], 1)
    for name, n in [("structure", 3), ("change", 2), ("additive", 5), ("joint", 11)]:
        assert design(s, a, name).shape == (20, n, 8, 8)
        weight = fit(s, a, labels, name, 0.1)
        u = s.clone().requires_grad_(True)
        v = a.clone().requires_grad_(True)
        est = estimate(u, v, name, weight)
        torch.testing.assert_close(est[:1], estimate(u[:1], v[:1], name, weight))
        if name == "joint":
            c = torch.nn.functional.cosine_similarity(
                est.flatten(2), labels.flatten(2), dim=2
            )
            assert c.mean() > 0.9
            w = allocation(est[:, 1:2], (128, 128))
            torch.testing.assert_close(
                w.mean((-2, -1)), torch.zeros(20, 1), atol=1e-5, rtol=0
            )
            for g in torch.autograd.grad(w.square().mean(), (u, v)):
                assert g.isfinite().all() and g.abs().max() > 0


def test_local_value_map_keeps_appearance_and_change_differentiable():
    from advpur.research.regional.benefit import BenefitMap, layouts
    from advpur.research.regional.spatial import SpatialEvidence

    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.normalize = torch.nn.Identity()
            self.backbone = torch.nn.Module()
            net = self.backbone
            net.conv1 = torch.nn.Conv2d(1, 4, 5, 2, 2)
            net.bn1 = torch.nn.BatchNorm2d(4)
            net.relu = torch.nn.ReLU()
            net.maxpool = torch.nn.AvgPool2d(2)
            for i in range(1, 5):
                setattr(
                    net,
                    f"layer{i}",
                    torch.nn.Sequential(
                        torch.nn.Conv2d(4, 4, 3, 1 if i == 1 else 2, 1), torch.nn.SiLU()
                    ),
                )

    torch.manual_seed(175)
    x = torch.rand(2, 1, 128, 128, requires_grad=True)
    w = {"structure": torch.randn(2, 11, 1, 1), "joint": torch.randn(2, 131, 1, 1)}
    module = BenefitMap(w)
    net = SpatialEvidence().eval().requires_grad_(False)
    clf = Classifier().eval().requires_grad_(False)
    outputs = module(x, clf, net)
    ablations = layouts(outputs, (128, 128))
    torch.testing.assert_close(
        ablations["benefit_rotate"], ablations["benefit"].rot90(2, (-2, -1))
    )
    for value in ablations.values():
        assert value.shape == x.shape and value.abs().max() <= 1
        torch.testing.assert_close(
            value.mean((-2, -1)), torch.zeros(2, 1), atol=1e-5, rtol=0
        )
    g = torch.autograd.grad(ablations["modulated"].square().mean(), x)[0]
    assert g.isfinite().all() and g.abs().max() > 0
    with torch.no_grad():
        alt = module(x, clf, net(x))
        for name, v in outputs.items():
            torch.testing.assert_close(v, alt[name])
