import torch
from torch import nn

from advpur.research.diffpure.sar_residual_design import cohort, compare, model, protocol
from advpur.research.diffpure.sar_residual_design.train import Trial


class FakeProcess:
    alphas_cumprod = [1 - (k + 1) / 2000 for k in range(120)]

    @staticmethod
    def q_sample(x, t, noise):
        return x + (1.0 + t.float())[:, None, None, None] * noise * 1e-4

    @staticmethod
    def p_mean_variance(net, state, t, clip_denoised):
        return {"pred_xstart": net(state, t)}


class FakeSampler(nn.Module):
    def __init__(self):
        super().__init__()
        self.sampler = "ddim"
        self.sampling = {"ddim_eta": 0.0}
        self.steps, self.noise_steps = 20, 120
        self.process = FakeProcess()
        self.calls = []

    def noise_model(self, x, t):
        self.calls.append(int(t[0]))
        return 0.995 * x

    def _reverse(self, x, denoised_fn):
        for step in model.mechanism.schedule(self)[0]:
            x = denoised_fn(self.noise_model(x, torch.tensor([step])))
        return x


def test_shared_generate_matches_standalone_and_has_input_gradient():
    pur = FakeSampler()
    x = torch.rand(2, 1, 12, 12, requires_grad=True)
    z = torch.randn_like(x)
    mixers = {kind: (model.LocalMixer(torch.zeros(6), torch.ones(6)), Trial("fixed", 1, pair=kind))
              for kind in model.PAIRS}
    images, paths, _ = compare.local(pur, x, z, mixers)
    assert pur.calls == [1, 1, *model.mechanism.schedule(pur)[0]]
    for kind, (net, trial) in mixers.items():
        pur.calls.clear()
        image = model.ResidualPurifier(pur, net, kind)(x, z)
        assert len(pur.calls) == {"filter": 0, "weak": 2}.get(kind, 22)
        torch.testing.assert_close(image, images[kind], rtol=0, atol=0)
    assert torch.autograd.grad(images["standard"].mean(), x)[0].norm() > 0
    torch.testing.assert_close(images["S"], (paths.plain + paths.dp).clamp(0, 1))


def test_output_measures_and_routes():
    x = torch.rand(3, 1, 12, 12)
    nets = {k: nn.Sequential(nn.Flatten(), nn.Linear(144, 10)) for k in cohort.READERS}
    pieces = [compare.evaluate(nets, {"input": a}, a, a) for a in x.split(2)]
    outputs = compare.merge(pieces)["input"]
    assert list(outputs["quality"].shape) == [3, 4]
    assert outputs["pred"].shape == (3, 4)
    assert outputs["quality"][:, 0].abs().sum() == 0 and outputs["change"].sum() == 0
    assert len(set(cohort.routes())) == 25 and cohort.routes()[0] == "clean"
    assert protocol.setup()[1]["epochs"] == 20
