"""Small paired EOT audit of the deployed DDIM forward (including response estimation)."""
import argparse
from pathlib import Path
import time

import torch

from collect_transport_full import (
    DEFAULT, atomic_json, file_hash, json_hash, read, resolve_path, response,
)
from transfer_transport_full import setup
from fit_transport_full import estimate, features
from score_transport_full import up
from advpur.common.attacks.pgd import pgd_eot, mean_logits


class ResponseDefense(torch.nn.Module):
    def __init__(self, pur, classifier, models, kind):
        super().__init__()
        self.pur = pur
        self.classifier = classifier
        self.predictors = models
        self.kind = kind

    def forward(self, x):
        # Draw both fields for the baseline too, keeping the DDIM stream paired.
        noise, probe = torch.randn_like(x), torch.randn_like(x)
        t = torch.full((len(x),), 179, device=x.device, dtype=torch.long)
        state = self.pur.process.q_sample(2*x-1, t, noise=noise)
        z = ((1+self.pur._reverse(state))/2).clamp(0, 1)
        if self.kind == "ddim":
            return self.classifier(z)
        q = response(self.pur.noise_model, self.pur.process, x, probe)
        f = features(x)
        if self.kind == "full":
            edit = estimate(self.predictors, "full", f, q)
        elif self.kind == "residual":
            predicted = estimate(self.predictors, "predict", f, q, 6101)
            edit = (predicted[:, -1:] - q[:, -1:]) / 255
        else:
            raise ValueError(self.kind)
        return self.classifier((z + up(edit)).clamp(0, 1))


def evaluate(out, device, count, eot, batch):
    spec, ds, indices, pur, classifier, models = setup(out, device)
    config = dict(norm="linf", epsilon=8/255, step_size=2/255, steps=20, restarts=1,
                  eot=eot, random_start=True, loss="ce")
    dest = out / f"eot{eot}_n{count}_b{batch}"
    dest.mkdir(exist_ok=True)
    ids = [ds.records[i]["output"] for i in indices[:count]]
    protocol = dict(source=json_hash(spec), code=file_hash(Path(__file__)), config=config,
                    ids=ids, batch=batch, models=read(out / "models/training.json"),
                    search_seed=30900, evaluation_seed=41900, logit_repeats=5)
    if (dest / "protocol.json").exists() and read(dest / "protocol.json") != protocol:
        raise ValueError("Incompatible EOT results")
    atomic_json(dest / "protocol.json", protocol)
    start = time.monotonic()
    for j in range(0, count, batch):
        images, labels, keys = zip(*(ds[i] for i in indices[j:min(count, j+batch)]))
        x, y = torch.stack(images).to(device), torch.tensor(labels, device=device)
        for kind in ("ddim", "full", "residual"):
            path = dest / f"{kind}_{j:03d}.json"
            if path.exists() and read(path)["ids"] == list(keys):
                continue
            net = ResponseDefense(pur, classifier, models, kind).eval()
            torch.manual_seed(20800+j)
            leaf = x.detach().requires_grad_()
            logits = net(leaf)
            grad = torch.autograd.grad(torch.nn.functional.cross_entropy(logits, y), leaf)[0]
            norms = grad.flatten(1).norm(dim=1)
            if not torch.isfinite(norms).all() or not (norms > 0).any():
                raise ValueError("Degenerate input gradients")
            torch.manual_seed(20800+j)
            with torch.no_grad():
                torch.testing.assert_close(logits.detach(), net(x), atol=1e-5, rtol=1e-5)
            torch.manual_seed(30900+j)
            adv = pgd_eot(net, x, y, config)
            predictions = {}
            for route, value in (("clean", x), ("adaptive", adv)):
                torch.manual_seed(41900+j)
                predictions[route] = mean_logits(net, value, 5).argmax(1).tolist()
            atomic_json(path, dict(ids=keys, labels=labels, predictions=predictions, grad=norms.tolist(),
                        linf=(adv-x).abs().max().item(), peak_mib=torch.cuda.max_memory_reserved(device)/2**20))
            print(j, kind, round(time.monotonic()-start, 1), torch.cuda.max_memory_reserved(device)/2**20, flush=True)
    atomic_json(dest / "complete.json", dict(seconds=time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", default=DEFAULT)
    parser.add_argument("--count", type=int, default=30, choices=range(10, 201, 10))
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--eot", type=int, choices=[2, 4, 8], default=2)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.cuda.set_device(args.device)
    torch.cuda.set_per_process_memory_fraction(.07, args.device)
    evaluate(resolve_path(args.output), args.device, args.count, args.eot, args.batch)
