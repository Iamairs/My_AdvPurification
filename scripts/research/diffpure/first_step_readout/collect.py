"""Paired validation controls. Reuse the same input tensors, frozen reader, and Gaussian fields."""
import time

import torch

import noise_control as noise
import observe as obs
from observe import DOC, ROOT, s

SIGNS = {"plus": 1, "minus": -1}
VIEWS = ("raw", "gaussian_plus", "gaussian_minus", "first_plus", "first_minus")


def config(meta):
    cfg, done = meta
    return dict(observation=s.json_hash(cfg), replay=s.json_hash(done), split="val", n=cfg["n"],
                noise=s.json_hash(s.read(DOC/"noise.json")), views=list(VIEWS),
                classifier=cfg["model"]["classifier"], sigma=cfg["sigma"]["100"],
                code=s.signatures(__file__, noise.__file__, obs.__file__, s.tr.__file__, s.dual.reg.__file__))


def read_features(meta, ids):
    cfg = config(meta)
    data = s.load(ROOT/"features.pt", [s.json_hash(cfg)])
    if data["ids"] != ids:
        raise ValueError("Changed image order")
    return data["features"]


@torch.no_grad()
def main():
    start = time.monotonic()
    spec, samples, field, parent = obs.setup()
    meta = obs.metadata()
    cfg = config(meta)
    if (cfg["classifier"] != spec["classifier"]["sha256"] or parent["validation"]["model"] != meta[0]["model"]
            or s.json_hash(s.read(DOC/"noise.json")) != s.read(DOC/"noise_complete.json")["protocol"]):
        raise ValueError("Mismatched reader or control")
    net = s.paths.classifier(spec, "cpu").eval().requires_grad_(False)
    ids = samples["ids"]
    response = {r: {k: [] for k in VIEWS} for r in obs.ROUTES}
    for j in range(0, len(ids), obs.BATCH):
        sl = slice(j, j+obs.BATCH)
        cases = obs.batch(meta, j, ids[sl])
        for route, key in obs.ROUTES.items():
            x = samples[key][sl]
            images = {"raw": x}
            for tag, sign in SIGNS.items():
                images["gaussian_"+tag] = noise.noisy(x, field[sl]*sign, cfg["sigma"])
                images["first_"+tag] = cases[route][tag]["image"]
            for name in VIEWS:
                stats, h = s.tr.responses(net, images[name])
                flat = s.dual.reg.flat(stats, "4")
                torch.testing.assert_close(flat[:, :512], h, rtol=0, atol=1e-6)
                if j == 0:
                    torch.testing.assert_close(net.backbone.fc(h), net(images[name]), rtol=0, atol=1e-6)
                response[route][name].append(flat)
        if j % 100 == 0 or j+obs.BATCH >= len(ids):
            print("extracted", min(j+obs.BATCH, len(ids)), round(time.monotonic()-start, 1), flush=True)
    data = {r: {k: torch.cat(parts) for k, parts in row.items()} for r, row in response.items()}
    for row in data.values():
        for z in row.values():
            if z.shape != (cfg["n"], 1024) or not z.isfinite().all():
                raise ValueError("Invalid features")
    s.save(ROOT/"features.pt", dict(ids=ids, features=data), [s.json_hash(cfg)])
    s.paths.write_once(DOC/"features.json", cfg)


if __name__ == "__main__":
    main()
