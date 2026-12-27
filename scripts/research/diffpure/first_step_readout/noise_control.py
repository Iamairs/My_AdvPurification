"""Equal training data and head for raw chips vs Gaussian-only observations at exactly sigma_100."""
import time
import torch

import probes as probe
from probes import s, c, DOC, ROOT, STUDY, SEEDS

DRAW = 28126


def noisy(x, field, sigma):
    if x.shape != field.shape:
        raise ValueError("Mismatched Gaussian tensor")
    return (x+sigma*field).clamp(0, 1)


def summaries(net, image):
    return s.dual.reg.flat(s.tr.responses(net, image)[0], "4")


def get_stats(spec, source, sigma):
    train, _ = c.val.data.paired(spec, "train")
    if train["ids"] != source["ids"]:
        raise ValueError("Unpaired control training data")
    net = s.paths.classifier(spec, "cpu").eval().requires_grad_(False)
    r = torch.randn(train["raw"].shape, generator=torch.Generator().manual_seed(DRAW))
    x = noisy(train["raw"], r, sigma)
    raw = torch.cat([summaries(net, b) for b in train["raw"].split(10)])
    noise = torch.cat([summaries(net, b) for b in x.split(10)])
    # Same CPU kernels for these two fitted controls. The main probe uses its original GPU observations.
    return dict(raw=raw, gaussian=noise), s.ct.fingerprint([r])


def config(source, sigma):
    return dict(stage="development-only paired training control", sigma=sigma, n=2334, draw=DRAW, seeds=list(SEEDS),
                parent=s.json_hash(s.read(DOC/"probes.json")), train=s.json_hash(source["ids"]), batch=10,
                code=s.signatures(__file__, probe.__file__, STUDY.__file__, STUDY.emb.__file__, s.tr.__file__))


def inputs(cfg):
    return ROOT/"noise_controls.pt", [s.json_hash(cfg)]


def read_net(cfg, kind, seed):
    saved = s.load(ROOT/"noise"/f"{kind}_{seed}.pt", [s.json_hash(cfg), kind, seed])
    net = STUDY.emb.Regression(1024)
    net.load_state_dict(saved["model"], strict=True)
    return net.requires_grad_(False).eval()


def fit():
    start = time.monotonic()
    spec = s.setup("cpu")
    source = probe.source(spec)
    sigma = s.read(DOC/"observation.json")["sigma"]["100"]
    cfg = config(source, sigma)
    s.paths.write_once(DOC/"noise.json", cfg)
    file, key = inputs(cfg)
    if not s.valid(file, key):
        data, field = get_stats(spec, source, sigma)
        s.save(file, dict(data=data, field=field), key)
    pack = s.load(file, key)
    h = source["clean"]
    v = (h-h.mean(0))/(h-h.mean(0)).square().mean().sqrt()
    rows = []
    for kind, x in pack["data"].items():
        z = STUDY.emb.standardize(x, x)
        for seed in SEEDS:
            path, index = ROOT/"noise"/f"{kind}_{seed}.pt", [s.json_hash(cfg), kind, seed]
            if not s.valid(path, index):
                net, trace = STUDY.train(z, z, v, seed, "mlp")
                s.save(path, dict(model=net.state_dict(), trace=trace), index)
            net = read_net(cfg, kind, seed)
            digest = s.ct.fingerprint(list(net.encoder.parameters())+list(net.head.parameters()))
            history = s.load(path, index)["trace"]
            rows.append(dict(kind=kind, seed=seed, state=digest, epochs=history[-1]["epoch"], loss=history[-1]["loss"]))
            print(kind, seed, round(time.monotonic()-start, 1), flush=True)
    s.write_rows(DOC/"noise_train.csv", rows)
    s.paths.write_once(DOC/"noise_complete.json", dict(protocol=s.json_hash(cfg), field=pack["field"],
                     inputs={k: s.ct.fingerprint([v]) for k, v in pack["data"].items()}, trace=s.sha(DOC/"noise_train.csv")))


if __name__ == "__main__":
    fit()
