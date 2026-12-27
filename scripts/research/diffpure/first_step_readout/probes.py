"""Frozen-feature probes using clean SOC training examples only. Never fit the diffusion model or the classifier."""
import hashlib
import time

import torch

import observe as obs
from observe import ROOT, DOC, s, c
from advpur.research.diffpure.shared_restore import replacement

STUDY = s.dual.fit.study
SEEDS = (2501, 2502, 2503)
CONTROLS = ("full", "means", "std", "within", "center", "shuffle")
SHUFFLE = 28125


def fingerprints(x):
    return {hashlib.sha256(z.contiguous().numpy().tobytes()).hexdigest() for z in x}


def verify_chips(a, b):
    result = {}
    for key, fn in (("relative", lambda x: x.split("/", 1)[1]), ("basename", lambda x: x.split("/")[-1])):
        train, val = ({fn(z) for z in pack["ids"]} for pack in (a, b))
        result[key] = len(train & val)
    result["pixels"] = len(fingerprints(a["raw"]) & fingerprints(b["raw"]))
    if result["relative"] or result["pixels"]:
        raise ValueError("Identical chip in training and validation")
    return result


def source(spec):
    """Load precisely the observation and teacher used by the original network."""
    parent = s.read(s.PRIOR/"capacity_42026_eval.json")
    mlp = s.read(s.PRIOR/"matched_readers_capacity.json")
    if mlp["inputs"]["capacity_42026_eval"] != s.json_hash(parent) or parent["source"] != s.PARENT:
        raise ValueError("Wrong clean observation archive")
    record = s.load(s.ct.ROOT/"evaluation/varied_42026_100_train.pt", [s.json_hash(parent), "varied", 100, "train"])
    clean = s.dual.fetch(spec, "train", "clean")
    if (clean["ids"] != record["ids"] or s.json_hash(record["ids"]) != mlp["train"]
            or not torch.equal(clean["y"], record["y"]) or len(set(record["ids"])) != 2334):
        raise ValueError("Unpaired observation/target")
    x = s.dual.reg.flat(record["stats"]["clean"], "4")
    h = clean["deep"][:, 0]
    if x.shape != (2334, 1024) or h.shape != (2334, 512):
        raise ValueError("Unexpected feature width")
    reader, identity = s.dual.readout(spec, "cpu")
    torch.testing.assert_close(x.mean(0), reader.mean, atol=0, rtol=0)
    torch.testing.assert_close(h.mean(0), reader.output_center, atol=0, rtol=0)
    return dict(observed=x, native=s.dual.reg.flat(clean["stats"][:, 0], "4"), clean=h, ids=clean["ids"],
                y=clean["y"], reader=reader, identity=identity)


def features(x, kind):
    if kind not in CONTROLS:
        raise ValueError("Unknown observation probe")
    z = x.clone()
    if kind == "means":
        z[:, 512:] = 0
    if kind == "std":
        z[:, :512] = 0
    return z


def targets(v, y, kind):
    """Use clean labels solely to construct diagnostic controls. Never read a query label here."""
    if kind == "within":
        return v[replacement.permutation(y, "within", SHUFFLE)]
    if kind == "shuffle":
        return v[replacement.permutation(y, "random", SHUFFLE)]
    if kind == "center":
        return torch.stack([v[y == k].mean(0) for k in range(10)])[y]
    if kind in CONTROLS:
        return v
    raise ValueError("Unknown teacher intervention")


def config(data, splits):
    return dict(stage="development post hoc probes", n=2334, split="train", match=s.json_hash(data["ids"]),
                classifier=data["identity"], data=s.PARENT, splits=splits, x=s.ct.fingerprint([data["observed"]]),
                h=s.ct.fingerprint([data["clean"]]), training_label_digest=s.json_hash(data["y"].tolist()),
                controls=list(CONTROLS), seeds=list(SEEDS), shuffle=SHUFFLE, batch=128, epochs=STUDY.EPOCHS,
                width=[1024, 512, 256, 512], torch=str(torch.__version__), threads=5,
                code=s.signatures(__file__, obs.__file__, STUDY.__file__, STUDY.emb.__file__, replacement.__file__))


def archive(cfg, kind, seed):
    return ROOT/"probes"/f"{kind}_{seed}.pt", [s.json_hash(cfg), kind, seed]


def get_model(cfg, kind, seed):
    saved = s.load(*archive(cfg, kind, seed))
    net = STUDY.emb.Regression(1024)
    net.load_state_dict(saved["model"], strict=True)
    return net.requires_grad_(False).eval()


def fit():
    start = time.monotonic()
    spec = s.setup("cpu")
    data = source(spec)
    train, _ = c.val.data.paired(spec, "train")
    val, _ = c.val.data.paired(spec, "val")
    if data["ids"] != train["ids"]:
        raise ValueError("Order mismatch")
    overlap = verify_chips(train, val)
    cfg = config(data, spec["splits"])
    s.paths.write_once(DOC/"probes.json", cfg)
    x, y, h = data["observed"], data["y"], data["clean"]
    standard = STUDY.emb.standardize(x, x)
    teacher = (h-h.mean(0))/(h-h.mean(0)).square().mean().sqrt()
    rows = []
    for kind in CONTROLS:
        z = features(standard, kind)
        v = targets(teacher, y, kind)
        for seed in SEEDS:
            file, key = archive(cfg, kind, seed)
            if not s.valid(file, key):
                net, trace = STUDY.train(z, z, v, seed, "mlp")
                s.save(file, dict(model=net.state_dict(), trace=trace), key)
            net = get_model(cfg, kind, seed)
            trace = s.load(file, key)["trace"]
            if trace[-1]["epoch"] != 60:
                raise ValueError("Unfinished comparison")
            digest = s.ct.fingerprint(list(net.encoder.parameters())+list(net.head.parameters()))
            if kind == "full":
                ref = s.load(s.CACHE/"matched_readers"/f"large_varied_100_180_42026_{seed}.pt",
                             [cfg["classifier"]["mlp"], "large_varied_100_180", 42026, seed])
                for name, param in net.state_dict().items():
                    torch.testing.assert_close(param, ref["state"][name], rtol=0, atol=0)
            rows.append(dict(kind=kind, seed=seed, epochs=trace[-1]["epoch"], final_loss=trace[-1]["loss"],
                             state=digest, exact_original=int(kind == "full")))
            print(kind, seed, round(time.monotonic()-start, 1), flush=True)
    s.write_rows(DOC/"training.csv", rows)
    s.paths.write_once(DOC/"probe_complete.json", dict(protocol=s.json_hash(cfg), n=len(rows),
                       overlap=overlap, trace=s.sha(DOC/"training.csv")))


if __name__ == "__main__":
    fit()
