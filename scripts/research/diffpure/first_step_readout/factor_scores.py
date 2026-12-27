"""One fixed 500-chip subset and three MLP seeds per observation, with paired controls."""
import time

import torch

import archives
import readouts
import factors
from readouts import s, probes, DOC, ROOT, SEEDS
from advpur.research.diffpure import first_step_readout as op


def inputs(ctx):
    """Check all hashes and orders before fitting or evaluating."""
    train = ctx["train"]
    idx, _, field = factors.training(ctx["spec"], train)
    cfg = factors.protocol(ctx["meta"], train, field)
    done = s.read(DOC/"factors_complete.json")
    if s.read(DOC/"factors.json") != cfg or done["protocol"] != s.json_hash(cfg):
        raise ValueError("Unexpected observation set")
    data = {}
    for case in ("train", "clean", "pgd"):
        n = len(idx) if case == "train" else len(ctx["dev"]["y"])
        part = factors.load(cfg, case, n)
        if (part["stats"].shape != (n, len(factors.NAMES), 1024)
                or s.ct.fingerprint(list(part.values())) != done["arrays"][case]):
            raise ValueError("Corrupt controlled data")
        for value in part.values():
            if not torch.isfinite(value).all():
                raise ValueError("Invalid controlled statistics")
        data[case] = part
        if case != "train":
            for name, key in (("input", "raw"), ("gaussian", "gaussian_plus"), ("first", "first_plus")):
                torch.testing.assert_close(part["stats"][:, factors.NAMES.index(name)],
                                           ctx["stats"][case][key], atol=0, rtol=0)
    return data, train["clean"][idx], done


def experiment(ctx):
    start = time.monotonic()
    data, h, done = inputs(ctx)
    cfg = dict(stage="development control", seeds=list(SEEDS), observations=s.json_hash(done), n=len(h),
               teacher=s.ct.fingerprint([h]), validation=s.json_hash(ctx["dev"]["ids"]), epochs=probes.STUDY.EPOCHS,
               code=s.signatures(__file__, factors.__file__, probes.STUDY.__file__, probes.STUDY.emb.__file__,
                                 readouts.__file__, op.__file__, archives.__file__))
    s.paths.write_once(DOC/"factor_fit.json", cfg)
    center = h.mean(0)
    scale = (h-center).square().mean().sqrt()
    truth = (h-center)/scale
    scores, records, fits, items, checks = [], [], [], [], []
    y, fc = ctx["dev"]["y"], ctx["fc"]
    correct = {}
    for col, name in enumerate(factors.NAMES):
        x = data["train"]["stats"][:, col]
        z = probes.STUDY.emb.standardize(x, x)
        views = {k: probes.STUDY.emb.standardize(x, data[k]["stats"][:, col]) for k in ("clean", "pgd")}
        for seed in SEEDS:
            path, key = ROOT/"factor_fit"/f"{name}_{seed}.pt", [s.json_hash(cfg), name, seed]
            if not s.valid(path, key):
                net, trace = probes.STUDY.train(z, z, truth, seed, "mlp")
                s.save(path, dict(model=net.state_dict(), trace=trace), key)
            saved = s.load(path, key)
            net = probes.STUDY.emb.Regression(1024)
            net.load_state_dict(saved["model"], strict=True)
            net.eval().requires_grad_(False)
            trace = saved["trace"][-1]
            if trace["epoch"] != 60:
                raise ValueError("Incomplete fit")
            digest = s.ct.fingerprint(list(net.encoder.parameters())+list(net.head.parameters()))
            fits.append(dict(method=name, seed=seed, state=digest, loss=trace["loss"]))
            vectors = {k: net(v)*scale+center for k, v in views.items()}
            for case, v in vectors.items():
                logits = fc(v)
                pred = logits.argmax(1)
                hits = pred == y
                correct[case, name, seed] = hits.double()
                margins = op.margin(logits, y)
                if seed == SEEDS[0]:
                    for i, sid in enumerate(ctx["dev"]["ids"]):
                        items.append(dict(sample=sid, label=int(y[i]), route=case, method=name,
                                          prediction=int(pred[i]), margin=round(float(margins[i]), 6)))
                pack = data[case]
                records.append(dict(route=case, method=name, seed=seed, n=len(y), hits=int(hits.sum()),
                                    pct=float(hits.double().mean()*100), margin=float(margins.mean()),
                                    direct=int((fc(pack["stats"][:, col, :512]).argmax(1) == y).sum()),
                                    image_rmse=float(pack["error"][:, col].mean()),
                                    paired_rmse=float(pack["difference"][:, col].mean()),
                                    clipped=float(pack["clipped"][:, col].mean()),
                                    feature_drift=op.drift(views[case], views["clean"]),
                                    output_drift=op.drift(v, vectors["clean"])))
        print(name, "PGD correct", [int(correct["pgd", name, k].sum()) for k in SEEDS],
              round(time.monotonic()-start, 1), flush=True)
    index = archives.draws(y.numpy())
    for case in ("clean", "pgd"):
        def avg(name):
            return 100*torch.stack([correct[case, name, seed] for seed in SEEDS]).mean(0).numpy()
        for name in factors.NAMES:
            row = [r for r in records if r["route"] == case and r["method"] == name]
            values = {k: round(sum(r[k] for r in row)/len(row), 8) for k in row[0] if k not in ("seed", "method", "route")}
            scores.append(dict(route=case, method=name, **values))
            if name != "first":
                checks.append(dict(route=case, method="first", baseline=name, n=len(y),
                                   **archives.diff(avg("first"), avg(name), index)))
    for file, values in (("factor_training", fits), ("factor_by_seed", records), ("factor_scores", scores),
                         ("factor_paired", checks), ("factor_items", items)):
        s.write_rows(DOC/f"{file}.csv", values)


if __name__ == "__main__":
    experiment(readouts.context())
