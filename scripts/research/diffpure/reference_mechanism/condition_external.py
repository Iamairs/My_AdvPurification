"""Read the same nonmatching one-pass estimators under new noise and on held-out vehicles."""
from collections import defaultdict
from statistics import mean, stdev
import torch

from common import DOC, begin, fetch, json_hash, load, paths, read, read_csv, reg, ro, write_rows
import condition_readout as models
from position_fit import variants
from position_features import key, CONDITIONS
from noise_matrix import data as matrix
from replicates import SEEDS
from cross_vehicle import get_vv


def mlps(meta, q, t, layers, training):
    result = []
    x = reg.flat(training, layers)
    for seed in meta["seeds"]:
        run = load(*models.fit_key(meta, q, t, layers, seed))
        model = models.study.emb.Regression(x.size(1)).eval()
        model.load_state_dict(run["state"])
        result.append((seed, model))
    return x, result


@torch.no_grad()
def main():
    spec = begin()
    fc = paths.classifier(spec, "cpu").backbone.fc
    meta, source = variants(spec)
    train = fetch(spec, "train", "clean")
    target = train["deep"][:, 0]
    offset = target.mean(0)
    scale = (target-offset).square().mean().sqrt()
    info = read(DOC/"condition_readout.json")
    assert info["parent"] == json_hash(source)
    vv, records = get_vv(spec)
    all_rows, items, avgs = [], [], []
    for q, t in CONDITIONS[1:]:
        data, test = [matrix(spec, source, q, t, split) for split in ("train", "test")]
        assert data["ids"] == train["ids"]
        raw = data["stats"]["clean"]
        ks = ("123", "4", "1234")
        nets = {k: mlps(info, q, t, k, raw) for k in ks}
        models_fit = {k: ro.SemanticReference(reg.select(raw, k), target) for k in ks}
        for domain in ("soc", "vehicle"):
            if domain == "soc":
                ids, y = test["ids"], test["y"]
                routes = ("clean", "pgd", "aa")
                groups = {"all": torch.ones(len(y), dtype=torch.bool)}
            else:
                ids, y = vv["ids"], vv["y"]
                routes = ("clean", "pgd")
                groups = {c: torch.tensor([r["name"] == c for r in records]) for c in ("BMP2", "T72")}
                groups.update({c: torch.tensor([r["serial"] == c for r in records])
                               for c in sorted(set(r["serial"] for r in records))})
            for rt in routes:
                if domain == "soc":
                    views = [test["stats"][rt]]+[load(*key(meta, "soc", q, t, f"{s}_{rt}")) for s in SEEDS[1:]]
                else:
                    views = [load(*key(meta, "vehicle", q, t, rt))]
                outputs = defaultdict(list)
                for stats in views:
                    for k in ks:
                        outputs[f"krr_{k}"].append(fc(models_fit[k](reg.select(stats, k))))
                        x, networks = nets[k]
                        z = models.study.emb.standardize(x, reg.flat(stats, k))
                        for seed, model in networks:
                            outputs[f"mlp_{k}_{seed}"].append(fc(model(z)*scale+offset))
                for label, nview in ([("single", 1), ("mean2", 2), ("mean4", 4)] if domain == "soc" else [("single", 1)]):
                    predicted = {name: torch.stack(v[:nview]).mean(0).argmax(1) for name, v in outputs.items()}
                    desc = dict(actual=q, condition=t, domain=domain, route=rt, estimate=label)
                    for group, mask in groups.items():
                        percentages = {}
                        for name, pred in predicted.items():
                            hit = pred[mask] == y[mask]
                            pct = 100*float(hit.double().mean())
                            percentages[name] = pct
                            all_rows.append(dict(**desc, group=group, method=name, n=len(hit),
                                                 correct=int(hit.sum()), pct=round(pct, 4)))
                        for k in ks:
                            rates = [percentages[f"mlp_{k}_{s}"] for s in info["seeds"]]
                            avgs.append(dict(**desc, group=group, layers=k, n=int(mask.sum()), seeds=3,
                                             mean=round(mean(rates), 4), sd=round(stdev(rates), 4)))
                    cols = {k: v.tolist() for k, v in predicted.items()}
                    for i, sid in enumerate(ids):
                        items.append(dict(**desc, sample=sid, label=int(y[i]), **{k: v[i] for k, v in cols.items()}))
            print(q, t, domain, flush=True)
    prior = {(r["actual"], r["condition"], r["route"], r["sample"]): r for r in read_csv(DOC/"condition_items.csv")}
    for r in items:
        if r["domain"] == "soc" and r["estimate"] == "single":
            old = prior[str(r["actual"]), str(r["condition"]), r["route"], r["sample"]]
            assert all(int(old[k]) == v for k, v in r.items() if k.startswith(("krr_", "mlp_")))
    write_rows(DOC/"condition_external.csv", all_rows)
    write_rows(DOC/"condition_external_mlp.csv", avgs)
    write_rows(DOC/"condition_external_items.csv", items)


if __name__ == "__main__":
    main()
