"""One observed network x one clean logit target. Teacher targets are training-only."""
import torch

from common import DOC, begin, json_hash, load, read, read_csv, reg, ro, sha, write_rows
import classifier_swap as swap
from paired_readouts import draws, paired


def read_case(spec, level, route, split="test"):
    meta = read(DOC/f"swap_{split}.json")
    if (meta["source"] != json_hash(spec) or meta["script"] != sha(swap.__file__)
            or meta["code"] != sha(swap.mob.__file__) or meta["regression"] != sha(ro.__file__)):
        raise ValueError("Swap setting changed")
    path = swap.CACHE/f"{split}_{level}_{route}.pt"
    data = load(path, [json_hash(meta), level, route])
    assert json_hash(data["ids"]) == meta["ids"] and len(set(data["ids"])) == meta["n"]
    return data


@torch.no_grad()
def main():
    spec = begin()
    rows, items, deltas, consistency = [], [], [], []
    observed = {"res": reg.select, "mob": swap.mob.select}
    previous = {(int(r["level"]), r["route"], r["sample"]): r
                for r in read_csv(DOC/"decision_items.csv")}
    for level in swap.LEVELS:
        train = read_case(spec, level, "clean", "train")
        assert len(train["ids"]) == 2334
        targets = torch.cat((train["raw_res"], train["raw_mob"]), 1)
        fits = {(net, layers): ro.SemanticReference(select(train[net], layers), targets)
                for net, select in observed.items() for layers in ("123", "4", "1234")}
        for route in swap.ROUTES:
            batch = read_case(spec, level, route)
            ids, y = batch["ids"], batch["labels"]
            assert len(ids) == 2425 and not set(train["ids"]).intersection(ids)
            ix = draws(y, n=3000)
            pred = {k: batch[k].argmax(1) for k in ("raw_res", "raw_mob", "first_res", "first_mob")}
            for (net, layers), fit in fits.items():
                estimate = fit(observed[net](batch[net], layers))
                for reader, value in zip(observed, estimate.chunk(2, 1)):
                    pred[f"{net}_{reader}_{layers}"] = value.argmax(1)
            if route in swap.MAP:
                reference = [previous[level, swap.MAP[route], sid] for sid in ids]
                assert y.tolist() == [int(r["label"]) for r in reference]
                diff = sum(int(r["joint"]) != int(v) for r, v in zip(reference, pred["res_res_123"]))
                consistency.append(dict(level=level, route=route, n=len(ids), changed=diff))
                if diff > 1:
                    raise ValueError(f"Different ResNet predictions on {level}, {route}, {diff}")
            for name, value in pred.items():
                n = len(y)
                hits = int((value == y).sum())
                rows.append(dict(level=level, route=route, model=name, n=n, correct=hits,
                                 pct=round(100*hits/n, 4)))
            for primary, other in (("mob_mob_123", "res_res_123"), ("mob_mob_123", "mob_mob_4"),
                                   ("mob_mob_1234", "mob_mob_4"), ("res_res_123", "res_res_4"),
                                   ("res_mob_123", "res_res_123"), ("mob_res_123", "res_res_123"),
                                   ("mob_mob_123", "res_mob_123"), ("mob_mob_123", "mob_res_123")):
                deltas.append(dict(level=level, route=route, primary=primary, reference=other,
                                   **paired((pred[primary] == y).numpy(), (pred[other] == y).numpy(), ix)))
            columns = {k: v.tolist() for k, v in pred.items()}
            for i, sid in enumerate(ids):
                items.append(dict(level=level, route=route, sample=sid, label=int(y[i]),
                                  **{k: v[i] for k, v in columns.items()}))
            print(level, route, [r["correct"] for r in rows[-len(pred):]], flush=True)
    write_rows(DOC/"swap_scores.csv", rows)
    write_rows(DOC/"swap_paired.csv", deltas)
    write_rows(DOC/"swap_items.csv", items)
    write_rows(DOC/"swap_check.csv", consistency)


if __name__ == "__main__":
    main()
