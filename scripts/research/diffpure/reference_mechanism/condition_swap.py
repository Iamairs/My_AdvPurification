"""Only q differs from the original 180/180 network-swap protocol."""
import sys
import time

import torch

from common import DOC, OUT, begin, cat, gpu_memory, json_hash, load, paths, read, reg, ro, save, sha, tr, valid, write_rows
import classifier_swap as sw
from swap_score import read_case
from noise_matrix import data as matrix
from advpur.research.diffpure.reference_mechanism import ablation

ROOT = OUT/"condition_swap"


@torch.no_grad()
def main(device):
    spec = begin(device)
    net, mobile, protocol, _ = sw.tf.readers(spec, device)
    pur = paths.purifier(spec, device)
    previous = read(DOC/"noise_matrix.json")
    assert previous["source"] == json_hash(spec) and previous["code"] == sha(ablation.__file__)
    meta = dict(parent=json_hash(previous), script=sha(__file__), code=sha(sw.__file__),
                reference=sha(ro.__file__), transfer=json_hash(protocol), actual=100, condition=180,
                swap={s: json_hash(read(DOC/f"swap_{s}.json")) for s in ("train", "test")},
                device=device, torch=str(torch.__version__))
    paths.write_once(DOC/"condition_swap.json", meta)
    start, rows, items = time.monotonic(), [], []
    observed = {"res": reg.select, "mob": sw.mob.select}
    for split in ("train", "test"):
        data = sw.cohort(spec, split, device)
        ids, y, views, noise = data if split == "train" else sw.cases(spec, data, protocol)
        primary = matrix(spec, previous, 100, 180, split)
        assert ids == primary["ids"] and torch.equal(y, primary["y"])
        for route in views:
            path, identity = ROOT/f"{split}_{route}.pt", [json_hash(meta), split, route]
            if not valid(path, identity):
                chunks = []
                for j in range(0, len(y), sw.BS):
                    sl = slice(j, j+sw.BS)
                    x = views[route][sl].to(device)
                    z = ablation.estimate(pur.process, pur.noise_model, x, noise[sl].to(device), 100, 180)
                    a, h = tr.responses(net, z)
                    b, scores = sw.mob.responses(mobile, z)
                    chunks.append(dict(res=a.cpu(), mob=b.cpu(), first_res=net.backbone.fc(h).cpu(),
                                       first_mob=scores.cpu()))
                save(path, cat(chunks), identity)
            batch = load(path, identity)
            if route in sw.MAP:
                torch.testing.assert_close(batch["res"], primary["stats"][sw.MAP[route]], atol=0, rtol=0)
            if split == "train":
                train = read_case(spec, 180, "clean", split)
                assert train["ids"] == ids
                target = torch.cat((train["raw_res"], train["raw_mob"]), 1)
                heads = {(net_id, layers): ro.SemanticReference(select(batch[net_id], layers), target)
                         for net_id, select in observed.items() for layers in ("123", "4", "1234")}
                continue
            pred = {k: batch[k].argmax(1) for k in ("first_res", "first_mob")}
            for (reader, layers), fit in heads.items():
                logits = fit(observed[reader](batch[reader], layers))
                for target, v in zip(observed, logits.chunk(2, 1)):
                    pred[f"{reader}_{target}_{layers}"] = v.argmax(1)
            for name, value in pred.items():
                hits = int((value == y).sum())
                rows.append(dict(route=route, model=name, n=len(y), correct=hits, pct=round(100*hits/len(y), 4)))
            columns = {k: v.tolist() for k, v in pred.items()}
            for i, sid in enumerate(ids):
                items.append(dict(route=route, sample=sid, label=int(y[i]), **{k: v[i] for k, v in columns.items()}))
            print(route, [r["correct"] for r in rows[-len(pred):]], round(time.monotonic()-start, 1),
                  gpu_memory(device), flush=True)
    write_rows(DOC/"condition_swap.csv", rows)
    write_rows(DOC/"condition_swap_items.csv", items)


if __name__ == "__main__":
    main(sys.argv[1])
