"""What remains of the difference between B3 and endpoint edits after matching actual displacement?"""
import time

import torch

from common import begin, evaluation, json_hash, load, paths, read, sha, write_rows
import local_full as run
from paired_readouts import draws, paired
from advpur.research.diffpure.reference_mechanism import matching, spectral

METHODS = ("generated", "end_06")


def cached(meta, j, rows):
    joint = load(run.ROOT/f"{j:04d}.pt", [json_hash(meta), j])
    old = load(run.fi.ROOT/"mlp"/f"{j:04d}.pt", [meta["parent"], "mlp", j])
    sl = slice(j, j+meta["batch"])
    for route in run.ROUTES:
        stored = joint["images"][route]
        mapped = run.sw.MAP.get(route)
        if mapped is None:
            base, guide = stored["ddim"], stored["generated"]
        else:
            base, guide = rows[mapped][sl], old["images"][mapped]
        yield route, base, dict(generated=guide, end_06=stored["end_06"])


@torch.no_grad()
def main():
    spec = begin()
    data = evaluation(spec)
    net, mobile, _, _ = run.fi.readers(spec, "cpu")
    meta = read(run.DEST/"protocol.json")
    assert meta["split"] == json_hash(data["ids"]) and meta["script"] == sha(run.__file__)
    info = dict(parent=json_hash(meta), script=sha(__file__), code=sha(matching.__file__),
                metrics=sha(spectral.__file__), device="cpu", torch=str(torch.__version__))
    paths.write_once(run.DEST/"matched.json", info)
    start, output = time.monotonic(), []
    for j in range(0, len(data["ids"]), meta["batch"]):
        sl = slice(j, j+meta["batch"])
        for route, base, images in cached(meta, j, data):
            equal = matching.equal_displacements(base, images)
            values = {}
            distance = spectral.size(equal["generated"]-base)
            torch.testing.assert_close(distance, spectral.size(equal["end_06"]-base), rtol=1e-5, atol=1e-5)
            direction = spectral.cosine(images["generated"]-base, images["end_06"]-base)
            values.update(cosine=direction.tolist(), matched=distance.tolist())
            for method in METHODS:
                values[method+"_size"] = spectral.size(images[method]-base).tolist()
                for key, clf in (("resnet", net), ("mobile", mobile)):
                    logits = clf(equal[method])
                    if not torch.isfinite(logits).all():
                        raise ValueError(f"Bad logits {j}, {route}, {method}")
                    values[method+"_"+key] = logits.argmax(1).tolist()
            for i, sid in enumerate(data["ids"][sl]):
                output.append(dict(sample=sid, route=route, label=int(data["y"][i+j]),
                                   **{k: v[i] for k, v in values.items()}))
        if j % 500 == 0:
            print(j, round(time.monotonic()-start, 1), flush=True)
    stats = []
    ix = draws(data["y"], n=5000)
    for route in run.ROUTES:
        group = [r for r in output if r["route"] == route]
        if [r["sample"] for r in group] != data["ids"]:
            raise ValueError("Changed image order")
        for reader in ("resnet", "mobile"):
            a, b = [torch.tensor([r[m+"_"+reader] == r["label"] for r in group]) for m in METHODS]
            mean = lambda k: round(sum(r[k] for r in group)/len(group), 6)
            stats.append(dict(route=route, reader=reader, generated=int(a.sum()), end_06=int(b.sum()),
                              **paired(b.numpy(), a.numpy(), ix),
                              **{k: mean(k) for k in ("generated_size", "end_06_size", "matched", "cosine")}))
    write_rows(run.DEST/"matched_items.csv", output)
    write_rows(run.DEST/"matched.csv", stats)


if __name__ == "__main__":
    main()
