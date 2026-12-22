"""E1: re-evaluate the no-predictor control on the previously frozen 30 chips."""
import argparse
from pathlib import Path
import time

import torch

from paths import BASE, OUT, classifier, file_hash, init, json_hash, purifier, read, source, split, write_once, atomic_json
from advpur.common.attacks.pgd import mean_logits, pgd_eot
from advpur.research.diffpure.aspect_discrimination import chain


def main(device):
    init(device, .21)
    spec = source()
    previous = BASE / "eot2_n30_b5"
    cfg = read(previous / "protocol.json")
    if cfg["source"] != json_hash(spec) or cfg["batch"] != 5 or len(cfg["ids"]) != 30:
        raise ValueError("Unexpected prior EOT run")
    ds = split(spec, "test")
    index = {r["output"]: i for i, r in enumerate(ds.records)}
    pur, clf = purifier(spec, device), classifier(spec, device)
    model = chain.Pipeline(pur, clf, zero=True).eval()
    baseline = chain.Pipeline(pur, clf).eval()
    folder = OUT / "e1"
    meta = dict(source=json_hash(cfg), script=file_hash(Path(__file__)), pipeline=file_hash(Path(chain.__file__)),
                device=device, config=cfg["config"], ids=cfg["ids"], logit_repeats=5)
    write_once(folder / "protocol.json", meta)
    start = time.monotonic()
    for j in range(0, 30, 5):
        ids = cfg["ids"][j:j+5]
        old = read(previous / f"ddim_{j:03d}.json")
        path = folder / f"zero_{j:03d}.json"
        if path.exists() and read(path)["ids"] == ids:
            continue
        x, y, _ = zip(*(ds[index[s]] for s in ids))
        x, y = torch.stack(x).to(device), torch.tensor(y, device=device)
        if old["ids"] != ids or old["labels"] != y.tolist():
            raise ValueError("Prior order mismatch")
        torch.manual_seed(41900+j)
        clean_base = mean_logits(baseline, x, 5).argmax(1).tolist()
        if clean_base != old["predictions"]["clean"]:
            raise ValueError("Cannot reproduce paired baseline")
        torch.manual_seed(20800+j)
        leaf = x.detach().requires_grad_()
        value = model(leaf)
        grad = torch.autograd.grad(value.gather(1, y[:, None]).sum(), leaf)[0].flatten(1).norm(dim=1)
        if not torch.isfinite(grad).all() or not (grad>0).all():
            raise ValueError("Degenerate gradient")
        with torch.no_grad():
            torch.manual_seed(20800+j)
            torch.testing.assert_close(value.detach(), model(x), atol=1e-5, rtol=1e-5)
        torch.manual_seed(30900+j)
        adv = pgd_eot(model, x, y, cfg["config"])
        k = j//10*10
        fp = BASE / "transfer" / f"{k:04d}.pt"
        if read(fp.with_suffix(".json")) != [json_hash(read(fp.parent/"protocol.json")), file_hash(fp)]:
            raise ValueError("Changed fixed evaluation")
        cache = torch.load(fp, weights_only=True, map_location="cpu")
        part = slice(j-k, j-k+5)
        if list(cache["ids"][part]) != ids or not torch.equal(cache["views"]["clean"]["x"][part], x.cpu()):
            raise ValueError("Unpaired fixed images")
        inputs = {"clean": x, "adaptive": adv, **{
            m: cache["views"]["res8_"+m]["x"][part].to(device) for m in ("pgd", "autoattack")}}
        preds = {}
        for name, data in inputs.items():
            torch.manual_seed(41900+j)
            preds[name] = mean_logits(model, data, 5).argmax(1).tolist()
        seconds = round(time.monotonic()-start, 2)
        peak = torch.cuda.max_memory_reserved(device)/2**20
        atomic_json(path, dict(ids=ids, y=y.tolist(), predictions=preds, gradient=grad.tolist(),
                    linf=(adv-x).abs().flatten(1).amax(1).tolist(), seconds=seconds, peak=peak))
        print(j+5, "seconds", seconds, "MiB", peak, {k:sum(a==b for a,b in zip(v,y.tolist())) for k,v in preds.items()})
    atomic_json(folder/"complete.json", dict(protocol=json_hash(meta), seconds=time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    main(parser.parse_args().device)
