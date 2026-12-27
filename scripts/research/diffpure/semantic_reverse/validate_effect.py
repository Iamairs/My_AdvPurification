"""Evaluate the incremental spatial observation along a frozen DDIM-20 trajectory on development only."""
import argparse
import time

import torch

import cohort as c
from cohort import s, DEVICE, structure, replacement
import fit_local_effect as fit
from fit_local_effect import op, cues

REFERENCE_SEED = 27121


def destination(level):
    return c.DOC/f"reverse_{level}"


def pack_name(level, j):
    return c.ROOT/f"reverse_{level}"/f"{j:04d}.pt"


def steps(probe, x, field, level, weights, ref, rt):
    """Report one-step counterfactuals on the same baseline states and actual feedback."""
    seen = []
    signals = {"early": ref["u"], "blur": op.blur(x)}
    if rt == "pgd":
        signals["within"] = ref["swap"]

    def effect(features, name, k):
        key = "early" if name == "within" else name
        return op.increment(features, signals[name], weights[key][k])

    def observe(k, i, features):
        b = features[:, 1:]
        values = {name: (b+effect(features, name, k)).clamp(0, 1) for name in signals}
        seen.append((i, {"ddim": b, **values}))
        return torch.zeros_like(b)

    base = op.reverse(probe, x, field, level, adjust=observe)
    if len(seen) != 20:
        raise ValueError("Incomplete trajectory")
    outputs = {"ddim": base}
    for name in signals:
        def update(k, i, features):
            return effect(features, name, k)
        outputs[name] = op.reverse(probe, x, field, level, adjust=update)
    if rt == "pgd":
        def first_only(k, i, features):
            return effect(features, "early", k) if k == 0 else torch.zeros_like(features[:, 1:])
        outputs["first"] = op.reverse(probe, x, field, level, adjust=first_only)
        outputs["last"] = seen[-1][1]["early"]
    return outputs, seen


def step_metrics(seen, clean, ids, rt):
    parts = []
    for k, (i, block) in enumerate(seen):
        b = block["ddim"]
        before = (clean-b).square().flatten(1).mean(1)
        for name, image in block.items():
            error = (image-clean).square().flatten(1).mean(1)
            parts.append((k+1, i+1, name, torch.stack([
                error.sqrt()*255, (before-error)*255**2, structure.spread(image-b)], 1)))
    stats = torch.stack([p[-1] for p in parts]).tolist()
    for (step, t, name, _), vals in zip(parts, stats, strict=True):
        for sid, (rmse, gain, move) in zip(ids, vals, strict=True):
            yield dict(route=rt, step=step, level=t, method=name, sample=sid, rmse=round(rmse, 7),
                       mse_drop=round(gain, 7), movement=round(move, 7))


def check_bundle(batch, ids, y):
    if batch["ids"] != ids or not torch.equal(batch["y"], y):
        raise ValueError("Unexpected output alignment")


@torch.no_grad()
def main(level):
    start = time.monotonic()
    spec, model, nets, meta = c.init()
    weights, training = fit.read(level, spec, meta["model"])
    ids, y, data, field, support = c.archive(spec, meta)
    eta = fit.fields(data["clean"]["x"], REFERENCE_SEED)
    swap = replacement.permutation(y, "within", c.SEEDS[0])
    meta.update(stage="development only", training=s.json_hash(training), reference_seed=REFERENCE_SEED,
                field_independent=s.ct.fingerprint([eta]), level=level, steps=20, endpoint=[10, .6],
                swap=s.json_hash(swap.tolist()), code=s.signatures(__file__, c.__file__, op.__file__,
                fit.__file__, structure.__file__, cues.__file__, replacement.__file__))
    dest = destination(level)
    s.paths.write_once(dest/"protocol.json", meta)
    outputs, stages, auxiliary = [], [], {}
    for rt, record in data.items():
        pairs = [cues.early(model, record["x"][j:j+s.BS].to(DEVICE), eta[j:j+s.BS].to(DEVICE))
                 for j in range(0, len(y), s.BS)]
        auxiliary[rt] = [torch.cat(list(parts)).cpu() for parts in zip(*pairs, strict=True)]
        del pairs
    for j in range(0, len(ids), s.BS):
        sl = slice(j, j+s.BS)
        path, key = pack_name(level, j), [s.json_hash(meta), j]
        if not s.valid(path, key):
            clean, noise = data["clean"]["x"][sl].to(DEVICE), field[sl].to(DEVICE)
            mask = support[sl].to(DEVICE)
            masks = mask, structure.masks(clean, mask)
            labels = y[sl].to(DEVICE)
            batch = dict(ids=ids[sl], y=y[sl].clone(), images={}, rows=[], local=[])
            for rt, record in data.items():
                x = record["x"][sl].to(DEVICE)
                u, v = auxiliary[rt]
                ref = {"u": u[sl].to(DEVICE), "swap": u[swap[sl]].to(DEVICE)}
                vector = v[sl].to(DEVICE)
                images, seen = steps(model.purifier, x, noise, level, weights, ref, rt)
                if level == 180:
                    torch.testing.assert_close(images["ddim"], record["ddim"][sl].to(DEVICE), atol=0, rtol=0)
                batch["local"].extend(step_metrics(seen, clean, ids[sl], rt))
                del seen
                corrected = {k+"_pair": model.correct(img, vector) for k, img in images.items()}
                choices = {"raw": x, **images, **corrected}
                batch["images"][rt] = {k: img.cpu() for k, img in choices.items()}
                for key_name, img in choices.items():
                    batch["rows"].extend(c.measure(nets, rt, key_name, img, x, clean, masks, labels, ids[sl],
                                                   predicted=model.classifier.backbone.fc(vector).argmax(1),
                                                   from_ddim=structure.spread(img-images["ddim"])))
            s.save(path, batch, key)
        saved = s.load(path, key)
        check_bundle(saved, ids[sl], y[sl])
        outputs.extend(saved["rows"])
        stages.extend(saved["local"])
        if j % 50 == 0 or j+s.BS >= len(ids):
            print("DDIM", level, min(len(ids), j+s.BS), round(time.monotonic()-start, 1), s.gpu_memory(DEVICE),
                  flush=True)
    s.write_rows(c.ROOT/f"local_{level}.csv", stages)
    groups = {}
    for row in stages:
        groups.setdefault((row["route"], row["step"], row["level"], row["method"]), []).append(row)
    summary = []
    for (rt, step, t, name), rows in groups.items():
        if [r["sample"] for r in rows] != ids:
            raise ValueError("Incomplete trajectory diagnostic")
        stats = {k: round(sum(r[k] for r in rows)/len(ids), 7) for k in ("rmse", "mse_drop", "movement")}
        summary.append(dict(route=rt, step=step, level=t, method=name, n=len(ids), **stats))
    s.write_rows(dest/"local.csv", summary)
    c.publish(outputs, meta, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", type=int, default=180, choices=(20, 180))
    main(p.parse_args().level)
