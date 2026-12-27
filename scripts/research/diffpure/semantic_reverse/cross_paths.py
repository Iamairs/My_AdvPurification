"""Cross the two sources of an input difference on a fixed stratified development subset."""
import time

import torch

import cohort as c
from cohort import s, structure, DEVICE
import validate_effect as stage
from validate_effect import fit, op, cues
from advpur.research.diffpure.semantic_reverse import decompose as dec

SEED, SIZE = 27131, 10
DEST = c.DOC/"cross"


def reference_outputs(source, ids, y, selected):
    results = {}
    for j in range(0, len(ids), s.BS):
        sl = slice(j, j+s.BS)
        needed = [i for i in selected if j <= i < j+s.BS]
        if not needed:
            continue
        block = s.load(stage.pack_name(180, j), [s.json_hash(source), j])
        stage.check_bundle(block, ids[sl], y[sl])
        for i in needed:
            results[i] = {rt: {k: g[k][i-j].clone() for k in fit.SOURCES}
                          for rt, g in block["images"].items()}
    return {rt: {k: torch.stack([results[i][rt][k] for i in selected]) for k in fit.SOURCES}
            for rt in c.val.ROUTES}


@torch.no_grad()
def main():
    start = time.monotonic()
    spec, model, nets, meta = c.init()
    weights, training = fit.read(180, spec, meta["model"])
    ids, y, data, field, support = c.archive(spec, meta)
    eta = fit.fields(data["clean"]["x"], stage.REFERENCE_SEED)
    parent = s.read(stage.destination(180)/"protocol.json")
    if (any(parent[k] != v for k, v in meta.items()) or parent["training"] != s.json_hash(training)
            or parent["field_independent"] != s.ct.fingerprint([eta])
            or parent["code"]["validate_effect"] != s.sha(stage.__file__)):
        raise ValueError("Parent trajectory changed")
    index = dec.sample_classes(y, SIZE, SEED)
    selected = index.tolist()
    base = reference_outputs(parent, ids, y, selected)
    meta.update(stage="validation counterfactual only", training=s.json_hash(training), parent=s.json_hash(parent),
                seed=SEED, n=len(index), per_class=SIZE, index=selected, conditions=["cc", "pc", "cp", "pp"],
                code=s.signatures(__file__, dec.__file__, stage.__file__, c.__file__))
    rows, effects = [], []
    for j in range(0, len(index), s.BS):
        sl = slice(j, j+s.BS)
        pick = index[sl]
        sid, labels = [ids[i] for i in pick.tolist()], y[pick].to(DEVICE)
        noise, independent = field[pick].to(DEVICE), eta[pick].to(DEVICE)
        x = {rt: row["x"][pick].to(DEVICE) for rt, row in data.items()}
        clean = x["clean"]
        area = support[pick].to(DEVICE)
        masks = area, structure.masks(clean, area)
        signals = {rt: cues.early(model, img, independent) for rt, img in x.items()}
        for rt in ("pgd", "old"):
            for name in fit.SOURCES:
                def run(start_rt, obs_rt):
                    obs = signals[obs_rt][0] if name == "early" else op.blur(x[obs_rt])
                    return op.reverse(model.purifier, x[start_rt], noise,
                                      adjust=lambda k, i, f: op.increment(f, obs, weights[name][k]))

                combos = {"cc": base["clean"][name][sl].to(DEVICE), "pc": run(rt, "clean"),
                          "cp": run("clean", rt), "pp": base[rt][name][sl].to(DEVICE)}
                if j == 0:
                    torch.testing.assert_close(combos["pp"], run(rt, rt), atol=0, rtol=0)
                    torch.testing.assert_close(combos["cc"], run("clean", "clean"), atol=0, rtol=0)
                guided = {k: model.correct(img, signals[rt][1]) for k, img in combos.items()}
                for method, images in ((name, combos), (name+"_pair", guided)):
                    for key, img in images.items():
                        rows.extend(c.measure(nets, rt, method+"_"+key, img, x[rt], clean, masks, labels, sid))
                    estimates = dec.pathway_effects(images, x[rt]-clean)
                    torch.testing.assert_close(estimates["total"], estimates["start"]+estimates["observation"],
                                               atol=1e-10, rtol=0)
                    cols = {k: v.tolist() for k, v in estimates.items()}
                    effects.extend(dict(route=rt, method=method, sample=s, **{k: round(v[h], 8) for k, v in cols.items()})
                                   for h, s in enumerate(sid))
        print("cross", j+s.BS, round(time.monotonic()-start, 1), flush=True)
    s.write_rows(DEST/"effects.csv", effects)
    c.publish(rows, meta, DEST, n=len(index))


if __name__ == "__main__":
    main()
