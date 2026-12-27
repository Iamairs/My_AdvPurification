"""Audit how much of a learned edit depends on the specific semantic cue, at fixed weights and fields."""
from collections import defaultdict

import torch

import bridge_score as scoring
from bridge_score import gen, s, c, DEST

OUT = DEST/"effects"
CONTROLS = (("C", "base"), ("C", "B"), ("C", "D"), ("C", "E"), ("C", "off"), ("C", "first"),
            ("C", "constant"), ("C", "within"), ("C", "between"), ("first", "off"),
            ("C_fit", "C"), ("C_fit", "B_fit"), ("C_fit", "constant_fit"),
            ("C_fit", "between_fit"), ("fresh", "ddim"))


def rms(z):
    return z.flatten(1).square().mean(1).sqrt()*255


def effect(before, after, before_clean, after_clean, clean, goal):
    d = (after.double()-before.double()).flatten(1)
    target = (goal.double()-before.double()).flatten(1)
    mag = rms(d)
    denom = torch.linalg.vector_norm(target, dim=1)
    # goal may equal the baseline exactly on clean images. Exclude such rows from angular summaries.
    a = torch.linalg.vector_norm(d, dim=1)
    good = (a > 0) & (denom > 0)
    cosine = (d*target).sum(1)/(a*denom).clamp_min(1e-20)
    along = cosine*mag
    bias_delta = after_clean.double()-before_clean.double()
    return dict(edit=mag, edit_delta=rms(d-bias_delta.flatten(1)), valid=good, cosine=cosine,
                along=along, rmse_gain=rms(before-clean)-rms(after-clean),
                teacher_gain=rms(before-goal)-rms(after-goal), max_edit=255*d.abs().amax(1))


def main():
    torch.set_num_threads(3)
    spec = s.setup("cpu")
    torch.set_num_threads(3)
    samples, src = c.val.data.paired(spec, "val")
    groups = {g: gen.metadata(g) for g in gen.VARIANTS}
    if any(v[0]["validation"] != groups["A"][0]["validation"] for v in groups.values()):
        raise ValueError("Swaps or chips not paired")
    cfg = dict(split="val", n=len(samples["ids"]), source=src, generated={g: s.json_hash(v[1]) for g, v in groups.items()},
               stage="post hoc image geometry", controls=[list(pair) for pair in CONTROLS], target="base(clean)",
               code=s.signatures(__file__, gen.__file__, scoring.__file__))
    rows, values = [], defaultdict(list)
    for j in range(0, len(samples["ids"]), s.BS):
        ids, y, outputs, _, packets = scoring.unpack(groups, samples, j)
        clean = outputs["clean"]
        for rt, panel in outputs.items():
            torch.testing.assert_close(panel["single"], packets["C"]["taps"][rt][19], rtol=0, atol=0)
            for new, base in CONTROLS:
                measures = effect(panel[base], panel[new], clean[base], clean[new], clean["raw"], clean["base"])
                block = list(scoring.rows(ids, y, rt, new, measures, baseline=base))
                rows.extend(block)
                values[rt, new, base].extend(block)
    summary = []
    for (rt, new, base), block in values.items():
        if [v["sample"] for v in block] != samples["ids"]:
            raise ValueError("Incomplete edit controls")
        vals = [v for v in block if v["valid"]]
        summarised = {}
        for m in measures:
            if m == "valid":
                continue
            parts = vals if m in ("cosine", "along") else block
            summarised[m] = round(sum(b[m] for b in parts)/len(parts), 8) if parts else ""
        summary.append(dict(route=rt, method=new, baseline=base, n=len(block), angular_n=len(vals), **summarised))
        if new == "C":
            print(rt, base, *(summarised[k] for k in ("edit", "edit_delta", "cosine", "teacher_gain")))
    s.paths.write_once(OUT/"protocol.json", cfg)
    s.write_rows(OUT/"items.csv", rows)
    s.write_rows(OUT/"summary.csv", summary)
    s.paths.write_once(OUT/"complete.json", dict(protocol=s.json_hash(cfg), items=s.sha(OUT/"items.csv"),
                                                summary=s.sha(OUT/"summary.csv")))


if __name__ == "__main__":
    main()
