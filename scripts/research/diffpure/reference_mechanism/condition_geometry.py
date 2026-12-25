"""Where does improvement appear? Paired distances at each representation, normalized for spread."""
import torch
from torch.nn import functional as F

from common import DOC, begin, fetch, paths, read, reg, ro, tr, write_rows
import noise_matrix as nm
from advpur.research.diffpure.reference_mechanism import decision as dec


def geometry(h, clean, labels, mean, scale):
    def standardize(x):
        return (x-mean)/scale.clamp_min(1e-5)
    a, b = [standardize(v) for v in (h, clean)]
    own, other = dec.within_class_match(a, b, labels)
    bias = (a-b).square().sum(1).mean()
    total = (b-b.mean(0)).square().sum(1).mean()
    center = torch.stack([b[labels == k].mean(0) for k in range(10)])
    between = (center[labels]-b.mean(0)).square().sum(1).mean()
    within = (b-center[labels]).square().sum(1).mean()
    torch.testing.assert_close(total, between+within)
    return dict(relative=float(bias/total), between_fraction=float(between/total),
                drift_to_between=float(bias/between), own=float(own.mean()), same_class=float(other.mean()))


@torch.no_grad()
def main():
    spec = begin()
    fc = paths.classifier(spec, "cpu").backbone.fc
    source = read(DOC/"noise_matrix.json")
    train = fetch(spec, "train", "clean")
    y = train["deep"][:, 0]
    rows, detail = [], []
    for q, t in source["test"]+[[220, 220], [260, 260]]:
        training, test = [nm.data(spec, source, q, t, split) for split in ("train", "test")]
        raw = training["stats"]["clean"]
        assert training["ids"] == train["ids"]
        labels = test["y"]
        fit = ro.SemanticReference(reg.select(raw), y)
        fields = {}
        for route, v in test["stats"].items():
            blocks = {"layer"+str(i+1): val for i, val in enumerate(tr.blocks(v))}
            a = reg.select(v)
            value = fit(a)
            fields[route] = dict(**blocks, normalized=fit.encode(a), prediction=value,
                                 logits=dec.centered(fc(value)))
        normal = {"layer"+str(i+1): val for i, val in enumerate(tr.blocks(raw))}
        normal.update(normalized=fit.anchors, prediction=y, logits=dec.centered(fc(y)))
        refs = {name: (z.mean(0), z.std(0, unbiased=False) if name.startswith("layer") else z.new_ones(z.size(1)))
                for name, z in normal.items()}
        for route, observation in fields.items():
            for stage, val in observation.items():
                metric = geometry(val, fields["clean"][stage], labels, *refs[stage])
                rows.append(dict(actual=q, condition=t, route=route, stage=stage, n=len(labels), **metric))
            enc = observation["normalized"]
            score, nn = (enc @ fit.anchors.T).max(1)
            truth = train["y"][nn]
            direct = observation["logits"]
            mask = F.one_hot(labels, 10).bool()
            margin = direct[mask]-direct.masked_fill(mask, -torch.inf).max(1).values
            clean_logits = fields["clean"]["logits"]
            clean_margin = clean_logits[mask]-clean_logits.masked_fill(mask, -torch.inf).max(1).values
            detail.append(dict(actual=q, condition=t, route=route, n=len(labels),
                               cos_to_training=float(score.mean()), nn_same_label=int((truth == labels).sum()),
                               nn_fc=int((fc(y[nn]).argmax(1) == labels).sum()),
                               correct=int((direct.argmax(1) == labels).sum()),
                               margin_mean=float(margin.mean()), margin_median=float(margin.median()),
                               lost_margin=float((clean_margin-margin).mean()),
                               changed=int((direct.argmax(1) != clean_logits.argmax(1)).sum())))
        print(q, t, [r["correct"] for r in detail[-3:]], flush=True)
    write_rows(DOC/"condition_geometry.csv", rows)
    write_rows(DOC/"condition_support.csv", detail)


if __name__ == "__main__":
    main()
