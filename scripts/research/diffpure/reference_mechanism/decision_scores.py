"""Falsification controls for predicting a deep feature solely for linear classification."""
import torch
from torch.nn import functional as F

from common import DOC, begin, fetch, json_hash, paths, reg, ro, sha, tr, write_rows
from sweep import results
from advpur.research.diffpure.reference_mechanism import decision as dec


def gap(v):
    return tr.blocks(v)[3][:, :512]


@torch.no_grad()
def main():
    spec = begin()
    fc = paths.classifier(spec, "cpu").backbone.fc
    basis = dec.decision_basis(fc.weight)
    train = fetch(spec, "train", "clean")
    y = train["deep"][:, 0]
    mean = y.mean(0)
    raw = results(spec, "raw", "test")
    truth = gap(raw["stats"]["clean"])
    labels = raw["y"]
    meta = dict(source=json_hash(spec), train=json_hash(train["ids"]), test=json_hash(raw["ids"]),
                classifier=spec["classifier"]["sha256"], script=sha(__file__), code=sha(dec.__file__),
                reference=sha(ro.__file__), dimension=y.size(1), rank=len(basis), levels=[180, 220],
                device="cpu", torch=str(torch.__version__))
    paths.write_once(DOC/"decision.json", meta)
    rows, evidence, items = [], [], []
    for level in meta["levels"]:
        source = results(spec, f"dm_{level}", "train")
        query = results(spec, f"dm_{level}", "test")
        assert source["ids"] == train["ids"] and query["ids"] == raw["ids"]
        assert torch.equal(train["y"], source["y"]) and torch.equal(labels, query["y"])
        h = source["stats"]["clean"]
        observed = gap(h)
        m = observed.mean(0)
        scale = y.std(0)/observed.std(0).clamp_min(1e-5)
        fit = ro.SemanticReference(reg.select(h), y)
        fit_logits = ro.SemanticReference(reg.select(h), fc(y))
        # Independently solve both systems in float64 to check the linear identity,
        # then report rounding and decision differences from the deployed float32 heads.
        encoded = [a.double() for a in reg.select(h)]
        linear64 = lambda x: F.linear(x, fc.weight.double(), fc.bias.double())
        features64 = ro.SemanticReference(encoded, y.double())
        logits64 = ro.SemanticReference(encoded, linear64(y.double()))
        fit_y = ro.SemanticReference(reg.select(h), F.one_hot(train["y"], 10).float())
        fit_gap = ro.SemanticReference([observed[:, None]], y)
        for route, v in query["stats"].items():
            blocks = reg.select(v)
            full = fit(blocks)
            scores = fc(full)
            projected = dec.projected(full, basis)
            no_instance = dec.replace_residual(full, basis, mean)
            direct = fit_logits(blocks)
            q64 = [a.double() for a in blocks]
            error64 = (linear64(features64(q64))-logits64(q64)).abs().max()
            if not torch.isfinite(error64) or error64 > 1e-9:
                raise ValueError(f"Float64 affine equivalence failed {error64}")
            for substitute in (projected, no_instance):
                torch.testing.assert_close(dec.centered(fc(substitute)), dec.centered(scores), atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(full.norm(dim=-1), no_instance.norm(dim=-1))
            pred = dict(original=fc(gap(v)), mean=fc(gap(v)-m+mean),
                        affine=fc((gap(v)-m)*scale+mean), gap_krr=fc(fit_gap([gap(v)[:, None]])),
                        joint=scores, logit_krr=direct, one_hot_krr=fit_y(blocks),
                        projected=fc(projected), common_residual=fc(no_instance))
            hits = {}
            for name, logits in pred.items():
                target = logits.argmax(1)
                hits[name] = target
                rows.append(dict(level=level, route=route, method=name, n=len(labels),
                                 correct=int((target == labels).sum()),
                                 pct=round(100*float((target == labels).double().mean()), 4),
                                 changed=int((target != scores.argmax(1)).sum())))
            unc = full-projected
            clean = truth-dec.projected(truth, basis)
            own, other = dec.within_class_match(unc, clean, labels)
            cos = lambda a, b: F.cosine_similarity(a, b, dim=-1)
            evidence.append(dict(level=level, route=route, n=len(labels),
                                 max_logit_error=float((scores-direct).abs().max()), max_float64=float(error64),
                                 residual_energy=float((unc.square().sum(1)/full.square().sum(1)).mean()),
                                 own_cos=float(own.mean()), other_cos=float(other.mean()),
                                 delta=float((own-other).mean()), better=int((own > other).sum()),
                                 full_cos=float(cos(full, truth).mean()),
                                 common_cos=float(cos(no_instance, truth).mean())))
            for i, sid in enumerate(query["ids"]):
                items.append(dict(level=level, route=route, sample=sid, label=int(labels[i]),
                                  own=round(float(own[i]), 6), other=round(float(other[i]), 6),
                                  **{k: int(value[i]) for k, value in hits.items()}))
            print(level, route, [r["correct"] for r in rows[-len(hits):]], evidence[-1])
    write_rows(DOC/"decision_scores.csv", rows)
    write_rows(DOC/"decision_info.csv", evidence)
    write_rows(DOC/"decision_items.csv", items)


if __name__ == "__main__":
    main()
