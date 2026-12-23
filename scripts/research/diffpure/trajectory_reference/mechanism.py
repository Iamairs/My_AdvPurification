"""Decompose reference error on paired validation trajectories. No new sampling."""
import torch

from probe import DOC, count, predict, read_data, write_rows
from advpur.research.diffpure.trajectory_readout import agreement_radius, FirstStepReference


def decomposition(clean, pgd, target, fc):
    for name in clean:
        intrinsic = clean[name] - target
        change = pgd[name] - clean[name]
        total = (pgd[name]-target).square().mean()
        bias = intrinsic.square().mean()
        drift = change.square().mean()
        interaction = 2*(intrinsic*change).mean()
        torch.testing.assert_close(total, bias+drift+interaction)
        yield dict(source=name, clean_error=float(bias), paired_drift=float(drift),
                   interaction=float(interaction), total=float(total),
                   closer_than_end=count((pgd[name]-target).norm(dim=1) <
                                         (pgd["fc_end"]-target).norm(dim=1)),
                   teacher_match=count(fc(pgd[name]).argmax(1) == fc(target).argmax(1)))


def reliability(route, refs, target, fc, y):
    primary = refs["123_first"]
    pred = fc(primary).argmax(1)
    right = pred == y
    teacher = fc(target).argmax(1)
    end_right = fc(refs["fc_end"]).argmax(1) == y
    pairs = dict(single=[], layers=["1_first", "2_first", "3_first"],
                 time=["123_mid", "123_end"],
                 layers_time=["1_first", "2_first", "3_first", "123_mid", "123_end"])
    for name, others in pairs.items():
        features = torch.stack([primary]+[refs[key] for key in others], 1)
        radius = agreement_radius(features, fc)
        order = radius.argsort(descending=True, stable=True)
        for rule in ("positive", "top50", "top75", "top90"):
            selected = radius > 0
            if rule != "positive":
                selected = torch.zeros_like(selected)
                selected[order[:round(len(y)*int(rule[3:])/100)]] = True
            single = agreement_radius(primary[:, None], fc)
            matched = single.argsort(descending=True, stable=True)[:count(selected)]
            yield dict(route=route, source=name, rule=rule, n=len(y), used=count(selected),
                       wrong=count(selected & ~right), matched_single_wrong=count(~right[matched]),
                       teacher_mismatch=count(selected & (pred != teacher)),
                       rescued=count(selected & ~end_right & right),
                       spoiled=count(selected & end_right & ~right),
                       missed_rescue=count(~selected & ~end_right & right),
                       outside_radius=count(selected & ((target-primary).norm(dim=1) >= radius)))


@torch.no_grad()
def main():
    fc, train, views = read_data()
    refs = predict(train, views)
    module = FirstStepReference(train["stats"][:, 1], train["deep"][:, 0])
    for route, v in views.items():
        feature, radius = module.from_stats(v["stats"][:, 1], fc)
        keys = ["123_first", "1_first", "2_first", "3_first"]
        anchors = torch.stack([refs[route][k] for k in keys], 1)
        torch.testing.assert_close(feature, anchors[:, 0])
        torch.testing.assert_close(radius, agreement_radius(anchors, fc))
    target = views["clean"]["deep"][:, 0]
    write_rows(DOC/"drift.csv", list(decomposition(refs["clean"], refs["pgd"], target, fc)))
    write_rows(DOC/"reliability.csv", [row for route, v in refs.items()
               for row in reliability(route, v, target, fc, views[route]["y"])])


if __name__ == "__main__":
    main()
