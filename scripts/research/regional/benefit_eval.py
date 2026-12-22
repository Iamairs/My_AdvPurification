"""Use the trained repair-value field as a spatial priority under the locked DDIM."""

import torch
from adaptive_protocol import read
from adaptive_screen import setup as adaptive_setup
from benefit_collect import setup
from benefit_fit import load_benefit
from train import config
from zone_eval import run_layouts

from advpur.common.artifacts import file_hash
from advpur.research.regional.benefit import layouts


def comparisons(methods):
    rows = [
        ("attention", "uniform"),
        ("benefit", "uniform"),
        ("benefit", "attention"),
        ("benefit", "benefit_structure"),
        ("benefit", "benefit_rotate"),
        ("benefit", "sensitivity"),
        ("sensitivity", "attention"),
        ("modulated", "attention"),
        ("modulated", "uniform"),
        ("modulated", "joint"),
        ("modulated", "modulated_structure"),
        ("modulated", "modulated_rotate"),
        ("modulated_structure", "attention"),
    ]
    for suffix in ("_protect", "_gain", "_both"):
        rows.extend([(k + suffix, k) for k in ("attention", "modulated")])
        rows.append(("modulated" + suffix, "attention" + suffix))
    return [(a, b) for a, b in rows if a in methods and b in methods]


def main():
    torch.set_num_threads(3)
    cfg = config()
    r = cfg["benefit_eval"]
    stage = r["stage"]
    if stage not in ("validation", "primary"):
        raise ValueError("Expected held-out pair or transfer observations")
    _, base = adaptive_setup(cfg)
    _, root = setup(cfg)
    output = root / "classification" / stage
    output.mkdir(parents=True, exist_ok=True)
    estimator, _, lock = load_benefit(cfg, "cuda")
    prior = read(base / stage / "protocol.json")
    val = root / "val/report"
    if (
        set(lock["ids"]) & set(prior["ids"])
        or read(val / "protocol.json")["regression"] != lock["weights"]
        or f"{file_hash(val / 'summary.csv')}  summary.csv"
        not in (val / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    ):
        raise ValueError("Changed training/validation resources")
    provenance = {
        "weights": lock["weights"],
        "evidence": lock["evidence"],
        "classifier": lock["classifier"]["target"],
        "fit": file_hash(root / "fit.json"),
        "val": file_hash(val / "summary.csv"),
    }

    def propose(x, clf, spatial):
        fields = estimator(x, clf, spatial)
        return layouts(fields, x.shape[-2:]), fields

    run_layouts(
        cfg,
        r,
        stage,
        output,
        base,
        proposer=propose,
        paired_methods=comparisons,
        provenance=provenance,
    )


if __name__ == "__main__":
    main()
