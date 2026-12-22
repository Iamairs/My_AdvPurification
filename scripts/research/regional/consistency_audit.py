"""Frozen gate transfer, including benign changes and independent fixed caches."""

import numpy as np
import pandas as pd
import torch
from adaptive_gate_audit import benign
from adaptive_inputs import inputs
from adaptive_protocol import read
from adaptive_screen import setup as adaptive_setup
from consistency_fit import evaluate, infer, load_cues, networks, setup, summarize
from study import record
from train import config

from advpur.common.artifacts import file_hash


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    s, root = setup(cfg)
    _, common = adaptive_setup(cfg)
    gates, lock = load_cues(cfg)
    _, views, y, ids, meta = inputs(cfg, "primary")
    _, extra, ey, idx, info = inputs(cfg, "extended")
    tex, clf, other, hashes = networks(cfg, meta["data"]["classes"])
    prior = read(root / "protocol.json")
    if (
        info["classifier"] != meta["classifier"]
        or not ey.equal(y)
        or list(ids) != list(idx)
        or hashes != lock["networks"]
        or set(ids) & (set(prior["train"]["ids"]) | set(prior["val"]["ids"]))
    ):
        raise ValueError("Different model or split")
    views.update(extra)
    views.update(benign(views["clean"]))
    chosen = ["texture", lock["chosen"], "two"]
    out = root / "audit"
    out.mkdir(exist_ok=True)
    meta.update(
        ids=ids,
        views=list(views),
        methods=chosen,
        selection=lock,
        extended=info["supplementary"],
        scope="post-selection global gate diagnostics",
        seeds={"benign": 9753},
        batch=s["batch"],
    )
    mpath = out / "protocol.json"
    if mpath.exists() and read(mpath) != meta:
        raise ValueError("Different transfer cohort")
    record(mpath, meta)
    params = torch.load(root / "fit.pt", weights_only=True, map_location="cpu")
    weights = {k: params[k] for k in chosen}
    frame, blocks = infer(views, y, ids, (tex, clf, other), s, False)
    data = evaluate(frame, blocks, weights)
    source = pd.read_csv(common / "gate_audit/values.csv")
    obs = source[source.model == cfg["texture"]["seeds"][0]].set_index(
        ["sample", "view"]
    )
    ref = obs.loc[data.set_index(["sample", "view"]).index]
    np.testing.assert_allclose(data.base.values, ref.gate.values, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(1 - data.wrong.values, ref.correct.values)
    for k in chosen:
        for key in ("clean", "pgd4", "autoattack", "deepfool"):
            actual = gates[k](
                views[key][: s["batch"]].cuda(), tex, clf, other
            ).flatten()
            np.testing.assert_allclose(
                actual.cpu().numpy(),
                data[data.view == key][k].values[: len(actual)],
                rtol=2e-5,
                atol=2e-6,
            )
    data.to_csv(out / "observations.csv", index=False)
    results = summarize(data, weights)
    results["mean_time"] = 1 + 149 * results.level
    results.to_csv(out / "summary.csv", index=False)
    print(
        results.pivot(index="view", columns="method", values="mean_time")
        .round(2)
        .to_string()
    )
    files = sorted(out.glob("*.csv")) + [mpath]
    (out / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


if __name__ == "__main__":
    main()
