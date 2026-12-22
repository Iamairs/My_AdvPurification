"""Prespecified, classifier-free near-scatter and low-return spatial scheduling."""

import csv
import time

import numpy as np
import pandas as pd
import torch
from adaptive_compare import measures
from adaptive_inputs import inputs
from adaptive_protocol import read, references
from adaptive_report import LOGITS, METRICS, validate
from adaptive_screen import setup as adaptive_setup
from adaptive_select import noise, noise_stream
from adaptive_stats import paired
from cross_compare import enhanced, policy
from spatial_anchor import existing_image
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional.adaptive import sample
from advpur.research.regional.policies import priorities, times
from advpur.research.regional.progress import PairedProgress
from advpur.research.regional.zones import zone_maps


def setup(cfg):
    settings = cfg["zones"]
    stage = settings["stage"]
    if stage not in ("validation", "primary"):
        raise ValueError("Unexpected stage")
    root = resolve_path(settings["output"]) / stage
    root.mkdir(exist_ok=True, parents=True)
    _, base = adaptive_setup(cfg)
    return settings, stage, root, base


def per_seed(settings, stage, seed):
    first = settings["seeds"][stage][0]
    layouts = (
        settings["layouts"]
        if stage == "validation" or seed == first
        else settings["confirming"]
    )
    return [
        *settings["anchors"],
        *layouts,
        *[
            k + suffix
            for k in settings["postprocess"]
            for suffix in ("_gain", "_protect", "_both")
        ],
    ]


def comparison(methods):
    rows = [
        ("attention", "uniform"),
        ("zone", "uniform"),
        ("zone", "attention"),
        ("zone", "center"),
        ("zone", "shift"),
    ]
    for key in [
        "zone_local",
        "zone_guard",
        "zone_shift",
        "bright_zone",
        "near",
        "dark",
    ]:
        if key in methods:
            rows.extend([("zone", key), (key, "uniform")])
    for suffix in ("_gain", "_protect", "_both"):
        rows.append(("zone" + suffix, "attention" + suffix))
        rows.extend((name + suffix, name) for name in ("attention", "zone"))
    return rows


def report(frame, out, meta, angles, stem, paired_methods=comparison):
    methods = meta["methods"]
    df = frame[frame.method.isin(methods)].copy()
    validate(df, meta)
    for a, b in (("zone", "zone_shift"), ("benefit", "benefit_rotate")):
        if b not in methods:
            continue
        sd = df.pivot(
            index=["seed", "sample", "view"], columns="method", values="std_T"
        )
        if (sd[a] - sd[b]).abs().max() > 0.0001:
            raise ValueError("Spatial control changed time distribution")
    wide = df.pivot(
        index=["method", "seed", "sample"], columns="view", values="correct"
    )[meta["views"]]
    wide["all"] = wide.min(axis=1)
    wide.groupby(["method", "seed"]).sum().to_csv(out / f"{stem}_counts.csv")
    acc = wide.groupby("method").mean() * 100
    acc.to_csv(out / f"{stem}_accuracy.csv")
    df.groupby(["method", "view"])[METRICS].mean().to_csv(out / f"{stem}_quality.csv")
    paired(wide, paired_methods(methods), angles).to_csv(
        out / f"{stem}_paired.csv", index=False
    )
    print(stem, acc.round(2).to_string(), flush=True)


def output_row(seed, ids, view, method, x, z, clf, raw, y, t, g, ref, h):
    logits = clf(z)
    pred = logits.argmax(1)
    m = measures(z, x, ref, h, t, g)
    vals = torch.stack([y, pred, pred == y, raw, *m.values()], 1)
    for sid, row in zip(ids, torch.cat([vals, logits], 1).tolist(), strict=True):
        yield [seed, sid, view, method, *map(int, row[:4]), *row[4:]]


def read_baseline(source, seed, settings):
    file = source / f"pred_{seed}.csv"
    sha = read(source / "protocol.json")
    if not file.exists() or not (source / "summary/SHA256SUMS").exists():
        raise ValueError("Complete the source evaluation first")
    digest = file_hash(file)
    if (
        f"{digest}  {file.name}"
        not in (source / "summary/SHA256SUMS").read_text().splitlines()
    ):
        raise ValueError("Unexpected baseline source")
    df = pd.read_csv(file)
    validate(df, dict(sha, seeds=[seed]))
    df = df[df.method.isin(settings["anchors"])].copy()
    return df, digest


def main():
    torch.set_num_threads(3)
    cfg = config()
    run_layouts(cfg, *setup(cfg))


@torch.no_grad()
def run_layouts(
    cfg,
    r,
    stage,
    root,
    base,
    *,
    proposer=None,
    paired_methods=comparison,
    provenance=None,
):
    """Reuse locked baselines, exact noise streams, timing and output checks."""
    source = base / stage
    parent = read(source / "protocol.json")
    model, net, spec = policy(cfg)
    lock = parent["lock"]
    clf, views, y, ids, meta = inputs(cfg, stage)
    seeds = r["seeds"][stage]
    heat, label_hash = references(cfg, meta["split"], ids)
    if (
        list(ids) != parent["ids"]
        or list(views) != parent["views"]
        or seeds != parent["seeds"]
        or any(meta.get(k) != parent.get(k) for k in ("classifier", "cache", "data"))
        or label_hash != parent["labels_sha256"]
        or r["floor"] != 1
        or any(
            lock[k] != spec["lock"][k]
            for k in (
                "model",
                "prior",
                "classifier",
                "model_hashes",
                "gate",
                "grid",
                "high",
                "eta",
            )
        )
    ):
        raise ValueError("Changed input, classifier or noise protocol")
    batch = parent["batch"]
    if provenance is not None:
        meta["estimator"] = provenance
        if (
            provenance["evidence"] != spec["net"]
            or provenance["classifier"] != meta["classifier"]
        ):
            raise ValueError("Changed spatial estimator")
    grid = lock["grid"]
    references_by_seed, hashes = {}, {}
    for seed in seeds:
        base_pred, digest = read_baseline(source, seed, r)
        references_by_seed[seed] = base_pred
        hashes[str(seed)] = digest
    meta.update(
        views=list(views),
        ids=list(ids),
        batch=batch,
        seeds=seeds,
        stage=stage,
        method_sets={str(seed): per_seed(r, stage, seed) for seed in seeds},
        spec=spec,
        settings=r,
        lock=lock,
        source=file_hash(source / "protocol.json"),
        baseline=hashes,
        labels_sha256=label_hash,
        nfe=len(grid) - 1,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        scope="exploratory fixed classifier transfer",
    )
    path = root / "protocol.json"
    if path.exists() and read(path) != meta:
        raise ValueError("Different protocol in this folder")
    record(path, meta)
    history = []
    start = time.monotonic()
    for seed in seeds:
        methods = per_seed(r, stage, seed)
        df = references_by_seed[seed]
        selected = df[df.method == "attention"].set_index(["view", "sample"])
        archive = root / f"pred_{seed}.csv"
        if not archive.exists():
            temp = archive.with_suffix(".pending")
            streams = noise_stream(seed)
            cached = {}
            for view in views:
                img = existing_image(source, seed, view, "attention")
                if img:
                    cached[view] = torch.from_numpy(np.load(img, allow_pickle=False))
            progress = PairedProgress(temp, file_hash(path))
            progress.validate({}, len(ids), batch)
            examples = {}
            demo_paths = {}
            if seed == seeds[0]:
                demo_paths = {
                    j: root / f"examples_{seed}_{j}.pending"
                    for j in range(0, len(ids), 4 * batch)
                }
            with temp.open(
                "a" if progress.completed else "w", encoding="utf8", newline=""
            ) as stream:
                wr = csv.writer(stream)
                if not progress.completed:
                    wr.writerow(df.columns)
                for i in range(0, len(ids), batch):
                    sl = slice(i, i + batch)
                    ref = views["clean"][sl].cuda()
                    draws = noise(ref, streams, grid)
                    if i < progress.completed:
                        if i in demo_paths:
                            examples[ids[i]] = torch.load(
                                demo_paths[i], map_location="cpu", weights_only=True
                            )
                        continue
                    h = heat[sl].cuda()
                    yy = y[sl].cuda()
                    for view, tensor in views.items():
                        x = tensor[sl].cuda()
                        g = model.evidence(x)[0][lock["gate"]]
                        spatial = net(x)
                        if proposer is None:
                            fields, scores = zone_maps(
                                x, spatial, r["radius"], r["darkness"], r["transition"]
                            )
                        else:
                            fields, scores = proposer(x, clf, spatial)
                        fields["attention"] = priorities(x, clf)["attention"]
                        raw = clf(x).argmax(1)
                        for layout, field in fields.items():
                            if layout not in methods:
                                continue
                            t = times(
                                g, field, lock["high"], grid[0], r["boost"], r["floor"]
                            )
                            if layout == "attention" and view in cached:
                                z = cached[view][sl].cuda()
                            else:
                                with torch.autocast("cuda", dtype=torch.bfloat16):
                                    z = sample(
                                        model.prior, x, t, grid, draws, lock["eta"]
                                    )
                            if layout == "attention":
                                expected = selected.loc[view].loc[list(ids[sl])]
                                logits = clf(z)
                                if not np.array_equal(
                                    logits.argmax(1).cpu().numpy(),
                                    expected.pred.to_numpy(),
                                ):
                                    raise ValueError("Different attention predictions")
                                torch.testing.assert_close(
                                    logits.cpu(),
                                    torch.tensor(
                                        expected[LOGITS].values, dtype=torch.float32
                                    ),
                                    rtol=1e-5,
                                    atol=1e-5,
                                )
                            for suffix, v in enhanced(z, x, spatial, spec):
                                key = layout + suffix
                                if layout != "attention" or suffix:
                                    wr.writerows(
                                        output_row(
                                            seed,
                                            ids[sl],
                                            view,
                                            key,
                                            x,
                                            v,
                                            clf,
                                            raw,
                                            yy,
                                            t,
                                            g,
                                            ref,
                                            h,
                                        )
                                    )
                                if i in demo_paths:
                                    demo = examples.setdefault(ids[i], {}).setdefault(
                                        view, {}
                                    )
                                    demo[key] = v[0].cpu().clone()
                                    if not suffix:
                                        demo[layout + "_time"] = t[0].cpu().clone()
                                    if (
                                        layout == r.get("example", "zone")
                                        and not suffix
                                    ):
                                        demo["input"] = x[0].cpu().clone()
                                        for name in r.get("maps", ("near", "dark")):
                                            demo[name + "_score"] = (
                                                scores[name][0].cpu().clone()
                                            )
                                if layout not in r["postprocess"]:
                                    break
                    if i in demo_paths:
                        torch.save(examples[ids[i]], demo_paths[i])
                    progress.mark(stream, {}, i, min(i + batch, len(ids)))
                    print(
                        stage,
                        seed,
                        min(i + batch, len(ids)),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            if examples:
                torch.save(examples, root / f"examples_{seed}.pt")
            temp.replace(archive)
            progress.file.unlink(missing_ok=True)
            for sample_path in demo_paths.values():
                sample_path.unlink(missing_ok=True)
        current = pd.concat([df, pd.read_csv(archive)], ignore_index=True)
        validate(current, dict(meta, methods=methods, seeds=[seed]))
        history.append(current)
    angles = (
        pd.read_csv(base / "azimuths.csv", index_col="sample")
        if stage == "primary"
        else None
    )
    if stage == "primary":
        report(
            history[0],
            root,
            dict(meta, methods=per_seed(r, stage, seeds[0]), seeds=seeds[:1]),
            angles,
            "first",
            paired_methods,
        )
    report(
        pd.concat(history, ignore_index=True),
        root,
        dict(meta, methods=per_seed(r, stage, seeds[-1])),
        angles,
        "combined",
        paired_methods,
    )
    files = sorted(root.glob("*.csv")) + sorted(root.glob("*.pt")) + [path]
    (root / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


if __name__ == "__main__":
    main()
