"""One frozen 9-call DDIM, two target classifiers and their own cached observations."""

import csv
import time

import numpy as np
import pandas as pd
import torch
from adaptive_compare import measures
from adaptive_protocol import read, references
from adaptive_report import LOGITS
from adaptive_screen import setup as adaptive_setup
from adaptive_select import noise, noise_stream
from adaptive_stats import paired
from cross_inputs import setup, verified
from spatial_fit import fit_dir, load_evidence
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional.adaptive import sample
from advpur.research.regional.bundle import load_bundle
from advpur.research.regional.detail import enhance, weights
from advpur.research.regional.policies import priorities, times
from advpur.research.regional.progress import PairedProgress
from advpur.research.regional.routing import attention
from advpur.research.regional.texture import TextureAdjustment


def policy(cfg):
    _, base = adaptive_setup(cfg)
    _, spatial = fit_dir(cfg)
    texture = resolve_path(cfg["gain_recovery"]["output"])
    bundle = base / "inference"
    net, digest = load_evidence(cfg)
    lock = read(base / "floor/selection.json")
    if lock["selection_sha256"] != file_hash(base / "floor/select.csv"):
        raise ValueError("Different validation source")
    protection = read(spatial / "protection/validation/selection.json")
    gain = read(texture / "validation/selection.json")
    model = read(bundle / "policy.json")
    if (
        protection["lock"] != lock
        or gain["anchor"] != lock
        or protection["net"] != digest
        or gain["net"] != digest
        or model["source_texture"] != lock["model_hashes"]["texture"]
        or any(
            model[k] != lock[k]
            for k in ("classifier", "prior", "grid", "eta", "high", "gate")
        )
        or protection["predictions"]
        != file_hash(spatial / "protection/validation/pred.csv")
        or gain["pred"] != file_hash(texture / "validation/pred.csv")
    ):
        raise ValueError("Changed calibration evidence or deployment")
    base_model = load_bundle(
        bundle, device="cuda", layout="uniform", floor=lock["floor"], bf16=True
    )
    spec = {
        "lock": lock,
        "net": digest,
        "policy": file_hash(bundle / "policy.json"),
        "texture": gain["settings"]["rule"],
        "protection": protection["methods"][protection["chosen"]["paired"]],
    }
    return base_model, net, spec


def enhanced(z, x, maps, spec):
    op = TextureAdjustment(x, z, maps)
    yield "", z
    for tag, rule, protection in [
        ("_gain", spec["texture"], None),
        ("_protect", {}, spec["protection"]),
        ("_both", spec["texture"], spec["protection"]),
    ]:
        yield tag, op.apply(rule=rule, protect=protection)


def detail_versions(z, x, maps, spec, fields, extras):
    yield from enhanced(z, x, maps, spec)
    if extras and (
        spec["texture"]["highpass"] != 5 or spec["texture"]["strength"] != 1.12
    ):
        raise ValueError("Changed gain calibration")
    for layout in extras:
        yield "_detail_" + layout, enhance(z, fields[layout])


def summarize(df, meta, out, base):
    keys = ["method", "seed", "sample", "view"]
    expected = pd.MultiIndex.from_product(
        [meta[k] for k in ["methods", "seeds", "ids", "views"]], names=keys
    )
    if (
        df.duplicated(keys).any()
        or len(df) != len(expected)
        or len(expected.difference(df.set_index(keys).index))
        or not np.isfinite(df.select_dtypes("number")).all().all()
        or (df.pred != df[LOGITS].to_numpy().argmax(1)).any()
        or (df.correct != (df.pred == df.label)).any()
        or df.groupby("sample").label.nunique().max() != 1
        or df.groupby(["sample", "view"]).raw_pred.nunique().max() != 1
    ):
        raise ValueError("Missing or inconsistent predictions")
    time_budget = df.groupby(["sample", "view", "seed"]).mean_T
    if (time_budget.max() - time_budget.min()).abs().max() > 1e-3:
        raise ValueError("Mean time is not matched")
    raw = df.drop_duplicates(["sample", "view"])
    raw.assign(correct=raw.raw_pred == raw.label).groupby("view").correct.agg(
        ["sum", "size", "mean"]
    ).to_csv(out / "raw.csv")
    table = df.pivot(index=keys[:-1], columns="view", values="correct")[meta["views"]]
    table["all"] = table.min(axis=1)
    table.groupby(["method", "seed"]).sum().to_csv(out / "counts.csv")
    stats = table.groupby("method").mean() * 100
    stats.to_csv(out / "accuracy.csv")
    cmp = [("attention", "uniform"), ("attention", "shift"), ("shift", "uniform")]
    for suffix in ["_gain", "_protect", "_both"]:
        cmp.extend([(k + suffix, k) for k in ("uniform", "attention")])
        cmp.append(("attention" + suffix, "uniform" + suffix))
    for prefix in ("uniform", "attention"):
        for a, b in [
            ("h", "gain"),
            ("focus", "h"),
            ("focus", "rotate_h_focus"),
            ("h_joint", "focus"),
            ("joint", "rotate_a"),
            ("joint", "scatter"),
            ("joint", "gain"),
            ("focus", "joint"),
        ]:
            first = f"{prefix}_detail_{a}"
            second = f"{prefix}_detail_{b}" if b != "gain" else f"{prefix}_gain"
            if first in meta["methods"] and second in meta["methods"]:
                cmp.append((first, second))
    angles = pd.read_csv(base / "azimuths.csv", index_col="sample")
    paired(table, cmp, angles).to_csv(out / "paired.csv", index=False)
    df.groupby(["method", "view"])[
        ["gate", "mean_T", "std_T", "asc_cos", "asc_mse", "mse", "edit"]
    ].mean().to_csv(out / "quality.csv")
    files = sorted(out.glob("*.csv")) + [out / "protocol.json"]
    (out / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )
    print(meta["name"], stats.round(2).to_string(), flush=True)


@torch.no_grad()
def run(cfg, name, model, net, spec):
    s, root = setup(cfg)
    _, base = adaptive_setup(cfg)
    clf, views, labels, meta = verified(cfg, name)
    original = read(root / f"identity_{name}.json")
    if any(original[k] != v for k, v in meta.items()):
        raise ValueError("Different target or validation probe")
    out = root / name
    out.mkdir(exist_ok=True)
    ids = meta["ids"]
    batch = meta["batch"]
    heat, reference_digest = references(cfg, "test", ids)
    layouts = ["uniform", "attention", "shift"]
    methods = [
        k + suffix
        for k in layouts
        for suffix in ([""] if k == "shift" else ["", "_gain", "_protect", "_both"])
    ]
    extras = s.get("detail", [])
    methods.extend(
        k + "_detail_" + layout for k in ["uniform", "attention"] for layout in extras
    )
    lock = spec["lock"]
    grid = lock["grid"]
    meta.update(
        spec=spec,
        seeds=s["seeds"],
        methods=methods,
        reference=reference_digest,
        attention_model=lock["classifier"],
        autocast="bfloat16 DDIM only",
        nfe=len(grid) - 1,
        device=torch.cuda.get_device_name(),
    )
    if (out / "protocol.json").exists() and read(out / "protocol.json") != meta:
        raise ValueError("Output directory in use by different protocol")
    record(out / "protocol.json", meta)
    start = time.monotonic()
    for seed in meta["seeds"]:
        streams = noise_stream(seed)
        final = out / f"pred_{seed}.csv"
        if final.exists():
            continue
        tmp = final.with_suffix(".pending")
        progress = PairedProgress(tmp, file_hash(out / "protocol.json"))
        progress.validate({}, len(ids), batch)
        with tmp.open(
            "a" if progress.completed else "w", encoding="utf8", newline=""
        ) as f:
            writer = csv.writer(f)
            if not progress.completed:
                writer.writerow(
                    [
                        "seed",
                        "sample",
                        "view",
                        "method",
                        "label",
                        "pred",
                        "correct",
                        "raw_pred",
                        "mean_T",
                        "std_T",
                        "gate",
                        "mse",
                        "edit",
                        "asc_cos",
                        "asc_mse",
                        *LOGITS,
                    ]
                )
            for i in range(0, len(ids), batch):
                sl = slice(i, i + batch)
                ref = views["clean"][sl].cuda()
                h = heat[sl].cuda()
                y = labels[sl].cuda()
                draws = noise(ref, streams, grid)
                if i < progress.completed:
                    continue
                for view, tensor in views.items():
                    x = tensor[sl].cuda()
                    raw = clf(x).argmax(1)
                    gate = model.evidence(x)[0][lock["gate"]]
                    fields = priorities(x, model.classifier)
                    spatial = net(x)
                    boost = (
                        weights(x, spatial, attention(model.classifier, x))
                        if extras
                        else {}
                    )
                    for layout in layouts:
                        t = times(
                            gate,
                            fields[layout],
                            lock["high"],
                            grid[0],
                            floor=lock["floor"],
                        )
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            z = sample(model.prior, x, t, grid, draws, lock["eta"])
                        for suffix, image in detail_versions(
                            z,
                            x,
                            spatial,
                            spec,
                            boost,
                            extras if layout != "shift" else [],
                        ):
                            if layout == "shift" and suffix:
                                break
                            logits = clf(image)
                            pred = logits.argmax(1)
                            metrics = measures(image, x, ref, h, t, gate)
                            info = torch.stack(
                                [y, pred, pred == y, raw, *metrics.values()], 1
                            )
                            rows = torch.cat([info, logits], 1).tolist()
                            for sid, row in zip(ids[sl], rows, strict=True):
                                writer.writerow(
                                    [
                                        seed,
                                        sid,
                                        view,
                                        layout + suffix,
                                        *map(int, row[:4]),
                                        *row[4:],
                                    ]
                                )
                progress.mark(f, {}, i, min(i + batch, len(ids)))
                print(
                    name,
                    seed,
                    min(i + batch, len(ids)),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        tmp.replace(final)
        progress.file.unlink(missing_ok=True)
    df = pd.concat(
        [pd.read_csv(out / f"pred_{seed}.csv") for seed in meta["seeds"]],
        ignore_index=True,
    )
    summarize(df, meta, out, base)


if __name__ == "__main__":
    torch.set_num_threads(3)
    cfg = config()
    model, net, spec = policy(cfg)
    for name in cfg["cross"]["classifiers"]:
        run(cfg, name, model, net, spec)
