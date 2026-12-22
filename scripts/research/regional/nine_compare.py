"""Matched 9-call tests for spatial variance, spatial release and global calibration."""

import csv
import time

import numpy as np
import pandas as pd
import torch
from adaptive_compare import measures
from adaptive_inputs import inputs
from adaptive_protocol import read, references
from adaptive_report import LOGITS, validate
from adaptive_screen import get_prior
from adaptive_screen import setup as adaptive_setup
from adaptive_select import noise, noise_stream
from adaptive_stability import summarize as stability
from consistency_fit import load_cues, networks
from consistency_fit import setup as gate_setup
from cross_compare import enhanced, policy
from learned_select import candidates, setup
from study import record
from train import config
from vp_compare import record_arrays, storage, summary, variants
from vp_select import check_files

from advpur.common.artifacts import file_hash
from advpur.common.data import make_dataset
from advpur.research.regional.nine import restore
from advpur.research.regional.progress import PairedProgress
from advpur.research.regional.vp_policy import fields


def settings(cfg):
    s, root = setup(cfg)
    a, base = adaptive_setup(cfg)
    _, gate_root = gate_setup(cfg)
    r = cfg["nine"]
    path = r["path"]
    if path not in ("learned", "original", "smoke"):
        raise ValueError("Unknown nine-call study")
    if path == "learned":
        check_files(root / "select", ["selection.json", "select.csv", "select.json"])
        lock = read(root / "selection.json")
        source = read(root / "select/select.json")
        if (
            lock != read(root / "select/selection.json")
            or lock["variance"] != "learned"
            or lock["selection_sha256"] != file_hash(root / "select/select.csv")
            or source["candidates"] != candidates(cfg)["select"]
            or len(source["ids"]) != 413
            or source["seeds"] != s["seeds"]["validation"]
            or not any(
                all(lock[k] == choice[k] for k in choice)
                for choice in source["candidates"]
            )
        ):
            raise ValueError("Changed variance selection")
    else:
        lock = read(base / "selection.json")
        if lock["selection_sha256"] != file_hash(base / "select.csv"):
            raise ValueError("Changed original calibration")
        if path == "smoke":
            lock.update(variance="learned", eta=1.0)
        else:
            root = gate_root / "classification"
    if (
        lock["prior"] != a["models"][lock["model"]]["sha256"]
        or lock["gate"] != "texture"
        or len(lock["grid"]) != 10
        or a["batch"] != 48
    ):
        raise ValueError("Wrong adaptive path")
    rules = r["original" if path == "original" else "learned"]
    return lock, rules, root


def comparisons(methods):
    pairs = [
        ("attention", "uniform"),
        ("attention", "shift"),
        ("attention", "center"),
        ("attention", "fixed"),
        ("uniform", "fixed"),
        ("uniform", "ddim"),
        ("uniform", "flat"),
        ("uniform", "rotate"),
        ("flat", "rotate"),
        ("uniform", "small"),
        ("uniform", "large"),
        ("attention", "ddim_attention"),
        ("attention", "flat_attention"),
        ("ddim_attention", "ddim"),
        ("flat_attention", "flat"),
        ("joint", "attention"),
        ("guard", "joint"),
        ("zone", "uniform"),
        ("zone", "attention"),
        ("single", "attention"),
        ("single", "recalibrate"),
        ("recalibrate", "attention"),
        ("two", "single"),
        ("two", "attention"),
        ("single_uniform", "uniform"),
        ("single", "single_uniform"),
    ]
    for suffix in ("_gain", "_protect", "_both"):
        pairs.extend((m + suffix, m) for m in ("uniform", "attention", "single"))
        pairs.append(("attention" + suffix, "uniform" + suffix))
    return [(a, b) for a, b in pairs if a in methods and b in methods]


def models(cfg, meta, lock):
    gates, chosen = load_cues(cfg)
    tex, clf, other, hashes = networks(cfg, meta["data"]["classes"])
    if (
        hashes != chosen["networks"]
        or chosen["chosen"] != "single"
        or hashes["texture"] != lock["model_hashes"]["texture"]
        or hashes["target"] != lock["classifier"]
        or hashes["target"] != meta["classifier"]
        or (meta["split"] == "val" and meta["source"] != hashes["source"])
    ):
        raise ValueError("Inconsistent deployment resources")
    base, spatial, post = policy(cfg)
    del base
    prior = get_prior(cfg, lock["model"])
    return (tex, clf, other, gates, spatial, prior), chosen, post


def prepare(cfg, stage, phase):
    lock, rules, root = settings(cfg)
    s = cfg["learned"]
    r = cfg["nine"]
    path = r["path"]
    if (
        stage not in ("validation", "primary", "extended")
        or phase not in ("first", "complete")
        or (path == "smoke" and stage != "validation")
    ):
        raise ValueError("Unexpected test stage")
    _, views, y, ids, meta = inputs(cfg, stage)
    del _
    if path == "smoke":
        ids, y = ids[:3], y[:3]
        views = {k: x[:3] for k, x in views.items()}
    if "clean" in views:
        ref = views["clean"]
    else:
        ds = make_dataset(cfg, "test")
        index = {row["output"]: i for i, row in enumerate(ds.records)}
        ref = torch.stack([ds[index[sid]][0] for sid in ids])
    heat, digest = references(cfg, meta["split"], ids)
    nets, chosen, post = models(cfg, meta, lock)
    seeds = s["seeds"][stage]
    keep = seeds[:1] if stage == "primary" and phase == "first" else seeds
    plans = {}
    groups = {}
    for seed in seeds:
        key = "first"
        if stage == "extended":
            key = "extended"
        elif stage == "primary" and seed != seeds[0]:
            key = "repeat"
        plans[str(seed)] = rules[key]
        for name in rules[key]:
            for method in variants([name], rules["adjust"]):
                groups[method] = r["rules"][name][0]
    meta.update(
        lock=lock,
        ids=list(ids),
        stage=stage,
        tag=path,
        seeds=seeds,
        views=list(views),
        plans=plans,
        rules=r["rules"],
        adjust=rules["adjust"],
        save_images=[] if stage == "extended" else rules["save"],
        labels_sha256=digest,
        batch=cfg["adaptive"]["batch"],
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        amp="BF16 denoiser, FP32 image state and classifiers",
        gate_groups=groups,
        consistency=chosen,
        postprocess=post,
        nfe=9,
        scope="smoke" if path == "smoke" else "9-call MSTAR fixed classifier transfer",
    )
    folder = root / ("smoke" if path == "smoke" else stage)
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "protocol.json"
    if file.exists() and read(file) != meta:
        raise ValueError("Different protocol at destination")
    record(file, meta)
    return meta, keep, folder, nets, (views, y, ref, heat)


def rows(x, yy, ref, heat, raw, z, t, gate, clf, old):
    logits = clf(z)
    pred = logits.argmax(1)
    second = old(z).argmax(1) if old is not None else torch.full_like(yy, -1)
    m = measures(z, x, ref, heat, t, gate)
    values = torch.stack([yy, pred, pred == yy, raw, second, *m.values()], 1)
    tab = torch.cat([values, logits], 1)
    if not tab.isfinite().all():
        raise ValueError("Nonfinite grid outputs")
    return tab.tolist()


def run_seed(meta, nets, data, seed, dest, begin):
    tex, clf, other, cues, spatial, prior = nets
    views, y, ref, heat = data
    lock = meta["lock"]
    rules = {k: meta["rules"][k] for k in meta["plans"][str(seed)]}
    old = other if meta["stage"] == "validation" else None
    layouts = list(dict.fromkeys(rule[1] for rule in rules.values()))
    cue_names = sorted({rule[0] for rule in rules.values()} - {"base", "fixed"})
    batch = meta["batch"]
    streams = noise_stream(seed)
    path = dest / f"pred_{seed}.csv"
    tmp = path.with_suffix(".pending")
    progress = PairedProgress(tmp, file_hash(dest / "protocol.json"))
    arrays = storage(
        dest, seed, views, meta["save_images"], resume=bool(progress.completed)
    )
    progress.validate(arrays, len(y), batch)
    with tmp.open("a" if progress.completed else "w", encoding="utf8", newline="") as f:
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
                    "source_pred",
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
        for i in range(0, len(y), batch):
            sl = slice(i, i + batch)
            yy, clean, weights = y[sl].cuda(), ref[sl].cuda(), heat[sl].cuda()
            draws = noise(next(iter(views.values()))[sl].cuda(), streams, lock["grid"])
            if i < progress.completed:
                continue
            for view, images in views.items():
                x = images[sl].cuda()
                raw = clf(x).argmax(1)
                basic = tex(x)[0].sigmoid()
                gates = {"base": basic, "fixed": torch.ones_like(basic)}
                for k in cue_names:
                    gates[k] = cues[k](x, tex, clf, other)
                maps = spatial(x)
                masks = fields(x, clf, maps, layouts)
                for key, (cue, layout, mode) in rules.items():
                    g = gates[cue]
                    z, t = restore(prior, x, g, masks[layout], lock, draws, mode, True)
                    if (view, key) in arrays:
                        arrays[view, key][sl] = z.cpu().numpy()
                    for suffix, out in enhanced(z, x, maps, meta["postprocess"]):
                        val = rows(x, yy, clean, weights, raw, out, t, g, clf, old)
                        for sid, row in zip(meta["ids"][sl], val, strict=True):
                            writer.writerow(
                                [
                                    seed,
                                    sid,
                                    view,
                                    key + suffix,
                                    *map(int, row[:5]),
                                    *row[5:],
                                ]
                            )
                        if key not in meta["adjust"]:
                            break
            progress.mark(f, arrays, i, min(i + batch, len(y)))
            print(
                meta["tag"],
                meta["stage"],
                seed,
                min(i + batch, len(y)),
                round(time.monotonic() - begin, 1),
                flush=True,
            )
    record_arrays(dest, seed, arrays, tmp)
    tmp.replace(path)
    progress.file.unlink(missing_ok=True)


def audit(cfg, meta, df, seed):
    if meta["tag"] == "smoke":
        return
    stage = meta["stage"]
    _, base = adaptive_setup(cfg)
    _, root = setup(cfg)
    _, gate_dir = gate_setup(cfg)
    original = base / stage
    info = read(original / "protocol.json")
    if any(
        info[k] != meta[k]
        for k in ("classifier", "data", "ids", "views", "labels_sha256", "batch")
    ):
        raise ValueError("Different cohort or reference image ordering")
    keys = ["sample", "view"]
    if meta["tag"] == "original":
        files = (
            (original / "summary/SHA256SUMS").read_text(encoding="utf8").splitlines()
        )
        pred = original / f"pred_{seed}.csv"
        for path in (pred, original / "protocol.json"):
            if f"{file_hash(path)}  {path.name}" not in files:
                raise ValueError("Changed original anchor")
        source = pd.read_csv(pred)
        obs = df[df.method == "attention"].set_index(keys).sort_index()
        ref = source[source.method == "attention"].set_index(keys).sort_index()
        if not ref.index.equals(obs.index):
            raise ValueError("Incomplete attention replay")
        np.testing.assert_allclose(ref[LOGITS], obs[LOGITS], rtol=0, atol=0)
        np.testing.assert_array_equal(ref.pred, obs.pred)
        print("DDIM attention replay", seed, len(obs), flush=True)
    elif stage == "validation":
        src = read(root / "select/select.json")
        idx = next(
            j
            for j, spec in enumerate(src["candidates"])
            if all(meta["lock"][k] == spec[k] for k in spec)
        )
        source = pd.read_csv(root / "select/select.csv")
        source = source[(source.candidate == idx) & (source.seed == seed)]
        for variant, gate in (("uniform", "texture"), ("fixed", "fixed")):
            obs = df[df.method == variant].set_index(keys).sort_index()
            ref = source[source.gate == gate].set_index(keys).sort_index()
            if not obs.index.equals(ref.index):
                raise ValueError("Validation mismatch")
            np.testing.assert_array_equal(obs.pred, ref.target)
            np.testing.assert_array_equal(obs.source_pred, ref.source)
            np.testing.assert_allclose(obs.mse, ref.mse, rtol=1e-5, atol=1e-8)
            print("Validation replay", variant, seed, len(obs), flush=True)
    if stage == "validation":
        prior = pd.read_csv(gate_dir / "val.csv")
    else:
        check_files(gate_dir / "audit", ["observations.csv"])
        prior = pd.read_csv(gate_dir / "audit/observations.csv")
    prior = prior.set_index(keys)
    if not prior.index.is_unique:
        raise ValueError("Unexpected gate replicas")
    for group, obs in df.groupby(df.method.map(meta["gate_groups"])):
        if group == "fixed":
            continue
        expected = prior.loc[obs.set_index(keys).index]
        np.testing.assert_array_equal(expected.pred, obs.raw_pred)
        np.testing.assert_allclose(obs.gate, expected[group], rtol=2e-5, atol=2e-6)
    print("Global gate replay", seed, len(df), flush=True)


def report(df, meta, seeds, name, folder, az):
    methods = variants(meta["plans"][str(seeds[-1])], meta["adjust"])
    pairs = comparisons(methods)
    summary(df, meta, seeds, methods, folder / name, az, pairs)
    if meta["stage"] == "primary" and len(seeds) == 3:
        out = folder / "stability"
        out.mkdir(exist_ok=True)
        stability(
            df[df.method.isin(methods)],
            dict(meta, seeds=seeds, methods=methods),
            az,
            out,
            pairs,
        )
        (out / "SHA256SUMS").write_text(
            "".join(f"{file_hash(p)}  {p.name}\n" for p in sorted(out.glob("*.csv"))),
            encoding="utf8",
        )


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    phase = cfg["nine"].pop("phase")
    stage = cfg["nine"]["stage"]
    meta, keep, folder, nets, data = prepare(cfg, stage, phase)
    _, base = adaptive_setup(cfg)
    az = (
        pd.read_csv(base / "azimuths.csv", index_col="sample")
        if stage != "validation"
        else None
    )
    frames = []
    begin = time.monotonic()
    for seed in keep:
        file = folder / f"pred_{seed}.csv"
        if not file.exists():
            run_seed(meta, nets, data, seed, folder, begin)
        manifest = read(folder / f"images_{seed}/manifest.json")
        if manifest["pred_sha256"] != file_hash(file) or manifest[
            "protocol_sha256"
        ] != file_hash(folder / "protocol.json"):
            raise ValueError("Grid observations changed")
        df = pd.read_csv(file)
        methods = variants(meta["plans"][str(seed)], meta["adjust"])
        validate(df, dict(meta, seeds=[seed], methods=methods))
        audit(cfg, meta, df, seed)
        frames.append(df)
        if stage == "primary" and len(frames) == 1:
            report(df, meta, [seed], "first", folder, az)
    if len(keep) == len(meta["seeds"]):
        report(pd.concat(frames, ignore_index=True), meta, keep, "combined", folder, az)


if __name__ == "__main__":
    main()
