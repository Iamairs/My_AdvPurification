"""Single-device frozen-candidate training and validation. Never opens test data."""

from dataclasses import asdict, dataclass
from pathlib import Path
import time

import torch

from ....common.artifacts import atomic_json, file_hash, json_hash
from ..reference_mechanism.image_measures import measures
from . import model, objectives, protocol as p, training_data
from .statistics import intervals
from .training_data import Study, take

DOC = p.DOC / "validation"


@dataclass(frozen=True)
class Trial:
    kind: str
    weight: float
    mode: str = "dual"
    pair: str = "standard"

    @property
    def name(self):
        return f"{self.pair}_{self.mode}_{self.kind}_{self.weight:g}"


def training_id(study, trial):
    return dict(study=study.cache_id, trial=asdict(trial), plan=study.plan, model=p.WEIGHT, reader=p.resources.READER,
                codes={key: file_hash(path) for key, path in (
                    ("model", model.__file__), ("training_data", training_data.__file__),
                    ("objectives", objectives.__file__), ("train", __file__))})


def checkpoint(root, name):
    if Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError("Unexpected trial name")
    return root / "weights" / f"{name}.pt"


def load(root, name, device, *, expected=None, sha=None):
    path = checkpoint(root, name)
    rec = p.read(path.with_suffix(".json"))
    identity = rec["identity"]
    trial = Trial(**identity["trial"])
    if (name != trial.name or identity["model"] != p.WEIGHT or identity["reader"] != p.resources.READER
            or identity["codes"]["model"] != file_hash(model.__file__)
            or (sha and rec["sha256"] != sha) or (expected and expected != identity)):
        raise ValueError(f"Training identity mismatch for {name}")
    state = p.cp.cached(path, identity)
    net = model.LocalMixer(state["mean"], state["scale"], trial.mode)
    net.load_state_dict(state)
    return net.eval().requires_grad_(False).to(device), trial


def deploy(root, name, device, purifier, sha):
    net, trial = load(root, name, device, sha=sha)
    return model.ResidualPurifier(purifier, net, trial.pair).eval()


@torch.no_grad()
def evaluate(study, pair, net=None, index=1):
    preds, stats, weights = [], [], []
    for ids in torch.arange(len(pair.light), device=study.device).split(64):
        data = take(pair, ids)
        if net is None:
            q = data[index]
        else:
            gates = net.weights(data.features)
            q = model.fuse(data, gates, net.mode)
            weights.append(gates)
        logits = study.reader(q)
        if not logits.isfinite().all():
            raise FloatingPointError("Non-finite validation logits")
        preds.append(logits.argmax(1))
        stats.append(measures(q, study.clean["val"][ids]))
    hit = torch.cat(preds) == study.y["val"]
    clean = study.margins["val"] > 0
    result = dict(correct=int(hit.sum()), lost=int((clean & ~hit).sum()), rescued=int((hit & ~clean).sum()))
    result.update({k: float(torch.cat([v[k] for v in stats]).double().mean()) for k in stats[0]})
    if weights:
        a, u = torch.cat(weights).chunk(2, 1)
        result.update(amplitude=float(a.mean()), layout=float(u.mean()), gate_gap=float((a - u).abs().mean()),
                      a_left=float((a < .05).float().mean()), a_right=float((a > .95).float().mean()),
                      u_left=float((u < .05).float().mean()), u_right=float((u > .95).float().mean()))
    return result, hit.cpu()


def references(study):
    study.prepare("standard")
    refs = {}
    for i, name in enumerate(("B", "S")):
        refs[name] = {}
        for kind, data in study.val.items():
            metrics, hits = evaluate(study, data, index=i)
            refs[name][kind] = dict(metrics=metrics, hits=hits.tolist())
    result = dict(ident=study.cache_id, m0=float(study.m0), clean_correct={
        k: int((v > 0).sum()) for k, v in study.margins.items()}, model=p.WEIGHT, main=refs,
        train_ids=json_hash(study.data["train"].ids), val_ids=json_hash(study.data["val"].ids),
        train_count=len(study.data["train"]), val_count=len(study.data["val"]), plan=study.plan)
    path = DOC / "references.json"
    if path.exists() and p.read(path) != result:
        raise ValueError("Incompatible validation references")
    atomic_json(path, result)
    print("m0", result["m0"], "clean", result["clean_correct"],
          "observed B/S", [v["observed"]["metrics"] for v in refs.values()], flush=True)
    return refs["S"]["observed"]


def accuracy_interval(hits, reference, labels, seed):
    delta = (hits.double() - torch.as_tensor(reference["hits"]).double()) * 100
    low, high = intervals(delta[:, None], labels, seed)[:, 0]
    return dict(diff_pp=float(delta.mean()), ci_low=float(low), ci_high=float(high))


def train_epoch(study, trial, net, optimizer, epoch):
    net.train()
    rng = torch.Generator(device=study.device).manual_seed(study.plan["sign_seed"] + 1000 + epoch)
    running = torch.zeros((), device=study.device)
    extra = {k: torch.zeros_like(running) for k in ("eligible", "control_correct", "lower", "upper")}
    steps, count = 0, torch.zeros_like(running)
    for pair, clean, y, mc in study.batches(epoch):
        optimizer.zero_grad(set_to_none=True)
        q = net(pair)
        loss, aux = objectives.loss(study.reader, q, clean, y, mc, study.m0, trial.kind, trial.weight,
                                    rng, study.plan["fixed_fraction"])
        loss.backward()
        optimizer.step()
        running += loss.detach()
        steps += 1
        if aux:
            keep = mc > 0
            count += keep.sum()
            for k, v in aux.items():
                extra[k] += torch.where(keep, v, 0.0).sum()
    if not running.isfinite():
        raise FloatingPointError("Non-finite training objective")
    return dict(loss=float(running / steps), steps=steps, **{
        k: float(v / count) if trial.kind == "dynamic" else None for k, v in extra.items()})


def run_trial(study, trial, reference):
    plan = study.plan
    dest = study.root / "runs" / (trial.name + ".json")
    path = checkpoint(study.root, trial.name)
    ident = training_id(study, trial)
    if dest.exists():
        saved = p.read(dest)
        load(study.root, trial.name, study.device, expected=ident, sha=saved["sha256"])
        if saved["identity"] != ident or len(saved["history"]) != plan["epochs"]:
            raise ValueError("Incomplete or incompatible training record")
        return saved
    study.prepare(trial.pair)
    torch.manual_seed(plan["network_seed"])
    net = model.LocalMixer(study.mean, study.scale, trial.mode).to(study.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    start = time.monotonic()
    history = []
    for epoch in range(1, plan["epochs"] + 1):
        update = train_epoch(study, trial, net, optimizer, epoch)
        net.eval()
        val, hits = evaluate(study, study.val["observed"], net)
        clean, clean_hits = evaluate(study, study.val["clean"], net)
        row = dict(name=trial.name, epoch=epoch, **update, **val,
                   **{f"clean_{k}": v for k, v in clean.items()})
        history.append(row)
        if epoch in (1, 5, 10, 15, plan["epochs"]):
            print(trial.name, epoch, "val", val["correct"], "rmse", round(val["rmse"], 3),
                  "clean", clean["correct"], "gap", round(val["gate_gap"], 4),
                  "upper", update["upper"], "seconds", round(time.monotonic() - start, 1), flush=True)
    interval = accuracy_interval(hits, reference, study.data["val"].labels, plan["bootstrap_seed"])
    p.cp.stamped_save(path, {k: v.cpu() for k, v in net.state_dict().items()}, ident)
    saved = dict(identity=ident, history=history, accuracy=interval, sha256=file_hash(path),
                 hits=hits.tolist(), clean_hits=clean_hits.tolist(),
                 mean=study.mean.tolist(), scale=study.scale.tolist())
    atomic_json(dest, saved)
    return saved


def qualifies(result, reference, plan):
    t = plan["thresholds"]
    last = result["history"][-1]
    base = reference["metrics"]
    return (result["accuracy"]["ci_low"] > t["accuracy_difference_pp"]
            and last["rmse"] <= base["rmse"] * (1 - t["rmse_reduction"])
            and last["ssim"] - base["ssim"] > t["ssim_difference"])


def archive(runs, reference, plan, name):
    rows, curves = [], []
    for result in runs:
        row = result["history"][-1]
        rows.append(dict(**row, **result["accuracy"], pass_val=int(qualifies(result, reference, plan)),
                         sha256=result["sha256"]))
        curves.extend(result["history"])
    p.save_csv(DOC / f"{name}.csv", rows)
    p.save_csv(DOC / f"{name}_curves.csv", curves)


def sweep(cfg, plan, root, device):
    study = Study(cfg, plan, root, device)
    ref = references(study)
    weights = [w for w in plan["lambdas"] if w]
    trials = [Trial("reconstruction", 0.0)]
    for kind in ("fixed", "dynamic", "ce"):
        trials.extend(Trial(kind, weight) for weight in weights)
    results = []
    for trial in trials:
        results.append(run_trial(study, trial, ref))
        archive(results, ref, plan, "supervision")
    if not any(qualifies(v, ref, plan) for v in results[1:1 + 2 * len(weights)]):
        for weight in (10.0, 30.0, 100.0):
            for kind in ("fixed", "dynamic"):
                results.append(run_trial(study, Trial(kind, weight), ref))
                archive(results, ref, plan, "supervision")
