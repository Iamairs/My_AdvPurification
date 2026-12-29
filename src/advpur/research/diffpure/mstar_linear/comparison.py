"""Matched-guide controls. All heads operate on the very same shared first and last DDIM images."""
from __future__ import annotations

from collections import defaultdict

import torch

from ....common.artifacts import atomic_json, file_hash
from ..reference_mechanism.image_measures import measures
from . import inference, sampled, specialist, validation
from .resources import read_json

ROUTES = ("clean", sampled.PGD)
DECISIONS = ("input", "unguided", "resnet_guided", "reference", "matched", "matched_by_resnet")
METRICS = ("rmse", "ssim", "bright_iou", "edge_cos", "change_rmse")


def binding():
    return dict(models=file_hash(inference.RECORDS/"specialists.json"), code=file_hash(__file__),
                routes=list(ROUTES), guides=list(specialist.DIMS))


class Comparison:
    def __init__(self, shared, device):
        self.shared = shared
        self.models = {key: inference.load_specialist(key, device, shared=shared)[0] for key in specialist.DIMS}
        self.tracks = {key: {route: defaultdict(list) for route in ROUTES} for key in self.models}

    @torch.no_grad()
    def observe(self, route, clean, x, positive, negative, base, guided):
        if route not in ROUTES:
            return
        for key, model in self.models.items():
            track = self.tracks[key][route]
            target = .5*(model.predict(positive)+model.predict(negative))
            pred = specialist.logits(key, model.classifier, target)
            if not torch.isfinite(pred).all():
                raise ValueError("Non-finite reference logits")
            track["reference"].append(pred.argmax(1).cpu())
            matched = model.correct(base, target)
            if (matched.shape != x.shape or not matched.isfinite().all() or matched.min() < 0 or matched.max() > 1
                    or (matched-base).abs().max() > 6/255+1e-6):
                raise ValueError("Invalid specialist correction")
            for tag, value in (("input", x), ("unguided", base), ("resnet_guided", guided), ("matched", matched)):
                track[tag].append(validation.predictions(model.classifier, value).cpu())
            track["matched_by_resnet"].append(validation.predictions(self.shared.classifier, matched).cpu())
            for metric, scores in measures(matched, clean).items():
                track[metric].append(scores.cpu())
            track["change_rmse"].append(((matched-base).square().flatten(1).mean(1).sqrt()*255).cpu())

    def save(self, path, chips):
        results = {key: {route: {k: torch.cat(v).tolist() for k, v in data.items()} for route, data in views.items()}
                   for key, views in self.tracks.items()}
        atomic_json(path, dict(ids=chips.ids, labels=chips.labels.tolist(), results=results))
        return file_hash(path)


def recount(folder, chips, raw, shared):
    """Check all aligned decisions and distinguish readout accuracy from image transfer."""
    summary = read_json(folder/"validation.json")
    path = folder/"specialists.json"
    if summary["protocol"].get("specialists") != binding() or summary["specialists"] != file_hash(path):
        raise ValueError("Unregistered specialist results")
    record = read_json(path)
    if (record["ids"] != chips.ids or record["labels"] != chips.labels.tolist()
            or set(record["results"]) != set(specialist.DIMS)):
        raise ValueError("Specialist inputs or models differ")
    return paired_rows(record["results"], chips.labels, raw, shared)


def paired_rows(results, labels, raw, shared):
    rows = []
    for key, views in results.items():
        if set(views) != set(ROUTES):
            raise ValueError("Unexpected specialist input routes")
        for route, items in views.items():
            if set(items) != {*DECISIONS, *METRICS} or any(len(v) != len(labels) for v in items.values()):
                raise ValueError("Missing specialist metrics")
            if key == "mobilenet_v1" and (items["input"] != raw[route][key]
                    or items["resnet_guided"] != shared["final"][route][key]
                    or items["unguided"] != shared["unguided"][route][key]):
                raise ValueError("The two evaluations used different inputs or controls")
            row = dict(classifier=key, input=route, n=len(labels))
            hit = {}
            for name in DECISIONS:
                value = torch.tensor(items[name])
                if value.dtype != torch.long or value.min() < 0 or value.max() >= 10:
                    raise ValueError("Invalid specialist prediction")
                hit[name] = value == labels
                row[name+"_correct"] = int(hit[name].sum())
            resnet = torch.tensor(shared["final"][route]["resnet18"]) == labels
            for other in ("input", "unguided", "resnet_guided", "reference"):
                row["gain_vs_"+other] = int((hit["matched"] & ~hit[other]).sum())
                row["loss_vs_"+other] = int((~hit["matched"] & hit[other]).sum())
            row["resnet_guided_by_resnet_correct"] = int(resnet.sum())
            row["both_resnet_guided"] = int((resnet & hit["resnet_guided"]).sum())
            row["both_matched"] = int((hit["matched_by_resnet"] & hit["matched"]).sum())
            for name in METRICS:
                values = torch.tensor(items[name], dtype=torch.float64)
                if not values.isfinite().all() or (name == "change_rmse" and (values.min() < 0 or values.max() > 6.001)):
                    raise ValueError("Invalid specialist image metric")
                row[name] = float(values.mean())
            rows.append(row)
    return rows
