"""Re-create the SAR-image and ASC-map CNN branches from Zhou et al. (2021)."""

from __future__ import annotations

import argparse
import csv
import json
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch import nn

from .__main__ import project_path, write_json
from .recognition import METHODS, read_gray


IMAGE_LAYERS = ((96, 11, 2), (96, 7, 2), (512, 5, 1), (1000, 3, 1), (1000, 3, 1))
ASC_LAYERS = ((16, 5, 1), (32, 5, 1), (64, 3, 1), (128, 3, 1), (256, 3, 1))


def branch(in_channels: int, layers: tuple) -> nn.Sequential:
    blocks = []
    spatial = 128
    for channels, kernel, stride in layers:
        blocks.extend((nn.Conv2d(in_channels, channels, kernel, stride, kernel // 2),
                       nn.BatchNorm2d(channels), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1)))
        in_channels = channels
        spatial = ((spatial + stride - 1) // stride + 1) // 2
    return nn.Sequential(*blocks, nn.Flatten(), nn.Linear(in_channels * spatial ** 2, 1024), nn.ReLU(inplace=True))


class FusionCNN(nn.Module):
    def __init__(self, mode: str, classes: int):
        super().__init__()
        self.mode = mode
        if mode != "asc":
            self.image_branch = branch(1, IMAGE_LAYERS)
        if mode != "image":
            self.asc_branch = branch(3, ASC_LAYERS)
        if mode == "fusion":
            self.fusion = nn.Sequential(nn.Linear(2048, 1024), nn.ReLU(inplace=True))
        self.head = nn.Linear(1024, classes)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(module.weight, 0, .01)
                nn.init.constant_(module.bias, 1.)

    def forward(self, image: torch.Tensor, asc: torch.Tensor) -> torch.Tensor:
        if self.mode == "image":
            features = self.image_branch(image)
        elif self.mode == "asc":
            features = self.asc_branch(asc)
        else:
            features = self.fusion(torch.cat((self.image_branch(image), self.asc_branch(asc)), dim=1))
        return self.head(features)


def point_map(centers: np.ndarray, count: int) -> np.ndarray:
    centers = centers[np.argsort(-centers[:, 2], kind="stable")[:count]]
    x, y = np.rint(centers[:, :2]).astype(int).clip(0, 127).T
    strength = centers[:, 2] / max(float(centers[:, 2].max()), 1e-12)
    positional = np.zeros((128, 128), dtype=np.float32)
    amplitude = np.zeros_like(positional)
    np.maximum.at(positional, (y, x), 1.)
    np.maximum.at(amplitude, (y, x), strength)
    channels = np.stack((gaussian_filter(positional, 1.15) * 8, gaussian_filter(amplitude, 1.15) * 8,
                         gaussian_filter(amplitude, 2.5) * 32))
    return np.rint(np.clip(channels, 0, 1) * 255).astype(np.uint8)


def read_prepared(root: Path, protocol: str, seed: int, training_only: bool = False):
    meta = json.loads((root / "samples.json").read_text(encoding="utf-8"))
    classes = meta["class_names"]
    records = meta["samples"]
    meta["planned_test_size"] = sum(record["split"] == "test" for record in records)
    if training_only:
        records = [record for record in records if record["split"] == "train"]
    labels = np.array([classes.index(record["label"]) for record in records])
    splits = np.array([record["split"] for record in records])
    identifiers = [r.get("png", r.get("source")) for r in records]
    maps = {}
    if protocol == "table2":
        indices = np.flatnonzero(splits == "train")
        rng = np.random.default_rng(seed)
        for c in range(len(classes)):
            candidates = indices[labels[indices] == c]
            splits[rng.choice(candidates, round(.10 * len(candidates)), replace=False)] = "val"
        magnitudes, icons, digests = [], [], []
        for record in records:
            name = Path(record["source"]).name + ".npz"
            with np.load(root / "features" / record["split"] / record["label"] / name, allow_pickle=False) as saved:
                magnitudes.append(saved["amplitude"])
                icons.append(saved["asc"].transpose(2, 0, 1))
                digests.append(str(saved["digest"].item()))
        if len(set(digests)) != len(records):
            raise ValueError("Duplicate binary image content in the paper protocol")
        magnitudes = np.stack(magnitudes)
        upper = float(np.quantile(magnitudes[splits == "train", ::4, ::4], .995))
        images = np.rint(np.clip(magnitudes / upper, 0, 1) * 255).astype(np.uint8)
        maps["schematic"] = np.stack(icons)
        meta["training_clip"] = upper
    else:
        by_method = {method: [] for method in METHODS}
        images = []
        display = Path(meta["display_root"])
        for record in records:
            stem = Path(record["png"]).stem
            with np.load(root / "centers" / record["split"] / record["label"] / (stem + ".npz"), allow_pickle=False) as saved:
                for method in METHODS:
                    by_method[method].append(point_map(saved[method], meta["center_count"]))
            images.append(np.rint(read_gray(display / record["png"]) * 255).astype(np.uint8))
        images = np.stack(images)
        maps = {method: np.stack(features) for method, features in by_method.items()}
    return images[:, None], maps, labels, splits, identifiers, classes, meta


def logits(model: nn.Module, image: torch.Tensor, asc: torch.Tensor, indices: torch.Tensor, batch: int):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for mini in indices.split(batch):
            with torch.autocast(device_type=image.device.type, enabled=image.is_cuda):
                outputs.append(model(image[mini].float() / 255, asc[mini].float() / 255).float())
    return torch.cat(outputs)


def fit(mode: str, image: torch.Tensor, asc: torch.Tensor, labels: torch.Tensor, train: torch.Tensor,
        val: torch.Tensor, test: torch.Tensor, classes: int, seed: int, epochs: int, batch: int,
        updates: int | None = None, decay_at: int | None = None, optimizer_name: str = "sgd",
        learning_rate: float = .01):
    torch.manual_seed(seed)
    model = FusionCNN(mode, classes).to(image.device)
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=.9, weight_decay=5e-4)
    batches = ceil(len(train) / batch)
    updates = updates if updates is not None else epochs * batches
    epochs = ceil(updates / batches)
    decay_at = decay_at if decay_at is not None else max(1, round(.7 * epochs)) * batches
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, [decay_at], gamma=.1)
    scaler = torch.amp.GradScaler("cuda", enabled=image.is_cuda)
    criterion = nn.CrossEntropyLoss()
    key = (float("-inf"), float("-inf"))
    best = None
    history = []
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = train[torch.randperm(len(train), device=image.device)]
        losses = []
        for mini in perm.split(batch)[:min(batches, updates - step)]:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=image.device.type, enabled=image.is_cuda):
                loss = criterion(model(image[mini].float() / 255, asc[mini].float() / 255), labels[mini])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            step += 1
            losses.append(loss.detach())
        score = logits(model, image, asc, val, batch)
        acc = (score.argmax(dim=1) == labels[val]).float().mean().item()
        loss = criterion(score, labels[val]).item()
        history.append({"epoch": epoch, "train_loss": torch.stack(losses).mean().item(), "val_acc": acc, "val_loss": loss})
        if (acc, -loss) > key:
            key = acc, -loss
            best = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            best_epoch = epoch
    if len(test):
        model.load_state_dict(best)
        pred = logits(model, image, asc, test, batch).argmax(dim=1).cpu().numpy()
    else:
        pred = None
    return pred, best_epoch, key[0], history, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--protocol", choices=("table2", "v3"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--decay-at", type=int, help="Update when the learning rate is reduced")
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="sgd")
    parser.add_argument("--lr", type=float, default=.01)
    parser.add_argument("--seeds", type=int, nargs="+", default=[419, 723, 981])
    parser.add_argument("--batch", type=int, default=16)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--train-only", action="store_true")
    stages.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if any(v is not None and v < 1 for v in (args.epochs, args.batch, args.updates, args.decay_at)):
        parser.error("epochs, batch, updates and decay-at must be positive")
    if not 0 < args.lr < 1:
        parser.error("learning rate must be in (0, 1)")
    if (args.train_only or args.evaluate_only) and args.protocol != "table2":
        parser.error("separate preparation and evaluation are supported for the Table 2 protocol")
    root, out = map(project_path, (args.data, args.out))
    out.mkdir(parents=True, exist_ok=True)
    images, maps, target, splits, paths, classes, meta = read_prepared(root, args.protocol, seed=42063,
                                                                      training_only=args.train_only)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    image = torch.from_numpy(images).to(device)
    labels = torch.from_numpy(target.astype(np.int64)).to(device)
    train, val, test = [torch.from_numpy(np.flatnonzero(splits == split)).to(device) for split in ("train", "val", "test")]
    settings = {"classes": classes, "device": str(device), "protocol": args.protocol, "architecture_version": 2,
                "epochs": args.epochs, "batch": args.batch, "seeds": args.seeds,
                "source": str(root), "split_sizes": [len(train), len(val), meta["planned_test_size"]],
                "training_clip": meta.get("training_clip"), "validation_split_seed": 42063}
    if args.updates is not None or args.decay_at is not None:
        settings.update(updates=args.updates, decay_at=args.decay_at)
    if args.optimizer != "sgd" or args.lr != .01:
        settings.update(optimizer=args.optimizer, learning_rate=args.lr)
    settings_path = out / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text(encoding="utf-8")) != settings:
        raise ValueError("Output directory belongs to a different training configuration")
    if not settings_path.exists():
        write_json(settings_path, settings)
    results, predictions = [], []
    alternative = "schematic" if args.protocol == "table2" else "relax"
    configurations = [("image", alternative), ("asc", alternative), *(("fusion", name) for name in maps)]
    if args.protocol == "v3":
        configurations.extend(("asc", name) for name in maps if name != alternative)
    indices = test.cpu().numpy()
    for mode, name in configurations:
        asc = torch.from_numpy(np.ascontiguousarray(maps[name])).to(device)
        variant = "image" if mode == "image" else f"{mode}_{name}"
        for seed in args.seeds:
            saved = out / f"{variant}_{seed}.json"
            checkpoint = out / f"{variant}_{seed}.pt"
            result = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
            if "prediction" in result:
                pred = np.asarray(result["prediction"])
            elif args.evaluate_only:
                model = FusionCNN(mode, len(classes)).to(device)
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                pred = logits(model, image, asc, test, args.batch).argmax(dim=1).cpu().numpy()
            else:
                if args.train_only and result and checkpoint.is_file():
                    continue
                start = perf_counter()
                pred, epoch, score, history, best = fit(mode, image, asc, labels, train, val, test, len(classes),
                                                         seed, args.epochs, args.batch, args.updates, args.decay_at,
                                                         args.optimizer, args.lr)
                result = {"variant": variant, "seed": seed, "best_epoch": epoch, "val_accuracy": score,
                          "seconds": perf_counter() - start, "history": history}
                if args.train_only:
                    scratch = checkpoint.with_suffix(".pending.pt")
                    torch.save(best, scratch)
                    scratch.replace(checkpoint)
            if args.train_only:
                write_json(saved, result)
                print(f"{variant} / {seed}: validation {result['val_accuracy']:.4f}", flush=True)
                continue
            result.update(test_accuracy=float(np.mean(pred == target[indices])),
                          per_class={name: float(np.mean(pred[target[indices] == i] == i))
                                     for i, name in enumerate(classes)}, prediction=pred.tolist())
            write_json(saved, result)
            results.append({key: val for key, val in result.items() if key not in ("history", "prediction")})
            predictions.extend({"sample": paths[i], "label": classes[target[i]], "prediction": classes[j],
                                "variant": variant, "seed": seed} for i, j in zip(indices, pred, strict=True))
            print(f"{variant} / {seed}: {result['test_accuracy']:.4f}", flush=True)
    if args.train_only:
        return
    write_json(out / "summary.json", results)
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)


if __name__ == "__main__":
    main()
