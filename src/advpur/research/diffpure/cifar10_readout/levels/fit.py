"""Fit an independent clean-feature predictor at each prescribed observation level."""
from __future__ import annotations

from time import monotonic

import torch

from .....common.artifacts import atomic_json, json_hash
from .....common.config import ROOT, load_config, resolve_path
from .....common.data import make_dataset
from ...mstar_linear import readout
from ...mstar_linear.resources import save_tensor, tensor_digest
from ...reference_mechanism import ablation, conditioned, embedding, regression
from .. import prior, protocol as p

CONFIG = "configs/research/diffpure/cifar10_levels.yaml"


def config():
    cfg = load_config(CONFIG)
    plan = cfg["cifar_levels"]
    base = p.config()
    levels = plan["levels"]
    if (any(cfg[key] != base[key] for key in ("classifier", "dataset", "cifar_readout", "diffusion",
                                              "purification", "resources", "profile"))
            or levels != sorted(set(levels)) or min(levels) < 1 or max(levels) != 180
            or 100 not in levels or plan["legacy"] != [100, 180] or plan["ddim_steps"] != 20
            or plan["train_splits"] != ["train", "val"] or plan["train_count"] != 50000):
        raise ValueError("Unexpected CIFAR level experiment or resource bindings")
    return cfg


def root(cfg):
    return resolve_path(cfg["cifar_levels"]["output"])


def pairs(cfg):
    plan = cfg["cifar_levels"]
    return [(t, t) for t in plan["levels"]] + [tuple(plan["legacy"])]


def name(q, e):
    return f"q{q:03d}_e{e:03d}"


def full_train(cfg, test):
    """All official train indices, retaining the old subset as an exact prefix."""
    parts = [make_dataset(cfg, split, full=True) for split in cfg["cifar_levels"]["train_splits"]]
    if ([len(ds) for ds in parts] != [45000, 5000] or test.fingerprint["split"] != "test"
            or any(ds.manifest_sha256 != test.fingerprint["manifest_sha256"] for ds in parts)):
        raise ValueError("Need the two disjoint partitions of the same official training set")
    records = [r for ds in parts for r in ds.records]
    n = cfg["cifar_levels"]["train_count"]
    if (sorted(r["index"] for r in records) != list(range(n))
            or {r["sha256"] for r in records}.intersection(test.digests)):
        raise ValueError("Missing or overlapping official train/test examples")
    prev = cfg["cifar_readout"]
    ds = parts[0]
    idx = p.select([r["output"] for r in ds.records],
                   [ds.class_to_idx[r["class"]] for r in ds.records], prev["train_count"], prev["salt"])
    prefix = [ds.records[i]["index"] for i in idx]
    indices = prefix + sorted(set(range(n)).difference(prefix))
    labels = torch.empty(n, dtype=torch.long)
    for row in records:
        labels[row["index"]] = ds.class_to_idx[row["class"]]
    if labels.bincount().tolist() != [5000]*10:
        raise ValueError("Incomplete training classes")
    # Both partitions index the same official uint8 training file in the dataset factory.
    clean = torch.from_numpy(ds.arrays)[indices].permute(0, 3, 1, 2).contiguous().float().div_(255)
    if clean.shape != (n, 3, 32, 32):
        raise ValueError("Expected native CIFAR RGB")
    for item in parts:
        for i in (0, len(item)-1):
            torch.testing.assert_close(clean[indices.index(item.records[i]["index"])], item[i][0], rtol=0, atol=0)
    meta = dict(split="official_train", count=n, per_class=labels.bincount().tolist(),
                manifest=ds.manifest_sha256, partitions={d.split: d.content_sha256 for d in parts},
                official_indices=json_hash(indices), images=tensor_digest([clean]),
                prefix_images=tensor_digest([clean[:len(prefix)]]), test_exact_overlap=0)
    return clean, meta


def noise(cfg, images, device):
    previous = cfg["cifar_readout"]
    params, n = previous["readout"], previous["train_count"]
    z0 = readout.fields(images[:n], params["noise_seed"], params["noise_batch"], device)
    z1 = readout.fields(images[n:], cfg["cifar_levels"]["extension_seed"], params["noise_batch"], device)
    return torch.cat([z0, z1])


@torch.no_grad()
def descriptors(net, clean, batch, device, *, pur=None, field=None, pair=None):
    """Never cache 50k images per condition. Only the active feature matrix is needed."""
    if (pur is None) != (field is None) or (pur is None) != (pair is None) or net.training:
        raise ValueError("Specify a complete observation or a clean regression target")
    values = []
    for start in range(0, len(clean), batch):
        part = slice(start, start+batch)
        x = clean[part].to(device)
        if pur is None:
            values.append(readout.tr.responses(net, x)[1])
        else:
            y = ablation.estimate(pur.process, pur.noise_model, x, field[part].to(device), *pair)
            values.append(regression.flat(readout.tr.responses(net, y)[0], "4"))
    return torch.cat(values)


def regress(obs, targets, settings):
    """Same loss, initialization and batches as readout.regress, keeping 50k features on device."""
    if (obs.shape != (len(targets), 1024) or targets.shape != (len(obs), 512)
            or not obs.isfinite().all() or not targets.isfinite().all()):
        raise ValueError("Invalid features")
    mu, sd = obs.mean(0), obs.std(0, unbiased=False).clamp_min(1e-5)
    center = targets.mean(0)
    scale = (targets-center).square().mean().sqrt()
    if not scale > 0:
        raise ValueError("Constant target")
    x, y = (obs-mu)/sd, (targets-center)/scale
    torch.manual_seed(settings["seed"])
    net = embedding.Regression(1024).to(x.device)
    rng = torch.Generator().manual_seed(settings["seed"]+100)
    opt = torch.optim.AdamW(net.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, settings["epochs"], eta_min=settings["eta_min"])
    trace = []
    for epoch in range(1, settings["epochs"]+1):
        total = x.new_zeros((), dtype=torch.double)
        order = torch.randperm(len(x), generator=rng).to(x.device)
        for ids in order.split(settings["batch"]):
            observed = x[ids]
            loss = net.loss(observed, observed, y[ids], "mlp")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach().double()*len(ids)
        if not total.isfinite():
            raise FloatingPointError("Non-finite regression loss")
        trace.append(dict(epoch=epoch, loss=float(total)/len(x), lr=scheduler.get_last_lr()[0]))
        scheduler.step()
    model = conditioned.OrdinaryReadout(net.encoder, net.head, mu, sd, center, scale)
    return model.eval().requires_grad_(False), trace


def identity(cfg, manifest, q, e):
    settings = dict(cfg["cifar_readout"]["readout"], actual=q, condition=e,
                    feature_batch=cfg["cifar_levels"]["feature_batch"])
    return dict(manifest=json_hash(manifest), settings=settings)


def check_manifest(cfg, manifest, test, meta, policy):
    prior_info = manifest["prior"]
    if (manifest["config"] != cfg["cifar_levels"] or manifest["test"] != test.stamp()
            or manifest["classifier"] != cfg["classifier"]["sha256"] or manifest["arithmetic"] != policy
            or prior_info != meta or prior_info["name"] != "mirror"
            or manifest["training"]["count"] != 50000 or manifest["training"]["split"] != "official_train"
            or manifest["training"]["test_exact_overlap"] != 0
            or manifest["torch"] != str(torch.__version__) or manifest["code"] != source()):
        raise ValueError("Incompatible full-training run")


def source():
    return p.code(__file__, prior.__file__, p.__file__, readout.__file__, readout.tr.__file__,
                  ablation.__file__, conditioned.__file__, embedding.__file__, regression.__file__,
                  prior.score_model.__file__, ROOT/"src/advpur/common/models/diffusion.py",
                  ROOT/"src/advpur/common/data/factory.py", ROOT/"src/advpur/common/models/classifier.py",
                  ROOT/CONFIG, ROOT/p.CONFIG)


def run(cfg, device, policy):
    start = monotonic()
    test = p.samples(cfg, "test")
    clean, train = full_train(cfg, test)
    net, _ = p.classifier(cfg, test, device)
    pur, meta = prior.load_prior(cfg, None, "mirror", device)
    field = noise(cfg, clean, device)
    n = cfg["cifar_readout"]["train_count"]
    old = p.read(p.output(cfg)/"mirror"/"reader.json")
    if (old["identity"]["data"]["images"] != train["prefix_images"]
            or old["field"] != tensor_digest([field[:n]]) or old["identity"]["prior"] != meta):
        raise ValueError("Mismatched pretrained model, seed or subset")
    plan = cfg["cifar_levels"]
    batch = plan["feature_batch"]
    targets = descriptors(net, clean, batch, device)
    manifest = dict(config=plan, test=test.stamp(), training=train, classifier=cfg["classifier"]["sha256"],
                    prior=meta, field=tensor_digest([field]), targets=tensor_digest([targets]),
                    prefix_field=old["field"], arithmetic=policy, torch=str(torch.__version__),
                    device=torch.cuda.get_device_name(device), code=source())
    check_manifest(cfg, manifest, test, meta, policy)
    path = root(cfg)/"training.json"
    if path.exists() and p.read(path) != manifest:
        raise ValueError("Training resources changed")
    atomic_json(path, manifest)
    print("verified pretrained VP, 50000 clean RGB targets, old prefix and zero overlap",
          json_hash(manifest), f"{monotonic()-start:.1f}s", flush=True)
    for pair in pairs(cfg):
        folder = root(cfg)/name(*pair)
        spec = identity(cfg, manifest, *pair)
        before = monotonic()
        if not (folder/"reader.json").exists():
            print(folder.name, "extracting 50000 observations", flush=True)
            obs = descriptors(net, clean, batch, device, pur=pur, field=field, pair=pair)
            obs_hash = tensor_digest([obs])
            print(folder.name, "regressing", f"{monotonic()-before:.1f}s", flush=True)
            reader, trace = regress(obs, targets, spec["settings"])
            sha = save_tensor(folder/"reader.pt", dict(identity=spec, reader=reader.cpu().state_dict(), trace=trace))
            atomic_json(folder/"reader.json", dict(identity=spec, observations=obs_hash, trace=trace, sha256=sha))
            del reader, obs
        readout.load_readout(folder, spec, device)
        trace = p.read(folder/"reader.json")["trace"]
        print(folder.name, "verified", trace[0]["loss"], trace[-1]["loss"],
              f"{monotonic()-start:.1f}s total", flush=True)
    print("all readers verified, peak MiB", torch.cuda.max_memory_allocated(device)//2**20, flush=True)
