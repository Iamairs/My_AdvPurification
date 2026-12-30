"""Paired fixed-input diagnostic. The only trainable modules have already been fitted."""
from __future__ import annotations

from collections import defaultdict
from time import monotonic

import torch
import torchsde

from .....common.artifacts import atomic_json, file_hash, json_hash
from ...mstar_linear import readout
from ...mstar_linear.resources import save_tensor, tensor_digest
from .. import evaluate as previous, inputs, measure as m, observation, prior, protocol as p
from . import SHORT_STEPS, STEP_LEVELS, chain, fit

ROUTES = ("clean", *p.PRIMARY)
DRAWS = ("test", "repeat")


def fixed_inputs(cfg, net, test, device):
    """Use the original tensors and classifier bindings. This stage never creates new attacks."""
    plan = cfg["cifar_levels"]
    path = p.output(cfg)/"inputs"
    audit = p.read(path/"inputs.json")
    if (audit["identity"]["test"] != test.stamp() or audit["identity"]["reader"] != cfg["classifier"]["sha256"]
            or file_hash(path/"inputs.pt") != plan["cached_sha256"] or audit["bytes_sha256"] != plan["cached_sha256"]
            or json_hash(audit["records"]) != plan["records_sha256"]):
        raise ValueError("The fixed attack cache is not from this test split and classifier")
    data = torch.load(path/"inputs.pt", map_location="cpu", weights_only=True)
    selected = {"clean": test.clean, **{k: data[k] for k in p.PRIMARY}}
    for key, images in selected.items():
        checks = inputs.check(images, test.clean)
        pred, correct = inputs.replay(net, images, test.labels, device, cfg["cifar_readout"]["batch"])
        if dict(**checks, original=pred, correct=correct) != audit["records"][key]:
            raise ValueError("Attack image, norm or raw classifier prediction changed")
    return selected, {k: audit["records"][k] for k in ROUTES}


def fields(cfg, test, device):
    settings = cfg["cifar_readout"]
    result = {key: readout.fields(test.clean, settings[key+"_seed"], settings["field_batch"], device)
              for key in DRAWS}
    old = p.read(p.output(cfg)/"mirror"/"identity.json")["values"]["fields"]
    if old["test"] == old["repeat"] or any(tensor_digest([v]) != old[k] for k, v in result.items()):
        raise ValueError("The two independent noise draws must match the old experiment")
    return result


def entropy(plan, level, draw, start):
    """Common Brownian path for the matching clean/attacked batch, fresh across draws and levels."""
    if not 0 <= start < 200 or level not in plan["levels"]:
        raise ValueError("Unexpected Brownian batch or level")
    return plan["brownian_seed"] + 1000*level + 200*DRAWS.index(draw) + start


def readers(cfg, training, device):
    nets, archive = {}, {}
    for pair in fit.pairs(cfg):
        key = fit.name(*pair)
        folder = fit.root(cfg)/key
        spec = fit.identity(cfg, training, *pair)
        nets[pair] = readout.load_readout(folder, spec, device)
        archive[key] = p.read(folder/"reader.json")
    return nets, archive


def gradient_check(model, x):
    """One training image, fixed noise, identical inference and differentiable image paths."""
    x = x.clone().requires_grad_()
    z = torch.randn(x.shape, device=x.device, generator=torch.Generator(device=x.device).manual_seed(611))
    checks = {}
    for mode in ("first", "guided", "inside", "sde_guided"):
        value = model(x, z, mode=mode, entropy=931)
        with torch.no_grad():
            fixed = model(x.detach(), z, mode=mode, entropy=931)
        torch.testing.assert_close(value.detach(), fixed, rtol=0, atol=1.e-6)
        grad, = torch.autograd.grad(model.classifier(value).square().mean(), x)
        if not grad.isfinite().all() or not grad.norm() > 0:
            raise ValueError("Missing full input gradient in "+mode)
        checks[mode] = dict(norm=float(grad.norm()), max_gap=float((value.detach()-fixed).abs().max()))
    return checks


def source():
    return p.code(__file__, chain.__file__, chain.layer_guidance.__file__, chain.sde.__file__,
                  chain.tr.__file__, inputs.__file__, m.__file__, m.image_measures.__file__,
                  p.ROOT/"src/advpur/research/diffpure/cifar10_readout/levels/__init__.py",
                  previous.__file__, observation.__file__, p.ROOT/"src/advpur/research/diffpure/shared_restore/shared.py",
                  p.ROOT/"src/advpur/research/diffpure/aspect_discrimination/features.py",
                  p.ROOT/"third_party/diffpure/runners/diffpure_sde.py")


def protocol(cfg, training, test, net_info, z, records, archive, checks):
    return dict(training=training, readers=archive, test_ids=test.ids, labels=m.pr.encode(test.labels),
                classes=test.fingerprint["classes"], raw=records, sde=cfg["purification"],
                third_party={a["name"]: a["commit"] for a in p.read(p.ROOT/"third_party/sources.json")
                             if a["name"] in {"diffpure", "shared/autoattack", "shared/guided_diffusion"}},
                classifier={k: net_info[k] for k in ("architecture", "sha256", "mean", "std", "model_spec")},
                score_checkpoint=cfg["diffusion"]["checkpoint"], torchsde=torchsde.__version__,
                fields={k: tensor_digest([v]) for k, v in z.items()}, gradient_checks=checks,
                reverse_steps={str(t): [SHORT_STEPS, 20, t] for t in STEP_LEVELS},
                arithmetic=training["arithmetic"], code=source())


def corrected(model, base, target):
    moved = model.correct(base, target)
    if (moved-base).abs().max() > 6/255 + 2.e-6:
        raise ValueError("Endpoint edit exceeded its budget")
    return moved


def render_ddim(model, x, z, nets, anchor):
    """Change one factor at a time. No true labels or corresponding clean images are passed in."""
    first, features = model.features(x, z)
    base = model.generate(x, z, verify_first=first)
    images = dict(raw=x, first=first, ddim=base,
                  guided=corrected(model, base, features["target"]),
                  single_guided=corrected(model, base, features["single"]),
                  pair_guided=corrected(model, base, features["pair"]),
                  inside=model.generate(x, z, target=features["target"], verify_first=first))
    if model.actual == 180:
        _, matched = model.features(x, z, (100, 100, nets[100, 100]))
        strong, old = model.features(x, z, (100, 180, nets[100, 180]))
        anchor = dict(base180=base, target100=matched["target"])
        images.update(legacy_first=strong, legacy_guided=corrected(model, base, old["target"]))
        features.update(legacy_target=old["target"], legacy_single=old["single"])
    if model.actual == 100:
        torch.testing.assert_close(features["target"], anchor["target100"], atol=0, rtol=0)
    images["ref100"] = corrected(model, base, anchor["target100"])
    images["gen180"] = corrected(model, anchor["base180"], features["target"])
    if model.actual in (100, 180):
        same = "ref100" if model.actual == 100 else "gen180"
        torch.testing.assert_close(images[same], images["guided"], atol=0, rtol=0)
    return images, features, anchor


def finite_images(images, shape):
    if any(v.shape != shape or v.dtype != torch.float32 or not v.isfinite().all()
           or v.min() < 0 or v.max() > 1 for v in images.values()):
        raise ValueError("Invalid RGB output for the classifier interface")


@torch.no_grad()
def infer(model, phase, draw, images, field, nets, anchor, plan, device):
    if field.shape != images.shape or phase not in ("ddim", "sde", "steps"):
        raise ValueError("Unpaired inputs or unexpected sampler")
    if phase == "steps":
        variants = {"short": model.at_steps(SHORT_STEPS), "full": model.at_steps(model.actual)}
    outputs, preds, aux = (defaultdict(list) for _ in range(3))
    for s in observation.slices(len(images), plan["eval_batch"]):
        x, z = images[s].to(device), field[s].to(device)
        if phase == "ddim":
            ref = {k: v[s].to(device) for k, v in anchor.items()}
            current, features, ref = render_ddim(model, x, z, nets, ref)
            if model.actual == 180:
                for key, val in ref.items():
                    aux[key].append(val.cpu())
        else:
            first, obs = model.features(x, z)
            features = {"target": obs["target"]}
            if phase == "sde":
                seed = entropy(plan, model.actual, draw, s.start)
                classic, clip = model.classic(x, z, seed)
                current = dict(sde=classic, sde_guided=corrected(model, classic, features["target"]))
                aux["clip"].append(clip.cpu())
            else:
                current = {}
                for name, variant in variants.items():
                    current[name] = variant.generate(x, z, verify_first=first)
                    current[name+"_guided"] = corrected(variant, current[name], features["target"])
        finite_images(current, x.shape)
        aux["target"].append(features["target"].cpu())
        for key, val in current.items():
            outputs[key].append(val.cpu())
            preds[key].append(model.classifier(val).argmax(1).cpu())
        for key, val in features.items():
            if not val.isfinite().all() or val.shape != (len(x), 512):
                raise ValueError("Invalid semantic reference")
            preds[key].append(model.classifier.backbone.fc(val).argmax(1).cpu())
    return ({k: torch.cat(v) for k, v in outputs.items()},
            {k: m.pr.encode(torch.cat(v)) for k, v in preds.items()},
            {k: torch.cat(v) for k, v in aux.items()})


def score(outputs, clean, base):
    """Paired measurements after all predictions. Store per-image values, not a full image cache."""
    result = {}
    for k, x in outputs.items():
        metrics = m.rgb_metrics(x, clean)
        if base is not None:
            metrics["gap"] = (x-base[k]).square().flatten(1).mean(1).sqrt()*255
        if any(not v.isfinite().all() for v in metrics.values()):
            raise ValueError("Invalid quality metric")
        result[k] = {key: [round(f, 6) for f in v.tolist()] for key, v in metrics.items()}
    return result


def token(phase, level, draw):
    return f"{phase}_{level:03d}_{draw}"


def evaluate_draw(folder, model, phase, draw, data, z, nets, manifest, device):
    level = model.actual
    key = token(phase, level, draw)
    if (folder/(key+".json")).exists():
        entry = previous.recover(folder, key, manifest)
        for filename, digest in entry["files"].items():
            if file_hash(folder/filename) != digest:
                raise ValueError("Invalid anchor or example file")
        return entry
    plan = manifest["training"]["config"]
    anchors, examples, files, records = {}, {}, {}, {}
    base = None
    if phase == "ddim" and level != 180:
        path = folder/("anchors_"+draw+".pt")
        parent = previous.recover(folder, token("ddim", 180, draw), manifest)
        if parent["files"][path.name] != file_hash(path):
            raise ValueError("Mismatched 180 starting images or 100 references")
        anchors = torch.load(path, map_location="cpu", weights_only=True)
    if phase != "ddim":
        paired = previous.recover(folder, token("ddim", level, draw), manifest)["routes"]
    for route in ROUTES:
        out, decisions, aux = infer(model, phase, draw, data[route], z, nets, anchors.get(route, {}), plan, device)
        target = tensor_digest([aux.pop("target")])
        rec = dict(pred=decisions, target=target, quality=score(out, data["clean"], base),
                   images={k: tensor_digest([v]) for k, v in out.items()})
        if phase == "ddim":
            if decisions["raw"] != manifest["raw"][route]["original"]:
                raise ValueError("The classifier or fixed inputs changed")
            if level == 180:
                anchors[route] = aux
        else:
            if target != paired[route]["target"] or decisions["target"] != paired[route]["pred"]["target"]:
                raise ValueError("The samplers did not receive the same semantic target")
            if phase == "sde":
                rec["clip"] = float(aux["clip"].mean())
        if route == "clean":
            base = out
        if draw == "test":
            # Preassigned IDs: first ten clean images, attack i % 3 for image i.
            ids = [i for i in range(10) if route == "clean" or route == p.PRIMARY[i % 3]]
            examples[route] = {k: v[ids].clone() for k, v in out.items()}
        records[route] = rec
    if examples:
        files[key+".pt"] = save_tensor(folder/(key+".pt"), examples)
    if level == 180 and phase == "ddim":
        name = "anchors_"+draw+".pt"
        files[name] = save_tensor(folder/name, anchors)
    counts = {"ddim": model.purifier.steps, "sde": model.original.nfe, "steps": [SHORT_STEPS, level]}
    result = dict(phase=phase, draw=draw, level=level, routes=records, files=files,
                  sigma255=255*prior.fg.sigma(model.purifier.process, level), steps=counts[phase])
    previous.record(folder, key, manifest, result)
    return result


def run(cfg, device, policy):
    start = monotonic()
    test = p.samples(cfg, "test")
    net, info = p.classifier(cfg, test, device)
    master, meta = prior.load_prior(cfg, None, "mirror", device)
    training = p.read(fit.root(cfg)/"training.json")
    fit.check_manifest(cfg, training, test, meta, policy)
    nets, archive = readers(cfg, training, device)
    data, records = fixed_inputs(cfg, net, test, device)
    noise = fields(cfg, test, device)
    plan = cfg["cifar_levels"]

    def restore(level):
        a, b = chain.samplers(cfg, master, level)
        return chain.LevelRestore(a, b, net, nets[level, level]).eval().requires_grad_(False)

    train = p.make_dataset(cfg, "train", full=True)
    checks = gradient_check(restore(20), train[0][0][None].to(device))
    del train
    print("verified 12 readers, fixed inputs, paired fields and full gradients", checks, flush=True)
    manifest = protocol(cfg, training, test, info, noise, records, archive, checks)
    folder = fit.root(cfg)/"evaluation"
    path = folder/"manifest.json"
    if path.exists() and p.read(path) != manifest:
        raise ValueError("Evaluation identity changed")
    atomic_json(path, manifest)
    for phase, order in (("ddim", [180, *plan["levels"][:-1]]), ("sde", plan["levels"]), ("steps", STEP_LEVELS)):
        for level in order:
            model = restore(level)
            for draw in DRAWS:
                before = monotonic()
                result = evaluate_draw(folder, model, phase, draw, data, noise[draw], nets, manifest, device)
                rows = result["routes"]
                values = {k: round(sum(int((m.pr.decode(rows[r]["pred"][k]) == test.labels).sum())
                                       for r in p.PRIMARY)/6, 2) for k in rows["clean"]["pred"]}
                print(phase, level, draw, "mean fixed attack %", values,
                      f"{monotonic()-before:.1f}s, total {monotonic()-start:.1f}s", flush=True)
    print("completed, peak MiB", torch.cuda.max_memory_allocated(device)//2**20, flush=True)
