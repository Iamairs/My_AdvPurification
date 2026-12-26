"""Equal-size readouts with matched training images, initialization, flips and update counts."""
import argparse
import math
import time

import torch

import study as s
import local_observations as data
from advpur.research.diffpure.shared_restore import cues, local

ROOT = s.ROOT/"fit_local"
DEST = s.DOC/"fit_local"
STEPS = 2400
BS = 16
WIDTH = 24
SEED = 2601
RECIPES = {
    "mixed": ("clean", "pgd", "old", "color0"),
    "color": ("clean", "color1", "color2", "color0"),
    "pairs": ("clean", "pgd", "old", "pgd"),
}
MODES = tuple(cues.MODES)


def tag(recipe, mode, seed, multiscale=True):
    return f"{recipe}_{mode}_{seed}"+("" if multiscale else "_pixel")


def protocol(training, recipe, mode, seed, multiscale):
    if training["split"] != "train":
        raise ValueError("Head training is restricted to training inputs")
    return dict(observations=s.json_hash(training), mode=mode, seed=seed, multiscale=multiscale,
                fields=list(cues.MODES[mode]), recipe=recipe, views=list(RECIPES[recipe]),
                width=WIDTH, radius=8, steps=STEPS, batch=BS, lr=.002, opt="AdamW", decay=.0001,
                horizontal_vertical_flip=True, code=s.signatures(__file__, local.__file__, cues.__file__))


def build(meta, device):
    return local.SpatialReadout(meta["mode"], meta["width"], meta["radius"]).to(device)


def restored(name, device, model_info=None):
    info = s.read(DEST/(name+".json"))
    training = data.metadata("train")
    if (info != protocol(training, info["recipe"], info["mode"], info["seed"], info["multiscale"])
            or (model_info is not None and training["control"]["model"] != model_info)):
        raise ValueError("Different input or spatial readout")
    file = ROOT/(name+".pt")
    saved = s.load(file, [s.json_hash(info)])
    net = build(info, device)
    net.load_state_dict(saved["model"], strict=True)
    checksum = s.read(DEST/(name+"_complete.json"))
    if (s.ct.fingerprint(net.parameters()) != checksum["parameters"] or saved["step"] != STEPS
            or checksum["weights"] != s.sha(file) or checksum["protocol"] != s.json_hash(info)):
        raise ValueError("Inconsistent head parameters")
    return net.requires_grad_(False).eval(), checksum


def arrays(meta, routes):
    if meta["split"] != "train" or "clean" not in routes:
        raise ValueError("Training images only")
    pack = torch.empty(len(routes), 2334, 1+len(cues.FIELDS), 128, 128)
    ids = []
    for j in range(0, 2334, s.BS):
        row = data.batch(meta, j)
        ids.extend(row["ids"])
        for i, route in enumerate(routes):
            item = row["samples"][route]
            pack[i, j:j+s.BS] = torch.cat((item["x"], item["cues"]), dim=1)
    if s.json_hash(ids) != meta["ids"] or len(set(ids)) != 2334:
        raise ValueError("Incorrect training sequence")
    return pack


def indices(meta, routes):
    generator = torch.Generator(device="cpu").manual_seed(meta["seed"]+100000)
    if BS % 4:
        raise ValueError("Need equal group sizes")
    groups = torch.tensor([routes.index(k) for k in meta["views"]]).repeat_interleave(BS//4)
    for i in range(STEPS):
        ids = torch.randint(0, 2334, (BS,), generator=generator)
        axes = [k+2 for k, v in enumerate(torch.rand(2, generator=generator).tolist()) if v < .5]
        yield groups, ids, axes


def fit(meta, pack, routes, name, device):
    s.paths.write_once(DEST/(name+".json"), meta)
    path, key = ROOT/(name+".pt"), [s.json_hash(meta)]
    if s.valid(path, key) and (DEST/(name+"_complete.json")).exists():
        restored(name, device)
        print(name, "verified", flush=True)
        return
    torch.manual_seed(meta["seed"])
    net = build(meta, device).train()
    initial = s.ct.fingerprint(net.parameters())
    count = sum(p.numel() for p in net.parameters())
    optimizer = torch.optim.AdamW(net.parameters(), lr=meta["lr"], weight_decay=meta["decay"])
    start = time.monotonic()
    report, loss_sum = [], 0.
    for step, (groups, idx, axes) in enumerate(indices(meta, routes), 1):
        inputs = pack[groups, idx].to(device)
        target = pack[routes.index("clean"), idx, :1].to(device)
        if axes:
            inputs, target = inputs.flip(axes), target.flip(axes)
        lr = meta["lr"]*(.1+.45*(1+math.cos(math.pi*step/STEPS)))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        result = net(inputs[:, :1], inputs[:, 1:])
        loss = local.paired_error(result, target, meta["multiscale"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        loss_sum = loss_sum+loss.detach()
        if step % 100 == 0:
            value = float(loss_sum/100)
            if not math.isfinite(value):
                raise ValueError("Training failed")
            loss_sum = 0.
            report.append(dict(step=step, mean_loss=value, lr=lr))
            if step % 600 == 0 or step == 100:
                print(name, step, round(value, 6), round(time.monotonic()-start, 1), s.gpu_memory(device), flush=True)
    s.save(path, dict(step=STEPS, model=net.state_dict()), key)
    s.write_rows(DEST/(name+"_training.csv"), report)
    s.paths.write_once(DEST/(name+"_complete.json"),
                       dict(protocol=s.json_hash(meta), initial=initial, count=count, weights=s.sha(path),
                            parameters=s.ct.fingerprint(net.parameters())))
    restored(name, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device")
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--recipes", nargs="+", choices=RECIPES, default=["mixed"])
    p.add_argument("--seeds", nargs="+", type=int, default=[SEED])
    p.add_argument("--pixel", action="store_true")
    args = p.parse_args()
    settings = s.setup(args.device)
    samples = data.metadata("train")
    order = tuple(sorted(set(k for recipe in args.recipes for k in RECIPES[recipe])))
    x = arrays(samples, order)
    print("prepared", order, x.shape, flush=True)
    for random_seed in args.seeds:
        for recipe in args.recipes:
            for mode in args.modes:
                info = protocol(samples, recipe, mode, random_seed, not args.pixel)
                fit(info, x, order, tag(recipe, mode, random_seed, not args.pixel), args.device)
