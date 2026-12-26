"""Spatial readout probe on development data only. Train 1x1 regressions on clean training examples."""
import time

import torch
from torch.nn import functional as F

import local_observations
import study as s
from advpur.research.diffpure.shared_restore import single, joint


ROOT, DEST = s.ROOT/"spatial_probe", s.DOC/"spatial_probe"
SEEDS = {"train": 34121, "val": 34122}
BATCH = 8
CHANNELS = ("low_mid", "low_skip", "high_mid", "high_skip")
ROUTES = {"train": ("raw",), "val": ("raw", "raw_current", "raw_old")}


def teacher_map(teacher, x):
    m = teacher.backbone
    v = m.maxpool(m.relu(m.bn1(m.conv1(teacher.normalize(x)))))
    return m.layer3(m.layer2(m.layer1(v)))


def extract(model, x, field):
    def one(state):
        middle, _, skips = model.encode(*state)
        skip = next(v for v in reversed(skips) if v.shape[-1] == 16)
        # Match the stride of the teacher's third stage; no absolute position input.
        return middle, F.avg_pool2d(skip, 2)
    lo = one(model.state(x, model.low))
    plus = one(model.state(x, model.high, field, model.actual))
    minus = one(model.state(x, model.high, -field, model.actual))
    values = (*lo, *((a+b)*.5 for a, b in zip(plus, minus)))
    if any(v.shape[-2:] != (8, 8) or len(v) != len(x) for v in values):
        raise ValueError("Check spatial stride")
    return dict(zip(CHANNELS, values))


def protocol(export, spec):
    return dict(export=export["sha256"], plan=export["plan"], teacher=spec["classifier"]["sha256"],
                data=spec["splits"], channels=list(CHANNELS), batch=BATCH, field=SEEDS, device="cpu",
                precision="float32", fit="clean_train_only", code=s.signatures(__file__, single.__file__, joint.__file__))


def file(meta, split, route, start):
    return ROOT/split/route/f"{start:04d}.pt", [s.json_hash(meta), split, route, start]


def load_inputs(spec, split, route):
    samples, identity = local_observations.paired(spec, split)
    if route not in ROUTES[split]:
        raise ValueError("No testing or paired-training images in this probe")
    return samples["ids"], samples["y"], samples[route], identity


@torch.no_grad()
def main():
    spec = s.setup("cpu")
    torch.set_num_threads(4)
    export = s.read(s.DOC/"standalone"/"primary.json")
    bundle, _ = single.restore_model(export["file"], sha256=export["sha256"], device="cpu")
    model = bundle.denoiser
    teacher = s.paths.classifier(spec, "cpu")
    meta = protocol(export, spec)
    s.paths.write_once(DEST/"protocol.json", meta)
    start, checks = time.monotonic(), []
    for split, routes in ROUTES.items():
        for route in routes:
            ids, labels, images, identity = load_inputs(spec, split, route)
            gen = torch.Generator(device="cpu").manual_seed(SEEDS[split])
            hashes = []
            for j in range(0, len(ids), BATCH):
                sl = slice(j, j+BATCH)
                path, key = file(meta, split, route, j)
                x = images[sl]
                field = torch.randn(x.shape, generator=gen)
                if not s.valid(path, key):
                    features = extract(model, x, field)
                    target = teacher_map(teacher, x)
                    if j == 0:
                        m = teacher.backbone
                        direct = m.fc(m.avgpool(m.layer4(target)).flatten(1))
                        torch.testing.assert_close(direct, teacher(x), atol=0, rtol=0)
                    out = dict(ids=ids[sl], teacher=target.contiguous().clone(),
                               maps={k: v.contiguous().clone() for k, v in features.items()})
                    s.save(path, out, key)
                cached = s.load(path, key)
                if cached["ids"] != ids[sl] or list(cached["maps"]) != list(CHANNELS):
                    raise ValueError("Unpaired intermediate activations")
                hashes.append(s.sha(path))
                if j % 200 == 0:
                    print(split, route, j, round(time.monotonic()-start, 1), flush=True)
            checks.append(dict(split=split, route=route, ids=s.json_hash(ids), labels=s.json_hash(labels.tolist()),
                               source=identity, n=len(ids), features=s.json_hash(hashes)))
            s.paths.write_once(DEST/(split+"_"+route+".json"), checks[-1])
    s.paths.write_once(DEST/"complete.json", dict(protocol=s.json_hash(meta), features=s.json_hash(checks)))
    print("spatial feature maps", round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    main()
