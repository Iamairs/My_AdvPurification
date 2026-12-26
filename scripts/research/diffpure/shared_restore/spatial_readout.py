"""Shared linear maps across 64 positions, fitted on clean training images only, with held-out readout."""
import torch
from torch.nn import functional as F

import study as s
import spatial_probe as probe
import tables


RIDGE = .01
MODES = {
    "low_skip": ("low_skip",), "low_mid": ("low_mid",),
    "high_skip": ("high_skip",), "high_mid": ("high_mid",),
    "low_joint": ("low_skip", "low_mid"), "high_joint": ("high_skip", "high_mid"),
    "both_mid": ("low_mid", "high_mid"), "all": probe.CHANNELS,
}


def reshape(data):
    return data.permute(0, 2, 3, 1).reshape(-1, data.shape[1])


def train(x, y, ridge=RIDGE):
    """Fit standardized features and a per-channel intercept. No per-location free parameters."""
    if x.shape[0] != y.shape[0] or x.shape[2:] != y.shape[2:] or not ridge > 0:
        raise ValueError("Unmatched feature grids or invalid regularization")
    a, b = reshape(x).double(), reshape(y).double()
    xm, ym = a.mean(0), b.mean(0)
    a, b = a-xm, b-ym
    std = a.square().mean(0).sqrt().clamp_min(1e-6)
    a /= std
    hessian = (a.T@a)/len(a)+ridge*torch.eye(a.shape[1], dtype=a.dtype)
    coefficient = torch.linalg.solve(hessian, (a.T@b)/len(a))/std[:, None]
    offset = ym-xm@coefficient
    return coefficient.T.contiguous().float()[:, :, None, None], offset.float()


def load(spec, meta, split, route):
    ids, labels, _, key = probe.load_inputs(spec, split, route)
    checks, teacher, data = [], [], {k: [] for k in probe.CHANNELS}
    for j in range(0, len(ids), probe.BATCH):
        path, identity = probe.file(meta, split, route, j)
        row = s.load(path, identity)
        if row["ids"] != ids[j:j+probe.BATCH]:
            raise ValueError("Changed spatial batch")
        checks.append(s.sha(path))
        teacher.append(row["teacher"])
        for k in data:
            data[k].append(row["maps"][k])
    if dict(split=split, route=route, ids=s.json_hash(ids), labels=s.json_hash(labels.tolist()), source=key,
            n=len(ids), features=s.json_hash(checks)) != s.read(probe.DEST/(split+"_"+route+".json")):
        raise ValueError("Unpaired source features")
    return ids, labels, torch.cat(teacher), {k: torch.cat(v) for k, v in data.items()}


def identify(query, reference, labels):
    a, b = (F.normalize(k.flatten(1), dim=1) for k in (query, reference))
    sims = a@b.T
    paired = sims.diag().clone()
    others = (labels[:, None] == labels[None, :])
    others.fill_diagonal_(False)
    ranks = 1+((sims >= paired[:, None]) & others).sum(1)
    return paired, ranks


def read(net, x):
    return torch.cat([net.avgpool(net.layer4(batch)).flatten(1) for batch in x.split(probe.BATCH)])


def compare(reader, inputs, target, deep, y):
    if not torch.isfinite(inputs).all():
        raise ValueError("Nonfinite teacher response")
    paired, rank = identify(inputs, target, y)
    vectors = read(reader, inputs)
    final, final_rank = identify(vectors, deep, y)
    scores = reader.fc(vectors)
    error = (inputs-target).square().flatten(1).mean(1)
    gap = scores.gather(1, y[:, None])[:, 0]-scores.masked_fill(F.one_hot(y, 10).bool(), -torch.inf).amax(1)
    return dict(correct=(scores.argmax(1) == y).long(), cosine=paired, spatial_rank=rank, gap=gap,
                top1=(rank == 1).long(), mse=error, deep_cosine=final, deep_rank=final_rank,
                deep_top1=(final_rank == 1).long())


def inputs(data, keys):
    return torch.cat([data[k] for k in keys], dim=1)


@torch.no_grad()
def main():
    spec = s.setup("cpu")
    torch.set_num_threads(4)
    export = s.read(s.DOC/"standalone"/"primary.json")
    teacher = s.paths.classifier(spec, "cpu").backbone
    cfg = probe.protocol(export, spec)
    done = s.read(probe.DEST/"complete.json")
    if s.read(probe.DEST/"protocol.json") != cfg or done["protocol"] != s.json_hash(cfg):
        raise ValueError("Spatial protocol changed")
    fit_ids, _, targets, training = load(spec, cfg, "train", "raw")
    fits = {}
    for mode, keys in MODES.items():
        fits[mode] = train(inputs(training, keys), targets)
        print("fitted", mode, flush=True)
    del training, targets
    summary, output, table = [], [], {}
    for route in probe.ROUTES["val"]:
        ids, y, current, data = load(spec, cfg, "val", route)
        if len(set(ids)) != 413 or len(fit_ids) != 2334 or set(ids) & set(fit_ids):
            raise ValueError("Leakage of training or validation queries")
        if route == "raw":
            original_ids, labels, clean = ids, y, current
            deep = read(teacher, clean)
        if ids != original_ids or not torch.equal(y, labels):
            raise ValueError("Unexpected validation order")
        for mode in ("teacher_input", *MODES):
            if mode == "teacher_input":
                z = current
            else:
                z = F.conv2d(inputs(data, MODES[mode]), *fits[mode]).relu()
            values = compare(teacher, z, clean, deep, y)
            table[route, mode] = values
            row = {}
            for k, v in values.items():
                if k in ("top1", "correct", "deep_top1"):
                    row[k] = int(v.sum())
                elif k.endswith("rank"):
                    row[k] = int(v.median())
                else:
                    row[k] = round(float(v.double().mean()), 7)
            if route == "raw" and mode == "teacher_input" and (row["top1"] != 413 or row["deep_top1"] != 413):
                raise ValueError("Unmatched query and reference features")
            summary.append(dict(route=route, method=mode, n=len(y), **row))
            for j, sid in enumerate(ids):
                output.append(dict(route=route, method=mode, sample=sid, label=int(y[j]),
                                   **{k: round(v[j].item(), 7) for k, v in values.items()}))
    tags, columns = [], []
    for route in probe.ROUTES["val"]:
        for name, ref in (("low_skip", "high_skip"), ("low_mid", "high_mid"), ("low_joint", "high_joint"),
                          ("all", "low_joint"), ("low_joint", "teacher_input"), ("all", "teacher_input")):
            for k in ("correct", "top1", "deep_top1", "mse", "deep_cosine"):
                changes = (table[route, name][k].double()-table[route, ref][k].double()).numpy()
                tags.append(dict(route=route, method=name, reference=ref, metric=k, n=len(labels)))
                columns.append(changes*(100 if k in ("correct", "top1", "deep_top1") else 1))
    dest = probe.DEST/"readout"
    tables.write(dest/"items.csv", output)
    tables.write(dest/"summary.csv", summary)
    tables.write(dest/"paired.csv", tables.effects(tags, columns, tables.paired_weights(labels.numpy())))
    s.paths.write_once(dest/"protocol.json", dict(archive=done, fit="clean_train_only", modes={k: list(v) for k,v in MODES.items()},
                       ridge=RIDGE, relu=True, code=s.signatures(__file__), input="128x128", map="256x8x8",
                       models={k: s.ct.fingerprint(v) for k, v in fits.items()}))
    print("summary", len(summary), len(output), flush=True)


if __name__ == "__main__":
    main()
