"""Evaluate images with five frozen networks. Features are read only after images have been produced."""
import sys

import torch
from torch.nn import functional as F

import study as s
import panels
from advpur.research.diffpure.shared_restore import readers

ROOT = s.ROOT/"gallery"
DEST = s.DOC/"gallery"
NAMES = tuple(panels.MODELS)


def readout(net, image):
    linear = [m for m in net.modules() if isinstance(m, torch.nn.Linear) and m.out_features == 10]
    if len(linear) != 1:
        raise ValueError("Expected one ten-class head")
    values = []
    hook = linear[0].register_forward_pre_hook(lambda module, args: values.append(args[0]))
    try:
        scores = net(image)
    finally:
        hook.remove()
    if len(values) != 1 or values[0].ndim != 2 or scores.shape != (len(image), 10):
        raise ValueError("Invalid feature vector")
    return scores, F.normalize(values[0].float(), dim=1)


def protocol():
    return dict(panel=s.json_hash(s.read(panels.DEST/"protocol.json")), code=s.signatures(__file__, readers.__file__),
                batch=s.BS, names=list(NAMES), normalization="l2", label_source="clean_test_metrics_only")


def gallery(device):
    cfg = protocol()
    if s.read(DEST/"protocol.json") != cfg or s.read(DEST/"complete.json")["protocol"] != s.json_hash(cfg):
        raise ValueError("Invalid feature gallery")
    return {k: s.load(ROOT/(k+".pt"), [s.json_hash(cfg), k]).to(device) for k in NAMES}


@torch.no_grad()
def prepare(spec, device):
    packed = panels.pack()
    x, y = packed["views"]["clean"], packed["y"]
    info = protocol()
    s.paths.write_once(DEST/"protocol.json", info)
    stats = []
    for name in NAMES:
        net = panels.network(spec, name, device)
        vectors, predictions = [], []
        for batch in x.split(s.BS):
            scores, vec = readout(net, batch.to(device))
            vectors.append(vec.cpu())
            predictions.append(scores.argmax(1).cpu())
        features = torch.cat(vectors)
        pred = torch.cat(predictions)
        if not (torch.isfinite(features).all() and (features.norm(dim=1)-1).abs().max() < 1e-5):
            raise ValueError("Invalid clean gallery")
        n = int((pred != packed["expected"][name]["clean"]).sum())
        if n > 2:
            raise ValueError("Unexpected clean predictions")
        stats.append(dict(name=name, n=len(y), channels=features.size(1), correct=int((pred == y).sum()),
                          differences=n, features=s.ct.fingerprint([features])))
        path, key = ROOT/(name+".pt"), [s.json_hash(info), name]
        if not s.valid(path, key):
            s.save(path, features, key)
        torch.testing.assert_close(features, s.load(path, key), rtol=0, atol=0)
        del net
        print(name, stats[-1], flush=True)
    s.write_rows(DEST/"summary.csv", stats)
    s.paths.write_once(DEST/"complete.json", dict(protocol=s.json_hash(info), features=s.json_hash(stats)))


def scores(model, image, labels, gallery, index, same_class):
    logits, vector = readout(model, image)
    gap = logits.gather(1, labels[:, None])[:, 0]-logits.masked_fill(F.one_hot(labels, 10).bool(), -torch.inf).amax(1)
    similarities = vector @ gallery.T
    paired = similarities.gather(1, index[:, None])
    others = same_class.scatter(1, index[:, None], False)
    margin = paired.squeeze(1)-similarities.masked_fill(~others, -torch.inf).amax(1)
    rank = 1+((similarities >= paired) & others).sum(1)
    return dict(pred=logits.argmax(1), gap=gap, cos=paired.squeeze(1), lead=margin, rank=rank)


def matches(labels, index):
    y = labels[index]
    mask = y[:, None] == labels[None, :]
    if not torch.all(mask.gather(1, index[:, None])) or not (mask.sum(1) > 1).all():
        raise ValueError("Incorrect gallery matches")
    return y, mask


def metrics(nets, banks, img, labels, index):
    y, mask = matches(labels, index)
    return evaluate(nets, banks, img, y, index, mask)


def evaluate(nets, banks, img, y, index, mask):
    columns = {}
    for name, net in nets.items():
        stats = scores(net, img, y, banks[name], index, mask)
        for k, v in stats.items():
            columns[name if k == "pred" else name+"_"+k] = v
    return columns


if __name__ == "__main__":
    d = sys.argv[1]
    prepare(s.setup(d), d)
