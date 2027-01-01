"""Direct classification controls: a first-estimate regression and a linear head.

All fits see only the clean training split. These controls never supply image guidance.
"""

import torch

from ....common.artifacts import file_hash, json_hash
from ....common.models.classifier import load_classifier
from .. import trajectory_reference as tr
from ..mstar_linear import inference, readout, specialist
from ..mstar_linear.cross_attack import engine, probes
from ..reference_mechanism import ablation, embedding, regression
from . import cohort, protocol as p

DIMS = {"resnet18": (1024, 512), **specialist.DIMS}


def readers(cfg, device):
    train = p.read(inference.RECORDS / "classifiers.json")["splits"]["train"]
    spec = cfg["classifier"]
    net, info = load_classifier(spec["checkpoint"], device, train["classes"], expected_data=train, settings=spec)
    if info["sha256"] != p.resources.READER or net.training or any(v.requires_grad for v in net.parameters()):
        raise ValueError("ResNet-18 identity or mode changed")
    result = {"resnet18": net}
    for key in cohort.READERS[1:]:
        result[key], _ = specialist.classifier_for(key, train, device)
    return result


def representations(reader, key, x):
    if key == "resnet18":
        stats, final = tr.responses(reader, x)
        return regression.flat(stats, "4"), final
    return specialist.features(key, reader, x)


def fit_stamp(cfg, plan, train_ids, key):
    sha = p.resources.READER if key == "resnet18" else specialist.classifier_settings(key)["sha256"]
    return dict(reader=key, sha=sha, train=json_hash(train_ids), field=plan["fields"]["train"][0],
                model=p.WEIGHT, actual=120, condition=120, ridge=0.1, batch=plan["batch_generate"],
                settings=cfg["linear_retraining"]["readout"], version=p.resources.VERSION,
                torch=str(torch.__version__), code=[file_hash(m) for m in
                    (__file__, probes.__file__, readout.__file__, specialist.__file__, regression.__file__,
                     embedding.__file__, ablation.__file__)])


@torch.no_grad()
def collect(pur, nets, x, z, batch, device):
    data = {k: [] for k in nets}
    for clean, noise in zip(x.split(batch), z.split(batch), strict=True):
        clean = clean.to(device)
        first = ablation.estimate(pur.process, pur.noise_model, clean, noise.to(device), 120, 120)
        for key, net in nets.items():
            desc, deep = representations(net, key, first)
            original = representations(net, key, clean)[1]
            if not data[key]:
                torch.testing.assert_close(engine.affine(key, net)(deep), net(first), rtol=1e-5, atol=2e-5)
            data[key].append((desc.cpu(), deep.cpu(), original.cpu()))
    return {key: [torch.cat(v) for v in zip(*group, strict=True)] for key, group in data.items()}


def fit(cfg, plan, root, device):
    train = p.resources.read_chips(cfg)["train"]
    nets = readers(cfg, device)
    pur = p.diffusion(cfg, device)
    z = p.noise(train, plan["fields"]["train"][0])
    stamps = {k: fit_stamp(cfg, plan, train.ids, k) for k in nets}
    files = {k: root / "direct" / f"{k}.pt" for k in nets}
    todo = {k: nets[k] for k, path in files.items() if not path.with_suffix(".json").exists()}
    features = collect(pur, todo, train.clean, z, plan["batch_generate"], device) if todo else {}
    record = {}
    for key in nets:
        if key in features:
            desc, deep, target = features[key]
            w, b = probes.ridge(deep, train.labels, penalty=stamps[key]["ridge"])
            mlp, history = readout.regress(desc, target, stamps[key]["settings"], descriptor_dims=DIMS[key])
            payload = dict(mlp=mlp.state_dict(), linear=(w, b), loss=history[-1]["loss"],
                           tensors=p.resources.tensor_digest([desc, deep, target]))
            p.cp.stamped_save(files[key], payload, stamps[key])
        checked = p.cp.cached(files[key], stamps[key])
        record[key] = dict(stamp=stamps[key], sha256=file_hash(files[key]), loss=checked["loss"],
                           tensors=checked["tensors"])
        print("readout", key, record[key]["sha256"][:12], "train only", len(train), flush=True)
    cohort.register(cohort.DOC / "readouts.json", record)


class Direct:
    def __init__(self, root, nets, device):
        records = p.read(cohort.DOC / "readouts.json")
        self.nets = nets
        self.heads = {}
        for key, net in nets.items():
            path = root / "direct" / f"{key}.pt"
            stamp = records[key]["stamp"]
            if stamp["model"] != p.WEIGHT or file_hash(path) != records[key]["sha256"]:
                raise ValueError("First-estimate readout is not registered")
            payload = p.cp.cached(path, stamp)
            width, dim = DIMS[key]
            arch = embedding.Regression(width, dim)
            mlp = readout.DescriptorReadout(arch.encoder, arch.head, torch.zeros(width), torch.ones(width),
                                            torch.zeros(dim), torch.ones(()))
            mlp.load_state_dict(payload["mlp"], strict=True)
            self.heads[key] = (mlp.eval().requires_grad_(False).to(device),
                               *(v.to(device) for v in payload["linear"]))

    def decisions(self, first):
        mlp_pred, linear_pred = [], []
        for key in cohort.READERS:
            net = self.nets[key]
            mlp, w, b = self.heads[key]
            desc, deep = representations(net, key, first)
            mlp_pred.append(engine.affine(key, net)(mlp(desc)).argmax(1))
            linear_pred.append((deep.double() @ w + b).argmax(1))
        return {"mlp120": torch.stack(mlp_pred, 1), "linear120": torch.stack(linear_pred, 1)}
