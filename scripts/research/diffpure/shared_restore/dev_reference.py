"""What does an early reference contribute beyond class identity? Validation-only label-based interventions."""
import argparse
import time

import torch

import study as s
import dev_variants as var
import diagnostics as val
import train_joint as train
import assess_joint as assessment
from advpur.research.diffpure.shared_restore import guided, cues, calibration, replacement

ROOT = s.ROOT/"dev_reference"
DEST = s.DOC/"dev_reference"
KEYS = ("own", "within", "between", "class_mean", "center", "oracle")
HIGH = ("feature", "feedback")


def targets(ref, y, center, oracle):
    if ref.shape != oracle.shape or ref.shape != (len(y), 512):
        raise ValueError("Wrong pairing")
    return dict(own=ref, within=ref[replacement.permutation(y, "within")],
                between=ref[replacement.permutation(y, "between")],
                class_mean=replacement.matched_class_mean(ref, y), center=center.expand_as(ref), oracle=oracle)


def controls(model, spatial, d, choices):
    x = d["x"]
    for source, v in choices.items():
        f = cues.fields(model, x, observed=(d["u"], v), lows=(d["a"], d["b"]))
        local = spatial(x, f)
        yield "local_"+source, local
        yield "short_"+source, guided.corrected(model.classifier, x, d["low8"], v)
        yield "both_"+source, calibration.iterate(model.classifier, x, local, v)


def internal(model, d, choices):
    x = d["x"]
    for source, v in choices.items():
        yield "internal_"+source, model.estimate(x, v)[0]


@torch.no_grad()
def main(device, mode):
    spec = s.setup(device)
    teacher = s.paths.classifier(spec, device)
    test, old = val.previous(spec, device)
    meta = val.metadata()
    samples, src = val.data.paired(spec, "val")
    y = samples["y"]
    field = val.data.noise(samples, "val", device)
    if s.ct.fingerprint([field]) != val.data.metadata("val")["field"]:
        raise ValueError("Unexpected noise draw")
    truth = torch.cat([s.tr.responses(teacher, x.to(device))[1].cpu() for x in samples["raw"].split(s.BS)])
    if mode == "external":
        model, identity = s.model(spec, device)
        spatial, fingerprint = var.fit.restored(var.fit.tag("mixed", "all", var.fit.SEED), device, identity)
        ref = {k: [] for k in val.ROUTES}
        for j in range(0, len(y), s.BS):
            rec = val.batch(meta, j)
            for rt in val.ROUTES:
                ref[rt].append(rec["routes"][rt]["v"])
        ref = {k: torch.cat(v) for k, v in ref.items()}
        center = model.reader.output_center.cpu()
    else:
        name = train.name(mode)
        model, fingerprint = train.load_net(spec, name, device)
        settings = s.read(assessment.DEST/name/str(train.STEPS)/"protocol.json")
        if settings["checkpoint"] != fingerprint or settings["inputs"] != s.json_hash(meta):
            raise ValueError("Different reference weights")
        saved = s.load(assessment.ROOT/name/f"{train.STEPS}.pt", [s.json_hash(settings)])
        ref = {k: v.mean(1) for k, v in saved.items()}
        center = model.center.cpu()
    choices = {k: targets(v, y, center, truth) for k, v in ref.items()}
    info = dict(inputs=s.json_hash(meta), mode=mode, parameters=fingerprint, old=old,
                reference={k: s.ct.fingerprint([v]) for k, v in ref.items()}, truth=s.ct.fingerprint([truth]),
                replacements=list(KEYS), scope="validation_diagnostic_only", code=s.signatures(
                    __file__, val.__file__, replacement.__file__, guided.__file__, calibration.__file__, cues.__file__))
    dest = DEST/mode
    s.paths.write_once(dest/"protocol.json", info)
    output, start = [], time.monotonic()
    for j, rt, d, ids, y, clean, masks in val.groups(meta, spec, device):
        path, stamp = ROOT/mode/f"{rt}_{j:04d}.pt", [s.json_hash(info), rt, j]
        if not s.valid(path, stamp):
            options = {k: v[j:j+s.BS].to(device) for k, v in choices[rt].items()}
            if mode == "external":
                d["a"], d["b"] = (cues.neutral(model, d["x"], k) for k in (16, 48))
                images = controls(model, spatial, d, options)
            else:
                images = internal(model, d, options)
            part = list(val.measure(dict(res=teacher, other=test), rt, images, d["x"], y, ids, clean, masks))
            s.save(path, part, stamp)
        output.extend(s.load(path, stamp))
        if rt == "old" and j % 100 == 0:
            print(mode, j, round(time.monotonic()-start, 1), flush=True)
    val.summary(output, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device")
    p.add_argument("modes", nargs="+", choices=("external", *HIGH))
    args = p.parse_args()
    for scheme in args.modes:
        main(args.device, scheme)
