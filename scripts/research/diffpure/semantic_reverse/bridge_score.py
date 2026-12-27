"""Evaluate already-frozen development images. No prediction feeds back into the generators."""
import argparse
import time

import torch
from torch.nn import functional as F

import bridge_generate as gen
from bridge_generate import c, s, DEVICE, DEST
import panels
import representation as rep

FOLDER = DEST/"scores"
ROUTES = {"clean": "raw", "pgd": "raw_current", "old": "raw_old"}
PATH_KEYS = ("eps_loss", "paired_x0", "free_x0", "free_clean", "state_gap")
GEOMETRY = ("b2", "h2", "interaction", "h_rms", "projection", "h_perp", "h_low", "h_detail")


def dot(x, y):
    return (x*y).flatten(1).mean(1)


def decompose(z, z_clean, clean, observed):
    """Mean-square decomposition per chip. Zero projection by convention for unchanged input."""
    bias, shift, delta = ((v.double()-w.double())*255 for v, w in
                          ((z_clean, clean), (z, z_clean), (observed, clean)))
    b2, h2, cross = dot(bias, bias), dot(shift, shift), 2*dot(bias, shift)
    proj = dot(shift, delta)/dot(delta, delta).clamp_min(1e-20)
    perp = shift-proj[:, None, None, None]*delta
    # Mean filtering and its complement are descriptive, not orthogonal bands.
    low = c.structure.mean_map(shift.float(), 5)
    return dict(b2=b2, h2=h2, interaction=cross, h_rms=h2.sqrt(), projection=proj,
                h_perp=dot(perp, perp).sqrt(), h_low=dot(low, low).sqrt(),
                h_detail=dot(shift-low, shift-low).sqrt())


def unpack(groups, data, j):
    sl = slice(j, j+s.BS)
    ids, y = data["ids"][sl], data["y"][sl]
    payload = {g: gen.load(*md, j, ids, y) for g, md in groups.items()}
    refs = payload["A"]["reference"]
    outputs = {}
    for rt, k in ROUTES.items():
        outputs[rt] = {}
        for g, d in payload.items():
            imgs = d["images"][rt]
            if tuple(imgs) != gen.VARIANTS[g] or any(not torch.equal(d["reference"][rt][r], v)
                                                     for r, v in refs[rt].items()):
                raise ValueError(f"{g} has inconsistent images or shared reference")
            outputs[rt].update(imgs)
        if not torch.equal(outputs[rt]["raw"], data[k][sl]):
            raise ValueError("Generator did not receive these fixed inputs")
    return ids, y, outputs, refs, payload


def rows(ids, y, rt, name, columns, **extra):
    if any(v.shape != y.shape for v in columns.values()):
        raise ValueError("One value required per original chip")
    numbers = torch.stack([x.double() for x in columns.values()], 1).cpu()
    if not torch.isfinite(numbers).all():
        raise ValueError("Invalid metric")
    for sid, label, vals in zip(ids, y.tolist(), numbers.tolist(), strict=True):
        values = {k: (int(v) if not col.dtype.is_floating_point else round(v, 10))
                  for (k, col), v in zip(columns.items(), vals, strict=True)}
        yield dict(sample=sid, label=label, route=rt, method=name, **extra, **values)


def scores(image, clean_image, x, clean, y, masks, nets, clean_feats):
    result = c.structure.evaluate(image, clean, x, *masks)
    result.update(decompose(image, clean_image, clean, x))
    result["changed"] = (x != clean).flatten(1).any(1)
    true = F.one_hot(y, 10).bool()
    for reader, net in nets.items():
        logits, vec = rep.readout(net, image)
        result[reader] = logits.argmax(1)
        result[reader+"_gap"] = logits.gather(1, y[:, None])[:, 0]-logits.masked_fill(true, -torch.inf).amax(1)
        result[reader+"_cos"] = (vec*clean_feats[reader]).sum(1)
    return result


def trajectories(payload, rt, ids, y, device):
    teacher = payload["A"]["teacher"]
    clean = payload["A"]["images"]["clean"]["raw"].to(device)
    for name in gen.train.MODES:
        if name not in payload:
            continue
        for k in gen.TICKS:
            taps = payload[name]["taps"][rt][k].to(device)
            diag = payload[name]["diagnostics"][rt][k].to(device)
            for col, ref in ((2, teacher[k][2].to(device)), (3, clean)):
                torch.testing.assert_close(diag[:, col], c.structure.spread(taps-ref), rtol=2e-6, atol=1e-5)
            if k == 0:
                if diag[:, 4].max() > 1e-5:
                    raise ValueError("Initial state must agree with the paired input")
                # The two algebraically equal initial states have a different FP32 operation order.
                # Preserve the measured bias in paths.csv and independently replay the worst case.
                torch.testing.assert_close(diag[:, 1], diag[:, 2], rtol=0, atol=5e-4)
            yield from rows(ids, y, rt, name, dict(zip(PATH_KEYS, diag.T, strict=True)), step=k+1)


def setup(device, group_names):
    spec = s.setup(device)
    samples, source = c.val.data.paired(spec, "val")
    area = c.reference_masks.get(spec, "val", samples["ids"])
    old, digest = c.val.previous(spec, device)
    nets = {"res": s.paths.classifier(spec, device), "other": old, "mob": panels.network(spec, "mob", device)}
    for net in nets.values():
        net.requires_grad_(False).eval()
    groups = {g: gen.metadata(g) for g in group_names}
    parent = groups["A"][0]
    meta = parent["validation"]
    if (meta["samples"] != s.json_hash(samples["ids"]) or meta["labels"] != s.json_hash(samples["y"].tolist())
            or meta["source"] != source or meta["old"] != digest or meta["masks"] != s.json_hash(c.reference_masks.tag(spec, "val"))
            or spec["classifier"]["sha256"] != meta["model"]["classifier"] or parent["n"] != len(samples["ids"])):
        raise ValueError("Unexpected validation inputs, masks or weights")
    for g, (cfg, _) in groups.items():
        if cfg["validation"] != meta or (g != "A" and cfg["same_noise"] != s.json_hash(parent)):
            raise ValueError("Groups differ in something other than the planned intervention")
    protocol = dict(split="val", n=len(samples["ids"]), groups={g: s.json_hash(v[1]) for g, v in groups.items()},
                    readers=dict(res=spec["classifier"]["sha256"], other=digest, mob=panels.checkpoint(spec, "mob")[1]),
                    features="cosine of normalized input of final linear head to same clean chip", batch=s.BS,
                    paired_path=list(PATH_KEYS), positive_path=True, device=device, torch=str(torch.__version__),
                    code=s.signatures(__file__, gen.__file__, rep.__file__, panels.__file__, c.__file__,
                                      c.structure.__file__, c.structure.im.__file__, c.reference_masks.__file__))
    return samples, area, nets, groups, protocol


@torch.no_grad()
def main(args):
    device = "cpu" if args.cpu else DEVICE
    if args.cpu and not args.smoke:
        raise ValueError("CPU mode is for small scoring checks only")
    group_names = ["A", "B"] if args.smoke else list(gen.VARIANTS)
    data, area, nets, groups, protocol = setup(device, group_names)
    swaps = {k: gen.replacement.permutation(data["y"], k, c.SEEDS[0]) for k in ("within", "between")}
    if {k: s.json_hash(v.tolist()) for k, v in swaps.items()} != groups["A"][0]["validation"]["swaps"]:
        raise ValueError("Reference donors changed")
    start, items, path_rows, predictions = time.monotonic(), [], [], []
    for j in range(0, len(data["y"]), s.BS):
        ids, labels, outputs, refs, payload = unpack(groups, data, j)
        y = labels.to(device)
        zc = {k: v.to(device) for k, v in outputs["clean"].items()}
        clean = zc["raw"]
        mask = area[j:j+s.BS].to(device)
        masks = mask, c.structure.masks(clean, mask)
        clean_feats = {key: rep.readout(net, clean)[1] for key, net in nets.items()}
        for rt, methods in outputs.items():
            extra = {k+"_donor": ix[j:j+s.BS] for k, ix in swaps.items()}
            predictions.extend(rows(ids, labels, rt, "reference", {**refs[rt], **extra}))
            path_rows.extend(trajectories(payload, rt, ids, labels, device))
            x = methods["raw"].to(device)
            for name, output in methods.items():
                values = scores(output.to(device), zc[name], x, clean, y, masks, nets, clean_feats)
                items.extend(rows(ids, labels, rt, name, values))
        if args.smoke:
            print("smoke", len(items), len(path_rows), len(predictions), items[0], flush=True)
            return
        if j % 100 == 0 or len(ids) != s.BS:
            print("scored", j+len(ids), round(time.monotonic()-start, 1), s.gpu_memory(device), flush=True)
    s.paths.write_once(FOLDER/"protocol.json", protocol)
    files = {"items": items, "paths": path_rows, "references": predictions}
    for key, table in files.items():
        s.write_rows(FOLDER/(key+".csv"), table)
    s.paths.write_once(FOLDER/"complete.json", dict(protocol=s.json_hash(protocol),
                       tables={k: dict(n=len(t), sha=s.sha(FOLDER/(k+".csv"))) for k, t in files.items()}))
    for rt, net in (("clean", "res"), ("pgd", "res"), ("old", "other")):
        print(rt, {k: sum(row[net] == row["label"] for row in items if row["route"] == rt and row["method"] == k)
                   for k in outputs[rt]}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
