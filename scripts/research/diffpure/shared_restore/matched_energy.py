"""Paired image-only diagnostics at equal global RMS. True interpolation is strictly offline."""
import argparse
import time

import torch
from torch.nn import functional as F

import cross_reader as cross
import frozen
import panels
import replay
import study as s


DEST = s.DOC/"matched_energy"
PAIRS = (("steps", "path_bridge_one", "path_bridge"), ("prior", "iso_low", "iso_scratch"),
         ("plain", "iso_low", "iso_plain"))
GROUPS = ("path_bridge", "iso_low", "iso_scratch", "iso_plain")
RATES = tuple(i/10 for i in range(11))


def rms(t):
    return t.square().flatten(1).mean(1).sqrt()*255


def equal(x, a, b):
    """Both points stay on the original line segments, even if an edit has norm zero."""
    if x.ndim != 4 or x.shape != a.shape or x.shape != b.shape:
        raise ValueError("Unpaired source images")
    ra, rb = rms(a-x), rms(b-x)
    target = torch.minimum(ra, rb)
    def shrink(z, r):
        keep = (target/r.clamp_min(1e-12))[:, None, None, None]
        return torch.where((r == target)[:, None, None, None], z, x+(z-x)*keep)
    return shrink(a, ra), shrink(b, rb)


def images(x, clean, data):
    out = {f"truth_{int(round(10*r))}": (x if r == 0 else clean if r == 1 else torch.lerp(x, clean, r))
           for r in RATES}
    for group, a, b in PAIRS:
        left, right = equal(x, data[a], data[b])
        out[group+"_left"], out[group+"_right"] = left, right
    return out


def evaluate(reader, x, clean, *values):
    packets = images(x, clean, dict(zip(inputs(), values)))
    out = {}
    for key, z in packets.items():
        scores = reader(z)
        out[key] = torch.cat([scores, torch.stack([
            rms(z-x), rms(z-clean), (z-x).abs().flatten(1).amax(1)*255,
            F.cosine_similarity((z-x).flatten(1), (clean-x).flatten(1), dim=1)], 1)], 1)
    return out


def inputs():
    return tuple(dict.fromkeys(k for _, a, b in PAIRS for k in (a, b)))


def metadata(groups):
    panel = s.read(panels.DEST/"protocol.json")
    checksum = s.json_hash(panel)
    if any(v["panel"] != checksum or v["ids"] != panel["ids"] or v["routes"] != list(cross.ROUTES)
           for v in groups.values()):
        raise ValueError("Different image panels")
    return dict(n=2425, groups={k: s.json_hash(v) for k, v in groups.items()}, pairs=[list(a) for a in PAIRS],
                panel=checksum, rates=list(RATES), code=s.signatures(__file__, frozen.__file__, replay.__file__),
                diagnostic="posthoc, reads clean for scoring and truth interpolation only", batch=s.BS)


def records(packed, ids, y, route):
    out = []
    order = list(packed)
    block = torch.stack(list(packed.values())).cpu()
    if not torch.isfinite(block).all():
        raise ValueError("Nonfinite measurements")
    n = len(y)
    if block.shape != (len(RATES)+2*len(PAIRS), n, 14):
        raise ValueError("Bad diagnostic shape")
    for pos, k in enumerate(order):
        scores, measures = block[pos, :, :10], block[pos, :, 10:]
        gap = scores.gather(1, y[:, None])[:, 0]-scores.masked_fill(F.one_hot(y, 10).bool(), -torch.inf).amax(1)
        for sid, target, result, d, values in zip(ids, y.tolist(), scores.argmax(1).tolist(), gap.tolist(),
                                                   measures.tolist()):
            out.append(dict(sample=sid, label=target, route=route, method=k, predicted=result, gap=round(d, 7),
                            rms=round(values[0], 7), rmse=round(values[1], 7), linf=round(values[2], 7),
                            cosine=round(values[3], 7)))
    return out


def verify(meta, hashes, route):
    path = DEST/(route+".csv")
    stamp = s.read(DEST/(route+".json"))
    if (stamp["protocol"] != s.json_hash(meta) or stamp["route"] != route or stamp["sha256"] != s.sha(path)
            or stamp["count"] != meta["n"]*(len(RATES)+2*len(PAIRS))):
        raise ValueError("Incorrect matched-energy table")
    hashes[route] = stamp["sha256"]


@torch.no_grad()
def main(device):
    spec = s.setup(device)
    data = panels.pack()
    groups = {k: frozen.metadata(k) for k in GROUPS}
    meta = metadata(groups)
    s.paths.write_once(DEST/"protocol.json", meta)
    ids = data["ids"]
    if s.json_hash(ids) != groups["path_bridge"]["ids"] or len(ids) != meta["n"]:
        raise ValueError("Different held-out queries")
    start, hashes = time.monotonic(), {}
    for source in cross.NAMES:
        net = panels.network(spec, source, device)
        reader = replay.ExactReplay(lambda *args: evaluate(net, *args), s.BS)
        for kind in cross.ATTACKS:
            rt = source+"8_"+kind
            if (DEST/(rt+".json")).exists():
                verify(meta, hashes, rt)
                continue
            rows = []
            for j in range(0, len(ids), s.BS):
                sl = slice(j, j+s.BS)
                cache = {}
                for group in groups.values():
                    packet = frozen.batch(group, rt, j)
                    if packet["ids"] != ids[sl]:
                        raise ValueError("Mismatched paired archive")
                    cache.update(packet["pixels"])
                x = data["views"][rt][sl].to(device)
                clean = data["views"]["clean"][sl].to(device)
                values = [cache[k].to(device) for k in inputs()]
                packed = reader(x, clean, *values)
                if j == 0 or len(x) < s.BS:
                    for _, a, b in PAIRS:
                        z, w = equal(x, cache[a].to(device), cache[b].to(device))
                        torch.testing.assert_close(rms(z-x), rms(w-x), rtol=0, atol=3e-5)
                rows.extend(records(packed, ids[sl], data["y"][sl], rt))
            file = DEST/(rt+".csv")
            s.write_rows(file, rows)
            s.paths.write_once(DEST/(rt+".json"), dict(route=rt, protocol=s.json_hash(meta), count=len(rows),
                                                       sha256=s.sha(file)))
            verify(meta, hashes, rt)
            print(rt, len(rows), round(time.monotonic()-start, 1), flush=True)
        del reader, net
    s.paths.write_once(DEST/"complete.json", dict(protocol=s.json_hash(meta), hashes=hashes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    main(p.parse_args().device)
