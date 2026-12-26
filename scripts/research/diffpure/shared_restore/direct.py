"""Evaluate the semantic outputs after generation. No image is changed by this analysis."""
import argparse
import time
import torch
from torch.nn import functional as F

import study as s
import frozen
import panels
import collect_shared
import extended
import representation

DEST = s.DOC/"direct"


def collect(meta, group, ids, routes):
    """Keep only the small descriptor tensors. Read each multi-route file once."""
    outputs = {key: {} for key in routes}
    for j in range(0, len(ids), s.BS):
        merged = extended.all_records(*meta, j) if group == "foundation" else None
        for route in routes:
            row = merged if merged is not None else frozen.batch(meta, route, j)
            if row["ids"] != ids[j:j+s.BS]:
                raise ValueError("Unmatched semantic observations")
            if merged is not None:
                d = row["records"][route]
                vectors = dict(single=d["vplus"], pair=.5*(d["vplus"]+d["vminus"]))
            else:
                vectors = row["extra"]
            if j and list(vectors) != list(outputs[route]):
                raise ValueError("Changed descriptor order")
            for name, vec in vectors.items():
                outputs[route].setdefault(name, []).append(vec)
    return outputs


@torch.no_grad()
def main(spec, plan, group, device, data):
    start = time.monotonic()
    gallery = representation.gallery(device)["res"]
    head = s.paths.classifier(spec, device).backbone.fc
    ids, y = data["ids"], data["y"]
    output = frozen.metadata(group)
    if output["ids"] != s.json_hash(ids) or group not in plan["groups"]:
        raise ValueError("Invalid group of inputs")
    if group == "foundation":
        base = collect_shared.metadata("test")
        meta = base, extended.config(base)
    else:
        meta = output
    dest = DEST/plan["tag"]/group
    info = dict(images=s.json_hash(output), classifier=spec["classifier"]["sha256"], plan=s.json_hash(plan),
                analysis=s.signatures(__file__, frozen.__file__, representation.__file__), n=len(y), device=device)
    s.paths.write_once(dest/"protocol.json", info)
    targets = y.to(device)
    summary = []
    for rt, vectors in collect(meta, group, ids, output["routes"]).items():
        rows = []
        for name, parts in vectors.items():
            features = torch.cat(parts).to(device)
            if features.shape != gallery.shape or not torch.isfinite(features).all():
                raise ValueError("Invalid representation")
            pred, cosine = [], []
            for j in range(0, len(y), s.BS):
                sl = slice(j, j+s.BS)
                pred.append(head(features[sl]).argmax(1))
                cosine.append(F.cosine_similarity(features[sl], gallery[sl]))
            pred = torch.cat(pred)
            cosine = torch.cat(cosine)
            records = [dict(route=rt, source=name, sample=sid, label=int(a), prediction=int(b), cosine=round(c, 7))
                       for sid, a, b, c in zip(ids, y.tolist(), pred.tolist(), cosine.tolist())]
            rows.extend(records)
            summary.append(dict(group=group, route=rt, source=name, n=len(y), correct=int((pred == targets).sum()),
                                pct=round(100*float((pred == targets).double().mean()), 6),
                                cosine=round(float(cosine.mean()), 7)))
        if not rows:
            raise ValueError("No semantic outputs in the selected group")
        s.write_rows(dest/(rt+".csv"), rows)
    s.write_rows(dest/"scores.csv", summary)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(info), scores=s.sha(dest/"scores.csv")))
    print(group, len(summary), "rows", round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cpu", "cuda:0"])
    p.add_argument("plan")
    p.add_argument("groups", nargs="+")
    args = p.parse_args()
    settings = s.setup(args.device)
    record = s.read(s.paths.ROOT/args.plan)
    panel = panels.pack()
    for group in args.groups:
        main(settings, record, group, args.device, panel)
