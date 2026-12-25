"""Move cached first estimates without touching diffusion, then measure isolated readout sensitivity."""
from common import DOC, begin, capture, fetch, json_hash, load, paths, read, read_csv, reg, ro, tr, write_rows
import torch

from position import DEST, ROOT, ROUTES, OFFSETS
from paired_readouts import draws, paired


@torch.no_grad()
def main():
    spec = begin()
    net = paths.classifier(spec, "cpu")
    train = fetch(spec, "train", "clean")
    fit = ro.SemanticReference(reg.select(train["stats"][:, 1]), train["deep"][:, 0])
    protocol = read(DEST/"protocol.json")
    transfer = read(paths.BASE/"transfer/protocol.json")
    assert protocol["data"] == json_hash(transfer)
    blocks = [load(ROOT/"base"/f"{j:04d}.pt", [json_hash(protocol), "base", j]) for j in range(0, 200, 10)]
    ids = transfer["ids"]
    lookup = {(r["sample"], r["route"], int(r["dy"]), int(r["dx"]), r["field"]): r
              for r in read_csv(DOC/"position_items.csv")}
    y = torch.tensor([int(lookup[s, "clean", 0, 0, "fixed"]["label"]) for s in ids])
    ix = draws(y)
    rows, items = [], []
    for rt in ROUTES:
        baseline = torch.tensor([int(lookup[s, rt, 0, 0, "fixed"]["joint"]) for s in ids])
        images = torch.cat([b["images"][rt] for b in blocks])
        for dy, dx in OFFSETS:
            image = capture.shift(images, dy, dx) if dy or dx else images
            stats = torch.cat([tr.responses(net, batch)[0] for batch in image.split(24)])
            pred = net.backbone.fc(fit(reg.select(stats))).argmax(1)
            aligned = "moved" if dy or dx else "fixed"
            other = torch.tensor([int(lookup[s, rt, dy, dx, aligned]["joint"]) for s in ids])
            if not (dy or dx):
                assert int((pred != baseline).sum()) <= 1
            right = pred == y
            rows.append(dict(route=rt, dy=dy, dx=dx, before=int((other == y).sum()), after=int(right.sum()),
                             unshifted=int((baseline == y).sum()), changes=int((other != pred).sum()),
                             **paired(right.numpy(), (other == y).numpy(), ix)))
            for i, sid in enumerate(ids):
                items.append(dict(sample=sid, label=int(y[i]), route=rt, dy=dy, dx=dx,
                                  unshifted=int(baseline[i]), before=int(other[i]), after=int(pred[i])))
        print(rt, [(r["before"], r["after"]) for r in rows[-len(OFFSETS):]], flush=True)
    write_rows(DOC/"position_after.csv", rows)
    write_rows(DOC/"position_after_items.csv", items)


if __name__ == "__main__":
    main()
