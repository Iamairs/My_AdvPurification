"""Reproduce the previous and current forward pass on discrepant original images."""
import sys

import torch

from common import (DOC, begin, capture, evaluation, paths, read_csv, tr, write_rows)
from sweep import results


@torch.no_grad()
def main(device):
    spec = begin(device)
    data = evaluation(spec)
    net = paths.classifier(spec, device)
    raw = results(spec, "raw", "test")
    old = [row for row in read_csv(capture.DOC/"fixed/test_images.csv") if row["route"] == "clean"]
    assert [r["sample"] for r in old] == data["ids"] == raw["ids"]
    scores = net.backbone.fc(tr.blocks(raw["stats"]["clean"])[3][:, :512].to(device))
    previous = torch.tensor([int(r["pred_raw"]) for r in old])
    changed = (previous != scores.argmax(1).cpu()).nonzero().flatten().tolist()
    rows = []
    for i in changed:
        for batch in (1, 10, 12, 32, 48):
            start = i//batch*batch
            x = data["raw"][start:start+batch].to(device)
            z = net(x)[i-start]
            label = int(data["y"][i])
            value, classes = z.topk(2)
            if batch == 12:
                torch.testing.assert_close(z, scores[i], atol=1e-4, rtol=1e-4)
            rows.append(dict(sample=data["ids"][i], label=label, original=int(previous[i]),
                             new=int(scores[i].argmax()), batch=batch, best=int(classes[0]),
                             second=int(classes[1]), gap=float(value[0]-value[1]),
                             logit_diff=float((z-scores[i]).abs().max())))
    if rows:
        write_rows(DOC/"batch_check.csv", rows)
    print("Different baseline predictions", len(changed), rows[:5])


if __name__ == "__main__":
    main(sys.argv[1])
