"""Recompute the original clean targets with the two recorded batch sizes, without fitting any net."""
import torch
import torch.nn.functional as F

import experiment as ex
from experiment import s, DOC, DEVICE, BATCH


def moments(batch):
    mean = batch.mean(0)
    return mean, (batch-mean).square().mean().sqrt()


@torch.no_grad()
def main():
    spec = ex.setup()
    prior, identity = s.model(spec, DEVICE)
    data, manifest = ex.train_manifest(spec)
    legacy = s.dual.fetch(spec, "train", "clean")
    if (data["ids"] != legacy["ids"] or not torch.equal(data["y"], legacy["y"])
            or identity["classifier"] != manifest["classifier"]):
        raise ValueError("Original chips or classifier changed")
    # Keep the strided legacy view for exactly the original CPU reductions.
    old = legacy["deep"][:, 0]
    runs = {s.capture.BS: old}
    for size in (s.capture.BS, BATCH):
        net = prior.classifier
        v = torch.cat([s.tr.responses(net, batch.to(DEVICE))[1].cpu() for batch in data["raw"].split(size)])
        print("batch", size, s.ct.fingerprint([v]), "max absolute difference from legacy", float((v-old).abs().max()))
        if size == s.capture.BS:
            torch.testing.assert_close(v, old, rtol=0, atol=0)
        runs[size] = v
    updated = runs[BATCH]
    old_summary, new_summary = [s.ct.fingerprint(moments(x)) for x in (old, updated)]
    if old_summary != s.ct.fingerprint([prior.reader.output_center, prior.reader.output_scale]):
        raise ValueError("Historical target normalizer does not match the clean cache")
    files = sorted((DOC/"readers").glob("*/complete.json"))
    if len(files) != 12 or {s.read(p)["target"] for p in files} != {s.ct.fingerprint([updated])}:
        raise ValueError("The training targets of the new readers differ")
    y1, y2 = [prior.classifier.backbone.fc(x.to(DEVICE)).argmax(1).cpu() for x in (old, updated)]
    delta = (old-updated).abs()
    info = dict(script=s.sha(__file__), teacher=manifest["classifier"], originals=manifest["ids"],
                n=len(data["ids"]), old_batch=s.capture.BS, current_batch=BATCH,
                old=s.ct.fingerprint([old]), current=s.ct.fingerprint([updated]),
                old_stats=old_summary, current_stats=new_summary, count=len(files),
                mean_difference=float(delta.mean()), maximum_difference=float(delta.max()),
                max_center_change=float((old.mean(0)-updated.mean(0)).abs().max()),
                average_cosine=float(F.cosine_similarity(old.double(), updated.double()).mean()),
                prediction_changes=int((y1 != y2).sum()), old_correct=int((y1 == data["y"]).sum()),
                current_correct=int((y2 == data["y"]).sum()))
    s.paths.write_once(DOC/"tables/dev/target_replay.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    main()
