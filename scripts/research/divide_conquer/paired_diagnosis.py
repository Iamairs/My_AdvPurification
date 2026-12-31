"""CPU-only post-hoc diagnosis of the archived MSTAR paths. No inference or sampling."""
from pathlib import Path
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.common.artifacts import json_hash
from advpur.common.config import resolve_path
from advpur.research.divide_conquer import protocol as p
from advpur.research.diffpure.mstar_linear.local_preconditioning import protocol as base
from mstar_report import group_name, load_record


def summarize(left, right, reference, observed, labels, reader):
    """Separate the projected input change from all changes in the paired outputs."""
    dx = (observed["output"]-reference["output"]).double().flatten(1)
    dy = (right["output"]-left["output"]).double().flatten(1)
    x2, y2 = dx.square().sum(1), dy.square().sum(1)
    valid = x2 > 0
    if not torch.equal(left["output"][~valid], right["output"][~valid]):
        raise ValueError("Identical inputs should reproduce identical images under matched fields")
    attack = observed["scores"][reader]
    judged = right["scores"][reader]
    wrong = judged != labels
    comparable = wrong & (attack != labels) & (reference["scores"][reader] == labels) & (left["scores"][reader] == labels)
    result = dict(n=len(labels), changed_inputs=int(valid.sum()), wrong=int(wrong.sum()),
                  same_error=int(((judged == attack) & wrong).sum()), controlled_wrong=int(comparable.sum()),
                  controlled_same_error=int(((judged == attack) & comparable).sum()),
                  mean_projection=float(((dy*dx).sum(1)[valid]/x2[valid]).mean()),
                  paired_rmse=float((dy.square().mean(1).sqrt()*255).mean()),
                  switch_area="", switch_output_share="", nonzero_output_pairs=int((y2>0).sum()))
    if left["mask"] is not None:
        switch = (left["mask"] != right["mask"]).flatten(1)
        use = y2 > 0
        result["switch_area"] = float(switch.double().mean(1)[use].mean())
        result["switch_output_share"] = float(((dy.square()*switch).sum(1)[use]/y2[use]).mean())
    return result


def main():
    torch.set_num_threads(2)
    folder = p.DOC/"results/mstar_test"
    record = base.read_json(folder/"protocol.json")
    cfg = p.settings("mstar_linear")
    path = resolve_path(cfg["output"])/"test"
    meta = base.read_json(path/"protocol.json")
    if (json_hash(meta) != record["protocol_sha256"] or meta != record["record"]
            or record["seeds"] != [101010] or cfg["test_seeds"] != record["seeds"]):
        raise ValueError("Not the recorded single-seed MSTAR cohort")
    labels = torch.tensor(meta["labels"])
    def load(method, group):
        return load_record(path, meta, cfg, method, record["seeds"][0], group)
    reference = load("raw", "clean")
    observed = {key: load("raw", key) for key in meta["inputs"] if key != "clean"}
    rows = []
    for method in record["plans"]:
        clean = load(method, "clean")
        for key, raw in observed.items():
            stats = summarize(clean, load(method, key), reference, raw, labels, meta["mask_reader"])
            rows.append(dict(method=method, group=group_name(key), **stats))
    base.save_csv(folder/"paired_diagnosis.csv", rows)
    print("Verified and summarized", len(rows), "paired groups on CPU")


if __name__ == "__main__":
    main()
