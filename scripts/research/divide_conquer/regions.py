"""Post-hoc SAR diagnostics. Clean amplitudes are used only for scoring."""
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.common.config import resolve_path
from advpur.research.divide_conquer import protocol as p
from advpur.research.diffpure.mstar_linear.local_preconditioning import protocol as base
from advpur.research.diffpure.reference_mechanism.image_measures import bright
from mstar_report import load_record, group_name, bootstrap


def share(values, region):
    mass = values.sum(1)
    return (values*region).sum(1)/mass.clamp_min(1.e-12)


def contrast(records, fields, weights):
    out = {}
    for name in fields:
        x = records[name].double().numpy()
        bounds = np.quantile(weights@x,[.025,.975])
        out.update({name:float(x.mean()),name+"_lo":float(bounds[0]),name+"_hi":float(bounds[1])})
    return out


def main():
    opts = p.settings("mstar_linear")
    out = resolve_path(opts["output"])/"test"
    meta = base.read_json(out/"protocol.json")
    seeds = opts["test_seeds"]
    get = lambda key, method, seed: load_record(out, meta, opts, method, seed, key)
    labels = np.array(meta["labels"])
    weights = bootstrap(labels)
    clean = get("clean","raw",seeds[0])["output"]
    bright_area = bright(clean)
    rows, fidelity, paired = [], [], []
    for method, shifted in [("dc200","shift200"),("top15","shift15")]:
        effects = []
        for key in meta["inputs"]:
            x = get(key,"raw",seeds[0])["output"]
            noise_energy = (x-clean).square().flatten(1)
            comparisons = {}
            for k in [method, shifted]:
                mask = get(key,k,seeds[0])["mask"].flatten(1).bool()
                clean_mask = get("clean",k,seeds[0])["mask"].flatten(1).bool()
                area = mask.float().mean(1)
                fields = dict(area=area, bright_recall=share(bright_area.float(),mask),
                              bright_precision=share(mask.float(),bright_area),
                              signal_energy=share(clean.square().flatten(1),mask),
                              attack_energy=share(noise_energy,mask),
                              mask_iou=share((mask|clean_mask).float(), mask & clean_mask))
                if key=="clean":
                    for field in ("mask_iou","attack_energy"):
                        fields[field].fill_(float("nan"))
                rows.append(dict(method=k,group=group_name(key),
                                 **{name:round(float(t.double().mean()),7) if t.isfinite().all() else ""
                                    for name,t in fields.items()}))
                bright_rmse, rest_rmse = [], []
                for seed in seeds:
                    result = get(key, k,seed)
                    diff = ((result["output"]-clean)*255).square().flatten(1)
                    if not torch.equal(mask,result["mask"].flatten(1).bool()):
                        raise ValueError("Selection changed across noise seeds")
                    bright_rmse.append(((diff*bright_area).sum(1)/bright_area.sum(1)).sqrt())
                    rest_rmse.append(((diff*~bright_area).sum(1)/(~bright_area).sum(1)).sqrt())
                fields["bright_rmse"] = torch.stack(bright_rmse).mean(0)
                fields["rest_rmse"] = torch.stack(rest_rmse).mean(0)
                comparisons[k] = fields
                fidelity.append(dict(method=k,group=group_name(key), bright_rmse=float(fields["bright_rmse"].mean()),
                                     rest_rmse=float(fields["rest_rmse"].mean())))
            if key != "clean":
                effects.append({n: z-comparisons[shifted][n] for n,z in comparisons[method].items()})
        delta = {k: torch.stack([q[k] for q in effects]).mean(0) for k in effects[0]}
        paired.append(dict(left=method,right=shifted,n=len(labels),
                           **contrast(delta, ["bright_recall","attack_energy","bright_rmse","rest_rmse"], weights)))
    dst = p.DOC/"results/mstar_test"
    base.save_csv(dst/"regions.csv", rows)
    base.save_csv(dst/"regions_rmse.csv", fidelity)
    base.save_csv(dst/"regions_paired.csv", paired)
    for item in paired:
        print(item)


if __name__ == "__main__":
    main()
