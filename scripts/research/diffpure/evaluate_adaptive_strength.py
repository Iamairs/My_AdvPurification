"""Mechanistic test of clean-calibrated adaptive DiffPure noise strength."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from advpur.common.models import upstream
from advpur.common.models.classifier import load_classifier
from advpur.common.models.diffusion import DiffusionPurifier, load_diffusion
from clean_curve_manifold import load_curves
from evaluate_clean_curve_predictor import CurveNet, features


def response_score(trace, tag, split, route, model, stats, tstats, device):
    q, ids, _ = load_curves(trace, tag, split, route)
    q = q.squeeze(2)
    xs = []
    for mp in sorted((trace / "spatial" / tag).glob("maps_*.pt")):
        start = int(mp.stem.split("_")[1])
        src = torch.load(trace / "spatial/trajectory_information" / f"{split}_{start:03d}.pt", weights_only=True)
        xs.append(src["views"][route]["x"])
    x = torch.cat(xs)
    with torch.no_grad():
        pred = model((features(x).to(device) - stats[0]) / stats[1]).cpu() * tstats[1].cpu() + tstats[0].cpu()
    return (q[:, -1] - pred[:, -1]).double().square().mean((1,2)).sqrt(), ids


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(); p.add_argument("trace", type=Path); args = p.parse_args()
    trace = args.trace.resolve(); root = trace / "spatial/clean_curve_predictor"
    ck = torch.load(root / "model.pt", weights_only=True); levels = ck["levels"]
    device = torch.device("cuda"); torch.set_num_threads(3)
    curve = CurveNet(len(levels)).to(device); curve.load_state_dict(ck["state_dict"]); curve.eval()
    stats = (ck["feature_mean"].to(device), ck["feature_std"].to(device))
    tstats = (ck["target_mean"].to(device), ck["target_std"].to(device))
    val, _ = response_score(trace, "noise_scale_val", "val", "clean", curve, stats, tstats, device)
    p90, p95 = torch.quantile(val, .90).item(), torch.quantile(val, .95).item()

    meta = json.loads((trace / "metadata.json").read_text(encoding="utf8")); main_root = trace.parents[3]
    upstream.ROOT = main_root
    cfg = meta["config"]
    cfg["diffusion"]["checkpoint"] = str(Path(cfg["diffusion"]["checkpoint"]).resolve())
    cfg["paths"]["base_classifier"] = str((main_root / cfg["paths"]["base_classifier"]).resolve())
    model, process, info = load_diffusion(cfg, device)
    if info["sha256"] != meta["checkpoint"]: raise RuntimeError("Diffusion checkpoint mismatch")
    classifier, ci = load_classifier(cfg["paths"]["base_classifier"], device, expected_classes=meta["classes"])
    classifier.eval()

    out = trace / "spatial/adaptive_strength"
    out.mkdir(exist_ok=False)
    protocol = {
        "calibration": "100 clean validation images only, p90/p95 of clean-response residual at t=179",
        "thresholds": {"p90": p90, "p95": p95},
        "strengths": [60, 120, 180], "sampling_steps": 20, "sampler": "DDIM", "eta": 0,
        "n_test": 200, "fixed_attacks": ["PGD-20", "AutoAttack"], "norm": "display Linf 8/255",
        "classifier_sha256": ci["sha256"], "diffusion_sha256": info["sha256"],
        "note": "fixed cached input attacks, not a full-chain adaptive attack",
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    rows=[]; models={}
    for strength in (60,120,180):
        sampling=dict(cfg["purification"], sampler="ddim", noise_steps=strength, sampling_steps=20, ddim_eta=0.0)
        models[strength]=DiffusionPurifier(model,process,cfg["diffusion"]["model"],sampling).eval()
    for start in range(0,200,10):
        map_pack=torch.load(trace/"spatial/noise_scale_mechanism"/f"maps_{start:03d}.pt",weights_only=True)
        source=torch.load(trace/"spatial/trajectory_information"/f"test_{start:03d}.pt",weights_only=True)
        ids=list(source["ids"]); labels=source["labels"].to(device)
        for route,key in (("clean","clean"),("pgd","pgd"),("autoattack","autoattack")):
            x=source["views"][key]["x"].to(device)
            q=torch.stack([map_pack["responses"]["pgd20" if route=="pgd" else route if route!="clean" else "clean"][t] for t in levels],1).squeeze(2)
            pred=curve((features(x).to(device)-stats[0])/stats[1]).cpu()*tstats[1].cpu()+tstats[0].cpu()
            score=(q[:,-1]-pred[:,-1]).double().square().mean((1,2)).sqrt()
            choices=torch.where(score<=p90,60,torch.where(score<=p95,120,180))
            outputs={}
            for strength in (60,120,180):
                torch.manual_seed(88000+start)
                torch.cuda.manual_seed_all(88000+start)
                outputs[strength]=models[strength](x).clamp(0,1)
            stacked=torch.stack([outputs[s] for s in (60,120,180)],1)
            adaptive=stacked[torch.arange(len(x),device=device),choices.to(device)//60-1]
            candidates={"raw":x,"adaptive":adaptive,**{f"n{n}":outputs[n] for n in (60,120,180)}}
            for name,img in candidates.items():
                logits=classifier(img);correct=(logits.argmax(1)==labels)
                for i,sample in enumerate(ids):
                    rows.append({"sample":sample,"route":route,"method":name,"strength":int(choices[i]) if name=="adaptive" else (0 if name=="raw" else int(name[1:])),"score":float(score[i]),"correct":int(correct[i]),"pred":int(logits[i].argmax()),"label":int(labels[i])})
        if start%50==0: print(f"{start+10}/200",flush=True)
    with (out/"per_image.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import pandas as pd
    frame=pd.DataFrame(rows);summary=frame.groupby(["route","method","strength"]).agg(n=("sample","nunique"),accuracy=("correct","mean"),mean_score=("score","mean")).reset_index();summary.to_csv(out/"summary.csv",index=False);print(summary.to_string(index=False))


if __name__=="__main__":main()
