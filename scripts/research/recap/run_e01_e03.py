"""Run ReCAP E01-E03 paired candidate, oracle, and equal-compute diagnostics."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.config import load_config, resolve_path
from advpur.common.data import PairedDataset, dataset_fingerprint, make_dataset
from advpur.methods.factory import make_system
from run_e00 import metric_image, seed_for, select

TIMESTEPS = (0, 60, 120, 180)
REPEATS = 3
PATCH = 8


def read_pair(pairs, sid, clean, epsilon):
    record = pairs.records.get(sid)
    if record is None or record.get("split") != "val":
        raise ValueError(f"Missing paired validation input: {sid}")
    path = pairs.root / record["output"]
    if path.suffix == ".npy":
        adv = torch.from_numpy(np.load(path, allow_pickle=False).astype(np.float32))
    else:
        from PIL import Image
        with Image.open(path) as image:
            adv = torch.from_numpy(np.asarray(image.convert("L"), dtype=np.float32).copy())[None] / 255
    if adv.shape != clean.shape or not torch.isfinite(adv).all():
        raise ValueError(f"Invalid paired tensor: {sid}")
    if float((adv-clean).abs().max()) > epsilon + 2e-6:
        raise ValueError(f"Paired perturbation exceeds manifest budget: {sid}")
    return adv


def predict(classifier, image):
    with torch.inference_mode():
        return int(classifier(image).argmax(1).item())


def array_metrics(x, y, clean_out, adv_out):
    ec, eb, eq = clean_out-x, adv_out-clean_out, adv_out-x
    return {
        "C": float(ec.square().mean().item()),
        "B": float(eb.square().mean().item()),
        "Q": float(eq.square().mean().item()),
        "D": float((2*ec*eb).mean().item()),
    }


def metrics_row(classifier, x, y, clean_out, adv_out, label, *, sid, rep, method, nfe=0):
    values = array_metrics(x, y, clean_out, adv_out)
    residual = abs(values["Q"]-values["C"]-values["B"]-values["D"])
    if residual > 2e-6:
        raise AssertionError(f"Q=C+B+D mismatch for {sid}/{method}: {residual}")
    clean_pred, adv_pred = predict(classifier, clean_out), predict(classifier, adv_out)
    values.update({
        "sample_id": sid, "replicate": rep, "method": method, "label": int(label), "actual_nfe": int(nfe),
        "clean_prediction": clean_pred, "clean_correct": int(clean_pred == label),
        "adv_prediction": adv_pred, "adv_correct": int(adv_pred == label),
        "clean_mae": float((clean_out-x).abs().mean().item()),
        "adv_mse": float((adv_out-x).square().mean().item()),
    })
    return values


def patch_rows_for(sid, rep, timestep, x, y, clean_out, adv_out):
    ec, eb, eq = clean_out-x, adv_out-clean_out, adv_out-x
    rows = []
    for row in range(x.shape[-2]//PATCH):
        for col in range(x.shape[-1]//PATCH):
            sl = (..., slice(row*PATCH, (row+1)*PATCH), slice(col*PATCH, (col+1)*PATCH))
            xp, ecp, ebp, eqp = x[sl], ec[sl], eb[sl], eq[sl]
            energy = float(xp.square().mean().item())
            dx = xp[..., 1:] - xp[..., :-1]
            dy = xp[..., 1:, :] - xp[..., :-1, :]
            grad = (dx.abs().mean()+dy.abs().mean())/2
            c = float(ecp.square().mean().item())
            b = float(ebp.square().mean().item())
            q = float(eqp.square().mean().item())
            d = float((2*ecp*ebp).mean().item())
            rows.append({"sample_id": sid, "replicate": rep, "timestep": timestep,
                         "row": row, "col": col, "mean_intensity": float(xp.mean().item()),
                         "local_energy": energy, "local_gradient": float(grad.item()),
                         "C": c, "C_over_energy": c/(energy+1e-8), "B": b, "Q": q, "D": d})
    return rows


def generate_pair(purifier, x, y, timestep, seed, device):
    if timestep == 0:
        return x, y, 0.0, 0.0, 0.0, 0.0, 0
    purifier.noise_steps = int(timestep)
    nfe = int(purifier.nfe)
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(x.shape, generator=generator, device=device, dtype=x.dtype)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.no_grad():
        clean_raw = purifier(x, noise=noise, brownian_entropy=seed)
    torch.cuda.synchronize(device)
    sec_clean = time.perf_counter()-start
    start = time.perf_counter()
    with torch.no_grad():
        adv_raw = purifier(y, noise=noise, brownian_entropy=seed)
    torch.cuda.synchronize(device)
    sec_adv = time.perf_counter()-start
    clean_clip = float(((clean_raw < 0) | (clean_raw > 1)).float().mean().item())
    adv_clip = float(((adv_raw < 0) | (adv_raw > 1)).float().mean().item())
    return clean_raw.clamp(0, 1), adv_raw.clamp(0, 1), sec_clean, sec_adv, clean_clip, adv_clip, nfe


def select_oracles(candidates, x):
    # candidates: [K,1,H,W]. Pixel Oracle selection uses the clean reference.
    losses = (candidates-x).square().flatten(1).mean(1)
    global_index = int(losses.argmin().item())
    local_losses = []
    for row in range(x.shape[-2]//PATCH):
        for col in range(x.shape[-1]//PATCH):
            sl = (..., slice(row*PATCH, (row+1)*PATCH), slice(col*PATCH, (col+1)*PATCH))
            local_losses.append((candidates[(...,)+sl[1:]]-x[sl]).square().flatten(1).mean(1))
    # [num_patches,K] -> patch choices, with stable first-index tie breaking.
    patch_loss = torch.stack(local_losses, dim=0)
    choices = patch_loss.argmin(dim=1)
    local = torch.empty_like(x)
    pos = 0
    counts = [0]*len(candidates)
    for row in range(x.shape[-2]//PATCH):
        for col in range(x.shape[-1]//PATCH):
            choice = int(choices[pos].item())
            sl = (..., slice(row*PATCH, (row+1)*PATCH), slice(col*PATCH, (col+1)*PATCH))
            local[sl] = candidates[choice][sl]
            counts[choice] += 1
            pos += 1
    return (candidates[global_index], local, global_index, choices.detach().cpu().tolist(), counts,
            losses.detach().cpu().tolist(), patch_loss.detach().cpu().tolist())


def apply_local_choices(candidates, choices):
    """Apply a selected patch map to another paired candidate stack."""
    output = torch.empty_like(candidates[0])
    index = 0
    for row in range(output.shape[-2]//PATCH):
        for col in range(output.shape[-1]//PATCH):
            choice = int(choices[index])
            sl = (..., slice(row*PATCH, (row+1)*PATCH), slice(col*PATCH, (col+1)*PATCH))
            output[sl] = candidates[choice][sl]
            index += 1
    if index != len(choices):
        raise ValueError("Oracle patch map does not cover the paired candidate image")
    return output


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci(values, seed, repeats=2000):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(repeats, len(values)))
    means = values[draws].mean(axis=1)
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def summarize(method_rows, candidate_rows, patch_rows, calibration_rows, metadata):
    methods = sorted({r["method"] for r in method_rows})
    method_summary = {}
    for name in methods:
        rows = [r for r in method_rows if r["method"] == name]
        by_rep = []
        for rep in range(REPEATS):
            rr = [r for r in rows if int(r["replicate"]) == rep]
            by_rep.append({"replicate": rep,
                           "clean_accuracy": float(np.mean([r["clean_correct"] for r in rr])),
                           "adv_accuracy": float(np.mean([r["adv_correct"] for r in rr])),
                           "adv_mse": float(np.mean([r["adv_mse"] for r in rr]))})
        method_summary[name] = {
            "clean_accuracy": float(np.mean([r["clean_correct"] for r in rows])),
            "adv_accuracy": float(np.mean([r["adv_correct"] for r in rows])),
            "adv_mse": float(np.mean([r["adv_mse"] for r in rows])),
            "per_replicate": by_rep,
        }
    candidate_summary = {}
    for t in TIMESTEPS:
        rr = [r for r in candidate_rows if int(r["timestep"]) == t]
        candidate_summary[str(t)] = {
            key: float(np.mean([r[key] for r in rr]))
            for key in ("C", "B", "Q", "D", "clean_correct", "adv_correct", "clean_clip_fraction", "adv_clip_fraction", "clean_seconds", "adv_seconds")
        }
    local_by_sid, global_by_sid = {}, {}
    for r in method_rows:
        if r["method"] in {"local_oracle", "global_oracle"}:
            target = local_by_sid if r["method"] == "local_oracle" else global_by_sid
            target.setdefault(r["sample_id"], []).append(int(r["adv_correct"]))
    paired = [np.mean(local_by_sid[sid])-np.mean(global_by_sid[sid]) for sid in local_by_sid]
    reps_diff = [method_summary["local_oracle"]["per_replicate"][i]["adv_accuracy"]-
                 method_summary["global_oracle"]["per_replicate"][i]["adv_accuracy"] for i in range(REPEATS)]
    cal_summary = {}
    for t in TIMESTEPS:
        rr = [r for r in calibration_rows if int(r["timestep"]) == t]
        cal_summary[str(t)] = {
            "adv_accuracy": float(np.mean([r["adv_correct"] for r in rr])),
            "clean_accuracy": float(np.mean([r["clean_correct"] for r in rr])),
        }
    best_fixed = max(TIMESTEPS, key=lambda t: (cal_summary[str(t)]["adv_accuracy"],
                                                cal_summary[str(t)]["clean_accuracy"], -t))
    source_means = {}
    for sid in local_by_sid:
        source_means[sid] = float(np.mean(local_by_sid[sid])-np.mean(global_by_sid[sid]))
    return {
        "sample_count": len({r["sample_id"] for r in candidate_rows}), "replicates": REPEATS,
        "candidate_by_timestep": candidate_summary, "methods": method_summary,
        "best_fixed_calibration": {"by_timestep": cal_summary, "selected_timestep": int(best_fixed),
                                   "selection_rule": "highest adv accuracy, then clean accuracy, then lowest NFE"},
        "local_vs_global_oracle": {
            "mean_adv_accuracy_difference": float(np.mean(paired)),
            "source_bootstrap_95_percent_ci": bootstrap_ci(list(source_means.values()), 20261217),
            "per_replicate_adv_accuracy_difference": reps_diff,
            "replicates_positive": int(sum(v > 0 for v in reps_diff)),
            "continuation_reference_pp": 3.0,
            "continuation_reference_met": bool(np.mean(paired) >= .03 and sum(v > 0 for v in reps_diff) >= 2),
        },
        "patch_count": len(patch_rows),
        "limits": "Exploratory validation diagnostics; oracle methods use clean references and are not deployable defenses. PGD pairs were generated by a historical classifier.",
        "protocol": metadata["protocol"],
    }


def make_figures(output, method_rows, candidate_rows, example_rows):
    from PIL import Image, ImageDraw, ImageFont
    figures = output/"figures"
    figures.mkdir(parents=True, exist_ok=True)
    colors = ["#4472c4", "#ed7d31", "#70ad47", "#8064a2"]
    def chart(path, title, labels, series, *, fixed_range=None, bars=False):
        width,height=1100,650; left,right,top,bottom=100,35,82,105
        image=Image.new("RGB",(width,height),"white"); draw=ImageDraw.Draw(image); font=ImageFont.load_default()
        draw.text((left,24),title,fill="#202020",font=font)
        all_values=[float(v) for name,vals in series for v in vals]
        low,high=fixed_range if fixed_range is not None else (min(0.0,min(all_values)),max(all_values)*1.12+1e-12)
        if high<=low: high=low+1e-6
        x0,x1=left,width-right; y0,y1=top,height-bottom
        for tick in range(6):
            frac=tick/5; y=int(y1-frac*(y1-y0)); val=low+frac*(high-low)
            draw.line((x0,y,x1,y),fill="#dddddd",width=1)
            draw.text((12,y-5),f"{val:.3f}",fill="#555555",font=font)
        if len(labels)==1: positions=[(x0+x1)//2]
        else: positions=[int(x0+i*(x1-x0)/(len(labels)-1)) for i in range(len(labels))]
        for x,label in zip(positions,labels):
            draw.line((x,y0,x,y1),fill="#eeeeee",width=1)
            box=draw.textbbox((0,0),str(label),font=font); draw.text((x-(box[2]-box[0])//2,y1+10),str(label),fill="#333333",font=font)
        if bars:
            count=max(1,len(series[0][1])); slot=(x1-x0)/count
            for idx,(label,vals) in enumerate(series):
                for j,val in enumerate(vals):
                    bx0=int(x0+j*slot+slot*.15); bx1=int(x0+(j+1)*slot-slot*.15)
                    by=int(y1-(float(val)-low)/(high-low)*(y1-y0))
                    draw.rectangle((bx0,by,bx1,y1),fill=colors[idx%len(colors)])
                    draw.text((bx0+2,by-18),f"{float(val):.3f}",fill="#222222",font=font)
        else:
            for idx,(name,vals) in enumerate(series):
                pts=[]
                for x,val in zip(positions,vals):
                    y=int(y1-(float(val)-low)/(high-low)*(y1-y0)); pts.append((x,y))
                draw.line(pts,fill=colors[idx%len(colors)],width=4)
                for x,y in pts: draw.ellipse((x-6,y-6,x+6,y+6),fill=colors[idx%len(colors)])
        legend_x=left
        for idx,(name,vals) in enumerate(series):
            y=height-43; draw.line((legend_x,y+6,legend_x+28,y+6),fill=colors[idx%len(colors)],width=4)
            draw.text((legend_x+35,y),name,fill="#333333",font=font)
            legend_x+=max(190,35+len(name)*7)
        image.save(path)
    # E01/E02 candidate error curves and accuracy.
    curve_series=[]
    for key,label in (("C","Clean change C"),("B","Paired residual B"),("Q","Total error Q")):
        curve_series.append((label,[np.mean([r[key] for r in candidate_rows if int(r["timestep"])==t]) for t in TIMESTEPS]))
    chart(figures/"candidate_error_curves.png","ReCAP E01/E02: candidate error curves",TIMESTEPS,curve_series)
    accuracy_series=[]
    for key,label in (("clean_correct","Clean accuracy"),("adv_correct","Paired PGD accuracy")):
        accuracy_series.append((label,[np.mean([r[key] for r in candidate_rows if int(r["timestep"])==t]) for t in TIMESTEPS]))
    chart(figures/"candidate_accuracy.png","E02: classifier accuracy by candidate",TIMESTEPS,accuracy_series,fixed_range=(0,1))
    # E03 comparison.
    names = ["baseline_no_defense", "best_fixed", "same120_mean", "multistrength_mean", "global_oracle", "local_oracle"]
    labels = ["No defense", "Best fixed", "120×3 mean", "Multi-t mean", "Global oracle", "Local oracle"]
    values = [np.mean([r["adv_correct"] for r in method_rows if r["method"] == name]) for name in names]
    chart(figures/"e03_methods.png","E03: equal-candidate and oracle diagnostics",labels,[("Paired PGD accuracy",values)],fixed_range=(0,1),bars=True)
    # Example effects for one source per class.
    for item in example_rows:
        sid, images = item
        titles=["Clean reference", "PGD input", "Clean 60", "Clean 120", "Clean 180", "PGD 60", "PGD 120", "PGD 180"]
        values=[images["x"],images["y"],images["c60"],images["c120"],images["c180"],images["a60"],images["a120"],images["a180"]]
        titles.extend(["Same 120×3 mean", "Multi-strength mean", "Global Oracle", "Local Oracle"])
        values.extend([images["same120"],images["multistrength"],images["global_oracle"],images["local_oracle"]])
        canvas=Image.new("RGB",(1024,834),"white"); draw=ImageDraw.Draw(canvas); draw.text((12,10),sid,fill="black",font=ImageFont.load_default())
        for idx,(title,array) in enumerate(zip(titles,values)):
            array=np.asarray(array).squeeze()
            tile=Image.fromarray((np.clip(array,0,1)*255).round().astype(np.uint8),mode="L").resize((240,240),Image.Resampling.NEAREST).convert("RGB")
            col,row=idx%4,idx//4; ox,oy=12+col*252,36+row*264
            draw.text((ox,oy),title,fill="#222222",font=ImageFont.load_default()); canvas.paste(tile,(ox,oy+17))
        canvas.save(figures/(sid.replace("/", "__").replace(".png", "")+"_candidates.png"))


def run(args):
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("ReCAP E01-E03 requires CUDA")
    overrides = [f"device={args.device}", f"paths.base_classifier={args.classifier}",
                 f"classifier.sha256={args.classifier_sha256}", f"diffusion.checkpoint={args.diffpure_checkpoint}",
                 "diffusion.use_ema=true", "evaluation.split=val", "evaluation.batch_size=1",
                 "purification.noise_steps=120", "purification.clip_sde_output=false",
                 "purification.sde.gradient=direct", "purification.sde.use_bm=true"]
    config = load_config("configs/experiments/diffpure/mstar_native_sde_eval.yaml", overrides)
    data = make_dataset(config, "val")
    fingerprint = dataset_fingerprint(data)
    pairs = PairedDataset(data, args.pairs)
    attack = pairs.manifest.get("recipe", {}).get("attack", {})
    if pairs.manifest.get("role") != "adversarial" or attack.get("norm") != "linf":
        raise ValueError("Expected archived adversarial L-infinity validation pairs")
    if len(data.records) < args.samples+args.calibration_samples:
        raise ValueError("Validation split is too small for disjoint main/calibration samples")
    selected = select(data, args.samples+args.calibration_samples, args.seed)
    main_samples, calibration_samples = selected[:args.samples], selected[args.samples:]
    system, model_info = make_system(config, device, data.classes, fingerprint)
    purifier, classifier = system.purifier, system.classifier
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")+"_e01_e03"
    output = resolve_path(args.output)/run_id
    for name in ("metrics", "logs", "candidates", "figures"):
        (output/name).mkdir(parents=True, exist_ok=True)
    (output/"config.resolved.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    e00_metadata = json.loads((ROOT/"outputs/research/recap/e00/20261215_185054_e00/metadata.json").read_text(encoding="utf-8-sig"))
    metadata = {
        "experiment": "ReCAP_E01_E03_candidate_oracle_diagnostics", "status": "running", "run_id": run_id,
        "started_at": datetime.now(timezone.utc).isoformat(), "device": str(device),
        "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__, "cuda": torch.version.cuda,
        "git_commit": __import__("subprocess").check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dataset": {**fingerprint, "manifest_path": str(data.manifest_path)},
        "pairs": {"root": str(pairs.root), "manifest_sha256": file_hash(pairs.root/"manifest.json"),
                  "attack_classifier": pairs.manifest.get("recipe", {}).get("attack_classifier"), "attack": attack},
        "models": model_info,
        "protocol": {"timesteps": TIMESTEPS, "replicates": REPEATS, "samples": args.samples,
                     "calibration_samples": args.calibration_samples, "seed": args.seed, "patch_size": PATCH,
                     "pairing": "same forward noise and Brownian entropy for each clean/PGD pair",
                     "oracle_reference": "clean input; diagnostic only", "clip": "one clamp to [0,1] before metrics"},
        "sample_ids": [r[2] for r in main_samples], "calibration_ids": [r[2] for r in calibration_samples],
        "e00_run_id": e00_metadata["run_id"],
        "scope_note": "Validation-only diagnostics; existing PGD pairs originate from a historical classifier. No thesis claim.",
    }
    atomic_json(output/"metadata.json", metadata)
    atomic_json(output/"logs"/"progress.json", {"stage":"main_candidates","completed":0,"total":args.samples})
    candidate_rows, patch_rows, method_rows, calibration_rows = [], [], [], []
    example_rows, source_ids, oracle_patch_rows = [], [], []
    start_all = time.perf_counter()
    total_calls_nfe = 0

    # Calibration is independent of the 96-source diagnostic set.
    for index, (class_name, data_index, sid) in enumerate(calibration_samples):
        x0, label, loaded_sid = data[data_index]
        if sid != loaded_sid: raise AssertionError("Calibration source identity changed")
        adv0 = read_pair(pairs, sid, x0, float(attack["epsilon"]))
        x, y = x0[None].to(device), adv0[None].to(device)
        for timestep in TIMESTEPS:
            seed = seed_for(args.seed, "calibration", sid, timestep)
            clean_out, adv_out, sec_c, sec_a, clean_clip, adv_clip, nfe = generate_pair(purifier,x,y,timestep,seed,device)
            total_calls_nfe += 2*nfe
            calibration_rows.append({"sample_id":sid,"timestep":timestep,"actual_nfe":nfe,
                                     "clean_correct":int(predict(classifier,clean_out)==label),
                                     "adv_correct":int(predict(classifier,adv_out)==label),
                                     "clean_seconds":sec_c,"adv_seconds":sec_a,
                                     "clean_clip_fraction":clean_clip,"adv_clip_fraction":adv_clip})
        if (index+1)%8==0 or index+1==len(calibration_samples):
            atomic_json(output/"logs"/"progress.json", {"stage":"calibration","completed":index+1,"total":len(calibration_samples),
                         "elapsed_seconds":time.perf_counter()-start_all,"nfe_completed":total_calls_nfe})
        del x,y
    cal_by_t={t:np.mean([r["adv_correct"] for r in calibration_rows if r["timestep"]==t]) for t in TIMESTEPS}
    clean_cal_by_t={t:np.mean([r["clean_correct"] for r in calibration_rows if r["timestep"]==t]) for t in TIMESTEPS}
    best_fixed=max(TIMESTEPS,key=lambda t:(cal_by_t[t],clean_cal_by_t[t],-t))
    metadata["best_fixed_selected_timestep"] = int(best_fixed)
    atomic_json(output/"metadata.json", metadata)

    for sample_idx,(class_name,data_index,sid) in enumerate(main_samples):
        source_ids.append(sid)
        clean0,label,loaded_sid=data[data_index]
        if sid != loaded_sid: raise AssertionError("Dataset source identity changed")
        adv0=read_pair(pairs,sid,clean0,float(attack["epsilon"]))
        x,y=clean0[None].to(device),adv0[None].to(device)
        candidate_clean=np.empty((REPEATS,len(TIMESTEPS),*x.shape[1:]),dtype=np.float32)
        candidate_adv=np.empty_like(candidate_clean)
        methods_by_rep=[]
        preview=None
        for rep in range(REPEATS):
            clean_candidates,adv_candidates=[],[]
            for timestep in TIMESTEPS:
                seed=seed_for(args.seed,sid,"candidate",rep,timestep)
                co,ao,sec_c,sec_a,clean_clip,adv_clip,nfe=generate_pair(purifier,x,y,timestep,seed,device)
                total_calls_nfe += 2*nfe
                clean_candidates.append(co); adv_candidates.append(ao)
                candidate_clean[rep,timestep//60 if timestep else 0]=co[0].float().cpu().numpy()
                candidate_adv[rep,timestep//60 if timestep else 0]=ao[0].float().cpu().numpy()
                cand=array_metrics(x,y,co,ao)
                candidate_rows.append({"sample_id":sid,"class":class_name,"label":int(label),"replicate":rep,
                    "timestep":timestep,"actual_nfe":nfe,**cand,
                    "clean_correct":int(predict(classifier,co)==label),"adv_correct":int(predict(classifier,ao)==label),
                    "clean_clip_fraction":clean_clip,"adv_clip_fraction":adv_clip,
                    "clean_seconds":sec_c,"adv_seconds":sec_a})
                if timestep in (60,120,180):
                    patch_rows.extend(patch_rows_for(sid,rep,timestep,x,y,co,ao))
            cstack,astack=torch.stack(clean_candidates),torch.stack(adv_candidates)
            if rep==0 and class_name not in {r[0].split("/")[1] for r in example_rows}:
                preview={"x":x[0,0].detach().cpu().numpy(),"y":y[0,0].detach().cpu().numpy(),
                         "c60":cstack[1,0].detach().cpu().numpy(),"c120":cstack[2,0].detach().cpu().numpy(),
                         "c180":cstack[3,0].detach().cpu().numpy(),"a60":astack[1,0].detach().cpu().numpy(),
                         "a120":astack[2,0].detach().cpu().numpy(),"a180":astack[3,0].detach().cpu().numpy()}
            # Two fresh 120 candidates plus the current replicate's existing 120 candidate.
            repeated_clean=[cstack[2]]; repeated_adv=[astack[2]]
            for extra in range(2):
                seed=seed_for(args.seed,sid,"repeat120",rep,extra)
                rc,ra,_,_,_,_,nfe=generate_pair(purifier,x,y,120,seed,device)
                total_calls_nfe += 2*nfe
                repeated_clean.append(rc); repeated_adv.append(ra)
            same_clean=torch.stack(repeated_clean).mean(0)
            same_adv=torch.stack(repeated_adv).mean(0)
            multi_clean=cstack[1:4].mean(0); multi_adv=astack[1:4].mean(0)
            global_adv,local_adv,gidx,local_choices,local_counts,losses,patch_losses=select_oracles(astack,x)
            # Couple clean and adversarial Oracle outputs through the same
            # selected candidate index/map so B remains a paired residual.
            global_clean=cstack[gidx]
            local_clean=apply_local_choices(cstack,local_choices)
            for patch_index,(choice,patch_loss_values) in enumerate(zip(local_choices,patch_losses)):
                oracle_patch_rows.append({"sample_id":sid,"replicate":rep,"row":patch_index//(x.shape[-1]//PATCH),
                    "col":patch_index%(x.shape[-1]//PATCH),"selected_candidate":int(choice),
                    "selected_timestep":int(TIMESTEPS[choice]),"candidate_patch_mse":json.dumps(patch_loss_values)})
            current=[]
            current.append(metrics_row(classifier,x,y,x,y,label,sid=sid,rep=rep,method="baseline_no_defense"))
            for k,t in enumerate(TIMESTEPS):
                name="fixed_"+str(t)
                current.append(metrics_row(classifier,x,y,cstack[k],astack[k],label,sid=sid,rep=rep,method=name,nfe=int(t)))
            current.extend([
                metrics_row(classifier,x,y,same_clean,same_adv,label,sid=sid,rep=rep,method="same120_mean",nfe=360),
                metrics_row(classifier,x,y,multi_clean,multi_adv,label,sid=sid,rep=rep,method="multistrength_mean",nfe=360),
                metrics_row(classifier,x,y,global_clean,global_adv,label,sid=sid,rep=rep,method="global_oracle",nfe=360),
                metrics_row(classifier,x,y,local_clean,local_adv,label,sid=sid,rep=rep,method="local_oracle",nfe=360),
                metrics_row(classifier,x,y,cstack[best_fixed//60],astack[best_fixed//60],label,sid=sid,rep=rep,
                            method="best_fixed",nfe=best_fixed),
            ])
            for row in current:
                if row["method"] in {"global_oracle","local_oracle"}:
                    row["selected_candidate"] = gidx if row["method"]=="global_oracle" else json.dumps(local_counts)
                    row["global_candidate_mse"] = json.dumps(losses)
                else:
                    row["selected_candidate"] = ""
                    row["global_candidate_mse"] = ""
                method_rows.append(row)
            methods_by_rep.append(current)
            if rep==0:
                preview=preview or {}
                preview.update({"fixed120":astack[2,0].detach().cpu().numpy(),
                                "same120":same_adv[0].detach().cpu().numpy(),"multistrength":multi_adv[0].detach().cpu().numpy(),
                                "global_oracle":global_adv[0].detach().cpu().numpy(),"local_oracle":local_adv[0].detach().cpu().numpy()})
        np.savez_compressed(output/"candidates"/(sid.replace("/","__").replace(".png","" )+".npz"),
                            clean=candidate_clean,adv=candidate_adv)
        if preview is not None and len(example_rows)<len(data.classes): example_rows.append((sid,preview))
        with (output/"logs"/"completed_sources.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps({"sample_id":sid,"completed":sample_idx+1,"total":args.samples,
                                     "elapsed_seconds":time.perf_counter()-start_all,"nfe_completed":total_calls_nfe},ensure_ascii=False)+"\n")
        atomic_json(output/"logs"/"progress.json", {"stage":"main_candidates","completed":sample_idx+1,"total":args.samples,
                     "last_sample_id":sid,"elapsed_seconds":time.perf_counter()-start_all,"nfe_completed":total_calls_nfe})
        del x,y
        torch.cuda.empty_cache()
        print(json.dumps({"sample":sample_idx+1,"total":args.samples,"sample_id":sid,
                          "elapsed_seconds":round(time.perf_counter()-start_all,1),"nfe_completed":total_calls_nfe},ensure_ascii=False),flush=True)

    metrics_dir=output/"metrics"
    write_csv(metrics_dir/"per_candidate.csv",candidate_rows)
    write_csv(metrics_dir/"per_patch.csv",patch_rows)
    write_csv(metrics_dir/"per_method.csv",method_rows)
    write_csv(metrics_dir/"calibration.csv",calibration_rows)
    write_csv(metrics_dir/"oracle_patch.csv",oracle_patch_rows)
    summary=summarize(method_rows,candidate_rows,patch_rows,calibration_rows,metadata)
    summary.update({"nfe_total":total_calls_nfe,"wall_seconds":time.perf_counter()-start_all,
                    "nfe_nominal_by_candidate":{str(t):int(math.ceil((t/1000-config["purification"]["sde"]["epsilon"])/config["purification"]["sde"]["dt"])) if t else 0 for t in TIMESTEPS}})
    atomic_json(metrics_dir/"summary.json",summary)
    make_figures(output,method_rows,candidate_rows,example_rows)
    metadata.update(status="completed",finished_at=datetime.now(timezone.utc).isoformat(),summary=summary,
                    output_sha256={name:file_hash(metrics_dir/name) for name in ("per_candidate.csv","per_patch.csv","per_method.csv","calibration.csv","oracle_patch.csv","summary.json")})
    atomic_json(output/"metadata.json",metadata)
    print(f"RECAP_SUMMARY={metrics_dir/'summary.json'}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--samples",type=int,default=96)
    parser.add_argument("--calibration-samples",type=int,default=48)
    parser.add_argument("--seed",type=int,default=20261216)
    parser.add_argument("--classifier",default="E:/edward/models/classifiers/mstar/mstar_resnet18_20261201_173015_best.pt")
    parser.add_argument("--classifier-sha256",default="5a563920cb294a632334848f804affdbdd29161c846bcfd5385be295856a12f3")
    parser.add_argument("--diffpure-checkpoint",default="outputs/diffpure/mstar_soc/resnet18/train_diffusion/2026-11-14/benchmark__s20261114__122559_595ed8c4/checkpoints/best.pt")
    parser.add_argument("--pairs",default="data/derived/diffpure/mstar_soc/bridge_pairs_20261207")
    parser.add_argument("--output",default="outputs/research/recap/e01_e03")
    run(parser.parse_args())
