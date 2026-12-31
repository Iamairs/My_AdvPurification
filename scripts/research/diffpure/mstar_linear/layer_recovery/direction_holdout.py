"""Exploratory second-pass correction on a disjoint set, with no fitted parameters."""
import os
from pathlib import Path
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, seed_everything
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import resources, inference
from advpur.research.diffpure.mstar_linear.cross_attack import engine, protocol as p
from advpur.research.diffpure.mstar_linear.layer_recovery import capture as c

from advpur.common.config import resolve_path
from advpur.research.diffpure.mstar_linear import first_geometry as fg, readout, validation
from advpur.research.diffpure.mstar_linear.first_controls import blur
from advpur.research.diffpure.mstar_linear.layer_recovery import direction as m
from direction_score import features, measures

OUT = c.ROOT/"direction"


def candidates(pur, a):
    def denoise(value):
        return fg.estimate(pur.process, pur.noise_model, value, torch.zeros_like(value), 0, 10)
    b = denoise(a)
    second = denoise(b)
    adjusted = (b+(b-second)).clamp(0,1)
    smooth = blur(a,1)
    images = dict(raw=a, zero10=b, twice=second, subtract=adjusted, blur=smooth)
    for tag in ("zero10","subtract","blur"):
        images["unit_"+tag] = m.step(a, images[tag])
    return images


def cohort(bundle):
    archive = bundle["archive"]
    exclude = bundle["prior"].ids+bundle["test"].ids
    ids = p.select(archive.ids,archive.labels,list(map(int,archive.evaluation)),exclude)
    positions = [archive.index[k] for k in ids]
    y = torch.as_tensor(archive.labels[positions],dtype=torch.long)
    if set(ids)&set(exclude) or not torch.equal(y,torch.arange(10).repeat(20)):
        raise ValueError("Bad holdout")
    return resources.Chips(torch.from_numpy(archive.clean[positions]),y,ids,bundle["test"].fingerprint)


@torch.no_grad()
def run(bundle, device, policy):
    start = time.monotonic()
    test = cohort(bundle)
    config = dict(bundle["cfg"])
    path = resolve_path(resources.read_json(inference.RECORDS/"training.json")["stages"]["shared"]["path"])
    if file_hash(path)!=bundle["identity"]["weights"]["shared"]:
        raise ValueError("Unexpected weights")
    config["diffusion"] = dict(config["diffusion"],checkpoint=str(path))
    unet, process, _ = validation.load_diffusion(config, device)
    pur = readout.sampler(unet, process, config, 180).eval().requires_grad_(False)
    train = bundle["train"].fingerprint
    settings = config["classifier"]
    base, info = resources.load_classifier(settings["checkpoint"],device,train["classes"],
                                             expected_data=train,settings=settings)
    assert info["sha256"]==resources.READER
    nets = engine.readers(bundle,base,device)
    def generate(values):
        parts = [candidates(pur, a.to(device)) for a in values.split(p.BATCH)]
        return {k:torch.cat([v[k] for v in parts]) for k in parts[0]}
    clean = {k:features(nets, img, device) for k,img in generate(test.clean).items()}
    truth = test.labels.to(device)[:,None]
    rows, inputs = [], {}
    for attack in (p.ATTACKS[0],"cw"):
        for key in (p.READERS[0],p.READERS[-1]):
            a, _, identity = p.fetch(bundle["archive"],test,key,attack,bundle["identity"]["readers"][key])
            inputs[key+"/"+attack] = identity
            samples = generate(a)
            raw = features(nets,samples["raw"],device)
            source = p.READERS.index(key)
            clean_ok = clean["raw"]["pred"]==truth
            need = clean_ok & (raw["pred"]!=truth)
            other = [i for i in range(4) if i!=source]
            orig = measures(raw["pixel"],clean["raw"]["pixel"])
            for name, image in samples.items():
                now = raw if name=="raw" else features(nets,image,device)
                out = now["pred"]==truth
                ok = out[:,source]
                paired = need[:,source]&ok
                change = measures(image,clean["raw"]["pixel"])
                better = change["rmse"]<orig["rmse"]
                good = better.clone()
                for k in ("ssim","bright_iou","edge_cos"):
                    good &= change[k]>orig[k]
                item = dict(source=key,attack=attack,method=name,n=len(a),
                            clean=int((clean[name]["pred"]==truth)[:,source].sum()),
                            spoiled=int((clean_ok & (clean[name]["pred"]!=truth))[:,source].sum()),
                            correct=int(ok.sum()),eligible=int(need[:,source].sum()),recovered=int(paired.sum()),
                            rmse=float(change["rmse"].mean()),better=int(better.sum()),joint=int((paired&better).sum()),
                            joint4=int((paired&good).sum()),others_n=int(need[:,other].sum()),
                            others_fixed=int((need&out)[:,other].sum()))
                for space in ("pixel","L1","L2","L3","L4",key):
                    tag = "source" if space==key else space
                    stats = m.paired(clean["raw"][space],raw[space],now[space],clean[name][space])
                    valid = stats["valid"]
                    item[tag+"_n"] = int(valid.sum())
                    item[tag+"_cos"] = float(stats["cos"][valid].mean()) if valid.any() else ""
                    item[tag+"_closer"] = int(stats["closer"][valid].sum())
                rows.append(item)
            print(key,attack,round(time.monotonic()-start,1),flush=True)
    p.SAVE(OUT/"holdout.csv",rows)
    atomic_json(OUT/"holdout.json",dict(ids=test.ids,groups=inputs,policy=policy,weights=file_hash(path),
                protocol=file_hash(p.TABLES/"protocol.json"),code=engine.code(__file__,m.__file__,features.__code__.co_filename),
                seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one available GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        run(p.load(cfg), torch.device("cuda:0"), dict(**policy, attention="math"))
