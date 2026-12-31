"""Fixed extrapolations, without fitting a scale, evaluated on old and disjoint IDs."""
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
from advpur.research.diffpure.mstar_linear import readout, validation
from direction_score import load_images, TEMP
from direction_holdout import cohort


@torch.no_grad()
def run(bundle, device, policy):
    start = time.monotonic()
    train = bundle["train"].fingerprint
    cfg = dict(bundle["cfg"])
    settings = cfg["classifier"]
    base, info = resources.load_classifier(settings["checkpoint"],device,train["classes"],expected_data=train,settings=settings)
    assert info["sha256"]==resources.READER
    nets = engine.readers(bundle,base,device)
    path = resolve_path(resources.read_json(inference.RECORDS/"training.json")["stages"]["shared"]["path"])
    assert file_hash(path)==bundle["identity"]["weights"]["shared"]
    cfg["diffusion"] = dict(cfg["diffusion"],checkpoint=str(path))
    unet, process, _ = validation.load_diffusion(cfg, device)
    pur = readout.sampler(unet, process, cfg, 180).eval().requires_grad_(False)
    meta = resources.read_json(TEMP/"done.json")["identity"]
    assert meta["policy"]==policy and meta["protocol"]==file_hash(p.TABLES/"protocol.json")
    def score(key, imgs):
        def logits(image):
            return torch.cat([engine.descriptor(nets[key],key,b.to(device))[1].cpu() for b in image.split(p.BATCH)])
        a, y = imgs["raw"], imgs["ddim20"]
        first, final = logits(a), logits(y)
        out = dict(raw=first, final=final)
        for t in (.25,.5,1.):
            out["feature_"+str(t)] = final+t*(final-first)
        out["pixel_0.5"] = logits((y+.5*(y-a)).clamp(0,1))
        out["late_0.5"] = final+.5*(final-logits(imgs["ddim01"]))
        return {k:v.argmax(1) for k,v in out.items()}
    rows, archive = [], {}
    for tag in ("main","holdout"):
        data = bundle["test"] if tag=="main" else cohort(bundle)
        z = p.field(data.clean,p.SECOND_SEED,device)
        def generate(key):
            if tag=="main":
                return load_images(key,meta)
            if key=="clean":
                a = data.clean
            else:
                source, attack = key.split("/")
                a,_,_ = p.fetch(bundle["archive"],data,source,attack,bundle["identity"]["readers"][source])
            batches = [c.trajectory(pur,a[s].to(device),z[s].to(device),"ddim",180) for s in p.batches(a)]
            return dict(raw=a, **{stage:torch.cat([b[stage].cpu() for b in batches]) for stage in ("ddim01","ddim20")})
        normal = generate("clean")
        clean = {key:score(key,normal) for key in nets}
        for group in bundle["identity"]["groups"]:
            key,attack = group.split("/")
            if tag=="holdout" and (key not in (p.READERS[0],p.READERS[-1]) or attack not in (p.ATTACKS[0],"cw")):
                continue
            pred = score(key,generate(group))
            for case, vals in (("clean",clean[key]),(attack,pred)):
                archive[tag+"/"+key+"/"+case] = {k:"".join(map(str,v.tolist())) for k,v in vals.items()}
            y = data.labels
            eligible = (clean[key]["raw"]==y)&(pred["raw"]!=y)
            for method,v in pred.items():
                good = v==y
                ok = clean[key][method]==y
                rows.append(dict(split=tag,source=key,attack=attack,method=method,n=len(y),clean=int(ok.sum()),
                                 spoiled=int((~ok&(clean[key]["raw"]==y)).sum()),correct=int(good.sum()),
                                 eligible=int(eligible.sum()),recovered=int((eligible&good).sum()),
                                 gained=int((good&(pred["final"]!=y)).sum()),lost=int((~good&(pred["final"]==y)).sum())))
            print(tag,group,round(time.monotonic()-start,1),flush=True)
    p.SAVE(c.ROOT/"direction/extend.csv",rows)
    atomic_json(c.ROOT/"direction/extend.json",dict(main=p.TEST_SEED,holdout=p.SECOND_SEED,pred=archive,
                seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one available GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        run(p.load(cfg), torch.device("cuda:0"), dict(**policy, attention="math"))
