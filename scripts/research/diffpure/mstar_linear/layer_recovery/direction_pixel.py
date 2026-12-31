"""Score actual extrapolated images and all four readers; test low-noise and blur directions."""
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

from advpur.research.diffpure.mstar_linear.layer_recovery.direction import step
from direction_score import load_images, TEMP, measures
from direction_views import views, validation, readout, resolve_path
from direction_holdout import cohort


def expand(views):
    a, y = views["raw"], views["ddim20"]
    result = dict(raw=a, final=y, half=(y+.5*(y-a)).clamp(0,1))
    for name in ("ddim20","zero10","blur","noise"):
        result[name+"_3"] = step(y, y+(views[name]-a), rms=3)
    result["opposite_3"] = step(y, a, rms=3)
    result["random_3"] = step(y, y+p.field(a, p.ALT_SEED, a.device).to(a.device), rms=3)
    return result


@torch.no_grad()
def run(bundle,device,policy):
    start = time.monotonic()
    meta = resources.read_json(TEMP/"done.json")["identity"]
    assert meta["policy"]==policy and meta["protocol"]==file_hash(p.TABLES/"protocol.json")
    train = bundle["train"].fingerprint
    settings = bundle["cfg"]["classifier"]
    base,info = resources.load_classifier(settings["checkpoint"],device,train["classes"],expected_data=train,settings=settings)
    assert info["sha256"]==resources.READER
    nets = engine.readers(bundle,base,device)
    separate = "--fresh" in sys.argv
    data = bundle["test"]
    if separate:
        old = cohort(bundle)
        archive = bundle["archive"]
        exclude = bundle["prior"].ids+data.ids+old.ids
        ids = p.select(archive.ids,archive.labels,list(map(int,archive.evaluation)),exclude)
        idx = [archive.index[k] for k in ids]
        data = resources.Chips(torch.from_numpy(archive.clean[idx]),torch.as_tensor(archive.labels[idx],dtype=torch.long),
                               ids,data.fingerprint)
        assert not set(ids)&set(exclude) and torch.equal(data.labels,torch.arange(10).repeat(20))
        cfg = dict(bundle["cfg"])
        path = resolve_path(resources.read_json(inference.RECORDS/"training.json")["stages"]["shared"]["path"])
        assert file_hash(path)==meta["weights"]
        cfg["diffusion"] = dict(cfg["diffusion"],checkpoint=str(path))
        unet, proc, _ = validation.load_diffusion(cfg, device)
        pur = readout.sampler(unet, proc, cfg, 180).eval().requires_grad_(False)
        z, other_z = [p.field(data.clean,seed,device) for seed in (20270101,20270201)]
    def generate(key):
        if not separate:
            return load_images(key,meta)
        if key=="clean":
            a = data.clean
        else:
            source,attack = key.split("/")
            a,_,_ = p.fetch(archive,data,source,attack,bundle["identity"]["readers"][source])
        batches = [views(pur,a[s].to(device),z[s].to(device),other_z[s].to(device)) for s in p.batches(a)]
        return {k:torch.cat([b[k].cpu() for b in batches]) for k in ("raw","ddim20","blur","noise","zero10")}
    y = data.labels[:,None]
    def pred(img):
        return torch.stack([torch.cat([net(t.to(device)).argmax(1).cpu() for t in img.split(32)])
                            for net in nets.values()],1)==y
    clean = {k:pred(v) for k,v in expand(generate("clean")).items()}
    x = data.clean.to(device)
    table = []
    for key in bundle["identity"]["groups"]:
        source,attack = key.split("/")
        if separate and (source not in (p.READERS[0],p.READERS[-1]) or attack not in (p.ATTACKS[0],"cw")):
            continue
        i = p.READERS.index(source)
        other = [j for j in range(4) if j!=i]
        imgs = expand(generate(key))
        for method,img in imgs.items():
            hit = pred(img)
            if method=="raw":
                need = clean["raw"] & ~hit
            q = measures(img.to(device),x)
            if method=="final":
                previous = q
            if method=="raw":
                continue
            both = need[:,other]&need[:,i,None]
            table.append(dict(source=source,attack=attack,method=method,n=len(img),correct=int(hit[:,i].sum()),
                              clean=int(clean[method][:,i].sum()),others_n=int(need[:,other].sum()),
                              others_fixed=int((hit&need)[:,other].sum()),both_n=int(both.sum()),
                              both_fixed=int((both&hit[:,other]&hit[:,i,None]).sum()),
                              closer_than_final=int((q["rmse"]<previous["rmse"]).sum()),
                              **{k:float(v.mean()) for k,v in q.items()}))
        print(key,round(time.monotonic()-start,1),flush=True)
    stem = "fresh" if separate else "pixel"
    p.SAVE(c.ROOT/"direction"/(stem+".csv"),table)
    atomic_json(c.ROOT/"direction"/(stem+".json"),dict(ids=data.ids,protocol=meta["protocol"],
                model=meta["weights"],seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                code=engine.code(__file__,views.__code__.co_filename,step.__code__.co_filename)))
    print(round(time.monotonic()-start,1),"s",torch.cuda.max_memory_allocated()//2**20,"MiB")


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one available GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        run(p.load(cfg), torch.device("cuda:0"), dict(**policy, attention="math"))
