"""Generate only unlabeled views, staged locally for direction diagnostics."""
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

from advpur.research.diffpure.mstar_linear import first_geometry as fg, readout, validation
from advpur.research.diffpure.mstar_linear.first_controls import blur
from advpur.common.config import resolve_path


def views(pur, a, z, other):
    out = c.trajectory(pur, a, z, "ddim", 180)
    out.update(raw=a, blur=blur(a, 1), noise=(a+fg.sigma(pur.process, 100)*z).clamp(0, 1))
    def pred(level, actual, field=z):
        return fg.estimate(pur.process, pur.noise_model, a, field, actual, level)
    out["strong"] = pred(180, 100)
    out["q140"] = pred(180, 140)
    out["repeat"] = pred(180, 180, other)
    for level in (10, 30, 80):
        out[f"zero{level}"] = pred(level, 0)
    for level in (30, 100):
        out[f"single{level}"] = pred(level, level)
        out[f"pair{level}"] = .5*(out[f"single{level}"]+pred(level, level, -z))
    return out


@torch.no_grad()
def run(bundle, device, policy):
    start = time.monotonic()
    settings = dict(bundle["cfg"])
    checkpoint = resolve_path(resources.read_json(inference.RECORDS/"training.json")["stages"]["shared"]["path"])
    assert file_hash(checkpoint) == bundle["identity"]["weights"]["shared"]
    settings["diffusion"] = dict(settings["diffusion"], checkpoint=str(checkpoint))
    net, process, _ = validation.load_diffusion(settings, device)
    pur = readout.sampler(net, process, settings, 180).eval().requires_grad_(False)
    root = ROOT/"tmp/direction_v1"
    data = bundle["test"]
    z, other = (p.field(data.clean, seed, device) for seed in (p.TEST_SEED, p.SECOND_SEED))
    identity = dict(protocol=file_hash(p.TABLES/"protocol.json"), weights=file_hash(checkpoint),
                    fields=resources.tensor_digest([z, other]), policy=policy, device=torch.cuda.get_device_name(),
                    code=engine.code(__file__, c.__file__, fg.estimate.__code__.co_filename, fg.__file__, readout.__file__,
                                     blur.__code__.co_filename, p.__file__), torch=str(torch.__version__))
    print(identity, data.clean.shape, flush=True)
    for key in ["clean", *bundle["identity"]["groups"]]:
        path = root/(key.replace("/", "_")+".pt")
        meta = dict(identity, key=key)
        if path.is_file():
            p.cached(path, meta)
            continue
        images = data.clean if key=="clean" else p.examples(bundle, *key.split("/"))[0]
        rows = [views(pur, images[s].to(device), z[s].to(device), other[s].to(device)) for s in p.batches(images)]
        result = {name: torch.cat([row[name] for row in rows]).cpu() for name in rows[0]}
        if any(not v.isfinite().all() or v.min()<0 or v.max()>1 for v in result.values()):
            raise ValueError("Bad image range")
        p.stamped_save(path, result, meta)
        print(key, round(time.monotonic()-start, 1), "s", torch.cuda.max_memory_allocated()//2**20, "MiB", flush=True)
    atomic_json(root/"done.json",dict(identity=identity, seconds=time.monotonic()-start,
                                      peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one available GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        run(p.load(cfg), torch.device("cuda:0"), dict(**policy, attention="math"))
