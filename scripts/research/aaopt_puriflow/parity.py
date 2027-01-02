"""Numerically compare pinned external implementations without vendoring their sources."""
from __future__ import annotations

import argparse
import ast
import hashlib
import random
from types import SimpleNamespace
import zipfile
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from advpur.common.artifacts import atomic_json
from advpur.common.config import ROOT, resolve_path
from advpur.research.aaopt import pairs, train, network, sampler
from advpur.research.puriflow import super_resolution as sr
from advpur.research.puriflow.sampler import ScoreOptO
from advpur.research.aaopt_puriflow import transfer

FILES = {
    "unet_model.py": "d80c3b4a217da8b24bbe3c837d966893272a0b45fd5ac8c0980ac188bd5d1ba1",
    "ddim_sampler.py": "0db70a9cba8ce906cf6b8f729542f8177b21724dd8cf6cd5ede3ac127b4f1748",
    "defense.py": "aafebe997432f71ed824fc6d21bb88510dab489abcfa99cd28db68db66702ce7",
    "src/model/mdsr.py": "9a4677a58826589755dcccf20ca8e3827b8fb0ec9dc1d824bc364cf8435edb49",
    "src/model/common.py": "1ff419312cd2793a006d409ba5de5c920aac587c9810cae2bb6ba62d3d99090c",
    "score/defense.py": "0fe10d5c3fec89d9d8b659cb8ff215dccc9766ca4a2a169e7fa727831317a795",
}


def source(path, commit, file, select=None, *, extra=None, cpu=False):
    with zipfile.ZipFile(path) as archive:
        if archive.comment.decode() != commit:
            raise ValueError(f"Unexpected commit for {path}")
        suffix = "/" + file.removeprefix("score/")
        data, = [archive.read(f) for f in archive.namelist() if f.endswith(suffix)]
        if hashlib.sha256(data).hexdigest() != FILES[file]:
            raise ValueError(f"Unexpected source for {file}")
    code = data.decode()
    if cpu and file == "defense.py":
        # The public sampler initializes its two scalar moments on CUDA.
        assert code.count("torch.tensor(0.0).cuda()") >= 2
        code = code.replace("torch.tensor(0.0).cuda()", "torch.tensor(0.0)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(code)
    if select:
        tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in select]
        if {n.name for n in tree.body} != set(select):
            raise ValueError(file)
    env = dict(torch=torch, nn=nn, np=np, F=F, random=random, **(extra or {}))
    exec(compile(tree, file, "exec"), env)
    return SimpleNamespace(**env)


def compare(x, other, atol=1e-6):
    torch.testing.assert_close(x, other, rtol=0, atol=atol)
    return float((x.detach()-other.detach()).abs().max())


class Toy(nn.Module):
    def forward(self, x, t, labels=None):
        return x/(1+t) + .01*torch.sin(x)


def parity(folder, device, trained=False):
    config, spec = pairs.plan(), sr.settings()
    ac = (folder/"aacode.zip", config["upstream"])
    mc = (folder/"edrepo.zip", spec["mdsr"]["commit"])
    sc = (folder/"score.zip", spec["iosd"]["commit"])
    published = source(*ac, "defense.py", ["adam_step", "sampler_opt_aaopt"], cpu=device.type == "cpu")
    dd = source(*ac, "ddim_sampler.py", ["exists", "default", "extract_into_tensor", "DDIMSampler"])
    official = source(*ac, "unet_model.py")
    common = source(*mc, "src/model/common.py")
    mdsr = source(*mc, "src/model/mdsr.py", ["MDSR"], extra={"common": common, "url": {"r80f64": spec["mdsr"]["url"]}})
    so = source(*sc, "score/defense.py", ["ImageModel", "sampler_opt_x0"])
    ref = mdsr.MDSR(SimpleNamespace(n_resblocks=80, n_feats=64, rgb_range=255, n_colors=3,
                                    scale=[2, 3, 4])).eval().to(device)
    ref.load_state_dict(torch.load(resolve_path(spec["mdsr"]["checkpoint"]), weights_only=True, map_location="cpu"))
    model = sr.load_mdsr(device)
    torch.manual_seed(7)
    out = dict(commits=[ac[1], mc[1], sc[1]], device=device.type, trained=trained, files=FILES,
               torch=str(torch.__version__), fp32=True)
    if trained:
        from advpur.research.mimicdiffusion import edm, resources
        from advpur.research.aaopt_puriflow.optimization import AdditiveVP
        primary, out["edm"] = edm.load(device)
        for ds in ("cifar10", "mstar"):
            study = resources.load(ds, device)
            x = study.images[resources.ROUTES[1]][:8].to(device)
            if ds == "mstar":
                native, _, out["sar_prior"] = resources.prior(ds, device)
                primary = AdditiveVP(native).to(device)
            pert, meta = train.load_best(ds, device)
            out[ds] = check(device, x, pert, primary, model, ref, so, published, dd, official)
            out[ds].update(sha256=meta["sha256"], step=meta["step"], ids=study.ids[:8])
    else:
        x = torch.rand(8, 3, 32, 32, device=device)
        pert = network.perturbation_unet(3, 32).eval().to(device)
        # Activate zero-initialized branches; all-zero responses would hide topology errors.
        with torch.no_grad():
            for p in pert.parameters():
                if p.ndim > 1 and p.abs().max() == 0:
                    p.normal_(0, .008)
        out["synthetic"] = check(device, x, pert, Toy(), model, ref, so, published, dd, official)
    return out


def check(device, x, pert, primary, model, ref, so, published, dd, official):
    x = x.contiguous()
    w = official.UNetModel(in_channels=x.size(1), out_channels=x.size(1), model_channels=64,
                           num_res_blocks=2, channel_mult=(1, 2, 2, 2), num_heads=4,
                           attention_resolutions=(16,), dropout=.1).eval().requires_grad_(False).to(device)
    w.load_state_dict(pert.state_dict(), strict=True)
    ref_sampler = dd.DDIMSampler(w, device, 50)
    results = {}
    with torch.no_grad():
        rgb = x.expand(-1, 3, -1, -1) if x.size(1) == 1 else x
        sr_image = ref(rgb*255)/255
        results["sr_2x"] = compare(model(rgb), sr_image)
        pooled = F.avg_pool2d(sr_image, 2)
        if x.size(1) == 1:
            pooled = pooled.mean(1, keepdim=True)
        results["sr_init"] = compare(sr.resize(x, model), pooled.clamp(0, 1))
        times = torch.tensor([0, 5, 90, 150, 268, 349, 500, 999], device=device)
        noise = torch.randn_like(x)
        delta = (x-.5)*.1
        z = ref_sampler.q_sample(delta, times, noise)
        results["ddpm"] = compare(z, network.corrupt(delta, times, noise, network.schedule(device)), 0)
        results["unet"] = compare(w(z, times), pert(z, times))
    args = SimpleNamespace(purify_iter=20, lr=.1, seq_t=0, diff_reversed=1, sdiff_cons=.25, use_full_steps=False)
    seed = 41
    random.seed(seed)
    torch.manual_seed(seed)
    class Ref(nn.Module):
        def forward(self, z, t, labels):
            return primary(z, t)
    original = published.sampler_opt_aaopt(2*x-1, Ref(), w, ref_sampler, .25, 1, args)
    desired = (original.detach()+1)/2
    with torch.no_grad():
        actual = sampler.AAOpt(primary, pert).to(device)(x, seed=seed, raw=True)
    results["aaopt20"] = compare(actual, desired, 3e-5)
    results["aaopt_sha256"] = pairs.sar.tensor_digest([actual])
    results["aaopt_ref_sha256"] = pairs.sar.tensor_digest([desired])
    cfg = transfer.spec()["aaopt"]
    args.seq_t, args.lr, args.sdiff_cons = 1, cfg["lr"], cfg["weight"]
    torch.manual_seed(seed)
    trial = published.sampler_opt_aaopt(2*x-1, Ref(), w, ref_sampler, cfg["t_max"], 1, args)
    with torch.no_grad():
        other = sampler.AAOpt(primary, pert, sampler.Recipe(**cfg)).to(device)(x, seed=seed, raw=True)
    results["aaopt_fixed20"] = compare(other, (trial.detach()+1)/2, 3e-5)
    results["aaopt_fixed_sha256"] = pairs.sar.tensor_digest([other])
    results["aaopt_fixed_ref_sha256"] = pairs.sar.tensor_digest([(trial.detach()+1)/2])
    args.purify_iter, args.lr = 5, .1
    random.seed(seed)
    torch.manual_seed(seed)
    score_ref = so.sampler_opt_x0(2*pooled.clamp(0, 1)-1, Ref(), .5, 1, args)
    with torch.no_grad():
        actual = ScoreOptO(primary)(pooled.clamp(0, 1), seed=seed)
    results["scoreopt5"] = compare(actual, ((score_ref+1)/2).clamp(0, 1), 2e-4)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", default="tmp/aaopt_puriflow")
    p.add_argument("--trained", action="store_true")
    args = p.parse_args()
    dev = pairs.rgb.only_device() if args.trained else torch.device("cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    output = parity(resolve_path(args.folder), dev, args.trained)
    print(output)
    atomic_json(ROOT / "docs/research/aaopt_puriflow" / ("parity.json" if args.trained else "unit_parity.json"), output)
