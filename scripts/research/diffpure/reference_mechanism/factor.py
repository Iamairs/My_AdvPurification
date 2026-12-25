"""Factor the denoiser's nominal time, input corruption, and final noise subtraction."""
import math
import sys
import time

import torch

from common import DOC, OUT, begin, cat, fetch, gpu_memory, json_hash, load, metric, paths, read, reg, ro, save, sha, tr, valid, write_rows
from sweep import BS, cohort
from advpur.research.diffpure.reference_mechanism import ablation

# q=100 throughout the factorial; the matched 180/180 case supplies calibration statistics only.
CASES = ("100_100", "100_180", "180_100", "180_180", "calibrated", "standard")
ROOT = OUT/"factor"


def latent(pur, x, eps, actual, level):
    process = pur.process
    aq = float(process.alphas_cumprod[actual-1])
    at = float(process.alphas_cumprod[level-1])
    ratio = math.sqrt(at/aq*(1-aq)/(1-at))
    t = torch.full((len(x),), level-1, dtype=torch.long, device=x.device)
    state = process.q_sample(2*x-1, t, noise=eps*ratio)
    result = process.p_mean_variance(pur.noise_model, state, t, clip_denoised=False)
    return (result["pred_xstart"]+1)*.5


def scaled(original, noise, q, e, r, estimated, alpha):
    """Reuse the actual noise prediction, changing only the coefficient that multiplies it."""
    if e == r:
        return estimated
    std = lambda k: .5*math.sqrt((1-alpha[k])/alpha[k])
    unscaled = original+std(q)*noise
    return unscaled+(estimated-unscaled)*(std(r)/std(e))


def pack(pur, x, eps, alpha, stats, validate):
    z = {}
    for e in (100, 180):
        raw = latent(pur, x, eps, 100, e)
        for r in (100, 180):
            z[f"{e}_{r}"] = scaled(x, eps, 100, e, r, raw, alpha)
        if validate:
            expected = ablation.estimate(pur.process, pur.noise_model, x, eps, 100, e)
            torch.testing.assert_close(raw.clamp(0, 1), expected, atol=0, rtol=0)
            a = alpha[e]
            t = torch.full((len(x),), e-1, dtype=torch.long, device=x.device)
            injection = math.sqrt(a/alpha[100]*(1-alpha[100])/(1-a))
            state = pur.process.q_sample(2*x-1, t, noise=eps*injection)
            predicted = pur.noise_model(state, t)[:, :1]
            for r in (100, 180):
                check = x+.5*math.sqrt((1-alpha[100])/alpha[100])*eps-.5*math.sqrt((1-alpha[r])/alpha[r])*predicted
                torch.testing.assert_close(z[f"{e}_{r}"], check, rtol=0, atol=3e-6)
    z["standard"] = latent(pur, x, eps, 180, 180)
    if stats is not None:
        mu, sigma, ref_mu, ref_sigma = stats
        z["calibrated"] = (z["180_180"].clamp(0, 1)-mu)*(ref_sigma/sigma)+ref_mu
    return z


def calibrate(pur, group, device):
    # All constants from the training set. Fit once before scoring or extracting the test set.
    _, y, inputs, eps = group
    moments = {k: [] for k in (100, 180)}
    for j in range(0, len(y), BS):
        sl = slice(j, j+BS)
        for q in moments:
            img = latent(pur, inputs["clean"][sl].to(device), eps[sl].to(device), q, 180).clamp(0, 1)
            moments[q].append(img.cpu())
    def numbers(parts):
        images = torch.cat(parts)
        return float(images.double().mean()), float(images.double().std(unbiased=False))
    return list(numbers(moments[100])+numbers(moments[180]))


def extract(group, device, model, pur, alpha, calib):
    ids, y, inputs, eps = group
    outputs = {}
    for rt, images in inputs.items():
        fields = {k: [] for k in CASES}
        for j in range(0, len(y), BS):
            sl = slice(j, j+BS)
            x, noise = images[sl].to(device), eps[sl].to(device)
            z = pack(pur, x, noise, alpha, calib, j == 0)
            for name in CASES:
                value = z[name]
                image = value.clamp(0, 1)
                feat = tr.responses(model, image)[0]
                if not torch.isfinite(feat).all():
                    raise ValueError(f"Bad feature {name}")
                fields[name].append(dict(stats=feat.cpu(), mean=image.mean((1, 2, 3)).cpu(),
                                         std=image.std((1, 2, 3), unbiased=False).cpu(),
                                         clipped=((value < 0) | (value > 1)).float().mean((1, 2, 3)).cpu(),
                                         rmse=((image.cpu()-inputs["clean"][sl]).flatten(1).square().mean(1).sqrt()*255)))
        outputs[rt] = {k: cat(v) for k, v in fields.items()}
    return dict(ids=ids, y=y, fields=outputs)


@torch.no_grad()
def main(device):
    spec = begin(device)
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    fc = paths.classifier(spec, "cpu").backbone.fc
    alpha = {k: float(pur.process.alphas_cumprod[k-1]) for k in (100, 180)}
    train = fetch(spec, "train", "clean")
    start = time.monotonic()
    group = cohort(spec, "train", device)
    meta = dict(source=json_hash(spec), train=json_hash(train["ids"]), device=device, torch=str(torch.__version__),
                script=sha(__file__), code=sha(ablation.__file__), cases=list(CASES), batch=BS, q=100)
    config = DOC/"factor.json"
    if config.exists():
        calib = read(config)["calibration"]
    else:
        calib = calibrate(pur, group, device)
    meta.update(calibration=calib)
    paths.write_once(config, meta)
    trace, items = [], []
    for split in ("train", "val", "test"):
        if split != "train":
            group = cohort(spec, split, device)
        path, key = ROOT/f"{split}.pt", [json_hash(meta), split]
        if not valid(path, key):
            save(path, extract(group, device, net, pur, alpha, calib), key)
        data = load(path, key)
        assert data["ids"] == group[0]
        if split == "train":
            training = data["fields"]["clean"]
            assert data["ids"] == train["ids"]
            continue
        for name in CASES:
            head = ro.SemanticReference(reg.select(training[name]["stats"]), train["deep"][:, 0])
            clean = head(reg.select(data["fields"]["clean"][name]["stats"]))
            for rt, group_data in data["fields"].items():
                result = group_data[name]
                value = head(reg.select(result["stats"]))
                row = dict(split=split, route=rt, variant=name, **metric(fc, value, data["y"]),
                           drift=float((value-clean).square().mean()),
                           **{k: float(v.mean()) for k, v in result.items() if k != "stats"})
                trace.append(row)
                for sid, y, pred in zip(data["ids"], data["y"].tolist(), fc(value).argmax(1).tolist()):
                    items.append(dict(split=split, route=rt, variant=name, sample=sid, label=y, prediction=pred))
        print(split, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
    write_rows(DOC/"factor.csv", trace)
    write_rows(DOC/"factor_items.csv", items)


if __name__ == "__main__":
    main(sys.argv[1])
