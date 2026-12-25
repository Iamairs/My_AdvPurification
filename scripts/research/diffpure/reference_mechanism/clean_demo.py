"""Train or use the fixed 100/180 readout with only clean SOC data and the two frozen checkpoints."""
import argparse
import json

import numpy as np
from PIL import Image
import torch

from common import OUT, json_hash, load, paths, read, reg, save, tr
import embedding as study
from advpur.common.config import resolve_path
from advpur.common.data.mstar import MstarDataset
from advpur.common.models.classifier import load_classifier
from advpur.common.models.diffusion import DiffusionPurifier, load_diffusion
from advpur.research.diffpure.reference_mechanism import ablation, conditioned

CONFIG = resolve_path("configs/research/diffpure/reference_mechanism/mstar.json")
DEFAULT = OUT/"demo/clean_mlp.pt"


def networks(config, classifier_path, device, diffusion_path=None):
    if diffusion_path:
        config = {**config, "diffusion": {**config["diffusion"], "checkpoint": str(resolve_path(diffusion_path))}}
    frozen, info = load_classifier(str(resolve_path(classifier_path)), device, config["classes"])
    if info["sha256"] != config["resources"]["classifier_sha256"]:
        raise ValueError("Choose the pinned 20261201_173015 ResNet-18 checkpoint")
    model, process, info = load_diffusion(config, device)
    if info["sha256"] != config["resources"]["diffusion_sha256"] or not config["diffusion"]["use_ema"]:
        raise ValueError("Expected the pinned native EMA checkpoint")
    pur = DiffusionPurifier(model, process, config["diffusion"]["model"], config["purification"])
    return frozen.eval().requires_grad_(False), pur.eval().requires_grad_(False)


@torch.no_grad()
def clean_features(config, root, net, pur, device):
    ds = MstarDataset(root or config["dataset"], "train")
    if (ds.manifest_sha256 != config["resources"]["manifest_sha256"] or
            ds.content_sha256 != config["train_sha256"] or ds.classes != config["classes"]):
        raise ValueError("Unexpected MSTAR SOC train split")
    ref = config["reference"]
    inputs, depth = [], []
    for j in range(0, len(ds), 48):
        x = torch.stack([ds[i][0] for i in range(j, min(j+48, len(ds)))])
        # Match the original batch sizes for the clean GAP and the one-step observation separately.
        depth.append(tr.responses(net, x.to(device))[1].cpu())
        noise = torch.randn(x.shape, device=device,
                            generator=torch.Generator(device=device).manual_seed(ref["train_noise_seed"]+j))
        for images, eps in zip(x.split(12), noise.split(12)):
            batch = images.to(device)
            z = ablation.estimate(pur.process, pur.noise_model, batch, eps, ref["actual"], ref["condition"])
            inputs.append(reg.flat(tr.responses(net, z)[0], ref["layers"]).cpu())
    return torch.cat(inputs), torch.cat(depth)


def fit(config, x, target):
    ref = config["reference"]
    center = target.mean(0)
    scale = (target-center).square().mean().sqrt()
    features = study.emb.standardize(x, x)
    # The plain regression loss uses only features and target. No auxiliary teacher or clean context.
    model, _ = study.train(features, features, (target-center)/scale, ref["seed"], "mlp")
    return conditioned.OrdinaryReadout(model.encoder, model.head, x.mean(0), x.std(0, unbiased=False),
                                       center, scale, ref["layers"]).eval().requires_grad_(False)


def restore(config, output):
    state = load(output, json_hash(config))
    model = study.emb.Regression(len(state["mean"]))
    reader = conditioned.OrdinaryReadout(model.encoder, model.head, state["mean"], state["scale"],
                                         state["output_center"], state["output_scale"],
                                         config["reference"]["layers"])
    reader.load_state_dict(state, strict=True)
    return reader.eval().requires_grad_(False)


def image_tensor(path):
    with Image.open(resolve_path(path)) as im:
        if im.mode != "L" or im.size != (128, 128):
            raise ValueError("Expected a single-channel 8-bit 128 x 128 MSTAR intensity image")
        return torch.from_numpy(np.array(im, dtype=np.float32)/255.)[None, None]


@torch.no_grad()
def predict(predictor, x, seed, draw, names, destination):
    rng = torch.Generator(device=x.device).manual_seed(seed)
    noise = torch.randn(x.shape, device=x.device, generator=rng)
    direct = predictor(x, noise)
    if draw == "pair":
        direct = (direct+predictor(x, -noise))*.5
    output = dict(seed=seed, observation=draw, prediction=names[int(direct.argmax(1).item())])
    if destination:
        if draw != "single":
            raise ValueError("Image guidance is registered for the single first observation")
        z = predictor.purify(x, noise, "B3")
        output["image_prediction_float"] = names[int(predictor.classifier(z).argmax(1).item())]
        path = resolve_path(destination)
        if path.suffix.lower() != ".png" or path.exists():
            raise ValueError("Choose a new PNG output path")
        path.parent.mkdir(parents=True, exist_ok=True)
        pix = (z[0, 0].cpu()*255).round().numpy().astype(np.uint8)
        Image.fromarray(pix).save(path)
        # A visual 8-bit copy can change the decision. Report both explicitly.
        quantized = image_tensor(path).to(x.device)
        output.update(png=str(path), image_prediction_png=names[int(predictor.classifier(quantized).argmax(1).item())])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--classifier", required=True)
    parser.add_argument("--diffusion", help="Override the original native diffusion checkpoint location")
    parser.add_argument("--dataset", help="Directory containing the conversion manifest, needed only to fit")
    parser.add_argument("--reader", default=str(DEFAULT))
    parser.add_argument("--train", action="store_true", help="Fit only from the clean training set")
    parser.add_argument("--input", help="A 128 x 128 8-bit grayscale SOC PNG")
    parser.add_argument("--seed", type=int, default=772)
    parser.add_argument("--draw", choices=("single", "pair"), default="single")
    parser.add_argument("--save-image", help="Additionally run B3 and save an 8-bit visualization as a new PNG")
    args = parser.parse_args()
    if not (args.train or args.input) or (args.save_image and (not args.input or args.draw != "single")):
        parser.error("Choose --train or --input. --save-image requires --input and --draw single.")
    output = resolve_path(args.reader)
    if output.suffix != ".pt" or (args.train and (output.exists() or output.with_suffix(".json").exists())):
        parser.error("Choose a .pt reader path. Use a new path when fitting.")
    paths.init(args.device, .1)
    cfg = read(CONFIG)
    net, pur = networks(cfg, args.classifier, args.device, args.diffusion)
    if args.train:
        x, y = clean_features(cfg, args.dataset, net, pur, args.device)
        torch.set_num_threads(5)
        reader = fit(cfg, x, y)
        save(output, reader.state_dict(), json_hash(cfg))
        print("saved", len(y), output, flush=True)
    head = restore(cfg, output).to(args.device)
    ref = cfg["reference"]
    if args.input:
        predictor = conditioned.FirstObservation(pur, net, head, ref["actual"], ref["condition"]).eval()
        image = image_tensor(args.input).to(args.device)
        print(json.dumps(predict(predictor, image, args.seed, args.draw, cfg["classes"], args.save_image),
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
