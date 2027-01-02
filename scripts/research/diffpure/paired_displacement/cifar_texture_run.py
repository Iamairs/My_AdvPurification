"""Replay a small fixed CIFAR-10 cohort. Never create attacks or fit models here."""

import time, gzip, json
from observe import (
    ds,
    torch,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    atomic_json,
)
from advpur.research.diffpure.paired_displacement import cifar_texture as rgb, mechanism as m
from summarize import read

DOC = ds.DOC / "cifar_texture"
CASES = {
    "main": (100, 101010, True),
    "repeat": (100, 106010, True),
    "plain": (100, 101010, False),
    "level120": (120, 101010, True),
    "level70": (70, 101010, True),
}
BATCH = 100


def examples(views, base, y, rows):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=16)
    keys = ["clean", "raw", "single", "mean", "variance", "adaptive", "middle"]
    names = ["Clean", "Input", "Single", "Mean", "Variance", "Adaptive", "Mid texture"]
    canvas = Image.new("RGB", (7 * 145 + 16, 10 * 163 + 48), "#edf2f7")
    draw = ImageDraw.Draw(canvas)
    for j, key in enumerate(keys):
        left = 16 + j * 145
        draw.text((left, 10), names[j], font=font, fill="#183553")
        for i in range(10):
            image = base[i] if j == 0 else views[key][i]
            arr = (image.detach().cpu().permute(1, 2, 0) * 255).round().byte().numpy()
            top = 40 + i * 163
            canvas.paste(Image.fromarray(arr).resize((128, 128), Image.Resampling.NEAREST), (left, top))
            if j:
                item = rows[key]
                correct = item["pred"][i] == int(y[i])
                detail = ("OK" if correct else "ERR") + f"  {item['rmse'][i]:.2f}"
                color = "#116554" if correct else "#9a2c2a"
            else:
                detail = f"class {int(y[i])}"
                color = "#183553"
            draw.text((left, top + 131), detail, font=font, fill=color)
    canvas.save(DOC / "examples.png")


@torch.no_grad()
def run(device):
    cfg, make, net, meta = ds.prepare("cifar10", device)
    part, data, inputs = ds.take_cifar(cfg, net, device, 0)
    old, previous = read(ds.DOC / "results/cifar10_100.json.gz")
    assert meta == old["network"] and inputs == old["inputs"] and part.ids == old["ids"]
    assert part.labels.tolist() == old["labels"] and len(set(part.digests)) == 200
    assert list(data) == ["clean", *ds.cp.PRIMARY]
    images = {k: ds.resources.tensor_digest([x]) for k, x in data.items()}
    if images != old["images"]:
        raise ValueError("Input cache changed")
    print("verified images, reader, labels and diffusion model", flush=True)
    for case, (level, seed, guided) in CASES.items():
        pur = make(level)
        z = ds.mp.field(part.clean, seed, device)
        info = dict(
            case=case,
            level=level,
            seed=seed,
            guided=guided,
            schedule=rgb.grid(pur),
            batch=BATCH,
            ids=part.ids,
            labels=part.labels.tolist(),
            network=meta,
            inputs=inputs,
            routes=list(data),
            field=ds.resources.tensor_digest([z]),
            images=images,
        )
        results = {}
        for key, x in data.items():
            start = time.monotonic()
            chunks = [
                rgb.paths(pur, a.to(device), b.to(device), guided)
                for a, b in zip(x.split(BATCH), z.split(BATCH), strict=True)
            ]
            v = dict(raw=x.to(device), **rgb.combine(*(torch.cat(xs) for xs in zip(*chunks))))
            if key == "clean":
                base = v
            rows = {}
            for name, b in v.items():
                if not (b.min() >= 0 and b.max() <= 1):
                    raise ValueError(name)
                row = ds.quality("cifar10", b, base["raw"])
                row["local_std"] = 255 * m.moments(b)[1].sqrt().flatten(1).mean(1)
                row["response"] = 255 * (b - base[name]).square().flatten(1).mean(1).sqrt()
                row["pred"] = torch.cat([net(a).argmax(1) for a in b.split(BATCH)])
                rows[name] = {k: t.tolist() for k, t in row.items()}
            if case == "plain":
                for a, b in [("single", "base"), ("mean", "mean")]:
                    prev = previous[key]["views"][b]
                    assert rows[a]["pred"] == prev["pred"]["resnet18"]
                    torch.testing.assert_close(
                        torch.tensor(rows[a]["rmse"]), torch.tensor(prev["rmse"]), rtol=0, atol=1.0e-5
                    )
            if case == "main" and key == ds.cp.PRIMARY[0]:
                examples(v, base["raw"], part.labels, rows)
            results[key] = dict(views=rows)
            print(
                case,
                key,
                {k: sum(a == b for a, b in zip(info["labels"], row["pred"])) for k, row in rows.items()},
                round(time.monotonic() - start, 1),
                flush=True,
            )
        atomic_json(DOC / f"{case}.json", info)
        content = json.dumps(results, separators=(",", ":"), allow_nan=False).encode("utf-8")
        (DOC / f"{case}.json.gz").write_bytes(gzip.compress(content, mtime=0))


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(101010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(ds.cp.only_device())
