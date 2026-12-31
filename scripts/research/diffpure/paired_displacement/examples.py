"""Show the first matched success and first reversal, never handpick by appearance."""

from score import ds, load, variants, torch, FIXED
from summarize import read, DOC
from PIL import Image, ImageFont, ImageDraw
import os, json


def render(x):
    y = (x.detach().cpu().clamp(0, 1) * 255).round().byte()
    im = Image.fromarray(y[0].numpy() if y.size(0) == 1 else y.permute(1, 2, 0).numpy())
    return im.convert("RGB").resize((192, 192), Image.Resampling.NEAREST)


def font(sz, b=False):
    return ImageFont.truetype(
        os.environ.get(
            "PD_FONT_BOLD" if b else "PD_FONT",
            "C:/Windows/Fonts/msyhbd.ttc" if b else "C:/Windows/Fonts/msyh.ttc",
        ),
        sz,
    )


def draw():
    canvas = Image.new("RGB", (1370, 1400), "#f4f6fa")
    d = ImageDraw.Draw(canvas)

    def label(x, y, t, size=21, ink="#13253d", bold=False):
        d.text((x, y), t, font=font(size, bold), fill=ink, anchor="lm")

    label(34, 45, "同一输入，不同扩散位移", 35, bold=True)
    label(
        34,
        94,
        "各取首个单路错而独立双路对、单路对而独立双路错的样本。下方为分类结果和相对原图的 RMSE。",
        21,
    )
    keys = ("clean", "raw", "base", "positive", "ours", "ind_fixed")
    for j, title in enumerate(
        ["干净原图", "受扰输入", "单路末图", "单路正 3", "正负场补偿", "独立场补偿"]
    ):
        label(34 + 220 * j, 147, title, 24, bold=True)
    manifest = []
    for group, (case, level) in enumerate([("mstar2", 180), ("held", 70)]):
        info, get = load(case, level)
        _, pack = read(DOC / "results" / f"{case}_{level}.json.gz")
        clean = get(0)["x"]
        for flip in range(2):

            def find():
                for index, key in enumerate(info["routes"][1:], 1):
                    reader = key.split("/")[0] if "/" in key else "resnet18"
                    for i, y in enumerate(info["labels"]):

                        def right(k, v):
                            return pack[k]["views"][v]["pred"][reader][i] == y

                        if (
                            right("clean", "raw")
                            and not right(key, "raw")
                            and right(key, "base") == bool(flip)
                            and right(key, "ind_fixed") != bool(flip)
                        ):
                            return index, key, reader, i, y
                raise RuntimeError("No reversal available")

            index, key, reader, i, y = find()
            v, _ = variants({k: a[i : i + 1] for k, a in get(index).items()}, info["sigma"], FIXED[level])
            top = 181 + (2 * group + flip) * 295
            manifest.append(
                dict(case=case, route=key, id=info["ids"][i], index=i, truth=y, reader=reader)
            )
            kind = "单路判对，双路改错" if flip else "单路判错，双路判回"
            domain = "MSTAR" if not group else "CIFAR-10"
            label(34, top + 9, f"{domain}    {key}    ·    #{i+1}     {kind}", 21, "#315372", True)
            for j, name in enumerate(keys):
                left = 34 + 220 * j
                x = clean[i] if not j else v[name][0]
                canvas.paste(render(x), (left, top + 35))
                row = pack[key]["views"][name] if j else pack["clean"]["views"]["raw"]
                ok = row["pred"][reader][i] == y
                val = row["rmse"][i]
                label(
                    left,
                    top + 252,
                    ("正确" if ok else "错误") + f"    {val:.2f}",
                    21,
                    "#087361" if ok else "#af3b22",
                    True,
                )
    label(
        34,
        1364,
        "整幅图按 [0,1] 显示，仅为查看做最近邻放大。评分使用浮点图，所选样本不代表总体比例。",
        19,
    )
    canvas.save(DOC / "examples.png")
    (DOC / "examples.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    draw()
