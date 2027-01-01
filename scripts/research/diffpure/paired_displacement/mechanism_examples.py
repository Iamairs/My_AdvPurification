"""Show first joint recovery, first gain and first regression in fixed route order."""

from mechanism_score import load, SEEDS, DOC, torch, c, atomic_json
from examples import render, font, Image, ImageDraw
from summarize import read


def draw():
    seed = SEEDS[0]
    info, get = load(seed, "cpu")
    _, pack = read(DOC / f"{seed}.json.gz")
    clean = get(0)["raw"]
    examples = {}
    for j, key in enumerate(info["routes"][1:7], 1):
        reader = key.split("/")[0]
        rows = pack[key]["views"]
        for i, target in enumerate(info["labels"]):

            def ok(m):
                return rows[m]["pred"][reader][i] == target

            if pack["clean"]["views"]["raw"]["pred"][reader][i] != target or ok("raw"):
                continue
            group = (ok("wide"), ok("candidate"))
            if any(group):
                examples.setdefault(group, (j, key, i, reader, target))
    order = {(True, True): "两种方法都判回", (False, True): "重建后判回", (True, False): "重建后改错"}
    canvas = Image.new("RGB", (1370, 195 + 297 * len(examples)), "#f4f6fa")
    d = ImageDraw.Draw(canvas)

    def label(x, y, t, size=21, ink="#13253d", bold=False):
        d.text((x, y), t, font=font(size, bold), fill=ink, anchor="lm")

    label(34, 43, "从首步到末图，哪些纹理保留下来了？", 34, bold=True)
    label(
        34,
        93,
        "每种情形按固定顺序取首例。图下为来源模型判读及相对原片的 RMSE。图像均按原始幅度显示。",
        21,
    )
    for j, title in enumerate(
        ["干净原片", "受扰输入", "正向引导", "正负首步均值", "正负末图均值", "首步纹理重建"]
    ):
        label(34 + 220 * j, 147, title, 23, bold=True)
    manifest = []
    for group in order:
        if group not in examples:
            continue
        index, key, i, reader, target = examples[group]
        row = pack[key]["views"]
        v = c.views(get(index), info["schedule"][2])
        y = 183 + 297 * len(manifest)
        manifest.append(dict(id=info["ids"][i], route=key, index=i, truth=target, group=order[group]))
        label(34, y + 9, f"{order[group]}     {key}     {info['ids'][i]}", 21, "#315372", True)
        for j, k in enumerate(("clean", "raw", "wide", "first_only", "mean", "candidate")):
            x = 34 + 220 * j
            im = clean[i] if k == "clean" else v[k][i]
            canvas.paste(render(im), (x, y + 34))
            val = pack["clean"]["views"]["raw"] if k == "clean" else row[k]
            ok = val["pred"][reader][i] == target
            label(
                x,
                y + 251,
                ("判对" if ok else "判错") + f"    {val['rmse'][i]:.2f}",
                20,
                "#027260" if ok else "#ac332c",
                True,
            )
    canvas.save(DOC / "examples.png")
    atomic_json(DOC / "examples.json", manifest)


if __name__ == "__main__":
    torch.set_num_threads(3)
    draw()
