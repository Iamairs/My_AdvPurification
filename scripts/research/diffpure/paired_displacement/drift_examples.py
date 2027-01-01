"""Show first joint recovery, first gain and first regression in fixed route order."""

from drift_score import load, SEEDS, DOC, torch, drift, atomic_json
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
            group = (ok("wide"), ok("min40"))
            if any(group):
                examples.setdefault(group, (j, key, i, reader, target))
    order = {(True, True): "两种方法都判回", (False, True): "保护后判回", (True, False): "保护后改错"}
    canvas = Image.new("RGB", (1370, 195 + 297 * len(examples)), "#f4f6fa")
    d = ImageDraw.Draw(canvas)

    def label(x, y, t, size=21, ink="#13253d", bold=False):
        d.text((x, y), t, font=font(size, bold), fill=ink, anchor="lm")

    label(34, 43, "保住高亮点，分类也会更好吗？", 34, bold=True)
    label(
        34,
        93,
        "每种情形按固定顺序取首例。图下为来源模型判读及相对原片的 RMSE。权重图越亮，越接近弱修正。",
        21,
    )
    for j, title in enumerate(["干净原片", "受扰输入", "弱修正 H", "全程引导 Y", "保护权重", "联合保护"]):
        label(34 + 220 * j, 147, title, 23, bold=True)
    manifest = []
    for group in order:
        if group not in examples:
            continue
        index, key, i, reader, target = examples[group]
        row = pack[key]["views"]
        v = get(index)
        p = drift.retention(torch.minimum(v["weak"][i], v["wide"][i]))
        y = 183 + 297 * len(manifest)
        manifest.append(dict(id=info["ids"][i], route=key, index=i, truth=target, group=order[group]))
        label(34, y + 9, f"{order[group]}     {key}     {info['ids'][i]}", 21, "#315372", True)
        for j, k in enumerate(("clean", "raw", "weak", "wide", "p", "min40")):
            x = 34 + 220 * j
            im = clean[i] if k == "clean" else p if k == "p" else v[k][i]
            canvas.paste(render(im), (x, y + 34))
            if k == "p":
                label(x, y + 251, f"均值 {float(p.mean()):.3f}", 19)
                continue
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
