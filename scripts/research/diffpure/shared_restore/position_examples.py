"""Two fixed development inputs, inverse-shifted edits at one scale, and an independent CPU replay."""
from pathlib import Path

from PIL import Image
import torch

import image_examples as examples  # Resolve the shared_restore renderer before study extends sys.path.
import amplitude_eval as amp
from plots import Canvas, INK, TEAL, SUB, GRID, BLUE, AMBER, PURPLE, save
import study as s
import tables
import translation_eval as tr


METHODS = (("low", "原低档", BLUE), ("equivariant", "循环与平移", TEAL), ("both", "再加两项保真", PURPLE))
OFFSETS = tr.OFFSETS["test"]


def rms(z):
    return float((z.double()*255).square().mean().sqrt())


def archive(mode):
    method = tr.tag(mode) if mode != "both" else amp.name(mode)
    folder = (tr.DEST/"val" if mode != "both" else amp.DEST)/method
    done, meta = (s.read(folder/(k+".json")) for k in ("complete", "protocol"))
    items = folder/"items.csv"
    if (s.json_hash(meta) != done["protocol"] or meta["method"] != method
            or s.sha(items) != (done["items"] if mode == "both" else done["hashes"]["items"])):
        raise ValueError("Invalid reference")
    digest = meta["model"]["parameters"]
    data = {(r["sample"], int(r["dy"]), int(r["dx"])): r for r in tables.read_rows(items)
            if r["route"] == "pgd" and r["method"] == method}
    return data, method, digest


@torch.no_grad()
def replay():
    spec = s.setup("cpu")
    torch.set_num_threads(2)
    item = next(k for k in tr.val.groups(tr.val.metadata(), spec, "cpu") if k[0] == 0 and k[1] == "pgd")
    _, _, obs, ids, y, clean, _ = item
    ids, y, clean, x = ids[:2], y[:2], clean[:2], obs["x"][:2]
    classes = spec["classifier"]["classes"]
    net = s.paths.classifier(spec, "cpu").eval()
    def classify(z):
        return [classes[k] for k in net(z).argmax(1).tolist()]
    before, initial = classify(x), classify(clean)
    rows, outputs = [], {}
    for mode, _, _ in METHODS:
        ref, name, digest = archive(mode)
        netfn = tr.network if mode != "both" else amp.network
        model, identity = netfn(spec, mode, "cpu")
        if identity["parameters"] != digest:
            raise ValueError("Changed weights")
        for dy, dx in OFFSETS:
            image, v = model.estimate(x.roll((dy, dx), (-2, -1)), source="self")
            z = image.roll((-dy, -dx), (-2, -1))
            if not (dy or dx):
                original = z
            preds = classify(z)
            if (not torch.isfinite(z).all() or (z-x).abs().max()*255 > 8.001
                    or z.min() < 0 or z.max() > 1):
                raise ValueError("Image outside range")
            for i, sid in enumerate(ids):
                rec = ref[sid, dy, dx]
                target = classes[int(y[i])]
                a, b, d = rms(z[i]-clean[i]), rms(z[i]-x[i]), rms(z[i]-original[i])
                errors = [abs(m-float(rec[key])) for m, key in zip((a, b, d), ("rmse", "displacement", "rms"))]
                label = int(rec["label"])
                if (int(y[i]) != label or preds[i] != classes[int(rec["res"])] or max(errors) > .005):
                    raise ValueError((mode, sid, dy, dx, preds[i], rec["res"], errors))
                record = dict(sample=sid, label=target, method=name, dy=dy, dx=dx, clean=initial[i],
                              input=before[i], image=preds[i], semantic=classes[int(net.backbone.fc(v[i]).argmax())],
                              rmse=a, correction=b, shift_rms=d, gpu_rmse=rec["rmse"], gpu_correction=rec["displacement"],
                              gpu_shift_rms=rec["rms"], largest_metric_difference=max(errors), weights=digest)
                outputs[i, mode, dy, dx] = z[i], record
                rows.append(record)
        del model
    if len(rows) != 24:
        raise ValueError("Incomplete paired examples")
    print("verified CPU replay", len(rows), max(r["largest_metric_difference"] for r in rows))
    tables.write(tr.DEST/"examples.csv", rows)
    return ids, clean, x, outputs


def figure():
    ids, clean, x, outputs = replay()
    c = Canvas("MSTAR SOC     /     开发集固定前两张     ·     R 来源 PGD-10     ·     同一比例显示每个像素的改动",
               "换个位置再恢复，改动还在原来的像素上吗？", (1910, 2112))
    names = ("原片与输入", "原坐标恢复图", "原坐标改动", "平移 (3, −5)", "平移 (16, −16)", "平移 (−29, 21)")
    mids = [192, 664, 935, 1206, 1477, 1748]
    for j, title in enumerate(names):
        c.text((mids[j], 177), title, 23, INK, "mm", True)
    def draw(tile, j, top):
        c.img.paste(tile.resize((224, 224), Image.Resampling.NEAREST), (mids[j]-112, top))
    for i, sid in enumerate(ids):
        y = 208+881*i
        c.d.rounded_rectangle((36, y, 1874, y+862), 16, fill="white", outline=GRID, width=2)
        c.d.line((339, y+20, 339, y+842), fill=GRID, width=2)
        r = outputs[i, "low", 0, 0][1]
        labels = (f'原片   {r["clean"]}', f'输入   {r["input"]}', f'理想改动   {rms(clean[i]-x[i]):.2f}')
        refs = [examples.gray(clean[i]), examples.gray(x[i]), examples.change(clean[i]-x[i])]
        for row, (mode, name, color) in enumerate(METHODS):
            top = y+20+row*282
            draw(refs[row], 0, top)
            c.text((mids[0], top+248), labels[row], 21, SUB, "mm", True)
            c.text((438, top+45), name, 23, color, "mm", True)
            c.text((438, top+98), r["label"], 23, INK, "mm", True)
            c.text((438, top+143), Path(sid).stem, 17, SUB, "mm")
            z, base = outputs[i, mode, 0, 0]
            draw(examples.gray(z), 1, top)
            c.text((mids[1], top+248), f'误差  {base["rmse"]:.2f}', 21, SUB, "mm")
            for j, (dy, dx) in enumerate(OFFSETS, 2):
                out, result = outputs[i, mode, dy, dx]
                draw(examples.change(out-x[i]), j, top)
                val = f'改动 {result["correction"]:.2f}' if j == 2 else f'差 {result["shift_rms"]:.2f}'
                c.text((mids[j], top+248), result["image"]+"   "+val, 20,
                       TEAL if result["image"] == r["label"] else AMBER, "mm", True)
    c.text((48, 1994), "彩色图为恢复减输入。橙色变亮，蓝色变暗，统一在 ±8 级饱和。右三列先循环平移，恢复后逆移，在原坐标下交给 R 读图。", 23, SUB)
    c.text((48, 2047), "误差、改动、差分别相对原片、输入和同一行的未移位输出计算灰度 RMS。绿色表示 R 判对，橙色表示判错。第三行另加变强度与越界惩罚。", 22, SUB)
    save(c, "position_examples")


if __name__ == "__main__":
    figure()
