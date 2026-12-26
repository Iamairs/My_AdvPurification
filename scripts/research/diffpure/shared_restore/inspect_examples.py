"""Build a self-contained, image-only demonstration using archived grayscale outputs and model scores."""
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np

import image_examples as examples
import cross_reader as cross
import frozen
import study as s
import tables


FOLDER = cross.DEST/"primary"
TITLES = {"fix": "纠错且五项改善", "cross": "外部模型纠错", "fidelity": "改善仍判错",
          "recognition": "判对未全改善", "clean_loss": "干净图误改", "missed": "内部正确，ViT 仍错"}
ROUTES = {"res8_pgd": "ResNet · PGD-20", "res8_autoattack": "ResNet · AutoAttack",
          "mob8_pgd": "MobileNet · PGD-20", "vit8_pgd": "ViT · PGD-20", "clean": "干净输入"}
METHODS = {"integrated": ("正反高档", "pair", "同一编码器看正、负噪声版本，平均两个语义向量，引导原图的一次低档解码。"),
           "swap_self": ("低档自反馈", "low", "直接从原图的低档瓶颈读出语义。只需一次编码和一次解码。"),
           "swap_single": ("单向高档", "single", "省略负噪声版本，正噪声版本的预测引导一次低档解码。"),
           "swap_off": ("关闭反馈", "", "保留这套训练好的权重，解码器收不到语义提示。此项仅用于检查依赖性。"),
           "recognition": ("分尺度放大", "pair", "与主方案同一权重。放大低频和细节修正，保持总改动上限。"),
           "pixel": ("纯图像训练", "", "相同主干只用配对图像和噪声损失训练。未使用语义向量。"),
           "pair": ("正反 DDIM", "", "对照使用旧版共享扩散先验和外部 ResNet 引导，20 步 DDIM 后执行末端校正。")}


def png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")


def direct(rt):
    root = s.DOC/"direct"/"primary"/"selected"
    data = {}
    with (root/(rt+".csv")).open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            data.setdefault(record["sample"], {})[record["source"]] = int(record["prediction"])
    return data


def pick(ids, scores):
    choices = tables.read_rows(FOLDER/"example_selection.csv")
    rt = "vit8_pgd"
    semantic = direct(rt)
    labels = np.array([label for sid, label in ids])
    correct = np.array([semantic[sid]["pair"] == y for sid, y in ids])
    x, z = (scores[rt, name] for name in ("raw", "integrated"))
    mask = correct & (scores["clean", "raw"]["vit"] == labels) & (x["vit"] != labels) & (z["vit"] != labels)
    index = examples.representative(mask, z["rmse"])
    choices.append(dict(sample=ids[index][0], route=rt, criterion="missed", count=int(mask.sum())))
    return choices


def one(choice, ids, scores, meta, labels):
    rt, sid = choice["route"], choice["sample"]
    i = next(idx for idx, (name, y) in enumerate(ids) if name == sid)
    j = i//s.BS*s.BS
    images = {}
    for entry in meta.values():
        stored = frozen.batch(entry, rt, j)
        if stored["ids"][i-j] != sid:
            raise ValueError("Unpaired image")
        images.update({k: v[i-j] for k, v in stored["pixels"].items() if k in METHODS or k == "raw"})
    original = frozen.batch(meta["foundation"], "clean", j)
    if original["ids"][i-j] != sid:
        raise ValueError("Wrong clean reference")
    images["clean"] = original["pixels"]["raw"][i-j]
    truth = images["clean"]
    x = images["raw"]
    semantic = direct(rt)[sid]
    records = {}
    for method, image in images.items():
        row = scores["clean", "raw"] if method == "clean" else scores[rt, method]
        metrics = [float(row[k][i]) for k in ("rmse", "ssim", "stable_rmse", "dark_rmse", "contrast_rmse")]
        if abs(metrics[0]-float((image-truth).double().square().mean().sqrt())*255) > .0001:
            raise ValueError("Image and score discrepancy")
        pred = [labels[int(row[k][i])] for k in cross.NAMES]
        head = METHODS[method][1] if method in METHODS else ""
        records[method] = dict(metrics=metrics, label=pred, gray=png(examples.gray(image)),
                               decision=labels[semantic[head]] if head else "",
                               rms=float((image-x).double().square().mean().sqrt()*255),
                               change=png(examples.change(image-x)) if method in METHODS else "")
    if set(records) != set(METHODS) | {"clean", "raw"}:
        raise ValueError("Incomplete example")
    return dict(title=TITLES[choice["criterion"]], route=ROUTES[rt], sample=Path(sid).stem, n=int(choice["count"]),
                truth=labels[ids[i][1]], target=0 if rt=="clean" else list(cross.NAMES).index(rt.split("8_")[0]),
                desired=png(examples.change(truth-x)), records=records)


def main():
    s.setup("cpu")
    groups = ["foundation", "selected", "reconstruct"]
    ids, scores = cross.resolve(groups)
    meta = {g: frozen.metadata(g) for g in groups}
    labels = s.read(s.DOC/"shared_test.json")["classes"]
    data = [one(v, ids, scores, meta, labels) for v in pick(ids, scores)]
    template = Path(__file__).with_name("examples_template.html").read_text(encoding="utf-8")
    page = template.replace("__METHODS__", json.dumps(METHODS, ensure_ascii=False))
    page = page.replace("__CASES__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    out = s.DOC.parent/"示例对照.html"
    out.write_text(page, encoding="utf-8", newline="\n")
    print(len(data), len(METHODS), out, out.stat().st_size)


if __name__ == "__main__":
    main()
