"""Make one self-contained offline explorer for the three prespecified illustrative chips."""
import base64
import io
import json
from pathlib import Path

from PIL import Image
import torch

import readouts
from readouts import s, obs, DOC

LABELS = {
    "raw": "受扰原图 + 原头",
    "gaussian_plus": "加噪图 + 原头",
    "mlp_gaussian": "加噪图 + MLP",
    "first_plus": "首步图 + 原头",
    "linear": "首步图 + 线性回归",
    "mlp_full": "首步图 + MLP",
    "mlp_within": "首步图 + 同类替换",
    "mlp_center": "首步图 + 类别均值",
    "mlp_shuffle": "首步图 + 全局打乱",
    "pair_full": "正反两次 + MLP",
}


def png(x):
    buf = io.BytesIO()
    Image.fromarray((x[0].clamp(0, 1)*255).round().numpy().astype("uint8")).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")


def prepare():
    ctx = readouts.context()
    dev, fc = ctx["dev"], ctx["fc"]
    labels = ctx["spec"]["classifier"]["classes"]
    y, ids, vectors = dev["y"], dev["ids"], readouts.obtain(ctx)["pgd"]
    pred = {k: fc(v) for (k, seed), v in vectors.items() if seed in (0, 2501) and k in LABELS}
    items = {(r["sample"], r["method"]): r for r in s.read_csv(DOC/"items.csv") if r["route"] == "pgd"}
    overview = {k: int((v.argmax(1) == y).sum()) for k, v in pred.items()}
    for score in s.read_csv(DOC/"by_seed.csv"):
        method = score["method"]
        if score["route"] == "pgd" and method in LABELS and score["seed"] in ("0", "2501"):
            if int(score["hits"]) != overview[method]:
                raise ValueError("Illustrative view had different totals")
    cards = []
    for r in s.read_csv(DOC/"examples.csv"):
        i = ids.index(r["sample"])
        j = i//obs.BATCH*obs.BATCH
        observed = obs.batch(ctx["meta"], j, ids[j:j+obs.BATCH])["pgd"]
        noisy = dev["raw_current"][i]+ctx["field"][i]*ctx["meta"][0]["sigma"]["100"]
        chips = dict(clean=dev["raw"][i], raw=dev["raw_current"][i], noise=noisy,
                     first=observed["plus"]["image"][i-j], minus=observed["minus"]["image"][i-j])
        info = {}
        for name, logits in pred.items():
            line = items[ids[i], name]
            if int(logits[i].argmax()) != int(line["prediction"]):
                raise ValueError("Displayed prediction not in the archive")
            info[name] = dict(logits=[round(t, 6) for t in logits[i].tolist()], rank=int(float(line["rank"])),
                              margin=float(line["margin"]))
        cards.append(dict(name=Path(ids[i]).stem, y=int(y[i]), peers=r["peers"], group=r["group"],
                          views={k: png(v) for k, v in chips.items()}, results=info))
    return dict(cards=cards, labels=labels, methods=LABELS, correct=overview, n=len(y))


@torch.no_grad()
def main():
    html = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    if html.count("__EXPERIMENT_DATA__") != 1:
        raise ValueError("No replacement slot")
    data = json.dumps(prepare(), ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    dest = DOC.parent/"交互实例.html"
    dest.write_text(html.replace("__EXPERIMENT_DATA__", data), encoding="utf-8", newline="\n")
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    main()
