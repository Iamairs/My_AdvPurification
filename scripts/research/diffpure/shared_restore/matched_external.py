"""Within-query differences across four external readers at the original and common RMS."""
import hashlib
import json

import numpy as np

import cross_reader as cross
import tables
from plots import Canvas, INK, SUB, GRID, TEAL, AMBER, BLUE, PURPLE, read, save


DEST = tables.DOC/"matched_energy"


def compute():
    def read_json(k):
        return json.loads((DEST/(k+".json")).read_text(encoding="utf-8-sig"))
    info, done = read_json("protocol"), read_json("complete")
    ids, values = cross.resolve(["foundation", *info["groups"]])
    y = np.array([label for _, label in ids])
    weights = tables.paired_weights(y)
    tags, changes = [], []
    for attack in cross.ATTACKS:
        blocks = {}
        for reader in cross.OTHERS:
            route = reader+"8_"+attack
            file = DEST/(route+".csv")
            if hashlib.sha256(file.read_bytes()).hexdigest() != done["hashes"][route]:
                raise ValueError("Invalid matched scores")
            queries, data = tables.collect(file, ("predicted",), metrics=("rms",))
            if ids != queries:
                raise ValueError("Unpaired query list")
            raw = values[route, "raw"]
            damaged = (raw["rmse"] > 0) & (raw[reader] != y) & (values["clean", "raw"][reader] == y)
            for pair, a, b in info["pairs"]:
                lo, hi = [data[route, pair+"_"+p] for p in ("left", "right")]
                np.testing.assert_allclose(lo["rms"], hi["rms"], rtol=0, atol=3e-5)
                blocks[reader, pair, "full"] = (values[route, a][reader] == y, values[route, b][reader] == y, damaged)
                blocks[reader, pair, "matched"] = (lo["predicted"] == y, hi["predicted"] == y, damaged)
        for pair, a, b in info["pairs"]:
            for size in ("full", "matched"):
                left, right, eligible = np.asarray([blocks[r, pair, size] for r in cross.OTHERS]).transpose(1, 0, 2)
                tag = dict(attack=attack, comparison=pair, method=a, baseline=b, scale=size,
                           n=len(y), decisions=left.size, damaged=int(eligible.sum()),
                           correct_a=int(left.sum()), correct_b=int(right.sum()),
                           repaired_a=int((left & eligible).sum()), repaired_b=int((right & eligible).sum()))
                tags.append(tag)
                changes.append((left.mean(0)-right.mean(0))*100)
    output = tables.effects(tags, changes, weights)
    tables.write(DEST/"external.csv", output)


def draw():
    groups = {r["route"]: [] for r in read("matched_energy/fractions")}
    for r in read("matched_energy/fractions"):
        groups[r["route"]].append(float(r["recovered_pct"]))
    names = (("res", "R", BLUE), ("mob", "M", TEAL), ("vit", "ViT", PURPLE),
             ("swin", "Swin", AMBER), ("vgg", "VGG", "#7d9842"))
    values = {(r["route"], r["side"]): r for r in read("matched_energy/overview") if r["comparison"] == "steps"}
    c = Canvas("18    /    固定 PGD-20     ·     8/255     ·     真实方向诊断与同幅对照",
               "沿真实方向修一半仍很难判回，控制改动幅度后一步优势消失", (1800, 1000))
    c.graph(0, "真实误差直线上的纠正率  (%)", "由受扰图向本图原片移动的比例  (%)",
            list(range(0, 101, 10)), [0, 20, 40, 60, 80, 100], [0, 20, 40, 60, 80, 100],
            [(label, color, groups[k+"8_pgd"]) for k, label, color in names],
            "精确走到 50% 时，R 仅救回 6/2389，M 仅 7/2382。", (70, 90))
    c.d.rounded_rectangle((912, 172, 1756, 797), 18, fill="white", outline=GRID, width=2)
    c.text((946, 219), "同一配对模型，一步与四步分别救回多少张？", 27, bold=True)
    c.text((946, 272), "各读者读自身来源，同一张图的两次修正取较小 RMS", 22, SUB)
    for x, label, hue in ((1185, "原始改动", BLUE), (1557, "相同幅度", TEAL)):
        c.text((x, 346), label, 24, hue, "mm", True)
        for dy, text in ((-78, "一步"), (78, "四步")):
            c.text((x+dy, 397), text, 21, SUB, "mm")
    for j, (reader, label, _) in enumerate(names):
        y = 459+64*j
        if not j:
            c.d.rounded_rectangle((933, y-28, 1735, y+28), 8, fill="#ecf7f5")
        c.text((949, y), label, 23, INK, bold=True)
        for x, k, hue in ((1185, "recovered", BLUE), (1557, "matched_recovered", TEAL)):
            for dy, side in ((-78, "left"), (78, "right")):
                c.text((x+dy, y), values[reader+"8_pgd", side][k], 25, hue, "mm", True)
    c.text((46, 860), "纠正限于原片判对、确实有像素变化且受扰后判错的样本。R、M、ViT、Swin、VGG 分母分别为 2389、2382、2192、2172、2341。", 22, SUB)
    c.text((46, 923), "左图只用于观察回到判别边界有多难。右图不使用原片来调整幅度，较大改动仅沿自身方向缩短，空间分布和频带仍可不同。", 22, SUB)
    save(c, "matched")


if __name__ == "__main__":
    compute()
    draw()
