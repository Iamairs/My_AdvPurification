"""Plot paired accuracy and changes in image space from the checked summary."""
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from schedule_report import DEST, read

LABELS = {
    "A1": "DDIM 20 步", "A2": "DDIM 40 步", "A3": "DDIM 80 步",
    "A4": "DDIM 180 步", "A5": "DDPM 180 步", "A6": "VP-SDE 120 步",
    "A7": "VP-SDE 180 步", "B0": "无引导", "B1": "终点后更新 4 次",
    "B2": "最后 4 步", "B3": "后 10 步", "B4": "全 20 步等分",
    "B5": "全程递增", "B6": "递增 × 跨层余量",
}
COLORS = ("#2b7286", "#4459af", "#c86126")
INK = "#14334b"


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc", size)


def main():
    data = {(r["method"], r["route"]): r for r in read(DEST/"summary.csv")}
    canvas = Image.new("RGB", (1780, 1000), "#f5f7fb")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, value, size=23, fill=INK, anchor="lm", bold=False):
        draw.text((x, y), value, fill=fill, font=font(size, bold), anchor=anchor)

    label(52, 60, "扩散采样与首步语义引导", 40, bold=True)
    label(52, 119, "MSTAR SOC    /    每类 10 张    /    同一批 100 张图和相同初始噪声    /    固定 ResNet-18 攻击输入", 24)
    for col, title in enumerate(("采样器与步数", "引导介入时机")):
        x = 40+col*866
        draw.rounded_rectangle((x, 176, x+834, 891), radius=22, fill="white")
        label(x+28, 224, title, 30, bold=True)
        label(x+28, 272, ("DDIM 与 DDPM 从 180 档开始，VP-SDE 起点同所列步数",
                         "均在 DDIM 180 档、20 步下使用同一首步参考")[col], 21, "#54687a")
        for i, name in enumerate(("干净", "PGD-20", "AA")):
            label(x+363+i*118, 338, name, 22, COLORS[i], "mm", True)
        label(x+749, 338, ("耗时 / 秒", "改动 RMS")[col], 21, "#54687a", "mm")
        runtime = {r["method"]: float(r["seconds"]) for r in read(DEST/"runtime.csv")}
        for i, key in enumerate(list(LABELS)[col*7:(col+1)*7]):
            y = 399+71*i
            if i == 0:
                draw.rounded_rectangle((x+14, y-31, x+820, y+31), radius=10, fill="#ecf1f7")
            label(x+27, y, key, 20, "#62768a", "lm", True)
            label(x+83, y, LABELS[key], 23)
            for k, route in enumerate(("clean", "pgd", "aa")):
                n = int(data[key, route]["correct"])
                start = x+313+118*k
                draw.rounded_rectangle((start, y+16, start+100, y+22), radius=3, fill="#e1e7f0")
                draw.rounded_rectangle((start, y+16, start+n, y+22), radius=3, fill=COLORS[k])
                label(start+50, y-7, str(n), 25, COLORS[k], "mm", True)
            value = f"{runtime[key]:.1f}" if not col else f"{float(data[key, 'pgd']['rms_vs_A1']):.3f}"
            label(x+749, y, value, 23, "#54687a", "mm")
    label(52, 941, "三列为正确张数（每列满分 100）。耗时为三路合计。改动 RMS 为 PGD 图相对无引导终点的平均逐图灰度变化。", 22, "#54687a")
    canvas.save(DEST/"schedule.png")


if __name__ == "__main__":
    main()
