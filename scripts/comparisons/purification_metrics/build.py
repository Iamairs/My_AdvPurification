"""Build the single comparison table from pinned project records (Python 3.10+)."""

import csv
import json
from collections import Counter
from pathlib import Path

import archive
import legacy
import linear
import local_models
import readout
import texture
from records import CIFAR, COUNTS, FIELDS, FLOATS, LINEAR, OLD, OUT, PERCENT, RN, TRI

HERE = Path(__file__).resolve().parent
HEAD = {**FIELDS, "view": "快捷筛选"}
FAST = {
    "三批主场": "CIFAR-10 · 600 张原图 × 2 种固定 PGD，共 1,200 次判读。含已用于选型的样本，未做三批无引导。",
    "开关引导": "CIFAR-10 · 1001–1200，200 张 × 2 种 PGD，主随机场 301010。开关只改变反向过程中的低噪残差引导。",
    "三轮改进": "CIFAR-10 · 1401–1600，200 张 × 2 种 PGD。① 响应校正与补纹理，② 局部亮度与对比度，③ 分开校正亮度和色差。",
    "经典扩散与 MLP": "CIFAR-10 · 历史 200 张 × 3 攻击 × 2 场。特征分类不输出净化图，底图消融使用相同的 100 档语义参考。",
    "线性版跨攻击": "MSTAR 线性版 · 同 200 张 × 三来源模型 × 3 攻击。各自来源的冻结分类器读取净化图。",
    "线性版双路": "MSTAR 线性版 · 留出 200 张 × 3 攻击。ResNet-18 读图。与双尺度回波、跨攻击用不同批次。",
    "线性版引导时机": "MSTAR 线性版 · 第八批 200 张，ResNet-18 和 ViT-Tiny 作为攻击来源并读图，3 攻击。干净列合计四个分类器。",
    "线性版双尺度": "MSTAR 线性版 · 200 张 × 四来源模型 × 3 攻击，8/255。包含 80 张历史重叠样本。",
    "公开方法复核": "两个数据集各自有未处理输入和 DiffPure 对照。每套 200 张 × 3 攻击，按数据版本与对照组分开比较。",
    "旧版代表方案": "MSTAR 旧版 · SOC 全量历史记录。分组的读图方式、训练版本与攻击条件有差异。",
    "整链小样本": "MSTAR 旧版 · 30 张或 100 张。固定输入与针对各个防御链的白盒评估分列。请核对攻击条件。",
}
TRIPLE = ("variance", "adaptive", "middle")
BASE = ["raw", "single", "mean", "anchor"]
A1 = ["raw", "single", "negative", "mean", "anchor", "core"] + [v + s for v in TRIPLE for s in ("", "_new")]
A2 = (
    BASE
    + ["anchor_sharp"]
    + [v + s for v in TRIPLE for s in ("", "_new", "_fix", "_plain", "_plain_sharp", "_own")]
)
A4 = BASE + ["core"] + [v + s for v in TRIPLE for s in ("", "_new", "_fix", "_split", "_plain_sharp")]


def section(r):
    block = r["block"][:2]
    first, m = r["key"].split(" / ")[0], r["key"].split(" / ")[-1]
    if block in ("A1", "A2", "A4") and r["reader"] == RN:
        if block == "A1" and first in ("new", "unguided") and m in A1:
            return "开关引导", A1.index(m)
        if block == "A2" and first == "primary" and m in A2:
            return "三批主场", A2.index(m)
        if block == "A4" and first == "colour" and m in A4:
            return "三轮改进", A4.index(m)
    if (
        block == "B1"
        and r["key"]
        in (
            "0 / raw",
            "100 / ddim",
            "100 / first",
            "100 / sde",
            "100 / single",
            "100 / target",
            "100 / guided",
            "100 / inside",
            "100 / sde_guided",
            "20 / ref100",
            "0 / direct",
        )
    ) or (block == "B2" and first == "20" and m in ("first", "first_guided", "blur_guided", "noise_guided")):
        return "经典扩散与 MLP", 0
    if block == "C2" and r["reader"] == "3 个来源模型" and r["attacks"] == TRI and m == "original":
        return "线性版跨攻击", 0
    if block == "C8" and r["reader"] == RN and r["ids"] == 200:
        return "线性版双路", 0
    if block == "D2" and r["key"].startswith("185010 / source / ") and r["ids"] == 200:
        return "线性版引导时机", 0
    if (
        block == "C9"
        and first == "8"
        and r["reader"] == "4 个来源模型"
        and r["key"].split(" / ")[1]
        in (
            "input",
            "native",
            "B",
            "S",
            "ddim20",
            "guided",
            "variance",
            "shrink",
            "Q",
            "bounded",
            "constant",
            "dynamic3",
            "mse",
        )
    ):
        return "线性版双尺度", 0
    if (
        block == "E1" and first in ("input", "diffpure", "public", "calibrated", "vp_window", "edm_public")
    ) or (
        block == "E2"
        and first in ("input", "ddpm", "agdm", "multi_late", "joint", "diffpure_120", "diffpure_70")
    ):
        return "公开方法复核", 0
    if (
        block in ("F1", "F3", "F4", "F5", "G1")
        or (block == "G6" and "SOC" in r["cohort"])
        or (block == "G3" and r["method"] in ("DDIM", "五档传输", "显式残差", "零参照，直接扣 q"))
        or (block == "H0" and r["reader"] == RN)
    ):
        return "旧版代表方案", 0
    if block[0] == "I":
        return "整链小样本", 0
    return "其他记录", 0


def collect():
    if not __debug__:
        raise RuntimeError("复核依赖断言，请关闭 Python -O")
    rows = []
    for source in (texture, readout, linear, local_models, archive, legacy):
        for r in source.rows():
            tag, rank = section(r)
            rows.append(
                ((list(FAST).index(tag) if tag in FAST else len(FAST), rank, r["block"]), {**r, "view": tag})
            )
    data = [r for _, r in sorted(rows, key=lambda x: x[0])]
    assert all(list(r) == list(HEAD) for r in data)
    assert len({(r["url"], r["key"]) for r in data}) == len(data)
    identifiers = ("block", "ds", "method", "reader", "guide", "output", "attacks", "cohort", "kind")
    assert len({tuple(r[k] for k in identifiers) for r in data}) == len(data)
    for r in data:
        if r["output"] == "特征分类":
            assert all(r[k] is None for k in ("joint", "strict", "rmse", "ssim", "edge", "iou"))
        if r["miss"] is not None:
            assert r["initial"] is not None
            assert r["clean_ok"] >= r["initial"] - r["miss"]
        if r["adv"] is not None:
            assert r["n"] > 0
        if r["joint"] is not None:
            assert r["eligible"] is not None
        if r["rmse"] is not None:
            assert 0 <= r["rmse"] <= 255, r
        for k in ("ssim", "edge", "iou"):
            if r[k] is not None:
                assert -1.00001 <= r[k] <= 1.00001, r
    return data


def write_csv(rows):
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(HEAD.values())
        for r in rows:
            out.writerow([round(r[k], 8) if k in FLOATS and r[k] is not None else r[k] for k in HEAD])


def write_html(rows):
    urls = list(dict.fromkeys(r["url"] for r in rows))
    ids = {url: i for i, url in enumerate(urls)}
    data = {
        "columns": HEAD,
        "percent": sorted(PERCENT),
        "floats": sorted(FLOATS),
        "views": FAST,
        "urls": urls,
        "data": [[ids[r[k]] if k == "url" else r[k] for k in HEAD] for r in rows],
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (HERE / "table.html").read_text(encoding="utf-8")
    assert template.count("/*DATA*/") == 1
    (OUT / "metrics.html").write_text(template.replace("/*DATA*/", payload), encoding="utf-8", newline="\n")


def write_excel(rows):
    import datetime
    import io
    import re
    from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

    from openpyxl import Workbook
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.page import PageMargins

    wb = Workbook()
    stamp = datetime.datetime(2027, 1, 3)
    wb.properties.created = stamp
    wb.properties.creator = "My_AdvPurification"
    wb.properties.title = "对抗净化方案 · 指标汇总"
    ws = wb.active
    ws.title = "方案指标"
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.sheet_properties.tabColor = "13796D"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_title_rows = "1:4"
    ws.print_area = f"A1:L{len(rows) + 4}"
    ws.page_margins = PageMargins(left=0.28, right=0.28, top=0.5, bottom=0.45, header=0.2, footer=0.2)
    ws.oddFooter.right.text = "&P / &N"
    ws.oddFooter.left.text = "My_AdvPurification   ·   2027-01-03"
    cols = list(HEAD)
    cols.remove("view")
    cols.insert(10, "view")
    widths = dict(
        block=24,
        method=43,
        guide=25,
        reader=25,
        output=20,
        ds=24,
        kind=22,
        cohort=30,
        attacks=34,
        view=23,
        ce=18,
        margin=21,
        pgd=15,
        fgsm=15,
        aa=17,
        ten=15,
        rand=15,
        edge=15,
        iou=15,
        note=75,
        key=50,
        url=17,
    )
    for i, k in enumerate(cols, 1):
        ws.column_dimensions[get_column_letter(i)].width = widths.get(k, 15)
    ws.freeze_panes = "C5"
    ws.auto_filter.ref = "A4:" + get_column_letter(len(cols)) + str(len(rows) + 4)
    fills = {}
    fonts = {}
    alignments = {}

    def style(cell, bg, fg="193648", bold=False, align="left", size=10, link=False, wrap=False):
        if bg not in fills:
            fills[bg] = PatternFill("solid", fgColor=bg)
        cell.fill = fills[bg]
        f = fg, bold, size, link
        if f not in fonts:
            fonts[f] = Font(
                name="Microsoft YaHei", size=size, bold=bold, color=fg, underline="single" if link else None
            )
        cell.font = fonts[f]
        a = align, wrap
        if a not in alignments:
            alignments[a] = Alignment(
                horizontal=align,
                vertical="center",
                indent=0 if align == "center" else 1,
                wrap_text=wrap,
                shrink_to_fit=not wrap,
            )
        cell.alignment = alignments[a]

    intro = [
        (
            "对抗净化方案  /  分类与图像恢复",
            f"2027.01.03     ·     {len(rows):,} 条条件记录     ·     CIFAR-10   /   MSTAR 线性版   /   MSTAR 旧版",
        ),
        (
            "先筛选 K 列「快捷筛选」",
            "首组为 CIFAR-10 三批主场。筛选「开关引导」看同一批正负轨迹。横向滚动可查分攻击结果和原始记录。",
        ),
        (
            "空白为未报告或不适用",
            "联合成功 = 原片判对、受扰后错、处理后判回且 RMSE 下降。RMSE 用 0–255 单位。请仅在同批、同读者、同攻击下比较。",
        ),
    ]
    for j, (left, right) in enumerate(intro, 1):
        ws.row_dimensions[j].height = 34 if j == 1 else 24
        for start, end, value in ((1, 2, left), (3, 12, right)):
            ws.merge_cells(start_row=j, start_column=start, end_row=j, end_column=end)
            cell = ws.cell(j, start, value)
            style(
                cell,
                "12324B" if j == 1 else "E7F5F1",
                "FFFFFF" if j == 1 else "185951",
                start == 1,
                size=14 if j == 1 and start == 1 else 10,
            )
    comments = {
        "adv": "受扰样本经过所列处理后正确判别的比例。固定攻击、迁移读图和整链白盒分开统计。",
        "clean": "对干净原片执行同一处理后的正确比例。模型或判别方式见右栏。",
        "initial": "未经处理的干净原片判对数。多场、多来源可能重复计入同一原片。",
        "miss": "原片判对，经该处理后变为错误的次数。分母见「干净原对」。",
        "joint_rate": "在可判回判断中，同时改判正确且降低 RMSE 的比例。",
        "eligible": "原片判对，受扰输入判错。每个条件或随机场单独计数。",
        "recovered": "可判回判断中处理后分类正确的次数。",
        "strict": "原表严格联合。通常在联合成功基础上还要求 SSIM、边缘余弦提高，部分 MSTAR 组另要求高亮点 IoU 提高。请按组查看。",
        "n": "实际受扰判读次数，可能包含多个来源、随机场或攻击。请勿当作独立图像数。",
        "rmse": "处理后的图像相对配对干净原图的均方根误差，按图计算后平均，0–255 单位。",
        "guide": "仅列该组比较时显式报告的操作。横线表示不适用或未单独拆分，具体处理见方案名、原表。",
        "url": "固定提交的结果源。合并多个文件时链接主表，其他文件见说明文档。",
        "view": "精选同条件对照。选「其他记录」可查看未入选快捷组的消融、复测和额外条件。",
    }
    for i, k in enumerate(cols, 1):
        c = ws.cell(4, i, HEAD[k])
        style(c, "0D7067" if 4 <= i <= 11 else "214760", "FFFFFF", True, align="center")
        if k in comments:
            c.comment = Comment(comments[k], "My_AdvPurification", width=315, height=92)
    ws.row_dimensions[4].height = 30
    palette = {CIFAR: ("D9EDEB", "105C59"), LINEAR: ("DEEAF9", "28547A"), OLD: ("F4E9D7", "744621")}
    for j, r in enumerate(rows, 5):
        tone, ink = palette[r["ds"]]
        ws.row_dimensions[j].height = 32 if len(r["method"]) > 21 or len(r["note"]) > 37 else 24
        base = "FFFFFF" if j % 2 else "F3F7FA"
        for i, k in enumerate(cols, 1):
            v = r[k]
            if v is None or v == "":
                continue
            c = ws.cell(j, i)
            if k in PERCENT:
                c.value = v / 100
                c.number_format = "0.00%"
            elif k in FLOATS:
                c.value = v
                c.number_format = "0.000" if k == "rmse" else "0.0000"
            elif k in COUNTS:
                c.value = v
                c.number_format = "#,##0"
            elif k == "url":
                c.value = v.split("/blob/")[1][:8] + " ↗"
                c.hyperlink = v
            else:
                c.value = v
            bg, fg = base, "223D50"
            if k in ("block", "ds", "view"):
                bg, fg = tone, ink
            if k in ("adv", "joint_rate"):
                bg, fg = ("E4F6F1", "056659") if k == "adv" else ("EBF1FC", "244C83")
            if k == "kind" and r[k].startswith(("离线真值干预", "失稳对照", "整链白盒小样本")):
                bg, fg = "FFF0DE", "953F12"
            if k == "url":
                fg = "136390"
            style(
                c,
                bg,
                fg,
                k in ("adv", "joint_rate", "block"),
                "right" if k in FLOATS | COUNTS else "left",
                9 if k in ("note", "key", "block", "method") else 10,
                k == "url",
                k in ("method", "note") and len(v) > (21 if k == "method" else 37),
            )
    memory = io.BytesIO()
    wb.save(memory)
    # Pin only file metadata, keeping the workbook byte-reproducible across repeated exports.
    with ZipFile(memory) as src, ZipFile(OUT / "metrics.xlsx", "w") as dest:
        for name in src.namelist():
            content = src.read(name)
            if name == "docProps/core.xml":
                content = re.sub(
                    b"(<dcterms:modified[^>]*>).*?(</dcterms:modified>)",
                    rb"\g<1>2027-01-03T00:00:00Z\g<2>",
                    content,
                )
            dest.writestr(ZipInfo(name, (2027, 1, 3, 0, 0, 0)), content, compress_type=ZIP_DEFLATED)


def main():
    data = collect()
    OUT.mkdir(exist_ok=True, parents=True)
    write_csv(data)
    write_excel(data)
    write_html(data)
    print(
        f"{len(data)} 条，{len(set(r['block'] for r in data))} 组，{len(set(r['url'] for r in data))} 份来源主表"
    )
    print(Counter(r["ds"] for r in data))


if __name__ == "__main__":
    main()
