"""Self-contained paired reader explorer assembled solely from verified 8/255 tables."""
import argparse
import json
from pathlib import Path

import audit_results as audit


READERS = audit.READERS
TITLES = {
    "primary": ("主表与消融", {
        "integrated": "单主干 · 高档正反", "raw": "未处理输入", "swap_self": "同权重 · 低档自反馈",
        "swap_single": "同权重 · 单向高档", "swap_off": "同权重 · 关闭提示",
        "recognition": "同权重 · 放大改动", "pixel": "图像与噪声训练", "feature": "第一阶段 · 高档反馈",
        "ddim": "共享 DDIM · 无引导", "pair": "共享 DDIM · 外部 R 正反校正",
        "spatial": "共享局部输出", "agree": "局部输出加外部 R 校正", "balanced": "放大后加外部 R 校正",
        "short": "8 档估计加外部 R 强校正", "input_cnn": "局部卷积 · 只读输入",
        "low_cnn": "局部卷积 · 低档信息", "boost": "局部输出 · 放大改动",
        "aux": "第一阶段 · 只增加语义预测", "feedback": "第一阶段 · 增加解码反馈",
        "feature_self": "第一阶段 · 改用低档反馈", "synthetic": "第一阶段 · 合成与干净配对",
        "signal_early": "两教师响应 · 高档反馈", "signal_low": "两教师响应 · 低档反馈",
        "signal_off": "两教师响应 · 不反馈", "swap_shuffle": "同权重 · 其他图像提示",
        "trained_path": "部分修正监督 · 高档反馈", "trained_self": "部分修正监督 · 低档反馈",
        "trained_off": "部分修正监督 · 不反馈"}),
    "repeat": ("相同方案复训", {"repeat_2691": "独立种子 2691", "repeat_2751": "独立种子 2751"}),
    "isolate": ("同起点训练对比", {
        "iso_image": "仅图像与教师监督", "iso_read": "增加内部预测", "iso_low": "增加低档反馈",
        "iso_both": "双档训练 · 低档反馈", "iso_early": "双档训练 · 高档反馈",
        "iso_scratch": "随机初值 · 保留噪声任务", "iso_noscore": "预训练 · 去噪声任务",
        "iso_plain": "随机初值 · 去噪声任务", "iso_color": "只用合成与干净配对"}),
    "trajectory": ("配对残差路径", {
        "path_single": "只用首通道 · 一步", "path_bridge_one": "插值训练 · 一步",
        "path_bridge": "插值训练 · 四步", "path_bridge_fixed": "插值四步 · 固定提示",
        "path_bridge_single": "只用首通道 · 四步", "path_rollout": "真实展开 · 两步"}),
    "spatial_decoder": ("固定编码器的空间条件", {
        "grid_continue": "原解码续训", "grid_supervise": "增加第三阶段监督", "grid_low": "低档空间图",
        "grid_high": "高档空间图", "grid_mean": "空间差图均值", "grid_delta": "对齐的空间差图",
        "grid_delta_off": "差图 · 同权重关闭", "grid_delta_roll": "差图 · 同权重错位"}),
    "identity_check": ("仅诊断 · 使用标签的置换", {
        "pair_within": "高档 · 同类异图", "pair_between": "高档 · 异类图",
        "low_within": "低档 · 同类异图", "low_between": "低档 · 异类图"}),
    "bounded_png": ("受限八位输出", {"png_integrated": "主方案 · 八位灰度", "png_recognition": "放大版 · 八位灰度"}),
    "translation": ("边界与平移", {
        "shift_circular": "只换循环边界", "shift_shifted": "只训练随机平移",
        "shift_equivariant": "循环边界和随机平移", "shift_predict": "循环平移 · 仅预测无反馈"}),
    "amplitude": ("变强度探索", {
        "amp_mixed": "变强度训练", "amp_interval": "越界惩罚", "amp_both": "变强度与越界惩罚"})
}

# The supplemental training must first pass its development criterion. Keep older nine-panel runs usable.
if (audit.RESULTS/"cross_reader/paired_position/verified.json").exists():
    TITLES["paired_position"] = ("双位置续训", {
        "paired_uniform": "两次随机", "paired_anchor": "保留一次原位",
        "paired_symmetric": "两次随机加一致性", "paired_combined": "保留一次原位加一致性"})


def table(root, verified, name, columns, accept=lambda r: True):
    file = root/(name+".csv")
    if audit.sha(file) != verified["hashes"][name]:
        raise ValueError(f"Unverified data file {file}")
    records = [r for r in audit.rows(file) if accept(r)]
    items = {tuple(r[k] for k in columns.split()): r for r in records}
    if len(records) != len(items) or any(r["n"] != str(audit.N) for r in records):
        raise ValueError("Repeated keys or inconsistent denominator")
    return items


def methods(tag):
    root = audit.RESULTS/"cross_reader"/tag
    verified = audit.read(root/"verified.json")
    if verified["plan"] != audit.digest(audit.read(audit.DOC/(tag+".json"))):
        raise ValueError("Changed experiment plan")
    allowed = TITLES[tag][1]
    def incidence(r):
        return r["readers"] == "external4"
    scores = table(root, verified, "clean_paired", "route method reader")
    same = table(root, verified, "same_repair", "attack method", incidence)
    own = table(root, verified, "own_counts", "attack method reader")
    images = table(root, verified, "fidelity", "route method")
    pack = {}
    for method, name in allowed.items():
        data = dict(tag=tag, title=name, group=TITLES[tag][0])
        for attack in ("pgd", "autoattack"):
            r = same[attack, method]
            joint = [int(r[k]) for k in ("two_damage", "repaired_twice", "right_and_closer", "five")]
            entries = []
            for reader in READERS:
                row = [scores[route, method, reader] for route in ("clean", "res8_"+attack, reader+"8_"+attack)]
                if any(int(b["correct"]) != int(b["retained"])+int(b["gained"]) for b in row):
                    raise ValueError("Incorrect reader classification count")
                c, a, b = row
                item = dict(clean=int(c["correct"]), lost=int(c["lost"]), same=int(a["correct"]),
                            own=int(b["correct"]), damaged=int(b["damaged_actual"]), repaired=int(b["repaired_actual"]))
                if reader != "res":
                    fixes = own[attack, method, reader]
                    if item["damaged"] != int(fixes["damaged"]) or item["repaired"] != int(fixes["repaired"]):
                        raise ValueError("Reader-specific denominator mismatch")
                    item["strict"] = int(fixes["repaired_five_closer"])
                entries.append(item)
            image = images["res8_"+attack, method]
            fidelity = [float(image[k]) for k in ("rmse", "ssim", "stable_rmse", "dark_rmse",
                                                   "contrast_rmse", "displacement")]
            data[attack] = dict(readers=entries, joint=joint, fidelity=fidelity)
        pack[method] = data
    return pack


def main(preview):
    data = {}
    for tag in TITLES:
        if preview and not (audit.RESULTS/"cross_reader"/tag/"verified.json").exists():
            continue
        pack = methods(tag)
        if set(data) & set(pack):
            raise ValueError("Duplicated method")
        data.update(pack)
    # Only the ten 5-route controls lack all four reader-specific inputs.
    expected = {m for tag in TITLES if (audit.RESULTS/"cross_reader"/tag/"verified.json").exists()
                for group in audit.read(audit.DOC/(tag+".json"))["groups"]
                for meta in [audit.read(audit.RESULTS/"images"/group/"protocol.json")]
                if len(meta["routes"]) == 11 for m in meta["methods"]}
    if set(data) != expected:
        raise ValueError(f"Unmatched full-coverage methods {set(data) ^ expected}")
    template = Path(__file__).with_name("reader_template.html").read_text(encoding="utf-8")
    if template.count("__REPORT__") != 1:
        raise ValueError("Invalid page template")
    obj = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    page = template.replace("__REPORT__", obj)
    file = audit.DOC/"五模型对照.html"
    if preview:
        file = audit.IMAGES.parent/"preview_readers.html"
    file.write_text(page, encoding="utf-8", newline="\n")
    print(len(data), "methods", file)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview", action="store_true")
    main(p.parse_args().preview)
