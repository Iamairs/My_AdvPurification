"""Transcribe earlier, version-pinned MSTAR records. Never impute counts from rounded rates."""

import re

from records import BASE, EARLY, OLD, PG, REGION, RN, pct, read, record

F = [
    "docs/comparisons/实验运行记录_2026-11-14.md",
    "docs/comparisons/实验运行记录_2026-11-12.md",
    "docs/methods/sgcif_vae/与论文对照及结果合理性评估_2026-11-17.md",
    "docs/comparisons/实验运行记录_2026-12-04.md",
    "sar_structure/干净图误改结果_2026-12-09.md",
    "sar_structure/配对轨迹残差校正结果_2026-12-10.md",
    "sar_structure/固定干净参照实验结果_2026-12-11.md",
    "sar_structure/分阶段恢复本机分类器筛选结果_2026-12-13.md",
    "sar_structure/局部亮暗关系约束DDIM验证结果_2026-12-13.md",
]
G = [
    "paired_purification/SGID与DiLCA首轮效果诊断_2026-12-14.md",
    "regional/实验总览.md",
    "diffpure/clean_response_transport/全量验证记录_2026-12-22.md",
    "diffpure/aspect_discrimination/实验记录.md",
    "diffpure/layer_guidance/实验记录.md",
    "diffpure/layer_guidance/v2/实验记录.md",
    "diffpure/layer_guidance/v3/实验记录.md",
    "diffpure/reference_mechanism/研究结论.md",
    "diffpure/first_step_readout/README.md",
    "diffpure/shared_restore/研究结论.md",
    "diffpure/trajectory_reference/实验记录.md",
]
BOTH = "PGD-20、AA · 8/255"
FULL = "SOC 全量 2,425 张"
DEV = "PGD-10 · 8/255"


def md(ref, path, lineno):
    lines = read(ref, path).splitlines()
    assert lines[lineno - 1].startswith("|") and "--" in lines[lineno]
    for line in lines[lineno + 1 :]:
        if not line.startswith("|"):
            break
        yield [x.strip().replace("**", "") for x in line.strip("|").split("|")]


def count(s):
    return int(s.replace(",", "").split("/")[0])


def percent(s):
    return float(s.split("%")[0])


def two(
    ref, path, key, block, method, clean, pgd, aa, *, ids=2425, cohort=FULL, counted=False, draws=1, **kwargs
):
    n = ids * draws
    if counted:
        c, p, a = map(int, (clean, pgd, aa))
        stats = dict(clean_ok=c, ok=p + a, pgd=pct(p, n), aa=pct(a, n))
    else:
        p, a = map(percent, (pgd, aa))
        stats = dict(clean=percent(clean) if clean else None, adv=(p + a) / 2, pgd=p, aa=a)
    return record(
        ref,
        path,
        key,
        ds=OLD,
        cohort=cohort,
        attacks=BOTH,
        block=block,
        method=method,
        ids=ids,
        n=2 * n,
        clean_n=n if clean is not None else None,
        **stats,
        **kwargs,
    )


def initial():
    for path in F[:2]:
        if path == F[0]:
            data = [(s[0], *(count(x) for x in s[1:4])) for s in md(BASE, path, 19)]
        else:
            text = read(BASE, path)
            assert all(str(k) + "/2425" in text for k in (1926, 897, 878, 982, 2208))
            data = [("RRPD · 80 步", 1926, 897, 878)]
        for label, c, p, a in data:
            yield record(
                BASE,
                path,
                label,
                block="F1 早期固定输入",
                ds=OLD,
                cohort=FULL,
                reader="基础 ResNet-18",
                method=label,
                attacks=PG,
                ids=2425,
                n=4850,
                ok=p + a,
                clean_n=2425,
                clean_ok=c,
                ce=pct(p, 2425),
                margin=pct(a, 2425),
                note="2026-11-09 基础分类器，两次重启",
            )
    for label, c in (("增强分类器", 2208), ("SAR-ADP · DDPM 80 步，4 次预测", 982)):
        yield record(
            BASE,
            F[1],
            str(c) + "/2425",
            block="F2 仅干净",
            ds=OLD,
            cohort=FULL,
            reader="增强 ResNet-18",
            method=label,
            kind="仅干净",
            attacks="仅干净",
            ids=2425,
            clean_n=2425,
            clean_ok=c,
            note="未合并其他攻击或模型的结果",
        )
    values = list(md(BASE, F[2], 41))
    for j, batch in enumerate((64, 1), 1):
        yield record(
            BASE,
            F[2],
            "L41 / batch" + str(batch),
            ds=OLD,
            block="F3 SGCIF-VAE",
            cohort=FULL,
            method=f"SGCIF-VAE · batch {batch}",
            reader="配套联合分类器",
            output="联合系统",
            kind="独立协议",
            attacks="AA-rand · 8/255",
            ids=2425,
            n=2425,
            clean_n=2425,
            adv=percent(values[2][j]),
            rand=percent(values[2][j]),
            clean=percent(values[0][j]),
            note="来源对齐权重，保留原 BN。干净与两种 PGD 交集 "
            + values[1][j]
            + "，再加 AA 交集 "
            + values[3][j],
        )
    for s in md(BASE, F[3], 28):
        yield two(
            BASE,
            F[3],
            s[0],
            "F4 散射中心监督",
            s[0],
            *(count(z) for z in s[1:4]),
            counted=True,
            note="12 月 1 日增强分类器。VP-SDE",
        )
    data = list(md(BASE, F[4], 13))
    names = dict(d0="直接配对", d1="直接配对混干净", b0="配对桥接", b1="配对桥接混干净")
    for m, label in names.items():
        rows = [z for z in data if z[0] == m and z[1].isdigit()]
        assert len(rows) == 2

        def total(k):
            return sum(int(z[k]) for z in rows)

        assert total(2) == total(6) - total(7) + total(8)
        yield two(
            BASE,
            F[4],
            m,
            "F5 干净图误改",
            m.upper() + " · " + label,
            total(2),
            total(3),
            total(4),
            counted=True,
            draws=2,
            initial=total(6),
            miss=total(7),
            cohort=FULL + " × 2 场",
            note="VP-SDE 120 档，按两次判断汇总。与后续 A、B 编号分开",
        )
    for j, n, title in [(5, 20, "F6 轨迹残差"), (6, 21, "F7 固定干净参照"), (7, 17, "F8 分阶段恢复")]:
        for label, clean, pgd, *_ in md(BASE, F[j], n):
            c, p = [sum(int(x) for x in col.split("/")) for col in (clean, pgd)]
            yield record(
                BASE,
                F[j],
                label,
                block=title,
                ds=OLD,
                method=label,
                cohort="开发 202 张 × 2 场",
                kind="开发",
                attacks=DEV,
                ids=202,
                n=404,
                ok=p,
                ten=pct(p, 404),
                clean_n=404,
                clean_ok=c,
                reader="基础 ResNet-18" if j == 7 else RN,
                note="旧来源 PGD-10。短训练筛选，未用于全量确认",
            )
    for t, label, p, _, flips in md(BASE, F[8], 20):
        c = None if label == "每步直接复制" else (822 if t == "60" else (819 if label == "原样扩散" else 820))
        yield record(
            BASE,
            F[8],
            t + " / " + label,
            block="F9 局部亮暗关系",
            ds=OLD,
            kind="开发",
            cohort="验证 413 张 × 2 场",
            attacks=DEV,
            ids=413,
            n=826,
            ok=count(p),
            ten=pct(count(p), 826),
            clean_n=826 if c else None,
            clean_ok=c,
            method=t + " 档 · " + label,
            note="旧来源输入，12 月 1 日分类器。确定关系方向翻转率 " + flips,
        )


def classic():
    for s in md(EARLY, G[0], 7):
        a, b = [0, 0] if s[0] == "无防御" else [int(re.search(r"(\d+)/2425", v)[1]) for v in s[2:4]]
        yield two(
            EARLY,
            G[0],
            s[0],
            "G1 SGID 与 DiLCA",
            s[0],
            s[1],
            s[2],
            s[3],
            ok=a + b,
            note=f"原表 PGD / AA 重建 MSE 为 {s[6]} / {s[7]}，单图 {s[8]}",
        )
    for lineno in (31, 57):
        draws = 3 if lineno == 31 else 1
        for s in md(REGION, G[1], lineno):
            yield two(
                REGION,
                G[1],
                f"L{lineno} / " + s[0],
                "G2 区域分配",
                s[0],
                *s[1:4],
                ids=2225,
                draws=draws,
                cohort="排除先导 2,225 张 × " + str(draws) + " 场",
                kind="事后对照",
                guide="DDIM 9 步" if draws == 3 else "VP-SDE 120 步",
                note=s[5] if draws == 3 else "同一批原片的历史单场复核",
            )
    for j, line, title in [
        (2, 44, "G3 干净响应"),
        (2, 100, "G3 干净响应"),
        (3, 91, "G4 方位判别"),
        (10, 122, "G7 轨迹参考"),
        (8, 167, "G9 多档首步"),
    ]:
        for s in md(EARLY, G[j], line):
            label = s[0]
            if line == 100 and label == "学习参照 p":
                continue
            out = "图像"
            if label.startswith("分类器"):
                out = "重训分类器"
            if "回归" in label or (j == 8 and "原分类头" not in label):
                out = "特征分类"
            yield two(
                EARLY,
                G[j],
                f"L{line} / " + label,
                title,
                label,
                *s[1:4],
                output=out,
                kind="离线真值干预" if label.startswith("离线") else "固定输入",
                note="沿用原表精度。原文三路联合正确与本表联合成功定义不同",
            )
    for j, line in [(4, 27), (5, 42), (5, 102)]:
        for s in md(EARLY, G[j], line):
            label = s[0]
            if line == 102 and not label.startswith("混合"):
                continue
            direct = "直接分类" in label
            yield two(
                EARLY,
                G[j],
                f"L{line} / " + label,
                "G5 跨层与模板",
                label,
                *s[1:4],
                counted=True,
                output="模板分类" if direct else "图像",
                guide="第一版" if j == 4 else "第二版",
                kind="离线真值干预" if label.startswith("离线") else "固定输入",
            )
    labels = ["DDIM", "新模板直读", "置信度收缩引导", "首版控制器", "同权重分数融合", "补充训练"]
    x = list(md(EARLY, G[6], 38))
    for j, label in enumerate(labels, 1):
        output = {2: "模板分类", 5: "分数融合"}.get(j, "图像")
        yield two(
            EARLY,
            G[6],
            f"L38 / SOC / {j}",
            "G6 收缩与控制器",
            label,
            *(s[j] for s in x[:3]),
            counted=True,
            output=output,
        )
        for k, size in [(3, 3569), (5, 1151), (7, 2710)]:
            name = x[k][0].split()[0]
            assert x[k + 1][0].startswith(name)
            yield record(
                EARLY,
                G[6],
                f"L38 / {name} / {j}",
                ds=OLD,
                block="G6 收缩与控制器",
                method=label,
                cohort="旧版外部 " + name,
                attacks="PGD-20 · 8/255",
                ids=size,
                n=size,
                ok=x[k + 1][j],
                pgd=pct(x[k + 1][j], size),
                clean_n=size,
                clean_ok=x[k][j],
                kind="外部验证",
                output=output,
                note="外部集单列，不能与 SOC 完整集拼接",
            )
    for s in md(EARLY, G[10], 195):
        yield two(
            EARLY,
            G[10],
            s[0],
            "G7 轨迹参考",
            s[1],
            *s[2:5],
            ids=100,
            counted=True,
            cohort="采样首批 100 张",
            kind="小样本",
            note="三路原表总耗时 " + s[5] + " 秒",
        )
    for s in md(EARLY, G[10], 227):
        for j in (1, 2):
            yield two(
                EARLY,
                G[10],
                "L227 / " + s[0] + " / " + str(j),
                "G7 轨迹参考",
                s[0],
                *s[j].split("/"),
                ids=100,
                counted=True,
                cohort=f"引导第 {j} 批 100 张",
                kind="小样本",
                output="特征分类" if s[0].startswith("单独") else "图像",
            )
    for line, block in [(15, "G9 多档首步"), (39, "G8 噪声与参考")]:
        for s in md(EARLY, G[7], line):
            label = s[0]
            output = "特征分类" if ("直接" in label and s[1] != "0") else "图像"
            yield two(
                EARLY,
                G[7],
                f"L{line} / " + label,
                block,
                label,
                *s[2:5],
                output=output,
                reader="MobileNet-v1" if "M 读图" in label else RN,
                draws=9 if "种子" in label else 1,
                note=s[1] + " 次去噪器前向。各自来源攻击，R 为 ResNet-18，M 为 MobileNet-v1",
            )
    for s in md(EARLY, G[9], 29):
        for j, reader in enumerate([RN, "四个外部模型读同图", "四个外部模型各读自身"], 1):
            yield two(
                EARLY,
                G[9],
                s[0] + " / " + str(j),
                "H0 共享扩散",
                s[0],
                "97.65" if j == 1 and s[0] == "共享正反 DDIM" else None,
                *s[j].split("/"),
                draws=1 if j == 1 else 4,
                reader=reader,
                kind="迁移读图" if j == 2 else "固定输入",
                note="外部为 MobileNet-v1、ViT、Swin、VGG。原表严格纠正含五项，不并入本表严格联合",
            )


def adaptive():
    for j, line, size in [(2, 13, 30), (3, 592, 100)]:
        for s in md(EARLY, G[j], line):
            label = s[0]
            out = "图像"
            if "模板" in label or "聚类" in label:
                out = "分数融合" if "+" in label else "模板分类"
            elif label.startswith("分类器"):
                out = "重训分类器"
            cohort = f"整链首批 {size} 张"
            title = "I1 干净响应复核" if j == 2 else "I2 方位复核"
            note = "同批 5 次 logits 平均。每条链分别优化，限于所列预算"
            yield two(
                EARLY,
                G[j],
                f"L{line} / " + label + " / fixed",
                title,
                label,
                *s[1:4],
                ids=size,
                counted=True,
                output=out,
                kind="小样本",
                cohort=cohort,
                note=note,
            )
            for k, protocol in enumerate(
                ["PGD-20 EOT2"] if j == 2 else ["PGD-20 CE EOT2", "PGD-20 margin EOT4"], 4
            ):
                yield record(
                    EARLY,
                    G[j],
                    f"L{line} / " + label + " / " + protocol,
                    ds=OLD,
                    block=title,
                    ids=size,
                    method=label,
                    reader=RN,
                    kind="整链白盒小样本",
                    attacks=protocol + " · 8/255",
                    cohort=cohort,
                    output=out,
                    clean_n=size,
                    clean_ok=s[1],
                    n=size,
                    ok=s[k],
                    note=note,
                )


EARLIER = [
    "recap/实验记录.md",
    "diffpure/aspect_profile/实验记录.md",
    "diffpure/band_separation/实验记录.md",
    "diffpure/heldout_compute/实验记录.md",
    "diffpure/late_detail_geometry/实验记录.md",
    "diffpure/profile_constraints/实验记录.md",
    "diffpure/spatial_bias/实验记录.md",
    "diffpure/step_geometry/实验记录.md",
    "diffpure/step_transport/实验记录.md",
    "diffpure/trajectory_information/实验记录.md",
    "diffpure/view_reference/实验记录.md",
]


def spatial_history():
    for s in md(EARLY, EARLIER[0], 37):
        correct = int(re.search(r"(\d+)/288", s[2])[1])
        yield record(
            EARLY,
            EARLIER[0],
            s[0],
            block="J1 ReCAP",
            ds=OLD,
            method="ReCAP · " + s[0],
            cohort="校准外 96 张 × 3 场",
            attacks=DEV,
            ids=96,
            n=288,
            ok=correct,
            ten=pct(correct, 288),
            clean_n=288,
            clean=percent(s[1]),
            kind="离线真值干预" if "Oracle" in s[0] else "开发",
            note="旧来源 PGD-10，原受扰输出对干净参考的 MSE " + s[3],
        )
    for j, line, title, size, cohort in [
        (1, 40, "J2 亮暗分布", 100, "原 VP-SDE 100 张"),
        (3, 39, "J2 亮暗分布", 119, "留出中有参考的 119 张"),
        (4, 24, "J3 后半程细节", 120, "后半程独立 120 张"),
        (5, 35, "J4 亮暗约束", 120, "开发 120 张"),
        (5, 55, "J4 亮暗约束", 120, "新批复核 120 张"),
        (6, 94, "J5 空间偏差", 400, "5 步 DDIM，第三批 400 张"),
        (7, 21, "J6 逐步结构", 120, "逐步结构 120 张"),
        (7, 38, "J6 逐步结构", 30, "前 30 张"),
        (8, 35, "J7 干预时机", 120, "逐步结构 120 张"),
        (10, 19, "J8 方位参考", 70, "方位参考 70 张"),
    ]:
        for s in md(EARLY, EARLIER[j], line):
            kind = "离线真值干预" if "离线" in s[0] else ("开发" if "开发" in cohort else "小样本")
            yield two(
                EARLY,
                EARLIER[j],
                f"L{line} / " + s[0],
                title,
                s[0],
                *s[1:4],
                counted=True,
                ids=size,
                cohort=cohort,
                kind=kind,
                note="原报告另有结构或时机诊断，未将修改量当作原图误差",
            )
    for s in md(EARLY, EARLIER[2], 37):
        for j, size in enumerate((120, 112, 110), 1):
            guide = "VP-SDE 120/120" if j == 1 else "DDIM 180/20"
            yield two(
                EARLY,
                EARLIER[2],
                f"L37 / {size} / " + s[0],
                "J9 频带分离",
                s[0],
                *s[j].split("/"),
                counted=True,
                ids=size,
                guide=guide,
                cohort=f"频带组合 {size} 张",
                kind="小样本",
            )
    for s in md(EARLY, EARLIER[3], 13):
        yield two(
            EARLY,
            EARLIER[3],
            " / ".join(s[:4]),
            "J0 采样与后处理",
            f"{s[0]} {s[1]} 档 {s[2]} 步 · {s[3]}",
            *s[4:7],
            counted=True,
            ids=120,
            cohort="采样留出 120 张",
            kind="小样本",
        )
    for line in (58, 110):
        for s in md(EARLY, EARLIER[6], line):
            if s[0]:
                if line == 58:
                    cohort = s[0]
                    size = 400 if "400" in cohort else 100
                    reader = RN
                else:
                    cohort = "5 步 DDIM，首批 400 张"
                    size = 400
                    reader = {"ResNet-18": RN, "MobileNet V1": "MobileNet-v1", "ViT Tiny": "ViT-Tiny"}[s[0]]
            if line == 110 and reader == RN:
                continue
            yield two(
                EARLY,
                EARLIER[6],
                f"L{line} / {cohort} / {reader} / " + s[1],
                "J5 空间偏差",
                s[1],
                *s[2:5],
                counted=True,
                ids=size,
                reader=reader,
                cohort=cohort,
                kind="小样本",
            )
    labels = {s[0][0]: s[0] for s in list(md(EARLY, EARLIER[9], 11))[1:]}
    for s in md(EARLY, EARLIER[9], 26):
        yield two(
            EARLY,
            EARLIER[9],
            "L26 / " + s[0],
            "J10 轨迹信息",
            labels.get(s[0], s[0]),
            *s[1:4],
            ids=200,
            draws=3,
            cohort="轨迹信息 200 张 × 3 次训练",
            kind="小样本",
            note="按原表三次训练均值。原生 DDIM 共用，未增加独立样本",
        )


def rows():
    yield from initial()
    yield from classic()
    yield from adaptive()
    yield from spatial_history()
