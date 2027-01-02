"""Adapted public defenses and the sqrt-v3 paired development comparisons."""

from records import (
    AGDM,
    CIFAR,
    EARLY,
    LINEAR,
    MIMIC,
    OLD,
    RN,
    TRI,
    TRI_KEYS,
    attacks_by_count,
    avg,
    images,
    index,
    record,
    table,
)

MIMIC_NAMES = dict(
    input="输入",
    public="MimicDiffusion · 公开 VP",
    scaled="公开 VP · 按分辨率缩放",
    vp_cubic="公开 VP · 双三次",
    vp_window="双三次＋调整引导窗口",
    spatial="公式重建 · 空间均值",
    sum="公式重建 · 直接求和（失稳）",
    edm_public="公开更新＋EDM",
    heun_noise="EDM Heun · 加性噪声",
    heun_signal="EDM Heun · 信号系数",
)
AGDM_NAMES = dict(
    input="输入",
    ddpm="DDPM · 70 档",
    agdm="AGDM · 70 档",
    no_class="去类别项",
    no_feature="去特征项",
    ordinary="普通辅助网络",
    fixed_ref_class="固定参考类别",
    adapted="适配引导",
    adapted_no_class="适配引导 · 去类别项",
    adapted_no_feature="适配引导 · 去特征项",
    adapted_ordinary="适配引导 · 普通网络",
    adapted_ref_class="适配引导 · 固定参考类别",
    single_late="单观测后期引导",
    multi_flat="多观测恒定引导",
    multi_equal="多观测等量",
    multi_late="多观测后期引导",
    entropy="熵门控",
    variance="方差门控",
    joint="联合门控",
    maxp="最大概率门控",
    maxp_one="单观测最大概率",
    random="随机对照",
    matched="等量对照",
    sar_contrast="局部对比",
    sar_edge="边缘",
    sar_both="局部对比＋边缘",
    stress_flat="强引导 · 恒定",
    stress_late="强引导 · 后期",
    stress_selected="强引导 · 选定",
    stress_joint="强引导 · 联合",
    stress_random="强引导 · 随机",
    stress_matched="强引导 · 等量",
    diffpure_70="DiffPure · VP-SDE 70 档",
    diffpure_120="DiffPure · VP-SDE 120 档",
)


def mimic():
    for code, ds, t, rho in [("cifar10", CIFAR, 100, 375), ("mstar", LINEAR, 120, 12000)]:
        path = f"mimicdiffusion/{code}/summary.csv"
        by = index(table(MIMIC, path), "method", "scope")
        for (m, scope), x in by.items():
            if scope != "attacked":
                continue
            c = by[m, "clean"]
            rates = {a: (by[m, a]["correct"], by[m, a]["n"]) for a in TRI_KEYS}
            assert sum(int(ok) for ok, _ in rates.values()) == int(x["correct"])
            label = dict(
                **MIMIC_NAMES, diffpure=f"DiffPure · VP-SDE {t} 档", calibrated=f"公开 VP · 验证选 ρ={rho}"
            )[m]
            kind = {"calibrated": "事后对照", "sum": "失稳对照", "public": "公开前向复核"}.get(m, "固定输入")
            note = "固定批次分母 16，末批 8 张。使用历史编号。公式重建按项目解释实现"
            if m == "sum":
                note += "。大量越界，不参与方案选择"
            yield record(
                MIMIC,
                path,
                m + " / attacked",
                ds=ds,
                block="E1 MimicDiffusion",
                method=label,
                guide="双尺度 L1" if m not in ("input", "diffpure") else "—",
                kind=kind,
                cohort="Mimic 复核 200 张",
                attacks=TRI,
                n=x["n"],
                ok=x["correct"],
                adv=x["accuracy"],
                clean_n=c["n"],
                clean_ok=c["correct"],
                initial=c["original"],
                miss=c["lost"],
                eligible=x["eligible"],
                recovered=x["recovered"],
                joint=x["joint"],
                note=note,
                **images(x),
                **attacks_by_count(rates),
            )


def agdm():
    path = "agdm/results/fixed.csv"
    by = index(table(AGDM, path), "method", "source")
    pred = index(table(AGDM, "agdm/results/predictions.csv"), "source", "index")
    routes = ["pgd", "fgsm", "autoattack"]
    original = [r for (route, _), r in pred.items() if route == "clean"]
    assert len(original) == 200
    correct = [r for r in original if r["input"] == r["y"]]
    eligible = [pred[a, r["index"]] for r in correct for a in routes if pred[a, r["index"]]["input"] != r["y"]]
    for m, label in AGDM_NAMES.items():
        x = [by[m, a] for a in routes]
        c = by[m, "clean"]
        for a in ["clean", *routes]:
            assert sum(r[m] == r["y"] for (source, _), r in pred.items() if source == a) == int(
                by[m, a]["resnet18"]
            )
            assert all(pred[a, r["index"]]["y"] == r["y"] for r in original)
        yield record(
            AGDM,
            path,
            m,
            block="E2 AGDM",
            ds=LINEAR,
            cohort="AGDM 固定 200 张",
            attacks=TRI,
            method=label,
            guide="无引导" if m.startswith("diffpure") or m in ("input", "ddpm") else "反向引导",
            n=600,
            ok=sum(int(r["resnet18"]) for r in x),
            clean_n=c["n"],
            clean_ok=c["resnet18"],
            initial=len(correct),
            miss=sum(r[m] != r["y"] for r in correct),
            eligible=len(eligible),
            recovered=sum(r[m] == r["y"] for r in eligible),
            rmse=avg(x, "rmse255"),
            ssim=avg(x, "ssim"),
            edge=avg(x, "edge_cos"),
            iou=avg(x, "bright_iou"),
            kind="SAR 适配",
            note="单场。误改和判回按 predictions.csv 重算。整链仅部分完成，未计入",
            **attacks_by_count({a: (r["resnet18"], r["n"]) for a, r in zip(TRI_KEYS, x)}),
        )


def prototypes():
    path = "diffpure/semantic_reverse/results/pilot/tables/summary.csv"
    by = index(table(EARLY, path), "route", "method")
    labels = dict(
        raw="输入",
        ddim="180 档 DDIM",
        legacy="原共享场＋校正",
        fresh="独立场＋校正",
        base="20 档无条件",
        B="B · 常量条件",
        C="C · 本图语义",
        D="D · 改训练状态",
        E="E · 改教师噪声",
    )
    for route, col, reader in [("pgd", "res", RN), ("old", "other", "旧权重 ResNet-18")]:
        args = dict(ds=OLD, kind="开发", reader=reader, attacks="PGD-10 · 8/255")
        for (a, m), x in by.items():
            v = m.removesuffix("_fit")
            if a != route or v not in labels:
                continue
            c = by["clean", m]
            guide = "末图校正" if m.endswith("_fit") or m in ("legacy", "fresh") else "无末图校正"
            yield record(
                EARLY,
                path,
                f"{a} / {m} / {col}",
                block="H1 语义反向",
                cohort="开发 413 张",
                method=labels[v],
                guide=guide,
                ids=413,
                n=x["n"],
                ok=x[col],
                clean_n=c["n"],
                clean_ok=c[col],
                note="各模型读取自己来源的图。只列本图条件和主要训练方案",
                **images(x),
                **args,
            )
        path2 = "diffpure/trajectory_bridge/results/tables/dev/proposal.csv"
        labels2 = dict(reference="参考直接分类", plain="无校正", fit="末图校正", b1="B1", b2="B2")
        for x in table(EARLY, path2):
            m, t = x["method"], x["model"]
            if not x[col + "_" + route]:
                continue
            ref = m == "reference"
            yield record(
                EARLY,
                path2,
                f"{x['experiment']} / {t} / {m} / {col}",
                block="H2 轨迹纠偏",
                method=x["experiment"] + " · " + t,
                cohort="剔除校准后的开发 253 张",
                guide=labels2[m],
                ids=253,
                n=x["n"],
                ok=x[col + "_" + route],
                clean_n=x["n"],
                clean_ok=x[col + "_clean"],
                rmse=x["rmse_" + route],
                ssim=x["ssim_" + route],
                output="特征分类" if ref else "图像",
                note="每个模型读取自己来源的受扰图。沿用原实验编号和权重名",
                **args,
            )


def rows():
    yield from mimic()
    yield from agdm()
    yield from prototypes()
