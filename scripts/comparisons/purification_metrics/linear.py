"""MSTAR linear release. Separate attack sources, readers and matched subsets."""

from readout import OBS
from records import (
    LAYER,
    LINEAR,
    LOCAL,
    PAIR,
    PGD,
    READERS,
    SAR,
    TRI,
    TRI_KEYS,
    attacks_by_count,
    avg,
    group,
    images,
    index,
    pct,
    record,
    table,
)

M = "diffpure/mstar_linear/"
MODELS = dict(
    input="输入",
    native="DiffPure · VP-SDE 120 档",
    b0="B0 · 桥接 120 档",
    d1="D1 · 直接配对 120 档",
    shared="共享扩散 · 180 档",
    direct75_20="direct75 · 20 档",
    direct75_120="direct75 · 120 档",
)
COHORT = "线性首批 200 张"


def specialist():
    path = M + "results/vgg_vit_images.csv"
    rows = table(PAIR, path)
    clean = index([x for x in rows if x["pgd_source"] == "clean"], "model", "image")
    for x in rows:
        m, source, v = x["model"], x["pgd_source"], x["image"]
        if source == "clean":
            continue
        r = clean[m, v]
        guide = READERS[v] + " 的 MLP" if v in READERS else "无引导"
        for reader in ("resnet18", "vgg19", "mobilenet_v1", "vit_tiny_patch16"):
            k = reader + "_correct"
            yield record(
                PAIR,
                path,
                f"{source} / {m} / {v} / {reader}",
                ds=LINEAR,
                cohort=COHORT,
                method=MODELS[m],
                guide=guide,
                block="C1 分类器专属引导",
                reader=READERS[reader],
                attacks=READERS[source] + " · " + PGD,
                n=x["n"],
                ok=x[k],
                pgd=pct(x[k], x["n"]),
                clean_n=r["n"],
                clean_ok=r[k],
                initial=clean["input", "input"][k],
                miss=r[reader + "_lost"],
                kind="固定输入" if reader == source else "迁移读图",
                **images(x),
            )
    path = M + "results/validation.csv"
    data = index(table(PAIR, path), "name", "variant", "input")
    for (m, v, attack), x in data.items():
        if v != "reference" or attack != TRI_KEYS[0]:
            continue
        r = data[m, v, "clean"]
        yield record(
            PAIR,
            path,
            f"{m} / {v} / {attack}",
            block="C1 分类器专属引导",
            ds=LINEAR,
            cohort=COHORT,
            attacks="ResNet-18 · " + PGD,
            method=MODELS[m],
            output="特征分类",
            guide="MLP 参考直接分类",
            n=200,
            ok=x["resnet18_correct"],
            pgd=pct(x["resnet18_correct"], 200),
            clean_n=200,
            clean_ok=r["resnet18_correct"],
            initial=194,
            miss=r["resnet18_lost"],
        )
    for (m, v, attack), x in data.items():
        if attack in ("clean", TRI_KEYS[0]):
            continue
        r = data[m, v, "clean"]
        label = {TRI_KEYS[1]: "FGSM · 8/255", TRI_KEYS[2]: "AA · 8/255", "cw": "CW", "deepfool": "DeepFool"}[
            attack
        ]
        is_ref = v == "reference"
        extra = {TRI_KEYS[1]: "fgsm", TRI_KEYS[2]: "aa"}.get(attack)
        for reader in ("resnet18", "mobilenet_v1"):
            goal = reader + "_correct"
            if not x[goal]:
                continue
            yield record(
                PAIR,
                path,
                f"{m} / {v} / {attack} / {reader}",
                block="C1 分类器专属引导",
                ds=LINEAR,
                cohort=COHORT,
                attacks="ResNet-18 · " + label,
                method=MODELS[m],
                reader=READERS[reader],
                guide="MLP 参考直接分类" if is_ref else ("ResNet-18 的 MLP" if v == "final" else "无引导"),
                kind="固定输入" if reader == "resnet18" else "迁移读图",
                n=x["n"],
                ok=x[goal],
                output="特征分类" if is_ref else "图像",
                clean_n=r["n"],
                clean_ok=r[goal],
                initial=r[reader + "_input_correct"],
                miss=r[reader + "_lost"],
                **images(x),
                **({extra: pct(x[goal], x["n"])} if extra else {}),
            )
    path = M + "results/specialist_metrics.csv"
    mobile = [x for x in table(PAIR, path) if x["classifier"] == "mobilenet_v1"]
    clean = next(x for x in mobile if x["input"] == "clean")
    x = next(x for x in mobile if x["input"] == TRI_KEYS[0])
    yield record(
        PAIR,
        path,
        "mobilenet_v1 / pgd_8_255 / matched",
        block="C1 分类器专属引导",
        ds=LINEAR,
        cohort=COHORT,
        attacks="ResNet-18 · " + PGD,
        method=MODELS["shared"],
        reader="MobileNet-v1",
        guide="MobileNet-v1 的 MLP",
        kind="迁移读图",
        n=200,
        ok=x["matched_correct"],
        pgd=pct(x["matched_correct"], 200),
        clean_n=200,
        clean_ok=clean["matched_correct"],
        initial=clean["input_correct"],
        miss=clean["loss_vs_input"],
        **images(x),
    )


def cross():
    path = M + "cross_attack/results/"
    names = {**OBS, **MODELS, "local": "首步局部条件", "joint": "局部条件＋配对方向约束"}
    scores = group(table(PAIR, path + "images.csv"), "stage")
    for x in table(PAIR, path + "macro.csv"):
        m, cohort, g = x["stage"], x["cohort"], x["group"]
        if g == "l2":
            continue
        by = [
            r
            for r in scores[m,]
            if (g == "all" or r["attack"] in TRI_KEYS)
            and (cohort != "common_three" or r["source"] != "mobilenet_v1")
        ]
        readers = {r["source"] for r in by}
        assert len(by) == int(x["routes"]) and sum(int(r["n"]) for r in by) == int(x["n_decisions"])
        ok = sum(int(r["correct"]) for r in by)
        if cohort == "available" and len(readers) == 3:
            continue  # same rows as the explicitly matched three-reader subset
        p = {}
        if g == "linf":
            p = attacks_by_count(
                {
                    a: (sum(int(r["correct"]) for r in by if r["attack"] == a), len(readers) * 200)
                    for a in TRI_KEYS
                }
            )
        initial = sum(
            int(r["clean"]) for r in scores["raw",] if r["source"] in readers and r["attack"] == TRI_KEYS[0]
        )
        cn = len(readers) * 200
        root = m.removesuffix("_guided") if m.startswith("direct") else m
        info = dict(
            block="C2 跨攻击",
            ds=LINEAR,
            cohort="线性跨攻击 200 张",
            reader=f"{len(readers)} 个来源模型",
            method=names[root],
            attacks=TRI if g == "linf" else "三种 8/255＋CW、DeepFool",
            n=x["n_decisions"],
            clean_n=cn,
        )
        key = f"{cohort} / {g} / {m}"
        note = "同一模型产生受扰图并读图。三来源不含 MobileNet-v1。严格联合含亮点 IoU"
        yield record(
            PAIR,
            path + "macro.csv",
            key + " / original",
            guide="末图 MLP 校正" if m.endswith("_guided") else "无引导",
            adv=x["original"],
            ok=ok,
            clean=x["original_clean"],
            clean_ok=round(float(x["original_clean"]) * cn / 100),
            initial=initial,
            miss=round(float(x["clean_loss"]) * cn / 100),
            eligible=x["eligible"],
            recovered=x["recovered"],
            strict=x["strict"],
            note=note,
            **info,
            **images(x),
            **p,
        )
        for k, out in [("probe", "重拟合线性头"), ("target", "特征分类")]:
            if x[k]:
                v = float(x[k])
                other = {}
                if k == "probe":
                    other["clean"] = x["probe_clean"]
                    other["clean_ok"] = round(float(x["probe_clean"]) * cn / 100)
                yield record(
                    PAIR,
                    path + "macro.csv",
                    key + " / " + k,
                    guide=("末图校正后线性头" if m.endswith("_guided") else "无引导图线性头")
                    if k == "probe"
                    else "MLP 预测",
                    adv=v,
                    ok=round(int(info["n"]) * v / 100),
                    output=out,
                    note="同域干净线性头或预测特征。类别判别不作为图像恢复指标",
                    **info,
                    **other,
                )


def structure():
    path = M + "spatial/results/test.csv"
    rows = table(PAIR, path)
    clean = {r["method"]: r for r in rows if r["source"] == "clean"}
    errors = index(table(PAIR, M + "spatial/results/errors_test.csv"), "source", "method", "subset")
    names = dict(
        input="输入", paired="配对重建", local="只加局部条件", direction="只加方向项", joint="局部条件＋方向项"
    )
    for x in rows:
        r, m = x["source"], x["method"]
        if r == "clean":
            continue
        assert x["correct"] == x[r]
        joint = errors[r, m, "recovered"]["rmse_better"] if int(x["recovered"]) else 0
        yield record(
            PAIR,
            path,
            f"{r} / {m}",
            block="C3 空间结构",
            ds=LINEAR,
            cohort=COHORT,
            attacks=PGD,
            method=names[m],
            reader=READERS[r],
            clean_n=200,
            clean_ok=clean[m][r],
            miss=x["clean_lost"],
            initial=clean["input"][r],
            n=x["n"],
            ok=x["correct"],
            pgd=pct(x["correct"], x["n"]),
            eligible=x["eligible"],
            recovered=x["recovered"],
            joint=joint,
            strict=x["strict"],
            note="针对各自来源的固定输入。严格联合含亮点 IoU",
            **images(x),
        )
    path = M + "local_preconditioning/results/"
    data = [x for part in ("test", "repeat") for x in table(LOCAL, path + part + "/results.csv")]
    names = dict(
        raw="输入",
        direct="direct75",
        condition="局部统计通道",
        global_="全局预条件",
        gaussian="局部高斯预条件",
        paired="局部配对预条件",
    )
    for (run,), rows in group(data, "run").items():
        assert len(rows) == 18

        def count(col):
            return sum(round(float(r[col]) * int(r["n"])) for r in rows)

        def clean_count(col):
            # One clean prediction per source, image, and draw (not once per attack).
            return sum(round(float(r[col]) * int(r["n"])) for r in rows if r["attack"] == TRI_KEYS[0])

        rates = {
            a: (sum(round(float(r["origin"]) * 200) for r in rows if r["attack"] == a), 1200) for a in TRI_KEYS
        }
        yield record(
            LOCAL,
            path + "test/results.csv",
            run + " / test + repeat",
            block="C5 局部预条件",
            ds=LINEAR,
            cohort="局部预条件 × 2 场",
            attacks=TRI,
            method=names[run.replace("_120", "") if run != "global_120" else "global_"],
            reader="3 个来源模型",
            clean_n=1200,
            clean_ok=clean_count("clean"),
            initial=clean_count("clean_before"),
            miss=clean_count("lost_clean"),
            n=3600,
            ok=count("origin"),
            eligible=count("eligible"),
            recovered=count("recovered"),
            strict=count("strict"),
            note="120 档。ResNet-18、VGG-19、ViT-Tiny。另用同层 repeat/results.csv",
            rmse=avg(rows, "rmse"),
            ssim=avg(rows, "ssim"),
            edge=avg(rows, "edge_cos"),
            iou=avg(rows, "bright_iou"),
            **attacks_by_count(rates),
        )


def layer():
    path = M + "layer_recovery/direction/images.csv"
    details = index(table(LAYER, path), "group", "stage")
    labels = {
        "raw": "输入",
        "blur": "模糊",
        "noise": "仅加噪",
        "strong": "100/180 强扣除",
        "q140": "140/180 强扣除",
        "repeat": "换场预测",
        **{"ddim%02d" % i: f"DDIM 第 {i} 步" for i in [1, 5, 10, 15, 20]},
        **{
            f"{k}{t}": f"{t} 档{v}"
            for k, v in [("zero", "零场"), ("single", "单场"), ("pair", "正负平均")]
            for t in (10, 30, 80, 100)
        },
    }
    for (g, m), x in details.items():
        if g not in ("linf", "l2"):
            continue
        label = ("等幅 1/255 · " if m.startswith("unit_") else "") + labels[m.removeprefix("unit_")]
        rates = {}
        if g == "linf":
            rates = attacks_by_count({a: (details[a, m]["correct"], details[a, m]["n"]) for a in TRI_KEYS})
        mult = 3 if g == "linf" else 2
        # The source repeats the same clean judgment for each attack. Display it only once.
        assert all(int(x[k]) % mult == 0 for k in ("clean", "spoiled"))
        yield record(
            LAYER,
            path,
            f"{g} / {m}",
            block="C6 逐步位移",
            ds=LINEAR,
            cohort="线性跨攻击 200 张",
            method=label,
            reader="4 个来源模型",
            attacks=TRI if g == "linf" else "CW、DeepFool",
            n=x["n"],
            ok=x["correct"],
            clean_n=800,
            clean_ok=int(x["clean"]) // mult,
            initial=int(details[g, "raw"]["clean"]) // mult,
            miss=int(x["spoiled"]) // mult,
            eligible=x["eligible"],
            recovered=x["recovered"],
            joint=x["joint"],
            strict=x["joint4"],
            note="同样本后续方向分析，严格联合含亮点 IoU",
            **rates,
            **images(x),
        )


def echo():
    prefix = "diffpure/sar_residual_design/"
    labels = dict(
        input="输入",
        B="轻修 B",
        S="强修 S · 末图修一次",
        ddim20="配对 DDIM-20",
        first="首步图",
        constant="固定双权重 1 和 0.75",
        pixel75="像素定权 0.75",
        texture75="纹理定权 0.75",
        Q="原方案 Q · 局部双权重",
        pixel="同容量像素插值",
        tied="共享权重",
        texture="均值与纹理",
        **{"global": "全局双权重"},
        raw_S="原输入与强修",
        A_B="原输入与轻修",
        filter="滤波对照",
        fixed="固定余量",
        floor="原片部分余量",
        upper="原片完整余量",
        ce="交叉熵监督",
        mse="均方误差监督",
        dynamic3="动态余量 λ3",
        dynamic10="动态余量 λ10",
        dynamic30="动态余量 λ30",
        texture30="均值纹理 λ30",
        upper30="原片完整余量 λ30",
        ce30="交叉熵 λ30",
        ddim22="配对 DDIM-22",
        guided="逐步残差引导",
        variance="双路补方差 V",
        shrink="局部自适应 L",
        bounded="限幅恢复",
        native="DiffPure · VP-SDE 120 档",
    )
    for folder, filename in (("comparison", "breakdown.csv"), ("strong_pair", "comparison.csv")):
        path = prefix + folder + "/"
        clean = group(table(SAR, path + "clean.csv"), "method")
        if folder == "comparison":
            lookup = index(table(SAR, path + filename), "method", "budget", "scope", "group")
        attacks = group([x for x in table(SAR, path + filename) if x["scope"] in ("attack", "all")], "method")
        for (m,), models in attacks.items():
            experiment = folder == "strong_pair"
            if experiment and m in labels:
                continue
            if experiment:
                label = ("双路强修 · 双权重 " if m.startswith("dual_") else "双路强修 · 像素 ") + " / ".join(
                    m.split("_")[1:]
                )
            else:
                label = labels[m]
            for (budget,), scores in group(
                [{**x, "budget": x.get("budget", "8")} for x in models], "budget"
            ).items():
                by = {x["group"]: x for x in scores}
                x = by["all"]
                rates = attacks_by_count(
                    {k: (by[n]["correct"], by[n]["n"]) for k, n in zip(TRI_KEYS, ("pgd", "fgsm", "autoattack"))}
                )
                assert len(clean[m,]) == 4

                def count(col):
                    return sum(int(z[col]) for z in clean[m,])

                yield record(
                    SAR,
                    path + filename,
                    f"{budget} / {m} / all",
                    block="C9 双尺度回波",
                    ds=LINEAR,
                    cohort="回波重组 200 张",
                    reader="4 个来源模型",
                    attacks=TRI.replace("8/255", budget + "/255"),
                    method=label,
                    clean_n=count("n"),
                    clean_ok=count("correct"),
                    initial=count("original_correct"),
                    miss=count("lost"),
                    n=x["n"],
                    ok=x["correct"],
                    adv=x["accuracy"],
                    eligible=x["eligible"],
                    recovered=x["recovered"],
                    joint=x["joint_rmse"],
                    strict=x["joint_four"],
                    note="80 张与历史样本重叠。严格联合含亮点 IoU",
                    kind="事后对照" if experiment else "固定输入",
                    **rates,
                    **images(x),
                )

                if experiment:
                    continue
                for c in clean[m,]:
                    reader = c["reader"]
                    raw = lookup[m, budget, "source", reader]
                    per = {}
                    for key in TRI_KEYS:
                        y = lookup[
                            m, budget, "condition", reader + "/" + key.replace("_8_", "_" + budget + "_")
                        ]
                        per[key] = (y["correct"], y["n"])
                    assert int(raw["correct"]) == sum(int(k[0]) for k in per.values())
                    yield record(
                        SAR,
                        path + filename,
                        f"{budget} / {m} / {reader}",
                        block="C9 双尺度回波",
                        ds=LINEAR,
                        cohort="回波重组 200 张",
                        reader=READERS[reader],
                        attacks=TRI.replace("8/255", budget + "/255"),
                        method=label,
                        clean_n=c["n"],
                        clean_ok=c["correct"],
                        initial=c["original_correct"],
                        miss=c["lost"],
                        n=raw["n"],
                        ok=raw["correct"],
                        adv=raw["accuracy"],
                        eligible=raw["eligible"],
                        recovered=raw["recovered"],
                        joint=raw["joint_rmse"],
                        strict=raw["joint_four"],
                        note="四来源汇总拆分，80 张与历史样本重叠。严格联合含亮点 IoU",
                        **attacks_by_count(per),
                        **images(raw),
                    )


def individual():
    path = M + "results/vgg_vit_guides.csv"
    details = index(table(PAIR, path), "model", "classifier", "pgd_source")
    for (m, reader, source), x in details.items():
        if source == "clean":
            continue
        r = details[m, reader, "clean"]
        yield record(
            PAIR,
            path,
            f"{m} / {reader} / {source}",
            ds=LINEAR,
            cohort=COHORT,
            block="C1 分类器专属引导",
            method=MODELS[m],
            attacks=READERS[source] + " · " + PGD,
            reader=READERS[reader],
            output="特征分类",
            guide="MLP 参考直接分类",
            kind="固定输入" if reader == source else "迁移读图",
            n=x["n"],
            ok=x["reference"],
            pgd=pct(x["reference"], x["n"]),
            clean_n=r["n"],
            clean_ok=r["reference"],
        )
    path = M + "results/specialist_metrics.csv"
    by = index(table(PAIR, path), "input", "classifier")
    r, x = by["clean", "mobilenet_v1"], by[TRI_KEYS[0], "mobilenet_v1"]
    yield record(
        PAIR,
        path,
        "mobilenet_v1 / pgd_8_255 / reference",
        block="C1 分类器专属引导",
        ds=LINEAR,
        cohort=COHORT,
        attacks="ResNet-18 · " + PGD,
        method=MODELS["shared"],
        reader="MobileNet-v1",
        guide="MLP 参考直接分类",
        output="特征分类",
        kind="迁移读图",
        n=200,
        ok=x["reference_correct"],
        pgd=pct(x["reference_correct"], 200),
        clean_n=200,
        clean_ok=r["reference_correct"],
    )
    path = M + "cross_attack/results/"
    names = {**OBS, **MODELS, "local": "首步局部条件", "joint": "局部条件＋配对方向约束"}
    prob = index(
        [z for z in table(PAIR, path + "readouts.csv") if z["source"] == z["reader"]],
        "stage",
        "source",
        "attack",
    )
    by = index(table(PAIR, path + "images.csv"), "stage", "source", "attack")
    for (m, reader, attack), row in by.items():
        if attack not in (TRI_KEYS[0], "cw", "deepfool"):
            continue
        routes = TRI_KEYS if attack == TRI_KEYS[0] else (attack,)
        subset = [by[m, reader, a] for a in routes]
        heads = [prob[m, reader, a] for a in routes]
        assert all(
            z["correct"] == p["original"] and z["clean"] == p["original_clean"] for z, p in zip(subset, heads)
        )

        def count(k):
            return sum(int(z[k]) for z in subset)

        assert len({(z["clean"], z["lost_clean"]) for z in subset}) == 1
        method = names[m.removesuffix("_guided") if m.startswith("direct") else m]
        key = " / ".join([reader, m, "linf" if len(routes) == 3 else attack])
        opts = dict(
            block="C2 跨攻击",
            ds=LINEAR,
            reader=READERS[reader],
            method=method,
            cohort="线性跨攻击 200 张",
            attacks=TRI if len(routes) == 3 else {"cw": "CW", "deepfool": "DeepFool"}[attack],
            n=count("n"),
        )
        for mode, output in (("original", "图像"), ("probe", "重拟合线性头"), ("reference", "特征分类")):
            if mode == "reference" and not row["reference"]:
                continue
            counts = {}
            if mode == "original":
                values = subset
                field = "correct"
                counts = dict(
                    initial=by["raw", reader, attack]["clean"],
                    miss=row["lost_clean"],
                    clean_ok=row["clean"],
                    clean_n=200,
                    eligible=count("eligible"),
                    recovered=count("recovered"),
                    strict=count("strict"),
                    rmse=avg(subset, "rmse"),
                    ssim=avg(subset, "ssim"),
                    edge=avg(subset, "edge_cos"),
                    iou=avg(subset, "bright_iou"),
                    guide="末图 MLP 校正" if m.endswith("_guided") else "无引导",
                )
            elif mode == "probe":
                values, field = heads, "probe"
                counts = dict(
                    clean_ok=heads[0]["probe_clean"],
                    clean_n=200,
                    guide="末图校正后线性头" if m.endswith("_guided") else "无引导图线性头",
                )
            else:
                values, field = subset, "reference"
                counts = dict(guide="MLP 预测")
            rates = {a: (z[field], z["n"]) for a, z in zip(routes, values)}
            per_attack = attacks_by_count(rates) if len(routes) == 3 else {}
            yield record(
                PAIR,
                path + ("readouts.csv" if mode == "probe" else "images.csv"),
                key + " / " + mode,
                output=output,
                ok=sum(int(z[field]) for z in values),
                **opts,
                **counts,
                **per_attack,
                note="各模型读取自己来源的图。与 C2 多来源汇总重叠。严格联合含高亮点 IoU",
            )


def rows():
    yield from specialist()
    yield from cross()
    yield from individual()
    yield from structure()
    yield from layer()
    yield from echo()
