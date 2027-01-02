"""CIFAR-10 readout sweeps and the image/feature displacement controls."""

from records import (
    CIFAR,
    LINEAR,
    PAIR,
    PD,
    PG,
    RN,
    TRI,
    TRI_KEYS,
    attacks_by_count,
    avg,
    group,
    images,
    index,
    meta,
    record,
    table,
)

ROOT = "diffpure/cifar10_readout/"
LEVEL = ROOT + "levels/results/"
METHOD = {
    "raw": "输入",
    "first": "首步图直接读图",
    "pair": "正负首步特征平均",
    "single": "单场首步 MLP",
    "target": "正负首步 MLP 特征平均",
    "ddim": "单路 DDIM",
    "guided": "DDIM＋双场 MLP 末图校正",
    "inside": "DDIM＋双场 MLP 轨迹内引导",
    "sde": "经典 DiffPure（VP-SDE）",
    "sde_guided": "VP-SDE＋双场 MLP 末图校正",
    "single_guided": "DDIM＋单场 MLP 末图校正",
    "pair_guided": "DDIM＋正负特征均值引导",
    "ref100": "DDIM＋固定 100 档参考",
    "gen180": "固定 180 档 DDIM＋变档参考",
    "short": "DDIM 5 步",
    "short_guided": "DDIM 5 步＋末图校正",
    "full": "逐档 DDIM",
    "full_guided": "逐档 DDIM＋末图校正",
    "direct": "100 档参考直接校正受扰图",
    "legacy_first": "100/180 强扣除直接读图",
    "legacy_single": "100/180 单场 MLP",
    "legacy_target": "100/180 双场 MLP",
    "legacy_guided": "100/180 参考引导 DDIM",
    "small_legacy": "小样本 100/180 双场 MLP",
    "small_legacy_guided": "小样本 100/180 引导 DDIM",
    "small_target": "小样本 100 档双场 MLP",
    "small_ref100": "小样本 100 档引导 DDIM",
}
CONTROL = {
    "first": "首步原幅",
    "ddim": "DDIM 末图",
    "noise": "等幅噪声",
    "blur": "等幅模糊",
    "shuffled": "打乱残差",
    "scaled_first": "等幅首步",
    "inside100": "双场 100 档轨迹内引导",
    "single100": "单场 MLP 末图校正",
    "pair100": "正负特征均值末图校正",
    "first_single100": "单场 MLP 校正首步图",
    "inside_single100": "单场 MLP 轨迹内引导",
}
OBS = {
    "raw": "输入",
    "blur1": "一档模糊",
    "blur2": "二档模糊",
    "wiener": "维纳去噪",
    "noise100": "只加噪 100 档",
    "matched100": "100/100 匹配扣除",
    "weak": "100/180 弱扣除",
    "first": "100/180 强扣除",
    "train_zero": "训练集标定",
    "mstar_zero": "沿用 MSTAR 标定",
    "over100": "100 档加大扣除",
    "matched60": "60/60 匹配扣除",
    "matched140": "140/140 匹配扣除",
    "over140": "140 档加大扣除",
    "weak140": "140 档弱扣除",
    "q0": "不加噪，180 档预测",
    "q60": "60/180 强扣除",
    "q140": "140/180 强扣除",
    "ddim01": "180 档 DDIM 第 1 步",
    "ddim10": "180 档 DDIM 第 10 步",
    "ddim20": "180 档 DDIM 末图",
    "shared_guided": "共享扩散＋末图校正",
}
FEATURE = {"pair", "single", "target", "legacy_single", "legacy_target", "small_legacy", "small_target"}


def replay():
    """Use paired per-image quality, never infer a joint count from marginal averages."""
    import gzip
    import json
    import subprocess

    from records import ROOT as repo

    protocol = meta(PAIR, LEVEL + "protocol.json")
    decisions = meta(PAIR, LEVEL + "decisions.json")
    packed = subprocess.check_output(
        ["git", "show", PAIR + ":docs/research/" + LEVEL + "metrics.json.gz"], cwd=repo
    )
    quality = json.loads(gzip.decompress(packed))
    labels = protocol["labels"]
    original = {k: v["original"] for k, v in protocol["raw"].items()}
    assert len(labels) == 200 and set(original) == set(("clean", *TRI_KEYS))

    def counts(t, m, control, expected):
        if m.startswith("small_"):
            return {}
        phase = (
            "direction"
            if control
            else ("steps" if m.startswith(("short", "full")) else ("sde" if m.startswith("sde") else "ddim"))
        )
        case = f"{phase}_{int(t) or 5:03d}" if m != "direct" else "endpoint"
        total = clean = miss = eligible = recovered = joint = strict = 0
        for draw in ("test", "repeat"):
            key = case + "_" + draw
            for route in ["clean", *TRI_KEYS]:
                pred = decisions[key]["routes"][route]["pred"]
                q = quality[key][route]
                if m != "direct":
                    pred = pred[m]
                    q = q.get(m)
                assert len(pred) == len(labels)
                if route == "clean":
                    clean += sum(a == b for a, b in zip(pred, labels))
                    miss += sum(a != b == c for a, b, c in zip(pred, labels, original[route]))
                    continue
                total += sum(a == b for a, b in zip(pred, labels))
                raw = quality["ddim_005_" + draw][route]["raw"]
                for i, label in enumerate(labels):
                    if original["clean"][i] != label or original[route][i] == label:
                        continue
                    eligible += 1
                    if pred[i] != label:
                        continue
                    recovered += 1
                    if q and q["rmse"][i] < raw["rmse"][i]:
                        joint += 1
                        strict += int(q["ssim"][i] > raw["ssim"][i] and q["edge_cos"][i] > raw["edge_cos"][i])
        assert total == int(expected["adv_correct"]) and clean == round(float(expected["clean"]) * 4), (
            t,
            m,
            total,
            clean,
        )
        result = dict(eligible=eligible, recovered=recovered, initial=376, miss=miss)
        if m not in FEATURE:
            result.update(joint=joint, strict=strict)
        return result

    return counts


def levels():
    recount = replay()
    quality = index(table(PAIR, LEVEL + "quality.csv"), "level", "method")
    fidelity = index(
        [x for x in table(PAIR, LEVEL + "attack_fidelity.csv") if x["attack"] == "mean"], "level", "method"
    )
    for filename in ("accuracy.csv", "intervention.csv"):
        controls = filename == "intervention.csv"
        for x in table(PAIR, LEVEL + filename):
            m, t = x["method"], x["level"]
            q = quality.get((t, m), {}) if not controls else {}
            f = fidelity.get((t, m), {}) if controls else {}
            info = dict(kind="固定输入", guide="无引导")
            if controls:
                label = CONTROL[m.removesuffix("_guided")]
                if m.endswith("_guided") or m.endswith("100"):
                    info["guide"] = "100 档参考"
                info["kind"] = "事后对照"
                note = "同一组 100 档参考。等幅对照使用 DDIM 改动量，限于归因"
            else:
                label = METHOD[m]
                if m in FEATURE:
                    info.update(output="特征分类", guide="只分类")
                elif m == "direct":
                    info.update(kind="消融", guide="直接校正输入")
                elif m == "inside":
                    info["guide"] = "轨迹内"
                elif m.endswith("guided") or m in ("ref100", "gen180", "small_ref100"):
                    info["guide"] = "末图校正"
                note = (
                    "预训练 VP。MLP 若用则以"
                    + ("2,334" if m.startswith("small_") else "50,000")
                    + " 张干净图训练"
                )
            if t != "0":
                prefix = ("参考 " if m == "gen180" else "") + t + " 档 · "
                label = prefix + label
            extra = {}
            if q:
                extra.update(
                    initial=376, miss=q["clean_lost"], eligible=q["eligible"], recovered=q["recovered"]
                )
            if f:
                assert abs(float(f["accuracy"]) - float(x["mean"])) < 1e-4
                extra.update(eligible=f["eligible"], recovered=f["recovered"], strict=f["recovered_better_all"])
            stats = recount(t, m, controls, x)
            for k, val in extra.items():
                assert stats[k] == int(val), (t, m, k, stats[k], val)
            extra.update(stats)
            yield record(
                PAIR,
                LEVEL + filename,
                f"{t} / {m}",
                block="B2 底图消融" if controls else "B1 扩散档位",
                ds=CIFAR,
                cohort="历史 200 张 × 2 场",
                attacks=TRI,
                method=label,
                clean=x["clean"],
                clean_n=400,
                clean_ok=round(float(x["clean"]) * 4),
                adv=x["mean"],
                n=1200,
                ok=x["adv_correct"],
                pgd=x["pgd"],
                fgsm=x["fgsm"],
                aa=x["aa"],
                note=note + "。同片两场分别判读",
                **extra,
                **images(x if controls else q),
                **info,
            )


def earlier():
    path = ROOT + "results/summary.csv"
    data = table(PAIR, path)
    quality = group(
        [r for r in table(PAIR, ROOT + "results/quality.csv") if r["route"] in TRI_KEYS], "prior", "stage"
    )
    baseline = {(r["group"], r["head"]): int(r["clean"]) for r in data if r["stage"] == "raw"}
    for x in data:
        prior, m, head = (x[k] for k in ("group", "stage", "head"))
        if head not in ("original", "probe", "target", "single"):
            continue
        model = {"shared": "同预算 U-Net", "mirror": "预训练 VP", "mstar": "线性 MSTAR"}[prior]
        ref = head in ("target", "single")
        output = {"original": "图像", "probe": "重拟合线性头", "target": "特征分类", "single": "特征分类"}[head]
        label = OBS[m] if not ref else ("双场" if head == "target" else "单场") + " MLP 参考分类"
        q = quality.get((prior, m)) if head == "original" else None
        stats = {}
        if q:
            assert len(q) == 3 and all(a["correct"] == x[a["route"]] for a in q)
            stats = dict(
                rmse=avg(q, "rmse"),
                ssim=avg(q, "ssim"),
                edge=avg(q, "edge_cos"),
                eligible=sum(int(z["eligible"]) for z in q),
                recovered=sum(int(z["recovered"]) for z in q),
                joint=sum(int(z["recovered_rmse"]) for z in q),
            )
        yield record(
            PAIR,
            path,
            f"{prior} / {m} / {head}",
            block="B3 首步与特征",
            ds=LINEAR if prior == "mstar" else CIFAR,
            method=model + " · " + label,
            cohort="跨攻击批" if prior == "mstar" else "历史 200 张",
            guide="只分类" if ref else ("末图校正" if m == "shared_guided" else "无引导"),
            attacks=TRI,
            n=600,
            ok=sum(int(x[k]) for k in TRI_KEYS),
            adv=x["avg_pct"],
            clean_n=200,
            clean_ok=x["clean"],
            miss=x["lost_clean"],
            output=output,
            initial=baseline[prior, "probe" if head == "probe" else "original"],
            note="MLP 训练 2,334 张。同域线性头单独拟合，误改基准为各自原域读出",
            **stats,
            **attacks_by_count({k: (x[k], 200) for k in TRI_KEYS}),
        )


def directions():
    path = ROOT + "direction/accuracy.csv"
    labels = dict(
        raw="输入",
        first="首步图",
        step05="第 5 步",
        step10="第 10 步",
        step15="第 15 步",
        final="DDIM 末图",
        zero10="10 档零场预测",
        blur="模糊",
        half="图像位移延长 50%",
        forward="图像位移正向 3/255",
        reverse="图像位移反向 3/255",
        random="等幅随机方向",
        low="等幅低噪方向",
        smooth="等幅平滑方向",
    )
    for (split, model, m), rows in group(table(PAIR, path), "split", "model", "method").items():
        by = {x["attack"]: x for x in rows}
        x = by.pop("all")
        main = split == "main"
        assert int(x["n"]) == sum(int(y["n"]) for y in by.values())
        assert int(x["correct"]) == sum(int(y["correct"]) for y in by.values())
        feature = m.startswith("feature")
        method = f"特征位移延长 {float(m[7:]):.0%}" if feature else labels[m]
        prior, level = model.split("_")
        yield record(
            PAIR,
            path,
            f"{split} / {model} / {m}",
            block="B4 位移外推",
            ds=CIFAR,
            method=("同预算 U-Net · " if prior == "shared" else "预训练 VP · ") + f"{level} 档 · " + method,
            guide="无引导",
            cohort="历史 200 张 × 2 场" if main else "201–400",
            attacks=TRI if main else PG,
            n=x["n"],
            ok=x["correct"],
            adv=x["accuracy"],
            clean_n=x["clean_n"],
            clean_ok=x["clean"],
            initial=376 if main else 191,
            miss=x["spoiled"],
            eligible=x["eligible"],
            recovered=x["recovered"],
            joint=x["joint"],
            output="特征分类" if feature else "图像",
            note=("预训练 VP" if prior == "mirror" else "同预算 U-Net") + "。DDIM-20",
            **images(x),
            **attacks_by_count({k: (r["correct"], r["n"]) for k, r in by.items()}),
        )


def paired():
    labels = dict(
        magnitude="双路范数补偿",
        norm_fixed="双路范数固定补偿",
        single_fixed="单路固定补偿",
        raw="输入",
        first="首步图",
        base="单路 DDIM",
        other="独立场单路 DDIM",
        positive="单路正向外推 3/255",
        ind_debias="独立双路只补偿",
        ind_texture="独立双路只补方差",
        independent="独立双路平均",
        ind_fixed="独立双路固定补偿＋补方差",
        mean="正负双路平均",
        debias="正负双路只去偏",
        texture="正负双路补方差",
        fixed="正负双路固定补偿＋补方差",
        ours="正负双路投影补偿＋补方差",
    )
    groups = {
        "fresh": "401–600",
        "held": "601–800",
        "cifar10": "历史 200 张",
        "mstar": "独立双路首批",
        "mstar2": "独立双路复验",
    }
    detail = group(table(PAIR, PD + "detail.csv"), "case", "method")
    for x in table(PAIR, PD + "overall.csv"):
        role, m, case = x["role"], x["method"], x["case"]
        if role not in ("source", "other", "cw"):
            continue
        data, t = case.split("_")
        sar = data.startswith("mstar")
        reader = {
            "source": "ResNet-18 与 ViT 来源" if sar else RN,
            "other": "另三模型均值",
            "cw": "ResNet-18 与 ViT 来源",
        }[role]
        rates = {}
        if role == "source":
            for y in detail[case, m]:
                if y["route"] == "clean":
                    continue
                route = y["route"].split("/")
                if sar and (route[0] != y["reader"] or route[-1] not in TRI_KEYS):
                    continue
                ok, n = rates.get(route[-1], (0, 0))
                rates[route[-1]] = (ok + int(y["correct"]), n + int(y["n"]))
            assert sum(v[0] for v in rates.values()) == int(x["correct"])
        yield record(
            PAIR,
            PD + "overall.csv",
            f"{case} / {role} / {m}",
            ds=LINEAR if sar else CIFAR,
            block="C4 早期双路补偿" if sar else "B5 早期双路补偿",
            cohort=groups[data],
            method=f"{t} 档 · " + labels[m],
            guide="无逐步引导",
            reader=reader,
            kind="迁移读图" if role == "other" else "固定输入",
            attacks=("CW" if role == "cw" else (TRI if sar or data == "cifar10" else PG)),
            n=x["n"],
            ok=x["correct"],
            adv=x["acc"],
            clean_n=x["clean_n"],
            clean_ok=x["clean_correct"],
            initial=x["clean_orig"],
            miss=x["clean_spoilt"],
            eligible=x["lost"],
            recovered=x["recovered"],
            joint=x["joint"],
            note="干净训练权重，DDIM-20，方差窗口 7×7" + ("。来源为 ResNet-18 和 ViT-Tiny" if sar else ""),
            **images(x),
            **(attacks_by_count(rates) if rates else {}),
        )


def rows():
    yield from levels()
    yield from earlier()
    yield from directions()
    yield from paired()
