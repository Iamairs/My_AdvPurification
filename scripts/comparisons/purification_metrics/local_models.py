"""MSTAR experiments with residual injection and local image statistics."""

from records import (
    LINEAR,
    LOCAL,
    PAIR,
    PD,
    PGD,
    READERS,
    RN,
    TRI,
    TRI_KEYS,
    attacks_by_count,
    images,
    index,
    pct,
    record,
    table,
)

LR = "local_reliability/"
ROOT = LR + "results/"
NAMES = dict(
    raw="输入",
    u100="统一 100 档",
    u108="统一 108 档",
    u120="统一 120 档",
    u200="统一 200 档",
    dc200="D&C 200/100 档",
    top15="D&C 注意力前 15%",
    shift200="D&C 移位掩码",
    empty200="D&C 空掩码",
    nojumps200="D&C 去跳步",
    shift15="D&C 前 15% 移位",
    dim15="D&C 局部均值最低 15%",
    response15="D&C 响应最高 15%",
    shift_response15="D&C 响应掩码移位",
    stable15="D&C 稳定性掩码",
    direct120="direct75_120 · 120 档",
    direct20="direct75_20 · 20 档",
    wide120="direct75_120 · 120 档",
    positive="direct75_20 · 20 档",
    wide_positive="direct75_120 · 20 档",
    single="正负均值残差",
    double_probe="双倍跨尺度弱修正",
    probe="跨尺度弱修正",
    double_plus="正向双倍修正",
    symmetric="正负两路平均",
    dark_noise="弱修正＋暗区高斯",
    dark="弱修正＋暗区轨迹半差",
    end_plus="末图加一次正向残差",
    probe_one="单次探测",
    sibling_plain="direct75_120 · 20 档",
    dim_constant="暗区定幅对照",
    end_plus_equal="末图等能量修正",
    matched_random="等量随机方向",
    matched_z="等量入口噪声",
    reverse_odd="反转奇项",
    odd="只用奇项",
    local="局部残差",
    projected="投影修正",
    direction_shift="移动稳定分量",
    local_only="仅局部项",
    brightness="亮度调整",
    shifted="移位对照",
    flat="恒定强度",
    linear="线性变化",
    half="半强度",
    limited="限幅对照",
    bright="亮区对照",
    dark_shift="暗区移位",
    bright_noise="亮区高斯",
    smooth="平滑项",
    detail="细节项",
    contrast="局部对比度",
    contrast_flat="定幅对比度",
    matched_dark="匹配暗区能量",
    shifted_noise="噪声移位",
    weak_noise="弱修正＋噪声",
    weak_signed="弱修正＋符号项",
    clean_plain="干净权重 DDIM",
    clean_only="干净权重对照",
    actual_positive="实际正向残差",
    positive_alone="仅正向分量",
    single_alone="仅稳定分量",
    confidence="置信度加权",
    positive_confidence="正向置信度",
    shift_confidence="错位置信度",
    image_confidence="图像置信度",
)
NAMES.update(
    terminal="均匀末端修正",
    rms="逐图等强度",
    end_equal="末图匹配累计量",
    double_anchor="双倍弱修正作参照",
    dense="全图半差",
    coherence="局部方向一致性",
    matched_even="等量偶分量",
    local_single="局部单尺度参考",
    simple="双倍单尺度探测",
    positive_global="正向全图置信度",
    input="入口修正",
    positive_anchor="正向＋双倍弱修正",
    misplaced="限幅权重错位",
    probe_equal="等量探测",
    sibling="120 档权重配合低档探测",
    same_energy="限幅等能量对照",
    half_mix="等权混合",
    uniform_half="均匀半幅",
    positive_shift="正向置信度错位",
    input_equal="入口匹配累计量",
    **{"global": "全局投影"},
)
ADAPT = dict(
    raw="输入",
    plain120="配对 DDIM-20",
    positive20="正向单路 20 档",
    positive60="正向单路 60 档",
    positive120="正向单路 120 档",
    mirror120="负向单路 120 档",
    mean120="双路平均 120 档",
    contrast120="平均后补方差 120 档",
    local120="局部融合 120 档",
    local60="局部融合 60 档",
    unscaled120="去尺度调整",
    uniform120="统一融合",
    shift120="局部移位",
    adaptive="60/120 自适应融合",
    gate_positive="正向门控",
    gate20_120="20/120 门控",
    no_floor="去下限",
    amplitude_only="仅幅度",
    path119="首步纹理＋末段统计",
    path63="中段纹理＋末段统计",
    restart63="63 档重启",
    direct63="直接 63 档",
)
DRIFT = dict(
    raw="输入",
    b="低噪探测 B",
    wide="配对单路 120 档",
    plain="配对单路 120 档",
    short="配对单路 80 档",
    shared="纯干净权重 180 档",
    paired="干净权重双路固定补偿",
    weak="低噪弱修正",
    min20="联合保护 20",
    min40="联合保护 40",
    min60="联合保护 60",
    input40="按输入保护 40",
    probe40="按探测图保护 40",
    pixel="逐像素对照",
    prior="先验对照",
    local="局部保护",
    **{"global": "全局对照"},
    shifted="移位保护",
)
MECH = dict(
    **{k: DRIFT[k] for k in ("raw", "wide", "plain", "weak", "min40")},
    other="负场单路",
    mean="正负双路平均",
    shrink="局部自适应融合",
    endpoint_texture="末段纹理",
    mid="中段纹理＋末段统计",
    early="早段纹理＋末段统计",
    first="首步纹理＋末段统计",
    candidate="首步纹理重叠投影",
    first_only="仅首步",
    input_texture="输入纹理",
    shifted_texture="纹理错位",
    entry="先修正输入再反向",
    shifted="移位引导",
    even="偶分量引导",
    direct="直接加正向残差",
    direct2="直接加双倍正向残差",
    end_one="末图加一次正向残差",
    end_mass="末图加理论累计量",
    end_rms="末图匹配实际改动",
    end_even="末图加偶分量",
    end_odd="末图加奇分量",
    bounded="末图局部均值限幅 12",
    local_off="去局部均值",
    tight="末图局部均值限幅 8",
)


def guidance(m):
    if m in ("wide120", "positive", "wide_positive", "wide", "short"):
        return "低噪残差逐步引导"
    if m in ("plain", "plain120", "direct20", "direct120", "sibling_plain", "shared", "paired"):
        return "无逐步引导"
    if m.startswith("end_"):
        return "末图一次"
    return "—"


def dc_results():
    source = "divide_conquer/results/mstar_test/"
    rows = index(table(LOCAL, source + "per_image.csv"), "variant", "group", "index")

    def right(x):
        return x["predictions"].split("|")[0] == x["label"]

    valid = []
    for (m, attack, i), x in rows.items():
        if m != "raw" or attack == "clean":
            continue
        c = rows[m, "clean", i]
        assert c["label"] == x["label"]
        if right(c) and not right(x):
            valid.append((attack, i))
    assert len(valid) == 583

    def totals(m, ok):
        assert sum(right(x) for (a, b, _), x in rows.items() if a == m and b != "clean") == int(ok)
        recovered = joint = strict = 0
        for attack, i in valid:
            x = rows[m, attack, i]
            base = rows["raw", attack, i]
            assert x["label"] == base["label"]
            if right(x):
                recovered += 1
                if float(x["rmse"]) < float(base["rmse"]):
                    joint += 1
                    strict += all(float(x[k]) > float(base[k]) for k in ("ssim", "edge", "bright"))
        return dict(eligible=len(valid), recovered=recovered, joint=joint, strict=strict)

    return totals


def reliability():
    supplement = dc_results()
    seen = {}
    for part in ["wide", "test", "additional_test", "brightness_test", "fidelity_test", "dc"]:
        file = "divide_conquer/results/mstar_test/summary.csv" if part == "dc" else ROOT + part + "/summary.csv"
        by = index(table(LOCAL, file), "variant", "group")
        for (m, cond), x in by.items():
            if cond != "attack_mean":
                continue
            c = by[m, "clean"]
            signature = (x["correct"], c["correct"], x["rmse"], x["ssim"])
            if (
                m in seen
                and seen[m][:2] == signature[:2]
                and all(abs(float(a) - float(b)) < 1e-5 for a, b in zip(seen[m][2:], signature[2:]))
            ):
                continue
            seen[m] = signature
            scores = {k: (by[m, a]["correct"], 200) for k, a in zip(TRI_KEYS, ("pgd", "fgsm", "autoattack"))}
            assert sum(int(v[0]) for v in scores.values()) == int(x["correct"])
            xtra = (
                supplement(m, x["correct"])
                if part == "dc"
                else dict(
                    eligible=x["eligible"],
                    recovered=x["recovered"],
                    joint=x["recovered_rmse"],
                    strict=x["recovered_all"],
                )
            )
            yield record(
                LOCAL,
                file,
                m + " / attack_mean",
                block="C7 残差引导与分区",
                method=NAMES[m],
                ds=LINEAR,
                cohort="局部可靠性 200 张",
                guide=guidance(m),
                attacks=TRI,
                n=600,
                ok=x["correct"],
                clean_n=200,
                clean_ok=c["correct"],
                initial=197,
                miss=c["broken"],
                **xtra,
                kind="SAR 适配" if part == "dc" or m in ("dc200", "top15") else "固定输入",
                note=(
                    "与 per_image.csv 逐图核对，严格联合含亮点 IoU" if part == "dc" else "严格联合含亮点 IoU"
                ),
                **images(x),
                **attacks_by_count(scores),
            )
    baseline = {
        x["source"]: x["clean"] for x in table(LOCAL, ROOT + "source_check/summary.csv") if x["method"] == "raw"
    }
    for part in ["source_check", "strength"]:
        file = ROOT + part + "/summary.csv"
        for x in table(LOCAL, file):
            r, m = x["source"], x.get("method", x.get("name"))
            if part == "strength" and m in ("direct120", "positive"):
                continue
            yield record(
                LOCAL,
                file,
                f"{r} / {m}",
                block="C7 残差引导与分区",
                method=NAMES[m],
                ds=LINEAR,
                cohort="局部可靠性 200 张",
                reader=READERS[r],
                guide=guidance(m),
                attacks=PGD,
                n=200,
                ok=x["correct"],
                pgd=pct(x["correct"], 200),
                clean_n=200,
                clean_ok=x["clean"],
                initial=baseline[r],
                miss=x.get("clean_broken", x.get("broken")),
                eligible=x.get("eligible"),
                recovered=x["recovered"],
                joint=x.get("recovered_rmse"),
                strict=x.get("recovered_all"),
                note="各模型自产生的固定 PGD 输入",
                **images(x),
            )


def adapt():
    for part in ("holdout", "recheck"):
        path = LR + "adaptive/" + part + "/"
        by = index(table(LOCAL, path + "summary.csv"), "method", "group")
        clean = index(table(LOCAL, path + "clean.csv"), "method", "reader")
        for (m, g), x in by.items():
            if g not in ("resnet18/three", "seven_conditions", "four_pgd", "seven"):
                continue
            rn = g == "resnet18/three"
            four = g == "four_pgd"
            sources = ["resnet18"] if rn else ["resnet18", "vit_tiny_patch16"] + ([] if four else ["vgg19"])
            count = int(x["n_ids"])

            def total(key):
                return sum(int(clean[m, r][key]) for r in sources)

            p = (
                attacks_by_count({a: (by[m, "resnet18/" + a]["correct"], count) for a in TRI_KEYS})
                if rn
                else {}
            )
            yield record(
                LOCAL,
                path + "summary.csv",
                f"{g} / {m}",
                block="C8 双路与纹理",
                ds=LINEAR,
                cohort="局部融合留出" if count == 200 else "额外 40 张",
                ids=count,
                reader=RN if rn else f"{len(sources)} 个来源模型",
                method=ADAPT[m],
                attacks=TRI if rn else ("两来源 PGD-20 · 4 与 8/255" if four else "七条件 · 4 与 8/255"),
                guide="低噪残差逐步引导"
                if m not in ("raw", "plain120", "direct63", "restart63")
                else guidance(m),
                n=count * int(x["draws"]),
                ok=x["correct"],
                adv=float(x["accuracy"]) * 100,
                clean_n=total("n"),
                clean_ok=total("final"),
                initial=total("original"),
                miss=total("broken"),
                eligible=x.get("eligible"),
                recovered=x.get("recovered"),
                joint=x.get("recovered_rmse"),
                strict=x.get("recovered_all"),
                note="干净统计对每个来源模型只计一次，严格联合含亮点 IoU",
                **images(x),
                **p,
            )


def mechanisms():
    for part in ("drift", "mechanism", "bounded"):
        drift = part == "drift"
        bounded = part == "bounded"
        file = PD + ("mechanism/bounded_summary.csv" if bounded else part + "/overall.csv")
        rows = table(PAIR, file)
        if not bounded:
            lookup = index(
                table(PAIR, PD + part + "/detail.csv"),
                "seed",
                "method",
                "route" if drift else "group",
                "reader",
            )
        clean = index([x for x in rows if x["group"] == "clean"], "seed", "method")
        for x in rows:
            scope = x["group"]
            if scope == "clean":
                continue
            if bounded and scope != "source":
                continue
            if scope not in (
                "main",
                "main_other",
                "extra",
                "extra_other",
                "source",
                "other",
                "resnet18",
                "vit_tiny_patch16",
            ):
                continue
            seed, m = x["seed"], x["method"]
            c = clean[seed, m]
            original = clean[seed, "raw"]
            repeat = seed in ("165010", "195010")
            note = "干净误改合计四个分类器。随机场 " + seed
            if not drift:
                note += "。按次统计，类别不均衡"
            extra = scope.startswith("extra")
            peer = scope.endswith("other")
            readers = ["mobilenet_v1", "vgg19"] if extra else ["resnet18", "vit_tiny_patch16"]
            reader = "MobileNet 与 VGG 来源" if extra else "ResNet-18 与 ViT 来源"
            if peer:
                reader = "另三模型均值"
                note += "。MobileNet 与 VGG 来源" if extra else "。ResNet-18 与 ViT 来源"
            if scope in readers:
                reader = READERS[scope]
                readers = [scope]
                c = lookup[seed, m, "clean", scope]
                original = lookup[seed, "raw", "clean", scope]
                note = "同一模型产生受扰图并读图。按判次统计。场 " + seed
            per = {}
            if not bounded:
                routes = TRI_KEYS[:1] if extra else TRI_KEYS
                scores = {}
                for a in routes:
                    selected = [
                        lookup[seed, m, r + "/" + a, k]
                        for r in readers
                        for k in (("resnet18", "mobilenet_v1", "vgg19", "vit_tiny_patch16") if peer else [r])
                        if not peer or k != r
                    ]
                    scores[a] = (sum(int(z["correct"]) for z in selected), sum(int(z["n"]) for z in selected))
                assert sum(p[0] for p in scores.values()) == int(x["correct"])
                assert sum(p[1] for p in scores.values()) == int(x["n"])
                per = attacks_by_count(scores) if not extra else {"pgd": pct(*scores[TRI_KEYS[0]])}
            kind = "事后对照" if bounded else ("迁移读图" if peer else "固定输入")
            if repeat:
                kind = "换场复测" if kind == "固定输入" else kind + " · 换场"
            guide = guidance(m)
            if not drift and m in (
                "wide",
                "other",
                "mean",
                "shrink",
                "endpoint_texture",
                "mid",
                "early",
                "first",
                "candidate",
                "first_only",
                "input_texture",
                "shifted_texture",
                "min40",
            ):
                guide = "低噪残差逐步引导"
            if m in ("wide", "plain"):
                guide = "低噪残差逐步引导" if m == "wide" else "无逐步引导"
            yield record(
                PAIR,
                file,
                f"{seed} / {x['group']} / {m}",
                block="D1 高亮保护" if drift else "D2 引导时机",
                method=(DRIFT if drift else MECH)[m],
                ds=LINEAR,
                guide=guide,
                reader=reader,
                cohort="配对第七批" if drift else ("配对第八批后 160 张" if bounded else "配对第八批"),
                ids=160 if bounded else 200,
                attacks=PGD if extra else TRI,
                n=x["n"],
                ok=x["correct"],
                adv=x.get("acc"),
                clean_n=c["n"],
                clean_ok=c["correct"],
                initial=original["correct"],
                miss=c.get("spoilt", c.get("clean_spoilt")),
                eligible=x.get("lost", x.get("wrong")),
                recovered=x.get("recover", x.get("recovered")),
                joint=x["joint"],
                strict=x.get("joint4"),
                kind=kind,
                note=note,
                **per,
                **images(x),
            )


def rows():
    yield from reliability()
    yield from adapt()
    yield from mechanisms()
