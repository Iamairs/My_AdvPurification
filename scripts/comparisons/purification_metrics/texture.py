"""CIFAR-10 paired reconstructions. Keep repeat fields and oracle interventions separate."""

from collections import defaultdict

from records import (
    CIFAR,
    PAIR,
    PD,
    PG,
    PG_KEYS,
    READERS,
    TRI,
    attacks_by_count,
    images,
    index,
    meta,
    record,
    table,
)

D = PD + "cifar_texture/"
F = D + "refine/"
A = F + "align/"
C = F + "channels/"
U = C + "luma/"
T = U + "stability/"
X = D + "transfer/"
MAIN = {"variance": "平均后补方差", "adaptive": "局部自适应融合", "middle": "中段纹理＋末段统计"}
NAMES = {
    "raw": "受扰输入（未处理）",
    "single": "单路 DDIM",
    "negative": "单路 DDIM（负场）",
    "mean": "正负双路平均",
    "average": "正负双路平均",
    "first": "首步纹理＋末段统计",
    "first_stats": "首步纹理＋首步统计",
    "anchor": "单独参考图 B",
    "core": "公共响应校正底图",
    "anchor_sharp": "单独参考图 B＋自身锐化",
    "mean_sharp": "双路平均＋自身锐化",
    "one_noise": "参考 B＋独立噪声",
    "core_fix": "公共底图＋局部校正",
    "simple": "参考 B＋0.15 × 双路均值位移",
    **MAIN,
}
TAGS = {
    "new": "① 响应校正＋补纹理",
    "fix": "② 局部亮度与对比度",
    "split": "③ 亮度与色差分开",
    "plain": "② 与 B 等权平均",
    "plain_sharp": "② 与 B 平均＋B 边缘",
    "own": "② 与 B 平均＋自身锐化",
    "moved": "② 与 B 平均＋错位边缘",
}
ORDER = [
    *list(NAMES)[:3],
    "mean",
    *MAIN,
    "first",
    "first_stats",
    "anchor",
    "core",
    *(m + "_" + tag for tag in TAGS for m in MAIN),
    "anchor_sharp",
    "mean_sharp",
]
EXTRAS = {
    F: dict(
        neg="纹理反号",
        shift="纹理错位",
        noise="等量同场噪声",
        aligned="有符号高频",
        square="噪声绝对值",
        samesign="按幅度再分配",
        lean="简化版",
        base="去补充纹理",
        half="只补一半方差",
        regain="按目标方差缩放",
        no_orth="去正交约束",
        flat="固定幅度对照",
        anchor="替换为参考 B",
        fixed="固定补偿",
        uniform="全图统一权重",
        equal="等总量固定权重",
        one="去额外外推",
        step="按补方差版本补纹理",
        swap="交换正负分支",
        direct="不外推",
        as_first="换首步纹理",
        as_end="换末步纹理",
        no_stats="去末段统计贡献",
        full_stats="只用末段统计",
        core="公共底图补纹理",
        no_blend="去统计重建",
        moved_time="时序位移错位",
    ),
    A: dict(
        half="局部半步",
        low="只调局部亮度",
        raw="输入作参照",
        shift="局部校正错位",
        bare="去补充纹理",
        bare_fix="去补充纹理后校正",
        noise="独立等量噪声",
        noise_fix="独立噪声后校正",
        old_fix="原版后校正",
        mix="① 与 B 平均",
    ),
    C: dict(
        light="只修亮度",
        colour="只修细尺度色差",
        uncorrected="去亮度扣减",
        opposite="反向扣减",
        raw="② 与输入平均",
        direct="替换全部色差",
        linear="亮度线性融合",
        low_order="一阶色差高通",
        shifted="修正错位",
        grey="只加参考亮度",
        denoise="混合后再预测",
        boost="再预测后外推",
        bare="去补充纹理",
        bare_fix="去补充纹理后校正",
        no_texture="③ 去补充纹理",
    ),
    U: dict(
        base="去纹理校正后与 B 平均",
        luma="补亮度纹理",
        half="补半幅亮度",
        colour="只补色差",
        full="补完整纹理",
        reversed="反号亮度",
        white="独立亮度噪声",
        shifted="错位亮度",
        no_fit="去局部拟合",
        small="半幅纹理",
        mix="校正前后亮度差",
        remove="去新增色差",
        project="输入局部回归",
        project_rev="回归反向",
        project_out="去中心回归",
        project_anchor="B 作回归参照",
        along="匹配回归能量",
        real="匹配 B 边缘",
        edge_half="半幅边缘",
        blend="亮度纹理与边缘各半",
        blend_shift="组合中边缘错位",
        blend_flipped="组合中边缘反号",
        blend_self="组合中自身边缘",
        blend_fit="组合去参考平均",
        blend_anchor="只用 B 组合",
        blend_noise="组合中替换噪声",
        plain_edge="平均后加半幅边缘",
        base_sharp="去纹理底图锐化",
        anchor_sharp="单独参考图 B 锐化",
    ),
    T: {},
}
TRANSFER = {
    **{f"t{i}": f"第 {i} 步纹理＋末段统计" for i in [1, 5, 10, 15, 20]},
    **{f"tex{i}_stat{j}": f"第 {i} 步纹理＋第 {j} 步统计" for i in [1, 10, 20] for j in [1, 10]},
    **{
        f"tex{i}_early_{k}": f"第 {i} 步纹理＋首步{v}"
        for i in [1, 20]
        for k, v in [("mean", "均值"), ("var", "方差")]
    },
    **{f"{k}{i}": f"补早晚差的{v}（{i}×{i}）" for i in [3, 5] for k, v in [("high", "细节"), ("low", "均值")]},
    "matched_low": "等能量平滑项",
    "moved_high": "错位细节",
    "reverse_high": "反号细节",
    "candidate": "首步纹理＋末段统计（3×3）",
    "late_reduce": "末步换入首步平行分量",
    "early_add": "首步换入末步平行分量",
    "late_shift": "末步错位替换",
    "early_shift": "首步错位替换",
    "early_scale": "首步只匹配总量",
    "late_scale": "末步只匹配总量",
    "base1_response20": "首步底图＋末步响应",
    "base20_response1": "末步底图＋首步响应",
    **{
        f"clean_{k}{i}": f"第 {i} 步换入干净{v}"
        for i in [1, 10, 20]
        for k, v in [("tex", "纹理"), ("stats", "统计")]
    },
}
SETS = {"new": "1001–1200", "audit": "1201–1400", "colour": "1401–1600", "dev": "历史 200 张"}
REPEAT = {"resample": "new", "audit_repeat": "audit", "colour_repeat": "colour", "oldfield": "dev"}
CASES = {F: "new", A: "audit", C: "colour"}


def name(folder, m):
    if m in NAMES:
        return NAMES[m]
    if folder == X:
        return TRANSFER[m]
    base, _, suffix = m.partition("_")
    return MAIN[base] + " · " + (TAGS[suffix] if suffix in TAGS else EXTRAS[folder][suffix])


def parts(folder):
    main = table(PAIR, folder + "overall.csv")
    detail = table(PAIR, folder + "detail.csv")

    def key(r):
        return r["case"], r.get("reader", "resnet18"), r["method"]

    def tag(r):
        return r.get("route", r.get("group"))

    clean = {key(r): r for r in main if tag(r) == "clean"}
    per = defaultdict(dict)
    for r in detail:
        if tag(r) != "clean":
            per[key(r)][tag(r)] = (int(r.get("ok", r.get("correct"))), int(r["n"]))
    for r in main:
        if tag(r) == "clean":
            continue
        case, reader, method = key(r)
        scores = per[key(r)]
        assert sum(v[0] for v in scores.values()) == int(r.get("ok", r.get("correct")))
        assert sum(v[1] for v in scores.values()) == int(r["n"])
        yield case, reader, method, r, clean.get(key(r)), clean[case, reader, "raw"], scores


def build(folder, case, reader, m, row, clean, raw, rates, *, block, cohort, note, kind, guided, file=None):
    guide = "低噪残差逐步引导" if guided else "无逐步引导"
    if m in ("raw", "anchor", "anchor_sharp", "one_noise") or (folder == U and m.endswith("_anchor_sharp")):
        guide = "不走反向轨迹"
    original = raw.get("ok", raw.get("correct"))
    details = {}
    if clean is not None:
        details = dict(
            clean_n=clean["n"],
            clean_ok=clean.get("ok", clean.get("correct")),
            initial=original,
            miss=clean["spoilt"],
        )
    if reader != "resnet18":
        note += "。攻击源固定为 ResNet-18，仅迁移读图"
    return record(
        PAIR,
        folder + (file or "overall.csv"),
        f"{case} / {reader} / {m}",
        block=block,
        method=name(folder, m),
        guide=guide,
        ds=CIFAR,
        cohort=cohort,
        kind=kind,
        ids=600 if file else 200,
        attacks=PG if set(rates) == set(PG_KEYS) else TRI,
        reader=READERS[reader],
        ok=row.get("ok", row.get("correct")),
        n=row["n"],
        adv=row["acc"],
        eligible=row["lost"],
        recovered=row["recovered"],
        joint=row["joint"],
        strict=row.get("all3", row.get("joint_all")),
        note=note,
        **details,
        **images(row),
        **attacks_by_count(rates),
    )


def rows():
    new = meta(PAIR, F + "new.json")
    off = meta(PAIR, F + "unguided.json")
    assert new["guided"] and not off["guided"]
    assert all(
        new[k] == off[k] for k in ("ids", "labels", "images", "field", "network", "level", "schedule", "seed")
    )
    assert new["level"] == 100
    cases = [meta(PAIR, folder + case + ".json") for folder, case in CASES.items()]
    assert len(set().union(*(set(row["ids"]) for row in cases))) == 600
    for folder, case in CASES.items():
        repeat = next(k for k, v in REPEAT.items() if v == case)
        a, b = (meta(PAIR, folder + s + ".json") for s in (case, repeat))
        assert a["field"] != b["field"] and a["guided"] and b["guided"]
        assert all(a[k] == b[k] for k in ("ids", "images", "labels", "network", "level"))
    # Consolidate exactly the same primary scores repeated in the later reports.
    pool = {}
    seen = {}
    singles = []
    for folder in (F, A, C, T, U):
        for case, reader, m, row, clean, raw, rates in parts(folder):
            base = REPEAT.get(case, case)
            is_main = m in ORDER
            if is_main:
                k = case, reader, m
                if k in seen:
                    prev = seen[k]
                    assert row["ok"] == prev["ok"] and row["joint"] == prev["joint"]
                    assert abs(float(row["rmse"]) - float(prev["rmse"])) < 2e-5
                    continue
                seen[k] = row
            if case in ("new", "audit", "colour", "resample", "audit_repeat", "colour_repeat") and is_main:
                pool[case, reader, m] = (rates, row, clean)
            guided = case != "unguided"
            if not guided and m in ("raw", "anchor", "one_noise"):
                continue
            dataset = SETS.get(base, SETS["new"])
            repeat = case in REPEAT
            block = {
                "new": "A1 开关引导",
                "unguided": "A1 开关引导",
                "audit": "A3 局部校正",
                "colour": "A4 分通道校正",
                "dev": "A7 三攻击开发",
            }[base]
            kind = "开发" if base == "dev" else ("换场复测" if repeat else "固定输入")
            note = "100 档 DDIM-20。" + ("同批换随机场" if repeat else "主随机场")
            if m in ("anchor", "anchor_sharp", "one_noise"):
                note = "同一扩散网络在索引 35 对输入作零随机场预测，未使用配对原图"
            if not is_main:
                # The same short tag, e.g. half, has a different meaning in each round.
                topic = {F: "① 响应", A: "② 局部", C: "③ 色差", U: "④ 亮度"}[folder]
                block = "A8 消融 " + topic
                kind = "事后对照" if folder == U else "消融"
            elif m.endswith(("_plain", "_sharp", "_own", "_moved")) or folder == T:
                kind = "事后对照"
            if m == "raw":
                note = "同批未净化的固定输入"
            if repeat:
                note += "。重复使用原片"
                if kind != "换场复测":
                    kind += " · 换场"
            if is_main and folder == T and m.endswith("_fix"):
                note += "。后续回算"
            rec = build(
                folder,
                case,
                reader,
                m,
                row,
                clean,
                raw,
                rates,
                block=block,
                cohort=dataset,
                note=note,
                kind=kind,
                guided=guided,
            )
            # Later retrospective controls share the original images but are not blind tests.
            rank = ORDER.index(m) if is_main else 99
            key = (block, reader != "resnet18", reader, repeat, kind == "事后对照", rank, guided, case, m)
            singles.append((key, rec))
    # Verify that every aggregated result equals the counts in its three archival batches.
    combined = table(PAIR, T + "combined.csv")
    clean = index([x for x in combined if x["group"] == "clean"], "case", "reader", "method")
    for row in combined:
        if row["group"] != "fixed":
            continue
        case, reader, m = (row[x] for x in ("case", "reader", "method"))
        primary = case == "primary"
        batch = ("new", "audit", "colour") if primary else ("resample", "audit_repeat", "colour_repeat")
        scores = [pool[c, reader, m] for c in batch]
        for col in ("ok", "n", "lost", "recovered", "joint", "all3"):
            assert int(row[col]) == sum(int(z[1][col]) for z in scores), (case, m, col)
        for col in ("rmse", "ssim"):
            assert abs(float(row[col]) - sum(float(z[1][col]) for z in scores) / 3) < 2e-6
        clean_row = clean[case, reader, m]
        for col in ("ok", "n", "spoilt"):
            assert int(clean_row[col]) == sum(int(z[2][col]) for z in scores)
        rates = {k: tuple(sum(x) for x in zip(*(z[0][k] for z in scores))) for k in PG_KEYS}
        note = ("三批主场" if primary else "同三批换场") + "。按原图合并，包含既有选型样本。无三批无引导结果"
        rec = build(
            T,
            case,
            reader,
            m,
            row,
            clean_row,
            clean[case, reader, "raw"],
            rates,
            block="A2 三批汇总",
            cohort="1001–1600",
            note=note,
            kind="事后汇总" if primary else "换场复测",
            guided=True,
            file="combined.csv",
        )
        singles.append(
            (("A2", reader != "resnet18", reader, not primary, False, ORDER.index(m), True, case, m), rec)
        )
    for _, rec in sorted(singles, key=lambda x: x[0]):
        yield rec
    for folder in (X, D):
        for case, reader, m, row, clean, raw, rates in parts(folder):
            if case == "plain" and m == "raw":
                continue
            time = folder == X
            old = not time or case == "dev"
            repeat = case == "repeat"
            oracle = row.get("kind") == "oracle"
            level = {"level70": 70, "level120": 120}.get(case, 100)
            kind = (
                ("离线真值干预 · 换场" if repeat else "离线真值干预")
                if oracle
                else ("换场复测" if repeat else ("开发" if old else "固定输入"))
            )
            note = f"{level} 档 DDIM-20" + ("。同批换场" if repeat else "")
            if oracle:
                note += "。使用配对干净原图，只做机制诊断，不可用于推理"
            item = build(
                folder,
                case,
                reader,
                m,
                row,
                clean,
                raw,
                rates,
                block="A5 取纹理时刻" if time else "A6 档位与引导",
                cohort=SETS["dev"] if old else "801–1000",
                note=note,
                kind=kind,
                guided=case != "plain",
            )
            if not time:
                item["method"] = f"{level} 档 · " + item["method"]
            yield item
