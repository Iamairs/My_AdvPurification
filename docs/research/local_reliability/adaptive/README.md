# 用同一扩散模型恢复 SAR 图像的局部对比度

[实验记录与文献](实验记录.md) · [主表](holdout/summary.csv) · [配对区间](holdout/paired.csv) · [干净图误改](holdout/clean.csv) · [额外 40 张复核](recheck/summary.csv) · [上轮正向引导](../README.md)

**本轮建议保留固定 120 档局部融合，作为减少净化失真的方案。** 在 200 张新原片、七组既有攻击上，局部融合相对同权重正向引导，1400 次的 RMSE 和 SSIM 都同时改善。来源分类器从 1305/1400 到 1299/1400。准确率差 −0.43 个百分点，按原片配对的 95% 区间为 [−1.79, +0.86]。图像仍比受扰输入偏离原片更远。当前没有证明真实散射结构已经恢复。

## 200 张留出原片

MSTAR 线性幅度版，每类 20 张。下表三种固定攻击均针对 ResNet-18，预算为 8/255。各攻击列和干净列为正确数，其他读者一列表示 MobileNet V1、VGG19 和 ViT-Tiny 读取同一张净化图后的平均准确率。最后四列在三个攻击条件的 600 次判读上计算。RMSE 以 0 到 255 灰度表示，图像指标均对照干净原片。

| 处理 | 干净 | PGD-20 | FGSM | AutoAttack | 来源准确率 | 其他读者 | RMSE ↓ | SSIM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 输入 | 196 | 0 | 2 | 0 | 0.33% | 41.39% | 7.35 | 0.9015 |
| 配对扩散，无引导 | 195 | 173 | 161 | 178 | 85.33% | 91.50% | 18.48 | 0.4655 |
| 原正向 120 | 195 | 197 | 196 | 197 | 98.33% | 94.28% | 20.60 | 0.3805 |
| 两路平均 | 80 | 76 | 77 | 77 | 38.33% | 58.83% | 13.38 | 0.5844 |
| 平均后补方差 | 194 | 194 | 191 | 194 | 96.50% | 94.11% | 13.94 | 0.6471 |
| **固定 120 档局部融合** | 193 | 195 | 193 | 196 | **97.33%** | **95.06%** | **17.53** | **0.4811** |
| 60 / 120 自适应融合 | 197 | 196 | 188 | 193 | 96.17% | 95.94% | 13.44 | 0.6664 |

- **固定局部融合**相对原正向引导，主表少对 6 次，差 −1.00 个百分点 [−2.50, +0.17]，达到本轮预设的分类损失和保真折中标准。最亮 1% 位置的 IoU 从 0.687 提至 0.822，边缘余弦从 0.534 提至 0.659。ResNet-18 原本正确的干净图有 6 张被误改，原方案为 3 张。
- **跨来源**要看受攻击的模型自己读取结果。VGG19 的 PGD-20 从 187/200 到 192/200，差的区间跨零。ViT 8/255 从 163 到 162，4/255 从 169 到 166。ViT 两档和 ResNet-18 的 FGSM 单项均未达到预设标准。
- **自适应分配**在各组保持相同强档数的随机分配下，七组期望对 1253.36 次。实际判对 1277 次，低于固定融合 120 的 1299 次。ViT 的 4/255 组只挑中了 18 张受益图中的 7 张。弱攻击和干净图都会有较低的扩散响应，这个信号不适合作为关闭净化的依据。[逐图选档](holdout/signals.csv) · [按来源分解](figures/selection.png) · [同额对照与事后上限](holdout/selection.csv)

![各来源与基线的配对变化](figures/effects.png)

## 机制

只加载一份已完成配对微调的 `direct75_120` EMA 权重。对每张输入生成一个高斯场，对其取正负号，分别得到两条完整净化轨迹。两条轨迹都在时标 1 做一次低噪观测，用该符号对应的修正方向引导全部 20 个 DDIM 时刻。固定 120 档时，两条路径均从时标 119 开始。推理不使用分类器、标准原片、目标位置、方位或标签。

1. **为什么不能直接平均**。两路平均抵消了部分与随机场符号相关的纹理，主表平均局部标准差从 16.82 降至 8.49。干净原片自身为 16.89。只用两路末图估计的方差恢复对比度，主表从 230/600 回到 579/600。干净输入也从 80/200 回到 194/200。局部对比度的变化本身就能造成大范围误判。
2. **为什么保留部分半差**。两张末图局部反相关时，平均会抵消两张图中都有的起伏幅度。对 5×5 窗内的均值图和半差图，计算半差方差超过均值图方差的正部，再除以两者方差之和。用该比值保留部分半差，随后按两路平均局部方差缩放起伏。相对平均后只补方差，七组多判对 26 次，但 RMSE 增加 3.70。这是分类与失真的取舍。[方差恢复](../../../../src/advpur/research/local_reliability/moment_restore.py) · [局部半差](../../../../src/advpur/research/local_reliability/shrinkage.py)
3. **为什么不能照抄输入的亮暗分布**。在已经用于开发的 40 张历史原片、四组固定攻击上，将干预后的每幅图与基准图之间的 RMS 匹配。换回受扰输入的局部均值只判对 79/160，将同一均值变化错位后判对 135/160，换回标准差判对 139/160。空间对应关系很重要。纹理方向也能携带攻击影响，不能断言攻击只存在于均值。[等幅干预](intervention/summary.csv) · [纹理交换](direction/summary.csv)

![干预和复核](figures/mechanism.png)

## 中段纹理的小样本复核

时标 63 是第 10 个反向时刻。先保存该时刻两路干净估计的均值图，取其局部标准化纹理方向。继续走完两路，用末图提供局部均值和平均局部方差，再重建每个窗口的中心像素。该版本和固定局部融合使用同一权重，各需 42 次 U-Net 前向。[实现](../../../../src/advpur/research/local_reliability/trajectory_texture.py) · [时标对照](trajectory/summary.csv)

单独选了另 40 个原片。ResNet-18 和 ViT 各自的 PGD-20 在 8/255 和 4/255 两档共 160 次。中段纹理判对 141 次，正向基线 140 次，RMSE 从 20.43 降至 14.25，SSIM 从 0.383 提至 0.616。准确率差的区间为 [−3.125, +5.00] 个百分点，**未通过预先设定的下界高于 −3 的要求**。加入 VGG19 PGD、ResNet-18 FGSM 和 AutoAttack 后从 257/280 到 253/280。这批只用于复核，未与首轮 200 张合并。

在同一时标，直接对输入加噪预测后取纹理为 108/160，沿用相同引导的直接观测为 130/160，路径中段取纹理为 141/160。这三个对照都使用两路末图统计，均需完整扩散。轨迹历史影响了判读，同时也增加了相对输入直接观测的失真。[预留组配对差](recheck/paired.csv) · [干净误改](recheck/clean.csv)

## 图像能证明什么

在留存浮点图的两组 PGD 上，对同一原片和同一随机场分别净化干净输入与受扰输入。正向引导仅处理干净图产生的均方误差，就相当于受扰图净化后总均方误差的约 96%。局部融合降低了这部分改动，但受扰后两张输出之间的差异反而增大。即使按 9×9 窗口比较局部幅度均值，固定融合也只在 ResNet-18、ViT 各自的 1/200、11/200 张上优于受扰输入。[误差分解](holdout/decomposition.csv) · [各尺度对照](holdout/multiscale.csv)

![干净图重建误差与局部保真](figures/fidelity.png)

下面的 ViT PGD-20 例子按局部融合和正向引导的对错组合各取首例。与原正向引导相比，第 40 号由 T72 改回 2S1，第 3 号从正确的 BTR60 被改成 BTR70。两张的 RMSE 都降低了。[选样编号](figures/vit.json) · [ResNet-18 实例](figures/pgd.png) · [干净图实例](figures/clean.png)

![ViT 的成功与失败实例](figures/vit.png)

## 使用和复算

项目根目录运行以下命令。只复算统计需要 Python 3.10 以上及 NumPy。已用 Git 导出的逐图表、历史协议和四个脚本在隔离目录内验证，未使用本地权重或 GPU。

```powershell
$s = "scripts/research/local_reliability/adaptive"
python "$s/analyze.py" --verify
python "$s/decomposition.py" --verify
python "$s/verify_development.py"
python "$s/recheck_analysis.py" --verify
```

单图推理需要 [线性幅度包](../../../../configs/common/mstar_linear.yaml) 和 [训练记录](../../diffpure/mstar_linear/results/training.json) 指向的配对权重。输入为 128×128 的单通道线性图像，PNG 或 [0,1] 浮点 NPY。命令默认使用 CPU，输出保留浮点 NPY、PNG 预览和模型摘要。统计评价使用浮点图。每次请使用不同的输出目录。

```powershell
python scripts/research/local_reliability/purify.py --input data/raw/MSTAR_Linear_Bundle/data/mstar_soc/val/2S1/HB19456.png --output outputs/local_reliability/example_local120 --method local120
```

| 单图参数 | 对应处理 | U-Net 前向数 |
|---|---|---:|
| wide120 | 主表 positive120 的正向 120 档，旧入口计算四次低噪观测 | 24 |
| contrast120 | 平均后补方差 | 42 |
| local120 / local60 | 固定 120 或 60 档的局部融合 | 42 |
| adaptive | 先用时标 12 做正负诊断，选定后只走一个起点的两路轨迹 | 44 |
| path63 | 使用时标 63 的中段纹理和 120 档两路末图统计 | 42 |

[选档与推理](../../../../src/advpur/research/local_reliability/routing.py) 保留选定分支对输入的梯度。硬分界处不可导。单图 CLI 用于导出。只对既有固定攻击缓存做净化恢复，未评估针对完整随机防御的自适应攻击。只使用一个随机种子。原片 ID 不重叠不代表采集序列或目标实例独立。图像和分类统计只针对当前线性版、权重与条件。

### 从本地资源重新运行

使用项目环境和同版本数据、权重与攻击缓存。[主表配置](../../../../configs/research/local_reliability/adaptive.yaml) · [样本与模型核对](../../../../scripts/research/local_reliability/adaptive/cohort.py) · [统计定义](../../../../scripts/research/local_reliability/adaptive/analyze.py) · [指标实现](../../../../src/advpur/research/diffpure/reference_mechanism/image_measures.py)。在共享机器检查现有作业，将 `CUDA_VISIBLE_DEVICES` 设为一张空闲物理卡的 UUID。按顺序运行。已有主表缓存将先校验输入和代码版本。下面的命令会重新写入对应统计文件。

```powershell
$s = "scripts/research/local_reliability/adaptive"
foreach ($step in "holdout", "export", "analyze", "recheck", "recheck_analysis") {
    python "$s/$step.py"
    if ($LASTEXITCODE -ne 0) { throw "$step failed" }
}
python "$s/decomposition.py" --export
python "$s/figures.py" --examples
python -m pytest -q tests/research/local_reliability tests/research/divide_conquer/test_sampler.py
```

开发组另外依赖[上一轮已校验的本地实验缓存](../README.md)。保留缓存时用 `direction.py`、`intervention.py`、`trajectory.py` 分别检查纹理方向、等幅替换和中间时刻。绘图需要 Matplotlib 和中文字体。原始张量、训练权重和整批图片不提交。

- [首批逐图表](holdout/per_image.csv.gz) 的预测按 ResNet-18、MobileNet V1、VGG19、ViT-Tiny 排列。用 `index` 对应 [协议](holdout/protocol.json) 的 `identity.cohort.ids`。补充复核使用自己的 [协议](recheck/protocol.json) 和 [逐图表](recheck/per_image.csv)。
- `summary.csv` 的 `accuracy` 对应该攻击来源，`others` 是另三个模型的平均，`all_four` 是四者同时正确的比例。干净组默认展示 ResNet-18，全部读者另见 `clean.csv`。误改和改对均按原片计数。
- `paired.csv` 为左侧减右侧，区间先在相同原片上平均攻击，再按类别配对抽样 10000 次。主标准应用于以正向引导为基准的指定比较，同时要求准确率差下界高于 −0.03、SSIM 差下界大于零且 RMSE 差上界小于零。未对多次比较校正。选档对照使用 `selection.csv` 的 `gain_lo`、`gain_hi`，每次重采样重估强档比例。
