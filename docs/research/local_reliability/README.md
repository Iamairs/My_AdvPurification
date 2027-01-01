# MSTAR 上的扩散响应、残差引导与局部保真

[实验记录与文献](实验记录.md) · [研究代码](../../../src/advpur/research/local_reliability/) · [执行脚本](../../../scripts/research/local_reliability/) · [配置](../../../configs/research/local_reliability/) · [测试](../../../tests/research/local_reliability/) · [上一轮 Divide and Conquer](../divide_conquer/)

## 新留出结果

[两路扩散的局部对比度恢复与中段纹理](adaptive/) · [实验记录](adaptive/实验记录.md) · [分组效果](adaptive/figures/effects.png) · [ViT 成败实例](adaptive/figures/vit.png)

另取 200 个原片，固定正向 120 档和同权重局部融合。ResNet-18 三种固定攻击分别判对 590/600 和 584/600，局部融合的 RMSE 从 20.60 降至 17.53，SSIM 从 0.3805 升至 0.4811。自适应选档在弱攻击上漏选，暂不推荐作主方法。额外 40 个原片验证了利用中段纹理能进一步减小误差，分类保持仍有不确定性。**下文原有实验使用前一批样本，数据分开报告。**

## 原始研究结论

**优先保留 120 档同模型残差引导，用作跨来源分类恢复的对照。** 同一份 direct75_120 权重、相同随机场、同样 20 个反向时刻，只增加低噪残差引导。ResNet-18 三种固定攻击从 529/600 提至 584/600。换成针对 ViT-Tiny 的固定 PGD-20 后，由 ViT 自己读取，从 137/200 提至 178/200。**代价是图像失真增加**，前一组全部 600 个输入的 RMSE 都上升，SSIM 都下降。干净图输入也会产生较大改动。

**20 档的高准确率受攻击来源限制。** 用 direct75_20 做相同形式的引导，ResNet-18 三攻击判对 592/600，ViT 自身 PGD-20 仅判对 58/200。用其他分类器读取这些 ViT 受扰图的净化结果，平均准确率仍达 96.33%。只换读图模型会漏掉这个失败情形。

![不同攻击来源与读图模型](figures/sources.png)

[ViT 判对与改错实例](figures/source_cases.png) · [固定起点和权重对照](results/strength/summary.csv) · [120 档的三种攻击](results/wide/summary.csv) · [误差分解](results/wide/decomposition.csv)

**20 档上的权重交换说明了修正从何而来。** 保持同一噪声场和完整 20 步反向采样，只在低噪预测处使用配对训练的权重，三种固定攻击平均准确率为 95.50%。只在反向过程中使用配对权重则为 17.50%。两处共用同一份配对权重可达 98.67%。这说明配对训练在低噪预测中提供的修正方向，是当前分类恢复的关键条件。

**分类恢复与原片保真需要分开看。** 同一份 20 档配对 U-Net 做正向残差引导，能让 583 个原片正确、受扰后错误的输入中的 580 个恢复正确分类，但这 580 张的像素 RMSE 无一低于受扰输入。更保守的两倍弱修正判回 409 个，其中 402 个 RMSE 下降，230 个同时改善全部四项图像指标。本轮没有证明已经恢复了真实物理散射结构。

## 主结果

每个攻击列均为 200 张相同原片的正确数。攻击均针对冻结的线性包 ResNet-18，预算为 [0,1] 空间的 8/255。其他读者是 MobileNet V1、VGG19、ViT-Tiny 读取同一幅净化图的平均准确率。图像指标在三组受扰输入上对照各自干净原片计算，RMSE 按 0 到 255 灰度计。

| 处理 | 干净 | PGD-20 | FGSM | AutoAttack | 三攻击平均 | 其他读者 | SSIM ↑ | RMSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原输入 | 197 | 0 | 8 | 0 | 1.33% | 43.67% | 0.9016 | 7.34 |
| D&C 原档的 SAR 适配 | 197 | 85 | 65 | 100 | 41.67% | 81.83% | 0.4833 | 19.03 |
| D&C 注意力最高 15% | 199 | 118 | 95 | 131 | 57.33% | 84.72% | 0.4486 | 20.60 |
| D&C 扩散响应最高 15% | 197 | 125 | 98 | 141 | 60.67% | 88.89% | 0.4612 | 19.02 |
| D&C 局部平均幅度最低 15% | 196 | 132 | 118 | 141 | 65.17% | 88.50% | 0.4655 | 19.08 |
| 干净先验统一 200 档 | 197 | 161 | 152 | 172 | 80.83% | 90.56% | 0.3384 | 22.40 |
| 旧配对 120 档 | 195 | 179 | 169 | 181 | 88.17% | 92.50% | 0.4667 | 18.58 |
| **同权重 120 档残差引导** | 195 | 195 | 194 | 195 | **97.33%** | 95.11% | 0.3825 | 20.69 |
| 普通配对 20 档 | 198 | 7 | 20 | 19 | 7.67% | 87.06% | 0.8451 | 8.94 |
| 两倍跨尺度弱修正 | 198 | 146 | 128 | 145 | 69.83% | 91.83% | 0.9215 | 6.29 |
| 弱修正加暗区高斯噪声 | 198 | 179 | 176 | 184 | 89.83% | 93.44% | 0.8878 | 7.20 |
| 弱修正加暗区轨迹半差 | 197 | 182 | 168 | 178 | 88.00% | 94.22% | 0.8981 | 6.96 |
| 正负均值残差引导 | 197 | 188 | 195 | 186 | 94.83% | 95.17% | 0.8045 | 9.87 |
| 正向残差只加到末图 | 198 | 195 | 195 | 194 | 97.33% | 96.22% | 0.7792 | 10.70 |
| **20 档正向残差逐步引导** | **198** | **198** | **198** | **196** | **98.67%** | **96.56%** | **0.7506** | **11.57** |

D&C 和统一 200 档使用只看过干净图的 shared。表中两种 120 档处理均使用 direct75_120，从普通配对 20 档往下均使用 direct75_20。**20 和 120 指初始噪声档位**，两条完整路径都使用 20 个反向时刻。两种配对权重都从 shared 独立微调 4000 步，训练使用 2334 张训练原片及对应的 ResNet-18 PGD-10，批内受扰和干净比例为 6∶2。新方案和已训练基线都复用现有权重，没有重新生成攻击或训练分类器。表中选取代表性方法，所有消融见后文数据索引。

![20 档净化准确率和误差分解](figures/overview.png)

## 单独改变攻击来源与起始噪声

两种固定 PGD-20 由各自的源分类器判读，均用上表同一批 200 张原片。下表只包含 PGD-20。ViT 来源不并入前表的三攻击均值。两种权重都没有用过 ViT 生成的训练配对。

| 配对权重 | 起点 | 残差引导 | ResNet-18 自身 | ViT-Tiny 自身 | ViT 输入的 SSIM | ViT 输入的 RMSE |
|---|---:|---|---:|---:|---:|---:|
| direct75_20 | 20 | 有 | 198 | 58 | 0.7715 | 11.21 |
| direct75_120 | 20 | 无 | 34 | 11 | 0.8593 | 8.60 |
| direct75_120 | 20 | 有 | 189 | 107 | 0.7698 | 11.15 |
| direct75_120 | 120 | 无 | 179 | 137 | 0.4714 | 18.53 |
| direct75_120 | 120 | 有 | 195 | 178 | 0.3894 | 20.60 |

只换权重、保留 20 档引导，ViT 从 58 增至 107。继续固定权重和低噪探针，改用 120 档入口及其时间表，增至 178。单独在 120 档比较有无引导，ResNet-18 净增 16 张，ViT 净增 41 张。ViT 读原片与 120 档引导后的干净图都对 184 张，后者改错 11 张也改对 11 张。不要只看净变化。

120 档引导相对无引导，原片输入自身的重建均方误差增加 72.04，三攻击总均方误差增加 83.08，单位为灰度平方。约 87% 的增量在处理干净图时也会出现。模型减弱了原扰动方向上的误差，却引入了更多其他方向的变化。下文的引导与权重消融主要针对 20 档。

## 如何理解干预结果

1. **D&C 可以换选区，复杂定位的必要性不足。** 固定 shared、15% 面积、200/100 档、前跳与随机流，用 40、100 时标的同场正负预测衡量跨尺度一致变化。高响应区域仅覆盖原扰动能量的约 14.76%，未显示明显富集。它很少覆盖强返回位置，最亮 1% 的 IoU 由注意力的 0.5607 提至 0.7182。只按输入局部平均亮度选暗区已达 0.7173，分类更高。不能把选区理解成已知的攻击位置。
2. **同一模型可以提供修正和生成图像。** 输入 $y$，固定高斯场 $z$，在时标 1 预测 $D_1(y,z)$，噪声标准差约 1.89 个灰度单位。记 $d=D_1(y,z)-y$。用相同 $z$ 从时标 $T=19$ 或 $119$ 开始，沿 20 个时刻的网格走到 0。在每一步把干净估计加上 $(\sigma_t/\sigma_T)^{1/2}d$，裁剪并重新计算隐含噪声。20 档直接实现共 21 次 U-Net 前向。120 档沿用正负场和两个低噪时标的消融实现，共 24 次，最终只采用时标 1 的正向残差。输入不需标签、模板、分类器、目标位置、方位角或干净参考。低噪预测在反向采样前单独计算一次，随后每步沿用同一个方向。
3. **修正方向和随机成分的作用不同。** 正负场的稳定残差与原扰动平均余弦约 −0.64。只平移稳定分量，分类从 98.67% 降至 26.83%。保留稳定分量，把另一部分换成等强的入口高斯场，分类为 98.83%。全换成同等强度的高斯场则只有 36.50%。额外的随机成分有效，其具体纹理没有体现独特优势。
4. **完整反向过程有收益，逐步引导只占一部分。** 同一正向残差单独加到输入为 3.17%，放大两倍为 82.00%，加到普通 20 步末图为 97.33%，每步施加为 98.67%。逐步相对末图多判对 8 次，配对差 +1.33 个百分点，95% 区间 [+0.33, +2.50]。相应 RMSE 增加 0.87。两条正负轨迹的像素平均将 RMSE 降至 7.05，分类降至 58.67%，误改了 26 张原本正确的干净图。
5. **限定改动位置有取舍。** 弱修正图加暗区高斯的 RMSE 为 7.20，低于受扰输入，SSIM 略低。对照亮区高斯，准确率高 15 个百分点。对照全图高斯只高 2.17 个百分点，区间 [−0.50, +4.83]。暗区加正的常数能把原分类器推到 91.50%，但 ViT-Tiny 只剩 62.67%。因此研究上应同时保留独立分类器、配对真值和亮暗控制。

![对照权重、残差和噪声位置](figures/mechanism.png)

[选区比较图](figures/positions.png) · [D&C 掩码及实例](figures/masks.png) · [完整引导成功与失败](figures/cases.png) · [暗区和亮区对照实例](figures/positions_cases.png)

## 适用范围

线性幅度 MSTAR，单通道 128×128。测试每类 20 张，3 种攻击合计 600 个输入，共享 200 张原片，每批 10 张。种子 101010 加批号，只有一个随机场，正负号为同一场的两次变换。验证为 100 张 PGD-10，种子 90000 加批号。对照按原片、类别和随机场配对重采样 10000 次。AutoAttack 有 3 张输入无变化，保留分类计数，原扰动投影分母为 597。

测试片在历史研究中已经看过，追加干预也使用了同一批原片。区间未做多重比较校正。本轮不做第二种子、CIFAR 或自适应攻击，测量固定分类器攻击后的恢复。另在相同 200 个 ID 上检查了 ViT-Tiny 来源的 PGD-20。结果无法说明针对完整随机防御的鲁棒性、未检查的攻击来源或其他 SAR 数据集上的效果。硬选区在离散排序处不可导。可微路径通过的梯度检查不等于白盒攻击评估。


## 直接使用

[单图脚本](../../../scripts/research/local_reliability/purify.py) 只需现有环境和 [训练记录](../diffpure/mstar_linear/results/training.json) 指向的单份 EMA 权重。`wide120`、`direct120`、`contrast120`、`local60`、`local120`、`adaptive` 和 `path63` 选用 direct75_120，其余选用 direct75_20。项目根目录运行以下例子。默认 CPU，使用 GPU 时设好一张可见物理卡的完整 UUID 并指定 `--device cuda`。该脚本不访问攻击缓存或读图分类器。

```powershell
python scripts/research/local_reliability/purify.py --input data/raw/MSTAR_Linear_Bundle/data/mstar_soc/val/2S1/HB19456.png --output outputs/local_reliability/example_wide --method wide120
python scripts/research/local_reliability/purify.py --input data/raw/MSTAR_Linear_Bundle/data/mstar_soc/val/2S1/HB19456.png --output outputs/local_reliability/example --method positive
```

输入可为 8 位单通道 PNG 或 [0,1] 浮点 NPY，需采用匹配的线性幅度表示。输出目录保留 `purified.npy`、`preview.png` 和 `inference.json`。评价应使用浮点输出。CPU 与 GPU 的随机数、单图与整批的随机流都可能不同。这里的示例用于验证推理，无法替代固定分批的表格复现。

| 参数 | 方法 | 单张图 U-Net 调用数 |
|---|---|---:|
| wide120 | 120 档逐步引导，通用实现用四次探针重组正向残差 | 24 |
| direct120 | 配对 120 档，无引导 | 20 |
| local120 / local60 | 固定起点，保留部分局部半差并恢复对比度 | 42 |
| contrast120 | 两路平均后恢复局部方差 | 42 |
| adaptive | 同场正负观测选择 60 或 120 档，再做局部融合 | 44 |
| path63 | 从 120 档出发，使用第 10 个时刻的纹理方向和末图的局部统计 | 42 |
| positive | 20 档，同一 U-Net 一次低噪预测和 20 步反向引导 | 21 |
| direct20 | 配对基线 | 20 |
| single | 正负均值残差引导，复用通用探针实现 | 24 |
| end_plus | 普通 20 步完成后加一次正向残差，复用通用探针实现 | 24 |
| double_probe | 两倍跨尺度弱修正 | 4 |
| dark_noise | 弱修正加暗区高斯 | 4 |
| dark | 弱修正加暗区正负轨迹半差 | 44 |
| symmetric | 独立正向与镜像两条轨迹的像素平均 | 42 |

在项目代码中，120 档使用 [apply](../../../scripts/research/local_reliability/purify.py) 中的 `wide120` 方案，20 档正向引导的入口为 [positive_only](../../../src/advpur/research/local_reliability/refinement.py)，传入 [Purifier](../../../src/advpur/research/local_reliability/sampler.py)、[0,1] 图像与同形状的标准正态场。需要输入梯度时直接调用函数，单图 CLI 只导出推理结果。其余对照见 [权重交换](../../../src/advpur/research/local_reliability/coupling.py) 和 [保真修正](../../../src/advpur/research/local_reliability/fidelity.py)。

## 数据和复现顺序

只查看结果或检查统计不需要模型和 GPU。运行下列第一条仅使用 Python 标准库。绘制比较图需要项目环境、Matplotlib 和中文字体。实例图另需本地末图缓存。

```powershell
python scripts/research/local_reliability/verify.py
python scripts/research/local_reliability/figures.py --tables-only
python -m pytest -q tests/research/local_reliability tests/research/divide_conquer/test_sampler.py
```

从原始资源重算时，使用 [线性幅度包](../../../configs/common/mstar_linear.yaml)、[已训练权重及训练配对](../diffpure/mstar_linear/results/training.json)、[固定攻击资源和读者](../diffpure/mstar_linear/cross_attack/results/protocol.json)。已有缓存会校验原片、资源、代码、浮点策略和张量身份。每个脚本在上一个退出后运行。以下命令从项目根目录执行，先检查共享机器负载，将 `CUDA_VISIBLE_DEVICES` 设置为所选物理卡的完整 GPU UUID。本轮使用 GPU 1，复现时按实际空闲情况选择。

```powershell
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv

# 如果已经有本项目 D&C 的完整线性 MSTAR 对照，可以跳过下面两条。
python scripts/research/divide_conquer/mstar.py --split pilot --plans raw dc200 u100 u200 top15 u120
python scripts/research/divide_conquer/mstar.py --split test --seeds 101010 --plans raw dc200 u100 u200 top15 u120

$study = "scripts/research/local_reliability"
foreach ($part in "pilot","test") {
    foreach ($step in "run","report","follow","diagnosis","transfer","coupling_report","brightness","fidelity") {
        python "$study/$step.py" --split $part
        if ($LASTEXITCODE -ne 0) { throw "$part $step failed" }
    }
}
foreach ($step in "source_check","strength","wide","error_analysis") {
    python "$study/$step.py"
    if ($LASTEXITCODE -ne 0) { throw "$step failed" }
}
python "$study/audit.py"
python "$study/verify.py"
python "$study/figures.py"
```

| 归档 | 对应内容 |
|---|---|
| [第一轮验证](results/pilot/) 与 [测试](results/test/) | 输入 ID、标签、模型与缓存身份、方向错位、入口幅度、引导时机和历史处理 |
| [追加验证](results/additional_pilot/) 与 [测试](results/additional_test/) | D&C 响应掩码、等幅噪声、输出融合、类别混淆及方向指标 |
| [亮度验证](results/brightness_pilot/) 与 [测试](results/brightness_test/) | 同面积简单选区以及与响应掩码的覆盖差别 |
| [权重验证](results/coupling_pilot/) 与 [测试](results/coupling_test/) | 相同时间表的权重交换、方向错位和 MSE 分解 |
| [保真验证](results/fidelity_pilot/) 与 [测试](results/fidelity_test/) | 位置、频率、等幅高斯、低噪强度与保真间的取舍 |
| [跨来源验证](results/source_check/) | 两个来源的固定 PGD-20、四个读图模型和低噪修正方向 |
| [固定权重与起点](results/strength/) | 交叉检查配对权重、起始噪声档位与正向引导，另列干净图误改 |
| [120 档三攻击](results/wide/) | 两个原对照和 120 档引导的逐图记录、配对差及误差分解 |
| [实现检查](results/gradient.json) | 一批旧实现逐像素重放与单个验证输入的端到端梯度 |

各结果目录内的 `summary.csv` 按处理名称列出各组统计，`paired.csv` 为左列减右列，准确率使用 0 到 1 的比例。新增逐图记录见 `per_image.csv.gz` 或 `per_image.csv`，按第一轮协议的 index 对应原片。预测列依次为 ResNet-18、MobileNet V1、VGG19、ViT-Tiny。各项图像质量量纲与方向见 [图像指标实现](../../../src/advpur/research/diffpure/reference_mechanism/image_measures.py)。`results/test/protocol.json` 的 ID、权重和种子是整套统计的共同基准。ViT 来源攻击的身份另见 `results/source_check/protocol.json`。

本地正式末图缓存在 `outputs/local_reliability/{mstar_linear_v1,refinement_v1,coupling_v1,brightness_v1,fidelity_v2}/{pilot,test}/`。跨来源和起点对照缓存在 `outputs/local_reliability/{source_check_v1,strength_v1,wide_v1}/`。前序 D&C 末图在 `outputs/divide_conquer/mstar_linear_v1/`。权重、配对张量和净化缓存均未提交。
