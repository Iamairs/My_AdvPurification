# MSTAR 线性幅度版的资源与净化重训

新实验使用 `mstar_soc_linear_v1_20261214`。同一批原始切片在灰度映射后全部改变，旧版干净图、攻击缓存、特征预测器和扩散权重不能与线性版混用。研究进度见[实验记录](实验记录.md)，原始校验信息见[四个分类器与划分指纹](results/classifiers.json)。

## 安装与核对

从项目根目录运行。压缩包默认放在项目的上一级目录，可显式传入绝对路径。

```bash
python -X utf8 scripts/common/import_mstar_linear.py ../MSTAR_Linear.zip
python -X utf8 scripts/common/verify_mstar_linear.py
python -X utf8 run.py verify_resources --config configs/common/verify_existing.yaml
```

- 安装器核验原始压缩包、清单、类别顺序、每张 PNG 和四个权重。已安装时只做核验。它保留原有压缩包和 `data/raw/MSTAR_Linear_Bundle` 内的原文件字节。
- 第二条命令在 CPU 上以两个固定的验证样本核对原实现的 logits 与输入梯度，另评估四个冻结模型的完整验证、测试划分。可加 `--compare-v3` 按样本名、原始文件摘要、类别和划分核对旧版。需先配置对应路径。第三条命令复核通用训练入口使用的默认 ResNet-18。
- 归一化由分类器内部执行一次。干净图、扰动预算与净化输出均按单通道 128×128 的 [0,1] 处理。扩散网络内部变换到 [−1,1]。
- 新实验从 `configs/common/base.yaml` 继承新版，或显式加 `--overlay configs/common/mstar_linear.yaml`。四个分类器的独立配置为 `configs/classifiers/mstar_linear_{resnet18,mobilenet_v1,vit_tiny_patch16,vgg19}.yaml`。压缩包未提供 Swin-T。
- 复查旧实验使用其原有具名配置，或显式加 `--overlay configs/common/mstar_v3.yaml`。11 月的基础分类器和 12 月的增强分类器分别使用 `paths.classifier_v3` 和 `paths.classifier_v3_aug`。旧版数据使用 `paths.mstar_v3`，历史归档路径可能已随本地清理失效。
- `scripts/common/export_resources.py` 打包当前配置的一套数据与基础 ResNet-18。导入此类精简包时 `configure_resources.py` 只改相应版本的键，另三套分类器和原实现仍需完整线性包。项目根目录下的 `configs/paths.local.yaml` 仅供本机使用。

## 既有测试攻击样本

测试阶段直接读取外部 `MSTAR_Linear_Adv` 目录。在本机的 `configs/paths.local.yaml` 中配置 `paths.mstar_linear_adv` 指向解压根目录。包内全部为测试图，不加入训练、拟合和开发验证。不要将其中的 float32 数组再次除以 255，或先转 PNG 再读回。

```bash
python scripts/common/verify_mstar_linear_adv.py
python run.py evaluate --config configs/experiments/shared/mstar_linear_cached.yaml --print-config
python run.py evaluate --config configs/experiments/shared/mstar_linear_cached_l2.yaml --overlay configs/classifiers/mstar_linear_mobilenet_v1.yaml --print-config
```

两条评估示例只检查配置，移除 `--print-config` 后会复核冻结分类器。前者从缓存读取 PGD-20 和标准 AutoAttack 的 8/255 组。后者显式指定 CW 和 DeepFool 共同的 1925 个评价编号。其余组可用 `LinearArchive.group("模型目录/条件", 来源权重摘要)`，再以 `group.fetch(样本路径列表)` 按需读取。无论攻击是否成功，分母保持对应的完整原片集合。比较不同来源时按原图路径对齐，并在相同设备和精度下重算输入和输出预测。

## 原生 DiffPure

选好一张物理卡并将其设为唯一可见 GPU，再执行训练。逻辑索引为 `cuda:0`。

```bash
python -u run.py train_diffusion --config configs/experiments/diffpure/mstar_linear_train.yaml
```

每 1000 步用固定随机数评估 EMA 的完整验证集损失，更新 `checkpoints/last.pt`，出现更低损失才覆盖 `checkpoints/best.pt`。意外中断可追加 `--set training.resume=<运行目录>/checkpoints/last.pt`。续训会开启新目录，需保留上一段的最佳权重并按所有阶段的最低损失核对。原生先验与多档共享网络从各自的随机初始化开始，监督目标和学习率配置见各自的运行记录。

## 共享模型和配对模型

[训练配置](../../../../configs/research/diffpure/mstar_linear/retrain.yaml)与[串行入口](../../../../scripts/research/diffpure/mstar_linear/retrain.py)使用同一份线性包。以下第一条命令在 CPU 临时目录用小网络验证流程。第二条用于原生先验完整训练结束之后，仍需只暴露一张物理卡。原生训练如有续训，按时间顺序为每段分别传入一次 `--native-run`。

```bash
python scripts/research/diffpure/mstar_linear/retrain.py --smoke
python -u scripts/research/diffpure/mstar_linear/retrain.py --native-run <原生运行目录>
```

| 训练对象 | 起点 | 输入和目标 | 步数 × 每批张数 | 推理 |
|---|---|---|---:|---|
| shared | 独立随机初始化 | 干净图，随机 1 到 1000 档，第一通道预测高斯噪声 | 25000 × 16 | 180 档 DDIM-20 |
| b0 | 原生最优 EMA | 两个独立受扰槽，扰动权重随噪声信号比的平方变化 | 10000 × 2 | 120 档 VP-SDE |
| d1 | 原生最优 EMA | 受扰主槽、干净辅助槽，均回归原片 | 10000 × 2 | 120 档 VP-SDE |
| direct75_120 | shared 最终 EMA | 6 张受扰、2 张干净，20 个反向时刻均衡抽样 | 4000 × 8 | 120 档 DDIM-20 |
| direct75_20 | shared 最终 EMA | 同上，独立从 shared 开始 | 4000 × 8 | 20 档 DDIM-20 |

B0 和 D1 保留原噪声与学习方差联合目标、两个独立样本的 0.75/0.25 权重、1 到 120 档均匀采样，直接使用固定 10000 步的 EMA。其余三组只优化噪声通道。共享模型用 BF16 自动混合精度，其余用 FP32。所有 U-Net 使用 AdamW、零权重衰减和梯度范数裁剪 1。学习率分别为从零训练的 0.0001、微调的 0.00001。

仅 shared 和两组 direct75 各拟合一个对应的 MLP。对 2334 张训练原片实际加噪到 100 档，以 180 档为模型条件，取一次预测图在冻结 ResNet-18 第四层的空间均值与标准差。MLP 将 1024 维描述回归到该张未加噪原片的 512 维池化特征。训练统计量只来自训练集，种子 2501，60 轮，批量 128。推理时在首步平均正负噪声的两个预测特征，再复用同一 U-Net 走一条完整 DDIM-20 路径。末图做 10 次深层单位向量匹配，每次灰度位移不超过 0.6/255。首步参考、未校正、最终图分别计数。

训练和验证使用新版冻结 ResNet-18 单独生成的固定 PGD-10，L∞ 8/255、步长 2/255、随机起点、单次启动、交叉熵。训练与验证样本严格分开。只保存一份 float32 配对张量和清单，位于 `data/derived/diffpure/mstar_soc_linear_v1/pgd10_resnet18_v1/`。训练目录为 `outputs/diffpure/mstar_soc_linear_v1/resnet18/research/retrain_v1/`。每组仅覆盖一份 `last.pt`，其中含优化器、EMA、进度与所需随机状态。重启同一命令会复核身份和进度，已完成的组不会重复训练。

验证集 413 张，干净与固定受扰图共用初始噪声，同一 VP-SDE 批也共用布朗路径。VP-SDE 沿用 dt=0.001，分类前将输出显式裁回 [0,1]。独立的 MobileNet-v1 仅用于读取与 ResNet-18 相同的图像。只保存每张的分类和成像指标、汇总以及事先按 ID 哈希选出的每类一张示例。每张图只抽一次随机路径。结果反映固定输入上的开发表现，无法代替自适应白盒、跨源攻击或独立测试。

训练和验证全部完成后，用相同的原生运行目录执行 `python scripts/research/diffpure/mstar_linear/audit.py --native-run <原生运行目录>`。该脚本在 CPU 严格加载六份 EMA 和三份特征预测器，按逐图记录复算正确数、判回、误改、同图两路都正确的交集与成像均值。通过后写入本目录 `results/training.json`、`results/trace.csv` 和 `results/validation.csv`。原始权重、图像与中间缓存留在本机。

## 加载训练完成的模型

有本机权重和核验记录后，可直接读取 `native`、`shared`、`b0`、`d1`、`direct75_120` 或 `direct75_20`。加载函数验证文件摘要，无需训练图、标签或配对缓存。以下示例的 `images` 为 [0,1] 单通道浮点张量，形状为 B×1×128×128。带末图校正的模型内部需要局部梯度，常规推理使用 `torch.no_grad()`。完整链梯度验证需移除该上下文，并对随机性做 EOT。

```python
import torch
from advpur.research.diffpure.mstar_linear.inference import load_trained

purifier, classifier = load_trained("shared", "cuda:0")
with torch.no_grad():
    restored = purifier(images.to("cuda:0"))
    logits = classifier(restored)
```
