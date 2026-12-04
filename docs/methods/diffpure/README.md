# DiffPure：DDPM 分支与 MSTAR 适配

> 当前已新增原始VP-SDE/adjoint、guided/NCSN++两种原网络入口。本文以下内容保留为DDPM适配分支说明；SDE入口与验证见[服务器运行与基线协议](../../common/服务器运行与基线协议.md)。

2026-11-06 已补充[设计假设与待核实项](设计假设与待核实项.md)，逐项区分官方流程、SAR主动适配与未经验证的默认参数。`paper.yaml` 不代表原论文所有数据/算法路线已经完整复现。

## 通用配置接口（2026-11-09）

数据与分类器可分别使用 `configs/datasets/` 和 `configs/classifiers/` 的 preset，通过 `--overlay` 组合；支持 MSTAR、原生 CIFAR-10、RGB/灰度图像目录及分类器工厂。原生 RGB 净化不再转为灰度。CIFAR score-SDE 入口为 `configs/experiments/diffpure/cifar10_sde.yaml`，批量条件实验入口为 `scripts/comparisons/run_matrix.py`。详细步骤见[通用接口与配置实验指南](../../common/通用接口与配置实验指南.md)。

## 算法与代码对应

原工作利用预训练扩散生成先验，将输入推至较高噪声时刻，再反向采样去掉扰动。噪声太小可能残留攻击，太大可能破坏类别；因此时间步是验证集超参数，需要同时观察正常性能和完整链攻击性能。

本工程选择官方包含的 guided-diffusion/DDPM 路径，来源为 [NVlabs/DiffPure](https://github.com/NVlabs/DiffPure)，核心扩散网络及概率过程调用固定版本 OpenAI guided-diffusion。原始 SDE/adjoint/CIFAR score-sde 分支现已接入；本节后续表格描述额外的 DDPM 训练与采样分支。

| 步骤 | 实际实现 |
|---|---|
| 训练 SAR 无条件先验 | `src/advpur/common/training/diffusion.py`：均匀抽时刻、官方 training_losses（噪声预测及可学习方差对应损失）、AdamW、EMA |
| 输入适配 | `common/models/diffusion.py`：PNG [0,1] → 模型空间 [-1,1]；分辨率和 1/3 通道按配置明确转换 |
| 前向加噪 | q_sample(x, t-1)，noise_steps 是时刻数量，不直接拿作零基索引 |
| 反向过程 | 逐次调用官方 p_sample，从 noise_steps-1 到 0；末时刻无额外随机噪声 |
| 分类 | `methods/diffpure/system.py`、`methods/factory.py`，净化后调用已有 ResNet-18 |
| 白盒评估 | `common/attacks/pgd.py` 经全部采样步骤求梯度，以 EOT 覆盖随机性 |
| 数学与梯度验证 | `tests/methods/diffpure/test_sampler.py`，对照上游 DDPM 数值/输入梯度、DDIM 完整路径、冻结真实 UNet 的输入梯度 |

默认训练 128×128 单通道 SAR 模型，是本课题统一基线的域适配选择。`smoke` 为 32×32、小通道、2 个优化步骤；`benchmark` 为本项目待训练的 SAR 配置；`paper` 为官方 256、3 通道、可学习方差网络兼容参数，需要外部正确权重。`paper` 仍接入用户 MSTAR/ResNet-18，表示来源设置参考，不能表述为所有数据与原论文一致。

官方兼容权重链接来自固定版本上游 README：[256×256 无条件扩散模型](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt)。下载后放 `checkpoints/diffpure/pretrained/256x256_diffusion_uncond.pt`，或用 `--set diffusion.checkpoint=实际路径` 指定。该模型是自然图像先验，直接用于 SAR 属于跨域参考实验。工程没有自动下载该大权重，也没有把它当成已训练的 SAR 先验。

## 实现选择与偏差

- 正常推理和攻击复用同一可微前向；推理时才由外层 no_grad。参数被冻结仍允许对输入求导。
- guided-diffusion 旧式内层 checkpoint 与冻结参数冲突，适配层关闭该旧机制，使用 PyTorch 非重入式整网络检查点；上游源码未改。
- DDIM 是显式加速/消融变体，eta 默认为 0，不作为 DDPM 等价替换。
- DDPM 适配分支 rounds>1 时连续净化并输出最终结果；原始 SDE 分支仅支持 rounds=1，多轮会明确拒绝，尚未实现上游的多轮拼接决策。
- 训练超参数、噪声时刻 80、网络宽度是待验证选择，不是已经在 MSTAR 上证实最优的论文参数。验证集调参后再冻结协议评估 test。

## 运行与结果

训练/评估命令见根 README。恢复扩散训练用 `training.resume=旧运行/checkpoints/last.pt`，而 `diffusion.checkpoint` 仅指定初始化/推理权重，不能代替完整续训。

实际已跑通短训练、精确 PGD/EOT、采样图像和续训；[集成记录](../../comparisons/实现验证记录.md) 链接到具体运行。小网络训练 2 步无法表示有效 SAR 生成先验，当前没有正式性能结论。后续先完成先验训练、检查正常损失和图像，再逐步增加攻击步数/EOT/重启并比较 DDPM 与 DDIM 的速度和性能。

## MSTAR 散射中心监督的扩散净化

[算法详细说明与论文流程图](散射中心监督扩散净化.md)给出了训练和推理的输入、热图损失、噪声公式，以及各组对照的目的。

[散射结构净化研究方案](../../research/sar_structure/散射结构净化研究方案.md)记录了直接约束散射点局部对比度和按扰动预算修正扩散输出的验证方法。

这是基于 MSTAR 原生 DiffPure 的课题方法。训练输入是加过随机扩散噪声的图像，训练目标是恢复干净图。一个小卷积网络从恢复图预测散射点热图，预测偏离干净图标签时，梯度经恢复图传回扩散网络。当前默认从干净图加噪训练。另有 train/val 扰动配对缓存时，可以从对应扰动图加噪，仍以同一张干净图及其散射点为训练目标。测试时把待净化的 128×128 灰度图交给现有 VP-SDE，再用 ResNet-18 分类。部署净化器只加载扩散网络的 EMA 权重。

标签来自干净 Phoenix 复数原片。对每张图用点 RELAX 拟合 24 个位置，固定频率指数为 0，按 V3 转置和缩放规则映射到显示图，再叠成单通道高斯热图。高斯宽度默认 1.5 像素，散射点等权。这一版监督的是位置。复系数、长度、方向和相位没有进入标签。标签是提取器的估计值。热图权重 0.1、VP-SDE 噪声步数 120 和微调步数 10000 是第一轮实验设置。

| 资源 | 本机来源或配置 |
| --- | --- |
| 灰度图 | `E:/code/AdversarialDefence/My_AdvDetect/data/mstar_soc_sqrt_v3`。训练 2334 张，验证 413 张，独立测试 2425 张。 |
| 干净复数原片 | `F:/Dataset/MSTAR/MSTAR_binary/dataset/soc/raw`。默认从 V3 转换清单读取此路径，换机器时可传 `--raw-root`。导出器只处理 train 和 val。 |
| 推理分类器 | 项目内的 `checkpoints/classifiers/mstar/mstar_resnet18_20261201_173015_best.pt`。其 SHA-256 与标准缓存的 ResNet-18 分组相同。 |
| 独立迁移评估缓存 | `outputs/mstar_standard_attacks/20261201_213617_mstar-standard-attacks_560392`，默认读取 `resnet18/pgd_8_255` 和 `resnet18/autoattack_8_255`，各 2425 张。两组均为 test，仅用于最终测试。 |

先准备项目运行环境和 `asc_extraction/requirements.txt` 的依赖。以下命令从项目根目录运行，使用清单记录的原片路径。服务器上按实际情况设置数据和权重路径。

```powershell
$trainCfg = 'configs/experiments/diffpure/mstar_asc_sde_train.yaml'
$evalCfg = 'configs/experiments/diffpure/mstar_asc_sde_eval.yaml'
$labels = 'data/derived/diffpure/mstar_soc/asc_relax24'
$prior = 'outputs/diffpure/mstar_soc/resnet18/train_diffusion/2026-12-03/benchmark__s20261114__000033_0a7e5f00/checkpoints/best.pt'

python scripts/diffpure/build_asc_labels.py --config $trainCfg --out $labels --workers 4
python scripts/diffpure/train.py --config $trainCfg --set "diffusion.checkpoint=$prior" --set "asc_training.labels=$labels"

$ascCheckpoint = '这里填写训练输出的 RUN_DIR/checkpoints/best.pt'
python scripts/diffpure/evaluate.py --config $evalCfg --set "diffusion.checkpoint=$ascCheckpoint"
```

标签和缓存按样本 ID 配对。程序核对源转换清单、数据划分和文件哈希，加载扰动图时逐张检查预算。验证用固定随机种子，按恢复干净图的扩散损失选检查点，三组消融共用这一准则。训练日志分开保存扩散损失和热图损失。可在同一初始权重和训练设置上比较正确标签（默认）、同类内打乱标签（`--set asc_training.label_mode=shuffled`）、去掉热图监督（`--set asc_training.label_mode=none --set asc_training.weight=0`）。再与原生 DiffPure 权重比较，可以拆开估计继续微调和散射点监督的贡献。若有单独的 train/val 扰动配对缓存，通过 `--set asc_training.adversarial_pairs=目录` 启用扰动图恢复训练。该入口使用带 `manifest.json` 的项目配对数据格式。

评估配置默认用表中的两个标准缓存组。评估前会核对分类器 SHA-256、转换清单、样本 ID、攻击类型、预算和缓存文件哈希。同一配置只换 `diffusion.checkpoint` 即可比较原生 DiffPure 与各组消融的固定迁移表现。只在 val 上检查干净图时，追加 `--set evaluation.split=val --set evaluation.standard_mstar_attack_run=null --set 'attacks=[]'`。
