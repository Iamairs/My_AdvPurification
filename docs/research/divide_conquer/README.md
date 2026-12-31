# Divide and Conquer 异质噪声注入复现

[实验记录](实验记录.md) · [论文原文](https://doi.org/10.1109/CVPR52734.2025.02725) · [作者实现](https://github.com/GaozhengPei/Purification/tree/fbb99ce39ba772bb2ea19581755e1c64c2af5ab8)

本目录核对 CVPR 2025 的 *Divide and Conquer: Heterogeneous Noise Integration for Diffusion-based Adversarial Purification*。分开回答两个问题。作者公开的 CIFAR-10 流程能否重现论文数量级？把同一采样规则用于线性幅度 MSTAR，是否能超过同权重的全图 DDIM？

## 复现口径

| 项目 | 论文和作者发布版之间的差别 | 这里的选择 |
| --- | --- | --- |
| 扩散先验 | 正文提到 NVIDIA EDM，仓库 `load_model.py` 创建 score_sde NCSN++ | 依发布代码，使用 DDPM++ deep VP 推理权重，直接作为 ε 预测器 |
| 区域划分 | 正文描述空间 softmax，发布代码用归一化的激活平方和 | 每层沿通道求平方和、双线性上采样，逐图逐层 min-max，再对四层取最大值，以 ≥0.9 取并集 |
| 掩码方向 | 公式中的区域符号与正文、代码有歧义 | 以发布代码为准。1 保留高噪轨迹，0 每步由输入重新加噪替换 |
| 特征输入 | 发布代码对扩散域 RGB 再做 ImageNet 标准化后提取掩码 | 仅在 CIFAR 专用特征探针中复现。分类仍读取 [0,1]，MSTAR 用包内单通道标准化一次 |
| 强度和步数 | 官方脚本给出 0.2、0.1、500、3 | 1000 档线性 β，时间索引 200、198、…、0。前 50 次按掩码替换，再连续前跳 3 档，单次 DDIM 回到目标时刻。后 50 次全图常规 DDIM。终点索引 0 |
| 攻击与决策 | 发布脚本代理网格 10、防御网格 500 | 代理 200→100→0，正式路径 100 次网络调用。逐次投票，票数相同时取类别编号最小者 |

WRN-28-10 提取前三个 block 最后一个单元的 relu2 及最终 relu。ResNet-18 取 layer1 到 layer4 的末端。硬阈值与作者一致，在阈值外对输入局部常数。动态计算输入掩码，扩散初态、反复替换的外区、网络和读出均保留输入梯度。代理评估和 100 次调用的完整路径梯度要分别解读。全图 DDIM 对照保持相同的时间索引、模型、η=0 和输出裁剪，不等同于原始随机 VP-SDE DiffPure。

## 资源

- 作者源码和 RobustBench 的提交、文件 SHA-256（LF）及许可证见 [sources](sources/)。仅加载校验过的外部文件。原作者脚本里 `mask.png` 的文件写入在对齐时禁用。
- 下载作者仓库及 RobustBench 到配置指定位置，检出各自的固定提交。项目所需的 score_sde 使用 [本库锁定的 DiffPure](../../../third_party/sources.json)。其 NCSN++、layers、layerspp、EMA、utils、normalization、up_or_down_sampling 和 models/__init__ 与作者仓库逐行相同。
- [CIFAR 配置](../../../configs/research/divide_conquer/cifar10.yaml) 固定权重来源和摘要。Google Drive 原始链接不可达，WRN 使用 WNJXYK 的 safetensors 镜像，在官方 10,000 张上正确 9,478 张，与 RobustBench 的 Standard 登记值相同。扩散权重使用 fusing 镜像，沿用本项目已有转换，将 956 个参数原值装入 EMA 槽。没有原始训练状态，两个镜像与原始文件的字节一致性均未独立证实。
- [MSTAR 配置](../../../configs/research/divide_conquer/mstar_linear.yaml) 复用 [既有线性幅度训练](../diffpure/mstar_linear/) 的 shared 25,000 步干净图 EMA、包内 ResNet-18 和独立读者。图像、攻击、权重版本由既有协议复核。主测试读取 E:/edward/datasets/MSTAR_Linear_Adv，不刷新攻击缓存，不使用 MLP 或配对微调。
- 固定攻击的图像恢复与针对随机防御的 EOT 分开汇报。强噪声区并非攻击位置真值，掩码 IoU 只衡量对输入变化的稳定性。

## 执行

以下在项目根目录运行。先用 nvidia-smi 选一张合适的卡，将 CUDA_VISIBLE_DEVICES 设为该卡的完整 GPU UUID。外部源码可按下列方式就位，已有时只核验版本。

```powershell
git clone https://github.com/GaozhengPei/Purification.git tmp/divcon_cvpr25_src
git -C tmp/divcon_cvpr25_src checkout fbb99ce39ba772bb2ea19581755e1c64c2af5ab8
git clone https://github.com/RobustBench/robustbench.git tmp/divcon_download/robustbench-git
git -C tmp/divcon_download/robustbench-git checkout 78fcc9e48a07a861268f295a777b975f25155964
python -m pytest -q tests/research/divide_conquer
python scripts/research/divide_conquer/parity.py
python scripts/research/divide_conquer/mstar.py --split pilot --plans raw dc200 u100 u200 shift200 empty200 nojumps200 top15 dc120 u60 u120
```

`u100` 等为统一加噪。 `shift200` 将注意区水平和垂直各循环平移半幅，保持每图面积、形状和相同随机流。`empty200` 取消保留区，仍每步从输入重采外部并前跳，隔离采样过程的作用。`nojumps200` 仅关闭前跳。`top15` 借用作者的 ImageNet 面积规则。低档 120/60 作为 SAR 迁移敏感性检查。各对照只以同一原片为统计单元。大文件保存在 `outputs/divide_conquer/`，不提交权重或对抗张量。


### 复跑评估

```powershell
python scripts/research/divide_conquer/mstar_report.py --split pilot --plans raw dc200 u100 u200 shift200 empty200 nojumps200 top15 dc120 u60 u120
python scripts/research/divide_conquer/cifar.py --smoke
python scripts/research/divide_conquer/mstar.py --split test --plans raw dc200 u100 u200 shift200 u108 empty200 nojumps200 top15 shift15 u120
python scripts/research/divide_conquer/mstar_report.py --split test --plans raw dc200 u100 u200 shift200 u108 empty200 nojumps200 top15 shift15 u120
python scripts/research/divide_conquer/examples.py mstar
python scripts/research/divide_conquer/cifar.py --variant dc200
python scripts/research/divide_conquer/cifar_report.py --variant dc200
python scripts/research/divide_conquer/examples.py cifar10
```

每个命令在上一个命令退出后执行。CLI 以工程根目录解析数据和配置路径。CIFAR-10 将两个 DistributedSampler 的批次串行化，各自按原脚本用相同种子初始化，按批保存各自随机数末态。PGD 以原图起步，200 次更新，每次 20 条不同随机轨迹的交叉熵梯度平均后取符号，步长 0.007，预算 8/255。掩码在每轮输入变化后重算，同一输入的 20 条轨迹共享该确定性掩码。CUDA Graph 在使用前用两个不同输入逐一核验梯度及随机数末态；不支持图捕获的设备用 `--eager`，报告程序同样加此参数。

结果按独立配置分目录保存，带有摘要校验。按相同参数重启可复用完整记录。若配置或代码变化，另设输出目录。正式 CIFAR 表只接受 16 个完整批次。单图输出列为每条路径的准确率均值，投票列为每幅原图的类别众数。投票并不会生成一张融合图像。图像指标始终按每条路径与对应干净图计算。


### 统计复核与图件

`mstar_report.py` 输出每个样本的四个预测，顺序见 protocol.json。summary.csv 的 n_ids 只记原片数，draws 表示每张原片参与的条件和随机场数。fixed 和 broken 为逐次判对状态的转移计数。paired.csv 按 left 减 right 计算，wins 与 losses 为逐条件的计数。对 `attack_mean` 先在每张原片上平均，置信区间按原片重采样。

```powershell
python scripts/research/divide_conquer/regions.py
python scripts/research/divide_conquer/tradeoff.py
```

统计图和示例图需要 Matplotlib 及支持中文的字体。本次画图使用 Matplotlib 3.10.7 与微软雅黑，依赖只安装到项目临时目录。区域分析在预测全部结束后读取干净图，以最亮 1% 像素为代理，阈值处包含同值像素。覆盖率为落在强噪声区的亮点数量除以全部亮点数量。扰动能量占比为该区内平方差之和除以整幅平方差之和，RGB 图像先按通道求和。这个诊断不向防御过程提供干净图或标签。
