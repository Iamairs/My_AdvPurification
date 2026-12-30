# MSTAR 线性幅度版的资源与净化重训

[四路特征与完整空间图的逐层恢复验证](layer_recovery/README.md) · [时间步与层对照](layer_recovery/figures/overview.png) · [通道均值与空间干预](layer_recovery/figures/evidence.png) · [原图及浅层响应](layer_recovery/figures/examples.png)

[四种分类器与五种攻击的首步及完整净化结果](cross_attack/README.md) · [机制推导和干预对照](cross_attack/机制论证.md) · [同图对比](cross_attack/figures/examples.png) · [数据与复核](cross_attack/复核说明.md)

[首步局部结构与配对方向约束实验](spatial/README.md) · [判回与图像误差分解](spatial/figures/diagnosis.png) · [三种来源的同一原片实例](spatial/figures/examples.png)

[200 张抽样结果与各分类器的独立 MLP 对照](抽样结果.md) · [VGG-19 与 ViT 的 PGD 来源对照](VGG与ViT抽查.md) · [十类净化实例](figures/pgd200.png) · [更换引导网络后的交叉读图](figures/guides.png)

[首步为何使类别更容易线性读取，以及图像恢复还缺什么](首步机制.md) · [方向、分类与图像偏差对照图](figures/first_geometry.png)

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

训练配对使用新版冻结 ResNet-18 单独生成的固定 PGD-10，L∞ 8/255、步长 2/255、随机起点、单次启动、交叉熵。只保存一份包含独立 train 和 val 两段的 float32 配对张量和清单，位于 `data/derived/diffpure/mstar_soc_linear_v1/pgd10_resnet18_v1/`。仅 train 段用于更新网络。训练目录为 `outputs/diffpure/mstar_soc_linear_v1/resnet18/research/retrain_v1/`。每组仅覆盖一份 `last.pt`，其中含优化器、EMA、进度与所需随机状态。重启同一命令会复核身份和进度，已完成的组不会重复训练。

## 每种攻击 200 张的抽样检查

正式训练入口完成五个扩散网络和三个 ResNet-18 MLP 后退出。先在 CPU 上核验训练结果，再在单张 GPU 上依次拟合另外三个分类器各自的 MLP 并运行抽查，最后在 CPU 复算逐图统计。续训时两条核验命令都要按时间顺序传入每一个 `--native-run`。评估入口没有生成攻击或拟合权重的步骤。

```bash
python scripts/research/diffpure/mstar_linear/audit.py --native-run <原生运行目录>
python -u scripts/research/diffpure/mstar_linear/fit_specialists.py
python -u scripts/research/diffpure/mstar_linear/check_chain.py
python -u scripts/research/diffpure/mstar_linear/sample.py
python scripts/research/diffpure/mstar_linear/audit.py --native-run <原生运行目录> --sample
python scripts/research/diffpure/mstar_linear/describe.py
```

- [抽样规则](../../../../src/advpur/research/diffpure/mstar_linear/sampled.py)固定使用归档的 1925 个 evaluation 编号，排除 500 个 calibration 编号。每个类别内按 `sha256("mstar-linear/sample200/v1/" + PNG相对路径)` 升序取前 20 张，轮流取各类第 1 到第 20 张。五种攻击共用同一批 200 张原片。保留误分类和攻击失败样本。
- 攻击来源只有新版 ResNet-18。输入与 shared 使用干净、PGD-20、FGSM、标准 AutoAttack、CW、DeepFool 六路。前三个攻击使用 L∞ 8/255，后两个使用归档的 L2 设置。原生 DiffPure、B0、D1 和两组 direct75 仅看干净与 PGD-20。全程从 `MSTAR_Linear_Adv` 读取 float32 攻击图。
- 所有方法同图共用初始噪声，VP-SDE 同一批也共用布朗路径，dt=0.001。每张只抽一条恢复路径，分类前裁至 [0,1]。统一用严格 FP32 重算输入与输出决策，ViT 的特征提取与直接读图均使用数学注意力实现。主表中 MobileNet-v1 读取同一份图像，不参与引导。主表首步参考特征只接 ResNet-18 分类头。
- `check_chain.py` 仅用第 1 张验证原图做 smoke。检查九条推理路径会改图、得分对输入的梯度有限且非零，并用同一噪声核对计分路径和带梯度路径的输出。VP-SDE 采用 torchsde 的伴随梯度，检查不证明该近似与离散求解器的精确梯度相等。此项不计入 200 张结果。
- 训练核验严格加载六份 EMA 和三个 MLP，生成 `results/training.json` 和 `results/trace.csv`。抽查核验按原图编号重算正确、救回、误改、干净和该路同时正确数及图像指标，写入 `results/sample200.json` 与 `results/validation.csv`。训练目录下的 `sample200_v1/<方法>/` 仅保存逐图统计、汇总和每类一张的示例拼图，列序同该方法的输入顺序。
- 此项是均衡子集上的固定分类器攻击迁移检查。不可将 200 张的结果视作完整测试集准确率、跨攻击来源泛化或针对整条随机防御链的自适应白盒结果。

如需复查 L2 样本决策边界的数值差异，用单卡执行 `python scripts/research/diffpure/mstar_linear/check_precision.py`。它只重算已选的 CW、DeepFool 原始受扰输入，不执行净化。默认精度下另以原项目每批 32 张的方式核对，按原编号恢复批内位置时空位填 0，不引入其他测试图。此项数值对照与抽查计分分开。

最后一条命令只读取已核验的决策、成像指标和示例缩略图。它输出 `results/paired.csv` 和 `figures/pgd200.png`。共同失误的分母限定为两个分类器原本都正确、受扰后都判错的图。共同救回要求两个分类器在同一张净化图上都判对。另计相对未净化输入，RMSE 下降且 SSIM、最亮 1% 像素交并比、边缘余弦均上升的张数。各项为图像相似度指标，无法由此断定物理散射结构恢复。首步预测和末图独对数、校正前后救回和误改数按同一原片计算。图下标签来自量化前的浮点图。

## 各分类器单独拟合的 MLP

首轮只在 shared 上做补充对照。保持同一份 U-Net、相同的 2334 张干净训练原片、高斯场、首步设置、60 轮拟合预算和末图校正步长。每个 MLP 仅接收其对应分类器的描述，回归该分类器在未受扰原片上送入最后一个线性层的向量。中间宽度均为 512、256。各自估计输入标准化和目标中心、标量尺度。训练不使用类别标签、跨模型损失或测试攻击。

| 冻结分类器 | 首步描述 | 输入维度 | 干净目标 | 目标维度 |
|---|---|---:|---|---:|
| ResNet-18 | 第四阶段特征图均值和标准差 | 1024 | 全局平均池化结果 | 512 |
| MobileNet-v1 | 最后卷积特征图均值和标准差 | 2048 | 全局平均池化结果 | 1024 |
| VGG-19 | 池化后 4×4 特征图均值和标准差 | 1024 | 末层线性分类前的激活 | 4096 |
| ViT-Tiny/16 | 类别 token 与 64 个图块 token 的均值和标准差 | 576 | 送入分类头的类别 token | 192 |

补充对照只复用主表 shared 的干净与 PGD-20 两路。每批首步正负估计和未校正 DDIM-20 末图各生成一次。三个独立 MLP 在同一对首步估计上预测，分别从同一末图出发对齐各自的目标，保留输入梯度。ViT 使用支持高阶导数的注意力计算。主表仍按 ResNet-18 引导，补表将对应分类器读取这张图的结果与读取自己引导的图逐张配对。再用 ResNet-18 读各自校正后的图。不能把引导所用分类器的成绩当作独立读图成绩。

`results/specialists.json` 记录三个 MLP 的训练轨迹、目标和模型摘要。本地 `shared/specialists_v1/<分类器>/` 各保留一份训练权重。`results/specialist_metrics.csv` 中 `reference_correct` 对应本分类头直接判别特征，`resnet_guided_correct` 和 `matched_correct` 分别对应 ResNet-18 与自身引导的末图，`matched_by_resnet_correct` 为原 ResNet-18 读取自身以外模型引导的末图。此表 `change_rmse` 比较末图与校正前 DDIM 输出，主表相同列比较输出与输入。所有 RMSE 使用 0 到 255 的灰度单位。

`describe.py` 同时输出 `figures/guides.png` 和 `results/guide_transitions.csv`。后者按类别和输入条件拆分未校正图、预测特征和最终图的判别。重点比较未校正图正确而参考错误时的误改数，以及未校正图错误而参考正确时的救回数。各类 20 张，`all` 行 200 张。预测特征和末图同类的计数包括两者同时判错的情况。

## VGG-19 与 ViT-Tiny/16 的三种 PGD 来源对照

本次复用上一节的 shared 和原表的 200 个测试编号。两档 direct75 各增加两个独立的预测器。使用同一个训练集及同一随机场，固定分类器和扩散权重，只拟合预测器。每个分类器在三种 U-Net 下的干净目标必须完全一致。先完成上一轮的训练与抽样核验，再用一张可见 GPU 串行运行前四条命令，第五条只需 CPU。

```bash
python -u scripts/research/diffpure/mstar_linear/fit_specialists.py --model direct75_120
python -u scripts/research/diffpure/mstar_linear/fit_specialists.py --model direct75_20
python -u scripts/research/diffpure/mstar_linear/check_chain.py --direct75
python -u scripts/research/diffpure/mstar_linear/sample_vgg_vit.py
python scripts/research/diffpure/mstar_linear/describe_vgg_vit.py
```

- 分别读取干净图和针对 ResNet-18、VGG-19、ViT-Tiny/16 的 `pgd_8_255`。逐组核对权重、原图、标签、预算和原始编号。原生 DiffPure、B0、D1 均不使用 MLP。每个 DDIM 方案的正负首步图与未校正图分别只生成一次，再独立做三种末端校正。每张输出交给全部四个分类器，不将预测特征冒充净化图。
- 在 `retrain_v1/vgg_vit200_v1/` 下只保存逐图决策、指标和核验信息。沿用主表的初始高斯场及 VP-SDE 布朗路径，复跑时逐图核对重叠的原表预测和图像指标。单个方法与输入组合完成后单独落盘，重启时拒绝不同的输入或配置。
- [图像读图表](results/vgg_vit_images.csv)中 `pgd_source` 标明攻击针对的分类器，`clean` 表示干净图。`image` 是未处理输入、无校正末图或引导用的分类器。各分类器的 `gained` 与 `lost` 相对同一路未净化输入计算。[校正前后表](results/vgg_vit_guides.csv)将自身引导与未校正、ResNet 引导逐一配对，并单列预测特征直接分类。[方法配对表](results/vgg_vit_paired.csv)用相同分类器比较同批输入上的两种方法，`first_only`、`second_only` 表示仅各自判对的数量。
- [逐图判别与摘要](results/vgg_vit200.json)使用既定的十类交错顺序，每个数字代表一张图的类别编号。按净化模型、攻击来源、图像阶段和读图分类器索引。`reference` 仅由各自分类头直接读取特征。

## 首步机制与图像恢复的小型诊断

复用上述训练、抽样和三种来源的核验记录。若只复核已归档的 CSV 摘要和逐图判别，运行最后一条命令即可，绘图需要中文字体。复现特征提取时，请使用同一张可见 GPU 串行执行首条和第三至第六条命令，第二条和末条只需 CPU。

```bash
python -u scripts/research/diffpure/mstar_linear/probe_first.py
python scripts/research/diffpure/mstar_linear/describe_first.py
python -u scripts/research/diffpure/mstar_linear/response_first.py
python -u scripts/research/diffpure/mstar_linear/controls_first.py
python -u scripts/research/diffpure/mstar_linear/bias_first.py
python -u scripts/research/diffpure/mstar_linear/sweep_first.py
python scripts/research/diffpure/mstar_linear/plot_first.py
```

本地只保留 `retrain_v1/first_geometry_v1/probe.pt` 和配套摘要。脚本在重跑时会更新本地特征与对应统计，特征文件不进 Git。[结果目录](results/first_geometry/)的判别字符串按原有 200 张的类别交错顺序排列，类别序号为 0 至 9。带 `oracle`、方向移植和同类检索的项目依赖已知原片或标签，仅用于事后解释。线性探针的判别与实际输出图分类分别报告。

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

使用对应分类器的独立 MLP 时，从同一模块导入 `load_specialist`，以 `load_specialist("mobilenet_v1", "cuda:0")`、`load_specialist("vgg19", "cuda:0")` 或 `load_specialist("vit_tiny_patch16", "cuda:0")` 替换加载语句。返回匹配的净化器与冻结分类器。

对于 VGG-19 和 ViT，另可传入 `name="direct75_120"` 或 `name="direct75_20"`。加载器会核对该档位 U-Net 的 EMA、预测器和分类器。默认仍为 `shared`。
