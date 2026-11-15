# SGCIF-VAE：实现、复现边界与服务器运行

更新：2026-11-15。SGCIF-VAE是散射引导的VAE重建与对抗训练完整系统。本工程第一阶段覆盖MSTAR SOC＋配套ResNet-18。六组既定模型均已完成100轮训练并复核。AT train16的batch64完整测试集干净、PGD和AA-rand已完成，Square进行中；其他条件评估和最终报告仍待完成，见[六组训练与AA阶段报告](阶段报告_六组训练与AT_AA_2026-11-15.md)。

## 1. 已确认的研究安排

用户确认：AT、TR两个版本均实现；发布代码为主，论文目标版本单列；配套单通道ResNet-18与重建器从头联合训练；先保留训练16/255，另备训练8/255；统一评估8/255。现阶段先以batch64对齐作者实现，batch1作为重要补充，保留原BN，不预先决定毕业论文最终主表必须采用batch1。

用户随后要求完成SGCIF-VAE全套实验。执行范围见[完整实验清单](完整实验清单.md)，数值执行条件、逐目标恢复、缓存门槛与完成审计见[完整实验运行与恢复](完整实验运行与恢复.md)。发布AT/TR已各完成100轮；早期默认GPU条件的AT PGD阶段已完成并单独保留。统一主表使用strict_fp32确定性算子设置，全部任务尚未完成，状态以真实训练/评估及suite证据为准。

严格FP32下AT batch64的完整PGD阶段已完成并通过审计：干净98.1443%，干净且CE后正确89.1134%，干净且margin后正确86.1856%，PGD阶段经验并集84.5361%。随后完整AA-rand正确1885/2425（77.7320%），干净+PGD+AA的记录条件经验并集1841/2425（75.9175%）。PGD与AA的批攻击上下文不同，Square尚未完成，不能将这些值当作最终鲁棒率或统一联合批结果；详见两份阶段报告。

沿用My_AdvDetect提供的MSTAR v3 sqrt PNG：train=2334、val=413、test=2425。只读访问数据，不修改原项目数据、权重和代码。无防御已有分类器继续独立保留；SGCIF-VAE的训练与推理不加载它，也不需要扩散模型或教师权重。

作者论文与代码的差异、六项决策背景见[复现前对齐清单](复现前对齐清单_2026-11-14.md)。该文件中的早期batch1建议已被用户最终决定覆盖。

## 2. 来源与模型数据流

- [作者仓库](https://github.com/jialinlvcn/SGCIF-VAE)，固定commit `11125c64f9183fceac7ed51ecb577d4896cd53b1`，MIT许可证。
- 原模型：`third_party/sgcif_vae/training/model/sgcif/{sg.py,vig.py}`。
- 原骨干：`training/model/standard/backbone.py`。
- 原损失与核：`training/loss_fns.py`、`training/utils/{hsic.py,train_utils.py}`。
- 原训练内层PGD：`training/attack/pgd.py`。
- 实际加载器：`src/advpur/methods/sgcif_vae/source.py`。UTF-8读取并核验关键源码摘要；仅隔离导入名称，原始定义与算子保持不变。原checkout不修改。

输入为B×1×128×128、[0,1]显示图像，攻击预算也定义在这一空间。原模型数据流如下。

1. **选取强散射区域。** 用16×16、步长1的完整滑窗，按每个窗口中心像素的强度选top32，再裁出32个patch。没有NMS，所以相邻强点可以生成高度重叠的patch。128图像的有效中心位置为8至120，边界处理按原滑窗保留；没有替换为参数化ASC提取器。
2. **图表征。** 每个patch展平256维，经过Linear(256→128)、BN、LeakyReLU、Linear(128→64)、BN，加入32×64可学习位置嵌入；然后通过两个ViGBlock。每个节点以点积相似度选top9邻居，保留原实现的自节点处理和邻域差分最大聚合。
3. **VAE潜变量。** 图特征展平后映射为4096维，拆成2048维mu和logvar；mu经过原BN_Layer。训练时z=mu+epsilon×exp(logvar/2)，eval时z=mu。随后fc21将z投影到8192维。
4. **解码与WRM。** 投影向量重排为128×8×8，经过原残差块、BN及四级转置卷积，恢复128×128并tanh。WRM计算 `x² * decoded`，再经过 `xi_bn`，得到xi。
5. **配套识别器。** 原单通道ResNet-18直接接收xi并输出十类logits。完整模型默认37,083,500个参数。xi不受[0,1]限制，不在骨干前增加本工程已有mean/std归一化，也不加入截断。

原forward返回 `(logits, hi_projected, xi, mu, logvar)`。本工程完整链调用一次原forward，避免通过“先净化再分类”重新执行重建、BN或噪声采样。模型参数冻结后，攻击仍保留对输入的梯度。

## 3. AT/TR损失与论文目标模式

默认发布模式保持：

```text
KL = -0.5 * sum(1 + logvar - mu² - exp(logvar)) / (B * 3 * 2048)
BDIB = nHSIC(hi_projected, x_adv) - 0.1 * nHSIC(hi_projected, xi)
L_released = L_classification + 0.1 * BDIB + 1.0 * KL
```

原高斯核分母为 `2 * sigma² * feature_dim`，sigma=5；保留原距离矩阵、右中心化、归一化与异常检查，不偷偷添加epsilon稳定项。训练batch1会使HSIC/BN退化，程序明确拒绝。训练集末尾若只剩一张，也会报错而非丢样本；当前2334模64为30，不触发该问题。

**AT：** 分类损失只计算对抗样本CE，不额外添加干净CE或图像MSE。

**TR：** 保留作者`trades`函数的具体调用顺序。先对抗forward取得用于KL/BDIB的张量，再分别对干净、对抗输入forward计算干净CE和logit分布KL；共三次forward，训练时分别采样潜变量。系数mu=1。训练攻击仍是CE-PGD，未改成标准TRADES的KL内层攻击。

**论文目标模式单列：** `paper_objective_at/tr.yaml` 使用 `CE + .1 KL + 1 BDIB`、未投影的采样潜变量、原文不乘特征维数的高斯核，并分别用论文AT/TR学习率2e-4、5e-5。为了避免另作隐含猜测，论文未充分说明的KL归约继续采用发布代码的 `/ (B*3*z)`；TR仍保留发布调用行为。该模式明确标为论文目标解释版，不能称已获得作者论文实验的精确计算图。高维核可能饱和，归一化退化会直接报错；不为取得更好数值而静默调整带宽。

## 4. 训练设置与数据适配

| 项目 | 发布实现主配置 | 工程处理 |
|---|---|---|
| 架构 | d128、z2048、patch16、N32、C64、k9、图深2 | 保留 |
| 优化 | Adam，lr5e-4，betas=(.5,.9) | 保留 |
| 日程 | 100轮、batch64、StepLR每50轮×.1、seed666 | 保留；无额外AMP、梯度裁剪、增强或预训练初始化 |
| 训练攻击 | 完整链CE-PGD10，16/255，步长1.6/255，均匀随机起点 | 直接调用原PGD；返回最后一步，攻击时eval，随后train更新 |
| train8对照 | 原文主训练为16/255 | 单列8/255配置，步长随原公式变为.8/255 |
| 数据 | 作者已有SAR图像目录，Resize＋ToTensor | 使用固定v3 sqrt PNG与清单；原始SAR到PNG的处理尚未对齐 |
| 模型选择 | 作者定期在test攻击评估、按epoch存档 | 本工程只用独立val的PGD10@8/255选best；test保留最终评估 |

论文SOC训练总数2747恰好等于本工程train+val，但作者没有本工程的独立验证划分，不能视作训练样本和预处理完全相同。正式原始数据设置复现需要另外核对作者数据；当前主路线是毕业论文统一数据条件下的发布机制适配。

训练保存best/last完整状态：模型、优化器、scheduler、Python/NumPy/Torch/CUDA RNG、数据/验证指纹、类别顺序、训练配置和来源摘要。按epoch边界恢复；中途打断一个epoch会从上一完整epoch重跑。改变训练数据、损失、预算或优化日程会拒绝续训。评估原生权重时同样检查训练预算，防止把train16权重误标为train8。

为可靠重建epoch边界，训练打乱使用独立的seed＋epoch生成器；作者DataLoader使用全局随机流。两者不要求逐位重现同一训练轨迹，该工程改动和验证集选择一起披露；数学来源一致性检查单独固定各次输入与RNG。

只有完成配置要求的训练后，选中的best才标记训练完成。续训会继承并校验同目录best；未产生新best时仍保留原best。只带走last、丢失best时，程序会记录缺失情况，不拿last冒充best。

## 5. batch64、batch1与完整链攻击

多个原BN设置 `track_running_stats=False`，所以eval仍使用当前batch统计量。固定batch内eval取mu，重复预测本身没有VAE采样噪声；默认PGD EOT=1充分描述这条确定性路径。AA仍提供官方rand预设及EOT20，以沿用项目攻击安排。

**batch64来源对齐：** 按清单顺序组批，不shuffle、不补样本、不drop最后一批。2425张测试图最后一批为57张；这也记录在逐样本CSV的cohort字段。更换顺序、子集或batch会改变预测条件，不能直接合并指标。batch1 overlay只改变评估batch，训练仍为64，BN算子保持原样。

**发布PGD检查：** `released_eval.yaml` 原样调用作者PGD，保留PGD10@16/255、PGD30@32/255和eps/steps步长，按最后一步完整batch决策。这是来源口径，独立于统一8/255评估。

**统一PGD8：** CE和margin各100步、2次重启，完整batch联合求输入梯度。选优保留同一次完整batch候选，按整批误分类数量、再按平均损失选择；不能逐张拼接不同迭代的“最优样本”，否则拼接后的BN条件会改变。

**AA8：** 官方AA内部会筛掉已误分类样本，直接交给原模型会改变batch。本工程逐个目标样本运行官方rand AA，保持该目标原来批次中其余干净图像与顺序不变，搜索后也在相同条件下逐张复核。保存的对抗张量是这些逐张攻击的集合，不能把它们重新合成一个全部受攻击batch来计算同一项指标。

例如原批为[A,B,C]，AA攻击A时评估[A_adv,B,C]；攻击B时评估[A,B_adv,C]。联合PGD则评估[A_adv,B_adv,C_adv]。两种威胁条件分别记录，经验并集也标明包含两种条件；不把AA称为原作者已报告的攻击。batch64逐张AA每次仍需完整64张forward，开销很大，可先运行独立PGD阶段，再补AA，不能把只完成PGD的结果写成完整AA结果。

Top-k区域和邻接图选择是离散操作。当前完整链自动微分沿选定分支传播，保持作者计算图，没有使用无梯度净化或伪装成精确梯度的替代操作。当前攻击不能证明已充分覆盖所有离散选择切换；更多针对区域/图切换的自适应检查属于后续攻击充分性审计，不能只靠PGD曲线声称排除了梯度遮蔽。

不同方法的最终主表口径仍待正式实验后确定。现有比较器拒绝不同样本、batch、攻击配置的直接合表；完整系统允许不同分类器需显式设置比较配置。不要删除batch语义字段来强行合并历史结果。

## 6. 在服务器运行

先按[公共部署指南](../../common/GitHub与服务器部署.md)安装合适的GPU版Torch/torchvision和工程依赖，配置当前MSTAR数据路径。现有Python3.11、Torch2.5.1/torchvision0.20.1已验证，无需为了作者requirements直接升级共享环境。SGCIF加载器避开无关日志和其他基线依赖，无需额外安装prettytable。

```powershell
python -X utf8 scripts/common/fetch_sources.py
python -X utf8 scripts/sgcif_vae/check_consistency.py
python -X utf8 -m tests
```

本工程从头训练所需外部资源只有当前MSTAR数据及转换清单。默认从只读兄弟目录解析；独立服务器可在不提交Git的`configs/paths.local.yaml`设置`paths.mstar`。采用公共资源包时仍可运行已有configure_resources脚本，其基础分类器供其他方法使用。

**主训练AT/TR（分开执行，也可通过矩阵顺序运行）：**

```powershell
python -X utf8 scripts/sgcif_vae/train.py --config configs/sgcif_vae/mstar_at.yaml
python -X utf8 scripts/sgcif_vae/train.py --config configs/sgcif_vae/mstar_tr.yaml
python -X utf8 scripts/comparisons/run_matrix.py --config configs/sgcif_vae/matrix_train.yaml --dry-run
```

矩阵实际执行时去掉`--dry-run`。训练8/255或论文目标分别换成`mstar_at_train8.yaml`、`mstar_tr_train8.yaml`、`paper_objective_at.yaml`、`paper_objective_tr.yaml`。训练/评估必须使用与权重匹配的版本配置。

```powershell
python -X utf8 scripts/sgcif_vae/train.py --config configs/sgcif_vae/mstar_at.yaml --set sgcif_training.resume=/data/previous_run/checkpoints/last.pt
python -X utf8 scripts/sgcif_vae/evaluate.py --config configs/sgcif_vae/mstar_at.yaml --set sgcif_vae.checkpoint=/data/at_run/checkpoints/best.pt --overlay configs/sgcif_vae/eval_pgd8.yaml
python -X utf8 scripts/sgcif_vae/evaluate.py --config configs/sgcif_vae/mstar_at.yaml --set sgcif_vae.checkpoint=/data/at_run/checkpoints/best.pt
python -X utf8 scripts/sgcif_vae/evaluate.py --config configs/sgcif_vae/mstar_at.yaml --set sgcif_vae.checkpoint=/data/at_run/checkpoints/best.pt --overlay configs/sgcif_vae/eval_batch1.yaml
```

上面依次是续训、PGD阶段、含AA的完整默认评估、batch1补充。Unix与PowerShell均可单行执行，路径带空格时给整个`key=value`参数加引号。本机RTX3050 Laptop 4GB已实测完成AT/TR原尺寸、FP32、batch64各100轮，分别耗时约93分28秒、95分49秒。多组训练与强攻击可放到服务器运行。原滑窗展开本身占用较大，不能通过偷偷分成小batch累积梯度来代替，因为BN和HSIC会改变。

**作者发布权重独立检查：**

```powershell
python -X utf8 scripts/sgcif_vae/fetch_weights.py
python -X utf8 scripts/sgcif_vae/evaluate.py --config configs/sgcif_vae/official_at.yaml --overlay configs/sgcif_vae/eval_clean.yaml
python -X utf8 scripts/sgcif_vae/evaluate.py --config configs/sgcif_vae/official_at.yaml --overlay configs/sgcif_vae/released_eval.yaml
python -X utf8 scripts/sgcif_vae/evaluate.py --config configs/sgcif_vae/official_tr.yaml --overlay configs/sgcif_vae/released_eval.yaml
```

下载脚本默认获取AT/TR两个ResNet权重，核验assets.json中的摘要，保存在`checkpoints/sgcif_vae/pretrained/`；Google Drive不可用时可手动下载相同文件。来源链接和摘要见[验证记录](验证记录_2026-11-14.md)。加载会将作者输出顺序映射到本工程类别顺序，特别处理BTR60/BTR70交换，不修改权重。

**仅流程验证：**

```powershell
python -X utf8 scripts/sgcif_vae/train.py --config configs/sgcif_vae/smoke.yaml
python -X utf8 scripts/sgcif_vae/evaluate.py --config configs/sgcif_vae/smoke.yaml --set sgcif_vae.checkpoint=/data/smoke_run/checkpoints/last.pt
```

smoke使用d8/z16、训练4张、验证2张、两轮和弱攻击，仅验证接口。即使smoke产生准确率，也不得用于论文结论。正式配置拒绝缩小模型、未完成训练或smoke权重。

## 7. 源码、产物与当前完成范围

```text
src/advpur/methods/sgcif_vae/
  source.py          固定来源、隔离导入与文本摘要
  model.py           原模型构造、完整链接口、类别映射
  losses.py          发布/论文目标及损失分量
  train.py           AT/TR联合训练、验证、恢复
  checkpoint.py      原生/作者权重及协议检查
  attacks.py         联合PGD、固定陪同样本AA与复核
  consistency.py    独立直接执行原定义的数值核验
configs/sgcif_vae/    方法、变体及评估条件配置
scripts/sgcif_vae/    train/evaluate/visualize/check_consistency/fetch_weights
tests/methods/sgcif_vae/
docs/methods/sgcif_vae/
outputs/sgcif_vae/mstar_soc/<AT或TR骨干名称>/<task>/<日期>/<run_id>/
checkpoints/sgcif_vae/pretrained/
```

每次运行记录解析配置、命令、源码/来源/模型/数据指纹、metadata、console.log与metrics.jsonl。训练权重保存在运行目录checkpoints，registry按方法记录索引。评估保存summary、逐样本CSV、按批恢复日志、攻击设置及可选对抗张量；批依赖结果额外保存批号/位置/大小和干净陪同图像，便于重建条件。

xi的原始张量以`__raw_xi.pt`保存；PNG仅作截断显示，分类始终使用原始xi。可视化入口复用公共三图并排展示，图像亮度不能替代原始张量审计。数据、权重、输出与第三方checkout均不提交Git。

已完成来源数学一致性、AT/TR损失、原生训练与恢复、原生/作者权重接口、完整链PGD/AA、批语义、配置/脚本/矩阵/产物接入，六组各100轮完整训练，以及AT train16的batch64/batch1干净评估和batch64完整PGD/AA评估。完整队列正在进行Square，之后继续其余条件。当前未完成：其余完整攻击及最终报告。作者原图预处理对齐、进一步的自适应攻击、VGG/EOC/其他数据集及混合对抗训练是另行声明的外部资源限制或扩展范围，不属于当前MSTAR SOC六模型实验矩阵。不能把训练完成或部分攻击结果当作全套完成。
