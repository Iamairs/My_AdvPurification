# SAR-ADP：基于去散斑参考的扩散净化

> 当前已找到并验证发布TransSAR权重，且已分离扩散/分类增强参考。见[教师资源检索与接入](教师资源检索与接入_2026-11-06.md)与[服务器说明](../../common/服务器运行与基线协议.md)。下面关于尚未接入TransSAR、共用参考的描述属于此前版本，已由本轮更新替代。

来源：[ICASSP 2025 论文，DOI 10.1109/ICASSP49660.2025.10888393](https://doi.org/10.1109/ICASSP49660.2025.10888393)。本项目依据本地中文译文/论文说明重建流程，未找到可核验的完整 SAR-ADP 官方仓库和作者权重。

**2026-11-06 审计补充：** 本工程将扩散和分类增强共用一套参考是待核实假设，正文 III-B 明确提到 Trans-SAR 分类增强；SAR-CAM 分支应否同时替换增强来源尚不明确。教师训练也与上游存在 TV权重、weight decay、调度及预处理差异，详见[设计假设与待核实项](设计假设与待核实项.md)。

## 设计与实际实现

SAR 图像本身存在散斑。如果直接对原图学习扩散先验，反向过程仍可能保留散斑；用去散斑网络构造参考图，可让先验朝更平滑且仍保留目标结构的分布学习。同时，净化后的图像分布可能偏离原分类器，因此用原图与参考图增强分类器。

```text
外部 clean/noisy 训练对 → SAR-CAM 教师
固定 MSTAR train/val → 教师 → 按 sample_id 配对的参考图
参考 train → 扩散噪声预测训练 → EMA 扩散先验
原 train + 参考 train（1:1）→ 增强 ResNet-18
测试图 → 前向加噪 + 反向采样 → 增强分类器
```

| 任务 | 源码 |
|---|---|
| 官方 SAR-CAM 网络适配和引用 | `common/models/upstream.py`、`methods/sar_adp/references.py` |
| 教师训练 | `methods/sar_adp/teacher_training.py`，显式 clean/noisy 配对或 Gamma 合成散斑，去散斑增益损失+TV |
| 参考生成/输入域转换/不可变配方 | `methods/sar_adp/references.py` |
| 参考扩散训练 | `methods/sar_adp/train.py` → `common/training/diffusion.py`，目标为配对 reference |
| 分类增强 | `common/training/classifier.py`，每个 batch 原图/参考图等量拼接 |
| 完整系统评估 | `methods/factory.py`、`common/evaluation/evaluate.py` |

参考保存 float32 `.npy`，避免额外 PNG 量化；输出对应 source_id、源清单哈希、教师 SHA256、域/参数/代码/样本范围组成的配方。默认只生成 train/val，不生成或利用 test 参考训练模型。正式系统检查增强分类器角色及先验来源，防止将 DiffPure+原分类器直接命名为完整 SAR-ADP。

## 教师来源与数据要求

[官方 SAR-CAM](https://github.com/JK-the-Ko/SAR-CAM) 的 Model 被直接调用，固定源版本与许可证保留。仓库未发布现成教师权重，所以提供自有训练任务，不能自动得到论文使用的同一教师。外部配对图像须同相对文件名；训练/验证 clean 内容交叉重复会报错。当前读取灰度图后缩放到 [0,1]，预期这些外部数据已经采用配置约定的教师输入表示。

没有真实配对数据时，需明确启用 synthetic，向外部 clean 图像乘 Gamma(L,L) 噪声；这是模拟训练条件，散斑独立性、视数、裁剪和域差异都应写入论文。不能把带噪 MSTAR 原图无声视为真实无散斑目标。

`teacher.input_space` 支持 display/amplitude/intensity；后两者根据原 PNG 的 dB 截断映射做可逆近似。原图已经量化和截断，不能恢复真实原始复数 SAR 或完整动态范围；域转换只是保持网络接口一致。若教师按 intensity 训练，需要确保训练数据预处理也是归一化强度表示，不能仅修改配置标签。

TransSAR 分支仅提供 `teacher.type=torchscript` 的外接接口；须提供行为、数值域、输出形状正确的教师及来源记录。未实现其完整原训练流程，不能将外接接口写成已完成 TransSAR 数值复现。Lee 被限制为 smoke/显式非论文消融。

## 尚需在正式研究中确定的细节

- 当前完成 SAR-CAM 分支；未完成两类教师全部原论文配置与训练复现。
- 论文参考模型分支的扩散训练更新数量存在区别；`paper.yaml` 按 SAR-CAM 记录 690000 次更新。本项目 benchmark 默认 200000，是统一协议起点，不是原论文等价设置。
- 论文可用材料未充分明确独立引导损失、精确净化噪声时刻等全部细节；当前没有凭空增加所谓 SAR 专属 guidance loss，noise_steps=80 是显式假设，需验证集搜索。
- 扩散骨干、AdamW/EMA、批大小、分类器骨干和输入表示采用本工程方案；与原论文不同之处应在实验章节逐项列出。
- 教师错误可能平滑掉散射结构；生成先验、增强分类器和鲁棒性之间需做单因素消融。本工程接口尚未加入用户后续散射中心约束，这属于后续研究方法。

## 实际验证

已运行 SAR-CAM 教师的一轮程序检查、MSTAR train/val 参考生成、2 步扩散训练、原图/参考 1:1 分类增强、完整链 PGD/EOT 和可视化。**教师 smoke 使用四张合成随机图案，不能用于实际 SAR 去散斑或论文性能实验。** [具体运行记录](../../comparisons/实现验证记录.md) 中保留来源与数据配置。下一步需要准备可信去散斑训练数据/权重、核验参考质量，再进行完整训练和攻击评估。
