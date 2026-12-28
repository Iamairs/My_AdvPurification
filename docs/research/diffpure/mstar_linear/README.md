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

## 原生 DiffPure

选好一张物理卡并将其设为唯一可见 GPU，再执行训练。逻辑索引为 `cuda:0`。

```bash
python -u run.py train_diffusion --config configs/experiments/diffpure/mstar_linear_train.yaml
```

每 1000 步用固定随机数评估 EMA 的完整验证集损失，更新 `checkpoints/last.pt`，出现更低损失才覆盖 `checkpoints/best.pt`。意外中断可追加 `--set training.resume=<运行目录>/checkpoints/last.pt`。续训会开启新目录，需保留上一段的最佳权重并按所有阶段的最低损失核对。原生先验与多档共享网络从各自的随机初始化开始，监督目标和学习率配置见各自的运行记录。
