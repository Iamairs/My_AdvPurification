# SAR 对抗净化实验工程

线性 MSTAR 的数据、配套分类器和净化基线在 [codex/mstar-linear-base](https://github.com/Iamairs/My_AdvPurification/tree/codex/mstar-linear-base/docs/research/diffpure/mstar_linear)。[首步机制与局部结构实验](https://github.com/Iamairs/My_AdvPurification/tree/codex/mstar-linear-spatial/docs/research/diffpure/mstar_linear/spatial)单独维护。较早的实验可在[原始记录](https://github.com/Iamairs/My_AdvPurification/tree/222927e512dc0eef31b4d3b3128f1e6c972fd901/docs/research/diffpure)中查看。

实现 `diffpure`、`rrpd`、`sar_adp`、`sgcif_vae` 的训练、净化、完整链攻击、结果记录与比较。公共实现与各方法的源码、配置、脚本、测试及产物分别组织。SGCIF-VAE 完整系统保留原配套分类器从头联合训练。

**2026-12-28 起，新 MSTAR 实验默认使用线性幅度版及包内匹配分类器。** [安装、版本选择和净化重训](docs/research/diffpure/mstar_linear/README.md)及[实验记录](docs/research/diffpure/mstar_linear/实验记录.md)。新版 ResNet-18 在干净测试集判对 2370/2425 张（97.73%）。旧实验保留各自的 sqrt v3 和历史分类器配置。旧图像缓存和权重不能跨版本复用。

**2026-11-14：新增[SGCIF-VAE复现与服务器指南](docs/methods/sgcif_vae/README.md)。** 按用户确认，优先batch64发布实现对齐，保留原BN；batch1单列补充。AT/TR、train16/train8、发布损失/论文目标分别命名；已取得并核验作者AT/TR权重。本机RTX3050 Laptop 4GB已完成当前v3数据上的AT原尺寸100轮训练，完整测试集干净准确率batch64=98.14%、batch1=97.40%；详见[本机训练记录](docs/methods/sgcif_vae/本机训练记录_2026-11-14.md)。TR完整训练及测试集强攻击尚未完成，不能称已完成论文数值复现。

**2026-11-09 历史版本**使用修正解码后的 MSTAR v3 sqrt 显示数据和当时的 ResNet-18。该版完整测试集复核为 **2152/2425 = 88.7423%**。解码修正前的 91.8351% 已撤回。详见[资源更新与清理记录](docs/common/资源迁移与清理_2026-11-09.md)。

## 按配置切换数据和分类器

已提供 MSTAR、原生 CIFAR-10 和灰度/RGB 图像目录接口；分类器支持 ResNet 系列及自定义 Python 工厂。通过 `--overlay` 组合数据集、分类器和方法，通过实验矩阵扫描随机种子、净化时刻等条件。完整用法见[通用接口与配置实验指南](docs/common/通用接口与配置实验指南.md)。

```bash
# 查看原生 RGB CIFAR-10 的完整配置
python run.py evaluate --config configs/experiments/diffpure/cifar10_sde.yaml --print-config
# 切换分类器（需要另外提供匹配权重）
python scripts/diffpure/evaluate.py --config configs/experiments/diffpure/cifar10_sde.yaml --overlay configs/classifiers/cifar10_resnet34.yaml
# 检查多条件实验计划，不执行训练或评估
python scripts/comparisons/run_matrix.py --config configs/experiments/comparisons/diffpure_matrix.yaml --dry-run
```

CIFAR 正式实验需另备数据、分类器和官方 score 权重；SAR-ADP 现有教师仍限定灰度 SAR。原始 score 训练入口和 SDE 多轮决策仍未扩展，不会静默替换成其他算法。

## 在新服务器运行

先阅读[GitHub 与服务器部署](docs/common/GitHub与服务器部署.md)，按顺序准备环境、固定第三方源码及单独传输的资源包。GitHub 不包含 MSTAR、模型权重、缓存和实验输出。

```bash
python -m pip install -r envs/common/requirements.txt
python -m pip install -e . --no-deps
python -X utf8 scripts/common/fetch_sources.py
python -X utf8 scripts/common/import_mstar_linear.py ../MSTAR_Linear.zip
python -X utf8 run.py doctor
python -X utf8 -m tests
python -X utf8 scripts/common/verify_resources.py --config configs/common/verify_existing.yaml
```

先安装适合服务器驱动的 GPU 版 PyTorch/torchvision，再装其他依赖。已验证 Python 3.11、PyTorch 2.5.1+cu121、torchvision 0.20.1+cu121。路径配置使用项目根目录解析，`configs/paths.local.yaml` 不提交 Git。资源配置脚本会校验迁移包全部文件。

## 方法入口与复现边界

| 方法 | 当前主入口 | 还需要什么 |
|---|---|---|
| 线性 MSTAR 原生 DiffPure | `configs/experiments/diffpure/mstar_linear_train.yaml` | 原始线性包和固定版本的 guided-diffusion 源码 |
| DiffPure | `configs/experiments/diffpure/sde_guided.yaml` | 下载官方 guided 256 扩散权重；原 VP-SDE/adjoint 已保留 |
| DiffPure score | `configs/experiments/diffpure/sde_score.yaml` | 单独准备官方 NCSN++ checkpoint 与 EMA |
| RRPD | `configs/experiments/rrpd/released_staged.yaml` | 官方扩散先验、生成离线对抗/净化数据、分别训练专家 |
| SAR-ADP | `configs/experiments/sar_adp/trans_sar.yaml` | 已有 TransSAR 教师；仍需在新版数据上生成参考、训练扩散与增强分类器 |
| SGCIF-VAE | `configs/sgcif_vae/mstar_at.yaml`、`mstar_tr.yaml` | 当前MSTAR v3上从头联合训练；作者权重可单独下载检查，原BN保留 |

```bash
python scripts/common/fetch_weights.py --asset guided_diffusion_256
python run.py evaluate --config configs/experiments/shared/linf8.yaml
python scripts/diffpure/evaluate.py --config configs/experiments/diffpure/sde_guided.yaml
```

训练和正式评估的完整命令、模块比较与完整系统比较见[服务器运行与基线协议](docs/common/服务器运行与基线协议.md)。方法细节：[DiffPure](docs/methods/diffpure/README.md)、[RRPD](docs/methods/rrpd/README.md)、[SAR-ADP](docs/methods/sar_adp/README.md)。

**代码可运行不代表已经完成论文数值复现。** RRPD 发布脚本路线与论文联合目标重建版分开记录；SAR-ADP 的精确骨干宽度、净化时刻及 SAR-CAM 权重仍缺少确认。`smoke` 仅验证流程，不能用于论文主表。自然图像预训练先验迁移到 SAR 的通道与尺寸处理显式记录，不删除原始 SDE。

## 目录与实验约定

```text
src/advpur/common/                         公共实现
src/advpur/methods/<method>/               方法专属实现
configs/{methods,experiments}/<method>/    方法配置
scripts/<method>/                         方法命令
tests/methods/<method>/                   方法测试
docs/methods/<method>/                    方法说明
third_party/{sources,assets}.json          固定来源与版本
outputs/<method>/<dataset>/<classifier>/<task>/<日期>/<run_id>/
data/derived/<method>/<dataset>/<recipe_hash>/
checkpoints/<method>/pretrained/
```

方法为 `diffpure / rrpd / sar_adp / sgcif_vae`，公共资源核验为 `shared`。SGCIF-VAE配置独立位于 `configs/sgcif_vae/`。RRPD 专家另按任务分目录。运行保存解析配置、源码/资源哈希、随机状态、日志、权重、逐样本指标和图像；比较报告进入 `outputs/comparisons/`。

MSTAR 输入为 128×128 单通道 [0,1] PNG；通用接口另支持 RGB，尺寸和通道由配置声明。分类器归一化仅执行一次。数字攻击固定 L∞=8/255；完整链保留输入梯度，随机防御使用 EOT，并集统计包含正常误分类。协议见[公共实验协议](docs/common/实验协议.md)。

第三方源码通过脚本恢复固定 commit，保留原仓库许可证与来源；不将嵌套仓库提交为不可恢复的目录。详细来源见[third_party/README](third_party/README.md)。`论文/` 原文、数据、权重、输出、临时文件和本机路径均排除 Git。

小规模完整流程检查：

```bash
python -X utf8 scripts/common/smoke_suite.py
```

该检查会产生各方法的小模型和测试产物，SAR-CAM 教师训练使用明确标记的合成图案，只用于软件验证。正式大模型的训练和完整链强攻击请在合适的 GPU 服务器上执行。
