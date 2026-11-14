# GitHub 与服务器部署

更新：2026-11-09。仓库：`Iamairs/My_AdvPurification`，私有仓库。下面命令在 Linux 服务器的项目根目录执行；Windows 也可使用相同 Python 入口。

通用接口已扩展至 CIFAR-10、RGB/灰度图像目录和多分类器配置，参见[通用接口与配置实验指南](通用接口与配置实验指南.md)。本文迁移包仍专用于 MSTAR；CIFAR 数据与相应分类器另行准备，可在同一个 paths.local.yaml 中配置各自独立的路径。

2026-11-14新增SGCIF-VAE，见[方法与服务器命令](../methods/sgcif_vae/README.md)。从头训练只需当前MSTAR数据，配套ResNet从头联合训练；作者AT/TR权重由`python -X utf8 scripts/sgcif_vae/fetch_weights.py`另下载。优先batch64来源对齐，batch1为补充，保留原BN。本机已完成AT原尺寸100轮和全测试集干净评估；TR完整训练与测试集强攻击尚未完成，见[训练记录](../methods/sgcif_vae/本机训练记录_2026-11-14.md)。

## 1. 克隆后还缺什么

GitHub 保存源码、配置模板、测试、文档及第三方来源清单。以下资源需要另行准备：

| 资源 | 当前状态 | 获取方式 |
|---|---|---|
| MSTAR v3 PNG、转换清单、归一化信息 | 本机已有，5172 张，train/val/test=2334/413/2425 | 单独传输本次生成的资源 ZIP |
| 新版基础 ResNet-18 | 本机已有，完整测试集 2152/2425 | 同一个资源 ZIP |
| TransSAR 发布教师权重 | 本机已有且已核验 | ZIP 内包含，也可运行下载脚本 |
| 原始 DiffPure / RRPD / guided-diffusion / SAR-CAM / TransSAR / AutoAttack / SGCIF-VAE 源码 | 固定七个 commit | 运行 `fetch_sources.py` 恢复，保留原许可证 |
| SGCIF-VAE作者AT/TR权重 | 已下载并严格加载；不等于当前v3数据适配模型 | 独立`sgcif_vae/fetch_weights.py`及official配置 |
| guided 256 官方扩散先验 | 本机尚未下载 | `fetch_weights.py --asset guided_diffusion_256` |
| DiffPure NCSN++ 官方 checkpoint | 本机尚未下载，仅 score 分支需要 | 按官方 README 单独获取 |
| RRPD 对抗专家和净化专家 | 没有新版数据上的正式训练权重 | 在服务器生成离线数据后训练 |
| SAR-ADP 扩散模型和增强分类器 | 没有新版数据上的正式训练权重 | 用 TransSAR 生成参考后训练 |
| SAR-CAM 官方教师权重 | 尚缺可核验权重 | 不能直接运行该教师的正式实验 |
| GPU 环境及足够的显存、磁盘 | 按服务器配置 | 配置 CUDA 版 PyTorch；运行前检查可见 GPU |

本项目不需要在服务器安装完整 My_AdvDetect 工程；配置资源包后直接读取其中的数据和分类器。旧 v1、v2 数据或旧权重不能替代本次 v3 包。

## 2. 登录、克隆和安装

私有仓库需要账号权限。可以先用 GitHub CLI 交互登录，再克隆；也可以使用已经配置的 SSH 身份。不要把访问令牌写进配置或提交到仓库。

```bash
gh auth login
gh repo clone Iamairs/My_AdvPurification
cd My_AdvPurification
conda create -n advpur python=3.11 -y
conda activate advpur
```

先安装适合服务器驱动的 GPU 版 PyTorch/torchvision。本机验证版本是 PyTorch 2.5.1+cu121、torchvision 0.20.1+cu121；目标服务器选择相应安装渠道。随后安装固定的其他依赖：

```bash
python -m pip install -r envs/common/requirements.txt
python -m pip install -e . --no-deps
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
python -X utf8 scripts/common/fetch_sources.py
```

六个上游仓库不直接提交到本项目 Git，也不是缺少目标的 Git 子模块。恢复脚本校验固定 commit，已有源码如果被修改会拒绝静默覆盖。服务器需能访问 GitHub；下载 guided 先验还需要访问发布方存储站点。依赖清单固定在 `envs/common/requirements.txt`，完整本机环境快照仅作参考。

## 3. 传输和配置资源包

本机已生成：

```text
exports/server_resources_mstar_v3_20261109.zip
SHA256: 452373c000b18332ba2851a2dc7016f99a6b26f99809bb90389b33ff85445643
```

ZIP 不上传 GitHub。把它通过自己的服务器传输方式复制到服务器，解压到例如 `/data/advpur_resources`。解压后该目录应直接包含 `export_manifest.json`，而不是再嵌套一层同名目录：

```bash
sha256sum server_resources_mstar_v3_20261109.zip
mkdir -p /data/advpur_resources
unzip server_resources_mstar_v3_20261109.zip -d /data/advpur_resources
python -X utf8 scripts/common/configure_resources.py \
  --bundle /data/advpur_resources --install-pretrained
```

此脚本先核验所有文件哈希和代码固定的数据/分类器摘要，再写入不提交 Git 的 `configs/paths.local.yaml`；同时将包内 TransSAR 权重安装到本工程约定位置。已有不同的本地路径配置会明确报错，需要先检查，确认替换时可显式添加 `--force-config`。

资源包包含：`mstar/{train,val,test}`、`conversion_manifest.json`、`dataset_summary.json`、`classifier.pt`、`baseline_metrics.json`、`pretrained/trans_sar.pth` 和逐文件 SHA256 清单。不是训练输出备份，不包含旧专家、旧缓存和历史实验结果。

以后需重新导出时，在已有资源机器执行，目标目录必须不存在：

```bash
python -X utf8 scripts/common/export_resources.py \
  --destination exports/新的资源包目录 --with-images --with-pretrained --zip
```

不要改写转换清单来修正本地绝对路径；本工程根据清单中的相对 `output` 字段读取 PNG，保持清单摘要不变。

## 4. 先验证安装和基础分类器

```bash
python -X utf8 run.py doctor
python -X utf8 -m tests
python -X utf8 scripts/common/verify_resources.py --config configs/common/verify_existing.yaml
```

完整资源核验预期得到十类、128×128 灰度、test=2425、correct=2152、accuracy≈0.8874226804，并检查输入梯度和归一化一致性。若不一致，先排查数据与权重，不要直接启动三种防御的正式对比。

需要验证整个训练和评估流程时可运行 `python -X utf8 scripts/common/smoke_suite.py`。这会生成短训练小模型和合成教师测试数据，所有结果标为 smoke，仅说明程序流程运行成功。

## 5. 正式算法资源与运行顺序

```bash
# DiffPure guided-SDE 和 RRPD 共用的官方扩散先验
python -X utf8 scripts/common/fetch_weights.py --asset guided_diffusion_256
# 未使用带教师的资源包时，可单独获取 TransSAR
python -X utf8 scripts/common/fetch_weights.py --asset trans_sar

# 无防御基线：完整测试集、统一攻击协议
python -X utf8 run.py evaluate --config configs/experiments/shared/linf8.yaml
# DiffPure 原始 guided VP-SDE / adjoint 路线
python -X utf8 scripts/diffpure/evaluate.py --config configs/experiments/diffpure/sde_guided.yaml
```

guided 权重是大文件；本机没有下载，因此本次没有完成该发布权重的正式评估。下载器会记录实际摘要，不编造上游没有给出的校验值。若做 score-SDE 分支，从 [DiffPure 官方模型说明](https://github.com/NVlabs/DiffPure#data-and-pre-trained-models)取得 `vp/cifar10_ddpmpp_deep_continuous` 对应 checkpoint，放在 `checkpoints/diffpure/pretrained/checkpoint_8.pth`，然后使用 `sde_score.yaml`。

RRPD 的服务器顺序为：下载先验 → `build_expert_data.py` → 分别训练 adversarial/purified 专家 → 带两个专家权重进行完整系统评估。正常专家复用本次新版 ResNet-18。`released_staged.yaml` 为当前主路线；联合目标重建版另作实验。

SAR-ADP 的顺序为：TransSAR 教师 → 分别生成 diffusion/classifier 参考 → 训练扩散模型 → 训练增强分类器 → 传入两个新权重评估。生成的参考和新权重必须来自 v3 数据。SAR-CAM 权重、SAR-ADP 原作者精确网络/净化时刻仍有缺口，不能将适配配置称作严格原论文数值复现。

RRPD 和 SAR-ADP 的逐条命令及模块/系统比较见[服务器运行与基线协议](服务器运行与基线协议.md)。不要把 `smoke.yaml` 产生的权重填入正式主表。显存需求随模型、输入尺寸和完整链攻击计算图变化；本机 4 GB 小模型验证不能据此保证大型先验能在同等显存跑强攻击。

## 6. 产物保存和迁移

默认输出到 `outputs/<method>/<dataset>/<classifier>/<task>/<日期>/<run_id>/`，按方法和任务分开。中间参考图按配方哈希保存在 `data/derived/<method>/`。正式实验应额外备份 outputs、参考清单、模型、资源包和对应 Git commit；这些内容都不会随 GitHub 克隆自动恢复。

所有路径相对于项目根目录解析，服务器本地路径放 `configs/paths.local.yaml`。多台服务器各自配置自己的路径，不修改公开配置中的数据摘要，也不把机器绝对路径提交到 Git。
