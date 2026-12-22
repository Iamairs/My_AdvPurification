# MSTAR 分区净化

[实验总览](实验总览.md) · [按时间查看实验进展](实验进展.md) · [强度复核](自适应强度实验记录.md) · [散射保护](散射保护实验记录.md) · [区域归因](区域归因实验记录.md)

[实验结果和逐图对照](实验记录.md) · [配置](../../../configs/experiments/research/regional/mstar.yaml) · [分区实现](../../../src/advpur/research/regional/routing.py)

本研究以 main 的 cd2b05a 为起点。四篇论文的原文与转写见[论文目录](../../../论文/对抗净化-新/)。Divide and Conquer 第 3 节以多层激活范数、空间 softmax 和阈值并集构造掩码，重点区域先去强噪声，其他区域沿前向轨迹，后期一起去噪。本实现用连续权重、多层标准化激活均值和 DDIM 网格作 SAR 适配。IntensPure 区分攻击强度，PuriFlow 关注细节保真，D-GDP 用去噪先验引导恢复。这里借鉴问题设置，没有复现这些论文的特定网络或宣称达到原论文指标。

## 单图推理

输入是 [0,1] 的 128×128 单通道强度图。每张划成 16×16 个 8×8 单元。定义 R 为逐图空间去均值、除以标准差（方差加 1e-6）、再用 sigmoid 压缩。

- S 是结构重要性代理。每块取标准差，加一半的峰值与均值之差，再加块均值与周围 5×5 块上下文均值之差的绝对值，最后取 R。另一路 S 对冻结 ResNet-18 的四个 stage 分别取通道 L2 范数，缩放到 16×16，分别取 R 后平均。全程不读真值类别。
- A 由共享卷积骨干的一个独立输出头预测。监督时先把扰动除以 8/255，再对每个 4×4 子块取带符号平均，每个 8×8 块内的四个均值取均方根。它偏向检测局部方向一致的扰动，正负交错的高频扰动可能抵消。A 不是攻击概率。训练时另一个头预测带符号的逐像素扰动 d。损失为归一化逐像素 MSE、两倍 4×4 均值 MSE 和四倍 A 的 MSE 之和。
- 令 a = R(A)，联合优先级 P = a − 0.6 S + 0.3 a S。四个角点 (S,a) = (1,0)、(0,0)、(1,1)、(0,1) 对应 −0.6、0、0.7、1。高 S 高 A 的区域仍恢复，力度低于低 S 高 A 区域。结构保护在本版通过降低局部强度实现，未引入独立的几何重建损失。系数是预设的首轮假设。
- 将优先级双线性插值至原尺寸，减空间均值后除以最大绝对值（下限 1e-5）得到 w。重建器输出 clip(x − (0.7 + 0.3w)d)。扩散采用 T = 180 + 60w。均匀组 w=0。平移对照把 w 沿两轴各循环移动 64 像素，保留直方图。相同均值不能保证相同有效噪声方差或实际改动。A 的归一化会放大干净图上很小的空间差别。
- DDIM 计数网格为 240、210、180、150、120、90、60、30、1，模型索引减一。每步从 c 到 p，若 p≥120，将同噪声前向状态与反向更新按 clip((T−p)/(c−p),0,1) 混合，后续全图联合去噪。均匀组在 180 档重新落到前向状态，前两次预测被覆盖，全部组执行 9 次预测。计算量对齐指去噪网络调用数，额外估图开销未作为加速收益。

```python
import torch
from advpur.research.regional import Restorer
from advpur.research.regional.routing import RegionalPurifier
from advpur.common.config import resolve_path

ck = torch.load(resolve_path("outputs/regional/mstar_v1/restorer_6101.pt"),
                map_location="cpu", weights_only=True)
net = Restorer()
net.load_state_dict(ck["weights"])
purify = RegionalPurifier(net).eval().requires_grad_(False).cuda()
# x 是 GPU 上的 [B,1,128,128] 浮点图像
z, maps = purify(x, return_maps=True)
```

传入 prior 为仓库的 DiffusionPurifier（DDIM、eta=0）可切换为扩散，传入 classifier 为冻结的单通道 ResNet-18 可替换 S。可显式传入与 x 同形的 noise。推理模块允许对输入求导。统计脚本为节省显存使用 no_grad，仅测固定缓存迁移。只有标作 oracle_energy 的离线分配使用了配对干净图。

## 复跑

脚本需要项目环境、pandas、matplotlib 和 CUDA。从项目根目录执行。先按本机情况修改 YAML 中的资源路径，使用新的 regional.output 目录防止覆盖。配置支持重复传入 --set。

```bash
export PYTHONPATH=src
python scripts/research/regional/train.py
python scripts/research/regional/evaluate.py
python scripts/research/regional/localized.py
python scripts/research/regional/diffusion.py
python scripts/research/regional/diffusion.py --set regional.confirm=true
python scripts/research/regional/summarize.py
python scripts/research/regional/plot.py
python -m pytest -q tests/research/regional
```

训练和评估的协议、完整 ID、缓存及权重指纹、逐图 CSV、三个模型和 SHA256SUMS 保存在 outputs/regional/mstar_v1。权重和攻击缓存不入库。

## 局部净收益与全图门控

[干预和复核记录](实验记录.md#2026-12-22-局部净收益实验预设) · [推理模块](../../../src/advpur/research/regional/gain.py) · [诊断表和图](results/gain/)

新增两种单图策略。它们复用同一个 DDIM、冻结分类器和 Restorer 6101。推理只看一张输入，训练标签由旧 PGD10 配对生成。对照组只改变强度图，DDIM 仍然调用去噪器 9 次，逐图平均时刻 180。

### 估计局部处理效果

1. 在 4×4 网格中均匀随机选 8 格为 +1、其余为 −1，用原来的插值和归一化得到 w。对同一张图分别按 w、−w 净化，干净和受扰两路及两个分区方案共用同一高斯场。实测的是分区 DDIM 完整输出。每幅训练图只观察一次互补分区对照。
2. 记 M 是分类器真实类 logit 与最高其他类 logit 之差。受扰图的 B 标签为 M(w)−M(−w)，干净图的 C 标签为 M(−w)−M(w)。正的 B 表示这次调换使受扰图的间隔上升，正的 C 表示干净图的间隔下降。两者保留符号，量纲均为 logit 差。
3. 特征取 16×16 的四层注意力 H、结构 S、局部可疑度 A、均值、最大值、归一化半径平方，以及 H、S、A 的三个两两乘积和三个平方。将 w 池化到相同尺度，每个通道用与 w 逐点乘积的空间均值作设计量。干净与受扰观察分别作为输入，监督同一对 B、C。设计量除以各通道训练 RMS 后，拟合两个无截距岭回归，目标为平均平方误差加 0.1 倍权重平方和。
4. 推理将回归权重还原到原尺度，逐位置打分。用 B−βC 生成强度图，按原规则插值和归一化。仅 B 和净收益双轴循环平移半幅为消融。可识别的是相对空间偏好，常数项被零均值掩码消去。跨区域作用、非线性的去噪过程和噪声实现都会影响间隔，这个线性近似不能给出单个像素的独立因果贡献。归一化还会把很小的分数起伏放大。

### 全图可疑度门控

A 的空间定位不准时，仍可检查全图均值能否帮助决定是否启用注意力加强。设 L 为干净训练图的 A 均值 95% 分位，U 为受扰训练图的 5% 分位。令 g = sigmoid(6 × (mean(A) − (L+U)/2)/(U−L))，再令 T = 180 + 60g × allocate(H)。g 接近 0 时趋向均匀，接近 1 时趋向原注意力方案。它没有跳过净化，也不使用真实类别或已知输入类型。该策略与净收益回归分开检验，没有使用 B、C。输入类型、灰度编码或扰动来源改变时，这个标定可能失效。

### 复跑与推理

先按上节生成 restorer_6101.pt、ddim.json、confirm.json 和 confirm.csv，保留相同的 regional.output。用新的 gain.output 保存干预、模型与统计。训练和验证的随机分区随各自的噪声生成器推进；重复实验回放原分区并逐项断言一致。

```bash
export PYTHONPATH=src
python scripts/research/regional/intervene.py
python scripts/research/regional/gain_eval.py
python scripts/research/regional/gain_repeat.py
python scripts/research/regional/gain_alignment.py
python scripts/research/regional/gain_plot.py
python scripts/research/regional/gain_report.py
python -m pytest -q tests/research/regional
```

```python
from advpur.research.regional.gain import GainRouter, GainPurifier

# prior、clf、net 分别为相同的 DDIM、冻结分类器、Restorer 6101
payload = torch.load(resolve_path("outputs/regional/mstar_gain_v1/router.pt"),
                     map_location="cpu", weights_only=True)
router = GainRouter(**payload["params"])
defense = GainPurifier(prior, clf, net, router, payload["beta"],
                       method="gated_attention").eval().requires_grad_(False).cuda()
z, maps = defense(x, noise=torch.randn_like(x), return_maps=True)
```

method 可用 gain、benefit、gain_shift、gated_attention、uniform、attention。maps 中的 B 和 C 是相对得分，gate 是每图单个系数，T 是实际的逐像素时刻。示例沿用上文的 torch、resolve_path 和 x。复现本次评估精度设置时，只有 regional_ddim 在 BF16 自动混合精度下运行，具体见 gain_eval.py。评估统计启用 no_grad，整链白盒研究须另行保留输入梯度并对多个随机场使用 EOT。

## 单图自适应强度

[实验记录](自适应强度实验记录.md) · [配置](../../../configs/experiments/research/regional/adaptive.yaml) · [推理模块](../../../src/advpur/research/regional/bundle.py)

只使用已导出的推理包时，把 inference.zip 解压至项目根目录，或把下面的 inference 换为解压目录绝对路径。按项目安装已固定的 guided-diffusion。输入 x 为浮点数、单通道、128×128，灰度表示为 MSTAR sqrt v3 的 [0,1]，分类器内部完成归一化。

```python
from advpur.research.regional.bundle import load_bundle
model = load_bundle("inference", device="cuda", layout="uniform", floor=1, bf16=True)
z, maps = model(x, return_maps=True)
logits = model.classifier(z)
```

layout 可用 uniform、attention、shift、structure、center。floor 在本次复核中比较 1 和 90，fixed=True 固定全图高端时刻。maps 里的 gate、T、allocation 分别为可疑度门控、逐像素时刻与归一化空间分配。若想对齐同一批图的随机噪声，可显式传入 draws，由 9 个与 x 同尺寸的标准高斯张量组成。η=0 时仅用第一个张量。训练或梯度检查建议关闭 bf16。

从头复核需先完成上文的原始分区和局部净收益实验并保留输出，再运行下列命令。测试还依赖 MSTAR 原片、两批现成缓存以及训练和验证用的 RELAX 热图。脚本根据仓库根目录解析配置中的路径。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cfg=configs/experiments/research/regional/adaptive.yaml
dir=scripts/research/regional
for name in adaptive_screen adaptive_refine adaptive_gates train_suspicion train_texture adaptive_select
do
  python "$dir/$name.py" --config "$cfg"
done
python "$dir/adaptive_select.py" --config "$cfg" --set floor_study.enabled=true
for name in export_test_reference adaptive_stats adaptive_check export_adaptive adaptive_plot
do
  python "$dir/$name.py" --config "$cfg"
done
for stage in validation primary extended
do
  python "$dir/adaptive_compare.py" --config "$cfg" --set comparison.stage="$stage" --set floor_study.compare=true
  python "$dir/adaptive_report.py" --config "$cfg" --set comparison.stage="$stage" --set floor_study.compare=true
done
python "$dir/adaptive_variance.py" --config "$cfg"
python "$dir/adaptive_stability.py" --config "$cfg"
python "$dir/adaptive_gate_audit.py" --config "$cfg"
python "$dir/adaptive_figure.py" --config "$cfg"   # 需要 primary 首种子的 uniform 和 attention 输出
```

如需事后查看第一份噪声的完整输出，可在首次运行 primary 对照时额外传入 `--set 'comparison.save_images=[fixed,uniform,attention,shift,structure,joint,floor_uniform,floor_attention]'`。这些数组仅用于离线诊断，按 protocol.json 的 ID 顺序排列。读取前核对 images_8741/manifest.json、对应的预测表和数组哈希。完整预测表按种子落盘，重复调用会跳过同协议下已完成的种子。
