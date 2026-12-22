# MSTAR 分区净化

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
