# 25｜基于潜空间对比对齐扩散模型的 SAR 图像去斑（DiLCA）

> 原题：SAR image despeckling via diffusion models with latent-space contrastive alignment  
> 作者：Fuyu Bo、Jing Fang、Yi Li、Xiaole Ma、Yigang Cen、Shaohai Hu  
> 期刊：Expert Systems With Applications, 334 (2027), 134703  
> DOI：10.1016/j.eswa.2026.134703  
> 2026 年 5 月 14 日收稿，9 月 4 日修回，10 月 10 日录用，10 月 15 日在线发表。  
> 作者单位：北京交通大学计算机与信息技术学院、先进轨道交通自主运行国家重点实验室、视觉智能+X教育部国际合作联合实验室；山东师范大学通信与电子工程学院；贵州省建设工程质量安全协会。通讯作者：Xiaole Ma、Yigang Cen。  

## 摘要

合成孔径雷达（SAR）图像中固有的斑点噪声构成了一个重要障碍，因为它严重妨碍视觉解译并降低后续分析任务的有效性。尽管扩散模型近期在低层次图像恢复方面展现出巨大潜力，但将标准扩散形式应用于 SAR 去斑仍具有挑战性。主要障碍包括高斯扩散扰动与乘性、信号相关的斑点噪声之间的不匹配，以及迭代采样对不稳定中间表征的敏感性。本文提出 DiLCA，一种具有潜空间对比对齐机制的 SAR 图像去斑条件扩散框架。DiLCA 不将含斑观测图像视为无条件扩散链的起点，而是将含斑图像用作显式条件，在整个反向去噪过程中提供观测引导。为了更好地平衡斑点噪声抑制与结构保持，本文设计了一种双域增强去斑块，联合捕获空间多尺度上下文和小波域特征，并通过基于注意力的机制整合这些特征，以促进跨域交互。此外，引入潜空间对比正则项，使同一场景在不同噪声水平下具有一致的嵌入表示，促进跨扩散时间步的噪声不变表征学习。在模拟和真实 SAR 数据集上的全面评估证明了 DiLCA 的有效性，与当前先进的去斑方法相比，它获得稳健的定量结果和更好的视觉保真度。

**关键词：** SAR 去斑；斑点噪声；扩散模型；对比学习。

## 1. 引言

由于能够不受光照或气象条件的限制获取数据，合成孔径雷达（SAR）已成为地球观测的关键技术，是土地覆盖制图（Liu et al., 2026; Rahimi & Sharifian, 2025）、城市监测（Li et al., 2025a; Norouzi et al., 2024）、灾害评估（Pan et al., 2023; Zhang et al., 2024）及环境变化检测（Baek & Jang, 2024; Dong & Song, 2025）等多种应用的重要工具。然而，雷达系统的相干采集机制不可避免地引入斑点噪声（Xie et al., 2002）。不同于光学遥感中常见的加性噪声（Tian et al., 2025），SAR 斑点噪声具有乘性，给图像恢复带来了独特挑战。因此，有效的去斑算法应在抑制斑点噪声的同时保留重要纹理和结构信息。如何在平滑与细节保持之间取得最佳平衡，仍然是 SAR 去斑的关键挑战。

在过去数十年中，人们提出了多种去斑技术。经典空间域滤波器利用局部统计模型稳定辐射强度变化（Lee, 1980）。尽管计算效率较高，这些方法往往会过度平滑非均匀区域或在边缘附近引入伪影。变换域方法利用多尺度表示，通常能够更好地保持结构（Cozzolino et al., 2014; Parrilli et al., 2011）。然而，其性能在很大程度上依赖预先定义的阈值规则（Fang et al., 2023; Wang et al., 2022）。更先进的基于模型的方法，包括变分与贝叶斯形式，通过引入显式先验提高去斑性能。基于全变分、稀疏与低秩表示以及非局部自相似性的方法在保持结构信息方面取得了显著进展（Bo et al., 2024）。不过，这些方法往往需要谨慎调整参数并人工设计相似性度量，限制了其鲁棒性和实际应用能力（Bo et al., 2022; Fracastoro et al., 2021）。

近年来，基于深度学习的数据驱动方法已成为 SAR 去斑的有力替代方案。利用深度神经网络强大的表征能力，可以直接从训练数据中学习含斑观测与干净图像之间的复杂非线性关系。在训练数据充足时，深度学习方法能够有效抑制斑点噪声，同时保留高频结构细节。卷积神经网络（CNN）因能够高效捕获局部空间模式而得到广泛应用（Wang et al., 2025a）。许多基于 CNN 的设计进一步采用多尺度特征或残差学习，提高训练稳定性与细节恢复能力（Bo et al., 2025a; Cheng et al., 2023; Lin et al., 2023; Liu et al., 2023）。然而，CNN 感受野固有的局部性常常限制其有效建模全局上下文和长距离空间依赖的能力。为了增强感知真实性与结构连贯性，近期有研究将生成对抗网络（GAN）用于 SAR 图像去斑。通过对抗学习，基于 GAN 的方法能够锐化边缘并增强视觉细节（Bo et al., 2025b; Wang et al., 2024）。尽管具有这些优点，GAN 的训练通常不稳定，并可能引入不真实的视觉伪影。由于自注意力机制的有效性，Transformer 架构凭借捕获复杂场景全局上下文和长距离依赖的能力受到关注（Liu et al., 2024; Zhang et al., 2025）。然而，Transformer 通常具有远高于 CNN 的计算和内存开销，尤其在高分辨率 SAR 图像中，而且往往依赖大型训练数据集才能有效发挥性能。

近期，扩散模型凭借强大的生成能力和稳定的训练表现，在低层次视觉任务中受到越来越多关注（Croitoru et al., 2023; Li et al., 2025b）。通过学习的反向过程迭代细化含噪变量，基于扩散的方法可以捕获复杂数据分布并实现高质量重建。在 SAR 去斑方面，近期已有多项研究开始调整扩散模型以抑制斑点噪声（Lu et al., 2025b; Perera et al., 2023; Wang et al., 2025b）。然而，直接将扩散模型用于 SAR 去斑仍涉及多项实际挑战。第一，标准扩散形式基于加性高斯扰动，而 SAR 斑点噪声具有乘性和信号相关性。此种不匹配促使研究者采用额外的变换或近似方法，例如对数域处理，但可能降低亮目标或高纹理区域的保真度。第二，大多数扩散去斑流程依赖 U-Net 主干，其特征提取主要由局部卷积主导。这种特征提取可能不足以联合建模多尺度空间上下文与精细结构细节，从而在去噪过程中导致边缘和纹理退化。第三，扩散推理具有迭代性质，因而对跨扩散时间步的表征稳定性敏感。如果中间特征随噪声水平剧烈波动，反向过程可能引入局部不一致。

为解决这些问题，本文提出 DiLCA，一种具有潜空间对比对齐机制的 SAR 去斑条件扩散模型。DiLCA 采用条件扩散形式，将含斑观测作为显式条件，而非无条件扩散链的初始状态。这一设计避免强制观测图像匹配正向过程的高斯先验，并提高迭代去噪的稳定性。为更好地平衡去斑与结构保持，进一步引入双域增强去斑块（DEDB），联合捕获空间多尺度特征与小波域表示，并通过基于注意力的融合机制对它们进行整合。这种跨域交互有助于模型在抑制斑点噪声的同时保持边缘和纹理连续性。此外，为增强反向过程跨扩散时间步的鲁棒性，引入潜空间对比正则项。该正则项鼓励模型针对同一干净图像的不同含噪版本产生一致的特征表示，从而促进噪声不变且结构感知的特征学习。综上，本文主要贡献如下：

1. 将跨时间步潜空间对比学习引入基于扩散的 SAR 去斑。通过显式对齐从同一场景不同含噪版本中提取的特征，DiLCA 鼓励网络保留与场景相关的信息，并学习跨扩散时间步的一致表征。
2. 为支持这种跨时间步表征学习，构建包含双域增强去斑块（DEDB）的条件扩散框架。其中 SMM、WFEM 和 CFM 联合捕获并融合互补的空间域与小波域信息。
3. 在模拟与真实 SAR 图像上开展的大量实验表明，DiLCA 在客观指标和视觉质量方面均具有竞争力。

本文其余内容组织如下：第 2 节回顾 SAR 去斑和扩散模型的相关文献；第 3 节详细介绍 DiLCA 框架的方法；第 4 节介绍实验设置与性能分析；第 5 节讨论；最后第 6 节总结全文。

## 2. 相关工作

### 2.1 去噪扩散概率模型

扩散模型近期已成为图像合成与恢复的强大生成框架（Li et al., 2025b）。通过将生成过程建模为马尔可夫链，扩散模型将复杂且不稳定的生成任务分解为一系列更简单、更稳定的反向过程（Croitoru et al., 2023）。其中，去噪扩散概率模型（DDPM）是最具代表性的形式之一（Ho et al., 2020）。在 DDPM 形式中，正向扩散过程被定义为一条固定链，在 $T$ 个时间步内逐渐向干净数据 $x_0$ 注入高斯噪声。该转移在数学上通过以下马尔可夫性质描述：

$$
q(x_t\mid x_{t-1})=\mathcal N(x_t;\sqrt{1-\beta_t}x_{t-1},\beta_t I).\tag{1}
$$

其中，$\beta_t\in(0,1)$ 表示控制扩散时间步 $t$ 的噪声水平的方差调度，$I$ 为单位矩阵。令 $\alpha_t=1-\beta_t$，$\bar\alpha_t=\prod_{s=1}^{t}\alpha_s$，则给定 $x_0$ 时 $x_t$ 的边缘分布可用闭式形式表示为：

$$
q(x_t\mid x_0)=\mathcal N(x_t;\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I).\tag{2}
$$

$$
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon,\quad\varepsilon\sim\mathcal N(0,I).\tag{3}
$$

训练阶段的核心目标是学习能够从含噪潜变量中恢复干净信号的反向转移。这一反向马尔可夫链通常参数化为：

$$
p(x_{t-1}\mid x_t)=\mathcal N(x_{t-1};\tilde\mu_t(x_t,t),\tilde\beta_t I).\tag{4}
$$

实践中，DDPM 通常通过最小化真实注入噪声与预测噪声之间的均方误差进行训练：

$$
\mathcal L_D=\mathbb E_{x_0,\varepsilon,t}[\|\varepsilon-\varepsilon_\theta(x_t,t)\|_2^2].\tag{5}
$$

其中扩散时间步 $t$ 从 $1,\ldots,T$ 中均匀采样。推理时，从 $x_T\sim\mathcal N(0,I)$ 开始采样，迭代应用学习到的反向转移，生成最终输出 $x_0$。与对抗学习相比，扩散模型通常更易训练，并对数据分布具有更好的覆盖能力。其渐进式去噪行为也非常适合图像去噪、超分辨率和图像修复等低层次视觉任务，可以逐步恢复精细细节。

### 2.2 用于 SAR 去斑的扩散模型

近期，多项研究开始探索将扩散模型用于 SAR 图像去斑（Lu et al., 2025b; Wang et al., 2025b），旨在利用其强大的生成能力，在抑制斑点噪声的同时保留结构细节。为缓解乘性斑点噪声与加性高斯扩散噪声之间的统计不匹配，一些方法在扩散前引入对数域变换。通过近似将乘性噪声转换为加性形式，这些变换提高了与标准扩散形式的兼容性。例如，Xiao 等提出一种无监督去斑方法，在对数域执行基于 DDPM 的恢复（Xiao et al., 2023）。类似地，Ma 等引入 Log–Yeo–Johnson 变换，在扩散过程中利用高斯分布更好地近似 Gamma 分布的斑点噪声（Ma et al., 2024）。

另一个流行方向是条件扩散，其中将含斑 SAR 图像作为显式条件，而非无条件扩散链的起点。这种形式允许反向过程受到观测测量的引导，通常可以提高可控性。Perera 等提出 SAR-DDPM（Perera et al., 2023），引入循环平移（cycle-spinning）策略，增强去斑性能并减少由平移非不变性引起的伪影。Guo 等通过将余弦噪声调度、基于小波的下采样和联合方差预测相结合，开发了一种高效的 SAR 图像去斑条件扩散模型，在降低计算成本的同时改善去噪质量（Guo et al., 2025）。Pan 等将 Swin Transformer 块整合到 DDPM 框架中，以增强全局特征提取并改善细节保持（Pan et al., 2024）。尽管取得这些进展，现有基于扩散的 SAR 去斑方法主要关注斑点噪声统计适配、采样策略或网络效率，而对跨扩散时间步的中间表征一致性研究较少。相比之下，DiLCA 强调表征学习，联合利用互补的空间域和小波域特征，并引入跨时间步潜空间对比对齐，以促进迭代去噪中的噪声不变、结构一致表征。

## 3. 所提方法

DiLCA 与传统基于扩散的去斑网络的不同之处在于，它显式建立不同扩散时间步中间表征之间的联系。具体而言，通过对比学习约束从同一场景不同含噪版本中提取的潜在特征，使其在迭代去噪过程中保留场景相关信息。为给这一过程提供信息丰富的表征，去噪主干引入联合利用多尺度空间和小波域特征的 DEDB。所提框架的概览如图 1 所示。后续各节详细说明总体形式、网络架构与损失函数。

![图1 DiLCA整体架构](assets/25/fig01.png)

**图 1.** DiLCA 架构概览。DiLCA 使用条件扩散模型执行 SAR 去斑。堆叠双域增强去斑块（DEDB）的 U 形主干和潜空间对比正则项支持稳定的迭代去噪。DEDB 结合空间多尺度模块（SMM）与小波特征提取模块（WFEM），捕获互补的空间与频率线索，并将其输出送入跨域融合模块（CFM）自适应整合。

### 3.1 整体流程

图 1 展示了所提 DiLCA 的整体流程，其采用具有跳跃连接的 U-Net 编码器—解码器架构。DiLCA 遵循条件建模策略。给定成对输入：

$$
x_{\mathrm{in}}=\{x_s,x\}\in\mathbb R^{H\times W\times2}.\tag{6}
$$

其中 $x_s$ 表示观测到的含斑 SAR 图像，$x$ 表示对应的潜在干净目标，含斑观测 $x_s$ 被视为条件，而不是反向扩散链的初始状态。据此，反向扩散过程以条件形式重新表述为：

$$
p(x_{t-1}\mid x_t,x_s)=\mathcal N(x_{t-1};\tilde\mu_t(x_t,t,x_s),\tilde\beta_t I).\tag{7}
$$

重建过程从纯高斯噪声 $x_T$ 开始，通过学习到的条件转移迭代细化信号，直至获得干净估计 $x_0$。训练网络时，最小化条件去噪损失，鼓励在每个扩散时间步准确预测噪声：

$$
\mathcal L_D=\mathbb E_{x_0,\varepsilon,t}[\|\varepsilon-\varepsilon_\theta(x_t,x_s,t)\|_2^2].\tag{8}
$$

在架构层面，DiLCA 首先应用 $3\times3$ 卷积提取浅层特征 $F_0\in\mathbb R^{H\times W\times C}$，其中 $H$、$W$、$C$ 分别表示空间维度（高、宽）和通道深度。随后将提取的特征图送入三级编码器—解码器主干，逐步提取更深层表征。每个阶段包含下采样或上采样块及其后的 DEDB。下采样和上采样块使用卷积层实现空间分辨率调整，跳跃连接则保留精细细节并确保跨尺度信息稳定流动。

在每个 DEDB 中，显式提取并整合来自空间域和频域的互补信息。如图 1 所示，DEDB 包含三个关键组件：SMM、WFEM 和 CFM。SMM 利用具有不同感受野的特征捕获多尺度空间上下文。WFEM 侧重于提取频域中的互补表示。为了有效结合空间域与频域信息，引入 CFM 通过基于注意力的交互自适应对齐和融合这些信息。此外，DEDB 提取的特征进一步用于基于对比学习的正则化。潜空间对比正则化的形式与实现详见第 3.3 节。

### 3.2 双域增强去斑块（DEDB）

![图2 SMM和WFEM网络架构](assets/25/fig02.png)

**图 2.** SMM 与 WFEM 的网络架构。

#### 空间多尺度模块（SMM）

如图 2(a) 所示，SMM 被构建为多分支块，以扩大感受野并保持局部细节。SMM 通过将输入 $f\in\mathbb R^{H\times W\times C}$ 划分为四个并行组进行处理，每组包含 $C/4$ 个通道。其中三组使用膨胀率 $d\in\{1,3,5\}$ 的空洞卷积提取多尺度空间特征。较小感受野保留精细边缘和目标响应，较大感受野提供更广泛的上下文信息，用于抑制空间分布的斑点噪声。其余一组通过恒等映射绕过这些操作，从而维持原始特征表示。空洞卷积分支的输出计算如下：

$$
f_m^{(d)}=\operatorname{Conv}_{3\times3}^{(d)}(f_m),\qquad d\in\{1,3,5\}.\tag{9}
$$

其中 $\operatorname{Conv}_{3\times3}^{(d)}(\cdot)$ 表示膨胀率为 $d$ 的 $3\times3$ 卷积。随后通过沿通道维度拼接汇聚所有分支的特征：

$$
f_{\mathrm{cat}}=\operatorname{Concat}(f_m^{(1)},f_m^{(3)},f_m^{(5)},f_{\mathrm{identity}}).\tag{10}
$$

为融合并压缩拼接后的特征，使用由两个卷积层与一个 LReLU 激活函数组成的轻量细化堆栈处理 $f_{\mathrm{cat}}$：

$$
f_{\mathrm{ref}}=\operatorname{Conv}(\operatorname{LReLU}(\operatorname{Conv}(f_{\mathrm{cat}}))).\tag{11}
$$

最后，SMM 采用残差连接，随后通过 $3\times3$ 卷积产生输出特征：

$$
f_{\mathrm{SMM}}=\operatorname{Conv}_{3\times3}(f_{\mathrm{ref}}+f).\tag{12}
$$

#### 小波特征提取模块（WFEM）

如图 2(b) 所示，WFEM 通过小波分解显式利用频域信息。采用基于 Haar 的离散小波变换（DWT），将输入特征 $f$ 分解为四种不同的分量：一个近似子带（低频）与三个细节子带（高频）。

$$
f_{LL},f_{LH},f_{HL},f_{HH}=\operatorname{DWT}(f).\tag{13}
$$

其中 $f_{LL}$ 表示粗尺度近似，主要捕获全局结构和平滑背景信息，而 $f_{LH}$、$f_{HL}$、$f_{HH}$ 对应于与边缘及纹理相关的高频分量。SAR 场景通常包含相对均匀的区域，以及建筑物、道路、陆水交界面和其他结构边界周围的后向散射突变。Haar 小波具有较短的空间支撑及分段常数基，能够对这类突变产生局部响应。将特征分解为不同频率子带，使网络能够以不同方式处理结构信息与噪声。

利用残差块处理低频子带：

$$
\tilde f_L=\operatorname{ResBlock}(f_{LL}).\tag{14}
$$

对于高频分支，WFEM 拼接三个细节子带并使用另一个残差细化块：

$$
\tilde f_H=\operatorname{ResBlock}(\operatorname{Concat}(f_{LH},f_{HL},f_{HH})).\tag{15}
$$

最后，通过逆 DWT 将增强后的子带映射回空间域：

$$
f_{\mathrm{WFEM}}=\operatorname{IDWT}(\tilde f_L,\tilde f_H).\tag{16}
$$

通过显式解耦并细化不同频率分量，WFEM 为空间域特征提取提供互补信息。

#### 跨域融合模块（CFM）

虽然 SMM 和 WFEM 提取互补的空间域与频域特征，但直接合并它们具有挑战性，因为两种表征通常在尺度、侧重点及噪声敏感性方面存在差异。因此，简单拼接或直接相加可能产生次优融合。为解决这一问题，引入 CFM，利用通道注意力与空间注意力机制自适应对齐并融合空间域特征 $f_{\mathrm{SMM}}$ 和小波域特征 $f_{\mathrm{WFEM}}$。如图 3 所示，CFM 首先通过逐元素相加形成粗融合特征：

$$
f_c=f_{\mathrm{SMM}}+f_{\mathrm{WFEM}}.\tag{17}
$$

![图3 CFM网络架构](assets/25/fig03.png)

**图 3.** CFM 的网络架构。

随后将粗特征 $f_c$ 输入通道注意力模块（CAM），该模块由全局平均池化（GAP）、两个带 LReLU 激活的 $1\times1$ 卷积以及 Sigmoid 门控实现。通道门控计算如下：

$$
w_c=\sigma\left(\operatorname{Conv}_{1\times1}(\phi(\operatorname{Conv}_{1\times1}(\operatorname{GAP}(f_c))))\right).\tag{18}
$$

其中 $\phi(\cdot)$ 表示 LReLU，$\sigma(\cdot)$ 为 Sigmoid 函数。通过通道级重新加权将通道门控应用于两个分支：

$$
\hat f_{\mathrm{SMM}}=f_{\mathrm{SMM}}\odot w_c,\qquad\hat f_{\mathrm{WFEM}}=f_{\mathrm{WFEM}}\odot w_c.\tag{19}
$$

接下来，汇聚经通道细化的特征（$f_s=\hat f_{\mathrm{SMM}}+\hat f_{\mathrm{WFEM}}$），送入空间注意力模块（SAM）生成空间门控：

$$
w_s=\sigma\left(\operatorname{Conv}_{1\times1}(\phi(\operatorname{Conv}_{1\times1}(f_s)))\right).\tag{20}
$$

空间注意力权重进一步调节两个分支：

$$
\tilde f_{\mathrm{SMM}}=\hat f_{\mathrm{SMM}}\odot w_s,\qquad\tilde f_{\mathrm{WFEM}}=\hat f_{\mathrm{WFEM}}\odot w_s.\tag{21}
$$

最后，CFM 通过对经空间细化的特征求和输出融合表征：

$$
f_{\mathrm{CFM}}=\tilde f_{\mathrm{SMM}}+\tilde f_{\mathrm{WFEM}}.\tag{22}
$$

通过结合通道级选择和空间级对齐，CFM 实现有效跨域交互，促进空间域与频域信息更加均衡地整合。

### 3.3 潜空间对比正则化

对比学习范式的基本目标是培养具有判别力的潜在嵌入。其通过最小化语义一致实例之间的距离，同时最大化特征空间中不一致样本之间的间隔来实现。已有研究证明，对比学习能够有效提高表征鲁棒性并降低对噪声的敏感性。本文引入对比学习作为一种正则化策略，进一步增强 SAR 图像去斑过程中表征的稳定性与一致性。

该策略实现的核心是构建适当的样本配对，即正样本与负样本。在扩散模型中，干净图像 $x_0$ 自然产生一族不同扩散时间步的含噪样本 $x_t$，这些样本通过注入不同噪声强度的随机扰动获得。虽然它们的噪声水平不同，但由于都源自同一个 $x_0$，因而具有相同的底层语义内容。这种“相同内容、不同扰动”的结构自然符合对比学习中正样本对的定义。因此，同一图像在不同时间步的版本自然提供了语义一致、受损程度不同的视图，适合作为学习噪声不变表征的正样本对。

如图 1 所示，复制每个训练样本（包括干净目标 $x_0$ 和对应含斑观测 $x_s$），并针对每个副本独立、均匀地采样扩散时间步 $t$，从而得到两个受损程度不同的含噪实例：

$$
\begin{aligned}
x_{t_1}&=\sqrt{\bar\alpha_{t_1}}x_0+\sqrt{1-\bar\alpha_{t_1}}\varepsilon_1,\\
x_{t_2}&=\sqrt{\bar\alpha_{t_2}}x_0+\sqrt{1-\bar\alpha_{t_2}}\varepsilon_2.
\end{aligned}\tag{23}
$$

其中通常 $t_1\ne t_2$，并且 $\varepsilon_1,\varepsilon_2\sim\mathcal N(0,I)$。源自同一底层图像的两个实例被视为正样本对，因为它们保留相同的场景内容，但具有不同的噪声特性。相比之下，同一小批量中源自不同图像的样本被视为负样本对。这种构造鼓励模型学习对同一场景跨扩散时间步保持一致、同时对不同场景具有判别力的特征。

由于 DiLCA 的编码器—解码器架构本身被设计用于捕获结构信息，因此利用 DEDB 提取的特征作为对比学习的编码器。不同于直接在图像域应用对比约束，本文将这些特征投影至低维潜在嵌入空间，在该空间中可以更有效地度量相似关系。具体而言，给定 DEDB 的输出特征，引入由多个全连接层和非线性激活组成的非线性投影头，获得嵌入向量。基于这些嵌入，采用标准 InfoNCE 损失进行对比正则化：

$$
\mathcal L_C=-\sum_{i=1}^{N}\log\left(\frac{\exp(f(z_i,z_i^+)/\tau)}{\exp(f(z_i,z_i^+)/\tau)+\sum_{j\ne i}\exp(f(z_i,z_j)/\tau)}\right).\tag{24}
$$

其中 $f(\cdot,\cdot)$ 表示余弦相似度，$\tau$ 是温度参数，$N$ 是小批量中的样本数量。通过 InfoNCE 准则，模型聚集正样本对并拉远负样本，从而优化特征空间，促进学习到的嵌入具有噪声不变性与结构感知能力。

### 3.4 实现细节

DiLCA 的总体训练目标将扩散去噪损失与潜空间对比正则化相结合：

$$
\mathcal L=\mathcal L_D+\lambda_1\mathcal L_C.\tag{25}
$$

其中 $\mathcal L_D$ 表示扩散去噪损失，$\mathcal L_C$ 是对比损失。超参数 $\lambda_1$ 控制对比学习的影响，经验设置为 0.1。通过优化 $\mathcal L_C$，DiLCA 鼓励同一场景在不同噪声水平下产生一致嵌入。

使用 PyTorch 库实现所提架构。所有训练过程均在配置六块 NVIDIA RTX 4090 GPU（每块具有 24 GB 显存）的高性能服务器上开展。使用 Adam 算法进行优化，初始学习率为 $5\times10^{-5}$。所有输入图像在送入网络之前均归一化至 $[0,1]$。训练阶段，时间步 $t$ 从区间 $[1,T]$ 上的均匀分布采样，扩散总步数设为 $T=1000$，并依据预定义噪声调度引入高斯噪声。与训练调度一致，恢复过程执行完整的 $T$ 步反向扩散链，重建最终去斑输出。

## 4. 实验结果

训练过程中，使用 UC Merced LandUse 和 WHDLD 数据集中的图像作为构造模拟干净/含斑训练对的源图像。两个数据集都由光学遥感图像组成。选择它们的原因是它们提供了数量充足、空间结构多样的场景，可作为受控模拟训练中无斑点噪声的结构参考。将原始 RGB 图像调整至 $256\times256$ 并转换为灰度，以匹配 SAR 强度图像使用的单通道输入格式。

模拟含斑观测根据乘性模型生成：

$$
y=x\cdot n.\tag{26}
$$

其中 $x$ 表示无噪图像，$n$ 表示乘性斑点噪声分量。对于 $L$ 视强度模型，$n$ 服从单位均值的 Gamma 分布：

$$
p(n)=\frac{L^L}{\Gamma(L)}n^{L-1}\exp(-Ln),\qquad n\ge0.\tag{27}
$$

斑点噪声样本在每个空间位置独立生成。采用 $L\in\{1,2,4,8\}$ 以覆盖不同的斑点噪声强度。在理想多视模型中，$L=1$ 对应强单视斑点噪声，而增大 $L$ 会通过多视平均降低斑点噪声方差。采用多个视数的实验评估所提方法对不同模拟斑点噪声强度的鲁棒性。

为全面评估 DiLCA，与多种基线进行比较，将其分为经典方法和基于学习的方法。基于模型的方法选择 SAR-BM3D（Parrilli et al., 2011）、FANS（Cozzolino et al., 2014）和 MulogB（Deledalle et al., 2017）。此外，还纳入广泛的先进深度学习技术，包括 SAR-NNFN（Bo et al., 2024）、SemDNet（Bo et al., 2025a）、SDUDNet（Bo et al., 2025b）、DDPM（Ho et al., 2020）、PDSNet（Lin et al., 2023）、HTNet（Cheng et al., 2023）、MSANN（Guo et al., 2024）、MFAENet（Liu et al., 2023）、LGDBNet（Liu et al., 2024）、SAR2SAR（Dalsasso et al., 2021）、MERLIN（Dalsasso et al., 2022）以及 Speckle2Void（Molini et al., 2021）。

原文数据集链接：[UC Merced LandUse](http://vision.ucmerced.edu/datasets/landuse.html)；[WHDLD](https://sites.google.com/view/zhouwx/dataset)；[SAR-9](https://github.com/BFY-official/SAR-9-dataset)；[SSAR](https://github.com/BFY-official/SSAR-dataset)。

### 4.1 模拟 SAR 图像实验

在跨场景测试基准 SAR-9 和 SSAR 上采用峰值信噪比（PSNR）和结构相似性指数（SSIM）对所提 DiLCA 进行评估。表 1 给出两种模拟 SAR 基准在不同噪声水平下各去斑方法的定量比较。总体而言，DiLCA 在所有噪声条件下都表现出一致的强性能。在 SAR-9 数据集上，DiLCA 在大多数噪声设置中取得 PSNR 和 SSIM 的第一或第二名，表明它在斑点噪声抑制与结构保持之间达到良好平衡。SSAR 中也观察到类似表现，DiLCA 在不同噪声条件下均具有竞争力，并展现出强跨场景泛化能力。在具有不同场景特征的两个基准中均取得稳定提升，说明所提设计不局限于某个特定噪声水平或特定场景类型。

**表 1. 不同去斑算法在模拟 SAR 数据集上的定量比较。** 原表最高值为粗体、次高值为下划线；为便于在 Markdown 中阅读，按数据集拆成两个子表，保留所有原始数值。

**表 1a — SAR-9**

| 方法 | L=1 PSNR | L=1 SSIM | L=2 PSNR | L=2 SSIM | L=4 PSNR | L=4 SSIM |
|---|---:|---:|---:|---:|---:|---:|
| FANS | 25.07 | 0.707 | 26.98 | 0.787 | 28.83 | 0.849 |
| SAR-NNFN | 25.07 | 0.705 | 27.16 | 0.793 | 29.03 | 0.855 |
| SAR-BM3D | 25.21 | 0.733 | 27.03 | 0.800 | 28.75 | 0.854 |
| MulogB | 25.06 | 0.716 | 26.82 | 0.785 | 28.68 | 0.846 |
| LGDBNet | 24.08 | 0.653 | 26.97 | 0.782 | 28.87 | 0.846 |
| SDUDNet | 25.61 | 0.731 | 27.51 | 0.802 | 29.19 | 0.856 |
| PDSNet | 25.88 | 0.733 | 27.32 | 0.790 | 28.74 | 0.838 |
| SemDNet | 26.10 | 0.761 | 27.62 | 0.807 | 29.30 | 0.860 |
| MSANN | 25.81 | 0.740 | 27.24 | 0.798 | 28.58 | 0.842 |
| MFAENet | 26.05 | 0.753 | **27.68** | 0.810 | 29.29 | 0.859 |
| HTNet | 25.66 | 0.720 | 27.10 | 0.777 | 28.52 | 0.827 |
| DDPM | 25.74 | 0.730 | 27.25 | 0.784 | 28.66 | 0.833 |
| DiLCA | **26.17** | **0.764** | 27.66 | **0.817** | **29.31** | **0.865** |

**表 1b — SSAR**

| 方法 | L=1 PSNR | L=1 SSIM | L=2 PSNR | L=2 SSIM | L=4 PSNR | L=4 SSIM |
|---|---:|---:|---:|---:|---:|---:|
| FANS | 27.05 | 0.757 | 28.91 | 0.814 | 30.66 | 0.860 |
| SAR-NNFN | 27.10 | 0.751 | 29.12 | 0.817 | 30.98 | 0.866 |
| SAR-BM3D | 27.09 | 0.774 | 28.92 | 0.824 | 30.64 | 0.867 |
| MulogB | 27.09 | 0.768 | 28.87 | 0.817 | 30.63 | 0.862 |
| LGDBNet | 24.95 | 0.624 | 28.34 | 0.775 | 30.67 | 0.857 |
| SDUDNet | 28.08 | 0.793 | 29.37 | 0.826 | 30.85 | 0.866 |
| PDSNet | 27.73 | 0.769 | 29.27 | 0.817 | 30.73 | 0.857 |
| SemDNet | 28.03 | **0.794** | 29.58 | 0.834 | 30.98 | 0.874 |
| MSANN | 27.49 | 0.769 | 28.93 | 0.819 | 30.18 | 0.854 |
| MFAENet | 28.01 | 0.788 | **29.61** | 0.833 | 31.11 | 0.871 |
| HTNet | 27.54 | 0.761 | 29.02 | 0.806 | 30.42 | 0.846 |
| DDPM | 27.68 | 0.764 | 29.23 | 0.817 | 30.78 | 0.857 |
| DiLCA | **28.10** | **0.794** | **29.61** | **0.837** | **31.14** | **0.875** |

![图4 SAR-9去斑视觉比较](assets/25/fig04.png)

**图 4.** SAR-9 数据集上去斑结果的视觉比较。(a) 干净图像；(b) 含噪图像；(c) SAR-BM3D；(d) SAR-NNFN；(e) SDUDNet；(f) SemDNet；(g) PDSNet；(h) MSANN；(i) MFAENet；(j) LGDBNet；(k) DDPM；(l) DiLCA。

除定量评估之外，进一步通过视觉检查评估去斑质量。图 4 展示不同去斑方法在代表性 SAR 图像上的视觉比较。传统基于模型的方法能够有效抑制均匀区域的斑点噪声，但往往产生明显的过度平滑，导致边缘模糊及精细结构细节丢失。MSANN 和 LGDBNet 表现出相对有限的噪声抑制能力，也可能丢失部分精细细节。SDUDNet、PDSNet 和 DDPM 在某些区域未能完全去除斑点噪声，留下残余颗粒或类似伪影的模式，尤其是在边界附近。SemDNet 和 MFAENet 通常产生视觉效果良好、锐度较高的结果，但在复杂区域仍可观察到轻微纹理不一致。相比之下，所提 DiLCA 在斑点噪声抑制与结构保持之间达到更好的平衡，产生更干净的平滑区域，同时保持边缘、线状特征和纹理连续性，并减少可见伪影。

### 4.2 真实 SAR 图像实验

为了评估所提 DiLCA 在真实场景中的去斑性能，从不同平台收集六幅具有代表性的真实 SAR 图像，覆盖多样场景与噪声水平，如图 5 所示。真实 SAR 数据无法获得干净参考图像，因此采用多个无参考评价指标，包括自然图像质量评价器 NIQE（Mittal et al., 2012b）、盲/无参考图像空间质量评价器 BRISQUE（Mittal et al., 2012a）、等效视数 ENL、目标杂波比 TCR（Fracastoro et al., 2021）、边缘保持指数 EPI（Chumning et al., 2002）以及 $\mathcal M$（Gomez et al., 2017）。具体而言，EPI 度量边缘和结构信息保持情况，而 $\mathcal M$ 评价去斑结果中的残余统计与结构内容；EPI 越高、$\mathcal M$ 越低表示性能越好。NIQE 和 BRISQUE 最初针对自然图像设计，在本文中仅作为补充性的无参考指标，数值越低表示感知质量越好。ENL 评价均匀区域中的斑点噪声抑制，数值越高表明降噪效果越强。TCR 评估目标结构相对于周围杂波的清晰程度。ENL 与 TCR 的定义如下：

$$
\mathrm{ENL}=\frac{(\operatorname{mean}(\hat X_{RoI}))^2}{(\operatorname{std}(\hat X_{RoI}))^2}.\tag{28}
$$

$$
\mathrm{TCR}=20\log_{10}\frac{\operatorname{max}(\hat X_{RoI})}{\operatorname{mean}(\hat X_{RoI})}.\tag{29}
$$

其中 $\operatorname{mean}$、$\operatorname{std}$、$\operatorname{max}$ 分别表示均值、标准差与最大值算子；$RoI$ 表示感兴趣区域。这些指标使我们能够从多个角度评估去斑性能，包括感知质量、噪声抑制和结构保持。

原文真实数据链接：[TerraSAR-X 复数数据](https://www.dropbox.com/s/4gfkge0pqkuylmv/decorr_complex_tsx_SLC_0.mat?dl=0)、[ESA TerraSAR-X 数据集合](https://tpm-ds.eo.esa.int/oads/access/collection/TerraSAR-X/tree)、[NASA 夏威夷基拉韦厄雷达图像](https://science.nasa.gov/photojournal/space-radar-image-of-kilauea-hawaii-interferometry-1)。

![图5 六个真实SAR场景](assets/25/fig05.png)

**图 5.** 本研究使用的真实 SAR 场景示例。(a) R1；(b) R2；(c) R3；(d) R4；(e) R5；(f) R6。绿色和蓝色矩形分别表示用于计算 ENL 和 TCR 的感兴趣区域（RoI）。

![图6 R1去斑结果](assets/25/fig06.png)

**图 6.** 真实场景 R1 上的去斑性能定性评估。(a) 含噪图像；(b) SAR-BM3D；(c) SAR-NNFN；(d) SDUDNet；(e) SemDNet；(f) PDSNet；(g) MSANN；(h) MFAENet；(i) LGDBNet；(j) SAR2SAR；(k) DDPM；(l) DiLCA。

图 6 展示 R1 的去斑结果。SAR-BM3D 和 SAR-NNFN 在相对均匀区域降低斑点噪声，但使纹理结构模糊。SDUDNet 和 MFAENet 取得更强的平滑效果，但以精细细节为代价；PDSNet、MSANN 和 DDPM 保留更多结构信息，却在困难区域留下残余斑点噪声。LGDBNet 提供相对有限的噪声抑制，而 SAR2SAR 倾向于过度平滑图像。DiLCA 产生更干净的均匀区域，同时保留更锐利的物体轮廓。

![图7 R1比值图](assets/25/fig07.png)

**图 7.** R1 去斑结果的比值图比较。(a) SAR-BM3D；(b) SAR-NNFN；(c) SDUDNet；(d) SemDNet；(e) PDSNet；(f) MSANN；(g) MFAENet；(h) LGDBNet；(i) SAR2SAR；(j) DDPM；(k) DiLCA。

图 7 展示相应的比值图，通过原始含斑观测逐点除以去斑输出获得。理想情况下，比值图应主要包含斑点噪声，并表现出尽可能少的结构痕迹。SAR-BM3D、SAR-NNFN、PDSNet 和 SAR2SAR 表现出明显的结构泄漏；SemDNet 和 MFAENet 保留较弱但仍可见的场景结构。相比之下，DiLCA 的比值图在空间上更加均匀，包含更少的类似结构的模式，表明它较少移除有意义的场景信息。

![图8 R3去斑结果](assets/25/fig08.png)

**图 8.** 真实场景 R3 的去斑性能定性评估。(a) 含噪图像；(b) SAR-BM3D；(c) SAR-NNFN；(d) SDUDNet；(e) SemDNet；(f) PDSNet；(g) MSANN；(h) MFAENet；(i) LGDBNet；(j) SAR2SAR；(k) DDPM；(l) DiLCA。

![图9 R3比值图](assets/25/fig09.png)

**图 9.** R3 去斑结果的比值图比较。(a) SAR-BM3D；(b) SAR-NNFN；(c) SDUDNet；(d) SemDNet；(e) PDSNet；(f) MSANN；(g) MFAENet；(h) LGDBNet；(i) SAR2SAR；(j) DDPM；(k) DiLCA。

图 8 和图 9 展示 R3 的去斑结果及对应比值图。多种竞争方法要么通过过度平滑削弱纹理细节，要么保留明显的残余斑点噪声。在几种方法的比值图中也可以看到结构痕迹，表明场景信息被意外移除。相比之下，DiLCA 保留更连贯的纹理，同时产生相对不含结构的比值图，支持其在非均匀区域中的有效性。

![图10 R6去斑结果](assets/25/fig10.png)

**图 10.** 真实场景 R6 的去斑性能定性评估。(a) 含噪图像；(b) SAR-BM3D；(c) SAR-NNFN；(d) SDUDNet；(e) SemDNet；(f) PDSNet；(g) MSANN；(h) MFAENet；(i) LGDBNet；(j) SAR2SAR；(k) DDPM；(l) DiLCA。

![图11 R6比值图](assets/25/fig11.png)

**图 11.** R6 去斑结果的比值图比较。(a) SAR-BM3D；(b) SAR-NNFN；(c) SDUDNet；(d) SemDNet；(e) PDSNet；(f) MSANN；(g) MFAENet；(h) LGDBNet；(i) SAR2SAR；(j) DDPM；(k) DiLCA。

图 10 和图 11 提供了 R6 的另一个示例。与 R1 和 R3 的观察一致，DiLCA 在保持边缘与纹理连续性的同时抑制斑点噪声。与竞争方法相比，其比值图包含更少的结构残余，进一步证实所提方法在不同真实 SAR 场景中的鲁棒性。

表 2 总结真实 SAR 图像的定量结果。总体而言，DiLCA 取得最优的 NIQE、BRISQUE、ENL 及 $\mathcal M$ 分数，并在 TCR 和 EPI 两项指标上取得第二优结果。这些结果表明，DiLCA 具有较强的感知质量和斑点噪声抑制能力，同时有效保持结构与边缘信息。

DiLCA 还取得较高的 TCR 值，仅次于该指标表现最优的方法，表明其能够在不依赖过度平滑的情况下具有竞争力地保留纹理和结构对比度。具有竞争力的 EPI 结果进一步支持这一观察，说明 DiLCA 强大的斑点噪声抑制并非以牺牲边缘保持为代价。同时，较低的 $\mathcal M$ 为真实 SAR 图像上的整体去斑质量提供补充证据。相比之下，某些竞争方法表现出明显的斑点噪声抑制与结构保持之间的权衡。例如，SDUDNet 取得最高 TCR，但 ENL 相对较低，表明对均匀区域的平滑不足。SAR-NNFN 和 SAR2SAR 以降低 TCR 为代价取得较高 ENL，反映出过度平滑和纹理对比度减弱的倾向。

**表 2. 不同方法在真实 SAR 图像上的平均定量评价结果。** 原表最高性能用粗体、第二优用下划线标记；GFLOPs 在 $256\times256$ 图像上测量。箭头表示指标优化方向，“/”为原表未提供。

| 方法 | NIQE ↓ | BRISQUE ↓ | ENL ↑ | TCR ↑ | EPI ↑ | $\mathcal M$ ↓ | 参数量(M) ↓ | GFLOPs ↓ | 时间(s) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAR-BM3D | 6.45 | 39.52 | 228.78 | 6.74 | 0.62 | 18.08 | / | / | 41.82 |
| FANS | 5.67 | 37.64 | 251.28 | 5.20 | 0.57 | 13.80 | / | / | 1.49 |
| MulogB | 6.15 | 40.95 | 142.60 | 5.57 | 0.59 | 13.22 | / | / | 11.26 |
| SAR-NNFN | 6.20 | 36.89 | 265.51 | 5.03 | 0.60 | 17.05 | / | / | 50.84 |
| SDUDNet | 5.73 | 33.87 | 45.82 | **8.41** | 0.63 | 11.36 | **0.58** | 68.47 | **0.04** |
| SemDNet | 6.28 | 35.07 | 104.60 | 7.12 | **0.76** | 6.96 | 67.92 | 129.84 | 0.09 |
| PDSNet | 6.12 | 36.57 | 77.82 | 6.94 | 0.69 | 9.89 | 1.37 | 298.28 | 1.29 |
| HTNet | 6.42 | 37.54 | 69.94 | 6.80 | 0.67 | 9.52 | 32.38 | 140.07 | 1.37 |
| MSANN | 6.34 | 36.50 | 26.22 | 6.99 | 0.67 | 9.05 | 0.81 | **15.66** | 0.84 |
| MFAENet | 6.33 | 35.76 | 118.73 | 7.44 | 0.70 | 8.07 | 6.26 | 199.41 | 0.06 |
| LGDBNet | 5.76 | 34.57 | 39.64 | 6.76 | 0.65 | 14.19 | 2.00 | 63.24 | 0.25 |
| SAR2SAR | 5.47 | 27.99 | 328.81 | 6.03 | 0.62 | 9.04 | 0.98 | 22.48 | 1.16 |
| MERLIN | 8.77 | 38.15 | 24.78 | 6.85 | 0.51 | 12.41 | 0.99 | 22.46 | 0.87 |
| Speckle2Void | 5.43 | 35.54 | 123.87 | 7.34 | 0.64 | 11.32 | 1.21 | 312.24 | 1.12 |
| DDPM | 5.55 | 27.79 | 61.59 | 7.27 | 0.69 | 10.27 | 14.63 | 40.61 | 18.75 |
| DiLCA | **4.01** | **22.69** | **362.37** | 7.55 | 0.71 | **6.27** | 37.13 | 77.67 | 20.14 |

计算复杂度方面，表 2 还报告模型参数量和 GFLOPs。SDUDNet 和 MSANN 等轻量 CNN 模型在模型规模或计算成本方面具有明显优势；由于双域特征提取和基于扩散的架构，DiLCA 需要较大的模型容量。然而，就 GFLOPs 而言，其计算成本仍低于多种竞争的深度学习方法。

运行时间方面，DiLCA 不是表 2 所报告的最快方法。轻量 CNN 模型（例如 SDUDNet、SemDNet 和 MFAENet）明显更快，而传统方法如 SAR-BM3D 以及 SAR-NNFN 等较复杂流程的推理时间明显更长。DiLCA 的运行时间与 DDPM 基线相当，考虑到其迭代去噪过程，这符合预期。尽管存在额外成本，整体结果表明，DiLCA 在恢复质量和计算复杂度之间具有良好的权衡。

## 5. 讨论

本文开展全面的消融研究，验证所提架构中各模块的具体贡献。通过采用统一的训练与评估协议，保证所有实验的一致性。该研究分别评估 SMM、WFEM 和 CFM，以剖析所提双域增强策略。具体而言，移除 SMM 或 WFEM，同时保持网络其他部分不变。移除 CFM 时，采用简单的逐元素求和融合两个分支。表 3 所报告的定量结果表明，移除其中任意模块均导致明显性能下降。特别是完整 DiLCA 始终取得最优结果，说明简单融合不足以协调空间域特征和小波域特征的不同特性。图 12 的定性对比进一步支持这一观察。仅使用 SMM 能有效抑制均匀区域中的斑点噪声，但边缘连续性变弱，非均匀区域的恢复不够稳定。相比之下，仅使用 WFEM 会限制模型捕获多尺度空间上下文的能力，往往导致残余斑点噪声或过度平滑的纹理。集成全部组件后，结构保持明显改善，伪影减少，说明空间域和频域线索互补，并受益于基于注意力的融合。

**表 3. DiLCA 框架中不同组件的定量消融结果。**

| SMM | WFEM | CFM | 模拟 PSNR | 模拟 SSIM | 真实 NIQE | 真实 BRISQUE |
|---|---|---|---:|---:|---:|---:|
| ✓ | × | × | 25.83 | 0.7339 | 5.24 | 26.38 |
| × | ✓ | × | 25.89 | 0.7415 | 5.31 | 27.34 |
| ✓ | ✓ | × | 26.02 | 0.7483 | 4.87 | 25.32 |
| ✓ | ✓ | ✓ | 26.17 | 0.7637 | 4.01 | 22.69 |

![图12 消融变体比较](assets/25/fig12.png)

**图 12.** 真实 SAR 数据上消融变体的视觉比较。(a) 原始观测；(b) 仅 SMM；(c) 仅 WFEM；(d) SMM+WFEM、不使用 CFM；(e) DiLCA。

进一步在相同评估设置下比较 Haar、Db2 和 Db4，研究 WFEM 中使用的小波基的影响。如表 6 所示，Haar 在模拟数据上取得最高 PSNR，在真实 SAR 图像上取得最低 NIQE 和 BRISQUE；Db4 获得略高的 SSIM。虽然 Haar 与 Db4 之间的 SSIM 差异较小，但 Haar 在被评估的小波基中具有最优的整体性能。因此，保留 Haar 作为 WFEM 的默认小波基。进一步通过从训练目标中移除对比损失项，研究所提潜空间对比正则化的作用。在此设置中，模型仅使用基于扩散的去噪损失进行训练。如表 4 所报告，移除对比正则化会导致恢复性能下降，证明其对整体去斑有效性的贡献。通过鼓励源自同一场景的表征具有跨时间步一致性，对比正则化提供了一个额外约束，在评估条件下改善恢复性能。

**表 4. DiLCA 框架中潜空间对比正则化的消融结果。**

| $L_D$ | $L_C$ | 模拟 PSNR | 模拟 SSIM | 真实 NIQE | 真实 BRISQUE |
|---|---|---:|---:|---:|---:|
| ✓ | × | 26.06 | 0.7425 | 4.75 | 25.64 |
| ✓ | ✓ | 26.17 | 0.7637 | 4.01 | 22.69 |

为了进一步研究对比损失权重的影响，在保持其他设置不变时对 $\lambda_1$ 开展敏感性分析。如表 5 所示，较小的 $\lambda_1$ 提供的正则化不足，而过大的数值使性能退化，特别是在真实 SAR 图像上。尽管 $\lambda_1=0.2$ 得到略高的 SSIM，$\lambda_1=0.1$ 在其余指标上具有最优整体性能。因此，将 $\lambda_1=0.1$ 作为默认设置。

**表 5. DiLCA 中对比损失权重 $\lambda_1$ 的敏感性分析。**

| $\lambda_1$ | 模拟 PSNR | 模拟 SSIM | 真实 NIQE | 真实 BRISQUE |
|---:|---:|---:|---:|---:|
| 0.01 | 26.08 | 0.7461 | 4.69 | 24.92 |
| 0.05 | 26.11 | 0.7568 | 4.52 | 23.73 |
| 0.1 | 26.17 | 0.7637 | 4.01 | 22.69 |
| 0.2 | 26.16 | 0.7640 | 4.87 | 23.26 |
| 1 | 26.12 | 0.7604 | 5.24 | 25.35 |

**表 6. WFEM 中不同小波基的消融研究。**

| 小波类型 | 模拟 PSNR | 模拟 SSIM | 真实 NIQE | 真实 BRISQUE |
|---|---:|---:|---:|---:|
| Haar | 26.17 | 0.7637 | 4.01 | 22.69 |
| Db2 | 26.15 | 0.7584 | 4.45 | 22.92 |
| Db4 | 26.11 | 0.7664 | 4.63 | 23.15 |

此外，研究用于构造正样本对的扩散时间步之间的时间间隔如何影响对比学习。测试四种设置：将时间步差值 $\Delta t$ 限制为不超过 100、300、500，或者不加限制。如图 13 所示，所有配置均收敛至相近的性能水平，未观察到显著的性能差异。这种表现说明同一场景的不同扩散时间步所对应的潜在表征具有很强的语义一致性。因此，对比目标对时间步差值的精确选择相对不敏感，使所提正则化在实践中具有鲁棒性且易于实现。基于这一观察，最终模型为简化设计并提高鲁棒性，采用无约束采样策略。

![图13 时间步差异影响](assets/25/fig13.png)

**图 13.** 潜空间对比学习中扩散时间步差异的影响。(a) 含噪图像；(b) $\Delta t\le100$；(c) $\Delta t\le300$；(d) $\Delta t\le500$；(e) 不限制 $\Delta t$。

为了进一步研究同一图像严重受损的版本是否仍然适合作为正样本对，分析网络生成的瓶颈层特征的跨时间步相似性。该分析在 SAR-9 数据集上进行。如图 14 所示，相同场景的表征始终表现出高于不同场景表征的相似性。然而，随着时间步增大，两者之间的分离程度逐渐减小，因为更强的扩散扰动减少了场景特定信息。这表明严重受损的样本仍然能够保留场景相关一致性，但其判别能力低于受损程度较低或中等的样本。因此，同一场景的样本在整个扩散轨迹中仍然是有意义的正样本对，但不同时间步组合不一定具有同等的信息量。

![图14 跨时间步特征相似度](assets/25/fig14.png)

**图 14.** SAR-9 数据集上瓶颈层表征的跨时间步余弦相似性。(a) 源自同一场景、经独立扰动的样本之间瓶颈特征的平均余弦相似度；(b) 源自不同场景的瓶颈特征之间的平均余弦相似度。

除所提模块及潜空间对比正则化的有效性外，推理效率也是实际 SAR 图像去斑中的重要因素。为此，进一步评估两种加速采样策略，即 DDIM（Song et al., 2020）和 DPM-Solver（Lu et al., 2025a），并将结果报告在表 7 中。两种采样器均通过减少反向采样步数显著缩短推理时间。采用 50 步时，DDIM 和 DPM-Solver 在模拟数据上保持具有竞争力的性能，而 DPM-Solver 取得略高的 PSNR 和 SSIM。在真实 SAR 图像上，DPM-Solver 也取得较低的 NIQE 和 BRISQUE 分数，表现出更好的感知恢复质量。当采样步数减少至 20 时，推理时间进一步降至约 0.69 s，但恢复质量也在一定程度上下降。DDIM 的下降更为明显，而 DPM-Solver 保持更稳定的定量和感知性能。这些观察表明，DPM-Solver 在效率与去斑质量之间提供更好的权衡。因此，可将加速采样整合进 DiLCA 框架，为降低 DiLCA 的推理成本提供实用选项。

**表 7. DiLCA 框架中加速采样策略的性能与推理效率。**

| 方法 | 步数 | 时间(s) | 模拟 PSNR | 模拟 SSIM | 真实 NIQE | 真实 BRISQUE |
|---|---:|---:|---:|---:|---:|---:|
| DDIM | 50 | 1.71 | 26.06 | 0.757 | 4.76 | 25.64 |
| DDIM | 20 | 0.68 | 25.82 | 0.746 | 6.15 | 26.76 |
| DPM-Solver | 50 | 1.72 | 26.12 | 0.760 | 4.65 | 23.71 |
| DPM-Solver | 20 | 0.69 | 26.03 | 0.755 | 5.08 | 25.23 |

为了进一步评估 DiLCA 在不同运行之间的稳定性，使用不同随机种子执行五次独立运行，同时保持所有其他实验设置不变。表 8 以均值和标准差的形式报告模拟和真实 SAR 数据上的相应性能。各项评价指标相对较小的标准差表明，在相同实验配置下，DiLCA 在不同随机初始化之间表现稳定。DiLCA 在具有不同斑点噪声水平的跨场景模拟图像以及多个真实场景上接受评估，为受控条件和真实条件下的评估提供互补结果。在这些设置中表现一致，表明学习到的去斑能力能够迁移到特定场景或噪声水平之外。此外，迭代反向扩散仍是主要的计算瓶颈。加速采样结果表明，DDIM 与 DPM-Solver 可以在保留有竞争力的恢复质量的同时显著降低推理开销，为大规模 SAR 处理提供实用方向。

**表 8. DiLCA 五次独立运行的性能稳定性。**

| 方法 | 模拟 PSNR | 模拟 SSIM | 真实 NIQE | 真实 BRISQUE |
|---|---:|---:|---:|---:|
| DiLCA | 26.15 ± 0.04 | 0.7633 ± 0.0008 | 4.02 ± 0.3 | 22.81 ± 0.5 |

## 6. 结论

本文提出 DiLCA，一种具有跨时间步潜空间对比对齐的 SAR 图像去斑条件扩散框架。所提 DEDB 结合多尺度空间建模与小波域特征提取，而 CFM 自适应整合互补的空间域与频域表征。此外，潜空间对比正则化鼓励同一场景跨不同扩散时间步具有一致表征。实验结果表明，与所评估的基线方法相比，DiLCA 在测试的模拟基准和选定的真实 SAR 场景中取得较强性能。消融与敏感性研究进一步证明所提模块的贡献及对比损失权重的影响。重复运行实验表明，在不同随机种子下性能稳定。此外，DDIM 和 DPM-Solver 在保留具有竞争力的恢复性能的同时显著缩短推理时间，展现出加速采样提高推理效率的潜力。总体而言，结果支持 DiLCA 在所评估设置下的有效性。未来工作将进一步研究其在更广泛 SAR 传感器、采集条件和场景分布中的性能，以及更高效的采样与训练策略。

## CRediT 作者贡献声明

Fuyu Bo：初稿撰写、形式分析、方法设计。Jing Fang：指导、数据整理、审阅及编辑。Yi Li：数据整理、调查研究、审阅及编辑。Xiaole Ma：软件、审阅及编辑。Yigang Cen：指导、经费获取、审阅及编辑。Shaohai Hu：验证、数据整理、审阅及编辑。Yidong Li：验证、数据整理、审阅及编辑。（原文贡献声明另列 Yidong Li，标题页作者名单未列该姓名，按原文保留。）

## 利益冲突声明

作者声明，不存在可能被认为影响本文所报告工作的已知竞争性经济利益或个人关系。

## 致谢

本工作部分受到中国国家自然科学基金（项目编号 62473033、62202036）资助，部分受到北京市自然科学基金（项目编号 L231012）资助。

## 数据可用性

数据可根据请求提供。

## 参考文献

> 英文书目信息按原文保留，便于检索。

Baek, S. R., & Jang, J. (2024). A two-stage semi-supervised object detection method for SAR images with missing labels based on meta pseudo-labels. Expert Systems with Applications, 236, 121405.

Bo, F., Jin, Y., Ma, X., Cen, Y., Hu, S., & Li, Y. (2025a). SemDNet: Semantic-guided despeckling network for SAR images. Expert Systems with Applications, 129200.

Bo, F., Lu, W., Wang, G., Zhou, M., Wang, Q., & Fang, J. (2022). A blind SAR image despeckling method based on improved weighted nuclear norm minimization. IEEE Geoscience and Remote Sensing Letters, 19, 1–5.

Bo, F., Ma, X., Cen, Y., & Hu, S. (2024). Sar image speckle reduction based on nuclear norm minus frobenius norm regularization. IEEE Transactions on Geoscience and Remote Sensing , 62, 1–15. https://doi.org/10.1109/TGRS.2024.3501314

Bo, F., Ma, X., Hu, S., An, G., Li, Y., & Cen, Y. (2025b). Speckle-driven unsupervised despeckling for SAR images. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing 18, 13023–13034.

Cheng, L., Guo, Z., Li, Y., & Xing, Y. (2023). Two-stream multiplicative heavy-tail noise despeckling network with truncation loss. IEEE Transactions on Geoscience and Remote Sensing , 61, 1–17. https://doi.org/10.1109/TGRS.2023.3302953

Chumning, H., Huadong, G., & Changlin, W. (2002). Edge preservation evaluation of digital speckle filters. In Proceedings IEEE international geoscience remote sensing symposium (IGARSS) (pp. 2471–2473). Ieee (4).

Cozzolino, D., Parrilli, S., Scarpa, G., Poggi, G., & Verdoliva, L. (2014). Fast adaptive nonlocal SAR despeckling. IEEE Geoscience and Remote Sensing Letters, 11(2), 524–528. https://doi.org/10.1109/LGRS.2013.2271650

Croitoru, F.-A., Hondru, V., Ionescu, R. T., & Shah, M. (2023). Diffusion models in vision: A survey. IEEE Transactions on Pattern Analysis and Machine Intelligence, 45(9), 10850–10869.

Dalsasso, E., Denis, L., & Tupin, F. (2021). Sar2sar: A semi-supervised despeckling algorithm for sar images. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 14, 4321–4329. https://doi.org/10.1109/JSTARS.2021.3071864

Dalsasso, E., Denis, L., & Tupin, F. (2022). As if by magic: Self-supervised training of deep despeckling networks with MERLIN. IEEE Transactions on Geoscience and Remote Sensing , 60, 1–13. https://doi.org/10.1109/TGRS.2021.3128621

Deledalle, C.-A., Denis, L., Tabti, S., & Tupin, F. (2017). Mulog, or how to apply gaussian denoisers to multi-channel SAR speckle reduction? IEEE Transactions on Image Processing , 26(9), 4389–4403. https://doi.org/10.1109/TIP.2017.2713946

Dong, G., & Song, Y. (2025). Sar target augmentation and recognition via cross-domain reconstruction. Pattern Recognition, 159, 111117.

Fang, J., Mao, T., Bo, F., Hao, B., Zhang, N., Hu, S., Lu, W., & Wang, X. (2023). A SAR image-despeckling method based on HOSVD using tensor patches. Remote Sening, 15(12), 3118.

Fracastoro, G., Magli, E., Poggi, G., Scarpa, G., Valsesia, D., & Verdoliva, L. (2021). Deep learning methods for synthetic aperture radar image despeckling: An overview of trends and perspectives. IEEE Geoscience and Remote Sensing Magazine, 9(2), 29–51.

Gomez, L., Ospina, R., & Frery, A. C. (2017). Unassisted quantitative evaluation of despeckling filters. Remote Sensing, 9(4), 389.

Guo, Y., Lu, Y., Liu, R. W., & Zhu, F. (2024). Blind image despeckling using a multiscale attention-guided neural network. IEEE Transactions on Artificial Intelligence , 5(1), 205–216. https://doi.org/10.1109/TAI.2023.3235342

Guo, Z., Hu, W., Zheng, S., Zhang, B., Zhou, M., Peng, J., Yao, Z., & Feng, M. (2025). Efficient conditional diffusion model for SAR despeckling. Remote Sensing, 17(17), 2970.

Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. Advances in Neural Information Processing Systems, 33, 6840–6851.

Lee, J.-S. (1980). Digital image enhancement and noise filtering by use of local statistics. IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-2(2), 165–168.

Li, H., Fang, M., Li, X., Wang, G., & Wang, Y. (2025a). Anomaly-aware superpixel segmentation for SAR images via deep feature learning. Expert Systems with Applications, 288, 128216.

Li, X., Ren, Y., Jin, X., Lan, C., Wang, X., Zeng, W., Wang, X., & Chen, Z. (2025b). Diffusion models for image restoration and enhancement: A comprehensive survey. International Journal of Computer Vision, 133, 1–31.

Lin, C., Qiu, C., Jiang, H., & Zou, L. (2023). A deep neural network based on prior-driven and structural preserving for SAR image despeckling. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 16, 6372–6392. https://doi.org/10. 1109/JSTARS.2023.3292325

Liu, M., Du, Y., Chen, S., Tao, M., & Fan, Y. (2026). Feature-guided multi-stage generative adversarial network for SAR image generation. Expert Systems with Applications, 323 132173.

Liu, S., Tian, S., Zhao, Y., Hu, Q., Li, B., & Zhang, Y.-D. (2024). Lg-dbnet: Local and global dual-branch network for sar image denoising. IEEE Transactions on Geoscience and Remote Sensing , 62, 1–15. https://doi.org/10.1109/TGRS.2024.3362510

Liu, S., Zhang, L., Tian, S., Hu, Q., Li, B., & Zhang, Y. (2023). Mfaenet: A multi-scale feature adaptive enhancement network for sar image despeckling. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing 16, 10420–10433.

Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C., & Zhu, J. (2025a). Dpm-solver++: Fast solver for guided sampling of diffusion probabilistic models. Machine Intelliggent Reserach, 22(4), 730–751.

Lu, D., Liu, C., Yin, J., & Yang, J. (2025b). Dispeckle: Diffusion model that unwinds speckle formation with off-the-shelf gaussian denoisers. IEEE Transactions on Geoscience And Remote Sensing , 63, 1–22. https://doi.org/10.1109/TGRS.2025.3630133

Ma, Y., Ke, P., Aghababaei, H., Chang, L., & Wei, J. (2024). Despeckling SAR images with log-yeo–johnson transformation and conditional diffusion models. IEEE Transactions on Geoscience and Remote Sensing , 62, 1–17. https://doi.org/10.1109/TGRS. 2024.3419083

Mittal, A., Moorthy, A. K., & Bovik, A. C. (2012a). No-reference image quality assessment in the spatial domain. IEEE Transactions on Image Processing , 21(12), 4695–4708.

Mittal, A., Soundararajan, R., & Bovik, A. C. (2012b). Making a “completely blind” image quality analyzer. IEEE Signal Processing Letters, 20(3), 209–212.

Molini, A. B., Valsesia, D., Fracastoro, G., & Magli, E. (2021). Speckle2void: Deep selfsupervised SAR despeckling with blind-spot convolutional neural networks. IEEE Transactions on Geoscience and Remote Sensing , 60, 1–17.

Norouzi, J., Helfroush, M. S., Liaghat, A., & Danyali, H. (2024). A deep-based approach for multi-descriptor feature extraction: Applications on sar image registration. Expert Systems with Applications, 254, 124291.

Pan, Y., Khan, I. A., & Meng, H. (2023). Sar-to-optical image translation using multistream deep rescnn of information reconstruction. Expert Systems with Applications, 224, 120040.

Pan, Y., Zhong, L., Chen, J., Li, H., Zhang, X., & Pan, B. (2024). Sar image despeckling based on denoising diffusion probabilistic model and swin transformer. Remote Sensing, 16(17), 3222. F. Bo et al.

Parrilli, S., Poderico, M., Angelino, C. V., & Verdoliva, L. (2011). A nonlocal SAR image denoising algorithm based on LLMMSE wavelet shrinkage. IEEE Transactions on Geoscience and Remote Sensing, 50(2), 606–616.

Perera, M. V., Nair, N. G., Bandara, W. G. C., & Patel, V. M. (2023). Sar despeckling using a denoising diffusion probabilistic model. IEEE Geoscience and Remote Sensing Letters, 20, 1–5. https://doi.org/10.1109/LGRS.2023.3270799

Rahimi, M., & Sharifian, S. (2025). Samsar: A modified sam architecture for oceanic ship segmentation of satellite sar images using cnn-based cross-fused attention. Expert Systems with Applications, 284, 127852.

Song,  J., Meng,  C., & Ermon,  S.  (2020).  Denoising  diffusion  implicit  models. arXiv:2010.02502.

Tian, Z., Wang, W., Wu, F., Zhou, K., Liu, S., & Zhang, H. (2025). Sar target recognition based on cnn with 2-d dual-tree complex wavelet transform decomposition. Pattern Recognition, 112585.

Wang, G., Bo, F., Chen, X., Lu, W., Hu, S., & Fang, J. (2022). A collaborative despeckling method for SAR images based on texture classification. Remote Sensing, 14(6), 1465.

Wang, X., Wu, Y., Yuan, Y., Cheng, G., & Wu, Y. (2025a). Sar-asgout: Adversarial speckle generation and offline unpaired training for unsupervised sar despeckling. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 18, 23171–23188. https://doi.org/10.1109/JSTARS.2025.3579873

Wang, X., Wu, Y., Yuan, Y., Fu, Y., & Zhang, X. (2024). Unpaired image despeckling based on adversarial speckle generation. In 2024 IEEE International conference on multimedia and expo (ICME) (pp. 1–6). https://doi.org/10.1109/ICME57554.2024.10687879

Wang, Z., Han, J., & Zhang, C. (2025b). Diffusion posterior sampling for SAR despeckling. IEEE Transactions on Geoscience and Remote Sensing , 63, 1–19. https://doi.org/10.1109/TGRS.2025.3541013

Xiao, S., Huang, L., & Zhang, S. (2023). Unsupervised SAR despeckling based on diffusion model. In Proc. IEEE International Symposium on Geoscience and Remote Sensing (IGARSS) (pp. 810–813). https://doi.org/10.1109/IGARSS52108.2023.10282914

Xie, H., Pierce, L. E., & Ulaby, F. T. (2002). Statistical properties of logarithmically transformed speckle. IEEE Transactions on Geoscience And Remote Sensing, 40(3), 721–727. https://doi.org/10.1109/TGRS.2002.1000333

Zhang, L., Le, Z., Yuxin, W., Zhang, F., Fuyu, B., & Yigang, C. (2025). Effective SAR image despeckling using noise-guided transformer and multi-scale feature fusion. Remote Sensing, 17(23), 3863.

Zhang, Y., Zeng, G.-Q., Chen, M.-R., Geng, G.-G., Weng, J., & Lu, K.-D. (2024). DoFA: Adversarial examples detection for SAR images by dual-objective feature attribution. Expert Systems with Applications, 255, 124705.

## 译者注（非原文）

- **条件扩散与散斑建模的区别：** 正向扩散对干净训练目标添加高斯噪声；真实或模拟含斑观测 $x_s$ 始终作为条件。这样不必声称乘性散斑本身服从高斯分布，但并不意味着已精确建模所有 SAR 传感器的噪声统计。式 (6) 是成对数据的记法，实际去噪器的输入应参照式 (8) 理解为 $x_t,x_s,t$。
- **跨时间步对比学习的含义：** 正样本对是同一干净场景经不同时间步高斯扰动的实例，并共享含斑观测条件；负样本对来自不同图像。这不是把同一 SAR 目标不同方位角的样本直接视为正样本，也不涉及对抗样本。图 14 的相似度实验说明在较大时间步同场景和异场景特征的分离程度下降，但仍不完全消失。因为共享 $x_s$，需额外实验才能区分稳定性源于条件输入还是对比学习本身。
- **跨域注意力：** 式 (19)、(21) 对两个分支分别应用同一通道门控和空间门控。严格按公式，它等价于对两个分支的和进行共享门控，而不是显式学习两个互补的分支权重。复现时应保留原式并核对实现。
- **模拟与真实数据：** 训练使用光学遥感灰度图和独立 Gamma 乘性噪声，不是真实成对无斑 SAR 图像。真实散斑可能存在空间相关性，真实传感器、成像几何和分辨率变化仍需进一步验证。文中声明覆盖 $L=1,2,4,8$，但表 1 仅报告 $L=1,2,4$ 的结果。
- **去斑与对抗防御不能等同：** 本文所验证的是噪声抑制、结构保持及跨时间步表征一致性，并未证明对抗扰动能够被去除，也未测试自适应攻击下的分类鲁棒性。对于 SAR 对抗检测研究，可将跨时间步特征一致性作为可验证的研究假设，而非直接套用为检测依据。
- **参考文献和原图：** 保留原文英文著录与图内文字；参考文献的 PDF 换行已合并，原版页面可供核对。正文及全部编号公式均按上传 PDF 转写；没有加入外部补充材料。
