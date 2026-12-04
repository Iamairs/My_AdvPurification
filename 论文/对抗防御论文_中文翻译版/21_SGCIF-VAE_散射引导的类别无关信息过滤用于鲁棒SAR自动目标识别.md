# 散射引导的类别无关信息过滤：面向对抗鲁棒的 SAR 自动目标识别

> **原文题目**：Scattering-guided class-irrelevant filtering for adversarially robust SAR automatic target recognition  
> **原文作者**：Zhunga Liu、Jialin Lyu、Yimin Fu（刘等）  
> **作者单位**：西北工业大学自动化学院，中国西安 710072  
> **期刊**：*Signal Processing*，239 (2026)，110273  
> **DOI**：[10.1016/j.sigpro.2025.110273](https://doi.org/10.1016/j.sigpro.2025.110273)  
> **接收日期**：2025 年 3 月 28 日；修回：2025 年 8 月 22 日；录用：2025 年 9 月 1 日；在线发表：2025 年 9 月 9 日  
> **原文页数**：13 页，含全部 25 个编号公式、11 张表、8 幅图、63 条参考文献  
> **原文代码地址**：https://github.com/jialinlvcn/SGCIF-VAE（论文注明“录用后发布”，不代表仓库目前已经开放）

**译稿说明**：以下按照原论文的摘要、引言、相关研究、方法、实验、结论及文末声明顺序翻译。关键术语初次出现时保留英文缩写。公式遵循论文原有的变量与编号；原文不够规范、可能存在笔误之处，以“译注”单独标识，不擅自更改实验数据。图 1—8 是从用户提供的原始 PDF 直接裁出的论文原图，按原位置插入。参考文献保留原始英文书目信息，以保障检索准确性。

---

## 摘要

深度神经网络（Deep Neural Networks，DNNs）对对抗扰动的脆弱性，严重制约了其在实际应用中的部署。抵御此类扰动的一种常见方法，是基于图像表征进行输入重建。然而，合成孔径雷达（Synthetic Aperture Radar，SAR）图像缺乏直观的视觉可解释性，使关键目标信息的重建变得十分困难，也使 SAR 自动目标识别（Automatic Target Recognition，ATR）系统的对抗鲁棒性难以得到保证。

为解决这一问题，本文提出一种**散射引导的类别无关信息过滤变分自编码器**（Scattering-Guided Class-Irrelevant Filtering Variational Autoencoder，**SGCIF-VAE**），用于实现具有对抗鲁棒性的 SAR 自动目标识别。具体而言，所提出的方法融合散射表征与基于图像的表征，通过**特征表征和信息过滤**，从对抗样本中重建目标信息。

首先，利用目标强散射点引导拓扑特征提取；与视觉特征相比，这类拓扑特征对于对抗扰动具有更强的稳定性。随后，对重建图像施加**加权重建机制**（Weighting Reconstruction Mechanism，WRM），补充空间结构信息，从而有效抵抗对抗扰动引起的注意力转移。在训练过程中，使用**类别解耦变分损失**（Class-Disentanglement Variational Loss，CDVL），明确分离类别相关信息和类别无关信息。此外，采用**双向信息瓶颈**（Bi-Directional Information Bottleneck，BDIB），扩大输入图像与重建图像各自同潜变量之间的互信息差异，进一步促进类别无关信息的过滤。

在 MSTAR 数据集上开展的大量实验表明，SGCIF-VAE 在不同工作条件下均具有较强的对抗鲁棒性。对于较弱的扰动，其识别准确率超过 90%；对于更强的扰动，准确率仍可保持在 60% 以上。论文注明，代码将在论文录用后发布。

**关键词**：对抗鲁棒性；对抗防御；自动目标识别；深度神经网络；合成孔径雷达。

---

## 1. 引言

凭借全天时、全天候的感知能力，合成孔径雷达（SAR）已经广泛应用于军事和民用领域。自动目标识别（ATR）是 SAR 图像解译中的关键任务，受到广泛关注。传统 SAR ATR 方法通常依据 SAR 成像特性构建手工特征，例如几何结构 [1]、纹理特征 [2] 和统计信息 [3]。但由于目标特征提取不充分，其识别性能难以达到令人满意的水平。

随着深度学习技术的快速发展 [4,5]，基于深度神经网络（DNN）的 SAR ATR 方法 [6–11] 获得了显著的性能提升。尽管这些方法在学习效率 [12]、知识迁移能力 [13,14] 和记忆稳定性 [15] 等方面取得了显著进展，但是模型易受对抗扰动影响 [16–20]，由此引发的安全问题仍然限制了其实际应用。如图 1 所示，与原始干净图像相比，添加对抗扰动后图像在视觉上只发生了轻微、几乎难以察觉的变化，却可能使模型以错误的高置信度作出错误预测。这会严重削弱 SAR ATR 系统的可靠性，在具有较高安全性要求的场景中尤为突出。

![图1：PGD 对抗扰动导致 ResNet-18 以错误的高置信度误分类](assets/21/图01_PGD对抗攻击示例.png)

*图 1　PGD 生成的对抗扰动能够使 ResNet-18 以错误的高置信度产生误判。图中对比了干净图像、对抗扰动和对抗样本。*

为减轻对抗扰动造成的不利影响，研究人员提出了多种对抗防御方法，主要可分为三类：**对抗样本检测** [21–23]、**对抗训练**（Adversarial Training，AT）[24–27] 和**输入重建** [28–30]。对抗样本检测旨在提前识别遭受攻击的输入，避免将误导性样本纳入后续处理。对抗训练则通过在训练过程中引入对抗样本来提高模型鲁棒性，已被认为是最有效的防御策略之一。输入重建通过增加预处理模块，学习目标数据固有的分布，并将对抗样本重建为与该分布相一致的样本。

除了通用计算机视觉领域之外，已有研究还针对遥感场景分类 [31–33]、目标识别 [31] 和语义分割 [34] 等任务提出了对抗防御方法。相关工作表明，将输入重建与对抗训练结合，能够有效提高对抗鲁棒性。不过，大多数已有研究仍基于光学图像，面向 SAR 图像鲁棒解译的研究较少 [35]。与光学图像相比，SAR 图像缺乏直观的视觉表现，加之工作条件不断变化，使重建过程中的关键目标信息提取更加复杂，进而加大了实现对抗鲁棒 SAR ATR 的难度。

针对上述问题，本文提出面向鲁棒 SAR ATR 的 SGCIF-VAE。该方法从对抗样本中重建关键目标信息，再将重建图像输入重新训练的骨干网络进行识别。具体而言，SGCIF-VAE 从**特征表征**和**信息过滤**两个方面增强模型鲁棒性。

首先，使用散射引导的编码器提取对抗扰动下具有较强稳定性的拓扑特征；然后，在重建图像上施加加权重建机制（WRM），恢复编码于散射点之间的空间结构特征，从而有效抵抗对抗扰动造成的注意力转移。在对抗训练阶段，通过类别解耦变分损失（CDVL）合理平衡监督学习与自监督学习，使类别相关信息和类别无关信息得到有效分离。此外，双向信息瓶颈（BDIB）约束输入图像与潜变量之间的前向互信息，并增强重建图像与潜变量之间的反向互信息，促进类别无关信息的过滤。

本文在移动与静止目标获取和识别（Moving and Stationary Target Acquisition and Recognition，MSTAR）数据集上进行了全面评估。实验表明，对于不同的典型白盒攻击，SGCIF-VAE 在多种工作条件下均能够取得优于现有方法的防御效果。

本文的主要贡献如下：

1. 提出一种用于对抗鲁棒 SAR ATR 的防御方法 SGCIF-VAE，将散射表征与图像表征相结合，以减轻对抗扰动的影响。
2. 设计散射引导机制，稳定目标的拓扑特征提取；通过 WRM 补充空间结构信息，抑制对抗扰动引起的注意力转移。
3. 提出双向信息瓶颈，用于过滤类别无关信息，从对抗样本中高效重建目标的关键特征。
4. 构建较为全面的 SAR ATR 对抗防御评测基准，在不同实验设置下开展广泛测试，为实际部署场景中的可靠性和鲁棒性研究提供参考。

本文其余部分安排如下：第 2 节介绍相关研究；第 3 节介绍所提方法的技术细节；第 4 节给出实验设置、结果及分析；第 5 节进行总结并展望未来研究方向。

---

## 2. 相关工作

本节简要回顾对抗攻击、对抗防御以及散射拓扑特征在 SAR ATR 中的应用。

### 2.1. 对抗攻击

近年来，深度神经网络广泛应用于目标识别 [6,7]、语音识别 [36] 和时间序列预测 [37–40] 等领域。但这些模型仍然容易受到对抗扰动的影响，存在显著的可靠性风险。本文主要研究对白盒攻击的防御。在白盒攻击中，攻击者能够完全访问目标模型的全部参数，因此此类攻击是评估防御方法鲁棒性的一个重要且具有挑战性的场景。下面介绍本文实验中使用的典型白盒攻击。

#### 2.1.1. 快速梯度符号法（FGSM）

Goodfellow 等人 [24] 提出了快速梯度符号法（Fast Gradient Sign Method，FGSM），这是最早根据梯度信息生成对抗样本的方法之一。FGSM 沿损失函数梯度的符号方向施加按幅度缩放的扰动。对于满足 $\lVert x^\star-x\rVert_\infty\leq\epsilon$ 的对抗样本，其生成过程为：

$$
x^\star=x+\epsilon\cdot\operatorname{sign}\bigl(\nabla_x J(\theta,x,y)\bigr).
\tag{1}
$$

其中，$J(\cdot)$ 表示分类器损失函数（通常为交叉熵），$\nabla_x$ 表示对输入 $x$ 求梯度，$\epsilon$ 为控制扰动强度的参数。

Kurakin 等人 [41] 提出的基本迭代法（Basic Iterative Method，BIM）可以看作 FGSM 的逐步迭代扩展。对抗样本的生成过程为：

$$
x^\star_{t+1}=\operatorname{Clip}_{x,\epsilon}\left\{x^\star_t+\alpha\cdot\operatorname{sign}\left(\nabla_{x^\star_t}J(\theta,x^\star_t,y)\right)\right\}.
\tag{2}
$$

其中，$t$ 表示迭代次数，$\alpha$ 表示每一步的步长，$\operatorname{Clip}_{x,\epsilon}$ 保证 $x^\star$ 处于以原始图像 $x$ 为中心、半径为 $\epsilon$ 的 $L_\infty$ 球内。

#### 2.1.2. 投影梯度下降法（PGD）

Madry 等人 [27] 提出了投影梯度下降法（Projected Gradient Descent，PGD），其初始扰动在由 $\epsilon$ 约束的球内随机采样。与 BIM 相比，PGD 在每次迭代后，将扰动投影回以原图 $x$ 为中心的 $\epsilon$ 球中，以满足 $L_\infty$ 范数约束。相应过程为：

$$
x^\star_{t+1}=\Pi_{x+\mathcal S}\left\{x^\star_t+\alpha\cdot\operatorname{sign}\left(\nabla_{x^\star_t}J(\theta,x^\star_t,y)\right)\right\}.
\tag{3}
$$

其中，$\mathcal S$ 表示扰动集合，$\Pi_{x+\mathcal S}$ 为投影到以原始图像 $x$ 为中心的允许扰动区域的操作。通常，PGD 生成的扰动强度高于 BIM。

#### 2.1.3. Carlini & Wagner 攻击（C&W）

Carlini 和 Wagner [42] 提出的 C&W 是一种基于优化的对抗攻击。它将对抗样本生成表述为优化问题：在确保模型产生错误分类的同时，尽量减小与原始图像之间的扰动幅度。其优化目标为：

$$
\begin{aligned}
&\min_{x^\star}\;\mathcal D(x,x^\star),\\
&\text{s.t.}\quad f(x^\star,y)\leq 0,\\
&\phantom{\text{s.t.}}\quad x^\star\in[0,1]^n.
\end{aligned}
\tag{4}
$$

其中，$y$ 为图像类别标签，$\mathcal D(\cdot,\cdot)$ 为距离度量，$f$ 为分类器损失函数。文中使用的损失函数通常写作：

$$
f(x^\star,y)=\left(\max_{i\neq y}\bigl(Z(x^\star)_i-Z(x^\star)_y\bigr)\right)^+.
\tag{5}
$$

其中，$(e)^+=\max(e,0)$；$Z(\cdot)$ 表示未经 softmax 归一化的类别输出（logits）。

> **译注**：这里保留原论文的约束 $f\leq0$ 和式 (5) 的符号形式。若将其用于具体 C&W 攻击代码，应重新核验目标类别、优化方向及正负号的定义，不能直接根据这段文字替换标准攻击实现。

### 2.2. 对抗防御

#### 2.2.1. 对抗训练

对抗训练是提升 DNN 对抗鲁棒性最有效的方法之一。Goodfellow 等人 [24] 最早提出在训练过程中引入对抗样本，提高模型对扰动的抵抗能力。Madry 等人 [27] 进一步将该思想形式化为一个优化问题，给出了较为严格的理论框架。其优化目标为：

$$
\min_{\theta}\;\mathbb E_{(x,y)\sim\mathcal D}\left[\max_{\lVert r\rVert\leq\epsilon}L(\theta,x+r,y)\right].
\tag{6}
$$

其中，$\theta$ 为模型参数，$r$ 为对抗扰动，$\epsilon$ 为允许的最大扰动强度。

Zhang 等人 [43] 提出的 TRADES 试图同时优化模型的鲁棒性和准确率。其核心思想是引入有界误差项，以调整干净样本性能与对抗样本性能之间的权衡。文中的目标为：

$$
\min_f\;\mathbb E\left\{L\bigl(f(x),y\bigr)+\frac{1}{\eta}\max_{x^\star\in B(x,\epsilon)}L\bigl(f(x),f(x^\star)\bigr)\right\}.
\tag{7}
$$

其中，$\eta>0$ 控制两项目标之间的权衡。

近年来，遥感应用中也出现了多种基于对抗训练的防御方法 [32,35,44]。Su 等人 [32] 提出重建辅助与距离优化的对抗训练（RDAT），设计子网络提取重建图像中的鲁棒特征，并利用距离优化策略构建更加稳健的网络结构。Cheng 等人 [45] 提出扰动搜索生成对抗网络（PSGAN），使用 PSGAN 生成的样本来训练分类器。

#### 2.2.2. 输入重建

输入重建旨在学习图像主要特征的分布，通过重建样本来过滤扰动。Das 等人 [46] 通过对输入图像进行 JPEG 压缩来减少对抗扰动的影响，提高模型鲁棒性，但该方法在遥感数据集上的表现不佳。Jin 等人 [47] 提出对抗扰动消除框架 APE-GAN，在考虑输入图像与模型权重的情况下消除扰动。Yao 等人 [48] 研究欺骗逆向工程（Reverse Engineering of Deceptions，RED），用于恢复攻击特征，并提出辅助去噪方法。Yang 等人 [28] 提出类别解耦变分自编码器（CD-VAE），通过特征解耦预处理模块，将图像信息分解为类别相关信息和冗余信息，并利用受扰动影响较小的冗余信息进行识别，从而提高鲁棒性。在遥感领域，Liu 等人 [49] 提出基于去噪扩散的防御恢复网络 D3R-Net，将对抗样本恢复为干净图像。

尽管通用计算机视觉领域已经取得显著进展，但面向对抗鲁棒 SAR ATR 的研究仍然有限。近期，Li 等人 [35] 通过对抗训练实现鲁棒且可解释的 ATR；Peng 等人 [50] 利用散射机制生成能够跨模型泛化的对抗扰动。然而，如何利用 SAR 数据固有的特征，在不同攻击类型和工作条件下实现鲁棒的 SAR ATR，仍然缺乏充分研究。

### 2.3. SAR ATR 中的散射拓扑特征

图方法 [51,52] 能够清晰表示数据中的拓扑关系与关联。在 SAR 图像中，目标底层的物理特性可以通过散射点有效表征，因此大量研究试图捕获散射点之间的结构依赖与拓扑特征，以提高 SAR ATR 的性能。

Fu 等人 [53] 利用统计模型提取散射点结构特征，优化识别决策。Pan 等人 [54] 提出散射簇提取方法（SCE），以散射簇作为特征解决 SAR ATR 问题。然而，精确计算散射模型参数非常困难，因此研究重点逐渐转向散射拓扑表征。已有研究表明，粗略散射区域及其拓扑关系也能够有效描述目标散射特性。

Sun 等人 [55] 论证了强散射点的稳定性，并据此构建散射特性分析网络，学习 SAR 图像中散射点的数量与空间分布。Kang 等人 [56] 使用散射点拓扑引导网络学习更具代表性的特征。Wen 等人 [57] 通过分析散射区域的峰值来构造拓扑关系，识别目标的主要组成部分，从而简化了散射拓扑特征提取。受这些研究启发，本文以散射拓扑特征作为恢复关键目标信息的基础。

---

## 3. 方法

SAR 数据的视觉表征缺乏直观性，且对扰动高度敏感。相比之下，SAR 目标的散射点在对抗扰动下具有更强的稳定性，可用于抑制注意力转移并增强对抗鲁棒性。本文方法的整体结构如图 2 所示，包含**图像重建**和**信息过滤**两个主要过程。SGCIF-VAE 在散射表征的引导下重建关键目标信息，并利用其进行后续类别预测。

在重建阶段，一系列堆叠的视觉图网络模块从散射区域中提取拓扑特征；然后将这些特征重新参数化为可微分的潜变量，并通过反卷积逐步恢复特征图。随后，WRM 恢复被扰乱的空间结构特征。最终，基于提炼出的类别相关信息，模型能够对目标类型进行更为稳健的识别。本节详细介绍两个过程。

![图2：SGCIF-VAE整体结构](assets/21/图02_SGCIF-VAE整体架构.png)

*图 2　SGCIF-VAE 总体结构。图中的红色实线箭头表示裁剪大小为 $D\times D$ 的强散射区域并在通道维度上堆叠。无论训练还是测试，对抗样本都使用完整模型参数计算的梯度生成。*

### 3.1. 图像重建

#### 3.1.1. 散射拓扑特征提取

散射特征通常通过参数化属性散射中心（Attributed Scattering Center，ASC）模型 [58] 或特定的视觉深度网络 [55] 提取。然而，这些模型容易受到周围环境噪声和人为对抗扰动的干扰。相比之下，**强散射区域**——即由高强度像素组成的聚集区域——能够更加稳定地反映目标的散射特性 [56,57]。

基于此，本文根据目标的强散射区域构建拓扑图，并采用视觉图神经网络（Vision Graph Neural Network，ViG）[59] 作为编码器提取散射拓扑特征。首先，在 SAR 图像中选取像素值最高的前 $N$ 个强散射点，并以每个点为中心裁剪 $D\times D$ 的区域。接着，将每个区域嵌入为一个特征向量 $v_i\in\mathbb R^C$，构成顶点集合 $\mathcal V=[v_0,v_1,\ldots,v_{N-1}]$。

对每个向量 $v_i$，依据相似度寻找其 $k$ 个最近邻向量，并从 $v_i$ 向每个邻居 $v_j$ 建立边 $e_{ji}$，由此形成描述散射区域拓扑关系的无向图 $\mathcal G=(\mathcal V,\mathcal E)$。邻接矩阵 $A$ 根据边集合 $\mathcal E$ 定义为：

$$
A_{ij}=\begin{cases}
1, & (v_i,v_j)\in\mathcal E,\\
0, & \text{其他情况}.
\end{cases}
\tag{8}
$$

通过线性变换聚合邻居信息，可以从 $\mathcal V$ 得到散射拓扑特征 $S\in\mathbb R^{N\times C}$。聚合操作为：

$$
\mathcal M=\operatorname{ReLU}\left(GConv(\mathcal V W_1)W_2\right)+\mathcal V.
\tag{9}
$$

其中，$GConv(\cdot)$ 代表基于最大相对图（max-relative graph）[60] 的图卷积运算，$W_1$ 和 $W_2$ 是两个线性变换。原文对图卷积的定义为：

$$
GConv\bigl(v_i,\mathcal N(v_i^\star)\bigr)=\left[v_i^\star,\ \max\left\{v_j^\star-v_i^\star\mid v_j^\star\in\mathcal N(v_i^\star)\right\}\right].
\tag{10}
$$

其中，$\mathcal N(v_i)$ 表示 $v_i$ 的最近邻节点集合，可直接根据邻接矩阵 $A$ 检索。随后，通过包含两个全连接层的前馈网络更新特征：

$$
S=\operatorname{ReLU}(\mathcal M W_3)W_4+\mathcal M.
\tag{11}
$$

其中，$W_3$、$W_4$ 表示两个全连接层的权重。传播更新后的特征通过均值和方差的重参数化，生成散射拓扑潜变量 $z$：

$$
z=\mu^S+\sigma^S\odot\varepsilon,\qquad \varepsilon\sim\mathcal N(0,I).
\tag{12}
$$

其中，$\mu^S$ 和 $\sigma^S$ 分别为 $S$ 的均值与标准差；$\varepsilon$ 服从标准正态分布；$\odot$ 表示 Hadamard 逐元素乘积。

> **译注**：式 (10) 在原文排版中同时出现 $v_i$ 与 $v_i^\star$，但文字定义只说明了 $v_i$ 的邻域。为避免替作者消除可能存在的记号不一致，式中保留了带星号变量，实际实现时应结合 ViG 的特征定义核对。

#### 3.1.2. 加权重建机制（WRM）

利用提取出的散射拓扑特征，解码器 $G(\cdot)$ 可以粗略恢复目标信息。但是，从散射区域提取拓扑特征会造成明显的空间结构畸变，使反卷积产生的高维特征图缺乏直观的视觉可解释性。

为了恢复空间结构信息，作者采用了一种简单而有效的重加权机制。与直接将反卷积输出作为重建图像不同，该方法利用**输入图像像素值的平方**，对输出执行逐像素加权：

$$
x_{rec}^\star=x^\star\odot\left(x^\star\odot G(x^\star;\theta)\right).
\tag{13}
$$

其中，$G(\cdot)$ 是由多个反卷积块组成、参数为 $\theta$ 的解码器。逐像素加权使图像重建能够利用输入中已有的空间结构，而平方操作能够强化用于锚定空间信息的关键显著位置。

### 3.2. 信息过滤

#### 3.2.1. 类别解耦变分损失（CDVL）

将输入重建与对抗训练相结合，是一种常用且能够进一步提高模型鲁棒性的防御范式。不过，引入对抗训练策略往往会增强模型对**类别无关特征**的依赖，进而干扰类别信息。有效分离类别相关和类别无关信息，有助于捕获类别固有的语义，提高决策边界的判别能力。

因此，本文提出类别解耦变分损失（CDVL），通过合理平衡监督学习与自监督学习，实现信息分离。监督学习主要由交叉熵损失驱动，以充分利用判别性特征；自监督学习则通过约束潜变量后验分布 $q(z^\star\mid x^\star)$ 与预设先验 $p(z^\star)=\mathcal N(0,I)$ 之间的 KL 散度 $D_{KL}(\cdot\Vert\cdot)$，稳定解耦过程。CDVL 的优化目标为：

$$
L_{CDVL}=L_{CE}+\alpha L_{KL}.
\tag{14}
$$

$$
L_{CE}(\phi,\omega)=-\log D\bigl(G(z^\star;\theta);\omega\bigr)[y].
\tag{15}
$$

$$
L_{KL}(\phi)=D_{KL}\bigl(q_\phi(z^\star\mid x^\star)\Vert p_\theta(z^\star)\bigr).
\tag{16}
$$

其中，$G(\cdot)$ 与 $D(\cdot)$ 分别为解码器和识别模型；$\phi$ 与 $\omega$ 分别表示 ViG 与识别模块的参数。$\alpha$ 控制 KL 散度损失的权重。

值得注意的是，与传统变分自编码器（VAE）不同，本文防御框架**不采用均方误差（MSE）损失**强制提高像素级重建质量。作者认为，对抗扰动会在 SAR 图像中引入大量背景噪声；如果加入 MSE 损失，模型会过度关注这些与类别无关的信息，而不是关键目标特征，反而可能降低对抗鲁棒性。

#### 3.2.2. 双向信息瓶颈（BDIB）

SAR 图像中的噪声和扰动主要包含在类别无关信息中。将已经解耦的类别无关信息从潜变量中滤除，有助于增强模型对抗鲁棒性。

为此，作者引入双向信息瓶颈（BDIB），对潜变量、输入图像与重建图像之间的互信息（Mutual Information，MI）进行约束。该机制通过优化下式实现：

$$
L_{BDIB}=I(z^\star,x^\star)-\lambda I(x^\star_{rec},z^\star).
\tag{17}
$$

其中，$I(\cdot,\cdot)$ 计算两个变量之间的互信息，用于量化依赖程度；$\lambda$ 为平衡前向和反向互信息的超参数。互信息的一般形式为：

$$
I(X,Y)=\iint p(X,Y)\log\frac{p(X,Y)}{p(X)p(Y)}\,dx\,dy.
\tag{18}
$$

互信息越大，两个变量之间的依赖关系越强；互信息越小，依赖关系越弱。

在 BDIB 中，$I(z^\star,x^\star)$ 是**前向信息瓶颈**，用于刻画输入图像与潜变量之间的依赖程度。减少前向互信息有助于在提取拓扑特征时压缩潜空间中的类别无关信息。相对地，$I(x^\star_{rec},z^\star)$ 是**反向信息瓶颈**，描述重建图像与潜变量之间的关系，与重建质量呈正相关。在以 BDIB 为优化目标时，类别无关信息的压缩与重建质量的增强形成两个相互竞争的约束，从而提高信息流传输效率，促进类别无关信息的过滤。

然而，高维数据互信息的计算需要精确估计概率密度，计算代价较高。为解决该问题，本文使用 Hilbert–Schmidt 独立性准则（Hilbert–Schmidt Independence Criterion，HSIC）近似互信息。与常规互信息公式不同，HSIC 无须进行密度估计，而是通过再生核 Hilbert 空间（Reproducing Kernel Hilbert Space，RKHS）中互协方差算子的范数量化变量依赖关系。已有研究 [61] 表明，HSIC 可以作为信息瓶颈中的微观优化目标。

对于变量 $X$ 和 $Y$，文中的 HSIC 通式为：

$$
\begin{aligned}
HSIC(X,Y)&=\lVert C_{XY}\rVert_{HS}^{2}\\
&=\frac{1}{m^2}\sum_{i,j=1}^{m}k_X(x_i,x_j)k_Y(y_i,y_j)\\
&\quad+\frac{1}{m^4}\left(\sum_{i,j=1}^{m}k_X(x_i,x_j)\right)\left(\sum_{i,j=1}^{m}k_Y(y_i,y_j)\right)\\
&\quad-\frac{2}{m^3}\sum_{i=1}^{m}\sum_{j,l=1}^{m}k_X(x_i,x_j)k_Y(y_i,y_l).
\end{aligned}
\tag{19}
$$

其中，$m$ 为输入数据的批次大小，$k_X(\cdot,\cdot)$ 和 $k_Y(\cdot,\cdot)$ 为核函数。在 SGCIF-VAE 中，作者采用高斯核函数 $k_X(x_i,x_j)\propto\exp[-\lVert x_i-x_j\rVert^2/(2\sigma^2)]$ 度量样本相似性，$\sigma$ 为高斯核宽度，默认取 5。实际计算中使用式 (19) 的矩阵形式：

$$
HSIC(X,Y)=(m-1)^{-2}\operatorname{tr}(K_XHK_YH).
\tag{20}
$$

其中，$K_X,K_Y\in\mathbb R^{m\times m}$，其矩阵元素分别满足 $K_{X,ij}=k_X(x_i,x_j)$、$K_{Y,ij}=k_Y(y_i,y_j)$；$H=E_m-\frac{1}{m}\mathbf1_m\mathbf1_m^T$ 为中心化矩阵。

由此可以得到归一化的 BDIB 损失：

$$
\begin{aligned}
L_{BDIB}
&=\frac{HSIC(z^\star,x^\star)}{\sqrt{HSIC(z^\star,z^\star)}\sqrt{HSIC(x^\star,x^\star)}}\\
&\quad-\lambda\cdot\frac{HSIC(x^\star_{rec},z^\star)}{\sqrt{HSIC(x^\star_{rec},x^\star_{rec})}\sqrt{HSIC(z^\star,z^\star)}}.
\end{aligned}
\tag{21}
$$

计算 HSIC 前，需要先将输入图像 $x^\star$ 和重建图像 $x^\star_{rec}$ 展平为二维矩阵。综上，SGCIF-VAE 的总损失函数为：

$$
L=L_{CE}+\alpha\cdot L_{KL}+\beta\cdot L_{BDIB}.
\tag{22}
$$

其中，$\alpha$ 和 $\beta$ 是平衡不同损失项权重的超参数。

> **译注**：原文说明使用“无偏矩阵形式”的 HSIC，但式 (20) 属于带中心化矩阵的迹形式，严格的偏差性质应视估计量定义而定。译文保留作者的原表述与公式，不替换为另一种 HSIC 估计器。

---
## 4. 实验

### 4.1. 实验设置

#### 4.1.1. 数据集

本文在 MSTAR 数据集上开展大量实验，以验证 SGCIF-VAE 对抗鲁棒 SAR ATR 的有效性。MSTAR 数据集包含 10 类车辆目标，其 SAR 图像和对应光学图像如图 3 所示。所有图像均被调整为 $128\times128$ 像素。

![图3：MSTAR十类目标的SAR图像及对应光学图像](assets/21/图03_MSTAR光学与SAR图像.png)

*图 3　MSTAR 数据集中 10 类目标的 SAR 图像及光学图像。*

为全面评估防御效果，实验涵盖标准工作条件（Standard Operating Condition，SOC），以及具有俯仰角变化或目标型号变化的两种扩展工作条件（Extended Operating Conditions，EOCs）。各条件下的目标信息列于表 1—3。与 SOC 相比，EOC 更具挑战性，同时也更接近真实应用场景。

**表 1　MSTAR 标准工作条件（SOC）的训练集与测试集信息**

| 目标类别 | 序列编号 | 训练集俯仰角 | 训练样本数 | 测试集俯仰角 | 测试样本数 |
|---|---|---:|---:|---:|---:|
| BMP2 | 9563 | 17° | 233 | 15° | 195 |
| BTR70 | C71 | 17° | 233 | 15° | 196 |
| T72 | 132 | 17° | 232 | 15° | 196 |
| BTR60 | k10yt7532 | 17° | 256 | 15° | 195 |
| 2S1 | B01 | 17° | 299 | 15° | 274 |
| BRDM2 | E-71 | 17° | 298 | 15° | 274 |
| D7 | 92v13105 | 17° | 299 | 15° | 274 |
| T62 | A51 | 17° | 299 | 15° | 273 |
| ZIL131 | E12 | 17° | 299 | 15° | 274 |
| ZSU234 | D08 | 17° | 299 | 15° | 274 |

**表 2　MSTAR 扩展工作条件 EOC-1 的训练集与测试集信息**

| 目标类别 | 序列编号 | 训练集俯仰角 | 训练样本数 | 测试集俯仰角 | 测试样本数 |
|---|---|---:|---:|---:|---:|
| T72 | A64 | 17° | 299 | 30° | 288 |
| BRDM2 | E-17 | 17° | 298 | 30° | 287 |
| ZSU234 | D08 | 17° | 299 | 30° | 288 |
| 2S1 | B01 | 17° | 299 | 30° | 288 |

**表 3　MSTAR 扩展工作条件 EOC-2 的训练集与测试集信息**

| 目标类别 | 序列编号 | 训练集 17° | 测试集 15° | 测试集 17° | 测试总数 |
|---|---|---:|---:|---:|---:|
| BMP2 | 9563 | 233 | — | — | — |
| BMP2 | 9566 | — | 196 | 232 | 428 |
| BMP2 | C21 | — | 196 | 233 | 429 |
| BRDM2 | E-71 | 298 | — | — | — |
| BTR70 | C71 | 233 | — | — | — |
| T72 | 132 | 232 | — | — | — |
| T72 | 812 | — | 195 | 231 | 426 |
| T72 | A04 | — | 274 | 299 | 573 |
| T72 | A05 | — | 274 | 299 | 573 |
| T72 | A07 | — | 274 | 299 | 573 |
| T72 | A10 | — | 271 | 296 | 567 |

此外，为了验证所提出方法在不同 SAR 传感器、目标类型、分辨率及极化方式下的泛化能力，作者还引入了 SAR-ACD [55] 和 SRSDD [62] 数据集。这两个数据集中的图像均由高分三号（GF-3）卫星采集。实验所用 SAR-ACD 数据集包含 6 类飞机，SRSDD 包含 5 类船舶，其示例图像如图 4 所示；三套数据集的总体特性见表 4。

![图4：SAR-ACD六类飞机与SRSDD五类船舶的SAR图像](assets/21/图04_SAR-ACD与SRSDD样例.png)

*图 4　SAR-ACD 与 SRSDD 数据集中的 SAR 目标图像：（a）SAR-ACD 的飞机目标；（b）SRSDD 的舰船目标。*

**表 4　用于实验的三种开源 SAR ATR 数据集**

| 数据集 | 类别数量 | 分辨率（m） | 极化方式 | 图像数量 | 目标类型 |
|---|---:|---:|---|---:|---|
| MSTAR | 10 | 0.3 | Quad（四极化） | 14,577 | 车辆 |
| SAR-ACD | 6 | 1 | Single（单极化） | 2,537 | 飞机 |
| SRSDD | 5 | 1 | Double（双极化） | 1,055 | 船舶 |

#### 4.1.2. 一般实现设置

在实验中，作者采用 PGD [27]、BIM [41] 和 $\mathrm{C\&W}_\infty$ [42] 在白盒条件下生成攻击，即攻击者可以完全访问模型参数。扰动强度由 $L_\infty$ 范数约束，$\epsilon$ 分别设置为 16 和 32（在结果表中以 $16/255$ 与 $32/255$ 表示）。两种强度分别使用 10 次和 30 次迭代生成对抗样本。所有基于模型的防御方法都使用 ResNet-18 [4] 或 VGG-16 [5] 作为骨干网络。

在 SGCIF-VAE 中，强散射点数量设为 $N=32$；每个图节点构造的近邻边数量为 $k=9$；散射区域的边长 $D=16$；嵌入维度 $C=64$。损失函数中的 $\alpha$、$\beta$ 和 $\lambda$ 分别设为 0.1、1.0 和 0.1。

模型使用 Adam 优化器 [63] 训练 100 个 epoch，batch size 为 64。对于普通对抗训练，初始学习率为 $2\times10^{-4}$；对于 TRADES，初始学习率为 $5\times10^{-5}$。每经过 50 个 epoch，将学习率衰减至当前值的 10%。所有实验使用 PyTorch 框架，在 NVIDIA RTX 4090 GPU 上完成。

### 4.2. 性能比较

为验证 SGCIF-VAE 的优越性，作者将其与标准训练、JPEG 压缩 [46]、对抗训练（后续表格中记为 AT）[27]、TRADES（记为 TR）[43]、APE-GAN [47]、PS-GAN [45]、SAR-BagNet [35] 以及 CD-VAE [28] 等方法比较。对干净图像与对抗样本统一使用**总体分类准确率**评估防御性能。

#### 4.2.1. MSTAR SOC 的实验结果

表 5 给出了不同方法在 ResNet-18 和 VGG-16 两种骨干网络上的表现。全部对抗训练样本均使用 $\epsilon=16/255$ 的 PGD 生成。首先，SGCIF-VAE 在干净样本上的分类准确率保持在 96% 以上，说明模型在提高鲁棒性的同时，仍然能够保持较高的干净样本识别性能。其次，两个骨干网络上的 SGCIF-VAE 对抗鲁棒性都明显优于其他方法。

**表 5　MSTAR 数据集不同骨干网络上的防御分类结果（准确率，%）**

| 骨干网络 | 防御方法 | Clean | PGD 16/255 | PGD 32/255 | BIM 16/255 | BIM 32/255 | C&W∞ 16/255 | C&W∞ 32/255 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 | Standard | 97.94 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| ResNet-18 | JPEG | 98.64 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| ResNet-18 | AT | 96.91 | 82.43 | 31.38 | 71.38 | 14.60 | 81.90 | 33.15 |
| ResNet-18 | TR | 97.20 | 82.31 | 35.09 | 71.88 | 15.59 | 81.69 | 34.93 |
| ResNet-18 | APE-GAN | 92.29 | 84.62 | 1.48 | 67.59 | 0.08 | 87.71 | 44.08 |
| ResNet-18 | PS-GAN | 97.28 | 72.54 | 10.23 | 55.13 | 4.04 | 72.37 | 12.16 |
| ResNet-18 | CD-VAE AT | 97.69 | 88.49 | 84.04 | 87.30 | 81.36 | 71.05 | 8.58 |
| ResNet-18 | CD-VAE TR | 97.57 | 85.11 | 78.80 | 83.63 | 77.03 | 69.81 | 8.95 |
| ResNet-18 | **SGCIF-VAE AT** | **97.24** | **91.67** | **84.37** | **90.97** | **83.51** | **90.52** | **68.37** |
| ResNet-18 | **SGCIF-VAE TR** | **96.08** | **91.71** | **81.40** | **90.76** | **80.74** | **91.63** | **77.20** |
| VGG-16 | Standard | 98.64 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| VGG-16 | JPEG | 98.60 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| VGG-16 | AT | 97.61 | 86.64 | 48.78 | 78.72 | 31.46 | 86.19 | 47.88 |
| VGG-16 | TR | 97.61 | 87.09 | 51.38 | 79.01 | 30.60 | 87.13 | 51.30 |
| VGG-16 | APE-GAN | 92.49 | 53.77 | 0.58 | 26.80 | 0.04 | 66.76 | 23.59 |
| VGG-16 | PS-GAN | 97.24 | 81.86 | 38.19 | 70.89 | 23.34 | 81.94 | 36.78 |
| VGG-16 | CD-VAE AT | 92.78 | 82.19 | 79.01 | 81.65 | 75.92 | 51.30 | 12.82 |
| VGG-16 | CD-VAE TR | 93.40 | 89.14 | 83.30 | 85.81 | 83.46 | 68.74 | 28.41 |
| VGG-16 | **SGCIF-VAE AT** | **97.32** | **95.22** | **92.95** | **94.80** | **92.54** | **90.56** | **74.39** |
| VGG-16 | **SGCIF-VAE TR** | **97.53** | **93.81** | **87.01** | **92.41** | **86.31** | **92.78** | **77.61** |

没有经过对抗训练的标准模型及 JPEG 防御，在上述对抗样本测试中几乎没有防御能力，其准确率均为 0。常规对抗训练和 TRADES 在强攻击下明显退化，尤其是 BIM 攻击。PSGAN 在 $\epsilon=32/255$ 时表现也较差。在两种输入重建方法中，APE-GAN 对 PGD 和 BIM 攻击的防御较弱；CD-VAE 则表现出对 C&W 攻击的脆弱性。相比之下，在不同骨干网络上，SGCIF-VAE 均取得更好的总体防御性能：作者报告，在 $\epsilon=16/255$ 时平均提高超过 5%，在 $\epsilon=32/255$ 时平均提高超过 13%。另外，以 VGG-16 为骨干时，SGCIF-VAE 的鲁棒性更强。

表 6 列出不同对抗训练方法和不同训练对抗样本来源下的分类结果。实验表明，在各类设置中，SGCIF-VAE 的鲁棒性整体最强。在 SGCIF-VAE 内部，对 PGD、BIM 等基于梯度的攻击，标准对抗训练表现较好；而在抵御 C&W 攻击时，TRADES 更具优势。作者认为这可能是因为 TRADES 引入自然样本损失，减轻了模型对对抗样本过拟合的风险，所以不同攻击下的表现存在差异。

**表 6　不同对抗训练方式及训练攻击来源下的 MSTAR 识别准确率（ResNet-18，%）**

| 训练方式 | 训练攻击 | 防御模型 | Clean | PGD 16 | PGD 32 | BIM 16 | BIM 32 | C&W∞ 16 | C&W∞ 32 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| AT | BIM 16/255 | ResNet-18 | 97.36 | 87.71 | 52.66 | 81.24 | 30.47 | 87.34 | 54.10 |
| AT | BIM 16/255 | SAR-BagNet | 91.05 | 53.38 | 10.10 | 36.78 | 1.90 | 52.21 | 10.89 |
| AT | BIM 16/255 | CD-VAE | 97.44 | 88.70 | 83.30 | 87.59 | 82.52 | 79.34 | 19.92 |
| AT | BIM 16/255 | **SGCIF-VAE** | **96.54** | **91.92** | **84.12** | **90.10** | **83.09** | **90.31** | **70.89** |
| AT | C&W 16/255 | ResNet-18 | 97.98 | 86.10 | 42.39 | 77.73 | 20.33 | 85.77 | 43.13 |
| AT | C&W 16/255 | SAR-BagNet | 92.95 | 49.20 | 6.06 | 30.85 | 0.91 | 48.78 | 5.90 |
| AT | C&W 16/255 | CD-VAE | 97.32 | 82.14 | 73.20 | 79.51 | 70.89 | 74.80 | 25.80 |
| AT | C&W 16/255 | **SGCIF-VAE** | **96.66** | **90.89** | **80.08** | **88.74** | **78.80** | **89.65** | **61.53** |
| TR | BIM 16/255 | ResNet-18 | 97.61 | 88.29 | 54.97 | 81.61 | 34.19 | 88.00 | 55.92 |
| TR | BIM 16/255 | SAR-BagNet | 93.40 | 53.73 | 8.00 | 36.99 | 1.98 | 52.58 | 8.99 |
| TR | BIM 16/255 | CD-VAE | 97.65 | 87.38 | 81.48 | 85.94 | 80.29 | 77.32 | 19.79 |
| TR | BIM 16/255 | **SGCIF-VAE** | **96.82** | **92.25** | **82.89** | **91.13** | **82.31** | **92.00** | **79.55** |
| TR | C&W 16/255 | ResNet-18 | 97.28 | 86.52 | 47.22 | 79.34 | 25.03 | 86.39 | 47.71 |
| TR | C&W 16/255 | SAR-BagNet | 93.73 | 49.24 | 6.10 | 30.47 | 0.91 | 49.07 | 6.10 |
| TR | C&W 16/255 | CD-VAE | 96.45 | 80.00 | 63.22 | 75.34 | 58.93 | 76.91 | 30.93 |
| TR | C&W 16/255 | **SGCIF-VAE** | **96.16** | **91.96** | **81.90** | **90.64** | **81.24** | **92.12** | **76.33** |

作者发现，将 C&W 生成的对抗样本用于对抗训练，往往使模型的鲁棒性明显下降，因此不建议直接将 C&W 作为 AT 或 TRADES 的主要训练攻击来源。C&W 攻击在对抗训练中的不利影响及其原因，将在第 4.3 节进一步分析。

#### 4.2.2. MSTAR 扩展工作条件下的结果

图 5 展示了不同方法在 EOC-1 测试集上的各类目标识别准确率。实验表明，在工作条件发生变化、尤其是目标观测角发生变化时，SGCIF-VAE 仍然能够保持较强的对抗鲁棒性。例如，在 PGD 和 C&W 对抗样本上，BRDM2 的识别准确率超过 95%，ZSU234 和 2S1 超过 80%，而 T72 也能达到 60% 以上，整体优于对比方法。

![图5：MSTAR EOC-1对比](assets/21/图05_EOC-1不同方法识别率.png)

*图 5　MSTAR EOC-1 条件下的识别结果比较。全部模型采用 ResNet-18 骨干，并使用 PGD 进行对抗训练：（a）PGD-16 攻击下的总体准确率；（b）C&W-16 攻击下的总体准确率。两种攻击的强度均为 $16/255$。*

对于 EOC-2，作者进一步给出混淆矩阵，分别见表 7 和表 8，以更细致地分析不同防御方法对 PGD 与 C&W 攻击的鲁棒性。表中 PGD-16、C&W-16 表示攻击强度为 $16/255$。例如，在 PGD 和 C&W 攻击下，PSGAN 几乎完全不能正确识别 BMP2；而在更难防御的 C&W 攻击中，CD-VAE 的分类能力也明显下降。与之相比，SGCIF-VAE 依然保持较好的识别能力，这说明提高特征鲁棒性及过滤类别无关信息具有实际作用。

为保证宽表可阅读，下面将原论文表 7 按防御模型拆成三个子表，**所有数值均与原论文同一张表相对应**；四个预测列依次为 BMP2、BRDM2、BTR2 和 T72。

**表 7　EOC-2 在 PGD 攻击下的混淆矩阵；训练 PGD-16，测试 PGD-16，ResNet-18**

*表 7a　PSGAN*

| 真实类别 | 序列编号 | 预测 BMP2 | 预测 BRDM2 | 预测 BTR2 | 预测 T72 |
|---|---|---:|---:|---:|---:|
| T-72 | A10 | 155 | 11 | 43 | 358 |
| T-72 | A07 | 187 | 23 | 49 | 314 |
| T-72 | A05 | 89 | 22 | 27 | 435 |
| T-72 | A04 | 213 | 24 | 64 | 272 |
| BMP2 | 812 | 122 | 0 | 31 | 273 |
| BMP2 | C12 | 0 | 175 | 10 | 244 |
| BMP2 | 9566 | 0 | 184 | 11 | 233 |
| **平均准确率** | | | | | **46.29%** |

*表 7b　CD-VAE TR*

| 真实类别 | 序列编号 | 预测 BMP2 | 预测 BRDM2 | 预测 BTR2 | 预测 T72 |
|---|---|---:|---:|---:|---:|
| T-72 | A10 | 281 | 61 | 32 | 193 |
| T-72 | A07 | 247 | 86 | 52 | 188 |
| T-72 | A05 | 207 | 99 | 39 | 228 |
| T-72 | A04 | 253 | 77 | 36 | 207 |
| BMP2 | 812 | 192 | 16 | 25 | 193 |
| BMP2 | C12 | 231 | 137 | 7 | 54 |
| BMP2 | 9566 | 228 | 132 | 7 | 61 |
| **平均准确率** | | | | | **41.13%** |

*表 7c　SGCIF-VAE TR*

| 真实类别 | 序列编号 | 预测 BMP2 | 预测 BRDM2 | 预测 BTR2 | 预测 T72 |
|---|---|---:|---:|---:|---:|
| T-72 | A10 | 157 | 12 | 44 | 354 |
| T-72 | A07 | 131 | 15 | 81 | 346 |
| T-72 | A05 | 99 | 17 | 37 | 420 |
| T-72 | A04 | 133 | 17 | 35 | 388 |
| BMP2 | 812 | 86 | 4 | 26 | 310 |
| BMP2 | C12 | 286 | 105 | 4 | 34 |
| BMP2 | 9566 | 254 | 111 | 12 | 51 |
| **平均准确率** | | | | | **66.07%** |

> **译注**：原文表 7、8 的部分类别及序列标识（例如 BTR2、C12、812 所属类别）与数据集说明表中的标记存在可疑差异。为确保忠实性，以上逐项保留论文表格所印数值和文字，不自行纠正标签，也不以表格重新计算替代作者报告的平均准确率。

**表 8　EOC-2 在 C&W 攻击下的混淆矩阵；训练 PGD-16，测试 C&W-16，ResNet-18**

*表 8a　PSGAN*

| 真实类别 | 序列编号 | 预测 BMP2 | 预测 BRDM2 | 预测 BTR2 | 预测 T72 |
|---|---|---:|---:|---:|---:|
| T-72 | A10 | 178 | 4 | 14 | 371 |
| T-72 | A07 | 215 | 4 | 12 | 342 |
| T-72 | A05 | 108 | 10 | 10 | 445 |
| T-72 | A04 | 252 | 8 | 22 | 291 |
| BMP2 | 812 | 140 | 0 | 8 | 278 |
| BMP2 | C12 | 0 | 163 | 5 | 261 |
| BMP2 | 9566 | 0 | 167 | 9 | 252 |
| **平均准确率** | | | | | **48.39%** |

*表 8b　CD-VAE TR*

| 真实类别 | 序列编号 | 预测 BMP2 | 预测 BRDM2 | 预测 BTR2 | 预测 T72 |
|---|---|---:|---:|---:|---:|
| T-72 | A10 | 363 | 77 | 49 | 78 |
| T-72 | A07 | 336 | 104 | 62 | 71 |
| T-72 | A05 | 312 | 143 | 56 | 62 |
| T-72 | A04 | 343 | 98 | 61 | 71 |
| BMP2 | 812 | 287 | 22 | 56 | 61 |
| BMP2 | C12 | 143 | 175 | 24 | 87 |
| BMP2 | 9566 | 125 | 183 | 15 | 105 |
| **平均准确率** | | | | | **17.12%** |

*表 8c　SGCIF-VAE TR*

| 真实类别 | 序列编号 | 预测 BMP2 | 预测 BRDM2 | 预测 BTR2 | 预测 T72 |
|---|---|---:|---:|---:|---:|
| T-72 | A10 | 189 | 11 | 63 | 304 |
| T-72 | A07 | 159 | 15 | 90 | 309 |
| T-72 | A05 | 138 | 22 | 53 | 360 |
| T-72 | A04 | 152 | 24 | 49 | 348 |
| BMP2 | 812 | 117 | 4 | 32 | 273 |
| BMP2 | C12 | 255 | 113 | 9 | 52 |
| BMP2 | 9566 | 225 | 125 | 13 | 65 |
| **平均准确率** | | | | | **58.11%** |

#### 4.2.3. 模型泛化实验分析

表 9 对不同模型在 SAR-ACD 和 SRSDD 数据集上的对抗鲁棒性进行比较。结果表明，两套数据集上经标准训练得到的模型仍然高度易受攻击。标准模型通过对抗训练后，在原始干净图像上的识别准确率略有下降，对强攻击的鲁棒性改善也有限。

APE-GAN 虽然对不同攻击类型表现出一定泛化能力，但代价是对干净图像的识别能力明显受损；在 SRSDD 等小规模数据集上，这一问题尤其突出。作者认为，其固定参数的骨干特征提取器不仅继承了对抗攻击的脆弱性，还受到 GAN 对抗训练过程不稳定性的影响。相比之下，SGCIF-VAE 对不同强度、不同来源的对抗样本均表现出更好的防御效果，在 SAR 传感器、目标类别、图像分辨率和极化模式发生变化时，也保持了较好的泛化能力。

**表 9　SAR-ACD 与 SRSDD 上不同方法的分类准确率（ResNet-18，%）**

| 数据集 | 方法 | Clean | PGD 16 | PGD 32 | BIM 16 | BIM 32 | C&W∞ 16 | C&W∞ 32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SAR-ACD | Standard | 98.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| SAR-ACD | AT | 96.55 | 91.78 | 76.64 | 89.31 | 62.34 | 92.11 | 76.81 |
| SAR-ACD | APE-GAN | 87.01 | 93.26 | 78.95 | 86.18 | 82.07 | 93.42 | 81.91 |
| SAR-ACD | **SGCIF-VAE** | **98.52** | **96.05** | **88.98** | **94.41** | **88.32** | **95.39** | **78.95** |
| SRSDD | Standard | 99.31 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| SRSDD | AT | 97.22 | 94.79 | 21.18 | 92.36 | 19.44 | 94.79 | 26.74 |
| SRSDD | APE-GAN | 30.90 | 54.86 | 40.28 | 49.65 | 45.49 | 56.25 | 53.47 |
| SRSDD | **SGCIF-VAE** | **98.26** | **94.79** | **77.43** | **93.06** | **81.60** | **95.49** | **47.57** |

*表 9 的 SAR-ACD 和 SRSDD 两部分均使用 PGD-10、$\epsilon=16/255$ 生成训练样本。*

### 4.3. 混合对抗训练策略

上述实验主要研究了在训练阶段只使用一种攻击来源的对抗样本时，模型鲁棒性如何变化。实验表明，尽管 C&W 攻击效率较高，但使用 C&W 生成的样本进行对抗训练反而会损害鲁棒性。

对抗训练通过优化最坏情况下的损失，促使模型趋向更加平坦的损失极小值。然而，C&W 攻击主要优化的是**满足误分类条件的最小扰动**，与对抗训练中寻找“最坏情况样本”的目标并不完全一致。其目标函数，例如式 (5)，与对抗训练的损失函数也不同，可能导致生成的对抗样本破坏部分鲁棒性提升效果。为此，本文专门研究不同对抗样本来源及混合策略对鲁棒性的影响，并进一步考察模型是否会对特定扰动分布过拟合。

作者提出三种混合对抗训练方法：随机混合对抗训练（Randomized Mixed Adversarial Training，Rand-MAT）、最大混合对抗训练（Maximal Mixed Adversarial Training，Max-MAT）以及多扰动混合对抗训练（Multiple Mixed Adversarial Training，Multi-MAT）。

第一种策略 **Rand-MAT** 在每轮对抗训练中随机选择一种攻击方法生成样本，其优化形式为：

$$
\min_{\theta}\;\mathbb E_{(x,y)\sim\mathcal D}\left[\mathbb E_{A\sim\mathcal U\{1:K\}}\left\{\max_{\lVert r\rVert\leq\epsilon}L\bigl(\theta,x+A(\theta,x,y),y\bigr)\right\}\right].
\tag{23}
$$

其中，$A\sim\mathcal U\{1:K\}$ 表示从包含 $K$ 种攻击策略的集合中均匀随机选取攻击方法，每种方法的采样概率为 $p=1/K$。

第二种策略 **Max-MAT** 选择能够产生最大训练损失的对抗样本，其定义为：

$$
\min_\theta\;\mathbb E_{(x,y)\sim\mathcal D}\left[\max_{A\in\{1:K\}}\max_{\lVert r\rVert\leq\epsilon}L\bigl(\theta,x+A(\theta,x,y),y\bigr)\right].
\tag{24}
$$

第三种策略 **Multi-MAT** 在原始样本中同时加入多个来源的对抗扰动：

$$
\min_\theta\;\mathbb E_{(x,y)\sim\mathcal D}\left[\max_{\lVert r\rVert\leq\epsilon}L\bigl(\theta,x+\operatorname{Clip}_\epsilon\{r_1+\cdots+r_K\}\bigr)\right].
\tag{25}
$$

其中，$r_1+\cdots+r_K$ 表示来自多种攻击来源的对抗扰动的叠加。

> **译注**：式 (23)—(25) 沿用论文原式的双重最大化及 $A(\theta,x,y)$ 写法。式 (25) 在原文中未显式写出类别参数 $y$，也未在所有符号出现处精确定义 $r$ 的依赖关系。译文不擅自加入训练实现细节；复现时应以作者代码和实验协议为准。

表 10 给出不同混合训练策略在多套数据集和工作条件下的识别率。结果表明，Rand-MAT 和 Max-MAT 并未明显提高预训练模型鲁棒性。这是因为两种策略在每次更新中只从单一来源选择对抗样本，减少了引入“最坏情况”样本（例如某些 PGD 和 BIM 生成的样本）的概率。

相比之下，Multi-MAT 在多套数据集和多种条件下取得了更好的鲁棒性。作者认为，多种扰动的线性叠加可以覆盖模型更广泛的脆弱区域，与对抗训练“优化最坏情况损失”的核心目标更加一致，有助于提高对攻击变化的泛化能力。此外，在 $\epsilon=16/255$ 时，SGCIF-VAE 在不同攻击来源下性能相对稳定，说明其并未严重过拟合到某一特定对抗扰动模式。然而，面对高强度扰动，单一攻击来源的对抗训练表现仍可能随场景发生波动。采用 Multi-MAT 可以提高训练稳定性，但会显著增加计算开销。

**表 10　不同混合对抗训练策略对 SGCIF-VAE 鲁棒性的影响（准确率，%；时间为每个 epoch 的秒数）**

| 数据集/条件 | 混合策略 | 时间(s/epoch) | Clean | PGD 16 | PGD 32 | BIM 16 | BIM 32 | C&W 16 | C&W 32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MSTAR SOC | PGD | 14.35 | 97.24 | 91.67 | 84.37 | 90.97 | 83.51 | 90.52 | 68.37 |
| MSTAR SOC | BIM | 16.22 | 96.54 | 91.92 | 84.12 | 90.10 | 83.09 | 90.31 | 70.89 |
| MSTAR SOC | C&W | 15.65 | 96.66 | 90.89 | 80.08 | 88.74 | 78.80 | 89.65 | 61.53 |
| MSTAR SOC | Rand-MAT | 13.81 | 96.04 | 91.30 | 82.02 | 89.90 | 80.54 | 90.56 | 65.61 |
| MSTAR SOC | Max-MAT | 36.36 | 96.95 | 91.84 | 83.59 | 90.56 | 81.73 | 90.52 | 65.36 |
| MSTAR SOC | **Multi-MAT** | **35.46** | **96.25** | **92.54** | **86.47** | **91.84** | **84.62** | **91.71** | **78.56** |
| MSTAR EOC-1 | PGD | 6.85 | 93.22 | 84.19 | 66.55 | 84.80 | 72.11 | 81.76 | 51.26 |
| MSTAR EOC-1 | BIM | 12.14 | 93.31 | 84.88 | 72.02 | 83.75 | 73.94 | 82.45 | 55.78 |
| MSTAR EOC-1 | C&W | 6.89 | 94.18 | 82.97 | 68.46 | 82.28 | 71.68 | 79.76 | 47.70 |
| MSTAR EOC-1 | Rand-MAT | 6.47 | 94.53 | 82.62 | 64.21 | 81.23 | 68.29 | 79.76 | 48.57 |
| MSTAR EOC-1 | Max-MAT | 17.74 | 92.09 | 83.84 | 69.77 | 82.45 | 72.02 | 80.02 | 51.43 |
| MSTAR EOC-1 | **Multi-MAT** | **16.97** | **94.61** | **87.66** | **72.46** | **85.06** | **73.76** | **85.58** | **60.12** |
| SRSDD | PGD | 4.66 | 98.26 | 94.79 | 77.43 | 93.06 | 81.60 | 95.49 | 47.57 |
| SRSDD | BIM | 6.80 | 97.57 | 94.44 | 82.99 | 95.14 | 88.89 | 93.75 | 52.43 |
| SRSDD | C&W | 4.63 | 96.18 | 93.06 | 87.50 | 93.40 | 86.11 | 93.06 | 48.61 |
| SRSDD | Rand-MAT | 4.19 | 97.22 | 92.01 | 83.33 | 92.71 | 81.60 | 92.71 | 43.06 |
| SRSDD | Max-MAT | 10.79 | 97.22 | 92.36 | 82.64 | 90.63 | 84.03 | 90.63 | 45.14 |
| SRSDD | **Multi-MAT** | **10.54** | **96.88** | **94.79** | **88.89** | **93.40** | **89.93** | **95.14** | **71.18** |

---
## 4.4. 消融研究

### 4.4.1. 各组件有效性分析

SGCIF-VAE 的三个关键组件分别为：BDIB 损失、散射拓扑特征提取和 WRM。表 11 在 SOC 与 EOC 条件下进行了消融实验，所有实验均使用 ResNet-18 作为骨干，并以强度为 $16/255$ 的三种攻击进行测试。表中的 SG（Scattering-Guided）表示是否使用 ViG 提取散射特征；未选择 SG 时，使用残差特征提取器替代 ViG。未采用 WRM 时，则将重建图像直接输入骨干网络。

**表 11　SGCIF-VAE 各组件对对抗鲁棒性的贡献（准确率，%）**

| BDIB | SG | WRM | SOC Clean | SOC PGD | SOC BIM | SOC C&W | EOC-1 Clean | EOC-1 PGD | EOC-1 BIM | EOC-1 C&W | EOC-2 Clean | EOC-2 PGD | EOC-2 BIM | EOC-2 C&W |
|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | — | — | 94.43 | 87.71 | 87.34 | 71.51 | 86.53 | 63.08 | 62.55 | 40.83 | 66.74 | 46.09 | 45.45 | 28.94 |
| ✓ | — | — | 93.90 | 87.05 | 87.09 | 65.98 | 87.66 | 62.73 | 61.95 | 40.05 | 66.29 | 48.08 | 47.66 | 25.30 |
| — | ✓ | — | 29.77 | 74.56 | 74.02 | 72.16 | 46.05 | 74.20 | 72.46 | 77.41 | 35.16 | 68.90 | 69.60 | 71.28 |
| — | — | ✓ | 97.40 | 89.77 | 88.66 | 79.84 | 95.31 | 81.32 | 80.45 | 57.60 | 81.34 | 61.75 | 61.36 | 40.35 |
| ✓ | ✓ | — | 23.38 | 69.81 | 69.61 | 68.45 | 35.88 | 59.86 | 61.42 | 66.29 | 51.44 | 55.65 | 52.31 | 54.89 |
| ✓ | — | ✓ | 96.82 | 81.03 | 79.51 | 53.94 | 90.62 | 62.38 | 61.69 | 35.62 | 85.60 | 53.18 | 53.35 | 24.80 |
| — | ✓ | ✓ | 96.91 | 89.86 | 88.25 | 85.11 | 93.92 | 76.98 | 73.94 | 73.50 | 85.01 | 69.82 | 65.96 | 68.42 |
| ✓ | ✓ | ✓ | **97.24** | **91.67** | **90.76** | **91.63** | **93.22** | **84.19** | **84.80** | **81.76** | **88.54** | **74.08** | **70.72** | **74.11** |

*表 11 原图表注写的是“PDG-10”，这里保留表内原始数值；结合全文语境应注意与 PGD-10 的拼写一致性问题。*

从表 11 可见，同时采用散射引导特征（SG）和 WRM 能显著提高防御性能，尤其在 C&W 攻击下。当**单独采用 SG** 时，分类准确率却明显下降。这说明散射拓扑提取虽然能够提升某些方面的稳定性，但也会破坏原始数据的空间结构，从而降低识别性能。

最后，表 11 中相关实验说明，在 SG 与 WRM 的基础上加入 BDIB 损失，可进一步提高模型的对抗鲁棒性。这表明 BDIB 有助于 SGCIF-VAE 在训练过程中学习类别固有特征，更有效地过滤类别无关信息。

### 4.4.2. WRM 的空间恢复效果

为更加直观地展示 WRM 对图像空间结构的恢复作用，图 6 给出了 SGCIF-VAE 的重建过程。第一行展示原始图像及利用 ResNet-18 生成的 PGD-10 对抗样本；第二行展示 WRM 处理前的重建图像；第三行展示 WRM 处理后的重建图像；第四、第五行分别为干净图像与 PGD-10 对抗样本的 Grad-CAM 注意力热力图。

![图6：重建图像与Grad-CAM注意力热图](assets/21/图06_加权重建与GradCAM可视化.png)

*图 6　SGCIF-VAE 的图像重建过程。前后比较显示了散射拓扑特征提取导致的空间信息损失、WRM 恢复后的图像，以及模型对原始图像和对抗样本的注意力区域。*

可以看到，在不使用 WRM 的情况下，从散射拓扑特征恢复的图像严重缺乏空间结构信息，导致重建失败。经过 WRM 后，原有的空间结构在一定程度上得到恢复。Grad-CAM 可视化进一步表明，模型的注意力没有因对抗扰动而明显偏离目标区域。此外，重建图像过滤了大部分冗余噪声（包括对抗扰动），同时保留了与类别相关的主要信息。

除定性可视化之外，作者还在 PGD-10 攻击条件下，定量测量三种基于重建的方法在对抗样本与重建图像的最终提取特征之间的互信息，如图 7 所示。SGCIF-VAE 得到更高的特征互信息，说明其通过 WRM 进行空间恢复后，保留了更丰富的空间信息，图像特征重建也更加稳健。

![图7：三种重建方法的互信息比较](assets/21/图07_互信息对比.png)

*图 7　在 PGD-10 攻击下，APE-GAN、CD-VAE 和 SGCIF-VAE 的对抗输入与所生成图像最终特征之间的互信息比较。*

## 4.5. 参数分析

本节分析 SGCIF-VAE 训练过程中的三个参数：KL 散度权重 $\alpha$、BDIB 权重 $\beta$ 和反向互信息权重 $\lambda$。所有实验采用 ResNet-18 骨干网络，使用 BIM 进行对抗训练，并以强度为 $16/255$ 和 $32/255$ 的 C&W 攻击进行测试。

首先，作者在不同 $\alpha$ 下开展标准对抗训练，评价模型的对抗鲁棒性。图 8(a) 给出了当 $\alpha$ 在 0.02 至 0.2 之间变化时，不同扰动强度下的测试结果。一定范围内增大或减小 $\alpha$，并不会明显影响防御性能，表明 SGCIF-VAE 对 KL 散度项的权重不太敏感。

接着，将 BDIB 损失的权重 $\beta$ 从 0.2 调整至 1.4。图 8(b) 给出了不同 $\lambda$ 值下，在强度为 $32/255$ 的 C&W 攻击中的实验结果。当互信息权重 $\lambda=0.001$ 时，模型对 $\beta$ 较为敏感。随着 $\beta$ 增大，鲁棒性先得到改善，但过大的 $\beta$ 又会使其变得脆弱。当 $\lambda$ 增大至 0.1 时，模型对 $\beta$ 的敏感程度下降。考虑到更容易调节的超参数范围，作者建议将 $\lambda$ 设为 0.1。

![图8：不同超参数对防御性能的影响](assets/21/图08_超参数敏感性.png)

*图 8　采用 BIM 对抗训练时，不同参数设置下的防御性能：（a）$\alpha$；（b）$\beta$ 和 $\lambda$。*

---

## 5. 结论

本文提出用于对抗鲁棒 SAR 自动目标识别的 SGCIF-VAE，通过**特征表征**和**信息过滤**两个方面增强对抗鲁棒性。

在特征表征方面，使用鲁棒特征可以降低模型对输入变化的敏感性，从而提高防御效果。为此，作者引入散射拓扑特征提取器作为编码器，以抵抗图像重建过程中可能发生的注意力转移。随后，通过在解码器输出图像上施加加权重建机制，恢复图像的空间结构特征。

在信息过滤方面，作者提出双向信息瓶颈与类别解耦策略，以分离并过滤类别无关信息。为验证所提方法的有效性，在 MSTAR 数据集上针对不同对抗攻击与工作条件开展了大量实验。实验结果表明，SGCIF-VAE 能够有效抵御强对抗扰动，其表现优于所比较的先进防御方法。作者建立的 SAR ATR 对抗鲁棒性评测基准，也为深度神经网络在对抗环境中的实际部署提供了参考。

未来研究将进一步探索遥感领域的对抗学习，重点研究不同数据模态下的对抗防御，并通过扰动检测和规避机制实现多模态鲁棒性。

---

## 作者贡献声明（CRediT）

- **Zhunga Liu**：论文初稿撰写、项目管理、方法设计和研究调查。
- **Jialin Lyu**：论文初稿撰写、可视化、验证、软件实现和方法设计。
- **Yimin Fu**：论文审阅与编辑、研究监督、方法设计和形式化分析。

## 利益冲突声明

作者声明，不存在任何可能影响本文研究工作的已知竞争性财务利益或个人关系。

## 致谢

本研究获得国家自然科学基金项目 62425308 和 U24B20178 的支持。

## 数据可获得性声明

原文写道：**“No data was used for the research described in the article.”**（本文所述研究未使用数据。）

> **译注**：这与原文第 4 节描述使用 MSTAR、SAR-ACD 和 SRSDD 数据集开展实验存在显著不一致。这里忠实保留文末声明，不对作者作进一步推测。

---

## 参考文献（保留原论文英文书目信息）

以下沿用原文参考文献的英文作者、标题及刊会信息，以确保可以准确检索。中文正文中的引用编号与这些参考文献一一对应。

**[1]** Y. Chen, L. Zhao, G. Kuang, Method for extracting geometrical features of aircraft targets in SAR image, in: Proceedings of Progress in Electromagnetic Research Symposium, 2016, pp. 2874–2877.

**[2]** F. Dou, W. Diao, X. Sun, S. Wang, K. Fu, G. Xu, Aircraft recognition in high resolution SAR images using saliency map and scattering structure features, in: Proceedings of International Geoscience and Remote Sensing Symposium, 2016, pp. 1575–1578.

**[3]** M.S. Davis, P. Bidigare, D. Chang, Statistical modeling and ML parameter estimation of complex SAR imagery, in: Proceedings of Conference Record of the Forty-First Asilomar Conference on Signals, Systems and Computers, 2007, pp. 500–502.

**[4]** K. He, X. Zhang, S. Ren, J. Sun, Deep residual learning for image recognition, in: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2016, pp. 770–778.

**[5]** K. Simonyan, A. Zisserman, Very deep convolutional networks for large-scale image recognition, in: Proceedings of International Conference on Learning Representations, 2015, pp. 1–14.

**[6]** S. Chen, H. Wang, F. Xu, Y.-Q. Jin, Target classification using the deep convolutional networks for SAR images, IEEE Trans. Geosci. Remote Sens. 54 (8) (2016) 4806–4817.

**[7]** J. Pei, Y. Huang, W. Huo, Y. Zhang, J. Yang, T.-S. Yeo, SAR automatic target recognition based on multiview deep learning framework, IEEE Trans. Geosci. Remote Sens. 56 (4) (2018) 2196–2210.

**[8]** Q. Guo, H. Xu, F. Xu, Causal adversarial autoencoder for disentangled SAR image representation and few-shot target recognition, IEEE Trans. Geosci. Remote Sens. 61 (2023) 1–14.

**[9]** L. Huang, G. Liu, Convolutional feature aggregation network with self-supervised learning and decision fusion for sar target recognition, IEEE Trans. Instrum. Meas. (2024).

**[10]** P. Zheng, Y. Zhou, W. Wang, T. Wang, X. Li, SAR target recognition through adaptive kernel sparse representation model based on local contrast perception, Signal Process. 223 (2024) 109558.

**[11]** Y. Zhang, X. Guo, H. Ren, L. Li, Multi-view classification with semi-supervised learning for SAR target recognition, Signal Process. 183 (2021) 108030.

**[12]** I. Iqbal, G.A. Odesanmi, J. Wang, L. Liu, Comparative investigation of learning algorithms for image classification with small dataset, Appl. Artif. Intell. 35 (10) (2021) 697–716.

**[13]** I. Iqbal, G. Shahzad, N. Rafiq, G. Mustafa, J. Ma, Deep learning-based automated detection of human knee joint’s synovial fluid from magnetic resonance images with transfer learning, IET Image Process. 14 (10) (2020) 1990–1998.

**[14]** Y. Fu, Z. Liu, J. Lyu, Reason and discovery: A new paradigm for open set recognition, IEEE Trans. Pattern Anal. Mach. Intell. (2025).

**[15]** Y. Fu, Z. Liu, C. Wu, F. Wu, M. Liu, Class-incremental recognition of objects in remote sensing images with dynamic hybrid exemplar selection, IEEE Trans. Aerosp. Electron. Syst. 60 (3) (2024) 3468–3481.

**[16]** C. Xie, Z. Zhang, Y. Zhou, S. Bai, J. Wang, Z. Ren, A.L. Yuille, Improving transferability of adversarial examples with input diversity, in: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2019, pp. 2730–2739.

**[17]** Y. Long, Q. Zhang, B. Zeng, L. Gao, X. Liu, J. Zhang, J. Song, Frequency domain model augmentation for adversarial attack, in: Proceedings of the European Conference on Computer Vision, 2022, pp. 549–566.

**[18]** A. Nguyen, J. Yosinski, J. Clune, Deep neural networks are easily fooled: High confidence predictions for unrecognizable images, in: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2015, pp. 427–436.

**[19]** Y. Fu, Z. Liu, J. Lyu, Transferable adversarial attacks for remote sensing object recognition via spatial-frequency co-transformation, IEEE Trans. Geosci. Remote Sens. 62 (2024) 1–12.

**[20]** M. Li, S. Wang, Multifunctional adversarial examples: A novel mechanism for authenticatable privacy protection of images, Signal Process. 230 (2025) 109816.

**[21]** Z. Gong, W. Wang, Adversarial and clean data are not twins, in: Proceedings of the Sixth International Workshop on Exploiting Artificial Intelligence Techniques for Data Management, 2023, pp. 1–5.

**[22]** S. Zhang, F. Liu, J. Yang, Y. Yang, C. Li, B. Han, M. Tan, Detecting adversarial data by probing multiple perturbations using expected perturbation score, in: Proceedings of the International Conference on Machine Learning, 2023, pp. 41429–41451.

**[23]** G. Cohen, G. Sapiro, R. Giryes, Detecting adversarial samples using influence functions and nearest neighbors, in: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2020, pp. 14441–14450.

**[24]** I.J. Goodfellow, J. Shlens, C. Szegedy, Explaining and harnessing adversarial examples, in: Proceedings of the International Conference on Learning Representations, 2015.

**[25]** T. Miyato, S.-i. Maeda, M. Koyama, S. Ishii, Virtual adversarial training: a regularization method for supervised and semi-supervised learning, IEEE Trans. Pattern Anal. Mach. Intell. 41 (8) (2018) 1979–1993.

**[26]** H. Zhang, J. Wang, Defense against adversarial attacks using feature scattering-based adversarial training, Adv. Neural Inf. Process. Syst. 32 (2019).

**[27]** A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu, Towards deep learning models resistant to adversarial attacks, in: Proceedings of International Conference on Learning Representations, 2018.

**[28]** K. Yang, T. Zhou, X. Tian, D. Tao, et al., Class-disentanglement and applications in adversarial detection and defense, Adv. Neural Inf. Process. Syst. 34 (2021).

**[29]** P. Samangouei, M. Kabkab, R. Chellappa, Defense-GAN: Protecting classifiers against adversarial attacks using generative models, in: Proceedings of the International Conference on Learning Representations, 2018.

**[30]** F. Liao, M. Liang, Y. Dong, T. Pang, X. Hu, J. Zhu, Defense against adversarial attacks using high-level representation guided denoiser, in: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2018, pp. 1778–1787.

**[31]** X. Liu, Z. Feng, Y. Ma, S. Yang, Z. Chang, L. Jiao, D3R-Net: Denoising diffusion-based defense restore network for adversarial defense in remote sensing scene classification, IEEE Trans. Geosci. Remote Sens. 62 (2024) 1–14.

**[32]** Y. Su, G. Zhang, S. Mei, J. Lian, Y. Wang, S. Wan, Reconstruction-assisted and distance-optimized adversarial training: A defense framework for remote sensing scene classification, IEEE Trans. Geosci. Remote Sens. (2023).

**[33]** G. Cheng, X. Sun, K. Li, L. Guo, J. Han, Perturbation-seeking generative adversarial networks: A defense framework for remote sensing image scene classification, IEEE Trans. Geosci. Remote Sens. 60 (2022) 1–11.

**[34]** Y. Zan, P. Lu, F. Zhao, R. Wang, A multi-intermediate domain adversarial defense method for SAR land cover classification, in: Proceedings of IEEE International Geoscience and Remote Sensing Symposium, 2023, pp. 5289–5292.

**[35]** P. Li, X. Hu, C. Feng, X. Shi, Y. Guo, W. Feng, SAR-AD-BagNet: An interpretable model for SAR image recognition based on adversarial defense, IEEE Geosci. Remote. Sens. Lett. 20 (2023) 1–5.

**[36]** Z. Fang, T. Wang, L. Zhao, S. Zhang, B. Li, Y. Ge, Q. Li, C. Shen, Q. Wang, Zero-query adversarial attack on black-box automatic speech recognition systems, in: Proceedings of the 2024 on ACM SIGSAC Conference on Computer and Communications Security, 2024, pp. 630–644.

**[37]** B. Jin, X. Xu, Y. Zhang, Thermal coal futures trading volume predictions through the neural network, J. Model. Manag. 20 (2) (2025) 585–619.

**[38]** B. Jin, X. Xu, Y. Zhang, Peanut oil price change forecasts through the neural network, Foresight 27 (3) (2025) 595–612.

**[39]** X. Xu, Corn cash price forecasting, Am. J. Agric. Econ. 102 (4) (2020) 1297–1320.

**[40]** X. Xu, Y. Zhang, Individual time series and composite forecasting of the Chinese stock index, Mach. Learn. Appl. 5 (2021) 100035.

**[41]** A. Kurakin, I.J. Goodfellow, S. Bengio, Adversarial examples in the physical world, in: Proceedings of International Conference on Learning Representations Workshop, 2018.

**[42]** N. Carlini, D. Wagner, Towards evaluating the robustness of neural networks, in: 2017 IEEE Symposium on Security and Privacy, SP, 2017, pp. 39–57.

**[43]** H. Zhang, Y. Yu, J. Jiao, E.P. Xing, L.E. Ghaoui, M.I. Jordan, Theoretically princi- pled trade-off between robustness and accuracy, in: Proceedings of International Conference on Machine Learning, 2019.

**[44]** Y. Xu, L. Shi, C. Lin, S. Cai, W. Lin, Y. Huang, X. Ding, A contrastive-based adversarial training algorithm for HRRP target recognition, IEEE Geosci. Remote. Sens. Lett. (2023).

**[45]** G. Cheng, X. Sun, K. Li, L. Guo, J. Han, Perturbation-seeking generative adversarial networks: A defense framework for remote sensing image scene classification, IEEE Trans. Geosci. Remote Sens. 60 (2021) 1–11.

**[46]** N. Das, M. Shanbhogue, S.-T. Chen, F. Hohman, S. Li, L. Chen, M.E. Kounavis, D.H. Chau, Shield: Fast, practical defense and vaccination for deep learning using jpeg compression, in: Proceedings of International Conference on Knowledge Discovery & Data Mining, 2018, pp. 196–204.

**[47]** G. Jin, S. Shen, D. Zhang, F. Dai, Y. Zhang, APE-GAN: Adversarial perturbation elimination with gan, in: Proceedings of IEEE International Conference on Acoustics, Speech and Signal Processing, 2019, pp. 3842–3846.

**[48]** Y. Yao, Y. Gong, Y. Li, Y. Zhang, X. Lin, S. Liu, Reverse engineering of imperceptible adversarial image perturbations, in: Proceedings of International Conference on Learning Representations, 2022.

**[49]** X. Liu, Z. Feng, Y. Ma, S. Yang, Z. Chang, L. Jiao, D3R-Net: Denoising diffusion-based defense restore network for adversarial defense in remote sensing scene classification, IEEE Trans. Geosci. Remote Sens. (2024).

**[50]** B. Peng, B. Peng, J. Zhou, J. Xie, L. Liu, Scattering model guided adversarial examples for SAR target recognition: Attack and defense, IEEE Trans. Geosci. Remote Sens. 60 (2022) 1–17.

**[51]** B. Jin, X. Xu, Contemporaneous causal orderings among prices of retail properties: evidence from Chinese cities through vector error-correction modeling and directed acyclic graphs, J. Financ. Manag. Prop. Constr. (ahead-of-print) (2025).

**[52]** X. Xu, Contemporaneous and granger causality among us corn cash and futures prices, Eur. Rev. Agric. Econ. 46 (4) (2019) 663–695.

**[53]** K. Fu, F.-Z. Dou, H.-C. Li, W.-H. Diao, X. Sun, G.-L. Xu, Aircraft recognition in SAR images based on scattering structure feature and template matching, IEEE J. Sel. Top. Appl. Earth Obs. Remote. Sens. 11 (11) (2018) 4206–4217.

**[54]** Z. Pan, X. Qiu, Z. Huang, B. Lei, Airplane recognition in TerraSAR-X images via scatter cluster extraction and reweighted sparse representation, IEEE Geosci. Remote. Sens. Lett. 14 (1) (2016) 112–116.

**[55]** X. Sun, Y. Lv, Z. Wang, K. Fu, SCAN: Scattering characteristics analysis network for few-shot aircraft classification in high-resolution SAR images, IEEE Trans. Geosci. Remote Sens. 60 (2022) 1–17.

**[56]** Y. Kang, Z. Wang, H. Zuo, Y. Zhang, Z. Yang, X. Sun, K. Fu, ST-Net: Scattering topology network for aircraft classification in high-resolution SAR images, IEEE Trans. Geosci. Remote Sens. 61 (2023) 1–17.

**[57]** Z. Wen, Y. Yu, Q. Wu, Multi-modal discriminative feature learning for SAR atr: A fusion framework of phase history, scattering topology, and image, IEEE Trans. Geosci. Remote Sens. (2023).

**[58]** B. Ding, G. Wen, C. Ma, X. Yang, An efficient and robust framework for SAR target recognition by hierarchically fusing global and local features, IEEE Trans. Image Process. 27 (12) (2018) 5983–5995.

**[59]** K. Han, Y. Wang, J. Guo, Y. Tang, E. Wu, Vision GNN: An image is worth graph of nodes, in: Advances in Neural Information Processing Systems, 35, 2022, pp. 8291–8303.

**[60]** G. Li, M. Müller, A. Thabet, B. Ghanem, DeepGCNs: Can GCNs go as deep as cnns? in: Proceedings of International Conference on Computer Vision, 2019, pp. 9266–9275.

**[61]** W.-D.K. Ma, J. Lewis, W.B. Kleijn, The HSIC bottleneck: Deep learning without back-propagation, in: Proceedings of the AAAI Conference on Artificial Intelligence, vol. 34, 2020, pp. 5085–5092.

**[62]** S. Lei, D. Lu, X. Qiu, C. Ding, SRSDD-v1. 0: A high-resolution SAR rotation ship detection dataset, Remote. Sens. 13 (24) (2021) 5104.

**[63]** D.P. Kingma, Adam: A method for stochastic optimization, 2014, arXiv preprint arXiv:1412.6980.

