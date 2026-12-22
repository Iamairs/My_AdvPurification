# 23｜基于特征蒸馏的扩散式对抗净化

**Diffusion-Based Adversarial Purification With Feature Distillation**

| 项目 | 信息 |
| --- | --- |
| 作者 | Sitong Liu, Zhichao Lian（IEEE Member）, Liang Xiao（IEEE Senior Member） |
| 单位 | 南京理工大学计算机科学与工程学院、网络空间安全学院；高维信息智能感知与系统教育部重点实验室 |
| 期刊 | IEEE Transactions on Big Data, Vol. 11, No. 6, 2025 年 11/12 月，pp. 3383–3394 |
| DOI | [10.1109/TBDATA.2025.3594243](https://doi.org/10.1109/TBDATA.2025.3594243) |
| 收稿、修回、录用 | 2024-12-15；2025-05-20；2025-07-17 |
| 在线发表、当前版本 | 2025-07-31；2025-11-13 |
| 通讯作者 | Liang Xiao（xiaoliang@mail.njust.edu.cn） |
| 基金 | 江苏省前沿技术研发计划 BF2024070、BF2024071；国家自然科学基金 62471235；江苏省重点研发计划 BE2022081 |
| 推荐录用编辑 | X. Yang |

> 译稿说明：根据所上传的 12 页 PDF 按原节次逐段翻译。原图中的英文标签保留，图注译为中文；公式编号、实验表及参考文献编号保留。原文书目信息和重复授权页脚以随附 PDF 为准。译者的解释与疑点集中列在文末。

## 摘要

对抗净化是一种利用生成模型消除对抗扰动的防御策略。扩散模型凭借强大的生成能力脱颖而出，成为对抗净化方法中生成模型的新选择。如何在抵抗攻击的鲁棒性与图像内容的完整性之间保持平衡至关重要。然而，这些扩散模型通常只使用干净数据进行训练。我们通过实验发现，在对抗净化任务中，扩散模型所处理的数据分布经常受到对抗扰动的污染。要调整扩散长度，使其既能有效掩盖对抗扰动，又能保留图像的标签语义，是一项具有挑战性的工作。

本文提出一种创新的、基于蒸馏的扩散对抗净化方法，使扩散模型能够有效处理受污染的数据分布。我们设计了一种新的训练过程，将对抗扰动视为模型需要预测的扩散噪声的一部分，从而把对抗样本纳入扩散模型的训练。抵抗扰动的关键在于，使净化图像的特征表示更加接近干净图像的特征表示。为此，我们设计了一种特征蒸馏技术，使扩散模型能够学习从对抗样本中提取干净的特征表示。大量实验表明，本方法在多种自适应攻击基准下达到了先进水平。

**关键词：** 对抗净化；扩散模型；特征蒸馏；鲁棒性。

## I. 引言

神经网络在众多领域取得了卓越的性能。然而，开创性工作 [1]、[2] 已经证明，神经网络仍易受到对抗攻击。在图像处理领域，攻击者可以在干净图像上加入精心设计的扰动，操纵神经网络的预测结果。攻击者生成的图像被称为对抗图像。如图 1 所示，即使是很小的扰动，也可能使目标模型的输入越过其决策边界，产生错误的输出，偏离干净图像对应的预测。此外，这些对抗样本具有迁移性，能够对多种模型产生攻击效果 [3]。为应对这一问题，研究者提出了许多防御策略 [4]–[7]。

![图1 对抗样本存在的原因](assets/23/fig01.png)

**图 1. 对抗样本存在原因的解释。** 数据集中的蓝色和橙色标记代表两种不同类型的数据。蓝色实线表示真实分类边界，黑色虚线表示模型训练后获得的分类边界。带斜线填充的区域称为对抗区域，表示由于数据集不完备而造成模型误分类的区域。当图像被加入对抗扰动后，它可能进入这些对抗区域，从而成为对抗样本。

其中，对抗净化策略 [8]–[12] 使用生成模型消除对抗噪声。对抗净化输出的图像称为净化图像。对抗净化技术具有模型无关性和即插即用能力，在黑盒情形下表现出显著效果。然而，与对抗训练技术 [13] 相比，它的有效性往往不足，尤其是在白盒攻击条件下 [14]–[16]。对抗净化表现相对较差，常常归因于生成模型本身的局限。例如，生成对抗网络（GAN）可能存在模式崩溃问题 [17]；基于能量的模型（EBM）[18] 可能存在生成质量欠佳的问题。要提高对抗净化技术的鲁棒性，解决这些生成模型面临的挑战十分必要。

近年来，扩散模型 [19]、[20] 凭借生成高质量样本的优越能力 [21]–[24]，在图像生成领域已经表现出相对于 GAN 的明显优势 [25]、[26]。使用扩散模型的对抗净化方法也取得了令人印象深刻的性能 [21]–[24]。图 2 展示了利用扩散模型净化对抗图像的过程。扩散模型主要通过两个阶段运行：正向扩散与反向生成。在对抗净化中，该方法基于这样的思想：通过对对抗图像进行正向扩散，可以获得干净的数据分布。随后通过反向生成去除噪声，得到净化图像。扩散模型要求深度神经网络在每个时间步估计数据分布，因此形成极深的计算图。作者认为这使扩散模型具有良好的对抗鲁棒性；由于梯度消失或爆炸、巨大的显存需求以及较强的随机性，现有攻击方法难以成功实施攻击 [27]。

![图2 基于扩散的对抗净化过程](assets/23/fig02.png)

**图 2. 基于扩散模型的对抗净化过程。** 首先输入对抗图像（左侧蓝框），该图像直接送入目标模型会导致错误预测。经过正向扩散加噪，再通过反向生成去噪，产生净化图像（右侧绿框）。将净化图像输入目标模型后，模型给出正确预测。

尽管扩散对抗净化方法取得了进展，它们仍存在局限性。一个明显的缺点是必须仔细调整扩散长度 [21]。之所以如此，是因为这些扩散模型通常在干净数据上训练，因此只有在干净数据分布中才能发挥最佳性能。扩散长度十分关键，因为它决定了正向扩散过程中加入噪声的程度。为了逼近干净分布，必须加入相当数量的噪声。然而，噪声水平的提高会导致大量标签语义信息丢失，进而可能损害防御效果。我们通过实验证明了这一现象。此外，由于误差放大效应，即使是残余扰动也可能导致目标模型产生错误预测 [8]。因此，迫切需要开发能够在包含对抗扰动的数据分布上有效运行的扩散模型。这对于增强对抗攻击的总体防御能力至关重要。

本文提出一种新的对抗净化方法，称为基于特征蒸馏的扩散净化（Feature Distillation-based Diffusion Purification，FDDP），如图 3 所示。FDDP 在成对的干净图像与对抗图像上训练，使输出的净化图像在像素维度和特征维度上均接近干净图像。首先，我们将对抗扰动作为扩散噪声的一部分进行估计，使净化图像在像素层面接近干净图像。随后，我们实施特征蒸馏技术，在特征层面逼近干净图像。本方法使用两个扩散模型：在干净数据上预训练的模型作为“教师”，负责净化输入图像的模型作为“学生”。干净图像输入教师模型，对抗图像输入学生模型。特征提取网络在两个模型的反向生成过程中的每个时间步提取特征，并计算特征差异作为损失度量。我们在多种强自适应攻击情形下，将该方法与先进的对抗训练及对抗净化方法进行比较。

本文的主要贡献如下：

- 通过大量实验研究，深入分析现有扩散对抗净化技术的内在局限。提出使用成对的干净图像与对抗图像训练扩散模型的新方法，使模型能够有效处理包含对抗扰动的数据分布。
- 为增强防御有效性，引入一种在像素与特征层面施加双重约束的新型扩散净化架构。该架构将对抗扰动纳入扩散噪声过程，从而实现像素级精度；同时使用特征蒸馏满足特征级要求，保证模型能够从对抗样本中提取未受污染的特征表示。
- 综合实验评估证实，本方法相对于当前先进方法取得了优越性能，体现了其增强对抗防御机制的有效性和潜力。

## II. 背景与相关工作

本节首先概述具有代表性的对抗攻击与防御方法，随后介绍基于扩散的对抗净化方法，并指出其局限性。为了简化问题，本文仅关注图像分类任务。设 $x$ 为干净图像，$y$ 为其对应标签，$f:x\to y$ 表示目标神经网络模型。$\mathcal L(x,y)$ 为网络损失函数，$p(y\mid x)$ 为网络 $f$ 预测类别 $y$ 的概率，$y_x=\arg\max_y p(y\mid x)$ 为 $x$ 的预测类别。$x^{adv}$ 表示 $x$ 对应的对抗样本。

### A. 对抗攻击

![图3 FDDP整体框架](assets/23/fig03.png)

**图 3. FDDP 的整体框架。** 教师模型来自在干净数据上预训练的扩散模型，用于获得干净图像在反向生成过程中的特征表示。学生模型是负责图像净化的扩散模型。通过蒸馏方法，净化图像在生成过程中逐渐逼近干净图像的特征表示。（原图位于 PDF 第 3 页；对应本文第 III 节方法。）

对抗攻击方法通过精心构造对抗扰动，在干净图像基础上生成对抗样本 $x^{adv}$，使分类器 $f$ 给出错误预测 $y_{x^{adv}}$。按照目的和环境设定，可以对攻击方法进行分类，本节介绍其中的代表性方法。

对抗攻击方法构造使分类器 $f$ 误判的对抗样本 $x^{adv}$，并将其分类为 $y_{x^{adv}}$。根据攻击意图，可分为有目标攻击和无目标攻击。无目标攻击希望 $y_{x^{adv}}\ne y$；有目标攻击则指定类别 $y'$，尝试使 $y_{x^{adv}}=y'$。

在此基础上，Goodfellow 等 [1] 指出，高维模型权重的累积效应会使深度模型在高维空间中表现出更强的线性特征。他们提出快速梯度符号法（FGSM），即一种生成对抗样本的单步梯度方法：

$$
x^{adv}=x+\epsilon\operatorname{sign}(\nabla_x\mathcal L(x,y)).\tag{1}
$$

其中，$\epsilon$ 是扰动强度，$\operatorname{sign}(\cdot)$ 表示符号函数。修改 FGSM，使其最大化指定类别 $y'$ 的概率，可以得到有目标攻击版本：

$$
x^{adv}=x-\epsilon\operatorname{sign}(\nabla_x\mathcal L(x,y')).\tag{2}
$$

为了进一步增强对抗样本的攻击能力，Kurakin 等 [28] 提出基本迭代法（BIM），通过迭代调整对抗样本获得更强的攻击效果：

$$
x^{adv}_{t+1}=\operatorname{Clip}_{x,\epsilon}\{x^{adv}_t+\alpha\operatorname{sign}(\nabla_x\mathcal L(x^{adv}_t,y))\}.\tag{3}
$$

其中，$x^{adv}_t$ 表示第 $t$ 次迭代中的对抗样本，$\alpha$ 为步长，$\operatorname{Clip}$ 为截断算子。

对抗攻击还可进一步分为白盒攻击 [1]、[28] 和黑盒攻击 [15]、[29]、[30]。在白盒攻击中，攻击者完全了解模型；在黑盒攻击中，假设攻击者无法直接访问模型的具体细节。

Athalye 等 [15] 提出一种梯度近似方法，在白盒环境中有效绕过梯度混淆防御。他们将梯度混淆防御分为三类：梯度断裂、随机梯度以及梯度消失或爆炸。此外，他们提出两种不同的攻击策略：反向传播可微近似（Backward Pass Differentiable Approximation，BPDA）和变换期望（Expectation Over Transformation，EOT）。

对抗样本的一个突出特征是能够在不同模型架构和参数设置之间迁移，这促进了黑盒攻击 [31]、[32] 以及其在现实场景中的应用 [32]、[33]。

### B. 对抗攻击防御

为了减轻对抗攻击带来的安全威胁，对抗防御研究受到越来越多关注。Ilyas 等 [34] 将模型抵御对抗攻击的能力称为对抗鲁棒性。对于确保模型在现实应用中的可靠性而言，对抗鲁棒性至关重要。

对抗训练 [1]、[7] 是一种流行的模型特定防御方法，使用对抗样本重新训练模型。然而，近期研究指出，该方法需要大量计算资源，对于 ImageNet 等大型数据集可能难以扩展 [35]、[36]。过拟合 [37] 以及模型准确率与对抗鲁棒性之间的反向关系 [38] 也带来了额外挑战。

模型无关的防御方法侧重于对输入进行预处理，以消除对抗扰动 [12]。早期方法如随机填充 [39] 和 JPEG 压缩 [40] 对基本攻击表现出一定效果，但难以应对更复杂的攻击技术。后续策略逐步发展为旨在恢复图像完整性的去噪和重建技术。其中有代表性的工作包括去噪自编码器 [41]、高级表示引导去噪器（HGD）[8]，以及图像压缩 [42] 和 MagNet [43] 等创新方法。后者结合检测与重整机制，应对对抗输入并维持干净输入上的准确率。尽管这些模型无关方法具有灵活性，但在有效抵御高级对抗攻击方面依然面临重大挑战。

### C. 基于扩散的对抗净化

对抗净化方法 [8]、[41] 在图像输入目标模型前使用生成模型进行净化。近年来，扩散模型在图像生成领域取得了重大成功 [25]、[44]–[46]，并越来越多地应用于对抗净化 [21]–[24]。在这一背景下，我们特别关注两种扩散模型：去噪扩散概率模型（DDPM）[19] 和基于分数的扩散模型 [20]。二者均在基于扩散的对抗净化方法中发挥重要作用。

记未知的图像数据分布为 $p(x)$，每幅图像 $x\in\mathbb R^d$ 从中采样。扩散模型将 $p(x)$ 逐步扩散至随机分布。以时间步 $t$ 为索引、扩散长度为 $t^*$ 的正向扩散过程记为 $\{x_t\}_{t\in[0,t^*]}$。DDPM 根据离散时间变量 $t$ 构建如下离散马尔可夫链：

$$
p(x_t\mid x_{t-1})=\mathcal N(x_t;\sqrt{1-\beta_t}x_{t-1},\beta_t I).\tag{4}
$$

其中，$\beta_t$ 是一系列正的噪声尺度，$0<\beta_1,\beta_2,\ldots,\beta_{t^*}<1$。得到预测序列 $\{\hat x_t\}_{t\in[0,t^*]}$ 的反向生成过程可描述为：

$$
\hat x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\left(\hat x_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(\hat x_t,t)\right)+\sigma_t z.\tag{5}
$$

其中，$z\sim\mathcal N(0,I)$，$\alpha_t=1-\beta_t$，$\bar\alpha_t=\prod_{s=0}^t\alpha_s$，$\sigma_t=\sqrt{\beta_t(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)}$。$\epsilon_\theta$ 是由参数 $\theta$ 表示的模型预测的近似噪声，使用密度梯度损失 $\mathcal L_d$ 训练：

$$
\mathcal L_d=\mathbb E_{t,\epsilon}\left[\tau_t\left\|\epsilon-\epsilon_\theta(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,t)\right\|_2^2\right].\tag{6}
$$

其中，$\tau_t=\beta_t^2/[2\sigma_t^2\alpha_t(1-\bar\alpha_t)]$，且 $\epsilon\sim\mathcal N(0,I)$。

基于分数的扩散模型 [20] 使用连续时间变量 $t\in[0,1]$ 的随机微分方程（SDE）定义正向扩散过程：

$$
dx=f(x,t)dt+g(t)d\omega.\tag{7}
$$

其中，$f:\mathbb R^d\times\mathbb R\to\mathbb R^d$ 是漂移系数，$g:\mathbb R\to\mathbb R$ 是扩散系数，$\omega\in\mathbb R^d$ 是标准维纳过程。反向生成过程使用反向时间 SDE 实现：

$$
d\hat x=[f(\hat x,t)-g(t)^2\nabla_{\hat x}\log p_t(\hat x)]dt+g(t)d\bar\omega.\tag{8}
$$

其中，$\nabla_{\hat x}\log p_t(\hat x)$ 是与时间相关的分数函数，使用参数化为 $\theta$ 的神经网络 $s_\theta$ 进行估计。分数匹配损失 $\mathcal L_s$ 表达为：

$$
\mathcal L_s=\mathbb E_t\left[\lambda(t)\mathbb E_{x_t\mid x_0}\left\|s_\theta(x_t,t)-\nabla_{x_t}\log p(x_t\mid x_0)\right\|_2^2\right].\tag{9}
$$

其中，$\lambda$ 为权重系数。

使用具有强大生成能力的扩散模型净化输入图像，已表现出很好的防御性能。然而，也出现了一些问题。Lee 和 Kim [47] 系统分析了现有扩散净化方法的评估缺陷，指出传统白盒攻击（如 PGD）可能低估防御性能（原文如此表述），并提出了更严格的评估方法。针对 DiffPure 的局限，Li 等 [48] 提出通过反向扩散桥直接建模对抗样本到干净样本的映射。Liu 等 [49] 揭示了随机性在扩散净化中的作用，并引入对抗去噪扩散训练（ADDT），增强模型净化扰动的能力。

上述研究中使用的扩散模型依赖于干净数据分布，需要相当长的扩散长度以掩盖对抗扰动。然而，更长的扩散长度往往会造成图像标签语义更多地丢失。因此，研究人员经常需要调整扩散长度，以满足不同的防御需求。这凸显了设计能够有效处理受污染数据分布的扩散模型的必要性。

## III. 方法

本节介绍一种新的、基于特征蒸馏的扩散对抗净化方法 FDDP，如图 3 所示。首先，在第 III-A 节中，我们利用 DDPM 和 VP-SDE 阐明基于扩散的对抗净化的两阶段过程。第 III-B 节展示如何将对抗扰动视为扩散噪声的一部分，训练能够在像素层面消除对抗扰动的扩散模型。第 III-C 节指出现有方法的问题，并通过实验证明扩散模型在包含和不包含对抗扰动的两种数据分布上的行为差异，给出对这种差异的定性描述。最后，第 III-D 节提出一种高效的蒸馏方法，施加特征级对齐约束，引导模型从干净数据分布中学习。

总体而言，我们提出的 FDDP 提供了一个完整的框架，使扩散模型在受污染的数据分布上具有鲁棒性与有效性。扩散模型与特征蒸馏的结合，使该技术成为抵御对抗攻击的有力工具。

### A. 两阶段扩散

给定干净图像 $x$ 的对抗样本 $x^{adv}$ 和目标模型 $T$，对抗样本使目标模型产生错误预测，即 $T(x^{adv})\ne T(x)$。对抗净化通过生成模型 $P$ 去除对抗扰动来防御对抗攻击，即 $T(P(x^{adv}))=T(x)$。

在时间步 $t=0$，使用式 (4) 以及一系列固定值 $\{\beta_1,\beta_2,\ldots,\beta_{t^*}\}$，将样本扩散到 $t=t^*$：

$$
\begin{aligned}
x^{adv}_t&=\sqrt{\alpha_t}x^{adv}_{t-1}+\sqrt{1-\alpha_t}\epsilon_{t-1}\\
&=\sqrt{\alpha_t\alpha_{t-1}}x^{adv}_{t-2}+\sqrt{1-\alpha_t\alpha_{t-1}}\bar\epsilon_{t-2}\\
&=\cdots\\
&=\sqrt{\bar\alpha_t}x^{adv}_0+\sqrt{1-\bar\alpha_t}\epsilon.
\end{aligned}\tag{10}
$$

其中，$x^{adv}_0=x^{adv}$，$\alpha_t=1-\beta_t$，$\bar\alpha_t=\prod_{i=1}^t\alpha_i$，$\epsilon$ 表示从标准分布 $\mathcal N(0,I)$ 采样的随机变量。根据独立高斯分布的可加性和式 (10)，$x^{adv}_{t^*}$ 满足：

$$
p(x^{adv}_{t^*}\mid x^{adv}_0)=\mathcal N(x^{adv}_{t^*};\sqrt{\bar\alpha_t}x^{adv}_0,(1-\bar\alpha_t)I).\tag{11}
$$

当 $t^*\to\infty$ 时，该条件分布趋向于均值为 0、方差为 1 的标准正态分布。

定义 $s\in[0,1]$，$\Delta s=1/t^*$。代入式 (10)，得到：

$$
\begin{aligned}
x^{adv}_{s+\Delta s}&=\sqrt{1-\beta_{s+\Delta s}\Delta s}x^{adv}_s+\sqrt{\beta_{s+\Delta s}\Delta s}\epsilon_s\\
&\approx x^{adv}_s-\frac12\beta_{s+\Delta s}\Delta s\,x^{adv}_s+\sqrt{\beta_{s+\Delta s}\Delta s}\epsilon_s\\
&\approx x^{adv}_s-\frac12\beta_s\Delta s\,x^{adv}_s+\sqrt{\beta_s\Delta s}\epsilon_s.
\end{aligned}\tag{12}
$$

当 $\Delta s\ll 1$ 时，式 (12) 收敛为下列随机微分方程：

$$
dx^{adv}=-\frac12\beta_t x^{adv}dt+\sqrt{\beta_t}d\omega.\tag{13}
$$

其中，$\omega$ 表示标准维纳过程。我们分别以式 (11) 与式 (13) 得到 DDPM 和 VP-SDE 正向过程后的样本分布。

在扩散模型的反向过程中，目标是将带噪图像 $x^{adv}_{t^*}$ 恢复为原始图像 $x$。通过式 (5) 和式 (8)，将反向生成的净化图像记为 $x'=\hat x^{adv}_0$。扩散模型旨在消除对抗扰动以保护目标模型 $T$，即 $T(x')=T(x)$。我们通过从 $p(x^{adv}_{t-1}\mid x^{adv}_t)$ 采样来重建净化图像。

然而，无法简单地推断该过程的分布，因此使用深度学习模型预测近似分布 $p_\theta$：

$$
p_\theta(x^{adv}_{t-1}\mid x^{adv}_t)=\mathcal N(x^{adv}_{t-1};\mu_\theta(x^{adv}_t,t),\Sigma_\theta(x^{adv}_t,t)).\tag{14}
$$

其中，$\mu_\theta$ 为可训练的深度模型。根据条件概率公式和式 (14)，可以使用深度模型 $\mu_\theta$ 预测如下近似分布：

$$
p_\theta(x^{adv}_{0:t^*})=p(x^{adv}_{t^*})\prod_{t=1}^{t^*}p_\theta(x^{adv}_{t-1}\mid x^{adv}_t).\tag{15}
$$

为简化模型，条件概率的方差直接取固定值 $\beta_t$。已知 $x^{adv}_0$，根据贝叶斯公式得到：

$$
p(x^{adv}_{t-1}\mid x^{adv}_t,x^{adv}_0)=\frac{p(x^{adv}_{t-1}\mid x^{adv}_0)p(x^{adv}_t\mid x^{adv}_{t-1},x^{adv}_0)}{p(x^{adv}_t\mid x^{adv}_0)}.\tag{16}
$$

推导式 (16)，得到后验条件高斯分布：

$$
p(x^{adv}_{t-1}\mid x^{adv}_t,x^{adv}_0)=\mathcal N(x^{adv}_{t-1};\tilde\mu_t(x^{adv}_t,x^{adv}_0),\tilde\beta_t I).\tag{17}
$$

其中，$\tilde\mu_t=\frac1{\sqrt{\alpha_t}}(x^{adv}_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\epsilon_t)$，$\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\cdot\beta_t$。

因此，给定 $x^{adv}_0$，后验条件高斯分布的均值与超参数、$x^{adv}_t$ 和 $\epsilon_t$ 有关，而方差仅与超参数有关（原文将 mean 重复写了两次）。类似地，利用贝叶斯公式和泰勒展开，可推导反向扩散过程的随机微分方程：

$$
\begin{aligned}
dx^{adv}=&[f(x^{adv},t)-g(t)^2\nabla_{x^{adv}}\log p_t(x^{adv})]dt\\
&+g(t)d\bar\omega.
\end{aligned}\tag{18}
$$

其中，$f(x^{adv},t)=-\frac12\beta_t x^{adv}$ 表示漂移系数，$g(t)=\sqrt{\beta_t}$ 表示扩散系数，$\bar\omega$ 为标准反向维纳过程。

我们分别通过式 (17) 和式 (18) 得到了 DDPM 和 VP-SDE 反向过程中采样的样本分布，并可以从高斯噪声中恢复原始图像分布。

### B. 扩散净化

下面讨论如何将对抗样本加入扩散模型的训练。将对抗样本纳入训练的一个直接方法是同时预测扩散噪声和对抗扰动。令 $x^{adv}=x+\eta$，其中 $\eta$ 代表对抗扰动且 $\|\eta\|\ll\|x\|$。在时间步 $t=0$ 时，$x_0=x$。将这一表达式代入式 (10)，得到：

$$
x^{adv}_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\left(\epsilon+\sqrt{\bar\alpha_t/(1-\bar\alpha_t)}\eta\right).\tag{19}
$$

当 $t^*\to\infty$ 时，$\sqrt{\bar\alpha_{t^*}/(1-\bar\alpha_{t^*})}\ll1$。因此，作者将 $\epsilon'=\epsilon+\sqrt{\bar\alpha_t/(1-\bar\alpha_t)}\eta$ 视作从标准分布 $\mathcal N(0,I)$ 采样的随机变量。由式 (19)，得到 $x^{adv}_t$ 满足如下分布：

$$
p(x^{adv}_{t^*}\mid x_0)=\mathcal N(x^{adv}_{t^*};\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I).\tag{20}
$$

代入式 (6)，可以推导损失 $\mathcal L_d$：

$$
\mathcal L_d=\mathbb E_{t,\epsilon'}\left[\tau_t\|\epsilon'-\epsilon_\theta(x^{adv}_t,t)\|_2^2\right].\tag{21}
$$

类似地，可得到式 (9) 中的分数匹配损失 $\mathcal L_s$：

$$
\begin{aligned}
\mathcal L_s=\mathbb E_t\big[\lambda(t)\mathbb E_{x^{adv}_t\mid x_0}\big\|&s_\theta(x^{adv}_t,t)\\
&-\nabla_{x^{adv}_t}\log p(x^{adv}_t\mid x_0)\big\|_2^2\big].
\end{aligned}\tag{22}
$$

为简化符号，将图像 $x_0$ 正向扩散到 $x_t$ 记为 $x_t=\operatorname{forward}(x_0,t)$；将 $x_t$ 通过模型 $\epsilon$ 反向生成 $\hat x_{t-1}$ 记为 $\hat x_{t-1}=\operatorname{reverse}(x_t,\epsilon,t)$；将 $\mathcal L_d$ 和 $\mathcal L_s$ 统一记作 $\mathcal L_{dm}$。

### C. 扩散后的分布

以往在干净数据上训练扩散模型的方法 [21]、[24] 需要仔细选择扩散长度 $t^*$。正向扩散必须在保留图像标签语义的同时，有效掩盖对抗扰动。在图 4 中，我们通过实验直观展示不同强度的随机噪声对图像的影响。图像来自 CIFAR-10 数据集，使用 WideResNet-28-10 架构全连接层前一层的输出作为图像特征。带噪图像与原始图像特征之间的余弦相似度，直接关联于带噪图像中标签语义信息的保留程度。噪声强度范围为 0 到 1，其中 0 代表不加噪，1 代表图像完全由噪声替代。

![图4 随机噪声强度对特征相似度的影响](assets/23/fig04.png)

**图 4. 随机噪声强度对图像特征相似度的影响。** 横轴表示加入图像的噪声强度，纵轴表示图像对特征间的平均余弦相似度。

“sem” 曲线跟踪干净图像加噪前后的特征余弦相似度，显示随着噪声增加，特征相似度迅速下降。特别是当噪声强度为 0.28 时，其相似度接近干净图像与完全由噪声组成的图像之间的相似度，表明对于特征提取网络而言，图像标签语义几乎完全丢失。

“diff” 曲线表示扩散模型对加噪后的图像进行重建所得图像与未加噪原始干净图像之间的特征相似度。曲线表明，特征相似度与噪声强度大致呈反向关系，即噪声强度越高，特征相似度越低。当噪声强度达到 0.6 时，重建图像的标签语义几乎丢失，这凸显了在对抗去污染任务中精确调整扩散长度的必要性。

“adv” 曲线表示加噪对抗图像与未加噪干净图像之间的特征余弦相似度。对抗攻击采用 AutoAttack 方法。曲线初始相似度极低，突出了对抗图像与干净图像特征之间的显著差异。随着噪声强度提高，相似度逐渐增加，表明加入的噪声有助于掩盖对抗扰动。然而，随着噪声进一步增加，标签语义逐渐退化，相似度上升的速率放缓。相似度在噪声强度 0.06 时达到峰值，随后降低，最终接近干净图像与纯噪声之间的相似度。值得注意的是，在相同噪声强度下，“adv” 曲线的相似度始终低于 “sem” 曲线，说明仍存在残余对抗扰动的影响。

“forward” 曲线模拟正向扩散过程，显示干净图像和对抗图像同时受到噪声影响时的特征余弦相似度。这条曲线表明，标签语义丢失与对抗扰动抑制的共同作用使特征相似度快速上升。当噪声强度为 0.12 时，得到的特征相似度接近纯噪声与纯噪声之间的相似度。

总结实验结果，我们观察到加噪能够有效抑制对抗扰动，正向扩散过程缩小对抗图像与干净图像之间的差异，验证了扩散模型在对抗净化任务中的有效性。然而，增加噪声水平也会降低标签语义信息，并削弱扩散模型的重建能力，凸显了现有方法的局限。最优扩散长度并非总是存在，扩散模型不可避免地会在受到残余对抗扰动污染的数据分布上工作。

因此，为使扩散模型能够处理受到对抗扰动污染的数据分布，本方法在成对的干净图像与对抗图像上训练，通过像素级噪声预测和特征蒸馏的双重约束，将净化特征与干净数据对齐，从而缓解这一问题。

### D. 特征蒸馏

然而，仅在像素层面预测扰动不足以解决问题，因为没有扩散模型能够预测所有扰动。少量残余扰动会在目标模型的高层中被放大（即“误差放大效应”），从而导致错误预测 [8]。为解决这一问题，我们设计了特征蒸馏方法，确保净化图像与干净图像特征的一致性。

如图 3 所示，将用于对抗净化的扩散模型称为“学生模型”，其噪声预测模型记为 $\epsilon^{stu}_\theta$。“教师模型”是在干净数据上预训练的扩散模型，其噪声预测模型记为 $\epsilon^{tr}$。我们用教师模型对干净图像 $x$ 重复上述过程，生成扩散图像 $x_{t^*}$ 及一系列生成图像 $\{\hat x_t\}_{t\in[0,t^*]}$。

使用特征提取网络 $F$，在相同时间步 $t$ 提取两个生成图像 $\hat x^{adv}_t$ 和 $\hat x_t$ 的特征。为尽量减少冗余信息，使用白化（whitening）操作 [50] 对教师模型的输出特征图进行归一化。记：

$$
\Delta_t=h(F(\hat x^{adv}_t))-\operatorname{whiten}(F(\hat x_t)).\tag{23}
$$

其中，白化操作是一个不带缩放与偏置的非参数层归一化算子，$h$ 为 $1\times1$ 卷积层。使用 Smooth L1 损失量化学生与教师特征图之间的差异：

$$
\ell_1(\Delta_t)=\begin{cases}
\frac12(\Delta_t)^2/\gamma,& |\Delta_t|\le\gamma,\\
|\Delta_t|-\frac12\gamma,&\text{其他情况}.
\end{cases}\tag{24}
$$

其中，$\gamma$ 默认设置为 2.0。特征蒸馏损失 $\mathcal L_{dist}$ 可表示为：

$$
\mathcal L_{dist}=\mathbb E_t(\ell_1(\Delta_t)).\tag{25}
$$

本文算法的总体损失函数表示为：

$$
\mathcal L_{FDDP}=\mathcal L_{dm}+\mathcal L_{dist}.\tag{26}
$$

训练过程如算法 1 所示，采样过程如算法 2 所示。

#### 算法 1：训练阶段

**输入：** 干净图像 $x$，对抗扰动 $\eta$，参数为 $\theta$ 的学生模型 $\epsilon^{stu}_\theta$，教师模型 $\epsilon^{tr}$，扩散长度 $t^*$，特征提取网络 $F$。

| 步骤 | 操作 |
| --- | --- |
| 1 | 重复执行以下步骤 |
| 2 | $t\sim\operatorname{Uniform}(\{1,\ldots,t^*\})$ |
| 3 | $x^{adv}_t=\operatorname{forward}(x+\eta,t)$ |
| 4 | 使用式 (21) 或式 (22) 计算 $\mathcal L_{dm}$ |
| 5 | $x_t=\operatorname{forward}(x,t)$ |
| 6 | $\hat x_{t-1}=\operatorname{reverse}(x_t,\epsilon^{tr},t)$ |
| 7 | $\hat x^{adv}_{t-1}=\operatorname{reverse}(x^{adv}_t,\epsilon^{stu}_\theta,t)$ |
| 8 | 使用式 (25) 计算 $\mathcal L_{dist}$ |
| 9 | 对 $\nabla_\theta(\mathcal L_{dm}+\mathcal L_{dist})$ 执行梯度下降更新 |
| 10 | 直至收敛 |

#### 算法 2：采样阶段

**输入：** 对抗图像 $x^{adv}$，学生模型 $\epsilon^{stu}$，扩散长度 $t^*$。

**输出：** 净化图像 $\hat x_0$。

| 步骤 | 操作 |
| --- | --- |
| 1 | $\hat x_{t^*}=\operatorname{forward}(x^{adv},t^*)$ |
| 2 | 对 $t=t^*,t^*-1,\ldots,1$ 循环执行 |
| 3 | $\hat x_{t-1}=\operatorname{reverse}(\hat x_t,\epsilon^{stu},t)$ |
| 4 | 结束循环 |

## IV. 实验

### A. 实验设置

**数据集与网络架构。** 我们使用 CIFAR-10 [51]，即对抗攻击与净化任务中最常用的数据集，作为所提出方法的性能基准。目标模型架构选择 WideResNet [52]，该架构在处理复杂图像分类任务时具有良好的鲁棒性和效率。

对于扩散模型，我们使用 VP-SDE [20]，它以对连续数据进行基于分数的生成建模的能力而著称。选择该模型是因为它近期在生成高保真图像方面取得成功，并且具有适应对抗场景的潜力。

为准备训练所需的对抗样本，我们在 WideResNet-28-10 模型上实施投影梯度下降（PGD）对抗攻击 [4]。PGD 是一种强大且被广泛使用的对抗训练方法，因为它能够构造具有挑战性的对抗样本，从而帮助增强神经网络的鲁棒性。在本实验中，我们将 PGD 配置为 20 次迭代，步长为 $2/255$，扰动预算为 $8/255$，旨在平衡对抗样本的强度与训练过程的可行性。

特征提取使用 VGG16 网络 [53]。选择 VGG16 有几个原因：它已被证明能够有效提取多种应用中感知质量评价所需的深层特征 [8]；其卷积结构具有良好的通用性，与许多当代 CNN 设计一致；其网络深度对于全面捕捉图像数据的各类特征至关重要 [54]。这些特点使 VGG16 成为对抗净化中进行细致而有效的特征分析的优秀工具。

教师模型已经在干净数据上预训练，并在训练期间保持冻结，因此避免了额外的梯度计算。训练阶段的设计与标准对抗净化及对抗训练类似，因此 FDDP 增加的计算成本很小。

**评估指标。** 我们主要采用两种广泛使用的性能评估指标：标准准确率与鲁棒准确率。标准准确率评估防御方法应用于干净数据集时的有效性；鲁棒准确率用于衡量防御方法在对抗攻击条件下的性能。由于目标网络是在 CIFAR-10 上进行图像分类的分类器，我们使用 Top-1 分类准确率作为评估指标。

我们通过强自适应攻击评估防御方法的对抗鲁棒性，包括 AutoAttack [13] 和 BPDA+EOT [15]、[16]、[55]。这些攻击以能够突破混淆梯度或依赖表面鲁棒性的防御而著称，因此能够严格检验防御模型抵御复杂对抗策略的真实能力。

### B. 与先进方法的比较

我们分别在 AutoAttack $\ell_\infty$ 和 $\ell_2$ 攻击下，将本方法与先进防御方法进行比较。其中，DiffPure 代表使用仅在干净数据上训练的模型的扩散对抗净化方法，其他方法主要采用对抗训练。

考察 AutoAttack $\ell_\infty$ 下的鲁棒性能，如表 I 所示，本方法在两个目标模型上的鲁棒准确率均优于其他方法。在 WideResNet-28-10 上，本方法取得最高的标准准确率；在 WideResNet-70-16 上，本方法的准确率优于不使用额外数据的方法。

#### 表 I. CIFAR-10 上针对 AutoAttack $\ell_\infty$（$\epsilon=8/255$）的标准准确率和鲁棒准确率（%）

**(a) WideResNet-28-10**

| 方法 | 标准准确率 | 鲁棒准确率 |
| --- | ---: | ---: |
| GAIR [56] | 89.36 | 59.96 |
| Gowal [6] | 89.48 | 62.70 |
| AWP [57] | 85.36 | 59.18 |
| Rebuffi [58] | 87.33 | 61.72 |
| Gowal [59] | 87.50 | 65.24 |
| Pang [60] | 88.61 | 61.04 |
| DiffPure [21] | 89.02 | 70.64 |
| Wang [61] | 92.44 | 67.31 |
| 本方法 | **92.55** | **73.55** |

**(b) WideResNet-70-16**

| 方法 | 标准准确率 | 鲁棒准确率 |
| --- | ---: | ---: |
| Gowal [6] | 85.29 | 59.57 |
| Rebuffi [58] | 88.54 | 64.46 |
| Gowal [59] | 88.74 | 66.60 |
| Pang [60] | 89.01 | 63.35 |
| DiffPure [21] | 90.07 | 71.29 |
| Wang [61] | **93.25** | 70.69 |
| 本方法 | 92.83 | **73.82** |

#### 表 II. CIFAR-10 上针对 AutoAttack $\ell_2$（$\epsilon=0.5$）的标准准确率和鲁棒准确率（%）

**(a) WideResNet-28-10**

| 方法 | 标准准确率 | 鲁棒准确率 |
| --- | ---: | ---: |
| RATIO [62] | 92.23 | 77.93 |
| PORT [63] | 90.31 | 75.39 |
| Rebuffi [58] | 91.79 | 78.32 |
| DiffPure [21] | 91.03 | 78.58 |
| 本方法 | **92.25** | **80.30** |

**(b) WideResNet-70-16**

| 方法 | 标准准确率 | 鲁棒准确率 |
| --- | ---: | ---: |
| Gowal [6] | 90.90 | 74.03 |
| Rebuffi [58] | 92.41 | 80.42 |
| DiffPure [21] | 92.68 | 80.60 |
| 本方法 | **92.83** | **81.66** |

表 II 详细列出了 AutoAttack $\ell_2$ 下的鲁棒性能。与不使用额外数据的方法相比，本方法取得了最高鲁棒准确率，并且在 WideResNet-70-16 上仅略逊于使用额外数据的 Rebuffi [58]（原文如此表述；与表 II(b) 数值不一致，见译注）。这些结果证实了本方法抵御 CIFAR-10 上不同范数自适应攻击的有效性，尤其凸显了在不使用额外数据的情况下本方法的鲁棒性。

这些结果证实了本方法在 CIFAR-10 上抵御不同范数自适应攻击的有效性，表明其无需额外数据即可提供鲁棒的防御能力。这一性能凸显了本方法在实际应用中的潜力，因为适应性与效率在这些应用中至关重要。

### C. 净化方法在自适应攻击下的鲁棒准确率

大多数对抗净化方法采用随机性或循环采样，因此需要将反向传播可微近似（BPDA）与变换期望（EOT）结合使用，才能准确评估其鲁棒性能，这一点由 Athalye 等 [15] 指出。表 III 给出了各方法在 WideResNet-28-10 模型上抵御 BPDA+EOT 的鲁棒性能。本方法优于现有策略，取得了最高的标准准确率和鲁棒准确率。具体而言，本方法的标准准确率达到 91.25%，鲁棒准确率达到 84.21%，优于表中其他方法。例如，DiffPure 取得了显著的鲁棒性，其标准准确率为 89.02%，鲁棒准确率为 81.40%。尽管这些结果已经很强，本方法仍表现出更加优越的性能，通过提高鲁棒性与准确率，为对抗净化建立新的基准。这强调了本方法处理复杂对抗攻击的有效性，进一步体现其先进水平。

#### 表 III. CIFAR-10 上针对 BPDA+EOT $\ell_\infty$（$\epsilon=8/255$）的标准准确率和鲁棒准确率（%）

| 方法 | 架构 | 标准准确率 | 鲁棒准确率 |
| --- | --- | ---: | ---: |
| Hill [55] | EBM+LD | 84.12 | 54.90 |
| Yoon [10] | DSM+LD | 86.14 | 70.01 |
| DiffPure [21] | VP-SDE | 89.02 | 81.40 |
| 本方法 | VP-SDE | **91.25** | **84.21** |

### D. 基于扩散的净化方法的可靠评估

Lee 和 Kim [47] 证明，基于扩散的对抗净化方法的鲁棒性评估面临显著挑战。具体而言，扩散模型的反向生成过程涉及极深的计算图，使完整梯度反向传播需要难以承受的显存开销。为确保可靠的鲁棒性评估，我们遵循 Lee 和 Kim [47]，采用 PGD20+EOT10 攻击框架，将 20 步投影梯度下降与 10 次采样的变换期望相结合，以应对随机防御。表 IV 比较了不同扩散净化方法在 WideResNet-70-16 上的鲁棒性能。DiffPure [21] 和 ADBM [48] 的结果严格使用官方实现及超参数复现；ADDT [49] 的结果直接引用原论文。本方法取得最高的鲁棒准确率以及优秀的标准准确率，表明其有效性。与 DiffPure 相比，标准准确率略低源于根本性的架构差异：DiffPure 专门在未受污染的分布上训练，优先保证像素层面的重建保真度。

#### 表 IV. CIFAR-10 上针对可靠评估攻击 PGD20+EOT10 $\ell_\infty$（$\epsilon=8/255$）的标准准确率和鲁棒准确率（%）

| 方法 | 架构 | 标准准确率 | 鲁棒准确率 |
| --- | --- | ---: | ---: |
| DiffPure [21] | VP-SDE | **92.5** | 43.40 |
| ADAM [48]（原表拼写） | VP-SDE | 91.24 | 47.83 |
| ADDT [49] | VP-SDE | 87.84 | 52.54 |
| 本方法 | VP-SDE | 91.45 | **54.23** |

### E. 对抗扰动对特征图的影响

对抗扰动通常难以被人眼察觉，但将其施加于干净图像后，却能够显著改变目标模型的中间特征图。随着这些扰动沿网络的各层传播，它们往往会被放大，最终导致模型产生错误预测。为了直观展示对抗净化模型的防御有效性，我们比较了干净图像、对抗样本以及净化图像在目标模型中的特征图。

![图5 GradCAM类别激活图](assets/23/fig05.png)

**图 5. WideResNet-28-10 上干净图像、对抗样本和净化图像的 GradCAM 类别激活图。** 第一行展示干净图像，其余各行为类别激活图。依次是干净图像、对抗图像、使用在干净数据上训练的扩散模型处理后的净化图像，以及使用本方法训练的扩散模型处理后的净化图像。

如图 5 所示，我们使用 GradCAM [64] 可视化图像在 WideResNet-28-10 模型上的类别激活图。第一行为干净图像。从第二行开始，依次展示干净图像、对抗图像、在干净数据上训练的扩散模型所净化的图像以及使用本方法训练的扩散模型所净化的图像的类别激活图。对抗样本通过 AutoAttack 方法生成。类别激活图中红色区域表示模型关注的区域。可视化结果清楚表明，干净图像中的关注区域与实际图像目标直接相关。相比之下，在对抗样本中，关注区域与目标之间缺乏明确的相关性。对抗扰动消除了模型的关注区域，导致错误预测。经过本方法净化的图像，其类别激活图与原始干净图像非常相似，表明原有特征关注区域得到了有效恢复。

### F. 消融实验

**扩散长度 $t^*$ 的影响。** 如图 6 所示，我们评估了扩散长度对本方法标准准确率与鲁棒准确率的影响。研究发现，标准准确率往往随着扩散长度增加而降低，我们将其归因于更充分的扩散造成图像标签语义逐渐丢失。最初，当 $t^*=0.05$ 时，扩散过程引入的扰动不足以有效掩盖对抗扰动，导致鲁棒准确率较低。鲁棒准确率随后提高，在 $t^*=0.1$ 时达到峰值。当 $t^*\ge0.1$ 时，扩散扰动的幅度已经足够。超过该点之后，鲁棒准确率开始下降，与标准准确率的下降趋势相同。这表明，适当程度的扩散能够增强模型抵御对抗攻击的鲁棒性，但过度扩散会损害模型维持准确率及有效区分类别的能力，凸显了扩散过程中必须维持的关键平衡。

![图6 扩散长度对准确率的影响](assets/23/fig06.png)

**图 6. 本方法的扩散长度对标准准确率及 CIFAR-10 上针对 AutoAttack $\ell_\infty$（$\epsilon=8/255$）的鲁棒准确率的影响。**

**各模块的影响。** 我们评估本方法三个关键模块的影响：$\mathcal L_{dm}$、$\mathcal L_{dist}$ 和 Whiten（白化）操作。各模块对 WideResNet-28-10 鲁棒性能的影响详见表 V。我们系统分析每个模块的贡献，以确定它们对 CIFAR-10 上 AutoAttack $\ell_\infty$、$\epsilon=8/255$ 条件下的标准准确率和鲁棒准确率的影响。

#### 表 V. 各模块对 CIFAR-10 上针对 AutoAttack $\ell_\infty$（$\epsilon=8/255$）的标准准确率和鲁棒准确率的影响（%）

| $\mathcal L_{dm}$ | $\mathcal L_{dist}$ | Whiten | 标准准确率 | 鲁棒准确率 |
| :---: | :---: | :---: | ---: | ---: |
| ✓ | — | — | 88.64 | 53.67 |
| ✓ | ✓ | — | 86.42 | 71.03 |
| ✓ | ✓ | ✓ | **92.25** | **73.55** |

单独使用 $\mathcal L_{dm}$ 得到了较高的标准准确率，但鲁棒准确率相对较低。这表明，虽然像素级损失能够有效维持模型的一般性能，但不足以鲁棒地抵御对抗攻击。这凸显了仅依赖像素级准确性来确保对抗鲁棒性的局限。

加入特征蒸馏损失 $\mathcal L_{dist}$ 后，鲁棒准确率显著提高，不过标准准确率略有下降。这种权衡表明，特征层面的干预对于提高抵抗对抗操纵的能力十分重要，说明更深层次的特征对齐对于防御复杂攻击至关重要。

最后，引入 Whiten 操作进一步优化了特征蒸馏过程。整合后，标准准确率和鲁棒准确率均取得最佳结果，分别达到 92.55% 和 73.55%（原文正文数值；表 V 写为 92.25%，见译注）。这一提升凸显了 Whiten 操作在精炼特征表示方面的作用：在使特征表示更能抵抗扰动的同时，保留甚至增强模型准确分类干净图像的能力。

实验表明，每个模块都对增强模型防御能力作出了独特贡献，三个模块的结合在标准准确率和鲁棒准确率方面带来了最有效的提升。这种集成方法不仅更加有效地减轻了对抗扰动，还维持了较高的分类性能，为对抗净化建立了新的基准。

## V. 结论

本文研究了当前基于扩散的对抗净化方法的局限，尤其关注扩散模型有效处理包含对抗扰动的数据分布的潜力。本文的贡献包括开发一种能够高效利用对抗样本的扩散模型训练方法，从而形成一种新的对抗净化方法。该方法使用扩散模型预测对抗扰动，解决净化图像与干净图像之间的像素级差异。我们还引入特征蒸馏技术，以确保净化图像不仅在感知上与干净图像相似，而且能够抵抗残余扰动。实验结果证实了本方法的有效性。

本工作的局限在于：训练阶段需要生成与干净图像对应的对抗样本，并且缺少在更大型数据集上的评估；对扩散模型相关超参数的讨论不足，也没有专门探索更适合对抗净化任务的扩散长度、噪声类型及网络结构。未来，我们计划通过采用潜空间扩散模型 [46] 和快速微调方法 [65]，考虑更复杂的自动化模型设计 [66]–[68] 与鲁棒性增强范式 [69] 来克服这些挑战，并将评估扩展到规模更大、更多样的数据集。

## 参考文献

> 保留原文英文书目信息，方便检索；仅整理换行。

[1] I. J. Goodfellow, J. Shlens, and C. Szegedy, “Explaining and harnessing adversarial examples,” in Proc. 3rd Int. Conf. Learn. Representations, 2015.

[2] C. Szegedy et al., “Intriguing properties of neural networks,” in Proc. Int. Conf. Learn. Representations, 2014.

[3] D. Y. C. J., S. Z. P. Zhenbang, Z. Yu, and Z. Zhengxia, “Review of physical adversarial attacks against visual deep learning models,” J. Image Graph., vol. 30, pp. 2082–2119, 2024.

[4] A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu, “Towards deep learning models resistant to adversarial attacks,” in Proc. Int. Conf. Learn. Representations, 2018.

[5] Y. Song, T. Kim, S. Nowozin, S. Ermon, and N. Kushman, “PixelDefend: Leveraginggenerativemodelstounderstandanddefendagainstadversarial examples,” in Proc. Int. Conf. Learn. Representations, 2018.

[6] S. Gowal, C. Qin, J. Uesato, T. A. Mann, and P. Kohli, “Uncovering the limits of adversarial training against norm-bounded adversarial examples,” 2020, arXiv: 2010.03593.

[7] W. Shi and S. Li, “Mixup virtual adversarial training for robust vision transformers,” IEEE Trans. Big Data, vol. 11, no. 3, pp. 1309–1320, Jun. 2025.

[8] F. Liao, M. Liang, Y. Dong, T. Pang, X. Hu, and J. Zhu, “Defense against adversarial attacks using high-level representation guided denoiser,” in Proc. 2018 IEEE Conf. Comput. Vis. Pattern Recognit., 2018, pp. 1778–1787.

[9] C. Shi, C. Holtz, and G. Mishne, “Online adversarial puriﬁcation based on self-supervised learning,” in Proc. Int. Conf. Learn. Representations, 2021.

[10] J. Yoon, S. J. Hwang, and J. Lee, “Adversarial puriﬁcation with scorebased generative models,” in Proc. Int. Conf. Mach. Learn., 2021, pp. 12062–12072.

[11] S. Zhang, H. Gao, and Q. Rao, “Defense against adversarial attacks by reconstructing images,” IEEE Trans. Image Process., vol. 30, pp. 6117–6129, 2021.

[12] Z. Dawei, X. Yibo, N. Wang, D. Liu, C. Peng, and G. Xinbo, “Generalized adversarial defense against unseen attacks: A survey,” J. Image Graph., vol. 29, pp. 1787–1813, 2024.

[13] F. Croce and M. Hein, “Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks,” in Proc. Int. Conf. Mach. Learn., 2020, pp. 2206–2216.

[14] A. Athalye and N. Carlini, “On the robustness of the CVPR 2018 white-box adversarial example defenses,” 2018, arXiv: 1804.03286.

[15] A. Athalye, N. Carlini, and D. A. Wagner, “Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples,” in Proc. Int. Conf. Mach. Learn., 2018, pp. 274–283.

[16] F. Tramèr, N. Car lini, W. Brendel, and A. Madry, “On adaptive attacks to adversarial example defenses,” in Proc. Adv. Neural Inf. Process. Syst. 33: Annu. Conf. Neural Inf. Process. Syst., 2020, pp. 1633–1645.

[17] I. J. Goodfellow et al., “Generative adversarial nets,” in Proc. Adv. Neural Inf. Process. Syst. 27: Annu. Conf. Neural Inf. Process. Syst., Montreal, Quebec, Canada, 2014, pp. 2672–2680.

[18] Y. LeCun, S. Chopra, R. Hadsell, A. Ranzato, and F. J. Huang, “A tutorial on energy-based learning,” Predictings tructured data, 2006.

[19] J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic models,” in Proc. Adv. Neural Inf. Process. Syst. 33: Annu. Conf. Neural Inf. Process. Syst., 2020, pp. 6840–6851.

[20] Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, and B. Poole, “Score-based generative modeling through stochastic differential equations,” in Proc. Int. Conf. Learn. Representations, 2021.

[21] W. Nie, B. Guo, Y. Huang, C. Xiao, A. Vahdat, and A. Anandkumar, “Diffusion models for adversarial puriﬁcation,” in Proc. Int. Conf. Mach. Learn., 2022, pp. 16805–16827.

[22] T. Blau, R. Ganz, B. Kawar, A. Bronstein, and M. Elad, “Threat model-agnostic adversarial defense using diffusion models,” 2022, arXiv:2207.08089.

[23] C. Xiao et al., “Densepure: Understanding diffusion models towards adversarial robustness,” 2022, arXiv:2211.00322.

[24] J. Wang, Z. Lyu, D. Lin, B. Dai, and H. Fu, “Guided diffusion model for adversarial puriﬁcation,” 2022, arXiv:2205.14969.

[25] P. Dhariwal and A.Q. Nichol, “Diffusion models beat GANs on image synthesis,” in Proc. Adv. Neural Inf. Process. Syst. 34: Annu. Conf. Neural Inf. Process. Syst., 2021, pp. 8780–8794.

[26] A. Vahdat, K. Kreis, and J. Kautz, “Score-based generative modeling in latent space,” in Proc. Adv. Neural Inf. Process. Syst. 34: Annu. Conf. Neural Inf. Process. Syst., 2021, pp. 11287–11302.

[27] M. Kang, D. X. Song, and B. Li, “Diffattack: Evasion attacks against diffusion-based adversarial puriﬁcation,” 2023, arXiv:2311.16124.

[28] A. Kurakin, I. J. Goodfellow, and S. Bengio, “Adversarial examples in the physical world,” 2016, arXiv:1607.02533.

[29] S. Zhao, W. Wang, Z. Du, J. Chen, and Z. Duan, “A black-box adversarial attack method via nesterov accelerated gradient and rewiring towards attacking graph neural networks,” IEEE Trans. Big Data, vol. 9, no. 6, pp. 1586–1597, Dec. 2023. [Online]. Available: https: //api.semanticscholar.org/CorpusID:260027033

[30] W. Jiang, H. Li, G. Xu, T. Zhang, and R. Lu, “Physical black-box adversarial attacks through transformations,” IEEE Trans. Big Data, vol. 9, no. 3, pp. 964–974, Jun. 2023. [Online]. Available: https://api.semanticscholar. org/CorpusID:254441266

[31] Y.Liu,X.Chen,C.Liu,and D.Song,“Delving into transferableadversarial examples and black-box attacks,” in Proc. Int. Conf. Learn. Representations, 2017.

[32] F. Qian, B. Yuan, H. Chen, J. Chen, D. Lian, and S. Zhao, “Enhancing the transferability of adversarial examples based on nesterov momentum for recommendation systems,” IEEE Trans. Big Data, vol. 9, no. 5, pp. 1276–1287, Oct. 2023. [Online]. Available: https://api. semanticscholar.org/CorpusID:257194712

[33] S. Thys, W. V. Ranst, and T. Goedemé, “Fooling automated surveillance cameras: Adversarial patches to attack person detection,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops, 2019, pp. 49–55.

[34] A. Ilyas, S. Santurkar, D. Tsipras, L. Engstrom, B. Tran, and A. Madry, “Adversarial examples are not bugs, they are features,” in Proc. Adv. Neural Inf. Process. Syst. 32: Annu. Conf. Neural Inf. Process. Syst., 2019, pp. 125–136.

[35] E. Wong, L. Rice, and J. Z. Kolter, “Fast is better than free: Revisiting adversarial training,” in Proc. Int. Conf. Learn. Representations, 2020.

[36] L. Schmidt, S. Santurkar, D. Tsipras, K. Talwar, and A. Madry, “Adversarially robust generalization requires more data,” in Proc. Adv. Neural Inf. Process. Syst. 31: Annu. Conf. Neural Inf. Process. Syst., 2018, pp. 5019–5031.

[37] L. Rice, E. Wong, and J. Z. Kolter, “Overﬁtting in adversarially robust deep learning,” in Proc. Int. Conf. Mach. Learn., 2020, pp. 8093–8104.

[38] D. Tsipras, S. Santurkar, L. Engstrom, A. Turner, and A. Madry, “Robustness may be at odds with accuracy,” in Proc. Int. Conf. Learn. Represent ti 2019

[39] C. Xie, J. Wang, Z. Zhang, Z. Ren, and A. L. Yuille, “Mitigating adversarial effects through randomization,” in Proc. Int. Conf. Learn. Representations, 2018.

[40] G. K. Dziugaite, Z. Ghahramani, and D. M. Roy, “A study of the effect of JPG compression on adversarial images,” 2016, arXiv:1608.00853.

[41] S.S.GuandL.Rigazio,“Towardsdeepneuralnetworkarchitecturesrobust to adversarial examples,” 2014, arXiv:1412.5068.

[42] X. Jia, X. Wei, X. Cao, and H. Foroosh, “Comdefend: An efﬁcient image compression model to defend adversarial examples,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit., 2019, pp. 6084–6092.

[43] D. Meng and H. Chen, “MagNet: A two-pronged defense against adversarial examples,” in Proc. 2017 ACM SIGSAC Conf. Comput. Commun. Secur., 2017, pp. 135–147.

[44] C. Saharia et al., “Palette: Image-to-image diffusion models,” in Proc. ACM SIGGRAPH 2022 Conf., 2021, pp. 1–10.

[45] C. Saharia et al., “Photorealistic text-to-image diffusion models with deep language understanding,” 2022, arXiv:2205.11487.

[46] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, “High-resolution image synthesis with latent diffusion models,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit., 2021, pp. 10674–10685.

[47] M. J. Lee and D. Kim, “Robust evaluation of diffusion-based adversarial puriﬁcation,” in Proc. 2023 IEEE/CVF Int. Conf. Comput. Vis., 2023, pp. 134–144. [Online]. Available: https://api.semanticscholar.org/ CorpusID:257557136

[48] X. Li et al., “ADBM: Adversarial diffusion bridge model for reliable adversarial puriﬁcation,” in Proc. 13th Int. Conf. Learn. Representations, 2025. [Online]. Available: https://openreview.net/forum?id=g0rnZeBguq

[49] Y. Liu et al., “Towards understanding the robustness of diffusion-based puriﬁcation: A stochastic perspective,” in Proc. 13th Int. Conf. Learn. Representations, 2025. [Online]. Available: https://openreview.net/forum?id= shqjOIK3SA

[50] Y. Wei et al., “Contrastive learning rivals masked image modeling in ﬁnetuning via feature distillation,” 2022, arXiv:2205.14141.

[51] A. Krizhevsky, “Learning multiple layers of features from tiny images,” Univ. Toronto, Tech. Rep., 2009. [Online]. Avaialble: https://www.cs. utoronto.ca/∼kriz/learning-features-2009-TR.pdf

[52] S. Zagoruyko and N. Komodakis, “Wide residual networks,” in Proc. Brit. Mach. Vis. Conf., 2016.

[53] K. Simonyan and A. Zisserman, “Very deep convolutional networks for large-scale image recognition,” in Proc. Int. Conf. Learn. Representations, 2015.

[54] Y. Liu, H. Chen, Y. Chen, W. Yin, and C. Shen, “Generic perceptual loss for modeling structured output dependencies,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit., 2021, pp. 5424–5432.

[55] M. Hill, J. C. Mitchell, and S. Zhu, “Stochastic security: Adversarial defense using long-run dynamics of energy-based models,” in Proc. Int. Conf. Learn. Representations, 2021.

[56] J. Zhang, J. Zhu, G. Niu, B. Han, M. Sugiyama, and M. S. Kankanhalli, “Geometry-aware instance-reweighted adversarial training,” in Proc. Int. Conf. Learn. Representations, 2021.

[57] D. Wu, S. Xia, and Y. Wang, “Adversarial weight perturbation helps robust generalization,” in Proc. Adv. Neural Inf. Process. Syst. 33: Annu. Conf. Neural Inf. Process. Syst., 2020, pp. 2958–2969.

[58] S.-A. Rebufﬁ, S. Gowal, D. A. Calian, F. Stimberg, O. Wiles, and T. A. Mann, “Fixing data augmentation to improve adversarial robustness,” 2021, arXiv:2103.01946.

[59] S. Gowal, S. Rebufﬁ, O. Wiles, F. Stimberg, D. A. Calian, and T. A. Mann, “Improving robustness using generated data,” in Proc. Adv. Neural Inf. Process. Syst. 34: Annu. Conf. Neural Inf. Process. Syst., 2021, pp. 4218–4233.

[60] T. Pang, M. Lin, X. Yang, J. Zhu, and S. Yan, “Robustness and accuracy could be reconcilable by (proper) deﬁnition,” in Proc. Int. Conf. Mach. Learn., 2022, pp. 17258–17277.

[61] Z. Wang, T. Pang, C. Du, M. Lin, W. Liu, and S. Yan, “Better diffusion models further improve adversarial training,” in Proc. Int. Conf. Mach. Learn., 2023, pp. 36246–36263.

[62] M. Augustin, A. Meinke, and M. Hein, “Adversarial robustness on in- and out-distribution improves explainability,” in Proc. Eur. Conf. Comput. Vis., 2020, pp. 228–245.

[63] V. Sehwag et al., “Robust learning meets generative models: Can proxy distributions improve adversarial robustness?,” in Proc. Int. Conf. Learn. Representations, 2022.

[64] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in Proc. IEEE Int. Conf. Comput. Vis., ICCV 2017, Venice, Italy, October 22–29, 2017. IEEE Computer Society, 2017, 618 626

[65] E. J. Hu et al., “Lora: Low-rank adaptation of large language models,” in Proc. ICLR. OpenReview.net, 2022.

[66] X. Yang, F. Feng, W. Ji, M. Wang, and T. Seng Chua, “Deconfounded video moment retrieval with causal intervention,” in Proc. 44th Int. ACM SIGIR Conf. Res. Develop. Inf. Retrieval, 2021.

[67] X. Yang, S. Wang, J. Dong, J. Dong, M. Wang, and T.-S. Chua, “Video moment retrieval with cross-modal neural architecture search,” IEEE Trans. Image Process., vol. 31, pp. 1204–1216, 2022.

[68] X. Yang, J. Zeng, D. Guo, S. Wang, J. Dong, and M. Wang, “Robust video question answering via contrastive cross-modality representation learning,” Sci. China Inf. Sci., vol. 67, 2024.

[69] X. Yang, T. Chang, T. Zhang, S. Wang, R. Hong, and M. Wang, “Learning hierarchical visual transformation for domain generalizable visual matching and recognition,” Int. J. Comput. Vis., vol. 132, pp. 4823–4849, 2024.

## 作者简介（原文第 12 页）

**Sitong Liu** 于 2018 年在南京理工大学获得信息与计算科学专业学士学位，目前在该校计算机科学与工程学院攻读博士学位。研究兴趣包括人工智能安全。

**Zhichao Lian（IEEE Member）** 于 2013 年在新加坡南洋理工大学获得电气与电子工程博士学位。2012—2014 年在耶鲁大学统计学系担任博士后研究人员。目前是南京理工大学网络空间安全学院教授，研究方向包括图像处理、模式识别和物联网。

**Liang Xiao（IEEE Senior Member）** 分别于 1999 年和 2004 年在南京理工大学获得应用数学学士学位和计算机科学博士学位。2009—2010 年在美国纽约州特洛伊市的伦斯勒理工学院担任博士后研究员。目前为南京理工大学计算机科学学院教授，已发表 200 余篇国际期刊论文。主要研究方向包括图像处理中的反问题、计算机视觉与图像理解、模式识别和遥感。

---

## 译者注：阅读与复现核验（非作者正文）

1. **扩散噪声的近似。** 式 (19) 是代数恒等式，但式 (20) 将复合噪声 $\epsilon'$ 视作标准高斯只是近似。给定固定 $\eta$，其条件均值通常偏移 $\sqrt{\bar\alpha_t/(1-\bar\alpha_t)}\eta$；当该项足够小时才接近标准高斯。不能从 $t^*	o\infty$ 直接推出所有有限 $t$ 上严格成立。式 (11) 的极限也依赖噪声调度使 $\bar\alpha_t	o0$。
2. **特征蒸馏的对象。** 算法 1 每次随机采一个时间步，比较教师、学生分别反向生成一步后的图像经 VGG16 提取的特征。与直接匹配两扩散 U-Net 的内部隐藏特征不同，也不需要每次训练展开完整反向轨迹。论文没有详细给出特征层选择、正向噪声是否共享、反向随机项耦合方式等细节；复现时应明确。
3. **白化的含义。** 本文明确将 Whiten 定义为无缩放与偏置的非参数 LayerNorm，而不是一般意义上的协方差矩阵白化。
4. **数值与名称的不一致。** 原文表 II(b) 中本方法 81.66% 高于 Rebuffi 的 80.42%，与正文“略逊于”不一致；表 V 的标准准确率为 92.25%，而正文与表 I(a) 为 92.55%；表 IV 写作 ADAM [48]，正文及参考文献写为 ADBM。以上均保留原值或原拼写，未自行改正。原文第 II-C 节称传统白盒攻击可能低估防御性能，也应结合文献 [47] 核查；梯度遮蔽通常可能造成鲁棒性被高估。
5. **评估条件。** 表 I—IV 的攻击和模型设置并非完全相同，不能把不同表格的鲁棒准确率直接横向比较。表 IV 更严格的评估下，本方法鲁棒准确率为 54.23%，低于其他评估设置报告的数值；本文仍未提供足以独立核实全部攻击实现的细节。
6. **SAR 迁移边界。** 实验仅在 CIFAR-10 进行，未验证 SAR 数据。特征一致性是否适用于不同方位、散斑和散射结构的 SAR 图像，需要进一步实验，而不是直接由本文结果推出。
7. **排版。** 原图内英文标记和英文参考文献保留；作者照片及重复页眉页脚仅随原 PDF 保留。未经过独立双人校译。
