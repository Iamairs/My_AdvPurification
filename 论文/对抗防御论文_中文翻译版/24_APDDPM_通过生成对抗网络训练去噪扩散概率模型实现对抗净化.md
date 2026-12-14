# APDDPM：通过生成对抗网络训练去噪扩散概率模型实现对抗净化

> 文献编号：24（沿用此前编号顺序）  
> 英文标题：APDDPM: Adversarial purification through denoise diffusion probabilistic model training via GANs  
> 作者：Dian Zhang、Yunwei Dong  
> 期刊：*Neural Networks*, 207 (2027), 110010  
> DOI：[10.1016/j.neunet.2026.110010](https://doi.org/10.1016/j.neunet.2026.110010)  
> 收稿：2026-05-05；修回：2026-08-28；录用：2026-12-02；在线发表：2026-12-03。  
> 作者单位：西安理工大学计算机科学与工程学院；西北工业大学计算机学院、软件学院，中国陕西西安。  
> 通讯作者：Dian Zhang（西安理工大学）；邮箱：dianzhang@xaut.edu.cn，yunweidong@nwpu.edu.cn。  
> 代码与补充材料：[APDDPM](https://github.com/AlbertStephen/APDDPM)  
> 原文：完整研究论文，© 2026 Elsevier Ltd. 保留所有权利（包括文本与数据挖掘、AI 训练及类似技术相关权利）。

**阅读说明：** 本文为上传的 9 页 PDF 中文译稿。正文按原章节和段落翻译，公式、数值与算法顺序尽量忠实保留，原图及英文参考文献供核验。译者的额外分析集中在末尾，不属于原论文。原文中 DPM 表示用于估计扰动的网络，DDPM 表示去噪扩散概率模型，两者依照作者用法保留。

## 摘要

近年来，神经网络在多种应用领域展现出巨大的潜力。然而，脆弱性对神经网络的可靠性产生了显著影响，尤其是在安全关键领域。对抗净化是一类利用生成模型减轻对抗扰动影响的防御方法。为了缓解重建样本与原始样本之间的一致性限制，并提高对抗干扰的估计精度，我们提出一种新方法，即利用生成对抗网络（GAN）训练的去噪扩散概率模型对抗净化方法（Adversarial Purification with Denoise Diffusion Probabilistic Model，APDDPM）。在 APDDPM 框架中，首先考虑向干净样本引入对抗扰动。在添加对抗扰动之前，通过正向扩散过程引入高斯噪声。在反向去噪过程中，利用 GAN 训练 DDPM，使其估计对抗扰动残差。最终，APDDPM 逐步消除神经网络输入中可能存在的扰动。实验结果表明，在所评估的数据集、模型架构、攻击方法及扰动预算下，APDDPM 相比最强的竞争防御方法平均提高鲁棒准确率 2.08 个百分点。在 CIFAR-10、CIFAR-100 和 Tiny ImageNet 上评估的 24 种数据集—模型—攻击组合中，APDDPM 在其中 20 种组合中取得最高鲁棒准确率。代码与补充材料见上述仓库。

**关键词：** 神经网络；可靠性；对抗净化；去噪扩散概率模型；生成对抗网络；对抗攻击。

## 1. 引言

随着深度学习的不断发展，神经网络在工业控制（Liu et al., 2026）、计算机视觉（Ding et al., 2025）、物联网（He et al., 2026）等多个研究领域受到广泛关注。脆弱性指神经网络在输入受到精心构造的扰动时容易被误导的性质（Papernot et al., 2015; Szegedy et al., 2014）。神经网络领域的大量研究使脆弱性成为重要的研究焦点。为了减轻脆弱性的不利影响，研究者提出了多种对抗防御方法。

对抗防御大体可分为基于模型的方法，例如对抗训练（Madry et al., 2018; Zhang et al., 2019），以及基于输入的方法，通常称为对抗净化（Song et al., 2018; Yoon et al., 2021）。本文聚焦于后者：在分类之前移除对抗扰动，同时保留原有分类器及其决策函数。

对抗训练能够提供较强的鲁棒性，但需要修改或重新训练分类器，并且在不同攻击分布上的泛化表现可能不一致。净化则提供一种即插即用的替代方案，但也引入了另一种困难：净化器必须在移除对抗信息的同时，避免改变与类别有关的内容。因此，净化质量不仅取决于去除了多少扰动，还取决于净化图像能多么忠实地保留干净图像及分类器的预测结果。

对抗净化通常依赖生成模型逼近干净图像的分布。因此，它的局限性与重建机制密切相关：过度净化可能抹去语义细节，降低干净准确率；净化不足则可能留下对抗成分，降低鲁棒准确率。这些局限促使人们研究直接估计扰动本身并显式施加一致性约束的方法，而非仅依赖无约束的图像重新生成。

近年来，扩散模型（Ho et al., 2020; Song et al., 2020）已成为具有高质量采样能力的强大生成模型。它们在对抗净化中的应用可分为若干范式。DiffPure（Nie et al., 2022）向对抗图像注入噪声轨迹，并使用反向扩散重建干净图像。ADBM（Li et al., 2025）学习直接连接对抗图像分布与干净图像分布的对抗扩散桥。频域净化（Pei et al., 2025）在变换后的表示中抑制对抗成分，同时保留语义信息。其他研究探索了低秩迭代扩散、单步一致性蒸馏或超分辨率辅助净化（Lei et al., 2025; Park et al., 2025; Zollicoffer et al., 2025）。这些范式的差异在于模型是重建干净图像、显式估计扰动，还是在变换后的表示中执行净化。

这些净化范式共同面临鲁棒性和一致性之间的基本权衡。如果净化过于保守，残余对抗扰动仍会存在；如果净化过于激进，则净化图像可能丢失与类别有关的内容，并降低识别准确率。为解决这一权衡问题，我们在 DDPM 的训练中引入判别器。APDDPM 学习估计对抗扰动残差，并从输入中减去估计值，而不是仅使用扩散过程重新生成干净图像。判别器将净化图像与其对应的干净图像进行比较，提供额外的一致性信号；分类损失则从识别角度约束净化过程。因此，GAN 组件被用作扰动估计的一致性正则化器，而不是独立的图像生成器。本文的主要贡献如下：

- 提出一种用于对抗净化的去噪扩散模型。通过推断样本中存在的对抗扰动，该模型能够在一定程度上减轻对抗干扰。
- 为去噪扩散模型引入判别器引导的训练目标。判别器促使估计的扰动能够移除对抗影响，同时保留净化图像的视觉和语义一致性。
- 实验表明，APDDPM 在保持具有竞争力的干净准确率的同时，提高了针对所评估对抗攻击的鲁棒性。

## 2. 相关工作

### 2.1 对抗训练

对抗攻击能够找到影响网络输出且难以察觉的噪声，这些噪声称为对抗扰动。对抗防御旨在减轻对抗扰动的影响，并探究脆弱性背后的原因。对抗训练（AT）已成为神经网络中最成功的防御方法之一，它在训练阶段纳入对抗样本。然而，AT 在处理训练期间见过的受扰动样本时表现出色，却可能难以正确分类从未遇到过的受扰动样本。因此，一些研究（Gowal et al., 2021; Xu & Zhai, 2024）利用生成模型进行数据增强，以提高对抗训练的性能。为了增强训练样本的多样性，生成模型通常模拟对抗攻击来生成对抗样本，随后将这些样本用于 AT 的训练阶段。

### 2.2 对抗净化

对抗净化方法可以根据所恢复的表示以及是否联合执行净化与检测进行分类。第一类利用生成式重建，将对抗图像映射回干净图像流形。基于 GAN 的方法（例如 Defense-GAN，Samangouei et al., 2018）学习用于重建良性图像的生成器；变分自编码器（Kuzina et al., 2022; Talafha et al., 2022）、能量模型（Grathwohl et al., 2020）以及基于分数的模型（Yoon et al., 2021）则提供其他重建机制或基于似然的机制。Yang et al.（2021）还提出了基于 GAN 的对策，将对抗样本恢复为良性样本，说明了对抗式引导生成支持图像净化的能力。

第二类将净化与对抗样本检测结合起来。双功能防御框架同时缓解并检测对抗样本（Yang et al., 2025b）；RES-PDF 进一步整合随机化、集成处理与同步净化—检测（Yang et al., 2026）。除了修改输入，这些方法还判断输入是否可疑，从而提高防御流程的可靠性。一个相关但互补的方向是通用对抗样本检测，例如 ADoP（Yang et al., 2025a），其重点是识别对抗输入而非重建输入。因此，检测感知方法不同于 APDDPM，后者的主要目标是在保持分类器识别性能的同时估计并减去扰动残差。

第三类利用扩散模型进行净化。DiffPure（Nie et al., 2022）向对抗图像注入噪声轨迹，并使用反向扩散重建干净图像。ADBM（Li et al., 2025）学习对抗扩散桥，直接构建从加噪对抗数据到干净样本的反向路径；频域净化（Pei et al., 2025）则在变换后的表示中抑制对抗成分。其他基于扩散的方法探索低秩迭代扩散、单步一致性蒸馏或超分辨率辅助净化（Lei et al., 2025; Park et al., 2025; Zollicoffer et al., 2025）。这些方法的区别在于反向过程是重建干净图像、遵循学习得到的桥、在变换域中执行，还是为了提高效率而进行压缩。

APDDPM 与基于重建的 DDPM 净化器之间的关键差异，在于反向过程的目标与使用方式。APDDPM 被训练为估计与对抗输入相关的扰动残差，并从输入中减去该残差；而 DiffPure 及相关重建方法利用反向扩散生成旨在逼近干净数据分布的图像。对现有净化器进行微调也能够使其对对抗扰动敏感；但这种微调本身并不会将重建目标转变成显式的扰动估计目标，也不会提供 APDDPM 使用的判别器引导一致性约束。

## 3. 所提方法

本节重点阐述 APDDPM 的训练阶段和测试阶段，如图 1 和图 2 所示。

![图1 APDDPM训练框架](assets/24/fig1.png)

**图 1. APDDPM 的训练框架。** 图中包含扩散过程、推断过程与判别过程。原图英文标记保留。

![图2 APDDPM测试框架](assets/24/fig2.png)

**图 2. APDDPM 的测试框架。** 对抗图像经过 APDDPM 净化后送入分类器；红色虚线表示未经净化的输入路径。

### 3.1 APDDPM 的训练阶段

如图 1 所示，APDDPM 的训练阶段包括扩散、扰动估计和判别三个过程。其目标是在保持每张净化图像与对应干净图像一致性的同时，估计对抗扰动残差。在 GAN 框架中，DPM 充当生成器，并使用重建损失 $\mathcal L_{mse}$ 和分类一致性损失 $\mathcal L_{cla}$ 进行优化。判别器通过区分 DPM 生成的净化图像与干净图像来评估净化图像的质量，从而提供额外的对抗式一致性信号。

DDPM（Ho et al., 2020; Nichol & Dhariwal, 2021）是一种由包含 $T$ 步的马尔可夫链所表征的隐式生成模型。在 DDPM 的扩散过程中，高斯噪声被引入源图像。为了净化受扰动的图像，APDDPM 被训练为估计扰动残差，而不是直接重新生成干净图像。

![图3 高斯噪声和PGD对分类准确率的影响](assets/24/fig3.png)

**图 3. 在扰动强度不断增加时，目标分类器在受扰动源图像上的 Top-1 分类准确率：高斯噪声与 PGD 攻击的比较。** 这里 $\epsilon$ 表示扰动预算，定义为所施加扰动的最大 $\ell_\infty$ 范数。

图 3 中，准确率表示目标分类器对受扰动源图像的 Top-1 准确率。高斯噪声和 PGD 扰动分别独立地施加到相同的源图像上，扰动强度在 $(0,1]$ 范围内变化。这里 $\epsilon$ 是扰动预算，定义为扰动的最大 $\ell_\infty$ 范数。在相同的 $\epsilon$ 下，PGD 扰动比高斯噪声更显著地降低分类准确率。这一结果促使我们在训练期间使用对抗样本，而扩散过程则提供与时间相关的去噪结构。

首先，针对源图像 $x\in\mathbb R^{w\times h\times c}$ 构造有界的对抗扰动 $\delta$。在随机采样的时间步 $t\in\{0,\ldots,T-1\}$，将高斯噪声添加到干净图像上，之后再添加对抗扰动。标准正向扩散关系定义了带噪训练输入。这里，$t\in\{0,\ldots,T-1\}$ 表示扩散时间步；$\alpha_{0:T-1}\triangleq(\alpha_0,\alpha_1,\ldots,\alpha_{T-1})$ 表示各扩散步骤中的扩散调度；且

$$
\bar\alpha_t\triangleq\prod_{j=0}^{t}\alpha_j,\qquad \alpha_t=1-\beta_t.
$$

这种简洁的正向过程定义足以指定 DPM 所使用的带噪训练输入。为简洁起见，省略常见的 DDPM 公式。

在反向去噪过程中，DPM 接收拼接输入 $h_t$ 及其时间步，并被训练用于估计对抗扰动残差。使用对抗样本训练很重要，因为高斯噪声与对抗扰动之间的关系难以通过解析方式描述，而仅利用干净样本训练可能无法提供估计对抗扰动所需的充分信息。

理论上，任何生成模型均可用于估计对抗扰动。使用 DDPM 净化对抗图像的理由可以归纳为两个关键点：（1）扩散过程中添加的高斯噪声会对模型识别产生负面影响；（2）DDPM 提出了一种与时间步相关的去噪模式，用于解决单次去噪可能低估或高估网络输入中对抗扰动的问题。

在 DDPM 中，模型通常用于生成去噪后的图像。而在 APDDPM 中，它用于估计输入中潜在的对抗扰动。APDDPM 可以避免重建干净图像，从而限制对原分类器识别性能的影响。APDDPM 利用反向去噪过程估计对抗扰动残差，因此，其推断过程与 DDPM 不同。

在 APDDPM 中，神经网络 $DPM(\cdot,\cdot;\theta_{DPM})$ 用于估计对抗扰动残差。DPM 的输入为

$$
h_t=\operatorname{Concat}(x_t,z),\qquad x_t=\sqrt{\bar\alpha_t}x+\sqrt{1-\bar\alpha_t}z+\delta,
$$

其中拼接操作沿通道维度进行。随后使用均方误差 $\mathcal L_{mse}$ 和分类一致性损失 $\mathcal L_{cla}$，如式（1）和（2）所示。

$$
\mathcal L_{mse}=\sum\left(x-\left(x_0-DPM(h_t,t;\theta_{DPM})\right)\right)^2.\tag{1}
$$

$$
\mathcal L_{cla}=\sum\left|f(x;\theta_f)-f\left(x_0-DPM(h_t,t;\theta_{DPM});\theta_f\right)\right|.\tag{2}
$$

其中 $t$ 表示时间步。项 $x_0-DPM(h_t,t;\theta_{DPM})$ 表示净化图像，也可以记为 $x_p$。$\mathcal L_{mse}$ 促使 $DPM(h_t,t;\theta_{DPM})$ 的输出逼近对抗扰动残差。$\mathcal L_{cla}$ 旨在最小化分类器 $f(\cdot;\theta_f)$ 在干净图像和净化图像上的输出差异。

估计输出可能无法与所添加的高斯噪声和对抗扰动完全匹配。不准确的估计可能留下残余扰动，或者移除有用的图像内容，从而降低对抗输入或干净输入的分类准确率。我们使用基于 GAN 的约束减小这一差异。判别器对净化图像与干净图像进行比较，并在 DPM 训练期间提供额外的一致性信号。如果扰动估计不准确，净化图像可能保留高斯噪声或对抗成分。更准确的估计将产生更接近对应干净图像的净化结果。训练损失定义如下：

$$
\mathcal L_g=D(x_p,l_r)+\mathcal L_{mse}+\mathcal L_{cla}.\tag{3}
$$

$$
\mathcal L_d=D(x,l_r)+D(x_p,l_f).\tag{4}
$$

这里，$D(x,l)$ 表示图像 $x$ 在目标标签 $l$ 下的判别器损失，$D$ 表示判别器，$l_r$ 是干净图像的标签，$l_f$ 是净化图像的标签。判别器被训练用于区分净化图像与干净图像。在 APDDPM 中，较小的 $D(x_p,l_r)$ 表示 $x_p$ 与 $x$ 之间具有更高的相似性。这一对抗式约束促使 DPM 在限制干净图像内容变化的同时估计对抗扰动残差。APDDPM 的训练阶段总结于算法 1。对于每张干净图像 $x$，首先生成对抗样本 $x_0$。随后采样时间步 $t$ 和高斯噪声 $z$，以构造 $x_t$ 与拼接输入 $h_t$，DPM 据此估计对抗扰动残差 $N_e$。净化图像统一定义为 $x_p=x_0-N_e$。使用干净图像 $x$ 和净化图像 $x_p$ 更新判别器。接着重新采样 $t$ 和 $z$，重新构造 $x_t$、$h_t$ 与 $x_p$，并根据 $L_g$ 更新 DPM 的参数。

#### 算法 1：APDDPM 的训练阶段

**输入：** 精炼网络 $DPM(\cdot,\cdot;\theta_{DPM})$；分类器 $f(\cdot;\theta_f)$；判别器 $D(\cdot;\theta_D)$；对抗攻击 $Attack(\cdot;\epsilon)$；数据集 $X$；采样步数 $T$。  
**输出：** $DPM(\cdot,\cdot;\theta_{DPM})$。

| 行号 | 原算法步骤（中文转写） |
|---:|---|
| 1 | 对每个 $x\in X$ 执行循环 |
| 2 | $t\sim\operatorname{Uniform}\{0,\ldots,T-1\};\ z\sim\mathcal N(0,I_d)$ |
| 3 | $x_t\leftarrow\sqrt{\bar\alpha_t}x+\sqrt{1-\bar\alpha_t}z+(x_0-x);\ h_t\leftarrow\operatorname{Concat}(x_t,z)$ |
| 4 | $N_e\leftarrow DPM(h_t,t;\theta_{DPM})$ |
| 5 | $x_0\leftarrow x+Attack(f(\cdot;\theta_f),x,\epsilon)$ |
| 6 | $x_p\leftarrow x_0-N_e;\ S_r,S_f\leftarrow D(x;\theta_D),D(x_p;\theta_D)$ |
| 7 | 计算 $L_d$，更新 $\theta_D$ |
| 8 | 重新采样 $t$ 和 $z$，按照上述方式重新构造 $x_t$ 和 $h_t$ |
| 9 | $N_e\leftarrow DPM(h_t,t;\theta_{DPM});\ x_p\leftarrow x_0-N_e$ |
| 10 | 计算 $L_g$，更新 $\theta_{DPM}$ |
| 11 | 结束循环 |

> 译者核验提示：上述行序严格沿用原文。第 3 行使用了尚未在第 5 行定义的 $x_0$，与前段文字说明的顺序不一致。复现时应结合代码核验，不能直接把原算法视为可执行代码。

### 3.2 APDDPM 的测试阶段

测试期间，APDDPM 针对给定输入迭代更新扰动残差的估计值。通过从输入中减去最终估计值获得净化图像。

#### 算法 2：APDDPM 的测试阶段

**输入：** 精炼网络 $DPM(\cdot,\cdot;\theta_{DPM})$；输入图像 $x$；采样步数 $T$。  
**输出：** 净化图像 $x_p$。

| 行号 | 原算法步骤（中文转写） |
|---:|---|
| 1 | $x_{\mathrm{in}}\leftarrow x;\ N_e\leftarrow\operatorname{torch.randn\_like}(x_{\mathrm{in}})$ |
| 2 | 对 $t=T-1,\ldots,0$ 执行循环 |
| 3 | $h_t\leftarrow\operatorname{torch.cat}(x_{\mathrm{in}},N_e;\ \mathrm{dim}=\mathrm{channels})$ |
| 4 | $N_e\leftarrow DPM(h_t,t;\theta_{DPM})$ |
| 5 | 如果 $t>0$ |
| 6 | $N_e\leftarrow N_e+\sigma_t\operatorname{torch.randn\_like}(N_e)$ |
| 7 | 结束条件判断 |
| 8 | 结束循环 |
| 9 | $x_p\leftarrow x_{\mathrm{in}}-N_e$ |

详细的测试过程见算法 2。首先将原始输入保存为 $x_{\mathrm{in}}$，并使用与其形状相同的高斯噪声初始化 $N_e$。在每个时间步 $t$，沿通道维度拼接 $x_{\mathrm{in}}$ 与当前的 $N_e$，并传入 DPM，以更新扰动估计。当 $t>0$ 时，在下一次迭代之前加入由 $\sigma_t$ 缩放的随机噪声。循环结束后，净化图像统一计算为 $x_p=x_{\mathrm{in}}-N_e$。这里 $\sigma_t=\sqrt{\beta_t}$，其中 $\beta_t$ 表示时间步 $t$ 的扩散方差。

为了量化干净图像与净化图像之间的一致性，首先将所有图像恢复到 $[0,1]$ 像素范围内。随后在每个数据集的 64 对样本上计算均方误差（MSE，Wang & Bovik, 2009）、平均绝对误差（MAE，Willmott & Matsuura, 2005）、峰值信噪比（PSNR，Huynh-Thu & Ghanbari, 2008）及全局结构相似性指数（SSIM，Wang et al., 2004）。结果以均值 ± 标准差的形式报告在表 1 中。

![图4 CIFAR-10净化结果](assets/24/fig4.png)

**图 4. APDDPM 在 CIFAR-10 和 ResNet18 上的定性结果。** 从左至右展示干净图像、真实对抗扰动、对抗图像、估计扰动和净化图像。

![图5 Tiny ImageNet净化结果](assets/24/fig5.png)

**图 5. APDDPM 在 Tiny ImageNet 和 ResNet50 上的定性结果。** 从左至右展示干净图像、真实对抗扰动、对抗图像、估计扰动和净化图像。

**表 1. 原始图像与对应对抗图像或净化图像的像素级和结构一致性。** MSE、MAE 越低且 PSNR、SSIM 越高，表示一致性越好。每个数据集使用 64 对样本，在 $[0,1]$ 像素范围内计算所有指标，以均值 ± 标准差报告。

| 数据集 | 比较对象 | MSE ↓ | MAE ↓ | PSNR (dB) ↑ | SSIM ↑ |
|---|---|---:|---:|---:|---:|
| CIFAR-10 | 原始—对抗 | 0.06654 ± 0.01754 | 0.22585 ± 0.04235 | 12.00 ± 1.69 | 0.6501 ± 0.1721 |
| CIFAR-10 | 原始—净化 | **0.01806 ± 0.01561** | **0.09493 ± 0.04342** | **18.94 ± 3.73** | **0.8208 ± 0.1334** |
| Tiny ImageNet | 原始—对抗 | 0.05771 ± 0.01970 | 0.20207 ± 0.05199 | 12.79 ± 2.27 | 0.7147 ± 0.1484 |
| Tiny ImageNet | 原始—净化 | **0.01809 ± 0.01712** | **0.09592 ± 0.04331** | **18.67 ± 3.21** | **0.8504 ± 0.1376** |

如表 1 所示，在两个数据集上，原始图像—净化图像对的 MSE 和 MAE 都显著低于原始图像—对抗图像对，表明 APDDPM 减少了由对抗扰动引入的像素级偏差。CIFAR-10 和 Tiny ImageNet 上的 PSNR 分别提高约 6.95 dB 和 5.88 dB，而全局 SSIM 分别提高约 0.1707 和 0.1357。这些结果表明，净化图像在像素保真度与结构相似性方面均更接近原始图像，支持图 4 和图 5 中的定性观察。

## 4. 实验结果

本节首先在第 4.1 节概述实验设置，随后在第 4.2 节中，将我们的方法与最先进的对抗训练和对抗净化方法在多种攻击方法下进行比较。接下来，在第 4.5 节中开展若干消融研究，以更深入地了解所提方法的有效性。

### 4.1 实验设置

**数据集与网络架构：** 为验证 APDDPM 的有效性，选用三个数据集进行评估：CIFAR-10、CIFAR-100（Krizhevsky, 2009）和 Tiny ImageNet。这三个数据集分别具有 10、100 和 200 个类别。对于 CIFAR-10 和 CIFAR-100，默认图像大小为 $32\times32$ 像素；对于 Tiny ImageNet，默认图像大小为 $64\times64$ 像素。对于分类器，考虑三个架构系列：ResNet18、ResNet50（He et al., 2016a），PreActResNet18（He et al., 2016b），以及 WideResNet50-2 和 WideResNet28-10（Zagoruyko & Komodakis, 2016）。

APDDPM 精炼网络为具有 6 个输入通道和 3 个输出通道的 U-Net。在实验所采用的实现中，其初始通道宽度为 64，通道倍数为 $(1,2,4,8,8)$，每一级包含 2 个残差块，组归一化采用 32 组，Dropout 为 0.2，并在分辨率 16 处使用注意力。判别器是一个以 $n_c=3$ 和 $n_f=32$ 初始化的卷积网络，由四个下采样卷积阶段以及其后的 Sigmoid 得分层组成。扩散调度包含 $T=130$ 个时间步。该值不同于生成训练对抗样本所用的 10 次 PGD 迭代。

**攻击算法与评估指标：** 为评估算法在不同攻击方法下的防御有效性，我们使用 PGD（Madry et al., 2018）、AutoAttack（Croce & Hein, 2020）和 DiffAttack（Kang et al., 2023）作为对抗攻击算法，评估采用不同对抗防御技术获得的模型的鲁棒性。

在 APDDPM 的训练过程中，采用 PGD 算法针对标准模型生成对抗样本，共进行 10 次迭代，最大扰动设为 $8/255$。在评估过程中，PGD 算法共进行 40 次迭代。

使用标准准确率（Standard Accuracy）和鲁棒准确率（Robust Accuracy）评价防御方法的性能。标准准确率衡量防御方法在干净数据上的表现，在各数据集的整个测试集上评估。鲁棒准确率衡量其在对抗样本上的表现。

**对比方法：** 在 CIFAR-10 和 CIFAR-100 上将 APDDPM 与经典及近期防御方法比较。CIFAR-10 基线包括 RobustBench（Croce et al., 2021）中的方法：PORT（Sehwag et al., 2022）、OA-AT（Addepalli et al., 2022a）、DAJAT（Addepalli et al., 2022b）、RATIO（Augustin et al., 2020）、ROBUST（Engstrom et al., 2019）和 ADVSS（Chen et al., 2020）。我们还纳入了具有公开代码的近期方法：RAAT（Wang et al., 2026）、RPAT（Wang et al., 2025）、ReBAT（Huang et al., 2023）、IKL-AT（Cui et al., 2024）和 DM-AT（Wang et al., 2023）。由于这些方法使用不同的预训练模型，它们的干净准确率并不完全相同。因此，我们针对每个目标模型报告其干净准确率与鲁棒准确率。对于 Tiny ImageNet，基线为 Overfitting（Rice et al., 2020）、TRADES（Zhang et al., 2019）、RiFT（Zhu et al., 2023）和 SML（Mao et al., 2019）。我们还将 APDDPM 与其他对抗净化方法进行了比较。

### 4.2 对比实验

我们在干净样本与对抗样本上评估 APDDPM。表 2 和表 3 分别报告 CIFAR-10 和 CIFAR-100 的结果。数值 $8/255$ 和 $16/255$ 表示攻击扰动预算。“No Defense（无防御）”报告未进行输入净化的目标分类器结果，作为参考基线。表 4 报告了来自 Croce et al.（2021）的其他目标模型的结果。

**表 2. CIFAR-10 上的实验结果。** 表内准确率采用原文 0–1 小数形式，下同。

| 模型 | 方法 | 干净 | PGD 8/255 | PGD 16/255 | AutoAttack 8/255 | AutoAttack 16/255 |
|---|---|---:|---:|---:|---:|---:|
| ResNet-18 | 无防御 | 0.8214 | 0.2586 | 0.0753 | 0.1954 | 0.0032 |
| ResNet-18 | PORT | **0.8903** | 0.4175 | 0.1137 | 0.3843 | 0.0379 |
| ResNet-18 | OA-AT | 0.7909 | 0.5429 | 0.3442 | 0.5124 | 0.1683 |
| ResNet-18 | DAJAT | 0.8331 | 0.5394 | 0.2852 | 0.5081 | 0.1043 |
| ResNet-18 | RAAT | 0.7865 | 0.5577 | 0.4394 | 0.4649 | 0.3455 |
| ResNet-18 | RPAT | 0.8385 | 0.5288 | 0.4357 | 0.4748 | 0.4408 |
| ResNet-18 | APDDPM | 0.7729 | **0.5623** | **0.4639** | **0.5823** | **0.5483** |
| ResNet-50 | 无防御 | 0.8495 | 0.3072 | 0.1746 | 0.2307 | 0.0987 |
| ResNet-50 | RATIO | 0.9066 | 0.5176 | 0.2727 | 0.3691 | 0.0391 |
| ResNet-50 | ROBUST | **0.9105** | 0.3484 | 0.0961 | 0.3113 | 0.0113 |
| ResNet-50 | ADVSS | 0.875 | 0.5531 | 0.3344 | 0.5305 | 0.1734 |
| ResNet-50 | ReBAT | 0.8000 | 0.5562 | 0.5081 | 0.5086 | 0.3760 |
| ResNet-50 | RPAT | 0.8922 | 0.5708 | 0.5122 | **0.6765** | 0.4506 |
| ResNet-50 | APDDPM | 0.8197 | **0.6009** | **0.544** | 0.6256 | **0.5578** |

表 2 报告 CIFAR-10 的结果。在 ResNet-18 上，PORT 具有最高干净准确率，而 APDDPM 达到 77.29%。APDDPM 在四种攻击设置下均取得最高鲁棒准确率：PGD-8/255 下为 56.23%，PGD-16/255 下为 46.39%，AutoAttack-8/255 下为 58.23%，AutoAttack-16/255 下为 54.83%。这些数值分别比对应的第二优方法高 0.46、2.45、6.99 和 10.75 个百分点。

在 ResNet-50 上，ROBUST 具有最高干净准确率，而 APDDPM 达到 81.97%，约低 9 个百分点。APDDPM 在四种攻击设置中的三种取得最高鲁棒准确率：PGD-8/255 下为 60.09%，PGD-16/255 下为 54.40%，AutoAttack-16/255 下为 55.78%。RPAT 在 AutoAttack-8/255 下表现更好。相对于 ReBAT，APDDPM 在四种设置中的鲁棒准确率分别提高 4.47%、3.59%、11.70% 和 18.18%（按准确率绝对差计算）。这些结果表明，随着扰动预算增大，APDDPM 仍能保持鲁棒性。

**表 3. CIFAR-100 上的实验结果。**

| 模型 | 方法 | 干净 | PGD 8/255 | PGD 16/255 | AutoAttack 8/255 | AutoAttack 16/255 |
|---|---|---:|---:|---:|---:|---:|
| PreActResNet-18 | 无防御 | 0.5717 | 0.0452 | 0.0198 | 0.05 | 0.0249 |
| PreActResNet-18 | overfitting | 0.5379 | 0.2098 | 0.0965 | 0.1836 | 0.0473 |
| PreActResNet-18 | HAT | 0.6313 | 0.3336 | 0.1887 | 0.2852 | 0.1055 |
| PreActResNet-18 | OA-AT | 0.6273 | 0.3516 | 0.2293 | 0.2941 | 0.118 |
| PreActResNet-18 | DiffPure | **0.6421** | **0.3523** | 0.2536 | 0.3153 | 0.2878 |
| PreActResNet-18 | APDDPM | 0.5117 | 0.3012 | **0.2616** | **0.3358** | **0.2966** |
| WideResNet28-10 | 无防御 | 0.5695 | 0.066 | 0.026 | 0.0449 | 0.0249 |
| WideResNet28-10 | FDA | **0.6344** | **0.3641** | 0.2262 | 0.3238 | 0.1348 |
| WideResNet28-10 | SCORE | 0.6293 | 0.3582 | 0.218 | 0.3141 | 0.1203 |
| WideResNet28-10 | UPT | 0.5859 | 0.3445 | 0.1988 | 0.2891 | 0.0977 |
| WideResNet28-10 | DiffPure | 0.6271 | 0.3551 | 0.2863 | 0.3491 | 0.3102 |
| WideResNet28-10 | IKL-AT | 0.5373 | 0.3562 | 0.2622 | 0.3501 | 0.2911 |
| WideResNet28-10 | DM-AT | 0.6274 | 0.3455 | 0.2819 | 0.3523 | 0.3114 |
| WideResNet28-10 | RAAT | 0.5238 | 0.3272 | 0.2761 | 0.2877 | 0.2617 |
| WideResNet28-10 | APDDPM | 0.523 | 0.3275 | **0.2905** | **0.3526** | **0.3116** |

表 3 报告 CIFAR-100 的结果。在 PreActResNet-18 上，DiffPure 取得最高干净准确率以及 PGD-8/255 鲁棒准确率。APDDPM 在 PGD-16/255、AutoAttack-8/255 和 AutoAttack-16/255 下取得最高鲁棒准确率，分别比 DiffPure 高 0.80%、2.05% 和 0.88%。

在 WideResNet-28-10 上，FDA 取得最高干净准确率与 PGD-8/255 准确率。APDDPM 在 PGD-16/255、AutoAttack-8/255 及 AutoAttack-16/255 下取得最高鲁棒准确率。在两种 AutoAttack 设置下，它还优于 IKL-AT、DM-AT 与 RAAT。

在 CIFAR-10 与 CIFAR-100 上，APDDPM 的干净准确率低于标准训练及部分对抗训练方法，但在大多数设置中取得最高或具有竞争力的鲁棒准确率。其优势在 $\epsilon=16/255$ 和 AutoAttack 下最为明显。这些结果支持利用扰动估计提高鲁棒性，同时保留分类器准确率的做法。

**表 4. Tiny ImageNet 上的实验结果。**

| 模型 | 方法 | 干净 | PGD 8/255 | PGD 16/255 | AutoAttack 8/255 | AutoAttack 16/255 |
|---|---|---:|---:|---:|---:|---:|
| PreActResNet18 | 无防御 | 0.6183 | 0.0982 | 0.0036 | 0.0417 | 0.0010 |
| PreActResNet18 | TRADES (Zhang et al., 2019) | 0.2602 | 0.1768 | 0.1773 | 0.2231 | 0.1894 |
| PreActResNet18 | Overfitting (Rice et al., 2020) | 0.2337 | 0.1461 | 0.1534 | 0.1915 | 0.1607 |
| PreActResNet18 | RiFT (Zhu et al., 2023) | 0.4741 | 0.2331 | 0.2427 | 0.2919 | 0.2586 |
| PreActResNet18 | SML (Mao et al., 2019) | 0.4193 | 0.2107 | 0.2160 | 0.2408 | 0.2160 |
| PreActResNet18 | APDDPM | 0.5991 | 0.2968 | 0.2581 | 0.3383 | 0.2672 |
| WideResNet28-10 | 无防御 | 0.6664 | 0.1234 | 0.0107 | 0.0743 | 0.0018 |
| WideResNet28-10 | TRADES (Zhang et al., 2019) | 0.2703 | 0.1948 | 0.1901 | 0.2334 | 0.1871 |
| WideResNet28-10 | Overfitting (Rice et al., 2020) | 0.2419 | 0.1673 | 0.1609 | 0.1993 | 0.1591 |
| WideResNet28-10 | RiFT (Zhu et al., 2023) | 0.4975 | 0.3023 | 0.2956 | 0.3431 | 0.3107 |
| WideResNet28-10 | SML (Mao et al., 2019) | 0.4216 | 0.2219 | 0.2198 | 0.2585 | 0.2321 |
| WideResNet28-10 | APDDPM | 0.6383 | 0.3227 | 0.3164 | 0.3898 | 0.3078 |

表 4 将对比扩展到 Tiny ImageNet。在 PreActResNet-18 上，APDDPM 在所有防御方法中具有最高干净准确率，并在四种攻击设置中取得最高鲁棒准确率，在 PGD-8/255、PGD-16/255、AutoAttack-8/255 和 AutoAttack-16/255 下的数值分别为 0.2968、0.2581、0.3383 和 0.2672。在 WideResNet28-10 上，APDDPM 在各防御方法中具有最高干净准确率，并在 PGD-8/255、PGD-16/255 和 AutoAttack-8/255 下取得最高鲁棒准确率。在 AutoAttack-16/255 下，RiFT 达到 0.3107，比 APDDPM 的 0.3078 高 0.0029。因此，在纳入 RiFT 和 SML 后，APDDPM 仍具有竞争力，但并非在所有设置中都是最佳方法。

### 4.3 与对抗净化方法的比较

我们将 APDDPM 与其他对抗净化方法进行比较，以评估扰动移除与干净图像保留能力。

**表 5. 不同对抗净化方法的实验结果。**

| 数据集 | 模型 | 方法 | 干净 | PGD 8/255 | PGD 16/255 | AutoAttack 8/255 | AutoAttack 16/255 | DiffAttack 4/255 | DiffAttack 8/255 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | ResNet18 | 无防御 | 0.8214 | 0.2586 | 0.0753 | 0.1954 | 0.0032 | 0.3105 | 0.1847 |
| CIFAR-10 | ResNet18 | ME-NET | 0.7896 | 0.5363 | 0.4542 | 0.5544 | 0.2506 | 0.4337 | 0.3554 |
| CIFAR-10 | ResNet18 | SOAP | 0.7744 | 0.4478 | 0.3542 | 0.396 | 0.1533 | 0.3406 | 0.2452 |
| CIFAR-10 | ResNet18 | DiffPure | 0.7666 | 0.5505 | 0.4568 | 0.5713 | 0.5389 | 0.46 | 0.3667 |
| CIFAR-10 | ResNet18 | APDDPM | 0.7729 | 0.5623 | 0.4639 | 0.5823 | 0.5483 | 0.4705 | 0.3542 |
| Tiny ImageNet | WideResNet28-10 | 无防御 | 0.6664 | 0.1234 | 0.0107 | 0.0743 | 0.0018 | 0.0576 | 0.0036 |
| Tiny ImageNet | WideResNet28-10 | ME-NET | 0.6316 | 0.1932 | 0.0931 | 0.2153 | 0.0506 | 0.1381 | 0.0365 |
| Tiny ImageNet | WideResNet28-10 | SOAP | 0.6086 | 0.1515 | 0.0708 | 0.1783 | 0.1033 | 0.0949 | 0.0127 |
| Tiny ImageNet | WideResNet28-10 | DiffPure | 0.6373 | 0.3191 | 0.3102 | 0.3883 | 0.2834 | 0.2701 | 0.2562 |
| Tiny ImageNet | WideResNet28-10 | APDDPM | 0.6383 | 0.3227 | 0.3164 | 0.3898 | 0.3078 | 0.2709 | 0.2585 |

表 5 在 CIFAR-10 与 Tiny ImageNet 上比较了不同对抗净化方法。在 CIFAR-10 与 ResNet18 上，ME-Net 的干净准确率最接近标准训练。APDDPM 在 $\epsilon=8/255$ 和 $\epsilon=16/255$ 两种预算的 AutoAttack 下均取得最高鲁棒准确率。在 Tiny ImageNet 与 WideResNet28-10 上，APDDPM 的干净准确率下降幅度最小，并在所报告的 PGD 与 AutoAttack 设置下取得最高鲁棒准确率。

我们还利用 DiffAttack 评估净化方法抵御自适应攻击的能力。在 4/255 和 8/255 两种扰动预算下，APDDPM 在四种评估设置中的三种取得最高准确率，而 DiffPure 在 CIFAR-10 的 8/255 设置中表现更好。

**表 6. 对抗净化算法的计算效率实验结果。**

| 净化方法 | ME-Net | SOAP | DiffPure | APDDPM |
|---|---:|---:|---:|---:|
| 训练时间（min） | 123.51 | 98.92 | 125.5 | 92.82 |
| 防御时间（s） | 15 | 0.09 | 0.05 | 0.045 |

表 6 报告 APDDPM 的训练时间为 92.82 min，单样本净化时间为 0.045 s。生成对抗样本和优化判别器增加了计算量，但 APDDPM 使用较轻量的扩散主干及较短的优化调度。在 CIFAR-10 上，DiffPure 使用基础宽度为 128、每个分辨率级别含 8 个残差块的 NCSN++ 分数模型。APDDPM 则使用初始宽度为 64、每一级含 2 个残差块的 U-Net，以及基础宽度为 32 的相对较小的判别器。这些差异解释了为什么 APDDPM 尽管具有额外的训练组件，却比 DiffPure 更快。

在所报告的设置下，APDDPM 在参与比较的净化方法中提供最强的整体鲁棒性。

### 4.4 将 APDDPM 应用于已训练模型

我们进一步将 APDDPM 应用于 Croce et al.（2021）中的目标模型。表 7 报告 CIFAR-10 和 CIFAR-100 上的结果。我们评估采用不同算法获得的鲁棒模型在由标准模型生成的对抗样本上的表现。$8/255$ 与 $16/255$ 表示攻击扰动预算。基线报告各模型未使用 APDDPM 时的表现，作为参考而不是竞争方法。

**表 7. APDDPM 在其他已训练模型上的实验结果。**

| 数据集 | 模型 | 干净 | PGD 8/255 | PGD 16/255 | AutoAttack 8/255 | AutoAttack 16/255 |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-10 | ResNet18 (Sehwag et al., 2022) | 0.8687 | 0.6674 | 0.4703 | 0.6612 | 0.3818 |
| CIFAR-10 | ResNet50 (Engstrom et al., 2019) | 0.8544 | 0.6753 | 0.4880 | 0.6979 | 0.4234 |
| CIFAR-100 | PreActResNet18 (Rade & Moosavi-Dezfooli, 2021) | 0.6203 | 0.3451 | 0.2023 | 0.3404 | 0.1424 |
| CIFAR-100 | WideResNet28-10 (Rebuffi et al., 2021) | 0.6221 | 0.3729 | 0.2271 | 0.3703 | 0.1654 |

将表 7 与表 2 和表 3 比较可见，标准准确率略有下降，下降范围为 0.0110 至 0.0561。在 PGD 下，鲁棒准确率的提升范围为 0.0009 至 0.3919；在 AutoAttack 下，提升范围为 0.0306 至 0.4121。因此，在这些实验中，APDDPM 以标准准确率的小幅降低为代价，提高了鲁棒准确率。

### 4.5 消融实验

我们开展消融实验，以评估 GAN、分类损失及对抗扰动的贡献。实验在 CIFAR-10 上使用 ResNet18，结果报告在表 8 中。“NG”表示在训练中移除 GAN，“NC”表示移除分类损失，“NA”表示排除对抗扰动，使扩散过程从干净样本而非对抗样本开始。

**表 8. APDDPM 的消融实验结果。**

| 方法 | 干净 | PGD 8/255 | PGD 16/255 | AutoAttack 8/255 | AutoAttack 16/255 |
|---|---:|---:|---:|---:|---:|
| NG | 0.7423 ± 0.0315 | 0.5561 ± 0.0324 | **0.4961 ± 0.0312** | 0.5321 ± 0.0321 | 0.5068 ± 0.0297 |
| NG+NC | 0.1135 ± 0.0115 | 0.0913 ± 0.0141 | 0.0904 ± 0.0125 | 0.1035 ± 0.0095 | 0.1029 ± 0.0138 |
| NG+NA | 0.1218 ± 0.0154 | 0.0953 ± 0.0136 | 0.0986 ± 0.0095 | 0.1042 ± 0.0115 | 0.0996 ± 0.0099 |
| NG+NC+NA | 0.1008 ± 0.0176 | 0.1172 ± 0.0121 | 0.1149 ± 0.0116 | 0.1028 ± 0.0106 | 0.0991 ± 0.0117 |
| APDDPM | **0.7729 ± 0.0039** | **0.5726 ± 0.0033** | 0.4921 ± 0.0041 | **0.5794 ± 0.0028** | **0.5532 ± 0.0048** |

在表 8 中，APDDPM 取得最高的标准准确率，并在四种攻击设置中的三种取得最高鲁棒准确率。在各消融变体中，NG 表现最好，而移除分类损失或对抗扰动会导致更大幅度的性能下降。这些比较表明，在所评估的配置中，这两个组件均对性能有所贡献。APDDPM 在大多数设置下也优于 NG，支持基于 GAN 的一致性约束的贡献。

**表 9. 在训练阶段使用不同攻击算法的实验结果。**

| 训练时攻击方法 | PGD 8/255 | PGD 16/255 | AutoAttack 8/255 | CW 8/255 |
|---|---:|---:|---:|---:|
| 标准准确率 | 0.7766 | 0.7352 | 0.8232 | 0.8052 |
| PGD-8/255 | 0.5560 | 0.5802 | 0.3974 | 0.4305 |
| PGD-16/255 | 0.5706 | 0.5138 | 0.4112 | 0.4456 |
| AutoAttack-8/255 | 0.4620 | 0.5951 | 0.2898 | 0.3159 |
| AutoAttack-16/255 | 0.4953 | 0.5302 | 0.2984 | 0.3458 |
| CW-8/255 | 0.6430 | 0.6419 | 0.6513 | 0.6615 |
| CW-16/255 | 0.6396 | 0.6304 | 0.6411 | 0.6327 |
| 训练时间（min） | 92.82 | 116.65 | 1307.62 | 2907.10 |
| 净化时间（s） | 0.045 | 0.0452 | 0.0461 | 0.0461 |

表 9 对比了使用不同攻击与扰动预算训练的净化模型。使用 8/255 的 AutoAttack 训练可得到最高干净准确率，但其鲁棒准确率低于使用其他对抗样本训练的情况。使用 8/255 的 Carlini & Wagner（CW）攻击训练，仅在相同预算的 CW 攻击下表现最佳，而抵御其他攻击时效果较差。

使用 PGD 训练的模型在所评估的多种攻击中表现良好。PGD-8/255 模型比 PGD-16/255 模型提供更好的整体平衡。最后两行报告总训练时间和每个对抗样本的平均净化时间。PGD-8/255 需要 92.82 min 进行训练，单样本净化耗时 0.045 s，两项均为四种训练配置中最低的数值。在所报告的攻击下，这一配置在干净准确率、鲁棒准确率与训练成本之间提供了良好的权衡。

![图6 净化迭代次数影响](assets/24/fig6.png)

**图 6. 净化步数对 CIFAR-10、CIFAR-100 和 Tiny ImageNet 的标准准确率与对抗鲁棒性（PGD 8/255 和 16/255）的影响。**

图 6 展示了净化迭代次数如何影响标准准确率与鲁棒准确率。子图 (a)、(b)、(c) 分别报告 ResNet18、PreActResNet18 和 ResNet50 的结果。大部分变化发生在最初的 5–7 次迭代中。第一次净化迭代（索引为 0）会降低标准准确率与鲁棒准确率，因为此时扰动估计仍不准确。随着迭代次数增加，估计得以改善，模型在标准准确率与鲁棒准确率之间达到更好的平衡。这些结果与通过迭代噪声估计移除对抗扰动、同时保持干净图像识别能力的做法一致。

## 5. 结论

本文提出 APDDPM，一种基于在 GAN 框架中训练的去噪扩散概率模型的对抗净化方法。APDDPM 学习估计对抗扰动残差，通过从分类器输入中减去最终估计值获得净化图像。判别器提供净化图像与干净图像之间的图像级一致性约束，而分类损失保留任务相关信息。CIFAR-10 上使用 ResNet18 的实验结果表明，APDDPM 在 PGD-8/255、PGD-16/255、AutoAttack-8/255 和 AutoAttack-16/255 下的鲁棒准确率分别达到 56.23%、46.39%、58.23% 和 54.83%，相比第二优方法最高提高 10.75 个百分点。一致性分析进一步表明，在 CIFAR-10 上，净化使 PSNR 从 12.00 dB 增至 18.94 dB，SSIM 从 0.6501 增至 0.8208；在 Tiny ImageNet 上，PSNR 从 12.79 dB 增至 18.67 dB，SSIM 从 0.7147 增至 0.8504。在所报告的设置下，APDDPM 净化一个样本需要 0.045 s。这些结果表明，APDDPM 在保持原始图像的像素级和结构一致性的同时提高了对抗鲁棒性。

APDDPM 仍存在一些局限。迭代扩散过程引入计算开销，其性能可能依赖于训练和推断时采用的攻击类型、扰动预算以及时间步设置。此外，当前评估仅限于图像分类数据集及有限的分类器架构。未来工作将研究更高效的采样方法，以及更广泛的威胁模型和任务。

## CRediT 作者贡献声明

**Dian Zhang：** 原始稿件撰写、方法学、概念构思；**Yunwei Dong：** 审阅与编辑、监督指导。

## 关于在稿件准备中使用生成式 AI 的声明

在准备本研究的过程中，作者使用 DeepSeek 改善英语语法。在使用该工具后，作者根据需要审查并编辑内容，并对出版物的内容承担全部责任。

## 利益冲突声明

作者声明，不存在可能被认为影响本文所报告研究的已知竞争性财务利益或个人关系。

## 致谢

本研究得到中国国家自然科学基金（项目编号 62606392 和 U2468203）的资助。

## 参考文献

> 保留原始英文书目信息及作者—年份格式，便于检索。原文参考文献中个别缺失年份、拼写等问题未自行更改。

Addepalli, S., Jain, S., Sriramanan, G., & Babu, R. V. (2022a). Scaling adversarial training to large perturbation bounds. In 17th ECCV (pp. 301–316). (vol. 13665).

Addepalli, S., Jain, S., & Venkatesh Babu, R. (2022b). Efficient and effective augmentation strategy for adversarial training. In NeurIPS (pp. 1488–1501). (vol. 35).

Augustin, M., Meinke, A., & Hein, M. (2020). Adversarial robustness on in- and out-distribution improves explainability. In 16th ECCV (pp. 228–245). (vol. 12371).

Chen, T., Liu, S., Chang, S., Cheng, Y., Amini, L., & Wang, Z. (2020). Adversarial robustness: From self-supervised pre-training to fine-tuning. In Proceedings of the IEEE/CVF conference CVPR (pp. 699–708).

Croce, F., Andriushchenko, M., Sehwag, V., Debenedetti, E., Flammarion, N., Chiang, M., Mittal, P., & Hein, M. (2021). RobustBench: A standardized adversarial robustness benchmark. In NeurIPS datasets and benchmarks.

Croce, F., & Hein, M. (2020). Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks. In 37th ICML (pp. 2206–2216). (vol. 119).

Cui, J., Tian, Z., Zhong, Z., Qi, X., Yu, B., & Hu, H. (2024). Decoupled Kullback-Leibler divergence loss. In Advances in neural information processing systems (NeurIPS).

Ding, R., Yong, L., Zhao, S., Nie, J., Chen, L., Liu, H., & Zhou, X. (2025). Progressive fine-to-coarse reconstruction for accurate low-bit post-training quantization in vision transformers. Neural Networks, 189, 107558. https://doi.org/10.1016/j.neunet.2025.107558

Engstrom, L., Ilyas, A., Salman, H., Santurkar, S., & Tsipras, D. (2019). Robustness (Python library). https://github.com/MadryLab/robustness

Gowal, S., Rebuffi, S., Wiles, O., Stimberg, F., Calian, D. A., & Mann, T. A. (2021). Improving robustness using generated data. In 34th NeurIPS (pp. 4218–4233).

Grathwohl, W., Wang, K., Jacobsen, J., Duvenaud, D., Norouzi, M., & Swersky, K. (2020). Your classifier is secretly an energy based model and you should treat it like one. In 8th ICLR.

He, K., Zhang, X., Ren, S., & Sun, J. (2016a). Deep residual learning for image recognition. In IEEE Conference on CVPR (pp. 770–778).

He, K., Zhang, X., Ren, S., & Sun, J. (2016b). Identity mappings in deep residual networks. In Computer vision - ECCV 2016 - 14th European conference, Amsterdam, the Netherlands, October 11–14, 2016, proceedings, Part IV (pp. 630–645). (vol. 9908). Lecture Notes in Computer Science.

He, W., Cai, X., Yu, Y., Lai, Y., & Yuan, X. (2026). IDMM-IDS: An efficient and robust intrusion detection system for the IoT based on the inverted Dirichlet mixture model. Neural Networks, 193, 108002. https://doi.org/10.1016/j.neunet.2025.108002

Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. In 33rd NeurIPS.

Huang, Y., Liu, Q., Wang, J., Feng, R., & Wang, Y. (2023). Balance, imbalance, and rebalance: Understanding robust overfitting from a minimax game perspective. In Advances in neural information processing systems (NeurIPS).

Huynh-Thu, Q., & Ghanbari, M. (2008). Scope of validity of PSNR in image/video quality assessment. Electronics Letters, 44(13), 800–801. https://doi.org/10.1049/el:20080522

Kang, M., Song, D., & Li, B. (). DiffAttack: Evasion attacks against diffusion-based adversarial purification. In A. Oh, T. Naumann, A. Globerson, K. Saenko, M. Hardt, & S. Levine (Eds.), Advances in neural information processing systems 36, NeurIPS (2023).

Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. Technical report. University of Toronto, Toronto, Canada. https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf.

Kuzina, A., Welling, M., & Tomczak, J. M. (2022). Alleviating adversarial attacks on variational autoencoders with MCMC. In NeurIPS.

Lei, C. T., Yam, H. M., Guo, Z., Qian, Y., & Lau, C. P. (2025). Instant adversarial purification with adversarial consistency distillation. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition (CVPR).

Li, X., Sun, W., Chen, H., Li, Q., He, Y., Shi, J., & Hu, X. (2025). Adbm: Adversarial diffusion bridge model for reliable adversarial purification. In International conference on learning representations (ICLR).

Liu, Z., Cai, G., & Han, H. (2026). Robust self-organizing fuzzy neural network with data immunity evaluation for industrial process modeling. Neural Networks, 197, 108504. https://doi.org/10.1016/j.neunet.2025.108504

Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. In 6th ICLR, April 30, - May 3.

Mao, C., Zhong, Z., Yang, J., Vondrick, C., & Ray, B. (2019). Metric learning for adversarial robustness. In Advances in neural information processing systems (pp. 478–489). (vol. 32).

Nichol, A. Q., & Dhariwal, P. (2021). Improved denoising diffusion probabilistic models. In 38th ICML (pp. 8162–8171). (vol. 139). Proceedings of Machine Learning Research.

Nie, W., Guo, B., Huang, Y., Xiao, C., Vahdat, A., & Anandkumar, A. (2022). Diffusion models for adversarial purification. In ICML (pp. 16805–16827). (vol. 162).

Papernot, N., Mcdaniel, P., Jha, S., Fredrikson, M., Celik, Z. B., & Swami, A. (2015). The limitations of deep learning in adversarial settings. 2016 IEEE European Symposium on Security and Privacy (EuroS&P), (pp. 372–387). https://api.semanticscholar.org/CorpusID:7004303

Park, M., Park, C., Lim, S., Koo, M., Lee, H., Ro, W. W., & Kim, S. (2025). Adversarial purification via super-resolution and diffusion. In IEEE International conference on computer vision (ICCV).

Pei, G., Ma, K., Sun, Y., Xu, Q., & Huang, Q. (2025). Diffusion-based adversarial purification from the perspective of the frequency domain. Spotlight.

Rade, R., & Moosavi-Dezfooli, S.-M. (2021). Helper-based adversarial training: Reducing excessive margin to achieve a better accuracy vs. robustness trade-off. In ICML 2021 Workshop on adversarial machine learning.

Rebuffi, S.-A., Gowal, S., Calian, D. A., Stimberg, F., Wiles, O., & Mann, T. (2021). Fixing data augmentation to improve adversarial robustness. arXiv:2103.01946.

Rice, L., Wong, E., & Kolter, J. Z. (2020). Overfitting in adversarially robust deep learning. In 37th ICML (pp. 8093–8104). (vol. 119).

Samangouei, P., Kabkab, M., & Chellappa, R. (2018). Defense-GAN: Protecting classifiers against adversarial attacks using generative models. In 6th ICLR.

Sehwag, V., Mahloujifar, S., Handina, T., Dai, S., Xiang, C., Chiang, M., & Mittal, P. (2022). Robust learning meets generative models: Can proxy distributions improve adversarial robustness? In 10th ICLR.

Song, Y., Kim, T., Nowozin, S., Ermon, S., & Kushman, N. (2018). Pixeldefend: Leveraging generative models to understand and defend against adversarial examples. In 6th ICLR.

Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2020). Score-based generative modeling through stochastic differential equations. arXiv:2011.13456.

Szegedy, C., Zaremba, W., Sutskever, I., Bruna, J., Erhan, D., Goodfellow, I. J., & Fergus, R. (2014). Intriguing properties of neural networks. In 2nd ICLR, April 14–16.

Talafha, S., Rekabdar, B., Mousas, C., & Ekenna, C. (2022). Biologically inspired variational auto-encoders for adversarial robustness. In The international conference on deep learning, big data and blockchain (DBB 2022) (pp. 79–93). (vol. 541). https://doi.org/10.1007/978-3-031-16035-6_7

Wang, J., Huang, Y., Feng, R., Liu, Q., & Wang, Y. (2025). Failure cases are better learned but boundary says sorry: Facilitating robust perception adversarial training. In Proceedings of the IEEE/CVF international conference on computer vision (ICCV).

Wang, Y., Ye, Q., Liu, L., Liang, Z., & Hu, H. (2026). Robust alignment: Harmonizing clean accuracy and adversarial robustness in adversarial training. https://api.semanticscholar.org/CorpusID:287874398.

Wang, Z., & Bovik, A. C. (2009). Mean squared error: Love it or leave it? A new look at signal fidelity measures. IEEE Signal Processing Magazine, 26(1), 98–117. https://doi.org/10.1109/MSP.2008.930649

Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. IEEE Transactions on Image Processing, 13(4), 600–612. https://doi.org/10.1109/TIP.2003.819861

Wang, Z., Pang, T., Du, C., Lin, M., Liu, W., & Yan, S. (2023). Better diffusion models further improve adversarial training. In International conference on machine learning (ICML).

Willmott, C. J., & Matsuura, K. (2005). Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. Climate Research, 30, 79–82. https://doi.org/10.3354/cr030079

Xu, L., & Zhai, J. (2024). Generating adversarial examples with collaborative generative models. International Journal of Information Security, 23, 1077–1091. https://doi.org/10.1007/s10207-023-00780-1.

Yang, R., Cao, T.-J., Chen, X.-Q., & Zhang, F.-R. (2021). A novel and universal GAN-based countermeasure to recover adversarial examples to benign examples. Computers & Security, 111, 102457. https://doi.org/10.1016/j.cose.2021.102457.

Yang, R., Sun, Q., Cai, J., & Yu, J. (2025a). ADoP: A universal, robust, efficient, and plug-and-play adversarial example detector. In 2025 IEEE International Conference on Multimedia and Expo (ICME) (pp. 1–6). https://doi.org/10.1109/ICME59968.2025.11208993.

Yang, R., Sun, Q., Cao, H., Shen, C., Cai, J., & Rong, D. (2025b). 1 + 1 > 2: A dual-function defense framework for adversarial example mitigation. IEEE Transactions on Information Forensics and Security, 20, 4121–4136.

Yang, R., Sun, Q., Cao, H., Lin, K., & Shen, C. (2026). RES-PDF: A random, ensemble, and simultaneous purification-detection framework for adversarial example mitigation. Neurocomputing, 674, 132870.

Yoon, J., Hwang, S. J., & Lee, J. (2021). Adversarial purification with score-based generative models. In ICML (pp. 12062–12072).

Zagoruyko, S., & Komodakis, N. (2016). Wide residual networks. In BMVC.

Zhang, H., Yu, Y., Jiao, J., Xing, E. P., Ghaoui, L. E., & Jordan, M. I. (2019). Theoretically principled trade-off between robustness and accuracy. In 36th ICML, 9–15 June (pp. 7472–7482). (vol. 97).

Zhu, K., Hu, X., Wang, J., Xie, X., & Yang, G. (2023). Improving generalization of adversarial training via robust critical fine-tuning. In IEEE/CVF International conference on computer vision (ICCV) (pp. 4401–4411). IEEE. https://doi.org/10.1109/ICCV51070.2023.00408

Zollicoffer, G., Vu, M. N., Nebgen, B., Castorena, J., Alexandrov, B., & Bhattarai, M. (2025). LoRID: Low-rank iterative diffusion for adversarial purification. In Proceedings of the AAAI conference on artificial intelligence (AAAI) (pp. 23081–23089). (vol. 39).

---

## 译者注：方法理解与复现时需要核验的问题（非原文）

### 核心思路

APDDPM 的主要目标并不是让扩散网络直接生成一张干净图像，而是估计扰动 $N_e$，再从原始输入中减去该估计值。它的三个训练约束分别对应像素一致性、分类输出一致性和 GAN 判别器提供的分布一致性。判别器在训练时发挥作用，算法 2 的测试流程不需要判别器。

### 原文中的细节与局限

1. **训练数据的构造顺序。** 图 1 的示意箭头为先生成对抗图像再逐渐加噪，而正文公式为先对干净图像执行加噪与缩放、再加上未缩放的 $\delta$；两种操作一般并不等价。算法 1 第 3 行又先使用了第 5 行才定义的 $x_0$。译稿保留原图、原式和原行序；实际实现需要对照作者代码。
2. **损失与残差估计的含义。** 式（1）写作求和而非显式均值，原文仍称其为 MSE。若 $x_0=x+\delta$，则式（1）等价于 $\sum(N_e-\delta)^2$（此为译者代数推导，不是原文额外编号公式）。因此，它的直接监督目标是对抗扰动残差；并非简单要求网络预测所有高斯噪声。GAN 判别器提供真假分布约束，但不能仅凭较小判别器损失保证与某一张对应干净图像逐像素一致。
3. **训练与推断的输入差异。** 训练时网络接收 $\operatorname{Concat}(x_t,z)$，测试时接收 $\operatorname{Concat}(x_{\mathrm{in}},N_e)$。论文没有充分解释这两种输入分布如何对应。第 4.1 节的 $T=130$ 和图 6 中 0–10 的迭代索引之间的具体映射也有待通过代码确认。
4. **评估协议。** 表 5 包含专门针对扩散净化的 DiffAttack，自适应攻击结果比只报告普通攻击更值得关注；但本文没有详述完整随机防御链路中所有评估的梯度处理、随机性控制和超参数。尤其表 7 明确使用标准模型生成的对抗样本，不能直接视为对每个目标防御的端到端白盒评估。表 1 未明确给出图像一致性实验的攻击预算，因此不宜直接与其他表的范数约束作数值等价比较。
5. **消融的边界。** 表 8 中 NG 在 PGD-16/255 下的均值略高于完整方法，GAN 并非在全部设置下都有提升。另外，NC、NA 是在移除 GAN 后进一步移除的组件，不能把这些结果直接当作仅移除一个模块的独立消融。
6. **适用范围。** 论文实验使用 CIFAR-10、CIFAR-100 与 Tiny ImageNet，没有在 SAR 数据集上验证。对 SAR 而言，残差估计是否误将正常散斑、强散射点和结构细节当作对抗扰动，需要另行实验验证。

原论文提及代码仓库中的补充材料，但上传的 PDF 不含独立补充材料；本译稿不补写未提供的内容。原图内部英文及参考文献保留原始语言，未进行独立出版级双人校译。
