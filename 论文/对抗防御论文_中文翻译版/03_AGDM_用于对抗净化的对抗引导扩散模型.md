# 用于对抗净化的对抗引导扩散模型（AGDM）

> **英文题名**：*Adversarial Guided Diffusion Models for Adversarial Purification*  
> **作者**：Guang Lin、Zerui Tao、Jianhai Zhang、Toshihisa Tanaka、Qibin Zhao  
> **期刊**：*Neural Networks*，191（2025），107705；DOI：`10.1016/j.neunet.2025.107705`。  
> **原始 PDF**：12 页，含数学推导、算法、实验、附录 A—E 和参考文献。  
> **译文说明**：原文的 $x'$, $x_t$, $t^*$, $c_\phi$, $\mu_\theta$, $\sigma_t^2$, $s$, $\lambda$, $\mathcal D$ 等符号及原公式编号保留。对于 PDF 排版中的疑似下标／符号问题，原稿页面备份可直接用于核对。

## 摘要

基于扩散模型（Diffusion Model，DM）的对抗净化（Adversarial Purification，AP）已被证明是一种有力的防御方法，能够去除对抗扰动并生成安全的净化样本。原则上，预训练扩散模型只能保证净化结果服从与训练数据相同的总体分布，却可能无意间破坏输入样本的**语义信息**，进而使净化后的样本被错误分类。近期的研究尝试通过引导扩散技术，在去除扰动的同时保留语义。但已有引导通常依赖净化样本与加噪样本之间的距离度量，因而可能把对抗扰动也保留在最终图像中。为了进一步释放扩散净化的鲁棒性潜力，本文提出一种**对抗引导扩散模型（AGDM）**。该方法引入新的对抗引导：引导包含足够的语义信息，但不显式利用对抗扰动本身。作者通过对抗训练获得辅助神经网络，在潜在表示空间而非像素值空间中度量样本距离，构建所需引导。在 CIFAR-10、CIFAR-100 与 ImageNet 上的大量实验表明，所提出的方法能够同时保持语义信息并清除对抗扰动。进一步比较表明，它显著改善了现有扩散净化方法的鲁棒性，在 CIFAR-10 上平均鲁棒准确率提升最高可达 **7.30%**。

**关键词**：对抗鲁棒性；对抗防御；对抗净化；扩散模型。

## 1. 引言

研究早已表明，深度神经网络容易受到精心设计的对抗样本攻击，可能导致严重后果。为了抵御对抗样本，研究者提出了各种防御技术。具有代表性的是**对抗训练（AT）**：通过对抗样本重新训练 DNN，使其对训练中出现的攻击类型具有鲁棒性。然而，对于未在训练阶段出现的攻击类型，AT 模型通常缺乏足够防御能力。

另一条路线是**对抗净化（AP）**。该方法通常依靠预训练生成模型，在干净或被攻击的输入进入分类器前，先清除潜在对抗扰动。与 AT 不同，AP 作为输入预处理步骤，不要求重新训练下游分类器，并且有望应对训练阶段未见过的攻击，因此被认为是 AT 的一种有效替代路线。

近年来，扩散模型凭借正向过程逐步加入高斯噪声、反向过程逐步去噪生成高质量图像的能力而受到关注。Nie 等人以及 Yoon 等人率先将预训练扩散模型用于对抗净化，相关研究亦进行了理论分析。通常，扩散净化首先对干净或对抗输入加入若干时间步的高斯噪声，然后通过逆向过程去除包括对抗扰动在内的噪声，生成净化结果。

尽管基于扩散的 AP 在未知攻击下可以获得较好的鲁棒性和泛化能力，但已有研究发现，预训练扩散模型并不能保证恢复后的图像与原始图像具有相同的语义信息。随着正向加噪时间步数增加，对抗扰动被逐渐破坏的同时，图像的语义也可能被严重损伤，最终生成的图像甚至可能完全不同于预期的干净图像。**扩散模型能够保证生成样本属于训练数据分布，但不必然保证它仍属于输入样本的原始类别。**

![图 1｜扩散净化的语义保持问题以及 AGDM 与已有方法比较](assets/03/图1-扩散净化示意.png)

*图 1　扩散净化示意（原文图 1）。原文为便于比较设置了 400 个时间步：正向加噪可降低对抗扰动，却可能使无引导或不适当引导的方法发生语义漂移；本文方法力求在去噪后保持原类别语义。*

解决这一问题，一种思路是采用 AToP [Lin et al., 2024]，使用对抗样本与对应真实标签微调扩散模型，但计算开销较大；另一种思路是不微调扩散模型，而在反向过程引入**引导机制**，使生成结果尽量保留原图语义。然而，已有方法往往基于净化样本与对抗或加噪样本在像素空间的距离设计引导。由于加噪样本仍含有对抗扰动信息，强制净化结果与其在像素级别接近，也可能把扰动保留下来，因而鲁棒性并不理想。

这使得扩散净化陷入难题：**既要清除对抗扰动，又要避免破坏输入语义**。本文提出问题：能否在保留语义信息的同时有效清除扰动，从而进一步增强扩散净化对对抗攻击的鲁棒性？

作者提出 **AGDM**，在反向去噪过程中注入一种新的**对抗引导**。大幅度高斯噪声有助于“冲洗掉”对抗扰动，却可能严重降低图像视觉质量；直接用普通扩散模型去噪，即便能够产生高质量图像，也可能改变语义类别。AGDM 利用经过对抗训练的辅助神经网络来提供更鲁棒的语义表示：比较潜在表示而非像素距离，尽量避免从对抗输入重新引入攻击扰动，同时使净化图像保留正确类别信息。作者通过 CIFAR-10、CIFAR-100、ImageNet、不同攻击及分类器的实验验证这一方法。

本文的核心贡献可归纳为：提出不直接依赖对抗像素信息的对抗引导扩散模型；通过对抗训练辅助网络提供鲁棒语义指导；在多种攻击和数据集上系统评估其准确率、未知攻击泛化与更严格的自适应攻击鲁棒性。

## 2. 预备知识

### 2.1 对抗训练与对抗净化

设分类器为 $f_\gamma$，输入为 $x$，真实输出为 $y$。对抗攻击旨在寻找添加到输入上的扰动 $\delta$，使得分类器输出偏离正确类别。其常见形式是在一定约束下最大化损失。对抗训练通过在训练过程中主动生成对抗样本，并要求分类器对这些输入仍正确预测，以提高特定威胁模型下的鲁棒性。

对抗净化则学习一个净化映射 $g_\theta$，将被攻击输入 $x+\delta$ 送入分类器 $f_\gamma$ 之前先转换为净化样本，目标是使最终分类与干净样本一致，即：

$$\boxed{f_\gamma\big(g_\theta(x+\delta)\big)=f_\gamma(x)}$$

注意，净化方法**不必**满足逐像素完全恢复 $g_\theta(x+\delta)=x$。只要能保留对正确分类至关重要的语义信息，就可能实现鲁棒分类。作为即插即用模块，$g_\theta$ 通常通过预训练生成模型获得，原则上可以与不同下游分类器组合。

### 2.2 扩散模型

扩散模型通常包含两个过程：**正向扩散**逐步向图像加入高斯噪声，直至图像接近随机噪声；**反向生成**则从噪声开始逐步去噪，恢复生成图像。

在去噪扩散概率模型（DDPM）中，给定 $x_0\sim q(x_0)$，正向过程包含 $T$ 步，任意第 $t$ 步都可以直接从以下条件分布采样：

$$q(x_t\mid x_0)=\mathcal N\left(x_t;\sqrt{\bar\alpha_t}\,x_0,(1-\bar\alpha_t)\mathbf I\right),\qquad \bar\alpha_t=\prod_{s=1}^{t}\alpha_s,$$

其中 $\alpha_s$ 是噪声调度超参数。反向过程从 $x_T\sim\mathcal N(0,\mathbf I)$ 开始，使用训练得到的 U-Net 噪声预测器 $\epsilon_\theta$ 逐步恢复 $x_0$。典型训练目标为：

$$\boxed{L(\theta)=\mathbb E_{t,x_0,\epsilon}\left[\left\|\epsilon-\epsilon_\theta\left(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,t\right)\right\|_2^2\right],\quad\epsilon\sim\mathcal N(0,\mathbf I).}$$

正向加噪可以采用闭式公式一次采样到第 $t$ 步；反向生成则通常需要迭代多个时间步，因此扩散模型相较许多生成模型存在明显的计算耗时问题。

## 3. 方法

### 3.1 为什么需要对抗引导

![图 2｜正向扩散、反向扩散及类别语义漂移的概念图](assets/03/图2-AGDM流程.png)

*图 2　正向与反向扩散示意（原文图 2）。不同颜色的点表示不同类别分布；红色五角星表示一个输入样本在攻击、加噪与净化过程中的状态。*

作者参考已有研究绘制了图 2：最初，攻击将红色五角星从正确类别分布移动到错误类别分布，使分类器产生误判；接着，高斯噪声扩散使数据分布逐渐变得模糊；最后，反向去噪清除高斯噪声和对抗扰动，理想情况下应把红星带回原来的干净数据分布。但如果**没有引导**或**引导不恰当**，生成结果虽然仍处于某个干净数据分布，却可能属于错误类别。

Wang 等人 [2022] 在假设对抗分布与干净分布接近的情况下，使用净化图像与对抗图像之间的均方误差构造引导。这有助于在正向步数较大时避免生成完全不同的图像，却也可能使净化结果过度贴近对抗图像，连对抗扰动也一并保留下来。Bai 等人 [2024] 进一步引入对比损失，使相邻去噪时间步的样本 $x_{t-1}$ 与 $x_t$ 保持相似；但仍使用像素值之间的距离，因此也可能保留一部分扰动。

本文的关键假设是：**净化图像不应该被强迫服从对抗输入的像素级分布；引导也不应显式依赖对抗扰动信息。** 作者因此考虑在对抗输入与净化输入的**鲁棒表示空间**中构造引导。即使两个样本的高层表示相似，也不意味着其像素必须相似，这有利于保留语义而不复制对抗扰动。

### 3.2 对抗引导扩散模型

与基于像素相似度的已有引导扩散不同，AGDM 在反向生成时引入对抗训练得到的辅助网络所提供的引导。根据分类器引导扩散的思想，作者将净化过程的条件反向分布写为：

$$\boxed{p_{\theta,\phi}(x_{t-1}\mid x_t,y,x')\propto p_\theta(x_{t-1}\mid x_t)\,p_\phi(x'\mid x_t)\,p_\phi(y\mid x_t).}\tag{1}$$

其中 $x'$ 为对抗输入，$y$ 表示用于保留类别信息的预测类别概率。该分解假设：给定当前时刻状态 $x_t$ 时，类别信息 $y$ 与对抗输入 $x'$ 条件独立。$p_\theta(x_{t-1}\mid x_t)$ 是预训练扩散模型得到的**无条件反向过程**；$p_\phi(x'\mid x_t)$ 可以理解为：当前状态经过净化后得到与 $x'$ 在**语义信息**上相似的干净样本的概率；$p_\phi(y\mid x_t)$ 表示净化结果应保留与 $y$ 相近的类别预测概率。

为度量语义相似性而不显式引入像素级对抗扰动，作者引入辅助神经网络 $c_\phi$，将样本映射到更适合分类的潜在表示空间。于是，将以下启发式概率近似用于语义引导：

$$\boxed{p_\phi(x'\mid x_t)\propto\exp\left[-\mathcal D\big(c_\phi(x'),c_\phi(x_t)\big)\right].}\tag{2}$$

这里，$\mathcal D(\cdot,\cdot)$ 是度量两个潜在表示之间差异的距离函数。反向过程中，模型尝试提高 $p_\phi(x'\mid x_t)$，等价于减小 $\mathcal D(c_\phi(x'),c_\phi(x_t))$。由于先经过 $c_\phi$ 转换，潜在表示接近不必意味着像素接近，因此可以在保留语义的同时减少对对抗扰动的复制。

实际净化时无法获得输入的真实标签，因而无法直接计算关于真实 $y$ 的条件概率。作者采用辅助网络产生的类别后验近似：

$$p_\phi(y\mid x_t)=\operatorname{softmax}(c_\phi(x_t)).$$

在 DDPM 中，预训练反向核为高斯分布：

$$p_\theta(x_{t-1}\mid x_t)=\mathcal N\left(x_{t-1};\mu_\theta(x_t,t),\sigma_t^2\mathbf I\right).$$

记 $\mu:=\mu_\theta(x_t,t)$、$\Sigma:=\sigma_t^2\mathbf I$。原文式 (3) 将对应高斯项的对数写作：

$$\boxed{\log p_\theta(x_{t-1}\mid x_t)=-\frac12(x_t-\mu)^\top\Sigma^{-1}(x_t-\mu)+C_1.}\tag{3}$$

其中 $C_1$ 是相对于相应求导变量的常数。**校注**：原文式 (3) 左侧条件分布中的随机变量为 $x_{t-1}$，二次型却排版为 $(x_t-\mu)$，建议复现时对照原版第 4 页及标准高斯对数密度核验；这里不无依据地更改作者已刊发公式。

对式 (1) 的第二项进行一阶泰勒展开，原文写为：

$$\boxed{\begin{aligned}
\log p_\phi(x'\mid x_t)&\approx\log p_\phi(x'\mid x_t)\big|_{x_t=\mu}+(x_t-\mu)^\top\nabla_{x_t}\log p_\phi(x'\mid x_t)\big|_{x_t=\mu}\\
&=(x_t-\mu)^\top\nabla_{x_t}\mathcal D\big(c_\phi(x'),c_\phi(x_t)\big)+C_2.
\end{aligned}}\tag{4}$$

其中 $C_2$ 是常数。**校注**：由于式 (2) 的指数包含负号，式 (4) 的距离项在直接求导时应特别注意符号；正式实现应结合原文式 (7) 的采样均值与附录 A 的推导核对，不擅自修复原文排印。

同理，对第三个条件概率项展开：

$$\boxed{\begin{aligned}
\log p_\phi(y\mid x_t)&\approx\log p_\phi(y\mid x_t)\big|_{x_t=\mu}+(x_t-\mu)^\top\nabla_{x_t}\log p_\phi(y\mid x_t)\big|_{x_t=\mu}\\
&=(x_t-\mu)^\top g+C_3,
\end{aligned}}\tag{5}$$

其中 $g=\nabla_{x_t}\log p_\phi(y\mid x_t)=\nabla_{x_t}c_\phi(x_t)$，$C_3$ 为常数（该处符号按作者表述保留）。将式 (3)—(5) 代入式 (1)，可得到对抗引导下调整后的反向概率：

$$\boxed{\log p_{\theta,\phi}(x_{t-1}\mid x_t,y,x')=\log p(z)+C_4,}\tag{6}$$

其中 $C_4$ 为常数，而随机变量 $z$ 服从高斯分布：

$$\boxed{z\sim\mathcal N\left(\mu+\Sigma g-\Sigma\nabla_{x_t}\mathcal D\big(c_\phi(x'),c_\phi(x_t)\big),\Sigma\right).}\tag{7}$$

这说明所提出的引导可以理解为对反向扩散**高斯均值的偏移**：$+\Sigma g$ 推动净化结果保留类别预测信息，$-\Sigma\nabla\mathcal D$ 则推动当前净化状态在辅助网络表示空间中与输入语义保持相近。完整推导参见附录 A.1。作者指出，以上推导面向 DDPM，也可以延伸到连续时间扩散模型，详见附录 A.2。

### 3.3 基于 AGDM 的对抗净化

给定对抗输入 $x'$，首先添加正向高斯噪声，直接采样到第 $t^*$ 步：

$$\boxed{x_{t^*}=\sqrt{\bar\alpha_{t^*}}\,x'+\sqrt{1-\bar\alpha_{t^*}}\,\epsilon,\qquad \epsilon\sim\mathcal N(0,\mathbf I).}\tag{8}$$

随后从 $t^*$ 逐步反向采样到 $t=0$，每步通过式 (7) 所示的引导高斯分布生成 $x_{t-1}$，最终获得净化结果 $x_0$。作者额外引入尺度系数 $s$ 来调整引导强度，该系数可视为条件分布 $p_\phi(x'\mid x_t)^s p_\phi(y\mid x_t)^s$ 中的温度参数。

由于训练专门针对加噪状态的引导网络较为困难，作者在实践中使用在干净图像上训练的引导近似，即将相应概率项近似为 $p_\phi(x'\mid x)^s p_\phi(y\mid x)^s$。虽然这种近似在实验中有效，但作者指出仍有必要在未来从理论上对其进行更完整的解释。

**算法 1：AGDM 对抗净化过程**（保留原文各项与符号）：

```text
给定：预训练扩散模型 (μθ(x_t,t), σ_t² I)、辅助网络 cφ、引导尺度 s
输入：对抗样本 x'；正向扩散时间 t*
1. 使用式 (8) 得到 x_(t*)：
   x_(t*) = sqrt(ᾱ_(t*)) x' + sqrt(1-ᾱ_(t*)) ε，ε~N(0,I)
2. for t = t*, t*-1, ..., 1:
3.     μ, Σ ← μθ(x_t,t), σ_t² I
4.     # 普通扩散净化：x_(t-1) ~ N(μ,Σ)
5.     # 本文对抗引导净化：
       x_(t-1) ~ N(μ + sΣg - sΣ∇_(x_t) D(cφ(x'),cφ(x_t)), Σ)
6. end for
7. 返回净化图像 x_0
```

为了训练辅助网络 $c_\phi$，作者借鉴 TRADES，联合使用**干净样本分类损失**与**干净—对抗表示差异损失**：

$$\boxed{\min_\phi\mathbb E_{p_{\mathrm{data}}(x,y)}\left[\mathcal L(c_\phi(x),y)+\lambda\max_{\lVert\delta\rVert\le\varepsilon}\mathcal D\big(c_\phi(x),c_\phi(x')\big)\right].}$$

其中 $x,y$ 分别为干净图像及其真实标签，$x'$ 是对抗样本，$\lambda$ 为权重超参数。差异项使网络学习对对抗扰动不敏感的表示，以降低恢复过程中重新引入扰动信息的风险；分类损失则促使表示保留更多类别语义。

## 4. 相关工作

### 4.1 对抗鲁棒性

针对对抗攻击，已有大量提高 DNN 鲁棒性的方法。TRADES [Zhang et al., 2019] 将分类损失与分布差异损失结合，通过对抗训练增强分类器鲁棒性。AToP [Lin et al., 2024] 使用对抗训练微调预训练生成式净化器，使其更适合鲁棒分类任务。与 TRADES **直接优化分类器**、AToP **优化净化器**不同，本文使用 TRADES 类损失训练辅助神经网络，为扩散净化提供对抗引导。这样既避免对整个扩散模型进行代价巨大的对抗训练，又可以增强对未知攻击的防御能力。

### 4.2 基于扩散模型的对抗净化

DiffPure 及早期得分模型净化方案证明了扩散生成过程在鲁棒分类中的有效性。随后研究引入输入—输出像素距离以及相邻扩散步骤间对比损失，以保留语义，但都可能因为像素相似性约束而部分保留对抗扰动。本文从对抗训练辅助网络得到的**潜在表示**中度量距离，避免直接依赖像素级对抗信息。另一条研究路线使用分类器置信度直接引导扩散净化，但如果攻击者能够获知用于引导的分类器信息，置信度本身也可能被对抗样本操纵。AGDM 则通过对抗训练使辅助网络提供更鲁棒的引导。

## 5. 实验

论文在 CIFAR-10、CIFAR-100 和 ImageNet 上，通过多种攻击和分类器对方法进行评估。比较对象包括对抗训练（AT）与对抗净化（AP）方法。除常用攻击外，还使用针对随机／迭代净化防御的更强自适应攻击，以避免过于乐观的鲁棒性结论。

### 5.1 实验配置

**攻击方法**：采用 AutoAttack 的 $L_\infty$ 与 $L_2$ 威胁模型；为了考察非 $L_p$ 范数约束的未知攻击泛化，使用空间变换攻击 StAdv；并根据 Lee 与 Kim 的建议采用 PGD+EOT 更严格地检验扩散净化防御。详细攻击参数参见附录 C。

**数据集与分类器**：CIFAR-10、CIFAR-100、ImageNet；使用包括 ResNet、WideResNet 在内的预训练分类器。

**指标**：对干净样本计算**标准准确率**（Standard Accuracy），对攻击样本计算**鲁棒准确率**（Robust Accuracy）。由于组合多种攻击和净化机制的测试代价较大，作者沿用 DiffPure 的设置，从原始数据集中随机选择 **512 张样本**进行部分实验评估。

**训练参数与设备**：默认正向扩散步数 $t^*=70$，引导尺度 $s=1.0$，训练损失权重 $\lambda=6.0$；除另有说明，均采用这组超参数。实验使用搭载 24 GB 显存的 NVIDIA A5000 GPU，CUDA 11.7 和 PyTorch。

### 5.2 与现有 AT、AP 方法的比较

作者在 RobustBench 方法集合下比较 AutoAttack $L_\infty$ 和 $L_2$ 威胁模型的防御效果。原文表 1、2、3 分别报告 CIFAR-10 在 $L_\infty$、CIFAR-10 在 $L_2$，以及 CIFAR-100 在 $L_\infty$ 条件下的标准准确率和鲁棒准确率。表中还区分是否使用额外训练数据（以及是否使用额外合成数据）。

核心结果为：在 CIFAR-10、$L_\infty$，$\varepsilon=8/255$ 条件下，AGDM 标准准确率 **90.82%**、鲁棒准确率 **78.12%**；在 CIFAR-10、$L_2$，$\varepsilon=0.5$ 条件下，标准准确率 **90.82%**、鲁棒准确率 **86.84%**；在 CIFAR-100、$L_\infty$ 条件下，标准准确率 **69.73%**、鲁棒准确率 **46.09%**。论文表 4 对无引导 DiffPure、已有引导方法及 AGDM 进行横向比较：三种条件下，无引导方法分别为 **70.64 / 78.58 / 42.19**，已有引导方法分别为 **73.05 / 83.13 / 40.62**，AGDM 则为 **78.12 / 86.84 / 46.09**。这些比较表明对抗引导能够提高扩散净化的鲁棒准确率。

### 5.3 面对未见过的攻击

作者进一步在 CIFAR-10 上比较由不同威胁模型训练的 AT 方法与 AP 方法应对未知攻击的表现，实验包含 $L_\infty$、$L_2$ 和 StAdv 等条件。传统 AT 往往对训练时采用的特定攻击类型较为有效，但在其他攻击类型下可能明显退化。对多个攻击同时开展 AT 虽然可以增强平均性能，但不同威胁模型之间的内在差异也使训练变得复杂，且每种具体攻击下并不一定都达到最好性能。

对比之下，AP 对未知攻击具有更好的泛化潜力，且不会大幅损害标准准确率。实验表 5 显示，在 WideResNet-28-10 下，AGDM 的标准准确率为 **89.3%**，面对三类攻击的鲁棒准确率分别达到 **78.1%（$L_\infty$）**、**79.6%（$L_2$）** 和 **59.4%（StAdv）**，平均鲁棒准确率 **72.4%**。作为比较，DiffPure 分别为 **70.0% / 70.9% / 55.0%**，平均 **65.3%**；AToP 平均 **67.0%**。与最佳 AT 方法比较，论文报告 AGDM 标准准确率提高 **6.1** 个百分点；相较表现次佳的 AP 方法，其平均鲁棒准确率提高 **5.4** 个百分点。

### 5.4 扩散净化的严格鲁棒性评估

近期研究发现，基于扩散的防御可能在采用不充分的攻击评价时表现得异常强大，因而需要使用 **PGD+EOT** 等更强的自适应攻击进行评估。以往许多方法由于直接计算完整净化过程梯度需要大量显存，尚未充分接受 PGD+EOT 检验。新的评估方法改进了攻击流程，使其能够更完整地评估扩散净化防御。

作者指出，在 CIFAR-10 上，DiffPure 面对 AutoAttack 时曾报告 $L_\infty$ 鲁棒准确率 **70.64%**，但在 PGD+EOT 下只有 **46.84%**，这种显著差异说明单凭某一种攻击得出的鲁棒性结论可能值得怀疑。相比之下，在 WideResNet-28-10 下，AGDM 对 $L_\infty$ PGD+EOT 的鲁棒准确率为 **64.06%**，对 $L_2$ PGD+EOT 为 **85.55%**，分别比当时次佳方法高 **8.24** 与 **1.96** 个百分点。对 WideResNet-70-16 的实验也显示类似趋势。ImageNet 的 ResNet-50、$L_\infty$（$\varepsilon=4/255$）下，AGDM 标准准确率 **68.75%**，鲁棒准确率 **45.90%**，优于相应对照防御方法。

![图 3｜PGD+EOT、AutoAttack 与准确率—鲁棒性权衡对比](assets/03/图3-鲁棒准确率对比.png)

*图 3　CIFAR-10 上两种强攻击评价的比较，以及附录 B 讨论的准确率—鲁棒性权衡（原文图 3）。*

图 3a、3b 比较 PGD+EOT 与 AutoAttack 下的性能。作者发现：AT 方法往往在 PGD+EOT 下表现较好，AP 方法往往在 AutoAttack 下表现较好。因此，若以两种攻击中的**最坏情形鲁棒准确率**评价方法，AGDM 的相对优势更具有说服力。相比第二佳方法，AGDM 在 $L_\infty$ 与 $L_2$ 条件下的跨攻击平均鲁棒准确率分别提升 **6.39** 与 **1.16** 个百分点。作者认为，这说明 AGDM 对不同攻击设置具有更稳定的鲁棒性。

## 6. 结论

本文提出 **AGDM**，通过在反向去噪过程中加入对抗引导来增强扩散净化方法的鲁棒性。大量实验证明，AGDM 能够同时维持输入的语义信息、消除对抗扰动，并对训练阶段未出现的攻击展现出较好的泛化能力。

**局限与讨论。** 与现有扩散净化方法类似，AGDM 的迭代反向生成过程依然比较耗时。此外，本文关于引导有效性的解释主要基于启发式分析，作者计划在未来提供更完整的理论论证，并探索在更可靠、更快速的采样策略中使用这种对抗引导。

## 作者贡献、声明与致谢

**作者贡献**：Guang Lin 负责初稿、审校、可视化、验证、方法与调查；Zerui Tao 负责审校、方法与调查；Jianhai Zhang、Toshihisa Tanaka 负责审校与指导；Qibin Zhao 负责审校、指导、方法与调查。  
**利益冲突**：作者声明不存在已知竞争性财务利益或个人关系。  
**致谢**：Guang Lin 得到日本 RIKEN Junior Research Associate Program 支持；研究还受到 JSPS KAKENHI 项目 JP23K28109 的部分支持。

## 附录 A：AGDM 的理论推导

### A.1 DDPM 的鲁棒反向过程

为了推导具有对抗引导的反向扩散，作者参照 Dhariwal 与 Nichol（2021），从普通前向马尔可夫加噪过程 $q$ 构造带条件的过程 $\hat q$，并假设每个图像具有可用的标签分布和对应对抗样本，即：

$$\boxed{\begin{aligned}
\hat q(x_0)&:=q(x_0),\\
\hat q(y,x'\mid x_0)&:=\text{每个样本对应的标签与对抗输入},\\
\hat q(x_{t+1}\mid x_t,y,x')&:=q(x_{t+1}\mid x_t),\\
\hat q(x_{1:T}\mid x_0,y,x')&:=\prod_{t=1}^T\hat q(x_t\mid x_{t-1},y,x').
\end{aligned}}\tag{A.1}$$

当去掉条件 $\{y,x'\}$ 时，$\hat q$ 与 $q$ 的行为完全一致。对条件变量积分可得：

$$\boxed{\begin{aligned}
\hat q(x_{t+1}\mid x_t)&=\int_{y,x'}\hat q(x_{t+1},y,x'\mid x_t)\,dy\,dx'\\
&=\int_{y,x'}\hat q(x_{t+1}\mid x_t,y,x')\hat q(y,x'\mid x_t)\,dy\,dx'\\
&=q(x_{t+1}\mid x_t)\int_{y,x'}\hat q(y,x'\mid x_t)\,dy\,dx'\\
&=q(x_{t+1}\mid x_t).
\end{aligned}}\tag{A.2}$$

以类似逻辑，还可得到 $\hat q(x_{1:T}\mid x_0)=q(x_{1:T}\mid x_0)$ 与 $\hat q(x_t)=q(x_t)$。这说明带条件的正向过程与无条件正向过程实际上相同。根据贝叶斯法则，$\hat q$ 对应的反向过程满足 $\hat q(x_t\mid x_{t+1})=q(x_t\mid x_{t+1})$，并且：

$$\boxed{\hat q(y,x'\mid x_t,x_{t+1})=\frac{\hat q(x_{t+1}\mid x_t,y,x')\hat q(y,x'\mid x_t)}{\hat q(x_{t+1}\mid x_t)}=\hat q(y,x'\mid x_t).}\tag{A.3}$$

对于带条件反向分布，根据概率恒等式进一步有：

$$\boxed{\begin{aligned}
\hat q(x_t\mid x_{t+1},y,x')&=\frac{\hat q(x_t,x_{t+1},y,x')}{\hat q(x_{t+1},y,x')}\\
&=\frac{\hat q(x_t\mid x_{t+1})\hat q(y,x'\mid x_t,x_{t+1})}{\hat q(y,x'\mid x_{t+1})}\\
&=\frac{q(x_t\mid x_{t+1})\hat q(y,x'\mid x_t)}{\hat q(y,x'\mid x_{t+1})}.
\end{aligned}}\tag{A.4}$$

由于 $\hat q(y,x'\mid x_{t+1})$ 与待求的 $x_t$ 无关，可并入归一化常数；进一步假设给定 $x_t$ 时，标签 $y$ 与对抗输入 $x'$ 条件独立，再调整时间下标，就可得到正文式 (1) 的因子分解。原文第 7 页还展开了上述分式的全部中间等式，已在原版页面图像中保留，以便按需逐项核验。

### A.2 连续时间扩散模型的鲁棒反向过程

AGDM 也可以扩展到使用随机微分方程（SDE）的连续时间扩散模型。将前向扩散写为：

$$\boxed{dx=F(x,t)\,dt+G(t)\,dw}\tag{A.5}$$

其中 $w$ 是标准布朗运动，$F(x,t)$ 是漂移函数，$G(t)$ 为扩散系数。与之对应，反向时间 SDE 为：

$$\boxed{dx=\big[F(x,t)-G(t)^2\nabla_x\log p_t(x)\big]dt+G(t)\,d\bar w}\tag{A.6}$$

其中 $\bar w$ 是反向时间布朗运动。连续时间扩散模型需要训练网络估计随时间变化的分数函数 $\nabla_x\log p_t(x)$，通常使用分数网络 $s_\theta(x,t)$。相应的分数匹配损失为：

$$\boxed{\mathcal L_\theta=\int_0^T\lambda(t)\,\mathbb E\left[\left\|s_\theta(x_t,t)-\nabla_{x_t}\log p_{0t}(x_t\mid x_0)\right\|^2\right]dt.}\tag{A.7}$$

其中 $\lambda(t)$ 是权重函数，$p_{0t}$ 表示由 $x_0$ 到 $x_t$ 的转移概率，满足 $x_0\sim p_0(x)$、$x_t\sim p_{0t}(x_t\mid x_0)$。

对于带类别与对抗输入条件的反向过程，参考 Anderson（1982）的结果，可写为：

$$\boxed{dx=\left\{F(x,t)-\nabla\cdot\big[G(t)G(t)^\top\big]-G(t)G(t)^\top\nabla_x\log p_t(x\mid y,x')\right\}dt+G(t)\,d\bar w.}\tag{A.8}$$

考虑由 SDE 与最优分数网络 $s_{\theta^*}$ 定义的过程，作者先考察：

$$\boxed{\nabla_x\log p_t(x_t\mid y,x')=\nabla_x\log\int p_t(x_t\mid y_t,y,x')p(y_t\mid y,x')\,dy_t.}\tag{A.9}$$

这里 $y_t$ 由 $x_t$ 与前向过程 $p(y_t\mid x_t)$ 定义。依据 $p(y_t\mid y,x')$ 可处理、以及 $p_t(x_t\mid y_t,y,x')\approx p_t(x_t\mid y_t)$ 两项假设，作者获得：

$$\boxed{\begin{aligned}
\nabla_x\log p_t(x_t\mid y,x')&\approx\nabla_x\log p_t(x_t\mid\hat y_t)\\
&=\nabla_x\log p_t(x_t)+\nabla_x\log p_t(\hat y_t\mid x_t)\\
&\approx s_{\theta^*}(x_t,t)+\nabla_x\log p_t(\hat y_t\mid x_t).
\end{aligned}}\tag{A.10}$$

其中 $\hat y_t$ 是从 $p(y_t\mid y,x')$ 中抽取的样本。进一步假定给定 $x_t$ 时 $y$ 与 $x'$ 条件独立，就可将上述项代入反向 SDE，得到同时包含标签与对抗输入引导的新去噪过程：

$$\boxed{\begin{aligned}
dx_t={}&\Big[F(x,t)-G(t)^2\big(\nabla_x\log p_t(x)\\
&\qquad+\nabla_x\log p_t(y\mid x)+\nabla_x\log p_t(x'\mid x)\big)\Big]dt+G(t)\,d\bar w.
\end{aligned}}\tag{A.11}$$

以上表示在原有扩散分数之外，额外引入类别与对抗输入相关的条件分数；作者将其作为 AGDM 适用于连续时间扩散模型的推导依据。

## 附录 B：AT、AToP 与 AGDM 的对比

AToP 在预训练生成式净化器上继续进行对抗训练，以改善攻击下的鲁棒准确率。对于生成器预训练阶段，目标写作 $L_{\theta_g}=L_g(x,\theta_g)$；微调阶段则使用：

$$\boxed{\begin{aligned}
L_{\theta_g}&=L_g(x',\theta_g)+s\,L_{\mathrm{cls}}(x',y,\theta_g,\theta_f)\\
&=L_g(x',\theta_g)+s\max_\delta\operatorname{CE}\{y,f(g(x',\theta_g))\}.
\end{aligned}}\tag{B.1}$$

其中 $L_g$ 是生成器原有的生成损失，$x'$ 是对抗输入，$L_{\mathrm{cls}}$ 则衡量输出与真实标签之间的分类交叉熵。作者指出，使用对抗输入直接微调生成器可能降低其在干净样本上的性能，从而损害标准准确率。

为解决这个问题，AGDM 不直接对整个生成器对抗微调，而是训练辅助网络 $c_\phi$，使其同时在干净样本上保持判别能力，并在干净／对抗输入之间保持表示一致性：

$$\boxed{\min_\phi\mathbb E_{p_{\mathrm{data}}(x,y)}\left[\underbrace{\mathcal L(c_\phi(x),y)}_{\text{提高准确率}}+\lambda\underbrace{\max_{\lVert\delta\rVert\le\varepsilon}\mathcal D(c_\phi(x),c_\phi(x'))}_{\text{提高鲁棒性}}\right].}\tag{B.2}$$

$\lambda$ 调整准确率与鲁棒性之间的权衡。为了更清晰地与 AToP 比较，作者还把另一种包含干净分类与对抗分布一致性的生成式训练目标写为：

$$\boxed{\begin{aligned}
L_{\theta_g}&=L_g(x,\theta_g)+s_1 L_{\mathrm{cls}}(x,y,\theta_g,\theta_f)+s_2 L_{\mathrm{dis}}(x,x',\theta_g,\theta_f)\\
&=L_g(x,\theta_g)+s_1\operatorname{CE}\{y,f(g(x,\theta_g))\}\\
&\quad+s_2\operatorname{KL}\{f(g(x,\theta_g)),f(g(x',\theta_g))\}.
\end{aligned}}\tag{B.3}$$

与式 (B.1) 不同，式 (B.3) 的前两项改回以干净样本 $x$ 为输入。增大 $s_1$ 可改善干净样本的标准准确率；新增的分布差异项 $L_{\mathrm{dis}}$ 是干净与对抗样本特征映射之间的 KL 散度，增大 $s_2$ 可提高鲁棒准确率。作者在图 3c 中改变 $\lambda$，验证：$\lambda$ 增大时，鲁棒准确率增加，但标准准确率下降。论文强调，AT、AToP 和 AGDM 具有根本不同的优化对象：**AT 优化分类器、AToP 优化净化器、AGDM 优化引导**。

## 附录 C：对抗攻击实现细节

为了与 RobustBench 中的方法比较，作者在 CIFAR-10 上设置 AutoAttack $L_\infty$ 的 $\varepsilon=8/255$，AutoAttack $L_2$ 的 $\varepsilon=0.5$ 和 $1.0$；在 CIFAR-100 上设置 AutoAttack $L_\infty$ 的 $\varepsilon=8/255$；在 ImageNet 上设置 AutoAttack $L_\infty$ 的 $\varepsilon=4/255$。按照 DiffPure 的标准配置，AutoAttack 中 EOT 迭代次数设为 $20$；对于非 $L_p$ 威胁 StAdv，设置 $\varepsilon=0.05$、EOT 迭代次数 $20$。

更严格的 PGD+EOT 评估遵循 Lee 与 Kim 的建议：对 $L_\infty$ 威胁设置 $\varepsilon=8/255$，PGD 更新 $200$ 次，每次使用 $20$ 个 EOT 样本。所有实验均假设攻击者知道净化器和分类器，即采用**白盒攻击**模型。

## 附录 D：补充实验

### D.1 PGD+EOT 评价与计算开销

附录表 D.8 再次比较 CIFAR-10 上多个网络与 PGD+EOT 条件的结果。在 WideResNet-28-10 与 WideResNet-70-16 上，AGDM 相较次佳方法的综合平均准确率分别提高 **5.10** 与 **5.86** 个百分点。虽然与 DiffPure 相比标准准确率略有降低，但 AGDM 在标准准确率与鲁棒准确率共同考虑时取得最佳平均表现。作者据此认为 AGDM 能在对未知攻击提供强泛化的同时避免明显牺牲正常准确率。

论文还与 AToP 比较训练开销，并与 DiffPure 比较推理开销。由于需要额外训练辅助神经网络，AGDM 比完全不额外训练的 DiffPure 多了一次训练成本；但由于**不必对完整扩散净化器进行对抗微调**，训练成本远低于 AToP。附录表 D.9 报告，每 1000 张 CIFAR-10 图像的训练成本：AToP 用于 GAN 约 **62 秒**、AToP 用于扩散模型约 **144 分钟**，本文辅助网络约 **17 秒**。在单张 NVIDIA A5000 上，完整训练 CIFAR-10 辅助网络约 **3.17 小时**，属于一次性成本。推理时，每张 CIFAR-10、CIFAR-100、ImageNet 图像的耗时，DiffPure 分别为 **1.49、1.50、5.11 秒**，AGDM 分别为 **1.73、1.75、5.52 秒**；引入引导带来了有限的额外推理开销。

### D.2 消融实验

作者进一步考察不同引导组件与辅助网络结构的作用。表 D.11 比较普通扩散净化、加入未经对抗训练的 WideResNet 引导、加入对抗训练的 WideResNet 引导、加入对抗训练的 ResNet 引导。CIFAR-10 上，普通扩散模型在 AutoAttack $L_\infty$/$L_2$ 下分别为 **70.64%/78.58%**；仅添加 WideResNet 引导却没有对抗训练时为 **68.75%/76.56%**；结合对抗训练的 WideResNet 引导时提升至 **78.12%/86.84%**；对抗训练的 ResNet 引导为 **76.56%/82.81%**。这说明仅加入辅助网络不一定有益，**对抗训练得到的鲁棒表示**才是有效引导的关键之一。

![附录 D｜更多实验表格与 ImageNet 扩散净化示意（PDF 第 9 页）](assets/03/原稿-09.jpg)

*附录表 D.8—D.11 与附录图 D.4，原文完整保留。*

## 附录 E：可视化

作者展示了 CIFAR-10 的低分辨率图像与 ImageNet 的高分辨率图像，以直观呈现 AGDM 对对抗样本的净化效果。以下嵌入原文对应页面，避免重新绘制而失去实验图像细节。

![附录 E｜对抗净化可视化之一](assets/03/原稿-10.jpg)

![附录 E｜对抗净化可视化之二](assets/03/原稿-11.jpg)

## 原文完整实验数据表

> 下列数据表对应原文表 1—7 及附录表 D.8—D.11。论文中的作者、方法名、额外数据使用情况和数值按原始排版保留，便于后续关键词与数值检索。

### 表 1｜CIFAR-10：AutoAttack $\ell_\infty$（$\epsilon=8/255$）

| 防御方法 | 额外数据 | 标准准确率 (%) | 鲁棒准确率 (%) |
|---|:---:|---:|---:|
| Zhang et al. (2020) | ✓ | 85.36 | 59.96 |
| Gowal et al. (2020) | ✓ | 89.48 | 62.70 |
| Bai et al. (2023) | ✓† | 95.23 | 68.06 |
| Gowal et al. (2021) | ×† | 88.74 | 66.11 |
| Wang et al. (2023) | ×† | 93.25 | 70.69 |
| Peng et al. (2023) | ×† | 93.27 | 71.07 |
| Rebuffi et al. (2021) | × | 87.33 | 61.72 |
| Wang et al. (2022) | × | 84.85 | 71.18 |
| Lin et al. (2024) | × | 90.62 | 72.85 |
| **AGDM（本文）** | × | **90.82** | **78.12** |

† 表示该方法使用了额外的合成图像。

### 表 2｜CIFAR-10：AutoAttack $\ell_2$（$\epsilon=0.5$）

| 防御方法 | 额外数据 | 标准准确率 (%) | 鲁棒准确率 (%) |
|---|:---:|---:|---:|
| Augustin et al. (2020) | ✓ | 92.23 | 77.93 |
| Gowal et al. (2020) | ✓ | 94.74 | 80.53 |
| Wang et al. (2023) | ×† | 95.16 | 83.68 |
| Rebuffi et al. (2021) | × | 91.79 | 78.32 |
| Zhang et al. (2024) | × | 92.58 | 83.13 |
| Bai et al. (2024) | × | 93.75 | 84.38 |
| **AGDM（本文）** | × | **90.82** | **86.84** |

### 表 3｜CIFAR-100：AutoAttack $\ell_\infty$（$\epsilon=8/255$）

| 防御方法 | 额外数据 | 标准准确率 (%) | 鲁棒准确率 (%) |
|---|:---:|---:|---:|
| Hendrycks et al. (2019) | ✓ | 59.23 | 28.42 |
| Debenedetti et al. (2023) | ✓ | 70.76 | 35.08 |
| Cui et al. (2024) | ×† | 73.85 | 39.18 |
| Wang et al. (2023) | ×† | 75.22 | 42.67 |
| Pang et al. (2022) | × | 63.66 | 31.08 |
| Jia et al. (2022) | × | 67.31 | 31.91 |
| Cui et al. (2024) | × | 65.93 | 32.52 |
| **AGDM（本文）** | × | **69.73** | **46.09** |

### 表 4｜不同扩散净化引导方式的鲁棒准确率 (%)

| 净化方法 | CIFAR-10 / $\ell_\infty$ | CIFAR-10 / $\ell_2$ | CIFAR-100 / $\ell_\infty$ |
|---|---:|---:|---:|
| Nie et al. (2022)：无引导 | 70.64 | 78.58 | 42.19 |
| Zhang et al. (2024)：已有引导 | 73.05 | 83.13 | 40.62 |
| **AGDM：本文对抗引导** | **78.12** | **86.84** | **46.09** |

### 表 5｜CIFAR-10：已见／未知威胁下的鲁棒准确率 (%)

使用 ResNet-50；AutoAttack $\ell_\infty$（$\epsilon=8/255$）、AutoAttack $\ell_2$（$\epsilon=1$）、StAdv 非 $\ell_p$ 威胁（$\epsilon=0.05$）。扩散时间 $t^*=125$。

| 防御方法 | 标准准确率 | AA $\ell_\infty$ | AA $\ell_2$ | StAdv | 鲁棒平均值 |
|---|---:|---:|---:|---:|---:|
| 标准训练 | 94.8 | 0.0 | 0.0 | 0.0 | 0.0 |
| AT-$\ell_\infty$（Laidlaw et al.） | 86.8 | 49.0 | 19.2 | 4.8 | 24.3 |
| AT-$\ell_2$（Laidlaw et al.） | 85.0 | 39.5 | 47.8 | 7.8 | 31.7 |
| AT-StAdv（Laidlaw et al.） | 86.2 | 0.1 | 0.2 | 53.9 | 18.1 |
| AT-全部攻击（Laidlaw et al.） | 84.0 | 25.7 | 30.5 | 40.0 | 32.1 |
| PAT-self（Laidlaw et al.） | 82.4 | 30.2 | 34.9 | 46.4 | 37.2 |
| Adv. CRAIG（Dolatabadi et al.） | 83.2 | 40.0 | 33.9 | 49.6 | 41.2 |
| DiffPure（Nie et al.） | 88.2 | 70.0 | 70.9 | 55.0 | 65.3 |
| AToP（Lin et al.） | 89.1 | 71.2 | 73.4 | 56.4 | 67.0 |
| **AGDM（本文）** | **89.3** | **78.1** | **79.6** | **59.4** | **72.4** |

### 表 6｜CIFAR-10：PGD+EOT 自适应攻击下的结果 (%)

原文以左右并排的 $\ell_\infty$ 与 $\ell_2$ 表组织，下面拆成两个 Markdown 表，保留原始数值；扩散时间 $t^*=100$。

**$\ell_\infty$（$\epsilon=8/255$）：**

| 分类器 | 类型 | 防御方法 | 标准准确率 | 鲁棒准确率 |
|---|---|---|---:|---:|
| WRN-28-10 | AT | Pang et al. (2022) | 88.62 | 64.95 |
| WRN-28-10 | AT | Gowal et al. (2020) | 88.54 | 65.93 |
| WRN-28-10 | AT | Gowal et al. (2021) | 87.51 | 66.01 |
| WRN-28-10 | AP | Wang et al. (2022) | 93.50 | 24.06 |
| WRN-28-10 | AP | Yoon et al. (2021) | 85.66 | 33.48 |
| WRN-28-10 | AP | Nie et al. (2022) | 91.41 | 46.84 |
| WRN-28-10 | AP | Lee and Kim (2023) | 90.16 | 55.82 |
| WRN-28-10 | AP | **AGDM（本文）** | **90.42** | **64.06** |
| WRN-70-16 | AT | Gowal et al. (2020) | 91.10 | 68.66 |
| WRN-70-16 | AT | Gowal et al. (2021) | 88.75 | 69.03 |
| WRN-70-16 | AT | Rebuffi et al. (2021) | 92.22 | 69.97 |
| WRN-70-16 | AP | Yoon et al. (2021) | 86.76 | 37.11 |
| WRN-70-16 | AP | Nie et al. (2022) | 92.15 | 51.13 |
| WRN-70-16 | AP | Lee and Kim (2023) | 90.53 | 56.88 |
| WRN-70-16 | AP | **AGDM（本文）** | **90.43** | **66.41** |

**$\ell_2$（$\epsilon=0.5$）：**

| 分类器 | 类型 | 防御方法 | 标准准确率 | 鲁棒准确率 |
|---|---|---|---:|---:|
| WRN-28-10 | AT | Sehwag et al. (2021) | 90.93 | 83.75 |
| WRN-28-10 | AT | Rebuffi et al. (2021) | 91.79 | 85.05 |
| WRN-28-10 | AT | Augustin et al. (2020) | 93.96 | 86.14 |
| WRN-28-10 | AP | Wang et al. (2022) | 93.50 | — |
| WRN-28-10 | AP | Yoon et al. (2021) | 85.66 | 73.32 |
| WRN-28-10 | AP | Nie et al. (2022) | 91.41 | 79.45 |
| WRN-28-10 | AP | Lee and Kim (2023) | 90.16 | 83.59 |
| WRN-28-10 | AP | **AGDM（本文）** | **90.42** | **85.55** |
| WRN-70-16 | AT | Rebuffi et al. (2021) | 92.41 | 86.24 |
| WRN-70-16 | AT | Gowal et al. (2020) | 94.74 | 88.18 |
| WRN-70-16 | AT | Rebuffi et al. (2021) | 95.74 | 89.62 |
| WRN-70-16 | AP | Yoon et al. (2021) | 86.76 | 75.66 |
| WRN-70-16 | AP | Nie et al. (2022) | 92.15 | 82.97 |
| WRN-70-16 | AP | Lee and Kim (2023) | 90.53 | 83.75 |
| WRN-70-16 | AP | **AGDM（本文）** | **90.43** | **85.94** |

### 表 7｜ImageNet 上的对抗净化

| 方法 | 标准准确率 (%) | 鲁棒准确率 (%) |
|---|---:|---:|
| DiffPure（Nie et al. 2022） | 70.05 | 42.55 |
| **AGDM（本文）** | **68.75** | **45.90** |

### 表 D.8｜CIFAR-10：PGD+EOT（补充实验）

| 方法 | 分类器 | 标准准确率 | $\ell_\infty$ | $\ell_2$ | 平均值 |
|---|---|---:|---:|---:|---:|
| Yoon et al. (2021) | WRN-28-10 | 85.66 | 33.48 | 73.32 | 64.15 |
| Yoon et al. (2021) | WRN-70-16 | 86.76 | 37.11 | 75.66 | 66.51 |
| Nie et al. (2022) | WRN-28-10 | 91.41 | 46.84 | 79.45 | 72.57 |
| Nie et al. (2022) | WRN-70-16 | 92.15 | 51.13 | 82.97 | 75.42 |
| Lee and Kim (2023) | WRN-28-10 | 90.16 | 55.82 | 83.59 | 76.52 |
| Lee and Kim (2023) | WRN-70-16 | 90.53 | 56.88 | 83.75 | 77.05 |
| **AGDM（本文）** | WRN-28-10 | 90.42 | **64.06** | **85.55** | **80.01** |
| **AGDM（本文）** | WRN-70-16 | 90.43 | **66.41** | **85.94** | **80.93** |

*表 D.8 的平均值口径按原文照录，不擅自按表中单列数据重算。*

### 表 D.9｜CIFAR-10 训练 1K 张图像的用时

| 方法 | AToP（GAN） | AToP（DM） | AGDM（本文） |
|---|---:|---:|---:|
| 用时 | 约 62 s | 约 144 min | 约 17 s |

### 表 D.10｜每幅图像的推理用时

| 方法 | CIFAR-10 | CIFAR-100 | ImageNet |
|---|---:|---:|---:|
| DiffPure | 1.49 s | 1.50 s | 5.11 s |
| AGDM（本文） | 1.73 s | 1.75 s | 5.52 s |

### 表 D.11｜AGDM 消融实验：AutoAttack（CIFAR-10）

| 攻击 | 原始 DM（基线） | DM+WRN | DM+WRN+AT（本文） | DM+RN+AT（本文） |
|---|---:|---:|---:|---:|
| $\ell_\infty$（$\epsilon=8/255$） | 70.64 | 68.75 | **78.12** | 76.56 |
| $\ell_2$（$\epsilon=0.5$） | 78.58 | 76.56 | **86.84** | 82.81 |
| **平均值** | 74.61 | 72.66 | **82.48** | 79.69 |


## 参考文献

为避免破坏引用的可检索性，作者、论文英文题名、发表会议、刊物及年份保留原始书目形式。

```text
> 参考文献保留原文的作者、年份、题名、出处和链接，避免中文化检索条目导致无法查找。

Anderson, B. D. (1982). Reverse-time diffusion equation models. Stochastic Processes
and their Applications, 12(3), 313–326.
Athalye, A., Engstrom, L., Ilyas, A., & Kwok, K. (2018). Synthesizing robust adversarial
examples. In International conference on machine learning (pp. 284–293). PMLR.
Augustin, M., Meinke, A., & Hein, M. (2020). Adversarial robustness on in-and out-
distribution improves explainability. In European conference on computer vision (pp.
228–245). Springer.
Bai, Y., Anderson, B. G., Kim, A., & Sojoudi, S. (2023). Improving the accuracy-
robustness trade-off of classifiers via adaptive smoothing. arXiv preprint arXiv:
2301.12554.
Bai, M., Huang, W., Li, T., Wang, A., Gao, J., Caiafa, C. F., & Zhao, Q. (2024). Diffusion
models demand contrastive guidance for adversarial purification to advance. In
Forty-first international conference on machine learning.
Carlini, N., Tramer, F., Dvijotham, K. D., Rice, L., Sun, M., & Kolter, J. Z. (2023).
(Certified!!) adversarial robustness for free!. In The eleventh international conference
on learning representations.
Carmon, Y., Raghunathan, A., Schmidt, L., Duchi, J. C., & Liang, P. S. (2019). Unlabeled
data improves adversarial robustness. Advances in Neural Information Processing
Systems, 32.
Chen, H., Dong, Y., Wang, Z., Yang, X., Duan, C., Su, H., & Zhu, J. (2024). Robust
classification via a single diffusion model. In Proceedings of the 41st International
Conference on Machine Learning.
Chung, H., Kim, J., Mccann, M. T., Klasky, M. L., & Ye, J. C. (2022). Diffusion posterior
sampling for general noisy inverse problems. arXiv preprint arXiv:2209.14687.
Croce, F., Andriushchenko, M., Sehwag, V., Debenedetti, E., Flammarion, N., Chi-
ang, M., Mittal, P., & Hein, M. (2021). RobustBench: a standardized adversarial
robustness benchmark. In Thirty-fifth conference on neural information processing
systems datasets and benchmarks track (round 2).
Croce, F., & Hein, M. (2020). Reliable evaluation of adversarial robustness with an
ensemble of diverse parameter-free attacks. In International conference on machine
learning (pp. 2206–2216). PMLR.
Cui, J., Tian, Z., Zhong, Z., QI, X., Yu, B., & Zhang, H. (2024). Decoupled Kullback-
Leibler divergence loss. In The thirty-eighth annual conference on neural information
processing systems.
Debenedetti, E., Sehwag, V., & Mittal, P. (2023). A light recipe to train robust vision
transformers. In 2023 IEEE conference on secure and trustworthy machine learning
(saTML) (pp. 225–253). IEEE.
Dhariwal, P., & Nichol, A. (2021). Diffusion models beat gans on image synthesis.
Advances in Neural Information Processing Systems, 34, 8780–8794.
Dolatabadi, H. M., Erfani, S., & Leckie, C. (2022). L-inf robustness and beyond:
Unleashing efficient adversarial training. In European conference on computer vision
(pp. 467–483). Springer.
Engstrom, L., Ilyas, A., Salman, H., Santurkar, S., & Tsipras, D. (2019). Robustness
(python library). URL https://github.com/MadryLab/robustness.
Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). Explaining and harnessing
adversarial examples. In International Conference on Learning Representations.
Gowal, S., Qin, C., Uesato, J., Mann, T., & Kohli, P. (2020). Uncovering the limits
of adversarial training against norm-bounded adversarial examples. arXiv preprint
arXiv:2010.03593.
Gowal, S., Rebuffi, S.-A., Wiles, O., Stimberg, F., Calian, D. A., & Mann, T. A.
(2021). Improving robustness using generated data. Advances in Neural Information
Processing Systems, 34, 4218–4233.
Hendrycks, D., Lee, K., & Mazeika, M. (2019). Using pre-training can improve model
robustness and uncertainty. In International conference on machine learning (pp.
2712–2721). PMLR.
Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. Advances
in Neural Information Processing Systems, 33, 6840–6851.
Jia, X., Zhang, Y., Wu, B., Ma, K., Wang, J., & Cao, X. (2022). LAS-AT: adversarial
training with learnable attack strategy. In Proceedings of the IEEE/CVF conference
on computer vision and pattern recognition (pp. 13398–13408).
Kang, M., Song, D., & Li, B. (2023). DiffAttack: Evasion attacks against diffusion-based
adversarial purification. In Thirty-seventh conference on neural information processing
systems.
Kingma, D. P., & Dhariwal, P. (2018). Glow: Generative flow with invertible 1x1
convolutions. Advances in Neural Information Processing Systems, 31.
Kingma, D., Salimans, T., Poole, B., & Ho, J. (2021). Variational diffusion models.
Advances in Neural Information Processing Systems, 34, 21696–21707.
Laidlaw, C., Singla, S., & Feizi, S. (2021). Perceptual adversarial robustness: Defense
against unseen threat models. In International conference on learning representations.
Lee, M., & Kim, D. (2023). Robust evaluation of diffusion-based adversarial purification.
In Proceedings of the IEEE/CVF international conference on computer vision (pp.
134–144).
Lin, G., Li, C., Zhang, J., Tanaka, T., & Zhao, Q. (2024). Adversarial training on
purification (atop): Advancing both robustness and generalization. arXiv preprint
arXiv:2401.16352.
Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep
learning models resistant to adversarial attacks. In International conference on
learning representations.
Nie, W., Guo, B., Huang, Y., Xiao, C., Vahdat, A., & Anandkumar, A. (2022). Diffusion
models for adversarial purification. In International Conference on Machine Learning.
Pang, T., Lin, M., Yang, X., Zhu, J., & Yan, S. (2022). Robustness and accuracy could be
reconcilable by (proper) definition. In International conference on machine learning
(pp. 17258–17277). PMLR.
Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T.,
Lin, Z., Gimelshein, N., Antiga, L., et al. (2019). Pytorch: An imperative style,
high-performance deep learning library. Advances in Neural Information Processing
Systems, 32.
Peng, S., Xu, W., Cornelius, C., Hull, M., Li, K., Duggal, R., Phute, M., Martin, J.,
& Chau, D. H. (2023). Robust principles: Architectural design principles for
adversarially robust cnns. In British Machine Vision Conference (BMVC).
Rebuffi, S.-A., Gowal, S., Calian, D. A., Stimberg, F., Wiles, O., & Mann, T. (2021).
Fixing data augmentation to improve adversarial robustness. arXiv preprint arXiv:
2103.01946.
Salman, H., Ilyas, A., Engstrom, L., Kapoor, A., & Madry, A. (2020). Do adversarially
robust imagenet models transfer better? Advances in Neural Information Processing
Systems, 33, 3533–3545.
Sehwag, V., Mahloujifar, S., Handina, T., Dai, S., Xiang, C., Chiang, M., & Mittal, P.
(2021). Robust learning meets generative models: Can proxy distributions improve
adversarial robustness? In International conference on learning representations.
Shi, C., Holtz, C., & Mishne, G. (2021). Online adversarial purification based on
self-supervision. In International Conference on Learning Representations.
Song, Y., & Ermon, S. (2019). Generative modeling by estimating gradients of the data
distribution. Advances in Neural Information Processing Systems, 32.
Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B.
(2020). Score-based generative modeling through stochastic differential equations.
In International conference on learning representations.
Szegedy, C., Zaremba, W., Sutskever, I., Bruna, J., Erhan, D., Goodfellow, I., & Fer-
gus, R. (2014). Intriguing properties of neural networks. In International Conference
on Learning Representations.
Wang, J., Lyu, Z., Lin, D., Dai, B., & Fu, H. (2022). Guided diffusion model for
adversarial purification. arXiv preprint arXiv:2205.14969.
Wang, Z., Pang, T., Du, C., Lin, M., Liu, W., & Yan, S. (2023). Better diffusion
models further improve adversarial training. In International Conference on Machine
Learning.
Wong, E., Rice, L., & Kolter, J. Z. (2019). Fast is better than free: Revisiting adversarial
training. In International conference on learning representations.
Wu, Q., Ye, H., & Gu, Y. (2022). Guided diffusion model for adversarial purification
from random noise. arXiv preprint arXiv:2206.10875.
Xiao, C., Chen, Z., Jin, K., Wang, J., Nie, W., Liu, M., Anandkumar, A., Li, B., & Song, D.
(2023). Densepure: Understanding diffusion models for adversarial robustness. In
The eleventh international conference on learning representations.
Xiao, C., Zhu, J.-Y., Li, B., He, W., Liu, M., & Song, D. (2018). Spatially transformed
adversarial examples. In International conference on learning representations.
Yang, Y., Zhang, G., Katabi, D., & Xu, Z. (2019). Me-net: Towards effective adversarial
robustness with matrix estimation. In International Conference on Machine Learning.
Yoon, J., Hwang, S. J., & Lee, J. (2021). Adversarial purification with score-based gen-
erative models. In International conference on machine learning (pp. 12062–12072).
PMLR.
Zhang, M., Li, J., Chen, W., Guo, J., & Cheng, X. (2024). Classifier guidance enhances
diffusion-based adversarial purification by preserving predictive information. URL
https://openreview.net/forum?id=qvLPtx52ZR.
Zhang, H., Yu, Y., Jiao, J., Xing, E., El Ghaoui, L., & Jordan, M. (2019). Theoretically
principled trade-off between robustness and accuracy. In International conference on
machine learning (pp. 7472–7482). PMLR.
Zhang, J., Zhu, J., Niu, G., Han, B., Sugiyama, M., & Kankanhalli, M. (2020).
Geometry-aware instance-reweighted adversarial training. In International conference
on learning representations.
```

---

**原稿核验**：本论文 PDF 的 12 页原版备份可见 [`assets/03`](assets/03) 目录 `原稿-01.jpg` 至 `原稿-12.jpg`。复杂公式、附录推导中的上下标和表内特殊符号可与原稿直接逐项比较。
