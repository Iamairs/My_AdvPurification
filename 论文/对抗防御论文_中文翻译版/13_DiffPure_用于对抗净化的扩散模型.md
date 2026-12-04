# 用于对抗净化的扩散模型（DiffPure）

> **英文原题**：Diffusion Models for Adversarial Purification  
> **作者**：Weili Nie, Brandon Guo, Yujia Huang, Chaowei Xiao, Arash Vahdat, Anima Anandkumar  
> **会议**：ICML 2022（第 39 届机器学习国际会议），PMLR 162  
> **所用版本**：arXiv:2205.07460v1，2022-05-16，22 页  
> **原文与译文对照**：全部 22 页原版保存在 `assets/13/原文第NN页.jpg`；正文公式 (1)—(6) 与附录公式 (7)—(31) 尽量使用 LaTeX 保留原符号。参考文献原版页作为书目核对。

## 摘要

**对抗净化（Adversarial Purification）**指一类通过生成模型去除对抗扰动的防御方法。由于此类方法不对攻击形式或分类模型作特定假设，因此可以在不重新训练分类器的情况下，以即插即用方式防御未见威胁。然而，以往对抗净化方法通常落后于对抗训练。本文提出使用扩散模型的对抗净化方法 **DiffPure**：对给定对抗样本，先沿正向扩散加入少量噪声，再通过逆向生成过程恢复干净图像。为以高效、可扩展的方式应对强自适应攻击，本文使用**伴随方法**（Adjoint Method）计算反向生成过程的完整梯度。作者在 CIFAR-10、ImageNet 和 CelebA-HQ 三类图像数据集及 ResNet、WideResNet、ViT 三种分类架构上进行了大量实验，并在当时的多种评价设置下报告了超过已有对抗训练和对抗净化方法的结果。项目页面：<https://diffpure.github.io>。

## 1. 引言

神经网络受到对抗攻击威胁：攻击者向输入中加入人眼难以察觉的扰动即可诱导模型错误分类。大量工作尝试加强鲁棒性，其中通过对抗样本更新模型权重的**对抗训练**已成为标准防御范式，但多数方法主要应对训练时使用的攻击。即使引入专门设计的未见攻击威胁模型，对抗训练仍可能出现明显性能下降，而且训练成本通常高于普通训练。

相比之下，**对抗净化**使用生成模型在分类前处理受扰动图像。生成式净化器的训练可以独立于攻击威胁模型和下游分类器，因而有希望无须重训已有分类器就应对未知攻击。不过，早期方法尤其在攻击者完全知晓防御的**自适应攻击**下表现不如对抗训练。原因包括 GAN 的模式坍塌、能量模型采样质量较低、净化过程缺少适当随机性等。

扩散模型近年在图像生成质量、多样性与模式覆盖方面取得显著进展。它们由两部分组成：正向扩散逐步将数据变为噪声，逆向生成从噪声出发逐步去噪获得样本。从功能上看，逆向过程本身就是一种“净化”；较好的生成质量与模式覆盖意味着净化结果可能符合干净图像的数据分布。此外，扩散过程的随机性还可能为随机化防御提供额外保障。这使扩散模型成为自然的对抗净化候选。

本文提出 DiffPure，针对对抗图像先执行少量正向加噪，再求解逆时间随机微分方程（SDE）进行去噪。加噪强度由扩散时间 $t^*$ 控制。理论上，噪声必须足以削弱对抗扰动，但又不能强到损坏决定类别的全局语义。为了严格评估防御，攻击者应能够针对完整的“净化+分类”流水线反向传播；直接穿越多步 SDE 求解器的梯度计算十分耗内存，因此作者引入伴随法，使所需内存不随求解器步数线性增长。

论文报告：CIFAR-10 上相对对抗训练的 AutoAttack-$\ell_\infty$ 鲁棒准确率增益最高为 5.44 个百分点，ImageNet 上最高 7.68 个百分点；在所用未知攻击比较设置下相对提升可达 36 个百分点；在 BPDA+EOT 对比中，CIFAR-10 和 CelebA-HQ 相对已有净化器分别最高提升 11.31 和 15.63 个百分点。**这些都是论文在其 2022 年实验协议下报告的结果，并非后续研究对真实最坏情形鲁棒性的最终定论。**

![图 1：DiffPure 防御与自适应攻击](assets/13/图1_前向反向净化.png)

*图 1（原文）：先对对抗图像执行时间 $t^*$ 的正向加噪，再解逆向 SDE 得到净化图像，最后交给分类器；自适应攻击则需要穿过这一完整 SDE 防御流程反向传播。*

本工作的贡献为：首次将预训练扩散模型的正、逆两个过程用于对抗净化；理论分析噪声强度与攻击消除、语义保留之间的关系；使用随机伴随法高效计算完整梯度以供强攻击评估；在多数据集、多分类器和攻击设置下进行比较与消融。

## 2. 背景：连续时间扩散模型

令 $p(\mathbf x)$ 为未知的数据分布，$\mathbf x\in\mathbb R^d$ 为从中采样的图像。连续时间扩散模型将真实数据分布逐渐转换为噪声分布。在 $t\in[0,1]$ 上，正向扩散定义为

$$
\mathrm d\mathbf x=\mathbf f(\mathbf x,t)\,\mathrm dt+g(t)\,\mathrm d\mathbf w.\tag{1}
$$

初值 $\mathbf x(0)=\mathbf x\sim p(\mathbf x)$；$\mathbf f:\mathbb R^d\times\mathbb R\to\mathbb R^d$ 为漂移系数，$g:\mathbb R\to\mathbb R$ 为扩散系数，$\mathbf w(t)$ 为标准 Wiener 过程。$p_t(\mathbf x)$ 表示时刻 $t$ 的边缘分布，$p_0=p$。合理选择 $\mathbf f$ 与 $g$ 后，终点分布可接近 $\mathcal N(\mathbf 0,\mathbf I_d)$。

论文采用**方差保持型 SDE（VP-SDE）**：

$$
\mathbf f(\mathbf x,t)=-\tfrac12\beta(t)\mathbf x,\qquad
 g(t)=\sqrt{\beta(t)},
$$

其中 $\beta(t)$ 为时间相关噪声尺度，默认使用线性日程 $\beta(t)=\beta_{\min}+(\beta_{\max}-\beta_{\min})t$。采样使用逆时间 SDE：

$$
\mathrm d\hat{\mathbf x}=
\big[\mathbf f(\hat{\mathbf x},t)-g(t)^2\nabla_{\hat{\mathbf x}}\log p_t(\hat{\mathbf x})\big] \mathrm dt
+g(t)\,\mathrm d\bar{\mathbf w}.\tag{2}
$$

这里 $\mathrm dt$ 为负的无穷小时间增量，$\bar{\mathbf w}$ 是逆时间 Wiener 过程。从 $\hat{\mathbf x}(1)\sim\mathcal N(\mathbf0,\mathbf I_d)$ 出发，沿 $t=1\to0$ 求解，理想情况下得到服从 $p_0$ 的 $\hat{\mathbf x}(0)$。式 (2) 需要时间相关分数函数 $\nabla_{\mathbf x}\log p_t(\mathbf x)$，实际用参数网络 $\mathbf s_\theta(\mathbf x,t)$ 近似，并通过多个时间点加权的去噪分数匹配训练：

$$
\min_\theta\int_0^1\mathbb E_{p(\mathbf x)p_{0t}(\tilde{\mathbf x}|\mathbf x)}
\left[\lambda(t)\left\|\nabla_{\tilde{\mathbf x}}\log p_{0t}(\tilde{\mathbf x}|\mathbf x)
-\mathbf s_\theta(\tilde{\mathbf x},t)\right\|_2^2\right]\mathrm dt.
$$

$\lambda(t)$ 为权重，$p_{0t}(\tilde{\mathbf x}|\mathbf x)$ 是由正向 SDE 确定、可闭式求出的转移概率。

## 3. 方法

本文先定义由正向加噪和逆向去噪构成的 DiffPure，并分析其合理性（3.1）；之后用伴随方法为攻击者计算 SDE 求解器的完整梯度（3.2）。

### 3.1 扩散净化

**为什么先加噪？** 正向 SDE 会逐渐削弱数据中的局部结构。假设对抗图像 $\mathbf x_a$ 的扰动属于微小局部结构，把它作为 $\mathbf x(0)$ 启动正向扩散，就有可能逐渐抹平扰动。以下定理给出分布层面的解释。

**定理 3.1。** 对满足正向 SDE（式 1）的扩散过程，若初值分别来自干净分布 $p$ 与对抗分布 $q$，时刻 $t$ 的边缘分布为 $p_t$、$q_t$，则

$$
\frac{\partial D_{\mathrm{KL}}(p_t\|q_t)}{\partial t}\le0.
$$

等号仅当 $p_t=q_t$，即正向扩散过程中二者的 KL 散度单调不增。证明通过 Fokker—Planck 方程和 Fisher 散度关联 KL 散度变化率，见附录 A.1。由此存在足够大的 $t^*$ 令 $D_{\rm KL}(p_{t^*}\|q_{t^*})\le\varepsilon$。但此时样本含有较多高斯噪声，不能直接分类，需要再逆向恢复。

**两阶段净化。** 给定对抗样本 $\mathbf x_a$，先将其作为 $t=0$ 初值沿前向 VP-SDE 加噪至 $t^*$。由于 VP-SDE 的转移分布具有闭式表达，可直接得到：

$$
\mathbf x(t^*)=\sqrt{\alpha(t^*)}\mathbf x_a+
\sqrt{1-\alpha(t^*)}\boldsymbol\epsilon,\quad
\alpha(t)=\exp\!\left[-\int_0^t\beta(s)\mathrm ds\right],\quad
\boldsymbol\epsilon\sim\mathcal N(\mathbf0,\mathbf I_d).\tag{3}
$$

然后从该状态出发解逆时间 SDE（式 2），得到净化图 $\hat{\mathbf x}(0)$：

$$
\hat{\mathbf x}(0)=\operatorname{sdeint}\!\left(
\mathbf x(t^*),\mathbf f_{\rm rev},g_{\rm rev},\bar{\mathbf w},t^*,0\right).\tag{4}
$$

$\operatorname{sdeint}$ 的六个输入依次是初值、漂移系数、扩散系数、Wiener 过程、初始时间与终止时间。作者通常使用 Euler–Maruyama 离散化；逆向系数写为

$$
\mathbf f_{\rm rev}(\mathbf x,t):=-\tfrac12\beta(t)\big[\mathbf x+2\mathbf s_\theta(\mathbf x,t)\big],\qquad
g_{\rm rev}(t):=\sqrt{\beta(t)}.\tag{5}
$$

结果 $\hat{\mathbf x}(0)$ 被送给一个独立的标准分类器。需要指出，净化器并非直接学习对抗样本到干净图像的配对回归，而是利用事先在干净数据上训练好的扩散分数模型。

**净化时间步 $t^*$ 的选择。** 根据定理 3.1，$t^*$ 必须足够大才能弱化局部对抗扰动；但若持续增加，将连物体全局形状和类别语义一并损坏。定理 3.2 对此给出上界。

**定理 3.2。** 若分数网络满足 $\|\mathbf s_\theta(\mathbf x,t)\|\le\tfrac12 C_s$，则在至少 $1-\delta$ 的概率下，干净图 $\mathbf x$ 与净化图 $\hat{\mathbf x}(0)$ 的 $\ell_2$ 距离满足

$$
\|\hat{\mathbf x}(0)-\mathbf x\|
\le\|\boldsymbol\epsilon_a\|+
\sqrt{e^{2\gamma(t^*)}-1}\,C_\delta+
\gamma(t^*)C_s,
$$

其中 $\mathbf x_a=\mathbf x+\boldsymbol\epsilon_a$，$\gamma(t^*)=\int_0^{t^*}\tfrac12\beta(s)\mathrm ds$，

$$
C_\delta=\sqrt{2d+4\sqrt{d\log(1/\delta)}+4\log(1/\delta)}.
$$

因为 $\gamma(t^*)$ 随 $t^*$ 单调增大，右侧后两项也随之增大。若完全不净化、$t^*=0$，输出就是对抗输入，此时与原图的距离为 $\|\boldsymbol\epsilon_a\|$。因此实际需要在“足够去扰动”与“不过度损坏语义”之间找到平衡点；对通常幅度不大的对抗扰动，最优净化时间往往也比较小。

![图 2：CelebA-HQ 上眼镜、微笑属性的净化演变](assets/13/图2_理论框架.png)

*图 2（原文）：以 PGD $\ell_\infty$、$\epsilon=16/255$ 生成的属性攻击为例，展示从对抗图经过 $t=0.3$、$0.15$ 到 $0$ 的净化过程，并与干净图比较。*

### 3.2 对扩散净化进行自适应攻击

强自适应攻击需要对整个防御链条计算完整梯度。若普通地对 SDE 求解器每一步存储计算图，令函数调用次数为 $N$，内存随 $O(N)$ 增长，难以评测长序列净化器。过去的部分方法因此只用黑盒攻击或近似梯度，削弱了与对抗训练的公平比较。

本文借用**随机伴随法**（Stochastic Adjoint Method）：通过再求解一个**增广 SDE**计算反向传播梯度，而不必保存每个中间状态，可实现相对步数为 $O(1)$ 的存储开销。

**命题 3.3。** 设损失为 $L$，要求其相对于式 (4) 初值 $\mathbf x(t^*)$ 的梯度，则增广 SDE 写为

$$
\begin{pmatrix}\mathbf x(t^*)\\\frac{\partial L}{\partial\mathbf x(t^*)}\end{pmatrix}
=\operatorname{sdeint}\!\left(
\begin{pmatrix}\hat{\mathbf x}(0)\\\frac{\partial L}{\partial\hat{\mathbf x}(0)}\end{pmatrix},
\tilde{\mathbf f},\tilde{\mathbf g},\tilde{\mathbf w},0,t^*\right).\tag{6}
$$

其中 $\frac{\partial L}{\partial\hat{\mathbf x}(0)}$ 是终点的损失梯度，增广漂移和扩散为

$$
\tilde{\mathbf f}([\mathbf x;\mathbf z],t)=
\begin{pmatrix}\mathbf f_{\rm rev}(\mathbf x,t)\\
\frac{\partial\mathbf f_{\rm rev}(\mathbf x,t)}{\partial\mathbf x}\mathbf z
\end{pmatrix},\qquad
\tilde{\mathbf g}(t)=\begin{pmatrix}-g_{\rm rev}(t)\mathbf1_d\\\mathbf0_d\end{pmatrix},
$$

$$
\tilde{\mathbf w}(t)=\begin{pmatrix}-\mathbf w(1-t)\\-\mathbf w(1-t)\end{pmatrix}.
$$

$\mathbf1_d$、$\mathbf0_d$ 为 $d$ 维全一、全零向量。精度取决于 SDE 求解器的数值误差（附录 B.5）。由于正向加噪式 (3) 也可由重参数化技巧微分，整个净化与分类链条可用强白盒自适应攻击直接优化。

## 4. 相关工作

**对抗训练。** Madry 等提出基于最坏情况扰动的标准训练方式，此后相关方法广泛发展。与本方法有部分相似之处的工作包括：在网络各层加高斯噪声利用随机效应、通过具有 Lyapunov 稳定平衡点的神经 ODE 增强鲁棒性、用生成模型扩充数据改善训练，且已有研究发现扩散模型生成数据有较好的效果。

**对抗净化。** Defense-GAN 依靠 GAN 投影对抗图，PixelDefend 使用自回归生成模型，能量模型通过 Langevin Dynamics（LD）采样把输入推向高密度数据区域。Yoon 等使用基于分数的去噪模型净化，但采样仍是 LD 的变体，并未显式结合“先正向加噪、再逆向去噪”的两阶段过程。作者声称其方案在当时实验中明显优于这些基线。

**扩散生成模型。** DDPM、分数 SDE 等无监督生成模型具有优秀的图像质量和模式覆盖率，已经应用于图像翻译、文本引导编辑等任务。DiffPure 与 SDEdit 在步骤上类似，但针对的是分类鲁棒性，还必须处理强自适应攻击对多步去噪链条求梯度的新问题。

## 5. 实验

### 5.1 设置

在 CIFAR-10、ImageNet、CelebA-HQ 上比较，分类器覆盖 ResNet、WideResNet、ViT。CIFAR-10 与 ImageNet 的基线取自 RobustBench，CelebA-HQ 采用已有净化研究的属性分类设置。攻击主要包括 AutoAttack-$\ell_\infty$、AutoAttack-$\ell_2$、空间变形 StAdv 及 BPDA+EOT。考虑扩散净化的随机性，通常取 EOT=20；对于自适应攻击代价较高的设置，鲁棒准确率默认用测试集随机固定的 512 张图估计，而标准准确率则使用整个测试集。作者在附录中比较了该子集与基线全测试集结果。

### 5.2 与先进对抗训练方法的比较

**表 1：CIFAR-10、AutoAttack $\ell_\infty$（$\epsilon=8/255$，DiffPure $t^*=0.1$）**

| 分类器 | 方法 | 额外数据 | 标准准确率 | 鲁棒准确率 |
|---|---|---|---:|---:|
| WRN-28-10 | Zhang 等 (2020) | 是 | 89.36 | 59.96 |
| WRN-28-10 | Wu 等 (2020) | 是 | 88.25 | 62.11 |
| WRN-28-10 | Gowal 等 (2020) | 是 | 89.48 | 62.70 |
| WRN-28-10 | Wu 等 (2020) | 否 | 85.36 | 59.18 |
| WRN-28-10 | Rebuffi 等 (2021) | 否 | 87.33 | 61.72 |
| WRN-28-10 | Gowal 等 (2021) | 否 | 87.50 | 65.24 |
| WRN-28-10 | **DiffPure** | **否** | **89.02±0.21** | **70.64±0.39** |
| WRN-70-16 | Gowal 等 (2020) | 是 | 91.10 | 66.02 |
| WRN-70-16 | Rebuffi 等 (2021) | 是 | 92.23 | 68.56 |
| WRN-70-16 | Gowal 等 (2020) | 否 | 85.29 | 59.57 |
| WRN-70-16 | Rebuffi 等 (2021) | 否 | 88.54 | 64.46 |
| WRN-70-16 | Gowal 等 (2021) | 否 | 88.74 | 66.60 |
| WRN-70-16 | **DiffPure** | **否** | **90.07±0.97** | **71.29±0.55** |

> **符号转换核对**：原 PDF 的 Extra Data 列以 `✓/✗` 等图形呈现，文字提取结果显示为 `3/7`。译表中按照原文语义映射为“是/否”；对比严谨性可直接查看下方原表图。

![原表 1—2 核验](assets/13/表1_主结果.png)

对 $\ell_\infty$ 攻击，在两个 WRN 架构上，作者报告 DiffPure 分别比不采用额外数据的相应最强对抗训练基线高约 5.44 与 4.69 个百分点。更值得注意的是，DiffPure 本身不预先绑定某一种范数攻击威胁模型。

**表 2：CIFAR-10、AutoAttack $\ell_2$（$\epsilon=0.5$，$t^*=0.075$）**

| 分类器 | 方法 | 额外数据 | 标准准确率 | 鲁棒准确率 |
|---|---|---|---:|---:|
| WRN-28-10 | Augustin 等 (2020)* | 是 | 92.23 | 77.93 |
| WRN-28-10 | Rony 等 (2019) | 否 | 89.05 | 66.41 |
| WRN-28-10 | Ding 等 (2020) | 否 | 88.02 | 67.77 |
| WRN-28-10 | Wu 等 (2020)* | 否 | 88.51 | 72.85 |
| WRN-28-10 | Sehwag 等 (2021)* | 否 | 90.31 | 75.39 |
| WRN-28-10 | Rebuffi 等 (2021) | 否 | 91.79 | 78.32 |
| WRN-28-10 | DiffPure | 否 | 91.03±0.35 | 78.58±0.40 |
| WRN-70-16 | Gowal 等 (2020) | 是 | 94.74 | 79.88 |
| WRN-70-16 | Rebuffi 等 (2021) | 是 | 95.74 | 81.44 |
| WRN-70-16 | Gowal 等 (2020) | 否 | 90.90 | 74.03 |
| WRN-70-16 | Rebuffi 等 (2021) | 否 | 92.41 | 80.86 |
| WRN-70-16 | DiffPure | 否 | 92.68±0.56 | 80.60±0.57 |

*原文带星号者使用 WRN-34-10，与默认 WRN-28-10 同宽但更深。*

DiffPure 与表现最强的 $\ell_2$ 对抗训练方法大致接近。作者还指出，若进一步用对抗训练分类器替换其标准分类器，能够得到更好的组合表现（图 4）。

**表 3：ImageNet、AutoAttack $\ell_\infty$（$\epsilon=4/255$，$t^*=0.15$）**

| 分类器 | 方法 | 额外数据 | 标准准确率 | 鲁棒准确率 |
|---|---|:---:|---:|---:|
| ResNet-50 | Engstrom 等 (2019) | 否 | 62.56 | 31.06 |
| ResNet-50 | Wong 等 (2020) | 否 | 55.62 | 26.95 |
| ResNet-50 | Salman 等 (2020) | 否 | 64.02 | 37.89 |
| ResNet-50 | Bai 等 (2021) | 否 | 67.38 | 35.51 |
| ResNet-50 | **DiffPure** | 否 | **67.79±0.43** | **40.93±1.96** |
| WRN-50-2 | Salman 等 (2020) | 否 | 68.46 | 39.25 |
| WRN-50-2 | **DiffPure** | 否 | **71.16±0.75** | **44.39±0.95** |
| DeiT-S | Bai 等 (2021) | 否 | 66.50 | 35.50 |
| DeiT-S | **DiffPure** | 否 | **73.63±0.62** | **43.18±1.27** |

与这些对比对象相比，作者报告 ResNet-50、WideResNet-50-2、DeiT-S 上的鲁棒增益分别为 3.04、5.14、7.68 个百分点；在 DeiT-S 上标准准确率也提高约 7.13 个百分点。

### 5.3 面向未知威胁模型的比较


**表 4：CIFAR-10，ResNet-50，不同未知攻击（$t^*=0.125$）**

| 方法 | 标准准确率 | AutoAttack $\ell_\infty$ | AutoAttack $\ell_2$ | StAdv |
|---|---:|---:|---:|---:|
| $\ell_\infty$ 对抗训练 | 86.8 | 49.0 | 19.2 | 4.8 |
| $\ell_2$ 对抗训练 | 85.0 | 39.5 | 47.8 | 7.8 |
| StAdv 对抗训练 | 86.2 | 0.1 | 0.2 | 53.9 |
| PAT-self | 82.4 | 30.2 | 34.9 | 46.4 |
| ADV. CRAIG | 83.2 | 40.0 | 33.9 | 49.6 |
| ADV. GRADMATCH | 83.1 | 39.2 | 34.1 | 48.9 |
| **DiffPure** | **88.2±0.8** | **70.0±1.2** | **70.9±0.6** | **55.0±0.7** |

攻击预算分别为 $\ell_\infty:8/255$、$\ell_2:1$、StAdv:$0.05$，与被比较工作保持相同协议。专门针对某一威胁训练的模型在跨攻击类型时常严重下降。作者报告 DiffPure 相比相应强基线在三类攻击上分别提升约 30、36、5.4 个百分点。

### 5.4 与已有对抗净化方法比较

大多数生成式净化方法带有优化或采样循环，难以用全梯度 AutoAttack 直接评测。因此作者按照已有研究采用面向随机净化的 BPDA+EOT 进行相对公平的比较。

**表 5a：CelebA-HQ，眼镜属性，BPDA+EOT $\ell_\infty$，$\epsilon=16/255$**

| 方法 | 净化机制 | 标准准确率 | 鲁棒准确率 |
|---|---|---:|---:|
| Vahdat & Kautz (2020) | VAE | 99.43 | 0.00 |
| Karras 等 (2020) | GAN+OPT | 97.76 | 10.80 |
| Chai 等 (2021) | GAN+ENC+OPT | 99.37 | 26.37 |
| Richardson 等 (2021) | GAN+ENC | 93.95 | 75.00 |
| DiffPure $t^*=0.4$ | Diffusion | 93.87±0.18 | 89.47±1.18 |
| DiffPure $t^*=0.5$ | Diffusion | 93.77±0.30 | **90.63±1.10** |

OPT 为潜在编码优化反演，ENC 为编码器反演，二者可以联合使用。最优设置相对 GAN+ENC 取得约 15.63 个百分点鲁棒增益，尽管部分替代方法干净准确率更高。

**表 5b：CIFAR-10，WRN-28-10，BPDA+EOT $\ell_\infty$，$\epsilon=8/255$**

| 方法 | 净化机制 | 标准准确率 | 鲁棒准确率 |
|---|---|---:|---:|
| Song 等 (2018) | Gibbs Update | 95.00 | 9.00 |
| Yang 等 (2019) | Mask+Recon. | 94.00 | 15.00 |
| Hill 等 (2021) | EBM+LD | 84.12 | 54.90 |
| Yoon 等 (2021) | DSM+LD | 86.14 | 70.01 |
| DiffPure $t^*=0.075$ | Diffusion | 91.03±0.35 | 77.43±0.19 |
| DiffPure $t^*=0.1$ | Diffusion | 89.02±0.21 | **81.40±0.16** |

通过减小 $t^*$，可以牺牲少量鲁棒准确率换取更高标准准确率；相反，稍大净化步数有利于提高防御。与当时最强 DSM+LD 比较，鲁棒准确率最高提升约 11.39 个百分点，论文在摘要/正文另报告至少 11.31 个百分点，差异来自对比与四舍五入设置。

### 5.5 消融研究

**扩散时间 $t^*$。** 标准准确率随 $t^*$ 增加大致单调下降，因为较强加噪会破坏类别信息；各类攻击下的鲁棒准确率则呈现先上升后下降的趋势。不同攻击强度对应不同最优值：作者举例 $\ell_\infty$ 为 $t^*=0.075$、$\ell_2$ 为 $t^*=0.1$、StAdv 为 $t^*=0.15$。这也提示单一时间步很难对不同扰动类型都达到最优。

![图 3：时间步与准确率](assets/13/图3_架构或示例.png)

**采样策略。** 比较 LD-SDE、VP-ODE 与本文 VP-SDE：

**表 6：CIFAR-10，WRN-28-10，AutoAttack $\ell_\infty$**

| 采样方法 | 标准准确率 | 鲁棒准确率 |
|---|---:|---:|
| LD-SDE | 87.36±0.09 | 38.54±1.55 |
| VP-ODE | 90.79±0.12 | 39.86±0.98 |
| **VP-SDE** | **89.02±0.21** | **70.64±0.39** |

三者在干净数据上表现可比，但随机 VP-SDE 在所报告自适应评估中显著更高。作者解释：LD 只使用 $t=0$ 的分数函数，可能不适合较强扰动输入；确定性 ODE 缺少随机化效应，对自适应攻击可能更敏感。这也启发作者尝试随机化 $t^*$（附录 C.4）。

**与对抗训练结合。** DiffPure 可以置于对抗训练分类器之前，二者具有一定正交性。论文图 4 比较了对抗训练、DiffPure 和“对抗训练+DiffPure”，组合通常进一步提升 $\ell_\infty$ 和 $\ell_2$ 的鲁棒准确率。

![图 4 所在原稿第 8 页](assets/13/原文第08页.jpg)

## 6. 结论与局限

本文提出 DiffPure，使用扩散模型在分类前净化对抗样本，并以随机伴随法计算 SDE 求解器的完整梯度，为在强白盒自适应攻击下评估净化方法提供可能。CIFAR-10、ImageNet 和 CelebA-HQ 的多分类器实验在当时的 AutoAttack、StAdv、BPDA+EOT 设定下得到较高防御效果。

作者也指出两项重要局限：第一，净化耗时较长，且通常随扩散时间步增加，难用于实时任务；第二，扩散生成模型对图像颜色变化敏感，因此难以防御与颜色相关的扰动。未来可通过快速采样或针对鲁棒性设计新的扩散模型来克服这些问题。

---

# 附录 A：理论证明

## A.1 定理 3.1 的证明

令 $p_t,q_t$ 为不同初始分布在同一前向 SDE 下的时刻 $t$ 分布，目标是证明

$$\frac{\partial D_{\rm KL}(p_t\|q_t)}{\partial t}\le0.\tag{7}$$

前向 SDE 的 Fokker—Planck 方程为

$$
\begin{aligned}
\partial_t p_t(\mathbf x)
&=-\nabla\cdot\left(\mathbf f(\mathbf x,t)p_t(\mathbf x)
-\frac12 g(t)^2\nabla p_t(\mathbf x)\right)\\
&=-\nabla\cdot\left(\mathbf f p_t-\frac12g(t)^2p_t\nabla\log p_t\right)
=\nabla\cdot\left(\mathbf h_p(\mathbf x,t)p_t(\mathbf x)\right),
\end{aligned}\tag{8}
$$

其中定义 $\mathbf h_p=\tfrac12 g(t)^2\nabla\log p_t-\mathbf f$，对 $q_t$ 同样定义 $\mathbf h_q$。在 $p_t$、$q_t$ 足够光滑并快速衰减的假设下，原文要求各维 $i=1,\ldots,d$ 满足

$$
\lim_{x_i\to\infty}p_t(\mathbf x)\frac{\partial}{\partial x_i}\log p_t(\mathbf x)=0,
\qquad
\lim_{x_i\to\infty}q_t(\mathbf x)\frac{\partial}{\partial x_i}\log q_t(\mathbf x)=0.\tag{9}
$$

对 KL 散度求导，并将 Fokker—Planck 方程代入，再借助分部积分消去边界项：

$$
\begin{aligned}
\frac{\partial D_{\rm KL}(p_t\|q_t)}{\partial t}
&=\frac{\partial}{\partial t}\int p_t\log\frac{p_t}{q_t}\,\mathrm d\mathbf x\\
&=\int (\partial_t p_t)\log\frac{p_t}{q_t}\,\mathrm d\mathbf x
+\underbrace{\int\partial_t p_t\,\mathrm d\mathbf x}_{=0}
-\int\frac{p_t}{q_t}(\partial_t q_t)\,\mathrm d\mathbf x\\
&=-\int p_t(\mathbf h_p-\mathbf h_q)^\top(\nabla\log p_t-\nabla\log q_t)\,\mathrm d\mathbf x\\
&=-\tfrac12g(t)^2\int p_t\|\nabla\log p_t-\nabla\log q_t\|_2^2\,\mathrm d\mathbf x\\
&=-\tfrac12g(t)^2D_F(p_t\|q_t)\le0.
\end{aligned}
$$

其中 $D_F(p_t\|q_t)$ 为 Fisher 散度。因为 $g(t)^2>0$ 且 $D_F\ge0$，故导数非正；在原文所给正则条件下，Fisher 散度为零时两分布相同。以上即定理的证明。**原 PDF 从对 $q_t$ 求导的项提取时有一个符号容易误读；此处依照 KL 导数和最终 Fisher 形式整理，证明原样见第 12 页。**

## A.2 定理 3.2 的证明

从 $\mathbf x_a=\mathbf x+\boldsymbol\epsilon_a$ 出发，根据正向闭式采样

$$
\mathbf x(t^*)=\sqrt{\alpha(t^*)}\mathbf x_a+
\sqrt{1-\alpha(t^*)}\boldsymbol\epsilon_1,\quad
\boldsymbol\epsilon_1\sim\mathcal N(\mathbf0,\mathbf I_d).\tag{11}
$$

将逆向 SDE 积分分成线性项与包含分数网络的非线性项，并利用三角不等式得到

$$
\begin{aligned}
\|\hat{\mathbf x}(0)-\mathbf x\|
\le&\left\|\mathbf x(t^*)
+\int_{t^*}^0-\tfrac12\beta(t)\mathbf x\,\mathrm dt
+\int_{t^*}^0\sqrt{\beta(t)}\,\mathrm d\bar{\mathbf w}
-\mathbf x\right\|\\
&+\left\|\int_{t^*}^0-\beta(t)\mathbf s_\theta(\mathbf x,t)\,\mathrm dt\right\|.
\end{aligned}\tag{12}
$$

线性部分是负时间增量下、从 $t^*$ 走到 0 的时变 Ornstein–Uhlenbeck 过程。设其终点为 $\mathbf x'(0)$，均值、协方差分别满足

$$\frac{\mathrm d\boldsymbol\mu}{\mathrm dt}=-\tfrac12\beta(t)\boldsymbol\mu,\tag{13}$$

$$\frac{\mathrm d\boldsymbol\Sigma}{\mathrm dt}=-\beta(t)\boldsymbol\Sigma+\beta(t)\mathbf I_d.\tag{14}$$

初始条件是 $\boldsymbol\mu(t^*)=\mathbf x(t^*)$、$\boldsymbol\Sigma(t^*)=\mathbf0$。求解可得 $\mathbf x'(0)\mid\mathbf x(t^*)\sim\mathcal N(e^{\gamma(t^*)}\mathbf x(t^*),(e^{2\gamma(t^*)}-1)\mathbf I_d)$。利用重参数化并代入式 (11)，有

$$
\begin{aligned}
\mathbf x'(0)-\mathbf x
&=e^{\gamma(t^*)}\mathbf x(t^*)+\sqrt{e^{2\gamma(t^*)}-1}\boldsymbol\epsilon_2-\mathbf x\\
&=\sqrt{e^{2\gamma(t^*)}-1}(\boldsymbol\epsilon_1+\boldsymbol\epsilon_2)+\boldsymbol\epsilon_a.
\end{aligned}\tag{15}
$$

独立标准正态的和等价于方差为两倍的正态量，再应用分数网络范数有界的假设：

$$
\|\hat{\mathbf x}(0)-\mathbf x\|
\le\left\|\sqrt{2(e^{2\gamma(t^*)}-1)}\boldsymbol\epsilon+\boldsymbol\epsilon_a\right\|
+\gamma(t^*)C_s.\tag{16}
$$

对于 $\|\boldsymbol\epsilon\|^2\sim\chi^2(d)$，使用集中不等式：

$$
\Pr(\|\boldsymbol\epsilon\|^2\ge d+2\sqrt{d\sigma}+2\sigma)\le e^{-\sigma}.\tag{17}
$$

令 $e^{-\sigma}=\delta$，得到

$$
\Pr\left(\|\boldsymbol\epsilon\|\ge
\sqrt{d+2\sqrt{d\log(1/\delta)}+2\log(1/\delta)}\right)\le\delta.\tag{18}
$$

据此，在至少 $1-\delta$ 概率下，

$$
\|\hat{\mathbf x}(0)-\mathbf x\|
\le\|\boldsymbol\epsilon_a\|
+\sqrt{e^{2\gamma(t^*)}-1}\,C_\delta
+\gamma(t^*)C_s.\tag{19}
$$

推导的主要作用是说明强净化会扩大恢复误差的理论上界，而非证明净化后每个样本一定更接近原图。原稿式 (15)—(19) 及 $C_\delta$ 的常数写法可对照原文第 13—14 页。

## A.3 命题 3.3 的证明

命题 A.3 重复增广 SDE 的结论（式 20 与正文式 6 等价）。为应用随机伴随法，先作时间变量替换 $t'=1-t$，把从 $t^*$ 到 0 的逆向 SDE 转为从 $1-t^*$ 到 1 的正向 SDE：

$$
\hat{\mathbf x}(0)=\operatorname{sdeint}\left(\mathbf x(t^*),\mathbf f_{\rm fwd},g_{\rm fwd},\mathbf w,1-t^*,1\right),\tag{21}
$$

其中 $\mathbf f_{\rm fwd}(\mathbf x,t)=-\mathbf f_{\rm rev}(\mathbf x,1-t)$、$g_{\rm fwd}(t)=g_{\rm rev}(1-t)$。按照 Li 等（2020）的随机伴随方法，损失对初始状态的梯度可作为增广系统的终点再求逆向 SDE：

$$
\begin{pmatrix}\mathbf x(t^*)\\\partial L/\partial\mathbf x(t^*)\end{pmatrix}
=\operatorname{sdeint}\left(
\begin{pmatrix}\hat{\mathbf x}(0)\\\partial L/\partial\hat{\mathbf x}(0)\end{pmatrix},
\tilde{\mathbf f}_{\rm fwd},\tilde{\mathbf g}_{\rm fwd},\tilde{\mathbf w}_{\rm fwd},-1,t^*-1\right).\tag{22}
$$

随后再将时间变换回来，得到正文给出的增广系数 $\tilde{\mathbf f}$、$\tilde{\mathbf g}$、$\tilde{\mathbf w}$ 与式 (6)。由此，求反向梯度只需重新积分增广系统，不需要存储原始 SDE 过程每一时刻的计算图。原文的详细中间分量公式保留在第 14—15 页页图。


## 附录 B：实验设置的更多细节

### B.1 DiffPure 实现细节

本方法需要求解两种随机微分方程：一是式 (4) 的**逆时间去噪 SDE**，用于得到净化图像；二是式 (6) 的**增广 SDE**，用于计算通过式 (4) 的梯度。本文在两个阶段都使用 TorchSDE 库的 `adjoint_sdeint` 伴随求解框架：<https://github.com/google-research/torchsde>。求解器选用 Euler–Maruyama 方法，固定步长为 $\mathrm dt=10^{-3}$。理论上步长越小，数值误差越小，但神经网络评估次数和计算成本越高。作者检查从 $10^{-3}$ 缩小到 $10^{-4}$ 时鲁棒准确率已几乎不变，因此所有实验均以 $10^{-3}$ 作为节省计算成本的折中选择；该数量级也常见于去噪扩散模型。

预训练扩散模型的选取随数据集而变化：CIFAR-10 使用 **Score SDE**（`vp/cifar10_ddpmpp_deep_continuous`，<https://github.com/yang-song/score_sde>）；ImageNet 使用 **Guided Diffusion** 的 256×256 无条件扩散模型（<https://github.com/openai/guided-diffusion>）；CelebA-HQ 使用 **DDPM** 在 SDEdit 代码库中发布的相应检查点（<https://github.com/ermongroup/SDEdit>）。

### B.2 对抗攻击实现细节

**AutoAttack。** 作者为了与 RobustBench 中的对抗训练基线公平比较，使用 RobustBench 提供的代码及默认超参数，CIFAR-10 的 $\ell_\infty$、$\ell_2$ 攻击预算分别为 $\epsilon=8/255$、$\epsilon=0.5$；ImageNet 的 $\ell_\infty$ 预算为 $4/255$。AutoAttack 的 STANDARD 版本包含 APGD-CE、APGD-T、FAB-T、Square 四个子攻击，通常用于确定性防御；RAND 版本包含 APGD-CE 和 APGD-DLR 两个子攻击，适用于随机防御。由于 DiffPure 含随机性，实验对 RAND 使用 $\mathrm{EOT}=20$；同时作者发现部分情况下 STANDARD 更强，因此二者**均运行**，以所得**较低鲁棒准确率**作为最终报告值，而非只挑选有利结果。代码：<https://github.com/RobustBench/robustbench>。

**StAdv。** 为证明并非只对 $\ell_p$ 范数内的扰动有效，作者使用空间变换攻击 StAdv，沿用 PAT 基线代码与默认参数，并加入 EOT 以平均随机净化导致的梯度波动。采用 $\mathrm{EOT}=20$：<https://github.com/cassidylaidlaw/perceptual-advex>。

**BPDA+EOT。** 对含优化循环或不可微步骤的净化方法，BPDA 通常用来近似反向梯度；与 EOT 结合可攻击随机防御。作者沿用 Hill 等人提供的 BPDA+EOT 实现及其默认超参数：<https://github.com/point0bar1/ebm-defense>。

### B.3 CelebA-HQ 上的净化基线

对比了 **NVAE** 和 **StyleGAN2** 等已有生成模型。VAE 直接将受攻击图像输入编码器，再由解码器重建；GAN 先进行反演，把图像映射到 StyleGAN2 潜变量 $w^+$，再由生成器恢复。具体包含三个版本：

- **GAN+OPT**：优化 $w^+$，使生成图像与输入的感知距离最小。原始实现优化 1,000 次，本文改为 500 次，在作者的观察中 500 次后恢复图像变化不大。<https://github.com/rosinality/stylegan2-pytorch/blob/master/projector.py>
- **GAN+ENC**：使用额外编码器把输入映射到 $w^+$，采用 pixel2style2pixel（pSp）。<https://github.com/eladrich/pixel2style2pixel>
- **GAN+ENC+OPT**：先用编码器的预测作为起点，再执行 500 次优化。<https://github.com/chail/gan-ensembling>

### B.4 其他采样策略

本文还探讨使用同一个预训练扩散模型所学分数函数的两类替代采样方法。

**朗之万动力学 SDE（LD-SDE）。** 给定对抗图像 $\mathbf x_a$，想要从干净图像的条件后验分布 $p(\mathbf x\mid\mathbf x_a)$ 中采样。DiffPure 的实际实现可理解为先按 $p(\mathbf x(t^*)\mid\mathbf x_a)$ 加噪，再按 $p(\mathbf x\mid\mathbf x(t^*))$ 逆向恢复，因此

$$
p(\mathbf x\mid\mathbf x_a)=\int p(\mathbf x(t^*)\mid\mathbf x_a)\,p(\mathbf x\mid\mathbf x(t^*))\,\mathrm d\mathbf x(t^*).
$$

另一种思路是根据贝叶斯公式 $p(\mathbf x\mid\mathbf x_a)\propto p(\mathbf x)p(\mathbf x_a\mid\mathbf x)$，将未知攻击条件似然简化为高斯 $p(\mathbf x_a\mid\mathbf x)=\mathcal N(\mathbf x_a;\mathbf x,\sigma^2\mathbf I_d)$，并假设由生成先验定义 $p(\mathbf x)\propto e^{h(\mathbf x)}$。则后验可以写成能量形式：

$$
p(\mathbf x\mid\mathbf x_a)\propto e^{-E(\mathbf x\mid\mathbf x_a)},\qquad E(\mathbf x\mid\mathbf x_a)=-h(\mathbf x)+\frac{\|\mathbf x_a-\mathbf x\|_2^2}{2\sigma^2}.
$$

用过阻尼朗之万动力学从这一后验采样，离散更新为

$$
\mathbf x_{t+1}=\mathbf x_t-\frac{\lambda\Delta t}{2}\nabla_{\mathbf x_t}E(\mathbf x_t\mid\mathbf x_a)+\eta\sqrt{\lambda\Delta t}\,\boldsymbol\epsilon_t.\tag{24}
$$

当 $\Delta t\to0$ 时对应前向 SDE：

$$
\mathrm d\mathbf x=-\frac{\lambda}{2}\nabla_{\mathbf x}E(\mathbf x\mid\mathbf x_a)\,\mathrm dt+\eta\sqrt\lambda\,\mathrm d\mathbf w.\tag{25}
$$

这里 $\lambda\Delta t$ 相当于学习率，$\eta$ 是噪声/阻尼控制系数，$\mathbf w$ 是标准 Wiener 过程。由于 $\nabla_{\mathbf x}h(\mathbf x)$ 可用扩散模型在 $t=0$ 的分数网络 $\mathbf s_\theta(\mathbf x,0)$ 近似，代入得到

$$
\mathrm d\mathbf x=-\frac{\lambda}{2}\left[-\mathbf s_\theta(\mathbf x,0)+\frac{\mathbf x-\mathbf x_a}{\sigma^2}\right]\mathrm dt+\eta\sqrt\lambda\,\mathrm d\mathbf w.\tag{26}
$$

式 (26) 不包含 DiffPure 式的“先前向扩散再逆向去噪”，只利用固定能量景观的朗之万采样。$\sigma^2$ 控制对抗输入的吸引项与干净分数先验间的权衡；当 $\sigma^2\to\infty$，吸引项消失，退化成普通朗之万采样。对 $\sigma^2\in\{0.001,0.01,0.1,1,10,100\}$、$\lambda\in\{0.01,0.1,1,10\}$、$\eta\in\{0.1,1,5,10\}$ 进行网格搜索后，作者报告最佳配置是 $\sigma^2=100,\lambda=0.1,\eta=1.0$，暗示该实验中几乎取消输入吸引项反而较好。LD-SDE 同样可使用伴随方法进行强自适应攻击评估。

**概率流常微分方程（VP-ODE）。** 对逆向方差保持型 SDE

$$
\mathrm d\mathbf x=-\tfrac12\beta(t)\big[\mathbf x+2\nabla_{\mathbf x}\log p_t(\mathbf x)\big]\,\mathrm dt+\sqrt{\beta(t)}\,\mathrm d\bar{\mathbf w},\tag{27}
$$

存在与之具有相同单时刻边缘分布 $p_t$ 的概率流 ODE：

$$
\mathrm d\mathbf x=-\tfrac12\beta(t)\big[\mathbf x+\nabla_{\mathbf x}\log p_t(\mathbf x)\big]\,\mathrm dt.\tag{28}
$$

这一转换来源于 Fokker–Planck 方程。用 VP-ODE 替代逆向随机采样，也能通过确定性伴随方法计算自适应攻击梯度。

### B.5 解析高斯例子中的梯度计算

为了核验数值伴随梯度能否近似真实梯度，假设一维干净数据服从 $p_0(x)=\mathcal N(\mu_0,\sigma_0^2)$。对方差保持型扩散，任意 $t$ 的边缘仍为高斯：

$$
p_t(x)=\mathcal N(\mu_t,\sigma_t^2),\qquad
\mu_t=\mu_0\sqrt{\alpha_t},\qquad
\sigma_t^2=1-(1-\sigma_0^2)\alpha_t,\quad
\alpha_t=e^{-\int_0^t\beta(s)\mathrm ds}.
$$

因为 $\nabla_x\log p_t(x)=-(x-\mu_t)/\sigma_t^2$，逆向 SDE 可解析写出系数：

$$
x(0)=\operatorname{sdeint}\big(x(t^*),f_{\rm rev},g_{\rm rev},\bar w,t^*,0\big),\tag{29}
$$

$$
f_{\rm rev}(x,t)=-\frac12\beta(t)\left[\frac{(\sigma_t^2-2)x+2\mu_t}{\sigma_t^2}\right],\qquad g_{\rm rev}(t)=\sqrt{\beta(t)}.
$$

将 $x(0)$ 本身设为简单标量目标 $L$，由式 (6) 数值求得梯度 $\phi_{\rm adj}$。另一方面，用高斯先验和转移概率 $p(x_t\mid x_0)=\mathcal N(x_0\sqrt{\alpha_t},1-\alpha_t)$ 可得条件后验

$$
\begin{aligned}
p(x_0\mid x_t)&\propto p(x_0)p(x_t\mid x_0)\\
&\propto\exp\!\left[-\frac{(x_0-\mu_0)^2}{2\sigma_0^2}-\frac{(x_t-x_0\sqrt{\alpha_t})^2}{2(1-\alpha_t)}\right]\\
&=\mathcal N\left(\frac{(1-\alpha_t)\mu_0+\sigma_0^2\sqrt{\alpha_t}x_t}{1-\alpha_t+\sigma_0^2\alpha_t},\frac{(1-\alpha_t)\sigma_0^2}{1-\alpha_t+\sigma_0^2\alpha_t}\right).
\end{aligned}\tag{30}
$$

因而对给定 $t^*$，条件均值对 $x(t^*)$ 的解析梯度为

$$
\phi_{\rm ana}=\frac{\partial x(0)}{\partial x(t^*)}
=\frac{\sigma_0^2\sqrt{\alpha_{t^*}}}{1-\alpha_{t^*}+\sigma_0^2\alpha_{t^*}}.\tag{31}
$$

实验令 $\mu_0=0$、$\sigma_0^2\in\{0.01,0.05,0.1,0.5,1.0\}$，以 $|\phi_{\rm ana}-\phi_{\rm adj}|/|\phi_{\rm ana}|$ 测量相对数值误差。图 5 说明当 Euler–Maruyama 步长减小时，不同方差设置下的梯度数值误差都逐渐下降，支持数值求解精度足够时伴随梯度可信的结论。

![图 5：伴随梯度误差与 SDE 求解器步长](assets/13/原文第18页.jpg)

*图 5 所在原页：不同初始方差 $\sigma_0^2$ 下，步长越小，伴随梯度与解析梯度之间的相对误差越小。*

## 附录 C：更多实验结果

### C.1 标准攻击和黑盒攻击下的鲁棒准确率

自适应攻击通常比直接把针对裸分类器生成的扰动迁移到防御模型更强。遵循 Croce 等（2022）的检查清单，作者报告标准（非自适应）攻击的结果。

**表 8｜标准攻击：由原始分类器迁移 AutoAttack（鲁棒准确率，%）**

| 数据集 | 分类网络 | 扰动范数 | 裸模型 | DiffPure |
|---|---|---|---:|---:|
| CIFAR-10 | WRN-28-10 | $\ell_\infty$ | 0.00 | 89.58 ± 0.49 |
| CIFAR-10 | WRN-28-10 | $\ell_2$ | 0.00 | 90.37 ± 0.24 |
| ImageNet | ResNet-50 | $\ell_\infty$ | 0.00 | 67.01 ± 0.97 |

**表 9｜单独使用黑盒 Square Attack（鲁棒准确率，%）**

| 数据集 | 分类网络 | 扰动范数 | 裸模型 | DiffPure |
|---|---|---|---:|---:|
| CIFAR-10 | WRN-28-10 | $\ell_\infty$ | 0.33 | 85.42 ± 0.65 |
| CIFAR-10 | WRN-28-10 | $\ell_2$ | 21.42 | 88.02 ± 0.23 |
| ImageNet | ResNet-50 | $\ell_\infty$ | 9.25 | 62.88 ± 0.65 |

这些数值高于论文正文表 1—3 中对完整系统的自适应攻击结果，作者据此强调仅凭标准迁移攻击容易高估防御鲁棒性，黑盒 Square Attack 则作为梯度遮蔽的补充检查。需要注意：**黑盒性能好并不能独立证明不存在梯度遮蔽**，完整评估仍应结合自适应攻击。

### C.2 RobustBench 基线的可复现性

由于对 DiffPure 运行 AutoAttack 计算昂贵（每次攻击迭代约需 50—150 次神经网络函数评估），论文在随机抽取的 512 张固定测试图像上比较，附录通过官方 RobustBench 全测试集数值与本研究抽样重跑数值的并列，检验该子集比较的有效性。原文表 7、表 10、表 11 分别覆盖 CIFAR-10 $\ell_\infty$、CIFAR-10 $\ell_2$ 与 ImageNet $\ell_\infty$。

**表 7｜CIFAR-10，AutoAttack $\ell_\infty$，$\epsilon=8/255$（%）**

| 网络 | 方法 | 额外数据 | RobustBench | 本文重跑 |
|---|---|:---:|---:|---:|
| WRN-28-10 | Zhang et al. (2020) | ✓ | 59.64 | 59.96 |
| WRN-28-10 | Wu et al. (2020) | ✓ | 60.04 | 62.11 |
| WRN-28-10 | Gowal et al. (2020) | ✓ | 62.80 | 62.70 |
| WRN-28-10 | Wu et al. (2020) | ✗ | 56.17 | 59.18 |
| WRN-28-10 | Rebuffi et al. (2021) | ✗ | 60.75 | 61.72 |
| WRN-28-10 | Gowal et al. (2021) | ✗ | 63.44 | 65.24 |
| WRN-70-16 | Gowal et al. (2020) | ✓ | 65.88 | 66.02 |
| WRN-70-16 | Rebuffi et al. (2021) | ✓ | 66.58 | 68.56 |
| WRN-70-16 | Gowal et al. (2020) | ✗ | 57.20 | 59.57 |
| WRN-70-16 | Rebuffi et al. (2021) | ✗ | 64.25 | 64.46 |
| WRN-70-16 | Gowal et al. (2021) | ✗ | 66.11 | 66.60 |

*注：原稿 “Extra Data” 一列用符号区分是否额外使用训练数据，抽取文本识别为 `3/7`；此处按原图的勾选/叉号重新录入，若要引用具体方法的额外数据使用情况，宜以附录第 17 页原版表格为准。*

**表 10｜CIFAR-10，AutoAttack $\ell_2$，$\epsilon=0.5$（%）**

| 网络 | 方法 | 额外数据 | RobustBench | 本文重跑 |
|---|---|:---:|---:|---:|
| WRN-28-10 | Augustin et al. (2020)$^*$ | ✓ | 76.25 | 77.93 |
| WRN-28-10 | Rony et al. (2019) | ✗ | 66.44 | 66.41 |
| WRN-28-10 | Ding et al. (2020) | ✗ | 66.09 | 67.77 |
| WRN-28-10 | Wu et al. (2020)$^*$ | ✗ | 73.66 | 72.85 |
| WRN-28-10 | Sehwag et al. (2021)$^*$ | ✗ | 76.12 | 75.39 |
| WRN-28-10 | Rebuffi et al. (2021) | ✗ | 78.80 | 78.32 |
| WRN-70-16 | Gowal et al. (2020) | ✓ | 80.53 | 79.88 |
| WRN-70-16 | Rebuffi et al. (2021) | ✓ | 82.32 | 81.44 |
| WRN-70-16 | Gowal et al. (2020) | ✗ | 74.50 | 74.03 |
| WRN-70-16 | Rebuffi et al. (2021) | ✗ | 80.42 | 80.86 |

*注：带 $^*$ 的行实际使用 WideResNet-34-10 而非默认的 WRN-28-10；两者宽度相同，但深度不同。*

**表 11｜ImageNet，AutoAttack $\ell_\infty$，$\epsilon=4/255$（%）**

| 网络 | 方法 | 额外数据 | RobustBench | 本文重跑 |
|---|---|:---:|---:|---:|
| ResNet-50 | Engstrom et al. (2019) | ✗ | 29.22 | 31.06 |
| ResNet-50 | Wong et al. (2020) | ✗ | 26.24 | 26.95 |
| ResNet-50 | Salman et al. (2020) | ✗ | 34.96 | 37.89 |
| WRN-50-2 | Salman et al. (2020) | ✗ | 38.14 | 39.25 |

作者指出多数基线的抽样数值与官方数值差异不大，且相对排序大体一致；但从上表也可看到部分差异超过 1.5 个百分点，因此“512 张子集完全代表全测试集”并不是由这些数值严格证明的结论。

### C.3 CelebA-HQ 更多对抗净化对比

对 CelebA-HQ **微笑（Smiling）**属性分类器使用 $\ell_\infty$、$\epsilon=16/255$ 的 BPDA+EOT，比较几种生成式净化器。微笑属性较眼镜属性更难分类，因此大部分方法的鲁棒准确率进一步降低。

**表 12｜微笑属性防御结果（%）**

| 文献 / 方法 | 净化模型 | 标准准确率 | 鲁棒准确率 |
|---|---|---:|---:|
| Vahdat & Kautz (2020) | VAE | 93.55 | 0.00 |
| Karras et al. (2020) | GAN+OPT | 93.49 | 3.41 |
| Chai et al. (2021) | GAN+ENC+OPT | 93.68 | 0.78 |
| Richardson et al. (2021) | GAN+ENC | 90.55 | 40.40 |
| DiffPure ($t^*=0.4$) | Diffusion | 89.78 ± 0.14 | 55.73 ± 0.97 |
| DiffPure ($t^*=0.5$) | Diffusion | 87.62 ± 0.22 | **59.12 ± 0.37** |

该表中 DiffPure 相比最好已有方法的鲁棒准确率至少提高约 18.72 个百分点（59.12−40.40），同时标准准确率有所损失。原文在这一段将最小提升写为“至少 +18.78%”，与按表数值计算的差略有不一致；本译稿保留表中原始数值并注明差异，不擅自改表。

### C.4 更多消融实验

**EOT 次数。** 随机净化的梯度需要通过多次期望变换（Expectation over Transformation, EOT）近似。图 6 评估 $\ell_\infty$（$8/255$）、$\ell_2$（$0.5$）和 StAdv（$0.05$）攻击。$\ell_2$ 下鲁棒准确率对 EOT 次数变化不敏感；$\ell_\infty$ 和 StAdv 下鲁棒准确率先下降再趋于稳定，分别大约在 EOT=5 与 EOT=20 达到平台。因此作者默认所有实验选 EOT=20。

![图 6：EOT 次数的影响（见完整曲线）](assets/13/原文第20页.jpg)

**随机化扩散时刻 $t^*$。** 不再固定单一 $t^*$，而是每次从 $[\bar t-\Delta t,\bar t+\Delta t]$ 均匀采样；这里 $\bar t=0.1$，在 CIFAR-10 的 WRN-28-10 上用 RAND AutoAttack（$\ell_\infty$、$8/255$、EOT=20）评价。$\Delta t$ 增大会降低干净准确率，可能先提高再降低平均鲁棒准确率，并增加波动。

**表 13｜扩散时刻的随机化（%）**

| $\Delta t$ | 标准准确率 | 鲁棒准确率 |
|---:|---:|---:|
| 0 | 89.02 ± 0.21 | 70.64 ± 0.39 |
| 0.015 | 88.86 ± 0.22 | **72.14 ± 1.45** |
| 0.025 | 88.04 ± 0.33 | 69.21 ± 2.74 |

### C.5 普通属性分类器的对抗样本净化示例

图 7 给出 CelebA-HQ 上微笑与眼镜属性的更多净化示例。第 1 列是由 PGD-$\ell_\infty$（$\epsilon=16/255$）攻击得到的图像，中间 3 列分别展示 $t=0.3$、$t=0.15$、$t=0$ 时逆向 SDE 的输出，最后一列是干净原图。攻击输入到净化结果的视觉比较展示了逆向演化削弱扰动的过程。

![图 7：CelebA-HQ 图像属性的净化路径](assets/13/原文第22页.jpg)

### C.6 推理时间

推理时间随扩散时刻 $t^*$ 近似线性增长。下表是在**单张 NVIDIA V100 GPU、单张图像**上测得的耗时，括号内为相对未使用净化时（$t^*=0$）的速度倍数。

**表 14｜DiffPure 推理时间（秒）**

| 数据集 / 分类器 | $t^*=0$ | $t^*=0.05$ | $t^*=0.10$ | $t^*=0.15$ |
|---|---:|---:|---:|---:|
| CIFAR-10 / WRN-28-10 | 0.055 | 5.12 (×93) | 10.56 (×190) | 15.36 (×278) |
| ImageNet / ResNet-50 | 0.062 | 5.58 (×90) | 11.13 (×179) | 17.14 (×276) |

这是本文算法的重要现实代价。作者将采用更快扩散采样加速推理列为未来工作，而不是声称当前实现已满足实时要求。

### C.7 只针对扩散模型的攻击

是否可以仅让净化器重建错位，而不直接针对“净化器+分类器”的最终类别攻击？作者使用 APGD（EOT=20），只最大化净化输出与原输入之间的均方误差（MSE），再比较对完整系统攻击时的鲁棒准确率。

**表 15｜只攻击扩散模型与攻击完整防御系统（%）**

| 攻击范数与预算 | 分类器 | $t^*$ | 仅攻击扩散模型 | 攻击扩散+分类器 |
|---|---|---:|---:|---:|
| $\ell_\infty,\epsilon=8/255$ | WRN-28-10 | 0.100 | 85.04 ± 0.86 | **75.91 ± 0.74** |
| $\ell_2,\epsilon=0.5$ | WRN-28-10 | 0.075 | 90.82 ± 0.42 | **84.83 ± 0.09** |

两种威胁模型下，直接优化完整防御系统更容易造成分类失败。因此，**评估净化器不能只看重建误差，更必须针对最终决策输出设计攻击目标。**

## 参考文献与原版核验

原论文参考文献保持英文作者、题名、年份和出处，以便与学术数据库逐条匹配。完整书目可在原文第 10—12 页的页面图像中核对；附录中的公式、数据、图注也可利用以下原版导航复核。若在引用时需要确定某个公式的括号、向量粗体、求导方向或数学上界常数，**应以原版为准**。

<details>
<summary>展开论文 22 页原版核验底稿</summary>

第 1 页：![DiffPure 原文第 1 页](assets/13/原文第01页.jpg)

第 2 页：![DiffPure 原文第 2 页](assets/13/原文第02页.jpg)

第 3 页：![DiffPure 原文第 3 页](assets/13/原文第03页.jpg)

第 4 页：![DiffPure 原文第 4 页](assets/13/原文第04页.jpg)

第 5 页：![DiffPure 原文第 5 页](assets/13/原文第05页.jpg)

第 6 页：![DiffPure 原文第 6 页](assets/13/原文第06页.jpg)

第 7 页：![DiffPure 原文第 7 页](assets/13/原文第07页.jpg)

第 8 页：![DiffPure 原文第 8 页](assets/13/原文第08页.jpg)

第 9 页：![DiffPure 原文第 9 页](assets/13/原文第09页.jpg)

第 10 页：![DiffPure 原文第 10 页](assets/13/原文第10页.jpg)

第 11 页：![DiffPure 原文第 11 页](assets/13/原文第11页.jpg)

第 12 页：![DiffPure 原文第 12 页](assets/13/原文第12页.jpg)

第 13 页：![DiffPure 原文第 13 页](assets/13/原文第13页.jpg)

第 14 页：![DiffPure 原文第 14 页](assets/13/原文第14页.jpg)

第 15 页：![DiffPure 原文第 15 页](assets/13/原文第15页.jpg)

第 16 页：![DiffPure 原文第 16 页](assets/13/原文第16页.jpg)

第 17 页：![DiffPure 原文第 17 页](assets/13/原文第17页.jpg)

第 18 页：![DiffPure 原文第 18 页](assets/13/原文第18页.jpg)

第 19 页：![DiffPure 原文第 19 页](assets/13/原文第19页.jpg)

第 20 页：![DiffPure 原文第 20 页](assets/13/原文第20页.jpg)

第 21 页：![DiffPure 原文第 21 页](assets/13/原文第21页.jpg)

第 22 页：![DiffPure 原文第 22 页](assets/13/原文第22页.jpg)

</details>
