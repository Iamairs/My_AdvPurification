---
title: "一石二鸟：从分布差异视角增强对抗防御"
original_title: "One Stone, Two Birds: Enhancing Adversarial Defense Through the Lens of Distributional Discrepancy"
authors: ["Jiacheng Zhang", "Benjamin I. P. Rubinstein", "Jingfeng Zhang", "Feng Liu"]
venue: "ICML 2025, Proceedings of Machine Learning Research, Volume 267"
arxiv: "2503.02169v2"
source_pdf: "两阶段_从分布差异的视角提升对抗防御能力.pdf"
source_pages: 20
language: zh-CN
translation_type: "中文逐节译稿；原图、公式、完整数值表及文献原文保留"
tags: [adversarial-detection, SADD, MMD, MMD-OPT, distribution-shift, denoising, DAD]
---

# 一石二鸟：从分布差异视角增强对抗防御

> **英文原题**：*One Stone, Two Birds: Enhancing Adversarial Defense Through the Lens of Distributional Discrepancy*  
> **作者**：Jiacheng Zhang、Benjamin I. P. Rubinstein、Jingfeng Zhang、Feng Liu  
> **发表**：ICML 2025；PMLR 267（本次依据 arXiv:2503.02169v2，2025-06-06，20 页版本）  
> **代码**：<https://github.com/tmlr-group/DAD>  
> **翻译准则**：逐节呈现原论文的论证、训练/推理算法、公式 (1)—(8)、正文表 1—3 和附录表 4—12；原始实验数值不做平滑或擅自修订；参考文献保留英文书目信息。完整原页见 `assets/18/原文第XX页.png`。

## 摘要

**统计式对抗数据检测**（statistical adversarial data detection, SADD）通过度量干净样本（clean examples, CEs）与对抗样本（adversarial examples, AEs）的分布差异，判断即将到来的数据批次是否包含对抗样本。本文从理论上说明：**最小化分布差异有助于降低对抗样本上的期望损失**，从而挖掘 SADD 方法的潜在优势。

不过，SADD 类型方法也有一个局限：它们往往直接丢弃被判定为对抗样本的输入，导致这些样本中仍然有用的信息被浪费。为此，作者提出一种具有双分支处理过程的对抗防御方法，称为 **基于分布差异的对抗防御**（Distributional-discrepancy-based Adversarial Defense, **DAD**）。

训练阶段，DAD 首先通过最大化最大均值差异（maximum mean discrepancy, MMD）检验的统计功效，得到优化后的 MMD 统计量 **MMD-OPT**。它起到“一石二鸟”的双重作用：首先作为去噪器的训练引导信号，缩小 CEs 与 AEs 的分布差异；其次，在推理阶段作为判别器区分干净样本与对抗样本。最终，DAD 对输入采用双分支处理：①将判断为干净的数据直接送入分类器；②将判断为对抗的数据先经基于分布差异训练的去噪器处理，再进行分类。大量实验表明，在 CIFAR-10 与 ImageNet-1K 上，DAD 面对自适应白盒攻击时可同时提高干净准确率和鲁棒准确率。

**关键词**：对抗防御；统计式对抗检测；最大均值差异；分布差异；去噪器；两分支推理。

## 1. 引言

过去数十年，对抗样本（AEs）的发现暴露了深度学习系统的安全风险（Szegedy et al., 2014；Goodfellow et al., 2015）。攻击者只需对干净样本（CEs）加入通常不可察觉的噪声，就可以误导一个训练良好的深度网络。鉴于深度学习已广泛用于现实世界应用，对抗攻击威胁不容忽视（Dong et al., 2019；Finlayson et al., 2019；Cao et al., 2021），迫切需要更有效的防御。

近年来，**SADD** 因其有效性而受到关注（Gao et al., 2021；Zhang et al., 2023）。与针对特定分类器训练检测器的方法不同，SADD 采用 MMD（Gretton et al., 2012）等统计量，直接度量干净数据分布与对抗数据分布的差异。由于两者往往不来自同一分布，SADD 在多种攻击下都表现出良好的经验检测能力。

为了从理论上理解这种能力，作者将分布差异与对抗数据上的期望损失建立联系，证明缩小分布差异有助于降低对抗风险（第 2—3 节）。然而，已有检测器会抛弃被判定为对抗样本的输入，失去其中的语义信息。对于批量检测，这一问题更严重：一个批次即使只混入部分攻击样本，也可能导致其余干净样本被一起丢弃。此外，医疗影像等领域受成本、隐私与数据稀缺性影响，能够利用的每个样本都可能十分珍贵。

这提出了一个自然问题：**是否可能同时保留 SADD 的统计检测优势，又不丢弃任何输入数据，而是把所有样本尽可能有效地提供给分类器？**

作者提出 DAD 来回答这一问题。DAD 利用最大化检验功效所得到的 MMD-OPT，一方面引导去噪器训练，另一方面担任推理时的检测判别器。训练去噪器时，作者同时最小化 MMD-OPT 与交叉熵损失，推动输出既靠近干净分布，又朝着正确分类方向变化。推理时只对检测出的对抗数据执行去噪，干净数据直接进入分类器。

这一设计具有三方面优势：

1. **统计基础**：最小化分布差异具有控制对抗期望损失的理论依据。
2. **一石二鸟**：SADD 擅长检测却会丢失有用输入，单纯去噪器能够处理扰动却往往损害干净准确率；DAD 将两者结合，在推理时按检测结果分流。
3. **判别通常比完整生成更容易**：与依赖准确学习干净图像概率密度的净化方法相比，直接估计 AEs 与 CEs 的分布差异是一个更可行的任务，尤其对于 ImageNet-1K 等大规模数据集。

作者随后在 CIFAR-10 和 ImageNet-1K 上验证了 DAD，既比较自适应白盒攻击，也测试未知迁移攻击。

![图1 DAD 训练和推理框架](assets/18/fig1-DAD架构.png)

**图 1｜DAD 框架概览（原论文插图）。** 训练阶段（左）：首先利用干净/对抗数据优化 MMD 检验功效，得到 MMD-OPT；随后用 MMD-OPT 与分类交叉熵共同训练去噪器。推理阶段（右）：以 MMD-OPT 判别测试批次；被判定为干净的批次直接分类，被判定为对抗的批次先经去噪器处理。图中火焰表示训练参数，雪花表示冻结参数。

## 2. 问题设置与假设

对于一个 $K$ 类分类任务，作者将一个领域（domain）定义为输入分布 $D$ 与标签函数 $f:\mathcal X\to\{1,\ldots,K\}$ 组成的二元组。干净域记为

$$
\langle D_C,f_C\rangle,
$$

对抗域记为

$$
\langle D_A,f_A\rangle.
$$

假设空间 $\mathcal H$ 内的分类假设记为 $h:\mathcal X\to\{1,\ldots,K\}$。当从分布 $D$ 采样时，$h$ 与标签函数 $f$ 不一致的概率风险（更一般地以损失表示）定义为

$$
\mathcal R(h,f,D)=\mathbb E_{x\sim D}[\mathcal L(h(x),f(x))].
$$

其中 $\mathcal L$ 衡量分类器预测与标签的差异。相应地，干净风险与对抗风险分别为 $\mathcal R(h,f_C,D_C)$ 和 $\mathcal R(h,f_A,D_A)$。本研究中对抗数据由既有干净数据生成，故 $D_C$ 固定；用集合 $\mathcal D$ 表示所有合法对抗数据分布，满足 $D_A\in\mathcal D$。

**假设 1。** 合法攻击仅在干净样本上添加由 $\ell_p$ 范数约束、不会改变语义的不可察觉扰动 $\epsilon'$。存在有效真实标签函数 $f_A$，且对任意满足 $\|\epsilon'\|_p\le\epsilon$ 的扰动，都有

$$
\forall\epsilon'\quad \text{s.t.}\ \|\epsilon'\|_p\le\epsilon,\qquad f_A(x+\epsilon')=f_A(x).
$$

$\epsilon$ 为扰动预算，$\|\cdot\|_p$ 是威胁模型定义的 $\ell_p$ 范数。

**假设 2。** 对抗攻击不会改变干净数据的真实语义标签：

$$
\forall\epsilon'\quad \text{s.t.}\ \|\epsilon'\|_p\le\epsilon,\qquad f_A(x+\epsilon')=f_C(x).
$$

## 3. 理论依据：对抗风险与分布差异的关系

### 3.1 标签函数之间的关系

**推论 1。** 若假设 1 和假设 2 均成立，则

$$
\forall x\in\mathcal X,\quad f_C(x)=f_A(x).
$$

**说明 1。** 作者认为前两条假设属于有效对抗样本应当满足的基本前提，即攻击不应改变真实语义标签（Bartoldson et al., 2024）。因此，该问题与一般域适应不同：干净域和对抗域的真实标签函数相同。

### 3.2 理论分析

为简化论证，作者考虑二分类任务，其中 $f:\mathcal X\to\{0,1\}$、$h\in\mathcal H$，且 $h:\mathcal X\to\{0,1\}$。损失取 0–1 损失

$$
\mathcal L(h(x),f(x))=|h(x)-f(x)|.
$$

其余设定沿用第 2 节。

**定义 1：$L_1$ 散度。** 作者用可区分能力较强的 $L_1$ 散度衡量两分布的差异：

$$
d_1(D,D')=2\sup_{B\in\mathcal B}\left|\Pr_D[B]-\Pr_{D'}[B]\right|,
$$

其中 $\mathcal B$ 是相应可测子集组成的集合。

**定理 1。** 对任意假设 $h\in\mathcal H$ 以及合法对抗分布 $D_A\in\mathcal D$，有

$$
\boxed{\mathcal R(h,f_A,D_A)\le\mathcal R(h,f_C,D_C)+d_1(D_C,D_A)}.
$$

证明见附录 A。

**定义 2：最优干净分类器。** 在干净数据分布上使风险最小的假设定义为

$$
h_C^*=\arg\min_{h\in\mathcal H}\mathcal R(h,f_C,D_C).
$$

攻击者通常尝试破坏一个已经在干净数据上训练良好的分类器。根据定理 1，有

$$
\boxed{\mathcal R(h_C^*,f_A,D_A)\le\mathcal R(h_C^*,f_C,D_C)+d_1(D_C,D_A)}.\tag{1}
$$

由于 $h_C^*$、$f_C$ 与 $D_C$ 均固定，右侧第一项可以视为一个较小的常量。攻击者试图在 $\mathcal D$ 内选择某个 $D_A$，最大化对抗风险。若防御器使用分布差异检测对抗样本，攻击者为了躲避检测，必须尽可能**缩小**干净样本与对抗样本的分布差异。然而依据式 (1)，缩小 $d_1(D_C,D_A)$ 也会降低对抗风险的理论上界，与攻击者增大风险的目标形成冲突。作者认为，这有助于解释 SADD 在面对自适应攻击时的有效性，也启发了 DAD 的设计。

**与现有域适应理论的区别。** 早期工作（如 Song et al., 2019）曾将对抗训练视为域适应问题，但一般域适应的目标风险上界还需要额外常数，例如

$$
\mathcal R(h_C^*,f_A,D_A)\le\mathcal R(h_C^*,f_C,D_C)+d_1(D_C,D_A)+C.
$$

这里 $C$ 可能妨碍“分布差异下降”转化成“目标风险上界下降”。作者将对抗分类视为真实标签函数相同的特殊域适应任务，因此推导出**没有额外常数项**的上界，使最小化分布差异与降低对抗风险上界之间的关系更直接。

> **译者核验提示（非原文论断）**：定理 1 给出的是风险的**上界**，并不等价于“降低分布差异必然使实际风险单调下降”；这一逻辑区别对于设计 SAR 对抗检测方法特别重要。本译稿保留原作者的论证顺序，并将此提示单独列出。

## 4. 新框架：基于分布差异的对抗防御（DAD）

受到上述理论结果启发，作者提出具有两分支推理过程的 DAD。本节首先给出 MMD 的基础定义，再分别介绍 MMD-OPT 的训练、去噪器训练以及推理阶段的决策。详细符号说明见附录 B。

### 4.1 预备知识：最大均值差异

直接估计 $L_1$ 散度通常很困难，因为上确界难以从有限样本中准确逼近，尤其在高维场景下会出现显著的偏差与方差。本文因此改用具有无偏估计形式、能够利用小批次样本检验两分布差异的 MMD（Liu et al., 2020, 2021a；Zhang et al., 2023）。

令 $\mathcal X\subset\mathbb R^d$ 为可分度量空间，$P,Q$ 为定义在 $\mathcal X$ 上的 Borel 概率测度。从二者中分别独立同分布采样，得到

$$
S_X=\{x^{(i)}\}_{i=1}^{n},\qquad S_Z=\{z^{(i)}\}_{i=1}^{m}.
$$

核函数 $k:\mathcal X\times\mathcal X\to\mathbb R$ 对应再生核希尔伯特空间 $\mathcal H_k$，其均值嵌入定义为 $\mu_P=\mathbb E[k(\cdot,X)]$、$\mu_Q=\mathbb E[k(\cdot,Z)]$。MMD 为

$$
\begin{aligned}
\operatorname{MMD}(P,Q;\mathcal H_k)
&=\|\mu_P-\mu_Q\|_{\mathcal H_k}\\
&=\sqrt{\mathbb E[k(X,X')]+\mathbb E[k(Z,Z')]-2\mathbb E[k(X,Z)]}.
\end{aligned}
$$

对于特征核（characteristic kernel），$\mu_P=\mu_Q$ 当且仅当 $P=Q$，因此 MMD 为零当且仅当两分布相同。

实际计算使用 Gao 等人（2021）的无偏估计量（为便于与原式对应，训练中令两批次大小相同 $m=n$）：

$$
\boxed{\widehat{\operatorname{MMD}}^{2}_{u}(S_X,S_Z;k_\omega)
=\frac{1}{n(n-1)}\sum_{i\ne j}H_{ij}}.\tag{2}
$$

其中

$$
H_{ij}=k_\omega(x_i,x_j)+k_\omega(z_i,z_j)-k_\omega(x_i,z_j)-k_\omega(z_i,x_j).
$$

作者构造的核函数为

$$
\boxed{k_\omega(x,z)=\left[(1-\beta_0)s_{\widehat h_C^*}(x,z)+\beta_0\right]q(x,z)}.\tag{3}
$$

这里 $\beta_0\in(0,1)$；$q(x,z)$ 是带宽为 $\sigma_q$ 的高斯核，它与 $\beta_0$ 一起帮助保证 $k_\omega$ 仍为特征核；$s_{\widehat h_C^*}(x,z)$ 是通过干净数据上训练好的分类器 $\widehat h_C^*$ 的倒数第二层语义特征，度量 $x,z$ 相似度的深核函数。实践中它对应于去掉最后分类层的预训练特征提取器。

### 4.2 DAD 的训练过程

整个训练由两部分组成：**先优化 MMD 核函数，再训练去噪器**。

#### 一石：优化 MMD 检验统计量

根据 Liu 等人（2020）的研究，可以通过最大化下列目标来提高 MMD 检验的统计功效：

$$
J(P,Q;k_\omega)=\frac{\operatorname{MMD}^2(P,Q;k_\omega)}{\sigma(P,Q;k_\omega)},
$$

其中

$$
\sigma(P,Q;k_\omega)=\sqrt{4\left(\mathbb E[H_{12}H_{13}]-(\mathbb E[H_{12}])^2\right)}.
$$

但由于真实分布 $P,Q$ 未知，不能直接优化该目标，因此使用其估计量

$$
\boxed{\widehat J_\lambda(S_C,S_A;k_\omega)
:=\frac{\widehat{\operatorname{MMD}}^2_u(S_C,S_A;k_\omega)}{\widehat\sigma_\lambda(S_C,S_A;k_\omega)}}.\tag{4}
$$

这里 $\widehat\sigma_\lambda^2$ 是方差的正则化估计，原论文公式 (5) 为

$$
\boxed{\widehat\sigma_\lambda^2
=\frac{4}{n^3}\sum_{i=1}^{n}\left(\sum_{j=1}^{n}H_{ij}\right)^2
-\frac{4}{n^4}\left(\sum_{i=1}^{n}\sum_{j=1}^{n}H_{ij}\right)^2+\lambda}.\tag{5}
$$

$\lambda$ 是避免除零的小常数。此处作者假设 $m=n$，以得到 MMD 估计量的渐近分布。

在训练数据上最大化式 (4)，可得到优化核函数 $k_\omega^*$。作者定义

$$
\boxed{\operatorname{MMD\text{-}OPT}(S_X',S_Z')
=\widehat{\operatorname{MMD}}^2_u(S_X',S_Z';k_\omega^*)}.\tag{6}
$$

$S_X',S_Z'$ 可以是来自干净域或对抗域的任意两个样本批次。

**算法 1｜优化 MMD（据原文逐行翻译）**

```text
输入：干净训练数据 S_C^train；对抗训练数据 S_A^train；学习率 η；训练轮数 T
初始化：ω ← ω₀；λ ← 10⁻⁸
for epoch = 1,...,T:
    S'_C ← 从 S_C^train 抽取一个小批次
    S'_A ← 从 S_A^train 抽取一个小批次
    k_ω ← 按式 (3) 计算参数为 ω 的核函数
    M(ω) ← 按式 (2) 计算 MMD 无偏估计
    V_λ(ω) ← 按式 (5) 计算方差正则化估计
    Ĵ_λ(ω) ← M(ω)/√V_λ(ω)（式 (4)）
    ω ← ω + η∇_Adam Ĵ_λ(ω)
输出：优化核 k*_ω
```

原算法第 10 行使用符号 $\nabla_{\mathrm{Adam}}\widehat J_\lambda$，表达通过 Adam 执行对目标的梯度上升；译文沿用原写法而不擅自改成其他优化形式。

#### 第一只鸟：MMD-OPT 引导去噪器

作者采用 DUNET（Liao et al., 2018）作为去噪模型。先从高斯分布中采样噪声 $\mathbf n\sim\mathcal N(\mu,\sigma^2)$，并将其加到来自干净样本–标签对 $(S_C,Y_C)$ 的对抗样本 $S_A$ 上，得到

$$
S_{\mathrm{noise}}=S_A+\mathbf n.
$$

这一高斯噪声注入参考了“对去噪器—分类器管线施加平滑可获得可认证鲁棒性”的相关工作（Salman et al., 2020b；Carlini et al., 2023）；遵循 Lin 等人（2024），作者默认设置 $\mu=0,\sigma=0.25$。然后通过参数为 $\theta$ 的去噪器得到

$$
S_{\mathrm{denoised}}=g_\theta(S_{\mathrm{noise}}).
$$

理想情况下，去噪后的样本应具有与其干净对应样本相同的预测效果。受到第 3 节理论启发，作者同时最小化 MMD-OPT 与交叉熵：

$$
\boxed{g_{\theta^*}=\arg\min_{\theta}\left[
\operatorname{MMD\text{-}OPT}(S_C,g_\theta(S_{\mathrm{noise}}))
+\alpha\,\mathcal L_{\mathrm{ce}}\!\left(\widehat h_C^*\big(g_\theta(S_{\mathrm{noise}})\big),Y_C\right)
\right]}.\tag{7}
$$

其中 $\alpha>0$ 是正则化项（默认 $10^{-2}$）；$\widehat h_C^*$ 是预训练分类器。第一项要求输出分布接近干净数据分布，第二项要求去噪结果仍能够被正确分类。

**算法 2｜训练去噪器（据原文逐行翻译）**

```text
输入：(S_C^train,Y_C^train)；算法1得到的 k*_ω；预训练分类器 ĥ*_C；
      参数为 θ 的去噪器 g；学习率 η；训练轮数 T
初始化：μ ← 0；σ ← 0.25；α ← 10⁻²
for epoch = 1,...,T:
    (S'_C,Y'_C) ← 从干净数据和标签中抽取小批次
    S'_A ← 用 (S'_C,Y'_C) 生成的对抗样本
    n ← 从 N(μ,σ²) 生成高斯噪声
    S'_noise ← S'_A + n
    根据式 (6) 计算 MMD-OPT(S'_C,g_θ(S'_noise))
    根据式 (7) 更新 θ
输出：训练完成的去噪器 g_θ*
```

### 4.3 DAD 的推理过程

#### 第二只鸟：MMD-OPT 判别器

设干净验证批次为 $S_V$，待测试批次为 $S_T$。作者从训练集划出 $S_V$，并保证它不参与训练；它用来提供分布差异的**参考基准**。两批数据的统计差异为

$$
\boxed{\operatorname{MMD\text{-}OPT}(S_V,S_T)
=\widehat{\operatorname{MMD}}^2_u(S_V,S_T;k_\omega^*)}.\tag{8}
$$

将这个值与阈值 $t$ 比较，就可以判断测试批次是否具有足够显著的对抗分布特征。

#### 双分支推理

若 $\operatorname{MMD\text{-}OPT}(S_V,S_T)<t$，将 $S_T$ 视为干净数据，**直接**输入分类器，输出 $\widehat h_C^*(S_T)$；否则将其视为对抗数据，先由去噪器处理，输出 $\widehat h_C^*(g_{\theta^*}(S_T))$。因此 DAD 既避免对干净样本进行不必要的去噪，又为检测出的攻击样本保留了可利用的语义信息。

## 5. 实验

### 实验设置总览

**数据与分类器。** 数据集为 CIFAR-10（10 类，小规模）和 ImageNet-1K（1000 类，大规模）；分类器包括 ResNet [He et al., 2016]、WideResNet [Zagoruyko & Komodakis, 2016] 和 Swin Transformer [Liu et al., 2021b]。

**对照方法。** DAD 的双分支结构与早期 MagNet 相似，但后者已相对陈旧。作者按照 Lee & Kim（2023）的评估协议，比较 RobustBench 的先进对抗训练（AT）方法，以及经该研究选择的对抗净化（AP）方法。

**评估攻击。** 对 AP 基线使用 PGD+EOT：CIFAR-10 的 PGD 迭代 200 次、ImageNet-1K 为 20 次，EOT 均为 20；AT 基线使用 100 次更新的 AutoAttack，因为作者认为对抗训练已经在训练中见过 PGD，使用 PGD+EOT 评估可能产生高估。对 DAD，则基于整个防御流程设计自适应白盒攻击（算法 3），同时测试 PGD+EOT 与 AutoAttack；因 PGD+EOT 得到更低鲁棒准确率，正文表 1、2 报告该攻击结果。CIFAR-10 使用 $\ell_\infty$ 的 $\epsilon=8/255$ 与 $\ell_2$ 的 $\epsilon=0.5$，ImageNet-1K 使用 $\ell_\infty$ 的 $\epsilon=4/255$。

**训练攻击与参数。** 为避免与评估攻击相同造成偏差，MMD-OPT 和去噪器训练使用 $\ell_\infty$ 下的 MMA 攻击（Gao et al., 2022），而测试采用此前未见的 PGD+EOT 与 AutoAttack。优化 MMD 的学习率为 $2\times10^{-4}$，训练 200 轮；去噪器训练 60 轮，初始学习率 $10^{-3}$，第 45、60 轮除以 10 以缓解鲁棒过拟合。

### 算法 3：针对 DAD 的自适应白盒 PGD+EOT

该攻击不是对分类器单独施加 PGD，而是把 **MMD-OPT 检测决策、去噪器、分类器的整体机制**纳入梯度计算，避免将检测器看作“攻击者不可见”。

```text
输入：干净样本标签对 (S_C,Y_C)；k*_ω；预训练分类器 ĥ*_C；
      参数 θ 的去噪器 g；扰动上限 ε；步长 η；PGD 轮数 T；EOT 轮数 K
初始化：S_A ← S_C；μ ← 0；σ ← 0.25；α ← 10⁻²；t ← 0.05
for PGD iteration = 1,...,T:
    G_EOT ← 0
    通过式 (6) 计算 MMD-OPT(S_C,S_A)
    for EOT iteration = 1,...,K:
        if MMD-OPT(S_C,S_A) < t:
            G_EOT ← G_EOT + ∇_{S_A}[MMD-OPT(S_C,S_A)
                        + α·L_ce(ĥ*_C(S_A),Y_C)]
        else:
            n ← 从 N(μ,σ²) 生成高斯噪声
            S_noise ← S_A + n
            G_EOT ← G_EOT + ∇_{S_A}[MMD-OPT(S_C,S_A)
                        + α·L_ce(ĥ*_C(g_θ(S_noise)),Y_C)]
        end if
    end for
    G_EOT ← G_EOT / K
    S_A ← Π_{B_ε(S_C)}[S_A + η·sign(G_EOT)]
end for
输出：对抗数据 S_A
```

**原文核验注记**：算法 3 初始化阈值为 $t=0.05$，正文第 5.3 节与表 6 又给出 CIFAR-10 使用 $t=0.5$ 的选择。两者在所提供 PDF 中确有不同，此处原样保留，不擅自统一。算法攻击梯度的检测项写为 $\operatorname{MMD\text{-}OPT}(S_C,S_A)$，而推理端是 $\operatorname{MMD\text{-}OPT}(S_V,S_T)$，符号也按原文分别保留。

### 5.1 抵御自适应白盒攻击

**表 1｜CIFAR-10 在两种威胁约束下的普通准确率和鲁棒准确率（%）**

| 威胁模型 | 基础分类器 | 方法 | 类型 | 普通准确率 | 鲁棒准确率 |
|---|---|---|---|---:|---:|
| $\ell_\infty, 8/255$ | WRN-28-10 | Gowal (2021) | AT | 87.51 | 63.38 |
| $\ell_\infty, 8/255$ | WRN-28-10 | Gowal (2020)* | AT | 88.54 | 62.76 |
| $\ell_\infty, 8/255$ | WRN-28-10 | Pang (2022a) | AT | 88.62 | 61.04 |
| $\ell_\infty, 8/255$ | WRN-28-10 | Yoon (2021) | AP | 85.66 | 33.48 |
| $\ell_\infty, 8/255$ | WRN-28-10 | Nie (2022) | AP | 90.07 | 46.84 |
| $\ell_\infty, 8/255$ | WRN-28-10 | Lee & Kim (2023) | AP | 90.16 | 55.82 |
| $\ell_\infty, 8/255$ | WRN-28-10 | **DAD（本文）** | 本文 | **94.16 ± 0.08** | **67.53 ± 1.07** |
| $\ell_\infty, 8/255$ | WRN-70-16 | Rebuffi (2021)* | AT | 92.22 | 66.56 |
| $\ell_\infty, 8/255$ | WRN-70-16 | Gowal (2021) | AT | 88.75 | 66.10 |
| $\ell_\infty, 8/255$ | WRN-70-16 | Gowal (2020)* | AT | 91.10 | 65.87 |
| $\ell_\infty, 8/255$ | WRN-70-16 | Yoon (2021) | AP | 86.76 | 37.11 |
| $\ell_\infty, 8/255$ | WRN-70-16 | Nie (2022) | AP | 90.43 | 51.13 |
| $\ell_\infty, 8/255$ | WRN-70-16 | Lee & Kim (2023) | AP | 90.53 | 56.88 |
| $\ell_\infty, 8/255$ | WRN-70-16 | **DAD** | 本文 | **93.91 ± 0.11** | **67.68 ± 0.87** |
| $\ell_2, 0.5$ | WRN-28-10 | Rebuffi (2021)* | AT | 91.79 | 78.80 |
| $\ell_2, 0.5$ | WRN-28-10 | Augustin (2020)† | AT | 93.96 | 78.79 |
| $\ell_2, 0.5$ | WRN-28-10 | Sehwag (2022)† | AT | 90.93 | 77.24 |
| $\ell_2, 0.5$ | WRN-28-10 | Yoon (2021) | AP | 85.66 | 73.32 |
| $\ell_2, 0.5$ | WRN-28-10 | Nie (2022) | AP | 91.41 | 79.45 |
| $\ell_2, 0.5$ | WRN-28-10 | Lee & Kim (2023) | AP | 90.16 | 83.59 |
| $\ell_2, 0.5$ | WRN-28-10 | **DAD** | 本文 | **94.16 ± 0.08** | **84.38 ± 0.81** |
| $\ell_2, 0.5$ | WRN-70-16 | Rebuffi (2021)* | AT | 95.74 | 82.32 |
| $\ell_2, 0.5$ | WRN-70-16 | Gowal (2020)* | AT | 94.74 | 80.53 |
| $\ell_2, 0.5$ | WRN-70-16 | Rebuffi (2021) | AT | 92.41 | 80.42 |
| $\ell_2, 0.5$ | WRN-70-16 | Yoon (2021) | AP | 86.76 | 75.66 |
| $\ell_2, 0.5$ | WRN-70-16 | Nie (2022) | AP | 92.15 | 82.97 |
| $\ell_2, 0.5$ | WRN-70-16 | Lee & Kim (2023) | AP | 90.53 | 83.57 |
| $\ell_2, 0.5$ | WRN-70-16 | **DAD** | 本文 | **93.91 ± 0.11** | **84.03 ± 0.75** |

* 表示使用额外数据训练；† 表示使用 WRN-34-10。DAD 报告 5 次运行的均值与标准差。正文报告 DAD 在这些比较中能够同时提高干净准确率与鲁棒准确率。附录 D.1 还对 BPDA+EOT 给出了独立评估。

**表 2｜ImageNet-1K 上 $\ell_\infty,\epsilon=4/255$ 的结果（ResNet-50，%）**

| 方法 | 类型 | 普通准确率 | 鲁棒准确率 |
|---|---|---:|---:|
| Salman et al. (2020a) | AT | 64.02 | 34.96 |
| Engstrom et al. (2019) | AT | 62.56 | 29.22 |
| Wong et al. (2020) | AT | 55.62 | 26.24 |
| Nie et al. (2022) | AP | 71.48 | 38.71 |
| Lee & Kim (2023) | AP | 70.74 | 42.15 |
| **DAD** | 本文 | **78.61 ± 0.04** | **53.85 ± 0.23** |

DAD 在 ImageNet-1K 上较最强 AP 基线的鲁棒准确率提高至少 **11.70** 个百分点，普通准确率提高至少 **7.13** 个百分点。作者据此认为，在大规模数据上，识别干净/对抗分布差异比准确学习干净图像的概率密度更易实现。

### 5.2 抵御未知迁移攻击

由于 MMD-OPT 与去噪器在训练时使用了对抗样本，作者考察其泛化/迁移能力。在 WRN-28-10 上训练 DAD，随后让不同目标模型生成未知迁移攻击，包括 WRN-70-16、ResNet-18、ResNet-50 和 Swin Transformer；攻击者无法访问 WRN-28-10 的参数，因此作者将此设定视为灰盒。攻击包括 200 步 PGD+EOT $\ell_\infty$ 和 C&W $\ell_2$。

**表 3｜不同模型生成的未知迁移攻击下 DAD 的鲁棒准确率（%，5 次均值 ± 标准差）**

| 攻击 | 扰动上限 | WRN-70-16 | RN-18 | RN-50 | Swin-T |
|---|---|---:|---:|---:|---:|
| PGD+EOT $\ell_\infty$ | $8/255$ | 80.84 ± 0.46 | 80.78 ± 0.60 | 81.47 ± 0.30 | 81.46 ± 0.29 |
| PGD+EOT $\ell_\infty$ | $12/255$ | 80.26 ± 0.60 | 80.54 ± 0.45 | 80.98 ± 0.36 | 80.40 ± 0.41 |
| C&W $\ell_2$ | $0.5$ | 82.45 ± 0.19 | 91.30 ± 0.20 | 89.26 ± 0.11 | 93.45 ± 0.17 |
| C&W $\ell_2$ | $1.0$ | 81.20 ± 0.39 | 90.37 ± 0.17 | 88.65 ± 0.22 | 93.41 ± 0.18 |

作者据此认为方法能够较好泛化到训练过程中未见的迁移攻击。

### 5.3 消融研究

**测试批次大小。** 利用统计分布差异需要批量处理。作者令测试批次大小从 10 变至 110，并考察 CIFAR-10 普通准确率。图 2（上）显示批次超过约 100 后性能更稳定，因此所有正式测试均设批次为 100。

**混合批次。** 作者考虑每批同时存在 CEs 与 AEs 的更困难情形，攻击为自适应白盒 PGD+EOT，$\ell_\infty$ 预算 $8/255$。当对抗比例从 0% 增大时，混合准确率先从 90% 以上降至约 80%；原因是干净样本比例高时，MMD-OPT 可能将整个混合批次判为干净。对抗比例超过约 30% 后，准确率逐步降至约 70%；原因是 MMD-OPT 倾向将整个批次视作对抗样本，统一经过去噪器处理。不过作者仍报告 DAD 优于多种基线（附录 D.2）。

![图2 批次大小与混合攻击比例](assets/18/fig2-批次规模与混合比例.png)

**图 2｜** 上：批次大小与普通准确率；下：每批对抗样本比例与混合准确率，均为 5 次实验的均值和标准差。

**MMD-OPT 阈值。** 附录 D.3 对不同阈值进行比较。作者根据验证数据选择 CIFAR-10 的阈值 $0.5$，ImageNet-1K 的阈值 $0.02$。后者较小，是因为 ImageNet-1K 的攻击预算仅 $4/255$，对抗分布理论上更接近干净分布；当扰动预算趋向 0 时，两者的分布差异也应趋近于 0。

**式 (7) 的权重 $\alpha$。** 附录 D.4 显示，增大 $\alpha$ 往往降低鲁棒准确率。增大交叉熵项的相对权重会削弱 MMD-OPT 的影响，与第 3 节强调分布差异的重要性相吻合。

**高斯噪声注入。** 附录 D.5 报告，加入训练时的高斯噪声可改善 DAD 的泛化与鲁棒性。

**双分支结构。** 附录 D.6 对比只使用去噪器与同时使用去噪器 + MMD-OPT 的方案；作者发现双分支设计能明显提高干净准确率。

### 5.4 计算资源

附录 D.7 给出 DAD 的训练与测试开销。作者认为，与从头对抗训练分类器相比，DAD 由于复用已有分类器并仅额外训练较轻量的检测器和去噪器，训练开销较低；与依赖多步扩散模型的 AP 基线相比，推理速度也更快。详细 GPU、显存、时间见附录表 10、11。

### 5.5 与对抗训练结合

作者将 DAD 与 Vanilla AT（Madry et al., 2018）、TRADES（Zhang et al., 2019）、MART（Wang et al., 2020）和 TRADES-AWP（Wu et al., 2020）组合：干净批次直接由对抗训练分类器预测，被检测为对抗的批次先经 DAD 去噪再分类。附录 D.8 的表 12 在多个批次大小和攻击混合比例下给出了实验结果，显示这种组合通常可以提高混合准确率，但并非每一个比例下都必然增益。

## 6. 相关研究

**统计式对抗数据检测。** Gao 等人（2021）指出 MMD 对对抗样本分布变化敏感，可用 CEs/AEs 的统计差异过滤攻击样本，并具有检测未见攻击的能力。Zhang 等人（2023）进一步利用多个扰动下的期望扰动分数（EPS）构建检测统计量。

**基于去噪器的对抗防御。** 这类方法通常在分类前使用生成模型将对抗输入移回干净数据附近，常称为对抗净化（AP）。早期 MagNet（Meng & Chen, 2017）先用检测器拒绝部分攻击，再用自编码器净化其余样本；后续工作采用 GAN、分数模型和扩散模型（Liao et al., 2018；Samangouei et al., 2018；Song et al., 2018；Yoon et al., 2021；Nie et al., 2022）。较新扩散净化方法常依赖准确估计干净数据密度，但在复杂数据上密度估计也可能不准确（Chen et al., 2024）。DAD 的区别是**不做完整密度估计，而直接学习干净/对抗数据的分布差异**。

## 7. 关于批次级检测的讨论

**局限与用户在线推理解决方案。** DAD 依赖批次级分布统计，因此小批次会损害检测稳定性（见图 2）。作者建议将单个用户样本动态存入队列，积累到足够数量（例如 50 个）后统一检测。这会产生等待延迟，但在输入到达频繁的系统中可能可接受。另一方向是研究在更小样本规模下仍稳定的分布差异统计量。

**超出在线推理的应用。** DAD 也适用于微调数据清洗：在预训练模型面向下游任务微调之前，先批量识别并处理其中的对抗数据，而不是简单丢弃所有可疑样本。在罕见疾病图像等数据稀缺领域，这种“保留有用信息”的价值尤其明显。

## 8. 结论

SADD 已从经验上表明分布差异有助于识别对抗样本，但以“检测到就丢弃”作为防御会损失潜在干净信息。基于“缩小分布差异能够降低对抗风险上界”的理论分析，本文提出 DAD：让同一个 MMD-OPT 同时充当去噪器的训练引导与推理阶段的判别器。由于没有直接丢弃数据，双分支防御可兼顾干净准确率和鲁棒准确率。作者希望该方法能够推动更多以分布差异为基础的对抗防御研究。

### 致谢

Jiacheng Zhang 获 Melbourne Research Scholarship 资助，并感谢 Qiwei Tian 和 Ruijiang Dong 的讨论；Feng Liu 的研究受到澳大利亚研究理事会（ARC）项目 DE240101089、LP240100101、DP230101540，以及 NSF&CSIRO Responsible AI 项目 2303037 支持；Benjamin I. P. Rubinstein 受到 ARC DP220102269 支持。本研究还获得墨尔本大学 Research Computing Services 与 Petascale Campus Initiative 的计算资源支持。

### 影响声明（Impact Statement）

对抗防御研究涉及重要伦理问题。作者使用得到广泛接受的公开基准数据集，以保证公平性与可比性；评估覆盖多种攻击类型及强度，力求全面反映防御性能。所提出的防御算法可用于提高机器学习模型鲁棒性和现实系统可靠性。作者表示将与科研社区合作，推动对抗防御的负责任开发与使用。

---

# 附录

## 附录 A：定理 1 的证明

**定理 1。** 对 $h\in\mathcal H$ 和 $D_A\in\mathcal D$，有

$$
\mathcal R(h,f_A,D_A)\le\mathcal R(h,f_C,D_C)+d_1(D_C,D_A).
$$

**证明。** 令 $\phi_C$ 和 $\phi_A$ 分别为 $D_C$、$D_A$ 的概率密度函数。将差项添加并相减，可得

$$
\begin{aligned}
\mathcal R(h,f_A,D_A)
={}&\mathcal R(h,f_A,D_A)+\mathcal R(h,f_C,D_C)
-\mathcal R(h,f_C,D_C)\\
&+\mathcal R(h,f_A,D_C)-\mathcal R(h,f_A,D_C).
\end{aligned}
$$

应用三角不等式，对两项差值分别估计：

$$
\begin{aligned}
\mathcal R(h,f_A,D_A)
\le{}&\mathcal R(h,f_C,D_C)
+\left|\mathcal R(h,f_A,D_C)-\mathcal R(h,f_C,D_C)\right|\\
&+\left|\mathcal R(h,f_A,D_A)-\mathcal R(h,f_A,D_C)\right|\\
\le{}&\mathcal R(h,f_C,D_C)+\mathbb E\big[|f_C(x)-f_A(x)|\big]\\
&+\left|\mathcal R(h,f_A,D_A)-\mathcal R(h,f_A,D_C)\right|\\
\le{}&\mathcal R(h,f_C,D_C)+\mathbb E\big[|f_C(x)-f_A(x)|\big]\\
&+\int |\phi_C(x)-\phi_A(x)|\,|h(x)-f_A(x)|\,dx\\
\overset{(a)}\le{}&\mathcal R(h,f_C,D_C)+\mathbb E\big[|f_C(x)-f_A(x)|\big]+d_1(D_C,D_A)\\
\overset{(b)}={}&\mathcal R(h,f_C,D_C)+\mathbb E\big[|f_C(x)-f_C(x)|\big]+d_1(D_C,D_A)\\
={}&\mathcal R(h,f_C,D_C)+d_1(D_C,D_A).
\end{aligned}
$$

其中 (a) 由定义 1 得到，(b) 使用推论 1，即 $f_C=f_A$。证毕。

**译者核验说明**：原论文第 13 页的证明是跨栏排版，其推导中有分布下期望的简写；上式尽量保留相同估计链及符号。遇到概率测度、积分变量或因子 2 的严格问题，请结合附录 A 原页核验，不应将译者的排版重写视为原论文额外证明。

## 附录 B：第 4 节的数学符号

| 符号 | 解释 |
|---|---|
| $\mathcal X$ | $\mathbb R^d$ 中的可分度量空间 |
| $P,Q$ | 定义在 $\mathcal X$ 上的 Borel 概率测度 |
| $k_\omega$ | 参数为 $\omega$ 的 RKHS 核函数 |
| $\mu_P,\mu_Q$ | 两个概率分布的核均值嵌入 |
| $\beta_0$ | 属于 $(0,1)$ 的常数 |
| $q$ | 带宽为 $\sigma_q$ 的高斯核 |
| $J$ | 优化 MMD 的目标函数 |
| $\mu,\sigma$ | 噪声均值与标准差 |
| $\lambda$ | 防止除零的小正则化常数 |
| $\mathbf n$ | 高斯噪声，$\mathbf n\sim\mathcal N(\mu,\sigma^2)$ |
| $g_\theta$ | 参数为 $\theta$ 的去噪器 |
| $S_C$ | 干净数据样本 |
| $Y_C$ | 干净样本对应的真实标签 |
| $S_A$ | 对抗样本 |
| $S_{\rm noise}$ | 注入噪声后的对抗样本 |
| $S_{\rm denoised}$ | 去噪后的样本 |
| $\alpha$ | 正则化权重 |
| $S_X,S_Z$ | 分别从 $P,Q$ IID 采集的 $n,m$ 个观测 |
| $\mathcal H_k$ | 再生核希尔伯特空间 |
| $H_{ij}$ | $k_\omega(x_i,x_j)+k_\omega(z_i,z_j)-k_\omega(x_i,z_j)-k_\omega(z_i,x_j)$ |
| $s_{\widehat h_C^*}$ | 依据语义特征计算相似度的深核函数 |
| $\widehat h_C^*$ | 在 CEs 上训练好的分类器 |

## 附录 C：详细实验设置

### C.1 数据集与目标模型

DAD 在 CIFAR-10 和 ImageNet-1K 上评估。CIFAR-10 含 50,000 张训练图像、10,000 张测试图像，分为 10 类。ImageNet-1K 包含 1000 类、1,281,167 张训练图像、50,000 张验证图像和 100,000 张测试图像。分类架构为 ResNet、WideResNet、Swin Transformer。按照 Lee & Kim（2023）的设置，CIFAR-10 主要使用 WRN-28-10 与 WRN-70-16，ImageNet-1K 使用 ResNet-50；迁移测试还包括 ResNet-18、ResNet-50、WRN-70-16、Swin Transformer。

### C.2 基线设置

尽管 MagNet 也是一种检测与净化双阶段的框架，但其年代较早，直接比较可能不公平。因此作者采用 RobustBench 收录的先进 AT 方法与 Lee & Kim（2023）选取的先进 AP 方法作为基线。

### C.3 评估设置

AP 基线使用 PGD+EOT，其中 CIFAR-10 的 PGD 迭代数为 200，ImageNet-1K 为 20，EOT 迭代数均为 20；AT 基线采用更新 100 次的 AutoAttack。对 DAD 分别运行考虑完整防御结构的自适应 PGD+EOT、AutoAttack，并报告更强的 PGD+EOT 结果。CIFAR-10 的 $\ell_\infty$、$\ell_2$ 攻击预算分别为 $8/255$ 与 $0.5$，ImageNet-1K 的 $\ell_\infty$ 预算为 $4/255$。BPDA+EOT 使用 Hill 等（2021）的默认实现。迁移实验使用 PGD+EOT $\ell_\infty$（预算 $8/255$、$12/255$）和迭代 200 次的 C&W $\ell_2$（预算 $0.5$、$1.0$）。

### C.4 DAD 实现细节

训练 MMD-OPT 和去噪器均采用与评估攻击不同的 MMA $\ell_\infty$ 攻击。CIFAR-10 的 MMA 预算 $8/255$、步长 $2/255$；ImageNet-1K 预算 $4/255$、步长 $1/255$。优化 MMD 的学习率为 $2\times10^{-4}$，训练 200 个 epoch。去噪器初始学习率 $10^{-3}$，训练 60 个 epoch，在第 45 与 60 个 epoch 学习率降为原来的十分之一。训练批次：CIFAR-10 为 500，ImageNet-1K 为 128；优化器为 Adam。为提高 ImageNet-1K 训练效率，从每一类别随机抽取 100 张图像，总计 100,000 张；推理时仍评估两个数据集的完整测试集，推理批次统一为 100。

## 附录 D：补充实验

### D.1 BPDA+EOT 攻击下的鲁棒性

**表 4｜CIFAR-10 的 $\ell_\infty(8/255)$ BPDA+EOT 评估（%）**

| 防御类型 | 分类器 | 方法 | 干净准确率 | 鲁棒准确率 | 二者平均 |
|---|---|---|---:|---:|---:|
| AT | RN-18 | Madry (2018) | 87.30 | 45.80 | 66.55 |
| AT | RN-18 | Zhang (2019) | 84.90 | 45.80 | 65.35 |
| AT | WRN-28-10 | Carmon (2019) | 89.67 | 63.10 | 76.39 |
| AT | WRN-28-10 | Gowal (2020) | 89.48 | 64.08 | 77.28 |
| AP | RN-18 | Yang (2019) | 94.80 | 40.80 | 67.80 |
| AP | RN-62 | Song (2018) | 95.00 | 9.00 | 52.00 |
| AP | WRN-28-10 | Hill (2021) | 84.12 | 54.90 | 69.51 |
| AP | WRN-28-10 | Yoon (2021) | 86.14 | 70.01 | 78.08 |
| AP | WRN-28-10 | Wang (2022) | 93.50 | 79.83 | 86.67 |
| AP | WRN-28-10 | Nie (2022) | 89.02 | 81.40 | 85.21 |
| AP | WRN-28-10 | Lee & Kim (2023) | 90.16 | 88.40 | 89.28 |
| **本文** | WRN-28-10 | **DAD** | **94.16 ± 0.08** | **87.13 ± 1.19** | **90.65** |

### D.2 混合数据批次消融

**表 5｜不同对抗样本比例下的混合准确率（%，CIFAR-10，WRN-28-10）**

| 方法 / AEs 占比 | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| Rebuffi 等（2021） | 85.10 | 82.68 | 80.27 | 77.86 | 75.45 | 73.03 | 70.62 | 68.21 | 65.79 | 63.38 |
| Augustin 等（2020） | 85.96 | 83.38 | 80.81 | 78.23 | 75.65 | 73.07 | 70.49 | 67.92 | 65.34 | 62.76 |
| Sehwag 等（2022） | 85.86 | 83.10 | 80.35 | 77.59 | 74.83 | 72.07 | 69.31 | 66.56 | 63.80 | 61.04 |
| Yoon 等（2021） | 81.80 | 76.83 | 71.87 | 66.90 | 61.94 | 56.97 | 52.01 | 47.04 | 42.08 | 37.11 |
| Nie 等（2022） | 85.75 | 81.42 | 77.10 | 72.78 | 68.46 | 64.13 | 59.81 | 55.49 | 55.16 | 46.84 |
| Lee & Kim（2023） | 86.73 | 83.29 | 79.86 | 76.42 | 72.99 | 69.56 | 66.12 | 62.69 | 59.25 | 55.82 |
| **DAD（本文）** | 91.22 ± 0.47 | 87.15 ± 0.58 | 81.77 ± 0.66 | 79.94 ± 0.66 | 77.78 ± 0.51 | 76.14 ± 0.69 | 74.22 ± 0.53 | 72.37 ± 0.74 | 69.56 ± 0.83 | 67.53 ± 1.07 |

### D.3 MMD-OPT 阈值敏感性

**表 6｜阈值改变时的准确率（%，CIFAR-10，WRN-28-10）**

| 阈值 $t$ | 干净准确率 | PGD+EOT $\ell_\infty$ | PGD+EOT $\ell_2$ | AutoAttack $\ell_\infty$ | AutoAttack $\ell_2$ |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 94.16 | 66.98 | 73.40 | 72.21 | 85.96 |
| 0.07 | 94.16 | 66.98 | 73.40 | 72.21 | 85.96 |
| 0.10 | 94.16 | 66.98 | 73.40 | 72.21 | 85.96 |
| 0.50 | 94.16 | 66.98 | 84.38 | 72.21 | 85.96 |
| 0.70 | 94.16 | 66.98 | 84.38 | 72.21 | 85.96 |
| 1.00 | 94.16 | 64.75 | 84.38 | 72.21 | 85.96 |

**注意**：附录表 6 的 $t=0.5$ 时 PGD+EOT $\ell_\infty$ 数值为 66.98，而正文表 1 对应 DAD 为 67.53 ± 1.07。原论文两个表确实如此，译稿不自行替换。

### D.4 正则化权重 $\alpha$ 消融

**表 7｜式 (7) 的 $\alpha$ 对结果的影响（%，CIFAR-10）**

| $\alpha$ | 干净准确率 | PGD+EOT $\ell_\infty$ 鲁棒准确率 |
|---:|---:|---:|
| 0.01 | 94.16 | 67.53 |
| 0.05 | 94.16 | 50.70 |
| 0.10 | 94.16 | 45.35 |

较大的交叉熵权重降低了 MMD-OPT 的相对作用，鲁棒准确率随之下降。

### D.5 高斯噪声注入消融

**表 8｜是否注入高斯噪声（%，WRN-28-10，5 次均值 ± 标准差）**

| 高斯噪声 | PGD+EOT $\ell_\infty$ | PGD+EOT $\ell_2$ |
|---|---:|---:|
| 不注入 | 65.31 ± 0.67 | 81.04 ± 0.52 |
| **注入** | **67.53 ± 1.07** | **84.38 ± 0.81** |

### D.6 双分支处理消融

**表 9｜仅用去噪器 vs. 去噪器 + MMD-OPT（%，WRN-28-10）**

| 模块 | 干净准确率 | PGD+EOT $\ell_\infty$ | PGD+EOT $\ell_2$ |
|---|---:|---:|---:|
| 仅去噪器 | 85.07 ± 0.16 | **71.76 ± 0.65** | **85.01 ± 0.50** |
| 去噪器 + MMD-OPT | **94.16 ± 0.08** | 67.53 ± 1.07 | 84.37 ± 0.81 |

**重要权衡**：双分支方案显著提高了干净准确率（约 9 个百分点），但该消融中的鲁棒准确率略低于“仅去噪器”版本。这是原论文报告的事实，不能笼统说联合检测在所有指标上都优于单独去噪。

### D.7 计算资源

**表 10｜完整训练（优化 MMD + 训练去噪器）的用时与显存**

| 数据集 | GPU | 批次大小 | 分类器 | 训练时间 (时:分:秒) | 显存 (MB) |
|---|---|---:|---|---|---:|
| CIFAR-10 | 2 × NVIDIA A100 | 500 | RN-18 | 00:28:17 | 5927 |
| CIFAR-10 | 2 × NVIDIA A100 | 500 | WRN-28-10 | 00:55:34 | 6276 |
| ImageNet-1K | 4 × NVIDIA A100 | 128 | RN-50 | 09:52:50 | 97354 |

**表 11｜完整测试集推理时间（时:分:秒）**

| 数据集 | GPU | 测试批次 | 分类器 | 推理时间 |
|---|---|---:|---|---|
| CIFAR-10（10,000 张） | 1 × NVIDIA A100 | 100 | WRN-28-10 | 00:00:32 |
| ImageNet-1K（50,000 张） | 2 × NVIDIA A100 | 100 | RN-50 | 00:03:08 |

作者指出，在 ImageNet-1K 上训练成本约 10 小时，MMD 优化在 CIFAR-10 上通常不足 1 分钟。虽然多训练两个模块，DAD 在其评估设置下比扩散净化基线具有更高的推理效率，也避免了必须训练大型生成模型的前提。应注意这里的显存数字和硬件配置均来自原论文实验环境。

### D.8 与对抗训练的结合

**表 12｜不同测试批次大小、不同对抗样本比例下的混合准确率（%，CIFAR-10，PGD+EOT $\ell_\infty$、$8/255$）**

作者测试批次规模 $25,50,100,150$，并将 Vanilla AT、TRADES、MART 与 TRADES-AWP 分别和 DAD 结合。下表完整保留原论文表 12 中的四组实验数值；“+ DAD”表示检测与分支去噪后再交给相应对抗训练分类器。数值随批次规模及攻击比例变化，在个别组合下可能出现轻微下降。

| 测试批次大小 | 防御方式 | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 25 | Vanilla AT | 71.89 | 68.80 | 65.72 | 62.63 | 59.55 | 56.46 | 53.38 | 50.29 | 47.21 | 44.12 |
| 25 | 　+ DAD | 72.81 | 69.08 | 66.32 | 62.67 | 60.69 | 56.98 | 54.60 | 50.82 | 48.87 | 45.75 |
| 25 | TRADES | 70.29 | 67.70 | 65.11 | 62.52 | 59.92 | 57.33 | 54.74 | 52.15 | 49.56 | 46.97 |
| 25 | 　+ DAD | 70.99 | 67.73 | 65.67 | 63.46 | 60.88 | 57.87 | 55.80 | 52.92 | 50.98 | 48.10 |
| 25 | MART | 68.63 | 66.25 | 63.86 | 61.47 | 59.08 | 56.70 | 54.31 | 51.92 | 49.54 | 47.15 |
| 25 | 　+ DAD | 69.34 | 66.67 | 64.34 | 61.78 | 60.05 | 57.27 | 55.16 | 52.48 | 51.10 | 48.46 |
| 25 | TRADES-AWP | 69.52 | 67.22 | 64.92 | 62.62 | 60.32 | 58.02 | 55.72 | 53.42 | 51.12 | 48.82 |
| 25 | 　+ DAD | 70.22 | 66.98 | 65.56 | 62.46 | 61.12 | 58.18 | 57.03 | 54.65 | 53.40 | 49.99 |
| 50 | Vanilla AT | 71.89 | 68.81 | 65.73 | 62.65 | 59.57 | 56.49 | 53.41 | 50.33 | 47.25 | 44.17 |
| 50 | 　+ DAD | 72.84 | 69.57 | 66.55 | 62.93 | 60.74 | 57.12 | 53.88 | 51.21 | 48.82 | 46.91 |
| 50 | TRADES | 70.28 | 67.69 | 65.09 | 62.50 | 59.90 | 57.30 | 54.71 | 52.11 | 49.52 | 46.92 |
| 50 | 　+ DAD | 70.17 | 67.80 | 65.38 | 62.64 | 59.99 | 57.47 | 55.45 | 52.90 | 51.10 | 49.27 |
| 50 | MART | 68.63 | 66.24 | 63.86 | 61.47 | 59.08 | 56.69 | 54.30 | 51.92 | 49.53 | 47.14 |
| 50 | 　+ DAD | 68.75 | 66.34 | 64.54 | 62.60 | 59.41 | 58.07 | 56.78 | 55.14 | 53.51 | 51.35 |
| 50 | TRADES-AWP | 69.52 | 67.23 | 64.93 | 62.64 | 60.34 | 58.04 | 55.75 | 53.45 | 51.16 | 48.86 |
| 50 | 　+ DAD | 69.44 | 67.10 | 65.18 | 62.80 | 60.49 | 57.98 | 56.18 | 54.25 | 52.34 | 51.10 |
| 100 | Vanilla AT | 71.88 | 68.79 | 65.71 | 62.62 | 59.53 | 56.44 | 53.35 | 50.27 | 47.18 | 44.09 |
| 100 | 　+ DAD | 72.23 | 69.14 | 65.82 | 63.74 | 59.87 | 58.01 | 56.08 | 53.36 | 51.50 | 49.20 |
| 100 | TRADES | 70.28 | 67.69 | 65.09 | 62.49 | 59.89 | 57.30 | 54.70 | 52.10 | 49.51 | 46.91 |
| 100 | 　+ DAD | 70.36 | 67.79 | 65.22 | 63.58 | 60.62 | 58.31 | 57.04 | 55.51 | 53.38 | 51.58 |
| 100 | MART | 68.64 | 66.26 | 63.87 | 61.49 | 59.11 | 56.73 | 54.35 | 51.96 | 49.58 | 47.20 |
| 100 | 　+ DAD | 68.75 | 66.35 | 64.50 | 62.61 | 59.50 | 58.02 | 56.77 | 54.97 | 53.51 | 51.40 |
| 100 | TRADES-AWP | 69.52 | 67.22 | 64.92 | 62.62 | 60.31 | 58.01 | 55.71 | 53.41 | 51.11 | 48.81 |
| 100 | 　+ DAD | 69.64 | 67.49 | 64.97 | 63.61 | 61.10 | 59.30 | 57.87 | 56.40 | 54.24 | 52.06 |
| 150 | Vanilla AT | 71.89 | 68.80 | 65.71 | 62.62 | 59.54 | 56.45 | 53.36 | 50.27 | 47.18 | 44.09 |
| 150 | 　+ DAD | 72.06 | 69.17 | 65.96 | 62.86 | 59.68 | 58.92 | 55.09 | 52.39 | 49.90 | 47.97 |
| 150 | TRADES | 70.27 | 67.67 | 65.08 | 62.49 | 59.89 | 57.30 | 54.71 | 52.12 | 49.52 | 46.93 |
| 150 | 　+ DAD | 70.59 | 67.87 | 65.43 | 63.35 | 61.58 | 60.05 | 58.23 | 56.13 | 53.68 | 51.68 |
| 150 | MART | 68.64 | 66.26 | 63.87 | 61.48 | 59.09 | 56.71 | 54.32 | 51.93 | 49.55 | 47.16 |
| 150 | 　+ DAD | 68.56 | 66.48 | 64.07 | 62.06 | 60.99 | 59.37 | 57.47 | 55.69 | 53.55 | 51.68 |
| 150 | TRADES-AWP | 69.53 | 67.23 | 64.93 | 62.63 | 60.34 | 58.04 | 55.74 | 53.44 | 51.14 | 48.84 |
| 150 | 　+ DAD | 69.70 | 67.43 | 64.98 | 63.53 | 62.26 | 60.05 | 57.99 | 56.14 | 54.25 | 52.18 |

## 附录 E：详细相关工作

### 对抗攻击

对抗样本通过向干净图像加入细微扰动诱导错误预测。FGSM（Goodfellow et al., 2015）沿损失梯度符号方向施加扰动；BIM（Kurakin et al., 2017）将其扩展为多步迭代；PGD（Madry et al., 2018）加入随机初始化并在扰动预算内重复投影更新；C&W（Carlini & Wagner, 2017）通过优化精心设计的目标构造攻击，并可实现目标攻击；AutoAttack（Croce & Hein, 2020a）集合多种白盒与黑盒攻击，被广泛用于基准测试，但计算代价较高。MMA（Gao et al., 2022）提供较快的最小边界攻击评估替代方案。对于随机化防御，EOT（Athalye et al., 2018b）用于估计期望梯度；BPDA（Athalye et al., 2018a）以可微替代应对梯度遮蔽。Lee & Kim（2023）认为 PGD+EOT 对去噪器型防御尤其有效。

### 对抗检测

较轻量的防御选择是检测并拒绝对抗输入。过去的方法利用深度网络隐藏层特征统计，如 Ma et al.（2018）的局部内在维数（LID）、Lee et al.（2018）的马氏距离得分，以及 Raghuram et al.（2021）的中间层表示检测。Deng et al.（2021）通过加入均匀噪声训练贝叶斯网络检测对抗输入。另一类方法为分类器附加拒识选项：Stutz et al.（2020）用置信度校准的对抗训练，使攻击样本预测置信度降低；Pang et al.（2022b）结合置信度和 R-Con 指标。但这些方法通常需要针对特定分类器或攻击方式训练检测器，可能限制其未知攻击泛化。SADD 转而利用数据分布信息：Gao et al.（2021）使用 MMD，Zhang et al.（2023）提出期望扰动分数 EPS 并构建 EPS-MMD。尽管有效，传统 SADD 仍可能丢弃所有包含攻击样本的数据批次，而本文尝试避免浪费输入数据。

### 对抗训练

Vanilla AT（Madry et al., 2018）在训练中直接生成 AEs 以学习相应分布。Song et al.（2019）把攻击视为域适应，通过缩小分布差异提高泛化；Zhang et al.（2019）使用理论上界设计代理损失；Wang et al.（2020）强调误分类样本在鲁棒性中的作用，并引入正则化。Ding et al.（2020）通过样本相关扰动预算进行重加权；Zhang et al.（2021）的 GAIRAT 根据样本到类别边界的距离动态赋权；Wang et al.（2021）通过概率间隔进行攻击样本重加权；Zhou et al.（2023b）联合相位域对抗训练与幅度预处理；Zhang et al.（2024）对重要像素区域进行重加权。另有工作研究数据增强（Gowal et al., 2021；Rebuffi et al., 2021）与超参数选择（Gowal et al., 2020；Pang et al., 2021）。作者认为，AT 虽然可以对特定攻击取得鲁棒性，却常面临普通准确率下降和训练成本升高。DAD 不重新训练鲁棒分类器，而是保留已有分类器，将轻量检测与去噪作为前置模块。

### 基于去噪器的对抗防御

基于去噪器的防御通常在分类前把 AEs 推回干净样本附近，常称为 AP。早期 MagNet（Meng & Chen, 2017）先检测并丢弃一部分 AEs，再利用自编码器净化剩余输入。Liao et al.（2018）训练 DUNET，在高层表示空间减小对抗样本与干净样本距离。Samangouei et al.（2018）使用在干净数据上训练的 GAN 将攻击样本投影到生成流形。Song et al.（2018）注意到 AEs 往往处于图像分布的低概率区域，并尝试增大测试输入的概率。Naseer et al.（2020）用条件 GAN 与评论网络进行极小极大训练。Yoon et al.（2021）提出分数模型净化，Nie et al.（2022）提出先加噪后求解逆时间 SDE 的扩散净化；Zhou et al.（2023a）使用互补掩码破坏扰动，再以引导去噪恢复预测特征。

许多 AP 方法依赖“能够准确学习干净数据概率密度的生成模型”这一条件，但即使是扩散模型也可能估计失准（Chen et al., 2024）。与它们不同，DAD 直接最小化分布差异。Nayak et al.（2023）也曾将 MMD 用作去噪器的训练正则项，但本文使用对对抗分布更敏感的 MMD-OPT，并将其同时用于去噪引导与推理检测。

## 附录 F：批次级检测的进一步讨论

**批次统计假设检验的优点。** 一个重要优势是能有效控制误报率。例如，作者将 DAD 的最大误报率设置为 5%。Fang et al.（2022）从理论上指出，理想的逐样本异常检测需要 IID 与 OOD 数据的支持集之间存在间隔，但对抗场景中通常不存在这样的间隔，因此完美逐样本检测本身就很困难。

**在线推理的限制与解决方案。** DAD 依赖分布差异统计量，需要一批输入。批次太小会使稳定性下降。作者建议将到达的单样本先放入队列，当积累到例如 50 个时一起处理；对数据到达速率较低、时延敏感的系统，可根据输入速率动态调小批次，尽量缩短等待时间。但这意味着方法具有“更强鲁棒性 vs. 等待批处理”的实际权衡。另一个方向是开发小样本也稳健的统计量。Zhang et al.（2023）的期望扰动分数对此有启发，但计算本身较耗时，作者将其留作未来研究。

**非在线推理场景。** DAD 也适合用于下游任务的微调数据清洗：先在大规模数据上训练模型，再用 DAD 批量修复可能掺入对抗样本的下游数据，而不是直接丢弃可疑样本。对于获得高质量数据昂贵或稀缺的领域，这种数据保留思路具有实际价值。

## 参考文献

参考文献在本译稿中保持原作者、英文题名、发表会议或期刊以及年份，用于准确检索。以下文本与原版 PDF 第 10—12 页对应。

- Andriushchenko, M., Croce, F., Flammarion, N., and Hein, M. Square attack: A query-efficient black-box adversarial attack via random search. In ECCV, 2020.

- Athalye, A., Carlini, N., and Wagner, D. A. Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples. In ICML, 2018a.

- Athalye, A., Engstrom, L., Ilyas, A., and Kwok, K. Synthesizing robust adversarial examples. In ICML, 2018b.

- Augustin, M., Meinke, A., and Hein, M. Adversarial robustness on in- and out-distribution improves explainability. In ECCV, 2020.

- Bartoldson, B. R., Diffenderfer, J., Parasyris, K., and Kailkhura, B. Adversarial robustness limits via scalinglaw and human-alignment studies. In ICML, 2024.

- Ben-David, S., Blitzer, J., Crammer, K., and Pereira, F. Analysis of representations for domain adaptation. In NeurIPS, 2006.

- Ben-David, S., Blitzer, J., Crammer, K., Kulesza, A., Pereira, F., and Vaughan, J. W. A theory of learning from different domains. Mach. Learn., 79(1-2):151–175, 2010.

- Borgwardt, K. M., Gretton, A., Rasch, M. J., Kriegel, H., Sch ̈olkopf, B., and Smola, A. J. Integrating structured biological data by kernel maximum mean discrepancy. In Proceedings 14th International Conference on Intelligent Systems for Molecular Biology, 2006.

- Cao, Y., Wang, N., Xiao, C., Yang, D., Fang, J., Yang, R., Chen, Q. A., Liu, M., and Li, B. Invisible for both camera and lidar: Security of multi-sensor fusion based perception in autonomous driving under physical-world attacks. In IEEE Symposium on Security and Privacy, pp. 176–194, 2021.

- Carlini, N. and Wagner, D. A. Towards evaluating the robustness of neural networks. In IEEE Symposium on Security and Privacy, pp. 39–57. IEEE, 2017.

- Carlini, N., Tram`er, F., Dvijotham, K. D., Rice, L., Sun, M., and Kolter, J. Z. (certified!!) adversarial robustness for free! In ICLR, 2023.

- Carmon, Y., Raghunathan, A., Schmidt, L., Duchi, J. C., and Liang, P. Unlabeled data improves adversarial robustness. In NeurIPS, 2019.

- Chen, H., Dong, Y., Wang, Z., Yang, X., Duan, C., Su, H., and Zhu, J. Robust classification via a single diffusion model. In ICML, 2024.

- Croce, F. and Hein, M. Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks. In ICML, 2020a.

- Croce, F. and Hein, M. Minimally distorted adversarial examples with a fast adaptive boundary attack. In ICML, 2020b.

- Croce, F., Andriushchenko, M., Sehwag, V., Debenedetti, E., Flammarion, N., Chiang, M., Mittal, P., and Hein, M. Robustbench: a standardized adversarial robustness benchmark. arXiv preprint arXiv:2010.09670, 2020.

- Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., and Fei-Fei, L. Imagenet: A large-scale hierarchical image database. In CVPR, 2009.

- Deng, Z., Yang, X., Xu, S., Su, H., and Zhu, J. LiBRe: A practical Bayesian approach to adversarial detection. In CVPR, 2021.

- Ding, G. W., Sharma, Y., Lui, K. Y. C., and Huang, R. MMA training: Direct input space margin maximization through adversarial training. In ICLR, 2020.

- Dong, Y., Su, H., Wu, B., Li, Z., Liu, W., Zhang, T., and Zhu, J. Efficient decision-based black-box adversarial attacks on face recognition. In CVPR, 2019.

- Engstrom, L., Ilyas, A., Salman, H., Santurkar, S., and Tsipras, D. Robustness (python library), 2019. URL https://github.com/MadryLab/ robustness.

- Fang, Z., Li, Y., Lu, J., Dong, J., Han, B., and Liu, F. Is outof-distribution detection learnable? In NeurIPS, 2022.

- Finlayson, S. G., Bowers, J. D., Joichi Ito, J. L. Z., Beam, A. L., and Kohane., I. S. Adversarial attacks on medical machine learning. Science, 363(6433):1287–1289, 2019.

- Gandhar, A., Gupta, K., Pandey, A. K., and Raj, D. Fraud detection using machine learning and deep learning. SN Comput. Sci., 5(5):453, 2024.

- Gao, R., Liu, F., Zhang, J., Han, B., Liu, T., Niu, G., and Sugiyama, M. Maximum mean discrepancy test is aware of adversarial attacks. In ICML, 2021.

- Gao, R., Wang, J., Zhou, K., Liu, F., Xie, B., Niu, G., Han, B., and Cheng, J. Fast and reliable evaluation of adversarial robustness with minimum-margin attack. In ICML, 2022.

- Goodfellow, I. J., Shlens, J., and Szegedy, C. Explaining and harnessing adversarial examples. In ICLR, 2015.

- Gowal, S., Qin, C., Uesato, J., Mann, T. A., and Kohli, P. Uncovering the limits of adversarial training against norm-bounded adversarial examples. arXiv preprint arXiv:2010.03593, 2020.

- Gowal, S., Rebuffi, S., Wiles, O., Stimberg, F., Calian, D. A., and Mann, T. A. Improving robustness using generated data. In NeurIPS, 2021.

- Gretton, A., Borgwardt, K. M., Rasch, M. J., Sch ̈olkopf, B., and Smola, A. J. A kernel two-sample test. J. Mach. Learn. Res., 13:723–773, 2012.

- He, K., Zhang, X., Ren, S., and Sun, J. Deep residual learning for image recognition. In CVPR, 2016.

- Hill, M., Mitchell, J. C., and Zhu, S. Stochastic security: Adversarial defense using long-run dynamics of energybased models. In ICLR, 2021.

- Kingma, D. P. and Ba, J. Adam: A method for stochastic optimization. In ICLR, 2015.

- Krizhevsky, A., Nair, V., and Hinton, G. CIFAR-10 (canadian institute for advanced research). 2009. URL http: //www.cs.toronto.edu/ ̃kriz/cifar.html.

- Kurakin, A., Goodfellow, I. J., and Bengio, S. Adversarial examples in the physical world. In ICLR, Workshop Track Proceedings, 2017.

- Laidlaw, C., Singla, S., and Feizi, S. Perceptual adversarial robustness: Defense against unseen threat models. In ICLR, 2021.

- Lee, K., Lee, K., Lee, H., and Shin, J. A simple unified framework for detecting out-of-distribution samples and adversarial attacks. In NeurIPS, 2018.

- Lee, M. and Kim, D. Robust evaluation of diffusion-based adversarial purification. In ICCV, 2023.

- Liao, F., Liang, M., Dong, Y., Pang, T., Hu, X., and Zhu, J. Defense against adversarial attacks using high-level representation guided denoiser. In CVPR, 2018.

- Lin, G., Li, C., Zhang, J., Tanaka, T., and Zhao, Q. Adversarial training on purification (atop): Advancing both robustness and generalization. In ICLR, 2024.

- Litjens, G., Kooi, T., Bejnordi, B. E., Setio, A. A. A., Ciompi, F., Ghafoorian, M., van der Laak, J. A. W. M., van Ginneken, B., and S ́anchez, C. I. A survey on deep learning in medical image analysis. Medical Image Anal., 42:60–88, 2017.

- Liu, F., Xu, W., Lu, J., Zhang, G., Gretton, A., and Sutherland, D. J. Learning deep kernels for non-parametric two-sample tests. In ICML, 2020.

- Liu, F., Xu, W., Lu, J., and Sutherland, D. J. Meta twosample testing: Learning kernels for testing with limited data. In NeurIPS, 2021a.

- Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., and Guo, B. Swin transformer: Hierarchical vision transformer using shifted windows. In ICCV, 2021b.

- Ma, X., Li, B., Wang, Y., Erfani, S. M., Wijewickrema, S. N. R., Schoenebeck, G., Song, D., Houle, M. E., and Bailey, J. Characterizing adversarial subspaces using local intrinsic dimensionality. In ICLR, 2018.

- Madry, A., Makelov, A., Schmidt, L., Tsipras, D., and Vladu, A. Towards deep learning models resistant to adversarial attacks. In ICLR, 2018.

- Mansour, Y., Mohri, M., and Rostamizadeh, A. Domain adaptation: Learning bounds and algorithms. In COLT, 2009.

- Meng, D. and Chen, H. Magnet: A two-pronged defense against adversarial examples. In CCS, 2017.

- Naseer, M., Khan, S. H., Hayat, M., Khan, F. S., and Porikli, F. A self-supervised approach for adversarial robustness. In CVPR, 2020.

- Nayak, G. K., Rawal, R., and Chakraborty, A. DE-CROP: data-efficient certified robustness for pretrained classifiers. In WACV, 2023.

- Nie, W., Guo, B., Huang, Y., Xiao, C., Vahdat, A., and Anandkumar, A. Diffusion models for adversarial purification. In ICML, 2022.

- Pang, T., Yang, X., Dong, Y., Su, H., and Zhu, J. Bag of tricks for adversarial training. In ICLR, 2021.

- Pang, T., Lin, M., Yang, X., Zhu, J., and Yan, S. Robustness and accuracy could be reconcilable by (proper) definition. In ICML, 2022a.

- Pang, T., Zhang, H., He, D., Dong, Y., Su, H., Chen, W., Zhu, J., and Liu, T. Two coupled rejection metrics can tell adversarial examples apart. In CVPR, 2022b.

- Poursaeed, O., Jiang, T., Yang, H., Belongie, S. J., and Lim, S. Robustness and generalization via generative adversarial training. In ICCV, 2021.

- Raghuram, J., Chandrasekaran, V., Jha, S., and Banerjee, S. A general framework for detecting anomalous inputs to DNN classifiers. In ICML, 2021.

- Rebuffi, S., Gowal, S., Calian, D. A., Stimberg, F., Wiles, O., and Mann, T. A. Fixing data augmentation to improve adversarial robustness. arXiv preprint arXiv:2103.01946, 2021.

- Rice, L., Wong, E., and Kolter, J. Z. Overfitting in adversarially robust deep learning. In ICML, 2020.

- Salman, H., Ilyas, A., Engstrom, L., Kapoor, A., and Madry, A. Do adversarially robust ImageNet models transfer better? In NeurIPS, 2020a.

- Salman, H., Sun, M., Yang, G., Kapoor, A., and Kolter, J. Z. Denoised smoothing: A provable defense for pretrained classifiers. In NeurIPS, 2020b.

- Samangouei, P., Kabkab, M., and Chellappa, R. DefenseGAN: Protecting classifiers against adversarial attacks using generative models. In ICLR, 2018.

- Sehwag, V., Mahloujifar, S., Handina, T., Dai, S., Xiang, C., Chiang, M., and Mittal, P. Robust learning meets generative models: Can proxy distributions improve adversarial robustness? In ICLR, 2022.

- Song, C., He, K., Wang, L., and Hopcroft, J. E. Improving the generalization of adversarial training with domain adaptation. In ICLR, 2019.

- Song, Y., Kim, T., Nowozin, S., Ermon, S., and Kushman, N. PixelDefend: Leveraging generative models to understand and defend against adversarial examples. In ICLR, 2018.

- Stutz, D., Hein, M., and Schiele, B. Confidence-calibrated adversarial training: Generalizing to unseen attacks. In ICML, 2020.

- Szegedy, C., Zaremba, W., Sutskever, I., Bruna, J., Erhan, D., Goodfellow, I. J., and Fergus, R. Intriguing properties of neural networks. In ICLR, 2014.

- Wang, J., Lyu, Z., Lin, D., Dai, B., and Fu, H. Guided diffusion model for adversarial purification. arXiv preprint arXiv:2205.14969, 2022.

- Wang, Q., Liu, F., Han, B., Liu, T., Gong, C., Niu, G., Zhou, M., and Sugiyama, M. Probabilistic margins for instance reweighting in adversarial training. In NeurIPS, 2021.

- Wang, Y., Zou, D., Yi, J., Bailey, J., Ma, X., and Gu, Q. Improving adversarial robustness requires revisiting misclassified examples. In ICLR, 2020.

- Wong, E., Rice, L., and Kolter, J. Z. Fast is better than free: Revisiting adversarial training. In ICLR, 2020.

- Wu, D., Xia, S., and Wang, Y. Adversarial weight perturbation helps robust generalization. In NeurIPS, 2020.

- Yang, Y., Zhang, G., Xu, Z., and Katabi, D. ME-Net: Towards effective adversarial robustness with matrix estimation. In ICML, 2019.

- Yoon, J., Hwang, S. J., and Lee, J. Adversarial purification with score-based generative models. In ICML, 2021.

- Zagoruyko, S. and Komodakis, N. Wide residual networks. In BMVC, 2016.

- Zhang, H., Yu, Y., Jiao, J., Xing, E. P., Ghaoui, L. E., and Jordan, M. I. Theoretically principled trade-off between robustness and accuracy. In ICML, 2019.

- Zhang, J., Zhu, J., Niu, G., Han, B., Sugiyama, M., and Kankanhalli, M. S. Geometry-aware instance-reweighted adversarial training. In ICLR, 2021.

- Zhang, J., Liu, F., Zhou, D., Zhang, J., and Liu, T. Improving accuracy-robustness trade-off via pixel reweighted adversarial training. In ICML, 2024.

- Zhang, S., Liu, F., Yang, J., Yang, Y., Li, C., Han, B., and Tan, M. Detecting adversarial data by probing multiple perturbations using expected perturbation score. In ICML, 2023.

- Zhou, D., Chen, Y., Wang, N., Liu, D., Gao, X., and Liu, T. Eliminating adversarial noise via information discard and robust representation restoration. In International Conference on Machine Learning, pp. 42517–42530. PMLR, 2023a.

- Zhou, D., Wang, N., Yang, H., Gao, X., and Liu, T. Phaseaware adversarial defense for improving adversarial robustness. In International Conference on Machine Learning, pp. 42724–42741. PMLR, 2023b.

## 原文逐页对照索引

> 原论文共 20 页，以下逐页图像均来自上传 PDF，作为正文译文、表格、数学推导、书目信息及算法符号的核验依据。

- [原论文第 01 页](assets/18/原文第01页.png)
- [原论文第 02 页](assets/18/原文第02页.png)
- [原论文第 03 页](assets/18/原文第03页.png)
- [原论文第 04 页](assets/18/原文第04页.png)
- [原论文第 05 页](assets/18/原文第05页.png)
- [原论文第 06 页](assets/18/原文第06页.png)
- [原论文第 07 页](assets/18/原文第07页.png)
- [原论文第 08 页](assets/18/原文第08页.png)
- [原论文第 09 页](assets/18/原文第09页.png)
- [原论文第 10 页](assets/18/原文第10页.png)
- [原论文第 11 页](assets/18/原文第11页.png)
- [原论文第 12 页](assets/18/原文第12页.png)
- [原论文第 13 页](assets/18/原文第13页.png)
- [原论文第 14 页](assets/18/原文第14页.png)
- [原论文第 15 页](assets/18/原文第15页.png)
- [原论文第 16 页](assets/18/原文第16页.png)
- [原论文第 17 页](assets/18/原文第17页.png)
- [原论文第 18 页](assets/18/原文第18页.png)
- [原论文第 19 页](assets/18/原文第19页.png)
- [原论文第 20 页](assets/18/原文第20页.png)
