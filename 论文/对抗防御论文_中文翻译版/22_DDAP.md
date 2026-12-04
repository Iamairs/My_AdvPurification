# 22｜面向鲁棒遥感场景分类的双域对抗净化

**Dual-Domain Adversarial Purification for Robust Remote Sensing Scene Classification**

| 项目 | 信息 |
| --- | --- |
| 作者 | Yuru Su, Shaohui Mei, Mingyang Ma, Shuai Wan, Jiao Shi |
| 单位 | 西北工业大学电子信息学院，陕西西安 710129 |
| 期刊 | IEEE Transactions on Geoscience and Remote Sensing (TGRS), Vol. 64, 2026, Art. 5633213 |
| DOI | [10.1109/TGRS.2026.3715638](https://doi.org/10.1109/TGRS.2026.3715638) |
| 收稿 / 修回 / 录用 | 2026-04-28 / 2026-06-09 / 2026-07-14 |
| 在线发表 / 当前版本 | 2026-07-21 / 2026-07-31 |
| 通讯作者 | Shaohui Mei（meish@nwpu.edu.cn） |
| 基金 | 国家自然科学基金 62571442、62472356；中央高校基本科研业务费 D5000250162 |

> 译稿说明：正文按原论文 I—V 节及子节顺序翻译；公式沿用原符号及编号，实验表数值单位均按原文。原图保留英文标签，图注译为中文。文末另附译者核验说明，与作者论述区分。参考文献保持英文书目信息，便于检索。原始 PDF 随附，可直接核对。

## 摘要

深度学习推动了遥感（remote sensing，RS）场景分类的发展，但对抗样本仍然能够通过难以察觉的扰动导致模型产生高置信度的错误分类。对抗净化（adversarial purification，AP）提供了一种实用的测试阶段防御手段，无需重新训练分类器。然而，现有大多数方法局限于像素空间的恢复，这可能导致残余对抗效应在特征提取过程中持续存在并被放大，最终使预测产生偏差。

为解决上述问题，本文提出双域对抗净化（dual-domain adversarial purification，DDAP）框架，在统一流程中从像素和特征两个层面减轻对抗效应。在像素域中，像素域频率感知扩散净化（pixel-domain frequency-aware diffusion purification，PFDP）模块通过频率感知双流 U-Net（frequency-aware dual-stream U-Net，FD-UNet）进行基于扩散的恢复。通过结合自适应频谱滤波和多域一致性约束，PFDP 在保留遥感图像结构细节与语义信息的同时，减弱由对抗扰动主导的高频响应。在特征域中，对抗脆弱通道丢弃（adversarial vulnerable channel dropout，AVCD）策略使用高斯混合模型（Gaussian mixture model，GMM）对未偏移的浅层特征统计分布进行建模，并依据样本级偏移分数和通道脆弱性，自适应地为各通道分配丢弃概率，从而在下游分类前抑制残余对抗影响。

在 UC Merced（UCM）和航空图像数据集（AID）上，采用多种主干网络和攻击类型开展的大量实验表明，与代表性基线方法相比，DDAP 能够持续提高鲁棒性，同时保持良好的干净准确率与鲁棒准确率之间的平衡。

**关键词：** 对抗净化；对抗鲁棒性；扩散模型；高斯混合模型。

---

## I. 引言

近年来，人工智能（AI）技术的发展不断增强地球观测中的智能解译能力。深度学习已成为众多遥感应用中的关键方法 [1], [2]，推动了土地覆盖分类 [3], [4]、灾害解译 [5], [6] 和城市管理 [7], [8] 等领域的持续发展。然而，性能的提升也带来了日益突出的安全性与鲁棒性问题，因为深度神经网络仍然极易受到对抗样本的影响。通过加入难以察觉的扰动，可以构造对抗样本，使最先进的网络以很高的置信度产生错误预测。更重要的是，这种脆弱性并不限于单一数据类型：在光学图像 [9]、合成孔径雷达（SAR）图像 [10] 和高光谱图像 [11] 等多种遥感模态中均已通过实验观察到对抗样本，涉及场景分类 [12]、变化检测 [13] 和目标检测 [2] 等广泛任务。这些安全风险严重阻碍了智能遥感系统在真实复杂场景中的可靠部署。

为了减轻对抗样本造成的安全威胁，研究人员开发了多种防御策略，以抵御对抗攻击并提高模型鲁棒性。现有研究主要沿着两条技术路线展开：对抗训练（AT）与对抗净化（AP）。对抗训练 [14] 通过将对抗样本纳入训练过程来增强鲁棒性，被广泛认为是一种有效的防御策略。然而，它通常带来较大的计算开销，且一般针对特定攻击类型进行设计，限制了对未见攻击的泛化能力。与此同时，对抗净化方法 [15] 受到越来越多的关注，因为它们能够在推理阶段净化受扰动的输入，而无需重新训练分类器，因此在实际部署中具有更大的灵活性和实用性。例如，Yang 等 [16] 提出基于流形假设的对抗净化（APMH），该框架将流形学习与变分推断相结合，无需高开销的对抗训练即可实现对抗鲁棒性。Lin 等 [17] 提出净化上的对抗训练（AToP），将对抗训练与对抗净化相结合，以更好地平衡对已知攻击的鲁棒性、对未见攻击的泛化能力及干净样本的标准准确率。Yu 等 [18] 提出基于预训练去噪扩散模型的遥感图像通用对抗防御（UAD-RS），通过注入高斯噪声破坏对抗扰动，再利用反向去噪过程净化输入。Lei 等 [19] 进一步提出单步受控净化（OSCP），仅需一次神经函数评估（NFE）即可实现鲁棒的扩散式对抗净化。

现有对抗净化方法，包括近年来基于扩散模型的方法，通常旨在分类前将对抗输入恢复至接近干净数据分布的状态。这些方法主要通过去噪、重建或引导生成等方式进行输入层面的校正，以减弱对抗扰动的影响。虽然它们取得了令人鼓舞的鲁棒性，但大多仍围绕像素空间恢复进行设计。然而，仅进行像素域净化通常无法彻底消除对抗效应；输入恢复后，仍可能存在少量残余扰动。在推理过程中，这些残余成分可能在连续的特征提取层中累积并逐渐放大，导致通道级异常激活，最终使分类器产生错误预测。

与此同时，在遥感场景下，如图 1 所示，对抗样本在中高频区域的频谱响应强于干净样本。这一观察表明，对抗扰动在像素域中的分布并不均匀，因此有必要设计一种更加重视中高频频段的净化策略。

![图1 对抗扰动的频域观察](assets/fig01.png)

**图 1.** 对抗扰动的频域观察。（a）对抗样本与干净样本的平均频谱差异；（b）径向平均对数频谱曲线。

基于上述分析，有效的对抗防御不应仅局限于单一域，而应在统一流程中同时考虑输入恢复与特征层面的鲁棒性。为此，本文提出双域对抗净化框架（DDAP），如图 2 所示，从像素和特征两个层面系统地减轻对抗效应。

![图2 双域防御流程](assets/fig02.png)

**图 2.** 所提出的双域防御流程示意图，由像素域图像净化和特征域对抗效应抑制两部分构成。

在像素域中，引入像素域频率感知扩散净化（PFDP）模块，使用频率感知双流 U-Net（FD-UNet）实现反向扩散去噪器。FD-UNet 通过自适应频域滤波提取扰动显著的高频响应，并经由跳跃连接将其传送至解码器，作为识别和预测对抗成分的显式辅助线索；主路径则专注于估计剩余随机噪声，以实现稳定去噪。此外，多维一致性约束进一步对反向扩散过程进行正则化，帮助保留遥感图像中的结构细节及语义内容。在特征域中，进一步开发对抗脆弱通道丢弃（AVCD）策略。该策略使用 GMM 对未偏移特征的分布进行建模，以量化输入样本的特征偏移程度，并通过测量扰动引起的响应变化来估计各通道的脆弱性。AVCD 利用样本级偏移分数与通道级脆弱性，自适应分配逐通道丢弃概率，选择性抑制高风险通道。这一设计限制了像素域扩散净化后残余对抗效应的传播，从而建立双层鲁棒防御。

本文在两个广泛采用的基准数据集——UC Merced（UCM）土地利用数据集 [20] 与航空图像数据集（AID）[21]——上开展综合实验，涵盖 FGSM [22]、I-FGSM [23]、PGD [14]、CW [24] 和 Jitter [25] 五种代表性攻击。结果表明，所提出的 DDAP 框架在 MobileNet-V3、ResNet-50 和 DenseNet-121 三种代表性主干网络上均取得了稳定而优异的性能。本文主要贡献如下：

1. 提出 DDAP 框架，以克服单域防御的局限，通过在像素层面与特征层面联合开展净化，在统一流程中减轻对抗效应。
2. 开发 PFDP 模块，以 FD-UNet 实现反向扩散过程。该设计能够显式地建模并预测与扰动相关的高频成分，多维一致性约束则有助于保留遥感图像的几何结构和语义内容。
3. 提出特征域 AVCD 策略，基于样本级特征偏移分数与逐通道脆弱性自适应分配通道丢弃率，降低像素域净化后残余对抗效应的传播。

本文其余部分组织如下：第 II 节简要回顾相关工作；第 III 节详细介绍 DDAP 框架；第 IV 节介绍实验设置并报告综合实验结果；第 V 节总结全文。

---

## II. 相关工作

### A. 对抗训练

对抗训练是提高对抗鲁棒性的代表性方法。它通过对抗样本扩充训练过程，并将对抗样本与干净数据共同用于训练 [14]。尽管对抗训练可以显著增强对已知攻击的鲁棒性，但它也面临两个实际挑战。

首先，鲁棒性的提升往往伴随着干净样本准确率的降低，反映了标准性能与对抗鲁棒性之间的内在权衡。为缓解这一问题，TRADES [26] 将鲁棒误差分解为自然误差与边界误差，并基于分类校准损失推导出一个可微上界。最近，Wang 和 Liu [27] 表明，对抗训练中的准确率—鲁棒性权衡主要源于对困难对抗样本的过度强调，而非学习不足。他们进一步提出鲁棒感知对抗训练（RPAT），以更好地平衡准确率与鲁棒性。

其次，对抗训练对训练时所用攻击类型、扰动预算及超参数设置较为敏感，这可能导致模型对特定攻击过拟合，而对未见攻击泛化较差。为提高泛化能力与训练稳定性，近期研究探索了随机层间处理 [28]、数据增强 [29] 和基于蒸馏的技术 [30] 等策略。尽管如此，对抗训练在实际应用中仍需承担较大的训练及调参成本。

### B. 对抗净化

作为一种无需重新训练分类器的测试阶段防御手段，对抗净化受到越来越多关注，其提供了更便于部署的范式 [15]。早期对抗净化研究主要依赖生成对抗网络（GAN）的生成能力进行输入重建。例如，Defense-GAN [31] 学习干净图像的分布，在抑制对抗扰动的同时生成保留语义内容的输出。随后，神经表征净化器（NRP）[32] 采用自动获得的自监督信号去除对抗污染；对抗噪声移除网络（ARN）[33] 则强调学习攻击不变特征，以在抑制扰动的同时保留判别性语义。除基于 GAN 的方法之外，研究人员还引入了结构先验。Yang 等 [16] 基于流形假设，将流形学习与变分推断相结合，无需高成本对抗训练即可提升鲁棒性，形成 APMH 方法。同时，Lin 等 [17] 提出 AToP，将对抗训练与净化协同设计，以更好地平衡对已知攻击的鲁棒性、对未见攻击的泛化能力及干净准确率。

随着扩散模型在生成建模领域取得成功，对抗净化进一步转向基于扩散的净化方法。DiffPure [15] 等代表性方法利用反向去噪过程，联合减轻对抗扰动和正向扩散轨迹中引入的高斯噪声。在遥感领域，Yu 等 [18] 提出基于预训练去噪扩散模型的 UAD-RS，通过注入高斯噪声破坏对抗结构，并利用反向去噪实现通用净化。为解决多步扩散采样的高推理成本，Lei 等 [19] 提出 OSCP，将净化压缩为一次神经函数评估，以提高部署效率。凭借强大的去噪能力与稳定的训练动态，扩散模型已成为现代对抗净化的主流选择。

与现有净化方法不同，本文所提出的 DDAP 不局限于一般的像素空间恢复，而是显式地考虑像素域中对抗扰动的频谱特性以及特征域中的残余对抗效应，进而提供更加有效的双域防御机制。

### C. 扩散模型

扩散模型是一类概率生成方法，近年来在图像合成任务中实现了较高的样本质量和多样性 [34]。其中，去噪扩散概率模型（DDPM）[35] 将生成过程表述为逐渐破坏与恢复的过程。在正向阶段，马尔可夫转移逐渐扰动干净数据，使其近似为高斯噪声；在反向阶段，学习相应的逆向马尔可夫链，迭代去噪并恢复数据分布。为加速采样，去噪扩散隐式模型（DDIM）[36] 在保持生成保真度的同时减少去噪步数。潜在扩散模型（LDM）[37] 则通过在预训练自编码器的潜在空间中执行扩散来进一步提高效率，显著降低训练成本，并促进高分辨率生成。

形式化地，给定干净样本 $x_0$，包含 $T$ 步的正向扩散过程定义为：

$$
q(x_1,\ldots,x_T\mid x_0)=\prod_{t=1}^T q(x_t\mid x_{t-1}). \tag{1}
$$

该过程在每一步加入高斯噪声，逐步破坏数据。将高斯先验映射回数据分布的生成过程称为反向扩散过程。给定潜在变量 $x_t$，反向过程同样由 $T$ 步构成，可写为：

$$
p_\theta(x_0,\ldots,x_{T-1}\mid x_T)=\prod_{t=1}^T p_\theta(x_{t-1}\mid x_t). \tag{2}
$$

其中，$\theta$ 表示反向转移的可学习参数。在标准 DDPM 中，通常采用端到端 U-Net 实现参数化，通过建模逐步去噪变换来逐渐重建 $x_0$。

---

## III. 所提出的方法

### A. 总体框架

为抵御遥感场景分类中的对抗攻击，本文提出名为 DDAP 的集成框架，如图 3 所示。DDAP 将像素域恢复与特征域细化相结合，在统一流程中减轻对抗影响。给定一个对抗输入，DDAP 首先执行像素域恢复，在保留遥感图像几何结构和语义内容的同时减轻输入层面的污染。由于像素级处理后可能仍存在残余扰动效应，并在特征提取过程中被放大，DDAP 进一步通过抑制逐通道异常响应来细化中间表征，防止这些残余效应主导最终预测。

![图3 DDAP 总体架构](assets/fig03.png)

**图 3.** 所提出的 DDAP 框架概览。在像素域，PFDP 执行基于扩散的净化：正向过程 $q(x_t\mid x_{t-1})$ 逐渐将对抗输入 $x_0$ 扰动为高斯噪声 $x_T$，反向去噪过程使用 FD-UNet 重建净化图像。在特征域，AVCD 提取浅层特征，根据 GMM 对数似然计算样本级偏移分数 $S$，并估计通道脆弱性 $\widetilde V_c$；二者共同决定下游分类器之前的逐通道丢弃率。

### B. 像素域频率感知扩散净化（PFDP）

对抗样本通过向输入添加难以察觉但具有结构性的扰动而生成。凭借强大的去噪能力与稳定的生成行为，扩散模型已被广泛应用于对抗净化。在标准扩散模型中，正向过程注入高斯噪声，其频谱近似均匀，结构性较弱。相比之下，对抗扰动通常具有更强的结构性，且倾向于在中高频范围内引起更显著的响应。因此，当使用基于扩散模型的净化器处理对抗输入时，反向去噪网络必须预测一种更为复杂的复合噪声，即注入的高斯噪声与对抗扰动的组合。

为此，本文采用 FD-UNet 实现反向扩散去噪器，构建 PFDP 模块。FD-UNet 进行自适应频域滤波，以显露扰动显著的高频响应，并经由跳跃连接将这些响应注入解码器，作为预测对抗成分的显式辅助线索。互补特征则沿主路径传播，用于估计剩余随机噪声并维持语义结构，以实现稳定的反向去噪。

![图4 FD-UNet 与自适应频率下采样块](assets/fig04.png)

**图 4.** 所提出的含自适应频率下采样（adaptive frequency downsampling，AFD）块的 FD-UNet 结构。每个 AFD 块由 ResNet 块和自适应滤波器（AF）模块组成，采用可学习滤波器混合与动态路由进行频域滤波，以辅助预测与对抗扰动相关的成分。

如图 4 所示，在 FD-UNet 中，输入特征图首先经 ResNet 块处理，得到中间表征 $\mathbf F\in\mathbb R^{H\times W\times C}$。随后，自适应滤波（AF）模块将 $\mathbf F$ 变换到频域：

$$
\mathbf F^{freq}=\mathcal F_r(\mathbf F). \tag{3}
$$

其中，$\mathcal F_r(\cdot)$ 表示二维实值傅里叶变换。由于 $\mathbf F$ 为实值，$\mathcal F_r(\cdot)$ 只返回单侧非冗余复数频谱，省略的频率分量由厄米对称性隐式确定。

固定的频率截止阈值往往过于粗糙，难以适应不同攻击的多样化频谱特征。因此，每个 AF 模块维护 $N$ 个可学习的复值频域模板 $\{\mathbf G_i\}_{i=1}^N$。每个模板由实部和虚部构成，并与相应特征图的分辨率匹配。模板通过高斯分布初始化，在训练中进行端到端优化，不使用手工设计的频率掩码。为使滤波行为适应当前输入，路由函数先进行全局平均池化（GAP），再使用轻量级多层感知机（MLP），生成针对每个样本、每个通道的可学习频域模板混合权重：

$$
\begin{aligned}
\boldsymbol\alpha &= \operatorname{softmax}(\operatorname{MLP}(\operatorname{GAP}(\mathbf F))),\\
\alpha_{c,i}&\in[0,1],\qquad \sum_{i=1}^{N}\alpha_{c,i}=1.
\end{aligned} \tag{4}
$$

其中，$\alpha_{c,i}$ 表示为通道 $c$ 分配给模板 $\mathbf G_i$ 的混合权重。

给定路由权重 $\alpha_{c,i}$，AF 模块构成一个可学习滤波器混合，以自适应地突出扰动显著的频率响应。对于每个通道 $c$，利用模板 $\mathbf G_i$ 的加权组合对频域特征 $\mathbf F^{freq}_c$ 进行滤波，得到逐通道滤波频谱：

$$
\mathbf F^{filtered}_{freq,c}=\sum_{i=1}^N\alpha_{c,i}(\mathbf G_i\odot\mathbf F^{freq}_c). \tag{5}
$$

其中，$\odot$ 表示逐元素乘法。聚合全部通道得到 $\mathbf F^{filtered}_{freq}$，再通过逆实值傅里叶变换将其映射回空间域：

$$
\mathbf F^{filtered}=\mathcal F_r^{-1}(\mathbf F^{filtered}_{freq};H,W). \tag{6}
$$

其中，$\mathcal F_r^{-1}(\cdot)$ 表示指定原空间尺寸 $(H,W)$ 的逆实值傅里叶变换。它从单侧表征重建完整厄米频谱，从而产生实值空间特征图。

滤波输出 $\mathbf F^{filtered}$ 旨在显露扰动显著的高频响应，并通过跳跃连接注入解码器，作为显式辅助线索，以促进识别和预测复合噪声中与对抗扰动相关的成分。通过残差分解得到互补成分：

$$
\mathbf F^{latent}=\mathbf F-\mathbf F^{filtered}. \tag{7}
$$

$\mathbf F^{latent}$ 保留剩余内容，包括大部分语义结构以及剩余随机噪声，并沿主路径传播，以支持稳定去噪与结构保持。

反向扩散训练进一步采用跨像素域、结构域与频域的多域一致性约束进行正则化，通过重建损失、结构相似性损失、频谱一致性损失和高频正则化损失四项互补损失实现。

为了保证净化输出与干净样本在像素层面的保真度，采用均方误差（MSE）损失：

$$
\mathcal L_{mse}=\frac1N\sum_{i=1}^N(\hat x_i-x_i)^2. \tag{8}
$$

其中，$\hat x_i$ 和 $x_i$ 分别表示净化图像及对应干净图像的第 $i$ 个元素，$N$ 为元素总数。该项损失提供稳定的全局约束，以限制去噪过程中像素空间的大尺度偏差。然而，仅使用 MSE 容易将细微纹理平均化，往往导致重建结果过度平滑、细节削弱。

为进一步保持结构一致性，采用基于多尺度结构相似性（MS-SSIM）[38] 的损失。MS-SSIM 在净化图像 $\hat x$ 与对应的干净目标 $x$ 之间计算。两幅图像均归一化至 $[0,1]$，结构损失定义如下：

$$
\mathcal L_{struct}=1-\operatorname{MS\text{-}SSIM}(\operatorname{norm}(\hat x),\operatorname{norm}(x)). \tag{9}
$$

其中，$\operatorname{norm}(\cdot)$ 表示将数据最小—最大归一化至 $[0,1]$，MS-SSIM 用于衡量多尺度结构一致性，数值越大代表相似性越高。最小化 $1-\mathrm{MS\text{-}SSIM}$ 可以促使净化保留对结构敏感的模式，例如边缘和纹理，这对于保留遥感语义信息非常重要。

由于遥感场景下的对抗扰动经常在中高频频谱中产生较大偏差，本文对幅度谱施加频域一致性损失以抑制残余伪影。通过连续的径向掩码为中高频分量赋予权重，距离频谱中心越远的频谱分量受到的惩罚越大。该损失定义如下：

$$
\begin{aligned}
\mathcal L_{freq}&=\frac1N\left\|M_{HF}\odot(\hat A-A)\right\|_2^2,\\
M_{HF}(u,v)&=1+\sqrt{\left(\frac{u}{H}-\frac12\right)^2+\left(\frac{v}{W}-\frac12\right)^2}.
\end{aligned} \tag{10}
$$

其中，$A=|\mathcal F(x)|$ 与 $\hat A=|\mathcal F(\hat x)|$ 分别表示干净图像 $x$ 和重建图像 $\hat x$ 的幅度谱，$(u,v)$ 为频率坐标。

为了促使跳跃连接特征主要捕获扰动显著的高频线索，施加高频能量占比正则项。给定高频分支特征 $\{Z_j\}$，损失定义如下：

$$
\mathcal L_{hf}=1-\frac{\sum_j\sum_{\omega\in\Omega_{HF}}|\mathcal F(Z_j)(\omega)|^2}{\sum_j\sum_\omega|\mathcal F(Z_j)(\omega)|^2}. \tag{11}
$$

其中，$Z_j$ 表示第 $j$ 个 AFD 块的频率感知跳跃分支提取的高频特征，$\Omega_{HF}$ 为预定义的高频区域，作为一种粗略正则化先验。将低频分量移动至频谱中心后，距离中心较远的外部区域被视为高频区域。通过最小化 $\mathcal L_{hf}$，提高 $\Omega_{HF}$ 内的频谱能量占比，从而促使跳跃连接的高频分支更加关注扰动显著的高频线索。需要注意，$\Omega_{HF}$ 仅用于对跳跃连接特征的能量分布进行正则化，而 $\mathbf F^{filtered}$ 实际突出的频段仍然由可学习滤波器混合自适应选择。

总体优化目标定义如下：

$$
\mathcal L=\mathcal L_{mse}+\lambda_{struct}\mathcal L_{struct}+\lambda_{freq}\mathcal L_{freq}+\lambda_{hf}\mathcal L_{hf}. \tag{12}
$$

具体而言，$\mathcal L_{mse}$ 保证全局像素级保真度，$\mathcal L_{struct}$ 鼓励结构一致性，$\mathcal L_{freq}$ 对齐幅度谱且对中高频赋予更大惩罚，$\mathcal L_{hf}$ 则对通过跳跃连接传送的特征进行正则化，以突出扰动显著的高频线索。这些互补项共同对反向扩散进行正则化，减少残余伪影与过度平滑，同时保留遥感图像中具有结构意义和语义意义的内容。

### C. 对抗脆弱通道丢弃（AVCD）策略

尽管 PFDP 在很大程度上抑制了输入层面的对抗污染，但残余效应可能仍然存在于中间表征中，并在后续特征提取过程中被放大。此类残余影响通常集中在部分通道中，导致激活值异常放大或抑制，即使净化图像在视觉上看起来合理，也可能使下游分类器产生偏差。

因此，本文引入名为 AVCD 的特征域防御，以进一步减轻 PFDP 后的残余对抗影响。AVCD 利用两种互补信号：特征偏移识别组件量化浅层表征偏离所学习的未偏移特征分布的程度；通道脆弱性估计则衡量每个通道对对抗扰动的敏感程度。

为实现特征偏移识别组件，首先利用一个未偏移参考集对浅层特征统计分布建模。具体而言，将干净样本与通过注入低幅度高斯噪声所生成的轻微扰动样本相结合来构建参考集，以覆盖自然特征变化，同时保持语义标签不变：

$$
\mathcal D_{unshifted}=\mathcal D_{clean}\cup\mathcal D_{noise}. \tag{13}
$$

对于 $\mathcal D_{unshifted}$ 中的每个样本，从受害网络中提取浅层特征图 $\mathbf F_{unshifted}$。随后，通过对空间维度进行全局最大池化构建紧凑的通道描述向量 $\mathbf v$，从而保留各通道的最强激活。由于未偏移描述向量 $\mathbf v$ 来自多个语义类别，其分布通常呈多簇而非单峰形态。因此，采用 GMM 表征未偏移参考分布：

$$
p(\mathbf v)=\sum_{k=1}^{K}\pi_k\mathcal N(\mathbf v\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k). \tag{14}
$$

其中，$K$ 为混合成分数量，$\pi_k$ 为混合权重，满足 $\sum_{k=1}^{K}\pi_k=1$；$(\boldsymbol\mu_k,\boldsymbol\Sigma_k)$ 分别表示第 $k$ 个成分的均值与协方差。

给定一个经 PFDP 净化的测试样本，提取其浅层显著特征向量 $\mathbf v_{test}$，并在所学习的未偏移分布下进行评价。相应的对数似然计算如下：

$$
LL(\mathbf v_{test})=\log p(\mathbf v_{test}). \tag{15}
$$

较高的似然表明 $\mathbf v_{test}$ 能够被未偏移分布很好地解释，较低的似然则意味着更大的偏离。特征偏移分数定义为标准化的负对数似然：

$$
S(\mathbf v_{test})=\operatorname{Norm}(-LL(\mathbf v_{test})). \tag{16}
$$

其中，$\operatorname{Norm}(\cdot)$ 表示 z-score 标准化。均值和标准差根据 GMM 的训练集计算。这些统计量预先计算，并在测试过程中保持固定。

![图5 AVCD 示意图](assets/fig05.png)

**图 5.** AVCD 示意图。基于 GMM 的似然量化样本级特征偏移分数 $S(\mathbf v_{test})$，而通道脆弱性 $\widetilde V_c$ 根据干净样本与对抗样本之间的响应差异估计。两种线索共同决定逐通道丢弃，从而抑制脆弱通道。

如图 5 所示，如果测试特征 $\mathbf v_{test}$ 位于高似然区域，则它很可能未发生偏移，得到较小的偏移分数。相反，位于低密度区域的特征产生较低的似然，因而得到较大的偏移分数 $S(\mathbf v_{test})$。该分数提供了一个样本级指标，用于衡量 PFDP 后残余的对抗影响，并调节特征域抑制的强度。

此外，特征偏差在不同通道间未必均匀分布。为了识别对对抗扰动更为敏感的通道，收集干净输入和对抗输入的成对浅层特征，获得池化描述向量 $\mathbf v^{clean}$ 和 $\mathbf v^{adv}$。扰动引起的通道 $c$ 的激活变化定义如下：

$$
\Delta_c=|v_c^{clean}-v_c^{adv}|. \tag{17}
$$

通过对成对干净—对抗样本的响应变化取平均来估计通道脆弱性分数：

$$
\begin{aligned}
V_c&=\mathbb E[\Delta_c],\\
\widetilde V_c&=\frac{V_c}{\max_j V_j}.
\end{aligned} \tag{18}
$$

其中，$V_c$ 衡量通道 $c$ 对对抗扰动的敏感程度，数值越大表示该通道越容易受到扰动。归一化分数 $\widetilde V_c$ 用作各通道的脆弱性权重。

AVCD 通过结合样本级偏移分数 $S(\mathbf v_{test})$ 和通道脆弱性 $\widetilde V_c$ 确定通道抑制。具体而言，通道 $c$ 的丢弃概率定义如下：

$$
P_{drop}(c\mid\mathbf v_{test})=\max\left(\sigma\left(S(\mathbf v_{test})\cdot\widetilde V_c\right)-0.5,\,0\right). \tag{19}
$$

其中，$\sigma(\cdot)$ 表示 sigmoid 函数。该公式对同时具有较高脆弱性且与较大样本表征偏移相关的通道分配较高的丢弃概率。随后，执行逐通道丢弃操作：

$$
\widetilde{\mathbf F}_c=\begin{cases}
0,&\text{以概率 }P_{drop}(c\mid\mathbf v_{test}),\\
\mathbf F_c,&\text{其他情况}.
\end{cases} \tag{20}
$$

其中，$\mathbf F_c$ 与 $\widetilde{\mathbf F}_c$ 分别表示通道 $c$ 的原始特征和抑制后的特征。如图 5 所示，$S(\mathbf v_{test})$ 和 $\widetilde V_c$ 共同控制 $P_{drop}$，使 AVCD 能够在推理阶段选择性地抑制对抗脆弱通道。

AVCD 通过特征偏移与脆弱性引导的逐通道丢弃对中间表征进行细化，与 PFDP 形成互补，为对抗条件下的遥感场景分类提供额外的保护层。

---

## IV. 实验

### A. 实验设置

#### 1）数据集描述

实验在两个广泛使用的遥感场景分类基准数据集上开展，即 UCM 土地利用数据集 [20] 和 AID [21]。UCM 包含来自 21 个土地利用类别的 2100 幅 RGB 航空场景图像，每类包含 100 幅图像。所有图像的尺寸均为 $256\times256$ 像素，空间分辨率约为 0.3 m/pixel。AID 是一个规模更大、更具挑战性的基准数据集，由从 Google Earth 收集的 10000 幅航空图像组成，覆盖 30 个场景类别。每个类别包含约 220—420 幅图像，所有样本均以固定的 $600\times600$ 像素尺寸提供。与 UCM 相比，AID 的空间分辨率变化范围明显更大，从 0.5 m/pixel 到 8 m/pixel，并具有多样化的成像条件，因此鲁棒场景分类任务更具挑战性。

#### 2）攻击方法

为评估不同攻击设置下的鲁棒性，使用五种广泛采用的方法生成对抗样本，包括 FGSM [22]、I-FGSM [23]、PGD [14]、CW [24] 和 Jitter [25]。对于基于梯度符号的攻击，扰动预算固定为 $\epsilon=8/255$。I-FGSM 与 PGD 为迭代攻击，步长 $\alpha=2/255$，迭代次数为 10 次。PGD 还采用随机初始化以增强攻击。CW 攻击作为一种基于优化的方法实现，设置 $c=1$、$\kappa=0$、优化步数为 50、学习率为 0.01。Jitter 的评估设置为 $\epsilon=8/255$、$\alpha=2/255$、迭代 10 次，并采用随机初始化。这些配置涵盖快速单步扰动、更强的迭代攻击以及基于优化的攻击，从而实现综合鲁棒性评估。

为进一步评估遥感特定对抗场景下的鲁棒性，还引入 Mixup-Attack [39] 和 Mixcut-Attack [39] 作为补充攻击。

#### 3）受害模型与对比方法

在三种具有代表性的受害网络上评估鲁棒性，以覆盖不同架构风格与模型容量，包括 ResNet-50、MobileNet-V3 和 DenseNet-121。使用多种主干网络有助于验证防御性能不依赖于特定模型类型。对于对抗防御比较，将所提出的 DDAP 与四种具有竞争力的防御方法进行对比，包括 APMH [16]、AToP [17]、UAD-RS [18] 和 OSCP [19]。所有方法均在相同攻击配置与评估指标下进行测试，以确保比较公平且一致。

#### 4）评估指标

在干净输入和对抗输入上评估防御性能。标准准确率（standard accuracy）定义为干净图像上的准确率，鲁棒准确率（robust accuracy）指对抗图像上的准确率。在两种情况下，准确率均通过正确分类的样本数除以测试样本总数计算。如表 I 所示，受害模型在受到攻击后准确率明显下降。例如，在 UCM 上，ResNet-50 的准确率从干净图像上的 96.67% 降至 I-FGSM 和 PGD 攻击下的 2.86%。AID 上也观察到类似趋势，说明对抗扰动的严重性及有效防御的必要性。

**表 I. 无防御条件下受害模型在不同攻击下的基线准确率（%）。**

| 数据集 | 受害模型 | Clean（标准） | FGSM | I-FGSM | CW | PGD | Jitter |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UCM | MobileNet-V3 | 94.29 | 18.67 | 0.00 | 0.00 | 0.00 | 0.29 |
| UCM | ResNet-50 | 96.67 | 65.71 | 2.86 | 11.14 | 2.86 | 16.19 |
| UCM | DenseNet-121 | 97.05 | 50.10 | 0.67 | 4.48 | 0.76 | 8.38 |
| AID | MobileNet-V3 | 92.44 | 12.20 | 0.02 | 0.00 | 0.00 | 0.26 |
| AID | ResNet-50 | 94.78 | 39.08 | 0.00 | 0.50 | 0.00 | 7.80 |
| AID | DenseNet-121 | 95.26 | 38.86 | 0.02 | 0.18 | 0.02 | 6.04 |

#### 5）实现细节

所有遥感图像在输入模型之前均调整为 $224\times224$。对于每个数据集，随机选择 50% 的样本作为训练集，其余 50% 用作测试集。在训练过程中，PFDP 优化目标定义为四个损失项的加权组合，即 $\mathcal L_{mse}$、$\mathcal L_{struct}$、$\mathcal L_{freq}$ 和 $\mathcal L_{hf}$，其权重分别设置为 1.0、0.6、0.4 和 0.1。PFDP 模块使用 AdamW 优化器训练 200 个 epoch，初始学习率为 $1\times10^{-4}$，批量大小为 8。所有实验均使用 PyTorch 深度学习框架实现，并在 NVIDIA GeForce RTX 3090 GPU 上进行。

### B. 鲁棒性比较

在 UCM 和 AID 两个数据集上，所提出的 DDAP 在大多数评估攻击及受害模型下持续获得最佳或具有竞争力的鲁棒场景分类准确率。如表 II 所示，在 UCM 上，对于 I-FGSM 和 PGD 等迭代式、更强的攻击，DDAP 相较对比防御方法取得稳定提升。例如，在 ResNet-50 上，DDAP 在 I-FGSM 和 PGD 下分别达到 90.00% 和 90.19% 的鲁棒准确率，以明显优势超越最强的对比方法。在 DenseNet-121 上也观察到类似提升，DDAP 在 PGD 下达到 87.43%，在 CW 下达到 92.67%。特别是，DDAP 在轻量级 MobileNet-V3 上仍保持有效性，而这类网络通常更难维持鲁棒性。在 UCM 的 PGD 与 I-FGSM 攻击下，DDAP 分别达到 70.19% 和 65.33% 的准确率，显著优于先前方法，表明其适合资源受限的部署场景。

在更具挑战性的 AID 基准上，由于更大的类内变化以及跨来源、多分辨率的成像条件，所有防御方法的准确率均有所下降，但 DDAP 在不同攻击下仍然是最具竞争力和稳定性的方法。在 ResNet-50 上，DDAP 在 I-FGSM 和 PGD 下分别达到 78.74% 与 81.66%，在 CW 和 Jitter 下也保持较强性能。在 MobileNet-V3 和 DenseNet-121 上，优势同样明显：DDAP 在 PGD 下分别达到 58.62% 与 76.00%，超越所有对比方法。这些结果表明，DDAP 在不同数据集、架构和异构攻击类型之间具有良好的泛化能力。

**表 II. 不同方法在 UCM 和 AID 数据集上抵御各类攻击的鲁棒准确率（%）。** 原文最佳结果以粗体、次佳结果以下划线突出显示；为便于阅读，以下将同一张表拆为两个子表，数值及列次序保持不变。

**表 II(a)：UCM**

| 受害模型 | 防御 | FGSM | I-FGSM | PGD | CW | Jitter |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | APMH [16] | 77.71 | 78.00 | 79.05 | 86.10 | 86.48 |
| ResNet-50 | AToP [17] | 82.10 | 83.81 | 85.24 | 90.19 | 88.57 |
| ResNet-50 | UAD-RS [18] | 83.71 | 86.57 | 86.95 | 90.38 | 88.86 |
| ResNet-50 | OSCP [19] | 84.38 | 86.76 | 81.24 | 90.67 | 88.38 |
| ResNet-50 | DDAP | **85.14** | **90.00** | **90.19** | **91.62** | **91.24** |
| MobileNet-V3 | APMH [16] | 34.95 | 32.86 | 43.24 | 64.86 | 40.48 |
| MobileNet-V3 | AToP [17] | 47.24 | 56.67 | 61.33 | 75.81 | 67.14 |
| MobileNet-V3 | UAD-RS [18] | 38.95 | 57.52 | 66.10 | 83.81 | 75.81 |
| MobileNet-V3 | OSCP [19] | 44.86 | 47.62 | 58.86 | 72.00 | 59.24 |
| MobileNet-V3 | DDAP | **53.14** | **65.33** | **70.19** | **84.48** | **79.05** |
| DenseNet-121 | APMH [16] | 68.67 | 71.52 | 72.48 | 87.33 | 84.57 |
| DenseNet-121 | AToP [17] | 75.24 | 78.57 | 80.38 | 88.76 | 84.19 |
| DenseNet-121 | UAD-RS [18] | 76.29 | 82.48 | 85.62 | 91.05 | 89.81 |
| DenseNet-121 | OSCP [19] | 79.91 | 83.81 | 83.71 | 90.57 | 84.67 |
| DenseNet-121 | DDAP | **81.71** | **85.33** | **87.43** | **92.67** | **91.05** |

**表 II(b)：AID**

| 受害模型 | 防御 | FGSM | I-FGSM | PGD | CW | Jitter |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | APMH [16] | 50.10 | 42.20 | 45.32 | 69.50 | 56.12 |
| ResNet-50 | AToP [17] | 61.00 | 63.86 | 66.70 | 82.24 | 74.88 |
| ResNet-50 | UAD-RS [18] | 70.76 | 74.16 | 80.86 | 87.32 | 82.56 |
| ResNet-50 | OSCP [19] | 64.08 | 65.28 | 63.46 | 69.92 | 69.16 |
| ResNet-50 | DDAP | **74.20** | **78.74** | **81.66** | **88.48** | **84.90** |
| MobileNet-V3 | APMH [16] | 20.92 | 22.00 | 21.40 | 58.94 | 32.32 |
| MobileNet-V3 | AToP [17] | 34.38 | 47.20 | 50.08 | 71.94 | 62.14 |
| MobileNet-V3 | UAD-RS [18] | 24.48 | 36.04 | 46.02 | 80.38 | 68.34 |
| MobileNet-V3 | OSCP [19] | **39.74** | 39.96 | 51.08 | 50.94 | 54.12 |
| MobileNet-V3 | DDAP | 39.16 | **50.16** | **58.62** | **81.90** | **73.68** |
| DenseNet-121 | APMH [16] | 45.72 | 25.56 | 31.06 | 67.48 | 50.92 |
| DenseNet-121 | AToP [17] | 58.92 | 61.70 | 63.28 | 81.16 | 72.58 |
| DenseNet-121 | UAD-RS [18] | 60.08 | 66.36 | 72.68 | 87.34 | 80.76 |
| DenseNet-121 | OSCP [19] | 63.94 | 68.40 | 59.38 | 73.00 | 61.52 |
| DenseNet-121 | DDAP | **65.86** | **70.66** | **76.00** | **87.66** | **82.80** |

### C. 净化结果的定性分析

图 6 和图 7 展示了在 PGD 攻击下 UCM 与 AID 数据集上的定性净化结果，能够直接对比 DDAP 与其他防御方法的净化性能。选取的样例重点展示纹理丰富的区域及锐利边界，在这些位置，对抗扰动往往与细微场景细节相互纠缠。

![图6 UCM 净化结果](assets/fig06.png)

**图 6.** UCM 数据集上的像素域净化结果。对抗样本通过对 ResNet-50 受害模型执行 PGD 攻击生成。（a）—（e）分别为 APMH、AToP、UAD-RS、OSCP 和 DDAP 的净化输出，（f）为对应的对抗输入。局部区域被标记并放大，以便进行视觉比较，突出不同方法在扰动抑制与细节保持方面的差异。

![图7 AID 净化结果](assets/fig07.png)

**图 7.** AID 数据集上的像素域净化结果。对抗样本通过对 DenseNet-121 受害模型执行 PGD 攻击生成。（a）APMH；（b）AToP；（c）UAD-RS；（d）OSCP；（e）DDAP；（f）对抗图像（Adv）。

APMH 和 AToP 能够减少可见的扰动模式，但在放大区域中往往留下残余伪影，或者引入明显模糊与局部对比度不一致。UAD-RS 通常得到更加干净的重建结果，但在车道标线、建筑物边缘和小型屋顶图案等细窄结构上仍可观察到轻微模糊。OSCP 表现出最强的平滑效果，在抑制扰动的同时也移除了具有判别性的细节，导致纹理平坦化和边界削弱，在更复杂的 AID 场景中尤其明显。相比之下，DDAP 产生的像素域重建结果能够在有效抑制对抗伪影的同时，更好地保持几何边界与纹理保真度，这一点可通过放大区域中更清晰的线状结构和更锐利的物体边缘观察到。

### D. 干净准确率与鲁棒准确率之间的平衡

除了攻击条件下的准确率，本文还考察防御对干净输入的影响，以判断防御是否发生过度校正并损害正常识别。如表 III 所示，在采用 ResNet-50 受害模型的 UCM 数据集上，DDAP 在所有攻击设置下均保持较高的标准准确率，始终超过 91.00%。相比无防御基线的 96.67%，仅下降 3.53—5.53 个百分点，同时在对抗输入上取得显著提升。例如，在 I-FGSM 下，DDAP 的标准准确率为 93.14%，鲁棒准确率为 90.00%；在 PGD 下，其标准准确率为 92.57%，鲁棒准确率为 90.19%。无防御时，I-FGSM 和 PGD 下的鲁棒准确率均下降至 2.86%。相比之下，OSCP 造成了明显更大的干净准确率损失，例如 PGD 设置下降低 14.29 个百分点，说明过于激进的平滑可能在移除扰动的同时移除具有判别性的场景细节。这些结果表明，DDAP 提供了较好的干净—鲁棒权衡。这与其设计一致：PFDP 在保持语义结构的同时抑制扰动，AVCD 则具有选择性地应用，使干净样本上的稳定语义特征受到的影响更小。

**表 III. 标准准确率与鲁棒准确率（%），括号内为相对于无防御条件的变化（百分点）。**

| 攻击方法 | 防御 | 标准准确率 | 鲁棒准确率 |
| --- | --- | ---: | ---: |
| FGSM | 无防御 | 96.67 | 65.71 |
| FGSM | APMH [16] | 90.48 (-6.19) | 77.71 (+12.00) |
| FGSM | AToP [17] | 92.48 (-4.19) | 82.10 (+16.39) |
| FGSM | UAD-RS [18] | 90.95 (-5.72) | 83.71 (+18.00) |
| FGSM | OSCP [19] | 85.33 (-11.34) | 84.38 (+18.67) |
| FGSM | DDAP | 91.14 (-5.53) | **85.14 (+19.43)** |
| I-FGSM | 无防御 | 96.67 | 2.86 |
| I-FGSM | APMH [16] | 86.57 (-10.10) | 78.00 (+75.14) |
| I-FGSM | AToP [17] | 92.48 (-4.19) | 83.81 (+80.95) |
| I-FGSM | UAD-RS [18] | 90.95 (-5.72) | 86.57 (+83.71) |
| I-FGSM | OSCP [19] | 87.05 (-9.62) | 86.76 (+83.90) |
| I-FGSM | DDAP | **93.14 (-3.53)** | **90.00 (+87.14)** |
| PGD | 无防御 | 96.67 | 2.86 |
| PGD | APMH [16] | 91.05 (-5.62) | 79.05 (+76.19) |
| PGD | AToP [17] | 92.48 (-4.19) | 85.24 (+82.38) |
| PGD | UAD-RS [18] | 90.95 (-5.72) | 86.95 (+84.09) |
| PGD | OSCP [19] | 82.38 (-14.29) | 81.24 (+78.38) |
| PGD | DDAP | **92.57 (-4.10)** | **90.19 (+87.33)** |
| CW | 无防御 | 96.67 | 11.14 |
| CW | APMH [16] | 91.52 (-5.15) | 86.10 (+74.96) |
| CW | AToP [17] | 92.48 (-4.19) | 90.19 (+79.05) |
| CW | UAD-RS [18] | 90.95 (-5.72) | 90.38 (+79.24) |
| CW | OSCP [19] | 91.14 (-5.53) | 90.67 (+79.53) |
| CW | DDAP | 92.00 (-4.67) | **91.62 (+80.48)** |
| Jitter | 无防御 | 96.67 | 16.19 |
| Jitter | APMH [16] | 92.38 (-4.29) | 86.48 (+70.29) |
| Jitter | AToP [17] | 92.48 (-4.19) | 88.57 (+72.38) |
| Jitter | UAD-RS [18] | 90.95 (-5.72) | 88.86 (+72.67) |
| Jitter | OSCP [19] | 86.38 (-10.29) | 88.38 (+72.19) |
| Jitter | DDAP | **93.05 (-3.62)** | **91.24 (+75.05)** |

### E. 遥感特定攻击评估

为了进一步评估所提出的 DDAP 在遥感特定对抗场景中的泛化能力，引入两种针对遥感设计的对抗攻击，即 Mixup-Attack [39] 及其变体 Mixcut-Attack [39]。在实验中，这两种攻击均在黑盒迁移设置下进行：使用 ResNet-18 作为代理模型生成对抗样本，然后将其迁移至 ResNet-50 受害模型。对于所有防御方法，相应净化模型均使用基于 PGD 的对抗样本训练。

实验结果见表 IV。在 UCM 数据集上，DDAP 在 Mixup-Attack 和 Mixcut-Attack 下的鲁棒准确率分别达到 89.71% 和 90.00%，超越对比方法。在更具挑战性的 AID 数据集上，DDAP 也表现出具有竞争力的鲁棒性，在 Mixup-Attack 和 Mixcut-Attack 下分别达到 85.24% 和 85.58%。这些结果进一步表明，DDAP 不仅能对常规对抗攻击良好泛化，也能对遥感特定攻击方法良好泛化。

**表 IV. 遥感特定攻击下不同防御方法的鲁棒准确率（%）。**

| 数据集 | 攻击 | APMH | AToP | UAD-RS | OSCP | DDAP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| UCM | Mixup | 82.95 | 83.33 | 86.86 | 79.81 | **89.71** |
| UCM | Mixcut | 82.29 | 83.81 | 86.19 | 80.96 | **90.00** |
| AID | Mixup | 44.76 | 65.50 | 83.16 | 62.78 | **85.24** |
| AID | Mixcut | 45.14 | 65.44 | 83.44 | 63.06 | **85.58** |

### F. 消融实验

如表 V 所示，在 UCM 数据集的 I-FGSM 攻击下，消融结果验证了 PFDP 与 AVCD 之间的互补性。未应用任何防御时，三种受害模型几乎完全失效，ResNet-50、MobileNet-V3 和 DenseNet-121 的准确率分别为 2.86%、0.00% 和 0.67%，表明 I-FGSM 具有很强的破坏作用。仅启用 AVCD 时，准确率分别恢复至 50.95%、15.81% 和 54.29%，说明特征域通道抑制能够部分阻断一组异常激活的影响，但其有效性仍然有限。与此同时，仅使用 PFDP 时，性能显著恢复至 87.71%、57.33% 和 83.05%，表明频率感知扩散净化去除了主要污染并恢复了具有判别性的结构。在 PFDP 基础上加入 AVCD 后，准确率进一步提高至 90.00%、65.33% 和 85.33%。PFDP 在像素域提供主要的鲁棒性恢复，而 AVCD 在无需网络训练的情况下通过抑制特征空间中残余对抗效应进一步增强鲁棒性。

**表 V. DDAP 关键模块的消融研究。**

| 攻击 | PFDP | AVCD | ResNet-50 | MobileNet-V3 | DenseNet-121 |
| --- | --- | --- | ---: | ---: | ---: |
| ✓ | — | — | 2.86 | 0.00 | 0.67 |
| ✓ | — | ✓ | 50.95 | 15.81 | 54.29 |
| ✓ | ✓ | — | 87.71 | 57.33 | 83.05 |
| ✓ | ✓ | ✓ | **90.00** | **65.33** | **85.33** |

如图 8 所示，为进一步分析 PFDP 的频域行为，径向功率谱曲线从频域角度展示了对抗扰动与净化如何影响总体能量分布。在 UCM 数据集上对 ResNet-50 执行 I-FGSM 攻击时，在较宽的中高频范围内，对抗样本曲线始终高于干净样本曲线，表明攻击注入了额外的结构化能量，且在较高频率处尤为明显。经过 PFDP 净化后，频谱被拉回至接近干净样本曲线的状态，最大的校正出现在对抗效应最显著的中高频区域。这一行为表明，净化过程能够有效抑制由扰动引起的高频成分，而不是仅仅提高像素域相似性。与此同时，三条曲线在低频区域仍相对接近，意味着整体强度变化趋势和粗略场景布局在很大程度上得到保留。值得注意的是，净化后的频谱在最高频率附近略低于干净样本频谱，这与去噪引起的轻微纹理平滑一致。径向频谱比较支持 PFDP 预期的频率感知行为：在保留主要低频内容的同时，降低被对抗扰动放大的高频能量。

![图8 径向功率谱曲线](assets/fig08.png)

**图 8.** 径向功率谱曲线。

为了直观展示 AVCD 及总体 DDAP 框架的有效性，采用 Grad-CAM 可视化揭示对抗扰动和防御如何改变分类器的空间注意力模式。图 9 报告了采用 ResNet-50 受害模型、在 UCM 数据集上受到 I-FGSM 攻击时的 Grad-CAM 结果，对比“Adv”“Adv + AVCD”“DDAP”与“Clean”。对于对抗输入，注意力图倾向于偏离语义相关区域，并在空间上变得分散，表明扰动扭曲了用于预测的内部证据。应用 AVCD 后，注意力图变得明显更加有结构性，说明抑制对抗脆弱通道能够部分减少异常特征放大。然而，突出显示的区域仍可能偏离干净样本的注意力模式。在 DDAP 中将 PFDP 与 AVCD 结合后，得到的 Grad-CAM 响应持续更加接近干净图像的响应，在物体相关区域具有更强的关注，并与场景几何结构更加吻合。这一行为说明 PFDP 有助于去除扰动引起的干扰，而后续使用 AVCD 进行特征域通道抑制则防止残余对抗影响主导最终决策。

![图9 Grad-CAM 可视化](assets/fig09.png)

**图 9.** 不同输入与防御条件下的 Grad-CAM 可视化。（a）Adv：无防御对抗图像；（b）Adv + AVCD：仅应用特征域 AVCD 的对抗图像；（c）DDAP：使用完整 DDAP 流程（像素域 PFDP 后接 AVCD）净化的对抗图像；（d）Clean：作为参考的干净图像。

### G. 参数分析

为了考察式 (12) 中的多域一致性项如何影响 PFDP，并选择稳定的设置，图 10 展示了 UCM 数据集上以 ResNet-50 为受害模型、在 I-FGSM 攻击条件下进行的敏感性研究。横轴列出权重三元组 $(\lambda_{struct},\lambda_{freq},\lambda_{hf})$，纵轴报告相应的鲁棒准确率。

![图10 PFDP 损失权重敏感性](assets/fig10.png)

**图 10.** PFDP 对损失权重 $(\lambda_{struct},\lambda_{freq},\lambda_{hf})$ 的敏感性，纵轴显示相应的鲁棒准确率。

当固定 $\lambda_{freq}=0.4$ 和 $\lambda_{hf}=0.1$ 时，将 $\lambda_{struct}$ 增大至适中水平可以稳定提高鲁棒性，说明适当的结构约束有助于保留支持稳定预测的、具有语义意义的边缘与纹理。进一步增大 $\lambda_{struct}$ 则导致性能轻微下降，表明过度强调感知结构可能开始削弱对抗伪影抑制能力。当固定 $\lambda_{struct}=0.6$ 时，改变 $\lambda_{freq}$ 得到相对稳定的性能，意味着频谱对齐是有益的，但应作为补充而非主导因素。调整 $\lambda_{hf}$ 的实验表明，温和的高频特征正则化具有帮助，而过大的权重会降低鲁棒性，可能是因为过度强调高频能量会对跳跃连接特征施加过强约束，并抑制有用的场景细节。总体而言，PFDP 在合理的权重范围内保持稳定，并在 $(0.6,0.4,0.1)$ 处取得 87.71% 的最佳性能，因此将其作为默认设置。

### H. 时间复杂度分析

统一评估设置下的时间复杂度见表 VI。以 ResNet-50 为主干网络，报告五种防御方法以每秒帧数（FPS）衡量的净化速度，以及在五种攻击下取平均得到的平均鲁棒准确率。DDAP 在取得最高平均鲁棒准确率 89.64% 的同时，以 41.62 FPS 获得第二高的吞吐量，体现出良好的速度—鲁棒性权衡。AToP 具有最高 FPS，因为其测试阶段流程接近纯前向传播，不涉及多步迭代优化，但其平均鲁棒性低于 DDAP。APMH 也相对较快，因为尽管它涉及迭代更新，其计算仍轻于传统基于扩散的方法。相比之下，UAD-RS 的速度最慢，因为它依赖多步反向去噪链，显著提高推理成本。OSCP 将净化减少为单次推理步骤，相比多步扩散有所改进，但由于采用大型生成主干网络和额外的条件模块，其速度仍相对较慢。

**表 VI. 推理速度（FPS）及平均鲁棒准确率（%）。**

| 指标 | APMH | AToP | UAD-RS | OSCP | DDAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| FPS | 31.42 | **46.47** | 0.98 | 1.63 | 41.62 |
| 平均鲁棒准确率（%） | 81.47 | 85.98 | 87.29 | 86.29 | **89.64** |

---

## V. 结论

本文提出 DDAP 框架，以提高遥感场景分类在对抗攻击下的鲁棒性。DDAP 在统一流程中从像素与特征两个层面减轻对抗效应。在像素域，采用 FD-UNet 实现反向扩散去噪器，构建 PFDP；它能够显式建模扰动相关模式，并在多域一致性约束下产生语义保真的遥感图像。在特征域，引入 AVCD 策略，将基于似然的特征偏移分数与通道脆弱性估计相结合，以抑制残余对抗影响，从而防止一部分异常激活主导最终决策。在 UCM 和 AID 上采用多种受害主干网络与攻击类型开展的大量实验表明，与代表性防御基线相比，DDAP 能够持续提高鲁棒性，同时保持较好的干净—鲁棒权衡。

尽管取得了上述成果，仍然存在一些需要在未来工作中解决的局限性。首先，当前 DDAP 框架主要在遥感场景分类上进行评估，对于目标检测、语义分割等更加复杂的密集预测任务，其有效性仍有待进一步研究。因此，未来工作将把双域防御设计扩展至更加广泛的遥感解译任务。其次，当前 PFDP 模块主要依赖通用一致性约束执行净化，这些约束可能并不完全符合下游任务的决策要求。为解决这一问题，未来将探索任务感知净化，通过将一致性约束重新表述为任务引导目标，使净化过程能够更好地支持下游预测的可靠性。

---

## 参考文献

> 以下保留原始英文书目信息，便于根据编号检索原论文。

[1] S. Lu et al., “Vision foundation models in remote sensing: A survey,” IEEE Geosci. Remote Sens. Mag., vol. 13, no. 3, pp. 190–215, Sep. 2025.

[2] S. Mei, J. Lian, X. Wang, Y. Su, M. Ma, and L.-P. Chau, “A comprehensive study on the robustness of deep learning-based image classification and object detection in remote sensing: Surveying and benchmarking,” J. Remote Sens., vol. 4, p. 0219, Jan. 2024.

[3] B. Zhang, D. Wen, Y. Lu, Y. Tian, and X. Huang, “Land-use classification of high-resolution remote sensing imagery incorporating global–local interactive features across optical domain and land cover primitives,” IEEE Trans. Geosci. Remote Sens., vol. 64, 2026, Art. no. 5402818.

[4] T. Wei, H. Chen, W. Liu, L. Chen, and J. Wang, “Retain and enhance modality-specific information for multimodal remote sensing image land use/land cover classification,” IEEE Trans. Geosci. Remote Sens., vol. 63, 2025, Art. no. 5635318.

[5] Z. Liu, D. Zhao, B. Yuan, and Z. Jiang, “RescueADI: Adaptive disaster interpretation in remote sensing images with autonomous agents,” IEEE Trans. Geosci. Remote Sens., vol. 63, 2025, Art. no. 5611814.

[6] K. Tang, Q. Wang, F. Xu, Z. Gu, X. Chen, and J. Chen, “Unsupervised detection of disaster-affected areas by combining the strengths of change detection and anomaly detection: Target for on-orbit application,” J. Remote Sens., vol. 6, p. 0929, Jan. 2026.

[7] P. Shu et al., “Deep learning-based super-resolution of remote sensing images for enhanced groundwater quality assessment and environmental monitoring in urban areas,” IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens., vol. 18, pp. 7933–7949, 2025.

[8] T. Hu et al., “Enhancing urban space optimization and governance through artificial intelligence: Insights from megacities,” J. Remote Sens., vol. 5, p. 748, Jan. 2025.

[9] Y. Xu, B. Du, and L. Zhang, “Assessing the threat of adversarial examples on deep neural networks for remote sensing scene classification: Attacks and defenses,” IEEE Trans. Geosci. Remote Sens., vol. 59, no. 2, pp. 1604–1617, Feb. 2021.

[10] Y. Ma, J. Pei, W. Huo, Y. Zhang, Y. Huang, and J. Yang, “POAA: A partial occlusion adversarial attack method against DNN-based SAR target recognition,” IEEE Trans. Aerosp. Electron. Syst., vol. 61, no. 6, pp. 15690–15706, Dec. 2025.

[11] L. Zhao, T. Zhu, C. Zhou, T. Luo, W. Li, and G. Zhang, “BAN: A boundary-aware network based on KAN for robust hyperspectral image classification against adversarial attacks,” IEEE Trans. Geosci. Remote Sens., vol. 63, 2025, Art. no. 5522413.

[12] Y. Su, G. Zhang, S. Mei, J. Lian, Y. Wang, and S. Wan, “Reconstructionassisted and distance-optimized adversarial training: A defense framework for remote sensing scene classification,” IEEE Trans. Geosci. Remote Sens., vol. 61, 2023, Art. no. 5624613.

[13] H. Zhang, K. Chen, C. Liu, H. Chen, Z. Zou, and Z. Shi, “CDMamba: Incorporating local clues into mamba for remote sensing image binary change detection,” IEEE Trans. Geosci. Remote Sens., vol. 63, 2025, Art. no. 4405016.

[14] A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu, “Towards deep learning models resistant to adversarial attacks,” in Proc. Int. Conf. Learn. Represent., 2018, pp. 4138–4160.

[15] W. Nie, B. Guo, Y. Huang, C. Xiao, A. Vahdat, and A. Anandkumar, “Diffusion models for adversarial purification,” in Proc. Int. Conf. Mach. Learn. (ICML), 2022, pp. 16805–16827.

[16] Z. Yang, Z. Xu, J. Zhang, R. Hartley, and P. Tu, “Adversarial purification with the manifold hypothesis,” in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 38, no. 15, 2024, pp. 16379–16387.

[17] G. Lin, C. Li, J. Zhang, T. Tanaka, and Q. Zhao, “Adversarial training on purification (AToP): Advancing both robustness and generalization,” in Proc. Int. Conf. Learn. Represent., 2024, pp. 31865–31879.

[18] W. Yu, Y. Xu, and P. Ghamisi, “Universal adversarial defense in remote sensing based on pre-trained denoising diffusion models,” Int. J. Appl. Earth Observ. Geoinf., vol. 133, Sep. 2024, Art. no. 104131.

[19] C. T. Lei, H. M. Yam, Z. Guo, Y. Qian, and C. P. Lau, “Instant adversarial purification with adversarial consistency distillation,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2025, pp. 24331–24340.

[20] Y. Yang and S. Newsam, “Bag-of-visual-words and spatial extensions for land-use classification,” in Proc. 18th SIGSPATIAL Int. Conf. Adv. Geograph. Inf. Syst., Nov. 2010, pp. 270–279.

[21] G.-S. Xia et al., “AID: A benchmark data set for performance evaluation of aerial scene classification,” IEEE Trans. Geosci. Remote Sens., vol. 55, no. 7, pp. 3965–3981, Jul. 2017.

[22] I. J. Goodfellow, J. Shlens, and C. Szegedy, “Explaining and harnessing adversarial examples,” 2014, arXiv:1412.6572.

[23] A. Kurakin, I. J. Goodfellow, and S. Bengio, “Adversarial machine learning at scale,” in Proc. Int. Conf. Learn. Represent., 2017, pp. 278–294.

[24] N. Carlini and D. Wagner, “Towards evaluating the robustness of neural networks,” in Proc. IEEE Symp. Secur. Privacy (SP), May 2017, pp. 39–57.

[25] L. Schwinn, R. Raab, A. Nguyen, D. Zanca, and B. Eskofier, “Exploring misclassifications of robust neural networks to enhance adversarial attacks,” Appl. Intell., vol. 53, no. 17, pp. 19843–19859, Sep. 2023.

[26] H. Zhang, Y. Yu, J. Jiao, E. P. Xing, L. E. Ghaoui, and M. I. Jordan, “Theoretically principled trade-offbetween robustness and accuracy,” in Proc. 36th Int. Conf. Mach. Learn. (ICML), vol. 97, Jun. 2019, pp. 7472–7482.

[27] Y. Wang and L. Liu, “Failure cases are better learned but boundary says sorry: Facilitating smooth perception change for accuracy-robustness trade-offin adversarial training,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), Oct. 2025, pp. 4691–4700.

[28] A. Mohammed, Z. Ali, and I. Ahmad, “Enhancing adversarial robustness with randomized interlayer processing,” Expert Syst. Appl., vol. 245, Jul. 2024, Art. no. 123085.

[29] L. Li and M. Spratling, “Data augmentation alone can improve adversarial training,” in Proc. Int. Conf. Learn. Represent., 2023.

[30] S. Cho, H. Lee, and C. Kim, “Long-tailed adversarial training with self-distillation,” in Proc. Int. Conf. Learn. Represent., 2025, pp. 89313–89331.

[31] P. Samangouei, M. Kabkab, and R. Chellappa, “Defense-GAN: Protecting classifiers against adversarial attacks using generative models,” in Proc. Int. Conf. Learn. Represent., 2018, pp. 4385–4401.

[32] M. Naseer, S. Khan, M. Hayat, F. S. Khan, and F. Porikli, “A selfsupervised approach for adversarial robustness,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2020, pp. 262–271.

[33] D. Zhou, T. Liu, B. Han, N. Wang, C. Peng, and X. Gao, “Towards defending against adversarial examples via attack-invariant features,” in Proc. 38th Int. Conf. Mach. Learn., 2021, pp. 12835–12845.

[34] Y. Song, C. Durkan, I. Murray, and S. Ermon, “Maximum likelihood training of score-based diffusion models,” Adv. neural Inf. Process. Syst., vol. 34, pp. 1415–1428, 2021.

[35] J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic models,” in Proc. Adv. Neural Inf. Process. Syst., vol. 33, 2020, pp. 6840–6851.

[36] J. Song, C. Meng, and S. Ermon, “Denoising diffusion implicit models,” in Proc. Int. Conf. Learn. Represent., 2021, pp. 14205–14224.

[37] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, “High-resolution image synthesis with latent diffusion models,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit., Jun. 2022, pp. 10684–10695.

[38] Z. Wang, E. P. Simoncelli, and A. C. Bovik, “Multiscale structural similarity for image quality assessment,” in Proc. 37th Asilomar Conf. Signals, Syst. Comput., vol. 2, Nov. 2003, pp. 1398–1402.

[39] Y. Xu and P. Ghamisi, “Universal adversarial examples in remote sensing: Methodology and benchmark,” IEEE Trans. Geosci. Remote Sens., vol. 60, 2022, Art. no. 5619815.

---

## 译者核验说明（非原文）

1. **双域的含义。** DDAP 的两个域分别是像素域与特征域；频域滤波是像素域 PFDP 的内部设计，并不是将“双域”定义为空间域与频域。式 (5)—(7) 将频率滤波结果作为预测噪声的辅助线索，并非直接对输入图像做固定高通或低通滤波。
2. **AVCD 的统计假设。** 式 (16) 的低似然代表相对于参考分布的统计偏移，并不能单独证明样本受到对抗攻击。式 (19) 中，若 $S\le 0$，丢弃概率为零；若 $S>0$，它随通道脆弱性与偏移程度增大而增加，但上限为 0.5。文中未给出 GMM 混合成分数、协方差类型、参考集高斯噪声幅度、浅层特征提取位置等完整复现参数；也未明确常规攻击是否对整个含净化器及随机丢弃的防御流水线进行端到端自适应优化。应避免将报告的鲁棒准确率直接解释为严格自适应白盒攻击下的鲁棒性。
3. **实验适用范围。** 虽然引言提及 SAR，本文实际实验只使用 UCM 和 AID 光学航空遥感图像。因此，中高频响应增强及频谱一致性对 SAR 的作用仍需要专门验证。SAR 的相干斑、强散射点和目标结构也可能在高频区域产生能量；不能仅凭高频成分判断其为对抗扰动。
4. **实现与复现。** 原文未明确报告 PFDP 的正反向扩散步数、噪声调度的具体参数、频域模板数量 $N$、高频区域 $\Omega_{HF}$ 的阈值，以及式 (10) 的幅度谱是否显式执行频谱中心化。保留原文公式，未替作者补写设置。公式中的 $N$ 在式 (4)—(5) 表示模板数，在式 (8) 表示元素数，在式 (10) 原文未单独定义；需结合实际实现核验。
5. **版式。** 图中英文标签保留原样，配有中文图注；表 II 为避免过宽而拆成 UCM/AID 两张子表，未省略数值。表 III 保留原文的变化值。参考文献保留英文著录信息（包括原文书目信息中的可能错误），不额外翻译题名，以利检索。PDF 页眉、重复授权水印未逐页转录，原始 PDF 保留全部内容。
