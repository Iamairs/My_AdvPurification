# 提升 SAR 图像鲁棒性：融合扩散模型进行对抗净化与散斑噪声抑制

**原题：** Advancing SAR Image Robustness: Integrating Diffusion Models for Adversarial Purification and Speckle Noise Suppression

**作者：** Ganglin Xie、Haobo Lu、Xinze Zhang、Kun He（通讯作者）  
**单位：** 华中科技大学计算机科学与技术学院，中国武汉  
**邮箱：** {m202173602, haobo, xinze, brooklet60}@hust.edu.cn  
**出处：** ICASSP 2025；DOI：10.1109/ICASSP49660.2025.10888393  
**说明：** 前两位作者贡献相同。本文按上传的五页 PDF 翻译，正文、两幅图、两张表及全部 35 条参考文献均包含在内。译注与原文明确区分。

## 摘要

合成孔径雷达（SAR）是地面目标探测的有力工具，但 SAR 图像往往受到相干散斑噪声影响，使自动目标识别（ATR）更加困难。深度学习的最新进展在 SAR-ATR 中展现了潜力，但在应对对抗攻击与去散斑挑战方面仍存在明显不足。本研究提出 SAR 对抗扩散净化（SAR Adversarial Diffusion Purification，SAR-ADP），一种通过同时应对对抗攻击和相干散斑噪声来增强 SAR 图像分析能力的新模型。主要贡献包括开创性的 SAR 图像对抗防御方法、同时去除对抗噪声和散斑、扩散模型中的引导机制，以及简化的 SAR 图像净化架构。SAR-ADP 融合对抗防御策略、扩散建模和去散斑技术，显著改善图像识别准确率与后处理效果。实验验证了其有效性，鲁棒准确率约为 97%，标准准确率约为 99%。

**关键词：** 扩散模型；对抗防御；合成孔径雷达图像；目标识别；去散斑。

## I 引言

合成孔径雷达（SAR）能够不受高度和天气条件影响地提供高分辨率遥感图像，因此在军事监视和地震监测等应用中具有重要价值 [1]。自动目标识别（ATR）对于解读 SAR 图像至关重要，其重点是自动分类这些图像。深度学习技术的显著进步深刻影响了 SAR-ATR，许多深度神经网络（DNN）方法提高了识别性能 [2, 3]。鉴于 SAR-ATR 应用对风险的容忍度较低，增强 DNN 抵御高噪声干扰的鲁棒性对于确保可靠性十分重要。SAR 图像通常受到两类主要噪声影响。

第一类是散斑噪声，这是由 SAR 成像机制下反射雷达波相互干涉所引起的固有系统噪声。这种自然产生的噪声不仅显著降低图像质量，而且在一定程度上损害 SAR-ATR 系统的性能 [4–6]。

因此，抑制 SAR 图像的散斑噪声十分必要，已有研究探索了多种去散斑方法。传统方法主要基于滤波算法，最早包括 Lee 滤波 [7] 和 Kuan 滤波 [8] 等局部滤波器。这些方法假设去散斑结果与原始图像之间存在线性映射，因此会损失纹理细节。为了保留更多细节，研究者提出了基于概率图像块（PPB）[9] 和 SAR 三维块匹配（SAR-BM3D）[10] 等非局部滤波算法。这些方法根据邻域相似性调整像素值，但性能高度依赖相似性度量的设计。相比之下，基于 DNN 的方法 [11–15] 利用其特征提取能力检测并去除散斑噪声，取得了先进的去散斑性能，有效处理了 SAR 图像中的系统噪声。

除系统噪声外，对抗噪声 [16–18] 也对图像识别构成重大威胁。这类噪声由精心构造、难以察觉的扰动组成，旨在欺骗 DNN。处理对抗攻击带来的安全风险，并实施有效防御技术，对于保障 SAR 图像分类安全至关重要。

鉴于确保对抗鲁棒性的挑战，许多研究致力于开发 SAR-ATR 中 DNN 的对抗攻击防御方法。对抗训练 [19] 将对抗噪声引入训练过程，已成为一种标准方法。然而，此类方法往往只能防御训练时涉及的特定攻击，且计算复杂度较高。相比之下，对抗净化方法 [20, 21] 使用生成模型清理受扰动的输入图像，提供即插即用的解决方案。这些模型独立于攻击者和分类器进行训练，因此能够处理未见威胁。尽管具有这些优势，GAN 等传统生成式净化模型由于随机性不足，其效果往往不及现有对抗训练方法。

近年来，扩散模型作为强大的生成模型展现了出色能力。其净化含噪样本的能力——在正向扩散过程中有效消除对抗噪声——已在光学图像分类的对抗净化中显示出显著效果 [22]，甚至超过先进的对抗训练方法。此外，扩散模型在 SAR 图像去散斑方面也表现出潜力 [23]。然而，尚无研究专门将扩散模型与 SAR-ATR 对抗防御相结合。现有 SAR 图像噪声抑制方法通常只处理系统噪声或对抗噪声中的一种，因此 SAR-ATR 模型的鲁棒性和准确率仍有提升空间。

SAR 目标识别领域针对对抗防御的研究很少 [24, 25]，更不用说对抗净化。为应对上述挑战，本文提出基于对抗净化的 SAR 图像对抗防御模型 SAR-ADP。主要贡献如下：

- SAR-ADP 首次将扩散模型与对抗防御相结合，利用其强大的去噪能力增强 SAR 图像对抗净化。
- 同时处理系统噪声（散斑）和对抗噪声，在实现对抗净化的同时有效去除 SAR 图像散斑。
- 通过数据增强提升分类器的分类能力，使其更好地适应 SAR-ADP 的特性，进一步提高 SAR-ATR 准确率和鲁棒性。

![SAR-ADP 的架构](assets/20/20_fig1.png)

**图 1｜SAR-ADP 的架构由训练和防御两个阶段组成。** 图中训练阶段：SAR 图像经传统去散斑方法得到去散斑图像，用于训练扩散模型；原图与去散斑图像共同用于增强分类器训练。防御阶段：对抗样本经扩散过程净化、去散斑后输入分类器。

## II 相关工作

### A. SAR-ATR 中的对抗攻击与防御

对于图像分类任务，对抗攻击指寻找一种添加至干净图像、视觉上难以察觉的扰动，以误导分类器。具体地，令 $x$ 为干净图像，$y$ 为相应真实标签，$f(x;\theta)$ 为参数为 $\theta$ 的分类器。令扰动 $\delta$ 满足 $\|\delta\|_p<\epsilon$，并使 $f(x;\theta)\ne f(x_{adv};\theta)$。

一些研究 [26, 27] 将最初针对光学图像设计的 FGSM [16]、BIM [17] 和 C&W [18] 等攻击方法用于基于 DNN 的 SAR-ATR，以验证 SAR 模型的脆弱性。尽管已有对抗攻击探索，关注通过对抗防御提高 SAR 模型鲁棒性的研究仍较少。文献 [24] 研究了将原始干净图像与对抗样本混合的对抗训练策略，为遥感场景分类任务提供了一种有效防御途径。UACL [25] 是一种无监督对抗对比学习方法，通过最大化输入 SAR 图像的随机增强视图与其无监督对抗样本之间的表示相似性进行学习。

与上述方法不同，本文基于另一类防御方法——对抗净化。本文工作是该领域此类方法的首次探索。

### B. SAR 图像去散斑

研究者提出了不同的去散斑方法，以减轻散斑噪声的影响。最早的滤波方法利用滑动窗口滤除相干噪声。Lee 滤波 [7] 和 Kuan 滤波 [8] 是局部滤波方法，PPB [9] 和 SAR-BM3D [10] 则是非局部滤波方法。

近年来，深度学习用于提升 SAR 去散斑性能。SAR-CNN [11] 通过同态变换将乘性噪声转换为加性噪声，并通过多时相融合获得干净训练数据。ID-CNN [12] 使用残差架构直接从原始域图像估计噪声，然后将输入图像除以估计散斑以获得去散斑图像。SAR-CAM [13] 引入基于多种注意力模块的上下文块以捕获多尺度信息。SAR-ON [14] 提出过完备 CNN 架构以学习低层特征。Trans-SAR [15] 则构建了基于 Transformer 的网络。这些方法可以有效去除 SAR 图像散斑。本文引入扩散模型，不仅净化对抗扰动，而且去除散斑噪声。

## III 方法

本节从两个阶段介绍模型，SAR-ADP 的架构如图 1。第一阶段训练扩散模型，使其同时去除对抗噪声和散斑噪声，实现有效对抗净化；第二阶段采用数据增强技术改进分类器训练。

### A. 对抗噪声与散斑噪声的扩散净化

去噪扩散概率模型（DDPM）[28] 由扩散过程和逆向过程两条马尔可夫链组成。扩散过程不断向干净图像加入噪声，直至其变为高斯噪声；逆向过程则迭代去噪，恢复干净图像。标准扩散过程中，经过 $t$ 步加噪后，可以按下式采样 $x_t$：

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon.\tag{1}
$$

定义同时含有对抗扰动 $\delta$ 和散斑噪声 $s$ 的 SAR 对抗图像：$x_{adv}=x_{clean}+\delta+s$。因此，

$$
\begin{aligned}
x_t&=\sqrt{\bar\alpha_t}(x_{clean}+\delta+s)+\sqrt{1-\bar\alpha_t}\,\varepsilon\\
&=\sqrt{\bar\alpha_t}x_{clean}+\sqrt{\bar\alpha_t}\delta+\sqrt{\bar\alpha_t}s+\sqrt{1-\bar\alpha_t}\,\varepsilon.
\end{aligned}\tag{2}
$$

与干净参考图像 $x_{clean}$ 相比，对抗扰动 $\delta$ 很小，在迭代正向扩散中容易被加入的噪声淹没并消除。散斑噪声也有望通过逆向扩散去除，原因有二。首先，扩散模型在去噪任务中已证明有效，并成功应用于 SAR 去散斑 [23]。其次，本文使用经传统方法初步去散斑的图像训练扩散模型，有助于逆向过程有效去除散斑。

> **译注：** 上式保留原文的加性表达。SAR 散斑通常按乘性噪声建模，原文在此将其写为加性项 $s$，并未给出从乘性模型到该表达的推导。

### B. 数据增强

与用于训练分类器的原始 SAR 图像相比，净化后的图像中散斑噪声被有效去除。为使分类器能够准确识别不含散斑的图像，本文采用数据增强，以减轻扩散模型对图像质量和分类性能造成的变化影响。

将原始 SAR 图像与去散斑后的图像按一比一混合，构建新的训练集。这显著增强了分类器识别干净图像的能力，并提高其抵御对抗样本的鲁棒性。SAR-ADP 使用 Trans-SAR [15] 去除 SAR 图像散斑并生成增强图像。

## IV 实验

### A. 实验设置

**数据集与模型。** 实验在运动与静止目标获取与识别（MSTAR）数据集的标准操作条件（SOC）下开展。使用 ResNet-18 [29] 与 WideResNet-28-6 [31] 验证结果，前者在 SAR 图像识别中具有较高效率 [30]。

**基线。** 选择基于对抗训练（AT）[19] 的 SAR-AD-BagNet [32] 以及最初面向自然图像的 TRADES [33] 作为基本防御基线。去散斑性能与 Lee-Enhanced [7]、BM3D [10]、Trans-SAR [15]、SAR-CAM [13] 和 SAR-ON [14] 比较。

**训练设置。** 对抗训练方法遵循文献 [25, 32] 的惯例：自适应攻击步长设为 0.05，攻击步数为 10，基于梯度的攻击迭代次数为 40。所有分类器训练 200 个轮次。由于 TRADES 性能欠佳，又额外训练了 200 轮。SAR-ADP 不需要对抗训练。扩散模型训练设置与 guided-diffusion [34] 相同。面向 Trans-SAR 的扩散模型训练 1,000,000 次迭代，面向 SAR-CAM 的扩散模型训练 690,000 次迭代。上述设置保证扩散模型具有充足的训练数据和训练时间。

**指标。** 评价各方法的干净准确率和鲁棒准确率。鲁棒性评估采用两种可靠攻击：PGD [19] 和 AutoAttack（AA）[35]。

### B. 实验性能

首先分别在 $\ell_\infty$、$\ell_2$ 和 $\ell_1$ 威胁模型下将 SAR-ADP 与基线对抗防御方法比较。表 I 给出 PGD 攻击下的鲁棒性能。本文方法的标准准确率与鲁棒准确率均优于所有基线。实验比较了 SAR-ADP 与 Trans-SAR、SAR-CAM 两种优秀 SAR 去散斑方法的组合。SAR-ADP + SAR-CAM 略优于 SAR-ADP + Trans-SAR。具体而言，在 ResNet-18 上，相比次优 AT 方法，本文方法面对 $\ell_\infty$、$\ell_2$、$\ell_1$ 威胁模型的鲁棒准确率平均分别提高 14.4%、6.9%、6.3%。WideResNet-28-6 上也有类似提升。此外，本文方法标准准确率更高，在 ResNet-18 和 WideResNet-28-6 上分别达到 98.81% 和 99.05%。

**表 I｜PGD 攻击下的标准准确率与鲁棒准确率（%）。** 前五行为 ResNet-18 组，后五行为 WideResNet-28-6 组；各范数列的数值为相应扰动预算。

|模型或防御方法|标准准确率|$\ell_\infty$: 8/255|16/255|32/255|$\ell_2$: 0.25|0.5|0.75|$\ell_1$: 7.84|12|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|ResNet-18|96.78|0.00|0.00|0.00|71.42|24.21|6.52|93.15|90.10|
|AT|98.39|89.24|77.03|58.76|96.25|91.75|85.73|94.19|90.10|
|TRADES|98.72|39.22|20.37|16.37|85.03|74.43|69.03|93.48|88.21|
|SAR-ADP + Trans-SAR|97.23|95.80|91.72|77.61|97.78|97.74|96.75|98.03|96.29|
|SAR-ADP + SAR-CAM|98.81|96.95|93.03|78.27|98.14|98.14|98.19|98.43|98.43|
|WideResNet-28-6|98.23|0.00|0.00|0.00|78.72|31.67|9.32|96.29|94.68|
|AT|98.68|93.57|81.48|56.12|96.95|92.78|85.65|95.13|92.08|
|TRADES|98.85|94.19|81.98|57.03|97.57|94.72|90.76|97.40|95.88|
|SAR-ADP + Trans-SAR|98.07|95.43|90.56|65.82|98.07|97.98|97.70|98.15|98.15|
|SAR-ADP + SAR-CAM|99.05|96.54|94.52|80.41|98.23|98.19|98.19|98.52|98.14|

表 II 报告 AutoAttack 下的标准与鲁棒准确率，本文方法仍优于基线。尤其在 WideResNet-28-6 上，标准准确率达到 99.05%，鲁棒准确率达到 95.22%，表明 SAR-ADP 能通过有效消除对抗扰动大幅提高对抗鲁棒性。

**表 II｜AutoAttack 下的标准准确率与鲁棒准确率（%）。**

|模型或防御方法|标准准确率|鲁棒准确率|
|---|---:|---:|
|ResNet-18|96.78|0.00|
|AT|98.39|67.50|
|TRADES|98.72|5.15|
|SAR-ADP|98.81|94.35|
|WideResNet-28-6|98.23|0.00|
|AT|98.68|86.47|
|TRADES|98.85|87.95|
|SAR-ADP|99.05|95.22|

图 2 显示本文方法优于先进的去散斑方法，表明扩散模型用于 SAR 去散斑有效且具有潜力。分辨率为 128 的原始 SAR 图像包含大量散斑噪声。相比其他先进方法，SAR-ADP 保留了更多细节，同时准确恢复车体轮廓。

![不同方法的去散斑效果](assets/20/20_fig2.png)

**图 2｜不同方法去除 SAR 图像相干散斑噪声的效果。**（a）SAR 图像；（b）Lee-EH；（c）BM3D；（d）Trans-SAR；（e）SAR-CAM；（f）SAR-ON；（g）SAR-ADP。

## V 结论

本文提出新的防御模型 SAR-ADP，用于解决对抗扰动与散斑噪声对 SAR-ATR 分类性能造成的重大挑战。方法利用扩散模型实现有效对抗净化与去噪，并辅以数据增强，确保分类器能准确识别净化后的图像。在 MSTAR 数据集上，使用 ResNet-18 和 WideResNet-28-6 开展的大量实验验证了 SAR-ADP 的鲁棒性。在 PGD 和 AutoAttack 等强对抗攻击下，本文方法的标准与鲁棒准确率均表现更优。

SAR-ADP 不仅擅长去除散斑噪声，也能在去散斑过程中保留细粒度细节。总体而言，SAR-ADP 为 SAR 图像分析带来显著进展，为提高图像质量与分类准确率提供全面解决方案。未来可进一步改进该方法，并探索其在其他成像模态和对抗场景中的应用。

> **译注：** 摘要提及“引导机制”，但上传正文未给出独立的引导项或其公式。本文仅翻译原文，不补写不存在的技术细节。原文部分位置将 optical 误写为 optimal，译文按上下文译为“光学”。全部实验数值均为论文报告，未作独立复现。

## 参考文献

下列条目保留原文编号、作者、出版信息，并将题名译为中文。原文书目信息中的卷号等疑点未擅自更改。

[1] Z. Jianxiong, S. Zhiguang, C. Xiao, F. Qiang. 基于全局散射中心模型的 SAR 图像自动目标识别. IEEE Transactions on Geoscience and Remote Sensing, 49(10): 3713–3729, 2011.

[2] J. Ding, B. Chen, H. Liu, M. Huang. 用于 SAR 目标识别的结合数据增强的卷积神经网络. IEEE Signal Processing Letters, 13(3): 364–368, 2016.

[3] J. Pei, Y. Huang, W. Huo, Y. Zhang, J. Yang, T.-S. Yeo. 基于多视角深度学习框架的 SAR 自动目标识别. IEEE Transactions on Geoscience and Remote Sensing, 56(4): 2196–2210, 2018.

[4] P. Singh, M. Diwakar, A. Shankar, R. Shree, M. Kumar. SAR 图像及其去散斑综述. Archives of Computational Methods in Engineering, 28: 4633–4653, 2021.

[5] F. Argenti, A. Lapini, T. Bianchi, L. Alparone. 合成孔径雷达图像散斑抑制教程. IEEE Geoscience and Remote Sensing Magazine, 1(3): 6–35, 2013.

[6] G. Di Martino, A. Di Simone, A. Iodice, D. Riccio. 多时相 SAR 去散斑基准测试框架. IEEE Transactions on Geoscience and Remote Sensing, 60: 1–26, 2021.

[7] J.-S. Lee. 合成孔径雷达图像的散斑分析与平滑. Computer Graphics and Image Processing, 17(1): 24–32, 1981.

[8] D. T. Kuan, A. A. Sawchuk, T. C. Strand, P. Chavel. 含信号相关噪声图像的自适应噪声平滑滤波器. IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-7(2): 165–177, 1985.

[9] C.-A. Deledalle, L. Denis, F. Tupin. 使用概率图像块权重的迭代加权最大似然去噪. IEEE Transactions on Image Processing, 18(12): 2661–2672, 2009.

[10] S. Parrilli, M. Poderico, C. V. Angelino, L. Verdoliva. 基于 LLMMSE 小波收缩的非局部 SAR 图像去噪算法. IEEE Transactions on Geoscience and Remote Sensing, 50(2): 606–616, 2012.

[11] G. Chierchia, D. Cozzolino, G. Poggi, L. Verdoliva. 通过卷积神经网络实现 SAR 图像去散斑. IEEE International Geoscience and Remote Sensing Symposium, 5438–5441, 2017.

[12] P. Wang, H. Zhang, V. M. Patel. 使用卷积神经网络进行 SAR 图像去散斑. IEEE Signal Processing Letters, 24(12): 1763–1767, 2017.

[13] J. Ko, S. Lee. 使用连续注意力模块进行 SAR 图像去散斑. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 15: 3–19, 2022.

[14] M. V. Perera, W. G. C. Bandara, J. M. J. Valanarasu, V. M. Patel. 使用过完备卷积网络进行 SAR 去散斑. IEEE International Geoscience and Remote Sensing Symposium, 401–404, 2022.

[15] M. V. Perera, W. G. C. Bandara, J. M. J. Valanarasu, V. M. Patel. 基于 Transformer 的 SAR 图像去散斑. IEEE International Geoscience and Remote Sensing Symposium, 751–754, 2022.

[16] I. J. Goodfellow, J. Shlens, C. Szegedy. 解释与利用对抗样本. International Conference on Learning Representations, 2015.

[17] A. Kurakin, I. J. Goodfellow, S. Bengio. 物理世界中的对抗样本. International Conference on Learning Representations, 2017.

[18] N. Carlini, D. Wagner. 迈向神经网络鲁棒性的评估. IEEE Symposium on Security and Privacy, 39–57, 2017.

[19] A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu. 迈向能够抵御对抗攻击的深度学习模型. International Conference on Learning Representations, 2018.

[20] P. Samangouei, M. Kabkab, R. Chellappa. Defense-GAN：使用生成模型保护分类器免受对抗攻击. International Conference on Learning Representations, 2018.

[21] Y. Song, T. Kim, S. Nowozin, S. Ermon, N. Kushman. PixelDefend：利用生成模型理解与防御对抗样本. International Conference on Learning Representations, 2018.

[22] W. Nie, B. Guo, Y. Huang, C. Xiao, A. Vahdat, A. Anandkumar. 用于对抗净化的扩散模型. International Conference on Machine Learning, 162: 16805–16827, 2022.

[23] M. V. Perera, N. G. Nair, W. G. C. Bandara, V. M. Patel. 使用去噪扩散概率模型进行 SAR 去散斑. IEEE Signal Processing Letters, 20: 1–5, 2023.

[24] Y. Xu, B. Du, L. Zhang. 评估对抗样本对遥感场景分类深度神经网络的威胁：攻击与防御. IEEE Transactions on Geoscience and Remote Sensing, 59(2): 1604–1617, 2021 年 2 月.

[25] Y. Xu, H. Sun, J. Chen, L. Lei, K. Ji, G. Kuang. 面向鲁棒 SAR 目标识别的对抗自监督学习. Remote Sensing, 13: 4158, 2021.

[26] L. Chen, Z. Xu, Q. Li, J. Peng, S. Wang, H. Li. 遥感图像场景分类中对抗样本的实证研究. IEEE Transactions on Geoscience and Remote Sensing, 59(9): 7419–7433, 2021 年 9 月.

[27] H. Li, H. Huang, L. Chen, J. Peng, H. Huang, Z. Cui, X. Mei, G. Wu. 面向基于 CNN 的 SAR 图像分类的对抗样本：一项实证研究. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 14: 1333–1347, 2021.

[28] J. Ho, A. Jain, P. Abbeel. 去噪扩散概率模型. Advances in Neural Information Processing Systems. Curran Associates Inc, 2020.

[29] K. He, X. Zhang, S. Ren, J. Sun. 用于图像识别的深度残差学习. IEEE Conference on Computer Vision and Pattern Recognition. IEEE Computer Society, 770–778, 2016.

[30] J. Shao, C. Qu, J. Li. 卷积神经网络模型在 SAR 目标识别中的性能分析. SAR in Big Data Era: Models, Methods and Applications（BIGSARDATA 2017）, 北京，2017 年 11 月 13–14 日，1–6.

[31] S. Zagoruyko, N. Komodakis. 宽残差网络. British Machine Vision Conference. BMVA Press, 2016.

[32] P. Li, X. Hu, C. Feng, X. Shi, Y. Guo, W. Feng. SAR-AD-BagNet：一种基于对抗防御的可解释 SAR 图像识别模型. IEEE Signal Processing Letters, 20: 1–5, 2022.

[33] H. Zhang, Y. Yu, J. Jiao, E. Xing, L. E. Ghaoui, M. Jordan. 鲁棒性与准确率之间具有理论依据的权衡. International Conference on Machine Learning, 97: 7472–7482, 2019 年 6 月.

[34] P. Dhariwal, A. Q. Nichol. 扩散模型在图像合成中超越 GAN. Advances in Neural Information Processing Systems. Curran Associates Inc, 8780–8794, 2021.

[35] F. Croce, M. Hein. 使用多种无参数攻击的集成可靠评估对抗鲁棒性. International Conference on Machine Learning, 119: 2206–2216, 2020 年 7 月.
