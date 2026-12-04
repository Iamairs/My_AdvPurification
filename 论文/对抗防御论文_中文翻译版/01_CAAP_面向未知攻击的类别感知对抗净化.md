# CAAP：面向未知攻击的类别感知对抗净化方法

> **原文题名**：*CAAP: A Class-Aware Adversarial Purification Method for Unknown Attacks*  
> **作者**：Jun Hu、Mingxiang Lan、Chen Sun、Qinghua Zhang、Guoyin Wang  
> **原文版本**：向 Elsevier 投稿的预印本；PDF 页面注明“尚未经过同行评审”（*This preprint research paper has not been peer reviewed*）。  
> **译文范围**：所提供 PDF 的第 1—12 页；主体章节、公式、算法、实验表格、图示、声明及参考文献均有对应内容。  
> **编辑原则**：按原文译述，不擅自改动作者的实验结论与数值；原文的个别公式、图表或文字若存在不一致，保留原始呈现并在注释中明确指出。

## 摘要

对抗训练是抵御对抗攻击的最有效方法之一。然而，当遭遇未知攻击时，经过对抗训练的模型，其鲁棒性往往会显著下降。为此，本文提出一种新的防御方法：**类别感知对抗净化**（Class-Aware Adversarial Purification，CAAP），创新性地将类别感知（Class-Aware，CA）策略与对抗净化相结合。该方法利用**类别间的相似性**直接量化分类难度，从而针对最脆弱的区域实施高效防御。首先，根据类别间相似性计算各类别的动态权重；然后，构建能够抵御 FGSM 攻击的对抗网络，并依据预先计算的类别权重自适应调整扰动强度；最后，对测试样本施加 FGSM 扰动，使得专门针对 FGSM 攻击优化的模型能够有效识别未知攻击下的样本。通过九种攻击方法开展的实验表明，本方法不仅在不同攻击场景下展现出优异的防御性能，而且在大部分攻击情形中显著优于已有方法。

**关键词**：对抗训练；对抗净化；未知攻击；类别感知；过拟合特性。

---

## 1. 引言

近年来，深度神经网络在计算机视觉领域表现卓越 [1–3]。然而，成功背后仍存在严重的安全风险：深度神经网络容易受到微小输入扰动的影响 [4]。这些扰动通常难以被人眼察觉，却能够轻易诱使模型产生错误预测。经过精心构造、包含细微扰动的输入被称为**对抗样本**，已对多种实际应用造成重大安全威胁 [5–7]。例如，“停车”交通标志受到细微扰动后，自动驾驶系统可能将其错误识别为“限速”标志，从而引发严重交通事故。

为缓解上述风险，研究者提出了多种防御方法。例如，**输入预处理** [8] 在输入网络之前对像素值进行归一化或使用平滑方法转换输入，以去除潜在扰动；**梯度掩蔽** [9] 试图遮蔽模型梯度信息，使攻击者难以利用梯度构造有效对抗样本；**对抗样本检测** [10] 则通过分析输入特征或模型对输入的行为，判断输入是否为对抗样本，并采取相应的风险缓解措施。然而，大多数防御方法仍可能被专门设计用于绕过防御机制的自适应攻击攻破 [11–13]。

由于能够显著提升模型对抗鲁棒性，**对抗训练**被认为是抵御自适应攻击的有效手段 [14]。其基本思想是在训练中引入对抗样本，通过数据增强，使模型面对对抗扰动时仍保持良好性能。自 Goodfellow 等人提出基于 FGSM 的对抗训练框架 [15] 以来，相关研究受到广泛关注。Madry 等人提出基于 PGD 的对抗训练 [14]；Zhang 等人提出 TRADES [16]，通过最小化自然样本上的分类错误并自适应调节准确率与鲁棒性之间的权衡来优化模型；Wang 等人提出 MART [17]，在损失函数中赋予被错误分类的干净样本更高权重，以强化对抗训练获得的鲁棒性。

尽管对抗训练被公认为最有效的防御技术之一，但它对**未知攻击**的泛化能力往往不足 [18]。这一局限主要来自两个方面。

其一，对抗训练通常在固定威胁模型下优化，例如特定的 $L_p$ 范数约束或扰动上界。这会促使模型学习与特定攻击模式高度关联的鲁棒表示，而缺乏抵御其他攻击的归纳偏置。不同攻击方法生成的对抗样本可能位于数据流形的不同子空间内，因而针对单一威胁模型训练很难充分覆盖这种多样性 [19]。

其二，对抗训练可能导致不同类别之间的防御能力存在显著差异 [20, 21]：模型通常更擅长防御特征分布简单、类别边界清晰的类别（例如汽车），而在难分类或纹理复杂的类别（例如猫）上表现明显下降。对于语义相近的类别（例如猫与狗），这种差异尤为显著。类别之间防御能力的不平衡不仅损害模型总体鲁棒性，更进一步削弱其面对未知攻击的防御能力。

综上，对抗训练同时受到“难以泛化到未知攻击”和“类别鲁棒性差异较大”两方面的限制。为解决这些问题，本文提出 **CAAP**，将类别感知对抗训练与对抗净化相结合，以协同增强模型的鲁棒性与泛化能力。

本文主要贡献如下。

1. 提出 **CA 策略**，通过分析类别间相似性表征各类别的分类难度，在对抗训练时动态分配优化权重与扰动大小。这一方法能够缓解不同类别鲁棒性不平衡的问题，提高模型整体鲁棒性，从而为测试阶段更有效的对抗净化创造条件。
2. 提出新的对抗防御方法。在训练阶段，CAAP 根据 CA 策略动态调整不同类别的学习权重，使用基于 FGSM 的对抗网络开展训练；在测试阶段，利用训练得到的 FGSM 鲁棒网络，在分类之前对对抗输入进行净化，削弱扰动影响，显著提高对未知攻击的防御能力。
3. 大量实验证明，CAAP 在保持较高干净样本准确率的同时，对未知攻击具有良好的泛化能力。在 ResNet-18 下，它在 CIFAR-10 的九种攻击中有七种优于基线，在 CIFAR-100 中有六种优于基线，在 SVHN 中有五种优于基线；在 VGG16 和 WideResNet34 上也获得了相近的鲁棒性表现。

## 2. 相关工作

本节主要介绍对抗攻击、对抗训练与对抗净化三类相关工作。

### 2.1 对抗攻击

攻击者向干净样本注入细微扰动，可以使深度神经网络作出错误预测。具体地，给定干净样本 $x$ 及其真实标签 $y$，攻击者寻找扰动 $\delta$，使对抗样本 $x_{\mathrm{adv}}=x+\delta$ 欺骗分类模型 $f$，即 $f(x_{\mathrm{adv}})\ne y$。与此同时，这种扰动须满足视觉不可察觉性约束，使得人眼难以区分对抗样本与原始干净样本。常用约束包括 $L_p$ 范数，例如 $L_\infty$、$L_0$ 与 $L_2$；不同范数从不同角度限定扰动的大小或稀疏程度。

对抗攻击通常可以分为四类：**基于梯度的攻击、生成式对抗攻击、基于优化的攻击和几何对抗攻击**。基于梯度的攻击包括 FGSM [15]、PGD [14] 和 JSMA [22]，它们通过计算模型梯度迅速生成有效对抗样本；生成式攻击如 ATNs [23] 和 AdvDiffuser [24]，通过训练生成网络直接产生对抗样本，而不依赖传统的迭代梯度优化；优化式攻击如 C&W [25]、FWA [26] 和 DDN [27]，通过精心设计的目标函数生成样本；几何攻击如 STA [28]、DIM [29] 和 TI-DIM [30]，则利用样本几何属性的改变构造对抗样本。

### 2.2 对抗训练

对抗训练是当前主流的防御方法之一 [14]。从理论上，可以将它表述为以下极小—极大优化问题：

$$
\boxed{\min_{w}\;\mathbb{E}_{(x,y)\sim D}\left[\max_{\delta\in\Omega}\; l\big(f_w(x+\delta),y\big)\right]}
\tag{1}
$$

其中，$x$ 为输入样本，$y$ 为其真实标签，$\delta$ 为生成的对抗扰动，$f_w(\cdot)$ 为参数为 $w$ 的网络模型，$l(\cdot)$ 为损失函数。内部最大化 $\max_{\delta\in\Omega}$ 寻找使损失最大的扰动，外部最小化 $\min_w$ 则使模型在该扰动下的损失尽量降低。

尽管对抗训练已广泛用于增强模型鲁棒性，模型仍难以有效抵御未知攻击。为解决这一问题，人们提出了多种策略：**基于分布的方法**（例如对抗分布训练）试图建模潜在扰动分布，生成多样的对抗样本以覆盖更广泛的攻击空间，但实际扰动分布难以准确估计 [31]；**基于流形的方法**（例如双流形对抗训练）在输入空间与特征空间施加扰动，以同时增强对外部攻击及内部特征迁移攻击的抵抗能力，然而高维非线性特征空间使训练更加复杂 [32]；**置信度校准方法**（例如置信度校准对抗训练）通过动态标签平滑降低模型对对抗样本过高的置信度，使模型在推理阶段能够拒绝可疑样本，但过高的置信度阈值也可能错误拒绝略有歧义的正常样本，导致误拒率上升 [33]。

### 2.3 对抗净化

对抗净化是指在分类之前先对对抗样本进行“净化”，使其尽可能恢复到接近干净样本的状态，从而增强模型对抗攻击的鲁棒性。近年来，对抗净化逐渐成为一种广受关注的防御技术 [34–36]。

早期研究如 Bakhti 等人 [37] 引入集中损失训练净化模型，在特定条件下实现了与对抗训练相当的效果，但往往仅对特定扰动类型有效，因此在未知攻击下表现不佳。为改善泛化能力，Shi 等人 [38] 引入自监督表示学习框架，提出 **SOAP**（Self-supervised Online Adversarial Purification）：在训练中加入自监督任务，利用任务与标签无关的特性，在测试阶段有效净化对抗样本。Nie 等人 [39] 则通过向对抗输入添加噪声并求解反向随机微分方程，利用预训练扩散模型从对抗图像恢复干净图像。

有别于这些已有净化方法，CAAP 在**训练阶段**引入类别感知策略，根据类别间相似性动态调整优化目标，进而有针对性地改善不同类别的性能。

## 3. 方法

![图 1｜CAAP 整体框架：上部为训练阶段，基于类别间关系确定权重并进行 FGSM 对抗训练；下部为测试阶段，对未知攻击样本施加净化扰动后送入分类器](assets/01/图1-CAAP框架.png)

*图 1　作者提出的 CAAP 方法总览（原文图 1）。*

如图 1 所示，CAAP 分为**训练阶段**与**测试阶段**。在训练阶段，模型采用 CA 策略，根据类别间相似性自适应调整各类别的学习权重。与仅依赖最终预测概率来确定权重的方法不同，CA 策略显式考虑类别之间的关联，因此能够作出更全面的权重分配。同时，本文设计平衡损失函数，联合优化干净样本与对抗样本上的性能，避免以牺牲干净样本准确率的方式换取鲁棒性。模型使用 FGSM 对抗训练进一步增强对 FGSM 扰动的抵抗能力。测试阶段则利用训练时学到的先验知识净化未知攻击样本：对被攻击输入再次施加 FGSM 扰动，推动样本向模型能够稳健处理的表示方向移动，从而减轻此前未知扰动的影响。

### 3.1 类别感知（CA）策略

作者首先设计了一组实验，考察**类别间相似性**如何影响对抗训练中的分类难度。实验基于 CIFAR-10 数据集 [40]，选取普遍被认为较难分类的“猫”（cat）类别，分别与相近的动物类别（例如狗）以及差异较大的非动物类别（例如汽车）组合进行比较。

![图 2｜猫类别在动物组与非动物组中的分类准确率比较](assets/01/图2-类别准确率.png)

*图 2　猫类别在动物类别组合与非动物类别组合中的分类准确率（原文图 2）。*

如图 2 所示，当“猫”与其他相似动物类别共同分类时，其准确率较低；当“猫”与差别明显的非动物类别共同分类时，其准确率较高。这说明类别的分类难度并非完全固定，而是受到**同场竞争类别**与目标类别之间相似程度的影响。

为了进一步确定影响难分类类别的主要因素，作者将“猫”定义为难分类类别，“狗”定义为相似类别，“汽车”定义为远距离类别，比较“猫—狗”和“猫—汽车”两种组合下的预测概率差异，分析错误分类更主要地来自相似类别还是差异较大的类别。

![图 3｜不同类别组合下的类别间预测概率](assets/01/图3-类别混淆概率.png)

*图 3　不同类别组合的预测概率比较；蓝色柱、红色柱与黄色柱的含义见原图注（原文图 3）。*

根据图 3，论文报告：难分类类别与远距离类别之间的预测概率差为 $0.028$，明显小于难分类类别与相似类别之间的 $0.091$。作者据此认为，相似类别对难分类类别的判别产生了更强的干扰，优化两者之间的决策边界对增强不同类别的分类鲁棒性至关重要。

基于上述观察，本文提出 CA 策略：依据类别间的相似性动态调整每个类别对应的**损失权重**及**对抗扰动**，目的是均衡不同类别上的分类效果。文中采用 Softmax 输出中各类别预测概率的平均值衡量类别间关联程度。$p_i(j)$ 表示真实类别为 $i$ 的样本被预测为类别 $j$ 的概率，$p_i(i)$ 则表示正确预测类别 $i$ 的概率。为每个类别 $i$ 分配权重 $w_i$，类别总数为 $c$。权重更新写作：

$$
\boxed{w_i\leftarrow w_i+\gamma\left(\sum_{p_i(i)<p_j(j)}p_i(j)p_i(i)-\sum_{p_i(i)>p_j(j)}p_j(i)p_j(j)\right)}
\tag{2}
$$

其中，$\gamma$ 是调节权重变化幅度的尺度参数。**注意：以上按原文印刷的公式 (2) 转写。原文算法 1 中乘积所使用的概率项与公式 (2) 并非逐项相同，应以原版 PDF 第 4—5 页核验，不能擅自将二者视为一致。**

CA 策略不仅进行简单的加减操作，其目标是通过成对概率关系和类间错误分类的不对称性捕捉各类别间的影响。对于容易相互混淆的类别，错分概率较高，因此相关乘积对权重的调整更大；对于相距较远的类别，错分概率较低，贡献也相对较小。于是，模型能够将学习重点自适应地转向更容易混淆的类别，提高视觉上相似类别的鲁棒性。所得权重不仅用于训练时的损失计算与扰动缩放，也会在测试阶段参与净化扰动的形成，以促进类别之间更均衡的防御效果。

**算法 1：计算各类别的权重**（按照原文算法 1 转写）

```text
输入：类别数量 C；类别概率 p；尺度参数 γ
输出：w = {w₁, w₂, …, w_C}
for i = 1,...,C:
    w_i = 1
    for j = 1,...,C:
        if p_i(i) < p_j(j):
            w_i = w_i + γ · p_i(j) · p_j(j)
        else if p_i(i) > p_j(j):
            w_i = w_i - γ · p_j(i) · p_i(i)
        else:
            continue
return w
```

### 3.2 训练阶段

训练阶段旨在将对抗训练与 CA 策略结合，构建能够抵御 FGSM 攻击的鲁棒网络。具体而言，先生成 FGSM 对抗样本，再依据类别间相似性对这些对抗样本的扰动进行缩放，以加强模型对相近类别的区分能力。利用缩放后的对抗样本开展对抗训练，直至模型对 FGSM 攻击表现出鲁棒性。模型训练完成后，固定网络参数，在后续测试阶段评估其抵御未知攻击的净化能力。

在此基础上，作者进一步设计**类别感知加权损失**，增强模型鲁棒性并缓解不同类别之间的训练不平衡。CA 策略根据类别间相似性动态调整类别权重 $w_i$，使得更容易与其他类别混淆的类别获得更大优化权重，以提升相似类别的区分能力并改善跨类别鲁棒性。

损失函数同时考虑**对抗样本和干净样本**，在鲁棒性与准确率之间建立平衡，并突出被错误分类样本的贡献。具体而言，二元交叉熵项（BCE）要求模型正确分类对抗样本；第一个 Kullback–Leibler（KL）散度项促使干净输入与对抗输入的预测结果保持一致；第二个加权 KL 项则进一步重视容易发生误分类的样本。最终损失为：

$$
\boxed{\begin{aligned}
l(x,y,\theta,w)=w\Big[&\operatorname{BCE}\big(p(x',\theta),y\big)\\
&+\alpha\,\operatorname{KL}\big(p(x,\theta)\,\|\,p(x',\theta)\big)\\
&+\beta\,\operatorname{KL}\big(p(x,\theta)\,\|\,p(x',\theta)\big)\big(1-p(x,\theta)\big)\Big].
\end{aligned}}
\tag{3}
$$

其中，$x$ 是输入样本，$y$ 为真实标签，$x'$ 是从 $x$ 生成的对抗样本，$\theta$ 表示网络参数，$w_i$ 为 CA 策略计算得到的类别权重。$\operatorname{BCE}(\cdot)$ 衡量模型对目标类别的预测表现，$\operatorname{KL}(\cdot)$ 衡量两个概率分布之间的差异；$\alpha$、$\beta$ 为平衡各项损失贡献的超参数。

考虑类别权重后，FGSM 扰动的生成方式为：

$$
\boxed{\delta=\varepsilon\cdot\operatorname{sign}\left(\frac{\partial l(x,y,\theta,w)}{\partial x}\right)}
\tag{4}
$$

$$
\boxed{x_a=x+\delta}
\tag{5}
$$

其中，$x$ 是原始输入，$x_a$ 是添加了经类别权重调整的 FGSM 扰动后的对抗样本；$\varepsilon$ 为扰动幅度，对应 $L_\infty$ 约束下的最大扰动强度；$\operatorname{sign}(\cdot)$ 是符号函数，$l(\cdot)$ 是网络损失函数。

深度神经网络的参数更新公式为：

$$
\boxed{\theta\leftarrow\theta-\frac{\partial l(x,y,\theta,w)}{\partial\theta}}
\tag{6}
$$

**算法 2：模型训练**

```text
输入：模型参数 θ；训练轮数 K；批大小 N；扰动半径 ε
输出：更新后的模型参数 θ
首先，使用算法 1 计算类别权重 w
for i = 1,...,K:
    for j = 1,...,N:
        按式 (4) 计算 δ
        按式 (5) 计算 x_a
        按式 (6) 更新 θ
return θ
```

### 3.3 测试阶段

在测试阶段，CAAP 通过**对抗净化**提高模型抵御未知攻击的能力。它利用已经通过 FGSM 对抗训练获得鲁棒性的网络，首先根据初步分类得到的先验信息，对测试集中样本施加一种非定向的净化扰动。然后，将净化后的样本输入参数固定的网络进行分类。作者认为，这种净化现象可从梯度方向理解。

净化扰动的计算公式如下：

$$
\boxed{\kappa=\lambda\cdot\operatorname{sign}\left(\frac{\partial l(x,y,\theta,w)}{\partial x}\right)}
\tag{7}
$$

$$
\boxed{x_p=x'+\kappa}
\tag{8}
$$

其中，$\lambda$ 是对抗净化阶段使用的扰动幅度，与训练中 FGSM 扰动的尺度一致；$l(\cdot)$ 为式 (3) 定义的损失；$x'$ 是包含未知扰动的对抗样本；$x_p$ 是添加净化扰动后的对抗样本。随后按照以下公式得到分类结果：

$$
\boxed{y'=f_\theta(x_p)}
\tag{9}
$$

在基于 FGSM 的对抗训练期间，模型被显式优化为：对沿损失梯度上升方向施加的扰动，尽量保持预测不变。因此，网络会学习到一个鲁棒的潜在子空间。测试时，在来自未知攻击的对抗样本上叠加额外的 FGSM 扰动，作者将这一操作解释为：把未知噪声分量投影到模型已经学习的鲁棒子空间中，使净化样本在输入空间内移动至模型能够稳健处理的区域，进而有利于正确分类。

**算法 3：模型测试**

```text
输入：模型参数 θ；轮数 K；批大小 N；净化半径 λ
输出：分类结果 Y = {y'_(i,j) | i=1,...,K; j=1,...,N}
for i = 1,...,K:
    for j = 1,...,N:
        按式 (7) 计算 κ
        按式 (8) 计算 x_p
        按式 (9) 计算 y'_(i,j)
return Y
```

## 4. 实验

作者首先评估 CAAP 对未知攻击的防御能力；随后进行消融实验，分析关键模块的贡献；最后通过 Grad-CAM 可视化比较干净、对抗和净化样本对应的模型注意力分布。实验在 NVIDIA TITAN RTX GPU 上开展，Python 版本为 3.8。

### 4.1 实验设置

**（1）模型与数据集。** 使用 CIFAR-10 [40]、CIFAR-100 [40] 与 SVHN [41] 三个数据集；分类网络选用 ResNet18 [42]、VGG16 [43] 与 WideResNet34 [44]。

**（2）比较基线。** 选择 PGD-AT [14]、TRADES [16]、MART [17] 与 TPAP [45] 四种代表性方法。PGD-AT 在训练中使用由多步 PGD 生成的对抗样本以增强鲁棒性；TRADES 引入 KL 散度项，调节自然准确率与对抗鲁棒性之间的关系；MART 更重视被误分类的样本，针对脆弱类别提升鲁棒性；TPAP 是基于测试时净化的方法，利用预训练对抗网络，通过目标导向的扰动修正调整对抗样本。这些方法覆盖了训练期鲁棒性增强到测试期主动净化的不同防御路线，为评价本文方法提供了较全面的参照。

**（3）参数设置。** 采用 SGD 优化器，初始学习率 $0.01$、动量 $0.9$、权重衰减 $1\times10^{-3}$；训练总计 $150$ 个 epoch，在第 $75$、$90$ 和 $140$ 个 epoch 将学习率衰减至原来的 $0.1$ 倍。首个 epoch 给不同类别分配动态权重。CIFAR-100 中类别间相似性对权重更新的影响更大，因此采用较高的 $\gamma=1.5$；CIFAR-10 和 SVHN 则设置 $\gamma=1.0$。对于 FGSM 对抗网络，损失中的 $\alpha=3$、$\beta=3$，最大扰动 $\varepsilon=8/255$；净化阶段的扰动幅度也依据此尺度设置。

**（4）攻击评价。** 为综合评价防御有效性，采用四组攻击方法：基于梯度的 FGSM [15]、PGD [14]；基于优化的 CW [25]、DDN [27] 与 FWA [26]；几何变换攻击 STA [28] 与 TI-DIM [30]；集成攻击 AutoAttack（AA）[46]。实验表中的 PGD-20 和 PGD-100 分别对应不同迭代次数的 PGD，因此表内一共具有九个攻击条件。

### 4.2 防御性能评价

作者在三个数据集及三种网络架构上比较 CAAP 与基线方法；对每个数据集，分别考察九种攻击下与干净样本上的分类准确率。原文表 1—3 给出了具体结果；其中最佳结果用粗体表示，次佳结果加下划线。为了保证数值无遗漏，下方保留全套数据，且附有表格所在 PDF 页面供核对。

作者根据表 1 指出，CAAP 对多种攻击表现出较强的鲁棒性。例如，在 CIFAR-10、ResNet18 上，CAAP 在九种攻击中的七种上超越基线（例外为 FGSM 与 TI-DIM）；对 CW 与 DDN 攻击，其准确率分别达到 **98.65%** 和 **95.49%**，显著高于 TPAP 的 **61.37%** 与 **64.50%**。在 CIFAR-100 上，它在九种攻击中的六种上优于基线（例外为 FGSM、TI-DIM、FWA），对 CW 与 DDN 攻击分别达到 **68.92%** 与 **61.32%**，高于 TPAP 的 **48.70%** 与 **50.84%**。SVHN 上则在五种攻击上取得领先，未领先的攻击为 FGSM、TI-DIM、FWA、AA。表 2、表 3 还展示了 VGG16 和 WideResNet34 上的相近结果。

作者观察到，CAAP 在针对 CW、DDN 等优化式攻击时，跨数据集表现尤为突出。这些攻击产生结构化较强的扰动，更可能改变语义决策边界，而非只是简单引入随机噪声。CAAP 显式将类别间相似性引入对抗净化过程，因此作者认为它能够在复杂攻击下更好地恢复图像内在的语义信息。

原文表 4 统计了每种方法在所有实验情境下取得最优结果（Top-1）的次数：按网络架构分别统计不同攻击与干净样本，再汇总三个架构。CAAP 在 CIFAR-10、CIFAR-100、SVHN 分别取得 **22、19、15** 次最优记录，超过比较方法。

综合而言，作者认为 CAAP 将 CA 策略与对抗净化结合，优先优化难分类类别，并在传统方法最脆弱的区域强化鲁棒性。另一方面，它还能维持较高的干净样本准确率。作者将这一优势归因于新的损失函数：一方面约束干净样本与对抗样本的预测分布一致，另一方面根据类别间相似性动态调整损失权重，使干净准确率与对抗鲁棒性获得更均衡的优化。

#### 表 1　CIFAR-10、CIFAR-100 与 SVHN 上的分类准确率（ResNet18；%）

**CIFAR-10**

| 方法 | 干净 | FGSM | PGD-20 | PGD-100 | CW | DDN | AA | STA | FWA | TI-DIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PGD-AT | 84.54 | 55.11 | 48.91 | 47.70 | 59.15 | 19.15 | 43.30 | 0.35 | 3.19 | 49.23 |
| TRADES | 83.22 | 58.51 | 54.97 | 54.07 | 71.62 | 24.24 | 48.97 | 1.09 | 5.38 | 55.14 |
| MART | 82.14 | 59.57 | 55.39 | 54.80 | 74.30 | 25.83 | 47.84 | 2.06 | 6.43 | 56.24 |
| TPAP | 86.25 | 61.41 | 79.06 | 80.50 | 61.37 | 64.50 | 76.34 | 31.40 | 52.83 | 75.21 |
| CAAP | 87.31 | 53.42 | 90.85 | 87.18 | 98.65 | 95.49 | 84.54 | 86.81 | 61.25 | 39.67 |

**CIFAR-100**

| 方法 | 干净 | FGSM | PGD-20 | PGD-100 | CW | DDN | AA | STA | FWA | TI-DIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PGD-AT | 57.77 | 28.68 | 22.52 | 24.99 | 30.42 | 11.03 | 21.21 | 0.03 | 2.55 | 25.79 |
| TRADES | 53.93 | 30.22 | 28.06 | 27.77 | 35.35 | 14.16 | 23.01 | 0.00 | 5.25 | 28.25 |
| MART | 55.52 | 30.83 | 28.38 | 28.16 | 35.57 | 13.78 | 23.01 | 0.02 | 3.44 | 28.51 |
| TPAP | 57.43 | 35.64 | 44.69 | 42.23 | 48.70 | 50.84 | 47.48 | 43.80 | 32.23 | 27.84 |
| CAAP | 61.97 | 27.87 | 48.16 | 46.17 | 68.92 | 61.32 | 51.53 | 66.70 | 26.30 | 17.30 |

**SVHN**

| 方法 | 干净 | FGSM | PGD-20 | PGD-100 | CW | DDN | AA | STA | FWA | TI-DIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PGD-AT | 91.66 | 87.93 | 63.86 | 44.57 | 72.65 | 8.84 | 33.35 | 6.51 | 10.10 | 68.19 |
| TRADES | 91.32 | 73.38 | 59.01 | 56.31 | 72.96 | 5.19 | 47.03 | 1.57 | 0.31 | 59.18 |
| MART | 91.81 | 75.31 | 56.55 | 51.28 | 71.45 | 6.96 | 42.08 | 0.90 | 0.86 | 56.68 |
| TPAP | 89.62 | 67.56 | 83.62 | 85.25 | 51.39 | 62.07 | 88.76 | 55.12 | 60.56 | 40.99 |
| CAAP | 94.53 | 50.03 | 88.96 | 85.83 | 94.26 | 95.56 | 73.85 | 81.63 | 30.84 | 56.01 |

#### 表 2　CIFAR-10、CIFAR-100 与 SVHN 上的分类准确率（VGG16；%）

**CIFAR-10**

| 方法 | 干净 | FGSM | PGD-20 | PGD-100 | CW | DDN | AA | STA | FWA | TI-DIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PGD-AT | 81.11 | 51.91 | 45.18 | 43.78 | 56.12 | 24.75 | 39.26 | 0.26 | 4.55 | 45.51 |
| TRADES | 78.75 | 52.84 | 49.23 | 48.21 | 66.68 | 29.03 | 43.01 | 1.02 | 6.79 | 49.41 |
| MART | 77.79 | 54.03 | 50.42 | 49.57 | 67.47 | 29.48 | 43.40 | 1.75 | 6.04 | 50.72 |
| TPAP | 77.02 | 53.40 | 63.99 | 57.68 | 40.57 | 31.20 | 38.71 | 89.50 | 29.29 | 54.65 |
| CAAP | 80.02 | 43.32 | 78.12 | 74.84 | 84.11 | 90.25 | 87.48 | 55.43 | 23.30 | 71.08 |

**CIFAR-100**

| 方法 | 干净 | FGSM | PGD-20 | PGD-100 | CW | DDN | AA | STA | FWA | TI-DIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PGD-AT | 50.68 | 24.40 | 20.87 | 20.31 | 25.27 | 11.90 | 17.84 | 0.00 | 3.29 | 21.10 |
| TRADES | 48.41 | 26.77 | 24.52 | 24.19 | 31.25 | 14.51 | 20.23 | 0.00 | 6.52 | 24.72 |
| MART | 49.05 | 25.46 | 23.02 | 22.53 | 28.40 | 12.53 | 19.30 | 0.07 | 4.78 | 23.12 |
| TPAP | 48.11 | 5.93 | 55.25 | 54.90 | 26.80 | 16.90 | 29.65 | 5.73 | 7.16 | 44.76 |
| CAAP | 62.90 | 23.67 | 55.65 | 54.42 | 57.52 | 52.90 | 54.30 | 48.13 | 28.81 | 29.75 |

**SVHN**

| 方法 | 干净 | FGSM | PGD-20 | PGD-100 | CW | DDN | AA | STA | FWA | TI-DIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PGD-AT | 92.11 | 65.05 | 53.64 | 52.18 | 64.15 | 6.60 | 43.85 | 0.51 | 0.79 | 55.12 |
| TRADES | 90.83 | 66.27 | 56.43 | 55.15 | 68.83 | 6.25 | 45.89 | 1.96 | 0.53 | 57.46 |
| MART | 92.01 | 69.02 | 56.64 | 54.78 | 68.73 | 12.04 | 43.21 | 1.87 | 3.25 | 58.23 |
| TPAP | 94.09 | 52.01 | 90.73 | 88.52 | 94.73 | 94.21 | 84.99 | 80.45 | 65.60 | 47.65 |
| CAAP | 95.14 | 51.24 | 91.70 | 80.37 | 92.09 | 92.90 | 85.78 | 64.79 | 71.28 | 56.83 |

#### 表 3　CIFAR-10、CIFAR-100 与 SVHN 上的分类准确率（WideResNet34；%）

**CIFAR-10**

| 方法 | 干净 | FGSM | PGD-20 | PGD-100 | CW | DDN | AA | STA | FWA | TI-DIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PGD-AT | 87.41 | 59.27 | 51.59 | 50.70 | 57.48 | 19.28 | 47.55 | 0.11 | 6.77 | 52.24 |
| TRADES | 84.01 | 60.04 | 56.51 | 56.13 | 75.40 | 21.78 | 51.82 | 0.62 | 4.83 | 56.86 |
| MART | 85.67 | 61.98 | 55.97 | 55.15 | 68.19 | 21.37 | 49.68 | 0.88 | 7.29 | 57.08 |
| TPAP | 82.73 | 38.59 | 72.69 | 73.63 | 58.28 | 58.78 | 67.23 | 26.96 | 19.97 | 55.60 |
| CAAP | 93.14 | 55.68 | 76.13 | 75.99 | 98.55 | 97.67 | 63.19 | 85.59 | 42.28 | 61.03 |

**CIFAR-100**

| 方法 | 干净 | FGSM | PGD-20 | PGD-100 | CW | DDN | AA | STA | FWA | TI-DIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PGD-AT | 61.91 | 32.75 | 29.20 | 28.63 | 33.67 | 10.16 | 25.18 | 25.18 | 0.00 | 29.53 |
| TRADES | 58.00 | 33.26 | 31.16 | 30.81 | 36.78 | 12.42 | 26.70 | 26.70 | 0.00 | 31.17 |
| MART | 58.92 | 35.14 | 32.32 | 31.92 | 39.06 | 12.62 | 27.00 | 27.00 | 0.01 | 32.73 |
| TPAP | 64.34 | 38.49 | 37.42 | 39.92 | 42.87 | 44.71 | 38.97 | 38.97 | 20.72 | 33.37 |
| CAAP | 61.92 | 29.84 | 39.44 | 34.71 | 73.38 | 67.76 | 34.61 | 64.17 | 25.26 | 20.32 |

**SVHN**

| 方法 | 干净 | FGSM | PGD-20 | PGD-100 | CW | DDN | AA | STA | FWA | TI-DIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PGD-AT | 92.88 | 79.39 | 71.20 | 50.50 | 66.12 | 6.61 | 37.21 | 3.23 | 0.73 | 54.77 |
| TRADES | 94.05 | 83.61 | 69.51 | 60.70 | 81.72 | 5.95 | 46.40 | 1.66 | 0.80 | 65.18 |
| MART | 92.19 | 82.85 | 70.00 | 51.78 | 66.87 | 9.04 | 40.57 | 6.21 | 0.91 | 58.02 |
| TPAP | 93.97 | 85.79 | 84.45 | 87.16 | 83.28 | 75.92 | 89.12 | 77.33 | 48.47 | 57.86 |
| CAAP | 95.05 | 55.45 | 86.24 | 85.39 | 95.41 | 95.73 | 46.30 | 85.61 | 14.05 | 33.84 |

#### 表 4　各方法在不同攻击下取得最佳性能的次数

| 方法 | CIFAR-10 | CIFAR-100 | SVHN |
|---|---:|---:|---:|
| PGD-AT | 1 | 0 | 2 |
| TRADES | 0 | 1 | 1 |
| MART | 2 | 0 | 2 |
| TPAP | 5 | 10 | 10 |
| CAAP | 22 | 19 | 15 |

#### 表 5　CIFAR-10 上的标准准确率及鲁棒准确率（%）

| 方法 | 干净平均 | 干净最难类别 | 对抗平均 | 对抗最难类别 |
|---|---:|---:|---:|---:|
| CAAP（无 CA） | 86.20 | 70.70 | 47.03 | 31.90 |
| CAAP | 87.09 | 71.80 | 51.95 | 33.00 |
#### 表 6　CIFAR-100 上的标准准确率及鲁棒准确率（%）

| 方法 | 干净平均 | 干净最难类别 | 对抗平均 | 对抗最难类别 |
|---|---:|---:|---:|---:|
| CAAP（无 CA） | 61.54 | 11.00 | 21.71 | 2.00 |
| CAAP | 63.28 | 21.00 | 26.86 | 3.00 |
#### 表 7　SVHN 上的标准准确率及鲁棒准确率（%）

| 方法 | 干净平均 | 干净最难类别 | 对抗平均 | 对抗最难类别 |
|---|---:|---:|---:|---:|
| CAAP（无 CA） | 94.18 | 56.90 | 70.45 | 39.60 |
| CAAP | 94.73 | 58.10 | 73.90 | 44.30 |

#### 表 8　CAAP 与未采用 CA 策略时，在未知攻击下的防御准确率（%）

| 方法 | 数据集 | Clean | FGSM | PGD20 | PGD100 | CW | DDN | AA | STA | FWA | TI-DIM | AVG |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CAAP | CIFAR-10 | 87.31 | 53.42 | 90.85 | 87.18 | 98.65 | 95.49 | 84.54 | 88.81 | 61.25 | 39.67 | 77.72 |
| w/o CA | CIFAR-10 | 86.85 | 43.39 | 75.65 | 72.50 | 81.22 | 79.45 | 69.03 | 72.89 | 56.35 | 34.79 | 67.22 |
| CAAP | CIFAR-100 | 61.97 | 27.87 | 48.10 | 46.17 | 68.92 | 61.32 | 55.53 | 66.70 | 26.30 | 17.30 | 77.72 |
| w/o CA | CIFAR-100 | 55.38 | 25.29 | 45.42 | 42.19 | 67.22 | 60.12 | 42.97 | 64.87 | 24.82 | 14.95 | 43.82 |
| CAAP | SVHN | 94.53 | 50.03 | 88.96 | 85.83 | 94.26 | 95.56 | 73.85 | 81.63 | 30.84 | 56.01 | 75.15 |
| w/o CA | SVHN | 91.00 | 47.96 | 86.81 | 80.66 | 53.44 | 53.47 | 76.23 | 46.58 | 43.37 | 29.54 | 60.91 |


### 4.3 消融实验

为检验 CA 策略能否改善分类性能，作者在 CIFAR-10、CIFAR-100 和 SVHN 上比较引入与不引入 CA 的两种 CAAP 版本。在训练时进行对抗训练，测试时针对 FGSM 对抗样本实施净化。比较的四个指标分别是：①干净样本平均准确率；②最难分类类别在干净样本上的准确率；③ FGSM 对抗样本平均准确率；④最难分类类别在 FGSM 对抗样本上的准确率。

表 5 显示，在 CIFAR-10 上，与不采用 CA 的 CAAP 相比，加入 CA 后，干净样本平均准确率由 **86.20%** 增加至 **87.09%**（提高 $0.89$ 个百分点），最难类别准确率由 **70.70%** 提高至 **71.80%**（提高 $0.90$ 个百分点）；FGSM 攻击下的平均准确率由 **47.03%** 提高至 **51.95%**（提高 $4.92$ 个百分点），最难类别准确率由 **31.90%** 提高至 **33.00%**（提高 $1.10$ 个百分点）。表 6 和表 7 表明，CIFAR-100 与 SVHN 也呈现类似趋势。这表明 CA 策略不仅改善测试集的整体性能，更能改善最难分类类别上的表现；而且这种优势在对抗攻击下仍能维持。

作者还对未知对抗样本开展另一组消融实验，比较有无 CA 策略时的防御准确率。表 8 表明，CIFAR-10 干净样本准确率由 **86.85%** 增至 **87.31%**，而防御性能提升更明显：CW 攻击下由 **81.22%** 增至 **98.65%**（提高 $17.43$ 个百分点），DDN 攻击下由 **79.45%** 增至 **95.49%**（提高 $16.04$ 个百分点）；九种攻击下平均防御准确率由 **67.22%** 增至 **77.72%**（提高 $10.50$ 个百分点）。CIFAR-100 与 SVHN 也显示了总体上的相同趋势。

作者据此认为，CAAP 能够在维持稳定干净准确率的同时，明显提升对未知攻击的防御能力。引入 CA 策略后，模型在不同攻击条件下的鲁棒性更加均衡，过去较脆弱的类别改善尤其明显。这说明训练期间纳入类别之间的相似关系，有助于缓解不同类别鲁棒性分布不均衡的问题，增强模型整体稳健性。

### 4.4 可视化分析

![图 4｜干净样本、对抗样本及净化样本的 Grad-CAM 热力图对比](assets/01/图4-GradCAM可视化.png)

*图 4　使用 Grad-CAM 对 CW、DDN、PGD-20、FWA 和 TI-DIM 攻击下的干净、对抗及净化样本进行注意力可视化（原文图 4）。*

为了直观展示模型在分类过程中关注的图像区域，作者通过 Grad-CAM [47] 对干净样本、对抗样本以及经过 CAAP 净化的样本进行注意力分布比较，重点考察 CW、DDN、PGD、FWA 和 TI-DIM 五种具有代表性的攻击。

根据图 4，在 FGSM 对抗训练后的网络中，模型处理干净样本时，注意力主要集中于目标的边缘特征；当样本受到攻击时，注意力却异常地转移到目标中心区域。值得注意的是，经过 CAAP 净化后，模型的注意力分布在很大程度上重新回到目标边缘区域，从可视化角度支持了方法的有效性。

CAAP 在 CW、DDN 与 PGD 攻击下的效果尤其明显，能够使模型重新关注目标的结构特征，并提升对抗鲁棒性。面对 FWA 与 TI-DIM 等更困难的攻击，虽然净化后的注意力分布比被攻击时更接近干净样本，但不同样本的注意力模式之间仍存在可见差异。

作者最后总结认为：通过 FGSM 对抗样本训练的模型可能过度依赖局部高显著性特征，因此容易受到针对关键区域的对抗扰动影响，出现错误分类。相比之下，CAAP 能在推理阶段将注意力重新引导至目标整体结构，从而增强未知攻击下的鲁棒性。

## 5. 结论

本文通过对比发现，相比差异较大的类别，**相似类别**对难分类类别的识别性能影响更为显著。为此，作者提出类别感知策略，将其与基于 FGSM 的对抗训练和对抗净化相结合，形成 CAAP 方法。大量实验表明，该方法能够在保持较高干净样本准确率的同时，对多种攻击取得较好的防御效果，并在多数比较中优于已有方法。

不过，注意力可视化也表明，对于 FWA、TI-DIM 等更具挑战性的攻击，CAAP 仍有改进空间。未来研究计划探索更有效的对抗样本生成策略，增强模型鲁棒性，并将不确定性估计引入净化过程，以提高对抗扰动的识别与缓解能力，构建更加鲁棒且具有普适性的防御系统。

## 数据可用性、利益冲突与致谢

- **数据可用性**：数据可以应要求提供（*Data will be made available on request*）。
- **利益冲突声明**：作者声明，不存在可能对论文所报告研究产生影响的已知竞争性财务利益或个人关系。
- **致谢**：研究部分得到中国国家自然科学基金项目 62221005、62276038，以及国家重点实验室稳定支持基金项目 JBS252800290 的支持。

## 参考文献

以下按学术文献惯例保留作者姓名、英文题名、期刊／会议名、年份、卷期及页码的原始书目信息，以方便精确检索；不对论文题名作意译替换。编号与正文一致。

[1] Nour Alhussien, Ahmed Aleroud, Abdallah Melhem, and SY Khamaiseh. Constraining adversarial attacks on network intrusion detection systems: transferability and defense analysis. IEEE Transactions on Network and Service Management, 21(3): 2751–2772, 2024.

[2] Anshu Singh, Maheshwari Prasad Singh, and Amit Kumar Singh. Adversarially enhanced learning (ael): Robust lightweight deep learn- ing approach for radiology image classification against adversarial attacks. Image and Vision Computing, 154:105405, 2025.

[3] Xiangyin Kong, Xiaoyu Jiang, Zhihuan Song, and Zhiqiang Ge. Data id extraction networks for unsupervised class-and classifier-free detection of adversarial examples. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2025.

[4] Christian Szegedy, Wojciech Zaremba, Ilya Sutskever, Joan Bruna, Dumitru Erhan, Ian Goodfellow, and Rob Fergus. Intriguing prop- erties of neural networks. In Proceedings of the 2nd International Conference on Learning Representations, 2014.

[5] Shang-Tse Chen, Cory Cornelius, Jason Martin, and Duen Horng Chau. Shapeshifter: Robust physical adversarial attack on faster r- cnn object detector. In Proceedings of the Joint European Conference on Machine Learning and Knowledge Discovery in Databases, pages 52–68, 2018.

[6] Hokuto Hirano, Akinori Minagi, and Kazuhiro Takemoto. Universal adversarial attacks on deep neural networks for medical image classi- fication. BMC Medical Imaging, 21(1):9, 2021.

[7] Sunita Kumari, Riteshkumar Jayprakash Yadav, and Surbhi Namasu- dra. Intelligent deception techniques against adversarial attack on the industrial system. International Journal of Intelligent Systems, 36(5): 2412–2437, 2021.

[8] Cihang Xie, Jianyu Wang, Zhishuai Zhang, Zhou Ren, and Alan Yuille. Mitigating adversarial effects through randomization. In Proceedings of the International Conference on Learning Represen- tations, 2018.

[9] Christopher Finlay and Adam M Oberman. Scaleable input gradient regularization for adversarial robustness. Machine Learning with Applications, 3:100017, 2021.

[10] Xiang Yuan, Shaojie Han, Wen Huang, et al. A simple framework to enhance the adversarial robustness of deep learning-based intrusion detection system. Computers & Security, 137:103644, 2024.

[11] Yang Zhang, Jinbang Hong, Qing Bai, et al. Enhancing adversarial transferability with local transformation. Complex & Intelligent Systems, 11(1):4, 2025.

[12] Bingxu Mu, Zhenxing Niu, Le Wang, et al. Progressive backdoor erasing via connecting backdoor and adversarial attacks. In Proceed- ings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 20495–20503, 2023.

[13] Shen Wang and Yuxin Gong. Adversarial example detection based on saliency map features. Applied Intelligence, 52(6):6262–6275, 2022.

[14] Aleksander Madry, Aleksandar Makelov, Ludwig Schmidt, Dimitris Tsipras, and Adrian Vladu. Towards deep learning models resistant to adversarial attacks. In Proceedings of the International Conference on Learning Representations, 2018.

[15] Ian J. Goodfellow, Jonathon Shlens, and Christian Szegedy. Ex- plaining and harnessing adversarial examples. In Proceedings of the International Conference on Learning Representations, 2015.

[16] Yimeng Zhang, Xin Chen, Jinghan Jia, et al. Defensive unlearning with adversarial training for robust concept erasure in diffusion mod- els. Advances in Neural Information Processing Systems, 37:36748– 36776, 2024.

[17] Yu Wang, Dong Zou, Jing Yi, et al. Improving adversarial robustness requires revisiting misclassified examples. In Proceedings of the International Conference on Learning Representations, 2019.

[18] Florian Tramèr, Alexey Kurakin, Nicolas Papernot, et al. En- semble adversarial training: Attacks and defenses. arXiv preprint arXiv:1705.07204, 2017.

[19] Susmit Jha, Uyeong Jang, Somesh Jha, and Brian Jalaian. Detecting adversarial examples using data manifolds. In MILCOM 2018-2018 IEEE Military Communications Conference (MILCOM), pages 547– 552. IEEE, 2018.

[20] Xianxu Hou, Jingxin Liu, Bolei Xu, Xiaolong Wang, Bozhi Liu, and Guoping Qiu. Class-aware domain adaptation for improving adversarial robustness. Image and Vision Computing, 99:103926, 2020.

[21] Hongxin Zhi, Hongtao Yu, Shaomei Li, Xiuming Zhao, and Yiteng Wu. Towards fair class-wise robustness: class optimal distribution adversarial training. Complex & Intelligent Systems, 11(9):403, 2025.

[22] Nicolas Papernot, Patrick McDaniel, Somesh Jha, Matthew Fredrik- son, Z Berkay Celik, and Ananthram Swami. The limitations of deep learning in adversarial settings. In Proceedings of the 2016 IEEE European Symposium on Security and Privacy, pages 372–387, 2016.

[23] Shumeet Baluja and Ian Fischer. Learning to attack: Adversarial transformation networks. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 32, 2018.

[24] Xiang Chen, Xiaosen Gao, Jie Zhao, Haotao Hu, Sen Zhao, Yang Song, Junbo Zhu, and Jianbo Yin. Advdiffuser: Natural adversar- ial example synthesis with diffusion models. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 4562–4572. IEEE, 2023.

[25] Nicholas Carlini and David Wagner. Towards evaluating the robust- ness of neural networks. In Proceedings of the 2017 IEEE Symposium on Security and Privacy, pages 39–57, 2017.

[26] Kaidi Wu, Aojun Wang, and Yizhou Yu. Stronger and faster wasserstein adversarial attacks. In Proceedings of the International Conference on Machine Learning, pages 10377–10387, 2020.

[27] Jérôme Rony, Luiz G Hafemann, Luiz S Oliveira, Sébastien Pierre, and Eric Granger. Decoupling direction and norm for efficient gradient-based l2 adversarial attacks and defenses. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recogni- tion, pages 4322–4330, 2019.

[28] Chaowei Xiao, Jun-Yan Zhu, Bo Li, Warren He, Mingyan Liu, and Dawn Song. Spatially transformed adversarial examples. In Proceed- ings of the International Conference on Learning Representations, 2018.

[29] Cihang Xie, Zhishuai Zhang, Yuyin Zhou, et al. Improving transfer- ability of adversarial examples with input diversity. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recogni- tion, pages 2730–2739, 2019.

[30] Yinpeng Dong, Tianyu Pang, Hang Su, et al. Evading defenses to transferable adversarial examples by translation-invariant attacks. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 4312–4321, 2019.

[31] Yinpeng Dong, Zhijie Deng, Tianyu Pang, Jun Zhu, and Hang Su. Adversarial distributional training for robust deep learning. Advances in Neural Information Processing Systems, 33:8270–8283, 2020.

[32] Wei-An Lin, Chun Pui Lau, Alexander Levine, Rama Chellappa, and Soheil Feizi. Dual manifold adversarial robustness: Defense against lp and non-lp adversarial attacks. Advances in Neural Information Processing Systems, 33:3487–3498, 2020.

[33] David Stutz, Matthias Hein, and Bernt Schiele. Confidence-calibrated adversarial training: Generalizing to unseen attacks. In International Conference on Machine Learning, pages 9155–9166. PMLR, 2020.

[34] Yuxuan Zhang, Xiaoyang Chen, Jiawei Jia, et al. Defensive unlearning with adversarial training for robust concept erasure in diffusion mod- els. Advances in Neural Information Processing Systems, 37:36748– 36776, 2024.

[35] Yanan Bai, Xiaolei Zhang, and Xin Li. Diffusion-based adversarial purification for speaker verification. IEEE Signal Processing Letters, 31:2300–2304, 2024.

[36] Guang Lin, Zerui Tao, Jianhai Zhang, Toshihisa Tanaka, and Qibin Zhao. Adversarial guided diffusion models for adversarial purifica- tion. Neural Networks, 191:107705, 2025.

[37] Yassine Bakhti, Souhila A. Fezza, Wassim Hamidouche, et al. DDSA: A defense against adversarial attacks using deep denoising sparse autoencoder. IEEE Access, 7:160397–160407, 2019.

[38] Changhao Shi, Chester Holtz, and Gal Mishne. Online adversarial purification based on self-supervised learning. In Proceedings of the International Conference on Learning Representations, 2021.

[39] Weili Nie, Brandon Guo, Yujia Huang, Chaowei Xiao, Arash Vahdat, and Animashree Anandkumar. Diffusion models for adversarial purification. In Proceedings of the International Conference on Machine Learning, pages 16805–16827, 2022.

[40] Alex Krizhevsky and Geoffrey Hinton. Learning multiple layers of features from tiny images, 2009. Technical Report, University of Toronto.

[41] Yuval Netzer, Tao Wang, Adam Coates, Alessandro Bissacco, Bo Wu, and Andrew Y Ng. Reading digits in natural images with unsuper- vised feature learning. In Proceedings of the NIPS workshop on deep learning and unsupervised feature learning, volume 2011, page 4, 2011.

[42] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 770– 778, 2016.

[43] Karen Simonyan and Andrew Zisserman. Very deep convolu- tional networks for large-scale image recognition. arXiv preprint arXiv:1409.1556, 2014.

[44] Sergey Zagoruyko and Nikos Komodakis. Wide residual networks. In Proceedings of the British Machine Vision Conference, 2016.

[45] Liang Tang and Li Zhang. Robust overfitting does matter: Test- time adversarial purification with FGSM. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 24347–24356, 2024.

[46] Francesco Croce and Matthias Hein. Reliable evaluation of adversar- ial robustness with an ensemble of diverse parameter-free attacks. In Proceedings of the International Conference on Machine Learning, pages 2206–2216, 2020.

[47] Ramprasaath R Selvaraju, Michael Cogswell, Abhishek Das, Ramakr- ishna Vedantam, Devi Parikh, and Dhruv Batra. Grad-cam: Visual explanations from deep networks via gradient-based localization. In Proceedings of the IEEE international conference on computer vision, pages 618–626, 2017. 

---

### 原稿核对说明

原始 PDF 的完整页面图像见 [`assets/01`](assets/01) 中的 `原稿-01.jpg` 至 `原稿-12.jpg`。如需核验复杂公式的括号位置、图表中数字或预印本文字不一致之处，应优先参照原稿页面，而非自行修补文本。此处的中文注释与原文结论保持区分。
