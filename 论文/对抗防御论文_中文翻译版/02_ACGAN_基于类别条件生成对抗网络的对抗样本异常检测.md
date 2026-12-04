# 基于类别条件生成对抗网络的对抗样本异常检测

> **原题**：*Anomaly Detection of Adversarial Examples Using Class-Conditional Generative Adversarial Networks*  
> **作者**：Hang Wang、David J. Miller、George Kesidis（美国宾夕法尼亚州立大学）  
> **期刊**：*Computers & Security*，124（2023），102956；DOI：`10.1016/j.cose.2022.102956`。  
> **原稿范围**：17 页；包括正文、公式、图表、附录 A—D、参考文献。  
> **说明**：数学变量、实验数据和英文参考文献按原文保留；中文叙述按章节结构对照译述，不添加原文未证明的结论。

## 摘要

研究已经表明，深度神经网络（Deep Neural Networks，DNNs）容易受到**测试时规避攻击**（Test-Time Evasion attacks，TTEs，也称对抗样本攻击）的影响。这类攻击只需对输入进行微小修改，就可能改变 DNN 的分类决策。本文提出一种基于**类别条件生成对抗网络**（class-conditional GAN）的 DNN 分类器无监督攻击检测方法。作者使用**辅助分类器生成对抗网络**（Auxiliary Classifier GAN，AC-GAN），对以预测类别标签为条件的干净数据分布进行建模。给定一个测试样本及其预测类别，可利用 AC-GAN 的生成器和判别器计算三种检测统计量。多个图像分类数据集与多种 TTE 攻击上的实验显示，所提出的方法优于已有检测方法。论文还研究利用 DNN 不同层的输入特征或内部特征进行异常检测的有效性，发现越接近 DNN 输出层的特征，越难用于发现异常。最后，作者将该方法推广至更一般的**分布外检测**（Out-of-Distribution，OOD）任务并进行实验。

**关键词**：对抗样本；测试时规避攻击；深度学习；异常检测；生成对抗网络；图像分类。

## 1. 引言

近年来，深度神经网络的脆弱性引起越来越多的关注。研究表明，对于一张待分类的测试图像，恶意攻击者能够施加微小且通常难以察觉的扰动，使网络改变原有分类决策 [Goodfellow et al., 2014b]。这种行为被称为**测试时规避攻击（TTE）**，相应输入也称为**对抗样本（AE）**。本文旨在设计针对这类攻击的防御机制，其意义不仅在于提高系统安全性，也在于普遍提升 DNN 决策的可靠性。

近年来，研究者提出了各种检测攻击或增强网络鲁棒性的方法，主要分为三类：①**鲁棒训练**，包括对抗训练与可认证训练；②**模型集成**；③**异常检测**。对抗训练通过生成带有真实类别标签的对抗样本，并将其纳入监督式分类器训练，提升模型针对特定攻击的鲁棒性，但同时可能降低干净数据上的准确率，即提高分类器偏差 [Tsipras et al., 2018]。可认证训练也可能面临类似的准确率代价。更重要的是，经过对抗训练的网络仍可能受到训练集中未包含的未知攻击影响，因此这种训练不一定从根本上解决问题。

模型集成方法训练多个子网络，并通过投票或融合其决策给出最终输出。但已有研究发现，在相同数据集上训练的模型之间，对抗样本具有较强的**迁移性**；尽管有研究努力提高子模型之间的多样性，攻击扰动幅度增大时，集成策略仍可能失效。

另有研究表明，DNN 可能过拟合训练集，从而对因对抗扰动偏离训练分布的样本作出不可靠预测。换言之，对抗样本在某种意义上是**偏离训练分布的输入**。这一观察反过来意味着：应当有可能通过异常检测识别并拒绝对抗输入。本文因此不试图保证对每个输入都强行作出鲁棒分类，而重点判断给定输入是否异常。识别异常后，系统可以输出“无法确定”，也可以针对这些样本启动更鲁棒但可能代价更高的决策程序。

异常检测可分为**监督式**与**无监督式**两类。监督检测把攻击样本视为已知训练数据，并学习区分正常样本与对抗样本的判别模型（例如逻辑回归）。但由于对抗样本的生成方法很多，根据若干已知攻击训练的检测器未必能泛化到训练阶段未见过的攻击。

本文关注更具挑战性且更贴近实际的**无监督异常检测**。已有研究认为，对抗样本的分布不同于干净样本分布，因此可以仅使用干净训练数据学习正常分布，再借助统计假设检验发现偏离正常分布的输入。此前方法使用核密度估计（KDE）、多元高斯分布或高斯混合模型（GMM）刻画 DNN 倒数第二层乃至多个内部层的类别条件特征分布。例如，Miller 等人使用多个内部层的 GMM，并提出 KL 检测统计量，评价 DNN 输出的类别后验与由内部激活正常模型得到的类别后验之间的偏离。该方法在扰动较小、攻击置信度较低的情况下表现良好，但对更大扰动、高置信度攻击的表现尚不明确。

对无监督异常检测来说，关键问题之一是**选择哪一层 DNN 激活作为检测特征**。输入层或接近输入层的低层特征维度往往很高，使用 GMM 或 KDE 建模较为困难。靠近输出层的高层特征更容易建模，但这些特征在给定网络预测类别后，可能表现出更弱的异常性。本文将通过实验比较不同网络层。

作者提出利用**类别条件 GAN**估计低层特征或输入图像本身在指定类别条件下的干净分布。在传统 GAN 中，生成器学习生成符合训练分布的图像，判别器学习区分真实图像与生成的伪造图像。可以将生成图像直观地理解为一类“替代性异常输入”，而判别器正是在学习辨别真实与伪造图像。因此，GAN 很自然地适合对测试时对抗输入进行异常检测。论文使用判别器输出与生成器重建误差作为检测统计量：判别器对“来自正常训练分布”的概率评估越小，样本越可能异常；生成器能够达到的最小重建误差越大，也意味着输入越可能偏离正常分布。

在类别条件模型下，一个**正常且与预测类别一致**的输入，通常具有较高的判别器真实概率与较小的条件重建误差；而一个被攻击后错误判为目标类别的样本，往往不能很好地由该目标类别的正常样本分布解释，因此其条件判别概率较低，重建误差较大。该性质构成了本文方法的基础。

本文主要贡献包括：（1）提出基于 AC-GAN 的类别条件 TTE 异常检测模型；（2）比较 DNN 不同网络层的特征，发现靠近输出层的特征不利于检测；（3）利用 GAN 类别条件统计量，对被检测为对抗样本的输入进一步提出替代类别预测，实现一定程度的分类纠正；（4）将 AC-GAN 用于更一般的 OOD 检测。

## 2. 相关工作

### 2.1 测试时规避攻击：对抗样本

在图像领域，TTE 攻击者希望对原本分类正确的输入图像 $x$ 添加扰动 $\delta$，得到 $\hat x=x+\delta$，使得：从人眼观察，$\hat x$ 仍应属于与 $x$ 相同的类别，看不出明显篡改；但分类器 $\hat c(\cdot)$ 已经改变其预测，即 $\hat c(\hat x)\ne\hat c(x)$。其中威胁尤大的情况是**定向攻击**，攻击者不仅要求分类错误，还指定了网络必须输出的目标类别。

按照攻击者对系统了解程度，可以区分白盒、黑盒及灰盒攻击。**白盒攻击**假设攻击者完全了解分类器及其防御机制；**黑盒攻击**假设攻击者不了解内部结构，但可以通过查询分类器收集信息；本文主要采用二者之间的**灰盒场景**，即攻击者完全了解分类器，却不知道其配套防御机制。此外，论文也单独进行白盒攻击评估。

论文主要采用两种定向 TTE 攻击：快速梯度符号法（FGSM）和 Carlini–Wagner（CW）攻击。对于 FGSM，扰动计算为：

$$\boxed{\delta=-\varepsilon\cdot\operatorname{sign}\big(\nabla_x J(x,t)\big)}\tag{1}$$

其中，$\varepsilon$ 为扰动幅度，$t$ 为攻击目标类别，$J(x,y)$ 是给定输入与标签时的损失函数，$\operatorname{sign}$ 对梯度逐元素取正负号。这里负号对应**定向** FGSM 攻击，常用交叉熵损失。

CW 攻击可以表述为以下优化问题：

$$\boxed{\mathop{\arg\min}_{\delta}\Big[\lVert\delta\rVert_p+c\,f(x+\delta)\Big]}\tag{2}$$

其中，$f(x')=\max\big(\max_{i\ne t}Z(x')_i-Z(x')_t,-\kappa\big)$；$x$ 是来自攻击源类别且本来分类正确的干净样本；$t$ 为攻击目标类别；$Z(x')_i$ 为进入 Softmax 之前的第 $i$ 类 logit；$\kappa>0$ 控制攻击的置信度；$\lVert\delta\rVert_p$ 衡量扰动大小；$c>0$ 控制扰动代价。论文实验中的 CW 攻击采用 $L_2$（欧氏）范数。

### 2.2 对抗样本异常检测

#### 2.2.1 监督式检测

监督式检测假定已掌握某些攻击方法，将由这些已知攻击生成的图像作为负样本，训练一个判别“受到攻击／未受到攻击”的二分类器，并在推理时使用它区分干净图像与对抗图像。Li 与 Li 从 DNN 不同层提取特征，构建多阶段分类器，各阶段基于某个内部层特征实施检测，只要一个阶段判为攻击就触发报警。Metzen 等人同样在多个隐藏层上构建监督检测器，并动态引入对抗训练以增强检测性能。Lu 等人基于量化后的内部层特征训练支持向量机（SVM）。Ma 等人利用测试样本的 $K$ 近邻估计局部内在维度（LID），并以此训练检测器。

Cohen 等人利用影响函数找出测试样本所在预测类别中与其“最相关”和“最不相关”的训练样本，将它们与测试样本之间的距离及相应排名作为检测特征，输入逻辑回归分类器。Abusnaina 等人基于同时包含干净样本与对抗样本的参考集，构建测试样本的 $K$ 近邻图，再利用图神经网络进行检测。Tian 等人在加权平均小波变换域构建双分类器：对于正常输入，使辅助分类器模仿原 DNN 的输出；对于对抗输入，则让二者输出发生偏离。

这些监督方法在已知攻击下通常有效，但面对训练中未出现的未知攻击时，泛化能力可能不足。

#### 2.2.2 无监督式检测

Roth 等人在输入图像中加入高斯噪声形式的模糊处理，以 DNN 的 logit 变化构造检测统计量，并使用 Z-score 考虑类别混淆。Hu 等人采用两个统计量描述异常：①输入加入高斯噪声后类别后验概率的变化；②将测试图像进一步扰动至发生误分类所需的优化步数。对于低置信度攻击，由于样本容易跨越决策边界，第二个统计量可能尤其有效。

另一类方法建模内部层特征的类别条件分布。Bendale 与 Boult 利用测试样本内部层特征到相应正常类别均值向量的距离；Feinman 等人以 KDE 建模倒数第二层的干净类别条件分布，并引入贝叶斯不确定性量度；Lee 等人用多元高斯模型表示类别条件正常分布，以马氏距离进行检测；Miller 等人则利用表示能力更强的 GMM、结合多个内部层特征，并以 KL 统计量衡量网络输出后验与内部层正常建模后验之间的偏离。

与需要显式选定密度函数族（如高斯混合）的方法不同，本文提出以 GAN 表示**以网络决策类别为条件的正常数据分布**。由于 GAN 无须预先指定具体的概率密度族，在该意义下可视为对数据分布提供一种近似非参数的建模方式。

### 2.3 GAN 基础

传统 GAN 由生成器 $G$ 和判别器 $D$ 组成。生成器把随机向量 $z$（原文一般设为服从均匀分布）映射为合成图像 $x_g=G(z)$；判别器以图像 $x$ 为输入，其输出 $D(x)$ 表示 $x$ 来自真实训练数据分布 $p_{\mathrm{data}}$ 的概率。生成器与判别器通过下式联合优化：

$$\boxed{\min_G\max_D\left[\mathbb E_{x\sim p_{\mathrm{data}}}\log D(x)+\mathbb E_{z\sim p_w}\log\big(1-D(G(z))\big)\right]}$$

其中，$p_{\mathrm{data}}$ 表示训练数据的经验分布，$p_w$ 通常取均匀分布。实践中，生成器与判别器一般均以深度神经网络实现。这种极小—极大优化在数值求解上可能较为复杂。

### 2.4 基于 GAN 的异常检测

对于来自分布外的输入 $x\not\sim p_{\mathrm{data}}$，理想的判别器应赋予它较小的“真实”概率。因此，已有研究使用 GAN 进行异常检测。通常使用两个统计量：**生成器统计量** $S_g$ 与**判别器统计量** $S_d$：

$$\boxed{S_g=\min_z\lVert x-G(z)\rVert_2^2,\qquad S_d=D(x)}\tag{3}$$

判别器统计量越小，样本越可能是异常值；生成器统计量也称**重建损失**，即寻找潜在输入 $z$，使 $G(z)$ 尽可能重建测试样本 $x$。异常输入通常导致较大的最小重建误差。

在此基础上，f-AnoGAN 使用 Wasserstein 损失改善 GAN 训练，并采用编码器—解码器结构，使生成器能够通过一次前向传播估计重建误差。OpenGAN 是监督方法：训练时提供部分开放集或分布外样本，在更新判别器时将干净图像视为正样本，将生成图像和分布外样本视为负样本。DRAEM 则包含重建网络和判别网络，两者采用编码器—解码器结构；前者从加入 Perlin 纹理噪声的图像恢复正常图像，后者根据噪声图像与重建图像产生逐像素异常图，再通过局部平均池化与全局最大池化形成异常分数。

虽然 GAN 在医学图像等领域的异常检测中已有成功应用，但作者的实验发现，已有非类别条件 GAN 检测器在 TTE 攻击检测上效果并不理想：细微扰动可能不足以明显改变判别器输出，也可能不足以提高生成器的重建误差。为进一步利用 GAN，作者提出**类别条件检测**，认为与要求单一 GAN 同时刻画所有类别的混合分布相比，学习“给定预测类别”的正常分布可能更容易。实验验证了这一假设：类别条件 GAN 优于此前的 GAN 异常检测方案，并在 TTE 检测上取得较好的性能。

## 3. 测试时规避攻击（TTE）检测方法

已有多种类别条件 GAN，包括 cGAN、AC-GAN、采用投影判别器的 cGAN、StyleGAN 和 ReGAN。本文选择 **AC-GAN** 作为类别条件 GAN 异常检测的基准模型。

### 3.1 AC-GAN 模型

在 AC-GAN 中，生成器以随机向量 $z$ 与类别标签 $c$ 为输入，生成合成图像 $x_g=G(z\mid c)$。判别器则对图像 $x$ 输出两种信息：一是 $D(x)$，表示输入来自真实数据分布 $p_{\mathrm{data}}$ 的概率；二是 $p_D(c\mid x)$，表示输入属于类别 $c$ 的后验概率，对所有类别均可计算。

AC-GAN 的训练目标包括**来源损失** $L_{\mathrm{source}}$ 与**类别损失** $L_{\mathrm{class}}$，其原文形式如下：

$$
\boxed{\begin{aligned}
L_{\mathrm{source}}={}&\mathbb E_{x\sim p_{\mathrm{data}}}\log D(x)\\
&+\mathbb E_{z\sim p_w,\,c'\sim\mathrm{Unif}\{1,\ldots,K\}}\log\big(1-D(G(z\mid c'))\big),\\
L_{\mathrm{class}}={}&\mathbb E_{x\sim p_{\mathrm{data}}}\log p_D(c\mid x)\\
&+\mathbb E_{z\sim p_w,\,c'\sim\mathrm{Unif}\{1,\ldots,K\}}\log p_D(c'\mid G(z\mid c')).
\end{aligned}}
$$

其中，$K$ 是类别总数，$L_{\mathrm{class}}$ 第一项的 $c$ 为真实样本 $x$ 的正确类别。判别器训练时最大化 $L_{\mathrm{source}}+L_{\mathrm{class}}$；生成器训练时最小化 $L_{\mathrm{source}}-L_{\mathrm{class}}$。详细训练机制见 Odena 等人的原始 AC-GAN 论文。

已有研究指出，AC-GAN 可能出现**梯度爆炸**和**模式坍塌（mode collapse）**，还可能倾向于生成容易被判别器分类的图像。当类别数量增加时，训练会更加困难，在学习早期尤其容易发生模式坍塌。作者发现，合理选择学习率与网络参数初始化方式可以避免梯度爆炸；但在 CIFAR-10 与 Tiny-ImageNet-200 等数据集上，模式坍塌仍然存在。这会损害依赖生成器的异常检测，但**即使发生模式坍塌，基于判别器的检测仍可能有效**。相关原因在第 4.4.1 节进一步讨论。

### 3.2 检测统计量与三种检测方法

![图 1｜AC-GAN 利用预测类别进行重建、判别与异常检测的流程](assets/02/图1-ACGAN检测流程.png)

*图 1　AC-GAN 对抗输入检测流程（原文图 1）。示例中原始类别为“6”的输入被攻击为“7”，在 DNN 预测标签条件下由生成器重建，并由判别器计算真实性与类别条件概率。*

给定测试图像 $x$ 与 DNN 预测类别 $\hat c(x)$，AC-GAN 可以提供三个检测统计量：

$$\boxed{S_R=D(x)}\tag{4}$$

$$\boxed{S_C=p_D(\hat c\mid x)}\tag{5}$$

$$\boxed{S_g=\min_z\lVert x-G(z\mid\hat c)\rVert_2^2}\tag{6}$$

其中，$S_R$ 和 $S_C$ 来自判别器输出，$S_g$ 是生成器以预测类别为条件的最小重建误差。可单独采用判别器、单独采用生成器，或融合全部统计量进行检测。论文提出了以下三种方法。

**（1）D-AD：基于判别器的异常检测。** 假设 $S_R$ 与 $S_C$ 所对应的概率可以进行独立组合，作者构造：

$$\boxed{S_d=\log D(x)+\log p_D(\hat c\mid x)}\tag{7}$$

第一项是**类别无关**的真实性得分，主要惩罚对真实数据分布偏离较大的输入；第二项是**类别条件**得分，主要惩罚“网络预测为 $\hat c$，但样本不符合该类别分布”的情形。当 $S_d$ 低于阈值时，判定为异常。本文将其记为 Discriminator-based Anomaly Detection（D-AD）。

**（2）G-AD：基于生成器的异常检测。** 仅使用 $S_g$，利用类别条件重建误差区分正常与异常输入。与目标类别分布不一致的图像通常无法被条件生成器良好重建，因此 $S_g$ 较大。

**（3）All-AD：融合全部统计量。** 构造 $S=[S_R,S_C,S_g]$，采用多元高斯分布对联合统计量建模，并基于该分布下的 $p$ 值判断异常。

上述方法均需设置检测阈值。通常可以仅利用干净数据，根据应用所能容忍的最大误报率无监督地确定阈值。作者在实验中对阈值进行网格搜索，得到 ROC 曲线，并使用**pAUC-0.2** 评价各方法：即假阳性率（False Positive Rate，FPR）小于 $0.2$ 的 ROC 局部曲线下面积。选择这一指标是因为实际系统更关注**低误报条件下的真实检测率**。

## 4. 实验

### 4.1 数据集

作者使用 MNIST、CIFAR-10 与 Tiny-ImageNet-200 三个图像分类数据集。MNIST 是 $28\times28$ 的手写数字灰度图像数据集，包含数字 0—9 共十类，每类 7000 张，训练集 60000 张，测试集 10000 张。CIFAR-10 包含十类共 60000 张 $32\times32$ 彩色图像，其中训练集 50000 张、测试集 10000 张。Tiny-ImageNet-200 是 ImageNet 的子集，包含 200 个类别，每类 500 张训练图像、25 张评估图像，图像统一调整为 $64\times64$。

尽管 DNN 在上述数据集上能达到较高分类准确率，原本正确分类的图像仍可能仅因微小扰动而被错误分入攻击目标类别。已有研究指出，MNIST 与 CIFAR-10 的安全特性存在差异：由于 MNIST 类内多样性较小，分类器往往对测试样本具有较高置信度，成功攻击所需扰动通常较大；相比之下，CIFAR-10 更复杂。因此，一种方法在 MNIST 上有效，并不能说明它在 CIFAR-10 上也有效。作者认为较大、分辨率较高的 Tiny-ImageNet-200 尚缺乏同等详细的安全性研究。

### 4.2 模型架构与攻击方法

分类器采用 ResNet-18 [He et al., 2016]，其测试准确率如下（原文表 1）：

| 数据集 | MNIST | CIFAR-10 | Tiny-ImageNet-200 |
|---|---:|---:|---:|
| ResNet-18 测试准确率 | 99.43% | 92.84% | 61.35% |

Tiny-ImageNet-200 上的准确率显著低于另外两个数据集，主要源于类别更多、单类训练样本更少。

作者选取 CW 与 FGSM 作为 TTE 攻击方法。FGSM 是计算代价较小的单步攻击，而 CW 属于优化式攻击；通常 FGSM 需要较大扰动才能成功攻击。对于定向 CW，设置 $\kappa=14$，通过网格搜索寻找可实现成功攻击的最小 $c$。低置信度成功攻击指：攻击目标类别的后验概率刚刚超过所有其他类别；高置信度成功攻击则要求目标类别后验概率超过 **90%**。FGSM 攻击在 CIFAR-10 与 Tiny-ImageNet-200 上设置 $\varepsilon=0.05$，MNIST 上设置 $\varepsilon=0.2$，只研究低置信度 FGSM 攻击。

将测试集中分类正确的图像作为干净集合 $X$，随机选择与真实类别不同的目标类别并施加攻击。成功攻击后的图像集合记为 $X'$。不同攻击方法根据其攻击成功标准筛选样本。每项检测实验从 $X$ 与 $X'$ 中各随机选取 500 张图像，形成异常检测测试集，用于评价各检测方法的表现。

MNIST 的 AC-GAN 判别器采用四个卷积层，生成器采用四个转置卷积层。对 CIFAR-10 与 Tiny-ImageNet-200，生成器和判别器均采用与 ResNet-18 相近的架构。网络细节见附录 B 与论文代码。

### 4.3 AC-GAN 训练

模型使用第 3.1 节的目标函数训练生成器和判别器。按照 Odena 等人的设置，采用小批量梯度下降：每一批从训练集中抽取真实样本，生成器根据随机向量和类别标签生成伪造样本；先优化判别器一步，再优化生成器一步，随后重新采样小批量并继续迭代，直到达到预设训练轮数。为了稳定训练，MNIST 与 CIFAR-10 的批大小为 256，Tiny-ImageNet-200 为 64。为了缓解模式坍塌，对真实／伪造标签采用**标签平滑**，用软标签代替硬标签 $\{0,1\}$。

原文表 2 的超参数如下：

| 配置项 | MNIST | CIFAR-10 | Tiny-ImageNet-200 |
|---|---:|---:|---:|
| 优化器 | Adam，$\alpha=0.0002,\beta_1=0.5,\beta_2=0.999$ | 同左 | 同左 |
| 学习率 | 0.001 | 0.0002 | 0.0001 |
| Epoch 数 | 60 | 90 | 100 |
| Batch size | 256 | 256 | 64 |
| 权重初始化 | 高斯 $\mathcal N(0,0.02^2)$ | 同左 | 同左 |
| 偏置初始化 | 0 | 0 | 0 |

### 4.4 异常检测性能

作者比较 D-AD、G-AD、All-AD 与各类基线，并额外考察 **D-AD-L1**：它使用第一个卷积层提取的特征，而标准 D-AD、G-AD、All-AD 都直接对输入图像建模。

比较方法包括基于类别条件正常分布的 KDE 检测器（KD）、马氏距离检测器（MD）、ADA，以及 GAN 异常检测器 f-AnoGAN、基于模糊变化的 ODDS、监督式 SID。需要指出，SID 使用已知攻击样本训练，因此作者为了公平比较，检测 CW 时让 SID 预先获知 FGSM 攻击，检测 FGSM 时则让 SID 预先获知 CW 低置信度攻击。

所有检测方法均以 pAUC-0.2 评价，其最大可能值为 $0.2$，数值越高检测性能越好。选择这一指标是为了重点评估低误报区域。原文表 3、表 4 报告了 MNIST、CIFAR-10、Tiny-ImageNet-200 的详细数值。

实验发现：不具有类别条件约束的 f-AnoGAN 在 MNIST 和 CIFAR-10 上均表现较差；基于模糊的 ODDS 也不理想。使用倒数第二层特征的 KD 与 MD 在 MNIST 上较好，但在 CIFAR-10、尤其 CW 攻击下表现较差。监督式 SID 对未知攻击有一定泛化能力，但不如本文的 D-AD。

使用多个隐藏层并用 GMM 建模正常分布的 ADA，在难度较高的 CIFAR-10 CW-HC 和 CW-LC 情况下优于上述基线。ADA 借助贝叶斯信息准则（BIC）确定高斯混合成分数；为改善高维数据下的模型阶数选择问题，作者在实现 ADA 时使用自动编码器压缩隐藏层特征（见附录 C）。但 ADA 必须选择一个概率密度函数族，这与本文的 GAN 建模不同。作者认为，本文部分性能优势可能来自 GMM 与真实干净数据分布之间的模型不匹配。

从表 3 可见，结合**预测类别条件**与 GAN 异常检测的模型普遍优于非条件 GAN 检测器与 ADA。最佳版本是同时使用判别器和生成器统计量的 All-AD，或仅使用判别器的 D-AD。生成器在 MNIST 上提供一定帮助，在 CIFAR-10 上却无益。原因之一在于计算 $S_g$ 必须针对每个测试样本执行多步梯度下降（MNIST 常需约 300 次迭代）来求解式 (6)，而计算 $S_R$、$S_C$ 仅需判别器一次前向传播。因此 D-AD 在性能与效率上均具有优势。表 4 显示 D-AD 在 Tiny-ImageNet-200 上也优于所比较的方法，虽然检测水平低于 MNIST/CIFAR-10；作者将其与分类器在 Tiny-ImageNet-200 上较低的基础准确率联系起来。

#### 4.4.1 梯度爆炸与模式坍塌

![图 2｜CIFAR-10 汽车类别的生成样本与模式坍塌现象](assets/02/图2-生成样本.png)

*图 2　利用 64 个随机向量生成“汽车”类别样本；同色轮廓标出的近似图像展示了模式坍塌（原文图 2）。*

![图 3｜干净样本、生成样本与 CW 攻击样本的判别器统计量直方图](assets/02/图3-判别器统计量.png)

*图 3　干净样本、生成样本及 CW 攻击样本的判别器统计量直方图（原文图 3）。*

已有研究指出 AC-GAN 会发生梯度爆炸和模式坍塌。作者使用表 2 所示较小学习率与合理的初始权重，并未观察到梯度爆炸，但 MNIST、CIFAR-10 和 Tiny-ImageNet-200 上存在不同程度的模式坍塌。图 2 展示了 CIFAR-10 上多个随机向量生成近乎相同图像的现象。

生成器异常检测需要准确重建一个正常测试样本。对于 MNIST，由于类内多样性低，重建相对容易；对 CIFAR-10，类内数据变化丰富，加之模式坍塌，使得生成器难以准确重建正常输入。下图进一步给出了重建结果。

![图 4｜MNIST 与 CIFAR-10 干净图像重建对比](assets/02/图4-图像重建.png)

*图 4　第一行为原始干净图像，第二行为由生成器得到的最小重建误差图像（原文图 4）。*

图 4 显示，MNIST 的干净图像可以较准确地重建，而 CIFAR-10 的重建误差较高。这与表 3 中 CIFAR-10 的 G-AD 较差结果一致，说明生成器检测很容易受到模式坍塌影响。

然而，即使发生模式坍塌，CIFAR-10 上的判别器检测仍然优秀。作者将 GAN 训练理解为：判别器学习区分干净图像与生成器产生的“替代攻击样本”。只要生成器仍能产生**足够多样**的伪造图像，判别器就可能学到真实与伪造之间的有效区别。图 3 的统计量直方图显示，生成图像的判别得分仍占据一定范围，而且与 TTE 攻击样本的得分范围存在重叠。因此，虽然不同随机输入有时生成相近图像，但生成结果仍具有足够多样性，可以帮助判别器区分干净样本与被攻击样本。

### 4.5 基于内部网络层特征的检测

已有研究通过对 DNN 内部层的特征分布进行建模以发现异常。本文指出，AC-GAN 同样可用于内部层的条件分布。考虑具有 $L$ 层的网络 $h$，对测试图像 $x$，网络的预测类别为 $\hat c=h_L(x)$；提取第 $k$ 层特征向量 $h_k(x)$ 并交由 AC-GAN 建模，然后把式 (4)—(6) 中的输入 $x=h_0(x)$ 替换为 $h_k(x)$，即可获得对应的异常检测统计量。

作者比较使用第 1、5、9、13、17 个卷积层输出特征构建的判别器检测器，分别记为 D-AD-L1、D-AD-L5、D-AD-L9、D-AD-L13 和 D-AD-L17。表 5 的结果显示，**越使用靠近输出端的网络层，检测性能越呈现单调下降趋势**。

![图 5｜不同内部层 DNN 特征的 PCA 可视化](assets/02/图5-不同层特征可视化.png)

*图 5　利用 PCA 对不同层条件 GAN 判别器的倒数第二层激活进行可视化（原文图 5）。蓝色圆点为干净“猫”，绿色方块为干净“狗”，橙色三角形为从“猫”攻击至“狗”的图像。*

为了理解该趋势，作者对干净与对抗样本的内部特征进行可视化。测试时，将图像或内部特征输入与相应网络层对应的 AC-GAN 判别器，提取判别器倒数第二层激活，再用 PCA 降维显示。对于从“猫”定向攻击至“狗”的 CIFAR-10 图像，输入层特征中干净“猫”与被攻击“猫”明显区别于干净“狗”；在第一卷积层，被攻击“猫”仍大体服从干净“猫”的分布，因此仍可与“狗”区分；但在第 11 个卷积层，被攻击样本落在干净“猫”与干净“狗”之间，仅依据这类低维表示，难以可靠判断其源类别。结合表 5 与图 5，作者得出结论：**网络输出端附近的特征对检测 TTE 攻击更不利**。

### 4.6 对抗补丁检测

对抗补丁是 TTE 攻击的一种特殊形式。攻击者学习一个通用补丁，将其放置到不同图像的某片像素区域，便可较高概率地诱使分类器将图像分入指定的目标类别。为了实现这种普适的错误分类，补丁通常需要较大的空间尺寸，因此更容易被人眼察觉，其隐蔽性通常不及普通小扰动攻击。

作者在 CIFAR-10 上实现了对抗补丁攻击，并用 AC-GAN 方法检测。先使用测试集中的 1000 张图像学习对抗补丁，再使用另外 5000 张测试图像测量**攻击成功率**（Attack Success Rate，ASR；即被攻击后错误分类为目标类别的比例）。将所有成功攻击图像及对应干净图像用于检测性能测试。所有实验把类别“4：deer（鹿）”设置为攻击目标，并分别考察不同补丁尺寸。

![图 6｜不同尺寸对抗补丁示例](assets/02/图6-对抗补丁.png)

*图 6　不同大小的对抗补丁实例（原文图 6）。*

原文表 6 显示，当补丁尺寸依次为 $10\times10$、$14\times14$、$17\times17$ 时，攻击成功率分别为 **0.263、0.586、0.823**，对应的 D-AD 检测 pAUC-0.2 分别为 **0.1902、0.1934、0.1981**。要使 ASR 超过 80%，补丁尺寸须达到 $17\times17$。这种较大、近似噪声图案的补丁不仅更容易被人感知，也更容易被检测器发现；其检测 pAUC 高于普通 TTE 攻击，$17\times17$ 情形接近理想检测水平。

### 4.7 纠正分类器预测

除了检测攻击，生成器与判别器提供的类别条件统计量还可以用于**纠正那些已被识别为对抗样本的输入的分类预测**。由于判别器刻画输入数据的类别条件分布，可以把与当前输入最相容、异常程度最低的类别作为替代预测。具体而言，对于被检测为对抗样本的输入 $x$，使用判别器类别后验的最大项：

$$\boxed{c_D=\arg\max_i p_D(i\mid x)}$$

作为修正后的类别决策。另一种策略是在最大后验类别选择时，直接排除原 DNN 对该对抗输入的预测类别 $\hat c(x)$。本节实验仅对**被 D-AD 成功检测到**的对抗样本做类别修正。表 7 同时报告了保留与排除 $\hat c$ 的结果；排除原预测类别通常会提高修正准确率。

类别修正既可以依据输入图像上的 GAN（D-AD）完成，也可以使用第一卷积层特征训练的 GAN（D-AD-L1）。作者还与 Defense-GAN（D-GAN）比较：Defense-GAN 首先用生成器重建测试输入，再把重建结果交给 DNN 分类器。实验显示 D-GAN 在 MNIST 上优于 D-AD，而 D-AD 在 CIFAR-10 上显著优于 D-GAN。原因在于 CIFAR-10 的模式坍塌和更高的图像多样性限制了生成器重建质量。

为验证更强的生成器是否能够改善类别修正，作者还引入基于 **pix2pix** 的图像到图像转换模型，并在表 7 中报告其表现。该方案在所比较方法中获得最好的类别修正性能，具体设计见附录 D。

### 4.8 白盒攻击

作者进一步在**白盒场景**下检验检测器。在这一场景中，攻击者完全了解分类器、AC-GAN 防御模型、统计量与阈值判定规则。实验针对表 3 中表现最好的判别器版本 D-AD，使用一种同时优化**欺骗分类器**与**逃避检测器**的联合目标：

$$\boxed{\arg\min_{\delta}\left[f(x+\delta)-\alpha\left(D(x+\delta)+p_D(t\mid x+\delta)\right)\right]}\tag{8}$$

其中 $\alpha>0$，第一项 $f(\cdot)$ 是标准 CW 攻击目标 [式 (2)] 的分类损失；第二项是判别器相关的检测规避目标。最小化第一项力图使分类器误判；最小化第二项则等效于提高判别器对“输入真实且符合攻击目标类别”的评分，从而绕过异常检测。作者指出，攻击者也可以改为最大化两项的对数之和。$\alpha$ 通过网格搜索选定，使得在扰动上界约束下，同时欺骗分类器和检测器的样本数量尽可能多；最终设置 $\alpha=5$。

作者从 CIFAR-10 中随机挑选 1000 张被 DNN 正确分类的测试图像，求解式 (8) 生成白盒对抗样本。由于式 (8) 没有显式正则项，作者使用**投影梯度下降（PGD）**在固定扰动上界条件下求解，并比较攻击成功率与**系统攻破率**。攻击成功意味着 DNN 将图像分入攻击者的目标类别；系统攻破意味着图像被错分为目标类别，且检测器没有报警。检测阈值选择为使误报率达到 **14%**，与相关研究保持一致。

![图 7｜白盒与灰盒攻击成功情况及所需优化迭代](assets/02/图7-白盒和灰盒攻击.png)

*图 7　不同扰动上界下的白盒与灰盒攻击成功情况及成功攻击所需平均优化迭代次数（原文图 7）。*

在灰盒条件下，系统攻破率始终接近零，支持了 D-AD 在此威胁模型下的有效性。而白盒条件下，由于 AC-GAN 判别器本身也是神经网络，攻击者能够通过梯度下降优化联合目标；若允许扰动无限增大，总能找到同时欺骗分类器与检测器的样本。不过，**同时攻破检测器与分类器所需扰动大于仅攻破分类器所需扰动**，并需要更多优化迭代。D-AD 检测本身仅需一次前向传播，而有效的白盒攻击往往要经过数百步优化。

### 4.9 计算复杂度

实验运行于 NVIDIA GeForce RTX 3090 GPU。原文表 8 报告了 GAN 训练耗时，以及使用生成器或判别器检测单张图像所需时间。

| 指标 | MNIST | CIFAR-10 | Tiny-ImageNet-200 |
|---|---:|---:|---:|
| GAN 训练耗时 | 4 分 35 秒 | 1 小时 25 分 57 秒 | 15 小时 13 分 2 秒 |
| 生成器检测单图耗时（GDT） | 2.96 秒 | 12.9 秒 | 未提供 |
| 判别器检测单图耗时（DDT） | $2\times10^{-5}$ 秒 | 0.002 秒 | 0.03 秒 |

Tiny-ImageNet-200 的 GAN 训练耗时较高，但与在该数据集上训练分类 DNN 的时间相近。相比之下，基于判别器的检测速度远快于需要反复优化的生成器重建检测。

## 5. 与通用异常检测／OOD 检测方法比较

### 5.1 通用异常检测方法

本文进一步与 CBLOF、DSEBM、DevNet、GANomaly、OpenGAN 和 DRAEM 等通用异常检测方法进行比较（原文表 9）。

**CBLOF** 是基于聚类的局部离群点检测方法，先从训练数据学习聚类，测试时根据样本所属簇的大小及其到簇的距离形成异常分数。作者采用 K-means，聚类数设为 10，与 CIFAR-10 的类别数相同。由于直接对原始图像聚类效果较差，先通过编码器—解码器学习降维嵌入特征，再进行聚类（详见附录 C）。然而这种方法仍难以可靠检测对抗样本，因为一个小扰动对抗图像可能仍处于其**攻击源类别**形成的簇附近；没有进行类别条件一致性检查时，较难发现异常。

**DSEBM** 学习深度结构能量模型，利用能量分数进行异常判别。表 9 表明，它对扰动较大的 FGSM 样本有效，但难以检测 CW 样本。

**DevNet** 使用少量可获得的异常样本进行监督训练，让异常样本具有较高异常分数。作者为保证比较公平，让 DevNet 在检测 CW 时用 1000 个 FGSM 样本训练，而检测 FGSM 时用 1000 个 CW 低置信度样本训练。实验发现 DevNet 对 CW 不敏感，因为 CW 往往以更小扰动达到成功攻击；但当训练中存在 CW 样本时，对更大扰动的 FGSM 检测可以取得很高 pAUC。

**GANomaly** 使用编码器—解码器—编码器（EDE）生成器结构，测试时比较编码特征与重建后再编码的特征之间的距离。它在 CW 与 FGSM 上均表现较差，说明这类潜在特征距离不一定对加入图像的微小扰动敏感。

**OpenGAN** 是监督方法，在训练时利用部分开放集样本（本文中即对抗样本）。更新判别器时，干净图像为正样本，生成图像及对抗图像为负样本。为公平比较，检测 CW 时让 OpenGAN 事先获知 FGSM，检测 FGSM 时让它获知 CW-LC。即使训练阶段接触过部分攻击样本，OpenGAN 的检测性能仍低于本文方法。

**DRAEM** 使用重建与判别两个编码器—解码器网络。重建网络从添加 Perlin 纹理噪声的输入重建正常图像，判别网络根据噪声图像与重建图像产生逐像素异常图，经局部平均池化和全局最大池化形成图像级异常分数。DRAEM 对较大扰动的 FGSM 攻击较有效，检测性能略高于本文方法；但对于仅需很小扰动即可改变 DNN 决策的 CW 攻击，性能明显较差。

作者将对抗样本的异常性归结为两个方面：**输入中添加了扰动噪声**，以及**输入分布与预测标签不一致**。例如，一张受到攻击、被分类器判为“猫”的图像，实际上仍服从“狗”的正常图像分布。多数通用异常检测方法仅刻画全部干净数据的总体分布；精心设计的小扰动对抗样本可能依旧服从源类别分布，因此不会被可靠地识别为分布外。本文的类别条件 GAN 方法通过式 (7) 的两个组成项同时评价这两类异常，即使攻击扰动较小（如 CW）也能取得较好的检测效果。

### 5.2 更一般的分布外检测

为了考察方法能否处理通用 OOD 检测，作者选用 Arrhythmia（心律失常）与 Wine（葡萄酒）多类别数据集，以及 CIFAR-10／CIFAR-100 跨数据集任务。在 Arrhythmia 中，将类别 3、4、5、7、8、9、14、15 合并为 OOD 类别，其余类别为分布内类别；在 Wine 中，类别 2 和 3 为分布内，类别 1 为 OOD；对于图像任务，CIFAR-10 为分布内数据集，CIFAR-100 的“花卉”超类（兰花、罂粟花、玫瑰、向日葵、郁金香）作为 OOD 数据。

实验首先在分布内类别上训练 DNN，再仅使用分布内训练集训练 AC-GAN，与 CBLOF、DevNet、GANomaly 等通用异常检测器比较。表 10 表明，D-AD 达到与 CBLOF、DevNet 相近的性能，并明显优于 GANomaly；但在通用 OOD 任务上并未表现出对所有方法的全面优势。作者认为，这并不意外：本文方法特别利用了 $p_D(\hat c\mid x)$。在 TTE 检测中，测试样本原本来自 AC-GAN 已建模的某个真实类别，但攻击使 DNN 预测另一个类别，因此 $p_D(\hat c\mid x)$ 应很低。通用 OOD 样本却**不来自已建模的任何类别**，因此不能保证同一类别条件概率仍具有同样强的辨别力。

各方法在 Arrhythmia 上的 AUC 和 pAUC 相对较低，但作者指出，在先前研究的一组检测方法中，该数据集已报告的最佳 AUC 仅为 0.6361，因此本实验得到的结果从同类任务的背景看仍相当不错。

## 6. 结论

本文提出一种基于 AC-GAN 的 TTE 攻击（对抗样本）异常检测方法。实验表明，该方法在 MNIST 与 CIFAR-10 两个经典基准数据集、低置信度与高置信度攻击下均取得很好的检测性能。其类别条件统计量还可用于**修正被检测为对抗样本的图像的类别预测**。实验还表明，相比靠近输出层的内部激活，靠近输入层的特征通常更适合检测高置信度和低置信度 TTE 攻击。本文同时讨论了基于生成器的检测和类别修正的局限；未来计划进一步改善生成器检测的性能。

## 作者声明与致谢

**利益冲突声明**：作者声明不存在可能影响本研究的已知财务利益冲突或个人关系。  
**作者贡献**：Hang Wang 负责软件、初稿撰写和方法设计；David J. Miller 与 George Kesidis 负责研究构思、经费、方法设计、指导、项目管理与审校。  
**致谢**：研究得到 AFOSR、ONR、NRC 项目资助以及 Cisco 捐赠的部分支持。

## 附录 A：不同攻击方法的示例图像

原文附录 A 的图 A.1 展示 MNIST（第一行）与 CIFAR-10（第二行）在干净输入、FGSM、CW 高置信度（CW-HC）和 CW 低置信度（CW-LC）攻击下的样本。

![附录 A｜不同攻击方法的样本示例（PDF 第 12 页）](assets/02/原稿-12.jpg)

*附录图 A.1　干净图像和几类攻击图像对照（原文图题为 Fig. A1 / Fig. A.8，源 PDF 图题编号与正文文字不完全一致）。*

## 附录 B：AC-GAN 网络架构

对于 MNIST，较简单的 AC-GAN 就能较好地表示数据分布。其判别器包含线性层和卷积层，每个卷积层后面依次接批归一化、ReLU 和丢弃率为 $0.5$ 的 Dropout；生成器包含线性层和反卷积（转置卷积）层，每个反卷积层后面接批归一化与 ReLU。原文附录图 B.1 给出了完整网络拓扑与内部张量尺寸。

对于 CIFAR-10 与 Tiny-ImageNet-200，上述简单架构不足以刻画复杂分布。判别器因此采用 ResNet-18 架构，并使用基于 ResNet 的转置卷积生成器，使生成器与判别器复杂度相匹配。CIFAR-10 生成器架构见图 B.2；对于 Tiny-ImageNet-200，在生成器末端额外添加一个转置卷积层，以生成 $64\times64$ 图像。图中 `ConvTrans` 表示转置卷积、`Conv` 表示卷积、`Linear` 表示线性层；`in/out` 分别为输入／输出通道数，`ks` 为卷积核尺寸，`s` 为步幅，`p` 为填充大小，`BS` 为批大小。

![附录 B｜MNIST、CIFAR-10 与 Tiny-ImageNet-200 的 AC-GAN 结构（PDF 第 13 页）](assets/02/原稿-13.jpg)

*附录图 B.1 与 B.2　原文网络结构图，保留原始全部层配置与张量尺寸供精确复现。*

## 附录 C：重新考察 ADA——基于自动编码器的降维

本附录说明本文在 ADA（以及 CBLOF）基线中使用的降维方法。ADA 对高维内部层特征建模时，BIC 模型阶数选择可能严重低估高斯混合的成分数量。为缓解这一问题，作者引入自动编码器对内部特征进行降维，并用该方法生成正文报告的 ADA 结果。

将原 DNN 视为两个子网络 $h_{\mathrm{pre}}$ 与 $h_{\mathrm{post}}$ 的串联。对输入 $x$，$z=h_{\mathrm{pre}}(x)$ 是内部层特征，完整网络输出为 $h_{\mathrm{post}}(z)$。自动编码器由编码器 $g_{\mathrm{enc}}$ 和解码器 $g_{\mathrm{dec}}$ 组成，尝试以 $g_{\mathrm{dec}}(g_{\mathrm{enc}}(z))$ 重建内部特征。训练目标为：

$$\boxed{\begin{aligned}
L_{\mathrm{auto}}={}&L_{\mathrm{ce}}\Big(h_{\mathrm{post}}(g_{\mathrm{dec}}(g_{\mathrm{enc}}(h_{\mathrm{pre}}(x)))),y\Big)\\
&+\lambda\Big\lVert h_{\mathrm{pre}}(x)-g_{\mathrm{dec}}(g_{\mathrm{enc}}(h_{\mathrm{pre}}(x)))\Big\rVert_2^2.
\end{aligned}}\tag{C.1}$$

其中，$L_{\mathrm{ce}}$ 是交叉熵损失，$x\sim p_{\mathrm{data}}$，$y$ 为真实类别标签。作者发现 ADA 的性能对 $\lambda$ 不敏感，因此所有数据集均设置 $\lambda=1$。训练自动编码器时固定原 DNN 分类器参数。训练后，编码器提供高维内部层特征的低维表示，再用这些降维特征实施 ADA 异常检测。

## 附录 D：基于 pix2pix 的鲁棒图像分类模型

本附录讨论一种利用**图像到图像转换**改进 Defense-GAN 的方法。Defense-GAN 在分类前，先通过优化寻找潜在向量 $z^*$，最小化生成图像 $G(z)$ 与输入 $x$ 的距离；然后将 $z^*$ 输入生成器，得到重建图像 $x^*=G(z^*)$，将其送入 DNN 分类器。由于 GAN 在干净数据上训练，生成器倾向于输出符合干净数据分布的图像，因此可能在去除攻击扰动的同时保留与分类有关的特征。

然而，传统 Defense-GAN 的重建需要多轮迭代优化才能得到较小的误差。作者改造 pix2pix，使其发挥近似自动编码器的作用：直接将输入图像 $x$ 送入生成器，得到 $x_r=G(x)$。判别器在给定输入 $x$ 时，判断重建图像 $x_r$ 为真实图像的条件概率 $D(x_r,x)$。作者指出，虽然变分自动编码器（VAE）也可以用于图像转换，但缺少对抗训练和用于惩罚偏离干净图像的判别器时，它可能只会忠实重建输入，并不能消除对抗扰动。

### D.1 模型学习

训练 pix2pix 需要图像对 $\{x_a,x_c\}$，其中 $x_c$ 是干净图像，$x_a$ 是其攻击图像。由于本研究假设攻击方法未知，不能事先基于真实攻击生成全部训练对，于是作者用干净图像的加噪版本模拟对抗输入：

$$\boxed{x_a=x_c+\nu}\tag{D.1}$$

其中，$\nu$ 是均匀分布随机噪声图像。作者发现 MNIST 与 CIFAR-10 的性能对噪声方差不敏感，因此只报告方差为 $0.05$ 的结果；更小的方差，甚至 $0$（此时 $x_a=x_c$），也能取得相近性能。

pix2pix 的训练目标为：

$$\boxed{\begin{aligned}
\min_G\max_D\Big\{&\mathbb E_{x_c+\nu,x_c}\big[\log D(x_c+\nu,x_c)\big]\\
&+\mathbb E_{x_c+\nu}\big[\log(1-D(x_c+\nu,G(x_c+\nu)))\big]\\
&+\lambda\mathbb E_{x_c+\nu,x_c}\big[\lVert x_c-G(x_c+\nu)\rVert_2^2\big]\Big\}.
\end{aligned}}\tag{D.2}$$

其中，$x_c\sim p_{\mathrm{data}}$ 与 $\nu\sim\mathrm{Uniform}$ 相互独立，$\lambda>0$。需要注意，此时判别器接收**两张图像**：参考图像 $x_c+\nu$ 与待判别图像（可以是干净训练图像 $x_c$，也可以是生成器输出 $G(x_c+\nu)$）。判别器输出给定参考图像时，待判别图像为真实图像的概率。

### D.2 测试推理

对于测试图像 $x$，使用已训练生成器 $G^*$ 得到 $x_r=G^*(x)$，再使用 $x_r$ 进行分类。由于生成器被训练为既输出符合干净数据分布、又尽可能接近输入的图像，作者期望重建结果保留分类所需的干净特征，同时过滤对抗输入中的扰动。原文附录图 D.1 直观比较了 Defense-GAN 与 pix2pix。

### D.3 重建误差

作者比较 Defense-GAN 与 pix2pix 的图像重建误差。附录图 D.2 显示，Defense-GAN 重建图像误差较大，必要的目标特征往往丢失，甚至很难从重建图像识别原始物体；pix2pix 的输出则更容易辨认。原文表 D.1 报告两种方法在 MNIST 和 CIFAR-10、不同 CW 攻击条件下的均方重建误差。pix2pix 在 MNIST 的 CW-HC／CW-LC 上分别取得 **0.0098／0.0086**，在 CIFAR-10 上分别取得 **0.00106／0.00095**，均低于 Defense-GAN 的 **0.0136／0.0131** 与 **0.0102／0.0098**。类别修正的结果见正文表 7，同样支持改进方法的优势。

![附录 D｜pix2pix 与 Defense-GAN 结构、重建质量对比（PDF 第 15 页）](assets/02/原稿-15.jpg)

*附录图 D.1、D.2　图像重建模型对比及攻击输入、Defense-GAN 重建、pix2pix 重建的视觉比较。*

## 全部实验数据表

> 此处集中列出正文表 3—7、9—10 以及附录表 D.1 的完整原始数值，确保能够在 Markdown 中直接检索，不需要仅依靠图片识别。数值未转换单位；pAUC-0.2 的理论最大值为 0.2。

### 表 3　MNIST／CIFAR-10 不同攻击下的 pAUC-0.2

| 方法 | MNIST CW-HC | MNIST CW-LC | MNIST FGSM | CIFAR-10 CW-HC | CIFAR-10 CW-LC | CIFAR-10 FGSM |
|---|---:|---:|---:|---:|---:|---:|
| f-AnoGAN | 0.0981 | 0.0995 | 0.0887 | 0.0576 | 0.0563 | 0.0566 |
| ODDS | 0.0618 | 0.0412 | 0.0537 | 0.0910 | 0.0568 | 0.0436 |
| G-AD | 0.1525 | 0.1517 | 0.1612 | 0.0181 | 0.0254 | 0.0203 |
| D-AD | 0.1915 | 0.1970 | 0.1862 | 0.1881 | 0.1899 | 0.1819 |
| All-AD | 0.1923 | 0.1964 | 0.1905 | 0.1798 | 0.1825 | 0.1618 |
| D-AD-L1 | 0.1897 | 0.1873 | 0.1824 | 0.1805 | 0.1787 | 0.1768 |

### 表 4　Tiny-ImageNet-200 上的 pAUC-0.2

| 方法 | CW-HC | CW-LC | FGSM |
|---|---:|---:|---:|
| f-AnoGAN | 0.0571 | 0.0523 | 0.0655 |
| KD | 0.0542 | 0.0567 | 0.1168 |
| MD | 0.0918 | 0.0864 | 0.1104 |
| ADA | 0.1312 | 0.1348 | 0.1385 |
| D-AD | 0.1532 | 0.1585 | 0.1496 |

### 表 5　CIFAR-10 不同卷积层上的检测性能（pAUC-0.2）

| 方法 | CW-HC | CW-LC |
|---|---:|---:|
| D-AD-L1 | 0.1805 | 0.1787 |
| D-AD-L5 | 0.1683 | 0.1290 |
| D-AD-L9 | 0.1171 | 0.1190 |
| D-AD-L13 | 0.0897 | 0.0857 |
| D-AD-L17 | 0.0539 | 0.0537 |

### 表 6　不同对抗补丁尺寸下的 ASR 与 D-AD 检测性能（pAUC-0.2）

| 指标 | 10×10 | 14×14 | 17×17 |
|---|---:|---:|---:|
| 攻击成功率 ASR | 0.263 | 0.586 | 0.823 |
| pAUC-0.2 | 0.1902 | 0.1934 | 0.1981 |

### 表 7　检测到的对抗样本的类别修正准确率

| 方法 | 是否排除 DNN 原预测 | MNIST CW-HC | MNIST CW-LC | CIFAR-10 CW-HC | CIFAR-10 CW-LC |
|---|---:|---:|---:|---:|---:|
| Defense-GAN | 否 | 0.9247 | 0.9273 | 0.2089 | 0.2079 |
| Defense-GAN | 是 | 0.9314 | 0.9291 | 0.3274 | 0.3782 |
| D-AD | 否 | 0.8951 | 0.8816 | 0.8266 | 0.8191 |
| D-AD | 是 | 0.8964 | 0.8819 | 0.8423 | 0.8316 |
| D-AD-L1 | 否 | 0.8295 | 0.8204 | 0.7643 | 0.7420 |
| D-AD-L1 | 是 | 0.8421 | 0.8395 | 0.7874 | 0.7535 |
| pix2pix | 否 | 0.9504 | 0.9668 | 0.8539 | 0.8566 |
| pix2pix | 是 | 0.9612 | 0.9671 | 0.8632 | 0.8788 |

### 表 9　CIFAR-10 上通用异常检测方法的 pAUC-0.2

| 方法 | CW-HC | CW-LC | FGSM |
|---|---:|---:|---:|
| CBLOF | 0.0587 | 0.0432 | 0.0820 |
| DSEBM | 0.0172 | 0.0145 | 0.1832 |
| DevNet | 0.0231 | 0.0315 | 0.1915 |
| GANomaly | 0.0215 | 0.0217 | 0.0532 |
| OpenGAN | 0.1434 | 0.1427 | 0.1723 |
| DRAEM | 0.1049 | 0.1010 | 0.1901 |
| D-AD | 0.1881 | 0.1899 | 0.1819 |

### 表 10　三种通用 OOD 数据集上的检测结果

| 方法 | Arrhythmia AUC | Arrhythmia pAUC | Wine AUC | Wine pAUC | CIFAR10-CIFAR100 AUC | CIFAR10-CIFAR100 pAUC |
|---|---:|---:|---:|---:|---:|---:|
| D-AD | 0.8070 | 0.0983 | 0.9725 | 0.1775 | 0.8664 | 0.1052 |
| CBLOF | 0.8071 | 0.0888 | 0.9581 | 0.1756 | 0.8325 | 0.0924 |
| DevNet | 0.7248 | 0.0851 | 0.9700 | 0.1850 | 0.8735 | 0.1119 |
| GANomaly | 0.6632 | 0.0591 | 0.9145 | 0.1308 | 0.7431 | 0.0640 |

### 附录表 D.1　Defense-GAN 与 pix2pix 的均方重建误差

| 方法 | MNIST CW-HC | MNIST CW-LC | CIFAR-10 CW-HC | CIFAR-10 CW-LC |
|---|---:|---:|---:|---:|
| Defense-GAN | 0.0136 | 0.0131 | 0.0102 | 0.0098 |
| pix2pix | 0.0098 | 0.0086 | 0.00106 | 0.00095 |


## 参考文献

为便于以题名、DOI、年份及作者进行准确检索，参考文献按照原文书目信息保留英文标题与出处；其余正文已译为中文。

Abusnaina, A., Wu, Y., Arora, S., Wang, Y., Wang, F., Yang, H., Mohaisen, D., 2021. Adversarial example detection using latent neighborhood graph. In: Proceedings of the IEEE/CVF International Conference on Computer Vision, pp. 7687–7696. Akcay, S., Atapour-Abarghouei, A., Breckon, T.P., 2018. GANomaly: semi-supervised anomaly detection via adversarial training. In: Asian Conference on Computer Vision. Springer, pp. 622–637. Athalye, A., Carlini, N., Wagner, D., 2018. Obfuscated gradients give a false sense of security: circumventing defenses to adversarial examples. In: International Conference on Machine Learning. PMLR, pp. 274–283. Bai, J., Chen, B., Li, Y., Wu, D., Guo, W., Xia, S.-t., Yang, E.-h., 2020. Targeted attack for deep hashing based retrieval. ECCV. Bendale, A., Boult, T., 2015. Towards open set deep networks. In: Proc. CVPR. Carlini, N., Wagner, D., 2017. Adversarial examples are not easily detected: bypassing ten detection methods. In: Proceedings of the 10th ACM Workshop on Artiﬁcial Intelligence and Security, pp. 3–14. Carlini, N., Wagner, D., 2017. Towards evaluating the robustness of neural networks. In: IEEE Symposium on Security and Privacy. IEEE, pp. 39–57. Carlini, N., Wagner, D., 2017. Towards evaluating the robustness of neural networks. In: Proc. IEEE Symposium on Security and Privacy. Cohen, G., Sapiro, G., Giryes, R., 2020. Detecting adversarial samples using inﬂuence functions and nearest neighbors. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 14453–14462. Cohen, J., Rosenfeld, E., Kolter, Z., 2019. Certiﬁed adversarial robustness via random- ized smoothing. In: Proc. ICML. Demontis, A., Melis, M., Pintor, M., Jagielski, M., Biggio, B., Oprea, A., Nita-Ro- taru, C., Roli, F., 2019. Why do adversarial attacks transfer? Explaining transfer- ability of evasion and poisoning attacks. In: 28th USENIX Security Symposium, pp. 321–338. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., Fei-Fei, L., 2009. ImageNet: a large-scale hierarchical image database. CVPR. Dia, O. A., Karaletsos, T., Hazirbas, C., Ferrer, C. C., Kabul, I. K., Meijer, E., Localized uncertainty attacks. arXiv preprint arXiv:2106.09222 Feinman, R., Curtin, R., Shintre, S., Gardner, A., 2017a. Detecting adversarial samples from artifacts. arXiv preprint arXiv:1703.00410v2 Feinman, R., Curtin, R. R., Shintre, S., Gardner, A. B., Detecting adversarial samples from artifacts. arXiv preprint arXiv:1703.00410 Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., Bengio, Y., 2014. Generative adversarial networks. In: Proc. Neu- ral Information Processing Systems (NIPS). Goodfellow, I. J., Shlens, J., Szegedy, C., Explaining and harnessing adversarial exam- ples. arXiv preprint arXiv:1412.6572 Grosse, K., Manoharan, P., Papernot, N., Backes, M., McDaniel, P., 2017a. On the (sta- tistical) detection of adversarial examples. CoRR. Grosse, K., Manoharan, P., Papernot, N., Backes, M., McDaniel, P., On the (statistical) detection of adversarial examples. arXiv preprint arXiv:1702.06280 Hansen, L.K., Salamon, P., 1990. Neural network ensembles. IEEE Trans. Pattern Anal. Mach. Intell. 12 (10), 993–1001. He, K., Zhang, X., Ren, S., Sun, J., 2016. Deep residual learning for image recogni- tion. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pp. 770–778. He, Z., Xu, X., Deng, S., 2003. Discovering cluster-based local outliers. Pattern Recog- nit. Lett. 24 (9–10), 1641–1650. Hendrycks, D., Gimpel, K., 2017. A baseline for detecting misclassiﬁed and out- -of-distribution examples in neural networks. In: Proc. ICLR. Hu, S., Yu, T., Guo, C., Chao, W.-L., Weinberger, K.Q., 2019. A new defense against adversarial images: turning a weakness into a strength. Adv. Neural Inf. Process. Syst. 32, 1635–1646. Ilyas, A., Santurkar, S., Tsipras, D., Engstrom, L., Tran, B., Madry, A., Adversarial ex- amples are not bugs, they are features. arXiv preprint arXiv:1905.02175 Isola, P., Zhu, J.-Y., Zhou, T., Efros, A.A., 2017. Image-to-image translation with con- ditional adversarial networks. In: Proceedings of the IEEE Conference on Com- puter Vision and Pattern Recognition, pp. 1125–1134. Kang, M., Shim, W., Cho, M., Park, J., 2021. Rebooting ACGAN: auxiliary classiﬁer GANs with stable training. Adv. Neural Inf. Process. Syst. 34, 23505–23518. Karras, T., Laine, S., Aittala, M., Hellsten, J., Lehtinen, J., Aila, T., 2020. Analyzing and improving the image quality of stylegan. In: Proceedings of the IEEE/CVF Con- ference on Computer Vision and Pattern Recognition, pp. 8110–8119. Keller, F., Muller, E., Bohm, K., 2012. HICS: high contrast subspaces for density-based outlier ranking. In: 2012 IEEE 28th International Conference on Data Engineer- ing. IEEE, pp. 1037–1048. Kingma, D., Welling, M.,. Auto-Encodeing Variational Bayes. arXiv preprint arXiv: 1312.6114 Kong, S., Ramanan, D., 2021. OpenGAN: open-set recognition via open data gener- ation. In: Proceedings of the IEEE/CVF International Conference on Computer Vision, pp. 813–822. Krizhevsky, A., 2009. Learning multiple layers of features from tiny images. http: //www.cs.toronto.edu/∼kriz/learning-features-2009-TR.pdf. LeCun, Y., Cortes, C., 2010. MNIST handwritten digit database. http://www.yann. lecun.com/exdb/mnist/. Lee, K., Lee, K., Lee, H., Shin, J., 2018. A simple uniﬁed framework for detecting out- -of-distribution samples and adversarial attacks. Adv. Neural Inf. Process. Syst. 31, 7167–7177. Li, B., Chen, C., Wang, W., Carin, L., 2019. Certiﬁed adversarial robustness with addi- tive noise. Adv. Neural Inf. Process. Syst. 32, 9464–9474. Li, X., Li, F., 2017. Adversarial examples detection in deep networks with convolu- tional ﬁlter statistics. In: Proc. ICCV. Li, Y., Wu, B., Feng, Y., Fan, Y., Jiang, Y., Li, Z., Xia, S.-T., 2022. Semi-supervised ro- bust training with generalized perturbed neighborhood. Pattern Recognit. 124, 108472. Liu, K.,. Train CIFAR10 with PyTorch. https://www.github.com/kuangliu/ pytorch-cifar. Lu, J., Issaranon, T., Forsyth, D., 2017. Safetynet: detecting and rejecting adversarial examples robustly. In: Proc. ICCV. Ma, X., Li, B., Wang, Y., Erfani, S. M., Wijewickrema, S., Schoenebeck, G., Song, D., Houle, M. E., Bailey, J., Characterizing adversarial subspaces using local intrinsic dimensionality. arXiv preprint arXiv:1801.02613 Madry, A., Makelov, A., Schmidt, L., Tsipras, D., Vladu, A., 2017. Towards deep learn- ing models resistant to adversarial attacks. arXiv preprint arXiv:1706.06083 Madry, A., Makelov, A., Schmidt, L., Tsipras, D., Vladu, A., June 2018. Towards deep learning models resistant to adversarial attacks. In: Proc. ICLR. Metzen, J., Genewein, T., Fischer, V., Bischoff, B., 2017. On detecting adversarial per- turbations. In: Proc. ICLR. Miller, D., Wang, Y., Kesidis, G., 2019. When not to classify: anomaly detection of attacks (ADA) on DNN classiﬁers at test time. Neural Comput. 31 (8), 1624–1670. Miller, D.J., Xiang, Z., Kesidis, G., 2020. Adversarial learning targeting deep neu- ral network classiﬁcation: a comprehensive review of defenses against attacks. Proc. IEEE 108 (3), 402–433. Mirza, M., Osindero, S., 2014. Conditional generative adversarial nets. arXiv preprint arXiv:1411.1784 Miyato, T., Koyama, M., cGANs with projection discriminator. arXiv preprint arXiv: 1802.05637 Müller, R., Kornblith, S., Hinton, G.E., 2019. When does label smoothing help? Adv. Neural Inf. Process. Syst. 32, 4694–4703. Nesti, F., Biondi, A., Buttazzo, G., 2021. Detecting adversarial examples by input transformations, defense perturbations, and voting. IEEE Trans. Neural Netw. Learn. Syst. 34, 1–13. Ngiam, J., Chen, Z., Koh, P.W., Ng, A.Y., 2011. Learning deep energy models. In: Pro- ceedings of the 28th International Conference on Machine Learning (ICML-11), pp. 1105–1112. Nguyen, A., Yosinski, J., Clune, J., 2015. Deep neural networks are easily fooled: high conﬁdence predictions for unrecognizable images. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pp. 427–436. Odena, A., Olah, C., Shlens, J., 2017. Conditional image synthesis with auxil- iary classiﬁer GANS. In: International Conference on Machine Learning. PMLR, pp. 2642–2651. Pang, G., Shen, C., van den Hengel, A., 2019. Deep anomaly detection with deviation networks. In: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining, pp. 353–362. Perlin, K., 1985. An image synthesizer. ACM SIGGRAPH Comput. Graph. 19 (3), 287–296. Radford, A., Metz, L., Chintala, S., Unsupervised representation learning with deep convolutional generative adversarial networks. arXiv preprint arXiv:1511.06434 Raghuram, J., Chandrasekaran, V., Jha, S., Banerjee, S., Detecting anomalous inputs to DNN classiﬁers by joint statistical testing at the layers. arXiv preprint arXiv: 2007.15147 Roth, K., Kilcher, Y., Hofmann, T., 2019. The odds are odd: a statistical test for de- tecting adversarial examples. In: International Conference on Machine Learning. PMLR, pp. 5498–5507. Samangouei, P., Kabkab, M., Chellappa, R., Defense-GAN: protecting classiﬁers against adversarial attacks using generative models. arXiv preprint arXiv:1805. 06605 Sathe, S., Aggarwal, C., 2016. Lodes: local density meets spectral outlier detection. In: Proceedings of the 2016 SIAM International Conference on Data Mining. SIAM, pp. 171–179. Schlegl, T., Seeböck, P., Waldstein, S.M., Langs, G., Schmidt-Erfurth, U., 2019. f-AnoGAN: fast unsupervised anomaly detection with generative adversarial networks. Med. Image Anal. 54, 30–44. Schlegl, T., Seeböck, P., Waldstein, S.M., Schmidt-Erfurth, U., Langs, G., 2017. Unsuper- vised anomaly detection with generative adversarial networks to guide marker discovery. In: International Conference on Information Processing in Medical Imaging. Springer, pp. 146–157. Schwarz, G., 1978. Estimating the dimension of a model. Ann. Stat. 6 (2), 461–464. Sun, J., Cao, Y., Chen, Q.A., Mao, Z.M., 2020. Towards robust {LiDAR-based} percep- tion in autonomous driving: general black-box adversarial sensor attack and countermeasures. In: 29th USENIX Security Symposium (USENIX Security 20), pp. 877–894. Tian, J., Zhou, J., Li, Y., Duan, J., 2021. Detecting adversarial examples from sensitivity inconsistency of spatial-transform domain. In: Proceedings of the AAAI Confer- ence on Artiﬁcial Intelligence. Tramer, F., 2021. Detecting adversarial examples is (nearly) as hard as classifying them. ICML 2021 Workshop on Adversarial Machine Learning. Tramèr, F., Kurakin, A., Papernot, N., Goodfellow, I., Boneh, D., McDaniel, P., Ensemble adversarial training: attacks and defenses. arXiv preprint arXiv:1705.07204 Tsipras, D., Santurkar, S., Engstrom, L., Turner, A., Madry, A., 2018. Robustness may be at odds with accuracy. arXiv preprint arXiv:1805.12152 Wang, H., Xiang, Z., Miller, D. J., Kesidis, G., 2022. AC-GAN-ADA for Detecting Adver- sarial Examples. https://www.github.com/wanghangpsu/acgan-ada. Xiang, Z., Miller, D.J., Kesidis, G., 2020. Detection of backdoors in trained classi- ﬁers without access to the training set. IEEE Trans. Neural Netw. Learn. Syst. 33, 1177–1191. Xiang, Z., Miller, D. J., Kesidis, G., Post-training detection of backdoor attacks for two-class and multi-attack scenarios. arXiv preprint arXiv:2201.08474 Yin, X., Kolouri, S., Rohde, G.K., 2019. GAT: generative adversarial training for adver- sarial example detection and robust classiﬁcation. In: International Conference on Learning Representations. Zavrtanik, V., Kristan, M., Skočaj, D., 2021. Draem-a discriminatively trained re- construction embedding for surface anomaly detection. In: Proceedings of the IEEE/CVF International Conference on Computer Vision, pp. 8330–8339. Zenati, H., Foo, C. S., Lecouat, B., Manek, G., Chandrasekhar, V. R., 2018. Eﬃcient GAN-based anomaly detection. arXiv preprint arXiv:1802.06222 Zhai, S., Cheng, Y., Lu, W., Zhang, Z., 2016. Deep structured energy based models for anomaly detection. In: International Conference on Machine Learning. PMLR, pp. 1100–1109. Zheng, Z., Hong, P., 2018. Robust detection of adversarial attacks by modeling the intrinsic properties of deep neural networks. In: Proceedings of the 32nd Inter- national Conference on Neural Information Processing Systems, pp. 7924–7933. Dr. Miller is a professor in the School of Electrical Engineering and Computer Sci- ence at The Pennsylvania State University.He received a B.S.E. from Princeton U. in 1987, an M.S.E. from U. of Pennsylvania in 1990, and a Ph.D. from the University of California, Santa Barbara (UCSB) in 1995, all in electrical engineering. He was also employed as a communications engineer by General Atronics Corp., Wyndmoor PA, from 1988 to 1990. Dr. Miller joined Penn State’s Electrical Engineering Department in 1995. Dr. Miller is an active researcher in the areas of machine learning, pattern recognition, neural networks, data compression, image processing and image-based pattern recognition, bioinformatics, data mining and intrusion detection for com- puter networks, source and channel coding, and statistical estimation. Dr. Miller re- ceived an NSF CAREER Award in 1996. He was Chair of the Machine Learning for Signal Processing Technical Committee, within the IEEE Signal Processing Society from 2007 to 2009. He was an Associate Editor for IEEE Transactions on Signal Pro- cessing from 2004 to 2007. He was General Chair for the 2001 IEEE Workshop on Neural Networks for Signal Processing, held in Falmouth, Mass. 

---

### 页面核验与符号约定

完整原稿 17 页的页面备份存放于 [`assets/02`](assets/02)（文件名 `原稿-01.jpg` 至 `原稿-17.jpg`）。公式与附录网络层图应以原稿核对；类别后验 $p_D(c\mid x)$、GAN 生成器 $G$、判别器 $D$、预测类别 $\hat c$、攻击目标 $t$、生成器重建统计量 $S_g$ 均沿用原文记号。
