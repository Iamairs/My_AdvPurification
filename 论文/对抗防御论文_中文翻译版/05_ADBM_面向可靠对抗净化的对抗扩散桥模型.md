# ADBM：面向可靠对抗净化的对抗扩散桥模型

> **原题**：*ADBM: Adversarial Diffusion Bridge Model for Reliable Adversarial Purification*  
> **发表信息**：ICLR 2025 正式录用论文；arXiv:2408.00315v4（2025-03-19）。  
> **作者**：Xiao Li	、Wenxuan Sun	、Huanran Chen、Qiongxiu Li、Yining Liu、Yingzhe He、Jie Shi、Xiaolin Hu。前两位作者同等贡献，通讯作者为 Xiaolin Hu。  
> **机构**：清华大学、北京大学、北京理工大学、奥尔堡大学、哈尔滨工业大学（威海）及华为。  
> **开源代码**：https://github.com/LixiaoTHU/ADBM  
> **材料范围**：根据上传的 23 页论文逐节制作中文版，包含正文、附录 A—G、参考文献、正文公式 (1)—(11)、附录公式 (12)—(42)，以及表 1—6 和表 A1—A10。所有原文 23 页均另存为 `assets/05/原稿-XX.jpg`，并把原文图 1、图 2 分别插入相关章节。

## 摘要

近期，基于扩散的净化方法 DiffPure 被认为是针对对抗样本的一种有效防御手段。然而，作者发现，直接将原本训练用于图像生成的预训练扩散模型用于对抗净化，并不是最优方案。这是因为去除恶意噪声的能力与恢复原始数据的质量之间存在内在权衡。此外，已有针对 DiffPure 的评估大多依赖较弱的自适应攻击，因而其可靠性值得怀疑。

针对上述问题，论文提出**对抗扩散桥模型**（Adversarial Diffusion Bridge Model，ADBM）。它通过直接构造一条由**加噪后的对抗数据分布**返回其对应**原始干净数据分布**的反向扩散桥，增强传统扩散模型的净化能力。理论分析和不同实验环境下的验证表明，ADBM 能提供更强的对抗净化效果与鲁棒性，并具有面向实际应用的潜力。

## 1. 引言

深度神经网络（DNN）存在令人担忧的对抗样本现象：攻击者只需引入人眼不易察觉的扰动，便可能导致模型严重误判，从而威胁实际系统安全。尽管已有大量防御方案，许多早期方法在面对自适应攻击时仍会被绕过。对抗训练（AT）是一种能够应对自适应攻击的代表性方法，但通常必须使用对抗样本重新训练整个分类网络，实际成本较高；而且其鲁棒性往往与训练采用的攻击类型密切相关，面对未见威胁模型时表现可能明显下降。

**对抗净化（AP）**尝试改变这一模式：在不重新训练分类器的前提下，增加一个独立预处理模块，将对抗输入先还原成接近干净样本的图像，再送入原分类器。AP 的主要优点是即插即用，并有希望抵御训练期间未见过的攻击。扩散模型由于擅长把复杂数据分布与简单的高斯分布联系起来，近年来成为 AP 的重要技术基础。DiffPure [Nie et al., 2022] 便通过短时间正向加高斯噪声，再经过反向扩散同时移除高斯噪声与恶意扰动，在多种场景中得到较好的结果。

![原文图 1：对抗净化与 DiffPure、ADBM 的分布映射](assets/05/图1-DiffPure与ADBM比较.png)

*图 1　(a) 对抗净化的推理流程；(b) DiffPure 假设“加噪对抗数据分布”和“加噪干净数据分布”足够接近，才能利用在干净数据上学到的逆过程恢复图像；(c) ADBM 不再依赖这种接近性，而是直接学习“加噪对抗分布 → 干净分布”的逆向桥。*

作者指出，DiffPure **直接借用了为生成任务预训练的扩散模型**，却没有针对 AP 的输入条件优化。干净图像与对抗图像的分布并不完全一致，因而它们经过有限时间加噪后仍可能具有可观的分布差异；但 DiffPure 恰恰依赖于两种加噪分布足够接近，才能让训练于干净样本的反向过程恢复对抗输入。增加前向加噪步数可以缩小两种分布的差异，却也会损坏图像整体结构，于是形成“**净化能力 vs. 数据恢复质量**”的根本矛盾。更重要的是，作者发现先前的自适应攻击评估不够强，可能高估扩散净化的真实安全性。

本文因此进行了两方面研究。首先，作者建立更可靠的扩散净化白盒自适应攻击评估：通过**梯度检查点**计算完整净化过程的梯度，配合足够多的 PGD 迭代和 EOT 采样，以降低梯度随机性和不充分攻击所造成的虚高结果。实验证明，既有评估明显高估了 DiffPure 的鲁棒性。

其次，作者提出 **ADBM**：不再要求普通扩散模型把“加噪的对抗样本”误认为“加噪的正常样本”，而是专门学习从加噪对抗样本直接返回原始干净样本的条件反向过程。作者推导适用于桥模型的训练目标，提出基于分类器反馈生成训练用对抗噪声的方法，并探索用快速 DDIM 采样减少反向步骤。理论部分给出一步净化误差界与恢复概率比较，为 ADBM 优于直接使用预训练扩散模型提供论证。

在 CIFAR-10 上，采用严格白盒自适应攻击评估时，ADBM 相比 DiffPure **平均鲁棒准确率提高约 4.4 个百分点**，而标准准确率基本保持可比；在 SVHN、Tiny-ImageNet 与 ImageNet-100、不同威胁和黑盒攻击下也表现出有竞争力的结果。面对未见威胁，ADBM 相比仅针对单一范数训练的 AT 模型更具泛化能力。作者将贡献概括为：提出具有较低反向步数的 ADBM；提供理论分析；建立可靠的自适应攻击评估；并在多数据集、白盒／黑盒和跨模型设置中验证其实用潜力。

## 2. 预备知识与相关工作

### 2.1 扩散模型

设训练数据服从 $q(x_0)$。去噪扩散概率模型（DDPM）通过前向离散马尔可夫链 $\{x_0,\ldots,x_T\}$ 将 $x_0\sim q(x_0)$ 逐步转化为高斯噪声。噪声日程为 $\{\beta_0,\beta_1,\ldots,\beta_T\}$，其中 $\beta_0=0$，$\beta_T\to1$，使得 $x_T$ 近似各向同性高斯分布：

$$\boxed{q(x_t\mid x_{t-1}):=\mathcal N\left(x_t;\sqrt{1-\beta_t}\,x_{t-1},\beta_t I\right).}\tag{1}$$

定义 $\alpha_t:=1-\beta_t$ 及 $\bar\alpha_t:=\prod_{i=1}^{t}\alpha_i$，则无需逐步模拟，即可直接从以下条件分布得到任意时刻的噪声样本：

$$\boxed{\begin{aligned}
q(x_t\mid x_0)&=\mathcal N\left(x_t;\sqrt{\bar\alpha_t}\,x_0,(1-\bar\alpha_t)I\right),\\
x_t(x_0,\epsilon)&=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\quad \epsilon\sim\mathcal N(0,I).
\end{aligned}}\tag{2}$$

反向生成需要学习 $q(x_{t-1}\mid x_t)$。该分布难以直接拟合，因此 DDPM 借助条件反向分布 $q(x_{t-1}\mid x_t,x_0)$，以噪声预测器 $\epsilon_\theta(x_t,t)$ 估计原始图像 $x_0$：

$$\boxed{x_\theta(x_t,t):=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}}.}\tag{3}$$

对固定干净图像 $x_0$，扩散模型采用如下噪声预测损失：

$$\boxed{L_d=\mathbb E_{\epsilon,t}\left[\left\|\epsilon-\epsilon_\theta\left(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,t\right)\right\|_2^2\right].}\tag{4}$$

原始 DDPM 通常需要数百步反向采样。Song 等人 [2020] 提出去噪扩散隐式模型（DDIM），通过非马尔可夫过程允许跳过大多数时间步，快速近似生成。随后，Song 等人 [2021] 将离散扩散模型推广为基于随机微分方程（SDE）的连续时间形式。

**与扩散桥工作的区别。** 现有扩散桥研究包括在数据分布与简单先验之间建立桥的扩散 Schrödinger 桥、直接建立高斯桥、最优传输桥等。作者指出，它们的任务目标与本文不同：某些模型根本不能直接用于 AP；另一些在对抗样本非常接近干净样本的条件下，可能因“直接复制输入”就能取得极低训练损失而发生理论上的退化或训练塌缩。ADBM 不是简单地在对抗分布与干净分布之间建立一般生成桥，而是先对对抗图像进行高斯扩散，再把**加噪对抗分布与干净分布**直接关联，借此避免不加区分地复制输入中的攻击噪声。进一步说明见附录 A.1。

### 2.2 扩散模型与对抗鲁棒性

已有研究利用扩散模型生成的大规模合成数据来提高对抗训练性能，但这种 AT 方法未必能应对未见攻击。DiffPure [Nie et al., 2022] 将预训练扩散模型作为即插即用前处理；Wang 等人 [2022] 用输入引导反向过程，保持净化图像接近输入；Zhang 等人 [2023] 在反向 SDE 中引入多次 Langevin 采样；Zhang 等人 [2024] 通过优化扩散模型估计的似然证据下界提高被扰动样本的概率。扩散模型还与随机平滑相结合，提供经过认证的鲁棒性，但需要耗时的 Monte Carlo 采样。

Chen 等人 [2023a] 则利用贝叶斯公式将单个扩散模型转化为**鲁棒扩散分类器（RDC）**，该模型不需要外部分类型模块，却与 AP 的即插即用预处理方式不同；RDC 在推理时往往需要数百至上千次额外计算，难以扩展到广泛任务。本文关注的是在实际使用条件下的**经验鲁棒性**：把 ADBM 保持为独立预处理器，使既有分类器可以原样使用。附录 A.2 专门比较二者。

## 3. 面向 DiffPure 的可靠评估

扩散净化往往包含多次反向网络调用。要对白盒攻击者进行严格评估，就需要计算净化模型和最终分类器组成的完整计算图的梯度；但直接存储全部反向步骤会占据大量显存。因此，早期研究使用伴随法或近似梯度；这些方案可能没有准确捕捉真实梯度，或者对输入随机性的处理不足，使攻击不够充分。

本文建立基于完整梯度的自适应攻击：采用 **PGD**，借助**梯度检查点（gradient-checkpointing）**以额外计算换取显存节约，进而得到整个净化过程的梯度；采用**期望变换（EOT）**处理净化过程中的随机性；默认使用 **200 次 PGD 迭代**，每次迭代 **20 个 EOT 样本**。为了与已有论文一致，在 CIFAR-10 测试集随机选取 512 个样本并重复 3 次。攻击评估虽然昂贵，但作者认为能够降低不可靠防御性能报告造成的安全错觉。

### 表 1｜DiffPure 在不同评估攻击下的准确率（CIFAR-10，$\ell_\infty=8/255$，$T=100$）

| 评估攻击 | 干净准确率（%） | 鲁棒准确率（%） |
|---|---:|---:|
| BPDA [Athalye et al., 2018] | 90.49 ± 0.97 | 81.40 ± 0.16 |
| Nie et al. (2022) 方案 | 90.07 ± 0.97 | 71.29 ± 0.55 |
| Chen et al. (2023a) 方案 | 90.97 | 53.52 |
| Lee & Kim (2023) 方案 | 90.43 ± 0.60 | 51.13 ± 0.87 |
| **本文：EOT=20，PGD=200** | **90.49 ± 0.97** | **45.83 ± 1.27** |
| 本文：EOT=40，PGD=200 | 同上 | 45.64 ± 1.14 |
| 本文：EOT=20，PGD=400 | 同上 | 46.16 ± 1.33 |

实验显示，先前分别报告的 71.29% 和 51.13% 鲁棒准确率，在作者更严格的攻击下下降到约 45.83%。继续增加攻击迭代或 EOT 数量未显著提高攻击成功率。作者据此认为，**DiffPure 的真实对抗鲁棒性被某些既有评估高估**。

### 表 2｜不同反向采样器／反向步数的 DiffPure 性能（CIFAR-10，前向 $T=100$）

| 反向步数 | DDPM：干净准确率 | DDPM：鲁棒准确率 | DDIM：干净准确率 | DDIM：鲁棒准确率 |
|---:|---:|---:|---:|---:|
| 100 | 90.49 | 45.83 | 93.50 | 41.21 |
| 10 | 84.77 | 41.02 | 92.18 | 41.02 |
| 5 | 68.75 | 31.25 | 92.38 | 42.16 |
| 2 | 29.10 | — | 91.79 | 41.02 |
| 1 | 17.58 | — | 91.80 | 41.41 |

作者发现，使用 DDPM 时，减少反向步骤会明显损害干净准确率和鲁棒性；而使用 DDIM 时，反向步数从 100 减至极少步，鲁棒准确率基本保持在相近水平，干净准确率的损失也较小。这与 DDIM 在反向过程中不额外注入随机性有关。另一方面，当前向扩散时间加长时，干净准确率持续下降，而鲁棒准确率持续提高；具体数值见附录表 A1。该发现说明扩散净化的性能与采样方式、评估强度密切相关。

## 4. 对抗扩散桥模型（ADBM）

本文方法目标是：**直接建立从加噪后的对抗数据分布回到干净数据分布的反向桥**。第 4.1 节推导桥的训练目标，第 4.2 节介绍如何产生训练用对抗扰动，第 4.3 节介绍净化时的推理，第 4.4 节给出理论分析。

### 4.1 训练目标

ADBM 是专门为去除对抗噪声设计的扩散模型，其前向过程与 DDPM 相似，关键区别是：训练开始时就假定原始图像 $x_0$ 被加上攻击噪声 $\epsilon_a$，即：

$$x_0^a=x_0+\epsilon_a.$$

根据式 (2)，对抗样本的前向加噪过程为：

$$x_t^a=\sqrt{\bar\alpha_t}\,x_0^a+\sqrt{1-\bar\alpha_t}\,\epsilon,\quad \epsilon\sim\mathcal N(0,I),\quad 0\le t\le T.$$

其中 $T$ 是执行 AP 时实际采用的前向扩散步数，通常显著小于用于一般图像生成的步数。例如 DiffPure 在净化中使用约 100 步，而一般生成任务可以采用约 1,000 步，以避免把输入图像彻底破坏。

ADBM 需要学习一个反向马尔可夫链 $\{\hat x_t\}_{t:T\to0}$，使它从 $x_T^a$（加噪对抗数据分布）直接回到 $x_0$（干净数据分布）。因此设定端点约束：

$$\hat x_T:=x_T^a,\qquad \hat x_0:=x_0.$$

注意，起点仍包含对抗噪声，而终点应当彻底去除噪声。作者引入随时间变化的系数 $k_t$，把理想桥上的样本记为：

$$\hat x_t:=x_t^d=x_t^a-k_t\epsilon_a,\qquad k_0=1,\quad k_T=0.$$

也就是说，桥的训练目标是让反向过程中的对抗噪声被逐渐抵消。根据贝叶斯公式与高斯分布性质，有：

$$\boxed{\begin{aligned}
q(x_{t-1}^d\mid x_t^d,x_0)&=\frac{q(x_t^d\mid x_{t-1}^d,x_0)\,q(x_{t-1}^d\mid x_0)}{q(x_t^d\mid x_0)}\\
&\propto \exp\left[-\tfrac12\left(A(x_{t-1}^d)^2+B x_{t-1}^d+C\right)\right],
\end{aligned}}\tag{5}$$

$A$ 是与 $\epsilon_a$ 无关的常数，$B$ 是依赖 $\epsilon_a$ 的一次项系数，$C$ 不含 $x_{t-1}^d$。推理期间攻击者只提供 $x_0^a$，无法直接把其中的 $\epsilon_a$ 与 $x_0$ 分离，因此理想反向分布**不能显式依赖无法获知的 $\epsilon_a$**。利用高斯分布结构，作者认为只要消去 $B$ 中有关 $\epsilon_a$ 的项，就可以同时消去不需要的依赖，得到：

$$\boxed{\frac{\sqrt{\alpha_t}(\sqrt{\alpha_t}k_{t-1}-k_t)\epsilon_a}{1-\alpha_t}-\frac{(\sqrt{\bar\alpha_{t-1}}-k_{t-1})\epsilon_a}{1-\bar\alpha_{t-1}}=0.}\tag{6}$$

结合 $k_0=1$、$k_T=0$ 解出：

$$\boxed{k_t=\sqrt{\bar\alpha_t}-\frac{\bar\alpha_T(1-\bar\alpha_t)}{\sqrt{\bar\alpha_t}(1-\bar\alpha_T)},\qquad 0\le t\le T.}\tag{7}$$

式 (7) 是 ADBM 的关键：它给出了满足两个端点约束、并能在桥模型的反向高斯条件分布中消除未知对抗噪声依赖的时间系数。详细递推见附录 C.1。

与式 (3) 一样，ADBM 使用 $x_\theta(x_t^d,t)$ 估计干净图像 $x_0$，进而定义训练损失：

$$\boxed{\begin{aligned}
L&=\mathbb E_{\epsilon,t}\left\|x_0-x_\theta(x_t^d,t)\right\|_2^2\\
&=\mathbb E_{\epsilon,t}\left\|\frac{k_t-\sqrt{\bar\alpha_t}}{\sqrt{\bar\alpha_t}}\epsilon_a-\frac{\sqrt{1-\bar\alpha_t}}{\sqrt{\bar\alpha_t}}\big(\epsilon-\epsilon_\theta(x_t^d,t)\big)\right\|_2^2\\
&=\mathbb E_{\epsilon,t}\left[\frac{1-\bar\alpha_t}{\bar\alpha_t}\left\|\frac{\bar\alpha_T\sqrt{1-\bar\alpha_t}}{(1-\bar\alpha_T)\sqrt{\bar\alpha_t}}\epsilon_a+\epsilon-\epsilon_\theta(x_t^d,t)\right\|_2^2\right].
\end{aligned}}\tag{8}$$

仿照 Ho 等人 [2020] 的简化训练目标，省去外部时间相关的权重，得到最终的**桥模型训练损失**：

$$\boxed{L_b=\mathbb E_{\epsilon,t}\left\|\frac{\bar\alpha_T\sqrt{1-\bar\alpha_t}}{(1-\bar\alpha_T)\sqrt{\bar\alpha_t}}\epsilon_a+\epsilon-\epsilon_\theta(x_t^d,t)\right\|_2^2,}\tag{9}$$

$$x_t^d=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon+\frac{\bar\alpha_T(1-\bar\alpha_t)}{\sqrt{\bar\alpha_t}(1-\bar\alpha_T)}\epsilon_a.$$

**为何该损失不同于普通扩散损失？** 对比式 (4) 和式 (9)，两个损失的形式类似，但 ADBM 的输入 $x_t^d$ 和噪声预测目标中均额外包含**按系数缩放的对抗扰动** $\epsilon_a$。因此，训练时可以直接在预训练扩散模型的 checkpoint 上微调，而无需从零开始。随着 $t\to0$，$\epsilon_a$ 的系数逐渐趋近 0，与“恢复过程逐渐清除对抗扰动”的直觉一致。

![原文图 2：ADBM 训练与对抗噪声生成](assets/05/图2-ADBM训练流程.png)

*图 2　ADBM 训练流程。蓝色模块为桥模型训练目标，绿色模块为对抗噪声生成；黑色箭头对应计算 $L_b$，蓝色箭头对应用于生成对抗噪声的分类损失 $L_c$，红色箭头为计算 $\epsilon_a$ 时的梯度方向。*

### 4.2 对抗噪声生成

要训练 ADBM，就必须得到式 (9) 所需的 $\epsilon_a$。一个直观方法是直接最大化桥模型的训练损失 $L_b$，但这不一定符合 AP 的最终目标，因为净化并不是单纯减小噪声预测误差，而是希望**净化后的图像仍能被目标分类器正确识别**。

作者因此使用被冻结参数的分类器生成训练用攻击扰动。首先把当前模型的净化估计

$$\hat x_0=\frac{x_t^d-\sqrt{1-\bar\alpha_t}\epsilon_\theta(x_t^d,t)}{\sqrt{\bar\alpha_t}}$$

送入分类器 $f_{\theta_c}$，计算分类损失 $L_c(f_{\theta_c}(\hat x_0),y)$，其中 $y$ 是 $x_0$ 的真实类别；再对 $\epsilon_a$ 求梯度 $\partial L_c/\partial\epsilon_a$，在允许扰动约束内寻找使分类损失最大的 $\epsilon_a$。图 2 中的红色箭头展示了该梯度路径。训练过程类似“先最大化 $L_c$，再最小化 $L_b$”的对抗优化，但**分类器参数一直固定**，所以 ADBM 仍是可插接到其他分类器之前的净化器，而不是必须重训目标分类器的 AT 方法。

理论上可以使用任何基于梯度的攻击来生成 $\epsilon_a$；实践中，作者选择具有较强跨攻击泛化潜力的 **PGD**，实验还显示它对 AutoAttack、C&W 与 DeepFool 等攻击有一定迁移作用。

一个重要的训练效率问题是：式 (9) 每步训练都要随机采样 $t$ 和 $\epsilon$。如果 PGD 内部每次优化都重新随机采样，需使用 EOT 才能获得稳定攻击梯度，会显著增加计算成本。作者采用**单训练步内部固定随机性**：在某个优化步开始时采样一次 $t$、$\epsilon$，然后在该训练步内的 PGD 攻击生成和 $\epsilon_\theta$ 更新过程中始终使用同样数值；下一个训练步再重新采样。这一策略避免了在训练阶段反复执行 EOT，并让 PGD 生成的对抗扰动真实影响当前桥模型。注意**仅在训练的单一步内固定随机性，推理时仍保持随机性**。

### 4.3 ADBM 的净化推理

真正进行对抗净化时，ADBM 沿用 DiffPure 的输入预处理结构：先对输入进行前向扩散，再进行反向恢复。由于反向桥在学习阶段已通过修改目标实现对抗噪声抑制，推理时**可以直接使用现有扩散模型的反向采样器**，例如 DDPM 或更快的 DDIM，而无需对采样器额外改造。作者还发现，使用 DDIM 时，只进行**一次反向采样**也可能维持较好的鲁棒性，因此有希望显著降低净化的实际推理耗时。

### 4.4 理论分析

**定理 1（一步 DDIM 的恢复误差界）。** 给定对抗样本 $x_0^a$，若训练损失 $L_b\le\delta$，当采用一步 DDIM 反向采样时，ADBM 净化图像 $\hat x_0$ 与真实干净图像 $x_0$ 的期望平方距离存在如下上界：

$$\boxed{\mathbb E_\epsilon\left[\|\hat x_0-x_0\|_2^2\right]\le\frac{(1-\bar\alpha_T)T}{\bar\alpha_T}\,\delta.}$$

这里 $T$ 与 $\bar\alpha_T$ 为由扩散日程确定的常量。若训练损失趋近于 0，以上上界也趋近于 0，因此在该假设下，一步 DDIM 具有完全去除对抗扰动的理论潜力。原论文指出，对直接使用预训练模型的 DiffPure 无法得到同样强度、可收敛到 0 的误差界（Nie 等人 [2022] 的定理 3.2 给出的界高于 $\|\epsilon_a\|$）。完整证明见附录 C.2。

**定理 2（无限时间步下的恢复概率比较）。** 记 ADBM 和 DiffPure 将对抗样本恢复为干净样本的概率分别为 $P(B)$ 和 $P(D)$。定义：

$$P(\cdot)=\int \mathbf1\{x_0\notin D_a\}\,p(x_0\mid\hat x_t)\,dx_0,$$

其中 $D_a$ 为对抗样本集合。当时间步无限细分时，有：

$$\boxed{P(B)>P(D).}$$

作者针对两种方案给出的条件分布形式分别为：

$$\boxed{P(B):\quad p(x_0\mid\hat x_t)\propto\exp\left(-\frac{\|x_t^d-\sqrt{\bar\alpha_t}\,x_0^a\|_2^2}{2(1-\bar\alpha_t)}\right).}\tag{10}$$

$$\boxed{P(D):\quad p(x_0\mid\hat x_t)\propto\exp\left(-\frac{\|x_t^a-\sqrt{\bar\alpha_t}\,x_0\|_2^2}{2(1-\bar\alpha_t)}\right).}\tag{11}$$

证明思路是利用贝叶斯公式与连续时间 SDE，说明无限步极限下的正向过程和反向过程具有对应分布；再利用任意 $1\le t\le T$ 下 $k_t<\sqrt{\bar\alpha_t}$ 的关系，比较两种逆过程向干净图像靠拢的概率。完整证明见附录 C.3。这里的结论依赖论文所列数学假设，不能直接解释为**任意有限步数、任意攻击、任意数据分布**下 ADBM 都一定优于 DiffPure。

## 5. 实验

### 5.1 实验设置

**数据集及分类网络。** 论文在四个数据集上进行实验：SVHN、CIFAR-10、Tiny-ImageNet 和 ImageNet-100。它们均为 RGB 图像，SVHN 与 CIFAR-10 分辨率为 $32\times32$，Tiny-ImageNet 为 $64\times64$，ImageNet-100 为 $224\times224$。对应分类器分别使用 WRN-28-10、WRN-70-16、WRN-28-10 和 ResNet-50。由于无法承担 ImageNet-1K 全量实验成本，作者采用保留原始 ImageNet 分辨率的 100 类子集 ImageNet-100；论文给出来源 https://www.kaggle.com/datasets/ambityga/imagenet100 。

**扩散网络与预训练权重。** 作者使用经 Song 等人 [2021] 改进的 U-Net（DDPM++ continuous 变体），CIFAR-10 采用 Song 等人公开的预训练 checkpoint，其他数据集按其代码训练扩散模型。这些权重既作为 DiffPure 的基准模型，也作为 ADBM 微调的初始化。

**ADBM 微调。** 训练时生成 $\ell_\infty$ 约束的扰动 $\|\epsilon_a\|_\infty\le8/255$，PGD 迭代 3 步，每步 $8/255$。模型总微调步数为 **30,000**，约为原始扩散模型训练步数的十分之一；每次微调从 $[100,200]$ 均匀采样式 (9) 的前向时间 $T$。微调时保持原分类器参数冻结。附录 D.1 给出计算环境及其余超参数。

**净化设置。** 除另有说明外，SVHN、CIFAR-10 的正向扩散步数均设为 100，Tiny-ImageNet 和 ImageNet-100 均设为 150；**反向采样步数为 5**，反向采样器是 DDIM。对照 DiffPure 使用相同设置，以确保比较公平。

### 5.2 针对白盒自适应攻击的鲁棒性

作者首先采用第 3 节建立的完整梯度白盒攻击，评估攻击者掌握全部防御信息时的最坏情况经验鲁棒性。除特别说明外，分别评估三种范数威胁：

$$\epsilon_\infty=8/255,\qquad \epsilon_1=12,\qquad \epsilon_2=1.$$

由于 ADBM 训练使用的是 $\ell_\infty$ 对抗噪声，所以 $\ell_\infty$ 是**已见攻击类型**，而 $\ell_1$、$\ell_2$ 被视为**未见威胁**。所有 AT 对照模型也只针对 $\ell_\infty$ 对抗样本训练，以避免不公平地额外增强某些对照方法。

评估 AT 模型时使用 AutoAttack [Croce & Hein, 2020]，这是 AT 场景中广泛使用的强攻击基准；评估具有随机预处理的 AP 模型时，使用本文的 **200 步 PGD + 20 次 EOT + 完整梯度**。作者解释，这样做是因为相关研究及本文附录 E.1 均发现，随机净化模块上的 AutoAttack-EOT 可能弱于 PGD-EOT；因而最坏情况评估应根据实际防御结构选择足够强的攻击。

### 表 3｜CIFAR-10：不同白盒自适应攻击下的准确率（%）

| 模型／方法 | 防御类型 | 干净准确率 | $\ell_\infty$ | $\ell_1$ | $\ell_2$ | 鲁棒平均 |
|---|---|---:|---:|---:|---:|---:|
| WRN-70-16，未防御 | — | 97.02 | 0.00 | 0.00 | 0.00 | 0.00 |
| WRN-70-16 / Gowal et al. (2020) | AT | 91.10 | 65.92 | 8.26 | 27.56 | 33.91 |
| WRN-70-16 / Rebuffi et al. (2021) | AT | 88.54 | 64.26 | 12.06 | 32.29 | 36.20 |
| WRN-70-16 / Gowal et al. (2021)，扩散增广 | AT | 88.74 | 66.18 | 9.76 | 28.73 | 34.89 |
| WRN-70-16 / Wang et al. (2023)，扩散增广 | AT | 93.25 | 70.72 | 8.48 | 28.98 | 36.06 |
| MLP+WRN-28-10 / Shi et al. (2021) | AP | 91.89 | 4.56 | 8.68 | 7.25 | 6.83 |
| UNet+WRN-70-16 / Yoon et al. (2021) | AP | 87.93 | 37.65 | 36.87 | 57.81 | 44.11 |
| UNet+WRN-70-16 / DiffPure+Guide，Wang et al. (2022) | AP | 93.16 | 22.07 | 28.71 | 35.74 | 28.84 |
| UNet+WRN-70-16 / Diff+ScoreOpt，Zhang et al. (2024) | AP | 91.41 | 13.28 | 10.94 | 28.91 | 17.71 |
| UNet+WRN-70-16 / DiffPure+Langevin，Zhang et al. (2023) | AP | 92.18 | 43.75 | 39.84 | 55.47 | 46.35 |
| UNet+WRN-70-16 / DiffPure，Nie et al. (2022) | AP | 92.5 ± 0.5 | 42.2 ± 2.1 | 44.3 ± 1.3 | 60.8 ± 2.3 | 49.1 ± 1.7 |
| **UNet+WRN-70-16 / ADBM（本文）** | **AP** | **91.9 ± 0.8** | **47.7 ± 2.2** | **49.6 ± 2.2** | **63.3 ± 1.9** | **53.5 ± 2.1** |

对表 3 的主要观察为：尽管部分 AT 模型使用多达约 5,000 万张扩散模型生成图像进行增强，面对未见的 $\ell_1$、$\ell_2$ 攻击时鲁棒性依然较弱。ADBM 在三种范数下都比 DiffPure 更强，**鲁棒平均值由 49.1% 提高到 53.5%**，约提升 4.4 个百分点；干净准确率由 92.5% 变为 91.9%，差距相对较小。一些看似能提升 DiffPure 的附加引导或 Langevin 方案，在严格攻击评估下并非总能得到更高鲁棒性，这说明必须防止弱攻击造成性能高估。SVHN、Tiny-ImageNet 与 ImageNet-100 的补充白盒结果见附录 E.2。

### 5.3 针对黑盒攻击的鲁棒性

在实际黑盒场景，攻击者不知道净化模型内部结构、无法直接得到模型梯度，只能查询系统输出，或使用替代模型进行迁移攻击。针对已见的 $\ell_\infty$ 范数威胁，作者使用三种查询攻击：RayS、Square 和 SPSA；前两种依赖搜索，SPSA 利用随机扰动近似梯度。RayS 和 Square 各采用 5,000 次搜索；SPSA 的噪声尺度为 $0.001$，每一步使用 128 个随机样本，共迭代 40 次。此外，迁移攻击通过无防御的原分类器生成对抗样本，再直接用于测试受防御模型。

### 表 4｜SVHN：查询黑盒与迁移攻击下的准确率（%）

| 模型／方法 | 类型 | 干净准确率 | RayS | Square | SPSA | 迁移 | 攻击平均 |
|---|---|---:|---:|---:|---:|---:|---:|
| WRN-28-10 未防御 | — | 98.11 | 16.89 | 9.08 | 13.48 | — | — |
| Rade et al. (2022) | AT | 94.46 | 68.90 | 58.96 | 74.22 | 87.60 | 76.83 |
| Yang et al. (2023) | AT | 93.00 | 62.30 | 60.49 | 71.78 | 87.60 | 75.53 |
| Wang et al. (2023) | AT | 95.56 | 75.16 | 67.23 | 80.39 | 88.57 | 81.38 |
| UNet+WRN-28-10 / DiffPure | AP | 93.93 | 92.97 | 92.15 | 92.19 | 91.49 | 92.20 |
| **UNet+WRN-28-10 / ADBM** | **AP** | **93.49** | **93.16** | **93.32** | **93.49** | **92.88** | **93.21** |

在无防御模型上，这些黑盒攻击能够显著降低分类准确率。SVHN 上最佳 AT 基线的平均鲁棒准确率为 81.38%，而 ADBM 达到 **93.21%**；相较 DiffPure 的 92.20% 也有进一步改善。作者认为，ADBM 不仅在严格白盒条件下有优势，在现实黑盒条件下即使面对**训练时已见的范数类型**也可能优于 AT。CIFAR-10 的同类结果见附录表 A7。

针对更加广泛的**未见威胁**，作者还考虑两种类补丁攻击——PI-FGSM 与 NCF——以及基于扩散模型的新型攻击——DiffAttack 与 DiffPGD。因这些攻击代码原生支持 $224\times224$ 图像，相关实验在 ImageNet-100 上进行；结果见附录 E.4 和表 A8。总体上，ADBM 在这些攻击下的准确率高于 DiffPure 和多数比较 AT 模型。

### 5.4 消融实验

全部消融实验以 CIFAR-10 为主，攻击评估沿用第 5.2 节的设置。

**反向采样步数的影响。** 反向步骤数与推理成本近似成正比。主实验使用 5 步，本节再比较 2 步与 1 步的效果。

### 表 5｜不同反向采样步数下的净化结果（CIFAR-10，%）

| 净化方法 | 反向步数 | 干净准确率 | $\ell_\infty$ | $\ell_1$ | $\ell_2$ | 鲁棒平均 |
|---|---:|---:|---:|---:|---:|---:|
| DiffPure | 5 | 92.5 | 42.2 | 44.3 | 60.8 | 49.1 |
| DiffPure | 2 | 92.3 | 42.7 | 44.5 | 60.9 | 49.4 |
| DiffPure | 1 | 92.3 | 43.0 | 45.2 | 59.6 | 49.3 |
| **ADBM** | **5** | **91.9** | **47.7** | **49.6** | **63.3** | **53.5** |
| **ADBM** | **2** | **91.9** | **47.7** | **49.2** | **63.2** | **53.3** |
| **ADBM** | **1** | **91.5** | **45.7** | **50.7** | **61.9** | **52.8** |

在 5、2、1 个反向步骤下，ADBM 的鲁棒平均准确率均高于相应 DiffPure。尤其是**仅一次反向采样**时，ADBM 仍有 52.8% 的平均鲁棒准确率，说明桥模型具有显著加速潜力。具体单图像推理耗时见附录 F 和表 A10。

**对抗噪声生成机制的影响。** 作者比较三项设计是否启用：单训练步内固定时间 $t$（Fixing $t$）、固定高斯噪声 $\epsilon$（原表头写为 Fixing $x$，此处按原表标注）、以及使用分类器损失指导对抗噪声生成（Cls）。

### 表 6｜ADBM 对抗噪声生成方式消融（CIFAR-10，%）

| 固定 $t$ | 固定 $x$（按表头） | 使用分类器 | $\ell_\infty$ | $\ell_1$ | $\ell_2$ | 鲁棒平均 |
|:---:|:---:|:---:|---:|---:|---:|---:|
| ✓ | ✓ | — | 44.0 | 44.9 | 61.4 | 50.1 |
| — | ✓ | ✓ | 44.3 | 46.2 | 60.2 | 50.2 |
| ✓ | — | ✓ | 43.7 | 45.6 | 60.3 | 50.2 |
| **✓** | **✓** | **✓** | **47.7** | **49.6** | **63.3** | **53.5** |

三项设计同时启用得到最好的平均鲁棒准确率 53.5%，任意移除一项都会下降到约 50% 左右。这表明稳定地生成训练用对抗噪声、合理保留分类器指导，以及在训练步骤内控制随机性对于 ADBM 都很重要。

**对新分类器的有效性。** 作者使用一份由 WRN-70-16 分类器提供对抗噪声、训练完成的 ADBM checkpoint，将其直接迁移到 WRN-28-10 和 ViT 作为预处理模块，记为 ADBM (Transfer)，并与重新按目标分类器训练的 ADBM (Direct) 比较。附录表 A9 显示，Transfer 的鲁棒性接近 Direct，这意味着 ADBM 不一定需要为每个新分类器重新训练。作者推测原因之一可能是对抗噪声本身具有迁移性。

## 6. 结论与讨论

本文提出一种专用于对抗净化的扩散桥模型 ADBM，从加噪对抗分布直接学习返回干净分布的逆过程，并通过理论分析说明其潜在优势。作者还建立基于完整梯度、多步 PGD 与 EOT 的严格自适应攻击评估，在多种威胁和数据集上验证了模型。尤其当面对训练时未见过的威胁或实际黑盒攻击时，ADBM 相较仅针对单一威胁训练的 AT 模型表现出较强的泛化性。

随着基础模型规模不断增大，重新进行完整对抗训练的成本可能越来越高。ADBM 作为独立前处理模块，可以不改动既有大模型主体而提高其输入鲁棒性，因此具有潜在实用价值。结合快速采样，单步反向净化还可能为实时应用打开空间；附录 F 给出具体成本测量，附录 G 讨论社会影响。

**局限。** 第一，ADBM 仍依赖扩散模型，因此相比只使用 AT 分类器会增加参数数量；当前 U-Net 主要针对图像生成设计，规模仍较大，专门为 AP 设计轻量架构是待解决问题。第二，ADBM 虽只需要原扩散模型约十分之一的训练步数，但相比直接使用预训练扩散模型的 DiffPure，仍需额外微调。作者强调是否值得承担这部分训练成本，取决于应用场景；对于安全要求较高且训练成本并非主要约束的场合，增加适度计算换取更强鲁棒性可能是合理选择。

## 致谢

本研究受到中国国家自然科学基金项目 U2341228 的支持。

## 参考文献

> 下方英文书目完全保留原文中的作者、年份、题名、会议／期刊与页码，便于检索。部分 PDF 排版导致的换行通过纯文本形式保留，不作机器翻译，以免改变引用题名。

```text
Maksym Andriushchenko, Francesco Croce, Nicolas Flammarion, and Matthias Hein. Square attack: A query-
efficient black-box adversarial attack via random search. In Eur. Conf. Comput. Vis. (ECCV), volume 12368,
pp. 484–501, 2020.
Anish Athalye, Nicholas Carlini, and David A. Wagner. Obfuscated gradients give a false sense of security:
Circumventing defenses to adversarial examples. In Int. Conf. Mach. Learn. (ICML), volume 80, pp. 274–
283, 2018.
Rishi Bommasani, Drew A. Hudson, Ehsan Adeli, et al. On the opportunities and risks of foundation models.
arXiv preprint arXiv:2108.07258, 2021.
Valentin De Bortoli, James Thornton, Jeremy Heng, and Arnaud Doucet. Diffusion schrödinger bridge with ap-
plications to score-based generative modeling. In Adv. Neural Inform. Process. Syst. (NeurIPS), pp. 17695–
17709, 2021.
Nicholas Carlini and David Wagner. Towards evaluating the robustness of neural networks. In IEEE Symposium
on Security and Privacy (S & P), pp. 39–57, 2017.
Nicholas Carlini, Florian Tramèr, Krishnamurthy (Dj) Dvijotham, Leslie Rice, Mingjie Sun, and J. Zico Kolter.
(certified!!) adversarial robustness for free! In Int. Conf. Learn. Rep. (ICLR), 2023.
Huanran Chen, Yinpeng Dong, Zhengyi Wang, Xiao Yang, Chengqi Duan, Hang Su, and Jun Zhu. Robust
classification via a single diffusion model. arXiv preprint arXiv:2305.15241, 2023a.
Jianqi Chen, Hao Chen, Keyan Chen, Yilan Zhang, Zhengxia Zou, and Zhenwei Shi. Diffusion models for
imperceptible and transferable adversarial attack. arXiv preprint arXiv:2305.08192, 2023b.
Jinghui Chen and Quanquan Gu. Rays: A ray searching method for hard-label adversarial attack. In KDD, pp.
1739–1747. ACM, 2020.
Tianqi Chen, Bing Xu, Chiyuan Zhang, and Carlos Guestrin. Training deep nets with sublinear memory cost.
arXiv preprint arXiv:1604.06174, 2016.
Jeremy Cohen, Elan Rosenfeld, and Zico Kolter. Certified adversarial robustness via randomized smoothing.
In Int. Conf. Mach. Learn. (ICML), pp. 1310–1320, 2019.
Francesco Croce and Matthias Hein. Reliable evaluation of adversarial robustness with an ensemble of diverse
parameter-free attacks. In Int. Conf. Mach. Learn. (ICML), volume 119, pp. 2206–2216, 2020.
Edoardo Debenedetti, Vikash Sehwag, and Prateek Mittal. A light recipe to train robust vision transformers. In
IEEE Conference on Secure and Trustworthy Machine Learning (SaTML), pp. 225–253, 2023.
Yinpeng Dong, Fangzhou Liao, Tianyu Pang, Hang Su, Jun Zhu, Xiaolin Hu, and Jianguo Li. Boosting ad-
versarial attacks with momentum. In IEEE Conf. Comput. Vis. Pattern Recog. (CVPR), pp. 9185–9193,
2018.
Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, et al. An image is worth 16x16
words: Transformers for image recognition at scale. In Int. Conf. Learn. Rep. (ICLR), 2021.
Kevin Eykholt, Ivan Evtimov, Earlence Fernandes, Bo Li, Amir Rahmati, Chaowei Xiao, Atul Prakash, Ta-
dayoshi Kohno, and Dawn Song. Robust physical-world attacks on deep learning visual classification. In
IEEE Conf. Comput. Vis. Pattern Recog. (CVPR), pp. 1625–1634, 2018.
Lianli Gao, Qilong Zhang, Jingkuan Song, Xianglong Liu, and Heng Tao Shen. Patch-wise attack for fooling
deep neural network. In Eur. Conf. Comput. Vis. (ECCV), volume 12373, pp. 307–322, 2020.
Yue Gao, Ilia Shumailov, Kassem Fawaz, and Nicolas Papernot. On the limitations of stochastic pre-processing
defenses. In Adv. Neural Inform. Process. Syst. (NeurIPS), 2022.
Ian J. Goodfellow, Jonathon Shlens, and Christian Szegedy. Explaining and harnessing adversarial examples.
In Int. Conf. Learn. Rep. (ICLR), 2015.


Sven Gowal, Chongli Qin, Jonathan Uesato, Timothy A. Mann, and Pushmeet Kohli. Uncovering the limits of
adversarial training against norm-bounded adversarial examples. arXiv preprint arXiv:2010.03593, 2020.
Sven Gowal, Sylvestre-Alvise Rebuffi, Olivia Wiles, Florian Stimberg, Dan Andrei Calian, and Timothy A.
Mann. Improving robustness using generated data. In Adv. Neural Inform. Process. Syst. (NeurIPS), pp.
4218–4233, 2021.
Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In
IEEE Conf. Comput. Vis. Pattern Recog. (CVPR), pp. 770–778, 2016.
Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. In Adv. Neural Inform.
Process. Syst. (NeurIPS), 2020.
Diederik P. Kingma and Jimmy Ba. Adam: A method for stochastic optimization. In Int. Conf. Learn. Rep.
(ICLR), 2015.
Alex Krizhevsky, Geoffrey Hinton, et al. Learning multiple layers of features from tiny images. California
Institute of Technology, 2009.
Cassidy Laidlaw, Sahil Singla, and Soheil Feizi. Perceptual adversarial robustness: Defense against unseen
threat models. In Int. Conf. Learn. Rep. (ICLR), 2021.
Ya Le and Xuan Yang. Tiny imagine visual recognition challenge. CS 231N, Stanford University, 7(7):3, 2015.
Minjong Lee and Dongwoo Kim. Robust evaluation of diffusion-based adversarial purification. In Int. Conf.
Comput. Vis. (ICCV), pp. 134–144, 2023.
Xiao Li, Qiongxiu Li, Zhanhao Hu, and Xiaolin Hu. On the privacy effect of data enhancement via the lens of
memorization. IEEE Transactions on Information Forensics and Security, 2024a.
Xiao Li, Yining Liu, Na Dong, Sitian Qin, and Xiaolin Hu. Partimagenet++ dataset: Scaling up part-based
models for robust recognition. In Eur. Conf. Comput. Vis. (ECCV), pp. 396–414, 2024b.
Xiao Li, Wei Zhang, Yining Liu, Zhanhao Hu, Bo Zhang, and Xiaolin Hu. Language-driven anchors for zero-
shot adversarial robustness. In IEEE Conf. Comput. Vis. Pattern Recog. (CVPR), pp. 24686–24695, 2024c.
Xiao Li, Hang Chen, and Xiaolin Hu. On the importance of backbone to the adversarial robustness of object
detectors. IEEE Transactions on Information Forensics and Security, 2025.
Chumeng Liang, Xiaoyu Wu, Yang Hua, Jiaru Zhang, Yiming Xue, Tao Song, Zhengui Xue, Ruhui Ma, and
Haibing Guan. Adversarial example does good: Preventing painting imitation from diffusion models via
adversarial examples. In Int. Conf. Mach. Learn. (ICML), volume 202, pp. 20763–20786, 2023.
Guang Lin, Chao Li, Jianhai Zhang, Toshihisa Tanaka, and Qibin Zhao. Adversarial training on purification
(atop): Advancing both robustness and generalization. In Int. Conf. Learn. Rep. (ICLR), 2024.
Chang Liu, Yinpeng Dong, Wenzhao Xiang, Xiao Yang, Hang Su, Jun Zhu, Yuefeng Chen, Yuan He, Hui Xue,
and Shibao Zheng. A comprehensive study on robustness of image classification models: Benchmarking
and rethinking. arXiv preprint arXiv:2302.14301, 2023a.
Xingchao Liu, Chengyue Gong, and Qiang Liu. Flow straight and fast: Learning to generate and transfer data
with rectified flow. In Int. Conf. Learn. Rep. (ICLR), 2023b.
Aleksander Madry, Aleksandar Makelov, Ludwig Schmidt, Dimitris Tsipras, and Adrian Vladu. Towards deep
learning models resistant to adversarial attacks. In Int. Conf. Learn. Rep. (ICLR), 2018.
Seyed-Mohsen Moosavi-Dezfooli, Alhussein Fawzi, and Pascal Frossard. Deepfool: a simple and accurate
method to fool deep neural networks. In IEEE Conf. Comput. Vis. Pattern Recog. (CVPR), pp. 2574–2582,
2016.
Yuval Netzer, Tao Wang, Adam Coates, Alessandro Bissacco, Bo Wu, and Andrew Y Ng. Reading digits in
natural images with unsupervised feature learning. NeurIPS Workshop, 2011.
Weill Nie, Brandon Guo, Yujia Huang, Chaowei Xiao, Arash Vahdat, and Animashree Anandkumar. Diffusion
models for adversarial purification. In Int. Conf. Mach. Learn. (ICML), volume 162, pp. 16805–16827, 2022.
Rahul Rade et al. Reducing excessive margin to achieve a better accuracy vs. robustness trade-off. In Int. Conf.
Learn. Rep. (ICLR), 2022.


Sylvestre-Alvise Rebuffi, Sven Gowal, Dan Andrei Calian, Florian Stimberg, Olivia Wiles, and Timothy A.
Mann. Data augmentation can improve robustness. In Adv. Neural Inform. Process. Syst. (NeurIPS), pp.
29935–29948, 2021.
Olaf Ronneberger, Philipp Fischer, and Thomas Brox. U-net: Convolutional networks for biomedical image
segmentation. In MICCAI, pp. 234–241, 2015.
Olga Russakovsky, Jia Deng, Hao Su, Jonathan Krause, Sanjeev Satheesh, Sean Ma, et al. Imagenet large scale
visual recognition challenge. Int. J. Comput. Vis. (IJCV), 115(3):211–252, 2015.
Changhao Shi, Chester Holtz, and Gal Mishne. Online adversarial purification based on self-supervised learn-
ing. In Int. Conf. Learn. Rep. (ICLR), 2021.
Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. In Int. Conf. Learn.
Rep. (ICLR), 2020.
Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon, and Ben Poole.
Score-based generative modeling through stochastic differential equations. In Int. Conf. Learn. Rep. (ICLR),
2021.
David Stutz, Matthias Hein, and Bernt Schiele. Disentangling adversarial robustness and generalization. In
IEEE Conf. Comput. Vis. Pattern Recog. (CVPR), pp. 6976–6987, 2019.
Christian Szegedy, Wojciech Zaremba, Ilya Sutskever, Joan Bruna, Dumitru Erhan, Ian J. Goodfellow, and Rob
Fergus. Intriguing properties of neural networks. In Int. Conf. Learn. Rep. (ICLR), 2014.
Florian Tramèr, Nicholas Carlini, Wieland Brendel, and Aleksander Madry. On adaptive attacks to adversarial
example defenses. In Adv. Neural Inform. Process. Syst. (NeurIPS), 2020.
Jonathan Uesato, Brendan O’Donoghue, Pushmeet Kohli, and Aäron van den Oord. Adversarial risk and the
dangers of evaluating against weak attacks. In Int. Conf. Mach. Learn. (ICML), volume 80, pp. 5032–5041,
2018.
Jinyi Wang, Zhaoyang Lyu, Dahua Lin, Bo Dai, and Hongfei Fu. Guided diffusion model for adversarial
purification. arXiv preprint arXiv:2205.14969, 2022.
Zekai Wang, Tianyu Pang, Chao Du, Min Lin, Weiwei Liu, and Shuicheng Yan. Better diffusion models further
improve adversarial training. In Int. Conf. Mach. Learn. (ICML), volume 202, pp. 36246–36263, 2023.
Chaowei Xiao, Zhongzhu Chen, Kun Jin, Jiongxiao Wang, Weili Nie, Mingyan Liu, Anima Anandkumar,
Bo Li, and Dawn Song. Densepure: Understanding diffusion models for adversarial robustness. In Int. Conf.
Learn. Rep. (ICLR), 2023.
Cihang Xie, Mingxing Tan, Boqing Gong, Jiang Wang, Alan L Yuille, and Quoc V Le. Adversarial examples
improve image recognition. In IEEE Conf. Comput. Vis. Pattern Recog. (CVPR), pp. 819–828, 2020.
Haotian Xue, Alexandre Araujo, Bin Hu, and Yongxin Chen. Diffusion-based adversarial sample generation
for improved stealthiness and controllability. In Adv. Neural Inform. Process. Syst. (NeurIPS), 2023.
Dongyoon Yang, Insung Kong, and Yongdai Kim. Improving adversarial robustness by putting more regular-
izations on less robust samples. In Int. Conf. Mach. Learn. (ICML), volume 202, pp. 39331–39348, 2023.
Jongmin Yoon, Sung Ju Hwang, and Juho Lee. Adversarial purification with score-based generative models.
In Int. Conf. Mach. Learn. (ICML), volume 139, pp. 12062–12072, 2021.
Shengming Yuan, Qilong Zhang, Lianli Gao, Yaya Cheng, and Jingkuan Song. Natural color fool: Towards
boosting black-box unrestricted attacks. In Adv. Neural Inform. Process. Syst. (NeurIPS), 2022.
Boya Zhang, Weijian Luo, and Zhihua Zhang. Purify++: Improving diffusion-purification with advanced
diffusion models and control of randomness. arXiv preprint arXiv:2310.18762, 2023.
Boya Zhang, Weijian Luo, and Zhihua Zhang. Enhancing adversarial robustness via score-based optimization.
Adv. Neural Inform. Process. Syst. (NeurIPS), 36, 2024.
Huan Zhang, Hongge Chen, Zhao Song, Duane S. Boning, Inderjit S. Dhillon, and Cho-Jui Hsieh. The limita-
tions of adversarial training and the blind-spot attack. In Int. Conf. Learn. Rep. (ICLR), 2019.
Kaiwen Zheng, Guande He, Jianfei Chen, Fan Bao, and Jun Zhu. Diffusion bridge implicit models. arXiv
preprint arXiv:2405.15885, 2024.
Linqi Zhou, Aaron Lou, Samar Khanna, and Stefano Ermon. Denoising diffusion bridge models. In Int. Conf.
Learn. Rep. (ICLR), 2024.
```

---

# 附录（Appendix）

## 附录 A：关于扩散桥与扩散分类器的讨论

### A.1 扩散桥模型

作者认为 De Bortoli 等人 [2021] 提出的扩散 Schrödinger 桥并不适合直接用于对抗净化，因为其构造的是从数据分布到简单先验分布的桥，而不是恢复同一输入的干净形式。Zhou 等人 [2024]、Zheng 等人 [2024]、Liu 等人 [2023b] 等以高斯桥或最优传输桥处理两个分布的方法，直接用于 AP 时也容易出现**训练退化**：对于通常受 $\ell_\infty$ 约束的攻击，恶意图像与原始干净图像在像素空间非常接近，因此扩散桥仅仅学习“输出近似输入”，就可能获得很低的训练损失，却不会真正移除攻击扰动；最后学到一个几乎复制对抗输入、丧失净化能力的退化解。

与此不同，ADBM 首先将对抗数据映射到**加噪（高斯）对抗数据分布**，然后从这个中间分布直接桥接回**干净数据分布**。这样，训练不再直接鼓励从原对抗图像复制像素，而是通过式 (7) 的桥约束以及式 (9) 的专门损失，使去扰动成为学习目标。作者认为第 4.4 节定理进一步支持该设计的优越性。

### A.2 鲁棒扩散分类器（RDC）

Chen 等人 [2023a] 利用贝叶斯规则，将单个扩散模型直接转化为鲁棒扩散分类器（Robust Diffusion Classifier，RDC）。虽然 RDC 不需要额外分类器，但 ADBM 有两个不同的实用优势。

第一，**功能解耦与可迁移性**。ADBM 是可在分类器之前独立使用的对抗净化模块，不需要改变后端分类器。这在基础模型／视觉语言大模型时代尤为重要：可以净化 VLM 的视觉输入，而无需对整个大模型进行成本高昂的对抗训练。RDC 本身就是一个专门的鲁棒分类器，不属于独立的通用预处理器，因而对分类之外任务的扩展能力受到限制。

第二，**较低推理成本**。尽管 ADBM 因为包含净化模型与下游分类器而需要更多参数，其实际反向采样次数可以非常少；论文表 5 显示一步采样仍然具有较高鲁棒性。相较之下，RDC 需要 $N+T$ 次反向调用，其中 $T$ 是扩散时间步数（如 DDPM 的 1,000），$N$ 是用于最大似然优化的步骤数；推理开销与步骤数近似成正比，因此 RDC 的推理开销可能比 ADBM 大数百倍。

## 附录 B：DiffPure 的评估

### B.1 以往 DiffPure 的评估方式

DiffPure 需要多步反向预测，从完整净化计算图反向传播可能造成显存不足。Nie 等人 [2022] 最早采用伴随方法（Adjoint Method）配合 EOT 计算近似梯度。然而，后续工作发现，这种近似对随机多步净化可能不够可靠 [Lee & Kim, 2023; Chen et al., 2023a]。Lee 与 Kim [2023] 使用替代模型／代理梯度近似多步反向过程；Chen 等人 [2023a] 使用梯度检查点技术，在计算时间与显存之间做权衡，直接得到完整梯度。尽管这些工作改进了攻击方式，作者认为以前的 DiffPure 自适应攻击评估仍不充分：代理模型无法得到完整梯度，已有检查点攻击的攻击迭代数与 EOT 样本数又不足。Gao 等人 [2022] 的研究尤其强调，应以充分的优化步数与随机样本评估随机预处理防御。

### B.2 本文严格评估的计算成本

本文使用完整反向梯度、PGD 200 步、每步 EOT 20 次，评估成本明显较高。以原始 DiffPure 采用 100 个反向步骤为例，要对单幅输入计算一次完整攻击，噪声预测网络 $\epsilon_\theta$ 总共需要被调用 **400,000 次**。尽管如此，作者认为高成本的可靠评估仍然必要：历史上很多自称具有鲁棒性的防御后来被更强的专用攻击突破，若仅依赖不充分攻击，就可能把梯度难以获得误判为真正安全。

作者还发现，在严格评估下，当使用 DDIM 采样器时，增加反向步骤未必能明显改善鲁棒准确率。这意味着单纯通过加长反向过程使攻击更加困难，并不必然提高对足够强攻击者的真实鲁棒性。当净化反向步数减少到 5 时，本文基于完整梯度的评估成本与常用 AutoAttack 基准已接近可比较的量级。

### B.3 不同前向扩散步数的补充研究

由于严格评估中 DDIM 的反向步数对鲁棒性影响不明显，作者将反向步数固定为 5，进一步研究不同前向步数的影响。

### 表 A1｜DiffPure 在 CIFAR-10 上随前向步数变化的表现（%）

DDIM 反向采样步数为 5，鲁棒性在 $\ell_\infty$ 预算 $8/255$ 下评估。

| 前向扩散步数 | 100 | 110 | 120 | 130 | 140 | 150 |
|---|---:|---:|---:|---:|---:|---:|
| 干净准确率 | 92.38 | 91.21 | 91.01 | 89.84 | 89.45 | 87.89 |
| 鲁棒准确率 | 42.16 | 43.75 | 44.53 | 47.85 | 48.43 | 49.02 |

前向步骤由 100 增加到 150，干净准确率由 92.38% 降至 87.89%，鲁棒准确率则由 42.16% 上升到 49.02%。作者将这一变化归因于前向过程引入更多噪声，从而使扰动更容易被破坏，但恢复原始图像信息也更加困难；这恰好说明 DiffPure 的根本权衡。

## 附录 C：方程推导与定理证明

本附录保留原文式 (12)—(42) 的数学编号与主要中间推导，并对变量含义和推导步骤进行中文解释。严格引用时应参考同目录下的原文第 15—19 页页面图像，以免复现 PDF 复杂排版符号时发生歧义。

### C.1 式 (7) 的推导

**证明。** 由贝叶斯公式：

$$\boxed{q(x^d_{t-1}\mid x^d_t,x_0)=\frac{q(x^d_t\mid x^d_{t-1},x_0)\,q(x^d_{t-1}\mid x_0)}{q(x^d_t\mid x_0)}.}\tag{12}$$

由定义 $x_t^d=x_t^a-k_t\epsilon_a$，且 $x_t^a=\sqrt{\bar\alpha_t}x_0^a+\sqrt{1-\bar\alpha_t}\epsilon$，得到：

$$\boxed{x_t^d=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\epsilon+(\sqrt{\bar\alpha_t}-k_t)\epsilon_a.}\tag{13}$$

利用高斯性质，$q(x^d_{t-1}\mid x_t^d,x_0)$ 也必然为高斯分布。将条件转移概率及边缘概率代入式 (12)，整理为：

$$\boxed{\begin{aligned}
&q(x^d_{t-1}\mid x_t^d,x_0)\\
&=\frac{q(x^d_t\mid x^d_{t-1},x_0)\,q(x^d_{t-1}\mid x_0)}{q(x^d_t\mid x_0)}\\
&\propto \exp\Bigg\{-\frac12\Bigg[\frac{\big(x_t^d-\sqrt{\alpha_t}x_{t-1}^d-(\sqrt{\alpha_t}k_{t-1}-k_t)\epsilon_a\big)^2}{1-\alpha_t}\\
&\qquad+\frac{\big(x_{t-1}^d-\sqrt{\bar\alpha_{t-1}}x_0-(\sqrt{\bar\alpha_{t-1}}-k_{t-1})\epsilon_a\big)^2}{1-\bar\alpha_{t-1}}\\
&\qquad-\frac{\big(x_t^d-\sqrt{\bar\alpha_t}x_0-(\sqrt{\bar\alpha_t}-k_t)\epsilon_a\big)^2}{1-\bar\alpha_t}\Bigg]\Bigg\}\\
&=\exp\left[-\tfrac12\left(A(x_{t-1}^d)^2+B x_{t-1}^d+C(x_0,\epsilon_a,x_t^d)\right)\right].
\end{aligned}}\tag{14}$$

上式平方对于向量场景应按相应二次型／范数平方理解。令：

$$\boxed{\begin{aligned}
A&=\frac{\alpha_t}{1-\alpha_t}+\frac1{1-\bar\alpha_{t-1}}=\frac{1-\bar\alpha_t}{(1-\alpha_t)(1-\bar\alpha_{t-1})},\\
B&=-2\sqrt{\alpha_t}\frac{x_t^d-(\sqrt{\alpha_t}k_{t-1}-k_t)\epsilon_a}{1-\alpha_t}\\
&\qquad-2\frac{\sqrt{\bar\alpha_{t-1}}x_0+(\sqrt{\bar\alpha_{t-1}}-k_{t-1})\epsilon_a}{1-\bar\alpha_{t-1}}.
\end{aligned}}\tag{15}$$

推理时只知道攻击后的 $x_0^a$，不能单独获得 $\epsilon_a$。对于高斯条件分布，使系数 $B$ 中所有包含 $\epsilon_a$ 的项相互抵消，即可从反向概率的目标中消去未知攻击噪声的显式影响。因此要求：

$$\boxed{\frac{\sqrt{\alpha_t}(\sqrt{\alpha_t}k_{t-1}-k_t)\epsilon_a}{1-\alpha_t}-\frac{(\sqrt{\bar\alpha_{t-1}}-k_{t-1})\epsilon_a}{1-\bar\alpha_{t-1}}=0.}\tag{16}$$

式 (16) 不能直接求得闭式解，但可转化为递推。设：

$$k_t=\sqrt{\bar\alpha_t}\,\gamma_t,\qquad 0\le t\le T,\quad \gamma_0=1,\ \gamma_T=0.$$

将其代入式 (16)：

$$\boxed{\frac{\sqrt{\alpha_t}}{1-\alpha_t}\big(\sqrt{\bar\alpha_t}\gamma_{t-1}-\sqrt{\bar\alpha_t}\gamma_t\big)=\frac{\sqrt{\bar\alpha_{t-1}}-\sqrt{\bar\alpha_{t-1}}\gamma_{t-1}}{1-\bar\alpha_{t-1}}.}\tag{17}$$

按时间 $t,t-1$ 合并同类项：

$$\boxed{\left(\frac{\alpha_t}{1-\alpha_t}+\frac1{1-\bar\alpha_{t-1}}\right)\gamma_{t-1}=\frac1{1-\bar\alpha_{t-1}}+\frac{\alpha_t}{1-\alpha_t}\gamma_t.}\tag{18}$$

对于 $0<t\le T$，递推关系始终成立。因此可以把每个 $\gamma_t$ 表示成初始 $\gamma_1$ 的函数：

$$\boxed{\begin{aligned}
\gamma_t-1&=\frac{1-\bar\alpha_t}{\alpha_t-\bar\alpha_t}(\gamma_{t-1}-1)\\
&=\prod_{i=2}^{t}\frac{1-\bar\alpha_i}{\alpha_i-\bar\alpha_i}(\gamma_1-1)\\
&=\frac{\bar\alpha_1(1-\bar\alpha_t)}{\bar\alpha_t(1-\bar\alpha_1)}(\gamma_1-1).
\end{aligned}}\tag{19}$$

利用终点边界 $\gamma_T=0$：

$$\boxed{\begin{aligned}
\gamma_T-1&=\frac{\bar\alpha_1(1-\bar\alpha_T)}{\bar\alpha_T(1-\bar\alpha_1)}(\gamma_1-1),\\
\gamma_1&=1-\frac{\bar\alpha_T(1-\bar\alpha_1)}{\bar\alpha_1(1-\bar\alpha_T)}.
\end{aligned}}\tag{20}$$

由 $\gamma_1$ 再推得一般时间：

$$\boxed{\gamma_t=1-\frac{\bar\alpha_T(1-\bar\alpha_t)}{\bar\alpha_t(1-\bar\alpha_T)}.}\tag{21}$$

最终恢复 $k_t=\sqrt{\bar\alpha_t}\gamma_t$：

$$\boxed{k_t=\sqrt{\bar\alpha_t}\gamma_t=\sqrt{\bar\alpha_t}-\frac{\bar\alpha_T(1-\bar\alpha_t)}{\sqrt{\bar\alpha_t}(1-\bar\alpha_T)},\quad 0\le t\le T.}\tag{22}$$

这就是正文式 (7)。它保证 $k_0=1$、$k_T=0$，并使反向桥中未知的原始对抗扰动不以不可分离的形式出现。

### C.2 定理 1 的证明

**定理 1（重述）。** 给定对抗样本 $x_0^a$，若桥模型的训练损失满足 $L_b\leq\delta$，则当使用**单步 DDIM 采样器**时，ADBM 净化结果 $\hat x_0$ 到对应干净图像 $x_0$ 的期望平方距离满足

$$\mathbb E_\epsilon\!\left[\|\hat x_0-x_0\|_2^2\right]\leq\frac{(1-\bar\alpha_T)T}{\bar\alpha_T}\,\delta.$$

**证明。** 首先采用 Song 等人（2020）的 DDIM 反向更新规则：

$$\boxed{\hat x_{\tau_{i-1}}=\sqrt{\bar\alpha_{\tau_{i-1}}}\left(\frac{\hat x_{\tau_i}-\sqrt{1-\bar\alpha_{\tau_i}}\,\epsilon_\theta(\hat x_{\tau_i},\tau_i)}{\sqrt{\bar\alpha_{\tau_i}}}\right)+\sqrt{1-\bar\alpha_{\tau_{i-1}}}\,\epsilon_\theta(\hat x_{\tau_i},\tau_i).}\tag{23}$$

在离散时间情形（Ho 等人，2020）中，$\{\tau_0,\ldots,\tau_s\}$ 是 $\{0,\ldots,T\}$ 的递增子序列，其中 $\tau_0=0$、$\tau_s=T$；连续时间情形（Song 等人，2021）则取区间 $[0,T]\subset[0,1]$ 中的递增时间序列。正向扩散决定终点时间 $T$。令反向步数 $s=1$，那么 $\tau_s=T$、$\tau_{s-1}=\tau_0=0$，从而：

$$\boxed{\hat x_{\tau_{s-1}}=\sqrt{\bar\alpha_{\tau_{s-1}}}\left(\frac{\hat x_{\tau_s}-\sqrt{1-\bar\alpha_{\tau_s}}\,\epsilon_\theta(\hat x_{\tau_s},\tau_s)}{\sqrt{\bar\alpha_{\tau_s}}}\right)+\sqrt{1-\bar\alpha_{\tau_{s-1}}}\,\epsilon_\theta(\hat x_{\tau_s},\tau_s).}\tag{24}$$

因为反向过程从加噪后的对抗图像开始，即 $\hat x_{\tau_s}=\hat x_T=x_T^a$，所以：

$$\boxed{\hat x_0=\sqrt{\bar\alpha_0}\left(\frac{x_T^a-\sqrt{1-\bar\alpha_T}\,\epsilon_\theta(x_T^a,T)}{\sqrt{\bar\alpha_T}}\right)+\sqrt{1-\bar\alpha_0}\,\epsilon_\theta(x_T^a,T).}\tag{25}$$

此处的 $\hat x_0$ 专指**从 $x_T^a$ 经单步反向采样得到的 $x_0$ 预测**。结合 $\sqrt{\bar\alpha_0}=1$、$x_T^a=\sqrt{\bar\alpha_T}x_0^a+\sqrt{1-\bar\alpha_T}\epsilon$ 以及 $x_0^a=x_0+\epsilon_a$：

$$\boxed{\begin{aligned}
\hat x_0&=x_0^a+\frac{\sqrt{1-\bar\alpha_T}}{\sqrt{\bar\alpha_T}}\big[\epsilon-\epsilon_\theta(x_T^a,T)\big]\\
&=x_0+\frac{\sqrt{1-\bar\alpha_T}}{\sqrt{\bar\alpha_T}}\left[\frac{\sqrt{\bar\alpha_T}}{\sqrt{1-\bar\alpha_T}}\epsilon_a+\epsilon-\epsilon_\theta(x_T^a,T)\right].
\end{aligned}}\tag{26}$$

因此，净化误差可以写成：

$$\boxed{\begin{aligned}
\|\hat x_0-x_0\|_2&=\frac{\sqrt{1-\bar\alpha_T}}{\sqrt{\bar\alpha_T}}\left\|\frac{\sqrt{\bar\alpha_T}}{\sqrt{1-\bar\alpha_T}}\epsilon_a+\epsilon-\epsilon_\theta(x_T^a,T)\right\|_2\\
&=\frac{\sqrt{1-\bar\alpha_T}}{\sqrt{\bar\alpha_T}}\left\|\frac{\sqrt{\bar\alpha_T}}{\sqrt{1-\bar\alpha_T}}\epsilon_a+\epsilon-\epsilon_\theta(x_T^d,T)\right\|_2.
\end{aligned}}\tag{27}$$

第二个等号利用了 $k_T=0$，因此 $x_T^d=x_T^a-k_T\epsilon_a=x_T^a$。根据桥模型的损失 $L_b$，对均匀采样时间 $t$ 取期望，有：

$$\boxed{\begin{aligned}
L_b&=\mathbb E_{\epsilon,t}\left[\left\|\frac{\bar\alpha_T\sqrt{1-\bar\alpha_t}}{(1-\bar\alpha_T)\sqrt{\bar\alpha_t}}\epsilon_a+\epsilon-\epsilon_\theta(x_t^d,t)\right\|_2^2\right]\\
&=\frac1T\sum_{t=1}^{T}\mathbb E_{\epsilon}\left[\left\|\frac{\bar\alpha_T\sqrt{1-\bar\alpha_t}}{(1-\bar\alpha_T)\sqrt{\bar\alpha_t}}\epsilon_a+\epsilon-\epsilon_\theta(x_t^d,t)\right\|_2^2\right]\leq\delta.
\end{aligned}}\tag{28}$$

> **原文校勘提醒：** 原稿式 (28) 的 PDF 文本层可能将分式与根号错配；此处将目标系数与正文式 (9) 对齐，并将求和写为 $t=1,\ldots,T$。如需严格复现源文排版，请核对 `assets/05/原稿-17.jpg`。原文也在部分位置将范数平方排成右上角的数字 2。

由于各项均是非负的平方范数，$L_b\le\delta$ 蕴含时间 $T$ 的一项满足

$$\boxed{\mathbb E_\epsilon\left[\left\|\frac{\sqrt{\bar\alpha_T}}{\sqrt{1-\bar\alpha_T}}\epsilon_a+\epsilon-\epsilon_\theta(x_T^d,T)\right\|_2^2\right]\le T\delta.}\tag{29}$$

把式 (29) 代回式 (27) 并取平方期望，可得

$$\boxed{\begin{aligned}
\mathbb E_\epsilon\left[\|\hat x_0-x_0\|_2^2\right]
&=\frac{1-\bar\alpha_T}{\bar\alpha_T}\,\mathbb E_\epsilon\left[\left\|\frac{\sqrt{\bar\alpha_T}}{\sqrt{1-\bar\alpha_T}}\epsilon_a+\epsilon-\epsilon_\theta(x_T^d,T)\right\|_2^2\right]\\
&\le\frac{(1-\bar\alpha_T)T}{\bar\alpha_T}\delta.
\end{aligned}}\tag{30}$$

因此定理 1 得证。这里的误差界以**实际训练损失已满足所假设上界**为前提，而不是仅因使用 ADBM 就保证每个样本都被完全净化。

### C.3 定理 2 的证明

**定理 2（重述）。** 记 ADBM 与 DiffPure 将对抗样本恢复到干净样本集合的概率分别为 $P(B)$ 和 $P(D)$，且令

$$P(\cdot)=\int\mathbf1\{x_0\notin D_a\}\,p(x_0\mid\hat x_t)\,dx_0,$$

其中 $D_a$ 表示对抗样本集合。作者讨论当时间步数趋于无穷、扩散过程收敛到连续时间 SDE 时的概率比较，提出 $P(B)>P(D)$。两种方法分别使用：

$$\boxed{P(B):\quad p(x_0\mid\hat x_t)\propto\exp\left(-\frac{\|x_t^d-\sqrt{\bar\alpha_t}x_0^a\|_2^2}{2(1-\bar\alpha_t)}\right).}\tag{31}$$

$$\boxed{P(D):\quad p(x_0\mid\hat x_t)\propto\exp\left(-\frac{\|x_t^a-\sqrt{\bar\alpha_t}x_0\|_2^2}{2(1-\bar\alpha_t)}\right).}\tag{32}$$

**证明。** 无限时间步可以视为将一个有限时间区间划分为无限小的间隔。令 $w$ 为标准 Wiener 过程（布朗运动），$\bar w$ 为反向时间 Wiener 过程，$p_t(x)$ 为 $x_t$ 的密度。根据 Song 等人（2021），正向扩散由随机微分方程表示为：

$$\boxed{dx=f(x,t)\,dt+g(t)\,dw.}\tag{33}$$

这里 $f(x,t)$ 和 $g(t)$ 分别表示漂移系数与扩散系数。适当正则条件下，与之对应的反向时间过程为

$$\boxed{dx=\big[f(x,t)-g(t)^2\nabla_x\log p_t(x)\big]dt+g(t)\,d\bar w.}\tag{34}$$

> **排版核验：** 原始论文的式 (34) 在方括号内 $f(x,t)$ 之后又出现 `dt` 的排印痕迹。本译稿遵循通常的反向时间 SDE 形式，将 $dt$ 写在方括号外；原始写法保留于 `assets/05/原稿-18.jpg`，不将该重排误认为论文作者的额外公式。

在该视角下，扩散过程的时间反向仍然是一个扩散过程，并服从反向时间 SDE。当时间离散趋于无限细分时，正向过程 $\{x_t\}_{0\to T}$ 与反向过程 $\{\hat x_t\}_{T\to0}$ 由相应方程描述，并在作者假设下具有对应分布。利用贝叶斯公式：

$$\boxed{\begin{aligned}
p(x_0\mid\hat x_t)
&=\frac{p(x_0)\,p(\hat x_t\mid x_0)}{p(\hat x_t)}\\
&=\frac{p(x_0)\,p(x_t\mid x_0)}{p(\hat x_t)}\\
&\propto p(x_0)\,p(x_t\mid x_0).
\end{aligned}}\tag{35}$$

ADBM 定义 $\hat x_t:=x_t^d$，而 DiffPure 定义 $\hat x_t:=x_t^a$。因此，对于 ADBM：

$$\boxed{\begin{aligned}
P(B)
&=\int\mathbf1\{x_0\notin D_a\}\,p(x_0\mid\hat x_t)\,dx_0\\
&\propto\int\mathbf1\{x_0\notin D_a\}\,p(x_0)\,p(x_t^d\mid x_0)\,dx_0\\
&\propto\int\mathbf1\{x_0\notin D_a\}\exp\!\left[-\frac{\|x_t^a-\sqrt{\bar\alpha_t}x_0-(\sqrt{\bar\alpha_t}-k_t)\epsilon_a\|_2^2}{2(1-\bar\alpha_t)}\right]p(x_0)\,dx_0.
\end{aligned}}\tag{36}$$

对于 DiffPure：

$$\boxed{\begin{aligned}
P(D)
&=\int\mathbf1\{x_0\notin D_a\}\,p(x_0\mid\hat x_t)\,dx_0\\
&\propto\int\mathbf1\{x_0\notin D_a\}\,p(x_0)\,p(x_t^a\mid x_0)\,dx_0\\
&\propto\int\mathbf1\{x_0\notin D_a\}\exp\!\left[-\frac{\|x_t^a-\sqrt{\bar\alpha_t}x_0\|_2^2}{2(1-\bar\alpha_t)}\right]p(x_0)\,dx_0.
\end{aligned}}\tag{37}$$

从式 (36) 中减去式 (37)，作者将概率之差写成：

$$\boxed{\begin{aligned}
P(B)-P(D)\propto\int\mathbf1\{x_0\notin D_a\}\,p(x_0)\bigg[&\exp\left(-\frac{\|x_t^a-\sqrt{\bar\alpha_t}x_0-(\sqrt{\bar\alpha_t}-k_t)\epsilon_a\|_2^2}{2(1-\bar\alpha_t)}\right)\\
&-\exp\left(-\frac{\|x_t^a-\sqrt{\bar\alpha_t}x_0\|_2^2}{2(1-\bar\alpha_t)}\right)\bigg]dx_0.
\end{aligned}}\tag{38}$$

因此，比较两种概率的关键转化为比较两个指数函数中的平方范数。由前向扩散与对抗扰动的定义：

$$x_t^a=\sqrt{\bar\alpha_t}\,x_0^a+\sqrt{1-\bar\alpha_t}\,\epsilon,\qquad x_0^a=x_0+\epsilon_a,$$

得到 ADBM 的范数项为

$$\boxed{\begin{aligned}
&\|x_t^a-\sqrt{\bar\alpha_t}x_0-(\sqrt{\bar\alpha_t}-k_t)\epsilon_a\|_2\\
&=\|\sqrt{\bar\alpha_t}x_0^a+\sqrt{1-\bar\alpha_t}\epsilon-\sqrt{\bar\alpha_t}x_0-(\sqrt{\bar\alpha_t}-k_t)\epsilon_a\|_2\\
&=\|\sqrt{1-\bar\alpha_t}\epsilon+k_t\epsilon_a\|_2.
\end{aligned}}\tag{39}$$

而 DiffPure 的范数项为

$$\boxed{\begin{aligned}
\|x_t^a-\sqrt{\bar\alpha_t}x_0\|_2
&=\|\sqrt{\bar\alpha_t}x_0^a+\sqrt{1-\bar\alpha_t}\epsilon-\sqrt{\bar\alpha_t}x_0\|_2\\
&=\|\sqrt{1-\bar\alpha_t}\epsilon+\sqrt{\bar\alpha_t}\epsilon_a\|_2.
\end{aligned}}\tag{40}$$

原文进一步利用 $0<k_t<\sqrt{\bar\alpha_t}$ 这一系数不等式，写出期望范数比较：

$$\boxed{\mathbb E_\epsilon\big\|\sqrt{1-\bar\alpha_t}\epsilon+k_t\epsilon_a\big\|_2<\mathbb E_\epsilon\big\|\sqrt{1-\bar\alpha_t}\epsilon+\sqrt{\bar\alpha_t}\epsilon_a\big\|_2.}\tag{41}$$

据此，原文继续给出高斯核（指数项）的期望关系：

$$\boxed{\begin{aligned}
&\mathbb E_\epsilon\left[\exp\left(-\frac{\|x_t^a-\sqrt{\bar\alpha_t}x_0-(\sqrt{\bar\alpha_t}-k_t)\epsilon_a\|_2^2}{2(1-\bar\alpha_t)}\right)\right]\\
&\hspace{2em}>\mathbb E_\epsilon\left[\exp\left(-\frac{\|x_t^a-\sqrt{\bar\alpha_t}x_0\|_2^2}{2(1-\bar\alpha_t)}\right)\right].
\end{aligned}}\tag{42}$$

作者由此解释 ADBM 相比 DiffPure 更可能将对抗样本恢复至干净样本分布，从而结束定理 2 的证明。

> **研读注释（非原文补充条件）：** 式 (41) 只比较了期望范数；一般情况下，仅凭 $\mathbb E[X]<\mathbb E[Y]$ 并不能立即推出 $\mathbb E[e^{-X^2}]>\mathbb E[e^{-Y^2}]$。如果将式 (42) 作为严格数学证明使用，应核验高斯随机变量与均值平移的额外性质、分布和归一化条件。这是对原文论证强度的提醒，并非修改作者的结论。

## 附录 D：额外的实验设置

### D.1 ADBM 的其他训练设置

ADBM 的代码实现部分参考了 Song 等人（2021）的原始扩散模型实现。在采用预训练 checkpoint 进行微调时，作者遵照该实现，使用正文式 (9) 的连续时间版本。其含义与离散形式基本一致，区别在于式 (9) 中的 $t$ 在此成为连续值，而不再是离散整数时间步。

模型使用 **Adam** 优化器（Kingma 与 Ba，2015），同时对模型参数采用**指数移动平均**（EMA），移动平均率为 **0.999**。各数据集的训练批量大小分别为：SVHN 与 CIFAR-10 采用 **128**；Tiny-ImageNet 采用 **112**；由于显存限制，ImageNet-100 采用 **64**。所有实验均在 **PyTorch 1.12.1**、**CUDA 11.3** 软件环境中，以 **4 块 NVIDIA RTX 3090** 显卡运行。

### D.2 自适应攻击的更多配置

在评估净化方法时，作者采用具有期望变换（EOT）的 PGD 自适应攻击。对于 $\ell_\infty$、$\ell_1$ 和 $\ell_2$ 威胁模型，PGD 的**步长**依次设为 **0.007、0.5、0.005**。对于 $\ell_1$ 攻击，另将**稀疏程度**设为 **0.95**。

由于完整梯度的自适应攻击评估耗时较高，作者遵循 Nie 等人（2022）的设置：从测试集中随机抽取 **512 张**图像组成子集，对每种配置独立运行 **3 次**，报告平均准确率及其标准差；在部分表格中为了简洁省略标准差。

## 附录 E：其他评价结果

### E.1 CIFAR-10 上不同攻击算法的比较

评估随机性预处理防御时，使用攻击名称相同，并不意味着具有相同的攻击强度。因此作者首先对比了 **20 个 EOT 采样样本的 PGD** 与 **使用同样 EOT 样本数、完整梯度的 AutoAttack**。两者主要区别在于 AutoAttack 会自动调整步长，而随机预处理可能影响这种步长调节的有效性。作者的实验证实，在所测试的净化器上，**PGD+EOT（完整梯度）反而更强**，所以没有简单地把 AutoAttack 的结果当作净化器鲁棒性的下界。

### 表 A2｜DiffPure 在 CIFAR-10 上经不同完整梯度自适应攻击评估的准确率（%）

| 攻击方法 | 干净准确率 | $\ell_\infty$ 鲁棒准确率 | $\ell_1$ 鲁棒准确率 | $\ell_2$ 鲁棒准确率 | 平均鲁棒准确率 |
|---|---:|---:|---:|---:|---:|
| PGD + EOT（完整梯度） | 92.5 ± 0.5 | 42.2 ± 2.1 | 44.3 ± 1.3 | 60.8 ± 2.3 | 49.1 ± 1.7 |
| AutoAttack + EOT（完整梯度） | — | 62.70 | 53.91 | 63.87 | 60.16 |

注：“—”表示源表在该行未单独列出干净准确率，不是零值。

此外，作者又采用两个基于优化的攻击：**C&W**（Carlini 与 Wagner，2017）与 **DeepFool**（Moosavi-Dezfooli 等，2016）。两个攻击均使用原始 $\ell_2$ 约束设置，迭代步数 **1,000**，EOT 样本数 **20**；实现来自 `torchattacks` 标准库（https://github.com/Harry24k/adversarial-attacks-pytorch）。与表 A2 的 $\ell_2$ 结果一起整理为表 A3。

### 表 A3｜CIFAR-10 中不同 $\ell_2$ 完整梯度攻击下的鲁棒准确率（%）

| 净化方法 | C&W + EOT | DeepFool + EOT | AutoAttack + EOT | PGD + EOT（本文配置） |
|---|---:|---:|---:|---:|
| DiffPure | 74.8 | 78.3 | 63.9 | **60.8** |
| ADBM（本文） | 78.3 | 84.8 | 66.8 | **63.3** |

对防御方法而言，准确率越低说明相应攻击越强。因此表中 **PGD+EOT** 是四种攻击里最具破坏性的配置，即使其迭代次数少于 C&W 或 DeepFool。且无论采用哪种攻击评估，ADBM 的鲁棒准确率均高于 DiffPure。作者据此选择：**对抗训练（AT）模型主要使用 AutoAttack；净化（AP）模型主要使用 PGD+EOT 来评估最坏情形鲁棒性**。

### E.2 不同数据集的白盒攻击补充实验

#### SVHN

表 A4 汇总了 SVHN 在三种范数攻击下的准确率。分类器为 WRN-28-10；对于净化器，在网络前增加 UNet。AT 与 AP 的类别指 **Adversarial Training（对抗训练）** 和 **Adversarial Purification（对抗净化）**。

### 表 A4｜SVHN 上白盒自适应攻击防御准确率（%）

| 架构 | 方法 | 类型 | 干净准确率 | $\ell_\infty$ | $\ell_1$ | $\ell_2$ | 平均 |
|---|---|---|---:|---:|---:|---:|---:|
| WRN-28-10 | Vanilla | — | 98.11 | 0.19 | 0.02 | 0.03 | 0.08 |
| WRN-28-10 | Rade 等（2022） | AT | 94.46 | 52.65 | 0.16 | 6.76 | 19.86 |
| WRN-28-10 | Yang 等（2023） | AT | 93.00 | 52.70 | 0.04 | 3.27 | 18.67 |
| WRN-28-10 | Wang 等（2023） | AT | 95.56 | 64.00 | 0.14 | 5.07 | 23.07 |
| UNet + WRN-28-10 | DiffPure（Nie 等，2022） | AP | 93.9 ± 0.7 | 39.7 ± 2.2 | 46.1 ± 2.1 | 63.3 ± 0.8 | 49.7 ± 1.7 |
| UNet + WRN-28-10 | **ADBM（本文）** | AP | **93.5 ± 0.8** | **47.9 ± 1.4** | **51.2 ± 0.6** | **65.7 ± 1.5** | **54.9 ± 1.1** |

在 SVHN 上，ADBM 对 $\ell_\infty$、$\ell_1$、$\ell_2$ 攻击的平均鲁棒准确率是 **54.9%**，高于 DiffPure 的 **49.7%**，差值为 **5.2 个百分点**。针对某一范数训练的 AT 虽然可能在该范数下较强，但对未见 $\ell_1$、$\ell_2$ 威胁的表现明显较弱；原论文称 ADBM 的平均值比这些 AT 方案高 **31.8 个百分点**（针对其所选对比口径）。

#### Tiny-ImageNet

Tiny-ImageNet 的实验设置基本遵循 CIFAR-10，但 $\ell_\infty$ 的攻击预算设置为 $\epsilon_\infty=4/255$，这是此数据集常用的威胁范围。

### 表 A5｜Tiny-ImageNet 上白盒自适应攻击防御准确率（%）

| 架构 | 方法 | 类型 | 干净准确率 | $\ell_\infty$ | $\ell_1$ | $\ell_2$ | 平均 |
|---|---|---|---:|---:|---:|---:|---:|
| WRN-28-10 | Vanilla | — | 69.49 | 0.06 | 2.09 | 0.08 | 0.74 |
| WRN-28-10 | Rade 等（2022） | AT | 50.94 | 29.13 | 20.15 | 24.54 | 24.61 |
| WRN-28-10 | Yang 等（2023） | AT | 50.89 | 27.02 | 17.79 | 23.29 | 22.70 |
| WRN-28-10 | Wang 等（2023） | AT | 57.59 | 38.41 | 10.73 | 27.21 | 25.45 |
| UNet + WRN-28-10 | DiffPure（Nie 等，2022） | AP | 58.0 ± 1.7 | 24.8 ± 1.8 | 44.3 ± 0.3 | 32.9 ± 1.1 | 34.0 ± 0.8 |
| UNet + WRN-28-10 | **ADBM（本文）** | AP | **59.6 ± 1.2** | **29.3 ± 1.7** | **46.0 ± 0.4** | **38.1 ± 1.3** | **37.8 ± 0.9** |

ADBM 的平均鲁棒准确率为 **37.8%**，比 DiffPure 的 **34.0%** 高 **3.8 个百分点**；其干净准确率 **59.6%** 也略高于 DiffPure 的 **58.0%**。

#### ImageNet-100

ImageNet-100 实验中，威胁预算分别设置为 $\epsilon_\infty=4/255$、$\epsilon_1=75$、$\epsilon_2=2$，与高分辨率 ImageNet-1K 常见的评估配置相近。作者选择 ResNet-50 架构，AT 基线来自在 ImageNet-1K 上训练的公开 checkpoint；为进行 100 类实验，将不属于 ImageNet-100 的 **900 个类别输出通道屏蔽**。ADBM 与 DiffPure 则采用 UNet + ResNet-50。

### 表 A6｜ImageNet-100 上白盒自适应攻击防御准确率（%）

| 架构 | 方法 | 类型 | 干净准确率 | $\ell_\infty$ | $\ell_1$ | $\ell_2$ | 平均 |
|---|---|---|---:|---:|---:|---:|---:|
| ResNet-50 | Liu 等（2023a） | AT | 78.8 | 47.2 | 3.6 | 25.0 | 25.3 |
| ResNet-50 | Debenedetti 等（2023） | AT | 79.5 | 50.3 | 3.9 | 23.8 | 26.0 |
| UNet + ResNet-50 | DiffPure（Nie 等，2022） | AP | 77.3 | 22.2 | 55.5 | 58.4 | 45.4 |
| UNet + ResNet-50 | **ADBM（本文）** | AP | **79.5** | **25.2** | **58.6** | **61.3** | **48.4** |

两组 AP 方法的平均鲁棒准确率分别为 **45.4%** 与 **48.4%**，ADBM 高 **3.0 个百分点**。由表 A5、A6，作者认为总体结论与 SVHN、CIFAR-10 的观察一致。

### E.3 已知威胁模型下的补充黑盒实验

作者进一步测试 CIFAR-10 上三种基于查询的黑盒攻击 **RayS、Square、SPSA**，以及一种基于迁移的黑盒攻击（Transfer）。所采用的设置与 SVHN 相似。

### 表 A7｜CIFAR-10：查询黑盒和迁移攻击下的准确率（%）

| 架构 | 方法 | 类型 | 干净准确率 | RayS | Square | SPSA | Transfer | 平均 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| WRN-70-16 | Vanilla | — | 97.02 | 6.64 | 2.44 | 1.37 | — | — |
| WRN-70-16 | Gowal 等（2020） | AT | 91.10 | 79.20 | 71.62 | 80.76 | 89.98 | 82.33 |
| WRN-70-16 | Rebuffi 等（2021） | AT | 88.54 | 73.91 | 69.35 | 75.82 | 87.64 | 79.05 |
| WRN-70-16 | Gowal 等（2021） | AT | 88.74 | 78.81 | 73.93 | 79.88 | 87.89 | 81.85 |
| WRN-70-16 | Wang 等（2023） | AT | 93.25 | 81.89 | 76.30 | 82.13 | 90.34 | 84.78 |
| UNet + WRN-70-16 | Yoon 等（2021） | AP | 87.93 | 74.22 | 72.17 | 68.55 | 84.28 | 77.43 |
| UNet + WRN-70-16 | DiffPure（Nie 等，2022） | AP | 92.51 | 90.92 | 90.53 | 90.33 | 90.16 | 90.89 |
| UNet + WRN-70-16 | **ADBM（本文）** | AP | **91.86** | **91.31** | **91.50** | **90.72** | **90.39** | **91.16** |

表 A7 表明，在这些黑盒威胁下，ADBM 平均达到 **91.16%**，略高于 DiffPure 的 **90.89%**，并优于所列对抗训练基线。由于与白盒自适应攻击设置不同，不能将这里超过 90% 的结果直接解释为相同约束下的白盒鲁棒准确率。

### E.4 超出范数限制的未见黑盒威胁

为了考察模型的攻击泛化性，作者又测试了四种先前未用于训练的威胁。其中，**PI-FGSM**（Gao 等，2020）与 **NCF**（Yuan 等，2022）属于类似局部补丁的攻击；**DiffAttack**（Chen 等，2023b）和 **DiffPGD**（Xue 等，2023）属于利用扩散模型的攻击。由于相关开源攻击代码原生支持的输入分辨率为 $224\times224$，这一组实验在 **ImageNet-100** 上执行。

### 表 A8｜ImageNet-100：未见黑盒威胁下的鲁棒准确率（%）

| 架构 | 防御方法 | 类型 | NCF | PI-FGSM | DiffAttack | DiffPGD |
|---|---|---|---:|---:|---:|---:|
| ResNet-50 | Liu 等（2023a） | AT | 3.8 | 26.3 | 21.5 | 29.4 |
| ResNet-50 | Debenedetti 等（2023） | AT | 11.2 | 29.4 | 28.5 | 49.8 |
| UNet + ResNet-50 | DiffPure | AP | 30.1 | 38.4 | 39.8 | 71.9 |
| UNet + ResNet-50 | **ADBM（本文）** | AP | **33.9** | **42.7** | **42.8** | **72.4** |

ADBM 在四类未见威胁下均优于 DiffPure 及所列 AT 基线，说明它对未见、非单纯范数受限攻击也表现出一定的泛化能力。不过该结论只覆盖所测试的四类攻击与对应设置。

### E.5 将 ADBM 迁移到新的分类器

为了检验模型的即插即用与跨模型泛化能力，作者首先利用 **WRN-70-16** 产生的对抗噪声来微调 ADBM，再直接把这一净化器作为 **WRN-28-10** 或 **ViT** 的输入预处理器，记作 **ADBM（Transfer）**。另训练两种直接匹配目标分类器的净化器，记作 **ADBM（Direct）**，与 DiffPure 比较。

### 表 A9｜CIFAR-10：净化器迁移至 WRN-28-10 或 ViT 后的鲁棒准确率（%）

| 方法 | 分类器 | $\ell_\infty$ | $\ell_1$ | $\ell_2$ | 平均 |
|---|---|---:|---:|---:|---:|
| DiffPure | WRN-28-10 | 42.4 | 60.3 | 43.8 | 48.8 |
| ADBM（Transfer） | WRN-28-10 | 45.1 | 61.7 | 52.0 | 52.9 |
| ADBM（Direct） | WRN-28-10 | 45.3 | 62.1 | 51.9 | 53.1 |
| DiffPure | ViT | 25.0 | 41.8 | 51.6 | 39.5 |
| ADBM（Transfer） | ViT | 28.9 | 46.7 | 54.1 | 43.2 |
| ADBM（Direct） | ViT | 30.9 | 48.4 | 56.1 | 45.1 |

使用源分类器 WRN-70-16 产生噪声训练的模型，在 WRN-28-10 上取得 **52.9%** 平均鲁棒准确率，与直接训练的 **53.1%** 接近；在 ViT 上分别达到 **43.2%** 与 **45.1%**。这一结果说明，在特定条件下，某个分类器上训练好的 ADBM 有望直接用于新分类器而无需再次训练。作者猜测这可能与攻击噪声在模型之间的**可迁移性**有关（Dong 等，2018）。

原文注脚：本文使用的 ViT checkpoint 来自 https://github.com/dqj5182/vit_cnn_cifar_10_from_scratch ，该模型在 CIFAR-10 上的干净准确率为 **90.6%**。

## 附录 F：ADBM 的推理成本

扩散净化的实际开销取决于反向采样步数。作者报告了使用单张 NVIDIA 3090 GPU、**batch size = 1** 的实际耗时如下。

### 表 A10｜不同数据集上反向采样步数对应的推理耗时（秒）

| 数据集 | 网络 | RS = 1 | RS = 2 | RS = 3 | RS = 4 | RS = 5 | RS = 100（原始 DiffPure） |
|---|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | UNet + WRN-70-16 | 0.060 | 0.099 | 0.152 | 0.189 | 0.248 | 4.420 |
| SVHN | UNet + WRN-28-10 | 0.052 | 0.095 | 0.139 | 0.182 | 0.229 | 4.349 |
| Tiny-ImageNet | UNet + WRN-28-10 | 0.056 | **0.010** | 0.149 | 0.195 | 0.232 | 4.407 |

表 A10 显示，在 CIFAR-10 上，从 100 次反向采样减少到 **1 次**，推理时间可由 **4.420 秒**缩短至 **0.060 秒**。作者指出 ADBM 在单步反向扩散下仍有较好效果，因而为一些实时场景提供了使用可能。

> **数据核验：** Tiny-ImageNet 的 `RS = 2` 原文显示为 **0.010 秒**，比 `RS = 1` 的 **0.056 秒**更短，与相邻趋势不一致。为满足“保留完整实验数值”的要求，表中**保留原文 0.010**，不擅自修改；建议核对 `assets/05/原稿-22.jpg`，并在复现实验时重新测量。

另一方面，与 DiffPure 相同，ADBM 在原分类器之外仍需额外参数。作者以 CIFAR-10 为例，**WRN-70-16 分类器约有 267M 参数**；作为净化器的 **DDPM++ continuous UNet 约有 104M 参数**。当前 UNet 架构主要从图像生成任务直接迁移而来；能否专门针对对抗净化设计更小、更高效的模型，仍是开放问题。作者将其留作后续研究方向。

## 附录 G：更广泛的社会影响

本文方法可以有效清除对抗扰动，但这种能力在某些情况下也可能被滥用。例如，一些“**有益用途的对抗扰动**”（adversarial for good）旨在帮助艺术家保护作品，防止他人未经授权利用其作品进行模仿；若恶意使用本方法清除这类保护性扰动，可能削弱由对抗噪声实现的版权保护效果（Liang 等，2023）。

另外，作者指出**对抗鲁棒性与隐私泄漏风险之间可能存在权衡**（Li 等，2024a）。尽管如此，作者总体认为，提高可信机器学习系统可靠性带来的积极影响超过其潜在负面影响。

---

## 原始排版核对与译稿说明

这份中文版以作者上传的 **23 页 ICLR 2025 论文 PDF** 为唯一翻译来源；参考文献的作者、标题、会议／期刊信息保持英文，便于精准检索。正文和附录依原有章节顺序编排，保留式 (1)—(42)、表 1—6、表 A1—A10，并重新组织为可检索的中文 Markdown；原图按使用位置插入。由于 PDF 的公式层与双栏版面存在符号、根号和换行风险，译稿内以“原文校勘提醒／数据核验”注明需要回看原版的地方，且**全部 23 页的原始页面图像**位于 `assets/05/原稿-01.jpg` 至 `assets/05/原稿-23.jpg`，便于逐式比对。
