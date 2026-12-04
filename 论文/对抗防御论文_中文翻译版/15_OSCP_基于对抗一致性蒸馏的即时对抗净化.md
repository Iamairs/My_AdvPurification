# 基于对抗一致性蒸馏的即时对抗净化

> **原题**：Instant Adversarial Purification with Adversarial Consistency Distillation  
> **作者**：Chun Tong Lei, Hon Ming Yam, Zhongliang Guo, Yifei Qian, Chun Pong Lau  
> **会议**：CVPR 2025，论文集页码 24331 起（用户上传版本 10 页）  
> **原文核验**：`assets/15/原文第01页.jpg`—`原文第10页.jpg`；原文图片已插入相应章节。  
> **译者说明**：本文件以原始 PDF 内容为准，数学符号、编号及实验数据不作实质性改写。原论文部分公式使用与描述不完全一致的符号，相关位置另作提示。

## 摘要

神经网络虽在诸多领域表现突出，却仍容易被微小对抗扰动误导。DiffPure 等基于扩散模型的净化方法具有良好的防御潜力，但其较大的计算开销限制实际应用。本文提出**一步受控净化（One Step Control Purification，OSCP）**框架，仅通过**一次神经函数评估（NFE）**完成扩散式对抗净化。方法由两个部分构成：训练目标**高斯对抗噪声蒸馏（Gaussian Adversarial Noise Distillation，GAND）**，以及推理流程**受控对抗净化（Controlled Adversarial Purification，CAP）**。GAND 通过修正自然图像流形与对抗图像流形在潜在空间中的不一致，缓解一致性蒸馏与对抗扰动之间的冲突；它使用 LoRA 等参数高效微调方式，减少完全微调的开销。CAP 使用从输入图像计算得到的不可学习边缘检测算子作为附加提示，阻止大净化步数条件下输出偏离原始图像外观。ImageNet 实验中，OSCP 的防御成功率/鲁棒准确率为 **74.19%**，单图净化约 **0.1 秒**，作者报告相较传统方法约 **100 倍加速**。

![图1：多步净化与 OSCP 的速度对比](assets/15/图1_一步净化对比.png)

*图 1（原文）：传统净化通常需要大量反向迭代，OSCP 只需一次 U-Net 推理；局部放大区域展示作者所强调的细节保留能力。*

## 1. 引言

深度神经网络（DNN）已经深刻改变计算机视觉，并在多种应用中取得前所未有的进展。然而，它们也存在重要安全弱点：攻击者只需对输入进行人眼难以感知的微小修改，就可能使模型产生严重错误的分类结果。虽然对抗样本有时也被用来防止 AI 滥用、保护知识产权或阻止未授权模型利用，但对抗操纵对高风险系统的可靠性仍构成实际威胁，特别是对公共安全与信息安全要求严格的应用。

为此，研究界主要提出对抗训练与对抗净化两种防御路径。对抗训练把扰动样本加入训练，通常需要预先了解攻击形式，因此对未知攻击的效果受到限制。对抗净化则针对输入样本本身消除扰动，不直接依赖某一攻击的专属训练，从而有望更好适应新出现的攻击。

扩散模型在对抗净化中表现突出：它们通过学习逐步去噪，把扰动图像带回自然数据分布，往往比传统 GAN 生成模型具有更好的训练稳定性与恢复能力。然而，反复调用去噪网络的过程耗时较长，不适用于实时安全系统等需要快速反馈的场景。因此，必须同时解决**净化效率**与**防御性能**两个问题。

本文引入 OSCP，以潜在一致性蒸馏加速净化骨干网络，实现单步推理。不过，作者发现普通扩散过程默认处理高斯噪声，而攻击引入的对抗扰动具有不同的分布：如果直接使用标准一致性蒸馏，模型并不一定学会消除这类扰动。因此，提出 GAND 作为第一项关键创新，通过专门构建“高斯噪声+对抗噪声”的蒸馏训练目标学习净化轨迹。

另一方面，在大净化强度下，生成模型可能恢复出与输入原图语义不同的图像，甚至导致模糊或实例特征丢失。为维持快速推理与图像保真度，本文提出 CAP：通过 ControlNet 接收由不可学习边缘检测器生成的视觉引导，而不是依赖可能被语义攻击操纵的文本描述。最终框架在单步 U-Net 推理中同时追求速度、扰动去除与语义保存。

论文贡献包括：提出面向对抗噪声的潜在一致性蒸馏目标 GAND；提出结合非学习型边缘提示的 CAP 推理流程；将二者合并为 OSCP，并在多类分类器和数据集上验证可迁移性与实时净化能力。

![图2：OSCP 总体流程](assets/15/图2_OSCP总体框架.png)

*图 2（原文）：左图表明对抗样本加噪后的潜在分布会偏离标准高斯，GAND 利用 LoRA 适应这种偏移；右图展示边缘检测提示、ControlNet 与预训练 LCM-U-Net 协同完成一次净化。*

## 2. 相关工作

### 2.1 对抗训练

对抗训练通过在学习过程中加入扰动样本增强模型对已知攻击的抵抗力 [21,53]，已被大量研究证明有效 [2,11]。但模型可能过度拟合训练所见的攻击形式，导致对新攻击的鲁棒性下降 [22]。近年有工作使用扩散模型合成更丰富的对抗样本 [12,46]，希望借助多样化训练缓解过拟合。

### 2.2 对抗净化

对抗净化早期使用 GAN [36]，后来随着扩散模型 [17,39,40] 的发展出现重大转变。DiffPure [32] 同时消除人为扰动和前向扩散加入的高斯噪声，并从 KL 散度缩小的角度给出理论说明。引导扩散等方法 [44,49] 进一步改善净化，但多次去噪步骤的计算开销仍是部署瓶颈。

### 2.3 扩散模型

扩散生成模型已经在文本生成图像、视频以及三维内容合成等领域展示强大能力。DDPM [17] 由两个马尔可夫过程构成：前向过程逐渐向样本叠加高斯噪声，逆向过程学习由噪声恢复原图。由于逆向采样是串行进行的，所需时间基本随去噪步数线性增长。

### 2.4 高效扩散模型

一致性模型（Consistency Models）[41] 通过学习同一生成轨迹上不同时间点输出的一致性，把图像生成缩短到少数几步。潜在一致性模型（LCM）[29] 将该思想应用到编码器—解码器潜在空间，加速进一步提高。LCM-LoRA [30] 使用低秩适配进行参数高效微调，减少蒸馏训练的可训练参数和开销。此外，ControlNet [51] 为 Stable Diffusion 提供可控条件输入，例如边缘图、人体姿态、素描和深度图，使生成结果可以受到特定视觉结构的指导。

## 3. 预备知识

### 3.1 扩散模型

在 DDPM 中，$\mathbf x_t$ 由初始图像 $\mathbf x_0$ 和高斯噪声 $\boldsymbol\epsilon$ 线性组合：

$$
\mathbf x_t=\sqrt{\bar\alpha_t}\mathbf x_0+\sqrt{1-\bar\alpha_t}\boldsymbol\epsilon,\quad
\boldsymbol\epsilon\sim\mathcal N(0,\mathbf I).\tag{1}
$$

其中 $\bar\alpha_t=\prod_{s=1}^{t}\alpha_s$，$\alpha_t=1-\beta_t$，$\beta_t$ 为预定义扩散方差日程。一步去噪表示为

$$
\hat{\mathbf x}_{t-1}=\frac{1}{\sqrt{\alpha_t}}
\left(\mathbf x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\boldsymbol\epsilon_{\boldsymbol\theta^*}(\mathbf x_t,t)\right)
+\sqrt{\beta_t}\boldsymbol\epsilon.\tag{2}
$$

噪声预测网络参数通过最小化预测噪声与真实噪声的均方误差获得：

$$
\boldsymbol\theta^*=\arg\min_\theta\mathbb E_{\mathbf x_0,t,\boldsymbol\epsilon}
\left[\|\boldsymbol\epsilon-\boldsymbol\epsilon_\theta(\mathbf x_t,t)\|_2^2\right].\tag{3}
$$

### 3.2 基于扩散的净化（DBP）

DiffPure [32] 使用正常逆扩散的一个子区间完成净化。对抗图像 $\mathbf x_{\rm adv}=\mathbf x+\boldsymbol\delta$ 的扰动 $\boldsymbol\delta$ 可由 $L_p$ 攻击或 AutoAttack 生成：

$$
\boldsymbol\delta=\arg\max_{\delta}\mathcal L(C(\mathbf x+\boldsymbol\delta),y).\tag{4}
$$

$C$ 是分类器，$y$ 是真实标签。净化先在预定义时间 $t^*<T$ 加噪：

$$
\mathbf x(t^*)=\sqrt{\bar\alpha(t^*)}\mathbf x+
\sqrt{1-\bar\alpha(t^*)}\boldsymbol\epsilon.\tag{5}
$$

然后从 $t^*$ 到 0 执行逆扩散，得到希望接近干净图像 $\mathbf x$ 的 $\hat{\mathbf x}^{0}_{\rm adv}$，并送入分类器。式 (5) 原稿写作 $\mathbf x$，而段落描述为对 $\mathbf x_{\rm adv}$ 加噪，此处保留原式，读者需对照原文判断。

### 3.3 一致性模型

由于传统扩散采样时间较长，一致性模型 [41] 试图通过预训练扩散模型蒸馏，实现 2—4 次 U-Net 前向调用的生成。LCM 在潜在空间用编码器 $\mathcal E$ 和解码器 $\mathcal D$ 代替直接像素运算。其一致性条件为

$$
f_\theta(\mathbf z_t,t)=f_\theta(\mathbf z_{t'},t'),\qquad\forall t,t'\in[0,T].\tag{6}
$$

函数可参数化为

$$
f_\theta(\mathbf z,\mathbf c,t)=c_{\rm skip}(t)\mathbf z+
 c_{\rm out}(t)\left(
 \frac{\mathbf z-\sqrt{1-\bar\alpha_t}\hat{\boldsymbol\epsilon}_\theta(\mathbf z,\mathbf c,t)}{\sqrt{\bar\alpha_t}}
 \right).\tag{7}
$$

其中 $c_{\rm skip}(t)$ 和 $c_{\rm out}(t)$ 为可微函数，满足 $c_{\rm skip}(\epsilon)=1$、$c_{\rm out}(\epsilon)=0$。使用 LoRA 进行蒸馏的 LCM-LoRA [30] 大幅减少可训练参数量和资源需求。

## 4. 提出的方法

该研究希望用潜在一致性蒸馏解决 DBP 推理慢的问题，实现一次前向净化。GAND 负责学习消除与普通高斯噪声分布不同的对抗噪声，CAP 负责保留原图语义信息。

### 4.1 一步受控净化 OSCP

将目标写为

$$
\begin{aligned}
\mathbf x_{\rm gt}&\simeq\hat{\mathbf x}^{0}_{\rm adv}
=\mathcal D\!\left(f(\mathcal E(\mathbf x_{\rm adv}),t^*)\right),\\
\text{s.t.}\qquad C(\mathbf x_{\rm gt})&=C(\hat{\mathbf x}^{0}_{\rm adv}).
\end{aligned}\tag{8}
$$

$\mathbf x_{\rm gt}$ 为真实干净图像，$\mathbf x_{\rm adv}$ 为对抗图像，$f$ 为潜在净化模型，$t^*$ 为预定义净化强度，$\mathcal E$、$\mathcal D$ 分别为预训练图像编码器、解码器。为便于叙述，记 $\mathbf z_{\rm adv}=\mathcal E(\mathbf x_{\rm adv})$。整体包含两个部分：训练高效骨干模型；设计非文本条件的净化推理流程。

### 4.2 高斯对抗噪声蒸馏（GAND）

GAND 将对抗训练与潜在一致性蒸馏融合，显式学习从**偏移后的高斯噪声分布**中同时去除高斯噪声与对抗扰动。原始 LCM 先将图像编码为 $\mathbf z=\mathcal E(\mathbf x)$，然后最小化

$$
\mathcal L(\theta,\theta^-;\Psi)
=\mathbb E_{\mathbf z,\mathbf c,n}\left[
 d\!\left(f_\theta(\mathbf z_{t_{n+k}},\mathbf c,t_{n+k}),
 f_{\theta^-}(\hat{\mathbf z}^{\Psi,\omega}_{t_n},\mathbf c,t_n)\right)\right].\tag{9}
$$

其中 $d$ 是距离度量，$\Psi$ 是 DDIM 概率流 ODE（PF-ODE）求解器，$\hat{\mathbf z}^{\Psi,\omega}_{t_n}$ 是从 $t_{n+k}$ 向 $t_n$ 积分得到的近似潜在状态：

$$
\begin{aligned}
\hat{\mathbf z}^{\Psi,\omega}_{t_n}\leftarrow\; &\mathbf z_{t_{n+k}}
+(1+\omega)\Psi(\mathbf z_{t_{n+k}},t_{n+k},t_n,\mathbf c)\\
&-\omega\Psi(\mathbf z_{t_{n+k}},t_{n+k},t_n,\varnothing).
\end{aligned}\tag{10}
$$

$\omega$ 是从 $[\omega_{\min},\omega_{\max}]$ 采样的引导尺度，$\varnothing$ 表示空条件。作者希望学习从“对抗+高斯”混合噪声回到自然图像的轨迹，让 $f_\theta(\mathbf z_{\rm adv}(t),\varnothing,t)=f_\theta(\mathbf z(t),\varnothing,t)=\mathbf z_\epsilon$。然而根据式 (7)，在 $t\to0$ 时 $f_\theta(\mathbf z_{\rm adv}(t),\varnothing,t)$ 会收敛到 $\mathbf z_{\rm adv}$，与干净轨迹之差趋近 $\boldsymbol\delta_{\rm adv}=\mathbf z_{\rm adv}-\mathbf z$，不满足期望的一致性关系。因此设计新的中间状态

$$
\mathbf z_t^*=\sqrt{\bar\alpha_t}\mathbf z+
\sqrt{1-\bar\alpha_t}(\boldsymbol\epsilon+\boldsymbol\delta_{\rm adv}).\tag{11}
$$

潜在空间对抗扰动由下式生成：

$$
\boldsymbol\delta_{\rm adv}=\arg\max_\delta
\mathcal L\left(C\left(\mathcal D(\mathcal E(\mathbf x)+\boldsymbol\delta)\right),\mathbf y\right).\tag{12}
$$

当 $t\to0$，$\mathbf z_t^*\to\mathbf z$；当 $t\to T$，$\mathbf z_t^*$ 向 $\boldsymbol\epsilon+\boldsymbol\delta_{\rm adv}$ 靠近。这样，模型在近零时刻以干净图像作为一致性目标，而不是把对抗残差直接带回输出，从而缓解标准蒸馏与对抗训练之间的冲突。由于不输入条件嵌入，作者删去求解器中的 $\omega$ 引导项，得到

$$
\hat{\mathbf z}^{\Psi}_{t_n}\leftarrow
\mathbf z_{t_{n+k}}+\Psi(\mathbf z_{t_{n+k}},t_{n+k},t_n,\varnothing).\tag{13}
$$

作者的目标是净化而非从纯噪声生成图像，因此只要求 LCM 在 $[0,t]$ 的较短区间上满足一致性，训练时采样 $n\sim\mathcal U[1,(N-k)/2]$，即仅覆盖时间步的前半部分。

受文献 [20] 启发，作者加入**清晰图像引导损失**（CIG），以确保蒸馏朝干净潜在编码靠近：

$$
\mathcal L_{\rm CIG}(\boldsymbol\theta)=
\mathbb E_{\mathbf z,n}\left[d(f_\theta(\mathbf z^*_{t_{n+k}},\varnothing,t_{n+k}),\mathbf z)\right].\tag{14}
$$

GAND 蒸馏损失为

$$
\begin{aligned}
\mathcal L_{\rm GAND}(\boldsymbol\theta,\boldsymbol\theta^-)=
\mathbb E_{\mathbf z,n}\big[&d(f_\theta(\mathbf z^*_{t_{n+k}},\varnothing,t_{n+k}),\\
&f_{\theta^-}(\hat{\mathbf z}^{\Psi}_{t_n},\varnothing,t_n))\big].
\end{aligned}\tag{15}
$$

总训练目标：

$$
\mathcal L_{\rm Total}(\boldsymbol\theta,\boldsymbol\theta^-)
=\mathcal L_{\rm GAND}(\boldsymbol\theta,\boldsymbol\theta^-)
+\lambda_{\rm CIG}\mathcal L_{\rm CIG}(\boldsymbol\theta).\tag{16}
$$

$\lambda_{\rm CIG}$ 用于让两项损失处于相近量级。作者进一步声称，当 GAND 损失可收敛到任意小值时，净化结果与干净图像的差也将任意小，并以此讨论推理时净化时间 $t$ 的选取；此处按原文呈现，不额外加强其成立条件。

**算法 1：GAND 训练（中文转写）**

```text
输入：数据集 X、标签 y、分类器 C、LCM fθ 及参数 θ、ODE 求解器 Ψ、距离 d
记号：LC = LCIG；LG = LGAND；t′ = tn+k
while 尚未收敛：
    从 X 中抽取 x，采样 n ~ U[1,(N-k)/2]
    z ← E(x)
    δadv ← argmaxδ L(C(D(z+δ)), y)                  (12)
    z*t′ ← sqrt(ᾱt′) z + sqrt(1-ᾱt′)(ε+δadv)      (11)
    ẑΨ_tn ← z*t′ + Ψ(z*t′,t′,tn,∅)                  (13)
    LG ← d(fθ(z*t′,∅,t′), fθ−(ẑΨ_tn,∅,tn))
    LC ← d(fθ(z*t′,∅,t′),z)
    LT ← LG + λCIG·LC                               (16)
    θ ← θ − η∇θ L(θ,θ−)
end while
```

### 4.3 受控对抗净化（CAP）

CAP 使用**视觉提示**而非文本条件，原因是文本提示可能受到图像描述语义攻击 [47] 的影响。作者选择不可学习的边缘检测器，在对抗输入上计算 Canny 边缘，作为更直接、稳定的几何引导。

![图 3：CAP 通过边缘提示控制净化](assets/15/图3_CAP边缘控制.png)

*图 3（原文）：CAP 使用对抗输入的边缘图控制一次性净化，从而尽可能保留输入语义。*

推理时先把对抗图像编码为 $\mathbf z_{\rm adv}=\mathcal E(\mathbf x_{\rm adv})$，采样 $\boldsymbol\epsilon\sim\mathcal N(0,\mathbf I)$，然后以固定强度 $t^*$ 对潜在编码正向加噪：

$$
\mathbf z_{\rm adv}(t^*)=\sqrt{\bar\alpha(t^*)}\mathbf z_{\rm adv}
+\sqrt{1-\bar\alpha(t^*)}\boldsymbol\epsilon.\tag{17}
$$

接着使用 GAND 蒸馏得到的 LCM，在 ControlNet 的边缘条件 $\mathbf c_{\rm ce}$ 下执行一次推理。作者为弱化输入中可能残存的对抗噪声，**去掉式 (7) 的 $c_{\rm skip}(t)\mathbf z$ 跳连项**，等效于 $c_{\rm skip}(t)\equiv0$，将修改后的模型记为 $f_\theta^-$：

$$
\begin{aligned}
\hat{\mathbf z}_{\rm adv}^{0}
&=f_\theta^-(\mathbf z_{\rm adv}(t^*),\mathbf c_{\rm ce},t^*)\\
&=c_{\rm out}(t)\left(
\frac{\mathbf z_{\rm adv}-\sqrt{1-\bar\alpha_t}
\hat{\boldsymbol\epsilon}_\theta(\mathbf z_{\rm adv},\mathbf c_{\rm ce},t)}{\sqrt{\bar\alpha_t}}
\right).
\end{aligned}\tag{18}
$$

最后使用图像解码器 $\mathcal D$ 得到 $\hat{\mathbf x}_{\rm adv}^{0}=\mathcal D(\hat{\mathbf z}_{\rm adv}^{0})$。原文在式 (18) 第一行使用 $\mathbf z_{\rm adv}(t^*)$，第二行却写 $\mathbf z_{\rm adv}$；上面遵照原稿保留这一差异，避免擅自改写。

## 5. 实验与结果

**训练设置。** 从使用 $\epsilon$ 预测的 Stable Diffusion v1.5 [34] 中蒸馏对抗 LCM。ImageNet 验证集前 10,000 张作测试，余下 40,000 张用于训练；统一缩放到 $512\times512$。GAND 训练 20,000 次、批量大小为 4、初始学习率 $8\times10^{-6}$、预热 500 步。采用 DDIM-Solver [39] 作为 $\Psi$，式 (13) 中跳步 $k=20$；对 ResNet-50 受害模型使用 PGD-10、$\epsilon=0.03$ 生成潜在扰动，$\lambda_{\rm CIG}=0.001$。作者认为 LoRA 已足以达到良好的性能，不必完整微调。

**攻击设置。** 在 ResNet-50/152、WideResNet、ViT-B、Swin-B 等网络上测试。PGD 使用 $L_\infty$ 预算 $\gamma\in\{4/255,16/255\}$，步长相应为 $\eta\in\{1/255,0.025\times16/255\}$；AutoAttack 取 $\gamma=4/255$。标准准确率是在带防御的干净样本上测得；鲁棒准确率是在带防御的对抗样本上测得；干净准确率则指没有防御时的干净测试表现。各实验固定随机种子以减少波动。

### 5.1 主要结果

**表 1：ImageNet 上的标准/鲁棒准确率（%）**

| 防御 | 攻击 | 标准准确率 | 鲁棒准确率 | 分类器 |
|---|---|---:|---:|---|
| 无防御 | 无目标 PGD-100 | 80.55 | 0.01 | ResNet-50 |
| 无防御 | AutoAttack | 80.55 | 0.00 | ResNet-50 |
| 无防御 | 随机目标 PGD-40 | 82.33 | 0.04 | ResNet-152 |
| Wang 等 [44] | 无目标 PGD-100 | 73.53 | 72.97 | ResNet-50 |
| Wang 等 [44] | 随机目标 PGD-40 | 78.10 | 77.86 | ResNet-152 |
| DiffPure [32] | AutoAttack | 75.77 | 73.02 | ResNet-50 |
| Amini 等 [1] | AutoAttack | 77.96 | 59.64 | ConvNeXt-L |
| Singh 等 [38] | AutoAttack | 77.00 | 57.70 | ConvNeXt-L |
| **OSCP** | 无目标 PGD-100 | **77.63** | **73.89** | ResNet-50 |
| **OSCP** | AutoAttack | **77.63** | **74.19** | ResNet-50 |
| **OSCP** | 随机目标 PGD-40 | **79.81** | **78.78** | ResNet-152 |

![表 1 原版图](assets/15/表1_主结果.png)

作者将 OSCP 定位为兼具对抗训练与净化特点的混合框架。在同一 GPU 上，作者报告完整评估约需 3 小时，而 GDMP [44] 约需 48 小时。在所报告的三种攻击下，OSCP 同时保持相对较高标准准确率与鲁棒准确率：对 PGD-100 和 AutoAttack 的鲁棒准确率分别比对应对照提高 0.92 和 1.17 个百分点；随机目标 PGD-40 从 77.86% 提至 78.78%。实验选 $t^*=200$ 为较合适的净化强度。

### 5.2 不同网络架构

尽管 GAND 的潜在对抗样本最初针对 ResNet-50 生成，作者还对其他网络进行迁移测试，缓解模型只记忆特定受害者的担忧。这些与后续 ImageNet 分析使用了测试集中的代表性 500 张样本。

**表 2：PGD-100、$\gamma=4/255$、$\eta=1/255$ 下跨网络评估（%）**

| 架构 | 无防御干净准确率 | 攻击成功率 ASR | 标准准确率 | 鲁棒准确率 |
|---|---:|---:|---:|---:|
| WRN-50-2 | 82.6 | 100 | 77.6 | 75.2 |
| ViT-B-16 | 81.6 | 100 | 78.2 | 71.6 |
| Swin-B | 83.6 | 100 | 79.2 | 77.8 |

### 5.3 自适应攻击

采用专门针对扩散净化的 Diff-PGD v2 [48]（$\gamma=8/255$、$\eta=2/255$）进行评估。作者指出，由于所用 LCM 在给定条件下为确定性模型，此处无需常用于随机净化防御的变换期望（EOT）估计。

**表 3：Diff-PGD-10 下各模型的鲁棒准确率（%）**

| 方法 | ResNet-50 | ResNet-152 | WRN-50-2 | ViT-B-16 | Swin-B | ConvNeXt-B |
|---|---:|---:|---:|---:|---:|---:|
| DiffPure ($t^*=100$) | 53.8 | 49.4 | 52.2 | 16.6 | 45.1 | 42.9 |
| OSCP ($t^*=250$) | 59.0 | 56.5 | 57.9 | 34.1 | 53.9 | 49.1 |

![表 3 原版图](assets/15/表3_扩散攻击.png)

其中 ViT-B-16 从 16.6% 提至 34.1%；ResNet-50、ResNet-152、WRN-50-2 分别提高 5.2、7.1、5.7 个百分点；Swin-B 和 ConvNeXt-B 分别提高 8.8、6.2 个百分点。

### 5.4 推理时间

**表 4：NVIDIA F40 上单张图像净化耗时**

| 方法 | 数据集 | $t^*$ | 时间（秒） |
|---|---|---|---:|
| GDMP | ImageNet | 250 | 约 9 |
| DiffPure | ImageNet | 150 | 约 11 |
| OSCP | ImageNet | 20/200/500/1000 | **约 0.1** |
| OSCP | CelebA-HQ | 20/200/500/1000 | **约 0.5** |

OSCP 的单次推理时间对净化强度 $t^*$ 不敏感；相比之下，传统多步扩散净化通常需要更多去噪调用，随步数增加而变慢。作者认为这一特性有助于视频、自动驾驶等对延迟敏感的应用。

### 5.5 人脸识别

对 CelebA-HQ 的 1000 张图像子集使用 $t^*=200$、ControlNet 控制尺度 0.8，并直接使用在 ImageNet 训练的 GAND 权重。攻击为有目标 PGD，尝试使 ArcFace (AF)、FaceNet (FN)、MobileFaceNet (MFN) 将人脸识别为指定目标。防御目标是让净化结果与目标身份的特征余弦相似度低于识别阈值。

**表 5：CelebA-HQ 在有目标 PGD-10 下的鲁棒准确率（%）**

| 方法 | ArcFace | FaceNet | MobileFaceNet |
|---|---:|---:|---:|
| 无防御 | 0.0 | 0.3 | 0.0 |
| GaussianBlur ($\sigma=7$) | 2.8 | 51.4 | 2.8 |
| Das 等 [7] ($n=60$) | 17.3 | 84.1 | 27.6 |
| CAP（仅控制提示） | 83.4 | 97.8 | 82.8 |
| OSCP（GAND+CAP） | **86.8** | **97.8** | **84.9** |

ImageNet 的 GAND 权重在 CelebA-HQ 人脸任务中仍表现出一定的跨域增益：ArcFace 从 83.4% 提升到 86.8%，MobileFaceNet 从 82.8% 提升到 84.9%。

### 5.6 图像质量评估

使用 ImageNet 测试集中的 1000 张图像，在相同 $t^*=250$ 下用 LPIPS、PSNR、SSIM 比较 DiffPure 与 OSCP。PSNR 表示整体失真，SSIM 表示结构一致性，LPIPS 衡量感知距离。

**表 6：净化图像质量指标，$\epsilon=8/255$**

| 对比图像 | LPIPS↓ | PSNR↑ | SSIM↑ |
|---|---:|---:|---:|
| $\mathrm{IQA}(x,x_{\rm adv})$ | 0.1547 | 34.21 | 0.8906 |
| $\mathrm{IQA}(x,x_{\rm ours})$ | 0.2370 | 24.13 | 0.7343 |
| $\mathrm{IQA}(x,x_{\rm DiffPure})$ | 0.2616 | 24.11 | 0.7155 |

同为净化输出，与 DiffPure 相比 OSCP 的 LPIPS 从 0.2616 降至 0.2370，PSNR 从 24.11 提至 24.13，SSIM 从 0.7155 提至 0.7343。值得注意的是，原始对抗图像与干净图之间的像素/感知距离指标反而可能优于两种净化结果，这与“净化=逐像素更接近原图”并不等价。

![图 4：OSCP 与 DiffPure 的视觉效果](assets/15/图4_GAD定性图.png)

*图 4（原文）：(a) 干净输入；(b) 对抗输入；(c) DiffPure 结果；(d) OSCP 结果。*

### 5.7 消融实验

在 ImageNet 测试集 500 张子集上调整控制尺度，发现 0.8 较适合。组件消融结果表明，只有 GAND 时鲁棒准确率增加不大，只有 CAP 时干净准确率与鲁棒准确率已有改善；二者一起使用最有效。

**表 7：CAP 与 GAND 消融（PGD-100，%）**

| CAP | GAND | 标准准确率 | 鲁棒准确率 |
|---|---|---:|---:|
| × | × | 75.0 | 72.4 |
| × | ✓ | 74.0 | 72.6 |
| ✓ | × | 77.0 | 73.2 |
| ✓ | ✓ | **76.8** | **75.0** |

![图 5：控制尺度与准确率关系](assets/15/图5_净化步数曲线.png)

*图 5（原文）：不同 ControlNet 控制尺度下的标准准确率与鲁棒准确率；原文图注提及净化步数 $t^*$，横轴则标注 control scale，存在文字不一致。*

**表 8：是否保留 $c_{\rm skip}(t)z_t$，500 张 ImageNet、PGD-100、$\gamma=8/255$，%**

| 跳连项 | 指标 | $t^*=20$ | 60 | 100 | 200 | 250 |
|---|---|---:|---:|---:|---:|---:|
| 删除 | 鲁棒 | 43.4 | 56.0 | 59.4 | 66.4 | 68.4 |
| 删除 | 标准 | 81.2 | 81.4 | 81.2 | 79.2 | 76.6 |
| 保留 | 鲁棒 | 44.2 | 54.8 | 60.4 | 66.0 | 67.8 |
| 保留 | 标准 | 81.2 | 81.4 | 81.2 | 79.2 | 76.6 |

在较大的 $t^*$ 下，删除跳连项取得更高的鲁棒准确率，因此作者最终采用无跳连形式；这与跳连将对抗输入直接泄露到输出的解释一致。

**表 9：不同蒸馏训练时间范围，AutoAttack $\gamma=8/255$，$t^*=200$，%**

| 指标 | $\frac{N-k}{4}$ | $\frac{N-k}{2}$ | $\frac{3(N-k)}{4}$ | $N-k$ |
|---|---:|---:|---:|---:|
| 鲁棒 | 74.0 | **74.3** | 73.7 | 73.6 |
| 标准 | 78.8 | **79.4** | 79.1 | 79.1 |

这表明训练时集中在较小时间步区间就足以获得较好的净化表现。

## 6. 结论与讨论

本文提出 OSCP，应对扩散净化中的效率与语义保持两项核心挑战。GAND 把预训练扩散模型的知识转移到可高效推理的潜在一致性骨干中，使一次调用也能实现稳健防御；CAP 则采用不可学习的边缘检测作为控制信号，保留输入图像的语义与外观。ImageNet 实验报告对强攻击的鲁棒准确率为 74.19%，每次净化约 0.1 秒，作者认为相较部分既有扩散净化方法有约百倍加速。跨分类器与人脸识别实验验证了适用性，消融实验则说明 GAND 与 CAP 的组合优于单独使用。未来可研究自适应净化强度和其他控制条件，以进一步适应实时防御需求。

## 参考文献（原文保留）

本论文原文参考文献位于第 9—10 页，共 53 条编号文献。考虑到作者姓名、刊物名、会议名及 DOI 属于书目元数据，保留英文原版页面，避免双栏文字抽取造成错序。

![参考文献第9页](assets/15/原文第09页.jpg)

![参考文献第10页](assets/15/原文第10页.jpg)

---

**核验索引：** 原稿 10 页全部保存于 `assets/15/`。本译文保留了方法式 (1)—(18)、算法 1 以及实验表 1—9。参考文献书目仍为原文，并非中文翻译。


<details>
<summary>展开全部 10 页原文核验底稿</summary>

**原文第 1 页**

![原文第 1 页](assets/15/原文第01页.jpg)

**原文第 2 页**

![原文第 2 页](assets/15/原文第02页.jpg)

**原文第 3 页**

![原文第 3 页](assets/15/原文第03页.jpg)

**原文第 4 页**

![原文第 4 页](assets/15/原文第04页.jpg)

**原文第 5 页**

![原文第 5 页](assets/15/原文第05页.jpg)

**原文第 6 页**

![原文第 6 页](assets/15/原文第06页.jpg)

**原文第 7 页**

![原文第 7 页](assets/15/原文第07页.jpg)

**原文第 8 页**

![原文第 8 页](assets/15/原文第08页.jpg)

**原文第 9 页**

![原文第 9 页](assets/15/原文第09页.jpg)

**原文第 10 页**

![原文第 10 页](assets/15/原文第10页.jpg)

</details>
