# Divide and Conquer: Heterogeneous Noise Integration for Diffusion-based Adversarial Purification

Gaozheng Pei<sup>1</sup> Shaojie Lyu<sup>2</sup> Gong Chen<sup>2</sup> Ke Ma<sup>1*</sup> Qianqian Xu<sup>3</sup> Yingfei Sun<sup>1</sup> Qingming Huang<sup>3,4,5∗</sup> <sup>1</sup>School of Electronic, Electrical and Communication Engineering, UCAS <sup>2</sup> Tencent Corporate <sup>3</sup> Key Laboratory of Intelligent Information Processing, Institute of Computing Technology, CAS <sup>4</sup>School of Computer Science and Technology, UCAS <sup>5</sup>Key Laboratory of Big Data Mining and Knowledge Management, UCAS peigaozheng23@mails.ucas.ac.cn, {shaojielv,natchen}@tencent.com xuqianqian@ict.ac.cn, {make,yfsun,qmhuang}@ucas.ac.cn 

## Abstract

Existing diffusion-basedpurification methods aim to disrupt adversarial perturbations by introducing a certain amount of noise through a forward diffusion process, followed by a reverse process to recover clean examples. However, this approach is fundamentally flawed: the uniform operation of the forward process across all pixels compromises normal pixels while attempting to combat adversarial perturbations, resulting in the target model producing incorrect predictions. Simply relying on low-intensity noise is insufficient for effective defense. To address this critical issue, we implement a heterogeneous purification strategy grounded in the interpretability of neural networks. Our method decisively applies higher-intensity noise to specific pixels that the target model focuses on while the remaining pixels are subjected to only low-intensity noise. This requirement motivates us to redesign the sampling process of the diffusion model, allowing for the effective removal of varying noise levels. Furthermore, to evaluate our method against strong adaptative attack, our proposed method sharply reduces time cost and memory usage through a single-step resampling. The empirical evidence from extensive experiments across three datasets demonstrates that our method outperforms most current adversarial training and purification techniques by a substantial margin. Code is available at https://github.com/ GaozhengPei/Purification. 

## 1. Introduction

Adversarial perturbations [9], which are often imperceptible to humans, can significantly alter the predictions of neural networks. To address these risks [21–23, 32], various defense mechanisms have been proposed. One common approach is adversarial training [18, 37, 45], which involves generating adversarial samples according to a specific attack method before the test phase and then retraining the model to improve its robustness. However, this approach often struggles to defend against unknown attacks. Another technique, known as adversarial purification [17, 27, 30, 38, 40, 44], seeks to remove perturbations from adversarial examples during the test phase. This approach does not rely on any assumptions about the attack methods and eliminates the overhead of repetitive training. Its flexibility and strong generalization have drawn increasing interest. In recent years, diffusion models [16, 29] have garnered attention due to their impressive denoising abilities and capacity to generate high-quality images, making them a promising option for adversarial purification. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/86acf7c7-4a9f-4d0a-9f92-9da56e8605b3/75d66a82f1eadc29d0c781cceb0a45955b0eb0d3cbdd98d199db517f0acd5392.jpg)



Figure 1. When the noise added to adversarial samples is minimal (top), the adversarial perturbations remain intact and cannot be removed. On the other hand, if the noise intensity is excessive (bottom), it can distort the semantic information. Our approach employs an attention mask to introduce varying intensities of noise across different areas (middle). This technique effectively strikes a balance between preserving semantic information and mitigating adversarial perturbations.


Existing diffusion-based adversarial purification methods [3, 30, 40, 44] follow the traditional forward process which attempts to add uniform noise across different regions of the images and then recover the clean images through reverse process. From Figure 1 we can observe that such a manner can not balance eliminating perturbations and preserving semantic information. If the added noise is intense, it will remove the adversarial perturbations but damage the semantic information, causing the wrong prediction of both natural and adversarial examples. In contrast, if the noise intensity is weak, it may not effectively purify the adversarial perturbations, resulting in a successful evasion attack. Therefore, how to achieve a good balance between the elimination of adversarial perturbations and the preservation of semantic information remains challenging. 

In this paper, we propose a novel diffusion-based adversarial purification method from the perspective of neural network interpretability. During making decisions, the neural network spontaneously allocates varying levels of attention to different regions of the image. This phenomenon inspired us to use attention maps as a prior guided diffusion model to impose heterogeneous noise on different regions of an image as forward process. By eliminating adversarial perturbations in the critical areas through high-intensity noise, we can substantially mitigate their effect on the prediction of the target model. Conversely, for regions that receive less attention, we introduce low-intensity noise to preserve as much semantic information as possible in the original image. To recover a clean image from one containing heterogeneous noise, we design a two-stage denoising process in accordance with the attention map as a reverse process of the diffusion model. Specifically, if the sampling timestep falls between two different noise levels, we apply inpainting techniques to remove localized high-intensity noise. If the current timestep is below that of the smaller noise level, we use the standard denoising process to remove global weak noise. Additionally, by replacing multistep resampling with an improved single-step resampling approach, this strategy results in a 90% reduction in both time consumption and GPU memory usage enables evaluate our method against strong adaptive attacks. Overall, our contributions can be summarized as follows: 

• We propose a novel forward process that adds noise of varying intensities based on the classifier’s attention to different regions, achieving a balance between preserving semantic information and eliminating adversarial perturbations. 

• To recover the clean samples, we design a two-stage denoising process: at a larger timestep, we convert it into an inpainting problem to remove localized strong noise, and at a smaller timestep, we apply a standard sampling process to eliminate global weak noise. 

• To evaluate our method against strong adaptive attacks. We replace the multi-step resampling with an improved single-step resampling, this not only achieves harmonious image generation but also significantly reduces time cost and memory usage. 

• Extensive experiments on three datasets show that our method outperforms other methods by a promising improvement against various adversarial attacks. 

## 2. Related Work

Adversarial purification aims to remove adversarial perturbations from samples at test phase before feeding them into classifier model. Adversarial purification methods can be broadly divided into two categories: training-based methods, which require training on the dataset, and diffusion based methods which doesn’t require training and is not necessary to access the training dataset. 

## 2.1. Training-Based Adversarial Purification

[41] shows empirically that adversarial examples mainly lie in the low probability regions of the training distribution and move them back towards the training distribution. [36] first models the distribution of clean samples and then attempts to find the closest sample within the clean sample distribution to the adversarial example during inference. [28] generates perturbed images using Self-supervised Perturbation (SSP) attack that disrupts the deep perceptual features and projects back the perturbed images close to the perceptual space of clean images. [52] propose to learn generalizable invariant features across attacks via encoder by playing zero-sum game and reconstruct the original image via decoder. [24] disrupt dversarial perturbations structure through random transform and reconstruct the image using a purifier model. [42] experimentally show that FGSM-AT networks overfit to unknown adversarial examples attacked again by FGSM. In the test phase, adversarial examples are fed to classifier after performing FGSM ”purification”. However, these methods require training using the training dataset, which is very time-consuming and lacks generalizability. 

## 2.2. Diffusion-Based Adversarial Purification

[49] show that an EBM trained with Denoising Score-Matching can quickly purify attacked images within a few steps. [30] first diffuse samples with a small amount of noise and then recover the clean image through a reverse generative process. The paper also theoretically proves that the time step cannot be too large or too small. [44] proposes to use the adversarial image as guidance in the reverse process which encourages the purified image is consistent with the original clean image. [47] gets multiple reversed samples via multiple runs of denoising. Then the samples are passed into the classifier, where the final prediction is obtained through classifier voting. [3] design the forward process with the proper amount of Gaussian noise added and the reverse process with the gradient of contrastive loss as the guidance of diffusion models for adversarial purification. However, adding noise of the same intensity to different regions of the images, these methods is difficult to balance preserving semantic information and eliminating adversarial perturbations. 

## 3. Methodology

Given an example $( { \pmb x } , { \pmb y } )$ , an adversary can create a small perturbation to generate an adversarial example $\mathbf { \Delta } \mathbf { x } _ { a d v }$ such that the classifier f makes an incorrect prediction: $y \ne$ ${ \pmb f } ( { \pmb x } _ { a d v } )$ . Existing diffusion-based purification methods obtain a noisy image ${ \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf } { \mathbf { } } { \mathbf { } } { \mathbf } { } \mathbf { }  { \mathbf { } \mathbf { } } { \mathbf { } \mathbf { } } { \mathbf } { \mathbf { } } { \mathbf } { \mathbf { } } { \mathbf } { \mathbf } { } \mathbf { } \mathbf { } \mathbf { } \mathbf { }  { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf \mathbf { } \mathbf { } \mathbf { } \mathbf \mathbf { } \mathbf { } \mathbf  { \mathbf \mathbf { } \mathbf } { \mathbf } \mathbf { \mathbf } \mathbf$ at timestep t through the forward process and then recover the clean (or purified) image xˆ through the reverse process. And we hope $\pmb { f } ( \hat { \pmb { x } } ) = \pmb { f } ( \pmb { x } )$ From the theoretical analysis of [30], the timestep t should satisfy: 1) t should be large enough to eliminate perturbations. 2) t should be small enough that xˆ still maintains semantic consistency with x. We find that these two objectives are contradictory. 

Motivated by the interpretability of neural networks, the attention map is primarily used to encode the input spatial regions that the network focuses on most when making output decisions, such as in image classification. This suggests that, for an adversarial example, adversarial perturbations in the regions where the classifier focuses most significantly contribute to causing the target classifier to make incorrect predictions. The attention maps for each layer of the target classifier can be obtained with a single forward propagation Therefore, we propose introducing high-intensity noise to eliminate adversarial perturbations of the regions with more attention value and applying low-intensity noise to the remaining area to preserve as much semantic information as possible. 

## 3.1. Heterogeneous Forward Process

For the adversarial example $\mathbf { \Delta } \mathbf { x } _ { a d v }$ at timestep $t \ = \ 0$ , i.e., ${ \pmb x } ( 0 ) = { \pmb x } _ { a d v }$ , we can obtain the noisy images at timestep t<sub>l</sub> and $t _ { s }$ with $t _ { l } > t _ { s }$ as follows: 

$$
\pmb {x} (t _ {l}) = \sqrt {\overline {{\alpha}} (t _ {l})} \cdot \pmb {x} _ {a d v} + \sqrt {1 - \overline {{\alpha}} (t _ {l})} \cdot \pmb {\epsilon},\tag{1a}
$$

$$
\pmb {x} (t _ {s}) = \sqrt {\overline {{\alpha}} (t _ {s})} \cdot \pmb {x} _ {a d v} + \sqrt {1 - \overline {{\alpha}} (t _ {s})} \cdot \pmb {\epsilon},\tag{1b}
$$

where $\{ \sqrt { \overline { { \alpha } } ( t ) } \}$ is a series of given parameters and $\epsilon \sim$ $\mathcal { N } ( 0 , \pmb { I } )$ The clean (or purified) images $\hat { \mathbf { \mathscr { x } } } _ { t _ { l } }$ and $\hat { \pmb { x } } _ { t _ { \pmb { \imath } } }$ s can be obtained through the normal reverse process [16, 30]. For the smaller timestep $t _ { s }$ , the recovered image $\hat { \pmb { x } } _ { t _ { s } }$ retains certain adversarial perturbation, resulting in $f ( { \pmb x } _ { a d v } ) ~ =$ $\pmb { f } ( \hat { \pmb { x } } _ { t _ { s } } ) \neq \pmb { f } ( \pmb { x } )$ . Conversely, at the larger timestep $t _ { l } ,$ , the clean image $\hat { \boldsymbol { x } } _ { t _ { l } }$ loses critical semantic information, leading to ${ \pmb f } ( { \pmb x } _ { a d v } ) \neq { \pmb f } ( \hat { \pmb x } _ { t _ { l } } ) \neq { \pmb f } ( { \pmb x } )$ . To effectively aggregate the differing impacts on various regions of the images at distinct timesteps, we construct an attention mask to integrate (1a) and (1b). 

Consider a neural network that consists of M blocks $( e . g .$ ResNet-50 [14] consists of 4 blocks). For m-th block, we extract the output of the last activation function $( e . g .$ . Relu [8] or Swish [33]) as follows: 

$$
\boldsymbol {G} _ {m} = \left(\sum_ {i = 1} ^ {C _ {m}} | \boldsymbol {A} _ {m i} | ^ {p}\right) ^ {\frac {1}{p}} \in \mathbb {R} ^ {H _ {m} \times W _ {m}}, m \in [ M ],\tag{2}
$$

where $p \in  { \mathbb { N } } , C _ { m } , H _ { m } , W _ { m }$ are the dimension of channels, height, and width respectively, $A _ { m }$ denotes the activation of m-th block and $A _ { m i }$ denotes the i-th slice of $A _ { m }$ along the channel dimension. Then we apply interpolation techniques to ensure it matches the original image size. By upsampling $G _ { m }$ with bilinear function Bi(·), we obtain attention map of m-th block: 

$$
\mathrm{AM} _ {m} = \phi (\mathrm{Bi} (\boldsymbol {G} _ {m})),\tag{3}
$$

where $\phi ( \cdot )$ is the spatial softmax operation. Moreover, we build the attention mask with all attention maps $\left\{ \mathsf { A M } _ { m } \right\}$ : 

$$
\mathcal {M} = \bigcup_ {m = 1} ^ {M} \mathbb {I} \left[ \mathrm{AM} _ {m} > \tau \right]\tag{4}
$$

where I [·] is the Iverson bracket and τ is the threshold to distinguish important and ordinary regions. With the attention mask M and two noisy images from Eq.(1), $\pmb { x } ( t _ { s } ) , \pmb { x } ( t _ { l } ) , t _ { s } < t _ { l }$ , the result of the proposed heterogeneous forward process is 

$$
\boldsymbol {x} (t _ {l}, t _ {s}) = \boldsymbol {x} (t _ {l}) \odot \mathcal {M} + \boldsymbol {x} (t _ {s}) \odot (1 - \mathcal {M}),\tag{5}
$$

where ⊙ is the Hadamard product. 

## 3.2. Heterogeneous Denoising Process

To recover the clean image from (5), we design a two-stage denoising process. For the current timestep t, we consider the following two cases: 

Stage 1 $( t _ { s } < t < t _ { l } )$ When the current timestep t lies between $t _ { s }$ and $t _ { l }$ . For the pixels inside the attention mask $\mathcal { M } .$ , they should be predicted from the previous timestep $t + 1$ . But for the pixels outside the attention mask M, they can be obtained by further adding noise forward from (5). Therefore, this case can be viewed as an inpainting problem [25]. For the image regions outside the attention mask $\mathcal { M } ,$ since only the forward process is involved. Therefore, we can get the pixel value of these regions at timestep t equivalently as follows: 

$$
\pmb {x} (t) ^ {k n o w n} = \sqrt {\overline {{\alpha}} (t)} \pmb {x} _ {a d v} + \sqrt {1 - \overline {{\alpha}} (t)} \pmb {\epsilon}.\tag{6}
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/86acf7c7-4a9f-4d0a-9f92-9da56e8605b3/5e917093934345788a23c16a9f9d5d3494744b1caaa04945e57ab38fcc2d928f.jpg)



Figure 2. Pipeline of our method. Given an adversarial image, we extract the attention maps of each block during the forward propagation of the classifier, and construct an attention mask M. We then execute the denoising process of the diffusion model we designed. It can be seen that the samples purified by our method can be correctly classified.


For the image regions within the attention mask, the pixel value of these regions at timestep t should be predicted by the diffusion model: 

$$
\boldsymbol {x} (t) ^ {\text { unknown }} \sim \mathcal {N} (\mu_ {\theta} (\boldsymbol {x} (t + 1), t + 1), \Sigma_ {\theta} (\boldsymbol {x} (t + 1), t + 1))\tag{7}
$$

Where $\theta$ is the parameters of the diffusion model. $\mu _ { \theta }$ and $\Sigma _ { \theta }$ are mean and variance, respectively. Then we combine $x ( t ) ^ { k n o w n }$ and $x ( t )$ )<sup>unknown</sup> together based on the attention mask M to get the ${ \mathbf { } } x ( t )$ at timestep t: 

$$
\boldsymbol {x} (t) = \mathcal {M} \odot \boldsymbol {x} (t) ^ {\text { known }} + (1 - \mathcal {M}) \odot \boldsymbol {x} (t) ^ {\text { unknown }},\tag{8}
$$

where $\odot$ is Hadamard product. We can remove the localized strong noise through the Stage 1. 

Stage $2 \left( t < t _ { s } \right)$ When the current timestep t is less than $t _ { s } ,$ since the noise intensity is the same both inside and outside the attention mask. Therefore, the attention mask $\mathcal { M }$ is no longer needed. At this point, we can proceed with the standard sampling process of the diffusion model. We can get ${ \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf } { \mathbf { } } { \mathbf { } } { \mathbf } { } \mathbf { }  { \mathbf { } \mathbf { } } { \mathbf { } \mathbf { } } { \mathbf { } \mathbf { } } { \mathbf } { \mathbf { } } { \mathbf } { \mathbf } { } \mathbf { } \mathbf { } \mathbf { } \mathbf { }  { \mathbf } { \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf \mathbf { } \mathbf { } \mathbf { } \mathbf \mathbf { } \mathbf { } \mathbf \mathbf { } \mathbf { } \mathbf \mathbf { } \mathbf $ predicted from the previous timestep ${ \pmb x } ( t + 1 )$ as follows: 

$$
\boldsymbol {x} (t) \sim \mathcal {N} (\mu_ {\theta} (\boldsymbol {x} (t + 1), t + 1), \Sigma_ {\theta} (\boldsymbol {x} (t + 1), t + 1))\tag{9}
$$

Following Stage 2, we will eliminate global weak noise and get the clean image. The complete algorithm process can be found in the Algorithm 1. Additionally, there are some visualizations of our method in the Figure 5. 

## 4. Adaptive Attack to Diffusion Purification

When directly applying the method described in 3.2, we observe the same phenomenon as [25] that although the region recovered in Stage 2 matches the texture of the neighboring region, it is semantically incorrect. We can observe this phenomenon in the Figure 3. [25] addresses this issue via muti-step resampling by diffusing the output ${ \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf { } } { \mathbf } { \mathbf { } } { \mathbf { } } { \mathbf } { } \mathbf { }  { \mathbf { } \mathbf { } } { \mathbf { } \mathbf { } } { \mathbf } { \mathbf { } } { \mathbf } { \mathbf { } } { \mathbf } { \mathbf } { } \mathbf { } \mathbf { } \mathbf { } \mathbf { }  { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } { \mathbf } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf { } \mathbf \mathbf { } \mathbf { } \mathbf { } \mathbf \mathbf { } \mathbf { } \mathbf  { \mathbf \mathbf { } \mathbf } { \mathbf } \mathbf { \mathbf } \mathbf$ back to ${ \pmb x } ( t + 1 )$ 

Algorithm 1 Heterogeneous Denoising Process
Require: Sample $x_{0}$ , Attention Mask M, timestep $t_{s}$ and $t_{l}$ , Diffusion model parameters $\theta$ .
for $t = t_{l}, \ldots, 1$ do
    if $t_{s} \leq t \leq t_{l}$ then ▷ Stage 1 $\epsilon \sim \mathcal{N}(0, \mathbf{I})$ if t > 1, else $\epsilon = 0$ $x_{t-1}^{known} = \sqrt{\overline{\alpha}_{t-1}} x_{0} + \sqrt{1 - \overline{\alpha}_{t-1}} \epsilon$ $z \sim \mathcal{N}(0, \mathbf{I})$ if t > 1, else z = 0 $x_{t-1}^{unknown} = \frac{1}{\sqrt{\alpha_{t}}} \left( x_{t} - \frac{\beta_{t}}{\sqrt{1 - \bar{\alpha}_{t}}} \epsilon_{\theta}(x_{t}, t) \right) + \sigma_{t} z$ $x_{t-1} = M \odot x_{t-1}^{known} + (1 - M) \odot x_{t-1}^{unknown}$ else if $t < t_{s}$ then ▷ Stage 2 $z \sim N(0, I)$ if t > 1, else z = 0 $x_{t-1} = \frac{1}{\sqrt{\alpha_{t}}} \left( x_{t} - \frac{\beta_{t}}{\sqrt{1 - \bar{\alpha}_{t}}} \epsilon_{\theta}(x_{t}, t) \right) + \sigma_{t} z$ for u = 1, 2, ...U do ▷ Resampling $z \sim N(0, I)$ if t > 1, else z = 0 $x_{t-1+u} = \sqrt{\alpha_{t-1+u}} x_{t+u-2} + \sqrt{1 - \alpha_{t-1+u}} z$ end for
    get $x_{t-1}$ using (11)
end for 

$$
\pmb {x} (t + 1) = \sqrt {\alpha (t)} \pmb {x} (t) + \sqrt {1 - \alpha (t)} \pmb {\epsilon},\tag{10}
$$

and it is necessary to fully execute 3.2 again to get ${ \mathbf { } } x ( t )$ From Figure 3 we can find that this process needs to be repeated $U = 2 0$ times to ensure that the masked region becomes semantically consistent with the surrounding pixels. To evaluate our method against strong adaptive attacks [30], it is necessary to compute the full gradient of the whole sampling process to construct adversarial examples. To reduce the time cost and memory usage, we optimized the multi-step resampling into a single resampling process which achieves the same functionality. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/86acf7c7-4a9f-4d0a-9f92-9da56e8605b3/3c0bfcd3e74f8b94e6fb9cb6d85b624e7ab1696589c9aa37544712c43204ac8f.jpg)



Input


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/86acf7c7-4a9f-4d0a-9f92-9da56e8605b3/001677a1b41be37377df2c5daf00dc9661262f9efe13ffa6fb502b5ccd400b5f.jpg)



U = 3


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/86acf7c7-4a9f-4d0a-9f92-9da56e8605b3/b6ec0762094ed8fec7ea2daa29c2b3a94fb9f1880b09729937e172c0e9b99739.jpg)



U = 5


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/86acf7c7-4a9f-4d0a-9f92-9da56e8605b3/fd225bbacf25e4eae7fec0d46476cf6bf23de95824af934a3648aae42d2a8260.jpg)



U = 10



Figure 3. Our method maintains semantic consistency between the masked areas and the surrounding pixel values when $U = 1 0$ Note that no matter what U is, our method requires only one additional call to the denoising network.


The intuition behind our improvement is that repeating (10) and 3.2 for U times can be replaced by that first diffuse x(t) to ${ \pmb x } ( t + U )$ and then denoise it back to x(t) from x(t + U) in a single step using DDIM [39] as follows: 

$$
\begin{array}{c} \boldsymbol {x} _ {t - 1} = \sqrt {\alpha_ {t - 1}} \left(\frac {\boldsymbol {x} _ {t - 1 + U} - \sqrt {1 - \alpha_ {t - 1 + U}} \epsilon_ {\theta} (\boldsymbol {x} _ {t - 1 + U})}{\sqrt {\alpha_ {t - 1 + U}}}\right) \\ + \sqrt {1 - \alpha_ {t - 1} - \sigma_ {t - 1 + U} ^ {2}} \cdot \epsilon_ {\theta} (\boldsymbol {x} _ {t - 1 + U}) + \sigma_ {t - 1 + U} \boldsymbol {\epsilon}. \end{array}\tag{11}
$$

From the bottom panel of Figure 3, we find that our method can also achieve semantically consistency when $U = 1 0 ,$ This means that at each timestep, we only need to invoke the denoising network an additional time. Therefore, the GPU memory needs to store the $2 * T$ complete computation graphs of the denoising network which enables the computation of the gradient of our method on consumergrade GPU with only 24G memory. Also, the time cost is greatly reduced. The analysis of time cost and memory usage can refer to the Appendix. 

## 5. Experiment

## 5.1. Experimental Settings

Datasets and network architectures. Three datasets is used to evaluate including CIFAR-10, SVHN, and ImageNet [6]. We compare our results with several leading defense methods as listed in the standardized benchmark RobustBench [5] for CIFAR-10 and ImageNet, and also test different adversarial purification methods. We use two common classifier architectures: WideResNet-28-10 and WideResNet-70-16 [51] for CIFAR-10. For SVHN, WideResNet-28-10 serves as the backbone, while for ImageNet, ResNet-50 [14] is used as the backbone. 

Adversarial attack methods. Strong adaptive attack is tested for our method and other adversarial purification methods. We use the commonly known AutoAttack [4] under $\ell _ { \infty }$ and $\ell _ { 2 }$ threat models. Additionally, the projected gradient descent (PGD) attack [26] is evaluated on our method, as recommended in [20]. Due to the randomness introduced by the diffusion and denoising processes, Expectation Over Time (EOT) [1] is adapted for these adaptive attacks. Moreover, we apply the BPDA+EOT [15] attack to ensure a fair comparison with other adversarial purification methods. Finally, following the suggestion of [20], a surrogate process is used to obtain the gradient of the reverse process for white-box attacks. 

Pre-trained Models. We use the unconditional CIFAR-10 checkpoint of EDM provided by NVIDIA [19] on CIFAR-10. 256x256 diffusion (unconditional) checkpoint from guided-diffusion library is adopted for the ImageNet experiments. For CIFAR-10, the pre-trained classifier is downloaded from RobustBench [5], while for ImageNet, the weight of the classifier is provided by PyTorch libray. 

Evaluation metrics. To assess the performance of defense methods, we use two metrics: standard accuracy, measured on clean samples, and robust accuracy, measured on adversarial examples. Due to the high computational cost of evaluating models against adaptive attacks, a fixed subset of 512 images are randomly sampled from the test set for robust evaluation, which is the same as [20, 30]. In all experiments, the mean and standard deviation over three runs are reported to assess both standard and robust accuracy. 

Implementation details. We follow the settings described in [20]. We evaluate diffusion-based purification methods using the PGD+EOT attack with 200 update iterations, and BPDA and AutoAttack with 100 update iterations, except for ImageNet, which uses 20 iterations. We set the number of EOT to 20. The step size is 0.007. For randomized defenses, such as [3, 20, 30, 40], we use the random version of AutoAttack, and for static defenses, we use the standard version. 

## 5.2. Experimental Results

CIFAR-10. We conducted comprehensive experiments on the CIFAR-10 dataset, evaluating our method against other approaches on two model architectures: WideResNet-28-10 and WideResNet-70-16. We assessed robust accuracy under three attack types: BPDA+EOT, PGD+EOT, and AutoAttack. We tested against the infinity norm attack, and as shown in Table 1, when the backbone is WideResNet-28-10, our method significantly outperforms other baselines in both standard accuracy and robust accuracy, exceeding by 3.00% in standard accuracy and leading by 3.56% and 


Table 1. Standard and robust accuracy of different Adversarial Training (AT) and Adversarial Purification (AP) methods against PGD+EOT and AutoAttack $\ell _ { \infty } ( \epsilon = 8 / 2 5 5 )$ on CIFAR-10. utilizes half number of iterations for the attack due to the high computational cost. <sup>†</sup> indicates the requirement of extra data.


<table><tr><td rowspan="2">Type</td><td rowspan="2">Method</td><td rowspan="2">Standard Acc.</td><td colspan="2">Robust Acc.</td></tr><tr><td>PGD</td><td>AutoAttack</td></tr><tr><td colspan="5">WideResNet-28-10</td></tr><tr><td rowspan="3">AT</td><td>Gowal et al. [13]</td><td>88.54</td><td>65.93</td><td>63.38</td></tr><tr><td><eq>Gowal et al. [11]^†</eq></td><td>87.51</td><td>66.01</td><td>62.76</td></tr><tr><td>Pang et al. [31]</td><td>88.62</td><td>64.95</td><td>61.04</td></tr><tr><td rowspan="7">AP</td><td>Yoon et al. [50]</td><td>85.66±0.51</td><td>33.48±0.86</td><td>59.53±0.87</td></tr><tr><td>Nie et al. [30]</td><td>90.07±0.97</td><td>56.84±0.59</td><td>63.6±0.81</td></tr><tr><td>Lee et al. [20]</td><td>90.16±0.64</td><td>55.82±0.59</td><td>70.47±1.53</td></tr><tr><td>Bai et al. [3]</td><td>91.41</td><td>49.22*</td><td>77.08</td></tr><tr><td>Geigh et al. [53]</td><td>84.20</td><td>-</td><td>59.14</td></tr><tr><td>Lin et al. [24]</td><td>90.62</td><td>-</td><td>72.85</td></tr><tr><td>Ours</td><td>93.16±0.21</td><td>59.38±1.25</td><td>80.45±1.54</td></tr></table>


Table 2. Standard and robust accuracy of different Adversarial Training (AT) and Adversarial Purification (AP) methods against PGD+EOT and AutoAttack $\ell _ { \infty } ( \epsilon = 8 / 2 5 5 )$ on CIFAR-10. <sup>∗</sup> The number of iterations for the attack is half that of the other methods for less computational overhead. <sup>†</sup> indicates the requirement of extra data.


<table><tr><td rowspan="2">Type</td><td rowspan="2">Method</td><td rowspan="2">Standard Acc.</td><td colspan="2">Robust Acc.</td></tr><tr><td>PGD</td><td>AutoAttack</td></tr><tr><td colspan="5">WideResNet-70-16</td></tr><tr><td rowspan="3">AT</td><td>Rebuffi et al. [34]†</td><td>92.22</td><td>69.97</td><td>66.56</td></tr><tr><td>Gowal et al. [10]†</td><td>91.10</td><td>68.66</td><td>66.10</td></tr><tr><td>Gowal et al. [12]</td><td>88.75</td><td>69.03</td><td>65.87</td></tr><tr><td rowspan="8">AP</td><td>Yoon et al. [50]</td><td>86.76±1.15</td><td>37.11±1.35</td><td>60.86±0.56</td></tr><tr><td>Nie et al. [30]</td><td>90.43±0.60</td><td>51.13±0.87</td><td>66.06±1.17</td></tr><tr><td>Lee et al. [20]</td><td>90.53±0.1</td><td>56.88±1.06</td><td>70.31±0.62</td></tr><tr><td>Bai et al. [3]</td><td>92.97</td><td>48.83*</td><td>79.10</td></tr><tr><td>Geigh et al. [53]</td><td>84.60</td><td>-</td><td>66.40</td></tr><tr><td>Geigh et al. [53]</td><td>86.90</td><td>-</td><td>59.20</td></tr><tr><td>Lin et al. [24]</td><td>91.99</td><td>-</td><td>76.37</td></tr><tr><td>Ours</td><td>93.36±0.59</td><td>59.79±0.61</td><td>84.83±0.59</td></tr></table>

3.37% under PGD and AutoAttack, respectively. From Table 2, we see that when WideResNet-70-16 is used as the backbone, our method exceeds the state-of-the-art (SOTA) by 1.37% in standard accuracy and leads by 2.91% and 5.73% under PGD and AutoAttack, respectively. We also evaluated the accuracy of our method and other baselines under the Euclidean norm attack. From Table 3, we observe that, with WideResNet-28-10 as the backbone, although our method lags behind [3] by 0.59% in standard accuracy, it leads by 0.98% and 3.77% in robust accuracy. Due to the significant time overhead of [3], which only iterates 100 times under PGD—half of what others do—our method outperforms more under PGD attacks. From Table 4, we see that when WideResNet-70-16 is the backbone, our method outperforms other baselines, leading by 1.21% in standard accuracy and by 3.33% and 6.12% in robust accuracy under PGD and AutoAttack, respectively. Additionally, we applied the BPDA+EOT attack, which approximates differentiability. From Table 5, we observe that although robust accuracy lags behind [40] by 1.71%, our method still leads in standard accuracy by 3.16%, resulting in an average advantage of 0.73%. We also measured the distance between purified samples and the original samples in feature space, shown in the Appendix. A smaller distance indicates that the purified samples retain more consistent semantic information with the original samples (further discussion in the appendix). From Figure 6, we find that the distribution of purified samples by our method is most similar to the original samples compared to other methods. Overall, our method outperforms others, demonstrating its effectiveness in preserving semantic information while eliminating adversarial perturbations. 


Table 3. Standard and robust accuracy against PGD+EOT and AutoAttack $\ell _ { 2 } ( \epsilon = 0 . 5 )$ on CIFAR-10. Adversarial Training (AT) and Adversarial Purification (AP) methods are evaluated. <sup>∗</sup>The number of iterations for the attack is half that of the other methods for less computational overhead. <sup>†</sup> indicates the requirement of extra data. <sup>‡</sup> adopts WideResNet-34-10 as the backbone, with the same width but more layers than the default one.


<table><tr><td rowspan="2">Type</td><td rowspan="2">Method</td><td rowspan="2">Standard Acc.</td><td colspan="2">Robust Acc.</td></tr><tr><td>PGD</td><td>AutoAttack</td></tr><tr><td colspan="5">WideResNet-28-10</td></tr><tr><td rowspan="3">AT</td><td>Rebuffi et al. [34]†</td><td>91.79</td><td>85.05</td><td>78.80</td></tr><tr><td>Augustin et al. [2]‡</td><td>93.96</td><td>86.14</td><td>78.79</td></tr><tr><td>Sehwag et al. [31]‡</td><td>90.93</td><td>83.75</td><td>77.24</td></tr><tr><td rowspan="8">AP</td><td>Yoon et al. [50]</td><td>85.66±0.51</td><td>73.32±0.76</td><td>79.57±0.38</td></tr><tr><td>Nie et al. [30]</td><td>91.41±1.00</td><td>79.45±1.16</td><td>81.7±0.84</td></tr><tr><td>Lee et al [20]</td><td>90.16±0.64</td><td>83.59±0.88</td><td>86.48±0.38</td></tr><tr><td>Bai et al. [3]</td><td>93.75</td><td>86.13*</td><td>80.92</td></tr><tr><td>Geigh et al. [53]</td><td>84.40</td><td>-</td><td>77.90</td></tr><tr><td>Geigh et al. [53]</td><td>84.20</td><td>-</td><td>73.60</td></tr><tr><td>Lin et al. [24]</td><td>90.62</td><td>-</td><td>80.47</td></tr><tr><td>Ours</td><td>93.16±0.21</td><td>87.11±0.95</td><td>90.25±0.80</td></tr></table>


Table 4. Standard and robust accuracy against PGD+EOT and AutoAttack $\ell _ { 2 } ( \epsilon = 0 . 5 )$ on CIFAR-10. Adversarial Training (AT) and Adversarial Purification (AP) methods are evaluated. (<sup>∗</sup>The number of iterations for the attack is half that of other methods for less computational overhead. <sup>†</sup> methods need extra data.)


<table><tr><td rowspan="2">Type</td><td rowspan="2">Method</td><td rowspan="2">Standard Acc.</td><td colspan="2">Robust Acc.</td></tr><tr><td>PGD</td><td>AutoAttack</td></tr><tr><td colspan="5">WideResNet-70-16</td></tr><tr><td rowspan="3">AT</td><td>Rebuffi et al. [34]†</td><td>95.74</td><td>89.62</td><td>82.32</td></tr><tr><td>Gowal et al. [10]†</td><td>94.74</td><td>88.18</td><td>80.53</td></tr><tr><td>Rebuffi et al. [34]</td><td>92.41</td><td>86.24</td><td>80.42</td></tr><tr><td rowspan="6">AP</td><td>Yoon et al. [50]</td><td>86.76±1.15</td><td>75.666±1.29</td><td>80.43±0.42</td></tr><tr><td>Nie et al. [30]</td><td>92.15±0.72</td><td>82.97±1.38</td><td>83.06±1.27</td></tr><tr><td>Lee et al [20]</td><td>90.53±0.14</td><td>83.75±0.99</td><td>85.59±0.61</td></tr><tr><td>Bai et al. [3]</td><td>92.97</td><td>84.37*</td><td>83.01</td></tr><tr><td>Lin et al. [24]</td><td>91.99</td><td>-</td><td>81.35</td></tr><tr><td>Ours</td><td>93.36±0.59</td><td>87.7±0.97</td><td>91.71±1.09</td></tr></table>


Table 5. Standard and robust accuracy against BPDA+EOT $\ell _ { \infty } ( \epsilon = 8 / 2 5 5 )$ on CIFAR-10.


<table><tr><td rowspan="2">Method</td><td rowspan="2">Purification</td><td colspan="2">Accuracy</td></tr><tr><td>Standard</td><td>Robust</td></tr><tr><td colspan="4">WideResNet-28-10</td></tr><tr><td>Song et al. [41]</td><td>Gibbs Update</td><td>95.00</td><td>9.00</td></tr><tr><td>Yang et al. [48]</td><td>Mask+Recon</td><td>94.00</td><td>15.00</td></tr><tr><td>Hill et al. [15]</td><td>EBM+LD</td><td>84.12</td><td>54.90</td></tr><tr><td>Yoon et al. [50]</td><td>DSM+LD</td><td>85.66±0.51</td><td>66.91±1.75</td></tr><tr><td>Nie et al. [30]</td><td>Diffusion</td><td>90.07±0.97</td><td>81.45±1.51</td></tr><tr><td>Bai et al. [3]</td><td>Diffusion</td><td>91.37±1.21</td><td>85.51±0.81</td></tr><tr><td>Wang et al. [44]</td><td>Diffusion</td><td>89.96±0.40</td><td>75.59±1.26</td></tr><tr><td>Song et al. [40]</td><td>Diffusion</td><td>89.88±0.35</td><td>88.43±0.83</td></tr><tr><td>Lee et al. [20]</td><td>Diffusion</td><td>90.16±0.64</td><td>88.40±0.88</td></tr><tr><td>Ours</td><td>Diffusion</td><td>93.04±0.65</td><td>86.72±0.20</td></tr></table>


Table 6. Standard and robust accuracy against PGD+EOT $\ell _ { \infty } ( \epsilon =$ 8/255) on ImageNet. ResNet-50 is used as the classifier.


<table><tr><td rowspan="2">Type</td><td rowspan="2">Method</td><td colspan="2">Accuracy</td></tr><tr><td>Standard</td><td>Robust</td></tr><tr><td colspan="4">ResNet-50</td></tr><tr><td rowspan="3">AT</td><td>Salman et al. [35]</td><td>63.86</td><td>39.11</td></tr><tr><td>Engstrom et al. [7]</td><td>62.42</td><td>33.20</td></tr><tr><td>Wong et al. [46]</td><td>53.83</td><td>28.04</td></tr><tr><td rowspan="8">AP</td><td>Nie et al. (<eq>t^{*} = 0.2</eq>) [30]</td><td>73.96</td><td>40.63</td></tr><tr><td>Nie et al. (<eq>t^{*} = 0.3</eq>) [30]</td><td>72.85</td><td>48.24</td></tr><tr><td>Nie et al. (<eq>t^{*} = 0.4</eq>) [30]</td><td>61.71</td><td>41.67</td></tr><tr><td>Bai et al. [3]</td><td>70.41</td><td>41.7</td></tr><tr><td>Lee et al. [20]</td><td>71.42</td><td>46.59</td></tr><tr><td>Song et al. [40]</td><td>62.25</td><td>51.14</td></tr><tr><td>Geigh et al. [53]</td><td>73.98</td><td>56.54</td></tr><tr><td>Ours</td><td><eq>74.51 \pm 1.07</eq></td><td><eq>60.06 \pm 1.66</eq></td></tr></table>

ImageNet. We test ResNet50 as the backbone on the ImageNet dataset under PGD+EOT attacks, which is the same as [3, 20, 30]. From Table 6, our method leads competitors by 0.53% in standard accuracy and by 3.52% in robust accuracy, significantly surpassing the baseline. Additionally, we observe that the method from [30] achieves a standard accuracy of 73.96% and a robust accuracy of 40.63% when $t ^ { * } = 0 . 2$ When $t ^ { * } = 0 . 3 ,$ standard accuracy drops to 72.85% while robust accuracy rises to 48.24%. However, at $t ^ { * } = 0 . 4$ , both standard accuracy and robust accuracy decline to 61.71% and 41.67%, respectively. Additionally, We visualize the 2D purification trajectories of our method and DiffPure using the T-SNE [43] technique. From Figure 4, we observe that when $t ^ { * } = 0 . 2$ , the adversarial perturbation on the adversarial sample has not been fully purified, and it remains at the boundary between the two classes of samples. When $t ^ { * } = 0 . 4$ , the semantic information of the adversarial example begins to change, and as a result, the purification trajectory no longer points toward the original classes. This indicates that applying the same noise intensity across an image cannot effectively balance semantic preservation and the elimination of adversarial perturbations. In contrast, our method adds varying noise intensities to different regions of an image, applying stronger noise to areas with higher classification weights to eliminate adversarial perturbations, while applying lighter noise to other regions to preserve semantic information. This approach allows our method to achieve good results in both robust accuracy and standard accuracy simultaneously. Our method achieves comparable standard accuracy to [30] at $t ^ { * } = 0 . 2$ but significantly outperforms it in robust accuracy, demonstrating the effectiveness of our approach. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/86acf7c7-4a9f-4d0a-9f92-9da56e8605b3/d858fa433bfa554ee7ca7e7e0948335df8604de71d6f088761e1abd55f98e075.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/86acf7c7-4a9f-4d0a-9f92-9da56e8605b3/5e77daa4e404373b6a563de8c9db2ceeb29ce680921f5648dd63fe29bf239dca.jpg)



★ Adversarial★ Diffpure $t ^ { * } { = } 0 . 2$ Diffpure t*=0.4★ Our $t _ { a } { = } 0 . 4 \& t _ { b } { : }$ =0.2



Figure 4. 2D purification trajectories of Our method and Diffpure. For DiffPure (left), if $t ^ { * } { = } 0 . 2$ , although the purification direction is toward the original class, the adversarial perturbation cannot be completely eliminated; $\operatorname { I f } t ^ { * } { = } 0 . 4 ,$ the semantic information changes and the purification direction is no longer toward the original class. Our method (right) can eliminate adversarial perturbation and remain the semantic information.


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/86acf7c7-4a9f-4d0a-9f92-9da56e8605b3/f412bd06aa6003142d12c0276940bcdbd3c54ccf67987535a9a7a79b900cb075.jpg)



Figure 5. Visualization of attenion map, attention mask and images purified by our method.


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/86acf7c7-4a9f-4d0a-9f92-9da56e8605b3/53e87a286e7e85bd490bf2392d781c675bf98b90eb702ee64e9827812335517f.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/86acf7c7-4a9f-4d0a-9f92-9da56e8605b3/c6048f48aa49ee3813f8cf8eebaec12ed187408c3f180ccad7b63b2703b860f6.jpg)



Figure 6. Joint distribution of the original samples and purified samples. The distributions of the purified samples by our method and the original samples are the most similar.


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/86acf7c7-4a9f-4d0a-9f92-9da56e8605b3/e07948d0d1f61d75c5378566aa440e21a40dee1a5a870abc59b93f2471ef0fb4.jpg)



Figure 7. Robust and Standard Accuracy under different thresholds τ (left) and under different combinations of timesteps t<sub>l</sub> and $t _ { s }$ (right).


## 5.3. Ablation Study

We first conducted a hyperparameter sensitivity analysis. Our method involves three hyperparameters, two of which are noises of different intensities, $t _ { l }$ and $t _ { s } ,$ and the third is a threshold, $\tau ,$ used to control the size of the attention mask. From Figure 7, we observe that as $\tau$ increases (resulting in smaller mask areas), the Standard Accuracy also consistently increases. However, adversarial perturbations are preserved at this time, leading to poorer Robust Accuracy when τ is large. When τ is small, semantic information is damaged, which also results in weaker Robust Accuracy. Therefore, we choose τ to be around 0.8. Simultaneously, we can see that when $t _ { l } = 0 . 2 , t _ { s } = 0 . 0 5$ , the Robust Accuracy is the highest. Here, $t _ { s }$ is less than the $t ^ { * }$ used in [30] to preserve more semantic information, while $t _ { l }$ is greater than $t ^ { * }$ to eliminate adversarial perturbations. From Table $^ { 6 , }$ we can see that when we set $t _ { l } = 0 . 4$ and $t _ { s } = 0 . 2$ , The Standard Accuracy is almost as high as the $t ^ { * } = 0 . 2$ of [30], but at the same time, our Robust Accuracy significantly leads. This demonstrates the effectiveness of our method. 

We also explore whether it is necessary for each block 


Table 7. Standard Accuracy and Robust Accuracy for different block combinations. WideResNet28-10 servers as the backbone.


<table><tr><td colspan="4">Encoder Block</td><td colspan="3">Accuracy</td></tr><tr><td>E1</td><td>E2</td><td>E3</td><td>E4</td><td>Standard</td><td>Robust</td><td>Average</td></tr><tr><td>X</td><td>√</td><td>√</td><td>√</td><td>92.77</td><td>58.00</td><td>75.38</td></tr><tr><td>√</td><td>X</td><td>√</td><td>√</td><td>93.16</td><td>58.00</td><td>75.58</td></tr><tr><td>√</td><td>√</td><td>X</td><td>√</td><td>93.35</td><td>57.61</td><td>75.48</td></tr><tr><td>√</td><td>√</td><td>√</td><td>X</td><td>91.66</td><td>58.85</td><td>75.25</td></tr><tr><td>√</td><td>√</td><td>√</td><td>√</td><td>93.16</td><td>59.38</td><td>76.27</td></tr></table>

to participate in constructing the attention mask. Taking WideResNet28-10 as an example, it can be divided into four blocks. We extract the output of the final ReLU function of each block as the activation map. From Table 7, we can see that removing any block results in a performance loss. Therefore, every block should be utilized. 

## 6. Conclusion

We propose a novel forward process that adds noise of varying intensities based on the classifier’s attention to different regions, achieving a balance between preserving semantic information and eliminating adversarial perturbations. The denoising process is tailored to our method to remove different-intensity noise within a noisy image. By replacing the multi-step resampling with an improved single-step resampling, time cost and memory usage are reduced significantly. Extensive experiments on three datasets show that our method outperforms other methods by a promising improvement against various adversarial attacks. 

## Acknowledge

This work was supported in part by the National Key R&D Program of China under Grant 2022ZD0119204, in part by National Natural Science Foundation of China: 62236008, 62441232, U21B2038, U23B2051, 62122075 and 62376257, in part by Youth Innovation Promotion Association CAS, in part by the Strategic Priority Research Program of the Chinese Academy of Sciences, Grant No. XDB0680201, in part by the Fundamental Research Funds for the Central Universities, in part by the Tencent Marketing Solution Rhino-Bird Focused Research Program, in part by Xiaomi Young Talents Program. 

## References



[1] Anish Athalye, Nicholas Carlini, and David Wagner. Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples. In International conference on machine learning, pages 274–283. PMLR, 2018. 5 





[2] Maximilian Augustin, Alexander Meinke, and Matthias Hein. Adversarial robustness on in-and out-distribution improves explainability. In European Conference on Computer Vision, pages 228–245. Springer, 2020. 6 





[3] Mingyuan Bai, Wei Huang, Tenghui Li, Andong Wang, Junbin Gao, Cesar F Caiafa, and Qibin Zhao. Diffusion models demand contrastive guidance for adversarial purification to advance. In Forty-first International Conference on Machine Learning, 2024. 2, 3, 5, 6, 7 





[4] Francesco Croce and Matthias Hein. Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks. In International conference on machine learning, pages 2206–2216, 2020. 5 





[5] Francesco Croce, Maksym Andriushchenko, Vikash Sehwag, Edoardo Debenedetti, Nicolas Flammarion, Mung Chiang, Prateek Mittal, and Matthias Hein. Robustbench: a standardized adversarial robustness benchmark. arXiv preprint arXiv:2010.09670, 2020. 5 





[6] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. Imagenet: A large-scale hierarchical image database. In 2009 IEEE conference on computer vision and pattern recognition, pages 248–255, 2009. 5 





[7] Logan Engstrom, Andrew Ilyas, Hadi Salman, Shibani Santurkar, and Dimitris Tsipras. Robustness (python library), 2019. URL https://github. com/MadryLab/robustness, 4(4): 4–3, 2019. 7 





[8] Xavier Glorot, Antoine Bordes, and Yoshua Bengio. Deep sparse rectifier neural networks. In Proceedings of the fourteenth international conference on artificial intelligence and statistics, pages 315–323, 2011. 3 





[9] Ian J Goodfellow, Jonathon Shlens, and Christian Szegedy. Explaining and harnessing adversarial examples. arXiv preprint arXiv:1412.6572, 2014. 1 





[10] Sven Gowal, Chongli Qin, Jonathan Uesato, Timothy Mann, and Pushmeet Kohli. Uncovering the limits of adversarial training against norm-bounded adversarial examples. arXiv preprint arXiv:2010.03593, 2020. 6 





[11] Sven Gowal, Chongli Qin, Jonathan Uesato, Timothy Mann, and Pushmeet Kohli. Uncovering the limits of adversarial training against norm-bounded adversarial examples. arXiv preprint arXiv:2010.03593, 2020. 6 





[12] Sven Gowal, Sylvestre-Alvise Rebuffi, Olivia Wiles, Florian Stimberg, Dan Andrei Calian, and Timothy A Mann. Improving robustness using generated data. Advances in Neural Information Processing Systems, 34:4218–4233, 2021. 6 





[13] Sven Gowal, Sylvestre-Alvise Rebuffi, Olivia Wiles, Florian Stimberg, Dan Andrei Calian, and Timothy A Mann. Improving robustness using generated data. Advances in Neural Information Processing Systems, 34:4218–4233, 2021. 6 





[14] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In Proceedings ofthe IEEE conference on computer vision and pattern recognition, pages 770–778, 2016. 3, 5 





[15] Mitch Hill, Jonathan Craig Mitchell, and Song-Chun Zhu. Stochastic security: Adversarial defense using long-run dynamics of energy-based models. In International Conference on Learning Representations, 2021. 5, 7 





[16] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. Advances in neural information processing systems, 33:6840–6851, 2020. 1, 3 





[17] Duhun Hwang, Eunjung Lee, and Wonjong Rhee. Aidpurifier: A light auxiliary network for boosting adversarial defense. Neurocomputing, 541:126251, 2023. 1 





[18] Xiaojun Jia, Yong Zhang, Xingxing Wei, Baoyuan Wu, Ke Ma, Jue Wang, and Xiaochun Cao. Improving fast adversarial training with prior-guided knowledge. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2024. 1 





[19] Tero Karras, Miika Aittala, Timo Aila, and Samuli Laine. Elucidating the design space of diffusion-based generative models. Advances in neural information processing systems, 35:26565–26577, 2022. 5 





[20] Minjong Lee and Dongwoo Kim. Robust evaluation of diffusion-based adversarial purification. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 134–144, 2023. 5, 6, 7 





[21] Siyuan Liang, Xingxing Wei, Siyuan Yao, and Xiaochun Cao. Efficient adversarial attacks for visual object tracking. In Computer Vision–ECCV 2020: 16th European Conference, Glasgow, UK, August 23–28, 2020, Proceedings, Part XXVI 16, pages 34–50. Springer, 2020. 1 





[22] Siyuan Liang, Longkang Li, Yanbo Fan, Xiaojun Jia, Jingzhi Li, Baoyuan Wu, and Xiaochun Cao. A large-scale multipleobjective method for black-box attack against object detection. In European Conference on Computer Vision, pages 619–636. Springer, 2022. 





[23] Siyuan Liang, Baoyuan Wu, Yanbo Fan, Xingxing Wei, and Xiaochun Cao. Parallel rectangle flip attack: A query-based black-box attack against object detection. arXiv preprint arXiv:2201.08970, 2022. 1 





[24] Guang Lin, Chao Li, Jianhai Zhang, Toshihisa Tanaka, and Qibin Zhao. Adversarial training on purification (ATop): Advancing both robustness and generalization. In The Twelfth International Conference on Learning Representations, 2024. 2, 6 





[25] Andreas Lugmayr, Martin Danelljan, Andres Romero, Fisher Yu, Radu Timofte, and Luc Van Gool. Repaint: Inpainting using denoising diffusion probabilistic models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 11461–11471, 2022. 3, 4 





[26] Aleksander Madry, Aleksandar Makelov, Ludwig Schmidt, Dimitris Tsipras, and Adrian Vladu. Towards deep learning models resistant to adversarial attacks. In International Conference on Learning Representations, 2018. 5 





[27] Dongyu Meng and Hao Chen. Magnet: a two-pronged defense against adversarial examples. In Proceedings of the 2017 ACM SIGSAC conference on computer and communications security, pages 135–147, 2017. 1 





[28] Muzammal Naseer, Salman Khan, Munawar Hayat, Fahad Shahbaz Khan, and Fatih Porikli. A self-supervised approach for adversarial robustness. In 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2020. 2 





[29] Alexander Quinn Nichol and Prafulla Dhariwal. Improved denoising diffusion probabilistic models. In International conference on machine learning, 2021. 1 





[30] Weili Nie, Brandon Guo, Yujia Huang, Chaowei Xiao, Arash Vahdat, and Animashree Anandkumar. Diffusion models for adversarial purification. In Proceedings of the 39th International Conference on Machine Learning, 2022. 1, 2, 3, 5, 6, 7, 8 





[31] Tianyu Pang, Min Lin, Xiao Yang, Jun Zhu, and Shuicheng Yan. Robustness and accuracy could be reconcilable by (proper) definition. In International Conference on Machine Learning, pages 17258–17277. PMLR, 2022. 6 





[32] Gaozheng Pei, Ke Ma, Pinci Yang, Qianqian Xu, Yingfei Sun, et al. Exploring query efficient data generation towards data-free model stealing in hard label setting. arXiv preprint arXiv:2412.15276, 2024. 1 





[33] Prajit Ramachandran, Barret Zoph, and Quoc V Le. Searching for activation functions. arXiv preprint arXiv:1710.05941, 2017. 3 





[34] Sylvestre-Alvise Rebuffi, Sven Gowal, Dan A Calian, Florian Stimberg, Olivia Wiles, and Timothy Mann. Fixing data augmentation to improve adversarial robustness. arXiv preprint arXiv:2103.01946, 2021. 6 





[35] Hadi Salman, Andrew Ilyas, Logan Engstrom, Ashish Kapoor, and Aleksander Madry. Do adversarially robust imagenet models transfer better? Advances in Neural Information Processing Systems, 33:3533–3545, 2020. 7 





[36] Pouya Samangouei, Maya Kabkab, and Rama Chellappa. Defense-GAN: Protecting classifiers against adversarial attacks using generative models. In International Conference on Learning Representations, 2018. 2 





[37] Ali Shafahi, Mahyar Najibi, Mohammad Amin Ghiasi, Zheng Xu, John Dickerson, Christoph Studer, Larry S Davis, Gavin Taylor, and Tom Goldstein. Adversarial training for free! Advances in neural information processing systems, 32, 2019. 1 





[38] Changhao Shi, Chester Holtz, and Gal Mishne. Online adversarial purification based on self-supervised learning. In International Conference on Learning Representations, 2021. 1 





[39] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. In International Conference on Learning Representations, 2021. 5 





[40] Kaiyu Song, Hanjiang Lai, Yan Pan, and Jian Yin. Mimicdiffusion: Purifying adversarial perturbation via mimicking clean diffusion model. In Proceedings ofthe IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024. 1, 2, 5, 6, 7 





[41] Yang Song, Taesup Kim, Sebastian Nowozin, Stefano Ermon, and Nate Kushman. Pixeldefend: Leveraging generative models to understand and defend against adversarial examples. In International Conference on Learning Representations, 2018. 2, 7 





[42] Linyu Tang and Lei Zhang. Robust overfitting does matter: Test-time adversarial purification with fgsm. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024. 2 





[43] Laurens Van der Maaten and Geoffrey Hinton. Visualizing data using t-sne. Journal of machine learning research, 9 (11), 2008. 7 





[44] Jinyi Wang, Zhaoyang Lyu, Dahua Lin, Bo Dai, and Hongfei Fu. Guided Diffusion Model for Adversarial Purification. arXiv, 2022. 1, 2, 7 





[45] Eric Wong, Leslie Rice, and J. Zico Kolter. Fast is better than free: Revisiting adversarial training. In International Conference on Learning Representations, 2020. 1 





[46] Eric Wong, Leslie Rice, and J. Zico Kolter. Fast is better than free: Revisiting adversarial training. In International Conference on Learning Representations, 2020. 7 





[47] Chaowei Xiao, Zhongzhu Chen, Kun Jin, Jiongxiao Wang, Weili Nie, Mingyan Liu, Anima Anandkumar, Bo Li, and Dawn Song. Densepure: Understanding diffusion models for adversarial robustness. In The Eleventh International Con ference on Learning Representations, 2023. 2 





[48] Yuzhe Yang, Guo Zhang, Dina Katabi, and Zhi Xu. Menet: Towards effective adversarial robustness with matrix estimation. In International Conference on Machine Learning, pages 7025–7034. PMLR, 2019. 7 





[49] Jongmin Yoon, Sung Ju Hwang, and Juho Lee. Adversarial purification with score-based generative models. In Proceedings of the 38th International Conference on Machine Learning, 2021. 2 





[50] Jongmin Yoon, Sung Ju Hwang, and Juho Lee. Adversarial purification with score-based generative models. In International Conference on Machine Learning, 2021. 6, 7 





[51] Sergey Zagoruyko. Wide residual networks. arXiv preprint arXiv:1605.07146, 2016. 5 





[52] Dawei Zhou, Tongliang Liu, Bo Han, Nannan Wang, Chunlei Peng, and Xinbo Gao. Towards defending against adversarial examples via attack-invariant features. In Proceedings ofthe 38th International Conference on Machine Learning, 2021. 2 





[53] Geigh Zollicoffer, Minh Vu, Ben Nebgen, Juan Castorena, Boian Alexandrov, and Manish Bhattarai. Lorid: Low-rank iterative diffusion for adversarial purification. arXiv preprint arXiv:2409.08255, 2024. 6, 7 

