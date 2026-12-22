# DBLP: Noise bridge consistency distillation for efficient and reliable adversarial purification

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/ce15d488a8cec3e2222a0708c0d26541323bc4808830c49df99818c2b8db100e.jpg)


Chihan Huang <sup>a</sup>, Belal Alsinglawi <sup>b,∗</sup>, Islam Al-qudah <sup>c</sup> 

<sup>a</sup> Nanjing University of Science and Technology, China 

<sup>b</sup> Zayed University, United Arab Emirates 

<sup>c</sup> Higher Colleges of Technology, United Arab Emirates 

## A R T I C L E I N F O

Keywords: Adversarial purification Deep neural networks Diffusion Bridge Distillation Latent Consistency Model AI security 

## A B S T R A C T

Recent advances in deep neural networks (DNNs) have led to remarkable success across a wide range of tasks. However, their susceptibility to adversarial perturbations remains a critical vulnerability. Existing diffusion-based adversarial purification methods often require intensive iterative denoising, severely limiting their practical deployment. In this paper, we propose Diffusion Bridge Distillation for Purification (DBLP), a novel and efficient diffusionbased framework for adversarial purification. Central to our approach is a new objective, noise bridge distillation, which constructs a principled alignment between the adversarial noise distribution and the clean data distribution within a latent consistency model (LCM). To further enhance semantic fidelity, we introduce adaptive semantic enhancement, which fuses multiscale pyramid edge maps as conditioning input to guide the purification process. Extensive experiments across multiple datasets demonstrate that DBLP achieves state-of-the-art robust accuracy, outperforming prior methods by up to 7.20% on CIFAR-10 and 1.2% on ImageNet. with superior image quality, and approximately 0.2 s inference time, marking a significant step toward real-time adversarial purification that is both theoretically grounded and practically deployable across latency-sensitive real-world systems. 

## 1. Introduction

Deep neural networks (DNNs) have achieved remarkable success across a wide range of tasks in recent years. However, their widespread deployment has raised increasing concerns about their security and robustness [1.2]. It is now well-established that DNNs are highly vulnerable to adversarial attacks [3], wherein imperceptible, carefully crafted perturbations are added to clean inputs to generate adversarial examples that can mislead the model into producing incorrect outputs [4]. 

To address this issue, adversarial training (AT) [5] has been proposed, which retrains classifiers using adversarial examples. However, AT suffers from high computational cost and poor generalization to unseen threats, limiting its applicability in real-world adversarial defense scenarios. 

In contrast, adversarial purification (AP) has emerged as a compelling alternative due to its plug-and-play nature — requiring no retraining of the classifier — and its stronger generalization capabilities. AP methods utilize generative models as a preprocessing step to transform adversarial examples into purified ones, which are then fed into the classifier for accurate predictions. The recent advances in diffusion models [6] have further propelled the development of AP. These models learn to transform simple distributions into complex data distributions through a forward noising and reverse denoising process. Crucially, this iterative denoising mechanism aligns well with the goal of removing adversarial perturbations, making diffusion models a natural fit for AP tasks [7]. 

However, existing diffusion-based purification approaches suffer from a critical limitation: they require multiple iterative denoising steps, resulting in prohibitively slow inference, which severely restricts their use in latency-sensitive applications such as autonomous driving [8] and industrial manufacturing [9]. Moreover, most of these methods rely on a key assumption that the distributions of clean and adversarial samples converge after a certain number of forward diffusion steps. This allows the use of pretrained diffusion models, originally designed for generative tasks, to purify adversarial samples. However, this assumption only holds when the diffusion time horizon is sufficiently large. Empirical evidence from DiffPure suggests that excessive diffusion steps can lead to significant loss of semantic content, rendering accurate reconstruction of clean images infeasible. 

In this paper, we propose Diffusion Bridge Distillation for Purification (DBLP), a novel framework designed to simultaneously address the two key limitations of existing diffusion-based adversarial purification methods: low inference efficiency and detail degradation. At its core, DBLP introduces a noise-bridged alignment strategy within the Latent Consistency Model [10], effectively bridging adversarial noise and clean targets during the consistency distillation process to better align with the purification objective. By leveraging noise bridge distillation, DBLP enables direct recovery of clean samples from diffused adversarial inputs using an ODE solver. To further mitigate detail loss caused by fewer denoising steps, we introduce adaptive semantic enhancement, a lightweight yet effective conditioning mechanism that utilizes multi-scale pyramid edge maps to capture fine-grained structural features. These semantic priors are injected into inference to enhance content preservation. DBLP achieves SOTA robust accuracy across multiple b h k d h l b ll d f l l l h k l d purification feasible without compromising visual quality. 

In summary, our contributions can be summarized as follows: 

• <sub>l d ff b d d l f f k h f l l f h l</sub> preserving high visual quality and improving purification performance. 

• <sub>We introduce a noise bridge distillation objective tailored for adversarial purification within the latent consistency model,</sub> effectively setting a bridge between adversarial noise and clean samples. Additionally, we design an adaptive semantic enhancement module that improves the model’s ability to retain fine-grained image details during purification. 

• <sub>Comprehensive experiments across multiple benchmark datasets demonstrate that our method achieves SOTA performance in</sub> terms of robust accuracy, inference efficiency, and image quality, moving the field closer to practical real-time adversaria purification systems. 

The remainder of this paper is organized as follows. Section 2 reviews related work. Section 3 introduces the problem formulation and background on consistency models. Section 4 presents the DBLP framework in detail. Section 5 reports comprehensive experimental results. Section 6 discusses the difference between the most related work and our DBLP. Section 7 concludes and discusses the method’s strengths and limitations 

## 2. Related work

## 2.1. Adversarial training

Adversarial training is a prominent defense strategy against adversarial attacks [11], which enhances model robustness by retraining the model on perturbed adversarial examples [12]. A substantial body of research has demonstrated its efficacy in adversarial defense. Notable methods include min–max optimization framework [5], TRADES which balances robustness and accuracy via a regularized loss [13], and techniques like local linearization [14] and mutual information optimization [15]. Despite its strong robustness, adversarial training suffers from several notable drawbacks. It often generalizes poorly to unseen attacks [16], and it incurs significant computational overhead due to the necessity of retraining the entire model. Moreover, it typically leads to a degradation in clean accuracy [17]. 

## 2.2. Adversarial purification

Adversarial purification represents an alternative and effective defense strategy against adversarial attacks [18] that circumvents the need for retraining the model. The vulnerability of DNNs to adversarial examples extends beyond image classification into domains such as network traffic prediction [19] and industrial control systems [20], underscoring the broad importance of robust defense mechanisms. The core idea of adversarial purification is to employ generative models such as variational encoders [21] to pre-process adversarially perturbed images, yielding purified versions that are subsequently fed into the classifier. Early efforts in this domain leveraged GANs [22] or score-based matching techniques [23,24] to successfully restore adversarial images. DiffPure [7] advanced this with diffusion models, inspiring follow-ups like adversarially guided denoising [25,26], improved evaluation frameworks [27], gradient-based purification [28], dual-phase guidance [29], and adversarial diffusion bridges [30] Despite their promising results, these methods exhibit certain limitations. Many approaches involve iterative inference procedures that are computationally intensive, severely limiting real-time applicability [20]. Evaluating the true robustness of such defenses further requires careful threat-model-aware assessment [18]. DBLP directly addresses these limitations through its efficient noise b d d ll f k 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/56179c8f167ea4ab01d3bbac94a913e87440683f7ce99f7bcffd7d8115907379.jpg)



Fig. 1. The overview structure of our DBLP. An adversary perturbs a clean image � with noise $\epsilon _ { a }$ into an adversarial example �<sup>�</sup>, we first encode it into the latent space using the encoder  to obtain the latent representation $\mathbf { z } ,$ followed by noise injection as defined in Eq. (11). During training, we adopt a modified LCM-LoRA framework to perform noise bridge consistency distillation on the diffusion model, and employ a leapfrog ODF solver to accelerate sampling. During inference, we introduce adaptive semantic enhancement, using the weighted fusion of pyramid edge maps as a semantic-preserving condition to guide the purification process. The final purified image $\mathbf { x _ { \mathrm { p u r } } }$ is then recovered via the decoder .


## 2.3. Diffusion models

Diffusion models [6], originally introduced to enhance image generation capabilities, have since demonstrated remarkable success across various domains, including video synthesis [31] and 3D content generation [32]. As a class of score-based generative models, diffusion models operate by progressively corrupting images with Gaussian noise in the forward process, and subsequently generating samples by denoising in the reverse process [33]. Given a pre-defined forward trajectory $\{ \mathbf { x } _ { t } \} _ { t \in [ 0 , T ] } ,$ indexed by a continuous time variable �, the forward process can be effectively modeled using a widely adopted stochastic differential equation (SDE) [34]: 

$$
\mathrm{d} \mathbf {x} _ {t} = \boldsymbol {\mu} (\mathbf {x} _ {t}, t) \mathrm{d} t + \sigma (t) \mathrm{d} \mathbf {w} _ {t},\tag{1}
$$

where $\pmb { \mu } ( \mathbf { x } _ { t } , t )$ and $\sigma ( t )$ denote the drift and diffusion coefficients, respectively, while $\{ \mathbf { w } _ { t } \} _ { t \in [ 0 , T ] }$ represents a standard �-dimensiona Brownian motion. Let $p _ { t } ( \mathbf { x } )$ denote the marginal distribution of $\mathbf { x } _ { t }$ at time $t ,$ and $p _ { \mathrm { d a t a } } ( \mathbf { x } )$ represent the distribution of the original data, then $p _ { 0 } ( \mathbf { x } ) = p _ { \mathrm { d a t a } } ( \mathbf { x } )$ (see Fig. 1). Remarkably, [24] established the existence of an ordinary differential equation (ODE), referred to as the Probability Flow (PF) ODE, whose solution trajectories share the same marginal probability densities $p _ { t } ( \mathbf { x } )$ as those of the forward SDE: 

$$
\mathrm{d} \mathbf {x} _ {t} = \left[ \pmb {\mu} (\mathbf {x} _ {t}, t) - \frac {1}{2} \sigma (t) ^ {2} \nabla \log p _ {t} (\mathbf {x} _ {t}) \right] \mathrm{d} t.\tag{2}
$$

For sampling, a score model $s _ { \phi } ( \mathbf { x } , t ) \approx \nabla$ log $p _ { t } ( \mathbf { x } )$ is first trained via score matching to approximate the gradient of the log-density at each time step. This learned score function is then substituted into Eq. (2) to obtain an empirical estimate of the PF ODE: 

$$
\frac {\mathrm{d} \mathbf {x} _ {t}}{\mathrm{d} t} = \boldsymbol {\mu} (\mathbf {x} _ {t}, t) - \frac {1}{2} \sigma (t) ^ {2} s _ {\phi} (\mathbf {x} _ {t}, t).\tag{3}
$$

## 3. Preliminaries

## 3.1. Problem formulation

Adversarial attacks were first introduced by [3], who revealed the inherent vulnerability of neural networks to carefully crafted perturbations. An adversarial example $\mathbf { X } _ { \mathrm { a d v } }$ is visually and numerically close to a clean input �, yet it is deliberately designed to mislead a classifier C into assigning it to an incorrect label, rather than the true class $y _ { \mathrm { t r u e } } ,$ , formally expressed as: 

$$
\arg \max _ {y} C (y | \mathbf {x} _ {\text { adv }}) \neq y _ {\text { true }},\tag{4}
$$

with the constraint of $\| \mathbf { x } _ { \mathrm { a d v } } - \mathbf { x } \| \leq \epsilon ,$ where � is the perturbation threshold. 

The concept of adversarial purification is to transform the adversarial input $\mathbf { x _ { \mathrm { a d v } } }$ into a purified sample $\mathbf { x } _ { \mathrm { p u r } }$ before passing it to the classifier $\mathrm { C } ,$ such that $\mathbf { x _ { p u r } }$ closely approximates the clean sample � and yields the correct classification outcome. This process can be formulated as: 

$$
\max _ {\mathrm{P}} \mathrm{C} (y _ {\text {true}} | \mathrm{P} (\mathbf {x} _ {\text {adv}})),\tag{5}
$$

where $\mathrm { P } : \mathbb { R } ^ { d } \to \mathbb { R } ^ { d }$ is the purification function. 

## 3.2. Consistency models

The long inference time of diffusion models is a well-known limitation, prompting the introduction of the Consistency Model [35], which enables the sampling process to be reduced to just a few steps, or even a single step. It proposes learning a direct mapping from any point $\mathbf { x } _ { t }$ along the PF ODE trajectory $\{ \mathbf { x } _ { t } \} _ { t \in [ 0 , T ] }$ back to its starting point, referred to as the consistency function, denoted as $f : ( \mathbf { x } _ { t } , t ) \mapsto \mathbf { x } _ { \epsilon } ,$ where $\mathbf { x } _ { \epsilon }$ represents the starting state at a predefined small positive value �. The self-consistency property of this function can be formalized as: 

$$
\pmb {f} (\mathbf {x} _ {t}, t) = \pmb {f} (\mathbf {x} _ {t ^ {\prime}}, t ^ {\prime}) \quad \forall t, t ^ {\prime} \in [ 0, T ].\tag{6}
$$

The goal of the consistency model $f _ { \theta }$ is to estimate the underlying consistency function � by enforcing the self-consistency property. The model $f _ { \theta }$ can be parameterized as: 

$$
\pmb {f} _ {\theta} (\mathbf {x}, t) = c _ {\mathrm{skip}} (t) \mathbf {x} + c _ {\mathrm{out}} (t) F _ {\theta} (\mathbf {x}, t),\tag{7}
$$

where $c _ { \mathrm { s k i p } } ( t )$ and $c _ { \mathrm { o u t } } ( t )$ are differentiable functions. To satisfy the boundary condition $f ( \mathbf { x } _ { \epsilon } , \epsilon ) = \mathbf { x } _ { \epsilon } .$ , we have $c _ { \mathrm { s k i p } } ( \epsilon ) = 1$ and $c _ { \mathrm { o u t } } ( \epsilon ) = 0 .$ 

Building on this, the Latent Consistency Model [10] extends the consistency model to the latent space using an auto-encoder [36]. In this setting, the consistency function conditioned on � is defined as $f _ { \theta } : ( \mathbf { z } _ { t } , \mathbf { c } , t ) \mapsto \mathbf { z } _ { \epsilon }$ . To fully leverage the capabilities of a pretrained text-to-image model, LCM parameterizes the consistency model as: 

$$
\pmb {f} _ {\theta} (\mathbf {z}, \mathbf {c}, t) = c _ {\mathrm{skip}} (t) \mathbf {z} + c _ {\mathrm{out}} (t) \left(\frac {\mathbf {z} - \sigma_ {t} \hat {\epsilon} _ {\theta} (\mathbf {z} , \mathbf {c} , t)}{\alpha_ {t}}\right),\tag{8}
$$

LCM-LoRA [37] proposes distilling LCM using LoRA, significantly reducing the number of trainable parameters and thereby greatly decreasing training time and computational cost. 

## 4. Methodology

## 4.1. Overall framework

In this work, we aim to accelerate the purification backbone using a consistency distillation-inspired approach. Noting that the starting and ending points of the ODE trajectory respectively contain and exclude adversarial perturbations, we propose Noise Bridge Distillation in Section 4.2 to explicitly align the purification objective. 

To achieve acceleration, we leverage the Latent Consistency Model with LoRA-based distillation and introduce a leapfrog ODE solver for efficient sampling. During inference, as detailed in Section 4.3, we propose Adaptive Semantic Enhancement, which fuses pyramid edge maps into a semantic-preserving condition to guide the diffusion model toward effective purification. 

## 4.2. Noise bridge distillation

Following LCM [10], let  and  denote the encoder and decoder that map images to and from the latent space, respectively. Given an image �, its latent representation is $\mathbf { z } = { \mathcal { E } } ( \mathbf { x } )$ lik i l d d i l b i $\epsilon _ { a }$ h f h noisin process, such that ${ \bf z } _ { 0 } ^ { a } = { \bf z } _ { 0 } + \epsilon _ { a } .$ The perturbed forward process then becomes $\mathbf { z } _ { t } ^ { a } = \sqrt { \bar { \alpha } _ { t } } \mathbf { z } _ { 0 } ^ { a } + \sqrt { 1 - \bar { \alpha } _ { t } } \epsilon$ , where $\epsilon \sim \mathcal { N } ( \mathbf { 0 } , \mathbf { I } )$ 

Our objective is to learn a trajectory that maps the diffused adversarial distribution $( { \bf z } _ { T } ^ { a } )$ back to the clean data distribution $( \mathbf { z } _ { 0 } )$ Notably, the starting point of this trajectory contains adversarial noise, whereas the endpoint does not. Therefore, we aim to find a consistency model $f _ { \theta }$ that satisfies: $f _ { \theta } ( \mathbf { z } _ { t } ^ { a } , \mathcal { D } , t ) = f _ { \theta } ( \mathbf { z } _ { t } , \mathcal { D } , t ) = \mathbf { z } _ { \epsilon } ,$ , where ${ \mathbf z } _ { \epsilon } \approx { \mathbf z } _ { 0 }$ denotes the limiting state of $\mathbf { z } _ { t }$ as $t  0 .$ . However, this contradicts Eq. (7), as the trajectories initiated from $\mathbf { z } _ { t }$ and $\mathbf { z } _ { t } ^ { a }$ are misaligned, causing: 

Algorithm 1 Noise Bridge Distillation
Input: Dataset D, LCM $f_{\theta}$ and its initial model parameter $\theta$ , classifier C, ground truth label $y_{true}$ , Leapfrog ODE solver $\Psi_{leap}$ , distance metric $d(\cdot,\cdot)$ , EMA rate $\mu$ , noise schedule $\alpha_{t}$ , skip interval k, encoder $E$ ; $\theta^{-} \leftarrow \theta;$ 1: while not convergence do
2: Sample $x \sim D, n \sim V[1, N - k];$ 3: $z = E(x);$ 4: $\epsilon_{a} = \arg\max_{\epsilon} \mathcal{L}(C(\mathcal{D}(z + \epsilon)), y_{\text{true}});$ 5: $\tilde{z}_{t_{n+k}} = \sqrt{\tilde{\alpha}_{t_{n+k}}} z_{0} + \sqrt{1 - \tilde{\alpha}_{t_{n+k}}} \epsilon + \frac{\tilde{\alpha}_{T}(1 - \tilde{\alpha}_{t_{n+k}})}{\sqrt{\tilde{\alpha}_{t_{n+k}}(1 - \tilde{\alpha}_{T})}} \epsilon_{a};$ 6: $\hat{z}_{t_{n}}^{\Psi_{leap}} \leftarrow z_{t_{n+k}} + \Psi(z_{t_{n+k}}, t_{n+k}, t_{n}, \varnothing);$ 7: $\hat{z}_{t_{n}}^{\Psi_{leap}} \leftarrow z_{t_{n+k}} + \Psi(z_{t_{n+k}}, t_{n+k}, t_{n}, \varnothing);$ 8: $L_{CD}(\theta, \theta^{-}) = d(f_{\theta}(\tilde{z}_{t_{n+k}}, \varnothing, t_{n+k}), f_{\theta^{-}}(\hat{z}_{t_{n}}^{\Psi_{leap}}, \varnothing, t_{n}));$ 9: $L_{rec}(\theta) = d(f_{\theta}(\tilde{z}_{t}, \varnothing, t), z);$ 10: $L(\theta, \theta^{-}) = L_{CD}(\theta, \theta^{-}) + \lambda_{rec} L_{rec}(\theta);$ 11: $\theta \leftarrow \theta - \eta \nabla_{\theta} L(\theta, \theta^{-});$ 12: $\theta^{-} \leftarrow s g(\mu \theta^{-} + (1 - \mu) \theta)$ 13: end while 

$$
\begin{array}{r l} & {\underset {t \to 0} {\lim} \pmb {f} _ {\theta} (\pmb {z} _ {t} ^ {a}, \varnothing , t) - \pmb {f} _ {\theta} (\pmb {z} _ {t}, \varnothing , t)} \\ & {= \underset {t \to 0} {\lim} c _ {\mathrm{skip}} (t) \pmb {z} _ {t} ^ {a} + c _ {\mathrm{out}} (t) \left(\frac {\pmb {z} _ {t} ^ {a} - \sigma_ {t} \hat {e} _ {\theta} (\pmb {z} _ {t} ^ {a} , c , t)}{\alpha_ {t}}\right)} \\ & {\qquad - c _ {\mathrm{skip}} (t) \pmb {z} _ {t} - c _ {\mathrm{out}} (t) \left(\frac {\pmb {z} _ {t} - \sigma_ {t} \hat {e} _ {\theta} (\pmb {z} _ {t} , c , t)}{\alpha_ {t}}\right)} \\ & {= \underset {t \to 0} {\lim} c _ {\mathrm{skip}} (t) (\pmb {z} _ {t} ^ {a} - \pmb {z} _ {t})} \\ & {\qquad + c _ {\mathrm{out}} (t) \left(\frac {(\pmb {z} _ {t} ^ {a} - \pmb {z} _ {t}) - \sigma_ {t} (\hat {e} _ {\theta} (\pmb {z} _ {t} ^ {a} , c , t) - \hat {e} _ {\theta} (\pmb {z} _ {t} , c , t))}{\alpha_ {t}}\right)} \\ & {= \underset {t \to 0} {\lim} c _ {\mathrm{skip}} (t) \sqrt {\bar {\alpha} _ {t}} \epsilon_ {a} + c _ {\mathrm{out}} (t) \left(\frac {\sqrt {\bar {\alpha} _ {t}} \epsilon_ {a} - \sigma_ {t} (\hat {e} _ {\theta} ^ {a} - \hat {e} _ {\theta})}{\alpha_ {t}}\right)} \\ & {= \underset {t \to 0} {\lim} c _ {\mathrm{skip}} (t) \sqrt {\bar {\alpha} _ {t}} \epsilon_ {a} = \epsilon_ {a}} \end{array}\tag{9}
$$

To explicitly reconcile this discrepancy, we introduce a coefficient $k _ { t }$ and define an adjusted latent variable $\tilde { \mathbf { z } } _ { t }$ to align the trajectories accordingly: 

$$
\tilde {\mathbf {z}} _ {t} = \mathbf {z} _ {t} ^ {a} - k _ {t} \boldsymbol {\epsilon} _ {a},\tag{10}
$$

with $k _ { 0 } = 1$ and $k _ { T } = 0$ . Our goal is to ensure that the sampling distribution during the denoising process is independent of the adversarial perturbation $\epsilon _ { a }$ . Although $\epsilon _ { a }$ can be computed during training as $\begin{array} { r } { \boldsymbol { \epsilon } _ { a _ { } } = \arg \operatorname* { m a x } _ { \boldsymbol { \epsilon } _ { } } \mathcal { L } ( \mathrm { C } ( D ( \mathbf { z } _ { } + \boldsymbol { \epsilon } _ { } ) ) , y _ { \mathrm { t r u e } } ) _ { \mathrm { ~ } } } \end{array}$ , its exact value is unknown at inference time. 

Leveraging Bayes’ theorem and the properties of Gaussian distributions, we achieve this by selecting the value of coefficient $k _ { t }$ such that the term involving $\epsilon _ { a }$ is eliminated. 

Following [38], we leverage Bayes’ theorem and the properties of Gaussian distributions to rewrite the sampling formulation as: 

$$
\begin{array}{r l} & q \left(\tilde {\mathbf {z}} _ {t - 1} | \tilde {\mathbf {z}} _ {t}, \mathbf {z} _ {0}\right) = \frac {q \left(\mathbf {z} _ {0} , \tilde {\mathbf {z}} _ {t - 1} , \tilde {\mathbf {z}} _ {t}\right)}{q \left(\mathbf {z} _ {0} , \tilde {\mathbf {z}} _ {t}\right)} \\ & \qquad = q \left(\tilde {\mathbf {z}} _ {t} | \tilde {\mathbf {z}} _ {t - 1}, \mathbf {z} _ {0}\right) \frac {q \left(\tilde {\mathbf {z}} _ {t - 1} | \mathbf {z} _ {0}\right)}{q \left(\tilde {\mathbf {z}} _ {t} | \mathbf {z} _ {0}\right)} \\ & \qquad \propto \exp \left(- \frac {1}{2} \left(\mathrm{A} \left(\tilde {\mathbf {z}} _ {t - 1}\right) ^ {2} + \mathrm{B} \tilde {\mathbf {z}} _ {t - 1} + \mathrm{C}\right)\right) \end{array}\tag{11}
$$

where, 

$$
\begin{array}{l} \mathrm{A} = \frac {1 - \bar {\alpha} _ {t}}{(1 - \alpha_ {t}) (1 - \bar {\alpha} _ {t - 1})} \\ \mathrm{B} = - 2 \sqrt {\alpha_ {t}} \cdot \frac {\tilde {\mathbf {z}} _ {t} - (\sqrt {\alpha_ {t}} k _ {t - 1} - k _ {t}) \epsilon_ {a}}{1 - \alpha_ {t}} \\ \qquad - 2 \frac {\sqrt {\bar {\alpha} _ {t - 1}} \mathbf {z} _ {0} + (\sqrt {\bar {\alpha} _ {t - 1}} - k _ {t - 1}) \epsilon_ {a}}{1 - \bar {\alpha} _ {t - 1}} \end{array}\tag{12}
$$

To achieve our goal, we should remove terms related to $\epsilon _ { a }$ in Eq. (11), which leads to: 

$$
\frac {\sqrt {\alpha_ {t}} (\sqrt {\alpha_ {t}} k _ {t - 1} - k _ {t}) \epsilon_ {a}}{1 - \alpha_ {t}} = \frac {(\sqrt {\bar {\alpha} _ {t - 1}} - k _ {t - 1}) \epsilon_ {a}}{1 - \bar {\alpha} _ {t - 1}}\tag{13}
$$

Then we have: 

$$
\begin{array}{c} k _ {t} = \frac {\bar {\alpha} _ {t} - 1}{\sqrt {\alpha_ {t}} (\bar {\alpha} _ {t - 1} - 1)} k _ {t - 1} + \frac {\sqrt {\bar {\alpha} _ {t - 1}} (1 - \alpha_ {t})}{\sqrt {\bar {\alpha} _ {t}} (\bar {\alpha} _ {t - 1} - 1)} \\ = \frac {\sqrt {\alpha} _ {t} (\bar {\alpha} _ {t} - 1)}{\bar {\alpha} _ {t} - \alpha_ {t}} k _ {t - 1} + \frac {\sqrt {\bar {\alpha} _ {t}} (1 - \alpha_ {t})}{\bar {\alpha} _ {t} - \alpha_ {t}} \end{array}\tag{14}
$$

By dividing both sides by $\sqrt { \bar { \alpha } _ { t } } ,$ , we obtain the recursive formula: 

$$
\frac {k _ {t}}{\sqrt {\bar {\alpha} _ {t}}} = \frac {\bar {\alpha} _ {t} - 1}{\bar {\alpha} _ {t} - \alpha_ {t}} \frac {k _ {t - 1}}{\sqrt {\bar {\alpha} _ {t - 1}}} + \frac {1 - \alpha_ {t}}{\bar {\alpha} _ {t} - \alpha_ {t}}\tag{15}
$$

Thus, we can easily obtain the closed-form expression: 

$$
\frac {k _ {t}}{\sqrt {\bar {\alpha} _ {t}}} = \frac {\bar {\alpha} _ {1} (1 - \bar {\alpha} _ {t})}{\bar {\alpha} _ {t} (1 - \bar {\alpha} _ {1})} \left(\frac {k _ {1}}{\sqrt {\bar {\alpha} _ {1}}} - 1\right) + 1\tag{16}
$$

With $k _ { T } = 0 ,$ replace $t = T$ in the equation, we have: 

$$
\frac {k _ {1}}{\sqrt {\bar {\alpha} _ {1}}} = 1 - \frac {\bar {\alpha} _ {T} (1 - \bar {\alpha} _ {1})}{\bar {\alpha} _ {1} (1 - \bar {\alpha} _ {T})}\tag{17}
$$

Finally we can obtain the closed-form expression of $k _ { t } \mathrm { { : } }$ 

$$
k _ {t} = \sqrt {\bar {\alpha} _ {t}} \left(1 - \frac {\bar {\alpha} _ {T} (1 - \bar {\alpha} _ {t})}{\bar {\alpha} _ {t} (1 - \bar {\alpha} _ {T})}\right) = \sqrt {\bar {\alpha} _ {t}} - \frac {\bar {\alpha} _ {T} (1 - \bar {\alpha} _ {t})}{\sqrt {\bar {\alpha} _ {t}} (1 - \bar {\alpha} _ {T})}\tag{18}
$$

Thus the $\tilde { \mathbf { z } } _ { t }$ is constructed as: 

$$
\tilde {\mathbf {z}} _ {t} = \sqrt {\bar {\alpha} _ {t}} \mathbf {z} _ {0} + \sqrt {1 - \bar {\alpha} _ {t}} \boldsymbol {\epsilon} + \frac {\bar {\alpha} _ {T} (1 - \bar {\alpha} _ {t})}{\sqrt {\bar {\alpha} _ {t}} (1 - \bar {\alpha} _ {T})} \boldsymbol {\epsilon} _ {a}.\tag{19}
$$

Accordingly, based on the loss function introduced in LCM [10], our consistency distillation loss can be formulated as: 

$$
\begin{array}{l} \mathcal {L} _ {C D} (\boldsymbol {\theta}, \boldsymbol {\theta} ^ {-}) = \\ \mathbb {E} _ {\mathbf {z}, n} \left[ d \left(\boldsymbol {f} _ {\boldsymbol {\theta}} \left(\tilde {\mathbf {z}} _ {t _ {n + k}}, \varnothing , t _ {n + k}\right), \boldsymbol {f} _ {\boldsymbol {\theta} ^ {-}} \left(\hat {\mathbf {z}} _ {t _ {n}} ^ {\Psi}, \varnothing , t _ {n}\right)\right) \right], \end{array}\tag{20}
$$

where $d ( \cdot , \cdot )$ denotes a distance metric, and $\psi ( \cdot , \cdot , \cdot , \cdot )$ represents the DDIM [39] PF ODE solver $\boldsymbol { \Psi } _ { \mathrm { D D I M } }$ . The term $\hat { \pmb { z } } _ { t _ { n } } ^ { \psi }$ refers to the solution estimated by the solver when integrating from $t _ { n + k }$ to $t _ { n } \colon$ 

$$
\hat {\mathbf {z}} _ {t _ {n}} ^ {\Psi} \leftarrow \mathbf {z} _ {t _ {n + k}} + \Psi (\mathbf {z} _ {t _ {n + k}}, t _ {n + k}, t _ {n}, \emptyset).\tag{21}
$$

Following [40], we also incorporate a reconstruction-like loss that leverages clean images to better align the distillation training process with the purification objective: 

$$
\mathcal {L} _ {\mathrm{rec}} (\boldsymbol {\theta}) = d \left(\boldsymbol {f} _ {\boldsymbol {\theta}} \left(\tilde {\mathbf {z}} _ {t}, \varnothing , t\right), \mathbf {z}\right)\tag{22}
$$

The training algorithm is detailed in $\mathbf { A l g . }$ 1. Note that while DBLP’s noise bridge distillation uses adversarial examples generated against a fixed ResNet-50 classifier during training, a single trained LCM is used at inference regardless of the downstream classifier. As demonstrated in Section 5.3, this single model generalizes strongly across diverse architectures. 

Leapfrog solver. To enhance the dynamical interpretability of the sampling process, we refine the DDIM-based PF ODE solver using a leapfrog-inspired mechanism. Specifically, we decompose the prediction into a position-like estimate of the clean image and a velocity-like estimate of the noise, which are then updated jointly through a first-order leapfrog integration step [41]: 

$$
\mathbf {z} _ {t - 1} = \mathbf {z} _ {0} + h \cdot \mathbf {v} _ {1 / 2},\tag{23}
$$

where $\mathbf { z } _ { 0 } = \sqrt { \bar { \alpha } _ { t - 1 } } \cdot \hat { \mathbf { z } } _ { 0 }$ represents the predicted clean image, while $\mathbf { v } _ { 0 } = \sqrt { 1 - \bar { \alpha } _ { t - 1 } }$ ⋅ �̂ serves as the midpoint velocity estimate. 


Table 1



Clean accuracy and Robust accuracy (%) results on CIFAR-10. Avg. denotes the average robust accuracy across three types of attack threats, vanilla refers to models without any adversarial defense mechanism. The best results are bolded, and the second best l d l d


<table><tr><td rowspan="2">Architecture</td><td rowspan="2">Type</td><td rowspan="2">Method</td><td rowspan="2">Clean Acc.</td><td rowspan="2"><eq>\uparrow</eq></td><td colspan="4">Robust Acc. <eq>\uparrow</eq></td></tr><tr><td><eq>\ell_{\infty}</eq></td><td><eq>\ell_1</eq></td><td><eq>\ell_2</eq></td><td>Avg.</td></tr><tr><td>WRN-70-16</td><td>-</td><td>Vanilla</td><td>96.36</td><td></td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td></tr><tr><td>WRN-70-16</td><td rowspan="4">AT</td><td>[42]</td><td>91.10</td><td></td><td>65.92</td><td>8.26</td><td>27.56</td><td>33.91</td></tr><tr><td>WRN-70-16</td><td>[43]</td><td>88.54</td><td></td><td>64.26</td><td>12.06</td><td>32.29</td><td>36.20</td></tr><tr><td>WRN-70-16</td><td>Augment w/Diff [44]</td><td>88.74</td><td></td><td>66.18</td><td>9.76</td><td>28.73</td><td>34.89</td></tr><tr><td>WRN-70-16</td><td>Augment w/Diff [45]</td><td>93.25</td><td></td><td>70.72</td><td>8.48</td><td>28.98</td><td>36.06</td></tr><tr><td>MLP+WRN-28-10</td><td rowspan="8">AP</td><td>[46]</td><td>91.89</td><td></td><td>4.56</td><td>8.68</td><td>7.25</td><td>6.83</td></tr><tr><td>UNet+WRN-70-16</td><td>[23]</td><td>87.93</td><td></td><td>37.65</td><td>36.87</td><td>57.81</td><td>44.11</td></tr><tr><td>UNet+WRN-70-16</td><td>GDMP [25]</td><td>93.16</td><td></td><td>22.07</td><td>28.71</td><td>35.74</td><td>28.84</td></tr><tr><td>UNet+WRN-70-16</td><td>ScoreOpt [28]</td><td>91.41</td><td></td><td>13.28</td><td>10.94</td><td>28.91</td><td>17.71</td></tr><tr><td>UNet+WRN-70-16</td><td>Purify++ [47]</td><td>92.18</td><td></td><td>43.75</td><td>39.84</td><td>55.47</td><td>46.35</td></tr><tr><td>UNet+WRN-70-16</td><td>DiffPure [7]</td><td>92.50</td><td></td><td>42.20</td><td>44.30</td><td>60.80</td><td>49.10</td></tr><tr><td>UNet+WRN-70-16</td><td>ADBM [30]</td><td>91.90</td><td></td><td>47.70</td><td>49.60</td><td>63.30</td><td>53.53</td></tr><tr><td>UNet+WRN-70-16</td><td>DBLP (Ours)</td><td>94.8</td><td></td><td>58.4</td><td>59.4</td><td>64.4</td><td>60.73</td></tr></table>


Table 2



Robust accuracy (%) results on CelebA under PGD-10. The best results are bolded, and the second-best results are underlined.


<table><tr><td>Method</td><td>AF ↑</td><td>FN ↑</td><td>MFN ↑</td></tr><tr><td>w/o Defense</td><td>0.0</td><td>0.3</td><td>0.0</td></tr><tr><td>GaussianBlur (<eq>\sigma = 7.0</eq>)</td><td>2.8</td><td>51.4</td><td>2.8</td></tr><tr><td>SHIELD [52]</td><td>17.3</td><td>84.1</td><td>27.6</td></tr><tr><td>OSCP [49]</td><td>86.8</td><td>97.8</td><td>84.9</td></tr><tr><td>DBLP (Ours)</td><td>82.4</td><td>98.8</td><td>91.0</td></tr></table>

## 4.3. Adaptive semantic enhanced purification

Although diffusion models are effective at learning the denoising process from noise to images, relying solely on this process often leads to the loss of fine-grained details [48]. While OSCP [49] attempts to mitigate this by incorporating edge maps to enhance structural information, it uses fixed-threshold Canny edge detection [50], which lacks adaptability to varying attack intensities. Moreover, adversarial perturbations introduce noise that can interfere with accurate edge extraction. To address these issues, we propose Adaptive Semantic Enhancement, a non-trainable, computationally efficient module to aggregate multi-scale edge information, enhancing structural integrity and detail preservation. 

Given an adversarial image $\mathbf { x } _ { 0 } ^ { a } \in \bar { \mathbb { R } ^ { H \times \bar { W } \times 3 } }$ , we construct an �-level Gaussian blur pyramid and apply adaptive thresholding at each level � to compute the corresponding edge map: 

$$
\mathbf {E} _ {l} = \text { Canny } (\text { GaussianBlur } (\mathbf {x} _ {0} ^ {a}, \sigma_ {l})),\tag{24}
$$

where the thresholds are calculated using Otsu [51] algorithm. 

We employ a gradient-guided mechanism to fuse edge maps across different scales. We first upsample all edge maps to a unified resolution $\mathbf { E } _ { l } ,$ , then use gradient consistency to compute the weights for each scale: 

$$
\mathbf {A} _ {l} = \frac {\exp \left(- \| \nabla \mathbf {x} _ {0} ^ {a} - \nabla \tilde {\mathbf {E}} _ {l} \| _ {2} / T ^ {*}\right)}{\sum_ {k = 1} ^ {L} \exp \left(- \| \nabla \mathbf {x} _ {0} ^ {a} - \nabla \tilde {\mathbf {E}} _ {k} \| _ {2} / T ^ {*}\right)}\tag{25}
$$

where $T ^ { * }$ is the temperature parameter. Finally the fused edge map is: 

$$
\mathbf {E} _ {\mathrm{fused}} = \sum_ {l = 1} ^ {L} \mathbf {A} _ {l} \odot \tilde {\mathbf {E}} _ {l}\tag{26}
$$

We then use $\mathbf { E } _ { \mathrm { f u s e d } }$ as a condition in the LCM, resulting in a semantically enhanced purified image. 

## 5. Experiments

## 5.1. Experimental settings

Datasets. We conduct extensive experiments to validate the effectiveness and efficiency of our proposed method across severa widely-used datasets, including CIFAR-10 [61], ImageNet [62], and CelebA [63]. CIFAR-10 consists of 60,000 color images of size 


Table 3



Clean accuracy and Robust accuracy (%) results on ImageNet. The default setting for attack is $\epsilon = 4 / 2 5 5 .$ The best results are bolded, and the second best results are underlined.


<table><tr><td>Method</td><td>Type</td><td>Attack</td><td>Standard Acc. ↑</td><td>Robust Acc. ↑</td><td>Architecture</td></tr><tr><td>w/o Defense</td><td>-</td><td>PGD-100</td><td>80.55</td><td>0.01</td><td>Res-50</td></tr><tr><td>[53]</td><td rowspan="4">AT</td><td>PGD-40</td><td>72.70</td><td>47.00</td><td>Res-152</td></tr><tr><td>[54]</td><td>PGD-100</td><td>53.83</td><td>28.04</td><td>Res-50</td></tr><tr><td>ConvStem [55]</td><td>AutoAttack</td><td>77.00</td><td>57.70</td><td>ConvNeXt-L</td></tr><tr><td>MeanSparse [56]</td><td>AutoAttack</td><td>77.96</td><td>59.64</td><td>ConvNeXt-L</td></tr><tr><td>DiffPure [7]</td><td></td><td>PGD-100</td><td>68.22</td><td>42.88</td><td>Res-50</td></tr><tr><td>DiffPure [7]</td><td></td><td>AutoAttack</td><td>71.16</td><td>44.39</td><td>WRN-50-2</td></tr><tr><td>[57]</td><td></td><td>PGD-200 (ε = 8/255)</td><td>70.41</td><td>41.70</td><td>Res-50</td></tr><tr><td>[27]</td><td></td><td>PGD+EOT</td><td>70.74</td><td>42.15</td><td>Res-50</td></tr><tr><td>[58]</td><td></td><td>PGD+EOT</td><td>68.75</td><td>45.90</td><td>Res-50</td></tr><tr><td>[59]</td><td></td><td>PGD-200 (ε = 8/255)</td><td>73.98</td><td>56.54</td><td>Res-50</td></tr><tr><td>MimicDiffusion [29]</td><td>AP</td><td>AutoAttack</td><td>66.92</td><td>61.53</td><td>Res-50</td></tr><tr><td>ScoreOpt [28]</td><td></td><td>Transfer-PGD</td><td>71.68</td><td>62.10</td><td>WRN-50-2</td></tr><tr><td>[60]</td><td></td><td>PGD-200 (ε = 8/255)</td><td>77.15</td><td>65.04</td><td>Res-50</td></tr><tr><td>OSCP [49]</td><td></td><td>PGD-100</td><td>77.6</td><td>73.8</td><td>Res-50</td></tr><tr><td>DBLP (Ours)</td><td></td><td>PGD-100</td><td>78.2</td><td>75.6</td><td>Res-50</td></tr><tr><td>DBLP (Ours)</td><td></td><td>AutoAttack</td><td>78.0</td><td>74.8</td><td>Res-50</td></tr><tr><td>DBLP (Ours)</td><td></td><td>PGD-200 (ε = 8/255)</td><td>77.4</td><td>74.2</td><td>Res-50</td></tr></table>

## Table 4

A quality comparison between the clean im age � and the purified image $\mathbf { x } _ { \mathrm { p u r } } .$ . The $\mathbf { x } _ { \mathrm { a d v } }$ row reports the metrics between the clean and adversarial images. The best results are bolded, and the second best results are underlined. 

<table><tr><td>Method</td><td>LPIPS↓</td><td>PSNR↑</td><td>SSIM↑</td></tr><tr><td><eq>\mathbf{x}_{\text{adv}}</eq></td><td>0.0975</td><td>34.17</td><td>0.8764</td></tr><tr><td>DiffPure [7]</td><td>0.2616</td><td>24.11</td><td>0.7155</td></tr><tr><td>OSCP [49]</td><td>0.2370</td><td>24.13</td><td>0.7343</td></tr><tr><td>DBLP (Ours)</td><td>0.1012</td><td>26.03</td><td>0.7655</td></tr></table>

$3 2 \times 3 2$ across 10 object classes, representing general-purpose natural scenes. ImageNet is a large-scale visual database with over 14 million human-annotated images spanning more than 20,000 categories. CelebA contains over 200,000 celebrity face images, each annotated with 40 facial attributes and five landmark points, we use a subset of 1000 images for testing. 

Training and evaluation settings. For our pretrained diffusion backbone, we use Stable Diffusion v1.5 [36]. The distillation process is trained for 20,000 iterations with a batch size of 4, a learning rate of 8e−6, and a 500-step warm-up schedule. For our leapfrog solver $\psi _ { \mathrm { l e a p } } ,$ we set � = 20 in Eq. (21) and ℎ = 0.8 in Eq. (23). During training, adversarial noise is generated using PGD-100 with $\epsilon = 4 / 2 5 5 $ , targeting a ResNet-50 [1] classifier. We set � and $T ^ { * }$ in ASE to 3 and 0.1, respectively, both selected empirically as the values yielding optimal performance. All hyperparameters are kept identical across CIFAR-10, ImageNet, and CelebA without per-dataset tuning. 

Evaluation metrics. We evaluate our approach using multiple metrics: clean accuracy (performance on clean data), robust accuracy (performance under adversarial attack), inference time, and image quality metrics including LPIPS [64], PSNR, and SSIM [65]. Al experiments are conducted on NVIDIA RTX 3090 GPU. Inference times in Table 5 are wall-clock measurements for single-image purification. 

## 5.2. Results

## CIFAR-10

We first conduct experiments on the CIFAR-10 dataset, evaluating our method under adversarial threats constrained by $\ell _ { \infty } , \ell _ { 1 } ,$ and $\ell _ { 2 }$ norms. Since DBLP is trained under $\ell _ { \infty }$ attacks, this scenario is considered a seen threat, while the $\ell _ { 1 }$ and $\ell _ { 2 }$ settings are treated as unseen threats. The results are presented in Table 1. Although DBLP belongs to the category of adversarial purification methods, its access to the victim classifier makes it comparable to SOTA adversarial training and purification methods. Adversaria training performs well on seen threats but generalizes poorly to unseen ones, and DiffPure variants offer limited gains. In contrast, DBLP achieves substantially higher robust accuracy on both seen and unseen threats, while preserving strong clean accuracy, It outperforms prior methods by 7.20%. highlighting its robustness. generalization, and efficiency 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/024cb0268f85f6fefcc036ff3d67b914168d8b4d8b462a2bdba619ad27fce0a9.jpg)


## Table 5

Inference time of purification models to purify one image. The best results are bolded, and the second best results are underlined. 

<table><tr><td>Method</td><td>Runtime (s) ↓</td></tr><tr><td>GDMP [25]</td><td><eq>\sim 19</eq></td></tr><tr><td>DiffPure [7]</td><td><eq>\sim 25</eq></td></tr><tr><td>OSCP [49]</td><td><eq>\sim 0.8</eq></td></tr><tr><td>DBLP (Ours)</td><td><eq>\sim 0.2</eq></td></tr></table>

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/b08919fb3d282fb50a4f231558c518ef6cf1c8c6afce1762296c55c4c08a7b7b.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/983b053e91c843e92e00197afce2d4a66c91dd9d6c2f5342ae95aed77e1b6ea5.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/9c71d6e789fbc33acc07821f4d8a86f08eb08b5538c2343010566de4cf9de2a5.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/058b92db3124f5a427cb53f99acf30a34a53cd8515e2fabb066feecc1194e400.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/327198ec5ee5dbedfbe1e8b13de50a5881a9166ba313a06494c8aaaa775c6c23.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/cbf48578f4b91c9b4714d541247730b6032fe4fd521b5fbe5a1b569776c4b2dc.jpg)



(a) clean image


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/f8fe90ddf6b8caf782365ee27452f55bd5659dff3c834df375bd8727cbf07b89.jpg)



(b) adversarial image


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/cc950131f2451ff8ca9da559407e6dfca59d080fe922b3748ce696fd6b7b0e60.jpg)



(c) DiffPure


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/0b14e8a0fbb05b3744cbc216569b1c9cbd41a5d9fa69e03008c4f9ccda7fc813.jpg)



(d) ScoreOpt



(e) OSCP


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/074ddaeb55f5ce74b382aee904c0eac50237a3b092193ce3264f367360d86a01.jpg)



(f) DBLP (Ours)



Fig. 2. Visualization of (a) clean images, (b) adversarial images and (c–f) purified images under different method.


## ImageNet

We further conducted comprehensive experiments on the ImageNet dataset, with results summarized in Table 3. The primary comparison is among AP methods, AT methods here only serve as references, though our DBLP outperforms them as well. Compared to CIFAR-10, adversarial purification methods on this larger-scale dataset can achieve standard accuracy comparable to or even surpassing that of adversarial training, while offering substantially higher robust accuracy. Notably, our method, DBLP, consistently achieves strong performance across various adversarial attacks. Under PGD-100. AutoAttack, and PGD-200 (with € = 8/255) DBLP outperforms previous SOTA approaches by 1.2%, 0.7%, and 0.1% on average, respectively, in terms of both standard and robust accuracy. These results demonstrate the scalability, robustness, and general applicability of DBLP across datasets of different complexity and size. We note that several baselines in Table 3 are evaluated on stronger backbones, whereas DBLP is evaluated on ResNet-50, the weakest architecture in the table. That DBLP still achieves the highest robust accuracy despite this backbone disadvantage strengthens rather than weakens the comparison. Moreover, Table 6 shows that a single DBLP model, trained only against ResNet-50, transfers robustly to six diverse architectures including ViT-B-16 and Swin-B, confirming that its advantage is architecture-agnostic rather than an artifact of backbone choice. 

## CelebA

We further validated the effectiveness of our method on a subset of the CelebA-HO dataset by evaluating it against three representative victim models: ArcFace (AF) [66], FaceNet (FN) [67], and MobileFaceNet (MFN) [68]. Leveraging model weights pretrained on ImageNet. we applied our purification framework to adversarial face images. As shown in Table 2. DBLP significantly enhances purification performance on facial data, demonstrating its robust generalization across image resolutions and domains. 

## 5.3. Transferability

We further evaluated DBLP under the Diff-PGD attack [69]. Diff-PGD constructs adversarial examples by back-propagating gradients through the purifier using a score-function approximation of the diffusion reverse process, with $\epsilon = 8 / 2 5 5$ , step size $\alpha = 2 / 2 5 5$ , 10 attack steps, and EOT averaging over 10 stochastic samples to handle purifier randomness. The LCM was trained using PGD-generated adversarial noise on ResNet-50 and tested for transfer robustness across diverse architectures, including ResNet-50/152, WideResNet-50-2 [70], ConvNeXt-B [71], ViT-B-16 [72], and Swin-B [2]. As shown in Table 6, DBLP consistently outperforms prior SOTA methods under Diff-PGD-10, demonstrating strong cross-architecture robustness. 


Table 6



Robust accuracy (%) on DBLP under Diff-PGD-10 attack $\epsilon = 8 / 2 5 5$ on ImageNet. The best results are bolded, and the second best results are underlined


<table><tr><td>Method</td><td>ResNet-50</td><td>ResNet-152</td><td>WideResNet-50-2</td><td>ConvNeXt-B</td><td>ViT-B-16</td><td>Swin-B</td></tr><tr><td>DiffPure [7]</td><td>53.8</td><td>49.4</td><td>52.2</td><td>43.0</td><td>16.6</td><td>45.2</td></tr><tr><td>OSCP [49]</td><td>59.0</td><td>56.6</td><td>58.0</td><td>49.2</td><td>34.2</td><td>54.0</td></tr><tr><td>DBLP (Ours)</td><td>63.0</td><td>59.4</td><td>60.8</td><td>52.4</td><td>38.2</td><td>58.4</td></tr></table>


Table 7



Ablation study of adaptive semantic enhancement. The best results are bolded, and the second best results are underlined.


<table><tr><td></td><td>Clean Acc.↑</td><td>Robust Acc.↑</td><td>LPIPS↓</td><td>SSIM↑</td></tr><tr><td>w/o edge map</td><td>76.8</td><td>74.2</td><td>0.1386</td><td>0.7409</td></tr><tr><td>Edge map</td><td>77.8</td><td>74.8</td><td>0.1172</td><td>0.7430</td></tr><tr><td>Pyramid edge map</td><td>78.2</td><td>75.6</td><td>0.1012</td><td>0.7655</td></tr></table>


Table 8



Ablation study on different distillation loss. The best results are bolded, and the second best results are underlined.


<table><tr><td>Distillation loss</td><td>Robust Acc. ↑</td><td>LPIPS ↓</td><td>SSIM ↑</td></tr><tr><td>w/o</td><td>65.1</td><td>0.1857</td><td>0.7260</td></tr><tr><td>CD</td><td>73.5</td><td>0.1337</td><td>0.7492</td></tr><tr><td>NBD</td><td>75.6</td><td>0.1012</td><td>0.7655</td></tr></table>

## 5.4. Image quality

Beyond correct classification, adversarial purification also seeks to maintain visual fidelity relative to the clean input. As shown in Table 4, DBLP achieves strong image quality across all three metrics, with purified outputs $\mathbf { x _ { p u r } }$ closely matching both adversarial $\mathbf { X } _ { \mathrm { a d v } }$ and clean images �. This highlights DBLP’s superior visual quality. Qualitative results in Fig. 2 further confirm its ability to preserve fine-grained details. 

## 5.5. Inference time

k l f d ff b d d l f h l f h h d l d l l runtimes in Table 5, are wall-clock times measured by us on the same NVIDIA RTX 3090 GPU, using the official implementations and recommended settings of each method, for single-image purification on ImageNet. As shown in Table 5, DBLP achieves SOTA inference speed and significantly outperforms other methods. On ImageNet, it completes purification in just 0.2 s, greatly accelerating diffusion-based defenses and enabling practical real-time use. 

## 5.6. Ablation study

We conduct ablation studies to assess the adaptive semantic enhancement module in DBLP, with results in Table 7. Omitting edge maps leads to a small drop in robust accuracy but a significant decline in image quality. Using pyramid edge maps further improves both metrics, showing that multi-scale edge representations better capture structural details and enhance visual fidelity. We empirically found performance varies only marginally for $L \in \{ 2 , 3 , 4 \}$ and $T ^ { * } \in [ 0 . 0 5 , 0 . 2 ] ;$ since ASE is a non-trainable inference-time module, its worst-case impact is bounded by the w/o Edge Map setting in Table 7 

We further conduct a parameter analysis on the number of inference steps, as shown in Fig. 3. As the number of steps increases, robust accuracy shows a slight improvement, while sampling time grows significantly. 

We also ablated Noise Bridge Distillation, comparing it with the consistency distillation loss of the Latent Consistency Model. The distillation loss ablation results, summarized in Table 8, demonstrate that NBD consistently outperforms the traditional CD across all metrics, achieving superior robust accuracy and perceptual image quality. This indicates that, by introducing a noise bridge, NBD more effectively aligns the adversarial noise distribution with the clean data distribution, thereby substantially enhancing both model robustness and the quality of purified images. 

## 6. Discussion

We want to clarify the methodology difference between our DBLP and OSCP [49], which serves as the main SOTA baseline in Tables $2 , 3 , 4 , 5 ,$ 6 and Fig. 2. Both DBLP and OSCP accelerate adversarial purification via latent consistency distillation, but they differ fundamentally in how the adversarial perturbation is modeled during distillation. OSCP folds the adversarial perturbation $ { \delta _ { \mathrm { a d v } } }$ directly into the Gaussian noise term, so its coefficient is fixed by the standard noising schedule: 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/c6e0972f-4873-4071-9670-f2442bd6902c/15e3bddd4a84d194146946114dfae47cc1d8403680941c3e789216541c9d537d.jpg)



Fig. 3. Parameter analysis of inference steps.


$$
z _ {t} ^ {*} = \sqrt {\bar {\alpha} _ {t}} z + \sqrt {1 - \bar {\alpha} _ {t}} \epsilon + \sqrt {1 - \bar {\alpha} _ {t}} \delta_ {\mathrm{adv}}.\tag{27}
$$

In contrast, DBLP observes that forcing the adversarial and clean trajectories to share the same consistency target induces a trajectory misalignment that does not vanish as �→0 (Eq. (9)). We therefore construct an explicit bridge $\tilde { z } _ { t } = z _ { t } ^ { a } - k _ { t } \epsilon _ { a } ,$ , where $k _ { t }$ is l h b d d ff d d l d f f h b d d $k _ { 0 } = 1 , k _ { T } = 0$ and the requirement that the sampling distribution be independent of the unknown $\epsilon _ { a }$ at inference (Eqs. (11)–(18)), yielding 

$$
\tilde {z} _ {t} = \sqrt {\bar {\alpha} _ {t}} z _ {0} + \sqrt {1 - \bar {\alpha} _ {t}} \epsilon + \frac {\bar {\alpha} _ {T} (1 - \bar {\alpha} _ {t})}{\sqrt {\bar {\alpha} _ {t}} (1 - \bar {\alpha} _ {T})} \epsilon_ {a}.\tag{28}
$$

Thus OSCP performs adversarial-Gaussian noise mixing, whereas DBLP performs bridge-based trajectory alignment: the adversarial-to-clean alignment problem is embedded into the distillation objective itself, with theoretical constraints, a closed-form solution, and inference feasibility without access to $\epsilon _ { a } .$ 

## 7. Conclusion

In this work, we propose DBLP, an efficient diffusion-based adversarial purification framework. By introducing noise bridge distillation into the LCM, DBLP establishes a direct bridge between the adversarial and clean data distributions, significantly improving both robust accuracy and inference efficiency. Additionally, the adaptive semantic enhancement module fuses pyramid edge maps as the conditioning input for the LCM, leading to superior visual quality in purified images. Together, these advancements bring the scientific community closer to practical, real-time purification systems. 

Despite its strong performance, DBLP has several limitations. First, while ∼0.2 s is fast for diffusion-based purification, it is stil slower than non-generative defenses. Second, evaluation on very high-resolution images has not been conducted. We place them as future directions. 

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper. 

## Acknowledgments

The authors gratefully acknowledge the support of the InnovaLab.ai GPU Academic Grant Program, which provided the computational resources used in this work. 

## Data availability

Data will be made available on request. 

## References



[1] He Kaiming, Zhang Xiangyu, Ren Shaoqing, Sun Jian. Deep residual learning for image recognition. In: 2016 IEEE conference on computer vision and pattern recognition. CVPR, 2016, p. 770–8. http://dx.doi.org/10.1109/CVPR.2016.90. 





[2] Liu Ze, Lin Yutong, Cao Yue, Hu Han, Wei Yixuan, Zhang Zheng, Lin Stephen, Guo Baining. Swin transformer: Hierarchical vision transformer using shifted windows. In: Proceedings of the IEEE/CVF international conference on computer vision. ICCV, 2021, p. 10012–22. 





[3] Szegedy Christian, Zaremba Wojciech, Sutskever Ilya, Bruna Joan, Erhan Dumitru, Goodfellow Ian, Fergus Rob. Intriguing properties of neural networks. In: International conference on learning representations. 2014. 





[4] Huang Chihan, Shen Xiaobo. HUANG: A robust diffusion model-based targeted adversarial attack against deep hashing retrieval. Proc AAAI Conf Artif Intell 2025;39(4):3626–34. http://dx.doi.org/10.1609/aaai.v39i4.32377, URL https://ojs.aaai.org/index.php/AAAI/article/view/32377. 





[5] Madry Aleksander, Makeloy Aleksandar, Schmidt Ludwig, Tsipras Dimitris, Vladu Adrian, Towards deep learning models resistant to adversarial attacks In: International conference on learning representations. 2018. 





[6] Ho Jonathan, Jain Ajay, Abbeel Pieter. Denoising diffusion probabilistic models. In: Proceedings of the 34th international conference on neural information processing systems. NIPS ’20, Red Hook, NY, USA: Curran Associates Inc.; 2020. 





[7] Nie Weili, Guo Brandon, Huang Yujia, Xiao Chaowei, Vahdat Arash, Anandkumar Animashree. Diffusion models for adversarial purification. In: Chaudhuri Kamalika, Jegelka Stefanie, Song Le, Szepesvari Csaba, Niu Gang, Sabato Sivan, editors. Proceedings of the 39th international conference on machine learning. Proceedings of machine learning research, vol. 162, PMLR; 2022, p. 16805–27, URL https://proceedings.mlr.press/v162/nie22a.html. 





[8] Chi Lijun, Msahli Mounira, Zhang Qingjie, Qiu Han, Zhang Tianwei, Memmi Gerard, Qiu Meikang. Adversarial attacks on autonomous driving systems in the physical world: A survey. IEEE Trans Intell Veh 2024;1–22. http://dx.doi.org/10.1109/TIV.2024.3484152. 





[9] Wang Xin, Jiang Hongkai, Mu Mingzhe, Dong Yutong. A trackable multi-domain collaborative generative adversarial network for rotating machinery fault diagnosis. Mech Syst Signal Process 2025:224:111950. http://dx.doi.org/10.1016/j.ymssp.2024.111950, URL https://www.sciencedirect.com/science article/pii/S0888327024008483. 





[10] Luo Simian, Tan Yiqin, Huang Longbo, Li Jian, Zhao Hang. Latent consistency models: Synthesizing high-resolution images with few-step inference. 2023, arXiv:2310.04378. 





[11] Goodfellow Ian, Shlens Jonathon, Szegedy Christian. Explaining and harnessing adversarial examples. In: International conference on learning representations. 2015, URL http://arxiv.org/abs/1412.6572. 





[12] Lau Chun Pong, Liu Jiang, Souri Hossein, Lin Wei-An, Feizi Soheil, Chellappa Rama. Interpolated joint space adversarial training for robust and generalizable defenses. IEEE Trans Pattern Anal Mach Intell 2023:45(11):13054–67. http://dx.doi.org/10.1109/TPAMI.2023.3286772 





[13] Zhang Hongyang, Yu Yaodong, Jiao Jiantao, Xing Eric, Ghaoui Laurent El, Jordan Michael. Theoretically principled trade-off between robustness and accuracy. In: Chaudhuri Kamalika, Salakhutdinov Ruslan, editors. Proceedings of the 36th international conference on machine learning. Proceedings of machine learning research, vol. 97, PMLR; 2019, p. 7472–82, URL https://proceedings.mlr.press/v97/zhang19p.html 





[14] Oin Chongli, Martens James, Gowal Sven, Krishnan Dilip, Dyiiotham Krishnamurthy (Di). Fawzi Alhussein, De Soham, Stanforth Robert, Kohli Pushmeet Adversarial robustness through local linearization. In: Proceedings of the 33rd international conference on neural information processing systems. Red Hook, NY, USA: Curran Associates Inc.; 2019. 





[15] Zhou Dawei, Wang Nannan, Gao Xinbo, Han Bo, Wang Xiaoyu, Zhan Yibing, Liu Tongliang. Improving adversarial robustness via mutual information estimation. In: Chaudhuri Kamalika, Jegelka Stefanie, Song Le, Szepesvari Csaba, Niu Gang, Sabato Sivan, editors. Proceedings of the 39th internationa conference on machine learning. Proceedings of machine learning research, vol. 162, PMLR; 2022, p. 27338–52, URL https://proceedings.mlr.press/v162/ zhou22j.html. 





[16] Laidlaw Cassidy, Singla Sahil, Feizi Soheil. Perceptual adversarial robustness: Defense against unseen threat models. In: International conference on learning representations. 2021. 





[17] Wong Eric, Rice Leslie, Kolter J Zico. Fast is better than free: Revisiting adversarial training. In: International conference on learning representations. 2020. 





[18] Jafari Mostafa, Shameli-Sendi Alireza. Evaluating the robustness of adversarial defenses in Malware detection systems. Comput Electr Eng 2026;130:110845. http://dx.doi.org/10.1016/j.compeleceng.2025.110845, URL https://www.sciencedirect.com/science/article/pii/S0045790625007888. 





[19] Saha Sajal, Das Saikat, Carvalho Glaucio HS. A hybrid deep learning model for adversarially resilient internet traffic prediction. Comput Electr Eng 2026;130:110832. http://dx.doi.org/10.1016/j.compeleceng.2025.110832, URL https://www.sciencedirect.com/science/article/pii/S004579062500775X. 





[20] Xu Lijuan, Yang Zhi, Zhao Dawei, Yu Fuqiang, Zhou Yang, Zhang Hu. G-VAE: Variational autoencoder-based adversarial attacks and defenses in industria control systems. Comput Electr Eng 2025;124:110290. http://dx.doi.org/10.1016/j.compeleceng.2025.110290, URL https://www.sciencedirect.com/science/ article/pii/S0045790625002332. 





[21] Pavan Venkata Sainadh Reddy Daka, Vivek Yelleti, Pranay Gopi, Ravi Vadlamani. Chaotic variational auto encoder-based adversarial machine learning. Comput Electr Eng 2025:128:110646. http://dx.doi.org/10.1016/i.compeleceng.2025.110646, URL https://www.sciencedirect.com/science/article/pii/ S0045790625005890 





[22] Samangouei Pouya, Kabkab Maya, Chellappa Rama. Defense-GAN: Protecting classifiers against adversarial attacks using generative models. In: Internationa conference on learning representations. 2018. 





[23] Yoon Jongmin, Hwang Sung Ju, Lee Juho. Adversarial purification with score-based generative models. In: Meila Marina, Zhang Tong, editors. Proceedings of the 38th international conference on machine learning. Proceedings of machine learning research, vol. 139, PMLR; 2021, p. 12062–72, URL https://proceedings.mlr.press/v139/yoon21a.html. 





[24] Song Yang, Sohl-Dickstein Jascha, Kingma Diederik P, Kumar Abhishek, Ermon Stefano, Poole Ben. Score-based generative modeling through stochastic differential equations. In: International conference on learning representations. 2021. 





[25] Wang Jinyi, Lyu Zhaoyang, Lin Dahua, Dai Bo, Fu Hongfei. Guided diffusion model for adversarial purification. 2022, arXiv:2205.14969. URL https: //arxiv.org/abs/2205.14969. 





[26] Wu Quanlin, Ye Hang, Gu Yuntian. Guided diffusion model for adversarial purification from random noise. 2022, arXiv:2206.10875. URL https: //arxiv.org/abs/2206.10875. 





[27] Lee Minjong, Kim Dongwoo. Robust evaluation of diffusion-based adversarial purification. In: Proceedings of the IEEE/CVF international conference on computer vision. ICCV. 2023, p. 134–44. 





[28] Zhang Boya, et al. Enhancing adversarial robustness via score-based optimization. In: Proceedings of the 37th international conference on neural information processing systems. NIPS '23, Red Hook, NY, USA: Curran Associates Inc.: 2023. 





[29] Song Kaiyu, Lai Hanjiang, Pan Yan, Yin Jian. MimicDiffusion: Purifying adversarial perturbation via mimicking clean diffusion model. In: Proceedings of the JEEE/CVF conference on computer vision and pattern recognition. CVPR. 2024, p. 24665–74. 





[30] Li Xiao, Sun Wenxuan, Chen Huanran, Li Oiongxiu, Liu Yining, He Yingzhe, Shi Jie, Hu Xiaolin, ADBM: Adversarial diffusion bridge model for reliable adversarial purification. In: International conference on learning representations. 2025. 





[31] Ho Jonathan, Salimans Tim, Gritsenko Alexey, Chan William, Norouzi Mohammad, Fleet David J. Video diffusion models. In: Kovejo S. Mohamed S Agarwal A, Belgrave D, Cho K, Oh A, editors. Advances in neural information processing systems. Vol. 35, Curran Associates, Inc.; 2022, p. 8633–46, URL https://proceedings.neurips.cc/paper files/paper/2022/file/39235c56aef13fb05a6adc95eb9d8d66-Paper-Conference.pdf. 





[32] Luo Shitong, Hu Wei. Diffusion probabilistic models for 3D point cloud generation. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. CVPR, 2021, p. 2837–45. 





[33] Huang Chihan, Tang Hao. ScoreAdv: Score-based targeted generation of natural adversarial examples via diffusion models. 2025, arXiv:2507.06078. URL https://arxiv.org/abs/2507.06078. 





[34] Karras Tero, Aittala Miika, Aila Timo, Laine Samuli. Elucidating the design space of diffusion-based generative models. In: Koyejo S, Mohamed S, Agarwal A, Belgrave D, Cho K, Oh A, editors. Advances in neural information processing systems. Vol. 35, Curran Associates, Inc.; 2022, p. 26565–77, URL https://proceedings.neurips.cc/paper_files/paper/2022/file/a98846e9d9cc01cfb87eb694d946ce6b-Paper-Conference.pdf. 





[35] Song Yang, Dhariwal Prafulla, Chen Mark, Sutskever Ilya. Consistency models. In: Krause Andreas, Brunskill Emma, Cho Kyunghyun, Engelhardt Barbara Sabato Sivan, Scarlett Jonathan, editors. Proceedings of the 40th international conference on machine learning. Proceedings of machine learning research, vol. 202, PMLR; 2023, p. 32211–52, URL https://proceedings.mlr.press/v202/song23a.html. 





[36] Rombach Robin, Blattmann Andreas, Lorenz Dominik, Esser Patrick, Ommer Björn. High-resolution image synthesis with latent diffusion models. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. CVPR, 2022, p. 10684–95. 





[37] Luo Simian, Tan Yiqin, Patil Suraj, Gu Daniel, von Platen Patrick, Passos Apolinário, Huang Longbo, Li Jian, Zhao Hang. LCM-LoRA: A universa stable-diffusion acceleration module. 2023. arXiv:2311.05556. URL. https://arxiv.org/abs/2311.05556. 





[38] Dhariwal Prafulla, Nichol Alex. Diffusion models beat GANs on image synthesis. In: Proceedings of the 35th international conference on neural information processing systems. NIPS ’21, Red Hook, NY, USA: Curran Associates Inc.; 2021. 





[39] Song Jiaming, Meng Chenlin, Ermon Stefano. Denoising diffusion implicit models. In: International conference on learning representations. 2022 





[40] Kim Dongjun, Lai Chieh-Hsin, Liao Wei-Hsiang, Murata Naoki, Takida Yuhta, Uesaka Toshimitsu, He Yutong, Mitsufuji Yuki, Ermon Stefano. Consistency trajectory models: Learning probability flow ODE trajectory of diffusion. In: International conference on learning representations. 2024. 





[41] Verlet Loup. Computer ‘‘experiments’’ on classical fluids. I. Thermodynamical properties of Lennard-Jones molecules. Phys Rev 1967;159:98–103. http://dx.doi.org/10.1103/PhysRev.159.98, URL https://link.aps.org/doi/10.1103/PhysRev.159.98. 





[42] Gowal Sven, Qin Chongli, Uesato Jonathan, Mann Timothy, Kohli Pushmeet. Uncovering the limits of adversarial training against norm-bounded adversaria examples. 2021, arXiv:2010.03593. URL https://arxiv.org/abs/2010.03593. 





[43] Rebuffi Sylvestre-Alvise, Gowal Sven, Calian Dan, Stimberg Florian, Wiles Olivia, Mann Timothy. Data augmentation can improve robustness. In: Proceedings of the 35th international conference on neural information processing systems. NIPS '21, Red Hook, NY, USA: Curran Associates Inc.: 2021 





[44] Gowal Sven, Rebuffi Sylvestre-Alvise, Wiles Olivia, Stimberg Florian, Calian Dan, Mann Timothy. Improving robustness using generated data. In: Proceedings of the 35th international conference on neural information processing systems. NIPS ’21, Red Hook, NY, USA: Curran Associates Inc.; 2021. 





[45] Wang Zekai, Pang Tianvu, Du Chao, Lin Min, Liu Weiwei, Yan Shuicheng. Better diffusion models further improve adversarial training, In: Proceedings of the 40th international conference on machine learning. ICML ’23, JMLR.org; 2023. 





[46] Shi Changhao, Holtz Chester, Mishne Gal. Online adversarial purification based on self-supervision. In: International conference on learning representations. 2021. 





[47] Zhang Boya, et al. Purify++: Improving diffusion-purification with advanced diffusion models and control of randomness. 2023, arXiv:2310.18762. URL https://arxiv.org/abs/2310.18762. 





[48] Berrada Tariq, Astolfi Pietro, Hall Melissa, Havasi Marton, Benchetrit Yohann, Romero-Soriano Adriana, Alahari Karteek, Drozdzal Michal, Verbeek Jakob. Boosting latent diffusion with perceptual objectives. In: International conference on learning representations. 2025. 





[49] Lei Chun Tong, Yam Hon Ming, Guo Zhongliang, Qian Yifei, Lau Chun Pong. Instant adversarial purification with adversarial consistency distillation. In: Proceedings of the computer vision and pattern recognition conference. CVPR, 2025, p. 24331–40. 





[50] Canny John. A computational approach to edge detection. IEEE Trans Pattern Anal Mach Intell 1986:PAMI-8(6):679–98. http://dx.doi.org/10.1109/TPAMI 1986.4767851. 





[51] Otsu Nobuyuki. A threshold selection method from gray-level histograms. IEEE Trans Syst Man Cybern 1979;9(1):62–6. http://dx.doi.org/10.1109/TSMC. 1979.4310076. 





[52] Das Nilaksh, Shanbhogue Madhuri, Chen Shang-Tse, Hohman Fred, Li Siwei, Chen Li, Kounavis Michael E, Chau Duen Horng. SHIELD: Fast, practical defense and vaccination for deep learning using JPEG compression. In: Proceedings of the 24th ACM SIGKDD international conference on knowledge discovery & data mining. KDD ’18, New York, NY, USA: Association for Computing Machinery; 2018, p. 196–204. http://dx.doi.org/10.1145/3219819.3219910. 





[53] Schott Lukas, Rauber Jonas, Bethge Matthias, Brendel Wieland. Towards the first adversarially robust neural network model on MNIST. In: Internationa conference on learning representations. 2019. 





[54] Wang Haohan, Wu Xindi, Huang Zeyi, Xing Eric P. High-frequency component helps explain the generalization of convolutional neural networks. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. CVPR, 2020. 





[55] Singh Naman D, et al. Revisiting adversarial training for ImageNet: Architectures, training and generalization across threat models. In: Proceedings of the 37th international conference on neural information processing systems. NIPS ’23, Red Hook, NY, USA: Curran Associates Inc.; 2023. 





[56] Amini Sajjad, Teymoorianfard Mohammadreza, Ma Shiqing, Houmansadr Amir. MeanSparse: Post-training robustness enhancement through mean-centered feature sparsification. 2024, arXiv:2406.05927. URL https://arxiv.org/abs/2406.05927. 





[57] Bai Mingyuan, Huang Wei, Li Tenghui, Wang Andong, Gao Junbin, Caiafa Cesar F, Zhao Qibin. Diffusion models demand contrastive guidance for adversaria purification to advance. In: Salakhutdinov Ruslan, Kolter Zico, Heller Katherine, Weller Adrian, Oliver Nuria, Scarlett Jonathan, Berkenkamp Felix, editors. Proceedings of the 41st international conference on machine learning. Proceedings of machine learning research, vol. 235, PMLR; 2024, p. 2375–91, URL https://proceedings.mlr.press/v235/bai24b.html 





[58] Lin Guang, Tao Zerui, Zhang Jianhai, Tanaka Toshihisa, Zhao Qibin. Adversarial guided diffusion models for adversarial purification. 2025, arXiv: 2403.16067. URL https://arxiv.org/abs/2403.16067. 





[59] Zollicoffer Geigh, Vu Minh N. Nebgen Ben, Castorena Juan, Alexandroy Boian, Bhattarai Manish, LoRID: Low-rank iterative diffusion for adversarial purification. Proc AAAI Conf Artif Intell 2025;39(21):23081–9. http://dx.doi.org/10.1609/aaai.v39i21.34472, URL https://ojs.aaai.org/index.php/AAAI/ article/view/34472. 





[60] Pei Gaozheng, Ma Ke, Sun Yingfei, Xu Qianqian, Huang Qingming. Diffusion-based adversarial purification from the perspective of the frequency domain. 2025. arXiv:2505.01267. URL https://arxiv.org/abs/2505.01267. 





[61] Krizhevsky Alex, et al. Learning multiple layers of features from tiny images. In: California institute of technology. 2009 





[62] Deng Jia, Dong Wei, Socher Richard, Li Li-Jia, Li Kai, Fei-Fei Li. ImageNet: A large-scale hierarchical image database, In: 2009 IEEE conference op computer vision and pattern recognition. 2009, p. 248–55. http://dx.doi.org/10.1109/CVPR.2009.5206848. 





[63] Liu Ziwei, Luo Ping, Wang Xiaogang, Tang Xiaoou. Deep learning face attributes in the wild. In: Proceedings of international conference on computer vision. ICCV. 2015. 





[64] Zhang Richard, Isola Phillip, Efros Alexei A. Shechtman Eli, Wang Oliver, The unreasonable effectiveness of deep features as a perceptual metric, In Proceedings of the JEEE conference on computer vision and pattern recognition. CVPR. 2018. 





[65] Horé Alain, Ziou Diemel, Image quality metrics: PSNR ys, SSIM. In: 2010 20th international conference on pattern recognition, 2010, p. 2366–9. http://dx.doi.org/10.1109/ICPR.2010.579. 





[66] Deng Jiankang, Guo Jia, Xue Niannan, Zafeiriou Stefanos. ArcFace: Additive angular margin loss for deep face recognition. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. CVPR, 2019. 





[67] Schroff Florian, Kalenichenko Dmitry, Philbin James. FaceNet: A unified embedding for face recognition and clustering. In: 2015 IEEE conference on computer vision and pattern recognition. CVPR, 2015, p. 815–23. http://dx.doi.org/10.1109/CVPR.2015.7298682. 





[68] Chen Sheng, Liu Yang, Gao Xiang, Han Zhen. MobileFaceNets: Efficient CNNs for accurate real-time face verification on mobile devices. 2018, p. 428–38 





[69] Xue Haotian, Araujo Alexandre, Hu Bin, Chen Yongxin. Diffusion-based adversarial sample generation for improved stealthiness and controllability. In: Oh A, Naumann T, Globerson A, Saenko K, Hardt M, Levine S, editors. Advances in neural information processing systems. Vol. 36, Curran Associates, Inc.; 2023, p. 2894–921, URL https://proceedings.neurips.cc/paper_files/paper/2023/file/088463cd3126aef2002ffc69da42ec59-Paper-Conference.pdf. 





[70] Zagoruyko Sergey, Komodakis Nikos. Wide residual networks. In: Richard C. Wilson Edwin R Hancock, Smith William AP, editors. Proceedings of the british machine vision conference. BMVC, BMVA Press; 2016, p. 87.1–87.12. http://dx.doi.org/10.5244/C.30.87. 





[71] Liu Zhuang, Mao Hanzi, Wu Chao-Yuan, Feichtenhofer Christoph, Darrell Trevor, Xie Saining. A ConvNet for the 2020s. In: 2022 IEEE/CVF conference on computer vision and pattern recognition. CVPR, 2022, p. 11966–76. http://dx.doi.org/10.1109/CVPR52688.2022.01167. 





[72] Kolesnikov Alexander, Dosovitskiy Alexey, Weissenborn Dirk, Heigold Georg, Uszkoreit Jakob, Beyer Lucas, Minderer Matthias, Dehghani Mostafa, Houlsby Neil, Gelly Sylyain, Unterthiner Thomas, Zhai Xiaohua. An image is worth 16x16 words: Transformers for image recognition at scale. In International conference on learning representations. 2021. 

