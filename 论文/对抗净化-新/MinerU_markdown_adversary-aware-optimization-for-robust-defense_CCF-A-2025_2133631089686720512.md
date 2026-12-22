# Adversary Aware Optimization for Robust Defense

Daniel Wesego Department of Computer Science University of Illinois Chicago Chicago, IL 60607 dweseg2@uic.edu 

Pedram Rooshenas Department of Computer Science University of Illinois Chicago Chicago, IL 60607 pedram@uic.edu 

## Abstract

Deep neural networks remain highly susceptible to adversarial attacks, where small, subtle perturbations to input images may induce misclassification. We propose a novel optimization-based purification framework that directly removes these perturbations by maximizing a Bayesian-inspired objective combining a pretrained diffusion prior with a likelihood term tailored to the adversarial perturbation space. Our method iteratively refines a given input through gradient-based updates of a combined score-based loss to guide the purification process. Unlike existing optimization-based defenses that treat adversarial noise as generic corruption, our approach explicitly integrates the adversarial landscape into the objective. Experiments performed on CIFAR-10 and CIFAR-100 demonstrate strong robust accuracy against a range of common adversarial attacks. Our work offers a principled testtime defense grounded in probabilistic inference using score-based generative models. Our code can be found at https://github.com/rooshenasgroup/aaopt. 

## 1 Introduction

Neural networks have surpassed human accuracy on many vision benchmarks, yet they remain alarmingly vulnerable to adversarial examples – worst-case perturbations that change model predictions with high confidence [Szegedy et al., 2014, Goodfellow et al., 2015, Carlini and Wagner, 2017b]. Research increasingly suggests that this fragility arises from multiple interacting geometric factors as deep models partition the input space into a mosaic of piecewise linear (or gently nonlinear) regions with large local Lipschitz constants, which means that even tiny steps can radically reorder the logits [Hein and Andriushchenko, 2017, Fawzi et al., 2018, Yang et al., 2020]. 

The generation of an adversarial example can be expressed as a problem of finding a minimally perturbed version of an input that changes the classification output. Given a clean image x with true label y, and a model f, an adversary seeks a perturbation γ bounded by a norm constraint $\| \gamma \| _ { p } \leq \epsilon$ that maximizes the classification loss: 

$$
\max _ {\| \boldsymbol {\gamma} \| _ {p} \leq \epsilon} \mathcal {L} \big (f (\mathbf {x} + \boldsymbol {\gamma}), y \big).\tag{1}
$$

Powerful gradient-based attack methods are commonly used to find such perturbations. For instance, projected gradient descent (PGD) [Madry et al., 2018a] iteratively crafts an adversarial example by taking steps in the direction of the sign of the gradient: $\mathbf { x } ^ { ( t + 1 ) } = \Pi _ { \| \gamma \| _ { p } \leq \epsilon } \big ( \mathbf { x } ^ { ( t ) } +$ α sign $( \nabla _ { \mathbf { x } ^ { ( t ) } } \mathcal { L } ( f ( \mathbf { x } ^ { ( t ) } ) , y ) ) )$ . Another notable approach, the Carlini–Wagner (CW) attack [Carlini and Wagner, 2017a], solves a margin-based optimization problem to find the minimum perturbation γ required to induce misclassification, i.e., $\bar { f } ( { \bf x } + \gamma ) \ne \bar { y } .$ . These methods underscore how model gradients can be exploited to identify subtle yet effective input alterations. 

By ascending the input gradient of the loss, which often has a significant component orthogonal to the data manifold, gradient based attacks pierce through the fragile margins between classes. While gradients are not strictly orthogonal, even small $\ell _ { \infty }$ perturbations can cross decision boundaries in high-dimensional pixel spaces by targeting the most sensitive non-robust features. The structure of ReLU networks further exacerbates this vulnerability: within each activation pattern the model behaves affinely, allowing first-order optimization to be highly effective, while rapid switching between activation regions ensures that vulnerable directions are densely interleaved with benign ones [Qin et al., 2019]. 

Adversarial training (AT) defends a classifier by augmenting each mini-batch with worst-case perturbations and solving a min–max objective [Madry et al., 2018b]. Empirically, this paradigm remains the de facto gold standard for $\ell _ { \infty }$ and $\ell _ { 2 }$ threat models: models trained with AT are the hardest to break on standard robustness benchmarks. Subsequent variants such as TRADES [Zhang et al., 2019], MART [Wang et al., 2020], and AWP [Wu et al., 2020] explicitly balance clean accuracy and robust loss or perturb the weights to enlarge margins, partially alleviating the well-known accuracy–robustness trade-off. 

Despite these gains, AT still faces significant practical hurdles. Generating multi-step adversarial examples for every mini-batch inflates training cost by 2–30×, even with accelerations like Free [Shafahi et al., 2019] and Fast AT [Wong et al., 2020]. When access is limited to a fixed pretrained network, common in industrial pipelines or third-party deployments, full adversarial retraining may be infeasible. While parameter-efficient robust adapters and adversarial fine-tuning offer partial solutions, they still incur non-trivial compute. Furthermore, robustness learned under one norm and radius does not necessarily transfer to other threat models or distribution shifts, though recent work on multi-norm training and data augmentation has made progress in this direction [Gowal et al., 2021]. 

A complementary line of work completely avoids retraining by purifying the input at test time. In this paradigm, the adversarial input $\hat { \mathbf { x } } = \mathbf { x } + \boldsymbol { \gamma }$ is treated as a corrupted observation, and the goal is to recover a reconstruction x˜ that both lies near ˆx and has high likelihood under a learned data prior. Early approaches such as PixelDefend [Song et al., 2018] and Defense-GAN [Samangouei et al., 2018] frame this as an optimization problem or projection onto the manifold of a generative model trained on clean data. A more general perspective is offered by the framework of Regularization by Denoising (RED) [Romano et al., 2017], which shows that any powerful denoiser implicitly defines a regularizer corresponding to an implicit data prior. Under this view, purification reduces to solving the following optimization problem: 

$$
\min _ {\mathbf {x}} - \log p (\hat {\mathbf {x}} | \mathbf {x}) + \lambda \mathbf {x} ^ {T} [ \mathbf {x} - D (\mathbf {x}) ],\tag{2}
$$

where $\mathcal { D } ( \mathbf { x } )$ is the denoising function. 

Modern work replaces heuristic denoisers with score-based generative models. A diffusion model is trained to predict the score $\nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } )$ under Gaussian noise at multiple scales; at test time, a stochastic sampler is run that iteratively nudges ˆx toward high-density regions [Zhang et al., 2023, Nie et al., 2022b]. Because the score network is trained solely on Gaussian-corrupted data and never sees adversarial perturbations, it implicitly treats the perturbation as generic Gaussian noise – an assumption that can fail when adversarial attacks exploit directions lying in low-probability yet classifier-sensitive subspaces. 

Adversarial perturbations, in general, differ from random corruptions in that they are intentional, geometry-aware, and often exploit highly structured, non-robust directions in the input space. Crucially, these perturbations are not merely local, and they exhibit global regularities. Moosavi-Dezfooli et al. [2017] shows that a single, fixed perturbation vector can fool most inputs, implying that decision boundaries are consistently oriented across different regions of the input space. Taken together, these local (gradient-based) and global (shared-structure) properties suggest that adversarial perturbations are not arbitrary noise, but follow statistically learnable patterns. 

This insight motivates the development of learned perturbation models, which aim to approximate the distribution of adversarial directions, improving purification strategies that go beyond the generic denoising distribution of adversarial directions. Our method draws inspiration from test-time optimization strategies [Zhang et al., 2023, Mardani et al., 2024, Cohen et al., 2021] that recover inputs by minimizing a tailored loss function. Rather than assuming a simple Gaussian model to approximate $p ( \hat { \mathbf { x } } \mid \mathbf { x } )$ , we explicitly capture the true adversarial perturbation distribution by training a score-based diffusion model. This model learns the gradient of the log-likelihood under realistic attack patterns, which we then combine with the pretrained diffusion prior’s score to direct the optimization. Because training a conditional score model for the likelihood term, similar to the prior, is going to be expensive, we propose a lightweight score network to learn only the attack perturbations. This principled approach retains the strong generative power of the prior diffusion model and explicitly accounts for the adversarial structure using the perturbation model. Because it is based on optimization, it avoids the full reverse sampling process, offering a more efficient and robust defense mechanism. 

Our contributions can be summarized as follows: 

• We introduce a novel adversarial defense framework that employs score-based adversarial optimization with diffusion models, designed to maximize the posterior probability $p ( \mathbf { x } \mid \hat { \mathbf { x } } )$ of clean images given inputs that may be clean or adversarially perturbed. 

• Our proposed score-based diffusion optimization formulation integrates knowledge of the adversarial landscape into the purification process, making the defense more robust to attacks. The likelihood term $p ( \hat { \mathbf { x } } \mid \mathbf { x } )$ is learned using an efficient, trainable perturbation model implemented as a score-based diffusion network without retraining the classifier. 

• We validate our approach on CIFAR-10, CIFAR-100, and other datasets against strong adversarial attacks, achieving superior robust accuracy compared to state-of-the-art diffusionbased defenses. Our approach removes adversarial distortions while faithfully retaining the underlying image content, demonstrating its potential for practical robust systems. 

## 2 Method

In this section, we describe our score-based optimization framework for adversarial purification. We begin with preliminary sections on diffusion models for adversarial purification. We then continue to present our approach, starting with the motivation and then formulating purification as a maximum a posteriori (MAP) estimation problem, deriving a tractable objective using pretrained diffusion and perturbation score networks, and then presenting an efficient iterative algorithm for test-time refinement. 

## 2.1 Diffusion Models for Purification

Diffusion models [Sohl-Dickstein et al., 2015, Ho et al., 2020] (also known as score-based generative models Song and Ermon [2019], Song et al. [2021]) are a class of deep generative models that learn to synthesize data by reversing a gradual noising process. During the forward diffusion process, a data sample $\mathbf { x } _ { 0 } \sim q _ { \mathrm { d a t a } } ( \mathbf { x } )$ is progressively corrupted by adding Gaussian noise according to a schedule $\{ \beta _ { t } \} _ { t = 1 } ^ { T }$ . After $T$ steps, x<sub>T</sub> is nearly an isotropic Gaussian regardless of $\mathbf { x } _ { \mathrm { 0 } }$ . A diffusion model learns the reverse denoising dynamics: starting from pure noise $\mathbf { x } _ { T } \sim \mathcal { N } ( 0 , I )$ to produce samples that follow the data distribution. Training of diffusion models is typically done by denoising score matching Song and Ermon [2019] or an equivalent variational bound Ho et al. [2020]. In practice, a neural network $s _ { \theta } ( \mathbf { x } _ { t } , t )$ is trained to predict either the added noise $\epsilon _ { t }$ or the score (gradient of the log density) at each timestep using squared error loss. Sampling then proceeds by reversing this process, either via discrete timesteps [Ho et al., 2020] or continuous SDE/ODE formulations [Song et al., 2021]. 

Building on this generative capability, diffusion models have become a cornerstone of adversarial purification. In this setting, a potentially perturbed input $\hat { \mathbf { x } } = \mathbf { x } + \boldsymbol { \gamma }$ is first injected with a small amount of Gaussian noise by forward diffusing it to get $\mathbf { x } _ { t }$ and then denoised through t reverse diffusion steps to produce a purified output $\tilde { \mathbf { x } } \equiv \boldsymbol { \Phi } ( \hat { \mathbf { x } } )$ . The classifier $f$ is applied to x˜ in hopes of recovering the original prediction, $f ( \tilde { \mathbf { x } } ) ~ = ~ f ( \mathbf { x } )$ While diffusion purification methods are effective at mitigating adversarial perturbations, they are not without drawbacks. The stochastic and non-differentiable nature of the reverse process can obscure gradients, yet remains vulnerable to proper adaptive attacks such as PGD-EOT [Lee and Kim, 2023]. 

## 2.2 Motivation

Diffusion purification methods mainly rely on an unspervised approach where a pretrained diffusion prior can be applied to a broad range of classifiers without retraining. While this classifier-agnostic approach broadens applicability, it leaves unexploited the rich structure of adversarial attacks themselves. In this work, we ask: can we augment diffusion purification with an attack-aware component that directly models the adversarial landscape, improving robustness, yet remains applicable across different classifiers? Our proposed Adversary Aware Optimization $( \mathbf { A A O p t } )$ answers this question by integrating a perturbation model into the diffusion framework, delivering substantial gains in defense performance without sacrificing the plug-and-play convenience of unsupervised purification. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/780ddbec-6627-4cd6-8ec5-1a63a0eba1cb/e2510646c06ab23d5186ac49af6b557a07f92f95c3924da962df24f1db96026a.jpg)



(a) Clean


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/780ddbec-6627-4cd6-8ec5-1a63a0eba1cb/129dadba1551e2def0ac705fd17c15839e733125beca04a52eed458b10ebe8b3.jpg)



(b) Adversarial


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/780ddbec-6627-4cd6-8ec5-1a63a0eba1cb/55c230a963d0dbc5e94c35f6adc201bd7ed8f442403496ff72c4991e3bf29d02.jpg)



(c) Perturbation



Figure 1: Samples from the clean, adversarial, and the difference perturbation between them. Image is normalized and only showing values above a threshold value of 0.03


## 2.3 Proposed Approach

Our goal is to recover the clean data given an adversarial perturbation, which is equivalent to finding the maximum a posteriori (MAP) estimation for the following problem: 

$$
\arg \max _ {\mathbf {x}} \log p (\mathbf {x} | \hat {\mathbf {x}}) \propto \log p (\hat {\mathbf {x}} | \mathbf {x}) + \log p (\mathbf {x}).\tag{3}
$$

The prior $p ( \mathbf { x } )$ is supplied by a fixed, pretrained diffusion model whose score function directs samples toward the natural-image manifold. Rather than ignoring the likelihood term $p ( \hat { \mathbf { x } } | \mathbf { x } )$ or assuming a Gaussian distribution, we explicitly train it using a perturbation model that estimates the residual $\mathbf { x } - { \hat { \mathbf { x } } }$ between clean and adversarial inputs. We model both the clean data prior $p ( \mathbf { x } )$ and the perturbation likelihood $p ( { \hat { \mathbf { x } } } \mid \mathbf { x } )$ with score–based diffusion models. Although we never evaluate these densities in closed form, we can query their noise-prediction networks, $\epsilon _ { \theta } ( \mathbf { x } _ { t } , t )$ , which implicitly parameterize the corresponding score functions $s _ { \theta } ( \mathbf { x } _ { t } , t ) \approx \nabla _ { \mathbf { x } _ { t } } \log p _ { t } ( \mathbf { x } _ { t } ) \approx ( - 1 / \sigma _ { t } ) \epsilon _ { \theta } ( \mathbf { x } _ { t } , t )$ obtained at diffusion time t. For a single noise level $\sigma _ { t }$ and corrupt x as $\mathbf { x } _ { t } = \mathbf { x } + \sigma _ { t } \mathbf { \epsilon } \mathbf { \epsilon } , \mathbf { \epsilon } \gets \mathcal { N } ( \mathbf { 0 } , \mathbf { I } )$ we can show that (see Appendix 6.1 for the derivation): 

$$
\log p (\mathbf {x}) \propto - \mathbf {x} ^ {\top} \left[ \boldsymbol {\epsilon} _ {\theta} (\mathbf {x} _ {t}, t) - \boldsymbol {\epsilon} \right].\tag{4}
$$

Therefore, maximizing the right–hand side increases the likelihood of the data, even though $p ( \mathbf { x } )$ itself is never evaluated. 

The surrogate in eq. 4 is reminiscent of log $p ( { \bf x } ) \propto { \bf x } ^ { T } \big [ D ( { \bf x } ) - { \bf x } \big ]$ , which has been used in RED [Ro mano et al., 2017], Mardani et al. [2024] and Zhang et al. [2023]. Mardani et al. [2024] derive similar equation for their prior from the diffusion loss $\lambda _ { t } \mathbf { \bar { | } } | \epsilon _ { \theta } ( \mathbf { x _ { t } , t } ) - \epsilon ) | | ^ { 2 }$ by using a linear loss based on the gradient under some conditions. 

We use a similar approach to obtain the surrogate for log $p ( \hat { \mathbf { x } } \mid \mathbf { x } )$ . Let $\boldsymbol { \gamma } = \mathbf { x } - \hat { \mathbf { x } }$ be the adversarial perturbation. We simply define $p ( \hat { \mathbf { x } } \mid \mathbf { x } ) : = p ( \gamma )$ . 

We train the diffusion model $\scriptstyle d _ { \phi }$ for the adversarial perturbations following Song et al. [2021]. Similar to eq. 4, for $\epsilon ^ { \prime } \sim \mathcal { N } ( \mathbf { 0 } , \mathbf { I } )$ we have: 

$$
\log p (\pmb {\gamma}) \propto - (\mathbf {x} - \hat {\mathbf {x}}) ^ {T} \big [ \pmb {d} _ {\phi} (\pmb {\gamma} _ {t}, t) - \pmb {\epsilon} ^ {\prime} \big ]\tag{5}
$$

Finally, we can approximate the MAP solution in eq. 3 as: 

$$
\arg \max _ {\mathbf {x}} \log p (\mathbf {x} | \hat {\mathbf {x}}) \approx \arg \max _ {\mathbf {x}} - \mathbf {x} ^ {T} \big [ (\boldsymbol {\epsilon} _ {\theta} (\mathbf {x} _ {t}, t) - \boldsymbol {\epsilon}) + \lambda (\boldsymbol {d} _ {\phi} (\boldsymbol {\gamma} _ {t}, t) - \boldsymbol {\epsilon} ^ {\prime}) \big ],\tag{6}
$$

where λ balances the log data prior vs log probability of the perturbation. 

Algorithm 1 shows how we perform test-time adversarial purification by iteratively refining the given image xˆ toward its MAP estimate $\mathbf { x } ^ { * }$ . To avoid propagating the gradients through the parameters of the score-based diffusion models during the optimization, we use stop-gradient (sg) operations when evaluating the score-based diffusion models, which will make the optimization efficient. 

Algorithm 1 Adversarial Purification Optimization Algorithm
Require: $\hat{\mathbf{x}}$ ; pretrained diffusion net $\epsilon_{\theta}$ ; perturbation diffusion net $d_{\phi}$ ; total steps $M$ ; time range $[t_{\min}, t_{\max}]$ ; schedule $\{\alpha_t\}_{t=1}^T$ ; weight $\lambda$ 1: for $i = 1$ to $M$ do
2:    Sample $t \sim \text{Uniform}[t_{\min}, t_{\max}], \epsilon, \epsilon' \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ ▷ sample time and noise
3: $\mathbf{x}_t \leftarrow \sqrt{\alpha_t} \mathbf{x}^{(i-1)} + \sqrt{1 - \alpha_t} \boldsymbol{\epsilon}$ 4: $\ell_{\text{prior}} \leftarrow \left[ \text{sg}(\epsilon_{\theta}(\mathbf{x}_t, t)) - \boldsymbol{\epsilon} \right]^T \mathbf{x}^{(i-1)}$ ▷ prior loss
5: $\boldsymbol{\gamma} \leftarrow \mathbf{x}^{(i-1)} - \hat{\mathbf{x}}$ ▷ compute perturbation
6: $\boldsymbol{\gamma}_t \leftarrow \sqrt{\alpha_t} \boldsymbol{\gamma} + \sqrt{1 - \alpha_t} \boldsymbol{\epsilon}'$ 7: $\ell_{\text{pert}} \leftarrow \left[ \text{sg}(\boldsymbol{d}_{\phi}(\boldsymbol{\gamma}_t, t)) - \boldsymbol{\epsilon}' \right]^T \mathbf{x}^{(i-1)}$ ▷ perturbation loss
8: $\ell \leftarrow \ell_{\text{prior}} + \lambda \ell_{\text{pert}}$ ▷ total loss
9: $\mathbf{x}^{(i)} \leftarrow \text{OptimizerStep}(\mathbf{x}^{(i-1)}, \ell)$ ▷ MAP update
10: end for
return $\mathbf{x}^{(M)}$ 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/780ddbec-6627-4cd6-8ec5-1a63a0eba1cb/c6583b5cd635dee6aeba9639edd37655b0da5570507f9fba76d8937e398cce8f.jpg)



(a) Sample 1


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/780ddbec-6627-4cd6-8ec5-1a63a0eba1cb/86853b16e30541dc656577bc87c7631c72751913d1cf3ab8cffa86187f9dc44e.jpg)



(b) Sample 2


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/780ddbec-6627-4cd6-8ec5-1a63a0eba1cb/5a5c5dd9feaf5ee00ab8c8c448732de2bd912075685b25441e980cbef55e575d.jpg)



(c) Sample 3



Figure 2: Different random samples generated from the perturbation model. Image is normalized and only showing values above a threshold value of 0.03


To train the perturbation model $d _ { \phi } .$ , at each iteration, we sample a minibatch of clean images $\mathbf { x } _ { \mathrm { c l e a n } } ^ { i }$ and pair each with a randomly chosen sample $\mathbf { x } _ { k } ^ { i }$ from the combined set of clean and adversarial examples length K. We combine clean samples in the combined set because xˆ can be either adversarial or clean in real test settings. Adversarial examples are generated only once using a combination of attacks on the classifier $( \bar { l } _ { \infty } , l _ { 2 } )$ . We form the residual $\bar { \gamma } ^ { i } = \mathbf { x } _ { \mathrm { c l e a n } } ^ { i } - \mathbf { x } _ { k } ^ { i }$ and then diffuse it to timestep t by adding noise ϵ according to the diffusion schedule $\alpha _ { t }$ and train the network as a normal diffusion model. The details of the training can be found in the Appendix section 6.4. Figure 1 shows clean and adversarial samples from the CIFAR-10 dataset with the adversarial perturbation plotted next to them. Figure 2 shows samples from the perturbation model that capture the patterns of the perturbation of the attack landscape. For the prior score network, any diffusion model trained to generate clean data can be used. 

We refer to our full test-time defense as Adversary Aware Optimization (AAOpt). In AAOpt, the perturbation score diffusion network $\scriptstyle d _ { \phi }$ explicitly captures the adversarial likelihood $p ( { \hat { \mathbf { x } } } \mid \mathbf { x } )$ by learning to predict the residual at multiple noise levels, while the pretrained score diffusion $\epsilon _ { \theta }$ provides a strong prior $p ( \mathbf { x } )$ over natural images. At inference, AAOpt iteratively refines the input via a small number of gradient-based updates: each update minimizes a combined loss that blends the diffusion prior and perturbation terms. This compact, MAP-driven loop delivers strong robustness against fully adaptive PGD-EOT and BPDA-EOT attacks, without modifying the underlying classifier or resorting to expensive reverse diffusion sampling. 

## 3 Related Work

A variety of defense strategies have been proposed to tackle adversarial attacks. Early purification approaches used simple image transformations, such as bit depth reduction or compression, to remove high-frequency noise, but these filter-based methods offered limited robustness and were easily bypassed by adaptive attacks [Xu et al., 2018]. Generative-model defenses then leveraged GANs or 

VAEs to project inputs onto a learned manifold of clean images; DefenseGAN [Samangouei et al., 2018] optimizes a latent code to reconstruct a purified image, yet it introduces significant inference latency and can suffer from mode collapse. 

Energy-based models (EBMs) were also applied to adversarial purification by Hill et al. [2021], using long-run Langevin dynamics to project adversarial inputs onto the natural data manifold and averaging over multiple stochastic samples via Expectation-Over-Transformation (EOT). However, contrastive divergence training and MCMC sampling make EBMs slow and unstable. Yoon et al. [2021] replaced EBMs with score-based networks trained by denoising score matching [Song and Ermon, 2019], and proposed a deterministic sampling technique with only a few Langevin iterations. They also improved robustness by injecting noise into inputs before purification. 

The advent of diffusion priors ushered in more powerful purification techniques. DiffPure [Nie et al., 2022a] demonstrated that adding a small amount of noise to an adversarial example followed by a fixed number of reverse diffusion steps can effectively remove perturbations, achieving robust accuracy. However, the reverse chain often comprising of more than 50 timesteps entails high computational cost and may also drift the sample’s semantics away from the original content depending on the selected timestep t. ScoreOpt [Zhang et al., 2023] improved efficiency by performing test-time optimization using the diffusion model’s score function at random noise levels to guide a small number of gradient updates rather than executing the entire sampling chain. Chen et al. [2023] integrates classification directly into the diffusion process to jointly denoise and classify. They first optimize the input to remove adversarial perturbations and then use a diffusion classifier to perform the classification. Lin et al. [2024] proposed a guidance method on top of diffusion purification based on a distance metric between the features of adversarial examples and forward diffused $\mathbf { x _ { t } }$ to improve robustness. 

Concurrently, works on diffusion-based inverse problems have introduced various formulations for solving both linear and non-linear measurement tasks. Song et al. [2021] showed that diffusion models can be applied to inverse problems via a controllable generation process, sampling from $p ( \mathbf { x } _ { t } \mid \mathbf { y } )$ using Bayes’ rule and factoring the score as $\nabla _ { \mathbf x _ { t } }$ log $\bar { p _ { t } } ( \mathbf { x } _ { t } ) + \nabla _ { \mathbf { x } _ { t } } \log p _ { t } ( \mathbf { y } \mid \bar { \mathbf { x } _ { t } } )$ . Kawar et al. [2022] proposed Denoising Diffusion Restoration Models (DDRM), which provides an efficient unsupervised method for solving inverse tasks by utilizing pretrained denoising diffusion models and guidance from the observed input y. The guidance is performed by considering the SVD of the degradation matrix and noise levels, which are then incorporated into the sampling process. Mardani et al. [2024] introduced RED-Diff, another method of optimization to solve inverse problems on images using diffusion prior models. They propose a variational lower bound that consists of a measurement matching loss and a score-based regularization term with pretrained diffusion models. 

## 4 Experiments

We evaluate our score-based adversarial optimization method mainly on CIFAR-10 and CIFAR-100 datasets [Krizhevsky et al., 2009], benchmarking against a suite of strong and adaptive white-box attacks and established defense baselines. All experimental results are reported on the test splits, and we report both the clean (standard) accuracy and the robust accuracy when the model is under attack. We compare our approach to different Adversarial training (AT) methods [Pang et al., 2022, Gowal et al., 2021] and different diffusion purification methods [Nie et al., 2022a, Zhang et al., 2023, Chen et al., 2023]. We reuse some results from already implemented works [Lee and Kim, 2023, Zhang et al., 2023], while we reimplement Score-Opt-O and Score-Opt-N methods with the same pretrained diffusion model and classifier checkpoints as our proposed method. 

We employ a pretrained diffusion model using the EDM preconditioning scheme of Karras et al. [2022], trained to minimize $\mathbb { E } _ { \mathbf { x } \sim p _ { \mathrm { d a t a } } } \mathbb { E } _ { \mathbf { n } \sim \mathcal { N } ( 0 , \sigma ^ { 2 } I ) } \big \| D ( \mathbf { x } + \mathbf { n } , \sigma ) - \mathbf { x } \big \| ^ { 2 }$ , where $D ( \cdot , \sigma )$ predicts a denoised estimate at each noise level. We extract the predicted noise from the model, where $\epsilon _ { \theta } = ( { \bf x } _ { t } - D ( { \bf x } _ { t } ) ) / \sigma _ { t }$ . For all methods, we use a WideResNet-28-10 or a WideResNet-70-16 classifier [Zagoruyko and Komodakis, 2016] trained on clean data, except where baselines specify adversarial training. To train our perturbation score model, we first generate adversarial examples for the classifiers using a gradient attack with the cross-entropy loss from the training set once. Unless otherwise mentioned, we use $l _ { \infty }$ and $l _ { 2 }$ norms with a combination of $\epsilon = ( 2 , 4 , 8 )$ for $l _ { \infty }$ and $\epsilon = ( 0 . 5 , 1 )$ for $l _ { 2 }$ norm attacks. Those will be combined with the clean data to train the perturbation model using the DDPM diffusion setup with 1000 discrete steps [Ho et al., 2020]. 

We evaluate robustness under multiple adaptive attacks. We first show our results on the PGD-EOT (Projected Gradient Descent with Expectation Over Transformation) with $l _ { \infty }$ budget $\epsilon = 8 / 2 5 5$ and $l _ { 2 }$ budget $\epsilon = 0 . 5$ with 20 steps and 20 EOT samples per step [Athalye et al., 2018]. We then use the BPDA-EOT (Backward Pass Differentiable Approximation) attack setup with 50 BPDA iteration steps and 15 EOT samples per step. These attacks are crafted against the full purification (optimization) with the classification pipeline to measure end-to-end robustness of the models. We follow a similar experimental setup with Lee and Kim [2023], Zhang et al. [2023]. Remaining hyperparameter details and additional experiments can be found in the Appendix. 


Table 1: Standard and robust accuracy against PGD+EOT on CIFAR-10. Left: $l _ { \infty } ( \epsilon = 8 / 2 5 5 )$ ; Right: $l _ { 2 } ( \epsilon = 0 . 5 )$ . Compared with adversarial training (AT) and adversarial purification (AP) methods.


<table><tr><td>Type</td><td>Method</td><td>Standard</td><td>Robust</td></tr><tr><td colspan="4">WideResNet-28-10</td></tr><tr><td></td><td>Default</td><td>94.78</td><td>0.0</td></tr><tr><td rowspan="3">AT</td><td>Pang et al. [2022]</td><td>88.62</td><td>64.95</td></tr><tr><td>Gowal et al. [2020]</td><td>88.54</td><td>65.10</td></tr><tr><td>Gowal et al. [2021]</td><td>87.51</td><td>66.01</td></tr><tr><td rowspan="5">AP</td><td>Yoon et al. [2021]</td><td>85.66</td><td>37.27</td></tr><tr><td>Nie et al. [2022a]</td><td>90.07</td><td>51.25</td></tr><tr><td>Score-Opt-O[2023]</td><td>91.21</td><td>64.96</td></tr><tr><td>Score-Opt-N[2023]</td><td>94.43</td><td>65.62</td></tr><tr><td>Lin et al. [2024]</td><td>90.42</td><td>64.06</td></tr><tr><td></td><td>AAOpt (ours)</td><td><eq>91.91 \pm 0.8</eq></td><td><eq>86.75 \pm 0.7</eq></td></tr><tr><td colspan="4">WideResNet-70-16</td></tr><tr><td></td><td>Default</td><td>95.19</td><td>0.0</td></tr><tr><td rowspan="2">AT</td><td>Gowal et al. [2021]</td><td>88.75</td><td>69.03</td></tr><tr><td>Wang et al. [2023]</td><td>92.97</td><td>72.46</td></tr><tr><td rowspan="5">AP</td><td>Yoon et al. [2021]</td><td>86.76</td><td>41.02</td></tr><tr><td>Nie et al. [2022a]</td><td>90.43</td><td>57.03</td></tr><tr><td>Chen et al. [2023]</td><td>87.89</td><td>71.68</td></tr><tr><td>Score-Opt-O[2023]</td><td>92.61</td><td>68.86</td></tr><tr><td>Score-Opt-N[2023]</td><td>95.11</td><td>70.2</td></tr><tr><td></td><td>AAOpt (ours)</td><td><eq>91.59 \pm 0.7</eq></td><td><eq>86.24 \pm 0.8</eq></td></tr></table>

<table><tr><td>Type</td><td>Method</td><td>Standard</td><td>Robust</td></tr><tr><td colspan="4">WideResNet-28-10</td></tr><tr><td></td><td>Default</td><td>94.78</td><td>0.0</td></tr><tr><td rowspan="3">AT</td><td>Sehwag et al. [2021]</td><td>90.93</td><td>83.75</td></tr><tr><td>Rebuffi et al. [2021]</td><td>91.79</td><td>85.05</td></tr><tr><td>Augustin et al. [2020]</td><td>93.96</td><td>86.14</td></tr><tr><td rowspan="5">AP</td><td>Yoon et al. [2021]</td><td>85.66</td><td>74.26</td></tr><tr><td>Nie et al. [2022a]</td><td>91.41</td><td>82.11</td></tr><tr><td>Score-Opt-O[2023]</td><td>91.21</td><td>79.09</td></tr><tr><td>Score-Opt-N[2023]</td><td>94.43</td><td>84.86</td></tr><tr><td>Lin et al. [2024]</td><td>90.42</td><td>85.55</td></tr><tr><td></td><td>AAOpt (ours)</td><td><eq>91.91 \pm 0.8</eq></td><td><eq>87.61 \pm 0.6</eq></td></tr><tr><td colspan="4">WideResNet-70-16</td></tr><tr><td></td><td>Default</td><td>95.19</td><td>0.0</td></tr><tr><td rowspan="2">AT</td><td>Rebuffi et al. [2021]</td><td>92.41</td><td>86.24</td></tr><tr><td>Wang et al. [2023]</td><td>96.09</td><td>86.72</td></tr><tr><td rowspan="5">AP</td><td>Yoon et al. [2021]</td><td>86.76</td><td>75.90</td></tr><tr><td>Nie et al. [2022a]</td><td>92.15</td><td>84.80</td></tr><tr><td>Chen et al. [2023]</td><td>87.89</td><td>75.00</td></tr><tr><td>Score-Opt-O[2023]</td><td>92.61</td><td>79.55</td></tr><tr><td>Score-Opt-N[2023]</td><td>95.11</td><td>85.21</td></tr><tr><td></td><td>AAOpt (ours)</td><td><eq>91.59 \pm 0.7</eq></td><td><eq>87.49 \pm 0.7</eq></td></tr></table>

Table 1 reports the results of clean and robust accuracy on the CIFAR10 dataset when performing the PGD-EOT attack. The PGD-EOT attack is performed under the budgets of $l _ { \infty }$ budget $\epsilon = 8 / 2 5 5$ and $l _ { 2 }$ budget $\epsilon = 0 . 5$ . We use 20 steps of the optimization algorithm shown in Algorithm 1. When generating adversarial attacks, we approximate the gradients of our model by performing a single step of the exact optimization method, which will ensure the attack has full knowledge and access to all components of our defense. We compare against leading adversarial training (AT) and diffusion-based purification (AP) baselines using two backbone classifiers (WRN-28-10 and WRN-70-16). Across both architectures and attack norms, our adversary-aware optimization consistently delivers the highest robust accuracy, often outperforming prior defenses by many points, while maintaining clean accuracy on par with the best competing methods. These results demonstrate that our proposed optimization method offers state-of-the-art resilience to adaptive adversaries without sacrificing clean performance. 

Table 2 highlights the effectiveness of different gradient-approximation strategies in the optimization loop, all evaluated on $\mathrm { C I F A R - 1 0 } ( \ell _ { \infty } , \epsilon = 8 / 2 5 \bar { 5 } )$ with a WRN-28-10 classifier. Using a single step of our exact forward-optimization update yields the highest robust accuracy of 86.75%, showing the strength of our adversary-aware refinement. Even when omitting the stop-gradient (i.e., allowing gradients to backpropagate through the score networks) when generating adversarial examples, we still achieve 84.08% robust accuracy which substantially outperforms the other baselines shown in Table 1. In addition to this, we compare our approach with ADBM [Li et al., 2025], which finetunes a diffusion model with adversarial data, under different settings as detailed in Section 6.3 of the 

Appendix. Finally, we use a single step of denoising through the prior diffusion to approximate the gradients similar to Zhang et al. [2023], which also attains a robust accuracy of 75.11% that exceeds the best diffusion-purification and adversarial-training methods. These results underscore that our core optimization framework is both powerful and resilient, delivering leading adversarial robustness results. 


Table 2: Robust accuracy on CIFAR-10 $( \ell _ { \infty } , \epsilon = 8 / 2 5 5 )$ for different gradient approximation methods using the WRN-28-10 classifier.


<table><tr><td>Gradient Approximation Method</td><td>Robust Accuracy (CIFAR-10, <eq>\epsilon = 8/255</eq>)</td></tr><tr><td>One step of exact forward optimization</td><td><eq>86.75 \pm 0.7</eq></td></tr><tr><td>One step of forward optimization with no stop-grad</td><td><eq>84.08 \pm 0.3</eq></td></tr><tr><td>One step of denoising</td><td><eq>75.11 \pm 1.2</eq></td></tr></table>

Table 3a compares clean and robust accuracy under a strong BPDA-EOT attack on $\ell _ { \infty }$ with $\epsilon = 8 / 2 5 5$ across adversarial training (AT), diffusion-based purification (AP), and our proposed adversary-aware score optimization method. Adversarial Training methods plateau around 64% robust accuracy ( Gowal et al. [2020] achieves 64.1%) while diffusion purifiers substantially improve robustness with Score-Opt-N pushing the result to 90.1%. Our approach further advances the result by achieving a robust accuracy of 91.4%, while maintaining a clean accuracy of 92.1%. These results demonstrate that our proposed method withstands different kinds of adaptive attacks but also outperforms prior works on adversarial training and purification defenses. Table 3b shows the respective results for CIFAR-100 dataset. Our method is also robust on this data, achieving a robust accuracy of 66.56%, while maintaining a standard accuracy of 69.98%, which outperforms other diffusion purification methods under the same attack conditions on robustness with comparable standard accuracy. 


Table 3: BPDA+EOT attack on CIFAR-10 and CIFAR-100 $( \ell _ { \infty } , \epsilon = 8 / 2 5 5 )$ threat models (all architectures WRN-28-10).



(a) CIFAR-10 (WRN-28-10)


<table><tr><td>Type</td><td>Method</td><td>Std.</td><td>Rob.</td></tr><tr><td></td><td>Default</td><td>94.78</td><td>0.0</td></tr><tr><td rowspan="2">AT</td><td>Carmon et al. [2019]</td><td>89.67</td><td>63.10</td></tr><tr><td>Gowal et al. [2020]</td><td>89.48</td><td>64.08</td></tr><tr><td rowspan="5">AP</td><td>Wang et al. [2022]</td><td>93.50</td><td>79.83</td></tr><tr><td>Yoon et al. [2021]</td><td>86.14</td><td>70.01</td></tr><tr><td>Nie et al. [2022a]</td><td>89.02</td><td>81.40</td></tr><tr><td>Score-Opt-O[2023]</td><td>90.23</td><td>81.36</td></tr><tr><td>Score-Opt-N[2023]</td><td>93.94</td><td>90.07</td></tr><tr><td></td><td>AAOpt (ours)</td><td><eq>92.10 \pm 0.7</eq></td><td><eq>\textbf{91.36} \pm 0.8</eq></td></tr></table>


(b) CIFAR-100 (WRN-28-10)


<table><tr><td>Type</td><td>Method</td><td>Std.</td><td>Rob.</td></tr><tr><td></td><td>Default</td><td>81.55</td><td>0.0</td></tr><tr><td rowspan="4">AP</td><td>Yoon et al. [2021]</td><td>60.66</td><td>39.72</td></tr><tr><td>Hill et al. [2021]</td><td>51.66</td><td>26.10</td></tr><tr><td>Score-Opt-O[2023]</td><td>70.53</td><td>66.11</td></tr><tr><td>Score-Opt-N[2023]</td><td>74.18</td><td>60.21</td></tr><tr><td></td><td>AAOpt (ours)</td><td>69.98</td><td>66.56</td></tr></table>

Table 4 compares a baseline purification pipeline, omitting our perturbation-score correction and only using the prior pretrained diffusion score-regularization method against our full AAOpt method on CIFAR-10 under both PGD-EOT and BPDA-EOT attacks with a WRN-70-16 and WRN-28-10 classifiers, respectively. Incorporating our adversary-aware perturbation score model boosts clean accuracy by at least 1% and yields substantial gains in robust accuracy under both PGD-EOT and BPDA-EOT attacks. Figure 3 shows how the standard and robust accuracies change as λ is increased from 0 to 1 on WRN-28-10 BPDA-EOT attack. The accuracies start to increase initially and plateau around $\lambda = 0 . 6$ and then decrease. 

Generalization Table 5 evaluates the transferability of our perturbation model across different classifier architectures. We compare performance on WRN-70-16 when using a perturbation model trained on its own adversarial examples versus one trained on WRN-28-10. The minimal drop in accuracy demonstrates that our learned attack distribution generalizes effectively to a classifier it was not originally trained on. Table 6 also shows the robustness of our model against different unseen corruptions [Hendrycks and Dietterich, 2019]. We evaluate it against CIFAR10-C data on a combination of five different severity levels of transformations. These results confirm that AAOpt’s perturbation-aware optimization yields strong, classifier-agnostic defenses across both adversarial and natural distribution shifts. 


Table 4: Baseline (without perturbation-score model correction) similar to score-regularization of Mardani et al. [2024] vs. Full Method (AAOpt) comparison on CIFAR-10 $( \ell _ { \infty } ,$ $\epsilon = 8 / 2 5 5 )$ under PGD-EOT using WRN-70-16 and BPDA-EOT using WRN-28-10.


<table><tr><td rowspan="2">Method</td><td colspan="2">PGD-EOT</td><td colspan="2">BPDA-EOT</td></tr><tr><td>Standard</td><td>Robust</td><td>Standard</td><td>Robust</td></tr><tr><td>Baseline</td><td><eq>89.99 \pm 0.7</eq></td><td><eq>82.88 \pm 0.9</eq></td><td><eq>91.05 \pm 0.6</eq></td><td><eq>81.95 \pm 0.6</eq></td></tr><tr><td>AAOpt (ours)</td><td><eq>91.59 \pm 0.7</eq></td><td><eq>86.24 \pm 0.8</eq></td><td><eq>92.10 \pm 0.7</eq></td><td><eq>91.36 \pm 0.8</eq></td></tr></table>

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/780ddbec-6627-4cd6-8ec5-1a63a0eba1cb/b4e3edb2d298f18890fd4361368cfdec36e0ca3a88012c32fed4392f42b6a1e0.jpg)



Figure 3: Accuracy as λ is increased from 0 to 1 for AAOpt on BPDA-EOT on $\mathrm { C I F A R - } 1 0 \left( \ell _ { \infty } \right.$ $\epsilon = 8 / 2 5 5 )$



Table 5: Transferability of perturbation models: accuracy on WRN-70-16 using perturbation models trained on WRN-70-16 and WRN-28-10 adversarial data under PGD-EOT attacks $( \ell _ { \infty } , \epsilon = 8 / 2 5 5$ and $\ell _ { 2 } , \epsilon = 0 . 5 )$


<table><tr><td rowspan="2">Perturbation Model</td><td colspan="2">PGD-EOT (<eq>\ell_{\infty}</eq>, <eq>\epsilon = 8/255</eq>)</td><td colspan="2">PGD-EOT (<eq>l_2</eq>, <eq>\epsilon = 0.5</eq>)</td></tr><tr><td>Standard</td><td>Robust</td><td>Standard</td><td>Robust</td></tr><tr><td>Perturbation Model of WRN-70-16</td><td><eq>91.59 \pm 0.7</eq></td><td><eq>86.24 \pm 0.8</eq></td><td><eq>91.59 \pm 0.7</eq></td><td><eq>87.49 \pm 0.7</eq></td></tr><tr><td>Perturbation Model of WRN-28-10</td><td><eq>91.51 \pm 1.1</eq></td><td><eq>85.90 \pm 0.9</eq></td><td><eq>91.51 \pm 1.1</eq></td><td><eq>87.20 \pm 0.8</eq></td></tr></table>


Table 6: Robustness against common corruptions on CIFAR10-C on WRN-70-16


<table><tr><td>Method</td><td>gaussian</td><td>elastic transform</td><td>jpeg compression</td><td>snow</td><td>brightness</td></tr><tr><td>Default</td><td>45.6</td><td>82.9</td><td>75.8</td><td>83.5</td><td>93.8</td></tr><tr><td>Score-Opt-O</td><td>79.8</td><td>78.5</td><td>86.1</td><td>82.67</td><td>89.6</td></tr><tr><td>AAOpt</td><td><eq>85.3 \pm 0.2</eq></td><td><eq>84.81 \pm 0.3</eq></td><td><eq>89.5 \pm 0.1</eq></td><td><eq>85.3 \pm 0.4</eq></td><td><eq>90.5 \pm 0.1</eq></td></tr></table>

Beyond the transfer experiments in Table 5, which apply a WRN-28-10 trained perturbation model to a WRN-70-16 classifier, we further assess AAOpt with WRN-28-10 trained perturbation model on a CLIP zero-shot model applied to CIFAR-10. We compare against the adversarially trained Robust-CLIP $\mathrm { F A R E ^ { 2 } }$ and $\mathrm { F A R } \bar { \mathrm { E } } ^ { \bar { 4 } }$ models [Schlarmann et al., 2024], which were trained with $\ell _ { \infty }$ budgets of $\epsilon = 2 / 2 5 5$ and $\epsilon = 4 / 2 5 5$ respectively as shown in Table 7. Despite never seeing CLIP during the perturbation model training, AAOpt, using only the WRN-28-10 perturbation model, achieves superior robust accuracy on this entirely different architecture, underscoring the wide applicability and classifier-agnostic nature of our adversary-aware optimization. In addition, it exhibits consistent performance across different attack budgets, unlike adversarial training models, which drastically lower their performance when attacked with a budget different from the one on which the model was trained. 

Finally, we present experiments on norm-transferability. We train a perturbation model using a single norm and evaluate it on a different norm to assess generalization across attack types. As shown in Table 8, the performance remains consistent, indicating that the proposed approach exhibits strong transferability between $\ell _ { \infty }$ and $\ell _ { 2 }$ perturbation spaces. Specifically, when trained on $\ell _ { 2 } ( \epsilon = 0 . 5 )$ and evaluated with an $\ell _ { \infty } ( \epsilon = 8 / 2 \bar { 5 } 5 )$ ) PGD-EOT attack, the model achieves a robust accuracy of 86.22% which is close to the results reported on Table 1 where the perturbation model is trained on the combination of the two norm attacks. Similar performance is also reported when trained on $\ell _ { \infty } ( \epsilon = 8 / 2 5 5 )$ and evaluated under $\ell _ { 2 } ( \epsilon = 0 . 5 )$ perturbations. These results demonstrate that the perturbation model generalizes well across different norm constraints, confirming the robustness and adaptability of our method. 


Table 7: Transfer-PGD attack on CIFAR-10 $( \ell _ { \infty } , \epsilon = 4 / 2 5 5$ and $\epsilon = 8 / 2 5 5 )$ on the CLIP classifier using perturbation model of WRN-28-10 classifier.


<table><tr><td>Type</td><td>Method</td><td>Standard</td><td>Robust (ε = 4/255)</td><td>Robust (ε = 8/255)</td></tr><tr><td></td><td>CLIP</td><td>95.2</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="2">AT</td><td>FARE<eq>^{2}</eq></td><td>89.5</td><td>25.9</td><td>2.22</td></tr><tr><td>FARE<eq>^{4}</eq></td><td>77.7</td><td>34.6</td><td>9.01</td></tr><tr><td rowspan="2">AP</td><td>Score-Opt-O[2023]</td><td>89.21</td><td>88.74</td><td>88.70</td></tr><tr><td>Score-Opt-N[2023]</td><td>90.42</td><td>89.87</td><td>90.70</td></tr><tr><td></td><td>AAOpt (ours)</td><td>91.52±0.9</td><td>91.63±1.3</td><td>90.30±1.1</td></tr></table>


Table 8: Norm transferability: accuracy of WRN-28-10 using perturbation models trained on a different norm under PGD-EOT attacks $\dot { ( } \ell _ { \infty } , \epsilon = 8 / 2 5 5$ and $\ell _ { 2 } , \epsilon = 0 . 5 )$


<table><tr><td>Perturbation Model Trained On</td><td>Evaluated On</td><td>Rob. Acc.</td></tr><tr><td><eq>\ell_{\infty}, \epsilon = 8/255</eq></td><td><eq>\ell_{2}, \epsilon = 0.5)</eq></td><td>87.07</td></tr><tr><td><eq>\ell_{2}, \epsilon = 0.5)</eq></td><td><eq>\ell_{\infty}, \epsilon = 8/255</eq></td><td>86.22</td></tr></table>

We report additional results and implementation details in Appendix, including theoretical derivations, extended robustness evaluations (AutoAttack and ADBM comparisons), perturbation analyses, classifier transfer-attack results, and experiments on TinyImageNet. The appendix also provides full training and dataset specifications, including hyperparameters and compute resources, and concludes with a discussion of the limitations of this work. 

## 5 Conclusion and Discussion

We have introduced Adversary Aware Optimization (AAOpt), a novel framework for test-time defense that explicitly incorporates both a diffusion prior and a learned perturbation model. By training a perturbation model to capture the adversarial landscape and combining it with a pretrained diffusion score model, AAOpt performs a small number of gradient-based refinement steps to recover purified inputs. Extensive experiments on CIFAR-10 and CIFAR-100 under strong, adaptive PGD-EOT and BPDA-EOT attacks demonstrate that AAOpt consistently outperforms state-of-theart adversarial training and purification baselines, achieving robust accuracy improvements while maintaining high clean accuracy. The limitations of our work are that AAOpt requires generating adversarial examples once for training the perturbation model and incurs additional test-time cost due to a few gradient-based refinement iterations. However, these overheads are modest compared to reverse-diffusion sampling or repeated classifier retraining, and the benefit of robust accuracy across multiple norms and attacks, coupled with minimal impact on clean performance, far outweighs the costs. Our framework is also highly modular: the perturbation model and diffusion prior can be improved independently. Consequently, AAOpt represents a practical path toward robust, test-time defenses in real-world settings. 

## References



Anish Athalye, Nicholas Carlini, and David Wagner. Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples. In Jennifer Dy and Andreas Krause, editors, Proceedings ofthe 35th International Conference on Machine Learning, volume 80 of Proceedings of Machine Learning Research, pages 274–283. PMLR, 10–15 Jul 2018. URL https://proceedings.mlr.press/v80/athalye18a.html. 





Maximilian Augustin, Alexander Meinke, and Matthias Hein. Adversarial robustness on in-and out-distribution improves explainability. arXiv preprint arXiv:2003.09461, 2020. 





Nicholas Carlini and David Wagner. Towards evaluating the robustness of neural networks. In 2017 IEEE Symposium on Security and Privacy, pages 39–57. IEEE, 2017a. 





Nicholas Carlini and David Wagner. Towards evaluating the robustness of neural networks. In IEEE Symposium on Security and Privacy, pages 39–57. IEEE, 2017b. 





Yair Carmon, Aditi Raghunathan, Ludwig Schmidt, John C Duchi, and Percy S Liang. Unlabeled data improves adversarial robustness. Advances in neural information processing systems, 32, 2019. 





Huanran Chen, Yinpeng Dong, Zhengyi Wang, Xiao Yang, Chengqi Duan, Hang Su, and Jun Zhu. Robust classification via a single diffusion model. In Forty-first International Conference on Machine Learning, 2023. 





Regev Cohen, Michael Elad, and Peyman Milanfar. Regularization by denoising via fixed-point projection (red-pro). SIAM Journal on Imaging Sciences, 14(3):1374–1406, 2021. 





Francesco Croce and Matthias Hein. Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks. In International conference on machine learning, pages 2206–2216. PMLR, 2020. 





Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. ImageNet: A Large-Scale Hierarchical Image Database. In IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 248–255. IEEE, 2009. doi: 10.1109/CVPR.2009.5206848. 





Alhussein Fawzi, Hamza Fawzi, and Omar Fawzi. Adversarial vulnerability for any classifier. Advances in neural information processing systems, 31, 2018. 





Ian J. Goodfellow, Jonathon Shlens, and Christian Szegedy. Explaining and harnessing adversarial examples. International Conference on Learning Representations, 2015. 





Sven Gowal, Chongli Qin, Jonathan Uesato, Timothy Mann, and Pushmeet Kohli. Uncovering the limits of adversarial training against norm-bounded adversarial examples. arXiv preprint arXiv:2010.03593, 2020. 





Sven Gowal, Sylvestre-Alvise Rebuffi, Olivia Wiles, Florian Stimberg, Dan Andrei Calian, and Timothy A Mann. Improving robustness using generated data. Advances in neural information processing systems, 34:4218–4233, 2021. 





Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In Proceedings ofthe IEEE conference on computer vision and pattern recognition, pages 770–778, 2016. 





Matthias Hein and Maksym Andriushchenko. Formal guarantees on the robustness of a classifier against adversarial manipulation. Advances in neural information processing systems, 30, 2017. 





Dan Hendrycks and Thomas G. Dietterich. Benchmarking neural network robustness to common corruptions and perturbations. In International Conference on Learning Representations (ICLR). OpenReview.net, 2019. URL https://openreview.net/forum?id=HJz6tiCqYm. 





Mitch Hill, Jonathan Craig Mitchell, and Song-Chun Zhu. Stochastic security: Adversarial defense using long-run dynamics of energy-based models. In International Conference on Learning Representations, 2021. 





Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. In Advances in Neural Information Processing Systems 33 (NeurIPS 2020), pages 6840–6851. Curran Associates, Inc., 2020. URL https://proceedings.neurips.cc/paper/2020/hash/ 4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html. 





Tero Karras, Miika Aittala, Timo Aila, and Samuli Laine. Elucidating the design space of diffusion-based generative models. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, A. Oh, and T. White, editors, Advances in Neural Information Processing Systems 35 (NeurIPS 2022), pages 12914–12928. Curran Associates, Inc., 2022. URL https://proceedings.neurips.cc/paper_files/paper/2022/hash/ a98846e9d9cc01cfb87eb694d946ce6b-Abstract-Conference.html. 





Bahjat Kawar, Michael Elad, Stefano Ermon, and Jiaming Song. Denoising diffusion restoration models. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, A. Oh, and T. White, editors, Advances in Neural Information Processing Systems 35 (NeurIPS 2022), pages 11803–11817. Curran Associates, Inc., 2022. URL https://proceedings.neurips.cc/paper_files/paper/ 2022/hash/95504595b6169131b6ed6cd72eb05616-Abstract-Conference.html. 





Alex Krizhevsky et al. Learning multiple layers of features from tiny images. Technical report, University of Toronto, 2009. 





Minjong Lee and Dongwoo Kim. Robust evaluation of diffusion-based adversarial purification. In IEEE/CVF International Conference on Computer Vision, ICCV 2023, Paris, France, October 1-6, 2023, pages 134–144. IEEE, 2023. 





Xiao Li, Wenxuan Sun, Huanran Chen, Qiongxiu Li, Yingzhe He, Jie Shi, and Xiaolin Hu. ADBM: Adversarial diffusion bridge model for reliable adversarial purification. In The Thirteenth International Conference on Learning Representations, 2025. URL https://openreview.net/ forum?id=g0rnZeBguq. 





Guang Lin, Zerui Tao, Jianhai Zhang, Toshihisa Tanaka, and Qibin Zhao. Robust diffusion models for adversarial purification. CoRR, abs/2403.16067, 2024. URL https://doi.org/10.48550/ arXiv.2403.16067. 





Aleksander Madry, Aleksandar Makelov, Ludwig Schmidt, Dimitris Tsipras, and Adrian Vladu. Towards deep learning models resistant to adversarial attacks. In International Conference on Learning Representations (ICLR). OpenReview.net, 2018a. URL https://openreview.net/ forum?id=rJzIBfZAb. 





Aleksander Madry, Aleksandar Makelov, Ludwig Schmidt, Dimitris Tsipras, and Adrian Vladu. Towards deep learning models resistant to adversarial attacks. In International Conference on Learning Representations, 2018b. URL https://openreview.net/forum?id=rJzIBfZAb. 





Morteza Mardani, Jiaming Song, Jan Kautz, and Arash Vahdat. A variational perspective on solving inverse problems with diffusion models. In The Twelfth International Conference on Learning Representations (ICLR). OpenReview.net, 2024. URL https://openreview.net/forum?id= 1YO4EE3SPB. 





Seyed-Mohsen Moosavi-Dezfooli, Alhussein Fawzi, Omar Fawzi, and Pascal Frossard. Universal adversarial perturbations. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 1765–1773, 2017. 





Weili Nie, Brandon Guo, Yujia Huang, Chaowei Xiao, Arash Vahdat, and Anima Anandkumar. Diffusion models for adversarial purification. In International Conference on Machine Learning. PMLR, 2022a. 





Weili Nie, Brandon Guo, Yujia Huang, Chaowei Xiao, Arash Vahdat, and Anima Anandkumar. Diffusion models for adversarial purification. arXiv preprint arXiv:2205.07460, 2022b. 





Tianyu Pang, Min Lin, Xiao Yang, Jun Zhu, and Shuicheng Yan. Robustness and accuracy could be reconcilable by (proper) definition. In International conference on machine learning, pages 17258–17277. PMLR, 2022. 





Chongli Qin, James Martens, Sven Gowal, Dilip Krishnan, Krishnamurthy Dvijotham, Alhussein Fawzi, Soham De, Robert Stanforth, and Pushmeet Kohli. Adversarial robustness through local linearization. Advances in neural information processing systems, 32, 2019. 





Sylvestre-Alvise Rebuffi, Sven Gowal, Dan A Calian, Florian Stimberg, Olivia Wiles, and Timothy Mann. Fixing data augmentation to improve adversarial robustness. arXiv preprint arXiv:2103.01946, 2021. 





Yaniv Romano, Michael Elad, and Peyman Milanfar. The little engine that could: Regularization by denoising (red). SIAM Journal on Imaging Sciences, 10(4):1804–1844, 2017. 





Pouya Samangouei, Maya Kabkab, and Rama Chellappa. Defense-GAN: Protecting classifiers against adversarial attacks using generative models. In International Conference on Learning Representations, 2018. URL https://openreview.net/forum?id=BkJ3ibb0-. 





Christian Schlarmann, Naman Deep Singh, Francesco Croce, and Matthias Hein. Robust CLIP: unsupervised adversarial fine-tuning of vision embeddings for robust large vision-language models. In Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21- 27, 2024. OpenReview.net, 2024. URL https://openreview.net/forum?id=WLPhywf1si. 





Vikash Sehwag, Saeed Mahloujifar, Tinashe Handina, Sihui Dai, Chong Xiang, Mung Chiang, and Prateek Mittal. Robust learning meets generative models: Can proxy distributions improve adversarial robustness? In International Conference on Learning Representations, 2021. 





Ali Shafahi, Mahyar Najibi, Mohammad Amin Ghiasi, Zheng Xu, John Dickerson, Christoph Studer, Larry S Davis, Gavin Taylor, and Tom Goldstein. Adversarial training for free! Advances in neural information processing systems, 32, 2019. 





Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan, and Surya Ganguli. Deep unsupervised learning using nonequilibrium thermodynamics. In International Conference on Machine Learning, pages 2256–2265. PMLR, 2015. 





Yang Song and Stefano Ermon. Generative modeling by estimating gradients of the data distribution. Advances in neural information processing systems, 32, 2019. 





Yang Song, Taesup Kim, Sebastian Nowozin, Stefano Ermon, and Nate Kushman. Pixeldefend: Leveraging generative models to understand and defend against adversarial examples. In International Conference on Learning Representations, 2018. URL https://openreview.net/forum? id=rJUYGxbCW. 





Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon, and Ben Poole. Score-based generative modeling through stochastic differential equations. In International Conference on Learning Representations, 2021. 





Christian Szegedy, Wojciech Zaremba, Ilya Sutskever, Joan Bruna, Dumitru Erhan, Ian Goodfellow, and Rob Fergus. Intriguing properties of neural networks. In International Conference on Learning Representations, 2014. 





Jinyi Wang, Zhaoyang Lyu, Dahua Lin, Bo Dai, and Hongfei Fu. Guided diffusion model for adversarial purification. arXiv preprint arXiv:2205.14969, 2022. 





Yisen Wang, Difan Zou, Jinfeng Yi, James R. Glass, and Quanshi Zhang. Improving adversarial robustness via metric learning. In International Conference on Learning Representations, 2020. 





Zekai Wang, Tianyu Pang, Chao Du, Min Lin, Weiwei Liu, and Shuicheng Yan. Better diffusion models further improve adversarial training. In International conference on machine learning, pages 36246–36263. PMLR, 2023. 





Daniel Wesego and Pedram Rooshenas. Score-based multimodal autoencoder. Transactions on Machine Learning Research, 2024. ISSN 2835-8856. URL https://openreview.net/forum? id=JbuP6UV3Fk. 





Eric Wong, Leslie Rice, and J. Zico Kolter. Fast is better than free: Revisiting adversarial training. In International Conference on Learning Representations, 2020. URL https://openreview.net/ forum?id=BJx040EFvH. 





Dongxian Wu, Shu-Tao Xia, and Yisen Wang. Adversarial weight perturbation helps robust generalization. Advances in neural information processing systems, 33:2958–2969, 2020. 





Weilin Xu, David Evans, and Yanjun Qi. Feature squeezing: Detecting adversarial examples in deep neural networks. In NDSS Symposium. Internet Society, 2018. 





Yao-Yuan Yang, Cyrus Rashtchian, Hongyang Zhang, Russ R Salakhutdinov, and Kamalika Chaudhuri. A closer look at accuracy vs. robustness. Advances in neural information processing systems, 33:8588–8601, 2020. 





Jongmin Yoon, Sung Ju Hwang, and Juho Lee. Adversarial purification with score-based generative models. In International Conference on Machine Learning, pages 12062–12072. PMLR, 2021. 





Sergey Zagoruyko and Nikos Komodakis. Wide residual networks. arXiv preprint arXiv:1605.07146, 2016. 





Boya Zhang, Weijian Luo, and Zhihua Zhang. Enhancing adversarial robustness via scorebased optimization. In Alice H. Oh, Tristan Neumann, Amir Globerson, Sara Hooker, Ratthachat Sinthong, Shweta Israni, and Virginia Tseng, editors, Advances in Neural Information Processing Systems 36 (NeurIPS 2023), pages 11547–11561. Curran Associates, Inc., 2023. URL https://papers.nips.cc/paper_files/paper/2023/hash/ a2e707354da36956945dbb288efe82b3-Abstract-Conference.html. 





Hongyang Zhang, Yaodong Yu, Jiantao Jiao, Eric P. Xing, Laurent El Ghaoui, and Michael I. Jordan. Theoretically principled trade-off between robustness and accuracy. In International Conference on Machine Learning, pages 7472–7482. PMLR, 2019. 





Mingyuan Zhou, Huangjie Zheng, Zhendong Wang, Mingzhang Yin, and Hai Huang. Score identity distillation: Exponentially fast distillation of pretrained diffusion models for one-step generation. In Forty-first International Conference on Machine Learning, 2024. 



## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope? 

Answer: [Yes] 

Justification: The claims in the abstract are supported by experiments and they are reflected throughout the paper. 

Guidelines: 

• The answer NA means that the abstract and introduction do not include the claims made in the paper. 

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A No or NA answer to this question will not be perceived well by the reviewers. 

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings. 

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper. 

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors? Answer: [Yes] 

Justification: Limitation has been discussed in the Conclusion and Discussion section 

Guidelines: 

• The answer NA means that the paper has no limitation while the answer No means that the paper has limitations, but those are not discussed in the paper. 

• The authors are encouraged to create a separate "Limitations" section in their paper. 

• The paper should point out any strong assumptions and how robust the results are to violations of these assumptions (e.g., independence assumptions, noiseless settings, model well-specification, asymptotic approximations only holding locally). The authors should reflect on how these assumptions might be violated in practice and what the implications would be. 

• The authors should reflect on the scope of the claims made, e.g., if the approach was only tested on a few datasets or with a few runs. In general, empirical results often depend on implicit assumptions, which should be articulated. 

• The authors should reflect on the factors that influence the performance of the approach. For example, a facial recognition algorithm may perform poorly when image resolution is low or images are taken in low lighting. Or a speech-to-text system might not be used reliably to provide closed captions for online lectures because it fails to handle technical jargon. 

• The authors should discuss the computational efficiency of the proposed algorithms and how they scale with dataset size. 

• If applicable, the authors should discuss possible limitations of their approach to address problems of privacy and fairness. 

• While the authors might fear that complete honesty about limitations might be used by reviewers as grounds for rejection, a worse outcome might be that reviewers discover limitations that aren’t acknowledged in the paper. The authors should use their best judgment and recognize that individual actions in favor of transparency play an important role in developing norms that preserve the integrity of the community. Reviewers will be specifically instructed to not penalize honesty concerning limitations. 

## 3. Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof? 

Answer: [NA] 

Justification: Our theoretical results and assumptions are based on previously established formulations correctly cited whenever needed 

Guidelines: 

• The answer NA means that the paper does not include theoretical results. 

• All the theorems, formulas, and proofs in the paper should be numbered and crossreferenced. 

• All assumptions should be clearly stated or referenced in the statement of any theorems. 

• The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition. 

• Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material. 

• Theorems and Lemmas that the proof relies upon should be properly referenced. 

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)? 

Answer: [Yes] 

Justification: We fully disclose information needed to reproduce the experiments. Detailed hyperparameters will be in the Appendix section, along with the code attached. 

Guidelines: 

• The answer NA means that the paper does not include experiments. 

• If the paper includes experiments, a No answer to this question will not be perceived well by the reviewers: Making the paper reproducible is important, regardless of whether the code and data are provided or not. 

• If the contribution is a dataset and/or model, the authors should describe the steps taken to make their results reproducible or verifiable. 

• Depending on the contribution, reproducibility can be accomplished in various ways. For example, if the contribution is a novel architecture, describing the architecture fully might suffice, or if the contribution is a specific model and empirical evaluation, it may be necessary to either make it possible for others to replicate the model with the same dataset, or provide access to the model. In general. releasing code and data is often one good way to accomplish this, but reproducibility can also be provided via detailed instructions for how to replicate the results, access to a hosted model (e.g., in the case of a large language model), releasing of a model checkpoint, or other means that are appropriate to the research performed. 

• While NeurIPS does not require releasing code, the conference does require all submis sions to provide some reasonable avenue for reproducibility, which may depend on the nature of the contribution. For example 

(a) If the contribution is primarily a new algorithm, the paper should make it clear how to reproduce that algorithm. 

(b) If the contribution is primarily a new model architecture, the paper should describe the architecture clearly and fully. 

(c) If the contribution is a new model (e.g., a large language model), then there should either be a way to access this model for reproducing the results or a way to reproduce the model (e.g., with an open-source dataset or instructions for how to construct the dataset). 

(d) We recognize that reproducibility may be tricky in some cases, in which case authors are welcome to describe the particular way they provide for reproducibility. In the case of closed-source models, it may be that access to the model is limited in some way (e.g., to registered users), but it should be possible for other researchers to have some path to reproducing or verifying the results. 

## 5. Open access to data and code

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material? 

Answer: [Yes] 

Justification: Yes, we have attached our code along with how to reproduce the results. 

Guidelines: 

• The answer NA means that paper does not include experiments requiring code. 

• Please see the NeurIPS code and data submission guidelines (https://nips.cc/ public/guides/CodeSubmissionPolicy) for more details. 

• While we encourage the release of code and data, we understand that this might not be possible, so “No” is an acceptable answer. Papers cannot be rejected simply for not including code, unless this is central to the contribution (e.g., for a new open-source benchmark). 

• The instructions should contain the exact command and environment needed to run to reproduce the results. See the NeurIPS code and data submission guidelines (https: //nips.cc/public/guides/CodeSubmissionPolicy) for more details. 

• The authors should provide instructions on data access and preparation, including how to access the raw data, preprocessed data, intermediate data, and generated data, etc. 

• The authors should provide scripts to reproduce all experimental results for the new proposed method and baselines. If only a subset of experiments are reproducible, they should state which ones are omitted from the script and why. 

• At submission time, to preserve anonymity, the authors should release anonymized versions (if applicable). 

• Providing as much information as possible in supplemental material (appended to the paper) is recommended, but including URLs to data and code is permitted. 

## 6. Experimental setting/details

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer, etc.) necessary to understand the results? 

Answer: [Yes] 

Justification: We provide experimental details in the Experiments section and in detail in the Appendix section. 

Guidelines: 

• The answer NA means that the paper does not include experiments. 

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them. 

• The full details can be provided either with the code, in appendix, or as supplemental material. 

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments? 

Answer: [Yes] 

Justification: We run our main experiments over 5 trials and report the mean and standard deviation of our results. 

Guidelines: 

• The answer NA means that the paper does not include experiments. 

• The authors should answer "Yes" if the results are accompanied by error bars, confidence intervals, or statistical significance tests, at least for the experiments that support the main claims of the paper. 

• The factors of variability that the error bars are capturing should be clearly stated (for example, train/test split, initialization, random drawing of some parameter, or overall run with given experimental conditions). 

• The method for calculating the error bars should be explained (closed form formula, call to a library function, bootstrap, etc.) 

• The assumptions made should be given (e.g., Normally distributed errors). 

• It should be clear whether the error bar is the standard deviation or the standard error of the mean. 

• It is OK to report 1-sigma error bars, but one should state it. The authors should preferably report a 2-sigma error bar than state that they have a 96% CI, if the hypothesis of Normality of errors is not verified. 

• For asymmetric distributions, the authors should be careful not to show in tables or figures symmetric error bars that would yield results that are out of range (e.g. negative error rates). 

• If error bars are reported in tables or plots, The authors should explain in the text how they were calculated and reference the corresponding figures or tables in the text. 

## 8. Experiments compute resources

Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments? 

Answer: [Yes] 

Justification: We add this detail in the Appendix section. 

Guidelines: 

• The answer NA means that the paper does not include experiments. 

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage. 

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute. 

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper). 

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics https://neurips.cc/public/EthicsGuidelines? 

Answer: [Yes] 

Justification: We respect and follow the Neurips Code of Ethics. 

Guidelines: 

• The answer NA means that the authors have not reviewed the NeurIPS Code of Ethics. 

• If the authors answer No, they should explain the special circumstances that require a deviation from the Code of Ethics. 

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction). 

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed? 

Answer: [NA] 

Justification: We do not believe our work has any societal impact. 

Guidelines: 

• The answer NA means that there is no societal impact of the work performed. 

• If the authors answer NA or No, they should explain why their work has no societal impact or why the paper does not address societal impact. 

• Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations. 

• The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster. 

• The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology. 

• If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML). 

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pretrained language models, image generators, or scraped datasets)? 

Answer: [NA] 

Justification: Our work has no such risks. 

Guidelines: 

• The answer NA means that the paper poses no such risks. 

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters. 

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images. 

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort. 

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected? 

Answer: [Yes] 

Justification: We have cited properly when used data and models from other works. 

Guidelines: 

• The answer NA means that the paper does not use existing assets. 

• The authors should cite the original paper that produced the code package or dataset. 

• The authors should state which version of the asset is used and, if possible, include a URL. 

• The name of the license (e.g., CC-BY 4.0) should be included for each asset. 

• For scraped data from a particular source (e.g., website), the copyright and terms of service of that source should be provided. 

• If assets are released, the license, copyright information, and terms of use in the package should be provided. For popular datasets, paperswithcode.com/datasets has curated licenses for some datasets. Their licensing guide can help determine the license of a dataset. 

• For existing datasets that are re-packaged, both the original license and the license of the derived asset (if it has changed) should be provided. 

• If this information is not available online, the authors are encouraged to reach out to the asset’s creators. 

## 13. New assets

Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets? 

Answer: [NA] 

Justification: We do not release any new assets in this work. 

Guidelines: 

• The answer NA means that the paper does not release new assets. 

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc. 

• The paper should discuss whether and how consent was obtained from people whose asset is used. 

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file. 

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)? 

Answer: [NA] 

Justification: We do not use any crowdsourcing or human subjects. 

Guidelines: 

• The answer NA means that the paper does not involve crowdsourcing nor research with human subjects. 

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper. 

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector. 

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained? 

## Answer: [NA]

Justification: We do not use any crowdsourcing or human subjects. 

Guidelines: 

• The answer NA means that the paper does not involve crowdsourcing nor research with human subjects. 

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper. 

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution. 

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review. 

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigorousness, or originality of the research, declaration is not required. 

Answer: [NA] 

Justification: The core research doesn’t involve any LLMs. 

## Guidelines:

• The answer NA means that the core method development in this research does not involve LLMs as any important, original, or non-standard components. 

• Please refer to our LLM policy (https://neurips.cc/Conferences/2025/LLM) for what should or should not be described. 

## 6 Appendix

This appendix provides supplementary material to the main text. We first derive the surrogate equation in section 6.1. In Section 6.2.1 we report AutoAttack results; Section 6.2.2 compares our results with ADBM [Li et al., 2025]; Section 6.2.3 analyzes the perturbation patterns of adversarial examples; Section 6.2.4 presents transfer-attack experiments; and Section 6.2.5 shows results on TinyImageNet. Next, we will discuss the datasets used in Section 6.3. We then detail our experimental setup, including hyperparameters, optimization, training, and compute resources in Section 6.4, and conclude with an extended discussion of limitations in Section 6.5. 

## 6.1 Derivation of Surrogate Loss

Assuming ${ \bf x } _ { t } = { \bf x } + \sigma _ { t } \epsilon$ and $\epsilon \sim \mathcal { N } ( 0 , I )$ , and the true marginal distribution at time t is $p _ { t } ( \mathbf { x } _ { t } )$ , the reverse conditional distribution is modeled as 

$$
p _ {\theta} (\mathbf {x} \mid \mathbf {x} _ {t}) = \mathcal {N} \bigl (\mathbf {x}; \pmb {\mu} _ {\theta} (\mathbf {x} _ {t}, t), \sigma_ {t} ^ {2} \pmb {I} \bigr),
$$

with 

$$
\pmb {\mu} _ {\theta} (\mathbf {x} _ {t}, t) = \mathbf {x} _ {t} - \sigma_ {t} \pmb {\epsilon} _ {\theta} (\mathbf {x} _ {t}, t).
$$

1. From Baye’s identity for posterior log-density: 

$$
\log p (\mathbf {x}) = \log p _ {t} (\mathbf {x} _ {t}) + \log p _ {\theta} (\mathbf {x} | \mathbf {x} _ {t}) - \log q (\mathbf {x} _ {t} | \mathbf {x}),
$$

where 

$$
q (\mathbf {x} _ {t} \mid \mathbf {x}) = \mathcal {N} (\mathbf {x} _ {t}; \mathbf {x}, \sigma_ {t} ^ {2} I).
$$

Note that 

$$
- \log q (\mathbf {x} _ {t} \mid \mathbf {x}) = \frac {1}{2 \sigma_ {t} ^ {2}} \| \mathbf {x} _ {t} - \mathbf {x} \| ^ {2} + \mathrm{const} = \frac {1}{2} \| \boldsymbol {\epsilon} \| ^ {2} + \mathrm{const}.
$$

Therefore, 

$$
\log p (\mathbf {x}) = \log p _ {t} (\mathbf {x} _ {t}) + \log p _ {\theta} (\mathbf {x} | \mathbf {x} _ {t}) + \frac {1}{2} \| \boldsymbol {\epsilon} \| ^ {2} + \mathrm{const.}\tag{7}
$$

2. From Taylor’s expansion of log $p _ { t } ( \mathbf { x } )$ around $\mathbf { x } _ { t }$ : 

$$
\log p _ {t} (\mathbf {x}) \approx \log p _ {t} (\mathbf {x} _ {t}) + (\mathbf {x} - \mathbf {x} _ {t}) ^ {T} \nabla_ {\mathbf {x} _ {t}} \log p _ {t} (\mathbf {x} _ {t}).
$$

Rearranged as: 

$$
\log p _ {t} (\mathbf {x} _ {t}) \approx \log p _ {t} (\mathbf {x}) - (\mathbf {x} - \mathbf {x} _ {t}) ^ {T} \nabla_ {\mathbf {x} _ {t}} \log p _ {t} (\mathbf {x} _ {t}).
$$

Substitute log $p _ { t } ( \mathbf { x } _ { t } )$ in eq. 7: 

$$
\log p (\mathbf {x}) \approx \log p _ {t} (\mathbf {x}) - (\mathbf {x} - \mathbf {x} _ {t}) ^ {T} \nabla_ {\mathbf {x} _ {t}} \log p _ {t} (\mathbf {x} _ {t}) + \log p _ {\theta} (\mathbf {x} | \mathbf {x} _ {t}) + \frac {1}{2} \| \epsilon \| ^ {2} + \mathrm{const.}
$$

which can be written as: 

$$
\log p (\mathbf {x}) \propto \sigma_ {t} \pmb {\epsilon} ^ {T} \nabla_ {\mathbf {x} _ {t}} \log p _ {t} (\mathbf {x} _ {t}) + \log p _ {\theta} (\mathbf {x} | \mathbf {x} _ {t}) + \frac {1}{2} \| \pmb {\epsilon} \| ^ {2}.\tag{8}
$$

3. Expressing log $p _ { \theta } ( \mathbf { x } \mid \mathbf { x } _ { t } )$ using diffusion model $\epsilon _ { \theta } \mathbf { \cdot }$ : 

$$
\log p _ {\theta} (\mathbf {x} \mid \mathbf {x} _ {t}) \propto - \frac {1}{2 \sigma_ {t} ^ {2}} \| \mathbf {x} - \pmb {\mu} _ {\theta} (\mathbf {x} _ {t}, t) \| ^ {2} + \mathrm{const},
$$

where 

$$
\pmb {\mu} _ {\theta} (\mathbf {x} _ {t}, t) = \mathbf {x} _ {t} - \sigma_ {t} \pmb {\epsilon} _ {\theta} (\mathbf {x} _ {t}, t).
$$

Note that 

$$
\mathbf {x} - \pmb {\mu} _ {\theta} = \mathbf {x} - (\mathbf {x} _ {t} - \sigma_ {t} \pmb {\epsilon} _ {\theta}) = (\mathbf {x} - \mathbf {x} _ {t}) + \sigma_ {t} \pmb {\epsilon} _ {\theta} = - \sigma_ {t} \pmb {\epsilon} + \sigma_ {t} \pmb {\epsilon} _ {\theta} = \sigma_ {t} (\pmb {\epsilon} _ {\theta} - \pmb {\epsilon}).
$$

Therefore, 

$$
\log p _ {\theta} (\mathbf {x} \mid \mathbf {x} _ {t}) \propto - \frac {1}{2} \| \boldsymbol {\epsilon} _ {\theta} - \boldsymbol {\epsilon} \| ^ {2} + \text { const }.\tag{9}
$$

4. Substituting log $p _ { \theta } ( \mathbf { x } \mid \mathbf { x } _ { t } )$ back in $\mathrm { e q . }$ . 8: 

$$
\log p (\mathbf {x}) \propto \sigma_ {t} \boldsymbol {\epsilon} ^ {T} \nabla_ {\mathbf {x} _ {t}} \log p _ {t} (\mathbf {x} _ {t}) - \frac {1}{2} \| \boldsymbol {\epsilon} _ {\theta} - \boldsymbol {\epsilon} \| ^ {2} + \frac {1}{2} \| \boldsymbol {\epsilon} \| ^ {2} + \mathrm{const.}
$$

Expanding the quadratic term, 

$$
- \frac {1}{2} \| \boldsymbol {\epsilon} _ {\theta} - \boldsymbol {\epsilon} \| ^ {2} + \frac {1}{2} \| \boldsymbol {\epsilon} \| ^ {2} = - \frac {1}{2} \| \boldsymbol {\epsilon} _ {\theta} \| ^ {2} + \boldsymbol {\epsilon} ^ {T} \boldsymbol {\epsilon} _ {\theta}.
$$

Thus, 

$$
\log p (\mathbf {x}) \propto \sigma_ {t} \boldsymbol {\epsilon} ^ {T} \nabla_ {\mathbf {x} _ {t}} \log p _ {t} (\mathbf {x} _ {t}) + \boldsymbol {\epsilon} ^ {T} \boldsymbol {\epsilon} _ {\theta} - \frac {1}{2} \| \boldsymbol {\epsilon} _ {\theta} \| ^ {2} + \mathrm{const.}
$$

$$
\log p (\mathbf {x}) \propto \pmb {\epsilon} ^ {T} (\sigma_ {t} \nabla_ {\mathbf {x} _ {t}} \log p _ {t} (\mathbf {x} _ {t}) + \pmb {\epsilon} _ {\theta}) - \frac {1}{2} \| \pmb {\epsilon} _ {\theta} \| ^ {2}
$$

$$
\log p (\mathbf {x}) \propto \frac {(\mathbf {x} _ {t} - \mathbf {x}) ^ {T}}{\sigma_ {t}} (\sigma_ {t} \nabla_ {\mathbf {x} _ {t}} \log p _ {t} (\mathbf {x} _ {t}) + \pmb {\epsilon} _ {\theta}) - \frac {1}{2} \| \pmb {\epsilon} _ {\theta} \| ^ {2}
$$

$$
\log p (\mathbf {x}) \propto \frac {\mathbf {x} _ {t} ^ {T}}{\sigma_ {t}} (\sigma_ {t} \nabla_ {\mathbf {x} _ {t}} \log p _ {t} (\mathbf {x} _ {t}) + \pmb {\epsilon} _ {\theta}) - \frac {\mathbf {x} ^ {T}}{\sigma_ {t}} (\sigma_ {t} \nabla_ {\mathbf {x} _ {t}} \log p _ {t} (\mathbf {x} _ {t}) + \pmb {\epsilon} _ {\theta}) - \frac {1}{2} \| \pmb {\epsilon} _ {\theta} \| ^ {2}
$$

Dropping the non x terms: 

$$
\log p (\mathbf {x}) \propto - \frac {(\mathbf {x}) ^ {T}}{\sigma_ {t}} (\sigma_ {t} \nabla_ {\mathbf {x} _ {t}} \log p _ {t} (\mathbf {x} _ {t}) + \boldsymbol {\epsilon} _ {\theta})
$$

$$
\log p (\mathbf {x}) \propto - \mathbf {x} ^ {T} (\sigma_ {t} \nabla_ {\mathbf {x} _ {t}} \log p _ {t} (\mathbf {x} _ {t}) + \pmb {\epsilon} _ {\theta})
$$

Finally, we can replace true score by the conditional Gaussian score in expectation to make it tractable Zhou et al. [2024]: 

$$
\nabla_ {\mathbf {x} _ {t}} \log p _ {t} (\mathbf {x} _ {t}) \approx \nabla_ {\mathbf {x} _ {t}} \log q (\mathbf {x} _ {t} | \mathbf {x}) = - \frac {1}{\sigma_ {t}} \pmb {\epsilon}.
$$

$$
\log p (\mathbf {x}) \propto - \mathbf {x} ^ {T} (\pmb {\epsilon} _ {\theta} (\mathbf {x} _ {t}, t) - \pmb {\epsilon})
$$

Which is the same as eq 4. Similarly, the loss will be: 

$$
- \log p (\mathbf {x}) \propto \mathbf {x} ^ {T} (\pmb {\epsilon} _ {\theta} (\mathbf {x} _ {t}, t) - \pmb {\epsilon})
$$

which is the same loss used by Mardani et al. [2024] for their prior, but they formulated it in a different way. 

## 6.2 Additional Results

## 6.2.1 AutoAttack

In addition to PGD-EOT and BPDA-EOT attacks presented in the main experiment, we assess the robustness of our model using AutoAttack [Croce and Hein, 2020], an ensemble of complementary, parameter-free attacks that provides a strong, automated benchmark for robustness. We conduct these evaluations on a WRN-28-10 classifier, generating adversarial examples via an exact one-step gradient through our optimization loop. Table 9 presents AutoAttack robustness alongside PGD-EOT robust accuracy for direct comparison; baseline results are taken from Zhang et al. [2023], Lee and Kim [2023], Lin et al. [2024]. Although running the full multi-step optimization for AutoAttack yields very similar performance, repeating those experiments across multiple seeds and attack configurations is prohibitively time-consuming, so we report the one-step exact-gradient results here. This evaluation confirms that AAOpt maintains high robust accuracy even under this rigorous, adaptive attack suite, demonstrating its superior performance against diverse baselines and attacks. 


Table 9: AutoAttack and PGD-EOT on CIFAR-10 $( \ell _ { \infty } , \epsilon = 8 / 2 5 5 )$ using the WRN-28-10 classifier.


<table><tr><td>Type</td><td>Method</td><td>Standard</td><td>PGD</td><td>AutoAttack</td></tr><tr><td colspan="5">WideResNet-28-10</td></tr><tr><td></td><td>Default</td><td>94.78</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="3">AT</td><td>Pang et al. [2022]</td><td>88.62</td><td>64.95</td><td>61.04</td></tr><tr><td>Gowal et al. [2020]</td><td>88.54</td><td>65.10</td><td>62.76</td></tr><tr><td>Gowal et al. [2021]</td><td>87.51</td><td>66.01</td><td>63.38</td></tr><tr><td rowspan="4">AP</td><td>Yoon et al. [2021]</td><td>85.66</td><td>37.27</td><td>59.53</td></tr><tr><td>Nie et al. [2022a]</td><td>90.07</td><td>51.25</td><td>63.6</td></tr><tr><td>Lee and Kim [2023]</td><td>90.16</td><td>55.82</td><td>70.47</td></tr><tr><td>Lin et al. [2024]</td><td>90.42</td><td>64.06</td><td>78.12</td></tr><tr><td></td><td>Ours (AAOpt)</td><td><eq>91.91 \pm 0.8</eq></td><td><eq>86.75 \pm 0.7</eq></td><td><eq>88.28 \pm 0.5</eq></td></tr></table>

## 6.2.2 Comparison with ADBM

In general, our optimization has a stop gradient on the diffusion models during optimization to remove adversarial perturbations. PGD-based gradient-based attacks are also generated this way (remember we need a second-order derivative for generating attacks), where gradients don’t pass through the diffusion model, similar to our optimization mechanism. While this is ok, a stronger attack can be generated by backpropagating through the score-based diffusion models. In the main text, we added Table 2, which shows the different performance of our model under different gradient approximations, even with no stop-gradient. In this section, we want to compare our work with ADBM [Li et al., 2025], which modifies the diffusion objective itself to guide adversarial examples toward the clean distribution. They also propose a full gradient attack where they show the performance of different diffusion purification methods perform very poorly. Unlike diffusion purification works discussed in [Li et al., 2025], AAOpt performs very well in this scenario also. The results are summarized in Table 10 and reveal that AAOpt significantly outperforms ADBM in robust accuracy. The experiments were conducted under a similar setup to ADBM for a fair comparison with PGD-EOT, with 20 attack iterations, setup similar to the one found in their appendix, and BPDA-EOT with 200 attack iterations. 

The PGD results for AAOpt are with gradients passing through both diffusion models to generate adversarial data, approximated with one optimization step. Even with full gradient passing through all the steps, similar to the ADBM full grad setup for the PGD, we get a robust accuracy of ≈ 82%, further confirming its effectiveness even under stronger attack variants. But due to the computation time and the resources it takes to get the full gradients with no stop-grad through all the optimization steps, we approximate it with one step, which provides close results but is more efficient to conduct. 


Table 10: Comparison with ADBM on CIFAR-10 $( \ell _ { \infty } , \epsilon = 8 / 2 5 5 )$ using the WRN-28-10 classifier.


<table><tr><td rowspan="2">Method</td><td colspan="2">BPDA-EOT</td><td colspan="2">PGD-EOT</td></tr><tr><td>Standard</td><td>Robust</td><td>Standard</td><td>Robust</td></tr><tr><td>ADBM</td><td>91.93</td><td>70.51</td><td>92.50</td><td>42.20</td></tr><tr><td>Ours (AAOpt)</td><td><eq>92.10 \pm 0.7</eq></td><td><eq>\mathbf{90.89} \pm 1.2</eq></td><td><eq>91.91 \pm 0.8</eq></td><td><eq>\mathbf{84.08} \pm 0.3</eq></td></tr></table>

## 6.2.3 Attack Patterns

In this section, we analyze the structure of adversarial perturbations and their relationship to the original images. Figure 4 displays a clean image, its adversarially perturbed counterpart, and the difference between them. Although these difference patterns may appear noisy at first glance, they exhibit systematic correlations with the underlying content of the clean image. Capturing these consistent perturbation patterns is the key motivation for our perturbation-score network. As illustrated by the samples in Figure 2, our model learns to represent and predict these adversarial residuals. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/780ddbec-6627-4cd6-8ec5-1a63a0eba1cb/f61b6a0ae9a83cd77cf62eb93cb2f3157cc2a29cf2455cbe17e64bee9b05ad52.jpg)



(a) Clean


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/780ddbec-6627-4cd6-8ec5-1a63a0eba1cb/7fcd4139eaecb0afc299cfbac46eca0f433534db87220f72fef328775bad5bd2.jpg)



(b) Adversarial


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/780ddbec-6627-4cd6-8ec5-1a63a0eba1cb/e53e1cf3161e8e8a2768a69bc8966444effb02b2712641928d226fbf6ea788bd.jpg)



(c) Perturbation


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/780ddbec-6627-4cd6-8ec5-1a63a0eba1cb/83ba7f4189cfee6f7ae3c75d3f3545feb46e47ba84a11666cef84abaa1476db5.jpg)



(d) Clean


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/780ddbec-6627-4cd6-8ec5-1a63a0eba1cb/a1c988bfa98669f42228347e94a0c570429ae1e750db7aec76e0cbd64231253e.jpg)



(e) Adversarial


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/780ddbec-6627-4cd6-8ec5-1a63a0eba1cb/338e05c2c009f5c15f741e3c3b0e9894015e558c7c7e2632b5486de9c6e06875.jpg)



(f) Perturbation



Figure 4: Clean, Adversarial, and Perturbation of a sample image from CIFAR-10, perturbation is normalized and only showing values above a threshold value of 0.03


## 6.2.4 Transfer PGD Attack

We evaluate transfer-based robustness by generating $\ell _ { \infty }$ -bounded PGD adversarial examples on the classifier alone and then applying various purification methods—including our AAOpt framework—to these fixed attacks. Table 11 reports clean and robust accuracy for each purifier. Our AAOpt method delivers robustness on par with the strongest diffusion purifiers, closely following Score-Opt-N, which achieves the highest robust accuracy in this setting. These results confirm that AAOpt’s adversary-aware modeling substantially improves resilience to transfer attacks without sacrificing clean accuracy. 


Table 11: Transfer-PGD attack on CIFAR-10 $( \ell _ { \infty } , \epsilon = 8 / 2 5 5 )$ using the WRN-28-10 classifier.


<table><tr><td>Method</td><td>Standard</td><td>Robust</td></tr><tr><td>Default</td><td>94.78</td><td>0.0</td></tr><tr><td>Yoon et al. [2021]</td><td>93.09</td><td>85.45</td></tr><tr><td>Score-Opt-O[2023]</td><td>89.79</td><td>87.45</td></tr><tr><td>Score-Opt-N[2023]</td><td>92.65</td><td>92.76</td></tr><tr><td>Ours (AAOpt)</td><td><eq>92.14 \pm 0.6</eq></td><td><eq>91.01 \pm 0.5</eq></td></tr></table>

## 6.2.5 TinyImageNet Results

To demonstrate that AAOpt scales to more complex, higher-dimensional data, we evaluate on TinyImageNet – a 200-class subset of ImageNet with images resized to 64×64 [Deng et al., 2009]. We fine-tune a ResNet-50 classifier [He et al., 2016] on this dataset and attack it using BPDA-EOT with 50 iterations and 15 EOT samples. Table 12 compares our method against Score-Opt-O baseline. Even in this challenging setting, AAOpt achieves the highest robust accuracy, confirming its effectiveness on larger, more diverse benchmarks. The result can be improved further with more powerful classifiers and better prior models but we leave that for future work. 


Table 12: BPDA-EOT attack on TinyImageNet $( \ell _ { \infty } , \epsilon = 8 ,$ /255 using ResNet50 classifier.


<table><tr><td>Method</td><td>Standard</td><td>Robust</td></tr><tr><td>ResNet50</td><td>76.90</td><td>0.0</td></tr><tr><td>Score-Opt-O[2023]</td><td>40.89</td><td>21.2</td></tr><tr><td>Ours (AAOpt)</td><td><eq>56.10 \pm 1.9</eq></td><td><eq>\mathbf{53.75}_{\pm 1.5}</eq></td></tr></table>

## 6.3 Datasets

Our evaluations leverage several widely used benchmark datasets. We use CIFAR-10 and CIFAR-100 [Krizhevsky et al., 2009], each comprising 50 000 training and 10 000 test images at 32×32 resolution; CIFAR-10 spans 10 classes, while CIFAR-100 covers 100 classes. These datasets are publicly available from https://www.cs.toronto.edu/~kriz/cifar.html, though no explicit license is specified by the authors. 

To assess robustness under common corruptions, we employ CIFAR-10-C [Hendrycks and Dietterich, 2019], which augments the original CIFAR-10 test set with different types of corruptions at five severity levels. CIFAR-10-C is released under a CC BY 4.0 International license (DOI: https: //doi.org/10.5281/zenodo.2535967). 

Finally, we include TinyImageNet200, a 200-class subset of ImageNet containing 100 000 training and 10 000 validation images resized to 64×64. While the Stanford CS231N release (available at http://cs231n.stanford.edu/tiny-imagenet-200.zip) does not list its own license, it inherits the ImageNet terms of use, which permit non-commercial research and educational use only [Deng et al., 2009]. 

## 6.4 Experiment details

In this subsection, we cover the experimental details of training and inference for our proposed model. We first list the hyperparameters in the model, then we go over optimization, training, and compute details. We have also attached the code used to generate the outputs, which can be found in the attached supplementary material for more details. We run the main experiments in the paper 5 times and report the mean and standard deviation. We use 512 samples for each trial because of the heavy computation requirements to generate adversarial examples. 

## 6.4.1 Hyperparameters

This section details the hyperparameters for our AAOpt framework. For each attack setting, we specify the Adam learning rate, the number of optimization iterations, the weight λ balancing the diffusion prior and perturbation model losses, and the number of forward diffusion timesteps. Table 13 summarizes all selected values. 


Table 13: Details of hyperparameters used for our proposed model AAOpt


<table><tr><td>Attack Type</td><td>Perturbation Budget</td><td>LR</td><td>Iterations</td><td><eq>\lambda</eq></td><td>Timesteps</td></tr><tr><td colspan="6">CIFAR-10</td></tr><tr><td>PGD+EOT</td><td><eq>l_{\infty}(\epsilon = 8/255)</eq></td><td>0.1</td><td>20</td><td>0.25</td><td>Uniform (0.15,0.35)</td></tr><tr><td>PGD+EOT</td><td><eq>l_{2}(\epsilon = 0.5)</eq></td><td>0.1</td><td>20</td><td>0.25</td><td>Uniform (0.15,0.35)</td></tr><tr><td>AutoAttack</td><td><eq>l_{\infty}(\epsilon = 8/255)</eq></td><td>0.1</td><td>20</td><td>0.25</td><td>Uniform (0.15,0.35)</td></tr><tr><td>BPDA+EOT</td><td><eq>l_{\infty}(\epsilon = 8/255)</eq></td><td>0.1</td><td>5</td><td>0.5</td><td>[0.5,...,0]</td></tr><tr><td>Transfer-PGD</td><td><eq>l_{\infty}(\epsilon = 8/255)</eq></td><td>0.02</td><td>20</td><td>0.6</td><td>[0.2,...,0]</td></tr><tr><td>Transfer-PGD-CLIP</td><td><eq>l_{\infty}(\epsilon = 8/255)</eq></td><td>0.01</td><td>20</td><td>0.2</td><td>[0.1,...,0]</td></tr><tr><td colspan="6">CIFAR-10-Corrputions</td></tr><tr><td>Corruptions</td><td>-</td><td>0.1</td><td>5</td><td>0.1</td><td>[0.25,...,0]</td></tr><tr><td colspan="6">CIFAR-100</td></tr><tr><td>BPDA+EOT</td><td><eq>l_{\infty}(\epsilon = 8/255)</eq></td><td>0.1</td><td>3</td><td>0.4</td><td>[0.15,...,0]</td></tr></table>

## 6.4.2 Optimization

The core purification loop is detailed in Algorithm 1, where at each iteration we update the current estimate x by taking an Adam step on the combined loss. To make the entire procedure end-to-end differentiable, so that an adaptive attacker can compute gradients through our optimization update, we implement a custom differentiable Adam optimizer in PyTorch rather than relying on the built-in version, which uses in-place operations and is not differentiable. In addition, when generating adversarial examples via a single exact optimization step, we set the create_graph flag to True, which yields the correct gradients of the adversary’s loss with respect to x through the optimization. Without this, attacks like PGD-EOT would treat the optimization updates as constants, potentially generating a weaker form of attack. 

## 6.4.3 Training

We used a pretrained EDM diffusion for the prior model [Karras et al., 2022] for both the CIFAR-10 and CIFAR-100 datasets. For training the perturbation model, we use a UNET architecture with three input and output channels. We train the model according to Ho et al. [2020] with unweighted diffusion loss. The residual difference between the clean and adversarial images is diffused to a random timestep $t ^ { i }$ by adding noise $\epsilon ^ { i }$ according to the diffusion schedule $\{ \alpha _ { t } \bar { \} }$ . The network $\scriptstyle d _ { \phi }$ takes the noisy perturbation of the residual $\gamma _ { t } ^ { i }$ and predicts the injected noise $\hat { \boldsymbol { \epsilon } } ^ { i }$ . We then minimize the denoising objective $\lVert \hat { \boldsymbol { \epsilon } } ^ { i } - \boldsymbol { \epsilon } ^ { i } \rVert ^ { 2 }$ and train the network as a normal diffusion DDPM model over the perturbation to capture the score-based diffusion of the residual distribution at varying noise levels. Note that the residual $\gamma ^ { i }$ can also be defined in the reverse direction as $\gamma ^ { i } = \mathbf { x } _ { \mathrm { a d v } } ^ { i } - \mathbf { x } _ { \mathrm { c l e a n } } ^ { i }$ with the same setup as the negative sign in the difference will cancel out with the perturbation loss term. The details of the training are shown in Algorithm 2. 

To train our perturbation score model, we generate adversarial examples once for the classifiers. We use a gradient attack with the cross-entropy loss from the training set. We use $l _ { \infty }$ and $l _ { 2 }$ attack norms with a combination of $\epsilon = ( 2 , 4 , 8 )$ for $l _ { \infty }$ and $\epsilon = ( 0 . 5 , 1 )$ for $\bar { l } _ { 2 }$ attack budgets. We combine these with the clean data, and one adversarial example is randomly sampled uniformly to form the pair for training the perturbation model. 

For the classifiers, we used a WideResNet architecture classifiers with WRN-28-10 and WRN-70-16 types [Zagoruyko and Komodakis, 2016]. For the CIFAR-10 dataset, the WRN-28-10 architecture yields an accuracy of 94.78, while the WRN-70-16 architecture yields an accuracy of 95.19. The robust accuracy of these default classifiers is approximately 0% for both $l _ { \infty }$ and $l _ { 2 }$ attack budgets of $\epsilon = 8 / 2 5 5$ and 0.5 respectively. 

Algorithm 2 Perturbation Model Training

Require: Clean dataset $\{x_{clean}\}$ , combined dataset of adversarial and clean dataset $\{x^{k}\}_{k=1}^{K}$ (where each $x^{k}$ is either clean or adversarial), score network $d_{\phi}$ , diffusion timesteps T, schedule $\{\alpha_{t}\}_{t=1}^{T}$ 1: for each training iteration do

2: Sample $\{x_{clean}^{i}\}_{i=1}^{B}$ from clean data and $x_{adv}^{i}$ from $\{x_{adv}^{k}\}_{k=1}^{K}$ 3: Find perturbation $\gamma^{i}=x_{clean}^{i}-x_{adv}^{i}$ 4: Sample timestep $t^{i}\sim\operatorname{Uniform}\{1,\ldots,T\}$ 5: Sample noise $\epsilon^{i}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$ 6: Compute noisy diff: $\gamma_{t}^{i}=\sqrt{\bar{\alpha}_{t}}\gamma^{i}+\sqrt{1-\bar{\alpha}_{t}}\epsilon^{i}$ 7: Predict: $\hat{\epsilon}^{i}=d_{\phi}(\gamma_{t}^{i},t^{i})$ 8: Compute loss: $\ell^{i}=\|\hat{\epsilon}^{i}-\epsilon^{i}\|^{2}$ 9: Update Parameters: $d_{\phi}$ 10: end for 

## 6.4.4 Compute

We use NVIDIA A100 GPU to train the models and perform the inference. Training the perturbation UNET model takes approximately 6GB of GPU memory for a batch size of 256. We trained the perturbation model for 3000 epochs, and one epoch approximately takes 18 seconds. We use the Adam optimizer with a constant learning rate of $2 \mathrm { e } { - } 5$ . More details and the exact training code can be found in the attached supplementary material. 

Table 14 shows how much time the optimization algorithm takes compared to Score-Opt-* baselines tested on our environment on an A100 GPU. The iteration steps for the optimizations on this table are 5 steps on the CIFAR-10-C dataset, which is similar in characteristics to the CIFAR-10 dataset. As seen in the table, our model is slightly faster compared to the baselines. Note that the time shown is for the optimization to purify $\mathbf { x } ,$ and not for generating adversarial examples. 


Table 14: Optimization speed of our model compared with baselines on CIFAR-10-C


<table><tr><td>Model</td><td>Batch Size</td><td>Time Consumed</td></tr><tr><td>Score-Opt-O</td><td>128</td><td>1.16 seconds</td></tr><tr><td>Score-Opt-N</td><td>128</td><td>1.26 seconds</td></tr><tr><td>Ours (AAOpt)</td><td>128</td><td>1.05 seconds</td></tr></table>

## 6.5 Limitation and Discussion

While AAOpt achieves state-of-the-art robustness, it relies on several assumptions and incurs nontrivial computational costs that may limit its performance. First, our perturbation model requires generation of adversarial examples once. Although we have shown this to be enough based on our experiments as tested in different scenarios, the effectiveness of our perturbation model may degrade if the attacker uses a substantially different threat model or if the perturbation distribution shifts too much in practice. Second, test-time optimization requires multiple gradient-based refinement steps (3–20 iterations), which increases inference latency compared to a standard forward pass models. Third, AAOpt depends on a well-trained diffusion prior; if the diffusion model is poorly matched to the target domain or exhibits artifacts under certain noise schedules, the denoising updates may drift the image away from the true manifold. Finally, while our experiments span CIFAR-10, CIFAR 100, TinyImageNet with different classifiers of WideResNet and a CLIP zero-shot classifier, further evaluation on diverse modalities, and real-time scenarios is needed to fully characterize AAOpt’s generality and scalability. Future work will focus on improving the model and extending this work to multimodal generative [Wesego and Rooshenas, 2024] models. 