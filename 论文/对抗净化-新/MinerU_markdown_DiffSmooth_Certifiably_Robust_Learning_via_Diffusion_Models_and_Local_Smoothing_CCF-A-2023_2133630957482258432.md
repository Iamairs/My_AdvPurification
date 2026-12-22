![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/888dcee6-88a2-4134-9dc8-7c3123c3e5cc/fb5175e969a7a2812eba9b6467e5554e5462da168ce9fd6bac078ba6608f34cf.jpg)


# DiffSmooth: Certifiably Robust Learning via Diffusion Models and Local Smoothing

Jiawei Zhang, UIUC; Zhongzhu Chen, University of Michigan, Ann Arbor; Huan Zhang, Carnegie Mellon University; Chaowei Xiao, Arizona State University; Bo Li, UIUC 

https://www.usenix.org/conference/usenixsecurity23/presentation/zhang-jiawei 

This paper is included in the Proceedings of the 32nd USENIX Security Symposium.
August 9–11, 2023 • Anaheim, CA, USA
978-1-939133-37-3 

Open access to the Proceedings of the 32nd USENIX Security Symposium is sponsored by USENIX. 

# DiffSmooth: Certifiably Robust Learning via Diffusion Models and Local Smoothing

Jiawei Zhang
UIUC 

Zhongzhu Chen
University of Michigan, Ann Arbor 

Chaowei Xiao
Arizona State University 

Huan Zhang
Carnegie Mellon University 

Bo Li
UIUC 

## Abstract

Diffusion models have been leveraged to perform adversarial purification and thus provide both empirical and certified robustness for a standard model. On the other hand, different robustly trained smoothed models have been studied to improve the certified robustness. Thus, it raises a natural question: Can diffusion model be used to achieve improved certified robustness on those robustly trained smoothed models? In this work, we first theoretically show that recovered instances by diffusion models are in the bounded neighborhood of the original instance with high probability; and the “one-shot” denoising diffusion probabilistic models (DDPM) can approximate the mean of the generated distribution of a continuous-time diffusion model, which approximates the original instance under mild conditions. Inspired by our analysis, we propose a certifiably robust pipeline DiffSmooth, which first performs adversarial purification via diffusion models and then maps the purified instances to a common region via a simple yet effective local smoothing strategy. We conduct extensive experiments on different datasets and show that DiffSmooth achieves SOTA-certified robustness compared with eight baselines. For instance, DiffSmooth improves the SOTA-certified accuracy from 36.0% to 53.0% under $\ell_{2}$ radius 1.5 on ImageNet. 

## 1 Introduction

Despite the fact that the deep neural networks (DNNs) have achieved unprecedented success in different applications, they are still vulnerable to imperceptible adversarial noise, which will mislead the model to predict the perturbed input as an arbitrary adversarial target $[5,53]$ . Such adversarial perturbations have posed a threat to the real-world application of DNNs on safety-critical scenarios such as fraud detection $[19,37]$ and automatic driving $[9,18]$ . 

Different empirical defense approaches have been proposed to prevent such adversarial attacks. For instance, adversarial training $[33, 40, 56, 60]$ , which incorporates adversarial instance into the training process, has become the de facto standard method for training robust models. However, empirical defenses may become broken under strong adaptive attacks $[2, 11, 14]$ . 

Later, certified defenses are proposed to provide a lower bound of accuracy for DNNs under constrained perturbations. For instance, the technique of bound propagation $[20, 55, 62]$ , which computes the upper and lower bounds of the features layer by layer, is commonly used to provide deterministic certification for small models and low-resolution instances. In addition, randomized smoothing $[13, 26, 28, 43, 59]$ has been proposed as a more scalable technique for providing probabilistic certification on large-scale datasets, such as ImageNet $[15]$ , by taking a majority vote over the predictions of Gaussian-smoothed inputs. Such technique typically requires to train a standard model with Gaussian augmentation as a robustly trained smoothed model. 

At the same time, diffusion models $[23, 48]$ recently have demonstrated powerful abilities of generative modeling in different tasks and applications, such as image generation $[23, 50, 51]$ , shape generation $[8]$ , and image inpainting $[52]$ . In general, the diffusion model contains two processes: (1) the forward diffusion process, which perturbs the input data point with Gaussian noise gradually to populate low data density regions, and (2) the reverse diffusion process, which starts with random Gaussian noise and generates a high-quality instance through a Markov Chain iteratively. The denoising nature of the diffusion models has enabled a line of interesting works to purify adversarial perturbations and therefore improve the robustness of DNNs. For instance, Nie et al. $[35]$ proposed to purify adversarial perturbations with diffusion models. 

Given the promising diffusion-based adversarial purification, Lee $[29]$ and Carlini et al. $[10]$ propose a method Diffusion Denoised Smoothing (DDS), to leverage the denoising mechanism of diffusion models to remove the Gaussian noise added during the randomized smoothing process via a one-shot reverse diffusion step. Thus, DDS is able to provide certified robustness for any off-the-shelf standard model. Nevertheless, this approach can only provide state-of-the-art certified accuracy under small perturbation radii, and the robustness will decrease quickly for large perturbation radii (e.g., $r \geq 1.0$ in CIFAR-10 and $r \geq 2.0$ in ImageNet). Xiao et al. [57] later attempt to use the multi-shot reverse process and propose DensePure to repeat this process several times with different random seeds and take the majority vote over these purified images as the final prediction to further boost the certified robustness. However, as shown in Section 5.3, even with a simple one-shot reverse diffusion step, the certification time for one image in ImageNet with sample size N = 10,000 requires 553s for purifying the Gaussian augmented images and only 11s for prediction with a DNN model (i.e., ResNet-50 [22]). Therefore, although DensePure performs much better than DDS, its actual computation cost is much higher than DDS owing to the repetitive multi-shot diffusion step. 

Based on existing observations, we aim to answer: (1) Can we improve the certified robustness of models under large perturbation radii leveraging the diffusion-based purification? (2) Unlike DensePure, can we further boost the certified robustness by executing more prediction steps instead of the reverse diffusion step, which is far more expensive? 

In this paper, we show that it is possible to achieve higher certified robustness with higher benign accuracy leveraging the robustly trained smoothed model based on our proposed local smoothing technique (formally introduced in Section 4). 

In particular, we first provide theoretical analysis to show that the recovered instances from (adversarial) inputs will be in the bounded neighborhood of the corresponding original instance with high probability. We also prove that the “one-shot” denoising of Denoising Diffusion Probabilistic Models (DDPM) $[23]$ can approximate the mean of the generated posterior distribution by continuous-time diffusion models, which is, in turn, an approximation of the original instance under mild conditions. 

Inspired by our theoretical analysis of the properties of reversed instances and the relationship between the smoothed models and the robust regions of reversed instances, we propose a general certifiably robust adversarial purification pipeline DiffSmooth. In particular, as shown in Figure 1, DiffSmooth contains three steps: (1) add a set of random Gaussian noise to the input x for certification purposes; (2) denoise each Gaussian perturbed input with the reverse process of a pre-trained diffusion model to generate a purified sample $\hat{x}$ ; (3) for each $\hat{x}$ , add another set of noise to generate locally smoothed instances and make predictions based on their mean confidence; (4) repeat step (2)-(3) for all Gaussian perturbed inputs and take majority vote as the final smoothed prediction. An adversarial instance can be recovered to the neighborhood of the original one with high probability under mild conditions based on our analysis. Thus, adding a set of local smoothing noises to the recovered instance will help map it to a smoothed and robust region. 

Finally, we conducted comprehensive evaluations to compare the certified robustness of DiffSmooth and seven SOTA baselines. We specifically evaluate and control the computation cost to compare with baselines in Section 5.3. We make the following technical contributions: 

- We theoretically analyze the properties of purified adversarial instances of diffusion models. We prove that they are within the bounded neighborhood of the original clean instance with high probability, and their distances to the original instance depend on the adversarial perturbation magnitude and data density. We also prove that the “one-shot” denoising of DDPM can approximate the mean of the generated posterior distribution by continuous-time diffusion models, which is an approximation of the original instance under mild conditions. 

- We show that naively combining diffusion models with smoothed models cannot effectively improve their certifiable robustness. Inspired by our theoretical analysis, we propose an effective and certifiably robust pipeline for smoothed classifiers, DiffSmooth, via local smoothing. 

- We conduct extensive experimental evaluations on different datasets and show that DiffSmooth achieves significantly higher certified robustness compared with SOTA baselines. For instance, with more inference steps, the certified accuracy is improved from $36.0\%$ to $53.0\%$ under $\ell_2$ radius 1.5 and $42.2\%$ to 48.2 under $\ell_2$ radius 1.0 on ImageNet; For CIFAR-10, the certified accuracy is improved from $42.8\%$ to $59.2\%$ under $\ell_2$ radius 0.50, and from $39.4\%$ to $43.6\%$ under $\ell_2$ radius 1.00. 

- We also perform a set of ablation studies to show that local smoothing is unique to the diffusion purification process and evaluate the impacts of different parameters, such as the variance of local smoothing noise. We show that DiffSmooth outperforms DDS with the same computation cost. 

## 2 Related work

Certified robustness. Deep neural networks (DNNs) are found vulnerable to adversarial examples $[5,53]$ . To overcome such vulnerabilities, multiple empirical defenses have been proposed $[33,36,46,60]$ , most of which have been attacked again by strong adaptive attackers $[2,11,14]$ . Thus, certified robustness for DNNs is studied to provide a lower bound of model accuracy under constrained perturbations. While at the same time, the complete certification $[38,39,45,55,63]$ , which guarantees to find the adversarial perturbation if it exists is constrained on a small dataset and extremely; and some incomplete certification $[20,38,39,45,62,63]$ which may miss some certifiable instances are only applicable for specific model architectures and still can not scale to large datasets like ImageNet $[15]$ . Later, Lecuyer et al. $[28]$ prove robustness guarantee for smoothing with Gaussian and Laplace noise from a differential privacy perspective and first provide non-trivial certification result on ImageNet. The guarantee is later tightened by $[13]$ as the robustness guarantee for randomized 

Clean input x 

Label: giant panda 

Randomized Smoothing with $\mathcal{N}(0,\sigma)$ 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/888dcee6-88a2-4134-9dc8-7c3123c3e5cc/f39f0858023d73afd8154dc77cf7c1bc55e8908d30f48314467a6c325a57f2dd.jpg)



Purified Image (Misclassified as Gorilla)



(a) Standard Smoothing



Local Smoothing with $\mathcal{N}(0,\sigma')$



(b) Denoised Smoothing


(c) Local Smoothing 

(d) DiffSmooth 

Figure 1: Overview of our pipeline DiffSmooth. The second row shows the decision regions of the base classifier for different smoothing processes at an input x. (a) follows the standard randomized smoothing [13]; (b) represents the denoised smoothing [10, 44], which first attempts to purify the noisy images with a denoiser, and then sends the purified image $\hat{x}$ , which is inside the purple recovered region, to a standard classifier for prediction. DiffSmooth instead first performs local smoothing on the purified image $\hat{x}$ with a smaller noise level as shown by the green dash line in (c), and then takes a majority vote over the local smoothed predictions as shown in (d). 

smoothing, which is probabilistic. Based on this, the certification performance is further enhanced with the incorporation of adversarial training $[43]$ , consistency regularization $[26]$ , or ensemble model $[24, 32, 58]$ . 

Diffusion models for adversarial purification. Diffusion models $[23,34,48,49]$ have shown impressive performance on generative modeling tasks and have been applied to various tasks such as image inpainting, super-resolution, and even text-to-image synthesis $[3,16,41,42]$ . The connection between the diffusion model and adversarial purification is first explored by $[35]$ to remove adversarial perturbation, and $[54]$ further boosts the adversarial robustness with a guided reverse process. Besides, Carlini et al. $[10]$ leveraged diffusion models to remove added smoothing Gaussian noise during randomized smoothing to provide certified robustness for a standard model, and Xiao et al. $[57]$ propose to repeat the reverse diffusion steps multiple times and take the majority vote of the predictions on these reversed instances as the final prediction. One main limitation of existing work is that the certified robustness under large radii is low, given that the certification is calculated on standard models, which are less robust. In this work, we propose a novel local smoothing strategy to balance the tradeoff between low certified robustness on standard models and high computation cost on performing multi-reverse diffusion processes for a smoothed model. Our local smoothing strategy only requires multiple prediction steps, which are much cheaper than the reverse diffusion steps, while it helps to “smooth” the final predictions to improve robustness. In addition, we theoretically demonstrate that the reversed instances will lie in the vicinity of the original clean instance with a high probability. Finally, we show that our approach achieves state-of-the-art certified robustness compared with different baselines. 

## 3 Background

Notations. We mainly consider the classification problem in this paper. Let $\Delta^{k}$ be a k-dimensional probability simplex, we define the soft classifier $F: R^{d} \to \Delta^{|\mathcal{Y}|}$ as the function which maps the input to a confidence vector. The associated hard classifier f is defined as $f(x) := \arg\max_{c \in \mathcal{Y}} F(x)$ , which maps $R^{d}$ to classes Y. 

Robustness Certification. Given a radius $r \in R_{+}$ , the robustness certificate provides a lower bound of the classification accuracy given perturbations within r, regardless of the concrete attack algorithms [30,31]. Formally, a certification algorithm takes a clean instance x and the base classifier f as inputs and outputs a robust radius r, such that $f(x) = f(x')$ when the distance between x and $x'$ satisfies $d(x, x') < r$ , where $d(\cdot, \cdot)$ denotes a distance metric, e.g., the metric induced by $\ell_{p}$ norm. Generally, the implication of certified robustness is that it provides a lower bound of model robustness, given any perturbation whose magnitude is bounded by a $\ell_{p}$ norm. In other words, the empirical robustness under the same perturbation radius is always higher than the certified robustness, which is empirically tested in [21]. 

Randomized Smoothing. In this paper, we mainly adopt randomized smoothing $[13]$ for achieving the certification of robustness. Specifically, randomized smoothing leverages the smoothed base classifier f for prediction, which is defined by $g(x) := \arg\max_{c \in \mathcal{Y}} \mathbb{P}(f(x + \delta) = c)$ with $\delta \sim \mathcal{N}(\mathbf{0}, \sigma^{2}\mathbf{I})$ . Assume $\underline{p_{A}}$ is the lower bound of prediction probability of the top class $c_{A}$ , and $\overline{p_{B}}$ is the upper bound of prediction probability for the “runner-up” class, then the smoothed classifier g is robust around x within the radius: 

Algorithm 1 COMPUTETIMESTEP(σ) [10].
Input: Magnitude of the smoothing noise σ.
Output: Start time step for the reverse process and the corresponding $\bar{\alpha}_{t}$ .
1: $t \leftarrow 0$ 2: while $\frac{1-\bar{\alpha}_{t}}{\bar{\alpha}_{t}} < \sigma^{2}$ do
3: $t \leftarrow t + 1$ 4: end while
5: return $t, \bar{\alpha}_{t}$ Algorithm 2 DENOISE( $x_{t}, t$ ) [10]. # One-shot denoising
Input: Intermediate sample $x_{t}$ and its associated timestep t.
Output: Predicted original clean image $\hat{x}_{0}$ .
1: $\varepsilon \leftarrow \varepsilon_{\theta}(x_{t}, t)$ 2: $\hat{x}_{0} \leftarrow \frac{1}{\sqrt{\bar{\alpha}_{t}}} (x_{t} - \sqrt{1 - \bar{\alpha}_{t}} \varepsilon)$ 3: return $\hat{x}_{0}$ 

$$
R = \frac {\sigma}{2} \left(\Phi^ {- 1} \left(\underline {{p _ {A}}}\right) - \Phi^ {- 1} \left(\overline {{p _ {B}}}\right)\right),\tag{1}
$$

where $\Phi^{-1}$ is the inverse of the standard Gaussian CDF. Such certification requires the classifier to be robust under Gaussian noise, so usually, the base classifier will be trained with Gaussian augmentation [13], and such robustly trained models are referred as smoothed models. Other robust training algorithms proposed later to further provide robustly trained smoothed models such as SmoothAdv [43] and Consistency [26]. 

Denoised Smoothing. To apply the off-the-shelf standard model with randomized smoothing, Salman et al. [44] propose to prepend a custom-trained denoiser $D_{\theta}: R^{d} \to R^{d}$ , which is trained to remove the Gaussian noise appeared in the instances, to the standard classifier $f_{clf}$ , and treat $f_{clf} \circ D_{\theta}$ as the new base classifier f. In this way, the noisy input $x + \delta$ will first be purified by $D_{\theta}$ , and then the purified sample will be directly predicted with the pretrained standard classifier. As a result, it is expected that the prediction accuracy of $f := f_{clf} \circ D_{\theta}$ on the noisy instances with Gaussian perturbation is close to the accuracy of $f_{clf}$ given a clean instance when the denoiser $D_{\theta}$ performs well. 

Continuous-time Diffusion Models. A continuous-time diffusion model contains two components: (i) a diffusion process that adds random noises to the data gradually and finally researches a noise distribution, e.g., Gaussian distribution, and (2) a reverse process that removes the added noise to recover the original data distribution. The diffusion process can be defined by the stochastic differential equation: 

$$
d \mathbf {x} = h (\mathbf {x}, t) d t + g (t) d \mathbf {w}\tag{SDE}
$$

where $\mathbf{x}(0) \sim p$ (the original data distribution), $t \in [0, T]$ , $h(\mathbf{x}, t)$ is the drift coefficient and $g(t)$ is the diffusion coefficient, and $\mathbf{w}(t)$ is the standard Wiener process [1]. Here we took the convention used by VP-SDE in [52] where $h(\mathbf{x}; t) := -\frac{1}{2}\gamma(t)\mathbf{x}$ and $g(t) := \sqrt{\gamma(t)}$ where $\gamma(t)$ is positive and continuous over $[0, T]$ such that 

$$
\mathbf {x} (t) = \sqrt {\overline {{\alpha}} _ {t}} \mathbf {x} (0) + \sqrt {1 - \overline {{\alpha}} _ {t}} \pmb {\varepsilon}
$$

where $\overline{\alpha}_t = e^{-\int_0^t\gamma (s)ds}$ and $\pmb {\varepsilon}\sim \mathcal{N}(\mathbf{0},\pmb {I})$ . The reverse process can be defined by the stochastic differential equation: 

$$
d \hat {\mathbf {x}} = [ h (\hat {\mathbf {x}}, t) - g (t) ^ {2} \nabla_ {\hat {\mathbf {x}}} \log p _ {t} (\hat {\mathbf {x}}) ] d t + g (t) d \overline {{\mathbf {w}}}\tag{reverse-SDE}
$$

where $dt$ denotes the infinitesimal reverse time step, and $\overline{\mathbf{w}}(t)$ is the reverse-time standard Wiener process. We use $\{\mathbf{x}(t)\}_{t\in [0,T]}$ and $\{\hat{\mathbf{x}} (t)\}_{t\in [0,T]}$ to denote the diffusion process and reverse process respectively. [1] shows that if $p\in \mathcal{C}^2$ and $\mathbb{E}_{\mathbf{x}\sim p}[||\mathbf{x}||_2^2 ] < \infty$ , $\{\mathbf{x}(t)\}_{t\in [0,T]}$ and $\{\hat{\mathbf{x}} (t)\}_{t\in [0,T]}$ have the same distribution. 

Denoising Diffusion Probabilistic Models (DDPM) [23,34] which construct the discrete forward diffusion process, has been shown effective to generate high-quality data through learning the reverse of the forward diffusion process. In particular, given the number of the forward steps $T$ and image $x_0$ sampled from the original data distribution, the forward diffusion acts to gradually adds a small amount of Gaussian noise following a variance schedule $\{\beta_t\}_{t=1}^T$ , such that $q(\mathbf{x}_t|\mathbf{x}_{t-1}) = \mathcal{N}\left(\mathbf{x}_t; \sqrt{1 - \beta_t}\mathbf{x}_{t-1}, \beta_t\mathbf{I}\right)$ . Generally, $\beta_t$ is designed to increase with the time step $t$ and takes a value between 0 and 1; thus, the forward process will finally transform $x_0$ into an isotropic Gaussian noise. By leveraging the reparameterization trick, a property of this forward process is that 

$$
\mathbf {x} _ {t} = \sqrt {\bar {\alpha} _ {t}} \cdot x _ {0} + \sqrt {1 - \bar {\alpha} _ {t}} \cdot \boldsymbol {\varepsilon},\tag{2}
$$

where $\alpha_{t} := 1 - \beta_{t}, \bar{\alpha}_{t} := \prod_{i=1}^{s} \alpha_{s}$ and $\varepsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ , which indicates that we can sample the intermediate noisy $x_{t}$ at any timestep $t$ . Then, the diffusion model is trained to reverse the diffusion process and learn the posteriors with the Markov chain $p_{\theta}(\mathbf{x}_{t-1}|\mathbf{x}_t)$ , which is defined as $\mathcal{N}(\mathbf{x}_{t-1}; \mu_{\theta}(x_t, t), \Sigma_{\theta}(x_t, t))$ . Here, $\mu_{\theta}(x_t, t) := \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \varepsilon_{\theta}(x_t, t)\right)$ in which $\varepsilon_{\theta}$ is trained to predict the random noise $\varepsilon$ for $x_{t}$ , and $\Sigma_{\theta}(x_t, t)$ is defined as $\sigma_t^2 \mathbf{I}$ as in [23] while it can also be learned following [34]. As a result, starting from $x_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ , DDPM will generate an instance through the reverse sampling. 

An interesting observation from [10, 29] is that this reverse process can be perfectly used to denoise Gaussian-corrupted images; hence it can be applied to the denoised smoothing [44] and acted as $\mathcal{D}_{\theta}$ . Formally, given the corrupted instance $x_{rs} = x + \delta$ where $x$ is the clean instance and $\delta \sim \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ , we want to relate it to the noisy image $x_t$ sampled from the forward diffusion process with a specific timestep $t$ , then we can hopefully remove the Gaussian noise $\delta$ to get the original instance $x$ with the reverse process which starts at $x_{t}$ . To achieve this, notice that the intermediate sample from DDPM is shown in the form of $x_{t} = \sqrt{\bar{\alpha}_{t}} \cdot x + \sqrt{1 - \bar{\alpha}_{t}} \cdot \varepsilon$ where $\varepsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ ; thus, if we scale $x_{rs}$ with $\sqrt{\bar{\alpha}_{t}}$ and equate the variance between the scaled $x_{rs}$ and $x_{t}$ , we will obtain $\sigma^{2} = \frac{1 - \bar{\alpha}_{t}}{\bar{\alpha}_{t}}$ . The solution of the timestep $t^{*}$ for this equation is straightforward: notice that the $\hat{\alpha}_{t}$ decreases monotonically with t and $\hat{\alpha}_{0} = 1$ , and thus the value of $\frac{1 - \bar{\alpha}_{t}}{\bar{\alpha}_{t}}$ will increase monotonically with t. Finally, the equation can be simply solved via 1D root-finding as shown in Algorithm 1. As a result, we can simply start at $x_{t^{*}} = \sqrt{\bar{\alpha}_{t^{*}}} x_{rs}$ and perform the left reverse diffusion steps to recover the original x. In other words, we will recursively sample the previous intermediate image $\hat{x}_{t-1}$ based on the pre-defined Markov chain $p_{\theta} (\mathbf{x}_{t-1} | \mathbf{x}_{t})$ until we get $\hat{x}_{0}$ , which is exactly the purified image we want. However, the information of the x contained in $x_{rs}$ will be destroyed in each iterative reverse diffusion process owing to the addition of the Gaussian noise. In addition, Carlini et al. [10] propose to adopt one-shot denoising instead of running the full reverse diffusion process, where they first predict the likely $\varepsilon$ in $x_{t^{*}}$ with $\varepsilon_{\theta}$ , and then directly plug it into Equation (2) to obtain $\hat{x}_{0}$ , for which the corresponding pseudo-code is shown in Algorithm 2. 

## 4 DiffSmooth: Diffusion Based Adversarial Purification with Local Smoothing

In this section, we will first provide the motivation of our method, and then we analyze the diffusion-based adversarial purification in Section 4.2, which leverages reverse-SDE to generate reversed instances, and we prove that such reversed instances will stay in the bounded neighborhood of the original clean instance with high probability. In addition to the reversed instance, to further understand the reversed posterior distribution, we will show that the “one-shot” denoising of DDPM (Algorithm 2) will output the mean (approximation) of the conditional distribution generated by reverse-SDE, based on the adversarial sample input and a given time step. We show that such a mean instance will have the ground-truth label of the corresponding original instance if the points with the ground-truth label have a high enough density in the original distribution. 

Inspired by our theoretical analysis, we propose DiffSmooth in Section 4, consisting of diffusion-based adversarial purification and a simple yet effective local smoothing strategy. 

## 4.1 Motivation

As shown in Equation (1), the certified robustness largely depends on the consistency of predictions of N sampled points (larger $p_{A}$ will result in larger certified radius R). Intuitively, the “one-shot” reverse diffusion step in prior work DDS [10] helps to increase the prediction consistency by generating denoised samples near the original sample, for which we will provide the first formal theoretical analysis in Section 4.2. On the other hand, Xiao et al. [57] propose to repeat the reverse diffusion step multiple times and then take the majority vote of the predictions over these purified images as the final prediction. This leads to an approximation of consistent predictions for samples in the high-density region, thereby improving certified robustness. 

Nevertheless, as demonstrated in Section 5.3, the reverse diffusion step is actually the primary bottleneck for computation cost during certification. Thus, repeating the multi-shot reverse diffusion steps, as in [57], will significantly increase the computation cost and render it impractical. Thus, we aim to propose a simple yet effective local smoothing strategy by taking the majority vote of predictions on Gaussian smoothed samples given a smoothed model. This way, the computation cost for the reverse diffusion step is the same as DDS, while only extra computation cost for predictions is required, which is much lower. In the meantime, the consistency among the predictions will be improved since the distributions from which the Gaussian smoothed samples are drawn are sampled close. In addition, given that a smoothed model is more stable and therefore more robust than a standard model at the cost of sacrificing benign accuracy, the local smoothing also helps to improve the benign accuracy of smoothed models. 

Overall, DiffSmooth first performs the one-shot diffusion-based adversarial purification, and then multiple Gaussian noises are sampled to locally smooth the prediction for each purified sample. Such local smoothing will improve certified robustness for smoothed models and help to maintain or even improve benign accuracy since the smoothing Gaussian noises of the model and the locally smoothed samples are from similar distributions. 

## 4.2 Properties of Diffusion-Based Adversarial Purification

There are several works applying diffusion models to (adversarial) inputs by performing the diffusion and reverse processes on them, aiming to remove potential adversarial perturbations $[11, 35]$ . On the other hand, it is also possible to directly perform the reverse process to given inputs, and here we will analyze the properties and advantages of such reversed samples. In particular, we theoretically prove that the reverse process of the diffusion model generates reversed samples in the bounded neighborhood of the original clean samples with high probability. We will analyze directly based on the stochastic equations SDE and reverse-SDE, as other diffusion models such as DDPM $[23]$ and score-based diffusion models $[52]$ are approximations of the stochastic differential equations, and our results can also be extended to other models. Our main theorems are as follows. 

Theorem 1. Given a data distribution $p \in \mathcal{C}^2$ and $\mathbb{E}_{\mathbf{x} \sim p}[||\mathbf{x}||_2^2] < \infty$ . Let $p_t$ be the distribution of $\mathbf{x}(t)$ generated by SDE and suppose $\nabla_x \log p_t(x) \leq \frac{1}{2} C$ for some constant $C$ and $\forall t \in [0, T]$ . Let $\gamma(t)$ be the coefficient defined in SDE and $\overline{\alpha}_t = e^{-\int_0^t \gamma(s) ds}$ . Then given an adversarial sample $x_{rs} = x_0 + \delta$ with original instance $x_0$ and perturbation $\delta$ , solving reverse-

SDE starting at time $t^{*}$ and point $x_{t^{*}} = \sqrt{\bar{\alpha}_{t^{*}}} x_{rs}$ until time 0 will generate a reversed random variable $\hat{x}_{0}$ such that with a probability of at least $1 - \eta$ , we have 

$$
| | \hat {\mathbf {x}} _ {0} - x _ {0} | | \leq | | x _ {r s} - x _ {0} | | + \sqrt {e ^ {2 \tau (t ^ {*})} - 1} C _ {\eta} + \tau (t ^ {*}) C\tag{3}
$$

where $\tau(t):=\int_{0}^{t}\frac{1}{2}\gamma(s)ds, C_{\eta}:=\sqrt{d+2\sqrt{d\log\frac{1}{\eta}}+2\log\frac{1}{\eta}},$ and d is the dimension of $x_{0}$ . 

Proof. (sketch) Based on [35, Theorem 3.2], we can obtain that 

$$
| | \hat {\mathbf {x}} _ {0} - x _ {0} | | \leq | | \sqrt {\left(e ^ {\tau (t ^ {*})} - 1\right) \boldsymbol {\varepsilon} + x _ {r s} - x _ {0} | | + \tau (t ^ {*}) C}
$$

where $\pmb{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ . Since $||\pmb{\varepsilon}^2|| \sim \chi^2(n)$ , by the concentration inequality [6], we have 

$$
\operatorname * {P r} \left(| | \boldsymbol {\varepsilon} | | \geq \sqrt {d + 2 \sqrt {d \log \frac {1}{\eta}} + 2 \log \frac {1}{\eta}}\right) \leq \eta .
$$

Thus, with probability at least $1 - \eta$ , we have 

$$
\left| \left| \hat {\mathbf {x}} _ {0} - x _ {0} \right| \right| \leq \left| \left| x _ {r s} - x _ {0} \right| \right| + \sqrt {e ^ {2 \tau (t ^ {*})}} - 1 C _ {\eta} + \tau (t ^ {*}) C.
$$

For Theorem 1 and 2, please check Appendix A for complete proofs. 

Remark. Theorem 1 implies that as long as $x_{rs}$ is not far away from the corresponding original instance $x_0$ , $\overline{\alpha}_{t^*}$ is not very close to zero, and $\nabla_x \log p_t(x)$ is upper bounded by a reasonable value, the right-hand side of (3) will be small. This means that the reverse process of the diffusion model will generate a reversed sample in a small neighborhood of $x_0$ with high probability based on the scaled adversarial sample. Such examples are highly likely to have the same labels as $x_0$ . One should note that since the diffusion model is a generative model with mode coverage on the whole dataset, it could be possible that $\hat{\mathbf{x}}_0$ lies far away from $x_0$ . Theorem 1, developed based on a deep analysis of the stochastic differential equation reverse-SDE, ensures that this unwanted case rarely happens. Further, Theorem 1 provides a tighter upper bound than [35, Theorem 3.2] in that $C_\eta$ is only half of the corresponding constant, which is due to the removal of the diffusion process (the reverse process is directly applied to a given input). 

In practice, we cannot implement the continuous-time diffusion model directly, and DDPM $[23]$ was proposed as one efficient approximation to the reverse process reverse-SDE. In particular, DDPM learns a neural network $\varepsilon_{\theta}(\mathbf{x}_{t}, t)$ to predict the likely noise added to $x_{0}$ with the loss function: 

$$
\mathbb {E} _ {t, \mathbf {x} _ {0}, \boldsymbol {\varepsilon}} \left[ \frac {\beta_ {t} ^ {2}}{2 \sigma_ {t} ^ {2} \alpha_ {t} (1 - \bar {\alpha} _ {t})} \left\| \boldsymbol {\varepsilon} - \varepsilon_ {\theta} (\sqrt {\bar {\alpha} _ {t}} \mathbf {x} _ {0} + \sqrt {1 - \bar {\alpha} _ {t}} \boldsymbol {\varepsilon}, t) \right\| ^ {2} \right].
$$

where $t \in [0, T]$ , $x_{0} \sim p$ , and $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, I)$ . For fast sampling in DDPM, the “one-shot” denoising (algorithm 2) was frequently used [10, 23] where we have 

$$
\hat {x} _ {0} = \left(x _ {t} - \sqrt {1 - \bar {\alpha} _ {t}} \varepsilon_ {\theta} (x _ {t}, t)\right) / \sqrt {\bar {\alpha} _ {t}}.\tag{4}
$$

In the following theorem, we will show that given t and $x_{t}$ , the distance of $\hat{x}_{0}$ in (4) to the mean of a conditional distribution generated by the reverse process reverse-SDE starting at time t and point $x_{t}$ will be bounded by the loss at time t: 

$$
\begin{array}{c} \ell_ {t} (x _ {t}) := \mathbb {E} _ {\mathbf {x} _ {0}, \boldsymbol {\varepsilon}} \left[ \frac {\beta_ {t} ^ {2}}{2 \sigma_ {t} ^ {2} \alpha_ {t} (1 - \bar {\alpha} _ {t})} \| \boldsymbol {\varepsilon} - \varepsilon_ {\theta} (x _ {t}, t) \| ^ {2} \right. \\ \left| \sqrt {\bar {\alpha} _ {t}} \mathbf {x} _ {0} + \sqrt {1 - \bar {\alpha} _ {t}} \boldsymbol {\varepsilon} = x _ {t} \right] \end{array}
$$

where $\mathbf{x}_0\sim p$ and $\pmb {\varepsilon}\sim \mathcal{N}(\mathbf{0},\mathbf{I})$ 

Theorem 2. Given a data distribution $p \in \mathcal{C}^2$ and $\mathbb{E}_{\mathbf{x} \sim p}[||\mathbf{x}||_2^2] < \infty$ , given a time $t^*$ and point $x_{t^*} = \sqrt{\bar{\alpha}_{t^*}} x_{rs}$ , the one-shot denoising for DDPM (algorithm 2) will output an $\hat{x}_0$ such that 

$$
\| \hat {x} _ {0} - \mathbb {E} [ \hat {\mathbf {x}} _ {0} | \hat {\mathbf {x}} _ {t ^ {*}} = x _ {t ^ {*}} ] \| \leq \frac {2 \sigma_ {t ^ {*}} ^ {2} \alpha_ {t ^ {*}} (1 - \bar {\alpha} _ {t ^ {*}}) ^ {3 / 2}}{\beta_ {t ^ {*}} ^ {2} \sqrt {\bar {\alpha} _ {t ^ {*}}}} \cdot \ell_ {t ^ {*}} (x _ {t ^ {*}})\tag{5}
$$

where $\hat{\mathbf{x}}_0, \hat{\mathbf{x}}_t$ are random variables generated by reverse-SDE, $\mathbb{P}(\hat{\mathbf{x}}_0 = x|\hat{\mathbf{x}}_t = x_{t^*}) \propto p(x) \cdot \frac{1}{\sqrt{(2\pi\sigma_t^2)^n}} \exp\left(\frac{-||x - x_{t^*}||_2^2}{2\sigma_t^2}\right)$ and $\sigma_t^2 = \frac{1 - \alpha_t}{\alpha_t}$ is the variance of Gaussian noise added at time $t$ in the diffusion process. 

Proof. (sketch) Under the assumptions that $p \in \mathcal{C}^2$ and $\mathbb{E}_{\mathbf{x} \sim p}[||\mathbf{x}||_2^2] < \infty$ , the diffusion process by SDE and the reverse process by reverse-SDE follow the same distribution ideally. Therefore, $\mathbb{P}(\hat{\mathbf{x}}_0 = x|\hat{\mathbf{x}}_t = x_{t^*}) = \mathbb{P}(\mathbf{x}_0 = x|\mathbf{x}_t = x_{t^*}) \propto p(x) \cdot \frac{1}{\sqrt{(2\pi\sigma_t^2)^n}} \exp\left(\frac{-||x - x_{t^*}||_2^2}{2\sigma_t^2}\right)$ . Since $\sqrt{\bar{\alpha}_{t^*}}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_{t^*}}\boldsymbol{\varepsilon} = x_{t^*}$ implies $\sqrt{\bar{\alpha}_{t^*}}\hat{\mathbf{x}}_0 + \sqrt{1 - \bar{\alpha}_{t^*}}\boldsymbol{\varepsilon} = x_{t^*}$ where $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, I)$ , we have 

$$
\begin{array}{l} \ell_ {t ^ {*}} (x _ {t ^ {*}}) = \mathbb {E} _ {\mathbf {x} _ {0}, \boldsymbol {\epsilon}} \left[ \frac {\beta_ {t ^ {*}} ^ {2} \sqrt {\bar {\alpha} _ {t ^ {*}}}}{2 \sigma_ {t ^ {*}} ^ {2} \alpha_ {t ^ {*}} (1 - \bar {\alpha} _ {t ^ {*}}) ^ {3 / 2}} \| \hat {\mathbf {x}} _ {0} - \hat {x} _ {0} \| \bigg |   \mathbf {x} _ {t ^ {*}} = x _ {t ^ {*}} \right] \\ \geq \frac {\beta_ {t ^ {*}} ^ {2} \sqrt {\bar {\alpha} _ {t ^ {*}}}}{2 \sigma_ {t ^ {*}} ^ {2} \alpha_ {t ^ {*}} (1 - \bar {\alpha} _ {t ^ {*}}) ^ {3 / 2}} \cdot \| \hat {x} _ {0} - \mathbb {E} [ \hat {\mathbf {x}} _ {0} | \hat {\mathbf {x}} _ {t ^ {*}} = x _ {t ^ {*}} ] \|, \end{array}
$$

where the last inequality is by Jensen's inequality [7]. 

Remark. The right-hand side of (5) is the multiplication of a constant depending on $t^{*}$ and the loss $\ell_{t^{*}}(x_{t^{*}})$ at time $t^{*}$ . This implies that if we have smaller (zero) loss $\ell_{t^{*}}(x_{t^{*}})$ at time $t^{*}$ , $\hat{x}_{0}$ will approximate the mean of the conditional distribution $\mathbb{P}(\hat{\mathbf{x}}_{0}=x|\hat{\mathbf{x}}_{t}=x_{t^{*}})$ . In addition, this conditional distribution has a high density on points with high data density in the original distribution p and close to $x_{rs}$ . Such points tend to have the same ground-truth label as the original instance and can be recognized well by the classifiers trained on the data manifold. That means, as long as the original clean instance lies in a high enough data density region in the original distribution, the mean of the generated conditional distribution will have a similar property (i.e., prediction label) as such a clean instance. 

## 4.3 Certifying Smoothed Models with DiffS-mooth

Based on our theoretical analysis above, it is clear that the reversed samples are in the bounded neighborhood of the corresponding clean instance. Thus, given a robustly trained smoothed model, in order to further improve its certified robustness by improving its clean accuracy, we propose a simple yet effective local smoothing technique for the reversed samples based on diffusion models. In this section, we will describe in detail how DiffSmooth works. 

Algorithm 3 PURIFYCLASSIFIER( $x_{rs};\sigma',m$ ).  
Input: The input noisy sample $x_{rs}$ , the magnitude of the local smoothing noise $\sigma'$ , the number of sampled local smoothing noise $m$ .  
Output: The prediction for $x_{rs}$ .  
1: $t^{*},\bar{\alpha}_{t^{*}}\gets\text{COMPUTETIME} (2\sigma)$ 2: $\hat{x}\gets\left(\text{DENOISE} (\sqrt{\bar{\alpha}_{t^{*}}}(2x_{rs}-1),t^{*})+1\right)/2$ 3: $\hat{y}\gets0$ 4: for $i=1$ to $m$ do  
5: $\delta_{i}^{\prime}\sim\mathcal{N}\left(0,\sigma^{\prime 2}\mathbf{I}\right)$ 6: $\hat{y}\gets\hat{y}+\frac{1}{m}F(\hat{x}+\delta_{i}^{\prime})$ 7: end for  
8: return $\arg\max_{c\in\mathcal{Y}}\hat{y}$ 

Algorithm 4 SAMPLEUNDERNOISE(f,x,n,σ) [13].
Input: Base classifier f, clean input image x, the number of smoothing noise n, smoothing noise magnitude σ.
Output: A vector of class counts.
1: counts ← [0,0,...,0]
2: for i = 1 to n do
3: $x_{rs} \leftarrow x + \mathcal{N}(0, \sigma^{2}I)$ 4: $y \leftarrow f(x_{rs})$ 5: counts[y] += 1
6: end for
7: return counts 

First, for each given (adversarial) input x, we will add standard Gaussian smoothing noise to get a set of $x_{rs}$ for certification purposes following [10]. We then denoise each noisy input $x_{rs}$ with a diffusion model to get a purified sample $\hat{x}$ . We only run the reverse diffusion step once with the diffusion model and directly output the optimal estimate $\hat{x}$ for prediction accuracy and efficiency purposes. In specific, this one-shot reverse diffusion process is implemented to output $x_{0} = \frac{1}{\sqrt{\bar{\alpha}_{t}}} (x_{t} - \sqrt{1 - \bar{\alpha}_{t}} \varepsilon_{\theta}(x_{t}, t))$ given the input $x_{t}$ and timestep t as shown in Algorithm 2. Usually, the clean instance x is assumed to be in $[0, 1]^{d}$ following prior certification literature; however, the diffusion model expects the input in $[-1, 1]^{d}$ , and outputs denoised instance in $[-1, 1]^{d}$ . Thus, we start at $x_{t^{*}} = \sqrt{\bar{\alpha}_{t^{*}}} (2x_{rs} - 1)$ to perform the one-shot reverse step where $t^{*}$ is the solution to equation $(2\sigma)^{2} = \frac{1 - \bar{\alpha}_{t}}{\bar{\alpha}_{t}}$ . 

Second, we perform the local smoothing for each purified instance $\hat{x}$ ; in other words, the local smoothed prediction is provided as $\arg\max_{c\in\mathcal{Y}}\sum_{i=1}^{m}F(\mathrm{DENOISE}(x_{t^{*}})+\delta_{i}^{\prime})/m$ where $\delta_{i}^{\prime}\sim\mathcal{N}\left(x,\sigma^{\prime2}\mathbf{I}\right)$ with $\sigma^{\prime}\leq\sigma$ and m is the number of sampled local smoothing noise. As shown in Figure 1, the local smoothing noise magnitude $\sigma^{\prime}$ should be smaller than the smoothing noise level $\sigma$ ; in the meantime, it is also 

Algorithm 5 Certification Process for DiffSmooth.

Input: The magnitude of the smoothing noise $\sigma$ , the magnitude of the local smoothing noise $\sigma'$ , the number of sampled local smoothing noise $m$ , the number of the smoothing noise for selection $n_0$ , the number of the smoothing noise for estimation $n$ , the certification confidence $(1-\alpha)$ .

Output: Certified prediction and its robust radius.

1: $f \leftarrow \text{PURIFYCLASSIFIER}(\cdot; \sigma', m)$ .

2: counts0 $\leftarrow$ SAMPLEUNDERNOISE $(f, x, n_0, \sigma)$ 3: $\hat{c}_A \leftarrow$ top index in counts0

4: counts $\leftarrow$ SAMPLEUNDERNOISE $(f, x, n, \sigma)$ 5: $p_A \leftarrow$ LOWERCONFBOUND(counts[ $\hat{c}_A$ ], $n$ , $1-\alpha$ )

6: if $p_A > \frac{1}{2}$ then

7: return $\hat{c}_A$ and radius $\sigma \Phi^{-1}(p_A)$ 8: else

9: return ABSTAIN

10: end if

related to the robustness of smoothed models to different random noises. For instance, we find that to certify the simple Gaussian augmented model [13], we need to set $\sigma'$ to be close to the model smoothing level $\sigma$ . Nevertheless, to certify the advance smoothed model trained with SmoothAdv [43], setting $\sigma'$ to be around $1/2$ of the $\sigma$ achieves the best certification. Thus, the local smoothing noise level will also reflect the inherent robustness/stability of the smoothed models. 

Finally, we will take the majority vote based on these locally smoothed predictions and provide robustness certification for given smoothed models following standard randomized smoothing $[13]$ . 

During the experiment, the first two steps can be wrapped as a single base classifier $f(\cdot) = \text{PURIFYCLASSIFIER}(\cdot; \sigma', m)$ which is shown in Algorithm 3. The whole certification process for DiffSmooth is provided in Algorithm 5, where the function SAMPLEUNDERNOISE is shown in Algorithm 4 and the LOWERCONFBOUND(k, n, 1 - α) is a function which returns a one-sided (1 - α) lower confidence bound p for the Binomial parameter p given $k \sim \text{Binomial}(n, p)$ . 

## 5 Experiments

In this section, we present the evaluation results for our method DiffSmooth. We first show the effectiveness of DiffSmooth compared with the existing baselines. Then we conduct a set of ablation studies to evaluate the influence of different factors, including (1) the importance of local smoothing and diffusion model purification process, (2) the influence of the magnitude of local smoothing noise, and (3) the influence of the number of noise sampled during local smoothing. Concretely, we show that: (i) DiffSmooth consistently outperforms all the other baselines under any $\ell_{2}$ radius in terms of the certified robustness, and the performance can be further improved with a better model (e.g., ViT models); (ii) the significant performance improvement of our method DiffSmooth is attributed to the combination of the diffusion model based purification and local smoothing, which verifies the rationale of our method design. We show that without local smoothing or diffusion-based purification, the certified robustness will drop significantly; iii) using a small magnitude of the local smoothing noise will benefit the certification under small $\ell_{2}$ radii, while noises with large magnitude provide higher certified accuracy under large radii; iv) the certified accuracy will also be consistently improved with the increase of the number of sampled local smoothing noise; v) even with a similar computation cost required by DDS, our method still outperforms DDS. The detailed experimental settings and results are shown below. 


Table 1: Certified accuracy of ResNet-110 on CIFAR-10 under different $\ell_{2}$ radii. The smoothed model used for our method DiffSmooth is indicated inside the brackets, e.g., DiffSmooth(Gaussian) indicates the base smoothed model is trained with Gaussian.


<table><tr><td rowspan="2"><eq>Method^1</eq></td><td rowspan="2">Extra data</td><td colspan="10">Certified Accuracy (%) under <eq>\ell_2</eq> Radius r</td></tr><tr><td>0.00</td><td>0.25</td><td>0.50</td><td>0.75</td><td>1.00</td><td>1.25</td><td>1.50</td><td>1.75</td><td>2.00</td><td>2.25</td></tr><tr><td>Gaussian [13]</td><td>×</td><td>75.0</td><td>60.0</td><td>42.8</td><td>32.0</td><td>23.0</td><td>17.4</td><td>14.0</td><td>11.8</td><td>9.8</td><td>7.6</td></tr><tr><td>SmoothAdv [43]</td><td>×</td><td>73.6</td><td>66.8</td><td>57.2</td><td>47.2</td><td>37.6</td><td>32.8</td><td>28.8</td><td>23.6</td><td>19.4</td><td>16.8</td></tr><tr><td>SmoothAdv [43]</td><td>√</td><td>80.8</td><td>71.4</td><td>63.2</td><td>52.6</td><td>39.4</td><td>32.2</td><td>26.2</td><td>22.2</td><td>20.2</td><td>18.4</td></tr><tr><td>MACER [59]</td><td>×</td><td>81.0</td><td>71.0</td><td>59.0</td><td>47.0</td><td>38.8</td><td>33.0</td><td>29.0</td><td>23.0</td><td>19.0</td><td>17.0</td></tr><tr><td>Consistency [26]</td><td>×</td><td>77.8</td><td>68.8</td><td>58.1</td><td>48.5</td><td>37.8</td><td>33.9</td><td>29.9</td><td>25.2</td><td>19.5</td><td>17.3</td></tr><tr><td>SmoothMix [25]</td><td>×</td><td>77.1</td><td>67.9</td><td>57.9</td><td>47.7</td><td>37.2</td><td>31.7</td><td>25.7</td><td>20.2</td><td>17.2</td><td>14.7</td></tr><tr><td>Boosting [24]</td><td>×</td><td>83.4</td><td>70.6</td><td>60.4</td><td>52.4</td><td>38.8</td><td>34.4</td><td>30.4</td><td>25.0</td><td>19.8</td><td>16.6</td></tr><tr><td>DDS(Standard) [10]<eq>^2</eq></td><td>×</td><td>79.0</td><td>62.0</td><td>45.8</td><td>32.6</td><td>25.0</td><td>17.6</td><td>11.0</td><td>6.2</td><td>4.2</td><td>2.2</td></tr><tr><td>DDS(Smoothed) [10]<eq>^3</eq></td><td>√</td><td>79.8</td><td>69.9</td><td>55.0</td><td>47.6</td><td>37.4</td><td>32.4</td><td>28.6</td><td>24.8</td><td>15.4</td><td>13.6</td></tr><tr><td>DiffSmooth(Gaussian)</td><td>×</td><td>78.2</td><td>67.2</td><td>59.2</td><td>47.0</td><td>37.4</td><td>31.0</td><td>25.0</td><td>19.0</td><td>16.4</td><td>14.2</td></tr><tr><td>DiffSmooth(SmoothAdv)</td><td>×</td><td>82.8</td><td>72.0</td><td>62.8</td><td>51.2</td><td>41.2</td><td>36.2</td><td>32.0</td><td>27.0</td><td>22.0</td><td>19.0</td></tr><tr><td>DiffSmooth(SmoothAdv)</td><td>√</td><td>85.4</td><td>76.2</td><td>65.6</td><td>57.0</td><td>43.6</td><td>37.2</td><td>31.4</td><td>25.2</td><td>21.6</td><td>20.0</td></tr></table>


$^{1}$ We report the performance for Gaussian and SmoothAdv based on pretrained models. 



$^{2}$ We reimplement and report the results of DDS [17] on ResNet-110. 



$^{3}$ We use the same smoothed models as tested on DiffSmooth (i.e., Gaussian and SmoothAdv) for DDS and report the best results. 


## 5.1 Experimental Setup.

Dataset and Base Classifiers. We conduct the experimental evaluation of our method on datasets CIFAR-10 [27] and ImageNet [15]. Following the common setting [13], we use ResNet-110 as the base classifier on CIFAR-10 and use ResNet-50 [22] on ImageNet. To further demonstrate the effectiveness of our method, we also conduct the experiments with a BEiT large model [4] on ImageNet following [10]. Specifically, we only finetune the BEiT large model under Gaussian augmentation with $\sigma \in \{0.25, 0.50, 1.00\}$ using ImageNet-1K based on the self-supervised pretrained model (with intermediate finetuned on ImageNet-22K). For other smoothed models, including ResNet-110 and ResNet-50, we directly use the pretrained ones from [13,43]. The BEiT large model is fine-tuned with 30 epochs, and the resolution for both the training and prediction is $224 \times 224$ instead of $512 \times 512$ which is used in [10]; other training hyperparameters of the BEiT are set the same as the finetuning on standard classi fier $^{1}$ and the detailed settings are shown in Appendix B.3. 

Diffusion Models. We use the unconditional improved diffusion model $^{2}$ from [34], which is trained under $L_{hybrid}$ objective, to denoise images from CIFAR-10; and use the unconditional $256 \times 256$ guided diffusion model $^{3}$ from [16] to denoise images from ImageNet. 

Baselines. We consider eight state-of-the-art $\ell_{2}$ certifiably robust models as baselines: (1) Gaussian smoothing [13], which trains a standard model with Gaussian augmentation for training data; (2) SmoothAdv [43], which introduces adversarial training into the Gaussian augmented training, and it also provides the semi-supervised trained model with extra unlabelled data used in [12]; (3) MACER [59], which tries to maximize the certified radius directly instead of applying an attack-free algorithm: (4) Consistency [26], which adds a consistency regularization term into the training loss; (5) SmoothMix [25], which combines mixup [61] with adversarial training to boost the certified robustness; (6) Boosting [24], which adopts variance-reduced ensemble model to generate more consistent prediction; (7) Diffusion Denoised Smoothing (DDS(Standard)) [10], which leverages diffusion models to remove the added Gaussian smoothing noise and then applies off-the-shelf standard classifiers to predict the purified instances; and (8) DDS(Smoothed), which replaces the standard classifier in DDS(standard) with smoothed classifiers including Gaussian augmented classifier [13] and SmoothAdv [43] respectively, and then selects the maximal certified accuracy among these two. 


Table 2: Certified accuracy on ImageNet under different $\ell_{2}$ radii. The smoothed model used for our method DiffSmooth is indicated inside the brackets, e.g., DiffSmooth(Gaussian) indicates the base smoothed model is trained with Gaussian.


<table><tr><td rowspan="2">Architecture</td><td rowspan="2"><eq>Method^1</eq></td><td colspan="7">Certified Accuracy (%) under <eq>l_2</eq> Radius r</td></tr><tr><td>0.00</td><td>0.50</td><td>1.00</td><td>1.50</td><td>2.00</td><td>2.50</td><td>3.00</td></tr><tr><td rowspan="10">ResNet-50</td><td>Gaussian [13]</td><td>66.4</td><td>48.6</td><td>37.0</td><td>25.4</td><td>18.4</td><td>13.8</td><td>10.4</td></tr><tr><td>SmoothAdv [43]</td><td>66.6</td><td>52.6</td><td>42.2</td><td>34.6</td><td>25.2</td><td>21.4</td><td>18.8</td></tr><tr><td>MACER [59]</td><td>68.0</td><td>57.0</td><td>43.0</td><td>37.0</td><td>27.0</td><td>25.0</td><td>20.0</td></tr><tr><td>Consistency [26]</td><td>57.0</td><td>50.0</td><td>44.0</td><td>34.0</td><td>24.0</td><td>21.0</td><td>17.0</td></tr><tr><td>SmoothMix [25]</td><td>55.0</td><td>50.0</td><td>43.0</td><td>38.0</td><td>26.0</td><td>24.0</td><td>20.0</td></tr><tr><td>Boosting [24]<eq>^2</eq></td><td>68.0</td><td>57.0</td><td>44.6</td><td>38.4</td><td>28.6</td><td>24.6</td><td>21.2</td></tr><tr><td>DDS(Standard) [10]<eq>^3</eq></td><td>67.4</td><td>49.0</td><td>33.0</td><td>22.2</td><td>17.4</td><td>12.8</td><td>8.0</td></tr><tr><td>DDS(Smoothed) [10]<eq>^4</eq></td><td>48.0</td><td>40.6</td><td>29.6</td><td>23.8</td><td>18.6</td><td>16.0</td><td>13.4</td></tr><tr><td>DiffSmooth(Gaussian)</td><td>66.2</td><td>57.8</td><td>44.2</td><td>36.8</td><td>28.6</td><td>25.0</td><td>19.8</td></tr><tr><td>DiffSmooth(SmoothAdv)</td><td>66.2</td><td>59.2</td><td>48.2</td><td>39.6</td><td>31.0</td><td>25.4</td><td>22.4</td></tr><tr><td rowspan="4"><eq>BEiT^6</eq></td><td>Gaussian [13]</td><td>82.0</td><td>70.2</td><td>51.8</td><td>38.4</td><td>32.0</td><td>23.0</td><td>17.0</td></tr><tr><td>DDS(Standard) [10]</td><td>82.8</td><td>71.1</td><td>54.3</td><td>38.1</td><td>29.5</td><td>-</td><td>13.1</td></tr><tr><td>DDS(Smoothed) [10]</td><td>76.2</td><td>60.2</td><td>43.8</td><td>31.8</td><td>22.0</td><td>17.8</td><td>12.2</td></tr><tr><td>DiffSmooth(Gaussian)</td><td>83.8</td><td>77.2</td><td>63.2</td><td>53.0</td><td>37.6</td><td>31.4</td><td>24.8</td></tr></table>


$^{1}$ We report the results for Gaussian and SmoothAdv based on pretrained models with the same number of smoothing noise for evaluating DiffSmooth $(N = 10,000)$ for a fair comparison. 



$^{2}$ Boosting is an ensemble method with the base models trained under Gaussian, SmoothAdv, Consistency and MACER. 



$^{3}$ The authors use a pretrained BEiT large model $[4]$ in the original paper, and we reimplement DDS on ResNet-50 here and report the results. 



$^{4}$ We use the same smoothed models (i.e., Gaussian and SmoothAdv) used in DiffSmooth for DDS and report the best results. 



Table 3: Certified accuracy of Gaussian with $\sigma = 0.50$ under different magnitudes of local smoothing noise without the diffusion-based purification process. The base classifier is trained under noise level 0.50, and the number of local smoothing noise $m$ is 21. When $\sigma'$ is set to “-”, it represents the standard randomized smoothing setting, indicating that local smoothing is required only when diffusion-based purification is performed.


<table><tr><td rowspan="2">Dataset</td><td rowspan="2"><eq>\sigma&#x27;</eq></td><td rowspan="2">ACR</td><td colspan="8">Certified Accuracy under <eq>\ell_2</eq> Radius r</td></tr><tr><td>0.00</td><td>0.25</td><td>0.50</td><td>0.75</td><td>1.00</td><td>1.25</td><td>1.50</td><td>1.75</td></tr><tr><td rowspan="4">CIFAR-10</td><td>-</td><td>0.534</td><td>65.0</td><td>54.4</td><td>41.4</td><td>32.0</td><td>23.0</td><td>15.2</td><td>9.4</td><td>5.4</td></tr><tr><td>0.12</td><td>0.538</td><td>65.0</td><td>54.2</td><td>42.8</td><td>33.0</td><td>23.4</td><td>15.6</td><td>10.0</td><td>5.0</td></tr><tr><td>0.25</td><td>0.537</td><td>64.2</td><td>54.2</td><td>41.0</td><td>33.2</td><td>24.2</td><td>16.8</td><td>10.4</td><td>6.2</td></tr><tr><td>0.50</td><td>0.433</td><td>44.8</td><td>39.0</td><td>33.8</td><td>26.0</td><td>20.4</td><td>15.0</td><td>11.6</td><td>6.0</td></tr><tr><td rowspan="3">ImageNet</td><td>-</td><td>0.640</td><td>56.8</td><td>51.2</td><td>45.2</td><td>41.8</td><td>37.0</td><td>31.4</td><td>24.6</td><td>0.0</td></tr><tr><td>0.25</td><td>0.333</td><td>32.0</td><td>27.4</td><td>23.8</td><td>21.6</td><td>18.6</td><td>15.0</td><td>11.8</td><td>0.0</td></tr><tr><td>0.50</td><td>0.021</td><td>2.2</td><td>1.8</td><td>1.6</td><td>1.4</td><td>1.2</td><td>0.8</td><td>0.8</td><td>0.0</td></tr></table>

Certification Details. For both CIFAR-10 and ImageNet, we certify a subset of 500 samples from their test set with confidence 99.9%. Besides, each data point is certified with N = 100,000 samples of smoothing noise on CIFAR-10 following prior work [13], and we use N = 10,000 on ImageNet following [10], the $\sigma$ is selected in $\{0.25, 0.50, 1.00\}$ for all models. For each $\sigma$ , we try different $\sigma' \leq \sigma$ to explore the influence of the magnitude of local smoothing noise. The details are in the Appendix B.2. 

We evaluate our method on the smoothed model trained with two different methods, Gaussian and SmoothAdv, denoted DiffSmooth(Gaussian) and DiffSmooth(SmoothAdv), respectively. In specific, for the experiments on CIFAR-10 with ResNet-110 and the experiments on ImageNet with 

ResNet-50, we directly use the pretrained smoothed models from Gaussian $[13]^{4}$ and SmoothAdv $[43]^{5}$ , and the detailed information of the selected pretrained models are deferred to Appendix B.1. For the experiments on ImageNet with BEiT large model, we finetuned the BEiT large model that is pretrained on ImageNet-22K with the method Gaussian. 

Note that our method does not need to be further finetuned on these purified images. All the smoothed models are trained with the clean images x, while the prediction during the certification is conducted on the purified images $\hat{x}$ . Nevertheless, as shown in Figure 2, the purified images are usually blurrier and less fine-grained than the clean images, and thus the classification accuracy on the purified images will drop a bit when compared to the clean accuracy. So $[10]$ propose to further finetune the pretrained smoothed models with the purified images. However, such finetuning is quite expensive for ImageNet due to the high cost of the purification. As a compromise, we find that using the local smoothing noise with a magnitude slightly larger than the nominal magnitude can effectively offset the influence of such a distribution shift. Empirically, on CIFAR-10, we in fact, add the local smoothing noise with the magnitude of $(\sigma' + 0.03)$ under all smoothing level $\sigma$ ; and we add the local smoothing noise with magnitude $(\sigma' + 0.01)$ when $\sigma = 0.25$ while adding local smoothing noise with magnitude $(\sigma' + 0.02)$ for other $\sigma$ on ImageNet. For reference, we also provide the experiment results without this strategy in Appendix C. 


Table 4: Certified accuracy of DiffSmooth on CIFAR-10 under different $\ell_2$ radii for smoothed models with noise level $\sigma$ and local smoothing with noise level $\sigma'$ . We defer the full certification results w/o diffusion-based purification or local smoothing for smoothed models to ?? for comparison. The number of used local smoothing noise $m$ is 21, and ACR denotes the average certified radius.


<table><tr><td rowspan="2">Methods</td><td rowspan="2">σ</td><td rowspan="2">σ&#x27;</td><td rowspan="2">ACR</td><td colspan="10">Certified Accuracy (%) under <eq>\ell_2</eq> Radius r</td></tr><tr><td>0.00</td><td>0.25</td><td>0.50</td><td>0.75</td><td>1.00</td><td>1.25</td><td>1.50</td><td>1.75</td><td>2.00</td><td>2.25</td></tr><tr><td rowspan="9">DiffSmooth(Gaussian)</td><td rowspan="2">0.25</td><td>0.12</td><td>0.543</td><td>78.2</td><td>67.0</td><td>58.0</td><td>44.8</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td>0.25</td><td>0.556</td><td>76.4</td><td>67.2</td><td>59.2</td><td>47.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="3">0.50</td><td>0.12</td><td>0.703</td><td>70.4</td><td>61.2</td><td>52.4</td><td>41.6</td><td>33.0</td><td>25.4</td><td>19.4</td><td>12.2</td><td>0.0</td><td>0.0</td></tr><tr><td>0.25</td><td>0.745</td><td>69.6</td><td>62.8</td><td>55.6</td><td>45.2</td><td>36.4</td><td>28.2</td><td>21.6</td><td>14.6</td><td>0.0</td><td>0.0</td></tr><tr><td>0.50</td><td>0.760</td><td>67.4</td><td>61.6</td><td>53.4</td><td>43.6</td><td>37.4</td><td>31.0</td><td>25.0</td><td>18.2</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="4">1.00</td><td>0.12</td><td>0.581</td><td>51.0</td><td>43.4</td><td>36.2</td><td>31.8</td><td>25.4</td><td>19.6</td><td>14.6</td><td>11.4</td><td>7.6</td><td>6.0</td></tr><tr><td>0.25</td><td>0.638</td><td>54.0</td><td>46.2</td><td>39.6</td><td>33.2</td><td>26.6</td><td>21.8</td><td>17.4</td><td>12.6</td><td>9.6</td><td>7.6</td></tr><tr><td>0.50</td><td>0.699</td><td>53.0</td><td>46.0</td><td>40.2</td><td>34.8</td><td>29.8</td><td>23.8</td><td>20.2</td><td>15.6</td><td>12.4</td><td>10.2</td></tr><tr><td>1.00</td><td>0.784</td><td>47.8</td><td>44.6</td><td>39.6</td><td>35.8</td><td>31.4</td><td>27.0</td><td>23.4</td><td>19.0</td><td>16.4</td><td>14.2</td></tr><tr><td rowspan="9">DiffSmooth(SmoothAdv)</td><td rowspan="2">0.25</td><td>0.12</td><td>0.593</td><td>82.8</td><td>72.0</td><td>62.8</td><td>49.4</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td>0.25</td><td>0.572</td><td>73.4</td><td>66.2</td><td>59.6</td><td>51.2</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="3">0.50</td><td>0.12</td><td>0.733</td><td>74.2</td><td>64.4</td><td>54.0</td><td>45.0</td><td>33.8</td><td>28.0</td><td>18.4</td><td>13.4</td><td>0.0</td><td>0.0</td></tr><tr><td>0.25</td><td>0.799</td><td>68.6</td><td>61.0</td><td>55.4</td><td>48.2</td><td>41.2</td><td>34.8</td><td>26.8</td><td>18.6</td><td>0.0</td><td>0.0</td></tr><tr><td>0.50</td><td>0.726</td><td>49.8</td><td>47.2</td><td>43.4</td><td>40.4</td><td>38.2</td><td>36.2</td><td>32.0</td><td>27.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="4">1.00</td><td>0.12</td><td>0.584</td><td>52.0</td><td>45.6</td><td>37.6</td><td>30.4</td><td>25.2</td><td>18.8</td><td>13.6</td><td>10.2</td><td>7.6</td><td>6.0</td></tr><tr><td>0.25</td><td>0.724</td><td>52.6</td><td>47.2</td><td>40.6</td><td>36.6</td><td>31.4</td><td>26.4</td><td>21.4</td><td>15.8</td><td>12.2</td><td>10.4</td></tr><tr><td>0.50</td><td>0.880</td><td>45.0</td><td>42.4</td><td>39.6</td><td>37.4</td><td>34.4</td><td>30.2</td><td>26.8</td><td>23.2</td><td>19.6</td><td>17.8</td></tr><tr><td>1.00</td><td>0.910</td><td>44.4</td><td>41.8</td><td>39.0</td><td>36.0</td><td>33.8</td><td>31.0</td><td>28.0</td><td>25.6</td><td>22.0</td><td>19.0</td></tr><tr><td rowspan="9">DiffSmooth(SmoothAdv w/extra data)</td><td rowspan="2">0.25</td><td>0.12</td><td>0.624</td><td>85.4</td><td>76.2</td><td>65.6</td><td>52.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td>0.25</td><td>0.622</td><td>79.2</td><td>72.8</td><td>65.4</td><td>57.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="3">0.50</td><td>0.12</td><td>0.771</td><td>74.8</td><td>64.8</td><td>57.0</td><td>47.8</td><td>36.4</td><td>29.6</td><td>21.8</td><td>14.2</td><td>0.0</td><td>0.0</td></tr><tr><td>0.25</td><td>0.830</td><td>72.2</td><td>65.0</td><td>58.8</td><td>50.4</td><td>43.6</td><td>33.6</td><td>26.2</td><td>18.2</td><td>0.0</td><td>0.0</td></tr><tr><td>0.50</td><td>0.794</td><td>60.8</td><td>56.0</td><td>49.6</td><td>45.6</td><td>41.4</td><td>37.2</td><td>31.4</td><td>25.2</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="4">1.00</td><td>0.12</td><td>0.623</td><td>53.8</td><td>46.6</td><td>39.0</td><td>33.0</td><td>26.2</td><td>21.4</td><td>16.4</td><td>10.8</td><td>8.2</td><td>6.4</td></tr><tr><td>0.25</td><td>0.709</td><td>54.0</td><td>48.2</td><td>43.6</td><td>37.0</td><td>30.0</td><td>24.6</td><td>20.4</td><td>15.0</td><td>11.4</td><td>8.2</td></tr><tr><td>0.50</td><td>0.827</td><td>49.6</td><td>46.0</td><td>42.6</td><td>39.2</td><td>33.8</td><td>30.0</td><td>25.6</td><td>20.6</td><td>16.8</td><td>14.2</td></tr><tr><td>1.00</td><td>0.914</td><td>43.0</td><td>41.2</td><td>38.6</td><td>35.2</td><td>32.0</td><td>30.6</td><td>27.2</td><td>24.0</td><td>21.6</td><td>20.0</td></tr></table>

Evaluation Metrics. We report the certified accuracy under different $\ell_{2}$ radius r following the standard certification setting [13]. In addition, we report the average certified radius (ACR) of 500 certified images following [59]. 

## 5.2 Main Results

We compare DiffSmooth with existing baselines on different model architectures and $\sigma$ . The results on CIFAR-10 and ImageNet are shown in Table 1 and Table 2, respectively. As we can see, our method DiffSmooth on smoothed models (i.e., DiffSmooth(Gaussian) and DiffSmooth(SmoothAdv)) consistently outperforms all other baselines on both CIFAR-10 and ImageNet. In specific, on pretrained Gaussian model (DiffSmooth(Gaussian)) with CIFAR-10 data, DiffSmooth improves the certified accuracy largely from 42.8% to 59.2% under $\ell_{2}$ radius 0.50, and from 23.0% to 37.4% under larger $\ell_{2}$ radius 1.00. On the pretrained SmoothAdv model (DiffSmooth(SmoothAdv)), DiffSmooth improves the certified accuracy compared to DiffSmooth(Gaussian), achieving state-of-the-art certified robustness. On ImageNet with ResNet-50, under $\ell_{2}$ radius 1.5, the certified accuracy of DiffSmooth can be improved from 25.4% to 36.8% on the pretrained Gaussian model (i.e., DiffSmooth(Gaussian)), and from 34.6% to 39.6% on the SmoothAdv model (i.e., DiffSmooth(SmoothAdv)). The performance is further improved on the Gaussian smoothed BEiT large model, and the certified accuracy is improved 


Table 5: Certified accuracy of DiffSmooth on ImageNet under different $\ell_{2}$ radii for smoothed models with noise level $\sigma$ and local smoothing with noise level $\sigma'$ . We defer the full certification results w/o diffusion-based purification or local smoothing for smoothed models to ?? for comparison. The number of used local smoothing noise m is 21, and ACR denotes the average certified radius.


<table><tr><td rowspan="2">Architecture</td><td rowspan="2">Methods</td><td rowspan="2">σ</td><td rowspan="2"><eq>\sigma&#x27;</eq></td><td rowspan="2">ACR</td><td colspan="7">Certified Accuracy (%) under <eq>\ell_2</eq> Radius r</td></tr><tr><td>0.00</td><td>0.50</td><td>1.00</td><td>1.50</td><td>2.00</td><td>2.50</td><td>3.00</td></tr><tr><td rowspan="12">ResNet-50</td><td rowspan="6">DiffSmooth (Gaussian)</td><td>0.25</td><td>0.25</td><td>0.467</td><td>66.2</td><td>57.8</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="2">0.50</td><td>0.25</td><td>0.710</td><td>57.2</td><td>50.4</td><td>41.4</td><td>31.4</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td>0.50</td><td>0.741</td><td>55.8</td><td>50.8</td><td>44.2</td><td>36.8</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="3">1.00</td><td>0.25</td><td>0.809</td><td>43.4</td><td>38.4</td><td>31.8</td><td>24.6</td><td>19.8</td><td>16.6</td><td>12.4</td></tr><tr><td>0.50</td><td>1.008</td><td>48.4</td><td>42.4</td><td>36.2</td><td>31.6</td><td>27.2</td><td>24.0</td><td>18.4</td></tr><tr><td>1.00</td><td>1.013</td><td>43.6</td><td>40.4</td><td>37.0</td><td>32.8</td><td>28.6</td><td>25.0</td><td>19.8</td></tr><tr><td rowspan="6">DiffSmooth (SmoothAdv)</td><td>0.25</td><td>0.25</td><td>0.478</td><td>66.2</td><td>59.2</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="2">0.50</td><td>0.25</td><td>0.792</td><td>59.0</td><td>53.4</td><td>48.2</td><td>39.6</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td>0.50</td><td>0.741</td><td>54.0</td><td>49.6</td><td>44.2</td><td>38.2</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="3">1.00</td><td>0.25</td><td>1.000</td><td>48.4</td><td>43.0</td><td>36.0</td><td>31.8</td><td>27.6</td><td>23.2</td><td>16.0</td></tr><tr><td>0.50</td><td>1.087</td><td>47.6</td><td>43.8</td><td>39.8</td><td>35.0</td><td>31.0</td><td>25.4</td><td>22.4</td></tr><tr><td>1.00</td><td>0.937</td><td>37.8</td><td>34.8</td><td>32.8</td><td>30.4</td><td>27.0</td><td>23.8</td><td>21.0</td></tr><tr><td rowspan="9">BEiT</td><td rowspan="9">DiffSmooth (Gaussian)</td><td rowspan="2">0.25</td><td>0.12</td><td>0.623</td><td>83.8</td><td>77.2</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td>0.25</td><td>0.618</td><td>82.0</td><td>76.6</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="3">0.50</td><td>0.12</td><td>1.044</td><td>79.2</td><td>72.6</td><td>61.8</td><td>50.2</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td>0.25</td><td>1.061</td><td>79.2</td><td>71.8</td><td>63.2</td><td>52.8</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td>0.50</td><td>1.023</td><td>73.4</td><td>67.6</td><td>62.0</td><td>53.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="4">1.00</td><td>0.12</td><td>1.216</td><td>62.2</td><td>55.0</td><td>47.8</td><td>38.2</td><td>32.4</td><td>24.2</td><td>18.6</td></tr><tr><td>0.25</td><td>1.282</td><td>62.0</td><td>57.4</td><td>49.0</td><td>40.6</td><td>34.0</td><td>27.6</td><td>20.0</td></tr><tr><td>0.50</td><td>1.333</td><td>61.4</td><td>55.8</td><td>49.2</td><td>43.0</td><td>37.6</td><td>31.4</td><td>22.6</td></tr><tr><td>1.00</td><td>1.214</td><td>50.8</td><td>47.4</td><td>43.2</td><td>38.8</td><td>35.4</td><td>31.0</td><td>24.8</td></tr></table>


from 70.2% to 77.2% under $\ell_{2}$ radius 0.50 and from 36.0% to 53.0% under radius 1.5. 


Note that the only difference between DiffSmooth(SmoothAdv) and DDS(Smoothed) is the local smoothing design (DDS(Smoothed) reports the best results of DDS on smoothed models Gaussian and SmoothAdv). When we compare the results of DiffSmooth(SmoothAdv) with DDS(Smooth), we find that the certified accuracy drops from 65.6% (DiffSmooth(SmoothAdv)) to 55.0% (DDS(Smoothed))) on CIFAR-10, and drop from 48.2% (DiffSmooth(SmoothAdv)) to 29.6% (DDS(Smoothed)) on ImageNet under $\ell_{2}$ radius 1.0. Thus, it verifies the importance of local smoothing design in DiffSmooth. 

## 5.3 Ablation studies

Local smoothing w/o diffusion models. To verify the importance of our methodology design (i.e., diffusion model + local smoothing + smoothed classifier), we remove the diffusion model from our system design by directly applying local smoothing noise $\delta'$ on Gaussian [13] (i.e., local smoothing + smoothed classifier). The results are shown in Table 3. We find that local smoothing can not help to improve the certified accuracy of [13], and the performance even degrades with large $\sigma'$ . The reason is that $\|(\boldsymbol{x}+\delta)-\boldsymbol{x}\|\gg\|\hat{\boldsymbol{x}}-\boldsymbol{x}\|$ , then with further local smoothing, the image will only be corrupted more, and thus the classification performance will 


drop naturally. This result further verifies the rationale of our methodology design. 


Magnitude of the local smoothing noise. To study the influence of the magnitude of local smoothing noise, we conduct experiments among different $\sigma^{\prime}\in\{0.12,0.25,0.50\}$ . The full results of our method on CIFAR-10 and ImageNet are shown in Table 4 and Table 5, respectively. We can observe that by carefully selecting the $\sigma^{\prime}$ , the performance will be further improved. In addition, we find that to certify a small radius, smaller $\sigma^{\prime}$ is preferred; however, for certifying a large radius, the choice of $\sigma^{\prime}$ depends on the model resilience to random noise, i.e., for Gaussian smoothed models, $\sigma^{\prime}$ needs to be close to $\sigma$ while for SmoothAdv $\sigma^{\prime}$ can be chosen to be around $\sigma/2$ . 

Number of noise samples for local smoothing. To evaluate the influence of the number of noise samples m for local smoothing, we evaluate the certified robustness with $m \in 1, 3, 5, 11, 21$ . The certified accuracy under different numbers of smoothing noise samples is shown in Figure 3. We observe that the certified accuracy will increase monotonically with the number of smoothing noise samples. In practice, only using five samples (m = 5) is enough to achieve non-trivial robustness certification. 

Computation cost. Additionally, we calculate the time efficiency for certifying one image with different m on one 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/888dcee6-88a2-4134-9dc8-7c3123c3e5cc/432d65f187a05080de0e69d663bbd53e79c02df49108448012b8e477fb43bc59.jpg)



Figure 2: Purified images under different magnitudes of Gaussian smoothing noises. Original clean images are shown in the first column. It shows that with higher smoothing noise, the purified image is more blurred.


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/888dcee6-88a2-4134-9dc8-7c3123c3e5cc/0dabae86bf73707974e3b9cc4e12fccb88dffcf075ad398f568b8df6c0790cdb.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/888dcee6-88a2-4134-9dc8-7c3123c3e5cc/ea11b48346e655ee9b28c577cd861dbe1b4c3cc06b192dbe06646ae81d6dcb05.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/888dcee6-88a2-4134-9dc8-7c3123c3e5cc/57228efd21ddc97d04ea9aaff654ea95325b960cd568c3fda18547b17ddb8cfd.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/888dcee6-88a2-4134-9dc8-7c3123c3e5cc/43557c44642dbc029d9fd90624fcc596d531eca573c6113452229dfc77483665.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/888dcee6-88a2-4134-9dc8-7c3123c3e5cc/2ea3ecaf4c40620489f22569759a8344b24b53cbec913cbf17ac68e534896896.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/888dcee6-88a2-4134-9dc8-7c3123c3e5cc/da69135b928275b766587692610ee1e967bfa807f4c0d89c4b363d3eaa3c0799.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/888dcee6-88a2-4134-9dc8-7c3123c3e5cc/82c1b3d07a1b3849a97d2f3717f2505386eac2c9ee69f73f18a1ad4af0c179bc.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/888dcee6-88a2-4134-9dc8-7c3123c3e5cc/8bd8018c2d46f1e1db4140d4813ce4c4c0d64f05a1eed2a9d942461e73e79b47.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/888dcee6-88a2-4134-9dc8-7c3123c3e5cc/839f7aac6cdcb268a2d5e9c2aa3fbbf5cd58c1632aa2bce1010fc6094039d08e.jpg)



Figure 3: The certified accuracy of DiffSmooth(Gaussian) with different numbers of local smoothing noise on CIFAR-10 and ImageNet. We show the results on CIFAR-10 in the first row, while the results on ImageNet with ResNet-50 and BEiT are shown in the second and third rows, respectively.


NVIDIA RTX A6000. Specifically, on CIFAR-10, our certification takes 97s, 111s, 125s, 169s, 240s for m = 1, 3, 5, 11, 21, respectively; while on ImageNet with ResNet-50, it takes 564s, 586s, 608s, 672s, 776s for m = 1, 3, 5, 11, 21, respectively. The corresponding computation cost of the one-shot reverse diffusion step on certifying one image is 90s on CIFAR-

10 and 553s on ImageNet, respectively. Based on the similar computation costs of the two methods, we can see that the main bottleneck of the computation cost is the reverse diffusion step instead of the local smoothing. 

Number of local smoothing predictions. For a fair comparison, we constrain the number of local smoothing predictions to be the same as the number of predictions in DDS. In other words, we will maintain 100,000 prediction queries on CIFAR10 and 10,000 prediction queries on ImageNet, and the corresponding results are shown in Table 6 and Table 7 respectively. As we can see, DiffSmooth performs significantly better than DDS even with the same computation cost, and setting m = 5 is already good enough in practice. 


Table 6: Certified accuracy of ResNet-110 on CIFAR-10 under different $\ell_{2}$ radii with the number of predictions as 100,000.


<table><tr><td rowspan="2">Method</td><td rowspan="2">Setting</td><td colspan="9">Certified Accuracy (%) under <eq>\ell_2</eq> Radius r</td></tr><tr><td>0.00</td><td>0.25</td><td>0.50</td><td>0.75</td><td>1.00</td><td>1.25</td><td>1.50</td><td>1.75</td><td>2.00</td></tr><tr><td>DDS(Standard)</td><td>N=100,000</td><td>79.0</td><td>62.0</td><td>45.8</td><td>32.6</td><td>25.0</td><td>17.6</td><td>11.0</td><td>6.2</td><td>4.2</td></tr><tr><td>DDS(Smoothed)</td><td>N=100,000</td><td>79.8</td><td>69.9</td><td>55.0</td><td>47.6</td><td>37.4</td><td>32.4</td><td>28.6</td><td>24.8</td><td>15.4</td></tr><tr><td rowspan="3">DiffSmooth(Gaussian)</td><td>N=20,000,m=5</td><td>77.2</td><td>67.4</td><td>55.6</td><td>44.4</td><td>35.0</td><td>29.4</td><td>21.8</td><td>18.4</td><td>15.0</td></tr><tr><td>N=10,000,m=10</td><td>76.8</td><td>66.0</td><td>56.6</td><td>42.8</td><td>36.0</td><td>29.0</td><td>23.6</td><td>18.2</td><td>16.6</td></tr><tr><td>N=5,000,m=20</td><td>77.2</td><td>66.8</td><td>58.2</td><td>43.8</td><td>36.6</td><td>29.4</td><td>22.0</td><td>18.0</td><td>15.0</td></tr><tr><td rowspan="3">DiffSmooth(SmoothAdv)</td><td>N=20,000,m=5</td><td>82.2</td><td>71.6</td><td>62.8</td><td>49.2</td><td>39.8</td><td>35.2</td><td>29.8</td><td>24.0</td><td>22.4</td></tr><tr><td>N=10,000,m=10</td><td>82.8</td><td>71.0</td><td>62.4</td><td>48.4</td><td>40.0</td><td>35.4</td><td>29.6</td><td>24.6</td><td>21.0</td></tr><tr><td>N=5,000,m=20</td><td>82.6</td><td>71.8</td><td>61.8</td><td>47.4</td><td>40.4</td><td>34.4</td><td>27.2</td><td>24.2</td><td>20.6</td></tr><tr><td rowspan="3">DiffSmooth(SmoothAdv) with extra data</td><td>N=20,000,m=5</td><td>86.0</td><td>75.8</td><td>65.6</td><td>54.0</td><td>41.8</td><td>35.6</td><td>30.2</td><td>23.8</td><td>22.2</td></tr><tr><td>N=10,000,m=10</td><td>85.2</td><td>76.0</td><td>64.2</td><td>53.8</td><td>41.8</td><td>36.0</td><td>28.8</td><td>24.4</td><td>21.4</td></tr><tr><td>N=5,000,m=20</td><td>85.2</td><td>76.0</td><td>64.8</td><td>49.2</td><td>41.4</td><td>34.4</td><td>26.6</td><td>23.0</td><td>20.6</td></tr></table>


Table 7: Certified accuracy on ImageNet under different $\ell_{2}$ radii with the number of predictions as 10,000.


<table><tr><td rowspan="2">Architecture</td><td rowspan="2">Method</td><td rowspan="2">Setting</td><td colspan="6">Certified Accuracy (%) under <eq>\ell_2</eq> Radius r</td></tr><tr><td>0.00</td><td>0.50</td><td>1.00</td><td>1.50</td><td>2.00</td><td>2.50</td></tr><tr><td rowspan="8">ResNet-50</td><td>DDS(Standard)</td><td>N=10,000</td><td>67.4</td><td>49.0</td><td>33.0</td><td>22.2</td><td>17.4</td><td>12.8</td></tr><tr><td>DDS(Smoothed)</td><td>N=10,000</td><td>48.0</td><td>40.6</td><td>29.6</td><td>23.8</td><td>18.6</td><td>16.0</td></tr><tr><td rowspan="3">DiffSmooth(Gaussian)</td><td>N=2,000,m=5</td><td>65.4</td><td>54.8</td><td>42.4</td><td>30.2</td><td>26.8</td><td>21.0</td></tr><tr><td>N=1,000,m=10</td><td>65.8</td><td>55.2</td><td>42.4</td><td>30.6</td><td>27.6</td><td>-</td></tr><tr><td>N=500,m=20</td><td>65.4</td><td>53.8</td><td>41.8</td><td>30.6</td><td>25.4</td><td>-</td></tr><tr><td rowspan="3">DiffSmooth(SmoothAdv)</td><td>N=20,000,m=5</td><td>64.0</td><td>57.6</td><td>46.4</td><td>33.8</td><td>28.6</td><td>23.4</td></tr><tr><td>N=1,000,m=10</td><td>64.6</td><td>57.2</td><td>46.0</td><td>32.8</td><td>27.8</td><td>-</td></tr><tr><td>N=500,m=20</td><td>65.0</td><td>56.4</td><td>45.2</td><td>32.4</td><td>26.6</td><td>-</td></tr><tr><td rowspan="5">BEiT</td><td>DDS(Standard)</td><td>N=10,000</td><td>82.8</td><td>71.1</td><td>54.3</td><td>38.1</td><td>29.5</td><td>-</td></tr><tr><td>DDS(Smoothed)</td><td>N=10,000</td><td>76.2</td><td>60.2</td><td>43.8</td><td>31.8</td><td>22.0</td><td>17.8</td></tr><tr><td rowspan="3">DiffSmooth(Gaussian)</td><td>N=2,000,m=5</td><td>83.0</td><td>75.6</td><td>60.0</td><td>40.1</td><td>34.9</td><td>25.7</td></tr><tr><td>N=1,000,m=10</td><td>83.2</td><td>76.2</td><td>60.6</td><td>40.3</td><td>34.3</td><td>-</td></tr><tr><td>N=500,m=20</td><td>83.4</td><td>75.0</td><td>59.6</td><td>40.3</td><td>31.9</td><td>-</td></tr></table>

## 6 Conclusion

In this work, we aim to leverage diffusion-based purification to provide improved certified robustness for smoothed models. We first provide theoretical analysis to show that the recovered instances from (adversarial) inputs will be in the bounded neighborhood of the corresponding original instance with high probability, and the “one-shot” DDPM can approximate the original instance under mild conditions. 

Based on our analysis, we propose a certifiably robust pipeline, DiffSmooth, for smoothed models. In particular, DiffSmooth performs diffusion-based adversarial purification, followed by a local smoothing step to provide certified robustness for smoothed models. We conduct extensive experiments on different datasets and show that DiffSmooth can achieve state-of-the-art certified robustness. 

One limitation of our method is that it will take more time for certification; however, the main computation cost during certification actually comes from the diffusion step instead of the local smoothing part. We show that under the same computation cost with DDS, our method still achieves higher certified robustness and benign accuracy, which provides interesting and promising directions. Overall, we hope our study sheds light on developing certifiably robust ML models based on diffusion models and smoothed classifiers. 

## Acknowledgments

This work is partially supported by the NSF grant No.1910100, No. 2046726, Defense Advanced Research Projects Agency (DARPA) No. HR00112320012, National Aeronautics and Space Administration (NASA) No. 80NSSC20M0229, C3.ai, and Amazon Research Award. 

## References



[1] Brian DO Anderson. Reverse-time diffusion equation models. Stochastic Processes and their Applications, 12(3):313-326, 1982. 





[2] Anish Athalye, Nicholas Carlini, and David Wagner. Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples. In International conference on machine learning, pages 274–283. PMLR, 2018. 





[3] Arpit Bansal, Eitan Borgnia, Hong-Min Chu, Jie S Li, Hamid Kazemi, Furong Huang, Micah Goldblum, Jonas Geiping, and Tom Goldstein. Cold diffusion: Inverting arbitrary image transforms without noise. arXiv preprint arXiv:2208.09392, 2022. 





[4] Hangbo Bao, Li Dong, Songhao Piao, and Furu Wei. Beit: Bert pre-training of image transformers. In International Conference on Learning Representations, 2021. 





[5] Battista Biggio, Igino Corona, Davide Maiorca, Blaine Nelson, Nedim Šrndić, Pavel Laskov, Giorgio Giacinto, and Fabio Roli. Evasion attacks against machine learning at test time. In Joint European conference on machine learning and knowledge discovery in databases, pages 387–402. Springer, 2013. 





[6] Stéphane Boucheron, Gábor Lugosi, and Pascal Massart. Concentration inequalities: A nonasymptotic theory of independence. Oxford university press, 2013. 





[7] Stephen Boyd, Stephen P Boyd, and Lieven Vandenberghe. Convex optimization. Cambridge university press, 2004. 





[8] Ruojin Cai, Guandao Yang, Hadar Averbuch-Elor, Zekun Hao, Serge Belongie, Noah Snavely, and Bharath Hariharan. Learning gradient fields for shape generation. In European Conference on Computer Vision, pages 364–381. Springer, 2020. 





[9] Y. Cao, N. Wang, C. Xiao, D. Yang, J. Fang, R. Yang, Q. Chen, M. Liu, and B. Li. Invisible for both camera and lidar: Security of multi-sensor fusion based perception in autonomous driving under physical-world attacks. In 2021 IEEE Symposium on Security and Privacy (SP), pages 1302–1320, Los Alamitos, CA, USA, may 2021. IEEE Computer Society. 





[10] Nicholas Carlini, Florian Tramer, J Zico Kolter, et al. (certified!!) adversarial robustness for free! arXiv preprint arXiv:2206.10550, 2022. 





[11] Nicholas Carlini and David Wagner. Adversarial examples are not easily detected: Bypassing ten detection methods. In Proceedings of the 10th ACM workshop on artificial intelligence and security, pages 3–14, 2017. 





[12] Yair Carmon, Aditi Raghunathan, Ludwig Schmidt, John C Duchi, and Percy S Liang. Unlabeled data improves adversarial robustness. Advances in neural information processing systems, 32, 2019. 





[13] Jeremy Cohen, Elan Rosenfeld, and Zico Kolter. Certified adversarial robustness via randomized smoothing. In International Conference on Machine Learning, pages 1310–1320. PMLR, 2019. 





[14] Francesco Croce and Matthias Hein. Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks. In International conference on machine learning, pages 2206–2216. PMLR, 2020. 





[15] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. Imagenet: A large-scale hierarchical image database. In 2009 IEEE conference on computer vision and pattern recognition, pages 248–255. Ieee, 2009. 





[16] Prafulla Dhariwal and Alexander Nichol. Diffusion models beat gans on image synthesis. Advances in Neural Information Processing Systems, 34:8780–8794, 2021. 





[17] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, et al. An image is worth 16x16 words: Transformers for image recognition at scale. In International Conference on Learning Representations, 2020. 





[18] Kevin Eykholt, Ivan Evtimov, Earlence Fernandes, Bo Li, Amir Rahmati, Chaowei Xiao, Atul Prakash, Tadayoshi Kohno, and Dawn Song. Robust physical-world attacks on deep learning visual classification. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 1625–1634, 2018. 





[19] Ugo Fiore, Alfredo De Santis, Francesca Perla, Paolo Zanetti, and Francesco Palmieri. Using generative adversarial networks for improving classification effectiveness in credit card fraud detection. Information Sciences, 479:448–455, 2019. 





[20] Sven Gowal, Krishnamurthy Dvijotham, Robert Stanforth, Rudy Bunel, Chongli Qin, Jonathan Uesato, Relja Arandjelovic, Timothy Mann, and Pushmeet Kohli. On the effectiveness of interval bound propagation for training verifiably robust models. arXiv preprint arXiv:1810.12715, 2018. 





[21] Jamie Hayes. Extensions and limitations of randomized smoothing for robustness guarantees. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops, pages 786–787, 2020. 





[22] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 770–778, 2016. 





[23] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. Advances in Neural Information Processing Systems, 33:6840–6851, 2020. 





[24] Miklós Z Horváth, Mark Niklas Mueller, Marc Fischer, and Martin Vechev. Boosting randomized smoothing with variance reduced classifiers. In International Conference on Learning Representations, 2021. 





[25] Jongheon Jeong, Sejun Park, Minkyu Kim, Heung-Chang Lee, Do-Guk Kim, and Jinwoo Shin. Smoothmix: Training confidence-calibrated smoothed classifiers for certified robustness. Advances in Neural Information Processing Systems, 34:30153–30168, 2021. 





[26] Jongheon Jeong and Jinwoo Shin. Consistency regularization for certified robustness of smoothed classifiers. In 34th Conference on Neural Information Processing Systems (NeurIPS) 2020. NeurIPS committee, 2020. 





[27] Alex Krizhevsky, Geoffrey Hinton, et al. Learning multiple layers of features from tiny images. 2009. 





[28] Mathias Lecuyer, Vaggelis Atlidakis, Roxana Geambasu, Daniel Hsu, and Suman Jana. Certified robustness to adversarial examples with differential privacy. In 2019 IEEE Symposium on Security and Privacy (SP), pages 656–672. IEEE, 2019. 





[29] Kyungmin Lee. Provable defense by denoised smoothing with learned score function. In ICLR Workshop on Security and Safety in Machine Learning Systems, 2021. 





[30] Linyi Li, Tao Xie, and Bo Li. Sok: Certified robustness for deep neural networks. In 44th IEEE Symposium on Security and Privacy, SP 2023, San Francisco, CA, USA, 22-26 May 2023. IEEE, 2023. 





[31] Changliu Liu, Tomer Arnon, Christopher Lazarus, Christopher Strong, Clark Barrett, Mykel J Kochenderfer, et al. Algorithms for verifying deep neural networks. Foundations and Trends® in Optimization, 4(3-4):244–404, 2021. 





[32] Chizhou Liu, Yunzhen Feng, Ranran Wang, and Bin Dong. Enhancing certified robustness via smoothed weighted ensembling. arXiv preprint arXiv:2005.09363, 2020. 





[33] Aleksander Madry, Aleksandar Makelov, Ludwig Schmidt, Dimitris Tsipras, and Adrian Vladu. Towards deep learning models resistant to adversarial attacks. In International Conference on Learning Representations, 2018. 





[34] Alexander Quinn Nichol and Prafulla Dhariwal. Improved denoising diffusion probabilistic models. In International Conference on Machine Learning, pages 8162–8171. PMLR, 2021. 





[35] Weili Nie, Brandon Guo, Yujia Huang, Chaowei Xiao, Arash Vahdat, and Anima Anandkumar. Diffusion models for adversarial purification. In International Conference on Machine Learning (ICML), 2022. 





[36] Nicolas Papernot, Patrick McDaniel, Xi Wu, Somesh Jha, and Ananthram Swami. Distillation as a defense to adversarial perturbations against deep neural networks. In 2016 IEEE symposium on security and privacy (SP), pages 582–597. IEEE, 2016. 





[37] Apapan Pumsirirat and Yan Liu. Credit card fraud detection using deep learning based on auto-encoder and restricted boltzmann machine. International Journal of advanced computer science and applications, 9(1), 2018. 





[38] Aditi Raghunathan, Jacob Steinhardt, and Percy Liang. Certified defenses against adversarial examples. In International Conference on Learning Representations, 2018. 





[39] Aditi Raghunathan, Jacob Steinhardt, and Percy S Liang. Semidefinite relaxations for certifying robustness to adversarial examples. In NeurIPS, 2018. 





[40] Sylvestre-Alvise Rebuffi, Sven Gowal, Dan A Calian, Florian Stimberg, Olivia Wiles, and Timothy Mann. Fixing data augmentation to improve adversarial robustness. arXiv preprint arXiv:2103.01946, 2021. 





[41] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution image synthesis with latent diffusion models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 10684–10695, 2022. 





[42] Chitwan Saharia, Jonathan Ho, William Chan, Tim Salimans, David J Fleet, and Mohammad Norouzi. Image super-resolution via iterative refinement. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2022. 





[43] Hadi Salman, Jerry Li, Ilya P Razenshteyn, Pengchuan Zhang, Huan Zhang, Sébastien Bubeck, and Greg Yang. Provably robust deep learning via adversarially trained smoothed classifiers. In NeurIPS, 2019. 





[44] Hadi Salman, Mingjie Sun, Greg Yang, Ashish Kapoor, and J Zico Kolter. Denoised smoothing: A provable defense for pretrained classifiers. Advances in Neural Information Processing Systems, 33:21945–21957, 2020. 





[45] Hadi Salman, Greg Yang, Huan Zhang, Cho-Jui Hsieh, and Pengchuan Zhang. A convex relaxation barrier to tight robustness verification of neural networks. Advances in Neural Information Processing Systems, 32:9835–9846, 2019. 





[46] Pouya Samangouei, Maya Kabkab, and Rama Chellappa. Defense-gan: Protecting classifiers against adversarial attacks using generative models. arXiv preprint arXiv:1805.06605, 2018. 





[47] Simo Särkkä and Arno Solin. Applied stochastic differential equations, volume 10. Cambridge University Press, 2019. 





[48] Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan, and Surya Ganguli. Deep unsupervised learning using nonequilibrium thermodynamics. In International Conference on Machine Learning, pages 2256–2265. PMLR, 2015. 





[49] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. In International Conference on Learning Representations, 2020. 





[50] Yang Song and Stefano Ermon. Generative modeling by estimating gradients of the data distribution. Advances in Neural Information Processing Systems, 32, 2019. 





[51] Yang Song and Stefano Ermon. Improved techniques for training score-based generative models. Advances in neural information processing systems, 33:12438-12448, 2020. 





[52] Yang Song, Jascha Sohl-Dickstein, Diederik P Kingma, Abhishek Kumar, Stefano Ermon, and Ben Poole. Score-based generative modeling through stochastic differential equations. arXiv preprint arXiv:2011.13456, 2020. 





[53] Christian Szegedy, Wojciech Zaremba, Ilya Sutskever, Joan Bruna, Dumitru Erhan, Ian Goodfellow, and Rob Fergus. Intriguing properties of neural networks. In 2nd International Conference on Learning Representations, ICLR 2014, 2014. 





[54] Jinyi Wang, Zhaoyang Lyu, Dahua Lin, Bo Dai, and Hongfei Fu. Guided diffusion model for adversarial purification. arXiv preprint arXiv:2205.14969, 2022. 





[55] Shiqi Wang, Huan Zhang, Kaidi Xu, Xue Lin, Suman Jana, Cho-Jui Hsieh, and J Zico Kolter. Beta-crown: 





Efficient bound propagation with per-neuron split constraints for neural network robustness verification. Advances in Neural Information Processing Systems, 34:29909–29921, 2021. 





[56] Eric Wong, Leslie Rice, and J Zico Kolter. Fast is better than free: Revisiting adversarial training. In International Conference on Learning Representations, 2019. 





[57] Chaowei Xiao, Zhongzhu Chen, Kun Jin, Jiongxiao Wang, Weili Nie, Mingyan Liu, Anima Anandkumar, Bo Li, and Dawn Song. Densepure: Understanding diffusion models towards adversarial robustness. arXiv preprint arXiv:2211.00322, 2022. 





[58] Zhuolin Yang, Linyi Li, Xiaojun Xu, Bhavya Kailkhura, Tao Xie, and Bo Li. On the certified robustness for ensemble models and beyond. In International Conference on Learning Representations, 2022. 





[59] Runtian Zhai, Chen Dan, Di He, Huan Zhang, Boqing Gong, Pradeep Ravikumar, Cho-Jui Hsieh, and Liwei Wang. Macer: Attack-free and scalable robust training via maximizing certified radius. In International Conference on Learning Representations, 2019. 





[60] Hongyang Zhang, Yaodong Yu, Jiantao Jiao, Eric Xing, Laurent El Ghaoui, and Michael Jordan. Theoretically principled trade-off between robustness and accuracy. In International conference on machine learning, pages 7472–7482. PMLR, 2019. 





[61] Hongyi Zhang, Moustapha Cisse, Yann N Dauphin, and David Lopez-Paz. mixup: Beyond empirical risk minimization. In International Conference on Learning Representations, 2018. 





[62] Huan Zhang, Hongge Chen, Chaowei Xiao, Sven Gowal, Robert Stanforth, Bo Li, Duane Boning, and Cho-Jui Hsieh. Towards stable and efficient training of verifiably robust neural networks. In International Conference on Learning Representations, 2019. 





[63] Huan Zhang, Tsui-Wei Weng, Pin-Yu Chen, Cho-Jui Hsieh, and Luca Daniel. Efficient neural network robustness certification with general activation functions. In NeurIPS, 2018. 



## A Theorems And Proofs

Theorem 1. Given a data distribution $p \in \mathcal{C}^2$ and $\mathbb{E}_{\mathbf{x} \sim p}[||\mathbf{x}||_2^2] < \infty$ . Let $p_t$ be the distribution of $\mathbf{x}(t)$ generated by SDE and suppose $\nabla_x \log p_t(x) \leq \frac{1}{2} C, \forall t \in [0,T]$ . Let $\gamma(t)$ be the coefficient defined in SDE and $\overline{\alpha}_t = e^{-\int_0^t \gamma(s) ds}$ . Then given an adversarial sample $x_{rs} = x_0 + \delta$ , solving reverse-SDE starting at time $t^*$ and point $x_{t^*} = \sqrt{\overline{\alpha}_{t^*}} x_{rs}$ until time 0 will generate a reversed random variable $\hat{\mathbf{x}}_0$ such that with a probability of at least $1 - \eta$ , we have 

$$
| | \hat {\mathbf {x}} _ {0} - x _ {0} | | \leq | | x _ {r s} - x _ {0} | | + \sqrt {e ^ {2 \tau (t ^ {*})}} - 1 C _ {\eta} + \tau (t ^ {*}) C
$$

where $\tau(t) := \int_{0}^{t} \frac{1}{2} \gamma(s) ds$ , $C_{\eta} := \sqrt{d + 2 \sqrt{d \log \frac{1}{\eta}} + 2 \log \frac{1}{\eta}}$ , and $d$ is the dimension of $x_0$ . 

Proof. We leverage the proof of [35, Theorem 3.2]. By reverse-SDE, we can bound 

$$
\begin{array}{l} \| \hat {\mathbf {x}} (0) - x _ {0} \| = \| x (t ^ {*}) + \hat {\mathbf {x}} (0) - x (t ^ {*}) - x _ {0} \| \\ = \left\| x (t ^ {*}) + \int_ {t ^ {*}} ^ {0} - \frac {1}{2} \gamma (t) [ \mathbf {x} (t) + 2 \nabla_ {\mathbf {x} (t)} \log p _ {t} (\mathbf {x} (t)) ] \right. \\ \left. d t + \int_ {t ^ {*}} ^ {0} \sqrt {\gamma (t)} d \overline {{\boldsymbol {w}}} - x _ {0} \right\| \\ \leq \left\| x (t ^ {*}) + \int_ {t ^ {*}} ^ {0} - \frac {1}{2} \gamma (t) \mathbf {x} (t) d t + \int_ {t ^ {*}} ^ {0} \sqrt {\gamma (t)} d \overline {{\boldsymbol {w}}} \right. \\ \left. - x _ {0} \right\| + \left\| \int_ {t ^ {*}} ^ {0} - \gamma (t) \nabla_ {\mathbf {x} (t)} \log p _ {t} (\mathbf {x} (t)) d t \right\| \end{array}
$$

where the second equation follows from the integration of reverse-SDE, and in the last line we have separated the integration of the linear SDE from non-linear SDE involving $\nabla_{\mathbf{x}(t)}\log p_{t}(\mathbf{x}(t))$ by using the triangle inequality. 

The above linear SDE is a time-varying Ornstein–Uhlenbeck process with a negative time increment that starts from $t = t^{*}$ to t = 0 with the initial value set to $x(t^{*})$ . Denote by $\mathbf{x}'(0)$ its solution, from [47] we know $\mathbf{x}'(0)$ follows a Gaussian distribution, where its mean $\boldsymbol{\mu}(0)$ and covariance matrix $\boldsymbol{\Sigma}(0)$ are the solutions of the following two differential equations, respectively: 

$$
\begin{array}{l} \frac {d \pmb {\mu}}{d t} = - \frac {1}{2} \gamma (t) \pmb {\mu} \\ \frac {d \pmb {\Sigma}}{d t} = - \gamma (t) \pmb {\Sigma} + \gamma (t) \pmb {I} _ {d} \end{array}
$$

with the initial conditions $\boldsymbol{\mu}(t^{*}) = x(t^{*})$ and $\boldsymbol{\Sigma}(t^{*}) = \mathbf{0}$ . By solving these two differential equations, we have that conditioned on $x(t^{*}), \mathbf{x}'(0) \sim \mathcal{N}\left(e^{\tau(t^{*})} x(t^{*}), \left(e^{2\tau(t^{*})} - 1\right) I_{d}\right)$ , where $\tau(t^{*}) := \int_{0}^{t^{*}} \frac{1}{2} \gamma(s) ds$ . 

Using the reparameterization trick, let $\pmb{\varepsilon} \sim \mathcal{N}(\mathbf{0}, I_d)$ , we have: 

$$
\begin{array}{c} \mathbf {x} ^ {\prime} (0) - x _ {0} = e ^ {\tau (t ^ {*})} x (t ^ {*}) + \sqrt {e ^ {2 \tau (t ^ {*})} - 1} \boldsymbol {\varepsilon} - x _ {0} \\ = x _ {r s} + \sqrt {e ^ {2 \tau (t ^ {*})} - 1} \boldsymbol {\varepsilon} - x _ {0} \end{array}
$$

together with $\nabla_{x}\log p_{t}(x)\leq \frac{1}{2} C,\forall t\in [0,T]$ , results in that 

$$
| | \hat {\mathbf {x}} _ {0} - x _ {0} | | \leq | | \sqrt {\left(e ^ {\tau (t ^ {*})} - 1\right)} \boldsymbol {\varepsilon} + x _ {r s} - x _ {0} | | + \tau (t ^ {*}) C
$$

where $\pmb{\varepsilon} \sim \mathcal{N}(\mathbf{0}, I)$ . Since $||\pmb{\varepsilon}^2|| \sim \chi^2(n)$ , by the concentration inequality [6], we have 

$$
\operatorname * {P r} \left(| | \boldsymbol {\varepsilon} | | \geq \sqrt {d + 2 \sqrt {d \log \frac {1}{\eta}} + 2 \log \frac {1}{\eta}}\right) \leq \eta .
$$

Thus, with probability at least $1 - \eta$ , we have 

$$
\left| \left| \hat {\mathbf {x}} _ {0} - x _ {0} \right| \right| \leq \left| \left| x _ {t ^ {*}} - x _ {0} \right| \right| + \sqrt {e ^ {2 \tau (t ^ {*})} - 1} C _ {\eta} + \tau (t ^ {*}) C.
$$

Theorem 2. Given a data distribution $p \in \mathcal{C}^2$ and $\mathbb{E}_{\mathbf{x} \sim p}[||\mathbf{x}||_2^2] < \infty$ , given a time $t^*$ and point $x_{t^*} = \sqrt{\bar{\alpha}_t^*} x_{rs}$ , the one-shot reverse diffusion for DDPM algorithm 2 will output an $\hat{x}_0$ such that 

$$
\left\| \hat {x} _ {0} - \mathbb {E} \left[ \hat {\mathbf {x}} _ {0} \mid \hat {\mathbf {x}} _ {t ^ {*}} = x _ {t ^ {*}} \right] \right\| \leq \frac {2 \sigma_ {t ^ {*}} ^ {2} \alpha_ {t ^ {*}} \left(1 - \bar {\alpha} _ {t ^ {*}}\right) ^ {3 / 2}}{\beta_ {t ^ {*}} ^ {2} \sqrt {\bar {\alpha} _ {t ^ {*}}}} \cdot \ell_ {t ^ {*}} (x _ {t ^ {*}})
$$

where $\hat{x}_{0},\hat{x}_{t}$ are random variables generated by reverse-SDE, $\mathbb{P}\left(\hat{\mathbf{x}}_{0}=x|\hat{\mathbf{x}}_{t}=x_{t^{*}}\right)\propto p(x)\cdot\frac{1}{\sqrt{\left(2\pi\sigma_{t}^{2}\right)^{n}}}\exp\left(\frac{-||x-x_{t^{*}}||_{2}^{2}}{2\sigma_{t}^{2}}\right)$ and $\sigma_{t}^{2}=\frac{1-\alpha_{t}}{\alpha_{t}}$ is the variance of Gaussian noise added at time t in the diffusion process. 

Proof. Given time $t^*$ and point $x_{t^*} = \sqrt{\bar{\alpha}_t^*} x_{rs}$ is equivalent to that in the formula of $\ell_{t^*}(x_{t^*})$ , given $\sqrt{\bar{\alpha}_t^*}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t^*}\boldsymbol{\varepsilon} = x_{t^*}$ . Then the conditional distribution of $\mathbf{x}_0$ will be $\mathbb{P}(\mathbf{x}_0 = x|\mathbf{x}_t = x_{t^*})\propto p(x)\cdot \frac{1}{\sqrt{(2\pi\sigma_t^2)^n}}\exp \left(\frac{-||x - x_{t^*}||_2^2}{2\sigma_t^2}\right)$ . By the assumptions that $p\in C^2$ and $\mathbb{E}_{\mathbf{x}\sim p}[||\mathbf{x}||_2^2 ] < \infty$ , we know the diffusion process by SDE and the reverse process by reverse-SDE follows the same distribution, thus we also have $\mathbb{P}(\hat{\mathbf{x}}_0 = x|\hat{\mathbf{x}}_t = x_{t^*})\propto p(x)\cdot \frac{1}{\sqrt{(2\pi\sigma_t^2)^n}}\exp \left(\frac{-||x - x_{t^*}||_2^2}{2\sigma_t^2}\right)$ . 

Further note that 

$$
\begin{array}{l} \ell_ {t ^ {*}} (x _ {t ^ {*}}) = \mathbb {E} _ {\mathbf {x} _ {0}, \boldsymbol {\varepsilon}} \left[ \frac {\beta_ {t ^ {*}} ^ {2}}{2 \sigma_ {t ^ {*}} ^ {2} \alpha_ {t ^ {*}} (1 - \bar {\alpha} _ {t ^ {*}})} \| \boldsymbol {\varepsilon} - \varepsilon_ {\theta} (x _ {t ^ {*}}, t ^ {*}) \| ^ {2} \right. \\ \qquad \left| \sqrt {\bar {\alpha} _ {t ^ {*}}} \mathbf {x} _ {0} + \sqrt {1 - \bar {\alpha} _ {t ^ {*}}} \boldsymbol {\varepsilon} = x _ {t ^ {*}} \right] \\ = \mathbb {E} _ {\mathbf {x} _ {0}, \boldsymbol {\varepsilon}} \left[ \frac {\beta_ {t ^ {*}} ^ {2}}{2 \sigma_ {t ^ {*}} ^ {2} \alpha_ {t ^ {*}} (1 - \bar {\alpha} _ {t ^ {*}})} \| \boldsymbol {\varepsilon} - \varepsilon_ {\theta} (  x _ {t ^ {*}}, t ^ {*}) \| ^ {2} \right. \\ \qquad \left| \mathbf {x} _ {t ^ {*}} = x _ {t ^ {*}} \right] \\ = \mathbb {E} _ {\hat {\mathbf {x}} _ {0}, \boldsymbol {\varepsilon}} \left[ \frac {\beta_ {t ^ {*}} ^ {2}}{2 \sigma_ {t ^ {*}} ^ {2} \alpha_ {t ^ {*}} (1 - \bar {\alpha} _ {t ^ {*}})} \| \boldsymbol {\varepsilon} - \varepsilon_ {\theta} (  x _ {t ^ {*}}, t ^ {*}) \| ^ 2 \right. \\ \qquad \left| \hat {\mathbf {x}} _ {t ^ {*}} = x _ {t ^ {*}} \right]. \end{array}
$$

Under the condition $\sqrt{\bar{\alpha}_{t^{*}}}\mathbf{x}_{0}+\sqrt{1-\bar{\alpha}_{t^{*}}}\boldsymbol{\varepsilon}=x_{t^{*}}$ , which is equivalent to that $\sqrt{\bar{\alpha}_{t^{*}}}\hat{\mathbf{x}}_{0}+\sqrt{1-\bar{\alpha}_{t^{*}}}\boldsymbol{\varepsilon}=x_{t^{*}}$ where $\boldsymbol{\varepsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$ , there is a one-to-one corresponding between $\hat{x}_{0}$ and $\varepsilon$ , and 

$$
\begin{array}{c} \| \boldsymbol {\varepsilon} - \varepsilon_ {\theta} (x _ {t ^ {*}}, t ^ {*}) \| ^ {2} = \left\| \frac {x _ {t ^ {*}} - \sqrt {\bar {\alpha} _ {t ^ {*}}} \hat {\mathbf {x}} _ {0}}{\sqrt {1 - \bar {\alpha} _ {t ^ {*}}}} - \frac {x _ {t ^ {*}} - \sqrt {\bar {\alpha} _ {t ^ {*}}} \varepsilon_ {\theta} (x _ {t ^ {*}} , t ^ {*})}{\sqrt {1 - \bar {\alpha} _ {t ^ {*}}}} \right\|. \\ = \| \hat {\mathbf {x}} _ {0} - \hat {x} _ {0} \| \cdot \frac {\bar {\alpha} _ {t ^ {*}}}{\sqrt {1 - \bar {\alpha} _ {t ^ {*}}}}. \end{array}
$$


Table 8: Certified accuracy of DiffSmooth on ImageNet under different smoothing levels with different magnitudes of the local smoothing noise $\sigma'$ at various $\ell_2$ radius. $\sigma$ is the smoothing noise magnitude on input. The pretrained base classifier was originally trained under $\sigma'$ . ACR is the average certified radius. The number of used local smoothing noise $m$ is 21 here, and the magnitude of the local smoothing is not shifted during the experiment.


<table><tr><td rowspan="2">Architecture</td><td rowspan="2">Methods</td><td rowspan="2">σ</td><td rowspan="2">σ&#x27;</td><td rowspan="2">ACR</td><td colspan="7">Certified Accuracy (%) under <eq>\ell_2</eq> Radius r</td></tr><tr><td>0.00</td><td>0.50</td><td>1.00</td><td>1.50</td><td>2.00</td><td>2.50</td><td>3.00</td></tr><tr><td rowspan="12">ResNet-50</td><td rowspan="6">DiffSmooth (Gaussian)</td><td>0.25</td><td>0.25</td><td>0.467</td><td>66.0</td><td>57.2</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="2">0.50</td><td>0.25</td><td>0.723</td><td>61.4</td><td>51.8</td><td>40.0</td><td>30.8</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td>0.50</td><td>0.730</td><td>56.8</td><td>49.8</td><td>42.6</td><td>36.2</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="3">1.00</td><td>0.25</td><td>0.827</td><td>44.0</td><td>36.8</td><td>32.0</td><td>26.0</td><td>21.6</td><td>15.8</td><td>11.6</td></tr><tr><td>0.50</td><td>0.969</td><td>44.6</td><td>41.8</td><td>36.2</td><td>30.0</td><td>25.2</td><td>22.8</td><td>18.4</td></tr><tr><td>1.00</td><td>0.989</td><td>42.4</td><td>38.4</td><td>35.6</td><td>32.2</td><td>29.6</td><td>24.4</td><td>18.8</td></tr><tr><td rowspan="6">DiffSmooth (SmoothAdv)</td><td>0.25</td><td>0.25</td><td>0.475</td><td>66.8</td><td>58.2</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="2">0.50</td><td>0.25</td><td>0.765</td><td>58.2</td><td>52.0</td><td>46.0</td><td>36.6</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td>0.50</td><td>0.723</td><td>53.4</td><td>48.8</td><td>43.4</td><td>37.4</td><td>0.0</td><td>0.0</td><td>0.0</td></tr><tr><td rowspan="3">1.00</td><td>0.25</td><td>0.938</td><td>46.4</td><td>41.4</td><td>34.8</td><td>29.8</td><td>25.6</td><td>21.2</td><td>15.4</td></tr><tr><td>0.50</td><td>1.053</td><td>46.4</td><td>42.6</td><td>38.8</td><td>33.6</td><td>28.8</td><td>25.4</td><td>22.4</td></tr><tr><td>1.00</td><td>0.931</td><td>37.0</td><td>34.8</td><td>33.2</td><td>29.8</td><td>26.8</td><td>24.6</td><td>21.0</td></tr></table>

Therefore, 

$$
\begin{array}{l} \ell_ {t ^ {*}} (x _ {t ^ {*}}) = \mathbb {E} _ {\mathbf {x} _ {0}, \boldsymbol {\varepsilon}} \left[ \frac {\beta_ {t ^ {*}} ^ {2} s \sqrt {\bar {\alpha} _ {t ^ {*}}}}{2 \sigma_ {t ^ {*}} ^ {2} \alpha_ {t ^ {*}} (1 - \bar {\alpha} _ {t ^ {*}}) ^ {3 / 2}} \| \hat {\mathbf {x}} _ {0} - \hat {x} _ {0} \| \bigg |   \mathbf {x} _ {t ^ {*}} = x _ {t ^ {*}} \right] \\ \geq \frac {\beta_ {t ^ {*}} ^ {2} \sqrt {\bar {\alpha} _ {t ^ {*}}}}{2 \sigma_ {t ^ {*}} ^ {2} \alpha_ {t ^ {*}} (1 - \bar {\alpha} _ {t ^ {*}}) ^ {3 / 2}} \cdot \| \hat {x} _ {0} - \mathbb {E} [ \hat {\mathbf {x}} _ {0} | \hat {\mathbf {x}} _ {t ^ {*}} = x _ {t ^ {*}} ] \|, \end{array}
$$

where the last inequality is by Jensen's inequality [7]. 

## B Experiment detail

## B.1 Pretrained smoothed models

We directly use the smoothed models trained under Gaussian from [13]; while for the models trained under SmoothAdv, we select the best-performing models from [43], and the detailed specification of the hyperparameters for each picked model is shown in Table 9 and Table 10. Notice, when the smoothing level is with $\sigma = 0.25$ , the empirical best magnitude of the local smoothing noise for the SmoothAdv model is $\sigma' = \sigma / 2 \approx 0.12$ . However, there is no pretrained model provided on ImageNet for SmoothAdv under noise level 0.12; then, as an alternative, we in fact, use the SmoothAdv model trained with smaller $\varepsilon$ which is 64 instead of 512 when certifying on the smoothing level $\sigma = 0.25$ for ImageNet. 

## B.2 The setting of the magnitude of the local smoothing noise

On CIFAR10, we test the $\sigma^{\prime}\in\{0.12,0.25\}$ for the smoothing level $\sigma=0.25$ , the $\sigma^{\prime}\in\{0.12,0.25,0.50\}$ for the smoothing level $\sigma=0.50$ , and the $\sigma^{\prime}\in\{0.12,0.25,0.50,1.00\}$ for the smoothing level $\sigma=1.00$ . 

On ImageNet, for ResNet-50, we test the $\sigma^{\prime}\in\{0.25\}$ for the smoothing level $\sigma=0.25$ , the $\sigma^{\prime}\in\{0.25,0.50\}$ for the smoothing level $\sigma=0.50$ , and the $\sigma^{\prime}\in\{0.25,0.50,1.00\}$ for the smoothing level $\sigma=1.00$ . And for BEiT large model, we test the $\sigma^{\prime}\in\{0.12,0.25\}$ for the smoothing level $\sigma=0.25$ , the $\sigma^{\prime}\in\{0.12,0.25,0.50\}$ for the smoothing level $\sigma=0.50$ . 

## B.3 Finetuning details of BEiT model

We finetune the BEiT with the checkpoints that are self-supervised pretrained and then intermediate fine-tuned on ImageNet-22k and train it with Gaussian augmentation with $\sigma\in\{0.25,0.50,1.00\}$ in 30 epochs. The batch size is 32, the learning rate is 2e-5, the update frequency is 2, the number of warmup epochs is 5, the layerwise learning rate decay is 0.9, the drop path is set to 0.4, and the weight decay is set to 1e-8. 


Table 9: Detailed specification of the hyperparameters for the selected SmoothAdv models on CIFAR-10 and ImageNet.


<table><tr><td>Dataset</td><td>σ</td><td>Method</td><td># steps</td><td>ε</td><td>m</td></tr><tr><td rowspan="4">CIFAR-10</td><td>0.12</td><td>PGD</td><td>10</td><td>64</td><td>4</td></tr><tr><td>0.25</td><td>PGD</td><td>10</td><td>255</td><td>8</td></tr><tr><td>0.50</td><td>PGD</td><td>10</td><td>512</td><td>2</td></tr><tr><td>1.00</td><td>PGD</td><td>10</td><td>512</td><td>2</td></tr><tr><td rowspan="3">ImageNet</td><td>0.25</td><td>DNN</td><td>2</td><td>512</td><td>1</td></tr><tr><td>0.50</td><td>PGD</td><td>1</td><td>255</td><td>1</td></tr><tr><td>1.00</td><td>PGD</td><td>1</td><td>512</td><td>1</td></tr></table>


Table 10: Detailed specification of the hyperparameters for the selected SmoothAdv models with self-training on CIFAR-10.


<table><tr><td>Dataset</td><td>σ</td><td>Method</td><td># steps</td><td>ε</td><td>weight</td></tr><tr><td rowspan="4">CIFAR-10(Self-training)</td><td>0.12</td><td>PGD</td><td>8</td><td>64</td><td>1.0</td></tr><tr><td>0.25</td><td>PGD</td><td>4</td><td>127</td><td>1.0</td></tr><tr><td>0.50</td><td>PGD</td><td>2</td><td>255</td><td>0.5</td></tr><tr><td>1.00</td><td>PGD</td><td>8</td><td>512</td><td>0.5</td></tr></table>

## C Influence of the shifting on the magnitude of local smoothing noise

We provide the experiment results without magnitude shifting for ResNet-50 on ImageNet in Table 8 for comparison. 