# Guided Diffusion-based Adversarial Purification Model with Denoised Prior Constraint

Xiyao Liu<sup>1</sup>, Ting Yang<sup>1</sup>, Jiaqi Li<sup>1</sup>, Xi Li<sup>1∗</sup> and Hui Fang<sup>2∗</sup> 

<sup>1</sup>School of Computer Science and Engineering, Central South University, Changsha, 410083, China <sup>2</sup>Department of Computer Science, Loughborough University, Loughborough, LE11 3TU, U.K. Corresponding Authors: Xi Li, Hui Fang Email: lixi@csu.edu.cn, h.fang@lboro.ac.uk 

Abstract—Adversarial attack has posed a significant threat to modern deep learning based models. Recently, various adversarial defending algorithms are proposed to tackle the problem. Among them, diffusion-based adversarial purification approaches offer the most promising solutions. However, their effectiveness are limited due to the strong adversarial perturbations presented in attacked images. These adversarial signals hinder the introduction of guidance into diffusion models in order to improve the defence efficacy. In this paper, we propose a novel approach to embed reliable guidance into diffusion-based adversarial purification model to improve both its defence effectiveness and efficiency. In specific, we present a diffusion sampling guidance enhanced by a pretrained denoising network as a prior constraint to improve the adversarial defence performance. Experimental results convincingly demonstrate the superior performance of the proposed approach in terms of enhanced robustness to standard image classifiers when compared to state-of-the-art adversarial defence approaches. 

Index Terms—adversarial purification, diffusion model, guidance, denoise 

## I. INTRODUCTION

Adversarial attacks, a major threat to modern deep learning models, mislead well-trained classifier to predict incorrect classes by adding imperceptible perturbations to input images [1]. These attacks could bring serious consequences to security and safety issues in critical applications, such as autonomous driving [2] and facial recognition payments [3]. Thus, to alleviate the potential risks of the adversarial attacks, adversarial defence has become an utmost important research topic to enhance model robustness in such applications. 

Various methods have been proposed to protect classifiers from the threat of adversarial attacks. Adversarial training, enhancing classifier robustness by engaging adversarial examples at its training stage [4], is the most common defence method due to its effectiveness. However, its generalisability is relatively weak when facing unseen attacks [5]. Moreover, it is practically impossible to collect sufficient adversarial examples from all types of attacks. In contrast, adversarial purification method utilises generative model to purify adversarial perturbations from images before presenting them to the classifier [6], [7]. Since the purification process is independent with the classifier training, adversarial purification naturally has strong capability to defend unseen attacks. 


a Purification without reliable guidance


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/ca18ea8d-2760-406e-9b07-30158fca5f44/6bfb23e6c5bcfc1b784e9d0c90418f138e42ce4e82f7cada05a700fa4b44399c.jpg)



b Purification requires excessive timesteps


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/ca18ea8d-2760-406e-9b07-30158fca5f44/f9077f9c7477a0ba5444fa86b9387b517bea90d53c16b980991d295c811fd378.jpg)



Fig. 1. The challenges faced by previous diffusion purification methods.


Recently, diffusion models have gained prominence in the field of adversarial purification [8], [9], owing to their powerful generative capabilities. Diffusion models consist of two processing stages [10]: (i) the forward diffusion process, which transforms data into noise-like distributions by gradually adding noises; and (ii) the reverse generation process to generate realistic images via step by step denoising. Since the forward diffusion process suppresses the negative effect caused by adversarial perturbations, the reverse stage could purify the attacks by generating high quality images, which are sampled from the original distributions of natural images without attacks. 

Although the diffusion model has its advantages to defend adversarial attacks, there still exists two drawbacks that hinder the further improvement of the defence performance of diffusion purification methods: (i) lack of reliable guidance to introduce conditional gradients to effectively erase attack patterns. Without applying any guidance strategy, the reconstructed images could potentially deviate from their corresponding original images, thus preserving attack patterns to some extent. Furthermore, if the guidance is derived from the attacked images directly, it could be less reliable, which may even exaggerate the adversarial attacks; and (ii) the current diffusion purification approaches take excessive timesteps to purify adversarial examples, which make them less practical in real applications. Examples are illustrated in Fig. 1 to show the issues caused by these weaknesses. 

In this paper, we propose a Denoiser-constrained Guided Diffusion Purification (D-GDP) approach to address the aforementioned issues. Specifically, we pretrain a lightweight image denoiser that could handle various high-frequency noises, which locates in similar frequency domains as the adversarial perturbations. This denoiser, working alongside with a diffusion model, to provide reliable guidance to erase adversarial attacks. Additionally, this denoising network has the ability to further reduce the diffusion steps in order to speed up the diffusion process. 

Our main contribution in this paper can be summarised as the design of a novel diffusion purification algorithm that demonstrates strong performance against various adversarial attacks. Specifically, we emphasize the aspects of our approach to the improved performance, including: 

• We introduce D-GDP, the first diffusion purification approach, with a reliable guidance to erase adversarial attacks. The experimental results on CIFAR10 and ImageNet datasets demonstrate that our approach surpasses the previous state-of-the-art methods. 

• We embed a denoising constraint to provide reliable guidance to achieve adversarial purification with fewer steps but without compromising robustness against large disturbance attacks. 

• We propose a novel sampling guidance strategy that constrains the purified image with the denoising prior. Consequently, our proposed method effectively retains the semantic information of the input image when erasing the adversarial attacks. 

The paper is structured as follows: In section II, we reviews the existing literature on adversarial training, adversarial purification approaches and diffusion models. Our proposed approach is described in section III, including the denoising constraint, the diffusion purification, and the novel sampling guidance strategy. We evaluated the proposed approach against various adversarial attacks and compares it with the previous state-of-the-art methods in section IV. The paper concludes with a summary of the main contributions and future work. 

## II. RELATED WORK

## A. Adversarial training

Adversarial training is one of the most successful methods to defend adversarial attacks. It trains a reliable classifier by including adversarial examples during the training process. Subsequently, the classifier is more robustness against adversarial attacks. Madry et al. [4] formulate the earliest adversarial training, which incorporates Projected Gradient Descent (PGD) attacks during the training phrase. Recently, various innovative adversarial training approaches have been designed. Peng et al. [11] enhance the robustness of the classifier by adjusting the CNN architecture. Bai et al. [12] propose Adaptive Smoothing which significantly alleviates the accuracy-robustness trade-off by adaptively adjusting the mixture output of the standard classifier and the robust classifier models. Liu et al. [13] achieve robust classification accuracy on the foundation of a transformer architecture with pretraining weights acquired from a larger dataset. 

## B. Adversarial purification

Adversarial purification is another defensive technique against adversarial attacks that involves preprocessing data using generative models to remove adversarial perturbations. Samangouei et al. [6] propose the defence-GAN based on GAN to generate a clean instance when feeding an adversarial attacked image. Song et al. [7] propose the Pixeldefence based on autoregressive model to purify the adversarial examples by aligning their distribution to the distribution of attackfree images. More Recently, Yoon et al. [9] use a pretrained Noise Conditional Score Networks to purify adversarial examples with Langevin dynamics simulations. Similarly, Nie et al. [8] use a pretrain Denoising Diffusion Probabilistic Models (DDPM) to purify adversarial examples and employe the default Stochastic Differential Equations sampling of the Variance Preserving diffusion model. To enhance data purification, Wang et al. [14] introduce an additional conditional gradient during the sampling process in DDPM. Furthermore, the research in [15] and [16] shows the robustness of diffusion purification. 

## C. Diffusion models

Since DDPM was introduced by Ho et al. [17], it has demonstrated various advantages in the field of image generation, including high sample quality and diversity, and its stable training process. Dhariwal et al. [18] guide the unsupervised diffusion model during the sampling process by introducing gradients from an external classifier. Several graph-to-graph editing methods, such as SDedit [19] and ControlNet [20], are also based on diffusion models. In addition to conditional generation, improvements in both architectures and sampling techniques of diffusion models remain a prominent research focus. Peebles et al. [21] replace the CNN network of the UNet in a diffusion model with a transformer. Rombach et al. [22] use Variational Auto-Encoders to transform image data from pixel space to latent space, significantly reducing computational complexity. To further enhance the efficiency of diffusion models, methods like Denoising Diffusion Implicit Models [23] and DPM-Solver [24] have the capability to reduce the diffusion sampling steps to an acceptable range while ensuring image quality. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/ca18ea8d-2760-406e-9b07-30158fca5f44/1ee3cb320baded930d472e4b42159d31db499509668ee2c705e8c54a0e4567a2.jpg)



Fig. 2. The overview of our approach comprises two components: Constraint Denoiser and Guided Diffusion Purification. We use Constraint Denoiser to preliminarily purify the adversarial example $x _ { a d v }$ and obtain the image $x _ { c d } .$ . Subsequently, we diffuse the image $x _ { c d }$ to the noisy image $x _ { t }$ and then reverse the process to generate the purified image x<sub>0</sub> with our guidance strategy. This guidance strategy is based on aligning the roughly-purified image $\scriptstyle { \hat { x } } _ { 0 }$ with $x _ { c d } .$


## III. METHOD

In this paper, we propose a novel diffusion model-based adversarial purification algorithm, Denoiser-constrained Guided Diffusion Purification (D-GDP), to improve the adversarial defence performance. The flowchart of our approach is illustrated in Fig. 2. To make the guided diffusion purification more reliable, the adversarial image is preprocessed by a denoising network model. It not only provides a more reliable source to derive guidance for improving our diffusion model to erase adversarial perturbations, but it also enhances the efficiency of the diffusion process. In the following, we explain the D-GDP framework in detail. 

## A. Denoised Prior Constraint

It is an effective strategy to provide guidance in a diffusion model to improve its convergence and efficiency. However, in previous diffusion purification approaches, they either lack guidance or directly use adversarial input images as guidance conditions, resulting in poor purification performance. To provide reliable guidance conditions to our adversarial attack purification approach, we propose to use denoised images as the condition to enhance the proposed diffusion model. As illustrated in Fig. 2, a lightweight transformer-based image denoising module is designed to process the adversarial examples so as to derive reliable guidance for the proposed diffusion purification model. Since high frequency noises take a major part of the adversarial perturbations, we train the denoising module by using images containing various low levels of highfrequency noises, as shown in Fig. 4. The denoised prior can provide a reliable cue to compute reliable gradients for the reverse process as well as a better initialisation to improve the efficiency of the model. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/ca18ea8d-2760-406e-9b07-30158fca5f44/f5ca8825d06d7e7084cc4819453b2f6b7892d70e194c2fca98c24e6e75b63e16.jpg)



Fig. 3. The structure of our denoising network to provide a prior for the diffusion model.


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/ca18ea8d-2760-406e-9b07-30158fca5f44/955674cf20f293dee089e7c03901b9a81e6148859345a919a0379988c547aee9.jpg)



Fig. 4. Training process of Constraint Denoiser. We obtain the training input image $x _ { i n p u t }$ by adding low levels of high-frequency noises to the ground truth image x . Then, we optimize the model weights of Constraint Denoiser using gradient descent with MSE loss between the reconstruction images $x _ { r e c o n }$ and $x _ { G T }$


## B. Diffusion Purification with DDPM

The motivation of diffusion purification is that its forward process suppress the adversarial perturbations by adding Gaussian noises and its reverse process erases the attack patterns by aligning restored images to distributions of attack-free images. To achieve this, we deploy the pretrained DDPM model in [18] as our Diffusion Purification model. 

During the diffusion process, noise is gradually added to an image step by step. Assuming that the original image is $x _ { 0 }$ and the diffusion timestep is t, the diffusion process from the image $x _ { 0 }$ to a pure noise image $\boldsymbol { x } _ { T } { \sim } \mathcal { N } ( \boldsymbol { 0 } , \boldsymbol { \mathrm { I } } )$ can be defined as: 

$$
q (x _ {1}, \dots , x _ {T} | x _ {0}) = \prod_ {t = 1} ^ {T} q (x _ {t} | x _ {t - 1})\tag{1}
$$

Following the work of Ho et al. [17], we use a standard Gaussian distribution as the prior distribution, and $q ( x _ { t } | x _ { t - 1 } )$ can be expressed as the following formula: 

$$
q (x _ {t} | x _ {t - 1}) = \mathcal {N} (x _ {t}; \sqrt {\alpha_ {t}} x _ {t - 1}, (1 - \alpha_ {t}) \mathrm{I})\tag{2}
$$

where $\mathcal { N } ( \cdot )$ represents the Gaussian distribution, and $\alpha _ { t }$ is a preset constant associated with t. Combining (1) and (2), we can get: 

$$
q (x _ {t} | x _ {0}) = \mathcal {N} (x _ {t}; \sqrt {\overline {{\alpha}} _ {t}} x _ {0}, (1 - \overline {{\alpha}} _ {t}) \mathrm{I})\tag{3}
$$

where $\overline { { \alpha } } _ { t } = \prod _ { i = 1 } ^ { t } \alpha _ { i }$ . With this formula, we obtain the formula for adding closed-loop noise in the image domain: 

$$
x _ {t} = \sqrt {\overline {{\alpha}} _ {t}} x _ {0} + \sqrt {1 - \overline {{\alpha}} _ {t}} \varepsilon\tag{4}
$$

where $\varepsilon$ is the standard Gaussian noise image of the clean image size. 

The reverse inference process uses the neural network to learn how to reverse diffusion process, and it can be defined as: 

$$
p _ {\theta} (x _ {t - 1} | x _ {t}) = \mathcal {N} (x _ {t - 1}; \mu_ {\theta} (x _ {t}, t), \Sigma_ {\theta})\tag{5}
$$

where $\mu _ { \theta } ( \cdot )$ and $\Sigma _ { \theta }$ is the mean and the variance obtained from the neural network. 

In our method, both diffusion and inverse inference processes are used to purify adversarial examples. During the diffusion process, sufficient Gaussian noise is added to the adversarial example so that the adversarial perturbations become insignificant compared to the added noise level. Further, in the reverse process, the reverse denoising steps erase the adversarial perturbations while denoising the added noise from the forward process, thus transforming the distribution of the restored image to an attack-free image. 

The specific process is shown in Algorithm 1, in which we apply the proposed new guidance strategy. This will be explained in the following subsection. 

Algorithm 1 Denoiser-constrained Guided Diffusion Purification
Input: adversarial image $x_{adv}$ , diffusion timestep $T_c$ Output: purified image $x_0$ which can be classified correctly by classifiers
1: $x_{cd} = \text{ConstraintDenoiser}(x_{adv})$ ;
2: $\varepsilon \sim \mathcal{N}(0, I)$ ;
3: $x_{T_c} = \sqrt{\overline{\alpha}_{T_c}} x_{cd} + \sqrt{1 - \overline{\alpha}_{T_c}} \varepsilon$ ;
4: for $t = T_c$ to 1 do
5: $\hat{x}_0 = \frac{1}{\sqrt{\overline{\alpha}_t}} (x_t - \sqrt{1 - \overline{\alpha}_t} \varepsilon_\theta(x_t, t))$ 6: $\mu, \Sigma \leftarrow \mu_\theta(x_t, t), \Sigma_\theta(x_t, t)$ 7: $g \leftarrow s\nabla_{x_t} \mathcal{D}(x_{cd}, \hat{x}_0)$ 8: $x_{t-1} \sim \mathcal{N}(\mu - \Sigma g, \Sigma)$ 9: end for
10: return $x_0$ . 

## C. Guidance Strategy for Diffusion Purification

Since Dhariwal and Nichol [18] proposed Guided Diffusion, the use of guidance has become a popular technique to introduce additional constraints into the inference process. Given the condition y and the classifier $p ( \boldsymbol { y } | \boldsymbol { x } _ { t } )$ , it is proven by Sohl-Dickstein et al. [25]; Dhariwal and Nichol [18] that: 

$$
p _ {\theta} (x _ {t - 1} | x _ {t}, y) = \mathcal {N} (\mu_ {\theta} + s \sigma_ {t} ^ {2} \nabla_ {x _ {t}} \mathrm{log} p (y | x _ {t}), \Sigma_ {\theta})\tag{6}
$$

where s is a constant that controls the magnitude of the guidance. 

In our method, we use the image $x _ { c d }$ after the denoising network module as the condition and introduce the roughlypurified image $\scriptstyle { \hat { x } } _ { 0 }$ generated in the inference process: 

$$
\hat {x} _ {0} = \frac {1}{\sqrt {\overline {{\alpha}} _ {t}}} \left(x _ {t} - \sqrt {1 - \overline {{\alpha}} _ {t}} \varepsilon_ {\theta} (x _ {t}, t)\right)\tag{7}
$$

where $\varepsilon _ { \boldsymbol { \theta } } ( \cdot )$ represents the output of network. 

Since it is impossible to directly calculate $p ( x _ { c d } | x _ { t } )$ , we perform the following form of transformation to approximate its probability: 

$$
\begin{array}{r} \log p (x _ {c d} | x _ {t}) = \log p (x _ {c d}, \hat {x} _ {0} | x _ {t}) \\ = \log (\frac {1}{Z} e x p (- D (x _ {c d}, \hat {x} _ {0}))) \\ = - \log Z - D (x _ {c d}, \hat {x} _ {0}) \end{array}\tag{8}
$$

where Z is a normalization factor which can be eliminated in the subsequent process, $\mathcal { D } ( \cdot )$ represents the distance function of measuring the similarity between $x _ { c d }$ and $\scriptstyle { \hat { x } } _ { 0 }$ 

In combination with (8), Equation (6) can be rewritten in the following form: 

$$
p _ {\theta} (x _ {t - 1} | x _ {t}, x _ {c d}) = \mathcal {N} (\mu_ {\theta} - s \Sigma_ {\theta} \nabla_ {x _ {t}} \mathcal {D} (x _ {c d}, \hat {x} _ {0}), \Sigma_ {\theta})\tag{9}
$$

We use the negative Structure Similarity Index Measure (- SSIM) as the function of similarity measure $\mathcal { D } ( \cdot )$ . It shows how to use our guidance strategy in Algorithm 1. 

## IV. EXPERIMENTS

## A. Experimental settings

Implement detail For the diffusion model, we utilize the pretrained unconditional ADM [18]. In comparison experiments, we set the diffusion time respace to 200 steps and the diffusion timestep to 25. In the inference process, we apply our guidance strategy to DDPM. Regarding Constraint Denoiser, we employs a 4-level encoder-decoder. From level-1 to level-$^ { 4 , }$ the number of Transformer blocks are {2, 3, 3, 4}, and number of channels are {24, 48, 96, 192}. We train models with AdamW optimizer $( \beta _ { 1 } { = } 0 . 9 , \beta _ { 2 } { = } 0 . 9 9 9$ , weight decay 1e-4) and MSE loss for 300K iterations with the initial learning rate $3 e ^ { - 4 }$ gradually reduced to $1 e ^ { - 6 }$ with the cosine annealing. We train the model using images with various low levels of high-frequency noise, including Gaussian noise, Poisson noise and salt-and-pepper noise. For CIFAR10, we train models with patch size $3 2 \times 3 2$ and batch size 128. For ImageNet, we train models with patch size $1 2 8 \times 1 2 8$ and batch size 16. 

Datasets and benchmark We evaluate our approach on two standard datasets: CIFAR10 [26] and ImageNet [27]. For CIFAR10, we utilize the entire dataset. While for ImageNet, we employ randomly selected 20000 training images as the training dataset and other 5000 images for testing. Regarding the raw classifiers, we use WideResNet [28] with depth of 28 and width of 10 for CIFAR10 and ResNet [29] with depth of 152 for ImageNet. Input images are normalized based on the classifiers’ training settings. 

Adversarial attacks We evaluate our D-GDP against four grey-box attacks on $\ell _ { p } { \mathrm { - n o r m } }$ bounded threat models to show the purification performance. In the setting of greybox attacks, the attacker has full access to the classifier, including its internal structure, training parameters, and output, but is unaware of the preprocessor, the purification model. The attacks include PGD $( \ell _ { \infty } , \epsilon = 8 / 2 5 5 )$ [4], AutoAttack $( \ell _ { \infty } , \epsilon = 8 / 2 5 5 )$ [30], Fast Gradient Sign Method (FGSM, $\ell _ { \infty } , \epsilon = 8 / 2 5 5 )$ [31] and C&W $( \ell _ { 2 } , \epsilon = 1 0 )$ [32]. Besides, due to the stochasticity introduced in the diffusion and denoising processes, we employ a strong adapt attack, Backward Pass Differentiable Approximation + Expectation Over Transformation (BPDA+EOT) $( \ell _ { \infty } , \epsilon = 8 / 2 5 5 )$ [33] [34], to ensure a fair comparison with other diffusion purification methods. All the above attack settings follow those of previous purification methods [9] [14]. 

FGSM [31] is the earliest gradient-based attack method, which perturbs the input image once along the gradient direction of the classifier loss. The adversarial perturbations generated by this attack are the most obvious among classic white-box attacks. 

PGD [4] is an advanced gradient-based attack that applies projection processing to input images and iteratively perturbs the images along the gradient direction of the classifier loss to generate more aggressive adversarial examples. PGD is a classic adversarial attack that widely used to evaluate the performance of defence methods. 

AutoAttack [30] is a powerful set of parameter-free attacks that has become the standard adversarial robustness benchmark for evaluating highly reliable adversarial defence strategies. The standard version of AutoAttack for defence strategies consists of a series of challenging attacks, including variants of PGD, FAB, and Square Attack. 

C&W [32] is a highly effective optimization-based attack that transforms adversarial example generation problems into optimization problems with specific loss functions. By optimizing the loss functions, C&W attacks can generate inconspicuous perturbations that can mislead classifiers with high confidence. 

BPDA [33], designed to address non-differentiable preprocessing, can evaluate whether a preprocessing defence method relies on gradient confusion. EOT [34] which computes the expectation of multiple random transformations as the gradient of a random function, can deal with the randomness in the defence. $\mathrm { \Delta B P D A + E O T }$ , is often used to evaluate adversarial purification methods with randomness. 

## B. Comparison of Robustness against Grey-Box Attacks

In this section, we evaluate the performance of our approach against four grey-box attacks. In addition to PGD attack and AutoAttack which are usually used for evaluation, we choose FGSM and C&W attack to further evaluate the defence performance of our method and other diffusion purification methods, DiffPure [8] and GDMP [14]. Standard accuracy and robust accuracy are used as the evaluation metrics to show the performance of the defence methods. Standard accuracy assesses the defence method’s performance on clean data and is evaluated across the entire test set. Robust accuracy evaluates the classification performance against adversarial examples generated by attacks. The comparison results on CIFAR10 and ImageNet are shown in Table I and Table II. The best results in these tables are highlighted in bold font. 

As indicated in Table I and Table II, Our method demonstrates higher robust accuracy than the benchmark methods and has comparable standard accuracy. On CIFAR10, our approach surpasses the average value of other methods by nearly 3% in robust accuracy. On ImageNet, our approach achieves an average accuracy improvement of 2.5% compared to other methods against different attacks and increases the accuracy by up to 3% in AutoAttack, PGD and C&W attacks. The high standard and robust accuracy both show that our method can achieve excellent performance with the assistance of our Constraint Denoiser and guidance strategy. 


TABLE I



THE ACCURACY RESULT OF WIDERESNET28-10 CLASSIFIER AGAINST DIFFERENT GREY-BOX ATTACKS ON CIFAR10, COMPARED WITH OTHER DIFFUSION PURIFICATION DEFENCE METHODS.


<table><tr><td rowspan="2">Models</td><td colspan="6">Accuracy(%) ↑</td></tr><tr><td>Standard</td><td>AutoAttack</td><td>PGD</td><td>FGSM</td><td>C&amp;W</td><td>Average</td></tr><tr><td>Raw Classifier</td><td>96.21</td><td>0.00</td><td>0.84</td><td>52.19</td><td>3.19</td><td>14.06</td></tr><tr><td>GDMP [14]</td><td>89.47</td><td>88.03</td><td>88.12</td><td>85.18</td><td>88.63</td><td>87.49</td></tr><tr><td>DiffPure [8]</td><td>89.85</td><td>89.04</td><td>88.86</td><td>87.47</td><td>89.32</td><td>88.67</td></tr><tr><td>D-GDP(ours)</td><td>94.08</td><td>93.10</td><td>92.76</td><td>87.83</td><td>93.22</td><td>91.73</td></tr></table>


TABLE II



THE ACCURACY RESULT OF RESNET152 CLASSIFIER AGAINST DIFFERENT GREY-BOX ATTACKS ON IMAGENET, COMPARED WITH OTHER DIFFUSION PURIFICATION DEFENCE METHODS.


<table><tr><td rowspan="2">Models</td><td colspan="6">Accuracy(%) ↑</td></tr><tr><td>Standard</td><td>AutoAttack</td><td>PGD</td><td>FGSM</td><td>C&amp;W</td><td>Average</td></tr><tr><td>Raw Classifier</td><td>82.72</td><td>0.00</td><td>0.48</td><td>48.10</td><td>0.00</td><td>12.15</td></tr><tr><td>GDMP [14]</td><td>74.82</td><td>73.74</td><td>72.80</td><td>70.94</td><td>74.32</td><td>72.95</td></tr><tr><td>DiffPure [8]</td><td>76.44</td><td>75.04</td><td>73.38</td><td>70.82</td><td>75.44</td><td>73.67</td></tr><tr><td>D-GDP(ours)</td><td>79.56</td><td>78.32</td><td>76.72</td><td>72.02</td><td>78.14</td><td>76.30</td></tr></table>

## C. Comparison ofRobustness against Strong Adaptive Attacks


TABLE III



THE ACCURACY RESULT OF DIFFERENT CLASSIFIER AGAINST BPDA+EOT ATTACK ON CIFAR10, COMPARED WITH OTHER DIFFUSION PURIFICATION DEFENCE METHODS. THE RESULTS BORROWED FROM THE REFERENCES ARE MARKED WITH ∗.


<table><tr><td rowspan="2">Models</td><td colspan="2">Accuracy(%) ↑</td><td rowspan="2">Architecture</td></tr><tr><td>Standard</td><td>Robust</td></tr><tr><td>Pixeldefend [35]*</td><td>95.00</td><td>9.00</td><td>ResNet62</td></tr><tr><td>Me-net [36]*</td><td>94.80</td><td>40.80</td><td>ResNet18</td></tr><tr><td>Hill et al. [37]*</td><td>84.12</td><td>54.90</td><td>WRN28-10</td></tr><tr><td>ADP [9]*</td><td>86.14</td><td>70.01</td><td>WRN28-10</td></tr><tr><td>DiffPure [8]</td><td>89.85</td><td>81.84</td><td>WRN28-10</td></tr><tr><td>GDMP [14]</td><td>89.47</td><td>79.83</td><td>WRN28-10</td></tr><tr><td>Purify++ [38]*</td><td>89.91</td><td>83.33</td><td>WRN28-10</td></tr><tr><td>D-GDP(ours)</td><td>94.08</td><td>88.67</td><td>WRN28-10</td></tr></table>

In this section, we conduct further evaluation of our defence method against strong adaptive attacks. Considering the randomness and multiple iterations in the diffusion purification process, we apply BPDA+EOT [33] [34] for a fairness evaluation. Note that, due to the high computational cost of applying strong adaptive attacks, we evaluate the robustness of our method on a fixed subset of 512 randomly selected images from CIFAR10 test set, as in DiffPure [8]. Similarly, we use standard accuracy and robust accuracy as the evaluation metrics to show the performance of the defence methods. The comparison result against BPDA+EOT attack is shown in Table III. 

As shown in Table III, our method surpasses the highest values of other defence methods by 5% in robust accuracy. The experiment result shows that the defence performance of our method outperforms other adversarial purification methods against BPDA+EOT attack and our method does not rely on gradient confusion and randomness to defense against adversarial attacks. 

## D. Comparison of diffusion timestep


TABLE IV



THE DIFFUSION TIMESTEP OF DIFFERENT DIFFUSION PURIFICATION METHODS ON CIFAR10 AND IMAGENET.


<table><tr><td>Model</td><td>Diffusion Timesteps ↓</td><td>Datasets</td></tr><tr><td>GDMP [14]</td><td>4×36</td><td>CIFAR10</td></tr><tr><td>DiffPure [8]</td><td>100</td><td>CIFAR10</td></tr><tr><td>D-GDP(ours)</td><td>25</td><td>CIFAR10</td></tr><tr><td>GDMP [14]</td><td>1×45</td><td>ImageNet</td></tr><tr><td>DiffPure [8]</td><td>150</td><td>ImageNet</td></tr><tr><td>D-GDP(ours)</td><td>25</td><td>ImageNet</td></tr></table>

In this section, we present a comparison of diffusion timesteps for purifying an image between our method and other diffusion purification methods on CIFAR10 and ImageNet. As illustrated in Table IV, our method employs a lesser number of steps in contrast to the other two methods, showing that our method achieve a higher purification efficiency with the help of the denoising prior constraint. 

## E. Ablation Experiments

In this section, the effectiveness of Constraint Denoiser and the novel guidance strategy, which are two of the key components of our approach, are evaluated. Additionally, we evaluate the impact of different diffusion timestep on our approach. 

Ablation of Modules Firstly, we evaluate Constraint Denoiser and the novel guidance strategy by comparing our proposed approach (D-GDP) with three approach, which are the method that only uses Constraint Denoiser (D), the method that only uses Diffusion Purification (DP) and the method that uses Diffusion Purification with Constraint Denoiser together (D-DP). We employ the same metrics as in section IV-B to compare the performance of several approaches on CIFAR10 and ImageNet. 

As observed in Table V, compared to D and DP, D-DP achieves further robustness improvement, indicating that Constraint Denoiser is beneficial for the diffusion purification methods. Moreover, after we apply our proposed guidance method to the diffusion purification process with the denoised prior, our diffusion purification method achieves better robustness performance. On CIFAR10 and ImageNet, the average accuracy of our method is 2.5% and 1.5% higher than the accuracy of D-DP, respectively. This result demonstrates that our proposed guidance strategy contributes to the improvement of robustness performance based on the denoised prior. 


TABLE V



THE ABLATION EXPERIMENTS RESULT OF CLASSIFIERS AGAINST DIFFERENT GREY-BOX ATTACKS ON CIFAR10 AND IMAGENET. THE RAW CLASSIFIERS ON CIFAR10 AND IMAGENET ARE WIDERESNET28-10 AND RESNET152, RESPECTIVELY. D REPRESENTS THE CONSTRAINT DENOISER MODULE, DP REPRESENTS THE DIFFUSION PURIFICATION MODULE, AND G REPRESENTS THE GUIDANCE STRATEGY


<table><tr><td rowspan="2">Models</td><td colspan="3">Ablation Module</td><td colspan="6">Accuracy(%) ↑</td><td rowspan="2">Datasets</td></tr><tr><td>D</td><td>DP</td><td>G</td><td>Standard</td><td>AutoAttack</td><td>PGD</td><td>FGSM</td><td>C&amp;W</td><td>Average</td></tr><tr><td>Raw Classifier</td><td></td><td></td><td></td><td>96.21</td><td>0.00</td><td>0.84</td><td>52.19</td><td>3.19</td><td>14.06</td><td>CIFAR10</td></tr><tr><td>D</td><td>√</td><td></td><td></td><td>94.25</td><td>72.87</td><td>68.40</td><td>59.87</td><td>77.73</td><td>69.72</td><td>CIFAR10</td></tr><tr><td>DP</td><td></td><td>√</td><td></td><td>91.88</td><td>90.16</td><td>89.88</td><td>84.80</td><td>90.55</td><td>88.85</td><td>CIFAR10</td></tr><tr><td>D-DP</td><td>√</td><td>√</td><td></td><td>92.08</td><td>90.34</td><td>90.13</td><td>85.62</td><td>90.87</td><td>89.24</td><td>CIFAR10</td></tr><tr><td>D-GDP</td><td>√</td><td>√</td><td>√</td><td>94.08</td><td>93.10</td><td>92.76</td><td>87.83</td><td>93.22</td><td>91.73</td><td>CIFAR10</td></tr><tr><td>Raw Classifier</td><td></td><td></td><td></td><td>82.72</td><td>0.00</td><td>0.48</td><td>48.1</td><td>0.00</td><td>12.15</td><td>ImageNet</td></tr><tr><td>D</td><td>√</td><td></td><td></td><td>81.36</td><td>19.60</td><td>12.84</td><td>46.36</td><td>45.32</td><td>31.03</td><td>ImageNet</td></tr><tr><td>DP</td><td></td><td>√</td><td></td><td>77.90</td><td>76.70</td><td>74.8</td><td>69.92</td><td>76.58</td><td>74.50</td><td>ImageNet</td></tr><tr><td>D-DP</td><td>√</td><td>√</td><td></td><td>78.13</td><td>76.93</td><td>75.12</td><td>70.36</td><td>76.71</td><td>74.78</td><td>ImageNet</td></tr><tr><td>D-GDP</td><td>√</td><td>√</td><td>√</td><td>79.56</td><td>78.32</td><td>76.72</td><td>72.02</td><td>78.14</td><td>76.30</td><td>ImageNet</td></tr></table>

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/ca18ea8d-2760-406e-9b07-30158fca5f44/2d13ca1ea227cf8b98c8dc6718c6c6764598a6dc2e45c31a0caae996fa3073f0.jpg)



Fig. 5. The line charts of robust accuracy against different attacks for each diffusion timestep. (Up) The accuracy line on CIFAR10. (Down) The accuracy line on ImageNet.


Ablation of Diffusion Timestep We further explore the influence of the diffusion timestep on the robustness performance of our approach against grey-box attacks on CIFAR10 and ImageNet. We use line charts of the accuracy against different attacks in Fig. 5 to visually display the variation of accuracy with diffusion timestep. 

As depicted in Fig. 5, the accuracy of our approach exhibits a gradual ascent before reaching its zenith around 25 steps, followed by a gradual decline. Therefore, we designate the diffusion timestep as 25 in our final implement. This observation is consistent with the principle of diffusion purification: the optimal diffusion timestep can submerge adversarial perturbations and improve accuracy, while excessive diffusion timestep may ultimately lead to the elimination of original image information and a decrease in accuracy. 

## V. CONCLUSIONS

In this paper, we propose D-GDP, a diffusion purification framework that integrates a diffusion model with a universal denoising module, which embeds a reliable constraint to the guidance. This ensures that the diffusion purification achieves better performance with fewer diffusion steps. Additionally, we apply our novel guidance strategy in the diffusion purification process, which becomes more effective to preserve semantics from the original image. In comparison to other state-of-the-art diffusion purification methods, D-GDP exhibits superior performance in terms of the robustness of image classifiers on CIFAR10 and ImageNet. 

Despite its excellent performance, our method has two major limitations: (i) the architecture used as our denoising module is simple. Thus, it could be better to design a more effective denoising module to filter the adversarial perturbation, and (ii) our guidance strategy only calculates an extra gradient approximately. In future work, it could be better to adopt more rigorous reasoning to design the guidance strategy. 



[1] C. Szegedy, W. Zaremba, I. Sutskever, J. Bruna, D. Erhan, I. J. Goodfellow, and R. Fergus, “Intriguing properties of neural networks,” in International Conference on Learning Representations, 2014. 





[2] K. Eykholt, I. Evtimov, E. Fernandes, B. Li, A. Rahmati, C. Xiao, A. Prakash, T. Kohno, and D. Song, “Robust physical-world attacks on deep learning visual classification,” in Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 1625–1634, 2018. 





[3] M. Sharif, S. Bhagavatula, L. Bauer, and M. K. Reiter, “Accessorize to a crime: Real and stealthy attacks on state-of-the-art face recognition,” in Proceedings of the 2016 acm sigsac conference on computer and communications security, pp. 1528–1540, 2016. 





[4] A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu, “Towards deep learning models resistant to adversarial attacks,” in International Conference on Learning Representations, 2018. 





[5] C. Laidlaw, S. Singla, and S. Feizi, “Perceptual adversarial robustness: Defense against unseen threat models,” arXiv preprint arXiv:2006.12655, 2020. 





[6] P. Samangouei, M. Kabkab, and R. Chellappa, “Defense-gan: Protecting classifiers against adversarial attacks using generative models,” in International Conference on Learning Representations, 2018. 





[7] Y. Song, T. Kim, S. Nowozin, S. Ermon, and N. Kushman, “Pixeldefend: Leveraging generative models to understand and defend against adversarial examples,” in International Conference on Learning Representations, 2018. 





[8] W. Nie, B. Guo, Y. Huang, C. Xiao, A. Vahdat, and A. Anandkumar, “Diffusion models for adversarial purification,” in International Conference on Machine Learning, vol. 162, pp. 16805–16827, 2022. 





[9] J. Yoon, S. J. Hwang, and J. Lee, “Adversarial purification with scorebased generative models,” in International Conference on Machine Learning, pp. 12062–12072, PMLR, 2021. 





[10] J. Sohl-Dickstein, E. Weiss, N. Maheswaranathan, and S. Ganguli, “Deep unsupervised learning using nonequilibrium thermodynamics,” in International conference on machine learning, pp. 2256–2265, PMLR, 2015. 





[11] S. Peng, W. Xu, C. Cornelius, M. Hull, K. Li, R. Duggal, M. Phute, J. Martin, and D. H. Chau, “Robust principles: Architectural design principles for adversarially robust cnns,” in British Machine Vision Conference, 2023. 





[12] Y. Bai, B. G. Anderson, A. Kim, and S. Sojoudi, “Improving the accuracy-robustness trade-off of classifiers via adaptive smoothing,” arXiv preprint arXiv:2301.12554, 2023. 





[13] C. Liu, Y. Dong, W. Xiang, X. Yang, H. Su, J. Zhu, Y. Chen, Y. He, H. Xue, and S. Zheng, “A comprehensive study on robustness of image classification models: Benchmarking and rethinking,” arXiv preprint arXiv:2302.14301, 2023. 





[14] J. Wang, Z. Lyu, D. Lin, B. Dai, and H. Fu, “Guided diffusion model for adversarial purification,” arXiv preprint arXiv:2205.14969, 2022. 





[15] N. Carlini, F. Tramer, K. D. Dvijotham, L. Rice, M. Sun, and J. Z. Kolter, “(certified!!) adversarial robustness for free!,” in International Conference on Learning Representations, 2022. 





[16] Z. Chen, K. Jin, J. Wang, W. Nie, M. Liu, A. Anandkumar, B. Li, and D. Song, “Densepure: Understanding diffusion models towards adversarial robustness,” in Workshop on Trustworthy and Socially Responsible Machine Learning, NeurIPS 2022, 2022. 





[17] J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic models,” Advances in neural information processing systems, vol. 33, pp. 6840– 6851, 2020. 





[18] P. Dhariwal and A. Nichol, “Diffusion models beat gans on image synthesis,” Advances in neural information processing systems, vol. 34, pp. 8780–8794, 2021. 





[19] C. Meng, Y. Song, J. Song, J. Wu, J.-Y. Zhu, and S. Ermon, “Sdedit: Image synthesis and editing with stochastic differential equations,” arXiv preprint arXiv:2108.01073, 2021. 





[20] L. Zhang, A. Rao, and M. Agrawala, “Adding conditional control to text-to-image diffusion models,” in Proceedings of the IEEE/CVF International Conference on Computer Vision, pp. 3836–3847, 2023. 





[21] W. Peebles and S. Xie, “Scalable diffusion models with transformers,” in Proceedings of the IEEE/CVF International Conference on Computer Vision, pp. 4195–4205, 2023. 





[22] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, “Highresolution image synthesis with latent diffusion models,” in Proceedings ofthe IEEE/CVF conference on computer vision and pattern recognition, pp. 10684–10695, 2022. 





[23] J. Song, C. Meng, and S. Ermon, “Denoising diffusion implicit models,” in International Conference on Learning Representations, 2021. 





[24] C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li, and J. Zhu, “Dpm-solver: A fast ode solver for diffusion probabilistic model sampling in around 10 steps,” Advances in Neural Information Processing Systems, vol. 35, pp. 5775–5787, 2022. 





[25] J. Sohl-Dickstein, E. Weiss, N. Maheswaranathan, and S. Ganguli, “Deep unsupervised learning using nonequilibrium thermodynamics,” in International conference on machine learning, pp. 2256–2265, PMLR, 2015. 





[26] A. Krizhevsky, “Learning multiple layers of features from tiny images,” 2009. 





[27] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, “Imagenet: A large-scale hierarchical image database,” in Conference on Computer Vision and Pattern Recognition, pp. 248–255, 2009. 





[28] S. Zagoruyko and N. Komodakis, “Wide residual networks,” in Proceedings of the British Machine Vision Conference 2016, BMVC 2016, York, UK, September 19-22, 2016, 2016. 





[29] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 770–778, 2016. 





[30] F. Croce and M. Hein, “Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks,” in International conference on machine learning, pp. 2206–2216, PMLR, 2020. 





[31] I. J. Goodfellow, J. Shlens, and C. Szegedy, “Explaining and harnessing adversarial examples,” in International Conference on Learning Representations, 2015. 





[32] N. Carlini and D. Wagner, “Towards evaluating the robustness of neural networks,” in 2017 ieee symposium on security and privacy (sp), pp. 39– 57, Ieee, 2017. 





[33] A. Athalye, N. Carlini, and D. Wagner, “Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples,” in International conference on machine learning, pp. 274–283, PMLR, 2018. 





[34] A. Athalye, L. Engstrom, A. Ilyas, and K. Kwok, “Synthesizing robust adversarial examples,” in International conference on machine learning, pp. 284–293, PMLR, 2018. 





[35] Y. Song, T. Kim, S. Nowozin, S. Ermon, and N. Kushman, “Pixeldefend: Leveraging generative models to understand and defend against adversarial examples,” in International Conference on Learning Representations, 2018. 





[36] Y. Yang, G. Zhang, Z. Xu, and D. Katabi, “Me-net: Towards effective adversarial robustness with matrix estimation,” in International Conference on Machine Learning, vol. 97, pp. 7025–7034, 2019. 





[37] M. Hill, J. C. Mitchell, and S. Zhu, “Stochastic security: Adversarial defense using long-run dynamics of energy-based models,” in International Conference on Learning Representations 2021, 2021. 





[38] B. Zhang, W. Luo, and Z. Zhang, “Purify++: Improving diffusionpurification with advanced diffusion models and control of randomness,” arXiv preprint arXiv:2310.18762, 2023. 

