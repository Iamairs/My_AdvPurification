# Adversarial Examples are Misaligned in Diffusion Model Manifolds

Peter Lorenz ITWM Fraunhofer Heidelberg University 

Ricard Durall ITWM Fraunhofer 

Janis Keuper IMLA, Offenburg University University of Mannheim 

Abstract—In recent years, diffusion models (DMs) have drawn significant attention for their success in approximating data distributions, yielding state-of-the-art generative results. Nevertheless, the versatility of these models extends beyond their generative capabilities to encompass various vision applications, such as image inpainting, segmentation, adversarial robustness, among others. This study is dedicated to the investigation of adversarial attacks through the lens of diffusion models. However, our objective does not involve enhancing the adversarial robustness of image classifiers. Instead, our focus lies in utilizing the diffusion model to detect and analyze the anomalies introduced by these attacks on images. To that end, we systematically examine the alignment of the distributions of adversarial examples when subjected to the process of transformation using diffusion models. The efficacy of this approach is assessed across CIFAR-10 and ImageNet datasets, including varying image sizes in the latter. The results demonstrate a notable capacity to discriminate effectively between benign and attacked images, providing compelling evidence that adversarial instances do not align with the learned manifold of the DMs. 

## I. INTRODUCTION

A longstanding problem of deep learning (DL) is the vulnerability to adversarial examples [1], [2]. These instances are maliciously crafted by introducing imperceptible perturbations to natural examples, inducing in this way erroneous predictions in DL models, such as misclassifications. 

Given the potential security threats posed by the lack of adversarial robustness in real-world applications, substantial efforts have been dedicated to developing defenses against adversarial examples. Various strategies have been explored, including addressing obfuscated gradients [3], adversarial training (AT) [4], [5], [6], image denoising [7], [8], and certified defences [9], [10], [11]. 

The exploration of adversarial attacks on larger image dimensions is progressing rapidly, as evidenced by recent studies [6], [12], [13]. This progress is particularly focused on enhancing transferability to broaden their scope of application. In contrast, defenses [14], [15] targeting adversarial examples [16], [17] concentrate on adjusting input or hyperparameters during test-time. However, these methods are restricted by computational demands, limiting their effectiveness to smaller image sizes (resolutions), such as CIFAR-10 [18]. Common defense methods are certifiable robustness [20], randomized smoothing [21], and adversarial training [16]. Consequently, supervised learning defense methods are more successful on larger image sizes but only show a proof-of-concept of the detection capabilities rather than being a defense. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/9958b12d-633f-4722-8c26-d113990cab08/304d569814144349b8d49ef94cb6d98d9045858d602153585a67b6b9fea6b5b1.jpg)



Fig. 1: Illustration of the difference between an adversarial and a benign sample when subjected to the transformation process. $p _ { a } ( { \pmb x } )$ represents the distribution of adversarial images, while $p _ { b } ( { \pmb x } )$ represents the distribution of benign images. Using the inversion and reversion process of a pre-trained DDIM [19], $\scriptstyle { \mathbf { \mathcal { x } } } _ { a }$ and $\scriptstyle { \mathbf { { \mathit { x } } } } _ { b }$ become $ { \boldsymbol { { x } } } _ { a } ^ { \prime }$ and $\begin{array} { r } { \pmb { x } _ { b } ^ { \prime } , } \end{array}$ respectively. These transformed counterparts now belong to distinct distributions, namely $p _ { a } ^ { \prime } ( { \pmb x } )$ and $p _ { b } ^ { \prime } ( { \pmb x } )$ , characterized by a significantly reduced overlap. Therefore, this results in a distinct representation of adversarial samples compared to benign samples.


Diffusion models (DMs) have emerged as a powerful family of generative models, with Denoising Diffusion Probabilistic Models (DDPMs) [22], [23] standing as pioneers in this field. DDPMs have set up a new paradigm in image generation, showcasing a robust capability to produce high-quality images [24]. Another important model is the Denoising Diffusion Implicit Model (DDIM) [19], known for speeding up the generation and improving sample quality. Recently, DMs have found applications within the adversarial attack domain. In particular, Nie et al. [25] developed a DM-based method to purify the input images, i.e., removal of noise or adversarial perturbations, from adversarial examples before entering a classifier. Expanding upon this, a recent study by Chen et al. [26] introduces a generative classifier constructed from a pretrained DM, achieving a high level of robust accuracy against norm-bounded adversarial perturbations. 

However, the aforementioned approaches concentrate on perfectly purified images. In this paper, we investigate the impact of adversarial examples after transforming the inverse and reverse processes. As opposed to purification methods, the transformation does not have to be perfect. The hypothesis behind this is that transformed adversarial images yield a certain pattern (fingerprint) resulting from a shift in the manifold learned by the DM on the benign distribution. A similar effect has been observed in Generative Adversarial Networks (GANs) [27]. Our objective is to undertake a similar investigation for DMs, requiring the data to transform a pretrained DM (see fig. 1). The input image, represented by x, undergoes an inversion process, mapping it to the noise vector x<sub>T</sub> in the noise space N (0, I). This mapping is utilized as an initialization for the subsequent process known as reverse, wherein the denoising of the image occurs from the latent space back to its original image domain. This transformation offers a reliable pipeline for differentiating between attacked and benign images. By training a simple binary off-the-shelf classifier on the transformed samples, it becomes possible to detect adversarial examples with ease. To evaluate the effectiveness of the detector, we take the ImageNet [28] and various white-box (WB) and black-box (BB) attacks, each characterized by different hyperparameters. 

Our main contributions can be summarized as follows: 

● We utilize the diffusion model transformation process applied to both adversarial and benign samples, enabling the discrimination between attacked and benign samples. This investigation includes a broad spectrum of image sizes. 

● The employed classifier demonstrates the ability to effectively distinguish between multiple types of attacks. This implies a discerning capacity to identify not only whether an image has been subjected to an attack, but also the specific nature of the attack itself. 

● We explore the transferability of the detector by assessing its performance on other transformed images. 

## II. RELATED WORK

In this section, we introduce adversarial attacks and defenses, and finally, we outline the contribution of DMs to adversarial robustness. 

## A. Adversarial Attacks

Convolutional neural networks are known to be susceptible to adversarial attacks, i.e. small perturbations of the input images that are optimized to fool the network’s decision. In general, we have two groups of attacks: white-box attacks (full knowledge of the model) and black-box (only knowing the model’s input). 

For the white-box attacks, there are two prominent gradientbased methods: Fast Gradient Sign Method (FGSM) [2] and Projected Gradient Descent (PGD) [4]. This includes variations on the latter, such as Masked PGD [29]. Both work by taking the sign of the gradient of the loss with respect to the input data and using it to craft the adversarial perturbation. The FGSM is a one-step method that perturbs the input just once. On the other hand, PGD is an iterative method that involves multiple iterations to find the adversarial perturbation. Furthermore, the optimization-based attack, Carlini-Wagner (CW) [30], is an aiming to find the minimum perturbation while ensuring the perturbed data is misclassified with high confidence. Other sophisticated attacks are AutoAttack (AA) [31] standardizes adversarial training. DeepFool (DF) [32] computes the minimal perturbations required to misclassify an example by projecting the sample onto a hyperplane and finding the closest decision boundary. DiffAttack [13] is a novel attack that leverages DMs to craft imperceptible and transferable adversarial perturbations. 

For the black-box attacks: The NES (Natural Evolution Strategies) [33] attack is a gradient-free optimization method. It operates by perturbing the input data and observing the model’s response to these perturbations, without directly computing gradients. On the other hand, the Bandits attack [34] is an optimization-based black-box attack that aims to find the most effective perturbation by treating the adversarial example generation as a sequential decision-making process. It formulates the attack as a multi-armed bandit problem, where the goal is to find the best arm (perturbation) that maximizes the model’s loss. As for the Square attack [35], it is a score-based black-box attack that is part of the AutoAttack framework. This attack perturbs the input data using random square-shaped perturbations to find adversarial examples. 

## B. Adversarial Defenses

In recent years, a variety of strategies have emerged to defend against adversarial attacks. Initially, defenses focused on supervised methods for detecting adversarial examples. Then, adversarial training gained popularity as another supervised learning approach. Later, more robust defenses have been developed to counter adaptive attacks [15]. More recently, there has been a shift towards exploring defenses that are adaptive at test-time, as highlighted in the study by Croce et al. [17]. However, adversarial defenses are always one step behind adversarial attacks, since adversarial attacks have a strong ability to transfer effectively across datasets and models. Adversarial Detection presents a computationally efficient alternative to adversarial training, focusing on distinguishing adversarial examples from benign ones to mitigate misclassifications. One notable approach is Spectral Defense [36], which analyzes the frequency domain representation of input images and feature maps to identify adversarial attacks. By leveraging the magnitude spectrum and phase of Fourier coefficients, this method achieves high detection rates. Another one is multiLID [37] which is an improvement of the LID (Local Intrinsic Dimensionality) [38], [39] in terms of detection rates. CD-VAE (Class-Dependent Variational Auto-Encoder) [40] offers an alternative approach by training a variational auto-encoder to extract class-dependent information from images, enhancing adversarial detection. CD-VAE consistently outperforms traditional approaches, including Kernel Density (KD) [41], LID [38], and Mahalanobis distance (M-D) [42], providing valuable insights into the realm of adversarial attack detection. 

Adversarial Training (AT) [4], [5], [43] might be the most effective method, which trains neural networks using adversarial augmented data. Noteworthy benchmark leaderboards, such as ARES-Bench and RobustBench, are actively tracking advancements in this area. There is a need to address the trade-off between accuracy and resilience against adversarial examples [44]. Despite their popularity, these models often demonstrate robustness primarily to specific attacks they are trained against, exhibiting limited generalization ability to unforeseen threats, as highlighted in [45], [46]. 

Defenses at Test-time differ from the aforementioned static defense methods (detection and adversarial training) as their inputs and parameters adapt during inference. To adapt the defense parameters, Croce et al. [17] evaluate optimizationbased methods. The study reveals considerable difficulty in defending at test-time, with observed accuracy drops of up to 0%. The evaluation compromises: I) Obfuscated gradients [3] where BPDA (Backward Pass Differentiable Approximation) can be used to attack non-differentiable preprocessing-based defenses. II) Randomness: The inclusion of randomized elements, such as Expectation over Transformation (EoT) [14], increases the cost for attackers. This is significant because attacks usually presume a global perspective on the input image. 

Transferability of Adversarial Examples [47] across different model architectures or training datasets is the ability that makes these attacks so effective. The transferability property of adversarial examples makes black-box attacks a powerful methodology, even in cases where the attacker has limited knowledge of the victim network. Furthermore, it is an area of active research that continuously seeks to improve transferability via new methodologies such as mitigating attention shift [48], translation invariant attacks [49], tune variance [50], more fine-grained perturbations through diffusion models like DiffAttack [13], and direction tuning [51]. In contrast, defense strategies focus on adapting during test-time. This adaptation is necessitated by the computational complexity involved in dealing with smaller images. In comparison, there are only a few defenses to aim to mitigate transferability, and if they focus on scaled datasets, i.e. [52] or examined in [17]. At this end, attackers have an easier role because they only have to lead to misclassification to be successful, whereas defenders also need to keep up the correct prediction. 

## C. Diffusion Models for Adversarial Robustness

DMs have been applied within the domain of adversarial robustness, demonstrating their efficacy and versatility in addressing challenges related to the security and resilience of systems against adversarial attacks. The DiffPure approach [25] utilizes DMs to purify adversarial perturbations. This purification process involves the addition of Gaussian noises to input images, followed by the denoising of the images. Recently, Yang et al.[53] claim that Diffpure is still not that protective against unseen threats. One potential explanation for this issue is the continued emphasis on discriminative classifiers, which may not capture the underlying structure of the data distribution. DMs have more accurate score estimation in the whole data space, where they explore a DM itself as a robust classifier. Moreover, DMs can also contribute to improving the certified robustness in conjunction with randomized smoothing [20]. Besides, the utilization of data generated by DMs has demonstrated an improvement in the performance of adversarial training [43], [54]. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/9958b12d-633f-4722-8c26-d113990cab08/57b9c1f162c588d09d5f43d3b9fc67228eed70b4e29f0a8efd3552ec342d55ac.jpg)



Fig. 2: Illustration from the data generation over the transformation through a pre-trained DDIM to train a binary classifier C. Adversarial and benign samples are separately transformed. The transformation implies that the input image x<sub>0</sub> is first gradually inverted into a noise image $\mathbf { x } _ { T }$ using DDIM inversion [19], and then it is denoised step by step until the transformed $\mathbf { x } _ { \mathrm { 0 } } ^ { \prime }$ is obtained, as illustrated in eq. (9).


## III. METHOD

In this section, we begin with reviewing DDPMs, and the inverse and reverse process of the DDIM [19]. Then, we present details of our method and how to capture the adversarial attack fingerprints. 

## A. Prelimaries

Denoising Diffusion Probabilistic Model (DDPM) is initially proposed in [22], inspired by non-equilibrium thermodynamics. This innovation has marked a significant advancement in image generation, yielding noteworthy results [23], [55], [56], [57]. DDPMs define a Markov chain of diffusion steps, progressively introducing Gaussian noise to the data. This iterative process continues until the data transforms, ultimately converging into an isotropic Gaussian distribution. This defines the forward process of DMs as: 

$$
q \left(\boldsymbol {x} _ {t} \mid \boldsymbol {x} _ {t - 1}\right) = \mathcal {N} \left(\boldsymbol {x} _ {t}; \sqrt {\frac {\alpha_ {t}}{\alpha_ {t - 1}}} \boldsymbol {x} _ {t - 1}, \left(1 - \frac {\alpha_ {t}}{\alpha_ {t - 1}}\right) \mathbf {I}\right),\tag{1}
$$

in which $\mathbf { \Delta } _ { \mathbf { \mathcal { X } } _ { t } }$ denotes the noisy image at the t-th step and let ${ \alpha } _ { 1 } , \ldots , { \alpha } _ { T } \in ( 0 , 1 ] ^ { T }$ be a predetermined decreasing schedule, where $T$ represents the total number of steps. An essential property conferred by the Markov chain is the direct derivation of $x _ { t }$ from $x _ { 0 } ,$ , as follows: 

$$
q \left(\boldsymbol {x} _ {t} \mid \boldsymbol {x} _ {0}\right) = \mathcal {N} \left(\boldsymbol {x} _ {t}; \sqrt {\alpha_ {t}} \boldsymbol {x} _ {0}, (1 - \alpha_ {1}) \mathbf {I}\right),\tag{2}
$$

Next, the models are trained to reverse this diffusion process, enabling the generation of samples from the noise—a process termed the reverse process. The reverse process in [23] is also defined as a Markov chain: 

$$
p _ {\theta} \left(\boldsymbol {x} _ {t - 1} \mid \boldsymbol {x} _ {t}\right) = \mathcal {N} \left(\boldsymbol {x} _ {t - 1}; \boldsymbol {\mu} _ {\theta} \left(\boldsymbol {x} _ {t}, t\right), \boldsymbol {\Sigma} _ {\theta} (\boldsymbol {x}, t)\right).\tag{3}
$$

DMs employ a network $p _ { \pmb { \theta } } ( \pmb { x } _ { t - 1 } | \pmb { x } _ { t } )$ to approximate the real distribution $q ( \pmb { x } _ { t - 1 } | \pmb { x } _ { t } )$ . The primary goal of optimization is to achieve a sampling and denoising process as outlined below: 

$$
L _ {\text { simple }} (\boldsymbol {\theta}) = \mathbb {E} _ {t, \boldsymbol {x} _ {0}, \boldsymbol {\epsilon}} \left[ \left\| \boldsymbol {\epsilon} - \boldsymbol {\epsilon} _ {\boldsymbol {\theta}} \left(\sqrt {\alpha_ {t}} \boldsymbol {x} _ {0} + \sqrt {1 - \alpha_ {t}} \boldsymbol {\epsilon}, t\right) \right\| ^ {2} \right].\tag{4}
$$

where $\epsilon \sim \mathcal { N } ( 0 , \bf { I } )$ . 

Denoising Diffusion Implicit Model (DDIM) [19] proposes a method for accelerating the iterative process without the Markov hypothesis. The modified reverse process in DDIM is defined as follows: 

$$
\begin{array}{c} \boldsymbol {x} _ {t - 1} = \sqrt {\alpha_ {t - 1}} \left(\frac {\boldsymbol {x} _ {t} - \sqrt {1 - \alpha_ {t}} \boldsymbol {\epsilon} _ {\boldsymbol {\theta}} (\boldsymbol {x} _ {t} , t)}{\sqrt {\alpha_ {t}}}\right) + \\ \sqrt {1 - \alpha_ {t - 1} - \sigma_ {t} ^ {2}} \cdot \boldsymbol {\epsilon} _ {\boldsymbol {\theta}} (\boldsymbol {x} _ {t}, t) + \sigma_ {t} \boldsymbol {\epsilon} _ {t}. \end{array}\tag{5}
$$

In the given equation, when $\sigma _ { t } = 0$ , the term involving $\sigma _ { t } \epsilon _ { t }$ becomes zero. In this case, the reverse process becomes deterministic (backward process) because the term involving noise, $\sigma _ { t } \gets _ { t } ,$ , is zero. In a deterministic process, each input uniquely determines the corresponding output. Therefore, when $\sigma _ { t } = 0$ the reverse process is fully determined by the given formula, and there is no randomness introduced during the backward process. Furthermore, when $T$ is large enough (e.g. T = 1000), eq. (5) can be seen as Euler integration for solving Ordinary Differential Equations (ODEs): 

$$
\frac {\boldsymbol {x} _ {t - \Delta t}}{\sqrt {\alpha_ {t} - \Delta t}} = \frac {\boldsymbol {x} _ {t}}{\sqrt {\alpha_ {t}}} + \left(\sqrt {\frac {1 - \alpha_ {t - \Delta t}}{\alpha_ {t - \Delta t}}} - \sqrt {\frac {1 - \alpha_ {t}}{\alpha_ {t}}}\right) \boldsymbol {\epsilon} _ {\boldsymbol {\theta}} (\boldsymbol {x} _ {t}, t).\tag{6}
$$

Suppose $\sigma = \sqrt { 1 - \alpha } / \sqrt { \alpha } , \bar { \pmb { x } } = \pmb { x } / \sqrt { \alpha } .$ , the corresponding ODE becomes: 

$$
d \bar {\boldsymbol {x}} (t) = \epsilon_ {\boldsymbol {\theta}} \left(\frac {\bar {\boldsymbol {x}} (t)}{\sqrt {\sigma^ {2} + 1}}, t\right) d \sigma (t).\tag{7}
$$

Then, the inversion process (from $\mathbf { \Delta } _ { \mathbf { \mathcal { X } } _ { t } }$ to $\boldsymbol { x } _ { t + 1 } )$ is then later reversed: 

$$
\frac {\boldsymbol {x} _ {t + 1}}{\sqrt {\alpha_ {t} + 1}} = \frac {\boldsymbol {x} _ {t}}{\sqrt {\alpha_ {t}}} + \left(\sqrt {\frac {1 - \alpha_ {t + 1}}{\alpha_ {t + 1}}} - \sqrt {\frac {1 - \alpha_ {t}}{\alpha_ {t}}}\right) \boldsymbol {\epsilon} _ {\boldsymbol {\theta}} (\boldsymbol {x} _ {t}, t).\tag{8}
$$

This procedure aims to acquire the corresponding noisy sample $\mathbf { \nabla } _ { \mathbf { x } _ { T } }$ for an input image $\scriptstyle { \mathbf { { \mathit { x } } } } _ { 0 }$ . Nevertheless, performing step by step inversion or sampling is notably time-consuming. To speed up the DM sampling, DDIM [19] permits us to sample a subset of S steps $\tau _ { 1 } , \ldots , \tau _ { S }$ , so that the neighboring $\mathbf { \Delta } _ { \mathbf { \mathcal { X } } _ { t } }$ and ${ \pmb x } _ { t + 1 }$ become $\mathbf { \mathcal { x } } _ { \tau _ { t } }$ and $x _ { \tau + 1 }$ , respectively, in eq. (5) and eq. (8). 

## B. Method Details

Given an input image x<sub>0</sub>, our objective is to classify whether it is adversarial or natural (benign). To achieve this, we utilize a pre-trained diffusion model, specifically a DDIM, and apply the inversion process, gradually introducing Gaussian noise (refer to eq. (8)). After $T$ steps, $\scriptstyle { \mathbf { { \mathit { x } } } } _ { 0 }$ transforms into $\mathbf { \nabla } _ { \mathbf { x } _ { T } }$ which now belongs to an isotropic Gaussian noise distribution. Subsequently, we apply the reverse process (refer to 5) to convert the noisy image, resulting in a recovered version x. The overall transformation is defined as: 

$$
\pmb {x} _ {0} ^ {\prime} = \mathbf {R} \big (\mathbf {I} (\pmb {x} _ {0}) \big),\tag{9}
$$

where $\mathbf { I } ( \cdot )$ represents the inversion process, and $\mathbf { R } ( \cdot )$ denotes the reverse process. 

To train a binary classifier differentiating between adversarial and benign samples, we apply this transformation to both types of samples. The outcomes are then used to train the binary classifier using binary cross-entropy loss, formulated as: 

$$
\ell (y, y ^ {\prime}) = - \sum_ {i = 1} ^ {N} \left(y _ {i} \log (y _ {i} ^ {\prime}) + (1 - y _ {i}) \log (y _ {i} ^ {\prime})\right),\tag{10}
$$

where N is mini-batch size, y is the ground-truth label, and $y ^ { \prime }$ is the corresponding prediction by the detector. 

## IV. EXPERIMENTS

In this section, we begin by introducing the datasets, metrics, and the training procedure. Following this, we present and discuss an extensive collection of experiments. 

## A. Datasets

For our experiments, we create several datasets: Adversarial datasets corresponding to an attack denoted as $\mathcal { X } _ { \mathrm { a } }$ and a benign dataset denoted as $\mathcal { X } _ { \mathrm { b } }$ . The adversarial datasets are crafted with a batch size of 50, giving particular attention to black-box attacks due to their enhanced performance with larger batch sizes [58]. Specifically, we only take images where the applied attacks are successful. 

To create the datasets, we systematically gather 10,000 benign datasets and 10,000 datasets subjected to adversarial attacks, ensuring a complete absence of overlap between the two. Ultimately, we partition the datasets into training 80%, validation 10%, and test 10% sets. 

CIFAR-10 [18]: We employ the CIFAR-10 dataset as our lowresolution dataset (size $3 2 \times 3 2$ pixels). The reverse process is performed using the DDIM CIFAR-10 L-hybrid model, accessible at the DDIM repository [59]. 

ImageNet [28]: We utilize the ImageNet dataset as our foundational dataset. To ensure a class-balanced representation, we curate a dataset by extracting 100 samples from each of the 100 classes, resulting in a total of 10,000 samples. The image sizes are chosen to align with the pre-trained unconditional diffusion models, specifically for sizes 256 × 256 [60], and $5 1 2 \times 5 1 2$ pixels [61]. 

Compressed ImageNet [62]: In the context of the DiffAttack [13], we leverage the Compressed ImageNet dataset [12], as this attack has been optimized and previously assessed in other studies for adversarial robustness. The attack involves downsampling the input image from 256 × 256 to 224 × 224 pixels. To meet the required image size of 256 × 256 pixels for DM reverse steps, we employ zero-padding to the left and bottom of the image. 

## B. Evaluation metrics

To comprehensively evaluate the efficacy of our approach, we employ a diverse set of standard metrics commonly utilized in detection scenarios. These metrics serve as quantitative measures, offering insights into the robustness and accuracy of the proposed method. In particular, we use the following metrics: area-under-curve (AUC), average precision (AP), true negative rate (TNR), false negative rate (FNR), true positive rate (TPR), false positive rate (FPR), precision, recall, and F1. 

Algorithm 1 Training of the adversarial detector.

Require: Benign dataset $X_{b}$ , Adversarial dataset $X_{a}$ Ensure: Trained classifier C

1: Generate reconstructed dataset $X_{recon}$ using a pre-trained diffusion model

2: Split $X_{recon}$ into training set $X_{train}$ and test set $X_{test}$ 3: Initialize ResNet-50 model C

4: Train C using $X_{train}$ 5: Evaluate C using $X_{test}$ 6: return C 

## C. Training Procedure

In algorithm 1, we outline the training procedure for the adversarial detector. The initial step involves generating both adversarial and benign datasets (see in section IV-A). Then, we apply the transformation, using DM, to all data samples. Note that this procedure necessitates the use of specific dimensions, such as 32 × 32, 256 × 256, and 512 × 512 pixels, as the pre-trained DM is designed to process images of these sizes. The resulting transformed images are used for training the classifier C, employing either ResNet-50, originally pretrained on ImageNet, or ResNet18 [63], originally pre-trained on CIFAR-10. Throughout the training of the classifier, we maintain the respective image sizes, except for the transformed images of 256×256 pixels, which are randomly cropped to the dimensions of 224 × 224 to align with previous work. We preprocess the data accordingly: I) During training, the images fed into the network are randomly cropped and horizontally flipped with a probability of 0.5. II) During testing, the images are center-cropped. 

## D. Results and Discussion

This subsection offers a comprehensive analysis of the results from the proposed approach. We delve into a detailed discussion of the performance evaluation, with a specific focus on addressing a fundamental question: Can the proposed methodology effectively distinguish between instances classified as under attack and those labeled as benign across various image resolutions? 

In table I, we conduct a comparative analysis of our method against various adversarial defenses, encompassing supervised learning (i.e. adversarial training), and input purification as principal components. Our method aligns with the supervised learning model category, which usually is determined as the first proof-of-concept. For our evaluations, we employ AA and PGD attacks, considering their prominence in related work and the ongoing debate on their efficacy in assessing the robustness of DM-based defenses [71]. Supervised learning (SL) methods typically serve as an initial benchmark to assess the capabilities of a method for a specific learning task, often yielding superior results compared to alternative approaches. Consequently, different evaluation metrics are employed, leading to nuanced comparisons. However, it is essential to note that other methods may have distinct focuses, such as evaluating robustness during test-time [65], resilience against unseen threats [46], or flexible to adaptive attacks [17]. Due to the divergent focuses, evaluations are often constrained to low-resolution datasets, such as CIFAR-10. Turning our attention to a higher resolution dataset, ImageNet, in table II we observe that, apart from SL methods, the defense performance decreases when concentrating on static defense mechanisms without accounting for unseen threats. Notably, while multiLID [37] and SD [69] represent straightforward defense strategies, CD-VAE [40] emerges as a more intricate method by using the common information per class extracted from a GAN. Furthermore, we provide an extensive examination of the ImageNet dataset, exploring various adversarial attacks. In this analysis, we aim to assess the generalizability of the employed method presented in table III. This involves assessing its performance across various attacks and varying the hyperparameter ϵ sizes when applicable. Additionally, we consider DiffAttack, a distance metric-based attack meticulously optimized for the compressed ImageNet dataset and known for its invisible perturbations. Continuing the evaluation, we extend the same rigorous procedure to black-box attacks, to gain insights into the method’s resilience across various adversarial scenarios. Remarkably, our approach consistently demonstrates promising detection outcomes, showing its efficacy in mitigating diverse types of attacks. 


TABLE I: CIFAR-10. The table presents the classification accuracy of our method and a comparison with different types of adversarial defenses: Adversarial training (AT), input purification (IP), supervised learning (SL), and auxiliary network (AN). Attack methods are AA and PGD with $\epsilon = 4 / 2 5 5 ;$ and AA<sup>∗</sup> and PGD<sup>∗</sup> with $\epsilon = 8 / 2 5 5$


<table><tr><td>Method</td><td>Type</td><td>Attack</td><td>ACC</td><td>AUC</td><td>TNR</td><td><eq>\mathcal{A}_{std}</eq></td><td><eq>\mathcal{A}_{rob}</eq></td></tr><tr><td>AT-DDPM-<eq>\ell_{\infty}</eq> [43]</td><td>AT</td><td>AA</td><td>76.08</td><td>-</td><td>-</td><td>88.87</td><td>63.28</td></tr><tr><td>AT-EDM-<eq>\ell_{\infty}</eq> [54]</td><td>AT</td><td></td><td>82.13</td><td>-</td><td>-</td><td>93.36</td><td>70.91</td></tr><tr><td>RaWideResNet-70-16 [64]</td><td>AT</td><td></td><td>82.17</td><td>-</td><td>-</td><td>93.27</td><td>71.07</td></tr><tr><td>Visual Prompting [65]</td><td>AT</td><td></td><td>46.16</td><td>-</td><td>-</td><td>57.57</td><td>34.75</td></tr><tr><td>RDC [26]</td><td>IP</td><td></td><td>83.23</td><td>-</td><td>-</td><td>93.16</td><td>73.24</td></tr><tr><td>DiffPure [25]</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>WRN-28-10</td><td>IP</td><td></td><td>79.83</td><td>-</td><td>-</td><td>89.02</td><td>70.64</td></tr><tr><td>WRN-70-16</td><td>IP</td><td></td><td>80.68</td><td>-</td><td>-</td><td>90.07</td><td>71.29</td></tr><tr><td rowspan="2">HEDGE [66]</td><td>IP</td><td>AA</td><td>79.62</td><td>-</td><td>-</td><td>89.16</td><td>70.07</td></tr><tr><td>IP</td><td>PGD</td><td>79.11</td><td>-</td><td>-</td><td>89.16</td><td>69.04</td></tr><tr><td>AID Purifier [67]</td><td>IP, AN</td><td></td><td>70.42</td><td>-</td><td>-</td><td>88.28</td><td>52.56</td></tr><tr><td>Mao et.al.[68]</td><td></td><td></td><td>64.21</td><td>-</td><td>-</td><td>60.67</td><td>67.79</td></tr><tr><td rowspan="2">multiLID [37]</td><td>SL, AN</td><td>AA</td><td>96.43</td><td>99.37</td><td>94.11</td><td>99.86</td><td>99.93</td></tr><tr><td>SL, AN</td><td>PGD</td><td>93.93</td><td>97.94</td><td>92.86</td><td>92.86</td><td>95.22</td></tr><tr><td><eq>SD_{WB}</eq> [69]</td><td>SL, AN</td><td></td><td>97.25</td><td>99.93</td><td>95.14</td><td>99.54</td><td>95.08</td></tr><tr><td><eq>SD_{BB}</eq> [69]</td><td>SL, AN</td><td></td><td>95.53</td><td>99.74</td><td>90.99</td><td>100</td><td>91.01</td></tr><tr><td>CD-VAE [40]</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>KD (R(x))</td><td>SL, AN</td><td></td><td>-</td><td>99.30</td><td>96.56</td><td>-</td><td>-</td></tr><tr><td>LID (R(x))</td><td>SL, AN</td><td></td><td>-</td><td>97.57</td><td>87.54</td><td>-</td><td>-</td></tr><tr><td>M-D (R(x))</td><td>SL, AN</td><td></td><td>-</td><td>99.79</td><td>99.13</td><td>-</td><td>-</td></tr><tr><td>Ours</td><td>SL, AN</td><td>AA</td><td>97.40</td><td>99.73</td><td>97.51</td><td>97.54</td><td>97.32</td></tr><tr><td>Ours</td><td>SL, AN</td><td>PGD</td><td>95.40</td><td>99.03</td><td>96.11</td><td>96.08</td><td>94.81</td></tr></table>


TABLE II: ImageNet with 224 pixels. The table displays the classification accuracy of our method along with a comparison to various types of adversarial defenses, including Adversarial Training (AT), Input Purification (IP), Supervised Learning (SL), and Auxiliary Network (AN). Attack methods are AA and PGD with $\epsilon = 4 / 2 5 5 ;$ and AA<sup>∗</sup> and PGD<sup>∗</sup> with ϵ = 8/255.


<table><tr><td>Method</td><td>Type</td><td>Attack</td><td>ACC</td><td>AUC</td><td>TNR</td><td><eq>\mathcal{A}_{std}</eq></td><td><eq>\mathcal{A}_{rob}</eq></td></tr><tr><td>Swin-L [70]</td><td>AT</td><td>AA</td><td>69.24</td><td>-</td><td>-</td><td>78.92</td><td>59.56</td></tr><tr><td>Conv-Next-L [70]</td><td>AT</td><td></td><td>68.25</td><td>-</td><td>-</td><td>78.02</td><td>58.48</td></tr><tr><td>DiffPure [25]</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>ResNet-50</td><td>IP</td><td>PGD</td><td>54.36</td><td>-</td><td>-</td><td>67.79</td><td>40.93</td></tr><tr><td>WRN-50-2</td><td>IP</td><td></td><td>57.78</td><td>-</td><td>-</td><td>71.16</td><td>44.39</td></tr><tr><td>DeiT-S</td><td>IP</td><td></td><td>58.41</td><td>-</td><td>-</td><td>73.63</td><td>43.18</td></tr><tr><td>multiLID [37]</td><td>SL, AN</td><td>AA*</td><td>99.46</td><td>99.98</td><td>99.29</td><td>98.91</td><td>99.64</td></tr><tr><td>multiLID [37]</td><td>SL, AN</td><td>PGD*</td><td>89.29</td><td>95.45</td><td>89.46</td><td>97.93</td><td>89.11</td></tr><tr><td><eq>SD_{WB}</eq> [69]</td><td>SL, AN</td><td>AA</td><td>97.12</td><td>99.71</td><td>96.75</td><td>97.51</td><td>96.75</td></tr><tr><td><eq>SD_{BB}</eq> [69]</td><td>SL, AN</td><td></td><td>83.27</td><td>83.27</td><td>59.25</td><td>91.04</td><td>59.25</td></tr><tr><td>CD-VAE [40]</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>KD (<eq>R(x)</eq>)</td><td>SL, AN</td><td>PGD</td><td>-</td><td>100</td><td>96.56</td><td>-</td><td>-</td></tr><tr><td>LID (<eq>R(x)</eq>)</td><td>SL, AN</td><td></td><td>-</td><td>97.38</td><td>87.54</td><td>-</td><td>-</td></tr><tr><td>M-D (<eq>R(x)</eq>)</td><td>SL, AN</td><td></td><td>-</td><td>99.77</td><td>99.13</td><td>-</td><td>-</td></tr><tr><td>Ours</td><td>SL, AN</td><td>AA</td><td>95.75</td><td>99.63</td><td>94.0</td><td>94.0</td><td>97.5</td></tr><tr><td>Ours</td><td>SL, AN</td><td>PGD</td><td>99.1</td><td>99.96</td><td>99.7</td><td>99.7</td><td>98.54</td></tr></table>


TABLE III: The table presents the classification accuracy on the ImageNet dataset. We use the pre-trained ResNet-18 model on ImageNet. *Compressed Imagenet [62]. The attacks are generated on a batch size of 50.


<table><tr><td>Attack</td><td><eq>\epsilon</eq></td><td>AUC</td><td>ACC</td><td>AP</td><td><eq>A_{std}</eq></td><td><eq>A_{rob}</eq></td><td>TNR</td><td>FNR</td><td>TPR</td><td>FPR</td><td>Prec</td><td>Rec</td><td>F1</td></tr><tr><td colspan="14">White-box</td></tr><tr><td>FGSM</td><td>1/255</td><td>99.3</td><td>96.3</td><td>99.48</td><td>95.7</td><td>96.9</td><td>95.7</td><td>3.1</td><td>96.9</td><td>4.3</td><td>95.75</td><td>96.9</td><td>96.32</td></tr><tr><td>FGSM</td><td>2/255</td><td>99.96</td><td>99.15</td><td>99.97</td><td>99.0</td><td>99.3</td><td>99.0</td><td>0.7</td><td>99.3</td><td>1.0</td><td>99.0</td><td>99.3</td><td>99.15</td></tr><tr><td>FGSM</td><td>4/255</td><td>99.88</td><td>98.65</td><td>99.87</td><td>98.7</td><td>98.6</td><td>98.7</td><td>1.4</td><td>98.6</td><td>1.3</td><td>98.7</td><td>98.6</td><td>98.65</td></tr><tr><td>FGSM</td><td>8/255</td><td>100</td><td>99.95</td><td>100</td><td>100</td><td>99.9</td><td>100</td><td>0.1</td><td>99.9</td><td>0.0</td><td>100</td><td>99.9</td><td>99.95</td></tr><tr><td>PGD</td><td>1/255</td><td>99.09</td><td>93.15</td><td>98.32</td><td>91.3</td><td>95.0</td><td>91.3</td><td>5.0</td><td>95.0</td><td>8.7</td><td>91.61</td><td>95.0</td><td>93.27</td></tr><tr><td>PGD</td><td>2/255</td><td>99.84</td><td>98.2</td><td>99.92</td><td>98.7</td><td>97.7</td><td>98.7</td><td>2.3</td><td>97.7</td><td>1.3</td><td>98.69</td><td>97.7</td><td>98.19</td></tr><tr><td>PGD</td><td>4/255</td><td>99.96</td><td>99.1</td><td>99.97</td><td>99.7</td><td>98.5</td><td>99.7</td><td>1.5</td><td>98.5</td><td>0.3</td><td>99.7</td><td>98.5</td><td>99.09</td></tr><tr><td>PGD</td><td>8/255</td><td>100</td><td>99.75</td><td>100</td><td>99.8</td><td>99.7</td><td>99.8</td><td>0.3</td><td>99.7</td><td>0.2</td><td>99.8</td><td>99.7</td><td>99.75</td></tr><tr><td>Masked PGD</td><td>1</td><td>100</td><td>99.75</td><td>99.84</td><td>99.8</td><td>99.7</td><td>99.8</td><td>0.3</td><td>99.7</td><td>0.2</td><td>99.8</td><td>99.7</td><td>99.75</td></tr><tr><td>AA</td><td>1/255</td><td>99.69</td><td>96.3</td><td>99.55</td><td>96.2</td><td>96.4</td><td>96.2</td><td>3.6</td><td>96.4</td><td>3.8</td><td>96.21</td><td>96.4</td><td>96.3</td></tr><tr><td>AA</td><td>2/255</td><td>99.95</td><td>98.65</td><td>99.95</td><td>99.2</td><td>98.1</td><td>99.2</td><td>1.9</td><td>98.1</td><td>0.8</td><td>99.19</td><td>98.1</td><td>98.64</td></tr><tr><td>AA</td><td>4/255</td><td>99.63</td><td>95.75</td><td>99.58</td><td>94.0</td><td>97.5</td><td>94.0</td><td>2.5</td><td>97.5</td><td>6.0</td><td>94.2</td><td>97.5</td><td>95.82</td></tr><tr><td>AA</td><td>8/255</td><td>99.93</td><td>98.65</td><td>99.93</td><td>98.9</td><td>98.4</td><td>98.9</td><td>1.6</td><td>98.4</td><td>1.1</td><td>98.89</td><td>98.4</td><td>98.65</td></tr><tr><td>DF</td><td>-</td><td>98.5</td><td>93.3</td><td>98.59</td><td>93.0</td><td>93.6</td><td>93.0</td><td>6.4</td><td>93.6</td><td>7.0</td><td>93.04</td><td>93.6</td><td>93.32</td></tr><tr><td>CW</td><td>-</td><td>95.93</td><td>88.85</td><td>95.84</td><td>87.6</td><td>90.1</td><td>87.6</td><td>9.9</td><td>90.1</td><td>12.4</td><td>87.9</td><td>90.1</td><td>88.99</td></tr><tr><td>DiffAttack*</td><td>-</td><td>100</td><td>99.9</td><td>100</td><td>99.8</td><td>100</td><td>99.8</td><td>0.0</td><td>100</td><td>0.2</td><td>99.8</td><td>100</td><td>99.9</td></tr><tr><td colspan="14">Black-box</td></tr><tr><td>Square</td><td>2/255</td><td>98.5</td><td>93.3</td><td>98.59</td><td>93.0</td><td>93.6</td><td>93.0</td><td>6.4</td><td>93.6</td><td>7.0</td><td>93.04</td><td>93.6</td><td>93.32</td></tr><tr><td>Square</td><td>4/255</td><td>98.67</td><td>96.0</td><td>98.92</td><td>97.3</td><td>94.7</td><td>97.3</td><td>5.3</td><td>94.7</td><td>2.7</td><td>97.23</td><td>94.7</td><td>95.95</td></tr><tr><td>Square</td><td>8/255</td><td>99.82</td><td>98.4</td><td>99.84</td><td>99.2</td><td>97.6</td><td>99.2</td><td>2.4</td><td>97.6</td><td>0.8</td><td>99.19</td><td>97.6</td><td>98.39</td></tr><tr><td>Bandits</td><td>0.05</td><td>100</td><td>99.65</td><td>100</td><td>99.3</td><td>100</td><td>99.3</td><td>0.0</td><td>100</td><td>0.7</td><td>99.3</td><td>100</td><td>99.65</td></tr><tr><td>NES</td><td>0.05</td><td>99.86</td><td>98.1</td><td>99.85</td><td>97.9</td><td>98.3</td><td>97.9</td><td>1.7</td><td>98.3</td><td>2.1</td><td>97.91</td><td>98.3</td><td>98.1</td></tr></table>


TABLE IV: Evaluation of various image resolutions on the ImageNet dataset.


<table><tr><td>Attack</td><td>Size</td><td><eq>\epsilon</eq></td><td>AUC</td><td>ACC</td><td>AP</td><td><eq>\mathcal{A}_{\text{std}}</eq></td><td><eq>\mathcal{A}_{\text{rob}}</eq></td><td>TNR</td><td>FNR</td><td>TPR</td><td>FPR</td><td>Prec</td><td>Rec</td><td>F1</td></tr><tr><td rowspan="2">PGD</td><td>224 <eq>\times</eq> 224</td><td>1/255</td><td>99.09</td><td>93.15</td><td>98.32</td><td>91.3</td><td>95.0</td><td>91.3</td><td>5.0</td><td>95.0</td><td>8.7</td><td>91.61</td><td>95.0</td><td>93.27</td></tr><tr><td>512 <eq>\times</eq> 512</td><td>1/255</td><td>99.81</td><td>97.95</td><td>99.8</td><td>97.4</td><td>98.5</td><td>97.4</td><td>1.5</td><td>98.5</td><td>2.6</td><td>97.43</td><td>98.5</td><td>97.96</td></tr></table>

This variation of methods, attacks, and datasets ensures a comprehensive evaluation of method performance across different scales and contexts. Nevertheless, we observe that adversarial examples, characterized by subtle pixel changes, impact the DM transformation. This influence extends to the DM’s reverse process, leading to the emergence of identifiable and learnable patterns. 

## E. Ablation Study

In this section, we present an ablation study to evaluate the pattern capabilities derived from the transformation (inverse and reverse steps of DDIM). Our study focuses on investigating the following questions: I) How many reverse steps are required for uncovering the adversarial examples? II) Can these adversarial examples be identified as a unique fingerprint, and what are the transferability properties? 

1) Impact of the Diffusion Reverse Steps: In DDPM architecture, the reverse process is notorious for its computational demands. By default, we set the reverse steps to 1000 steps. However, in this subsection, we analyze the impact of changing the number of reverse steps on the model’s performance. Results shown in table V indicate that reducing the number of steps leads to a decline in accuracy. TNR and FPR are inversely proportional. On the other hand, if we set T = 2000, doubling the number of reverse steps only yields a marginal improvement in accuracy. This implies that the standard parameter (T = 1000) for reverse steps is appropriate. 

2) Identification and Transferability Capability Evaluation: In this subsection, our focus centers on investigating the transferability capabilities inherent in our method. To address the identification question, we explore the effectiveness of our approach on the ImageNet dataset. The fig. 3 (left) displays the confusion matrix for white-box attacks, where we can see significantly high accuracy scores for benign data. However, noticeable performance degradation is observed when dealing with PGD, AA, and DF attacks. PGD and AA exhibit considerable similarity, leading to frequent confusion in their identification. DF is commonly confused with the CW attack. Expanding our study to black-box attacks, the confusion matrix shown in fig. 3 (center) reveals identification results with very high accuracy scores. This thorough analysis not only explores how well our method works on ImageNet but also shows its strength when facing various types of attacks. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/9958b12d-633f-4722-8c26-d113990cab08/c67e311a680392a1b8eab4de814c805cb1dbabf9e86ad7dfaff6fd6a8db419e6.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/9958b12d-633f-4722-8c26-d113990cab08/602f07b5cb5c006eeafd46eb13d2d85f3755133ee50231807d3ace8c8951efdb.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/9958b12d-633f-4722-8c26-d113990cab08/cf0b7994379704b12c81585d64879ca58d420ab1af1ae99f9e00ebeea68e156f.jpg)



Fig. 3: Left: Identification of with-box attacks. The classifier has trouble distinguishing PGD, AA, and DF. Benign examples can be clearly distinguished from attacked ones. Center: Identification of black-box attacks. The classifier can clearly distinguish the data transformations of each attack method. Right: Transferability of a binary classifier trained on white-box attacks (ϵ = 1/255; without Masked PGD) and tested on all other datasets, as indicated on the x-axis.



TABLE V: The relationship between denoising steps and model accuracy. T = 1000 is the default value.


<table><tr><td>Attack</td><td>Steps</td><td><eq>\epsilon</eq></td><td>ACC</td><td>AP</td><td>TNR</td><td>FNR</td><td>TPR</td><td>FPR</td></tr><tr><td rowspan="5">PGD</td><td>2000</td><td>1/255</td><td>96.1</td><td>99.53</td><td>95.9</td><td>3.7</td><td>96.3</td><td>4.1</td></tr><tr><td>1000</td><td>1/255</td><td>93.15</td><td>98.32</td><td>91.3</td><td>5.0</td><td>95.0</td><td>8.7</td></tr><tr><td>750</td><td>1/255</td><td>88.75</td><td>96.41</td><td>92.2</td><td>14.7</td><td>85.3</td><td>7.8</td></tr><tr><td>500</td><td>1/255</td><td>80.3</td><td>89.88</td><td>82.8</td><td>22.2</td><td>77.8</td><td>17.2</td></tr><tr><td>250</td><td>1/255</td><td>52.95</td><td>47.51</td><td>7.7</td><td>1.8</td><td>98.2</td><td>92.3</td></tr></table>

Lastly, we investigate the transferability capabilities of the binary classifier. In general, adversarial examples have the transferability property, which makes them very powerful. The question arises: does this property persist after the transformation? We examine the transferability capabilities from one attack to another, augmenting the training dataset with diverse attacks. In fig. 3 (right), the detector is trained on FGSM, PGD, AA (1/255), DF, and CW datasets, because transferability with smaller ϵ to the same attacks but with a larger ϵ size is high. In contrast, the transferability towards unforeseen attacks is very low. Theoretically, the detector would rely on a huge amount of data but could be still bypassed because this detector is static. 

3) Impact of higher Image Resolutions: In table IV, we present a comparative analysis of image resolutions, specifically 224 and 512 pixels. To the best of our knowledge, our proposed method is pioneering, presenting the initial results in adversarial detection for an image resolution of 512 pixels. The variability in detection accuracy across different image resolutions seems to be minimal. Nevertheless, it is noticeable that detection accuracy tends to increase with higher image resolution. 

## V. CONCLUSION

In this work, we introduce an innovative approach that utilizes diffusion models to transform both adversarial and benign examples, subsequently employing these transformations to train a classifier. Our method unveils compelling evidence suggesting that adversarial examples do not belong to the learned manifold of the diffusion model (DM), highlighting its potential to uncover adversarial examples. We provide empirical evidence for this hypothesis and show that our proposed transformation acts as a reliable tool for uncovering adversarial perturbed samples and their fingerprints. 

While our method achieves remarkable detection accuracy across diverse attacks and resolutions, it is important to acknowledge its role as a complementary defense rather than a standalone solution. This is due to its limitations in countering adaptive defenses capable of dynamic adjustments during testtime, as well as the constraint in the transferability to unseen threats, similar to purification approaches. 

We believe that our study contributes valuable insights into the fields of adversarial robustness of DMs and also explores the learned manifolds of DMs. The evaluation of our proposed defenses involves the utilization of attack methods based on Projected Gradient Descent or AutoAttack, among others, as well as black-box attacks on the challenging ImageNet dataset up to an image size of 512 × 512 pixels. Various experiments show the effectiveness and the generalization of the method across different attacks and image sizes. 

## ACKNOWLEDGMENT

We express our gratitude to Prof. Ullrich Kothe for dili-¨ gently proofreading this paper. 

## REFERENCES



[1] C. Szegedy et al., “Intriguing properties of neural networks,” arXiv:1312.6199, 2013. 





[2] I. J. Goodfellow et al., “Explaining and harnessing adversarial examples,” arXiv:1412.6572, 2014. 





[3] A. Athalye et al., “Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples,” in ICML, 2018. 





[4] A. Madry et al., “Towards deep learning models resistant to adversarial attacks,” arXiv:1706.06083, 2017. 





[5] H. Zhang et al., “Theoretically principled trade-off between robustness and accuracy,” in ICML, 2019, pp. 7472–7482. 





[6] S. Tang et al., “Robustart: Benchmarking robustness on architecture design and training techniques,” arXiv:2109.05211, 2021. 





[7] Y. Song et al., “Pixeldefend: Leveraging generative models to understand and defend against adversarial examples,” arXiv:1710.10766, 2017. 





[8] P. Samangouei et al., “Protecting classifiers against adversarial attacks using generative models. arxiv 2018,” arXiv:1805.06605, vol. 1, 2018. 





[9] A. Raghunathan et al., “Certified defenses against adversarial examples,” arXiv:1801.09344, 2018. 





[10] E. Wong and Z. Kolter, “Provable defenses against adversarial examples via the convex outer adversarial polytope,” in ICML, 2018, pp. 5286– 5295. 





[11] J. Cohen et al., “Certified adversarial robustness via randomized smoothing,” in ICML, 2019. 





[12] Q. Zhang et al., “Beyond imagenet attack: Towards crafting adversarial examples for black-box domains,” arXiv:2201.11528, 2022. 





[13] J. Chen et al., “Diffusion models for imperceptible and transferable adversarial attack,” arXiv:2305.08192, 2023. 





[14] A. Athalye et al., “Synthesizing robust adversarial examples,” in ICML, 2018. 





[15] F. Tramer et al., “On adaptive attacks to adversarial example defenses,” NeurIPS, 2020. 





[16] Y. Dong et al., “Benchmarking adversarial robustness on image classification,” in CVPR, 2020. 





[17] F. Croce et al., “Evaluating the adversarial robustness of adaptive testtime defenses,” in ICML, 2022. 





[18] A. Krizhevsky, G. Hinton et al., “Learning multiple layers of features from tiny images,” arXiv, 2009. 





[19] J. Song et al., “Denoising diffusion implicit models,” arXiv:2010.02502, 2020. 





[20] C. Xiao et al., “Densepure: Understanding diffusion models towards adversarial robustness,” arXiv:2211.00322, 2022. 





[21] J. Zhang et al., “{DiffSmooth}: Certifiably robust learning via diffusion models and local smoothing,” in USENIX Security Symposium, 2023. 





[22] J. Sohl-Dickstein, E. Weiss, N. Maheswaranathan, and S. Ganguli, “Deep unsupervised learning using nonequilibrium thermodynamics,” in ICML, 2015. 





[23] J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic models,” NeurIPS, 2020. 





[24] J. Ricker et al., “Towards the detection of diffusion model deepfakes,” arXiv:2210.14571, 2022. 





[25] W. Nie et al., “Diffusion models for adversarial purification,” arXiv:2205.07460, 2022. 





[26] H. Chen et al., “Robust classification via a single diffusion model,” arXiv:2305.15241, 2023. 





[27] G. K. Santhanam and P. Grnarova, “Defending against adversarial attacks by leveraging an entire gan,” arXiv:1805.10652, 2018. 





[28] J. Deng et al., “Imagenet: A large-scale hierarchical image database,” in CVPR, 2009. 





[29] K. Xu et al., “Patchzero: Defending against adversarial patch attacks by detecting and zeroing the patch,” in WACV, 2023. 





[30] N. Carlini and D. Wagner, “Towards evaluating the robustness of neural networks,” in IEEE S&P, 2017. 





[31] F. Croce and M. Hein, “Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks,” in ICML, 2020. 





[32] Moosavi-Dezfooli et al., “Deepfool: a simple and accurate method to fool deep neural networks,” in CVPR, 2016. 





[33] A. Ilyas et al., “Black-box adversarial attacks with limited queries and information,” in ICML, 2018. 





[34] ——, “Prior convictions: Black-box adversarial attacks with bandits and priors,” arXiv:1807.07978, 2018. 





[35] M. Andriushchenko et al., “Square attack: a query-efficient black-box adversarial attack via random search,” in ECCV, 2020. 





[36] P. Harder et al., “Spectraldefense: Detecting adversarial attacks on cnns in the fourier domain,” in IJCNN, 2021. 





[37] P. Lorenz et al., “Unfolding local growth rate estimates for (almost) perfect adversarial detection,” arXiv:2212.06776, 2022. 





[38] X. Ma et al., “Characterizing adversarial subspaces using local intrinsic dimensionality,” arXiv:1801.02613, 2018. 





[39] P.-H. Lu et al., “On the limitation of local intrinsic dimensionality for characterizing the subspaces of adversarial examples,” arXiv:1803.09638, 2018. 





[40] K. Yang et al., “Class-disentanglement and applications in adversarial detection and defense,” NeurIPS, 2021. 





[41] N. Carlini and D. Wagner, “Adversarial examples are not easily detected: Bypassing ten detection methods,” in AISEC, 2017. 





[42] K. Lee et al., “A simple unified framework for detecting out-ofdistribution samples and adversarial attacks,” NeurIPS, 2018. 





[43] S.-A. Rebuffi et al., “Fixing data augmentation to improve adversarial robustness,” arXiv:2103.01946, 2021. 





[44] J. Lin et al., “Secure machine learning against adversarial samples at test time,” EURASIP, 2022. 





[45] F. Tramer et al., “Adversarial training and robustness for multiple perturbations,” NeurIPS, 2019. 





[46] C. Laidlaw et al., “Perceptual adversarial robustness: Defense against unseen threat models,” arXiv:2006.12655, 2020. 





[47] J. Gu et al., “A survey on transferability of adversarial examples across deep neural networks,” arXiv:2310.17626, 2023. 





[48] Y. Dong et al., “Evading defenses to transferable adversarial examples by mitigating attention shift,” 2018. 





[49] ——, “Evading defenses to transferable adversarial examples by translation-invariant attacks,” in CVPR, 2019. 





[50] X. Wang and K. He, “Enhancing the transferability of adversarial attacks through variance tuning,” in CVPR, 2021, pp. 1924–1933. 





[51] X. Yang et al., “Improving the transferability of adversarial examples via direction tuning,” arXiv:2303.15109, 2023. 





[52] S. Thomas et al., “Dynamic defenses and the transferability of adversarial examples,” in TPS-ISA. IEEE, 2022. 





[53] L. Yang et al., “Diffusion models: A comprehensive survey of methods and applications,” ACM Computing Surveys, 2023. 





[54] Z. Wang et al., “Better diffusion models further improve adversarial training,” arXiv:2302.04638, 2023. 





[55] A. Q. Nichol and P. Dhariwal, “Improved denoising diffusion probabilistic models,” in ICML, 2021. 





[56] P. Dhariwal and A. Nichol, “Diffusion models beat gans on image synthesis,” NeurIPS, 2021. 





[57] R. Rombach et al., “High-resolution image synthesis with latent diffusion models,” in CVPR, 2022. 





[58] C. Sun et al., “Towards lightweight black-box attack against deep neural networks,” NeurIPS, 2022. 





[59] OpenAI. (2021) Improved-diffusion. [Online]. Available: https://github. com/openai/improved-diffusion 





[60] ——. (2021) Guided-diffusion. [Online]. Available: https://github.com/ openai/guided-diffusion 





[61] LowLevelWare. (2021) 512x512 diffusion unconditional imagenet. [Online]. Available: https://huggingface.co/lowlevelware/512x512 diffusion unconditional ImageNet 





[62] A. Xichen, “Pytorch playground,” 2017. [Online]. Available: https: //github.com/aaron-xichen/pytorch-playground 





[63] edadaltocg. (2021) Pretrained resn18 on cifar10. [Online]. Available: https://huggingface.co/edadaltocg/resnet18 cifar10 





[64] S. Peng et al., “Robust principles: Architectural design principles for adversarially robust cnns,” arXiv:2308.16258, 2023. 





[65] A. Chen et al., “Visual prompting for adversarial robustness,” in ICASSP, 2023. 





[66] B. Wu et al., “Attacking adversarial attacks as a defense,” arXiv:2106.04938, 2021. 





[67] D. Hwang et al., “Aid-purifier: A light auxiliary network for boosting adversarial defense,” Neurocomputing, 2023. 





[68] C. Mao et al., “Adversarial attacks are reversible with natural supervision,” in ICCV, 2021. 





[69] P. Lorenz et al., “Detecting autoattack perturbations in the frequency domain,” arXiv:2111.08785, 2021. 





[70] C. Liu et al., “A comprehensive study on robustness of image classification models: Benchmarking and rethinking,” arXiv:2302.14301, 2023. 





[71] M. Lee et al., “Robust evaluation of diffusion-based adversarial purification,” arXiv:2303.09051, 2023. 

