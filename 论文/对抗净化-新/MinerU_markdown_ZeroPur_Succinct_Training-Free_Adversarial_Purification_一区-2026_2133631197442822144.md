# ZeroPur: Succinct Training-Free Adversarial Purification

Erhu Liu , Zonglin Yang, Bo Liu , Member, IEEE, Xianjia Meng , Xiuli Bi , Junwei Han , Fellow, IEEE, and Bin Xiao 

Abstract—Adversarial purification is a kind of defense technique that can defend against various unseen adversarial attacks without modifying the victim classifier. Existing methods often depend on external generative models or cooperation between auxiliary functions and victim classifiers. However, retraining generative models, auxiliary functions, or victim classifiers relies on the domain of the fine-tuned dataset and is computation-consuming. In this work, we suppose that adversarial images are outliers of the natural image manifold, and the purification process can be considered as returning them to this manifold. Following this assumption, we present a simple adversarial purification method without further training to purify adversarial images, called ZeroPur. ZeroPur contains two steps: given an adversarial example, Guided Shift obtains the shifted embedding of the adversarial example by the guidance of its blurred counterparts; after that, Adaptive Projection constructs a directional vector by this shifted embedding to provide momentum, projecting adversarial images onto the manifold adaptively. ZeroPur is independent of external models and requires no retraining of victim classifiers or auxiliary functions, relying solely on victim classifiers themselves to achieve purification. Extensive experiments on three datasets (CIFAR-10, CIFAR-100, and ImageNet-1K) using various classifier architectures (ResNet, WideResNet) demonstrate that our method achieves state-of-the-art robust performance. The source code is publicly available at: https://github.com/erhul/ZeroPur 

Index Terms—Adversarial robustness, adversarial purification, training-free, adversarial attack. 

## I. INTRODUCTION

highly vulnerable to imperceptible adversarial perturbations that cause wrong decisions [1], [2], [3], [4], [5], [6]. This potential vulnerability, despite their remarkable performance, poses a significant challenge for security-critical applications. Thus, designing efective and eficient adversarial defense techniques is essential to ensure the reliability and trustworthiness of DNNs in real-world scenarios. 

One kind of adversarial defense technique is adversarial training [7], [8], [9], [10], which involves adversarial examples in the model training, enabling the model to adapt adversarial perturbations empirically. However, these approaches typically require huge computational resources [11], [12] and sufer from performance degradation [13] in the presence of unseen attacks that are not involved in training. This limitation hinders the application of adversarial training in realistic scenarios. 

Diferent from adversarial training, adversarial purification, [14], [15], [16], [17], [18], [19] aims to remove adversarial perturbations in adversarial examples. These methods do not require adversarial examples in the model training and efectively defend against unseen attacks, making them more applicable in real-world scenarios. However, the existing purification methods often depend on external generative models [17], [18] or cooperation between external auxiliary functions and the victim classifier [14], [15], [19]. Retraining generative models, parameterized auxiliary functions, or the classifier relying on the domain of the fine-tuned dataset is computationally demanding and restricts their flexibility. 

Inspired by the natural image manifold hypothesis, we suppose that adversarial images are outliers of the natural image manifold, and the purification process aims to return them to this manifold. We propose a simple adversarial purification method called ZeroPur, where ‘Zero’ means our method does not need to train any external models, parameterized auxiliary functions, and victim classifiers. As illustrated in Fig. 1, ZeroPur comprises two stages: Guided Shift (GS) and Adaptive Projection (AP) for purifying the adversarial image. Specifically, we observe that the blurring operator provides a reasonable direction towards natural image on the manifold for an adversarial sample. Therefore, GS iteratively guides adversarial sample towards its blurred counterparts, obtaining shifted embedding that approximate the manifold. Due to the inherent limitations of low-quality embeddings from blurred counterparts, adversarial sample may not precisely return to the target location, but the shifted embedding after multiple iterations provide a more reliable direction. Subsequently, we introduce AP to construct a directional vector based on this shifted embedding and project the adversarial image adaptively onto the manifold by maximizing the projection along this direction. Despite its embarrassingly simple design, ZeroPur consistently outperforms most state-of-the-art (SOTA) adversarial training and purification methods. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/30e3348c248f2cc2331f855a7ccc51183fb8bb0a4415fb75c2822110e288b443.jpg)



Fig. 1. An illustration of the proposed ZeroPur framework. ZeroPur consists of two stages: Guided Shift (GS) and Adaptive Projection (AP). In the GS stage adversarial samples are iteratively shifted toward their blurred counterparts to obtain embeddings that are closer to the natural image manifold. In the AP stage, a directional vector is constructed based on the shifted embedding, and the adversarial sample is adaptively projected back onto the manifold, yielding the purified result. Despite its simple design, ZeroPur efectively purifies adversarial images, enabling the classifier to recover the correct prediction.


The main contributions of the current work are as follows: 

We analyze the relationship between adversarial attack and adversarial purification based on the natural image manifold hypothesis, and show that a simple blurring operator can bring adversarial examples that are out of the natural image manifold closer to the manifold. 

• We present a succinct adversarial purification approach named ZeroPur, including two stages: Guided Shift and Adaptive Projection, which requires no retraining of external models, parameterized functions, and the victim classifier. 

• Extensive experiments demonstrate that the proposed approach outperforms most state-of-the-art auxiliarybased adversarial purification methods and achieves competitive performance compared to other external model-based purification methods. 

## II. RELATED WORKS

In this section, we review representative defenses for adversarial robustness, focusing on adversarial training and adversarial purification. We further classify purification methods into external model-based and auxiliary-based paradigms. Their respective trade-ofs in robustness, eficiency, and practicality motivate the design of our training-free purification framework. 

## A. Adversarial Training (AT)

Since the discovery of adversarial examples, numerous defense strategies have been proposed to improve the robustness of DNNs. Among them, adversarial training (AT) [7] has been widely recognized as one of the most efective empirical defenses [20]. AT [7], [8], [9], and [10] improves robustness by integrating adversarial examples into training and reformulating the optimization objective. Despite its efectiveness, AT sufers from several intrinsic limitations. It often degrades natural accuracy due to the accuracy–robustness trade-of [8] and may experience robust overfitting during later training stages [21], [22]. Moreover, generating adversarial examples incurs substantial computational overhead and may introduce catastrophic overfitting [23], [24]. In addition, AT remains vulnerable to previously unseen attacks that were not included during training [13], [25], [26]. 

In parallel with AT, early defenses also explored input preprocessing strategies [27], [28], which attempt to suppress adversarial perturbations through fixed transformations in pixel space. However, Athalye et al. [20] showed that such methods rely on gradient obfuscation and fail to provide genuine robustness. Although ZeroPur also employs blur, it treats blur as a manifold-oriented guidance signal rather than the purification mechanism itself, fundamentally difering from conventional one-shot pixel-space preprocessing defenses. 

## B. External Model-Based Adversarial Purification (EBP)

Samangouei et al. [29] proposes defense-GAN, a generator that models the distribution of natural images, which enables the transformation from adversarial examples to natural images. Song et al. [30] assumes that adversarial examples primarily reside in the low probability density region of the training distribution, and design PixelDefend to approximate this distribution using the PixelCNN [31]. Zhou et al. [32] introduces the Adversarial Noise Removal Network (ARN) framework, designed to learn attack-invariant features and recover natural samples from adversarial images. Later, utilizing score-based models [17] and difusion models [18], [33], [34], [35] as purification models is introduced and shown to achieve significantly improved robust performance. Recently, Lin et al. [36] proposes a framework called AToP that finetunes the purification model adversarially to integrate the benefits of both adversarial training and adversarial purification. However, these works rely on external generative models, substantial datasets (e.g., crafting adversarial examples), and computational resources. 

## C. Auxiliary-Based Adversarial Purification (ABP)

In contrast to the above two approaches, ABP tends to introduce an auxiliary function to cooperate with the classifier to purify adversarial images. Shi et al. [15] proposes a lightweight purification framework, SOAP, which employs self-supervised objectives to achieve online purification. Although SOAP removes the dependency on external generative models, it requires classifier retraining by incorporating auxiliary supervision. To further reduce purification overhead, recent studies introduce parameterized auxiliary functions and perform purification through dedicated lightweight modules. These auxiliary functions are designed to be computationally cheaper than classifiers while maintaining purification efectiveness. For example, Mao [14] introduces a twolayer network to estimate contrastive features for adversarial purification, while Hwang [19] proposes AID-Purifier, an auxiliary discriminator based on information maximization principles to transform adversarial images into natural images. Although ZeroPur is categorized as an auxiliary-based purification method in our paper, it difers from conventional ABP approaches [15], [14], [19] by requiring no auxiliary training. Instead, ZeroPur directly leverages fixed classifier representations for purification, making it a training-free instantiation of ABP. 

## III. METHODOLOGY

Our contributions are twofold: (1) a training-free purification framework that projects adversarial examples toward the natural image manifold using only the victim classifier; (2) a two-stage purification strategy, Guided Shift and Adaptive Projection, for progressive adversarial restoration. The resulting method improves robustness against unseen attacks without retraining or auxiliary models. 

## A. Adversarial Purification in the Natural Image Manifold

Following the natural image manifold hypothesis [38], [30], natural images are assumed to reside on a specific manifold known as the natural image manifold. Given the classification loss function $\ell ,$ the learning process of DNNs finding optimal parameters θ can be formulated by: 

$$
\min _ {\theta} \ell (f \circ g (\boldsymbol {x}), y; \theta),\tag{1}
$$

where a natural image $\boldsymbol { x }$ is embedded by an embedding function $f ( \cdot ) \ \in \ \mathbb { R } ^ { d }$ and then assigned its predicted label by a decision function $g ( \cdot )$ , and $y ~ \in ~ \mathbb { R }$ is its true label. Since the embedding space in which $f ( x )$ is located can be considered $\mathrm { a s }$ the common space of natural images associated with the decision made by g, this space can be viewed as an approximation of the natural image manifold $\mathcal { M } .$ Therefore, this learning process can be regarded as an attempt to model the natural image manifold. 

Adversarial attack crafts adversarial examples by optimizing the following objective: 

$$
\max _ {\| \boldsymbol {\delta} ^ {*} \| \leq \epsilon} \ell (f \circ g (\boldsymbol {x} + \boldsymbol {\delta} ^ {*}), y),\tag{2}
$$

where  is the maximal norm which defines the set of allowed perturbations for a given example x, in most contexts, such as the Projected Gradient Descent (PGD) [7], $\delta ^ { * }$ is approximated by the local worst-cast δ. 

We are starting with formulating the forward process of $f .$ Suppose $f : \mathbb { R } ^ { n } \overset { \cdot } { \to } \mathbb { R } ^ { d }$ is twice diferentiable, then the forward of $f$ can be defined as: 

$$
f _ {1 \dots l} (\boldsymbol {x}) = f _ {1} \circ f _ {2} \circ \dots \circ f _ {l} (\boldsymbol {x}) = f _ {l} (f _ {l - 1} (f _ {2} \dots f _ {1} (\boldsymbol {x}))),\tag{3}
$$

where $f _ { i }$ typically refers to the output of the $i ^ { t h }$ layer in the function $f .$ Based on the Taylor series, we have the following theorem: 

Theorem 1: Suppose $f : \mathbb { R } ^ { n }  \mathbb { R } ^ { d }$ is twice diferentiable at point x. Let $\begin{array} { r } { e _ { 1 } = \nabla f _ { 1 } ( \pmb { x } ) ^ { T } \pmb { \delta } + \frac { 1 } { 7 } \pmb { \delta } ^ { T } \nabla ^ { 2 } f _ { 1 } ( \pmb { \bar { x } } ) \pmb { \delta } , } \end{array}$ and there exists $w _ { 1 } \in [ 0 , 1 ]$ such that $\bar { \pmb { x } } = w _ { 1 } \pmb { x } + \mathbf { \bar { ( } 1 - } w _ { 1 } ) ( \pmb { x } + \pmb { \delta } )$ , then we have the forward of $f \colon$ 

$$
f _ {1 \dots l} (\boldsymbol {x} + \boldsymbol {\delta}) = f _ {1 \dots l} (\boldsymbol {x}) + e _ {l} (\boldsymbol {\delta}),\tag{4}
$$

where 

$$
\begin{array}{l} e _ {l} (\boldsymbol {\delta}) = \nabla f _ {l} (f _ {1 \dots l - 1} (\boldsymbol {x})) ^ {T} e _ {l - 1} (\boldsymbol {\delta}) \\ \qquad + \frac {1}{2} e _ {l - 1} (\boldsymbol {\delta}) ^ {T} \nabla^ {2} \bar {f} _ {1 \dots l - 1} (\boldsymbol {x}) e _ {l - 1} (\boldsymbol {\delta}), \end{array}\tag{5}
$$

and there exists $w _ { l } \in [ 0 , 1 ]$ such that $\bar { f } _ { 1 . . . l - 1 } ( { \pmb x } ) = w _ { l } f _ { 1 . . . l - 1 } ( { \pmb x } ) +$ $( 1 - w _ { l } ) ( f _ { 1 . . . l - 1 } ( \pmb { x } ) + e _ { l - 1 } ( \pmb { \delta } ) )$ 

Proof: By a first-order Taylor series, we have: 

$$
\begin{array}{r l} & f (\pmb {x}) = f (\pmb {x} _ {0}) + \nabla f (\pmb {x} _ {0}) ^ {T} (\pmb {x} - \pmb {x} _ {0}) \\ & \qquad + \frac {1}{2} (\pmb {x} - \pmb {x} _ {0}) ^ {T} \nabla^ {2} f (\bar {\pmb {x}}) (\pmb {x} - \pmb {x} _ {0}). \end{array}\tag{6}
$$

There exists $w \in [ 0 , 1 ]$ such that $\bar { \pmb { x } } = w \pmb { x } + ( 1 - w ) \pmb { x } _ { 0 }$ . For the forward of an adversarial example $\boldsymbol { x } + \boldsymbol { \delta }$ in the first layer $f _ { 1 }$ we have: 

$$
f _ {1} (\boldsymbol {x} + \boldsymbol {\delta}) = f _ {1} (\boldsymbol {x}) + \underbrace {\nabla f _ {1} (\boldsymbol {x}) ^ {T} \boldsymbol {\delta} + \frac {1}{2} \delta^ {T} \nabla^ {2} f _ {1} (\bar {\boldsymbol {x}}) \boldsymbol {\delta}} _ {e _ {1} (\boldsymbol {\delta})}.\tag{7}
$$

Plugging $f _ { 2 }$ into $( 7 ) .$ , we also have: 

$$
\begin{array}{l} f _ {1, 2} (\boldsymbol {x} + \boldsymbol {\delta}) \\ = f _ {2} (f _ {1} (\boldsymbol {x} + \boldsymbol {\delta})) = f _ {2} (f _ {1} (\boldsymbol {x}) + e _ {1} (\boldsymbol {\delta})) \\ = \underbrace {f _ {2} (f _ {1} (\boldsymbol {x}))} _ {f _ {1, 2} (\boldsymbol {x})} + \underbrace {\nabla f _ {2} (f _ {1} (\boldsymbol {x})) ^ {T} e _ {1} (\boldsymbol {\delta}) + \frac {1}{2} e _ {1} (\boldsymbol {\delta}) ^ {T} \nabla^ {2} \bar {f} _ {1} (\boldsymbol {x}) e _ {1} (\boldsymbol {\delta})} _ {e _ {2} (\boldsymbol {\delta})}. \end{array}\tag{8}
$$

(9) 

when $x + \delta$ is forward through the l-th layer, we have Theorem 1.  

For notational simplicity, we denote $f _ { 1 \dots l } ( { \pmb x } ) ~ = ~ f ( { \pmb x } )$ and $e _ { l } ( \delta ) = e ( \delta )$ when l is the last layer of $f .$ Theorem 1 describes how the perturbation $\delta$ is amplified layer by layer during the forward of $f$ so that the embedding of natural image x deviates manifold M and become the outlier, thereby demonstrates the reason for the incorrect decision made by g: 

$$
g (f (\boldsymbol {x} + \boldsymbol {\delta})) = g (f (\boldsymbol {x}) + e (\boldsymbol {\delta})) \neq g (f (\boldsymbol {x})),\tag{10}
$$

where $e ( \delta )$ can be viewed as the deviation distance from the natural image manifold. As shown in Fig. 2(a), the adversarial images induced by malicious attacks on natural samples seriously deviate from the natural image manifold. 

By this formulation, adversarial purification can be naturally seen as the process of estimating $e ( \delta )$ in the embedding space, the approximation of the natural image manifold. This means the adversarial embedding $f ( { \bf { x } } _ { \mathrm { { a d v } } } ) ~ = ~ f ( { \bf { x } } + \delta )$ can return the manifold along the same path −e(δ). While precise estimation of e(δ) is challenging, it is fortunate that only an approximation, denoted as ˜e(δ), is suficient to move the adversarial embedding back within the manifold. As can be observed in Fig. 2(e), although the adversarial image after the blur operation does not fall exactly onto the original image, this favorable direction is suficient to serve as a proxy target to guide the adversarial image correctly onto the natural manifold, as shown in Fig. 2(c) and Fig. 2(d). We will elaborate on this novel purification pipeline ZeroPur in the following two subsections. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/46e211e5538ed81078d65ad6d79b393ee48e1028f6afe650b327ec0e602512d7.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/ee2de538c7ed029c81c6d5a15274d1ced536b2bfdabb0aa301685d7a2f5db17a.jpg)



(e) 2D trajectory



Fig. 2. The impact of adversarial samples and their improvement through diferent operations, visualized using t-SNE [37]. (a) AutoAttack [6] causes adversarial samples to deviate from the manifold; (b) Gaussian Blur, (c) Guided Shift and (d) ZeroPur (Ours) reverse this deviation to varying degrees. (e) Feature trajectories under adversarial attack and the blur operation, indicating that simple blurring operator can provide a promising direction toward the natural image manifold.


## B. Guided Shift

Considering adversarial purification as an inverse process to adversarial attacks, we can emulate Eq. (2) to formulate the optimization objective used to estimate ˜e(δ): 

$$
\min _ {\boldsymbol {\delta} _ {\mathrm{pfy}}} \ell (f \circ g (\boldsymbol {x} _ {\mathrm{adv}} + \boldsymbol {\delta} _ {\mathrm{pfy}}), y)\tag{11}
$$

$$
\text { s.t. } \quad \| \boldsymbol {\delta} _ {\mathrm{pfy}} \| \leq \epsilon_ {\mathrm{pfy}} \text {   and   } e (\boldsymbol {\delta} _ {\mathrm{pfy}}) = - \tilde {e} (\boldsymbol {\delta}) \approx - e (\boldsymbol {\delta}),\tag{12}
$$

where $ { \delta _ { \mathrm { p f y } } }$ and $\epsilon _ { \mathrm { p f y } }$ are defined to correspond to δ and  in Eq. (2) to ofset the perturbation. However, even if $\epsilon _ { \mathrm { a d v } }$ can be considered as a hyperparameter, the ground-truth label y is not accessible. External model-based adversarial purification [17], [18], [34], [33] typically train a purification model to minimize the global $\ell _ { \mathrm { p f y } }$ . Auxiliary function-based adversarial method [14], [15], [19] tends to design a suitable $\ell _ { \mathrm { p f y } }$ to complete purification without relying on external generative models. They need to retrain the classifier or parameterized auxiliary function to efectively cooperate in removing adversarial perturbations, which means these methods all introduce parameters Θ in $\ell _ { \mathrm { p f y } }$ 

$$
\min _ {\boldsymbol {\delta} _ {\mathrm{pfy}}} \ell_ {\mathrm{pfy}} (f (\boldsymbol {x} _ {\mathrm{adv}} + \boldsymbol {\delta} _ {\mathrm{pfy}}); \Theta).\tag{13}
$$

Based on our assumption in Section III-A that adversarial images are outliers of the natural image manifold and the purification process can be considered as returning them to this manifold, we aim to design $\ell _ { \mathrm { p f y } }$ without Θ by allowing them to shift towards the manifold adaptively: 

$$
\min _ {\boldsymbol {\delta} _ {\mathrm{pfy}}} \ell_ {\mathrm{pfy}} ^ {\star} (f (\boldsymbol {x} _ {\mathrm{adv}} + \boldsymbol {\delta} _ {\mathrm{pfy}}).\tag{14}
$$

We are starting to investigate whether a simple image transformation, such as color jitter, grayscale, gaussian blur, solarization, and equalization, can shift adversarial images towards the natural image manifold. Fortunately, as shown in Fig. 2(e) the blurring operation nearly provides a genuine direction toward the natural samples for the adversarial examples. This phenomenon suggests that a simple blurring operator can bring adversarial examples closer to the manifold. 

Therefore, we can accumulate this reversion to guide the adversarial examples back towards the manifold. For instance, we can pull the distance between adversarial examples and their blurred counterparts in the embedding space, which allows adversarial examples to converge closer to the natural image manifold. The distance of feature embeddings is defined by the Cosine Similarity: 

$$
d (z _ {\mathrm{adv}}, z _ {\mathrm{adv}} ^ {\prime}) = \frac {z _ {\mathrm{adv}} \cdot z _ {\mathrm{adv}} ^ {\prime}}{| | z _ {\mathrm{adv}} | | | | z _ {\mathrm{adv}} ^ {\prime} | |},\tag{15}
$$

where $z _ { \mathrm { a d v } }$ and $z _ { \mathrm { a d v } } ^ { \prime }$ are the embeddings of adversarial examples and their blurred counterparts, respectively. we can shift the adversarial example $\pmb { x } _ { \mathrm { a d v } }$ by the gradient of Eq. (15): 

$$
\boldsymbol {x} _ {\mathrm{adv}} ^ {+} = \boldsymbol {x} _ {\mathrm{adv}} + \eta_ {1} \cdot \nabla_ {\boldsymbol {x} _ {\mathrm{adv}}} d (f (\boldsymbol {x} _ {\mathrm{adv}}), f (\boldsymbol {x} _ {\mathrm{adv}} ^ {\prime})).\tag{16}
$$

Controlling the magnitude of the blurring applied carefully is essential to prevent excessive blurring that could render adversarial examples unrecognizable by the classifier. However, a small magnitude is not suficient to shift images to reverse the distortion caused by adversarial perturbations. We therefore consider to move $\pmb { x } _ { \mathrm { a d v } }$ by Eq. (16) with a small step size $\eta _ { 1 }$ iteratively. This process is referred to as Guided Shift (GS). In each step of GS, we apply the same update rule: 

$$
\boldsymbol {x} _ {\mathrm{g}} ^ {t + 1} = \boldsymbol {x} _ {\mathrm{g}} ^ {t} + \eta_ {1} \cdot \nabla_ {\boldsymbol {x} _ {\mathrm{g}} ^ {t}} d (f (\boldsymbol {x} _ {\mathrm{g}} ^ {t}), f (\tilde {\boldsymbol {x}} _ {\mathrm{g}} ^ {t}))\tag{17}
$$

$$
\tilde {\boldsymbol {x}} _ {\mathrm{g}} ^ {t + 1} = \operatorname{blur} (\boldsymbol {x} _ {\mathrm{g}} ^ {t + 1})\tag{18}
$$

where blur(·) is the blurring operator and $x _ { \mathrm { g } } ^ { 0 } ~ : = ~ x _ { \mathrm { a d v } }$ . The workflow of GS is shown in Algorithm 1, where we use sgn(·) to regulate the step size. 

To demonstrate the process of GS, we employ two blurring operators: the Median filter and Gaussian blur to compute the cosine similarity between single-step result $\boldsymbol { x } _ { \mathrm { g } } ^ { t }$ of GS and the natural image x (?-GS -N), as well as between the blurred counterpart $\tilde { \mathbf { \boldsymbol { x } } } _ { \mathrm { { g } } } ^ { t }$ of $\boldsymbol { x } _ { \mathrm { g } } ^ { t }$ and x $( \star - G S ^ { \prime } - N )$ , as shown in Fig. 3. Interestingly, as GS progresses, both cosine similarities consistently increase, overcoming the inherent limitations of a single blur. Its efectiveness can be qualitatively described by Fig. 2(c), where adversarial examples, guided by their blurred counterparts, gradually approach the natural manifold. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/3a32bd5079c4d90d92a9ed3cae00fd3bf363c1cf8287876c1d9f52cb6bfc1d07.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/7732e3b2d0969228f065d7262add24823ea40ee35f7768cce656426bea2e6d57.jpg)



(a) Median filter (3 × 3)



(b) Median filter (5 × 5)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/83f4999a23745c8b4b28982ce3b6a2b84e6259dc3b7c96af13041ab474388151.jpg)



(c) Gaussian blur (σ= 0.6)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/dea93793eba223abff7b7e71f4bab214941e5818a8b8dc728518bc237653a6a1.jpg)



(d) Gaussian blur (σ= 1.2)



Fig. 3. Details of GS on CIFAR-10.


Algorithm 1 Guided Shift (GS)

Input: Adversarial example $x_{adv}$ ; Iterations $T_{g}$ ; Step size $\eta_{1}$ ; Classifier f; Purification bound $\epsilon_{pfy}$ ; Blurring operator blur( $\cdot$ ).

Output: Guided result $x_{g}$ 1: Random start $x_{g}^{0} \leftarrow x_{adv} + \varepsilon$ // Noise initialization
2: for $t = 0, 1, 2, ..., T_{g} - 1$ do
3: $\tilde{x}_{g}^{t} \leftarrow \text{blur}(x_{g}^{t})$ // Generate manifold guidance
4: $z \leftarrow f(x_{g}^{t}), \tilde{z} \leftarrow f(\tilde{x}_{g}^{t})$ // Extract embeddings
5: $x_{g}^{t+1} \leftarrow x_{g}^{t} + \eta_{1} \cdot \text{sgn}\big(\nabla_{x_{g}^{t}} d(z, \tilde{z})\big)$ // Purify via Eq.(17)
6: $x_{g}^{t+1} \leftarrow \text{Clip}(x_{g}^{t+1}, -\epsilon_{pfy}, \epsilon_{pfy})$ // Constrain perturbation
7: $x_{g}^{t+1} \leftarrow \text{Clip}(x_{g}^{t+1}, 0, 1)$ // Project to pixel space
8: end for
9: $x_{g} \leftarrow x_{g}^{T_{g}}$ 10: return $x_{g}$ 

## C. Adaptive Projection

We can also observe an interesting phenomenon in Fig. 3. Regardless of the type of blurring operators, dash lines $\left( \star - G S ^ { \prime }  – N \right)$ and solid lines (?-GS -N) tend to converge. Therefore, we can have the following assumption: 

Assumption 1: There is a limitation for Guided Shift in that the adversarial images can be guided by their blurred counterparts only toward the manifold rather than fully back to the manifold. In other words, this indicates that Guided Shift approximates a convex function. 

Certainly, this limitation arises from the exceedingly blurred images whose embeddings cannot be recognized correctly by the classifier. To fully return adversarial images to the manifold, we must overcome this limitation. A natural intuition is to allow current images to move adaptively instead of being guided by blurred counterparts, which requires us to target a basic direction for current images. Fortunately, the result of Guided Shift already provides this basic direction. Therefore, we propose Adaptive Projection (AP) that can be defined as: 

$$
\min _ {\boldsymbol {x} _ {\mathrm{p}}} \lambda_ {1} \frac {1}{\| S \|} \sum_ {l \in S} \mathcal {L} _ {l} (\boldsymbol {x} _ {\text { init }}, \boldsymbol {x} _ {\mathrm{g}}, \boldsymbol {x} _ {\mathrm{p}}) + \lambda_ {2} \| \phi (\boldsymbol {x} _ {\mathrm{p}}) - \phi (\boldsymbol {x} _ {\text { init }}) \| _ {2}
$$

$$
\text { s.t. } \quad \| \boldsymbol {x} _ {\mathrm{p}} - \boldsymbol {x} _ {\mathrm{init}} \| \leq \delta_ {\mathrm{pfy}},\tag{19}
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/8801591f87c3bcb75403410d69e9e712661720d929a82f9a50f5c58be3c96ff0.jpg)



(a) AP w/o. PR in Adv æinit


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/391f99fdf1d23385c239fa7cd8af7c8d03fafadde0582d766c853b4961323af7.jpg)



(b) AP in Adv xinit


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/5b09a1af6aa944360e6bbc3638dfc33c32478e7f72af72ece5eccb73c85ae795.jpg)



(c) AP w/o. PR in Nat æinit


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/5fea77764d83c0b852b7bd09f81e9942594e26ef2c024e63f15fe26b0b2e9959.jpg)



(d) AP in Nat xinit



Fig. 4. Intuitive explanation of AP in the context of adversarial or natural x . PR: the perceptual regularization (Eq. (24)).


where $S \subseteq L$ as a candidate in the set $L = \{ l _ { 1 } , l _ { 2 } , \ldots , l _ { m } \}$ of a m layers model $f , \| S \|$ denotes the number of elements of the set $S \cdot { \boldsymbol { x } } _ { \mathrm { i n i t } }$ represents the input image $( \mathrm { i . e . , } x _ { \mathrm { i n i t } } = x _ { \mathrm { a d v } }$ when the input image is adversarial). For the $l ^ { t h }$ layer of classifiers, the first term of Eq. (19) can be written as: 

$$
\mathcal {L} _ {l} (\boldsymbol {x} _ {\text { init }}, \boldsymbol {x} _ {\text { g }}, \boldsymbol {x} _ {\text { p }}) = - \Delta \boldsymbol {u} _ {\text { p }} ^ {l} \cdot \Delta \boldsymbol {u} _ {\text { g }} ^ {l},\tag{20}
$$

where $x _ { \mathrm { p } }$ is the final result, $\Delta \boldsymbol { u } _ { \mathrm { p } } ^ { l }$ and $\Delta \mathbf { { u } } _ { \mathrm { { g } } } ^ { l }$ are two vectors of flattened feature maps defined as follow: 

$$
\Delta \boldsymbol {u} _ {\mathrm{p}} ^ {l} = f _ {l} (\boldsymbol {x} _ {\mathrm{p}}) - f _ {l} (\boldsymbol {x} _ {\mathrm{init}}), \quad \Delta \boldsymbol {u} _ {\mathrm{g}} ^ {l} = f _ {l} (\boldsymbol {x} _ {\mathrm{g}}) - f _ {l} (\boldsymbol {x} _ {\mathrm{init}}),\tag{21}
$$

where $f _ { l }$ denotes feature maps at layer l of the classifier, $\mathbf { \boldsymbol { x } } _ { \mathrm { { p } } }$ is initialized by $x _ { \mathrm { i n i t } }$ . Maximizing Eq. (20) is equivalent to maximizing the projection of $\pmb { u } _ { \mathrm { p } } ^ { l }$ onto ${ \pmb u } _ { \mathrm { g } } ^ { l }$ since $\| \pmb { u } _ { \mathrm { g } } ^ { l } \|$ is a constant. The increase in projection allows $\boldsymbol { x } _ { \mathrm { p } }$ to move freely along the direction of GS, enabling it to independently approach the natural image manifold. 

However, we typically do not know whether an image is adversarial in real-world applications (i.e., $x _ { \mathrm { i n i t } } = x$ when x is natural), repeatedly guiding images by blurred counterparts may cause natural images to deviate from the manifold. As shown in Fig. 4, this deviation will be exacerbated by AP. Therefore, we introduce a perceptual regularization term in Eq. (19). Let $F _ { 1 }$ is the dynamic of Eq. (20): 

$$
F _ {1} = \lambda_ {1} \cdot \nabla_ {\boldsymbol {x} _ {\mathrm{p}}} \frac {1}{\| S \|} \sum_ {l \in S} \mathcal {L} _ {l} (\boldsymbol {x} _ {\text { init }}, \boldsymbol {x} _ {\mathrm{g}}, \boldsymbol {x} _ {\mathrm{p}})\tag{22}
$$

if there exists a momentum $F _ { 2 }$ , such that: 

$$
\left\{ \begin{array}{l l} F _ {1} > F _ {2}, & \boldsymbol {x} _ {\text { init }} \text {   is   adversarial }, \\ F _ {1} <   F _ {2}, & \boldsymbol {x} _ {\text { init }} \text {   is   natural }, \end{array} \right.\tag{23}
$$

then maximizing Eq. (20) allows the result $\boldsymbol { x } _ { p }$ to locate in the natural image manifold. In this work, the dynamic $F _ { 2 }$ can be computed by LPIPS distance [39]. The LPIPS distance $d ( { \pmb x } _ { 1 } , { \pmb x } _ { 2 } )$ between images $x _ { 1 }$ and $x _ { 2 }$ is then defined as $d ( \pmb { x } _ { 1 } , \pmb { x } _ { 2 } ) \ \triangleq \ | | \phi ( \pmb { x } _ { 1 } ) - \phi ( \pmb { x } _ { 2 } ) | | _ { 2 }$ . Let ${ \hat { f } } ( { \pmb x } )$ denote channelnormalized activations at the l-th layer of the classifier. Then, $\begin{array} { r } { \phi ( \pmb { x } ) \triangleq \left( \frac { \hat { f } ( \pmb { x } ) } { \sqrt { w _ { 1 } h _ { 1 } } } , \dots , \frac { \hat { f } ( \pmb { x } ) } { \sqrt { w _ { m } h _ { m } } } \right) } \end{array}$ , where $w _ { l }$ and $h _ { l }$ are the width and height of activations of layer l, respectively. 

Algorithm 2 Adaptive Projection (AP)

Input: Input image $x_{init}$ ; Guided result $x_{g}$ ; Iterations $T_{p}$ ; Classifier f; Purification bound $\epsilon_{pfy}$ ; Candidate layers S.

Output: Adaptive result $x_{p}$ 1: Initialize $x_{p}^{0} \leftarrow x_{init}$ 2: Set step size $\eta_{2} \leftarrow \epsilon_{pfy}/T_{p}$ 3: for t = 0, 1, 2, ..., $T_{p} - 1$ do

4: $L \leftarrow 0$ // Initialize loss for current step

5: for $l \in S$ do

6: $\Delta u_{g}^{l} \leftarrow f_{l}(x_{g}) - f_{l}(x_{init})$ // GS direction

7: $\Delta u_{p}^{l} \leftarrow f_{l}(x_{p}^{t}) - f_{l}(x_{init})$ // Current projection

8: $L \leftarrow L + (-\Delta u_{g}^{l} \cdot \Delta u_{p}^{l})$ // Accumulate loss

9: end for

10: $L \leftarrow \frac{\lambda_{1}}{\|S\|} L + \lambda_{2} \| \phi(x_{p}^{t}) - \phi(x_{init}) \|_{2}$ // Eq.(19) with regularization

11: $x_{p}^{t+1} \leftarrow x_{p}^{t} - \eta_{2} \cdot \text{sgn}(\nabla_{x_{p}^{t}} L)$ // Update projection

12: $x_{p}^{t+1} \leftarrow \text{Clip}(x_{p}^{t+1}, -\epsilon_{pfy}, \epsilon_{pfy})$ // Constrain perturbation

13: $x_{p}^{t+1} \leftarrow \text{Clip}(x_{p}^{t+1}, 0, 1)$ // Project to pixel space

14: end for

15: $x_{p} \leftarrow x_{p}^{T_{p}}$ 16: return $x_{p}$ 

Finally, the momentum $F _ { 2 }$ can be written as: 

$$
F _ {2} = - \lambda_ {2} \cdot \nabla_ {\boldsymbol {x} _ {\mathrm{p}}} \| \phi (\boldsymbol {x} _ {\mathrm{p}}) - \phi (\boldsymbol {x} _ {\mathrm{init}}) \| _ {2}.\tag{24}
$$

In contrast to the original LPIPS objective of approximating human perceptual judgments, our goal here is to ensure that the perceptual distance between $\mathbf { \boldsymbol { x } } _ { \mathrm { { p } } }$ and $x _ { \mathrm { i n i t } } .$ , as measured by the classifier itself, remains small. The workflow of AP is shown in Algorithm 2. 

## IV. EXPERIMENTS

In this section, we evaluate the efectiveness of ZeroPur under various adversarial attacks across diferent datasets and model architectures, including both common attacks and adaptive attacks. We also conduct sensitivity analysis and ablation study to thoroughly examine the impact of ZeroPur’s components, and provide visualizations to illustrate how it guides the purification process. 

## A. Experimental Settings

1) Datasets and Metrics: Three benchmarks CIFAR-10 [40], CIFAR-100 [40], and ImageNet-1K [41] are considered to evaluate our method. In all experiments, we consider two metrics to evaluate the performance of all methods: standard accuracy (SA) and robust accuracy (RA). The standard accuracy measures the performance of the defense method on natural images, while the robust accuracy measures the performance on adversarial images. 

2) SOTA Methods: We compare our method with the state-of-the-art adversarial training methods reported in the standard benchmark RobustBench [42], as well as with other representative adversarial training and purification methods [10], [14], [15], [17], [18], [33], [34], [36], [43], [44], [45], [46], [47], [48], [49], [50], [51]. In addition, 

Gaussian Blur is included as a simple preprocessing baseline to distinguish the efect of blur-based transformation from the proposed feature-guided purification mechanism in ZeroPur. The adversarial training methods provided by RobustBench [42] are available at https://robustbench.github.io. The code for adversarial purification methods is obtained from their respective oficial implementations. 

3) Adversarial Attacks: We evaluate our methods with four attacks: PGD [7], AutoAttack [6], DI<sup>2</sup>-FGSM [4], and BPDA [20]. PGD is a widely used iterative adversarial attack, often considered a strong first-order baseline. AutoAttack is a more powerful attack commonly used in most defense studies. We also use DI<sup>2</sup>-FGSM to seek whether an attack robust to the blurring operator can afect our method. Additionally, we consider BPDA to attack our purification module in the worstcase scenario. 

• PGD [7]. The Projected Gradient Descent (PGD) attack generates adversarial examples by iteratively applying gradient ascent on the input and projecting the perturbed input back into the -ball around the original image. In our experiments, we use a step size of $\alpha = 2 / 2 5 5$ and set the perturbation bound to $L _ { \infty } = 8 / 2 5 5$ 

• AutoAttack [6]. We use AutoAttack<sup>1</sup> to compare with the start-of-the-art methods. There are two versions of AutoAttack: (i) the STANDARD including AGPD-CE, AGPD-T, FAB-T, and Square, and (ii) the RAND version including APGD-CE and APGD-DLR. Considering that most of the adversarial purifications choose the RAND version, all the performance in this work we report is also in the RAND version. 

• DI<sup>2</sup>-FGSM [4]. DI<sup>2</sup>-FGSM crafts adversarial examples by applying various transformations, enhancing their robustness against blurring operations. We use this attack to evaluate ZeroPur in Section IV-F, implemented by torchattacks<sup>2</sup> [52]. 

• BPDA [20]. We use BPDA, approximating the gradient of the purifier module (ZeroPur) as 1 during the backward pass. The 10, 20, and 40 iterations are applied in our experiment. Other settings are the same as those used in PGD attack. 

4) Victim Classifiers: The above adversary will attack three victim classifiers, including ResNet-18 [53], ResNet-50 [53], and WideResNet-28-10 [54]. To evaluate the defense performance of ZeroPur against victim classifiers trained with diferent data augmentation strategies (see Section IV-F for details), instead of using the pretrained models from PyTorch or the open source model library timm<sup>3</sup> as we do for ResNet-50, we implement the victim classifiers for ResNet-18 and WideResNet-28-10 ourselves using three data augmentation strategies: ‘Vanilla’, ‘Base’, and ‘Strong’. Table I presents the training settings and natural accuracies. ‘Base’ is the most commonly used data augmentation strategy in adversarial training and purification methods for better natural accuracy. 


TABLE I



NATURAL ACCURACY OF VICTIM CLASSIFIERS UNDER DIFFERENT AUG-MENTATION STRATEGIES: “VANILLA” (NO AUGMENTATION), “BASE” (RESIZECROP + HORIZONTALFLIP), AND “STRONG” (RESIZECROP, COLORJITTER, GRAYSCALE, SOLARIZATION, EQUALIZATION, HORIZONTALFLIP)


<table><tr><td rowspan="2">Victim Classifier</td><td rowspan="2">Augmentation</td><td colspan="2">Natural Accuracy (%)</td></tr><tr><td>CIFAR-10</td><td>CIFAR-100</td></tr><tr><td rowspan="3">ResNet-18</td><td>Vanilla</td><td>83.80</td><td>57.01</td></tr><tr><td>Base</td><td>93.10</td><td>71.58</td></tr><tr><td>Strong</td><td>91.08</td><td>68.53</td></tr><tr><td rowspan="3">WRN-28-10</td><td>Vanilla</td><td>91.34</td><td>71.57</td></tr><tr><td>Base</td><td>93.83</td><td>74.59</td></tr><tr><td>Strong</td><td>91.10</td><td>67.65</td></tr></table>

All classifiers were trained with the SGD optimizer with a cosine decay learning rate schedule and a linear warm-up period of 10 epochs. The weight decay is $5 . 0 \times 1 0 ^ { - 4 }$ and the momentum is 0.9. The initial learning rate is set to 0.1. Classifiers were trained for 120 epochs on 4 Tesla V100 GPUs, where the batch size is 512 per GPU for ResNet-18 and 128 per GPU for WideResNet-28-10. 

It is worth noting that the training here is conducted solely to provide pretrained models under diferent training settings for a comprehensive evaluation of ZeroPur. In practice, ZeroPur can defend against any already trained of-the-shelf model. 

5) Implementation Details: In the Adaptive Projection stage of ZeroPur, the adaptation strength to natural and adversarial samples is governed by two key hyperparameters, $\lambda _ { 1 }$ and $\lambda _ { 2 } .$ Their optimal values were determined through a lightweight grid search. Specifically, for CIFAR-10, we adopt $( 1 0 ^ { - 3 } , 1 0 ^ { 1 } )$ and $( 1 0 ^ { - 3 } , 1 0 ^ { 2 } )$ on ResNet-18 and WRN-28-10, respectively; for CIFAR-100, we use $( 1 0 ^ { - 4 } ,$ 1) and $( 2 \times 1 0 ^ { - 4 } , 1 0 ^ { 1 } )$ on ResNet-18 and WRN-28-10, respectively; and for ImageNet with ResNet-50, we set $( 1 . 5 \times 1 0 ^ { - 5 } , 1 )$ Furthermore, the efect of the iteration numbers $T _ { g }$ (Guided Shift) and $T _ { p }$ (Adaptive Projection) was analyzed on CIFAR-10 using heatmaps of robust and standard accuracy. These analyses demonstrate the inherent stability of ZeroPur with respect to these iteration parameters, as illustrated in Fig. 5. Consequently, and without loss of generality, $T _ { g }$ is uniformly set to 10 and $T _ { p }$ to 50 across all subsequent experiments. Finally, the purification radius $\epsilon _ { p f y }$ is empirically set to 1 25 × $\epsilon _ { a t k }$ for the efective elimination of adversarial perturbations. 

## B. Comparison With Existing Methods

For adversarial defense, adversarial training (AT) involves adversarial examples in the classifier training, and auxiliarybased purification (ABP) introduces an auxiliary function to cooperate with the victim classifier. These methods do not rely on external generative models but still necessitate training auxiliary functions or retraining classifiers. External modelbased purification (EBP) fine-tunes or retrains an external generative model to remove adversarial perturbations in adversarial images. Since the performance of EBP is ensured by the modeling capability of generative models, it typically outperforms ABP. In this section, for a fair comparison, we will first compare our method with both AT and ABP and then compare it with EBP. In Table II, III, and IV, the terms ‘Ext’, $\mathbf { \\delta A u x } ^ { \mathbf { \delta } _ { } }$ , and $\cdot _ { \mathrm { C l s } } ,$ under ‘Require Training’ indicate whether the methods require retraining external generative models, auxiliary functions, or victim classifiers. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/bfb2fb674e9190bdf1c14e02a33e6673a16ae997aee4eb477c75d80eda828ef8.jpg)



(a) Robust accuracy


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/3107ec0d96488ebc4d045d627a6255b83b6212939af910121e543b7bf32d4403.jpg)



(b) Standard accuracy



Fig. 5. Robust and standard accuracy (%) of ZeroPur on CIFAR-10 under diferent iteration numbers of Guided Shift $( T _ { g } )$ and Adaptive Projection $( T _ { p } ) .$ The performance remains stable across a wide range of $( T _ { g } , T _ { p } )$ settings.


1) Comparison With AT & ABP: Table II reports the standard and robust accuracy against AutoAttack $\ell _ { \infty } ~ ( \epsilon ~ =$ 8/255). ZeroPur achieves consistent and significant improvements in robust accuracy, particularly on ResNet-18, with robust accuracies of 69.62% and 41.42% on CIFAR-10 and CIFAR-100, respectively. Notably, several strong AT baselines in Table II leverage large-scale synthetic data during training to further enhance robustness (marked by ‡), whereas ZeroPur still achieves outstanding robustness without requiring any additional data or classifier retraining. Additionally, we report the comparison on ImageNet-1K in Table IV, where ZeroPur improves robust accuracy by 26.49% compared to AT and ABP methods, representing a substantial gain. These results demonstrate that ZeroPur efectively guides adversarial images toward the natural image manifold. Furthermore, our method performs slightly better on smaller architectures (e.g., ResNet-18) than on larger ones (e.g., WideResNet-28-10). This counter-intuitive result occurs because the complex parameters of larger models act as stronger constraints during the purification process, which inadvertently increases the dificulty of efectively mapping adversarial images back to the natural image manifold. 

2) Comparison With EBP: Although generative modelbased purification methods achieve outstanding performance due to their large scale and computational cost, our method still achieves comparable or state-of-the-art performance. Table III and Table IV report comparisons between ZeroPur and representative EBP methods. On CIFAR-10, ZeroPur achieves robust accuracy comparable to existing EBP defenses. For completeness, we additionally report ZeroPur<sup>†</sup> (see Section IV-F), where the same training-free purification pipeline is applied to a victim classifier trained with stronger data augmentation. Under this evaluation setting, ZeroPur<sup>†</sup> further improves the performance among EBP methods. Notably, on the highly challenging ImageNet-1K dataset, ZeroPur also achieves state-of-the-art robust accuracy. Specifically, our full pipeline, GS+AP (ZeroPur), obtains a robust accuracy of 67.09% and a standard accuracy of 71.88%. This represents significant improvements of 4.93% and 4.96%, respectively, compared to Mimicdifusion [33], the leading EBP method in terms of robustness. This result highlights the eficacy of our method in achieving superior performance without relying on large, resource-intensive external models. 


TABLE II



PERFORMANCE COMPARISON WITH ADVERSARIAL TRAINING (AT) AND AUXILIARY-BASED PURIFICATION (ABP) METHODS UNDER AUTOATTACK $\ell _ { \infty }$ ( = 8/255).  AND  DENOTE AT AND ABP METHODS, RESPECTIVELY. <sup>‡</sup> INDICATES THE REQUIREMENT OF EXTRA DATA. * INDICATES THE METHOD USES WIDERESNET-34-10 AS A CLASSIFIER


<table><tr><td colspan="2">Require Training</td><td colspan="3">ResNet-18</td><td colspan="3">WideResNet-28-10</td></tr><tr><td>Cls</td><td>Aux</td><td>Method</td><td>SA(%)</td><td>RA(%)</td><td>Method</td><td>SA(%)</td><td>RA(%)</td></tr><tr><td colspan="8">CIFAR-10</td></tr><tr><td>✓</td><td>✘</td><td>◇ Gowal et al. [55]‡</td><td>87.35</td><td>58.50</td><td>◇ Rebuffi et al. [56]‡</td><td>85.97</td><td>60.73</td></tr><tr><td>✓</td><td>✘</td><td>◇ Sehwag et al. [57]‡</td><td>84.60</td><td>55.70</td><td>◇ Gowal et al. [55]‡</td><td>87.50</td><td>63.38</td></tr><tr><td>✓</td><td>✘</td><td>◇ Rade et al. [58]‡</td><td>86.86</td><td>57.09</td><td>◇ Pang et al. [59]‡</td><td>88.61</td><td>61.04</td></tr><tr><td>✓</td><td>✘</td><td>◇ Addepalli et al. [9]</td><td>85.71</td><td>52.50</td><td>◇ Xu et al. [44]‡</td><td>93.69</td><td>63.89</td></tr><tr><td>✓</td><td>✘</td><td>◇ Li et al. [43]</td><td>83.45</td><td>52.52</td><td>◇ Jin et al. [10]‡</td><td>88.93</td><td>61.45</td></tr><tr><td>✓</td><td>✘</td><td>◇ Zhou et al. [45]</td><td>90.86</td><td>50.18</td><td>◇ Chen et al. [46]</td><td>89.50</td><td>62.76</td></tr><tr><td>✓</td><td>✘</td><td>◇ Shi et al. [15]</td><td>84.07</td><td>66.62</td><td>◇ Shi et al. [15]</td><td>91.89</td><td>68.56</td></tr><tr><td>✘</td><td>✓</td><td>◇ Mao et al. [14]</td><td>-</td><td>58.20</td><td>◇ Mao et al. [14]</td><td>-</td><td>67.15</td></tr><tr><td>✘</td><td>✓</td><td>◇ Kulkarni et al. [47]</td><td>85.18</td><td>54.53</td><td>◇ Hwang et al. [19]*</td><td>82.22</td><td>56.63</td></tr><tr><td>✘</td><td>✘</td><td>Gaussian Blur</td><td>76.35</td><td>29.93</td><td>Gaussian Blur</td><td>76.24</td><td>28.16</td></tr><tr><td>✘</td><td>✘</td><td>◇ GS</td><td>49.56</td><td>58.82</td><td>◇ GS</td><td>50.24</td><td>59.68</td></tr><tr><td>✘</td><td>✘</td><td>◇ GS+AP (ZeroPur)</td><td>92.56</td><td>69.62</td><td>◇ GS+AP (ZeroPur)</td><td>91.81</td><td>68.60</td></tr><tr><td colspan="8">CIFAR-100</td></tr><tr><td>✓</td><td>✘</td><td>◇ Rade et al. [58]‡</td><td>61.50</td><td>28.88</td><td>◇ Rebuffi et al. [56]‡</td><td>59.18</td><td>30.81</td></tr><tr><td>✓</td><td>✘</td><td>◇ Addepalli et al. [9]</td><td>65.45</td><td>27.69</td><td>◇ Pang et al. [59]‡</td><td>63.66</td><td>31.08</td></tr><tr><td>✓</td><td>✘</td><td>◇ Zhou et al. [45]</td><td>64.02</td><td>28.82</td><td>◇ Jin et al. [10]‡</td><td>63.77</td><td>31.29</td></tr><tr><td>✓</td><td>✘</td><td>◇ Shi et al. [15]</td><td>52.91</td><td>32.38</td><td>◇ Shi et al. [15]</td><td>61.01</td><td>34.37</td></tr><tr><td>✘</td><td>✓</td><td>◇ Mao et al. [14]</td><td>-</td><td>25.45</td><td>◇ Mao et al. [14]</td><td>-</td><td>33.16</td></tr><tr><td>✘</td><td>✓</td><td>◇ Kulkarni et al. [47]</td><td>65.37</td><td>32.55</td><td>◇ Hwang et al. [19]*</td><td>64.73</td><td>32.86</td></tr><tr><td>✘</td><td>✘</td><td>Gaussian Blur</td><td>49.46</td><td>20.65</td><td>Gaussian Blur</td><td>50.41</td><td>20.56</td></tr><tr><td>✘</td><td>✘</td><td>◇ GS</td><td>30.42</td><td>34.35</td><td>◇ GS</td><td>26.56</td><td>32.06</td></tr><tr><td>✘</td><td>✘</td><td>◇ GS+AP (ZeroPur)</td><td>52.45</td><td>41.42</td><td>◇ GS+AP (ZeroPur)</td><td>64.88</td><td>34.58</td></tr></table>


TABLE III



PERFORMANCE COMPARISON WITH EXTERNAL MODEL-BASED PURIFI-CATION (EBP) METHODS ON CIFAR-10 UNDER AUTOATTACK `<sub>∞</sub>( = 8/255).  AND  DENOTE EBP AND ABP METHODS, RESPEC-TIVELY. <sup>†</sup> INDICATES THAT ZEROPUR IS APPLIED TO A VICTIM CLASSIFIER TRAINED WITH STRONG DATA AUGMENTATION


<table><tr><td colspan="2">Require Training</td><td colspan="3">WideResNet-28-10</td></tr><tr><td>Cls</td><td>Ext</td><td>Method</td><td>SA(%)</td><td>RA(%)</td></tr><tr><td>X</td><td>√</td><td>◇ Yoon et al. [17]</td><td>85.66</td><td>59.53</td></tr><tr><td>X</td><td>√</td><td>◇ Ughini et al. [48]</td><td>-</td><td>59.57</td></tr><tr><td>X</td><td>√</td><td>◇ Nie et al. [18]</td><td>89.02</td><td>70.64</td></tr><tr><td>X</td><td>√</td><td>◇ Lee et al. [34]</td><td>90.16</td><td>70.47</td></tr><tr><td>X</td><td>√</td><td>◇ Lin et al. [36]</td><td>90.62</td><td>72.85</td></tr><tr><td>X</td><td>√</td><td>◇ Bai et al. [49]</td><td>91.41</td><td>77.08</td></tr><tr><td>X</td><td>X</td><td>◇ ZeroPur</td><td>91.81</td><td>68.60</td></tr><tr><td>X</td><td>X</td><td>◇ ZeroPur<eq>^{\dagger}</eq></td><td>85.02</td><td>82.76</td></tr></table>

To improve comparison transparency, Gaussian Blur is explicitly included as a preprocessing baseline. As shown in Tables II and IV, Gaussian Blur consistently underperforms ZeroPur, indicating that the gains of ZeroPur cannot be attributed solely to preprocessing but arise from feature-guided manifold projection. Notably, although Gaussian Blur achieves competitive performance on ImageNet-1K and even surpasses several existing defenses, this does not imply that blurring itself performs purification. Instead, blur only provides a coarse manifold-oriented initialization, which ZeroPur further refines through iterative optimization for efective purification. 


TABLE IV



PERFORMANCE COMPARISON WITH ADVERSARIAL TRAINING (AT), AUXILIARY-BASED PURIFICATION (ABP), AND EXTERNAL MODEL-BASED PURIFICATION (EBP) METHODS ON IMAGENET-1K UNDER AUTOATTACK ` ( = 4/255). , , AND  DENOTE AT, ABP, AND EBP METHODS, RESPECTIVELY


<table><tr><td colspan="3">Require Training</td><td colspan="3">ResNet-50</td></tr><tr><td>Cls</td><td>Aux</td><td>Ext</td><td>Method</td><td>SA(%)</td><td>RA(%)</td></tr><tr><td>√</td><td>✗</td><td>✗</td><td>◇ Wong et al. [23]</td><td>55.62</td><td>26.24</td></tr><tr><td>√</td><td>✗</td><td>✗</td><td>◇ Salman et al. [60]</td><td>64.02</td><td>34.96</td></tr><tr><td>√</td><td>✗</td><td>✗</td><td>◇ Bai et al. [61]</td><td>67.38</td><td>35.51</td></tr><tr><td>√</td><td>✗</td><td>✗</td><td>◇ Chen et al. [50]</td><td>68.76</td><td>40.60</td></tr><tr><td>✗</td><td>√</td><td>✗</td><td>◇ Mao et al. [14]</td><td>-</td><td>31.32</td></tr><tr><td>✗</td><td>√</td><td>✗</td><td>◇ Kulkarni et al. [47]</td><td>64.10</td><td>37.36</td></tr><tr><td>✗</td><td>✗</td><td>√</td><td>◇ Nie et al. [18]</td><td>67.79</td><td>40.93</td></tr><tr><td>✗</td><td>✗</td><td>√</td><td>◇ Lee et al. [34]</td><td>70.74</td><td>46.31</td></tr><tr><td>✗</td><td>✗</td><td>√</td><td>◇ Song et al. [33]</td><td>66.92</td><td>62.16</td></tr><tr><td>✗</td><td>✗</td><td>√</td><td>◇ Pei et al. [51]</td><td>71.88</td><td>59.77</td></tr><tr><td>✗</td><td>✗</td><td>✗</td><td>Gaussian Blur</td><td>71.29</td><td>60.35</td></tr><tr><td>✗</td><td>✗</td><td>✗</td><td>◇ GS</td><td>63.38</td><td>65.72</td></tr><tr><td>✗</td><td>✗</td><td>✗</td><td>◇ GS+AP (ZeroPur)</td><td>71.88</td><td>67.09</td></tr></table>

## C. Result on Adaptive Attack

To more realistically demonstrate the robustness of our method, we consider the scenario where the adversary has full knowledge of our defense strategy. Intuitively, in order to undermine the efectiveness of our method, the adversary needs to achieve two objectives simultaneously: (1) generate adversarial examples that can cause the model to make incorrect predictions; (2) ensure that, after applying a blurring process, these adversarial examples no longer provide a purification benefit. Mathematically, this can be formulated as: 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/d50c6f71fa6861ca74339aba864107245959c41e51b439faa24f5b7839be0033.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/4114906409929dff776693b66c8851015a857cc6a35923dacf27f742eb7231be.jpg)



(a) ResNet-18



(b) WideResNet-28-10



Fig. 6. Robust accuracy of defense-aware attacks under diferent $\lambda _ { a }$ values. We vary $\lambda _ { a }$ from 0 to $1 0 ^ { 4 }$ and report results on two standard models (ResNet-18 and WideResNet-28-10) on CIFAR-10. Increasing $\lambda _ { a }$ not only weakens the gain of our method over the baseline (reducing the diference) but also decreases the attack efectiveness against standard models. The optimal attack occurs at $\lambda _ { a } = 0 ,$ , i.e., the standard attack without targeting the GS defense.


$$
\left\{ \begin{array}{l} \max \ell (f \circ g (\boldsymbol {x} _ {\mathrm{adv}}), y) \\ \min - d (f (\boldsymbol {x} _ {\mathrm{adv}}), f (\boldsymbol {x} _ {\mathrm{adv}} ^ {\prime})) \end{array} \right. \quad \text { s.t. } \| \boldsymbol {x} _ {\mathrm{adv}} - \boldsymbol {x} \| \leq \epsilon\tag{25}
$$

here, $d ( \cdot , \cdot )$ denotes the cosine similarity, and $\pmb { x } _ { \mathrm { a d v } } ^ { \prime }$ is the blurred counterpart of $\pmb { x } _ { \mathrm { a d v } }$ . Following CW [62], in our implementation, we optimize $x _ { \mathrm { a d v } }$ by maximizing the following formula: 

$$
\mathcal {L} _ {a} = \ell (f \circ g (\boldsymbol {x} _ {\mathrm{adv}}), y) + \lambda_ {a} d (f (\boldsymbol {x} _ {\mathrm{adv}}), f (\boldsymbol {x} _ {\mathrm{adv}} ^ {\prime}))\tag{26}
$$

where $\lambda _ { a }$ controls the degree to which the adversary attacks our GS. The above equation shows that the adversary attempts to generate adversarial examples by bypassing our guided shift; if the generated examples have the same embedding as the blurred ones, our GS will no longer provide any guidance. However, the adversary must balance such a multi-objective attack, which results in adversarial examples that are not truly adversarial when the attack is focused on our method. 

Fig. 6 shows the performance of the adaptive attack on CIFAR-10. We use a PGD attack with 40 steps and a perturbation bound of $L _ { \infty } = 8 / 2 5 5$ , varying $\lambda _ { a }$ from 0 to 10<sup>4</sup>, where $\lambda _ { a } ~ = ~ 0$ corresponds to the standard PGD attack without considering our defense strategy. The results indicate that as $\lambda _ { a }$ increases, more attack budget is allocated to targeting the GS defense, which reduces the advantage of our method over the baseline (smaller diference). However, at the same time, the attack efectiveness against the baseline also drops significantly (curve rises). Although adaptive attacks can diminish the extra gain brought by our method, doing so greatly sacrifices the original classification attack success rate. Notably, unlike prior work [14], our baseline is a non-robust standard model, which means a much larger $\lambda _ { a }$ is required to completely neutralize our defense relative to the baseline. This, however, entirely contradicts the goal of adversarial attacks, making it unworthy for the adversary to account for our defense. Therefore, even under defense aware attack, our method consistently demonstrates efective protection compared to the baseline. 


TABLE V



RA (%) AGAINST BPDA $\ell _ { \infty }$ ( = 8/255) ON CIFAR-10


<table><tr><td>Setting</td><td>Model</td><td>PGD-10</td><td>PGD-20</td><td>PGD-40</td></tr><tr><td rowspan="2">Vanilla</td><td>WRN</td><td>50.61</td><td>50.71</td><td>50.54</td></tr><tr><td>R18</td><td>34.44</td><td>34.88</td><td>32.18</td></tr><tr><td rowspan="2">Base</td><td>WRN</td><td>34.16</td><td>33.38</td><td>34.42</td></tr><tr><td>R18</td><td>39.88</td><td>39.90</td><td>39.48</td></tr><tr><td rowspan="2">Strong</td><td>WRN</td><td>68.84</td><td>69.45</td><td>68.50</td></tr><tr><td>R18</td><td>70.65</td><td>70.45</td><td>70.43</td></tr></table>

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/608a36ea2213f7152c4648c683826b87706007d9436bc2bfa5b4bfc8cf607b97.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/47a9ae3bc5451013c5cec7b0be79e412c4152a1d23803cd796e445a835a4e747.jpg)



(a) Blur vs. TVM



(b) Ablation of PR



Fig. 7. (a) Robust accuracy against $\mathrm { D I } ^ { 2 }$ -FGSM and AutoAttack on CIFAR-10 by Blur and TVM. (b) Ablation study of perceptual regularization on CIFAR-10.


## D. Result on Other Attack

1) ZeroPur Defense Against Attacks That Bypass the Purification Module: The eficiency of purification methods can be challenged by the BPDA attack that approximates gradients, bypassing the purification module. Table V reports the performance of ZeroPur defense against BPDA attack. We can observe that the robust accuracy of ZeroPur decreases, but remains stable, indicating that ZeroPur provides acceptable defense. 

2) ZeroPur Defense Against Adversarial Attacks Robust to Blurring: ZeroPur employs blurring to project adversarial images back onto the natural image manifold. Although certain attacks, such as DI<sup>2</sup>-FGSM [4], exhibit inherent resistance to blurring, they are still not entirely immune to ZeroPur. As shown in Fig. 7(a), replacing the blurring operator with TVM [27] leads to improved purification. The robust accuracy against AutoAttack increases to 75.96% without training, which outperforms the optimal performance of GS (Blur) +AP by 6.34%. This result also demonstrates that ZeroPur is not limited to blurring and can generalize to other operators. 

## E. Ablation Study

To validate the efectiveness of perceptual regularization (PR) in Eq. (19), we conducted ablation studies, and the experimental results are illustrated in Fig. 7(b). The results compare models trained with and without PR on diferent architectures, including ResNet-18 (R18) and WideResNet-28-10 (WRN). As shown in the figure, models without PR (green markers) generally achieve lower standard accuracy, while incorporating PR (red markers) significantly improves standard accuracy without sacrificing robust accuracy. This phenomenon is consistent across diferent training settings, such as 


TABLE VI



SA / RA (%) ON CIFAR-10 WITH DIFFERENT AUGMENTATIONS UNDER VARYING BLURRING OPERATORS. THE BOLD INDICATES THE BEST HARMONIC MEAN OF SA AND RA, MEASURED BY THE F1 SCORE $\begin{array} { r } { ( F 1 = 2 \cdot \frac { S A \cdot R A } { S A + R A } ) } \end{array}$


<table><tr><td rowspan="2">Operator</td><td rowspan="2">Level</td><td colspan="3">ResNet-18</td><td colspan="3">WRN-28-10</td></tr><tr><td>Vanilla</td><td>Base</td><td>Strong</td><td>Vanilla</td><td>Base</td><td>Strong</td></tr><tr><td rowspan="3">Median</td><td>3 × 3</td><td>82.04/ 59.38</td><td>92.34/ 72.27</td><td>90.90/ 60.74</td><td>91.22/ 59.16</td><td>91.81/ 67.56</td><td>90.65/ 70.01</td></tr><tr><td>5 × 5</td><td>83.73/ 34.17</td><td>91.87/ 64.81</td><td>90.92/ 44.63</td><td>91.06/ 39.81</td><td>91.34/ 58.41</td><td>88.97/ 50.49</td></tr><tr><td>7 × 7</td><td>83.66/ 27.25</td><td>91.56/ 54.41</td><td>90.87/ 34.68</td><td>90.97/ 28.94</td><td>90.34/ 48.26</td><td>87.70/ 40.58</td></tr><tr><td rowspan="3">Gaussian</td><td>σ = 0.6</td><td>83.57/ 38.82</td><td>91.64/ 65.43</td><td>90.72/ 64.92</td><td>91.09/ 53.21</td><td>90.02/ 58.31</td><td>90.68/ 73.79</td></tr><tr><td>σ = 1.2</td><td>83.63/ 26.20</td><td>92.56/ 69.62</td><td>90.05/ 83.84</td><td>91.14/ 27.97</td><td>91.81/ 68.80</td><td>85.02/ 82.76</td></tr><tr><td>σ = 1.8</td><td>83.69/ 20.45</td><td>92.36/ 60.67</td><td>90.79/ 67.89</td><td>51.26/ 26.82</td><td>35.95/ 59.91</td><td>80.27/ 78.82</td></tr></table>


TABLE VII



GENERALIZATION PERFORMANCE OF ZEROPUR ON CIFAR-10 (RESNET-18) BY VARYING THE PERTURBATION RADIUS $\epsilon _ { p f y }$ AND THE ATTACK RADIUS $\epsilon _ { a t k }$ . THE VALUES REPRESENT SA / RA (%)


<table><tr><td rowspan="2"><eq>\epsilon_{atk}</eq></td><td colspan="6"><eq>\epsilon_{pfy}</eq></td></tr><tr><td><eq>0.5\epsilon_{atk}</eq></td><td><eq>0.75\epsilon_{atk}</eq></td><td><eq>1\epsilon_{atk}</eq></td><td><eq>1.25\epsilon_{atk}</eq></td><td><eq>1.5\epsilon_{atk}</eq></td><td><eq>2\epsilon_{atk}</eq></td></tr><tr><td>4/255</td><td>92.05 / 30.15</td><td>89.95 / 70.20</td><td>88.64 / 74.88</td><td>87.57 / 73.48</td><td>87.61 / 70.71</td><td>87.31 / 66.56</td></tr><tr><td>8/255</td><td>92.71 / 34.71</td><td>92.48 / 65.87</td><td>92.54 / 70.27</td><td>92.56 / 69.62</td><td>92.43 / 67.60</td><td>92.35 / 65.96</td></tr><tr><td>16/255</td><td>92.55 / 24.60</td><td>92.56 / 45.18</td><td>92.28 / 53.11</td><td>92.27 / 54.77</td><td>91.86 / 54.72</td><td>91.39 / 54.35</td></tr></table>

Vanilla, Base, and Strong, confirming that PR can efectively enhance model performance in the adaptive projection stage. 

## F. Sensitivity Analysis

In our method, the strength of the blur operator naturally afects purification performance. Therefore, we conduct a sensitivity analysis to investigate the interaction between blur strength and the training recipe of the victim classifier. Specifically, we evaluate ZeroPur on pretrained victim classifiers trained with three augmentation strategies (‘Vanilla’, ‘Base’, and ‘Strong’), using Median filters $( 3 \times 3 , 5 \times 5 , 7 \times 7 )$ and Gaussian blurs $( \sigma ~ = ~ 0 . 6 , ~ 1 . 2 , ~ 1 . 8 )$ . It is important to note that these augmentation strategies are used only to obtain alternative victim classifiers for analysis purposes. The ZeroPur purification pipeline itself remains unchanged and requires no additional training. 

Table VI reports the resulting standard and robust accuracies. When the victim classifier is trained without strong augmentation, aggressive blur operations tend to produce lowquality embeddings, reducing the efectiveness of Guided Shift. In contrast, classifiers trained with strong augmentation are inherently more tolerant to blurred inputs, allowing ZeroPur to benefit from stronger blur strength and achieve higher robust accuracy. For commonly used pretrained classifiers (e.g., standard PyTorch models), moderate blur strengths generally provide the best trade-of between standard and robust accuracy, which is quantitatively measured by their harmonic mean (i.e., the F1 score). Accordingly, ZeroPur adopts a Median filter $( 3 \times 3 )$ for ‘Vanilla’ classifiers and Gaussian blur $( \sigma = 1 . 2 )$ for both ‘Base’ and ‘Strong’ classifiers throughout the paper. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/d63d06aaa9b1972bb2cc80340784cf87294e375432860c5a0e95611cc7f54273.jpg)


Fig. 8 further illustrates the standard and robust accuracies on CIFAR-10 and CIFAR-100 using ResNet-18 and WideResNet-28-10. Consistent with the observations in 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/f56397c034d84c5e8412b99af98d2bc36fdc5fb764f0488fbfadd5a1f4b6c20a.jpg)



(a) ResNet-18



(b) WideResNet-28-10



Fig. 8. SA and RA (%) of classifiers trained with three-level data augmentation on (a) ResNet-18 and (b) WideResNet-28-10.


Table VI, stronger data augmentation during classifier training improves robustness to blurred inputs, which in turn enhances the efectiveness of ZeroPur. 

## G. Generalization Across Attack and Purification Radii

To validate the generalization of ZeroPur, we analyze model performance by varying the pixel perturbation radius $\epsilon _ { p f y }$ relative to the attack radius $\epsilon _ { a t k } .$ , with results reported in Table VII. 

The experimental results strongly support the condition $\epsilon _ { p f y } \ge \epsilon _ { a t k }$ as essential for optimal robust performance. Setting the defense radius $\epsilon _ { p f y }$ to be greater than or equal to the attack radius $\epsilon _ { a t k }$ ensures that the defense mechanism operates within a suficient perturbation space, which is critical for accurately estimating and efectively eliminating the adversarial direction. The robust accuracy remains high and stable across diferent $\epsilon _ { p f y }$ values once this condition is met (e.g., at $\epsilon _ { a t k } = 8 / 2 5 5$ , the robust accuracy is consistently high from $\epsilon _ { p f y } = 1 \epsilon _ { a t k } ~ { \mathrm { t o } } 2 \epsilon _ { a t k } ~ )$ . 

Conversely, when $\epsilon _ { p f y }$ is smaller than $\epsilon _ { a t k }$ , the defense space is limited, making it insuficient for efective perturbation elimination. Given that real-world adversarial attacks are typically constrained by a small $\epsilon _ { a t k }$ for stealth, and the defense radius $\epsilon _ { p f y }$ is user-defined and can be set generously, satisfying the necessary condition $\epsilon _ { p f y } \ \ge \ \epsilon _ { a t k }$ is highly practical and advantageous. Therefore, we recommend setting a suficiently large $\epsilon _ { p f y }$ to ensure stable and high robust accuracy. Based on this analysis, we set $\epsilon _ { p f y }$ to $1 . 2 5 \times \epsilon _ { a t k }$ as the optimal baseline configuration. 


AP



Nat.



Adv.



GS



AP



Nat.


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/e83e7c75b14013b2a3741ecbf2f44cb098dd7dcfbe05f014abe64b2b56545ad2.jpg)



(a) Examples purified by GS



GS


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/4190d78be12428588991747c51856c2a569a9ea145fd934b3862f70fac07bf13.jpg)



(b) Examples purified by GS+AP


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/ddd44f20d1f4ef4954d8a4afa4e8883f105d0f3271ff54b479fc2e73f9146de8.jpg)



(c) Failure Cases



Fig. 9. Visual examples of ZeroPur against $\ell _ { \infty }$ threat model $( \epsilon = 4 / 2 5 5 )$ on ImageNet-1K. The red denotes error prediction and the Green denotes correct prediction. $\Delta _ { \mathrm { A - B } }$ represents the normalized absolute diference between A and B.



TABLE VIII



INFERENCE THROUGHPUT (IMAGES PER SECOND, IPS) OF ZEROPUR ACROSS DIFFERENT DATASETS AND MODELS. TESTED ON A SINGLE NVIDIA RTX A6000 GPU. DATA FOR CIFAR-10 AND CIFAR-100 ARE MERGED DUE TO NEARLY IDENTICAL INFERENCE TIMES


<table><tr><td rowspan="2">Phase</td><td colspan="2">CIFAR-10 &amp; 100</td><td>ImageNet-1K</td></tr><tr><td>ResNet-18</td><td>WRN-28-10</td><td>ResNet-50</td></tr><tr><td>Guided Shift (GS)</td><td>303.85</td><td>71.11</td><td>14.95</td></tr><tr><td>Adaptive Projection (AP)</td><td>33.07</td><td>4.21</td><td>2.36</td></tr><tr><td>GS+AP (ZeroPur)</td><td>29.81</td><td>3.97</td><td>2.04</td></tr></table>

## H. Inference Eficiency

To evaluate the practical viability of ZeroPur, we report the inference throughput in Table VIII. Experiments were conducted on a single NVIDIA RTX A6000 GPU, with statistics for CIFAR-10 and CIFAR-100 merged due to their nearly identical overheads. Beyond its zero-setup and domainagnostic nature, ZeroPur exhibits superior eficiency; unlike Adversarial Training (AT) or ABP-based methods that necessitate exhaustive training phases, ZeroPur’s eficiency advantage is intrinsic and immediate. Notably, ZeroPur reduces inference time by over two orders of magnitude compared to difusionbased methods like Mimicdifusion [33] (which requires 156s per ImageNet image on a superior RTX 4090, as reported in its original paper). This performance gap, maintained despite the hardware disadvantage of the RTX A6000, strongly underscores the low-latency superiority of ZeroPur. 

## I. Visualization

To gain a deeper understanding of our method, we present intuitive visualizations and diferences resulting from applying the two-step ZeroPur process to adversarial examples. As shown in Fig. 9, the progression from adversarial images to GS-purified images and then to AP-purified images shows decreasing diferences from natural images (gradually transitioning from yellow to blue), indicating the efective removal of adversarial noise. We observe that in cases where GS successfully purifies adversarial samples, the diference between GS-purified and natural images (denoted as $\Delta _ { \mathrm { G S - N a t . } } )$ displays scattered, non-semantic noise. In contrast, for cases where GS fails to purify, the diference $\Delta _ { \mathrm { G S - N a t . } }$ still shows semantic perturbations. Furthermore, the similarity between $\Delta _ { \mathrm { A P - A d v . } }$ and $\Delta _ { \mathrm { A d v . - N a t . } }$ suggests that our method (GS+AP, i.e., ZeroPur) focuses purification mainly on regions influenced by adversarial perturbations. In summary, the reduced diference between purified and natural images, along with the increased diference from adversarial images, demonstrates the efectiveness of our method. However, some failure cases still exist. It is not dificult to observe that the predictions of adversarial samples and GS are already inconsistent at the initial stage. This highlights the importance of the initial purification direction, which may be key to ZeroPur’s success. 

## V. CONCLUSION

We proposed ZeroPur, a succinct and training-free adversarial purification method grounded in the natural image manifold hypothesis. ZeroPur integrates Guided Shift (GS) and Adaptive Projection (AP), which collaboratively guide adversarial examples back toward the natural manifold without retraining external models, auxiliary functions, or victim classifiers. Extensive experiments on CIFAR-10, CIFAR-100, and ImageNet-1K demonstrate that ZeroPur not only surpasses prior state-of-the-art adversarial training and auxiliary-based purification methods but also achieves performance comparable to external model-based approaches. Although ZeroPur is simple and eficient, its blur-based strategy remains less efective against strong adaptive attacks, such as BPDA evaluated in this paper, likely due to the absence of external models that limits its defensive capacity. To overcome this challenge, it is necessary to design modules that emulate recent advances in difusion-based purification, thereby enabling more efective defense against BPDA and similar attacks. Overall, ZeroPur underscores the promise of lightweight, training-free defenses for practical adversarial robustness. 

## REFERENCES



[1] C. Szegedy et al., “Intriguing properties of neural networks,” 2013, arXiv:1312.6199. 





[2] I. J. Goodfellow, J. Shlens, and C. Szegedy, “Explaining and harnessing adversarial examples,” 2014, arXiv:1412.6572. 





[3] S.-M. Moosavi-Dezfooli, A. Fawzi, and P. Frossard, “DeepFool: A simple and accurate method to fool deep neural networks,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2016, pp. 2574–2582. 





[4] C. Xie et al., “Improving transferability of adversarial examples with input diversity,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2019, pp. 2730–2739. 





[5] Y. Zhang, X. Tian, Y. Li, X. Wang, and D. Tao, “Principal component adversarial example,” IEEE Trans. Image Process., vol. 29, pp. 4804–4815, 2020. 





[6] F. Croce and M. Hein, “Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks,” in Proc. Int. Conf. Mach. Learn., 2020, pp. 2206–2216. 





[7] A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu, “Towards deep learning models resistant to adversarial attacks,” 2017, arXiv:1706.06083. 





[8] H. Zhang, Y. Yu, J. Jiao, E. P. Xing, L. E. Ghaoui, and M. I. Jordan, “Theoretically principled trade-of between robustness and accuracy,” in Proc. 36th Int. Conf. Mach. Learn. (ICML), Jun. 2019, pp. 7472–7482. 





[9] S. Addepalli, S. Jain, and R. V. Babu, “Eficient and efective augmentation strategy for adversarial training,” in Proc. Adv. Neural Inf. Process. Syst., 2022, pp. 1488–1501. 





[10] G. Jin, X. Yi, W. Huang, S. Schewe, and X. Huang, “S<sup>2</sup>2O: Enhancing adversarial training with second-order statistics of weights,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 47, no. 10, pp. 8630–8641, Oct. 2025. 





[11] A. Shafahi, “Adversarial training for free!” in Proc. Adv. Neural Inf. Process. Syst., vol. 32, 2019, pp. 3353–3364. 





[12] B. Wu, J. Gu, Z. Li, D. Cai, X. He, and W. Liu, “Towards eficient adversarial training on vision transformers,” in Proc. Eur. Conf. Comput. Vis., 2022, pp. 307–325. 





[13] C. Laidlaw, S. Singla, and S. Feizi, “Perceptual adversarial robustness: Defense against unseen threat models,” 2020, arXiv:2006.12655. 





[14] C. Mao, M. Chiquier, H. Wang, J. Yang, and C. Vondrick, “Adversarial attacks are reversible with natural supervision,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), Oct. 2021, pp. 661–671. 





[15] C. Shi, C. Holtz, and G. Mishne, “Online adversarial purification based on self-supervision,” 2021, arXiv:2101.09387. 





[16] S. Zhang, H. Gao, and Q. Rao, “Defense against adversarial attacks by reconstructing images,” IEEE Trans. Image Process., vol. 30, pp. 6117–6129, 2021. 





[17] J. Yoon, S. J. Hwang, and J. Lee, “Adversarial purification with scorebased generative models,” in Proc. Int. Conf. Mach. Learn., 2021, pp. 12062–12072. 





[18] W. Nie, B. Guo, Y. Huang, C. Xiao, A. Vahdat, and A. Anandkumar, “Difusion models for adversarial purification,” 2022, arXiv:2205.07460. 





[19] D. Hwang, E. Lee, and W. Rhee, “Aid-purifier: A light auxiliary network for boosting adversarial defense,” Neurocomputing, vol. 541, Jul. 2023, Art. no. 126251. 





[20] A. Athalye, N. Carlini, and D. Wagner, “Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples,” in Proc. Int. Conf. Mach. Learn., 2018, pp. 274–283. 





[21] L. Rice, E. Wong, and Z. Kolter, “Overfitting in adversarially robust deep learning,” in Proc. 37th Int. Conf. Mach. Learn., 2020, pp. 8093–8104. 





[22] Y. Wang, L. Li, J. Yang, Z. Lin, and Y. Wang, “Balance, imbalance, and rebalance: Understanding robust overfitting from a minimax game perspective,” in Proc. Adv. Neural Inf. Process. Syst., vol. 36, 2023, pp. 15775–15798. 





[23] E. Wong, L. Rice, and J. Zico Kolter, “Fast is better than free: Revisiting adversarial training,” 2020, arXiv:2001.03994. 





[24] X. Jia, Y. Zhang, B. Wu, J. Wang, and X. Cao, “Boosting fast adversarial training with learnable adversarial initialization,” IEEE Trans. Image Process., vol. 31, pp. 4417–4430, 2022. 





[25] M. Kaufmann et al., “Testing robustness against unforeseen adversaries,” 2019, arXiv:1908.08016. 





[26] S. Dai, S. Mahloujifar, and P. Mittal, “Formulating robustness against unforeseen attacks,” in Proc. Adv. Neural Inf. Process. Syst., vol. 35, 2022, pp. 8647–8661. 





[27] C. Guo, M. Rana, M. Cisse, and L. van der Maaten, “Countering adversarial images using input transformations,” 2017, arXiv:1711.00117. 





[28] C. Xie, J. Wang, Z. Zhang, Z. Ren, and A. Yuille, “Mitigating adversarial efects through randomization,” in Proc. Int. Conf. Learn. Represent., 2018. 





[29] P. Samangouei, M. Kabkab, and R. Chellappa, “Defense-GAN: Protecting classifiers against adversarial attacks using generative models,” 2018, arXiv:1805.06605. 





[30] Y. Song, T. Kim, S. Nowozin, S. Ermon, and N. Kushman, “PixelDefend: Leveraging generative models to understand and defend against adversarial examples,” 2017, arXiv:1710.10766. 





[31] A. Van Den Oord, N. Kalchbrenner, and K. Kavukcuoglu, “Pixel recurrent neural networks,” in Proc. Int. Conf. Mach. Learn., Jun. 2016, pp. 1747–1756. 





[32] D. Zhou, T. Liu, B. Han, N. Wang, C. Peng, and X. Gao, “Towards defending against adversarial examples via attack-invariant features,” in Proc. 38th Int. Conf. Mach. Learn., 2021, pp. 12835–12845. 





[33] K. Song, H. Lai, Y. Pan, and J. Yin, “MimicDifusion: Purifying adversarial perturbation via mimicking clean difusion model,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2024, pp. 24665–24674. 





[34] M. Lee and D. Kim, “Robust evaluation of difusion-based adversarial purification,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), Oct. 2023, pp. 134–144. 





[35] M. Kang, D. Song, and B. Li, “Difattack: Evasion attacks against difusion-based adversarial purification,” in Proc. Adv. Neural Inf. Process. Syst., vol. 36, 2023, pp. 73919–73942. 





[36] G. Lin, C. Li, J. Zhang, T. Tanaka, and Q. Zhao, “Adversarial training on purification (AToP): Advancing both robustness and generalization,” 2024, arXiv:2401.16352. 





[37] L. v. d. Maaten and G. Hinton, “Visualizing data using t-SNE,” J. Mach. Learn. Res., vol. 9, pp. 2579–2605, Nov. 2008. 





[38] X. Ma et al., “Characterizing adversarial subspaces using local intrinsic dimensionality,” 2018, arXiv:1801.02613. 





[39] R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang, “The unreasonable efectiveness of deep features as a perceptual metric,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit., Jun. 2018, pp. 586–595. 





[40] A. Krizhevsky and G. Hinton, “Learning multiple layers of features from tiny images,” Dept. Comput. Sci., Univ. Toronto, Toronto, ON, Canada, Tech. Rep., 2009. [Online]. Available: https://www.cs.toronto.edu/∼kriz/ learning-features-2009-TR.pdf 





[41] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, “ImageNet: A large-scale hierarchical image database,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit., Jun. 2009, pp. 248–255. 





[42] F. Croce, M. Andriushchenko, V. Sehwag, E. Debenedetti, N. Flammarion, M. Chiang, P. Mittal, and M. Hein, “Robustbench: A standardized adversarial robustness benchmark,” in Proc. Conf. Neural Inf. Process. Syst. Datasets Benchmarks Track, 2021. [Online]. Available: https:// openreview.net/forum?id=SSKZPJCt7B 





[43] L. Li and M. Spratling, “Data augmentation alone can improve adversarial training,” 2023, arXiv:2301.09879. 





[44] Y. Xu, Y. Sun, M. Goldblum, T. Goldstein, and F. Huang, “Exploring and exploiting decision boundary dynamics for adversarial robustness,” 2023, arXiv:2302.03015. 





[45] Y. Zhou et al., “Nasty adversarial training: A probability sparsity perspective for robustness enhancement,” in Proc. The 14th Int. Conf. Learn. Represent., 2026, pp. 41955–41976. 





[46] E.-C. Chen, P.-Y. Chen, I.-H. Chung, and C.-R. Lee, “Data-driven Lipschitz continuity: A cost-efective approach to improve adversarial robustness,” in Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV), Mar. 2026, pp. 698–707. 





[47] A. Kulkarni and T.-W. Weng, “Interpretability-guided test-time adversarial defense,” in Proc. Eur. Conf. Comput. Vis., 2024, pp. 466–483. 





[48] G. Ughini, S. Samele, and M. Matteucci, “Trust-no-pixel: A remarkably simple defense against adversarial attacks based on massive inpainting,” in Proc. Int. Joint Conf. Neural Netw. (IJCNN), Jul. 2022, pp. 1–10. 





[49] M. Bai et al., “Difusion models demand contrastive guidance for adversarial purification to advance,” in Proc. Int. Conf. Mach. Learn., 2024, pp. 2375–2391. 





[50] E.-C. Chen and C.-R. Lee, “Data filtering for eficient adversarial training,” Pattern Recognit., vol. 151, Jul. 2024, Art. no. 110394. 





[51] G. Pei, K. Ma, Y. Sun, Q. Xu, and Q. Huang, “Difusion-based adversarial purification from the perspective of the frequency domain,” 2025, arXiv:2505.01267. 





[52] H. Kim, “Torchattacks: A PyTorch repository for adversarial attacks,” 2020, arXiv:2010.01950. 





[53] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2016, pp. 770–778. 





[54] S. Zagoruyko and N. Komodakis, “Wide residual networks,” 2016, arXiv:1605.07146. 





[55] S. Gowal, S.-A. Rebufi, O. Wiles, F. Stimberg, D. A. Calian, and T. A. Mann, “Improving robustness using generated data,” in Proc. Adv. Neural Inf. Process. Syst., vol. 34, 2021, pp. 4218–4233. 





[56] S.-A. Rebufi, S. Gowal, D. A. Calian, F. Stimberg, O. Wiles, and T. A. Mann, “Data augmentation can improve robustness,” in Proc. Adv. Neural Inf. Process. Syst., vol. 34, 2021, pp. 29935–29948. 





[57] V. Sehwag et al., “Robust learning meets generative models: Can proxy distributions improve adversarial robustness?” 2021, arXiv:2104.09425. 





[58] R. Rade Moosavi-Dezfooli, and Seyed-Mohsen, “Helper-based adversarial training: Reducing excessive margin to achieve a better accuracy vs. robustness trade-of,” in Proc. ICML Workshop Adversarial Mach. Learn., 2021. 





[59] T. Pang, M. Lin, X. Yang, J. Zhu, and S. Yan, “Robustness and accuracy could be reconcilable by (proper) definition,” in Proc. Int. Conf. Mach. Learn., 2022, pp. 17258–17277. 





[60] H. Salman, A. Ilyas, L. Engstrom, A. Kapoor, and A. Madry, “Do adversarially robust imagenet models transfer better?” in Proc. Adv. Neural Inf. Process. Syst., vol. 33, 2020, pp. 3533–3545. 





[61] Y. Bai, J. Mei, A. L. Yuille, and C. Xie, “Are transformers more robust than CNNS?” in Proc. Adv. Neural Inf. Process. Syst., vol. 34, 2021, pp. 26831–26843. 





[62] N. Carlini and D. Wagner, “Towards evaluating the robustness of neural networks,” in Proc. IEEE Symp. Secur. Privacy (SP), May 2017, pp. 39–57. 



![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/73b6a3d9c1eb9e92550d444042ea18181a0d5813a6add10c1921e18c208a3d71.jpg)



Erhu Liu received the B.S. and M.S. degrees from Anhui University of Science and Technology, Huainan, China, in 2021 and 2024, respectively. He is currently pursuing the Ph.D. degree in computer science and technology with Chongqing University of Posts and Telecommunications, Chongqing, China. His research interests include the adversarial robustness of machine learning and deep learning.


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/03f3e4edd0d806a1e81a260d6698a94c7507cf1ecbfe05357a8d7f84e7382150.jpg)


Bo Liu (Member, IEEE) received the B.B.M. degree from the Department of Information Technology, University of International Relations, China, in 2010, and the M.S. and Ph.D. degree from the Department of Computer and Information Science, University of Macau, Macau, SAR, China, in 2014, and 2020, respectively. He is currently a Lecturer with the School of Computer Science and Technology, Chongqing University of Posts and Telecommunications, China. His current research interests include multimedia forensics, image processing, and computer vision. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/6a62cc0138197fab15bdb6baba0eda74ef540dd8c30c0b35d3bdaef34bd56016.jpg)


Xianjia Meng received the Ph.D. degree from Xidian University, Xi’an, China. He is currently a Professor with the School of Computer Science, Northwest University, Xi’an. His research interests include parallel and distributed computing, machine learning, and network security. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/fcad7fc83a1673df1116cfaef663d3285a3b0782d40d6913d2b5e41827ce26af.jpg)


Xiuli Bi received the B.S. and M.S. degrees from Shanxi Normal University, China, in 2004 and 2007, respectively, and the Ph.D. degree in computer science from the University of Macau in 2017. She is currently a Professor with the College of Computer Science and Technology, Chongqing University of Posts and Telecommunications, China. Her research interests include image processing, multimedia security, and machine learning security. 

Zonglin Yang received the B.S. degree in networks engineering from Hunan Institute of Technology in 2021 and the M.S. degree in computer science and technology from Chongqing University of Posts and Telecommunications in 2024. He is currently pursuing the Ph.D. degree in biological systems engineering with the University of Nebraska–Lincoln, NE, USA. His research interests include image processing, multimedia security, and forensics. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/2161c213b1f780cb223e1375b0109ede7841be6a308f4e48991e1bfad4987451.jpg)


Junwei Han (Fellow, IEEE) received the Ph.D. degree from Northwestern Polytechnical University, Xi’an, China, in 2003. He is currently a Professor with Northwestern Polytechnical University. He was a Research Fellow with Nanyang Technological University, Singapore, The Chinese University of Hong Kong, Hong Kong, and University of Dundee, Dundee, U.K. His research interests include computer vision and brain imaging analysis. He has published more than 100 papers in IEEE TRANS-ACTIONS and top tier conferences. He is also an 

Associate Editor of IEEE TRANSACTIONS ON NEURAL NETWORKS AND LEARNING SYSTEMS, IEEE TRANSACTIONS ON CIRCUITS AND SYSTEMS FOR VIDEO TECHNOLOGY, and IEEE TRANSACTIONS ON MULTIMEDIA. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/570bafe9c47f9e6fa82f6e21b587859705154a0260a39b751a3c10f10cd3312e.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4725ca3b-7781-48c8-9cad-67a951fd5f08/ba27d44365ae529ed02c2e5e0c2e4c4bdbb398c90fbe74e06581b37c3749db38.jpg)


Bin Xiao received the B.S. and M.S. degrees in electrical engineering from Shanxi Normal University, Xi’an, China, in 2004 and 2007, respectively, and the Ph.D. degree in computer science from Xidian University, Xi’an. He is currently a Professor with Chongqing University of Posts and Telecommunications, Chongqing, China. His research interests include image processing and pattern recognition. 