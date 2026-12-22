# APDMs: Adversarial purification diffusion models for automatic modulation classification

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/5f61224fb720d1f52b3baab731512dc88e1e2a97859388b6875629aeff1d54b1.jpg)


Hang Zhang <sup>a</sup> , Wenrui Ding <sup>b</sup>, Duona Zhang <sup>c,∗</sup>, Jing Xiao <sup>d</sup> , Zeqi Shao <sup>a</sup>, Baihe Chen <sup>a</sup> 

<sup>a</sup> School of Electronic and Information Engineering, BeiHang University, China 

<sup>b</sup> Institute of Unmanned System, BeiHang University, China 

<sup>c</sup> School of Artificial Intelligence and Computer Science, North China University of Technology, China 

<sup>d</sup> Tianjin Key Lab of Advanced Signal Processing, Civil Aviation University of China, China 

## A R T I C L E I N F O

Keywords: Automatic modulation classification Adversarial purification Diffusion models Learnable ilter Wasserstein distance 

## A B S T R A C T

Automatic modulation classification (AMC) based on deep learning is a demanding task within the purview of Cognitive Radio. Like general DL-based classification networks, over-the-air radio signals are vulnerable to adversarial sample attacks especially. To address this challenging problem, we develop the Adversarial Purification Diffusion Models (APDMs) for AMC to defend against adversarial attacks, by combining a nove adversarial noise addition strategy and a learnable frequency domain filtering module in the generative Diffusion Models (DM) framework. Additionally, considering the high-frequency characteristics of radio signals, we propose a wasserstein-based loss function that integrates power spectral density and high-order statistic regularization. Our evaluation on the RML2018.01a dataset demonstrates that the classification accuracy of the proposed method is 65.75% higher than that of the baseline method, and the generalization ability of adversarial defense is better than adversarial training methods. 

## 1. Introduction

Automatic modulation classification (AMC) of wireless communica. tion signals is a critical component of modern radio communication systems. Its primary objective is to swiftly and accurately identify the modulation mode of signals, thereby optimizing the decoding process and enhancing overall communication system efficiency [1,2]. With the rapid advancement of communication technology, traditional AMC methods, such as those based on likelihood estimation [3] and feature-based approaches [4], face significant limitations. These methods heavily rely on extensive prior knowledge of communication systems, involve complex computations, and necessitate manual feature extraction. Such constraints limit their capability to adapt to modern communication environments. In response, deep learning (DL) has revolutionized AMC research. DL-based methods utilize complex multi-layer neural networks to automatically extract signal features, overcoming the reliance on domain expertise and manual processing. By harnessing the rapid advancements in DL, these methods efficiently distinguish between various modulation patterns, significantly enhancing both the accuracy and efficiency of modulation classification [5, 6]. 

Despite their advantages, DL-based AMC systems are susceptible to adversarial attacks, as demonstrated in numerous studies [7-9] 

Attackers can inject imperceptible noise into signals, leading DL models to produce highly confident yet erroneous predictions. This vulnerability severely reduces classification accuracy and prevents the receiver from correctly processing the transmitted data, potentially leading to communication disruptions. These challenges highlight the urgent need for effective defense mechanisms to safeguard DL-based AMC systems. 

To mitigate adversarial attacks, researchers have put forward diverse defense strategies, broadly classified into data modification, model modification, and auxiliary model integration. Data modification approaches bolster robustness by integrating adversarial samples into the training process [10]. Model modification strategies alter the structure or parameters of DL models to obscure gradient information, effectively mitigating gradient-based adversarial attacks [11]. However, these methods often increase model complexity and incur substantial training costs. In contrast, auxiliary model integration involves the introduction of additional networks specifically designed to eliminate adversarial noise from input data. This approach effectively transforms compromised data into clean data before it is processed by the AMC system, without modifying the original AMC model [12–14]. 

Currently, research on adversarial defense utilizing auxiliary models predominantly centers on the domain of images, with a particular emphasis on techniques involving diffusion models (DM) to mitigate adversarial attacks [15–17]. However, research in the area of wireles communication signals is still in its early stages, and many of its unique demands and challenges remain underexplored. For example, in image processing, the Gaussian noise introduced during the forward process of traditional diffusion models primarily impacts visual quality rather than the structural integrity of the data. In contrast, adding Gaussian noise to wireless communication signals can obscure spectral characteristics, potentially leading to loss or incorrect decoding of the original information. Additionally, the uniformity and randomness of conventional Gaussian noise are insufficient to simulate adversarial attacks that disrupt the data distribution, resulting in poor defense performance. Moreover, skip connections in the reverse process can introduce unwanted high-frequency components, which may negatively impact signal purification. Furthermore, the covert nature of adversarial samples further complicates detection, as the differences in the waveform before and after the attack are often subtle. This suggests that defense strategies based on mean square error (MSE) loss might not provide the desired results. 

Given the unique challenges faced in adversarial defense in the wireless communication field, this study aims to develop more suitable adversarial purification techniques for this realm. The main contributions of this work are as follows: 

(1) We propose, for the first time, an adversarial defense method named Adversarial Purification Diffusion Models (APDMs), for the AMC task in wireless communication signals. By employing a pre-trained DM to purify adversarial examples before they are fed into the DL models, this approach effectively eliminates adversarial noise from the data, thus enhancing both the accuracy and robustness of the DL model. 

(2) We manage to solve the inadequacy of traditional Gaussian noise addition in DM by innovatively designing a noise optimization strategy. Furthermore, we introduce a learnable frequency domain filtering module that effectively suppresses high-frequency components prior to their integration with the backbone, significantly enhancing purification performance. 

(3) The Wasserstein-based power spectral density and high-order statistic regularization (WPHR) are employed to accurately measure the distribution gap between clean and adversarial samples, effectively replacing the MSE loss and thus overcoming its limitations in AMC adversarial purification tasks. 

(4) Experimental results confirm that our model achieves supe rior state-of-the-art performance across multiple AMC networks bench marks. 

The paper is organized as follows: Section 2 reviews related work on adversarial attacks, adversarial defenses, and Diffusion Models. Section 3 describes the APDMs method and its key improvements. Section 4 presents the experimental results, and Section 5 concludes the paper and outlines future research directions. 

## 2. Related works

In this section, we briefly introduce some recent developments in adversarial attacks, adversarial defense and diffusion models. 

Adversarial Attacks: Adversarial attacks have been extensively studied and applied in fields such as computer vision (CV) and natural language processing (NLP), but research on this topic within the AMC field remains sparse. [18] first introduced the concept of adversarial attacks into the AMC field, observing that the openness of wireless channels allows attackers to inject carefully designed perturbation signals, leading AMC models based on DNN autoencoders to suffer from adversarial attacks. As a result, the communication system’s bit error rate increased by several orders of magnitude. [19] identified a key fac tor distinguishing the wireless AMC problem in the real physical world: the air interface transmission of communication signals is influenced by channel randomness. Factors such as channel interference and fading contribute significantly to the poor performance of adversarial attacks on samples. 

Adversarial Defense: Research on adversarial defense methods in this field primarily centers on adversarial training (AT), data compression, and adversarial sample detection. AT integrates generated adversarial samples with original samples to enrich the training data [20]. However, most adversarial training methods primarily defend against specific, known attacks and perform poorly against novel adversarial samples, often requiring retraining for each new attack type [21]. Data compression [22] may lead to some loss of information and introduce significant computational complexity, especially for complex signal data, which demands more computational resources for data compression and decompression operations. Adversarial sample detection [23] provide advantages such as high accuracy and real-time performance. However, monitoring networks are typically trained and tested on known adversarial samples, which may result in failures to effectively identify unknown or novel adversarial samples. Therefore, the inherent limitations of current adversarial defense methods for communication signals hinder meeting practical application requirements. In contrast, adversarial purification (AP) methods can eliminate adversarial perturbations while preserving the integrity of the original data [24]. They offer plug-and-play defense against unknown threats without the need to retrain the DL model, thus exhibiting more promising defense performance. 

Diffusion Models: In recent years, DM have emerged as ideal candidates for adversarial purification solutions due to their simple network structure and excellent generative quality [14]. Particularly, studies such as those by [25] have demonstrated that DM is inherently capable of withstanding adversarial attacks, thereby endowing it with a natural ability for adversarial sample defense. [26] employed a robust feature discriminator to guide FePN in generating robust features, thereby purifying adversarial samples by removing non-robust features. [27] introduced Manhattan distance and employed both short-range and long-range guiding methods to enhance the robustness of adversarial purification. [28] noted that existing diffusion-based adversarial purification algorithms, such as [29,30], fail to address the conflict between preserving the semantic content of clean images and filtering adversarial perturbations. In contrast to the extensive research on DM in AIGC, research on DM in the realm of wireless communications d l d f h b l d d 

## 3. Method

## 3.1. Problem description

Adversarial attacks disrupt data samples by adding perturbations, causing a trained model to misclassify them. The objective is to induce errors in the model in a manner that remains undetectable. In the realm of wireless communications, this undetectability manifests as adversarial perturbations that do not affect the original communication process but rather impair the modulation classification process. The goal of an adversarial attack, given a sample $x ,$ is to identify a perturbation � to create an adversarial sample $x _ { \mathrm { a d v } } = x + \delta$ , which satisfies: 

$$
\left\{ \begin{array}{l} \min \| x _ {\mathrm{adv}} - x \| <   \epsilon_ {\max} \\ f (x _ {\mathrm{adv}}) \neq f (x) \end{array} \right.\tag{1}
$$

where ‖ ⋅ ‖ represents the distance metric, $\epsilon _ { \mathrm { m a x } }$ denotes the maximum imperceptible perturbation as determined by this metric, and represents the predicted output of the attacked AMC network. 

Research on adversarial purification is aimed at mitigating or eliminating the effects of adversarial perturbations in adversarial samples, specifically through identifying an adversarial purification strategy $\psi _ { ( \cdot ) _ { : } }$ , resulting in purified samples $x _ { p } .$ . We define the adversarial purification problem as follows: 

$$
\left\{ \begin{array}{l} x _ {p} = \Psi (x _ {\mathrm{adv}}) \\ f (x _ {p}) = f (x) \end{array} \right.\tag{2}
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/e71d4a4a717c835bc64090c323910a09b7850fba5093a82ad91b8bba8d4e7b27.jpg)



Fig. 1. Data flow diagram of the proposed purification process.


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/d5c84f96d93126e1b977696b623edd1965a471490a1c458cf9ff858ed929095c.jpg)



Fig. 2. Training process of the proposed APDMs model.


Adversarial purification involves feeding data affected by adversarial attacks into a pre-trained purification network �(⋅), prior to its entry into the classifier. This process, by learning and removing adversarial perturbations, yields purified clean samples $x _ { p } = \psi ( x _ { \mathrm { a d v } } )$ , culminating in $f ( x _ { p } ) = f ( x )$ 

As shown in Fig. 1, the original signals, after being subjected to adversarial perturbations, transform into adversarially perturbed communication signals. The data flow of the proposed purification process begins with these adversarial signals, which are then input into the pre-trained APDMs model. The model outputs the purified signals. Subsequently, both the adversarial and purified signals are fed into the AMC classifiers for modulation recognition. The purified signals lead to correct classification, while adversarial inputs result in misclassification. 

## 3.2. Diffusion models

## (1) Forward Process

In the forward process, Gaussian noise is progressively added to the input sample data $x _ { 0 } .$ . After � iterations, a sample $x _ { T }$ that completely conforms to a Gaussian distribution is obtained. The expression for $x _ { t }$ is presented as follows: 

$$
x _ {t} = \sqrt {\bar {\alpha} _ {t}} x _ {0} + \sqrt {1 - \bar {\alpha} _ {t}} \varepsilon , t \in (0 \sim T)\tag{3}
$$

where � represents noise that follows a Gaussian distribution, and � is the number of diffusion steps. 

## (2) Reverse Process

The reverse process utilize the U-Net network to learn and approx imate the true noise distribution, continuously subtracting noise sig nals, ultimately reconstructing the original input data distribution from the noise. Conditional sampling using the U-Net network calculates $p _ { \theta } ( x _ { t - 1 } \mid x _ { t } ) \colon$ 

$$
p _ {\theta} (x _ {t - 1} \mid x _ {t}) = N (x _ {t - 1}; \mu_ {\theta} (x _ {t}, t), \varepsilon_ {\theta} (x _ {t}, t))\tag{4}
$$

where � represents the learnable parameter vector predicted by the U-Net network. 

Fig. 2 illustrates the training process of the proposed APDMs model. In this process, clean signals are used as inputs to the forward diffusion stage, during which hybrid noise is progressively injected. The skip connections of the U-Net architecture are regularized with learnable Gabor filters, which effectively suppress high-frequency noise that may arise during the forward process. The model is trained using the proposed WPHR loss, which ensures optimal denoising and semantic alignment. During training, the model’s parameters are updated through backpropagation to minimize the loss function, progressively enhancing the model’s ability to purify adversarially perturbed signals. 

## 3.3. Optimization of noise mode

In the forward process of the DM, Gaussian noise is progressively injected, causing the data distribution to undergo a smooth and uniform disruption. However, in the context of adversarial purification, if the forward process is limited to adding Gaussian noise, the model typically identifies and learns only the random, unstructured noise features, hindering its ability to effectively recognize and eliminate carefully crafted adversarial perturbations. Therefore, to enhance the purification capability of the model, it is crucial to explore more targeted noise injection strategies. 

For the task of adversarial purification, the injected noise is designed to exhibit not only inherent randomness but also a directional bias toward adversarial features. To achieve this, we define the adversarial directional noise correction term, denoted as $\delta _ { t } \colon$ 

$$
\delta_ {t} = \frac {\nabla_ {x _ {0}} \ell (f (x _ {0}) , y)}{\| \nabla_ {x _ {0}} \ell (f (x _ {0}) , y) \|}\tag{5}
$$

where $\delta _ { t }$ represents a normalized gradient direction, indicating the direction of the adversarial perturbation. The gradient $\nabla _ { x _ { 0 } } \ell ( f ( x _ { 0 } ) , y )$ guides adjustments in the input space, steering $x _ { 0 }$ to bias the classification in favor of a designated target class. The classification loss function � for model $f ( \cdot )$ and label $y$ is defined as: 

$$
\ell_ {\mathrm{target}} (f (x _ {0}), y _ {\mathrm{target}}) = - \sum_ {s} y _ {\mathrm{target}, s} \log f _ {s} (x _ {0})\tag{6}
$$

where $f _ { s } ( x _ { 0 } )$ represents the predicted probability assigned by the model to $x _ { 0 }$ being in category �. $y _ { \mathrm { t a r g e t } }$ denotes the target category specified by the attacker for the model to misclassify. By computing the gradient of this loss and applying input perturbations, the model’s prediction is steered toward $y _ { \mathrm { t a r g e t } } .$ . To sum up, change formula (3) to: 

$$
\left\{ \begin{array}{l} x _ {t} = \sqrt {\bar {\alpha} _ {t}} x _ {0} + \sqrt {1 - \bar {\alpha} _ {t}} \varepsilon^ {J}, t \in (0 \sim T) \\ \varepsilon^ {J} = \gamma_ {t} \varepsilon_ {t} + \lambda_ {t} \delta_ {t} \end{array} \right.\tag{7}
$$

where $\varepsilon ^ { J }$ represents the weighted mixed noise, $\gamma _ { t } \varepsilon _ { t }$ denotes the pro portionally scaled Gaussian noise that maintains the characteristics of random perturbations, and $\lambda _ { t } \delta _ { t }$ represents the scaled adversarial sample noise that aligns with the typical perturbation structure, providing directional information. These coefficients are progressively adjusted across diffusion steps to balance early-stage stochastic perturbation with late-stage adversarial alignment. 

Although adversarial perturbations are introduced during the forward diffusion process, the resulting noise distribution remains close to Gaussian, with only a minor directional deviation. This deviation is a deliberate design choice, consistent with recent robust diffusion modeling [31], where slight departures from ideal assumptions help capture real-world complexities. This modification relaxes the strict Gaussian assumption, enhancing model flexibility while preserving trainabil ity. Despite the perturbations, the disturbance remains symmetric and zero-mean, ensuring the corrupted data still resembles a Gaussian-like distribution. Therefore, the standard Gaussian distribution is maintained as the initial prior for the reverse denoising process, enabling an effective and simplified sampling strategy. By incorporating a noise distribution with adversarial directional preferences, the model learns to denoise specific perturbation directions during the reverse training process. 

## 3.4. Learnable frequency domain filtering

Although in AIGC applications, the skip connection mechanism of the U-Net network in DM generation tasks provides multi-level feature information that enriches the texture details of generated images, this feature may not always prove advantageous in communication signal processing scenarios. Specifically, the shallow features from the encoder introduced by skip connections often contain significant high-frequency information, which in communication signal processing is generally interpreted as noise rather than valuable signals. If left uncontrolled, this high-frequency noise may be retained or amplified during subsequent reconstruction, thereby degrading the clarity and quality of the final signal [32]. 

To address this issue, we incorporate a learnable Gabor filter [33] into the skip connections for frequency domain filtering. Gabor filters are chosen for their advantages in communication signal processing, including excellent time frequency locality, which captures both local changes and spectral characteristics. Their bandpass nature allows flexible adjustment to central frequency and bandwidth, helping retain useful frequency components while suppressing high-frequency noise. The filters are analytically defined, ensuring controllability and interpretability, enabling explicit regulation of frequency components. By integrating learnable Gabor filters with a Parameter Estimation Networks (PEN), the model can adaptively select filtering strategies for different conditions. Additionally, Gabor filtering is efficiently imple mented using FFT, offering minimal computational overhead compared to deep CNN layers. The input sample’s time domain features $x ^ { ( l ) }$ ∈ $R ^ { N \times C }$ are transformed into their frequency domain representation using the discrete fourier transform (DFT), expressed as follows: 

$$
X ^ {(l)} (k, c) = \sum_ {n = 0} ^ {N - 1} x ^ {(l)} (n, c) e ^ {- \frac {2 \pi j k n}{N}}, \quad k = 0, 1, \dots , N - 1\tag{8}
$$

where $X ^ { ( l ) }$ represents the frequency domain features, and � denotes the discrete frequency points. 

The parameterized response of the learnable Gabor filter is defined as: 

$$
M _ {\mathrm{G}} (k, c) = A (c) \exp \left(- \frac {k - \mu (c) ^ {2}}{2 \sigma (c) ^ {2}}\right) \times \exp \left(j 2 \pi f _ {0} (c) \frac {k}{N}\right)\tag{9}
$$

where �(�) represents the filter gain coefficient, which controls the overall response strength of the filter; $\mu ( c )$ indicates the central position of the filter on the frequency axis; and �(�) represents the bandwidth parameter of the filter’s frequency response, which governs the attenuation speed and range for high-frequency components. The larger the value, the broader the filter’s frequency domain distribution and the wider the retained frequency band. $f _ { 0 } ( c )$ represents the central frequency offset, facilitating flexible adjustments to the frequency range to achieve band-pass characteristics. 

The entire filter response $M _ { G } ( k , c )$ is trained through the PEN by iteratively adjusting the learnable parameters $\theta _ { \mathrm { P E N } } \in \{ A ( c ) , \mu ( c ) , \sigma ( c ) , f _ { 0 } ( c ) \}$ to optimize the final signal reconstruction quality. Define PEN network loss as: 

min $\mathcal { L } ( x ^ { ( l ) } ( n , c ) , y )$ � 

(10) 

It follows that: 

$$
\frac {\partial \mathcal {L}}{\partial \theta_ {\mathrm{PEN}}} = \sum_ {n = 0} ^ {N - 1} \frac {\partial \mathcal {L}}{\partial \widehat {x} ^ {(l)} (n , c)}. \frac {\partial \widehat {x} ^ {(l)} (n , c)}{\partial \theta_ {\mathrm{PEN}}}\tag{11}
$$

$$
= \sum_ {n = 0} ^ {N - 1} \frac {\partial \mathcal {L}}{\partial \widehat {x} ^ {(l)} (n , c)}. \frac {\partial \widehat {x} ^ {(l)} (n , c)}{\partial \widehat {X} ^ {(l)} (k , c)}. \frac {\partial \widehat {X} ^ {(l)} (k , c)}{\partial \theta_ {\mathrm{PEN}}}\tag{12}
$$

$$
= \sum_ {n = 0} ^ {N - 1} \frac {\partial \mathcal {L}}{\partial \widehat {x} ^ {(l)} (n , c)}. \frac {\partial \widehat {X} ^ {(l)} (n , c)}{\partial \widehat {X} ^ {(l)} (k , c)}. \frac {\partial \widehat {X} ^ {(l)} (k , c)}{\partial M _ {G} (k , c)}. \frac {\partial M _ {G} (k , c)}{\partial \theta_ {\mathrm{PEN}}}\tag{13}
$$

where $\frac { \partial \widehat { X } ^ { ( l ) } ( n , c ) } { \partial \widehat { X } ^ { ( l ) } ( k , c ) }$ is determined by IDFT; $\frac { \partial \widehat { X } ^ { ( l ) } ( k , c ) } { \partial M _ { G } ( k , c ) }$ corresponds to multipli cation in the frequency domain; $\frac { \partial M _ { G } ( k , c ) } { \partial \theta _ { \mathrm { P E N } } }$ calculated ${ \frac { \partial { \mathcal { L } } } { \partial A ^ { \prime } } } , { \frac { \partial { \mathcal { L } } } { \partial \mu ^ { \prime } } } , { \frac { \partial { \mathcal { L } } } { \partial \sigma ^ { \prime } } }$ and $\frac { \partial \mathcal { L } } { \partial f _ { 0 } ^ { \prime } }$ respectively and updated the parameters to optimize the PEN network loss. 

The filter is applied to the frequency domain features and then inverse discrete fourier transformed to derive the skip connection features $\hat { x } ^ { ( l ) } \in R ^ { N \times C }$ processed by the Gabor filtering module: 

$$
\hat {X} ^ {(l)} (k, c) = X ^ {(l)} (k, c) \cdot M _ {G} (k, c)\tag{14}
$$

$$
\hat {x} ^ {(l)} (n, c) = \frac {1}{N} \sum_ {n = 0} ^ {N - 1} \hat {X} ^ {(l)} (k, c) e ^ {\frac {2 \pi j k n}{N}}, \quad k = 0, 1, \dots , N - 1\tag{15}
$$

This flexible parameterization allows for precise control of noise in the frequency domain, effectively suppressing high-frequency interference. By leveraging the learnable and adaptive characteristics of the Gabor filter, we reduce the impact of high-frequency noise without compromising the details of the effective signal, thereby significantly enhancing the reconstruction quality and clarity of communication signals. 

## 3.5. WPHR

Although MSE is effective in quantifying statistical error, it encounters significant challenges in adversarial purification tasks, particularly in communication signal processing scenarios. In these tasks, the time domain waveform differences between adversarial samples with minor perturbations and the original ‘‘clean’’ samples are often very subtle. As a result, MSE lacks the sensitivity required, which can hinder model convergence during training. To address this issue, we introduce the Wasserstein distance to measure the discrepancy between two distribu tions, enabling a more effective capture of the changes caused by minor perturbations in adversarial samples. The expression for this distance is provided as follows: 

$$
W (P _ {\mathrm{data}}, P _ {G}) = \inf _ {\gamma \sim \prod (P _ {\mathrm{data}}, P _ {G})} \mathbb {E} _ {(x - y) \sim \gamma} [ \| x - y \| ]\tag{16}
$$

where $P _ { \mathrm { d a t a } }$ represents the true distribution of data samples, $P _ { \mathrm { G } }$ denotes the data sample distribution generated by the DM at the current timestep $t ,$ and $\prod ( P _ { \mathrm { d a t a } } , P _ { G } )$ represents the set of all possible joint distributions composed of $P _ { \mathrm { d a t a } }$ and $P _ { \mathrm { G } }$ distributions. 

For each possible joint distribution �, sample pairs � and � are utilized to compute the infimum in $\dot { \gamma } _ { } { \sim } \prod ( P _ { \mathrm { d a t a } } , P _ { G } ) \mathbb { E } _ { ( x - y ) \sim \gamma } [ \| x - y \| ]$ of the expected value across all possible joint distributions for this sample pair. The reverse process loss function is defined and optimized as follows: 

$$
V (\theta) = \min _ {\theta} \mathbb {E} _ {x \sim P _ {\mathrm{data}}, x _ {t} \sim P _ {\theta}} [ W (x, x _ {t}) ]\tag{17}
$$

where $\mathbb { E } _ { x \sim P _ { \mathrm { d a t a } } , x _ { t } \sim P _ { \theta } } [ W ( x , x _ { t } ) ]$ represents the average output value of the Wasserstein distance between sample � from the data distribution $P _ { \mathrm { d a t a } }$ and $x _ { t }$ from the data distribution $P _ { \theta }$ which generated by the model under parameter �. 

Communication signals typically exhibit specific structural characteristics in the frequency domain, such as limited bandwidth, distinct filter properties, and a defined power spectral distribution under certain modulation schemes. Although adversarial perturbations may manifest as minor amplitude variations in the time domain, they can introduce out-of-band energy, alter the power spectral shape, or violate the original spectral sparsity or bandwidth constraints when transformed to the frequency domain. To address this, we introduce a PSD constraint denoted as $\varDelta _ { \mathrm { P S D } } ,$ based on the Wasserstein distance, to incorporate frequency domain characteristics into the optimization objective. This approach explicitly penalizes purified outputs that deviate in the frequency domain during training, enabling the model to more effectively detect and correct spectral structural changes caused by adversarial perturbations. This restores consistency between the purified signal and the original signal in terms of bandwidth, filter characteristics, and power spectral shape. The PSD constraint is defined as a measure of the difference in the spectral distribution between the original signal and the purified signal: 

$$
\varDelta_ {\mathrm{PSD}} (x, x _ {t}) = \left\| \mathrm{PSD} (x) - \mathrm{PSD} (x _ {t}) \right\| _ {1}\tag{18}
$$

where PSD(⋅) is obtained by performing an FFT on the signal to calculate the power spectral density, while the norm $l _ { 1 }$ is chosen to emphasize the absolute deviation in spectral differences. 

Moreover, the structure of communication signals is reflected not only in the data distribution or power spectrum but also in the complex phase and amplitude combinations inherent to the modulation process. These unique modulation patterns are frequently defined by higher-order statistics. When faced with adversarial perturbations, the aforementioned error metrics primarily detect average deviations and are less sensitive to subtle changes in the structural information of the signal. However, higher-order statistical features exhibit greater sensitivity to slight structural perturbations and more effectively capture the non-Gaussianity, nonlinear distortion characteristics, and complex coherent structures of modulated signals. Once disrupted by adversaria perturbations, these changes manifest as imprints on the distribution of higher-order statistics. Therefore, we incorporate the higher-order statistical difference $\boldsymbol { \varDelta } _ { c } ( \boldsymbol { x } , \boldsymbol { x } _ { t } )$ into the loss function to enhance the structural similarity between the purified signal and the original signal. The higher-order statistical difference is defined as follows: 

$$
\varDelta_ {c} (x, x _ {t}) = \sum_ {k = 2} ^ {K} | C _ {k} (x) - C _ {k} (x _ {t}) |\tag{19}
$$

where $C _ { k } ( x )$ represents the �th cumulant and � is the highest order considered. 

Combining the above constraints, we propose a Wasserstein-based PSD and High-order-statistic Regularization (WPHR) loss. Minimizing the WPHR distance between the purified and original signals enables more accurate restoration, leading to improved robustness, physical relevance, and statistically meaningful adversarial purification in AMC applications. The revised target loss function is: 

$$
\begin{array}{r l} {V (\theta) = \min _ {\theta} \mathbb {E} _ {x \sim P _ {\mathrm{data}}, x _ {t} \sim P _ {\theta}} [ W (x, x _ {t}) ]} \\ {+ \lambda \cdot \mathbb {E} _ {x \sim P _ {\mathrm{data}}, x _ {t} \sim P _ {\theta}} [ \varDelta_ {\mathrm{PSD}} (x, x _ {t}) ]} \\ {+ \psi \cdot \mathbb {E} _ {x \sim P _ {\mathrm{data}}, x _ {t} \sim P _ {\theta}} [ \varDelta_ {c} (x, x _ {t}) ]} \end{array}\tag{20}
$$

Through joint optimization across three levels, the loss function not only considers time domain data distribution errors but also incorporates multi-dimensional characteristics, such as frequency domain and statistical structures, into the constraints. The $\varDelta _ { \mathrm { P S D } } ( x , x _ { t } )$ term ensures that the purified signal retains the same shape and bandwidth characteristics as the original signal in the frequency domain, while the $\boldsymbol { \varDelta } _ { c } ( \boldsymbol { x } , \boldsymbol { x } _ { t } )$ term ensures consistency in structural features and non-Gaussian characteristics at the higher-order statistics level. 

Algorithm 1 APDMs Method Training Process.

Input: Original signals $x_{0}$ , Timestep $T, \gamma_{t}, \lambda_{t}, \varepsilon_{t} \sim N(0, I), \delta_{t} \sim P_{adv}, \lambda, \psi$ Output: Trained APDMs model parameters

1: for $i \in \{1, \ldots, T\}$ do ▷ Forward process
2: Add mixed noise according to formula (7).
3: end for
4: return $x_{t} \leftarrow \sqrt{\bar{\alpha}_{t}}x_{0} + \sqrt{1 - \bar{\alpha}_{t}}\varepsilon'$ 5: for $i \in \{1, \ldots, T\}$ do ▷ Reverse process
6: Extract the global feature z from the U-Net encoder.
7: Input the feature z into the PEN, map p to the Gabor filter parameters.
8: $z \rightarrow p \in R^{4 \times C} \rightarrow \{A(c), \mu(c), \sigma(c), f_{0}(c)\}$ .
9: Perform DFT using formula (8).
10: Apply frequency domain filtering using formula (14).
11: Perform IDFT using formula (15).
12: Calculate WPHR loss using formula (20).
13: $\mu_{t} \leftarrow \frac{1}{\sqrt{\bar{\alpha}_{t}}} \left( x_{t} - \sqrt{1 - \bar{\alpha}_{t}}\varepsilon_{\theta}'(x_{t}, t) \right), \quad \sum_{t} \sqrt{1 - \bar{\alpha}_{t}}.$ 14: Update $x_{t-1} \leftarrow \mu_{t} + \sum_{t} \varepsilon_{\theta}'(x_{t}, t).$ 15: end for
16: return trained model parameters. 

The purification process begins with the adversarial signal, which serves as the initial state for the reverse denoising trajectory. Using the trained APDMs model, we perform $T$ steps of reverse denoising starting from $x _ { a d v } { \mathrm { : } }$ , guided by the model’s learned score function. The model successively removes structured perturbations and random noise while reconstructing the clean signal. Gabor filter modules within the U-Net’s skip connections suppress adversarial high-frequency noise. Each step refines the signal via residual noise estimation and denoising. After � steps, the model outputs a denoised signal $\boldsymbol { x } _ { p } ,$ ideally free from adversarial interference. The modulation characteristics are preserved completely and the disturbance components are effectively suppressed. 

It is important to note that no Gaussian sampling is performed during the purification phase. Unlike generative sampling tasks, our process is deterministic and conditioned on the adversarial input. This approach is consistent with recent advancements in adversarial purification, where diffusion models function as denoising operators [34]. 

## 4. Experiments

## 4.1. System model

In this paper, we focus on the modulation classification task and assume that the received signal at the user, denoted as $\mathbf { \boldsymbol { r } } ( t ) ,$ , is the adversarially perturbed version of the original transmitted signal �(�). We do not explicitly model the channel but assume that the received signal is directly impacted by the perturbations added during the transmission, including noise and adversarial interference. The general form of the received signal is: 

$$
r (t) = x (t) + \varepsilon^ {J}\tag{21}
$$

where $\varepsilon ^ { J }$ represents the adversarial perturbations introduced by attack ers. 

After receiving the perturbed signal, the goal is to perform modulation classification to identify the type of modulation used in the transmitted signal. We use standard AMC classifiers to identify the modulation type based on the received signal. The classification is performed after the adversarial perturbations are removed through the purification process. 

## 4.2. Datasets

The experimental data utilized in this study are derived from the publicly dataset RML2018.01a [35], which encompasses 24 modulation schemes. This dataset covers SNR conditions from −20 dB to +30 dB in increments of 2 dB, comprising 4096 samples per modulation type for each SNR. 

To generate adversarial samples for evaluating the effectiveness of our proposed method, we used three widely recognized adversarial attack methods. FGSM [36] was applied by calculating the gradient of the loss with respect to the input samples and perturbing the samples in the direction of the gradient to generate adversarial examples. C&W [37] generate adversarial samples by minimizing a loss function based on perturbation magnitude and classification error. SD-Alg [38] realizes the attack on the convolutional network by calculating the shortest distance between the model output probability and the true label. These methods were applied to the RML2018.01a dataset to generate a comprehensive set of adversarial samples, which were subsequently used as inputs to our APDMs framework for purification and modulation classification. 

## 4.3. Training and sampling details

All experiments were conducted using an NVIDIA GeForce GTX 3080 GPU. For APDMs, a 1D-U-Net was used in the reverse process for noise prediction, with downsampling block channels 64, 128, 256, 512 and a 1D convolution kernel size of 3. All layers used ReLU activation, the learning rate was 0.02, and the number of training timesteps was 1000. Following the design principle in [15], the default ranges of the noise-weight parameters are $\gamma _ { t } ~ \in ~ [ 0 . 9 , 0 . 7 ]$ and $\lambda _ { t } \in [ 0 . 1 , 0 . 3 ] .$ , tuned empirically based on validation accuracy under multiple attack types. A Multi-Layer Perceptron (MLP) served as the parameter estimation network for learnable frequency-domain filtering, consisting of two fully connected layers with ReLU activation and a Sigmoid output layer. The loss-weight parameters were set to $\lambda = 0 . 2 1 2$ and $\psi = 0 . 1 7 9$ , which yielded the best overall performance across multiple attack types. 

## 4.4. Results and qualitative analysis

Firstly we use FGSM [36] method to attack the data entering AlexNet. Fig. 3 shows the purification effect of the proposed method under different signal-to-noise ratios. 

b h l l l h fl f l disturbance is much greater than that of adversarial attack disturbance, which also accords with the characteristic that adversarial attack is not easily detected. In order to avoid the disturbance added to the coun tersample due to natural noise drowning, it is difficult to accurately evaluate the attack and defense effects, this paper subsequently selected high SNR levels data with SNR>20 dB for experiments. To balance computational requirements and ensure a representative evaluation of samples, stratified sampling was applied to the existing dataset. A total of 500 data samples were selected for each modulation mode, resulting in a newly constructed dataset with 60,000 samples for our research. 

Under the original data, the attacked network AlexNet has a robust performance, and the classification accuracy reaches 90.38%. The classification results show obvious main diagonal characteristics, which means that there is a high classification accuracy in most modulation modes, and only relatively limited misclassification exists between modulation modes that are close to high order and have similar characteristics. However, following the FGSM attack, the classification results of AlexNet became disordered, with accuracy sharply dropping to 4.17%. As depicted in Fig. 4(b), the previously clear main diagonal pattern in the confusion matrix becomes blurred, concentrating in a few incorrect prediction categories. This demonstrates that the adversarial attack effectively disrupts the original classification capabilities of the AMC system, transforming the once highly accurate results into chaotic, significantly degraded performance. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/a43e34b4932ecab9447aa9b327aa16cb714fb2e92608d0288fe758e816cf9661.jpg)



Fig. 3. Classification accuracy of adversarial sample purified with APDMs under different SNR levels.


As depicted in Fig. 4(c), the confusion matrix of the attacked data, purified by APDMs, regains a relatively clear diagonal trend, and the classification accuracy recovers to 86.95%. This indicates that the AMC system regains a strong discriminative capability for the data purified by APDMs. For low-order modulation modes, APDMs effectively removes adversarial perturbations, restoring accuracy from the significant drop caused by the attack to above 90%, nearly reaching the original level. For high-order modulation modes, particularly highorder QAM, APDMs purification elevates performance from post-attack lows to levels approaching those before the attack. However, since the model inherently struggles to distinguish high-order QAM signals, APDMs’s role focuses on removing adversarial perturbations rather than enhancing the model’s intrinsic classification capabilities for such complex signals. Therefore, the performance post-purification remains slightly below the original peak accuracy. Although a gap remains compared to the classification results of the original data, the results are significantly improved from those under attack. 

To comprehensively evaluate the defensive effectiveness and gen eralizability of the proposed APDMs method against different attack methods across various AMC networks, we employ four representative classifiers: AlexNet [39], DenseNet [40], MSCNs [41] and CVCNN-LSTM [42] spanning from classical convolutional neural networks to architectures specifically designed for AMC. These models vary in depth, structural design, and robustness, offering a diverse testbed for validation. Their differing sensitivities to adversarial perturbations enable a thorough assessment of APDMs under various classifier paradigms. Moreover, as APDMs is designed to be model-agnostic, evaluating it performance across such diverse networks verifies its ability to consistently restore modulation-relevant features regardless of downstream architecture. The experimental results are shown in Table 1. 

It is evident that, prior to purification with the proposed method, the classification accuracy of the attacked networks was extremely low, indicating that the selected attack methods are highly destructive to the targeted AMC networks. Meanwhile, after applying the proposed method, the attacked networks exhibit significant recovery, demonstrating that APDMs substantially improves the classification accuracy degraded by adversarial attacks and highlighting its overall effectiveness in mitigating the impact of such attacks. 

To evaluate the effectiveness of various defense strategies against adversarial attacks in the field of communication signal modulation classification, we selected FGSM, C&W and SD-Alg attack methods to assess their impact on the MSCNs network. We systematically conduct a series of experiments, aligning our benchmarks with state-of-the-art methods such as DDPM, AT [43] and MGAN [44]. Specifically, the DDPM method represents the standard DM approach without incorporating the proposed improvement strategy. The AT method integrates d i l l d b k i h i i d of the MSCNs network to enhance the AMC model training. The MGAN method retains the original network parameter settings, while the WPHR-MGAN method specifically modifies the loss function of MGAN. The defense effectiveness of each adversarial defense method are shown in Table 2. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/1c58e8e9f6823b4cac4dd4975c85af5e0c450ad1777a7fc28dac494a52d54078.jpg)



(a)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/ac64fd184315cc3fec801116178767d6267c3203222acdef3e3214ada9f83d4e.jpg)



(b)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/b9761f8aff24cb6bda8944a473ad30d1e45de3e66fd24839d2b0c768aed00062.jpg)



(c)



Fig. 4. Confusion matrix of AMC (a) results for original data; (b) results after an FGSM attack; (c) results after data purified using the APDMs method



f ff f d ff k h d d k d k (l f b f right: after APDMs)


<table><tr><td>Attack method\Attacked networks</td><td colspan="2">AlexNet</td><td colspan="2">DenseNet</td><td colspan="2">MSCNs</td><td colspan="2">CVCNN-LSTM</td></tr><tr><td>FGSM</td><td>4.17%</td><td>86.95%</td><td>4.22%</td><td>85.40%</td><td>4.13%</td><td>88.62%</td><td>6.29%</td><td>90.06%</td></tr><tr><td>C&amp;W</td><td>12.35%</td><td>85.19%</td><td>15.59%</td><td>83.08%</td><td>8.26%</td><td>82.53%</td><td>2.86%</td><td>77.53%</td></tr><tr><td>SD-Alg</td><td>9.83%</td><td>82.73%</td><td>9.34%</td><td>82.59%</td><td>11.70%</td><td>85.79%</td><td>14.33%</td><td>87.72%</td></tr></table>

Experimental results demonstrate that, compared with the DDPM method, our proposed approach achieves superior classification accuracy after purification, with the maximum improvement reaching 75.46%, thereby validating the effectiveness of the proposed enhance ment strategies. Specifically, when confronting various attack methods, our method not only improves classification accuracy but also demonstrates robust defense and generalization capabilities, effectively re moving perturbations from diverse attacks. Meanwhile, the AT method achieves strong defensive performance against FGSM attacks, highlight ing its targeted defense capabilities against this specific attack type. However, its poor performance under C&W attacks suggests that its defensive capabilities are heavily dependent on the specific attack type used during training, thus limiting its ability to generalize to unseen attack types and underscoring the lack of universality in its defense mechanisms. Both the MGAN method and the proposed method utilize generative models to mitigate adversarial perturbations. However, the defensive performance of MGAN is inferior to that of APDMs. This is partly due to the inherent training mechanisms of GANs, which complicate balancing the generator and discriminator relationship, and partly because the network structure was not optimized, nor was a specific loss function implemented. The WPHR-MGAN method, enhanced by the proposed WPHR loss, exhibits significantly improved defensive performance over the original MGAN. Specifically, it achieves classification accuracy gains of 21.81%, 12.68%, and 12.17% under the three evaluated attack methods, respectively. This further validates the effectiveness of the proposed loss function optimization and confirms that the proposed approach can manage adversarial defense in AMC more effectively. 

We compare the proposed APDMs with representative baseline purification models such as DDPM and MGAN. Although APDMs incurs moderately higher computational overhead due to its iterative denoising process, frequency-domain Gabor filtering, and the lightweight PEN, these additions do not significantly increase memory usage and remain acceptable in terms of time complexity. More importantly, APDMs consistently outperforms baseline models, achieving 32.45% to 56.23% higher classification accuracy under adversarial conditions, thereby demonstrating that the notable robustness gains fully justify the additional computational cost. 


Table 2



Comparison of different adversarial defense methods.


<table><tr><td rowspan="2">Method</td><td rowspan="2">Complexity</td><td colspan="2">FGSM</td><td colspan="2">C&amp;W</td><td colspan="2">SD-Alg</td></tr><tr><td>attack</td><td>defense</td><td>attack</td><td>defense</td><td>attack</td><td>defense</td></tr><tr><td>APDMs (ours)</td><td><eq>O(T \cdot F(n)) + O(L \cdot C \cdot N \cdot LogN)</eq></td><td>4.13%</td><td>88.62%</td><td>13.17%</td><td>85.79%</td><td>11.70%</td><td>85.79%</td></tr><tr><td>DDPM</td><td><eq>O(T \cdot F(n))</eq></td><td>-</td><td>32.39%</td><td>-</td><td>20.04%</td><td>-</td><td>10.33%</td></tr><tr><td>AT</td><td>-</td><td>-</td><td>90.50%</td><td>-</td><td>19.51%</td><td>-</td><td>16.42%</td></tr><tr><td>MGAN</td><td><eq>O(F(n) + D(n))</eq></td><td>-</td><td>56.17%</td><td>-</td><td>49.65%</td><td>-</td><td>32.50%</td></tr><tr><td>WPHR-MGAN</td><td><eq>O(F(n) + D(n))</eq></td><td>-</td><td>77.98%</td><td>-</td><td>62.33%</td><td>-</td><td>44.67%</td></tr></table>

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/14cabb4d9222e2e8fa6096a45a3269ac2f2ec4c0d93cb684f3a99f1be4794b4e.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/5823142163254a7829021ac75d25bfe8dfa80b26dd1eb1258f35db342af7be38.jpg)



(a)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/4d60c1f4e713f9d1ce426eabbf49b69889a2d34807a9a3d78a8a4d501b8f461c.jpg)



(c)



(b)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/0d4b2dacd38ab085c0e719d9a36abcb701b2cbcd5db70e31875f555fb53f75e6.jpg)



(d)



Fig. 5. Optimization of noise mode effectiveness (a) time domain representation of the sampled signal; (b) Frequency spectrum of the sampled signal; (c) Frequency spectrum after adding Gaussian noise during the forward process; (d) Frequency spectrum after adding Gaussian and adversarial mixed noise during the forward process.


To further validate the effectiveness of the noise optimization strategy proposed in this study, we analyzed the frequency domain spectra of samples after introducing various noise patterns during the forward process. 

Fig. 5(b) shows that the main frequency peaks of the sample are concentrated around frequency 0, reflecting the primary characteristic signals of the data. Moreover, the dual-channel data exhibits high consistency in its distribution. Fig. 5(c) illustrates the frequency spectrum after introducing Gaussian noise to clean data during the traditional forward process. The addition of Gaussian noise results in a uniform increase in energy across the entire frequency range, with particularly pronounced effects in low-amplitude frequency regions. Despite the significant increase in background noise energy, the main signal characteristics remain clearly identifiable. This observation suggests that the traditional forward process does not fully disrupt the original data distribution structure. The residual retention of the original distribution may complicate the reverse generation process, potentially degrading the quality of the generated data. Fig. 5(d) displays the frequency spectrum after introducing Gaussian and adversarial mixed noise using the proposed noise optimization strategy. Compared to Fig. 5(c), while the main signal features remain identifiable, the frequency distribution in the primary peak region exhibits significant differences from the original data distribution. Furthermore, the dual-channel data shows some distributional inconsistency. These findings demonstrate that the proposed noise optimization strategy effectively disrupts the original data distribution while introducing distributional shifts characteristic of adversarial sample attacks. This ensures more efficient and precise noise addition during the forward process, which is critical for the successful implementation of adversarial purification tasks based on DM. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/07f52f708a9f6b38fbce84215ef763cdb694b7f4020cfeb40399398b0d37faea.jpg)



Fig. 6. DM with or without learnable frequency domain filtering.


In order to verify the effectiveness of the proposed learnable frequency domain filtering method, we compare the parameter changes of the PEN network and whether the diffusion model recognition accuracy of the proposed method is added in Fig. 6. 

As shown in Fig. 6, during the training of the PEN network, the Gabor filter progressively learns the optimal filtering parameters. The f h l bl f d f l h h ff tiveness of DM purification, thereby improving the recognition accuracy of the AMC network. Without Gabor filtering, the diffusion model achieved a classification accuracy of 55.02% on purified adversarial samples. In contrast, applying Gabor filtering increased the classification accuracy to 65.71%, demonstrating the significant impact of frequency domain filtering on enhancing the robustness of adversarial sample purification. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/acdf79f0293b2132336659c06d7b9453d3e90b2ee40b9975dbaaacd9ff7f89a1.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/529fe1d8-ce90-4914-a83f-be426d0577d7/0d2edaf7df352735b0d207857d9997f0b0e97b4deedab6db1ea5c2049527fcb2.jpg)



Fig. 7. Comparison of WPHR and MSE loss function.



Table 3



Ablation study of WPHR loss components.


<table><tr><td>Experiment configuration</td><td>Classification accuracy (%)</td><td>Loss value</td></tr><tr><td>Full WPHR</td><td>57.42</td><td>0.027</td></tr><tr><td>WPHR Without <eq>\Delta_{PSD}</eq></td><td>41.83</td><td>0.049</td></tr><tr><td>WPHR Without <eq>\Delta_C</eq></td><td>43.26</td><td>0.092</td></tr><tr><td>Wasserstein Distance</td><td>49.15</td><td>0.127</td></tr><tr><td>MSE</td><td>38.33</td><td>0.589</td></tr></table>

To validate the effectiveness of the loss function optimization method proposed in this study, we trained the model using both the WPHR loss and the MSE loss, and observed the loss curves are shown in Fig. 7. 

As depicted in Fig. 7, the MSE loss exhibits fluctuations during its descent, reflecting the continuous adjustment of parameters to accommodate the complexity of the data during training. The MSE loss stabilizes after a period of fluctuation and eventually converges to approximately 0.589. In contrast, the WPHR loss decreases rapidly during the initial phase of training and quickly stabilizes with minimal fluctuations. Furthermore, the WPHR loss consistently registers signif icantly lower than the MSE loss, suggesting that the WPHR loss offers more effective regularization and a superior loss calculation method. This capability allows the model to more accurately capture the critical features of the data while significantly reducing the risk of overfitting. Replacing the MSE loss with the proposed WPHR loss improves the classification accuracy from 38.33% to 57.42%, further validating the effectiveness of WPHR in adversarial purification tasks. 

We performed an ablation analysis by selectively removing each component of the WPHR loss function: the PSD term, the high-order statistic regularization term, and both components simultaneously. The results, presented in Table 3, clearly show that each component is essential for improving the model’s performance. Omitting any of these components leads to a significant drop in classification accuracy, rein forcing the importance of each part. 

In summary, the WPHR loss demonstrates significantly better performance than the traditional MSE loss, particularly in terms of faster convergence and greater stability during optimization. This enhance ment substantially improves the ability to extract and utilize meaning ful information from the data, leading to more effective learning. 

## 5. Conclusion and future work

This paper addresses the challenge of defending against adversarial attacks in DL-based AMC. For the first time, we introduce a tailored adversarial purification method termed APDMs, specifically designed for wireless communication signal AMC tasks. We enhanced traditional diffusion models by developing a noise optimization strategy that aligns the diffusion process more closely with adversarial sample noise, improving the model’s ability to restore signal features. To address high-frequency interference during the reverse process, we incorporated a learnable frequency domain filtering module at the 

U-Net skip connection stage, which significantly improves signal purification. Additionally, to overcome the limitations of the MSE loss in adversarial purification tasks, we proposed a novel loss function named WPHR. This loss function better captures the differences between clean data and adversarial samples, thereby enhancing model stability and recognition performance. Experimental results demonstrate that the APDMs method achieves advanced performance in AMC adversarial purification tasks, representing a groundbreaking advancement in adversarial defense for wireless communication signal AMC tasks. In conclusion, the APDMs method introduced in this study provides an effective solution for defending against adversarial samples in wireless communication signals and significantly enhances model performance through multiple technical innovations. 

However, further research is essential to address more complex communication scenarios and adversarial strategies. Future work will focus on two key aspects: first, validating the generalizability of the APDMs across a broader range of signal environments, and second, integrating more constrained and optimized APDMs models tailored for wireless communication. Additionally, we aim to test APDMs against more targeted adversarial attack methods for AMC tasks and refine it accordingly. 

## CRediT authorship contribution statement

Hang Zhang: Writing – original draft, Validation, Software, Methodology. Wenrui Ding: Writing – review & editing, Conceptualization. Duona Zhang: Writing – review & editing, Validation. Jing Xiao: Writing – review & editing, Data curation. Zeqi Shao: Writing – review & editing. Baihe Chen: Data curation. 

## Acknowledgment

This work was supported by the National Natural Science Founda tion of China (U24B6013). 

## Data availability

Data will be made available on request. 

## References



[1] X. Yang, R. Zhang, H. Xie, H. Sun, H. Li, Automatic modulation mode recognition of communication signals based on complex-valued neural network, in: 2022 International Conference on Computing, Communication. Perception and Quantum Technology, CCPQT, IEEE, 2022, pp. 32–37. 





[2] J.M. Miramont, F. Auger, M.A. Colominas, N. Laurent, S. Meignen, Unsupervised classification of the spectrogram zeros with an application to signal detection and denoising, Signal Process. 214 (2024) 109250, http://dx.doi.org/10. 1016/j.sigpro.2023.109250, URL https://www.sciencedirect.com/science/article/ pii/S0165168423003249. 





[3] M.H. Shah, X.-y. Dang, An effective approach for low-complexity maximum likelihood based automatic modulation classification of STBC-MIMO systems Front. Inf. Technol. Electron. Eng. 21 (3) (2020) 465–475. 





[4] L. Yin, X. Xiang, Y. Liang, Cyclostationary feature based modulation classification with convolutional neural network in multipath fading channels, IEEE Access (2023). 





[5] Z. An, T. Zhang, B. Ma, Y. Xu, A two-stage high-order modulation recognition based on projected accumulated constellation vector in non-cooperative B5G OSTBC-OFDM systems, Signal Process. 200 (2022) 108673. 





[6] Y. Chen, X. Xu, X. Qin, An open-set modulation recognition scheme with deep representation learning, IEEE Commun. Lett. 27 (3) (2023) 851–855. 





[7] A. Bahramali, M. Nasr, A. Houmansadr, D. Goeckel, D. Towsley, Robust adversarial attacks against DNN-based wireless communication systems, in: Proceedings of the 2021 ACM SIGSAC Conference on Computer and Communications Security, 2021, pp. 126–140. 





[8] J. Zhang, C. Li, J. Zhao, W. Tang, S. Guan, Adversarial attack for modulation recognition based on deep neural networks, in: 2023 IEEE International Conference on Smart Internet of Things, SmartIoT, IEEE, 2023, pp. 310–314. 





[9] Y. Zhu, Y. Li, Z. Duan, Adaptive whitening and feature gradient smoothingbased anti-sample attack method for modulated signals in frequency-hopping communication, Electronics 13 (9) (2024) 1784. 





[10] C. Li, Z. Zhu, R. Niu, Y. Zhao, Enhancing adversarial robustness for deep metric learning via neural discrete adversarial training, Comput. Secur. 143 (2024) 103899. 





[11] Z. Chen, Z. Wang, D. Xu, J. Zhu, W. Shen, S. Zheng, Q. Xuan, X. Yang, Learn to defend: Adversarial multi-distillation for automatic modulation recognition models, IEEE Trans. Inf. Forensics Secur. (2024). 





[12] Q. Liang, Q. Li, W. Nie, LD-GAN: Learning perturbations for adversarial defense based on GAN structure, Signal Process., Image Commun. 103 (2022) 116659. 





[13] M. Li, S. Wang, Multifunctional adversarial examples: A novel mechanism for authenticatable privacy protection of images, Signal Process. 230 (2025) 109816. 





[14] X. Li, W. Sun, H. Chen, Q. Li, Y. Liu, Y. He, J. Shi, X. Hu, ADBM: Adversarial diffusion bridge model for reliable adversarial purification, 2024, arXiv preprint arXiv:2408.00315 





[15] Y. Bai, X.-L. Zhang, X. Li, Diffusion-based adversarial purification for speaker verification, IEEE Signal Process. Lett. (2024). 





[16] H. Wang, R. Sun, C. Chen, M. Xue, L.-K. Soon, S. Wang, Z. Jin, Iterative window mean filter: Thwarting diffusion-based adversarial purification. JEEF Trans. Dependable Secur. Comput. (2024). 





[17] H. Khalili, S. Park, V. Li, B. Bright, A. Payani, R.R. Kompella, N. Sehatbakhsh, LightPure: Realtime adversarial image purification for mobile devices using diffusion models, in: Proceedings of the 30th Annual International Conference on Mobile Computing and Networking, 2024, pp. 1147–1161. 





[18] M. Sadeghi, E.G. Larsson, Physical adversarial attacks against end-to-end autoencoder communication systems, IEEE Commun. Lett. 23 (5) (2019) 847–850. 





[19] F. Restuccia, S. D’Oro, A. Al-Shawabka, B.C. Rendon, K. Chowdhury, S. Ioannidis, T. Melodia, Generalized wireless adversarial deep learning, in: Proceedings of the 2nd ACM Workshop on Wireless Security and Machine Learning, 2020, pp. 49–54. 





[20] L. Gosch, S. Geisler, D. Sturm, B. Charpentier, D. Zügner, S. Günnemann. Adversarial training for graph neural networks: Pitfalls, solutions, and new directions, Ady, Neural Inf. Process. Syst. 36 (2024). 





[21] K. Ren, T. Zheng, Z. Qin, X. Liu, Adversarial attacks and defenses in deep learning, Engineering 6 (3) (2020) 346–360 





[22] Z.-H. Niu, Y.-B. Yang, Defense against adversarial attacks with efficient frequency-adaptive compression and reconstruction, Pattern Recognit. 138 (2023)109382. 





[23] A. Aldahdooh, W. Hamidouche, S.A. Fezza, O. Déforges, Adversarial example detection for DNN models: A review and experimental comparison. Artif Intell Rev, 55 (6) (2022) 4403–4462 





[24] S. Liu, Z. Lian, S. Zhang, L. Xiao, Adversarial purification of information masking, Neurocomputing (2024) 129214. 





[25] H. Chen, Y. Dong, S. Shao, Z. Hao, X. Yang, H. Su, J. Zhu, Diffusion models are certifiably robust classifiers, in: The Thirty-Eighth Annual Conference on Neural Information Processing Systems. 





[26] D. Cao, K. Wei, Y. Wu, J. Zhang, B. Feng, J. Chen, FePN: A robust feature purification network to defend against adversarial examples, Comput. Secur. 134 (2023) 103427. 





[27] K. Song, H. Lai, Y. Pan, J. Yin, MimicDiffusion: Purifying adversarial perturbation via mimicking clean diffusion model, in: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2024, pp. 24665–24674. 





[28] Y. Chen, X. Li, X. Wang, P. Hu, D. Peng, Diffilter: Defending against adversarial perturbations with diffusion filter, IEEE Trans. Inf. Forensics Secur. (2024). 





[29] W. Nie, B. Guo, Y. Huang, C. Xiao, A. Vahdat, A. Anandkumar, Diffusion models for adversarial purification, 2022, arXiv preprint arXiv:2205.07460. 





[30] C. Xiao, Z. Chen, K. Jin, J. Wang, W. Nie, M. Liu, A. Anandkumar, B. Li, D. Song, Densepure: Understanding diffusion models for adversarial robustness, in: The Eleventh International Conference on Learning Representations, 2023. 





[31] G. Pei, S. Lyu, G. Chen, K. Ma, Q. Xu, Y. Sun, Q. Huang, Divide and conquer: Heterogeneous noise integration for diffusion-based adversarial purification, 2025, arXiv preprint arXiv:2503.01407. 





[32] C. Si, Z. Huang, Y. Jiang, Z. Liu, Freeu: Free lunch in diffusion u-net, in: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2024, pp. 4733–4743. 





[33] A. Alekseev, A. Bobe, GaborNet: Gabor filters with learnable parameters in deep convolutional neural network, in: 2019 International Conference on Engineering and Telecommunication, EnT, IEEE, 2019, pp. 1–4. 





[34] T. Wu, Z. Chen, D. He, L. Qian, Y. Xu, M. Tao, W. Zhang, CDDM: Channel denoising diffusion models for wireless semantic communications, IEEE Trans. Wirel. Commun. (2024). 





[35] T.J. O’Shea, T. Roy, T.C. Clancy, Over-the-air deep learning based radio signal classification, IEEE J. Sel. Top. Signal Process. 12 (1) (2018) 168–179. 





[36] Y. Lin, H. Zhao, X. Ma, Y. Tu, M. Wang, Adversarial attacks in modulation recognition with convolutional neural networks, IEEE Trans. Reliab. 70 (1) (2020) 389–401. 





[37] S. Kokalj-Filipovic, R. Miller, J. Morman, Targeted adversarial examples against RF deep classifiers, in: Proceedings of the ACM Workshop on Wireless Security and Machine Learning, 2019, pp. 6–11. 





[38] G. Yang, X. Wang, L. Wang, Y. Zhang, Y. Han, X. Tan, S.Y. Zhang, Adversarial attack on communication signal modulation recognition. in: 2022 5th Interna: tional Conference on Information Communication and Signal Processing, ICICSP, IEEE, 2022, pp. 1–6. 





[39] N.A. Mousa, S.B. Sadkhan, Identification the modulation type in cognitive radio network based on alexnet architecture. in: 2022 5th International Conference or Engineering Technology and Its Applications, JICETA. JEEE. 2022, pp. 218–221 





[40] S. Shaik, S. Kirthiga, Automatic modulation classification using DenseNet, in: 2021 5th International Conference on Computer, Communication and Signa Processing, ICCCSP, IEEE, 2021, pp. 301–305. 





[41] J. Xiao, Y. Wang, D. Zhang, Q. Ma, W. Ding, Multiscale correlation networks based on deep learning for automatic modulation classification, IEEE Signal Process. Lett. 30 (2023) 633–637. 





[42] R. Cheng, Q. Chen, M. Huang, Automatic modulation recognition using deep CVCNN-LSTM architecture, Alex. Eng. J. 104 (2024) 162–170. 





[43] K. Yan. W. Ren. Z. Yang, Adversarial training for signal modulation classificatior based on Ulam stability theory, Digit. Signal Process. (2024) 104636. 





[44] E. Shtaiwi, A. El Ouadrhiri, M. Moradikia, S. Sultana, A. Abdelhadi, Z. Han, Mixture GAN for modulation classification resiliency against adversarial attacks, in: GLOBECOM 2022-2022 IEEE Global Communications Conference, IEEE, 2022, pp. 1472–1477. 

