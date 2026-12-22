# DISCO: Adversarial Defense with Local Implicit Functions

Chih-Hui Ho Nuno Vasconcelos Department of Electrical and Computer Engineering University of California, San Diego {chh279, nvasconcelos}@ucsd.edu 

## Abstract

The problem of adversarial defenses for image classification, where the goal is to robustify a classifier against adversarial examples, is considered. Inspired by the hypothesis that these examples lie beyond the natural image manifold, a novel aDversarIal defenSe with local impliCitfunctiOns (DISCO) is proposed to remove adversarial perturbations by localized manifold projections. DISCO consumes an adversarial image and a query pixel location and outputs a clean RGB value at the location. It is implemented with an encoder and a local implicit module, where the former produces per-pixel deep features and the latter uses the features in the neighborhood of query pixel for predicting the clean RGB value. Extensive experiments demonstrate that both DISCO and its cascade version outperform prior defenses, regardless of whether the defense is known to the attacker. DISCO is also shown to be data and parameter efficient and to mount defenses that transfers across datasets, classifiers and attacks. Code released. <sup>1</sup> 

## 1 Introduction

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/89ffbc6609f505e1caeff90915874766d748b9aaff073984b170eabd697732da.jpg)



(a) Clean Image


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/d4916e4c1afecfa53f056119c17d193e3c8a113d4fec2630b37827da79389546.jpg)



(b) Adversarial Image


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/461cc4b02c6a1944dea48392734dd2df41cf9ef7ef0edfe864e3fd53a13f3331.jpg)



(c) DISCO Output



Figure 1: Qualitative performance of DISCO output of a randomly selected ImageNet [23] image.


It has long been hypothesized that vision is only possible because the natural world contains substantial statistical regularities, which are exploited by the vision system to overcome the difficulty of scene understanding [7, 36, 91, 29, 114, 30, 44, 100, 105, 79, 8, 110]. Under this hypothesis, natural images form a low-dimension manifold in image space, denoted as the image manifold, to which human vision is highly tuned. While deep neural networks (DNNs) [108, 39, 133, 109, 101] aim to classify natural images with human-like accuracy, they have been shown prone to adversarial attacks that, although imperceptible to humans, significantly decrease their performance. As shown in Fig. 1 (a) and (b), these attacks typically consist of adding an imperceptible perturbation, which can be generated in various manners [33, 69, 12, 60], to the image. Over the past few years, the introduction of more sophisticated attacks has exposed a significant vulnerability of DNNs to this problem [106, 25, 24, 19, 20, 97]. In fact, it has been shown that adversarial examples crafted with different classifiers and optimization procedures even transfer across networks [22, 90, 125, 46, 83]. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/c00e1db43d2782c3968d8c95ec302bacca9e5841bf7c8d8731452f7e3b8e335b.jpg)



(a)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/499df64cb8f64d6f9e586cdd7f33a3e247824a0a45b5666d5b0d6d36b833a0ad.jpg)



(b)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/ac99c289e5e12135f9fb12b9df7d2e1358812490769f88c3a8e147437efba111.jpg)



(c)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/c0dcca46791a59eb61a7dffc14dd3b113716e73089546c5743305a075e2297a1.jpg)



(d)



Figure 2: DISCO is a conditional model of local patch statistics. It performs a local manifold projection per pixel neighborhood, conditional on feature vectors of the adversarial image. This is critical to enable learning from limited data while achieving the model expressiveness needed to precisely control the manifold projection. (a) A mixed image of 2 adversarial images. (b) DISCO output for (a). (c) A mixed image of an adversarial image and noise. (d) DISCO output for (c).


A potential justification for the success of adversarial attacks and their transferability is that they create images that lie just barely outside the image manifold [103, 96, 62, 32, 54, 6]. We refer to these images as barely outliers. While humans have the ability to project these images into the manifold, probably due to an history of training under adverse conditions, such as environments with low-light or ridden with occlusions, this is not the case for current classifiers. A key factor to the success of the human projection is likely the accurate modeling of the image manifold. Hence, several defenses against adversarial attacks are based on models of natural image statistics. These are usually global image representations [72, 107, 96, 132] or conditional models of image pixel statistics [103, 6, 113, 94, 56]. For example, PixelDefend [103] and HPD [6] project malicious images into the natural image manifold using the PixelCNN model [56], which predicts a pixel value conditioned on the remainder of the image. However, these strategies [103, 6, 72, 107, 96] can be easily defeated by existing attacks. We hypothesize that this is due to the difficulty of learning generative image models, which require global image modelling, a highly complex task. It is well known that the synthesis of realistic natural images requires very large model sizes and training datasets [52, 9, 53]. Even with these, it is not clear that the manifold is modeled in enough detail to defend adversarial attacks. 

In this work, we argue that, unlike image synthesis, the manifold projection required for adversarial defense is a conditional operation: the synthesis of a natural image given the perturbed one. Assuming that the attack does not alter the global structure of the image (which would likely not be imperceptible to humans) it should suffice for this function to be a conditional model of local image (i.e. patch) statistics. We argue that this conditional modeling can be implemented with an implicit function [14, 102, 74, 93, 78, 55, 49, 15], where the network learns a conditional representation of the image appearance in the neighborhood of each pixel, given a feature extracted at that pixel. This strategy is denoted aDversarIal defenSe with local impliCitfunctiOns (DISCO). Local implicit models have recently been shown to provide impressive results for 3D modeling [102, 74, 93, 78, 126, 55, 49, 15, 73, 84, 31, 123] and image interpolation [14]. We show that such models can be trained to project barely outliers into the patch manifold, with much smaller parameter and dataset sizes than generative models, while enabling much more precise control of the manifold projection operation. This is illustrated in Fig. 1, which presents an image, its adversarial attack, and the output of the DISCO defense. To train DISCO, a dataset of adversarial-clean pairs is first curated. During training, DISCO inputs an adversarial image and a query pixel location, for which it predicts a new RGB value. This is implemented with a feature encoder and a local implicit function. The former is composed by a set of residual blocks with stacked convolution layers and produces a deep feature per pixel. The latter consumes the query location and the features in a small neighborhood of the query location. The implicit function is learned to minimize the $L _ { 1 }$ loss between the predicted RGB value and that of the clean image. 

The restriction of the manifold modeling to small image neighborhoods is a critical difference with respect to previous defenses based on the modeling of the natural image manifold. Note that, as shown in Fig. 2, DISCO does not project the entire image into the manifold, only each pixel neighborhood. This considerably simplifies the modeling and allows a much more robust defense in a parameter and data efficient manner. This is demonstrated by evaluating the performance of DISCO under both the oblivious and adaptive settings [129, 89, 127]. Under the oblivious setting, the popular RobustBench [17] benchmark is considered, for both $L _ { \infty }$ and $L _ { 2 }$ attacks with Autoattack [19]. DISCO achieves SOTA robust accuracy (RA) performance, e.g. outperforming the prior art on Cifar10, Cifar100 and ImageNet by 17%, 19% and 19% on $L _ { \infty }$ Autoattack. A comparison to recent test-time defenses [130, 2, 92, 18, 71, 77] also shows that DISCO is a more effective defensive strategy across various datasets and attacks. Furthermore, a study of the defense transferability across datasets, classifiers and attacks shows that the DISCO defense maintains much of its robustness even when deployed in a setting that differs from that used for training by any combination of these three factors. Finally, the importance of the local manifold modeling is illustrated by experiments on ImageNet [23], where it is shown that even when trained with only 0.5% of the dataset DISCO outperforms all prior defenses. Under the adaptive setting, DISCO is evaluated using the BPDA [5] attack, known to circumvent most defenses based on image transformation [103, 96, 107, 127, 27]. While DISCO is more vulnerable under this setting, where the defense is known to the attacker, it still outperforms existing approaches by 46.76%. More importantly, we show that the defense can be substantially strengthened by cascading DISCO stages, which magnifies the gains of DISCO to 57.77%. This again leverages the parameter efficiency of the local modeling of image statistics, which allows the implementation of DISCO cascades with low complexity. The ability to cascade DISCO stages also allows a new type of defense, where the number of DISCO stages is randomized on a per image basis. This introduces some degree of uncertainty about the defense even under the adaptive setting and further improves robustness. 

Overall, this work makes four contributions. First, it proposes the use of defenses based purely on the conditional modeling of local image statistics. Second, it introduces a novel defense of this type, DISCO, based on local implicit functions. Third, it leverages the parameter efficiency of the local modeling to propose a cascaded version of DISCO that is shown robust even to adaptive attacks. Finally, DISCO is shown to outperform prior defenses on RobustBench [17] and other 11 attacks, as well as test-time defenses under various experimental settings. Extensive ablations demonstrate that DISCO has unmatched defense transferrability in the literature, across datasets, attacks and classifiers. 

## 2 Related Work

Adversarial Attack and Defense. We briefly review adversarial attacks and defenses for classification and prior art related to our work. Please refer to [13, 81, 1] for more complete reviews. 

Adversarial Attacks aim to fool the classifier by generating an imperceptible perturbation (under $L _ { p }$ norm constraint) that is applied to the clean image. Attack methods have evolved from simple addition of sign gradient, as in FGSM [33], to more sophisticated approaches [60, 12, 106, 112, 69, 19, 25, 24, 20]. While most white-box attacks assume access to the classifier gradient, BPDA [5] proposed a gradient approximation attack that can circumvent defenses built on obfuscated gradients. In general, these attacks fall into two settings, oblivious or adaptive, depending on whether the attacker is aware of the defense strategy [129, 89, 127]. DISCO is evaluated under both settings. 

Adversarial Defenses can be categorized into adversarially trained and transformation based. The former are trained against adversarial examples generated on-the-fly during training [88, 35, 34, 87, 98, 82, 98], allowing the resulting robust classifier to defend against the adversarial examples. While adversarially trained defenses dominate the literature, they are bound together with the classifier. Hence, re-training is required if the classifier changes and the cost of adversarial training increases for larger classifiers. Transformation based defenses [37, 127, 48, 103, 107] instead introduce an additional defense module, which can be applied to many classifiers. This module preprocesses the input image before passing it to the classifier. The proposed preprocessing steps include JPEG compression [21, 27, 68], bit reduction [37, 127, 48], pixel deflection [86] or applications of random transformations [124, 37] and median filters [80]. Beyond pixel space defenses, malicious images can also be reconstructed to better match natural image statistics using autoencoders [72, 107], GANs [96, 4, 132], or other generative models, such as the PixelCNN [94]. The latter is used to project the malicious image into the natural image manifold by methods like PixelDefend [103] or HPD [6]. These methods can only produce images of fixed size [72, 96, 107, 132] and model pixel likelihoods over the entire image [103, 6]. This is unlike DISCO, which models conditional local statistics and can produce outputs of various size. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/ede0ee32c2ce5badb2357db074a83e01c382b72a61c60a1d2ab936fae7240ae6.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/b0b4e99c4c54c3f018eebe9639e9ad5130757f7c757e060e22e92f4096026c0f.jpg)



Figure 3: (a) Data preparation, (b) training and (c) testing phase of DISCO. DISCO supports different configurations of attack and classifier for training and testing. For cascade DISCO, K > 1.



Figure 4: Number of parameters (Millions) of recent classifiers, GANs and DISCO.


The idea of performing adversarial purification before feeding the image into the classifier is central to a recent wave of test-time defenses [130, 2, 71, 77]. [130] addresses the impracticality of previous Monte-Carlo purification models by introducing a Denoising Score-Matching and a random noise injection mechanism. [2] prepends an anti-adversary layer to the classifier, with the goal of maximizing the classifier confidence of the predicted label. [71] reverses the adversarial examples using self-supervised contrastive loss. [77] proposed a diffusion model for adversarial removal. Unlike these prior works, DISCO purifies the adversarial image by modeling the local patch statistics. Such characteristics results in data and parameter efficiency, which have not been demonstrated for [130, 2, 71, 77]. Furthermore, DISCO outperforms all prior works in terms of robust accuracy, under the various settings they proposed. 

Implicit Function. refers to the use of a neural network to model a continuous function [102]. This has been widely used in applications involving audio [136, 38, 102], 2D images [14, 26] and 3D shapes [102, 74, 93, 78, 126, 55, 49, 15, 73, 63, 84, 31, 123]. In the 3D literature, local implicit functions have become popular models of object shape [78, 93, 84] or complex 3D scenes [74]. This also inspired 2D applications to super-resolution [14], image [51] and video generation [131]. In the adversarial attack literature, implicit functions have recently been proposed to restore adversarial point clouds of 3D shape, through the IF-Defense [123]. To the best of our knowledge, ours is the first paper to propose local implicit functions for 2D adversarial defense. 

## 3 Method

In this section, we introduce the architecture of DISCO and its training and testing procedure. 

## 3.1 Motivation

Under the hypothesis that natural images lie on a low-dimension image manifold, classification networks can be robustified by learning to project barely outliers (i.e. adversarial images) into the manifold, a process that can be seen as manifold thickening. Images in a shell around the manifold are projected into it, leaving a larger margin to images that should be recognized as outliers. While this idea has been studied [32, 54, 66, 47], its success hinges on the ability of classification models to capture the complexities of the image manifold. This is a very hard problem, as evidenced by the difficulty of model inversion algorithms that aim to synthesize images with a classifier [115, 70, 76, 128]. These algorithms fail to produce images comparable to the state of the art in generative modeling, such as GANs [53, 52, 10]. Recently, however, it has been shown that it is possible to synthesize realistic images and 3D shapes with implicit functions, through the use of deep networks [31, 14, 102, 74, 93, 78, 49, 15] that basically memorize images or objects as continuous functions. The assumption behind DISCO is that these implicit functions can capture the local statistics of images or 3D shapes, and can be trained for manifold thickening, that is to learn how to projecting barely outliers into the image manifold. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/49cd606a337ebb3bba186018adebd74c8a5f9c8c6b13bc04a498a1fd11c9e007.jpg)



Figure 5: The DISCO architecture includes an encoder and a local implicit module. The network is trained to map Adversarial into Defense images, using an $L _ { 1 }$ loss to Clean images.


## 3.2 Model Architecture and Training

Data Preparation To train DISCO, a dataset $D = \{ ( x _ { c l n } ^ { i } , x _ { a d v } ^ { i } ) \} _ { i = } ^ { N }$ containing a set of paired clean $x _ { c l n } ^ { i }$ and adversarial $x _ { a d v } ^ { i }$ images is curated. For this, a classifier $P _ { t r n }$ and an attack procedure $A _ { t r n }$ are first selected. For each image $x _ { c l n } ^ { i }$ , the adversarial image $x _ { a d v } ^ { i }$ is generated by attacking the predictions $P _ { t r n } ( x _ { c l n } ^ { i } )$ using $A _ { t r n }$ , as shown in Fig. 3(a). 

Training As shown in Fig. 3(b), the DISCO defense is trained with pairs of random patches cropped at the same location of the images $x _ { c l n }$ and $x _ { a d v }$ . For example, random patches of size $4 8 \times 4 8$ are sampled from training pairs of the ImageNet dataset [23]. The network is then trained to minimize the L1 loss between the RGB values of the clean $x _ { c l n }$ and defense output $x _ { d e f }$ 

Architecture DISCO performs manifold thickening by leveraging the LIIF [15] architecture to purify adversarial patches. It takes an adversarial image $\overline { { x } } _ { a d v } \in \overline { { \mathbb { R } } } ^ { \breve { H } \times W \times 3 }$ and a query pixel location $p = [ i , j ] \in \mathbf { \bar { \mathbb { R } } ^ { 2 } }$ as input and predicts a clean RGB value $v \in \mathbb { R } ^ { 3 }$ at the query pixel location, ideally identical to the pixel value of the clean image $x _ { c l n } \in \mathbb { R } ^ { H \times W \times 3 }$ at that location. The defense output $x _ { d e f } \in \mathbb { R } ^ { H ^ { \prime } \times W ^ { \prime } \times 3 }$ can then be synthesized by predicting a RGB value for each pixel location in a grid of size $H ^ { \prime } \times W ^ { \prime } \times 3$ . Note that it is not a requirement that the size of $x _ { d e f }$ be the same as that of $x _ { c l n }$ . In fact, the size of $x _ { d e f }$ could be changed during inference. 

To implement this, DISCO is composed of two modules, illustrated in Fig. 5. The first is an encoder E that extracts the per-pixel feature of an input image x. The encoder architecture resembles the design of EDSR [65], originally proposed for super-resolution. It contains a sequence of 15 residual blocks, each composed of a convolution layer, a ReLu layer and a second convolution layer. The encoder output is a feature map $f = E ( x ) \in \mathbb { R } ^ { H \times W \times C }$ , with $C = 6 4$ channels. The feature at location $p = [ i , j ]$ is denoted as $f _ { i j }$ . The second module is the the local implicit module $L ,$ which is implemented by a MLP. Given query pixel location p, L first finds the nearest pixel value $p ^ { * } = [ i ^ { * } , j ^ { * } ]$ in the input image x and corresponding feature $f _ { i ^ { * } j ^ { * } } . \ L$ then takes the features in the neighborhood of $p ^ { * }$ into consideration to predict the clean RGB value v. More specifically, let ${ \hat { f } } _ { i ^ { * } j } .$ ∗ denote a concatenation of the features whose location is within the kernel size s of $p ^ { * }$ . The local implicit module L takes the concatenated feature, the relative position $r = p - p ^ { * }$ between p and $p ^ { * }$ , and the pixel shape as input, to predict a RGB value v. By default, the kernel size s is set to be 3. Since the network implements a continuous function, based only on neighboring pixels, the original grid size $H \times W$ is not important. The image coordinates can be normalized so that $( i , j ) \in [ - 1 , 1 ] ^ { 2 }$ and the pixel shape is the height and width of the output pixel in the normalized coordinates. This makes DISCO independent of the original image size or resolution. 

## 3.3 Inference

For inference, DISCO takes either a clean or an adversarial image as input. Given a specified output size for $x _ { d e f }$ , DISCO loops over all the output pixel locations, predicting an RGB value per location. Note that this is not computationally intensive because the encoder feature map $f = E { \bar { ( x ) } }$ is computed once and used to the predict the RGB values of all query pixel locations. Furthermore, while the training pairs are generated with classifier $P _ { t r n }$ and attack $A _ { t r n }$ , the inference time classifier $P _ { { t s t } }$ and attack $A _ { t s t }$ could be different. In the experimental section we show that DISCO is quite flexible, performing well when (1) $P _ { t r n }$ and $P _ { t s t }$ consume images of different input size and (2) the attack, classifier and dataset used for inference are different than those used for training. In fact, DISCO is shown to be more robust to these configuration changes than previous methods. 

## 3.4 DISCO Cascades

DISCO is computationally very appealing because it disentangles the training of the defense from that of the classifier. This can be a big practical advantage, since classifier retraining is needed whenever training settings, such as architecture, hyper-parameters, or number of classes, change. Adversarial defenses require retraining on the entire dataset when this is the case, which is particularly expensive for large models (like SENet [41] or EfficientNet [109]) trained on large datasets (like ImageNet [23] and OpenImages [57]). Unsurprisingly, RobustBench [17], one of the largest adversarial learning benchmarks, reports more than 70 baselines for Cifar10, but less than 5 on ImageNet. 

DISCO does not have this defense complexity, since it is trained independently of the classifier. Furthermore, because DISCO is a model of local statistics, it is particularly parameter efficient. As shown in Fig. 4, DISCO has a lightweight design with only 1.6M parameters, which is significantly less than most recent classifier [109, 41, 101, 39] and GAN [53, 9] models with good performance for ImageNet-like images. This also leads to a computationally efficient defense. Our experiments show that DISCO can be trained with only 50,000 training pairs. In fact, we show that it can beat the prior SOTA using less than 0.5% of ImageNet as training data (Table 4). One major benefit of this efficiency is that it creates a large unbalance between the costs ofdefense and attack. Consider memory usage, which is dominated by the computation of gradients needed for either the attack or the backpropagation of training. Let $\dot { N _ { d } }$ and $N _ { c }$ be the number of parameters of the DISCO network and classifier, respectively. The per image memory cost of training the DISCO defense is $O ( N _ { d } )$ On the other hand, the attack cost depends on the information available to the attacker. We consider two settings, commonly considered in the literature. In the oblivious setting, only the classifier is known to that attacker and the attack has cost $O ( N _ { c } )$ . In the adaptive setting, both the classifier and the DISCO are exposed and backpropagation has memory cost $O ( N _ { c } + N _ { d } )$ . In experiments, we show that DISCO is quite effective against oblivious attacks. Adaptive attacks are more challenging. However, as shown in Fig 4, it is usually the case that $N _ { c } > N _ { d }$ , making the complexity of the attack larger than that of the defense. This is unlike adversarial training, where attack and defense require backpropagation on the same model and thus have the same per-image cost. 

This asymmetry between the memory cost of the attack and defense under DISCO can be magnified by cascading DISCO networks. If K identical stages of DISCO are cascaded, the defense complexity remains $O ( N _ { d } )$ but that of the attack raises to $O ( N _ { c } + K N _ { d } )$ . Hence the ratio of attack-to-defense cost raises to $\dot { O } ( K + N _ { c } / N _ { d } )$ . Interestingly, our experiments (see Section 4.2) show that when K is increased the defense performance of the DISCO cascade increases as well. Hence, DISCO cascades combine high robust accuracy with a large ratio of attack-to-defense cost. 

## 4 Experiments

In this section, we discuss experiments performed to evaluate the robustness of DISCO. Results are discussed for both the oblivious and adaptive settings [129, 89, 127] and each result is averaged over 3 trials. $\epsilon _ { p }$ denotes the perturbation magnitude under the $L _ { p }$ norm. All experiments are conducted on a single Nvidia Titan Xp GPU with Intel Xeon CPU E5-2630 using Pytorch [85]. Please see appendix for more training details, quantitative results and visualizations. We adopt the code from LIIF [14] for implementation. 

Training Dataset: The following training configuration is used unless noted. Three datasets are considered: Cifar10 [58], Cifar100 [59] and Imagenet [23]. For each, 50,000 adversarial-clean training pairs are curated. For Cifar10 and Cifar100, these are the images in the training set, while for ImageNet, 50 images are randomly sampled per class. Following RobustBench [17], the evaluation is then conducted on the test set of each dataset. To create training pairs, PGD [69] $( \epsilon _ { \infty } = 8 / 2 5 5$ with step size is 2/255 and the number of steps 100) is used to attack a ResNet18 and a WideResNet28 on Cifar10/ImageNet and Cifar100, respectively. 

Attack and Benchmark: DISCO is evaluated on RobustBench [17], which contains more than 100 baselines evaluated using Autoattack [19]. This is an ensemble of four sequential attacks, including the PGD [69] attack with two different optimization losses, the FAB attack [16] and the black-box Square Attack [3]. DISCO is compared to defense baselines under both $L _ { \infty }$ and $L _ { 2 }$ norms. To study defense generalization, 11 additional attacks are considered, including FGSM $[ 3 3 ] .$ , BIM [60], BPDA [5] and EotPgd [67]. Note that DISCO is not trained specifically for these attacks. 


Table 1: Compare DISCO to the selected baselines Table 2: Compare DISCO to the selected baselines on Cifar10 $( \epsilon _ { \infty }$ = 8/255). on Cifar10 (ϵ<sub>2</sub> = 0.5).


<table><tr><td>Method</td><td>SA</td><td>RA</td><td>Avg.</td><td>Classifier</td><td>Method</td><td>SA</td><td>RA</td><td>Avg.</td><td>Classifier</td></tr><tr><td>No Defense</td><td>94.78</td><td>0</td><td>47.39</td><td>WRN28-10</td><td>No Defense</td><td>94.78</td><td>0</td><td>47.39</td><td>WRN28-10</td></tr><tr><td>Rebuffi et al. [88]</td><td>92.23</td><td>66.58</td><td>79.41</td><td>WRN70-16</td><td>Rebuffi et al. [88]</td><td>95.74</td><td>82.32</td><td>89.03</td><td>WRN70-16</td></tr><tr><td>Gowal et al. [35]</td><td>88.74</td><td>66.11</td><td>77.43</td><td>WRN70-16</td><td>Gowal et al. [34]</td><td>94.74</td><td>80.53</td><td>87.64</td><td>WRN70-16</td></tr><tr><td>Gowal et al. [35]</td><td>87.5</td><td>63.44</td><td>75.47</td><td>WRN28-10</td><td>Rebuffi et al. [88]</td><td>91.79</td><td>78.8</td><td>85.30</td><td>WRN28-10</td></tr><tr><td>Bit Reduction [127]</td><td>92.66</td><td>1.04</td><td>46.85</td><td>WRN28-10</td><td>Bit Reduction [127]</td><td>92.66</td><td>3.8</td><td>48.23</td><td>WRN28-10</td></tr><tr><td>Jpeg [27]</td><td>83.9</td><td>50.73</td><td>67.32</td><td>WRN28-10</td><td>Jpeg [27]</td><td>83.9</td><td>69.85</td><td>76.88</td><td>WRN28-10</td></tr><tr><td>Input Rand. [124]</td><td>94.3</td><td>8.59</td><td>51.45</td><td>WRN28-10</td><td>Input Rand. [124]</td><td>94.3</td><td>25.71</td><td>60.01</td><td>WRN28-10</td></tr><tr><td>AutoEncoder</td><td>76.54</td><td>67.41</td><td>71.98</td><td>WRN28-10</td><td>AutoEncoder</td><td>76.54</td><td>71.71</td><td>74.13</td><td>WRN28-10</td></tr><tr><td>STL [107]</td><td>82.22</td><td>67.92</td><td>75.07</td><td>WRN28-10</td><td>STL [107]</td><td>82.22</td><td>74.33</td><td>78.28</td><td>WRN28-10</td></tr><tr><td>DISCO</td><td>89.26</td><td>85.56</td><td>87.41</td><td>WRN28-10</td><td>DISCO</td><td>89.26</td><td>88.47</td><td>88.87</td><td>WRN28-10</td></tr></table>

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/ff06ce148211fb9dd112f59935c8119c8db940d826ef721e00d7c05b164c7d7f.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/ca836aaefcfc39bda7c58384b0a9285f280b3c919a41eebf39a0f188e9b75ebe.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/a811c1ad3e10242ec55a194da6e006d744d3385df7518d9f5277471aa5cc5930.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/3a6c08914c9b68324605327dbf47d2f2cd840dfd268e217ddffcf5ea8c55ae82.jpg)



(a)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/133e4fb06b3879f756d404bed62769dfe906c882a0915765cac140a4c41fdb9d.jpg)



(b)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/1586c4efc1271b87c066167817d7ac1c6b190b575447366b2945ed74cf7a8fcb.jpg)



(c)



Figure 6: Comparison of DISCO to No Defense, Adversarially Trained, and Transformation based baselines. (a) Cifar10, (b) Cifar100, and (c) ImageNet. Top-row: trade-off between SA and RA. Bottom row: average accuracy of each of the RobustBench baselines and DISCO.


Metric: Standard (SA) and robust (RA) accuracy are considered. The former measures classification accuracy on clean examples, the latter on adversarial. The average of SA and RA is also used. 

## 4.1 Oblivious Adversary

SOTA on RobustBench: DISCO achieves SOTA performance on RobustBench. Table 1 and 2 compare DISCO to the RobustBench baselines on Cifar10 under $L _ { \infty }$ and $L _ { 2 }$ Autoattack, respectively. Baselines are categorized into (1) no defense (first block), (2) adversarially trained (second block) and (3) transformation based (third block). The methods presented in each table are those of highest RA performance in each category. The full table is given in the supplemental, together with those of Cifar100 and ImageNet. Note that the RobustBench comparison slightly favours the adversarially trained methods, which use a larger classifier. A detailed comparison to all RobustBench baselines is given in Fig. 6, for the three datasets. The upper row visualizes the trade-off between SA and RA. The bottom row plots the averaged SA/RA across baselines. Blue, green, cyan and red indicate no defense, adversarially trained baselines, transformation based baselines and DISCO, respectively. 

These results show that, without a defense, the attack fools the classifier on nearly all examples. Adversarially trained baselines improve RA by training against the adversarial examples. Some of these [88, 35, 34, 50, 87, 43, 120, 104, 122] also leverage additional training data. Transformation based defenses require no modification of the pre-trained classifier and can generalize across attack strategies [96, 107]. While early methods (like Jpeg Compression [27] and Bit Reduction [127]) are not competitive, recent defenses [107] outperform adversarially trained baselines on Cifar100 and ImageNet. DISCO is an even more powerful transformation-based defense, which clearly outperforms the prior SOTA RA by a large margin (17 % on Cifar10, 19 % on Cifar100 and 19 % on ImageNet). In the upper row of Fig. 6, it clearly beats the prior Pareto front for the SA vs. RA trade-off. Table 1 


Table 3: Improving ResNet50 baselines on ImageNet.


<table><tr><td>Method</td><td>SA</td><td>RA</td><td>Avg.</td></tr><tr><td>Hadi et al. [95]</td><td>64.02</td><td>34.96</td><td>49.49</td></tr><tr><td>w/ DISCO</td><td>63.66</td><td>50.6</td><td>57.13</td></tr><tr><td>Engstrom et al. [28]</td><td>62.56</td><td>29.22</td><td>45.89</td></tr><tr><td>w/ DISCO</td><td>62.48</td><td>49.44</td><td>55.96</td></tr><tr><td>Wong et al. [118]</td><td>55.62</td><td>26.24</td><td>40.93</td></tr><tr><td>w/ DISCO</td><td>54.52</td><td>40.68</td><td>47.6</td></tr></table>


Table 5: Defense Transfer of $L _ { \infty }$ trained defenses to $L _ { 2 }$ attacks on Cifar10. Top block: adversarially trained, Bottom block: transformation based.



Table 4: Ablation of sampled classes.


<table><tr><td>Cls. #</td><td>Dataset size</td><td>SA</td><td>RA</td><td>Avg.</td></tr><tr><td>100</td><td>5000</td><td>72.78</td><td>59.84</td><td>66.31</td></tr><tr><td>500</td><td>25000</td><td>71.88</td><td>67.84</td><td>69.86</td></tr><tr><td>1000</td><td>50000</td><td>72.64</td><td>68.2</td><td>70.42</td></tr></table>

<table><tr><td>Method</td><td>Classifier</td><td>Clean</td><td>FGSM</td><td>BIM</td><td>CW</td><td>DeepFool</td></tr><tr><td>Adv. FGSM</td><td>ResNet</td><td>91</td><td>91</td><td>91</td><td>7</td><td>0</td></tr><tr><td>Adv. BIM</td><td>ResNet</td><td>87</td><td>52</td><td>32</td><td>42</td><td>48</td></tr><tr><td>PixelDefend [103]</td><td>VGG</td><td>85</td><td>46</td><td>46</td><td>78</td><td>80</td></tr><tr><td>PixelDefend [103]</td><td>ResNet</td><td>82</td><td>62</td><td>61</td><td>79</td><td>76</td></tr><tr><td>PixelDefend (Adv.) [103]</td><td>ResNet</td><td>88</td><td>68</td><td>69</td><td>84</td><td>85</td></tr><tr><td>Feature Squeezing [127]</td><td>ResNet</td><td>84</td><td>20</td><td>0</td><td>78</td><td>N/A</td></tr><tr><td>EGC-FL [132]</td><td>ResNet</td><td>91.65</td><td>88.51</td><td>88.75</td><td>90.03</td><td>N/A</td></tr><tr><td>STL [107]</td><td>VGG16</td><td>90.11</td><td>87.15</td><td>88.03</td><td>89.04</td><td>88.9</td></tr><tr><td>DISCO</td><td>WRN28</td><td>89.26</td><td>89.53</td><td>89.58</td><td>89.3</td><td>89.58</td></tr></table>


and Table 2 also show that previous transformation based methods tend to perform better for $L _ { 2 }$ than $L _ { \infty }$ Autoattack. DISCO is more robust, achieving similar RA for $L _ { 2 }$ and $L _ { \infty }$ Autoattacks.


Improving SOTA Methods: While DISCO outperforms the SOTA methods on RobustBench, it can also be combined with the latter. Table 3 shows that adding DISCO improves the performance of top three ResNet50 robust baselines for ImageNet [95, 28, 118] by 16.77 (for RA) and 8.12 (for averaged SA/RA) on average. This demonstrates the plug-and-play ability of DISCO. 

Comparison to Test-Time Defenses First, we compare DISCO to four recent test-time defenses. Following the setup of [130], DISCO is evaluated on Cifar10 using a WRN28-10 network under the PGD40 attack (ϵ = 8/255). While [130] reported an RA of 80.24 for the default setting, DISCO achieves 80.80, even though it is not optimized for this experiment and has much fewer parameters (1.6M vs 29.7M). Second, a comparison to [2, 71] under Autoattack, shows that [2] achieves RAs of 79.21/40.68 and [71] of 67.79/33.16 on the Cifar10/Cifar100 datasets. These numbers are much lower than those reported for DISCO (85.56/67.93) on Table 1 & Appendix Table C. Third, under the APgd [20] attack, [2] achieves 80.65/47.63 RA on Cifar10/Cifar100 dataset, while DISCO achieves 85.79/77.33 (Appendix Table E & Table 3). This shows that DISCO clearly outperforms [2] on two different attacks and datasets. Finally, like DISCO, [77] compares to defenses in RobustBench. For Cifar10 and a WRN28-10 classifier, [77] achieves 70.64/78.58 RA under $\epsilon _ { \infty } = 8 / 2 5 5$ and $\epsilon _ { 2 } = 0 . 5$ respectively, while DISCO achieves 85.56/88.47 (Table 1 & Table 2). On ImageNet, [77] achieves 40.93/44.39 RA with ResNet50/WRN50, while DISCO achieves 68.2/69.5 (Appendix Table D). In summary, DISCO outperforms all these approaches in the various settings they considered, frequently achieving large gains in RA. 

Dataset Size: Table 4 shows the SA and RA performance of DISCO when training pairs are sampled from a random subset of the ImageNet classes (100 and 500). Compared to the ImageNet SOTA [95] RA of 38.14% (See Appendix), DISCO outperforms the prior art by 21.7% (59.84 vs 38.14) when trained on about 0.5% of the ImageNet training data. 

Defense Transferability The transferability of the DISCO defense is investigated across attacks, classifiers and datasets. 

Transfer across Attacks. RobustBench evaluates the model on Autoattack, which includes the PGD attack used to train DISCO. Table 6 summarizes the transfer performance of DISCO, trained with PGD attacks, when subject to ten different $L _ { \infty }$ attacks at inference. This is compared to the transfer peformance of the two top Cifar100 baselines on RobustBench. DISCO outperforms these baselines with an average RA gain greater than 24.49%. When compared to the baseline that uses the same classifier (WRN28-10), this gain increases to 29.5%. Fig. 7 visualizes the gains of DISCO (red bar) on Cifar10 and ImageNet. Among 3 datasets and 10 attacks, DISCO outperforms the baselines on 24 results. The average gains are largest on Cifar100 and ImageNet, where the RA of the prior approaches is lower. Note that the defense is more challenging on ImageNet, due to the higher dimensionality of its images [99]. The full table can be found in the supplemental. 

We next evaluate the transfer ability of DISCO trained with the $L _ { \infty }$ PGD attacks to four $L _ { 2 }$ norm inference attacks: FGSM [33], BIM [60], CW [12] and DeepFool [75]. Table 5 compares the defense transferability of DISCO to both adversarially trained (top block) and transformation baselines (lower block). DISCO generalizes well to $L _ { 2 }$ attacks. It can defend more attacks than adversarially trained baselines (top block) and is more robust than the prior SOTA transformation based defenses. 

Beyond different test attacks $A _ { t s t }$ on a PGD-trained DISCO, we also evaluated the effect of changing the training attack $A _ { t r n }$ used to generate the adversarial-clean pairs on which DISCO is trained. In rows 3-5 of Table 7, PGD [69], BIM [60] and FGSM [33] are used to generate training pairs, while Autoattack is used as testing attack. BIM and PGD have comparable results, which are stronger than those of FGSM. Nevertheless all methods outperform the SOTA RobustBench defense [88] for Autoattack on Cifar10, shown in the first row. These results suggests that DISCO is robust to many combinations of training and inference attacks. 

<table><tr><td>MethodClassifier</td><td>Gowal [34]WRN70-16</td><td>Rebuffi [88]WRN28-10</td><td>DISCOWRN28-10</td></tr><tr><td>FGSM [33]</td><td>44.53</td><td>38.57</td><td>50.4</td></tr><tr><td>PGD [69]</td><td>40.46</td><td>36.09</td><td>74.51</td></tr><tr><td>BIM [60]</td><td>40.38</td><td>36.03</td><td>72.25</td></tr><tr><td>RFGSM [112]</td><td>40.42</td><td>35.99</td><td>72.1</td></tr><tr><td>EotPgd [67]</td><td>41.07</td><td>36.45</td><td>74.8</td></tr><tr><td>TPgd [134]</td><td>57.52</td><td>52.01</td><td>74.06</td></tr><tr><td>FFgsm [119]</td><td>47.61</td><td>41.47</td><td>64.29</td></tr><tr><td>MiFgsm [24]</td><td>42.37</td><td>37.31</td><td>44.14</td></tr><tr><td>APgd [20]</td><td>39.99</td><td>35.64</td><td>77.33</td></tr><tr><td>Jitter [97]</td><td>38.38</td><td>33.04</td><td>73.75</td></tr><tr><td>Avg.</td><td>43.27</td><td>38.26</td><td>67.76</td></tr></table>

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/38b0b785c2a38c7eed763a53c8818534114f1ee06eb534ea4917a862a3483e7b.jpg)



(a)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/37b68deb43de838b26fcd28aaa8822cd559ee4e017c3a5da06ad975f031d8589.jpg)



(b)



Table 6: Defense transfer across ten $L _ { \infty }$ Figure 7: Defense transfer across $L _ { \infty }$ attacks on (a) Cifar10 attacks $( \epsilon _ { \infty } = 8 / 2 5 5 )$ on Cifar100. and (b) ImageNet. (Blue, Green) Baselines, (Red) DISCO.



Table 7: Defense transfer of DISCO across training attacks, classifiers, and datasets. In all cases the inference setting is: Cifar10 dataset with Autoattack. For comparison, the RobustBench SOTA [88] for no transfer is also shown.


<table><tr><td rowspan="2"></td><td colspan="3">Transfer</td><td colspan="3">Training</td><td colspan="4">Testing</td></tr><tr><td>Classifier</td><td>Attack</td><td>Dataset</td><td>Attack</td><td>Classifier</td><td>Dataset</td><td>Classifier</td><td>SA</td><td>RA</td><td>Avg.</td></tr><tr><td>[88]</td><td></td><td></td><td></td><td>Autoattack</td><td>WRN70-16</td><td>Cifar10</td><td>WRN70-16</td><td>92.23</td><td>66.58</td><td>79.41</td></tr><tr><td rowspan="7">DISCO</td><td rowspan="2">✓</td><td></td><td></td><td>PGD</td><td>Res18</td><td>Cifar10</td><td>Res18</td><td>89.57</td><td>76.03</td><td>82.8</td></tr><tr><td></td><td></td><td>PGD</td><td>Res18</td><td>Cifar10</td><td>VGG16</td><td>89.12</td><td>86.27</td><td>87.7</td></tr><tr><td>✓</td><td></td><td></td><td>PGD</td><td>Res18</td><td>Cifar10</td><td>WRN28</td><td>89.26</td><td>85.56</td><td>87.41</td></tr><tr><td>✓</td><td>✓</td><td></td><td>BIM</td><td>Res18</td><td>Cifar10</td><td>WRN28</td><td>91.96</td><td>84.92</td><td>88.44</td></tr><tr><td>✓</td><td>✓</td><td></td><td>FGSM</td><td>Res18</td><td>Cifar10</td><td>WRN28</td><td>84.07</td><td>77.13</td><td>80.6</td></tr><tr><td>✓</td><td>✓</td><td>✓</td><td>FGSM</td><td>Res18</td><td>Cifar100</td><td>WRN28</td><td>84.23</td><td>86.16</td><td>85.2</td></tr><tr><td>✓</td><td>✓</td><td>✓</td><td>FGSM</td><td>Res18</td><td>ImageNet</td><td>WRN28</td><td>88.91</td><td>74.3</td><td>81.61</td></tr></table>

Transfer across Classifiers. The first section of Table 7 shows the results when the testing classifier is different from the training classifier. While the ResNet18 is always used to curate the training pairs of DISCO, the testing classifier varies between ResNet18, WideResNet28 and VGG16. The small impact of the classifier used for inference on the overall RA shows that DISCO is classifier agnostic and can be applied to multiple testing classifiers once it is trained. 

Transfer across Datasets. The evidence that adversarial attacks push images away from the natural image manifold [135, 64, 107, 27, 47, 66] and that attacks can be transferred across classifiers [22, 117, 121, 45, 116], suggest that it may be possible to transfer defenses across datasets. This, however, has not been studied in detail in the literature, partly because adversarially trained baselines entangle the defense and the classifier training. This is unlike DISCO and other transformation based baselines, which can be transferred across datasets. The bottom section of Table 7 shows the test performance on Cifar10 of DISCO trained on Cifar100 and ImageNet. Since Cifar100 images are more similar to those of Cifar10 than ImageNet ones, the Cifar100 trained DISCO transfers better than that trained on ImageNet. However, even the RA of the latter is 7.72% higher than the best RA reported on RobustBench [88]. Note that the DISCO trained on Cifar100 and ImageNet never see images from Cifar10 and the transfer is feasible because no limitation is imposed on the output size of DISCO. 

## 4.2 Adaptive Adversary

The adaptive adversary assumes both the classifier and defense strategy are exposed to the attacker. As noted by [5, 107, 111], this setting is more challenging, especially for transformation based defenses. We adopt the BPDA [5] attack, which is known as an effective attack for transformation based defenses, such as DISCO. Fig. 8 compares the RA of DISCO trained with PGD attack to the results published for other methods in [107]. For fair comparison, DISCO is combined with a VGG16 classifier. The figure confirms that both prior transformation defenses and a single stage DISCO $( K = 1 )$ are vulnerable to an adaptive adversary. However, without training against BPDA, DISCO is 46.76% better than prior methods. More importantly, this gain increases substantially with K, saturating at RA of 57.77% for K = 5 stages, which significantly outperforms the SOTA by 57.35%. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/18955d426b5e5f3a6d33104cd7d494465f3c602df1356d1dbb9114da97573116.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/5a80b8bb3c26480d72ebbd47048c817db868d3e7fa93154480e806f79562da28.jpg)



Figure 8: BPDA attack on Ci- Figure 9: BPDA attack with cas- Figure 10: Attack and defense far10 under the adaptive setting. cade DISCO on Cifar10. times vs DISCO cascade length.


## 4.3 Cascade DISCO

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/173424cc-0bf8-4beb-b1ad-2b959fdfc8c4/33b5828597ee3acdd6f656b144257a35bc9d1be6381a1dc13da2c6504af6e39e.jpg)


So far, we have considered the setting where the structure of the cascade DISCO is known to the attacker. DISCO supports a more sophisticated and practical setting, where the number K of DISCO stages used by the defense is randomized on a per-image basis. In this case, even if the use of DISCO is exposed to the attacker, there is still uncertainty about how many stages to use in the attack. We investigated the consequences of this uncertainty by measuring the defense performance when different values of K are use for attack and defense, denoted as $K _ { a d v }$ and $K _ { d e f }$ , respectively. The oblivious setting has $K _ { a d v } = 0$ and $K _ { d e f } \ge 1$ , while $K _ { a d v } = K _ { d e f }$ in the adaptive setting. We now consider the case where $K _ { a d v } \neq K _ { d e f }$ . Fig. 9 investigates the effectiveness of cascade DISCO trained with PGD attack when faced with the BPDA [5] attack in this setting, where $\mathrm { R A } ( K _ { a d v } , K _ { d e f } )$ is the RA when $K _ { a d v }$ and $K _ { d e f }$ are used, and $K _ { a d v } \in \{ i \} _ { i = 0 } ^ { 5 } , K _ { d e f } \in \{ i \} _ { i = 1 } ^ { 3 }$ . Under the setting of $K _ { a d v } \neq K _ { d e f }$ , the RA is higher than that of the adaptive setting. Take $K _ { a d v } = 2$ for example. Both $\mathrm { R A } ( 2 , 1 ) { = } 5 5 . \dot { 3 }$ and RA(2,3)=59.8 outperform RA(2,2)=52. In addition, Fig. 10 compares the time to generate a single adversarial example on Cifar10 and defend against it using DISCO. Clearly, the computational resources needed to generate an attack are significantly higher than those of the defense and the ratio of attack-to-defense cost raises with K. Both this and the good defense performance for mismatched Ks give the defender a strong advantage. It appears that the defense is more vulnerable when the attacker knows K (adaptive setting) and even there, as seen in the previous section, the defense can obtain the upper hand by casacading several DISCO stages. 

## 5 Discussion, Societal Impact and Limitations

In this work, we have proposed the use of local implicit functions for adversarial defense. Given an input adversarial image and a query location, the DISCO model is proposed to project the RGB value of each image pixel into the image manifold, conditional on deep features centered in the pixel neighborhood. By training this projection with adversarial and clean images, DISCO learns to remove the adversarial perturbation. Experiments demonstrate DISCO’s computational efficiency, its outstanding defense performance and transfer ability across attacks, datasets and classifiers. The cascaded version of DISCO further strengthens the defense with minor additional cost. 

Limitations: While DISCO shows superior performance on the attacks studied in this work (mainly norm-bounded attacks), it remains to be tested whether it is robust to other type of attacks [106, 11, 42, 40, 61], such as one pixel attack [106], patch attacks [11, 42] or functional adversarial attack [61]. In addition, more evaluation configurations across attacks, datasets and classifiers will be investigated in the future. 

Societal Impact: We hope the idea of using local implicit functions can inspire better defenses and prevent the nefarious effects of deep learning attacks. Obviously, better defenses can also be leveraged by bad actors to improve resistance to the efforts of law enforcement, for example. 

## 6 Acknowledgments

This work was partially funded by NSF awards IIS1924937 and IIS-2041009, a gift from Amazon, a gift from Qualcomm, and NVIDIA GPU donations. We also acknowledge and thank the use of the Nautilus platform for some of the experiments discussed above. 

## References



[1] Naveed Akhtar, Ajmal Mian, Navid Kardan, and Mubarak Shah. Advances in adversarial attacks and defenses in computer vision: A survey. IEEE Access, 9:155161–155196, 2021. 





[2] Motasem Alfarra, Juan C. Perez, Ali Thabet, Adel Bibi, Philip H.S. Torr, and Bernard Ghanem. Combating adversaries with anti-adversaries. Proceedings ofthe AAAI Conference on Artificial Intelligence, 36(6):5992–6000, Jun. 2022. 





[3] Maksym Andriushchenko, Francesco Croce, Nicolas Flammarion, and Matthias Hein. Square attack: a query-efficient black-box adversarial attack via random search. 2020. 





[4] Ali ArjomandBigdeli, Maryam Amirmazlaghani, and Mohammad Khalooei. Defense against adversarial attacks using dragan. In 2020 6th Iranian Conference on Signal Processing and Intelligent Systems (ICSPIS), pages 1–5, 2020. 





[5] Anish Athalye, Nicholas Carlini, and David A. Wagner. Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples. In ICML, pages 274–283, 2018. 





[6] Yang Bai, Yan Feng, Yisen Wang, Tao Dai, Shutao Xia, and Yong Jiang. Hilbert-based generative defense for adversarial examples. 2019 IEEE/CVF International Conference on Computer Vision (ICCV), pages 4783–4792, 2019. 





[7] H. B. Barlow. The exploitation of regularities in the environment by the brain. The Behavioral and brain sciences, 24 4:602–7; discussion 652–71, 2001. 





[8] Anthony J. Bell and Terrence J. Sejnowski. The “independent components” of natural scenes are edge filters. Vision Research, 37(23):3327–3338, 1997. 





[9] Andrew Brock, Jeff Donahue, and Karen Simonyan. Large scale GAN training for high fidelity natural image synthesis. In International Conference on Learning Representations, 2019. 





[10] Andrew Brock, Jeff Donahue, and Karen Simonyan. Large scale gan training for high fidelity natural image synthesis. ArXiv, abs/1809.11096, 2019. 





[11] Tom B. Brown, Dandelion Mané, Aurko Roy, Martín Abadi, and Justin Gilmer. Adversarial patch. ArXiv, abs/1712.09665, 2017. 





[12] Nicholas Carlini and David A. Wagner. Towards evaluating the robustness of neural networks. 2017 IEEE Symposium on Security and Privacy (SP), pages 39–57, 2017. 





[13] Anirban Chakraborty, Manaar Alam, Vishal Dey, Anupam Chattopadhyay, and Debdeep Mukhopadhyay. Adversarial attacks and defences: A survey. ArXiv, abs/1810.00069, 2018. 





[14] Yinbo Chen, Sifei Liu, and Xiaolong Wang. Learning continuous image representation with local implicit image function. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 8628–8638, 2021. 





[15] Zhiqin Chen and Hao Zhang. Learning implicit fields for generative shape modeling. 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 5932– 5941, 2019. 





[16] F. Croce and M. Hein. Minimally distorted adversarial examples with a fast adaptive boundary attack. In ICML, 2020. 





[17] Francesco Croce, Maksym Andriushchenko, Vikash Sehwag, Edoardo Debenedetti, Nicolas Flammarion, Mung Chiang, Prateek Mittal, and Matthias Hein. RobustBench: a standardized adversarial robustness benchmark. In Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track, 2021. 





[18] Francesco Croce, Sven Gowal, Thomas Brunner, Evan Shelhamer, Matthias Hein, and Taylan Cemgil. Evaluating the adversarial robustness of adaptive test-time defenses. In Kamalika Chaudhuri, Stefanie Jegelka, Le Song, Csaba Szepesvari, Gang Niu, and Sivan Sabato, editors, Proceedings of the 39th International Conference on Machine Learning, volume 162 of Proceedings ofMachine Learning Research, pages 4421–4435. PMLR, 17–23 Jul 2022. 





[19] Francesco Croce and Matthias Hein. Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks. In ICML, 2020. 





[20] Francesco Croce and Matthias Hein. Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks. In ICML, 2020. 





[21] Nilaksh Das, Madhuri Shanbhogue, Shang-Tse Chen, Fred Hohman, Li Chen, Michael E. Kounavis, and Duen Horng Chau. Keeping the bad guys out: Protecting and vaccinating deep learning with jpeg compression. ArXiv, abs/1705.02900, 2017. 





[22] Ambra Demontis, Marco Melis, Maura Pintor, Matthew Jagielski, Battista Biggio, Alina Oprea, Cristina Nita-Rotaru, and Fabio Roli. Why do adversarial attacks transfer? explaining transferability of evasion and poisoning attacks. In USENIX Security Symposium, 2019. 





[23] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. Imagenet: A largescale hierarchical image database. In 2009 IEEE conference on computer vision and pattern recognition, pages 248–255. Ieee, 2009. 





[24] Yinpeng Dong, Fangzhou Liao, Tianyu Pang, Hang Su, Jun Zhu, Xiaolin Hu, and Jianguo Li. Boosting adversarial attacks with momentum. 2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 9185–9193, 2018. 





[25] Yinpeng Dong, Tianyu Pang, Hang Su, and Jun Zhu. Evading defenses to transferable adversarial examples by translation-invariant attacks. In Proceedings ofthe IEEE Computer Society Conference on Computer Vision and Pattern Recognition, 2019. 





[26] Emilien Dupont, Adam Golinski, Milad Alizadeh, Yee Whye Teh, and Arnaud Doucet. COIN: COmpression with implicit neural representations. In Neural Compression: From Information Theory to Applications – Workshop @ ICLR 2021, 2021. 





[27] Gintare Karolina Dziugaite, Zoubin Ghahramani, and Daniel M. Roy. A study of the effect of jpg compression on adversarial images. ArXiv, abs/1608.00853, 2016. 





[28] Logan Engstrom, Andrew Ilyas, Hadi Salman, Shibani Santurkar, and Dimitris Tsipras. Robustness (python library), 2019. 





[29] David J. Field. Relations between the statistics of natural images and the response properties of cortical cells. Journal ofthe Optical Society ofAmerica. A, Optics and image science, 4 12:2379–94, 1987. 





[30] David J. Field. What is the goal of sensory coding? Neural Computation, 6:559–601, 1994. 





[31] Kyle Genova, Forrester Cole, Avneesh Sud, Aaron Sarna, and Thomas A. Funkhouser. Local deep implicit functions for 3d shape. 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 4856–4865, 2020. 





[32] Justin Gilmer, Luke Metz, Fartash Faghri, Sam Schoenholz, Maithra Raghu, Martin Wattenberg, and Ian Goodfellow. Adversarial spheres, 2018 





[33] Ian Goodfellow, Jonathon Shlens, and Christian Szegedy. Explaining and harnessing adversarial examples. In International Conference on Learning Representations, 2015. 





[34] Sven Gowal, Chongli Qin, Jonathan Uesato, Timothy Mann, and Pushmeet Kohli. Uncovering the limits of adversarial training against norm-bounded adversarial examples. arXiv preprint arXiv:2010.03593, 2020. 





[35] Sven Gowal, Sylvestre-Alvise Rebuffi, Olivia Wiles, Florian Stimberg, Dan Andrei Calian, and Timothy A Mann. Improving robustness using generated data. In M. Ranzato, A. Beygelzimer, Y. Dauphin, P.S. Liang, and J. Wortman Vaughan, editors, Advances in Neural Information Processing Systems, volume 34, pages 4218–4233. Curran Associates, Inc., 2021. 





[36] Daniel J. Graham and David J. Field. Statistical regularities of art images and natural scenes: spectra, sparseness and nonlinearities. Spatial vision, 21 1-2:149–64, 2007. 





[37] Chuan Guo, Mayank Rana, Moustapha Cisse, and Laurens van der Maaten. Countering adversarial images using input transformations. In International Conference on Learning Representations, 2018. 





[38] Yudong Guo, Keyu Chen, Sen Liang, Yongjin Liu, Hujun Bao, and Juyong Zhang. Ad-nerf: Audio driven neural radiance fields for talking head synthesis. In IEEE/CVF International Conference on Computer Vision (ICCV), 2021. 





[39] Kaiming He, X. Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 770–778, 2016. 





[40] Chih-Hui Ho, Brandon Leung, Erik Sandström, Yen Chang, and Nuno Vasconcelos. Catastrophic child’s play: Easy to perform, hard to defend adversarial attacks. 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 9221–9229, 2019. 





[41] Jie Hu, Li Shen, and Gang Sun. Squeeze-and-excitation networks. In 2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 7132–7141, 2018. 





[42] Yu-Chih-Tuan Hu, Bo-Han Kung, Daniel Stanley Tan, Jun-Cheng Chen, Kai-Lung Hua, and Wen-Huang Cheng. Naturalistic physical adversarial patch for object detectors. In Proceedings ofthe IEEE/CVF International Conference on Computer Vision (ICCV), 2021. 





[43] Hanxun Huang, Yisen Wang, Sarah Monazam Erfani, Quanquan Gu, James Bailey, and Xingjun Ma. Exploring architectural ingredients of adversarially robust deep neural networks. In NeurIPS, 2021. 





[44] Jinggang Huang and D. Mumford. Statistics of natural images and models. In Proceedings. 1999 IEEE Computer Society Conference on Computer Vision and Pattern Recognition (Cat. No PR00149), volume 1, pages 541–547 Vol. 1, 1999. 





[45] Yi Huang and Adams Wai-Kin Kong. Transferable adversarial attack based on integrated gradients. In International Conference on Learning Representations, 2022. 





[46] Zhichao Huang and Tong Zhang. Black-box adversarial attack with transferable model-based embedding. In International Conference on Learning Representations, 2020. 





[47] Susmit Jha, Uyeong Jang, Somesh Jha, and Brian Jalaian. Detecting adversarial examples using data manifolds. In MILCOM 2018 - 2018 IEEE Military Communications Conference (MILCOM), pages 547–552, 2018. 





[48] Xiaojun Jia, Xingxing Wei, Xiaochun Cao, and Hassan Foroosh. Comdefend: An efficient image compression model to defend adversarial examples. 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 6077–6085, 2019. 





[49] Chiyu Max Jiang, Avneesh Sud, Ameesh Makadia, Jingwei Huang, Matthias Nießner, and Thomas A. Funkhouser. Local implicit grid representations for 3d scenes. 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 6000–6009, 2020. 





[50] QIYU KANG, Yang Song, Qinxu Ding, and Wee Peng Tay. Stable neural ODE with lyapunovstable equilibrium points for defending against adversarial attacks. In A. Beygelzimer, Y. Dauphin, P. Liang, and J. Wortman Vaughan, editors, Advances in Neural Information Processing Systems, 2021. 





[51] Tero Karras, Miika Aittala, Samuli Laine, Erik Harkonen, Janne Hellsten, Jaakko Lehtinen, and Timo Aila. Alias-free generative adversarial networks. In NeurIPS, 2021. 





[52] Tero Karras, Samuli Laine, and Timo Aila. A style-based generator architecture for generative adversarial networks. 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 4396–4405, 2019. 





[53] Tero Karras, Samuli Laine, Miika Aittala, Janne Hellsten, Jaakko Lehtinen, and Timo Aila. Analyzing and improving the image quality of stylegan. 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 8107–8116, 2020. 





[54] Marc Khoury and Dylan Hadfield-Menell. On the geometry of adversarial examples. ArXiv, abs/1811.00525, 2018. 





[55] A. Kohli, V. Sitzmann, and G. Wetzstein. Semantic Implicit Neural Scene Representations with Semi-supervised Training. In International Conference on 3D Vision (3DV), 2020. 





[56] Alexander Kolesnikov and Christoph H. Lampert. Pixelcnn models with auxiliary variables for natural image modeling. In Proceedings of the 34th International Conference on Machine Learning - Volume 70, ICML’17, page 1905–1914. JMLR.org, 2017. 





[57] Ivan Krasin, Tom Duerig, Neil Alldrin, Vittorio Ferrari, Sami Abu-El-Haija, Alina Kuznetsova, Hassan Rom, Jasper Uijlings, Stefan Popov, Andreas Veit, Serge Belongie, Victor Gomes, Abhinav Gupta, Chen Sun, Gal Chechik, David Cai, Zheyun Feng, Dhyanesh Narayanan, and Kevin Murphy. Openimages: A public dataset for large-scale multi-label and multi-class image classification. Dataset available from https://github.com/openimages, 2017. 





[58] Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton. Cifar-10 (canadian institute for advanced research). 





[59] Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton. Cifar-100 (canadian institute for advanced research). 





[60] Alexey Kurakin, Ian Goodfellow, and Samy Bengio. Adversarial examples in the physical world. ICLR Workshop, 2017. 





[61] Cassidy Laidlaw and Soheil Feizi. Functional adversarial attacks. In NeurIPS, 2019. 





[62] Hyeungill Lee, Sungyeob Han, and Jungwoo Lee. Generative adversarial trainer: Defense to adversarial perturbations with gan. ArXiv, abs/1705.03387, 2017. 





[63] Brandon Leung, Chih-Hui Ho, and Nuno Vasconcelos. Black-box test-time shape refinement for single view 3d reconstruction. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 4080–4090, 2022. 





[64] Dongze Li, Wei Wang, Hongxing Fan, and Jing Dong. Exploring adversarial fake images on face manifold. 2021 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 5785–5794, 2021. 





[65] Bee Lim, Sanghyun Son, Heewon Kim, Seungjun Nah, and Kyoung Mu Lee. Enhanced deep residual networks for single image super-resolution. In The IEEE Conference on Computer Vision and Pattern Recognition (CVPR) Workshops, July 2017. 





[66] Wei-An Lin, Chun Pong Lau, Alexander Levine, Rama Chellappa, and Soheil Feizi. Dual mani fold adversarial robustness: Defense against lp and non-lp adversarial attacks. In H. Larochelle, M. Ranzato, R. Hadsell, M.F. Balcan, and H. Lin, editors, Advances in Neural Information Processing Systems, volume 33, pages 3487–3498. Curran Associates, Inc., 2020. 





[67] Xuanqing Liu, Yao Li, Chongruo Wu, and Cho-Jui Hsieh. Adv-BNN: Improved adversarial defense through robust bayesian neural network. In International Conference on Learning Representations, 2019. 





[68] Zihao Liu, Qi Liu, Tao Liu, Yanzhi Wang, and Wujie Wen. Feature distillation: Dnn-oriented jpeg compression against adversarial examples. 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 860–868, 2019. 





[69] Aleksander Madry, Aleksandar Makelov, Ludwig Schmidt, Dimitris Tsipras, and Adrian Vladu. Towards deep learning models resistant to adversarial attacks. In International Conference on Learning Representations, 2018. 





[70] Aravindh Mahendran and Andrea Vedaldi. Understanding deep image representations by inverting them. 2015 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 5188–5196, 2015. 





[71] Chengzhi Mao, Mia Chiquier, Hao Wang, Junfeng Yang, and Carl Vondrick. Adversarial attacks are reversible with natural supervision. In 2021 IEEE/CVF International Conference on Computer Vision (ICCV), pages 641–651, 2021. 





[72] Dongyu Meng and Hao Chen. Magnet: A two-pronged defense against adversarial examples. In Proceedings of the 2017 ACM SIGSAC Conference on Computer and Communications Security, CCS ’17, page 135–147, New York, NY, USA, 2017. Association for Computing Machinery. 





[73] Lars M. Mescheder, Michael Oechsle, Michael Niemeyer, Sebastian Nowozin, and Andreas Geiger. Occupancy networks: Learning 3d reconstruction in function space. 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 4455–4465, 2019. 





[74] Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, and Ren Ng. Nerf: Representing scenes as neural radiance fields for view synthesis. In ECCV, 2020. 





[75] Seyed-Mohsen Moosavi-Dezfooli, Alhussein Fawzi, and Pascal Frossard. Deepfool: A simple and accurate method to fool deep neural networks. 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 2574–2582, 2016. 





[76] Anh M Nguyen, Jeff Clune, Yoshua Bengio, Alexey Dosovitskiy, and Jason Yosinski. Plug & play generative networks: Conditional iterative generation of images in latent space. 2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 3510–3520, 2017. 





[77] Weili Nie, Brandon Guo, Yujia Huang, Chaowei Xiao, Arash Vahdat, and Anima Anandkumar. Diffusion models for adversarial purification. In International Conference on Machine Learning (ICML), 2022. 





[78] Michael Niemeyer, Lars M. Mescheder, Michael Oechsle, and Andreas Geiger. Differentiable volumetric rendering: Learning implicit 3d representations without 3d supervision. 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 3501– 3512, 2020. 





[79] Bruno A. Olshausen and David J. Field. Emergence of simple-cell receptive field properties by learning a sparse code for natural images. Nature, 381:607–609, 1996. 





[80] Margarita Osadchy, Julio Hernandez-Castro, Stuart Gibson, Orr Dunkelman, and Daniel Pérez-Cabo. No bot expects the deepcaptcha! introducing immutable adversarial examples, with applications to captcha generation. IEEE Transactions on Information Forensics and Security, 12(11):2640–2653, 2017. 





[81] Mesut Ozdag. Adversarial attacks and defenses against deep neural networks: A survey. Procedia Computer Science, 140:152–161, 2018. Cyber Physical Systems and Deep Learning Chicago, Illinois November 5-7, 2018. 





[82] Tianyu Pang, Min Lin, Xiao Yang, Jun Zhu, and Shuicheng Yan. Robustness and accuracy could be reconcilable by (proper) definition, 2022. 





[83] Nicolas Papernot, Patrick McDaniel, Ian Goodfellow, Somesh Jha, Z. Berkay Celik, and Ananthram Swami. Practical black-box attacks against machine learning. In Proceedings of the 2017 ACM on Asia Conference on Computer and Communications Security, ASIA CCS ’17, page 506–519, New York, NY, USA, 2017. Association for Computing Machinery. 





[84] Jeong Joon Park, Peter R. Florence, Julian Straub, Richard A. Newcombe, and S. Lovegrove. Deepsdf: Learning continuous signed distance functions for shape representation. 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 165–174, 2019. 





[85] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, Alban Desmaison, Andreas Kopf, Edward Yang, Zachary DeVito, Martin Raison, Alykhan Tejani, Sasank Chilamkurthy, 





Benoit Steiner, Lu Fang, Junjie Bai, and Soumith Chintala. Pytorch: An imperative style, high-performance deep learning library. In H. Wallach, H. Larochelle, A. Beygelzimer, F. d'Alché-Buc, E. Fox, and R. Garnett, editors, Advances in Neural Information Processing Systems 32, pages 8024–8035. Curran Associates, Inc., 2019. 





[86] Aaditya Prakash, Nick Moran, Solomon Garber, Antonella DiLillo, and James A. Storer. Deflecting adversarial attacks with pixel deflection. 2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 8571–8580, 2018. 





[87] Rahul Rade and Seyed-Mohsen Moosavi-Dezfooli. Helper-based adversarial training: Reducing excessive margin to achieve a better accuracy vs. robustness trade-off. In ICML 2021 Workshop on Adversarial Machine Learning, 2021. 





[88] Sylvestre-Alvise Rebuffi, Sven Gowal, Dan Andrei Calian, Florian Stimberg, Olivia Wiles, and Timothy A. Mann. Fixing data augmentation to improve adversarial robustness. ArXiv, abs/2103.01946, 2021. 





[89] Kui Ren, Tianhang Zheng, Zhan Qin, and Xue Liu. Adversarial attacks and defenses in deep learning. Engineering, 6(3):346–360, 2020. 





[90] Luke E. Richards, André T. Nguyen, Ryan Capps, Steven Forsyth, Cynthia Matuszek, and Edward Raff. Adversarial transfer attacks with unknown data and class overlap. CoRR, abs/2109.11125, 2021. 





[91] Daniel L. Ruderman. The statistics of natural images. Network: Computation In Neural Systems, 5:517–548, 1994. 





[92] Andrei A Rusu, Dan Andrei Calian, Sven Gowal, and Raia Hadsell. Hindering adversarial attacks with implicit neural representations. In Kamalika Chaudhuri, Stefanie Jegelka, Le Song, Csaba Szepesvari, Gang Niu, and Sivan Sabato, editors, Proceedings ofthe 39th International Conference on Machine Learning, volume 162 of Proceedings ofMachine Learning Research, pages 18910–18934. PMLR, 17–23 Jul 2022. 





[93] Shunsuke Saito, Zeng Huang, Ryota Natsume, Shigeo Morishima, Angjoo Kanazawa, and Hao Li. Pifu: Pixel-aligned implicit function for high-resolution clothed human digitization. 2019 IEEE/CVF International Conference on Computer Vision (ICCV), pages 2304–2314, 2019. 





[94] Tim Salimans, Andrej Karpathy, Xi Chen, and Diederik P. Kingma. Pixelcnn++: Improving the pixelcnn with discretized logistic mixture likelihood and other modifications. ArXiv, abs/1701.05517, 2017. 





[95] Hadi Salman, Andrew Ilyas, Logan Engstrom, Ashish Kapoor, and Aleksander Madry. Do adversarially robust imagenet models transfer better? In H. Larochelle, M. Ranzato, R. Hadsell, M.F. Balcan, and H. Lin, editors, Advances in Neural Information Processing Systems, volume 33, pages 3533–3545. Curran Associates, Inc., 2020. 





[96] Pouya Samangouei, Maya Kabkab, and Rama Chellappa. Defense-GAN: Protecting classifiers against adversarial attacks using generative models. In International Conference on Learning Representations, 2018. 





[97] Leo Schwinn, René Raab, An Nguyen, Dario Zanca, and Bjoern M. Eskofier. Exploring robust misclassifications of neural networks to enhance adversarial attacks. 2021. 





[98] Vikash Sehwag, Saeed Mahloujifar, Tinashe Handina, Sihui Dai, Chong Xiang, Mung Chiang, and Prateek Mittal. Robust learning meets generative models: Can proxy distributions improve adversarial robustness? In International Conference on Learning Representations, 2022. 





[99] Ali Shafahi, W. Ronny Huang, Christoph Studer, Soheil Feizi, and Tom Goldstein. Are adversarial examples inevitable? In International Conference on Learning Representations, 2019. 





[100] Eero P. Simoncelli and Bruno A. Olshausen. Natural image statistics and neural representation. Annual review ofneuroscience, 24:1193–216, 2001. 





[101] Karen Simonyan and Andrew Zisserman. Very deep convolutional networks for large-scale image recognition. CoRR, abs/1409.1556, 2015. 





[102] Vincent Sitzmann, Julien N. P. Martel, Alexander W. Bergman, David B. Lindell, and Gordon Wetzstein. Implicit neural representations with periodic activation functions. ArXiv, abs/2006.09661, 2020. 





[103] Yang Song, Taesup Kim, Sebastian Nowozin, Stefano Ermon, and Nate Kushman. Pixeldefend: Leveraging generative models to understand and defend against adversarial examples. In International Conference on Learning Representations, 2018. 





[104] Kaustubh Sridhar, Oleg Sokolsky, Insup Lee, and James Weimer. Robust learning via persistency of excitation. ArXiv, abs/2106.02078, 2021. 





[105] A. Srivastava, A. B. Lee, Eero P. Simoncelli, and S.-C. Zhu. On advances in statistical modeling of natural images. Journal of Mathematical Imaging and Vision, 18:17–33, 2004. 





[106] Jiawei Su, Danilo Vasconcellos Vargas, and Kouichi Sakurai. One pixel attack for fooling deep neural networks. IEEE Transactions on Evolutionary Computation, 23:828–841, 2019. 





[107] Bo Sun, Nian hsuan Tsai, Fangchen Liu, Ronald Yu, and Hao Su. Adversarial defense by stratified convolutional sparse coding. 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 11439–11448, 2019. 





[108] Christian Szegedy, Vincent Vanhoucke, Sergey Ioffe, Jon Shlens, and Zbigniew Wojna. Rethinking the inception architecture for computer vision. In 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 2818–2826, 2016. 





[109] Mingxing Tan and Quoc V. Le. Efficientnet: Rethinking model scaling for convolutional neural networks. In ICML, 2019. 





[110] Antonio Torralba and Aude Oliva. Statistics of natural image categories. Network: Computation in Neural Systems, 14:391 – 412, 2003. 





[111] Florian Tramèr, Nicholas Carlini, Wieland Brendel, and Aleksander M ˛adry. On adaptive attacks to adversarial example defenses. NIPS’20, Red Hook, NY, USA, 2020. Curran Associates Inc. 





[112] Florian Tramèr, Alexey Kurakin, Nicolas Papernot, Ian Goodfellow, Dan Boneh, and Patrick McDaniel. Ensemble adversarial training: Attacks and defenses. In International Conference on Learning Representations, 2018. 





[113] Aäron van den Oord, Nal Kalchbrenner, and Koray Kavukcuoglu. Pixel recurrent neural networks. ArXiv, abs/1601.06759, 2016. 





[114] Manuela Vasconcelos and Nuno Vasconcelos. Natural image statistics and low-complexity feature selection. IEEE Transactions on Pattern Analysis and Machine Intelligence, 31(2):228– 244, 2009. 





[115] Pei Wang, Yijun Li, Krishna Kumar Singh, Jingwan Lu, and Nuno Vasconcelos. Imagine: Image synthesis by image-guided model inversion. 2021 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 3680–3689, 2021. 





[116] Xiaosen Wang and Kun He. Enhancing the transferability of adversarial attacks through variance tuning. In Proceedings ofthe IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 1924–1933, June 2021. 





[117] Xiaosen Wang, Xu He, Jingdong Wang, and Kun He. Admix: Enhancing the transferability of adversarial attacks. 2021 IEEE/CVF International Conference on Computer Vision (ICCV), pages 16138–16147, 2021. 





[118] Eric Wong, Leslie Rice, and J. Zico Kolter. Fast is better than free: Revisiting adversarial training. In International Conference on Learning Representations, 2020. 





[119] Eric Wong, Leslie Rice, and J. Zico Kolter. Fast is better than free: Revisiting adversarial training. In International Conference on Learning Representations, 2020. 





[120] Boxi Wu, Jinghui Chen, Deng Cai, Xiaofei He, and Quanquan Gu. Do wider neural networks really help adversarial robustness? In A. Beygelzimer, Y. Dauphin, P. Liang, and J. Wortman Vaughan, editors, Advances in Neural Information Processing Systems, 2021. 





[121] Dongxian Wu, Yisen Wang, Shu-Tao Xia, James Bailey, and Xingjun Ma. Skip connections matter: On the transferability of adversarial examples generated with resnets. In International Conference on Learning Representations, 2020. 





[122] Dongxian Wu, Shu-Tao Xia, and Yisen Wang. Adversarial weight perturbation helps robust generalization. In NeurIPS, 2020. 





[123] Ziyi Wu, Yueqi Duan, He Wang, Qingnan Fan, and Leonidas J. Guibas. If-defense: 3d adversarial point cloud defense via implicit function based restoration. ArXiv, abs/2010.05272, 2020. 





[124] Cihang Xie, Jianyu Wang, Zhishuai Zhang, Zhou Ren, and Alan Yuille. Mitigating adversarial effects through randomization. In International Conference on Learning Representations, 2018. 





[125] Cihang Xie, Zhishuai Zhang, Yuyin Zhou, Song Bai, Jianyu Wang, Zhou Ren, and Alan Yuille. Improving transferability of adversarial examples with input diversity. In Computer Vision and Pattern Recognition. IEEE, 2019. 





[126] Qiangeng Xu, Weiyue Wang, Duygu Ceylan, Radomir Mech, and Ulrich Neumann. Disn: Deep implicit surface network for high-quality single-view 3d reconstruction. In H. Wallach, H. Larochelle, A. Beygelzimer, F. d'Alché-Buc, E. Fox, and R. Garnett, editors, Advances in Neural Information Processing Systems 32, pages 492–502. Curran Associates, Inc., 2019. 





[127] Weilin Xu, David Evans, and Yanjun Qi. Feature squeezing: Detecting adversarial examples in deep neural networks. ArXiv, abs/1704.01155, 2018. 





[128] Hongxu Yin, Pavlo Molchanov, Zhizhong Li, José Manuel Álvarez, Arun Mallya, Derek Hoiem, Niraj Kumar Jha, and Jan Kautz. Dreaming to distill: Data-free knowledge transfer via deepinversion. 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 8712–8721, 2020. 





[129] Xuwang Yin, Soheil Kolouri, and Gustavo K Rohde. Gat: Generative adversarial training for adversarial example detection and robust classification. In International Conference on Learning Representations, 2020. 





[130] Jongmin Yoon, Sung Ju Hwang, and Juho Lee. Adversarial purification with score-based generative models. In ICML, 2021. 





[131] Sihyun Yu, Jihoon Tack, Sangwoo Mo, Hyunsu Kim, Junho Kim, Jung-Woo Ha, and Jinwoo Shin. Generating videos with dynamics-aware implicit generative adversarial networks. In International Conference on Learning Representations, 2022. 





[132] Jianhe Yuan and Zhihai He. Ensemble generative cleaning with feedback loops for defending adversarial attacks. 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 578–587, 2020. 





[133] Sergey Zagoruyko and Nikos Komodakis. Wide residual networks. In Edwin R. Hancock Richard C. Wilson and William A. P. Smith, editors, Proceedings ofthe British Machine Vision Conference (BMVC), pages 87.1–87.12. BMVA Press, September 2016. 





[134] Hongyang Zhang, Yaodong Yu, Jiantao Jiao, Eric P. Xing, Laurent El Ghaoui, and Michael I. Jordan. Theoretically principled trade-off between robustness and accuracy. In International Conference on Machine Learning, 2019. 





[135] Jianli Zhou, Chao Liang, and Jun Chen. Manifold projection for adversarial defense on face recognition. In Computer Vision – ECCV 2020: 16th European Conference, Glasgow, UK, August 23–28, 2020, Proceedings, Part XXX, page 288–305, Berlin, Heidelberg, 2020. Springer-Verlag. 





[136] Jan Zuiderveld, Marco Federici, and Erik J Bekkers. Towards lightweight controllable audio synthesis with conditional implicit neural representations. In NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications, 2021. 



## Checklist

1. For all authors... 

(a) Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope? [Yes] 

(b) Did you describe the limitations of your work? [Yes] 

(c) Did you discuss any potential negative societal impacts of your work? [Yes] 

(d) Have you read the ethics review guidelines and ensured that your paper conforms to them? [Yes] 

2. If you are including theoretical results... 

(a) Did you state the full set of assumptions of all theoretical results? [N/A] 

(b) Did you include complete proofs of all theoretical results? [N/A] 

3. If you ran experiments... 

(a) Did you include the code, data, and instructions needed to reproduce the main experimental results (either in the supplemental material or as a URL)? [Yes] The code will be released upon acceptance. 

(b) Did you specify all the training details (e.g., data splits, hyperparameters, how they were chosen)? [Yes] 

(c) Did you report error bars (e.g., with respect to the random seed after running experiments multiple times)? [Yes] 

(d) Did you include the total amount of compute and the type of resources used (e.g., type of GPUs, internal cluster, or cloud provider)? [Yes] 

4. If you are using existing assets (e.g., code, data, models) or curating/releasing new assets... 

(a) If your work uses existing assets, did you cite the creators? [Yes] 

(b) Did you mention the license of the assets? [N/A] 

(c) Did you include any new assets either in the supplemental material or as a URL? [N/A] 

(d) Did you discuss whether and how consent was obtained from people whose data you’re using/curating? [N/A] 

(e) Did you discuss whether the data you are using/curating contains personally identifiable information or offensive content? [N/A] 

5. If you used crowdsourcing or conducted research with human subjects... 

(a) Did you include the full text of instructions given to participants and screenshots, if applicable? [N/A] 

(b) Did you describe any potential participant risks, with links to Institutional Review Board (IRB) approvals, if applicable? [N/A] 

(c) Did you include the estimated hourly wage paid to participants and the total amount spent on participant compensation? [N/A] 