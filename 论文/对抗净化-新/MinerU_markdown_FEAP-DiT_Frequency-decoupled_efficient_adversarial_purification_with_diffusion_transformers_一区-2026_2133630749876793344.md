# FEAP-DiT: Fre<sub>q</sub>uenc<sub>y</sub>-decou<sub>p</sub>led eficient adversarial <sub>p</sub>urification with difusion transformers

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/6e4252e88a57a033c55c61ced134f48122fdb055d31dfad0848723becb7010cb.jpg)


Zihao Lu <sub>,</sub> Hao Sun<sup>∗</sup><sub>,</sub> Lin Lei<sub>,</sub> Yuli Sun <sub>,</sub> Gan<sub>gy</sub>ao Kuan<sub>g</sub> 

College of Electronic Science and Technology, National University of Defense Technology, Changsha, 410073, Chin 

## a r t i c l e i n f o

Keywords: Adversarial <sub>p</sub>urification Difusion transformer (DiT) <sup>F</sup>requency <sup>d</sup>ecoup<sup>li</sup>ng Eficient inference Control-aware refinement Robust ima<sub>g</sub>e classification 

## a b s t r a c t

Adversarial <sub>p</sub>urification with difusion models has emer<sub>g</sub>ed as a <sub>p</sub>romisin<sub>g</sub> defense strate<sub>gy</sub>. While existin<sub>g</sub> fre uenc -based a roaches better reserve lobal semantics<sub>,</sub> the overlook the distinct tem oral d namics of low- and hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents durin<sub>g</sub> the reverse <sub>p</sub>rocess and lack ada<sub>p</sub>tive correction mechanisms. Meanwhile, Difusion Transformers (DiTs) ofer stron<sub>g</sub>er multi-condition ali<sub>g</sub>nment and superior scalabilit<sub>y</sub>, but remain underex<sub>p</sub>lored for adversarial <sub>p</sub>urification<sub>, p</sub>rimaril<sub>y</sub> due to <sub>p</sub>rohibitive inference cost. Motivated b<sub>y</sub> these challen<sub>g</sub>es<sub>,</sub> we <sub>p</sub>ro<sub>p</sub>ose FEAP-DiT<sub>,</sub> a fre<sub>q</sub>uenc<sub>y</sub>-decou<sub>p</sub>led eficient adversarial <sub>p</sub>urification framework built u<sub>p</sub>on DiTs. FEAP-DiT desi<sub>g</sub>ns com<sub>p</sub>lementar<sub>y p</sub>rocessin<sub>g</sub> schemes for low- and hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> features and unifies them throu h fre uenc -aware decou lin and fusion. S ecificall low-fre uenc features are s arsel u dated and lar el reused with mild selective correction to reserve lobal semantics. Hi h-fre uenc features<sub>,</sub> where adversarial <sub>p</sub>erturbations concentrate<sub>,</sub> are u<sub>p</sub>dated more fre<sub>q</sub>uentl<sub>y</sub> to su<sub>pp</sub>ress <sub>p</sub>erturbations and a<sub>pp</sub>roximated at intermediate ste s via a Hermite-based se uential redictor due to their short-term tem oral continuit . To further miti ate rediction deviations in hi h-fre uenc com onents<sub>,</sub> FEAP-DiT introduces an eficient controlaware refinement mechanism that fuses structural constraints into the DiT backbone. Control blocks are inserted onl at selective la ers<sub>,</sub> and control com utation is restricted to hi h-ener tokens over informative re ions. Extensive ex<sub>p</sub>eriments on CIFAR-10 and Ima<sub>g</sub>eNet-1K demonstrate the efectiveness of FEAP-DiT<sub>,</sub> achievin<sub>g</sub> the lar est avera e ains of 2.43% on CIFAR-10 and 3.40% on Ima eNet-1K under white-box attacks. Moreover FEAP-DiT reduces inference latenc<sub>y</sub> com<sub>p</sub>ared with existin<sub>g</sub> multi-ste<sub>p</sub> difusion-based adversarial <sub>p</sub>urification baselines while achievin a 15.61% reduction in com utational com lexit relative to the re resentative DiT architecture PixArt-�. 

## 1. Introduction

Dee neural networks (DNNs) have markedl advanced com uter vision<sub>,</sub> achievin<sub>g</sub> state-of-the-art <sub>p</sub>erformance across diverse tasks. Des<sub>p</sub>ite their im<sub>p</sub>ressive <sub>p</sub>erformance<sub>,</sub> the o<sub>p</sub>erational inte<sub>g</sub>rit<sub>y</sub> of these models remains vulnerable to adversarial attacks [1]. Throu h the injection of elaboratel desi ned erturbations, adversaries can reliabl induce hi<sub>g</sub>h-confidence erroneous <sub>p</sub>redictions. Althou<sub>g</sub>h this vulnerabilit<sub>y</sub> has beneficial a<sub>pp</sub>lications in AI securit<sub>y,</sub> such as intellectual proper<sup>t</sup>y pro<sup>t</sup>ec<sup>ti</sup>on <sup>[2]</sup> an<sup>d</sup> preven<sup>ti</sup>on o<sup>f</sup> unau<sup>th</sup>or<sup>i</sup>ze<sup>d</sup> mo<sup>d</sup>e<sup>l</sup> m<sup>i</sup>suse <sup>[3]</sup>, <sup>it</sup>s <sup>b</sup>roa<sup>d</sup>er <sup>i</sup>mp<sup>li</sup>ca<sup>ti</sup>ons presen<sup>t</sup> s<sup>i</sup>gn<sup>ifi</sup>can<sup>t</sup> r<sup>i</sup>s<sup>k</sup>s. <sup>Th</sup>e suscep<sup>tibil</sup>- it<sub>y</sub> to adversarial mani<sub>p</sub>ulation <sub>p</sub>oses a severe threat to DNN de<sub>p</sub>lo<sub>y</sub>- men<sup>t i</sup>n sa<sup>f</sup>e<sup>t</sup>y-cr<sup>iti</sup>ca<sup>l</sup> app<sup>li</sup>ca<sup>ti</sup>ons, <sup>i</sup>nc<sup>l</sup>u<sup>di</sup>ng au<sup>t</sup>onomous <sup>d</sup>r<sup>i</sup>v<sup>i</sup>ng <sup>[4]</sup> an<sup>d</sup> me<sup>di</sup>ca<sup>l di</sup>agnos<sup>i</sup>s <sup>[5]</sup>, w<sup>h</sup>ere sys<sup>t</sup>em re<sup>li</sup>a<sup>bilit</sup>y an<sup>d</sup> ro<sup>b</sup>us<sup>t</sup>ness are fundamental re uirements for ublic safet . 

To address these securit challen es research has develo ed three primar<sub>y</sub> defensive strate<sub>g</sub>ies: adversarial trainin<sub>g</sub> (AT) [6], detection [7], an<sup>d</sup> pur<sup>ifi</sup>cat<sup>i</sup>on [8]. Desp<sup>i</sup>te <sup>i</sup>ts preva<sup>l</sup>ent a<sup>d</sup>opt<sup>i</sup>on, AT su<sup>f</sup>ers from limitations. It re<sub>q</sub>uires attack-s<sub>p</sub>ecific <sub>p</sub>rior knowled<sub>g</sub>e and com-<sub>p</sub>utationall<sub>y</sub> intensive retrainin<sub>g</sub> a<sub>g</sub>ainst unknown threats<sub>,</sub> limitin<sub>g</sub> realworld a<sub>pp</sub>licabilit<sub>y</sub>. Adversarial detection identifies malicious in<sub>p</sub>uts via distributional discre<sub>p</sub>ancies<sub>,</sub> but the detected sam<sub>p</sub>les are t<sub>yp</sub>icall<sub>y</sub> discarded rather than recovered for inference<sub>,</sub> leadin<sub>g</sub> to information loss in data-scarce scenarios. In contrast<sub>,</sub> adversarial urification o erates as a more versatile <sub>p</sub>re-<sub>p</sub>rocessin<sub>g</sub> mechanism that focuses on <sub>p</sub>erturbation removal and restorin clean re<sub>p</sub>resentations at inference. From a <sub>p</sub>ractical de<sub>p</sub>lo<sub>y</sub>ment <sub>p</sub>ers<sub>p</sub>ective<sub>,</sub> it ofers advanta<sub>g</sub>es such as decou-<sub>p</sub>lin<sub>g</sub> with of-the-shelf DNNs<sub>,</sub> reuse of adversarial sam<sub>p</sub>les<sub>,</sub> and stron<sub>g</sub> cross-attack <sub>g</sub>eneralization. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/8bff454c4369e3339c64c8e530f8cac2c638b4dd75d419fa145ff423fcf07360.jpg)



(a)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/e6db7fa28fdea7cf134636eacc454a6eab38f9f9d086feb35e69645ec4dee522.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/1707cce392f98e2ad9fed449a89492e899171b6249164ec9623861853f17ff53.jpg)



(c)



(b)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/e18c684ae4aa7ccbbe341553a11945465fb25c77190d7753f31a4f90b26eae1c.jpg)



(d)



Fig. 1. Motivation illustration. (a), (b): Fre uenc -domain anal sis of adversarial erturbations, showin that adversarial attacks mainl induce severe de radation in both amplitude and phase of high-frequency components, while low-frequency structures preserving global layouts remain relatively intact. (c), (d): Temporal d namics of fre uenc com onents durin the DiT reverse rocess under mild erturbation injection where low-fre uenc features exhibit hi h stabilit across timeste<sub>p</sub>s<sub>,</sub> whereas hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> features show much lower similarit<sub>y</sub>. These observations motivate a fre<sub>q</sub>uenc<sub>y</sub>-aware decou<sub>p</sub>lin<sub>g</sub> and fusion framework for eficient adversarial urification.


Current state-of-the-art adversarial <sub>p</sub>urification methods <sub>p</sub>rimaril<sub>y</sub> rel<sub>y</sub> on difusion models<sub>,</sub> which neutralize adversarial <sub>p</sub>erturbations b<sub>y</sub> injecting forward Gaussian noise and then reconstruct clean samples throu h iterative reverse denoisin . However<sub>,</sub> difusion-based adversarial purification (DAP) faces two major challen<sub>g</sub>es. First, althou<sub>g</sub>h several im rovements, such as s atial uidance [9], radual noise schedulin [10] an<sup>d</sup> reverse <sup>b</sup>r<sup>id</sup>ge [11], <sup>h</sup>ave <sup>b</sup>een propose<sup>d</sup> to <sup>b</sup>etter preserve semantic information<sub>,</sub> these s<sub>p</sub>atial-domain methods often fail to full<sub>y</sub> su<sub>p</sub>- ress adversarial erturbations in the urified ima es. This stems from their im<sub>p</sub>licit assum<sub>p</sub>tion of uniform <sub>p</sub>erturbation distribution across all fre<sub>q</sub>uenc<sub>y</sub> bands<sub>,</sub> resultin<sub>g</sub> in indiscriminate denoisin<sub>g</sub> without tar<sub>g</sub>etin<sub>g</sub> the fre<sub>q</sub>uenc<sub>y</sub> ran<sub>g</sub>es where <sub>p</sub>erturbations concentrate. As shown in Fi . 1(a) and (b) multi le adversarial attacks rimaril afect am litude and <sub>p</sub>hase in hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y p</sub>arts<sub>,</sub> which is consistent with the desi<sub>g</sub>n of most attacks that aim to produce perceptually imperceptible perturbations while preserving low-frequency semantics and strong visual saliency. Thus, low-frequency components capturing global layouts remain relativel<sub>y</sub> intact<sub>,</sub> whereas hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents–res<sub>p</sub>onsible for fine- rained details such as ed es and textures–sufer severe distortion under malicious erturbations. 

Second<sub>,</sub> recent difusion frameworks increasin l ado t Transformers as denoisin<sub>g</sub> backbones due to their su<sub>p</sub>erior scalabilit<sub>y</sub> and stron<sub>g</sub>er multi-condition ali<sub>g</sub>nment com<sub>p</sub>ared to U-Net. However<sub>,</sub> their a<sub>pp</sub>lication to adversarial <sub>p</sub>urification remains lar<sub>g</sub>el<sub>y</sub> underex<sub>p</sub>lored. A ke<sub>y</sub> obstacle lies in the substantial com<sub>p</sub>utational overhead introduced b<sub>y</sub> stacked Transformer blocks and iterative reverse sam<sub>p</sub>lin<sub>g</sub> in Difusion Transformers (DiTs), renderin<sub>g</sub> them impractical for low-latenc<sub>y</sub> defense scenarios. Notabl as shown in Fi . 1(c) and (d) when adversarial images are processed by DiT with mild noise injection, the frequency com<sub>p</sub>onents exhibit distinct d namics across the reverse timeste<sub>p</sub>s. Lowfrequency features maintain high similarity for most timesteps, as they encode <sub>g</sub>loball<sub>y</sub> coherent structures that var<sub>y</sub> slowl<sub>y</sub> durin<sub>g</sub> the reverse process. In contrast, high-frequency features are less stable, since their encoded fine-<sub>g</sub>rained details and adversarial <sub>p</sub>erturbations are hi<sub>g</sub>hl<sub>y</sub> sensitive to DiT u<sub>p</sub>dates<sub>,</sub> es<sub>p</sub>eciall<sub>y</sub> over lar<sub>g</sub>er ste<sub>p</sub> intervals. Even so<sub>,</sub> <sup>Li</sup>u e<sup>t</sup> a<sup>l</sup>. <sup>[12]</sup> repor<sup>t</sup>s <sup>th</sup>a<sup>t hi</sup>g<sup>h</sup>-<sup>f</sup>requency componen<sup>t</sup>s <sup>f</sup>o<sup>ll</sup>ow a <sup>l</sup>oca<sup>ll</sup>y smooth and continuous trajectory that can be efectively estimated. 

To address these challen<sub>g</sub>es and motivated b<sub>y</sub> the em<sub>p</sub>irical evidence, we propose Frequency-decoupled Eficient Adversarial Purification with Difusion Transformers (FEAP-DiT), which decou les feature fre<sub>q</sub>uencies and <sub>p</sub>rocesses them under distinct <sub>p</sub>aradi<sub>g</sub>ms. Since the low-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents of adversarial ima<sub>g</sub>es <sub>p</sub>reserve most <sub>g</sub>lobal structures<sub>,</sub> full DiT u<sub>p</sub>dates on them can be <sub>p</sub>erformed s<sub>p</sub>arsel<sub>y</sub>. Accordin<sub>g</sub>l<sub>y,</sub> low-fre<sub>q</sub>uenc<sub>y</sub> features that remain hi<sub>g</sub>hl<sub>y</sub> similar across adjacent steps can be cached and directly reused over extended intervals to <sub>p</sub>reserve the dominant structures<sub>,</sub> with mild corrections from the ori inal low-fre uenc art a lied at the intermediate ste s. Adversarial <sub>p</sub>erturbations are <sub>p</sub>rimaril<sub>y</sub> concentrated in hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> features<sub>,</sub> which exhibit unstable similarit<sub>y</sub> across timeste<sub>p</sub>s and therefore re<sub>q</sub>uire more fre<sub>q</sub>uent u<sub>p</sub>dates to su<sub>pp</sub>ress adversarial <sub>p</sub>erturbations. Nevertheless<sub>,</sub> their short-term tem<sub>p</sub>oral continuit<sub>y</sub> enables a se<sub>q</sub>uential <sub>p</sub>redictor based on Hermite inter<sub>p</sub>olation to eficientl<sub>y</sub> estimate intermediate states. Fre<sub>q</sub>uenc<sub>y</sub>-aware decou<sub>p</sub>lin<sub>g</sub> and fusion in FEAP-DiT efectivel<sub>y</sub> avoid full DiT com<sub>p</sub>utation durin<sub>g</sub> non-u<sub>p</sub>date intervals<sub>,</sub> thereb<sub>y</sub> achievin eficient adversarial urification with im roved inference eficienc . 

Althou<sub>g</sub>h inter<sub>p</sub>olation of hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> features reduces DiT inference ste<sub>p</sub>s and <sub>y</sub>ields reasonable <sub>p</sub>redictions<sub>,</sub> deviations ma<sub>y</sub> still arise due to missin<sub>g</sub> ex<sub>p</sub>licit local details from the in<sub>p</sub>ut ima<sub>g</sub>es. Thus<sub>,</sub> refinin<sub>g</sub> the local ed<sub>g</sub>es and fine contours associated with hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> features hel s constrain deviations from the in ut and enables hi her-<sub>q</sub>ualit<sub>y p</sub>urification. To this end<sub>,</sub> FEAP-DiT inte<sub>g</sub>rates ControlNet into the DiT backbone. Instead of du licatin backbone la ers as in PixArt-� [13], which incurs substantial overhead, FEAP-DiT attaches control blocks onl to la ers with stron control relevance [14] and omits them from less influential la ers. Each control block u dates and caches conditional token features across all locations at the initial timeste<sub>p</sub>. After that<sub>,</sub> since local control si<sub>g</sub>nals are s<sub>p</sub>atiall<sub>y</sub> s<sub>p</sub>arse<sub>,</sub> FEAP-DiT u<sub>p</sub>- <sup>d</sup>a<sup>t</sup>es on<sup>l</sup>y <sup>hi</sup>g<sup>h</sup>-energy <sup>t</sup>o<sup>k</sup>ens w<sup>ith l</sup>arger � -norm magn<sup>it</sup>u<sup>d</sup>es, corres<sub>p</sub>ondin<sub>g</sub> to the local re<sub>g</sub>ions with informative details<sub>,</sub> while reusin<sub>g</sub> cached tokens from re<sub>g</sub>ions that receive no efective control. In this wa<sub>y,</sub> the control branch focuses its com<sub>p</sub>utation on <sub>p</sub>rior-conditioned re<sub>g</sub>ions<sub>,</sub> enhancin<sub>g</sub> detail fidelit<sub>y</sub> and reducin<sub>g</sub> unnecessar<sub>y</sub> overhead on uniform areas. 

In addition<sub>,</sub> FEAP-DiT introduces weak text <sub>g</sub>uidance as a soft semantic constraint in latent s ace<sub>,</sub> which theoreticall reduces urification risk and enhances adversarial <sub>p</sub>urification. More broadl<sub>y,</sub> FEAP-DiT is a newl<sub>y p</sub>ro<sub>p</sub>osed eficient DiT-based adversarial <sub>p</sub>urification framework that ex<sub>p</sub>loits the tem<sub>p</sub>oral d<sub>y</sub>namics of low- and hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents alon<sub>g</sub> the reverse <sub>p</sub>rocess of DiT<sub>,</sub> enablin<sub>g</sub> both eficient inference and hi<sub>g</sub>h-fidelit<sub>y</sub> <sub>p</sub>urification. After fre<sub>q</sub>uenc<sub>y</sub> decom<sub>p</sub>osition on DiT-u<sub>p</sub>dated features<sub>,</sub> FEAP-DiT <sub>p</sub>erforms selective reuse and <sub>p</sub>redictive modelin<sub>g</sub> over timeste<sub>p</sub> intervals<sub>,</sub> while further inte<sub>g</sub>ratin<sub>g</sub> fre<sub>q</sub>uenc<sub>y</sub>- ada<sub>p</sub>tive <sub>p</sub>aradi<sub>g</sub>ms with eficient refinement for hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> details under multi-modal constraints. 

Extensive evaluations on CIFAR-10 [15] and Ima<sub>g</sub>eNet-1K [16] show that FEAP-DiT achieves stron robustness ains with a favorable clean robust trade-of. It attains the lar<sub>g</sub>est avera<sub>g</sub>e <sub>g</sub>ain of 2.43% on CIFAR-10 and ranks first across all 25 Ima eNet-1K scenarios with a eak im-<sub>p</sub>rovement of 3.40% with white-box attacks<sub>,</sub> while further reachin<sub>g</sub> the lar<sub>g</sub>est avera<sub>g</sub>e <sub>g</sub>ain of 2.48% with black-box transfer attacks. In addition<sub>,</sub> FEAP-DiT reduces inference cost com<sub>p</sub>ared with existin<sub>g</sub> multi-ste<sub>p</sub> DAP methods and achieves a 15.61% reduction in com<sub>p</sub>utational comlexit relative to DiT baseline PixArt-� [13]. 

Our main contributions are summarized as follows: 

• FEAP-DiT: A temporal frequency-aware adversarial purification framework is established on DiTs which jointl ex loits the fre-<sub>q</sub>uenc<sub>y</sub> localization of adversarial <sub>p</sub>erturbations and distinct tem-<sub>p</sub>oral behaviors of fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents alon<sub>g</sub> the reverse <sub>p</sub>rocess. Throu<sub>g</sub>h decou<sub>p</sub>lin<sub>g</sub> the <sub>p</sub>rocess into low-fre<sub>q</sub>uenc<sub>y p</sub>reservation with selective ex<sub>p</sub>licit correction and hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> tem<sub>p</sub>oral <sub>p</sub>rediction with eficient control-aware refinement<sub>,</sub> the fre<sub>q</sub>uenc<sub>y</sub>- ada<sub>p</sub>tive framework achieves both hi<sub>g</sub>h-fidelit<sub>y p</sub>urification and efficient inference. 

• Frequency-decoupled Purification Paradigm: A frequencydecou<sub>p</sub>led <sub>p</sub>urification <sub>p</sub>aradi<sub>g</sub>m is formulated to <sub>p</sub>rocess low- and hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents under distinct tem<sub>p</sub>oral d<sub>y</sub>namics<sub>,</sub> balancin<sub>g</sub> eficienc<sub>y</sub> im<sub>p</sub>rovement<sub>,</sub> semantic <sub>p</sub>reservation throu<sub>g</sub>h stable low-fre<sub>q</sub>uenc<sub>y</sub> reuse with mild correction<sub>,</sub> and efective su<sub>pp</sub>ression of adversarial <sub>p</sub>erturbations in the hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y p</sub>art b modelin short-term tem oral continuit . 

• Eficient Control-aware Refinement: An eficient control-aware refinement mechanism is ro osed to fuse local riors into the DiT backbone with minimal overhead b<sub>y</sub> selectivel<sub>y</sub> insertin<sub>g</sub> control blocks based on relevance score and onl activatin informative tokens. In addition<sub>,</sub> a new theoretical insi<sub>g</sub>ht clarifies the role of text <sub>g</sub>uided latent semantic constraint in reducin<sub>g p</sub>urification risk. 

## 2. Related work

## 2.1. Difusion-based adversarial purification

Adversarial <sub>p</sub>urification has emer<sub>g</sub>ed as a <sub>p</sub>romisin<sub>g</sub> defense <sub>p</sub>aradi<sub>g</sub>m that restores <sub>p</sub>erturbed in<sub>p</sub>uts to their clean counter<sub>p</sub>arts throu h inference-time re rocessin . Unlike discriminative robust defenses such as various forms of AT<sub>,</sub> most enerative urification-based defenses are trainin<sub>g</sub>-a<sub>g</sub>nostic and can <sub>p</sub>rotect of-the-shelf classifiers a ainst diverse threats. The aim not onl to recover correct redictions<sub>,</sub> but also to restore a cleaner and more reliable visual re<sub>p</sub>resentation for continued use. Earl a roaches rimaril relied on Generative Adversarial Networks (GANs) and score matchin . As difusion models have become the foundation of modern <sub>g</sub>enerative modelin<sub>g,</sub> the<sub>y</sub> have been increasin<sub>g</sub>l<sub>y</sub> a<sub>pp</sub>lied to adversarial <sub>p</sub>urification<sub>,</sub> makin<sub>g</sub> DAP a <sub>p</sub>revailin and hi hl efective line of research. 

<sup>DifP</sup>ure <sup>[8]</sup> mar<sup>k</sup>s <sup>th</sup>e <sup>b</sup>eg<sup>i</sup>nn<sup>i</sup>ng o<sup>f DAP b</sup>y <sup>l</sup>everag<sup>i</sup>ng a pre-<sup>t</sup>ra<sup>i</sup>ne<sup>d</sup> difusion model. It adds a small amount of noise to the adversarial ima<sub>g</sub>es and then iterativel<sub>y</sub> reconstructs them via the reverse <sub>p</sub>rocess. Subsequen<sup>t</sup> researc<sup>h [9</sup>,<sup>17</sup>,<sup>18] f</sup>o<sup>ll</sup>ows <sup>thi</sup>s pa<sup>tt</sup>ern an<sup>d i</sup>ncorpora<sup>t</sup>es spa<sup>ti</sup>a<sup>l</sup> <sub>g</sub>uidance<sub>,</sub> usin<sub>g</sub> the adversarial in<sub>p</sub>ut as a reference durin<sub>g</sub> the reverse <sub>p</sub>rocess to kee<sub>p</sub> the <sub>p</sub>urified sam<sub>p</sub>le ali<sub>g</sub>ned with the ori<sub>g</sub>inal. A ste<sub>p</sub>- w<sup>i</sup>se no<sup>i</sup>se-sc<sup>h</sup>e<sup>d</sup>u<sup>li</sup>ng s<sup>t</sup>ra<sup>t</sup>egy <sup>[10] h</sup>as a<sup>l</sup>so <sup>b</sup>een <sup>i</sup>n<sup>t</sup>ro<sup>d</sup>uce<sup>d t</sup>o <sup>f</sup>ur<sup>th</sup>er improve the stability of DAP. [11] re-designs the training objective and constructs a direct reverse brid<sub>g</sub>e to ma<sub>p</sub> difused adversarial ima<sub>g</sub>es back to their ori<sub>g</sub>inal counter<sub>p</sub>arts. More recent work has ex<sub>p</sub>lored dualp<sup>h</sup>ase gu<sup>id</sup>ance <sup>[19]</sup> an<sup>d</sup> propose<sup>d</sup> seman<sup>ti</sup>c cons<sup>i</sup>s<sup>t</sup>ency <sup>l</sup>osses <sup>[20]</sup>, <sup>f</sup>urther enhancin<sub>g</sub> the flexibilit<sub>y</sub> of DAP. 

Des<sub>p</sub>ite these advances<sub>,</sub> current DAP methods still face notable limitations. First, spatial guidance or algorithmic adjustments applied durin<sub>g</sub> the reverse <sub>p</sub>rocess often fail to full<sub>y</sub> remove <sub>p</sub>erturbations<sub>,</sub> leavin<sub>g</sub> residual adversarial <sub>p</sub>atterns in the <sub>p</sub>urified ima<sub>g</sub>es. Althou<sub>g</sub>h Freq<sup>P</sup>ure <sup>[21]</sup> an<sup>d</sup> our propose<sup>d FEAP</sup>-<sup>DiT b</sup>o<sup>th t</sup>ac<sup>kl</sup>e <sup>thi</sup>s pro<sup>bl</sup>em <sup>f</sup>rom a <sup>f</sup>requency-<sup>d</sup>ecompos<sup>i</sup>t<sup>i</sup>on perspect<sup>i</sup>ve, <sup>F</sup>req<sup>P</sup>ure <sup>d</sup>oes not <sup>l</sup>everage tem-<sub>p</sub>oral correlations between low- and hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents across reverse timeste s. Its strate of sim l re lacin the low-fre uenc art with that of the adversarial in<sub>p</sub>ut over-relies on hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y g</sub>eneration at each ste<sub>p,</sub> which ma<sub>y</sub> introduce instabilit<sub>y</sub> into the <sub>p</sub>urification rocess. Moreover without an ex licit correction mechanism the semantic details ma<sub>y</sub> deviate from those of the ori<sub>g</sub>inal ima<sub>g</sub>es. In ad-<sup>diti</sup>on, approac<sup>h</sup>es suc<sup>h</sup> as a<sup>d</sup>versar<sup>i</sup>a<sup>l</sup> reverse <sup>b</sup>r<sup>id</sup>ges <sup>[11]</sup> requ<sup>i</sup>re retrainin<sub>g</sub> the difusion model<sub>,</sub> leadin<sub>g</sub> to more com<sub>p</sub>utational overhead. Finall<sub>y,</sub> most existin<sub>g</sub> DAP <sub>p</sub>i<sub>p</sub>elines rel<sub>y</sub> on U-Net backbones<sub>,</sub> whereas modern DiTs better ca<sub>p</sub>ture lon<sub>g</sub>-ran<sub>g</sub>e de<sub>p</sub>endencies and exhibit su<sub>p</sub>er<sup>i</sup>or sca<sup>l</sup>a<sup>bilit</sup>y an<sup>d</sup> mu<sup>lti</sup>-mo<sup>d</sup>a<sup>l</sup> a<sup>li</sup>gnmen<sup>t [22]</sup>. <sup>A</sup>pp<sup>l</sup>y<sup>i</sup>ng <sup>DiT t</sup>o <sup>DAP</sup> remains lar el unex<sub>p</sub>lored<sub>,</sub> likel due to the reliance on heav transformer stacks and iterative sam lin <sub>,</sub> which induce com utational inefficienc<sub>y</sub> and limit <sub>p</sub>ractical de<sub>p</sub>lo<sub>y</sub>ment. 

## 2.2. Controllable difusion models

To achieve finer control be<sub>y</sub>ond text <sub>p</sub>rom<sub>p</sub>ts<sub>,</sub> ima<sub>g</sub>e control si<sub>g</sub>- nals have been inte rated into U-Net-based difusion models. These a<sub>p</sub>- proaches <sub>g</sub>enerall<sub>y</sub> follow two paradi<sub>g</sub>ms: (1) direct feature addition, where condition features are ali<sub>g</sub>ned and added to the hidden states of the denoisin network and (2) cross-attention where condition features are extracted se<sub>p</sub>aratel<sub>y</sub> and fused throu<sub>g</sub>h attention. Control information also benefits DAP, as DBLP [23] and OSCP [24] incor<sub>p</sub>orate control <sub>p</sub>riors durin<sub>g</sub> inference to better <sub>p</sub>reserve detailed structures durin<sub>g</sub> urification. However OSCP relies on a sin le-ste inference which is more rone to urification instabilit . Moreover both methods onl use control si<sub>g</sub>nals to constrain the U-Net reverse <sub>p</sub>rocess<sub>,</sub> which ma<sub>y</sub> still make it dificult to full<sub>y</sub> eliminate residual adversarial <sub>p</sub>erturbations. 

Recent works have extended conditional control to DiTs. However<sub>,</sub> introducin excessive arameters in the control branch increases the inference burden. For exam<sub>p</sub>le, PixArt-� [25] du<sub>p</sub>licates the first half of the network’s blocks $( \mathrm { i . e . , }$ 13 blocks), resulting in a 50% rise in compu<sup>t</sup>a<sup>ti</sup>on. <sup>O</sup>m<sup>i</sup>n<sup>iC</sup>on<sup>t</sup>ro<sup>l [26]</sup> a<sup>dd</sup>s on<sup>l</sup>y a sma<sup>ll</sup> num<sup>b</sup>er o<sup>f</sup> parame<sup>t</sup>ers but doubles the number of tokens rocessed in the attention and linear <sup>l</sup>ayers. In contrast, Re<sup>l</sup>aCtr<sup>l</sup> [<sup>1</sup>4] o<sup>f</sup>ers an e<sup>f</sup>ect<sup>i</sup>ve so<sup>l</sup>ut<sup>i</sup>on <sup>b</sup>y attac<sup>h</sup>- in control blocks onl at locations with hi h relevance to the control si nals. Moreover since local control si nals such as ed e ma s and de<sub>p</sub>th estimations<sub>,</sub> are s<sub>p</sub>atiall<sub>y</sub> s<sub>p</sub>arse and a<sub>pp</sub>roximatel<sub>y</sub> corres<sub>p</sub>ond to hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents<sub>,</sub> we desi<sub>g</sub>n the control branch of FEAP-DiT to im rove eficienc b erformin self-attention selectivel on informative tokens. Such a strate<sub>gy</sub> enhances the reconstruction of hi<sub>g</sub>hfre<sub>q</sub>uenc<sub>y p</sub>art<sub>,</sub> where adversarial <sub>p</sub>erturbations are concentrated and tem oral correlations between adjacent reverse ste s are relativel low. 

## 2.3. Eficient difusion inference

Current eforts to im<sub>p</sub>rove the eficienc of the reverse <sub>p</sub>rocess mainl<sub>y</sub> follow two <sub>p</sub>aths: reducin<sub>g</sub> the number of sam<sub>p</sub>lin<sub>g</sub> ste<sub>p</sub>s and acce<sup>l</sup>erat<sup>i</sup>ng t<sup>h</sup>e <sup>d</sup>eno<sup>i</sup>s<sup>i</sup>ng networ<sup>k i</sup>tse<sup>lf</sup>. For t<sup>h</sup>e <sup>f</sup>ormer, DDIM [<sup>2</sup>7], t<sup>h</sup>e DPM-Solver series [28], and consistenc<sub>y</sub> models [29] have been widel<sub>y</sub> ado<sub>p</sub>ted to enable faster inference. In the context of DAP<sub>,</sub> while addin<sub>g</sub> prec<sup>i</sup>se con<sup>t</sup>ro<sup>l t</sup>o preserve <sup>hi</sup>g<sup>h</sup> percep<sup>t</sup>ua<sup>l</sup> qua<sup>lit</sup>y, <sup>b</sup>o<sup>th [23]</sup> an<sup>d [24]</sup> emp<sup>l</sup>oy <sup>l</sup>a<sup>t</sup>en<sup>t</sup> cons<sup>i</sup>s<sup>t</sup>ency mo<sup>d</sup>e<sup>l</sup>s <sup>[30] t</sup>o per<sup>f</sup>orm pur<sup>ifi</sup>ca<sup>ti</sup>on even w<sup>ith</sup> a few timeste s allowin adversarial in uts to be restored with minimal latenc<sub>y</sub>. However<sub>,</sub> eficient-sam<sub>p</sub>lin<sub>g</sub> DAP methods remain lar<sub>g</sub>el<sub>y</sub> confined to U-Net<sub>,</sub> and an excessive em<sub>p</sub>hasis on acceleratin<sub>g</sub> sam<sub>p</sub>lin<sub>g</sub> with onl<sub>y</sub> a few timeste<sub>p</sub>s ma<sub>y</sub> result in residual <sub>p</sub>erturbations or feature deviations due to insuficient iterative refinement. Althou<sub>g</sub>h im<sub>p</sub>lementin<sub>g</sub> low-latenc<sub>y</sub> ima<sub>g</sub>e <sub>g</sub>eneration on DiT has become an im<sub>p</sub>ortant research direction<sub>,</sub> no existin<sub>g</sub> work inte<sub>g</sub>rates it with adversarial <sub>p</sub>urification. 

For DiTs<sub>,</sub> eficienc<sub>y</sub> im<sub>p</sub>rovements mainl<sub>y</sub> focus on acceleratin<sub>g</sub> the denoisin<sub>g</sub> network. A re<sub>p</sub>resentative trainin<sub>g</sub>-free strate<sub>gy</sub> is feature cachin<sub>g,</sub> which ex<sub>p</sub>loits tem<sub>p</sub>oral redundanc<sub>y</sub> across denoisin<sub>g</sub> ste<sub>p</sub>s. Existin<sub>g</sub> methods <sub>g</sub>enerall<sub>y</sub> follow two <sub>p</sub>aradi<sub>g</sub>ms: cache-then-reuse<sub>,</sub> which directly reuses features from adjacent timesteps based on their hi<sub>g</sub>h similarit<sub>y</sub> [31], and cache-then-forecast [32], which <sub>p</sub>redicts future features from ast ones b assumin feature continuit and em lo - <sup>i</sup>ng non-parame<sup>t</sup>r<sup>i</sup>c pre<sup>di</sup>c<sup>t</sup>ors suc<sup>h</sup> as <sup>T</sup>ay<sup>l</sup>or expans<sup>i</sup>on. <sup>F</sup>req<sup>CA [12]</sup> combines both <sub>p</sub>aradi<sub>g</sub>ms to achieve <sub>g</sub>eneric ima<sub>g</sub>e <sub>g</sub>eneration acceleration<sub>,</sub> but it is not desi<sub>g</sub>ned for the s<sub>p</sub>ecific task of adversarial <sub>p</sub>urification. Therefore<sub>,</sub> an im<sub>p</sub>ortant <sub>p</sub>roblem is how to redesi<sub>g</sub>n and ada<sub>p</sub>t these <sub>p</sub>aradi<sub>g</sub>ms into a task-oriented DiT framework that can levera<sub>g</sub>e its stron<sub>g</sub> multi-condition ali<sub>g</sub>nment to achieve efective su<sub>pp</sub>ression of adversarial <sub>p</sub>erturbations and accurate reconstruction of fine-<sub>g</sub>rained details consistent with the ori<sub>g</sub>inal ima<sub>g</sub>e<sub>,</sub> while im<sub>p</sub>rovin<sub>g p</sub>ractical inference eficienc<sub>y</sub> as much as <sub>p</sub>ossible. Motivated b<sub>y</sub> the fre<sub>q</sub>uenc<sub>y</sub> localization of adversarial erturbations and the distinct tem oral behaviors of low- and hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents alon<sub>g</sub> the reverse <sub>p</sub>rocess in DiT<sub>,</sub> FEAP-DiT <sub>p</sub>erforms a task-driven desi<sub>g</sub>n for adversarial <sub>p</sub>urification b<sub>y</sub> unif<sub>y</sub>in<sub>g</sub> fre<sub>q</sub>uenc<sub>y</sub>-aware decou<sub>p</sub>lin<sub>g,</sub> tem<sub>p</sub>oral fre<sub>q</sub>uenc<sub>y</sub>-s<sub>p</sub>ecific modelin without full DiT com utation eficient control-aware refinement and weak textual <sub>g</sub>uidance. 

## 3. Methodologies

## 3.1. Overall framework

The overall <sub>p</sub>i<sub>p</sub>eline of FEAP-DiT is shown in Fi<sub>g</sub>. 2. Our a<sub>pp</sub>roach achieves eficient adversarial <sub>p</sub>urification within DiT b<sub>y</sub> ex<sub>p</sub>loitin<sub>g</sub> the fre<sub>q</sub>uenc<sub>y</sub>-s<sub>p</sub>ecific characteristics of adversarial <sub>p</sub>erturbations and the distinct tem<sub>p</sub>oral behaviors of fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents durin<sub>g</sub> the reverse process. 

S ecificall FEAP-DiT erforms fre uenc decou lin on intermedi ate DiT features<sub>,</sub> se<sub>p</sub>aratin<sub>g</sub> them into low- and hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents that are <sub>p</sub>rocessed under diferent <sub>p</sub>rocessin<sub>g p</sub>aradi<sub>g</sub>ms. For lowfre<sub>q</sub>uenc<sub>y</sub> features<sub>,</sub> which <sub>p</sub>reserve most <sub>g</sub>lobal semantics in an adversarial sam<sub>p</sub>le and remain hi<sub>g</sub>hl<sub>y</sub> stable across reverse timeste<sub>p</sub>s<sub>,</sub> FEAP-DiT <sub>p</sub>erforms full com<sub>p</sub>utation s<sub>p</sub>arsel<sub>y</sub> and reuses cached features over extended intervals, while selectively injecting input low-frequency priors at intermediate ste<sub>p</sub>s to com<sub>p</sub>ensate for <sub>p</sub>otential drift. In contrast<sub>,</sub> hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents<sub>,</sub> where adversarial <sub>p</sub>erturbations mainl<sub>y</sub> concentrate<sub>,</sub> are u<sub>p</sub>dated more fre<sub>q</sub>uentl<sub>y</sub> and eficientl<sub>y</sub> a<sub>pp</sub>roximated at intermediate ste s via tem oral rediction based on cached features<sub>,</sub> avoidin<sub>g</sub> redundant transformer com<sub>p</sub>utation. 

To correct <sub>p</sub>otential deviations introduced b<sub>y</sub> hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y p</sub>rediction<sub>,</sub> FEAP-DiT further incor<sub>p</sub>orates an eficient control-aware refinement branch. Under the <sub>g</sub>uidance of the control relevance score<sub>,</sub> control blocks are selectivel<sub>y</sub> inserted onl<sub>y</sub> at critical la<sub>y</sub>ers<sub>,</sub> and an eficient token-selective control u<sub>p</sub>date is desi<sub>g</sub>ned to activate onl<sub>y</sub> s<sub>p</sub>arse informative re<sub>g</sub>ions corres<sub>p</sub>ondin<sub>g</sub> to local fine-structure re<sub>g</sub>ions. This desi<sub>g</sub>n enhances hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> reconstruction accurac<sub>y</sub> while maintainin<sub>g</sub> low inference overhead. 

Overall, FEAP-DiT jointly accounts for the frequency heterogeneit<sub>y</sub> of adversarial <sub>p</sub>erturbations and the eficienc<sub>y</sub> challen<sub>g</sub>es of DiTbased <sub>p</sub>urification<sub>,</sub> deliverin<sub>g</sub> hi<sub>g</sub>h-<sub>q</sub>ualit<sub>y</sub> adversarial <sub>p</sub>urification with reduced inference overhead. 

## 3.2. Frequency-decoupled purification paradigm

At a fundamental level<sub>,</sub> FEAP-DiT addresses the <sub>p</sub>roblem of adversarial <sub>p</sub>urification<sub>,</sub> which aims to reconstruct a clean ima<sub>g</sub>e from its corresponding adversarial sample. Formally, the objective can be expressed as 

$$
\begin{array}{l} \hat {\boldsymbol {x}} _ {0} \simeq \boldsymbol {x} _ {g t} = \mathcal {D} \big (\mathcal {F} _ {\theta} \big (\boldsymbol {z} _ {T}, T, \tilde {\boldsymbol {c}} \big) \big) \\ \text { s.t. } C \big (\hat {\boldsymbol {x}} _ {0} \big) = C \big (\boldsymbol {x} _ {g t} \big), \end{array}\tag{1}
$$

where $\boldsymbol { x } _ { g t }$ denotes the clean <sub>g</sub>round-truth ima<sub>g</sub>e<sub>,</sub> and $\hat { \mathbf { x } } _ { 0 }$ is the <sub>p</sub>urified out<sub>p</sub>ut <sub>p</sub>roduced b<sub>y</sub> FEAP-DiT. $\mathcal { F } _ { \theta } ( \cdot , T , \tilde { c } )$ denotes the <sub>p</sub>ro<sub>p</sub>osed FEAP-DiT tem<sub>p</sub>oral <sub>p</sub>rocess o<sub>p</sub>eratin<sub>g</sub> in the latent s<sub>p</sub>ace with a <sub>p</sub>re-defined reverse step � and the conditional embedding from text guidance �̃. �(⋅) re<sub>p</sub>resents a well-trained classifier. $z _ { a d v } = \mathcal { E } ( \pmb { x } _ { a d v } )$ denotes the encoded re<sub>p</sub>resentation of the adversarial in<sub>p</sub>ut in latent s<sub>p</sub>ace. $z _ { T }$ denotes the Gaussian-noised state obtained from $z _ { a d v }$ throu<sub>g</sub>h the latent-s<sub>p</sub>ace difusion inversion <sub>p</sub>rocess<sub>,</sub> which is used as the initial state for adversarial <sub>p</sub>urification.  and  re<sub>p</sub>resent a <sub>p</sub>re-trained encoder and decoder<sub>,</sub> respectively. 

To eficiently realize the mathematical objective with the strong modelin<sub>g</sub> ca<sub>p</sub>acit<sub>y</sub> of DiT<sub>,</sub> we <sub>p</sub>ro<sub>p</sub>ose a unified fre<sub>q</sub>uenc<sub>y</sub>-decou<sub>p</sub>led <sub>p</sub>urification formulation<sub>,</sub> in which the latent state is decou<sub>p</sub>led into low- and hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents and u<sub>p</sub>dated under com<sub>p</sub>lementar<sub>y</sub> rules. A re<sub>p</sub>resentative com<sub>p</sub>utation exam<sub>p</sub>le is shown in Fi<sub>g</sub>. 3. The <sub>p</sub>aradi<sub>g</sub>m is built u<sub>p</sub>on three ke<sub>y</sub> o<sub>p</sub>erations: 

(i) Preservation of temporally stable low-frequency features with ex-<sub>p</sub>licit mild correction on var<sub>y</sub>in<sub>g</sub> re<sub>g</sub>ions<sub>;</sub> 

(ii) Modeling the high-frequency evolution with a Hermite-based predictor based on <sub>g</sub>ood tem<sub>p</sub>oral continuit<sub>y;</sub> 

(iii) Joint fusion of features at full DiT update steps, processing via stacked DiT blocks and our <sub>p</sub>ro<sub>p</sub>osed eficient control-aware branch to correct the deviations<sub>,</sub> followed b<sub>y</sub> cachin<sub>g</sub> and decou<sub>p</sub>lin<sub>g</sub>. 

When a full DiT u date is executed at reverse timeste � the resulting intermediate feature �̂ is cached and then decomposed in the freuenc domain to decou le com onents with distinct characteristics. S<sub>p</sub>ecificall<sub>y,</sub> the feature ma<sub>p</sub>s are first transformed into the fre<sub>q</sub>uenc<sub>y</sub> domain via a 2D FFT Φ(⋅). Radial fre uenc masks centered at the s ectrum ori<sub>g</sub>in are then a<sub>pp</sub>lied to se<sub>p</sub>arate low- and hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents usin a cutof radius $r _ { 0 } ,$ where fre uencies with $r \leq r _ { 0 }$ are treated as low-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents and those with $r > r _ { 0 }$ as hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents. This <sub>p</sub>rocess can be formulated b<sub>y</sub> decom<sub>p</sub>osin<sub>g</sub> $\hat { \boldsymbol { z } } _ { t }$ as: 

$$
\hat {z} _ {t} = \hat {z} _ {t} ^ {\mathrm{low}} + \hat {z} _ {t} ^ {\mathrm{high}},\tag{2}
$$

$$
\hat {\mathbf {z}} _ {t} ^ {\mathrm{low/high}} = \mathcal {P} _ {\mathrm{low/high}} \big (\Phi (\hat {\mathbf {z}} _ {t}) \big),\tag{3}
$$

where $\mathcal { P } _ { \mathrm { l o w } }$ and $\mathcal { P } _ { \mathrm { h i g h } }$ denote complementary frequency projection operators. 

## 3.2.1. Selective low-frequency feature retention

Low-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents of intermediate DiT features mainl<sub>y</sub> encode the lobal content and semantic la out of the ima e. These com-<sub>p</sub>onents are t<sub>yp</sub>icall<sub>y</sub> less afected b<sub>y</sub> adversarial <sub>p</sub>erturbations and exhibit stron<sub>g</sub> consistenc<sub>y</sub> across reverse timeste<sub>p</sub>s. This <sub>p</sub>ro<sub>p</sub>ert<sub>y</sub> motivates low-fre<sub>q</sub>uenc<sub>y</sub> features to be <sub>p</sub>rocessed under a retention-oriented <sub>p</sub>aradi<sub>g</sub>m that difers from the treatment of hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents<sub>,</sub> while substantiall<sub>y</sub> im<sub>p</sub>rovin<sub>g</sub> inference eficienc<sub>y</sub>. 

Based on this observation<sub>,</sub> FEAP-DiT u<sub>p</sub>dates low-fre<sub>q</sub>uenc<sub>y</sub> features at a coarser tem<sub>p</sub>oral <sub>g</sub>ranularit<sub>y</sub> than their hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> counter-<sub>p</sub>arts. S<sub>p</sub>ecificall<sub>y,</sub> full DiT com<sub>p</sub>utation for the low-fre<sub>q</sub>uenc<sub>y</sub> branch is erformed ever 2� reverse ste s while the resultin features are cached and reused durin<sub>g</sub> intermediate timeste<sub>p</sub>s. However<sub>,</sub> directl<sub>y</sub> reusin<sub>g</sub> cached low-fre uenc features over lon intervals ma introduce accumulated deviation in re ions where tem oral stabilit is insuficient. To miti ate this efect<sub>,</sub> FEAP-DiT incor orates an ex licit low-fre uenc correction mechanism at intermediate timeste<sub>p</sub>s. Instead of recom<sub>p</sub>utin<sub>g</sub> the entire DiT block<sub>,</sub> a li<sub>g</sub>htwei<sub>g</sub>ht correction term derived from the in ut low-fre uenc rior is selectivel injected to com ensate for residual drift. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/4ef8a6f04fcdc92aab9a412bc7d34d82419913b54c71e146174598771aee3a2d.jpg)



Fig. 2. Overall framework of FEAP-DiT. The i eline levera es fre uenc decou lin within a DiT architecture to jointl achieve adversarial urification and inference eficienc . Low-fre uenc com onents which are less afected b adversarial erturbations and remain tem orall stable across reverse ste s are u dated s<sub>p</sub>arsel<sub>y</sub> and mildl<sub>y</sub> corrected usin<sub>g</sub> in<sub>p</sub>ut <sub>p</sub>riors. In contrast<sub>,</sub> adversarial <sub>p</sub>erturbations concentrate in hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents<sub>,</sub> which exhibit stron<sub>g</sub> short-term tem oral continuit these com onents are u dated more fre uentl and eficientl redicted via inter olation to su ress erturbations. An eficient control-aware branch is further introduced to com<sub>p</sub>ensate hi h-fre<sub>q</sub>uenc deviations and <sub>p</sub>reserve structural fidelit <sub>,</sub> enablin efective fre<sub>q</sub>uenc decou<sub>p</sub>lin and fusion.


Concretel<sub>y,</sub> let $\hat { \boldsymbol { z } } _ { t } ^ { \mathrm { l o w } }$ denote the cached low-fre<sub>q</sub>uenc<sub>y</sub> feature obtained from the most recent full DiT u date denoted as $f _ { \theta } ( \cdot )$ at $t + 1 ,$ where $\hat { \boldsymbol { z } } _ { t } = f _ { \theta } ( \hat { \boldsymbol { z } } _ { t + 1 } )$ . At the subse uent timeste $t ,$ we ski the full com <sub>p</sub>utation and directl<sub>y</sub> estimate $\hat { \boldsymbol { z } } _ { t - 1 } ^ { \mathrm { l o w } }$ via reusin<sub>g</sub> the cached one with selective correction: 

$$
\hat {\mathbf {z}} _ {t - 1} ^ {\mathrm{low}} = \hat {\mathbf {z}} _ {t} ^ {\mathrm{low}} + \mathbf {M} _ {t} \odot \mathbf {\Delta} _ {t} ^ {\mathrm{low}},\tag{4}
$$

where the correction term 

$$
\pmb {\Delta} _ {t} ^ {\mathrm{low}} = \pmb {z} _ {a d v} ^ {\mathrm{low}} - \alpha \hat {\pmb {z}} _ {t} ^ {\mathrm{low}}\tag{5}
$$

is derived from the low-fre<sub>q</sub>uenc<sub>y p</sub>rior of the adversarial in<sub>p</sub>ut ima<sub>g</sub>e<sub>,</sub> and � $\mathbf { \eta } ^ { \prime } \in ( 0 , 1 )$ is a small scalar close to zero which controls the stren th of sli<sub>g</sub>ht correction. The token-wise tem<sub>p</sub>oral consistenc<sub>y</sub> between two adjacent full-u date low-fre uenc features is measured b cosine similarit<sub>y</sub>: 

$$
\pmb {s} _ {t} (i) = \frac {\left\langle \hat {\pmb {z}} _ {t} ^ {\mathrm{low}} (i) , \hat {\pmb {z}} _ {t + 2 k} ^ {\mathrm{low}} (i) \right\rangle}{\left\| \hat {\pmb {z}} _ {t} ^ {\mathrm{low}} (i) \right\| _ {2} \cdot \left\| \hat {\pmb {z}} _ {t + 2 k} ^ {\mathrm{low}} (i) \right\| _ {2}},\tag{6}
$$

where � indexes tokens, and $s _ { t } ( i )$ measures the cosine similarit<sub>y</sub> between two most recent full-u<sub>p</sub>date low-fre<sub>q</sub>uenc<sub>y</sub> features $\hat { \pmb { z } } _ { t } ^ { \mathrm { l o w } }$ and $\hat { \boldsymbol { z } } _ { t + 2 k } ^ { \mathrm { l o w } }$ at token �. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/6b3d369797052f21e29c400591decbfc34cdf2604200a4bded9f82889eb82c4d.jpg)



Fig. 3. Computation procedure example of the temporal frequency-decoupled purification. At the current timestep �, both low- and high-frequency components of $\hat { \boldsymbol { z } } _ { t + 1 }$ per<sup>f</sup>orm a <sup>f</sup>u<sup>ll DiT</sup> up<sup>d</sup>a<sup>t</sup>e. <sup>L</sup>ow-<sup>f</sup>requency <sup>f</sup>ea<sup>t</sup>ures are e<sup>fi</sup>c<sup>i</sup>en<sup>tl</sup>y preserve<sup>d</sup> v<sup>i</sup>a cac<sup>h</sup>e-reuse-correc<sup>ti</sup>on over a <sup>2</sup>� <sup>ti</sup>mes<sup>t</sup>ep <sup>i</sup>n<sup>t</sup>erva<sup>l</sup>, w<sup>hil</sup>e <sup>hi</sup>g<sup>h</sup>-<sup>f</sup>requency <sup>f</sup>ea<sup>t</sup>ures are eficiently modeled and purified via cache-reuse-forecast over a � timestep interval. At timestep � − �, the low-frequency component is replaced by its reused and corrected version.


Based on this tem<sub>p</sub>oral consistenc<sub>y</sub> score in the low-fre<sub>q</sub>uenc<sub>y</sub> band<sub>,</sub> the binar correction mask is then constructed as: 

$$
\pmb {M} _ {t} (i) = \mathbb {I} \big [ \pmb {s} _ {t} (i) <   \tau_ {\mathrm{low}} \big ],\tag{7}
$$

where �[⋅] denotes the indicator function, which e uals 1 if the condition is satisfied and 0 otherwise. $\tau _ { \mathrm { l o w } }$ denotes a re-defined similarit threshold. The binar<sub>y</sub> mask $\pmb { M } _ { t }$ is refreshed onl<sub>y</sub> when a new full-u<sub>p</sub>date state becomes available and then kept fixed over the subsequent skipped 2� interval<sub>,</sub> rather than bein<sub>g</sub> recursivel<sub>y</sub> u<sub>p</sub>dated at ever<sub>y</sub> reverse ste<sub>p</sub>. In this wa<sub>y,</sub> at the ski<sub>pp</sub>ed timeste<sub>p</sub>s<sub>,</sub> selectivel<sub>y</sub> ex<sub>p</sub>licit corrections based on in<sub>p</sub>ut <sub>p</sub>riors are a<sub>pp</sub>lied onl<sub>y</sub> to tokens with relativel<sub>y</sub> lower tem<sub>p</sub>oral consistenc <sub>,</sub> while hi hl consistent tokens are directl reused from cache. 

This update admits an equivalent optimization objective under a bi nary mask assumption: 

$$
\hat {z} _ {t - 1} ^ {\mathrm{low}} = \arg \min _ {\hat {z}} \left\| \hat {z} - \hat {z} _ {t} ^ {\mathrm{low}} \right\| _ {2} ^ {2} + \lambda \left\| \boldsymbol {M} _ {t} \odot \left(\hat {z} - z _ {a d v} ^ {\mathrm{low}}\right) \right\| _ {2} ^ {2},\tag{8}
$$

which balances tem<sub>p</sub>oral consistenc<sub>y</sub> with selective adherence to the input prior. 

Through this cache-reuse-correct strategy, the low-frequency features can hi<sub>g</sub>hl<sub>y p</sub>reserve <sub>g</sub>lobal structural coherence while avoidin<sub>g</sub> unnecessar<sub>y</sub> full DiT u<sub>p</sub>dates. B<sub>y</sub> ex<sub>p</sub>licitl<sub>y</sub> accountin<sub>g</sub> for token-level tem<sub>p</sub>oral stabilit<sub>y,</sub> FEAP-DiT achieves a <sub>p</sub>rinci<sub>p</sub>led trade-of between lon<sub>g</sub>-interval reuse and <sub>p</sub>urification reliabilit<sub>y,</sub> naturall<sub>y</sub> com<sub>p</sub>lementin the more d namic hi h-fre uenc modelin described next. 

## 3.2.2. High-frequency temporal prediction

Hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents of DiT intermediate features ca<sub>p</sub>ture fine- rained details and constitute the main carriers of adversarial <sub>p</sub>erturbations. Com<sub>p</sub>ared with their low-fre<sub>q</sub>uenc<sub>y</sub> counter<sub>p</sub>arts<sub>,</sub> the<sub>y</sub> are more sensitive to the <sub>p</sub>erturbations and exhibit limited lon<sub>g</sub>- ran<sub>g</sub>e tem<sub>p</sub>oral stabilit<sub>y</sub> alon<sub>g</sub> the reverse <sub>p</sub>rocess<sub>,</sub> makin<sub>g</sub> direct reuse over ski<sub>pp</sub>ed intervals unsuitable due to error accumulation and fi-<sup>d</sup>e<sup>lit</sup>y <sup>d</sup>egra<sup>d</sup>a<sup>ti</sup>on. <sup>N</sup>ever<sup>th</sup>e<sup>l</sup>ess, pr<sup>i</sup>or s<sup>t</sup>u<sup>di</sup>es <sup>[12] i</sup>n<sup>di</sup>ca<sup>t</sup>e <sup>th</sup>a<sup>t hi</sup>g<sup>h</sup>- frequency features preserve short-term temporal continuity across adjacent reverse timeste<sub>p</sub>s of DiT<sub>,</sub> su<sub>gg</sub>estin<sub>g</sub> that their local evolution remains re ular to be estimated b an a ro riate short-ran e redictor. 

Motivated b<sub>y</sub> these <sub>p</sub>ro<sub>p</sub>erties<sub>,</sub> FEAP-DiT <sub>p</sub>erforms full DiT u<sub>p</sub>dates for hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> features more fre<sub>q</sub>uentl<sub>y,</sub> $\mathrm { i . e . , }$ every � t<sup>i</sup>mesteps, while estimatin intermediate states under a cache-reuse-forecast scheme based on reviousl cached re resentations. This desi n aims to substantiall<sub>y</sub> im<sub>p</sub>rove DiT inference eficienc<sub>y</sub> while enablin<sub>g,</sub> as far as ossible<sub>,</sub> accurate reconstruction of fine- rained details and efective su<sub>pp</sub>ression of adversarial <sub>p</sub>erturbations. A suitable short-ran<sub>g</sub>e <sub>p</sub>redictor is then re<sub>q</sub>uired. Linear inter<sub>p</sub>olation is insuficient because it is onl<sub>y</sub> a first-order a<sub>pp</sub>roximation that models the local evolution with a constant slope, whereas the reverse trajector of hi h-frequenc components is generally nonlinear, as it can be jointly afected by denoising dynamics and fine-<sub>g</sub>rained structural reconstruction. Therefore<sub>,</sub> we ado<sub>p</sub>t a Hermite-based <sub>p</sub>redictor<sub>,</sub> which <sub>p</sub>rovides a hi<sub>g</sub>her-order a<sub>pp</sub>roximation of the local tem<sub>p</sub>oral d namics. B usin multi<sub>p</sub>le cached full-u<sub>p</sub>date states and their discrete diferences<sub>,</sub> it can better fit the local tem oral trend and curvature of the high-frequency trajectory. 

S<sub>p</sub>ecificall<sub>y,</sub> $\hat { \boldsymbol { z } } _ { t } ^ { h i g h }$ is still obtained from the most recent DiT u<sub>p</sub>date and fre<sub>q</sub>uenc<sub>y</sub> decou<sub>p</sub>lin<sub>g</sub>. To ski<sub>p</sub> the full DiT com<sub>p</sub>utation at the subsequent t<sup>i</sup>mestep �-<sup>1</sup>, a <sup>H</sup>erm<sup>i</sup>te-po<sup>l</sup>ynom<sup>i</sup>a<sup>l</sup> pre<sup>di</sup>ctor <sup>i</sup>s use<sup>d</sup> to approx<sup>i</sup>- mate the trajectory of high-frequency features at each frequency-domain location. Let $\hat { z } _ { l , t - 1 } ^ { \mathrm { h i g h } }$ denote the estimated hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> feature value at <sup>f</sup>requency <sup>l</sup>ocat<sup>i</sup>on � an<sup>d</sup> norma<sup>li</sup>ze<sup>d</sup> t<sup>i</sup>me coor<sup>di</sup>nate $n _ { t } \in [ - 1 , 1 ]$ . We model it as 

$$
\hat {\boldsymbol {z}} _ {l, t - 1} ^ {\mathrm{high}} = \sum_ {j = 0} ^ {m} h _ {l, t, j} \operatorname{He} _ {j} (n _ {t}),\tag{9}
$$

where He(⋅) is the �th Hermite polynomial and $h _ { l , t , j }$ are the <sub>p</sub>ol<sub>y</sub>nomial coeficients to be estimated for each location �. 

In FEAP-DiT<sub>,</sub> a second-order Hermite model $( m = 2 )$ is em<sub>p</sub>lo<sub>y</sub>ed to ca<sub>p</sub>ture the local tem<sub>p</sub>oral evolution of hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> features<sub>,</sub> re<sub>q</sub>uir-<sup>i</sup>ng <sup>th</sup>ree recen<sup>t</sup> cac<sup>h</sup>e<sup>d f</sup>u<sup>ll</sup>-up<sup>d</sup>a<sup>t</sup>e s<sup>t</sup>a<sup>t</sup>es separa<sup>t</sup>e<sup>d b</sup>y � <sup>ti</sup>mes<sup>t</sup>eps. For each fre uenc -domain location the hi h-fre uenc features at timesteps $t , t + k$ and $t + 2 k ,$ , name<sup>l</sup>y $\left\{ \hat { z } _ { l , t } ^ { \mathrm { h i g h } } , \hat { z } _ { l , t + k } ^ { \mathrm { h i g h } } , \hat { z } _ { l , t + 2 k } ^ { \mathrm { h i g h } } \right\}$ are taken as the three recent cached states from consecutive full DiT u dates. To estimate the <sub>p</sub>ol<sub>y</sub>nomial coeficients without additional DiT inference<sub>,</sub> we reuse them and construct discrete diference o<sub>p</sub>erators that re<sub>p</sub>resent the function value and a<sub>pp</sub>roximate its first- and second-order tem<sub>p</sub>oral derivatives along the reverse trajectory: 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/3766e631556c826077322ac997d9261a2c5f209875b5c58dff5dc1ae17a84d16.jpg)



Fig. 4. Relevance distribution across diferent DiT-ControlNet layers when us-<sup>i</sup>ng <sup>C</sup>anny e<sup>d</sup>ge maps as con<sup>t</sup>ro<sup>l</sup> s<sup>i</sup>gna<sup>l</sup>s. <sup>F</sup>o<sup>ll</sup>ow<sup>i</sup>ng <sup>th</sup>e pro<sup>t</sup>oco<sup>l i</sup>n <sup>[14]</sup>, <sup>th</sup>e ana<sup>l</sup>ys<sup>i</sup>s <sup>i</sup>s per<sup>f</sup>orme<sup>d</sup> on <sup>th</sup>e <sup>Pi</sup>x<sup>A</sup>r<sup>t</sup>-� arc<sup>hit</sup>ec<sup>t</sup>ure. <sup>Hi</sup>g<sup>h</sup>er re<sup>l</sup>evance va<sup>l</sup>ues <sup>i</sup>n dicate la ers that are more im ortant for incor oratin control conditions.


$$
\Delta^ {0} (\hat {\mathbf {z}} _ {l, t} ^ {\mathrm{high}}) = \hat {\mathbf {z}} _ {l, t} ^ {\mathrm{high}},\tag{10}
$$

$$
\Delta^ {1} (\hat {\pmb {z}} _ {l, t} ^ {\mathrm{high}}) = \hat {\pmb {z}} _ {l, t} ^ {\mathrm{high}} - \hat {\pmb {z}} _ {l, t + k} ^ {\mathrm{high}},\tag{11}
$$

$$
\Delta^ {2} (\hat {\boldsymbol {z}} _ {l, t} ^ {\text { high }}) = \left(\hat {\boldsymbol {z}} _ {l, t} ^ {\text { high }} - \hat {\boldsymbol {z}} _ {l, t + k} ^ {\text { high }}\right) - \left(\hat {\boldsymbol {z}} _ {l, t + k} ^ {\text { high }} - \hat {\boldsymbol {z}} _ {l, t + 2 k} ^ {\text { high }}\right).\tag{12}
$$

The <sub>p</sub>ol nomial coeficients $h _ { l , t } = \{ h _ { l , t , 0 } , h _ { l , t , 1 } , h _ { l , t , 2 } \}$ are then determined b<sub>y</sub> matchin<sub>g</sub> these zeroth-<sub>,</sub> first-<sub>,</sub> and second-order discrete differences $\{ \Delta ^ { 0 } , \Delta ^ { 1 } , \Delta ^ { 2 } \}$ to the function value<sub>,</sub> first derivative<sub>,</sub> and second derivative of the Hermite basis at $n _ { t } .$ This ields a linear s stem whose closed-form solution <sub>g</sub>ives the <sub>p</sub>ol<sub>y</sub>nomial coeficients for each fre<sub>q</sub>uenc<sub>y</sub>-domain location: 

$$
\left[ \begin{array}{c c c} \mathrm{He} _ {0} (n _ {t}) & \mathrm{He} _ {1} (n _ {t}) & \mathrm{He} _ {2} (n _ {t}) \\ \mathrm{He} _ {0} ^ {\prime} (n _ {t}) & \mathrm{He} _ {1} ^ {\prime} (n _ {t}) & \mathrm{He} _ {2} ^ {\prime} (n _ {t}) \\ \mathrm{He} _ {0} ^ {\prime \prime} (n _ {t}) & \mathrm{He} _ {1} ^ {\prime \prime} (n _ {t}) & \mathrm{He} _ {2} ^ {\prime \prime} (n _ {t}) \end{array} \right] \left[ \begin{array}{c} h _ {l, t, 0} \\ h _ {l, t, 1} \\ h _ {l, t, 2} \end{array} \right] = \left[ \begin{array}{c} \Delta^ {0} (\hat {\mathbf {z}} _ {l, t} ^ {\text {high}}) \\ \Delta^ {1} (\hat {\mathbf {z}} _ {l, t} ^ {\text {high}}) \\ \Delta^ {2} (\hat {\mathbf {z}} _ {l, t} ^ {\text {high}}) \end{array} \right].\tag{13}
$$

Once estimated<sub>,</sub> the fitted Hermite ol nomial uni uel characterizes the local high-frequency trajectory and can be evaluated at intermediate timeste<sub>p</sub>s to <sub>p</sub>roduce the <sub>p</sub>redicted hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents. The short-term <sub>p</sub>rediction desi<sub>g</sub>n enables hi<sub>g</sub>hl<sub>y</sub> eficient su<sub>pp</sub>ression of adversarial <sub>p</sub>erturbations without full DiT com<sub>p</sub>utation at all timeste<sub>p</sub>s. 

## 3.3. Eficient control-aware refinement

Althou<sub>g</sub>h the cache-then-forecast strate<sub>gy</sub> reduces com<sub>p</sub>utation b<sub>y</sub> modelin<sub>g</sub> hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> d<sub>y</sub>namics in DiT<sub>, p</sub>rediction deviations ma<sub>y</sub> still occur<sub>,</sub> leadin<sub>g</sub> to misali<sub>g</sub>nment of fine-<sub>g</sub>rained structures with the ori<sub>g</sub>inal ima<sub>g</sub>e. Such deviations are harmful to adversarial <sub>p</sub>urification<sub>,</sub> where local structural fidelit<sub>y</sub> is critical. This motivates an ex<sub>p</sub>licit mechanism that fuses fine- rained structural riors to constrain hi h fre<sub>q</sub>uenc<sub>y</sub> features durin<sub>g</sub> the reverse <sub>p</sub>rocess. 

<sup>I</sup>nsp<sup>i</sup>re<sup>d b</sup>y prev<sup>i</sup>ous con<sup>t</sup>ro<sup>l</sup>-gu<sup>id</sup>e<sup>d</sup> genera<sup>ti</sup>on <sup>f</sup>ramewor<sup>k</sup>s <sup>[23</sup>,<sup>24</sup>, 33], auxiliar structural riors, such as ed e cues (e. ., Cann and HED) associated with hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> features<sub>,</sub> are introduced to <sub>g</sub>uide detail refinement and structural consistenc<sub>y</sub> durin<sub>g</sub> the reverse <sub>p</sub>rocess. However<sub>,</sub> naivel<sub>y</sub> incor<sub>p</sub>oratin<sub>g</sub> ControlNet-st<sub>y</sub>le branches at all DiT la<sub>y</sub>- ers incurs substantial overhead<sub>,</sub> ofsettin<sub>g</sub> the eficienc<sub>y g</sub>ains of fre-<sub>q</sub>uenc<sub>y</sub> decou<sub>p</sub>lin<sub>g p</sub>aradi<sub>g</sub>m. To address this issue<sub>,</sub> we <sub>p</sub>ro<sub>p</sub>ose an Eficient Control-Aware Refinement strate<sub>gy</sub> that selectivel<sub>y</sub> activates control computation based on layer- and token-level relevance priors. 

We first uantif the contribution of each control block to both eneration ualit and control accurac via the ControlNet Relevance Score (CRS). Followin<sub>g</sub> [14], CRS is obtained via la<sub>y</sub>er-wise ablation on a full DiT-ControlNet architecture where the im act of removin indiv<sup>id</sup>ua<sup>l</sup> con<sup>t</sup>ro<sup>l bl</sup>oc<sup>k</sup>s <sup>i</sup>s measure<sup>d</sup> us<sup>i</sup>ng <sup>FID [34] f</sup>or <sup>i</sup>mage <sup>fid</sup>e<sup>lit</sup>y an<sup>d</sup> Hausdorf Distance [35] for structural control. A hi her CRS indicates a more critical role of the corres<sub>p</sub>ondin<sub>g</sub> la<sub>y</sub>er in <sub>p</sub>reservin<sub>g</sub> visual <sub>q</sub>ualit<sub>y</sub> and control fidelit<sub>y</sub>. As illustrated in Fi<sub>g</sub>. 4<sub>,</sub> the relevance scores increase in the earl<sub>y</sub> la<sub>y</sub>ers and <sub>g</sub>raduall<sub>y</sub> decrease in dee<sub>p</sub>er la<sub>y</sub>ers. The control block insertion <sub>p</sub>ositions ado<sub>p</sub>ted b<sub>y</sub> FEAP-DiT are indicated by black numerals. Guided by this relevance prior, FEAP-DiT inserts control blocks onl<sub>y</sub> at la<sub>y</sub>ers with hi<sub>g</sub>her CRS values<sub>,</sub> while omittin<sub>g</sub> low-contribution la ers. This constitutes the first ste toward an eficient control branch that maintains structural consistenc with reduced computation. 

Be<sub>y</sub>ond la<sub>y</sub>er selection<sub>,</sub> FEAP-DiT further ex<sub>p</sub>loits the s<sub>p</sub>arsit<sub>y</sub> of hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> control si<sub>g</sub>nals at the token level<sub>,</sub> and the internal o<sub>p</sub>- erations of the inserted control branch for each la<sub>y</sub>er are shown in the eficient control-aware block at the bottom of Fi<sub>g</sub>. 2. Ed<sub>g</sub>e-ali<sub>g</sub>ned and structurall<sub>y</sub> salient re<sub>g</sub>ions tend to corres<sub>p</sub>ond to tokens with lar<sub>g</sub>e activation ma<sub>g</sub>nitudes in the control branch. S<sub>p</sub>ecificall<sub>y,</sub> FEAP-DiT focuses control com<sub>p</sub>utation on hi<sub>g</sub>h-ener<sub>gy</sub> tokens<sub>,</sub> measured b<sub>y</sub> their $\pmb { { \mathcal { L } } _ { 1 } } \mathbf { { - } } \mathbf { n o r m }$ [36]. Dur<sup>i</sup>ng t<sup>h</sup>e <sup>fi</sup>rst <sup>i</sup>n<sup>f</sup>erence step, eac<sup>h</sup> se<sup>l</sup>ecte<sup>d</sup> CRS-cr<sup>i</sup>t<sup>i</sup>ca<sup>l</sup> la<sub>y</sub>er com<sub>p</sub>utes and caches conditional token features for all s<sub>p</sub>atial <sub>p</sub>ositions. In subse<sub>q</sub>uent reverse timeste<sub>p</sub>s<sub>,</sub> control com<sub>p</sub>utation is onl<sub>y</sub> restricted to the top-�% cached tokens with the largest $\mathcal { L } _ { 1 }$ -norms, corres<sub>p</sub>ondin<sub>g</sub> to re<sub>g</sub>ions with salient hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> local control cues<sub>,</sub> while the remainin<sub>g</sub> tokens reuse cached control features from the <sub>p</sub>revious timestep: 

$$
\mathbf{Q}_{\text{update}} = \operatorname *{arg  max}_{S\subset \{1,\ldots ,N\} ,|S| = n}\sum_{i\in S}\| \boldsymbol {u}_{i}\|_{1},  n = \lfloor Q\% \cdot N\rfloor ,\tag{14}
$$

where $\pmb { u } _ { i }$ denotes the cached conditional token feature at s<sub>p</sub>atial index $i , N$ is the total number of tokens<sub>,</sub> and $\mathbf { Q } _ { \mathrm { u p d a t e } }$ re<sub>p</sub>resents the index set of the top-�% tokens selected for control update corresponding to the informative details. 

B<sub>y</sub> focusin<sub>g</sub> control com<sub>p</sub>utation on structurall<sub>y</sub> informative reions and CRS-critical la ers FEAP-DiT achieves eficient controlaware refinement that <sub>p</sub>reserves ed<sub>g</sub>e ali<sub>g</sub>nment and fine-<sub>g</sub>rained structural consistenc<sub>y</sub> with minimal overhead. This desi<sub>g</sub>n com<sub>p</sub>lements the fre<sub>q</sub>uenc<sub>y</sub>-decou<sub>p</sub>led <sub>p</sub>urification <sub>p</sub>aradi<sub>g</sub>m b<sub>y</sub> im<sub>p</sub>osin<sub>g</sub> structural constraints on otential deviation of hi h-fre uenc redictions. 

## 3.4. Text-guided latent semantic constraint

To introduce an auxiliar<sub>y</sub> semantic constraint that is theoreticall<sub>y</sub> favorable to adversarial urification in the latent s ace FEAP-DiT further incor<sub>p</sub>orates weak text <sub>g</sub>uidance. Unlike text-to-ima<sub>g</sub>e <sub>g</sub>eneration where text acts as a dominant condition<sub>,</sub> textual uidance in FEAP-DiT is used to <sub>g</sub>entl<sub>y</sub> re<sub>g</sub>ularize <sub>g</sub>lobal semantics via inter<sub>p</sub>olation between conditional and unconditional <sub>p</sub>redictions at the full DiT reverse ste<sub>p</sub>s. Let $\varnothing$ denote the null-text embeddin<sub>g</sub> associated with an em<sub>p</sub>t<sub>y</sub> text input and � denote the semantic text embedding that describes the input at a coarse semantic level. The inter<sub>p</sub>olated text condition is defined as 

$$
\tilde {c} = \xi c + (1 - \xi) \emptyset ,\tag{15}
$$

and the corres<sub>p</sub>ondin<sub>g p</sub>urification <sub>p</sub>rocess of FEAP-DiT under weak textual <sub>g</sub>uidance can be written as 

$$
\mathcal {F} _ {\theta} \big (\boldsymbol {z} _ {T}, T, \tilde {\boldsymbol {c}} \big) = \mathcal {F} _ {\theta} \big (\boldsymbol {z} _ {T}, T, \xi \boldsymbol {c} + (1 - \xi) \emptyset \big),\tag{16}
$$

where $\xi > 0$ is set close to 0 to favor the null-text branch<sub>,</sub> enforcin<sub>g</sub> weak textual <sub>g</sub>uidance. B<sub>y</sub> ex<sub>p</sub>licitl<sub>y</sub> retainin<sub>g</sub> the null text <sub>p</sub>art<sub>,</sub> FEAP-DiT reduces excessive de<sub>p</sub>endence on semantic <sub>p</sub>rom<sub>p</sub>ts and <sub>p</sub>reserves the dominant contribution of the fre<sub>q</sub>uenc<sub>y</sub>-decou<sub>p</sub>led <sub>p</sub>urification and control-aware refinement mechanisms. 

From a theoretical <sub>p</sub>ers<sub>p</sub>ective<sub>,</sub> the benefit of text-<sub>g</sub>uided latent s<sub>p</sub>ace for adversarial urification can be formulated within a continuoustime stochastic framework<sub>,</sub> modelin<sub>g</sub> attack and <sub>p</sub>urification as cou<sub>p</sub>led forward-backward stochastic diferential e uations. In this view adversarial attacks are modeled as <sub>g</sub>radient-driven forward d<sub>y</sub>namics ma<sub>p</sub>- p<sup>i</sup>ng $\textbf { \em x t o } \pmb { x } _ { a d v } ,$ while urification corres onds to a score- uided reverse process that reconstructs $\hat { \boldsymbol { x } } _ { 0 } .$ Let $\mathcal { A } _ { 0 : T }$ and $B _ { 0 : T }$ denote the joint path distributions of the attack and purification trajectories, respectively. Adversarial urification is then characterized b the purification risk  defined as the Kullback-Leibler (KL) diver<sub>g</sub>ence between these two distributions: 

$$
\mathcal {R} = \mathrm{KL} \left(\mathcal {B} _ {0, T} \| \mathcal {A} _ {0, T}\right) + \mathbb {E} _ {\mathcal {B} _ {0, T}} [ \mathrm{KL} (\mathcal {B} _ {1: T - 1 | 0, T} \| \mathcal {A} _ {1: T - 1 | 0, T}) ].\tag{17}
$$

The lower bound of  admits the followin<sub>g</sub> form: 

$$
\begin{array}{r l} & {\mathcal {R} \geq \mathrm{KL} \left(\mathcal {B} _ {0, T} \| \mathcal {A} _ {0, T}\right) = \mathrm{KL} \left(p (\hat {\boldsymbol {x}} _ {0}, \boldsymbol {x} _ {\mathrm{adv}}) \| p (\boldsymbol {x}, \boldsymbol {x} _ {\mathrm{adv}})\right)} \\ & {\quad = \frac {1}{2} \mathbb {E} _ {\boldsymbol {x} _ {\mathrm{adv}}} [ \| \nabla \log p (\boldsymbol {x} _ {\mathrm{adv}}) \| _ {2} ^ {2} \sigma^ {2} \Delta t ] - \mathrm{KL} \left(p (\boldsymbol {x} _ {\mathrm{adv}}) \| p (\boldsymbol {x})\right),} \end{array}\tag{18}
$$

which reveals that <sub>p</sub>urification <sub>q</sub>ualit<sub>y</sub> is determined b<sub>y</sub> two factors: (i) the smoothness of the adversarial score function, quantified by ‖∇ log $p \big ( \pmb { x } _ { \mathrm { a d v } } \big ) \| _ { 2 } ^ { 2 } ;$ ; (ii) the distributional discrepancy between adversarial and ori<sub>g</sub>inal sam<sub>p</sub>les. 

First a lar er KL diver ence between clean and adversarial distributions reduces <sub>p</sub>urification risk. However<sub>,</sub> in <sub>p</sub>ixel s<sub>p</sub>ace<sub>,</sub> adversarial <sub>p</sub>erturbations induce onl<sub>y</sub> subtle local chan<sub>g</sub>es<sub>,</sub> leadin<sub>g</sub> to substantial distributional overla<sub>p</sub> and limited se<sub>p</sub>arabilit<sub>y</sub> between $p ( { \pmb x } )$ and $p ( \pmb { x } _ { a d v } ) .$ B contrast<sub>,</sub> o eratin in a text- uided multi-modal latent s ace makes <sub>p</sub>urification more semanticall<sub>y</sub> structured<sub>,</sub> so that adversarial <sub>p</sub>erturbations<sub>,</sub> thou<sub>g</sub>h visuall<sub>y</sub> subtle<sub>,</sub> become more distin<sub>g</sub>uishable in the shared ima<sub>g</sub>e-text re<sub>p</sub>resentation<sub>,</sub> thereb<sub>y</sub> increasin<sub>g</sub> the diver<sub>g</sub>ence between �(�|�̃) and $p ( z _ { a d v } | \tilde { c } )$ 

Second<sub>, p</sub>urification in the text-<sub>g</sub>uided latent s<sub>p</sub>ace benefits from a smoother score landsca<sub>p</sub>e. Com<sub>p</sub>ared with the hi<sub>g</sub>h-dimensional <sub>p</sub>ixel space, where ∇ log $p \big ( \boldsymbol { \mathbf { x } } _ { \mathrm { a d v } } \big )$ ma<sub>y</sub> exhibit shar<sub>p p</sub>eaks and lar<sub>g</sub>e $\scriptstyle { \mathcal { L } } _ { 2 } -$ norms<sub>,</sub> the com ressed multi-modal latent re resentation is semanti call<sub>y</sub> ali<sub>g</sub>ned throu<sub>g</sub>h ima<sub>g</sub>e-text <sub>p</sub>retrainin<sub>g, y</sub>ieldin<sub>g</sub> smoother score $\nabla \log p \big ( z _ { \mathrm { a d v } } | \tilde { c } \big )$ )<sub>. Consequent</sub>l<sub>y, text-gui</sub>d<sub>e</sub>d <sub>a</sub>d<sub>versaria</sub>l <sub>puri</sub>fi<sub>cation in t</sub>h<sub>e</sub> latent s<sub>p</sub>ace <sub>p</sub>rovides a theoreticall<sub>y</sub> more suitable s<sub>p</sub>ace b<sub>y</sub> introducin<sub>g</sub> semantic re<sub>g</sub>ularization and im<sub>p</sub>rovin<sub>g</sub> distributional se<sub>p</sub>arabilit<sub>y</sub>. 

## 4. Experiments

## 4.1. Experimental setup

## 4.1.1. Datasets and model configurations

We evaluate our <sub>p</sub>ro<sub>p</sub>osed FEAP-DiT on two widel<sub>y</sub> used benchmarks with diferent ima<sub>g</sub>e resolutions, CIFAR-10 [15] and Ima<sub>g</sub>eNet-1K [16]. <sup>F</sup>o<sup>ll</sup>ow<sup>i</sup>ng <sup>th</sup>e se<sup>tti</sup>ngs <sup>i</sup>n pr<sup>i</sup>or wor<sup>k</sup>s <sup>[9</sup>,<sup>11</sup>,<sup>21</sup>,<sup>37]</sup>, ro<sup>b</sup>us<sup>t</sup>ness eva<sup>l</sup>uation is directl<sub>y</sub> conducted on the CIFAR-10 test set and on 10<sub>,</sub>000 ima<sub>g</sub>es randoml sam<sub>p</sub>led from the Ima eNet-1K validation set in each run. 

All ex<sub>p</sub>eriments are conducted in a trainin<sub>g</sub>-a<sub>g</sub>nostic manner usin<sub>g</sub> <sub>p</sub>re-trained models. PixArt-� [13] is ado<sub>p</sub>ted as the DiT backbone, toge<sup>th</sup>er w<sup>ith</sup> a pre-<sup>t</sup>ra<sup>i</sup>ne<sup>d VAE [38] f</sup>or <sup>i</sup>mage enco<sup>di</sup>ng an<sup>d d</sup>eco<sup>di</sup>ng, and a T5 text encoder [39] to enable urification in a multi-modal latent s<sub>p</sub>ace. For structural refinement<sub>,</sub> we directl<sub>y</sub> em<sub>p</sub>lo<sub>y</sub> the released RelaCtrl [14] control branch to determine the insertion locations of control blocks. On the backbone ath FEAP-DiT follows our im roved fre<sub>q</sub>uenc<sub>y</sub>-decou<sub>p</sub>led <sub>p</sub>urification <sub>p</sub>aradi<sub>g</sub>m<sub>,</sub> where low-fre<sub>q</sub>uenc<sub>y</sub> features are s<sub>p</sub>arsel<sub>y</sub> reused with sli<sub>g</sub>ht correction<sub>,</sub> while hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> features are u<sub>p</sub>dated more fre<sub>q</sub>uentl<sub>y</sub> and <sub>p</sub>redicted at intermediate ste<sub>p</sub>s. On the control <sub>p</sub>ath<sub>,</sub> our <sub>p</sub>ro<sub>p</sub>osed token-selective u<sub>p</sub>date strate<sub>gy</sub> is ado<sub>p</sub>ted<sub>,</sub> recom<sub>p</sub>utin<sub>g</sub> tokens associated with fine-<sub>g</sub>rained structures and reusin<sub>g</sub> cached features for the rest. 

The total number of difusion timeste<sub>p</sub>s is set to $T = 6 0 _ { \mathrm { i } }$ <sub>,</sub> followin<sub>g</sub> the <sup>d</sup>e<sup>f</sup>au<sup>lt</sup> reverse samp<sup>li</sup>ng s<sup>t</sup>ra<sup>t</sup>egy o<sup>f Pi</sup>x<sup>A</sup>r<sup>t</sup>-�. <sup>I</sup>n <sup>th</sup>e <sup>DiT l</sup>a<sup>t</sup>en<sup>t</sup> space, we uniforml<sub>y</sub> define the inner 25% of the fre<sub>q</sub>uenc<sub>y</sub> s<sub>p</sub>ectrum as the lowfre<sub>q</sub>uenc<sub>y</sub> re<sub>g</sub>ion<sub>,</sub> while the remainin<sub>g</sub> com<sub>p</sub>onents are treated as hi<sub>g</sub>hfre<sub>q</sub>uenc<sub>y</sub>. For low-fre<sub>q</sub>uenc<sub>y</sub> features<sub>,</sub> full u<sub>p</sub>dates are <sub>p</sub>erformed with a timeste interval $2 k = 6$ and intermediate ste s reuse cached features w<sup>i</sup>t<sup>h</sup> exp<sup>li</sup>c<sup>i</sup>t correct<sup>i</sup>on, w<sup>h</sup>ere t<sup>h</sup>e correct<sup>i</sup>on <sup>h</sup>yper-parameter � <sup>i</sup>s <sup>fi</sup>xe<sup>d</sup> to 0.05 and token-wise stabilit<sub>y</sub> is measured b<sub>y</sub> cosine similarit<sub>y</sub> with th h ld $\tau _ { l o w } = 0 . 9$ . Hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> features are full<sub>y</sub> u<sub>p</sub>dated ever<sub>y</sub> $k = 3$ ste<sub>p</sub>s and <sub>p</sub>redicted at intermediate ste<sub>p</sub>s usin<sub>g</sub> a second-order Hermite <sub>p</sub>ol<sub>y</sub>nomial. For control-aware refinement<sub>,</sub> we ado<sub>p</sub>t the CRS confi uration from RelaCtrl and select the to 8 la ers with the hi hest CRS va<sup>l</sup>ues <sup>[14]</sup>, app<sup>l</sup>y<sup>i</sup>ng a <sup>t</sup>o<sup>k</sup>en-se<sup>l</sup>ec<sup>ti</sup>ve up<sup>d</sup>a<sup>t</sup>e s<sup>t</sup>ra<sup>t</sup>egy <sup>th</sup>a<sup>t</sup> recompu<sup>t</sup>es only the top 20% tokens with the largest $\mathcal { L } _ { 1 }$ -norm. For the text-<sub>g</sub>uided semantic constraints<sub>,</sub> the textual descri<sub>p</sub>tions are automaticall<sub>y g</sub>enera<sup>t</sup>e<sup>d b</sup>y <sup>D</sup>eep<sup>S</sup>ee<sup>k</sup>-<sup>V3</sup>.<sup>1 [40] i</sup>n a<sup>d</sup>vance an<sup>d th</sup>e <sup>i</sup>n<sup>t</sup>erpo<sup>l</sup>a<sup>ti</sup>on coe<sup>fi</sup>c<sup>i</sup>en<sup>t</sup> � is set to 0.15. To further stabilize purification, full DiT updates are also <sub>p</sub>erformed durin<sub>g</sub> the first and last few reverse ste<sub>p</sub>s. 

## 4.1.2. Attack settings

We evaluate all defenses under stron ada tive attacks in both $\scriptstyle { \mathcal { L } } _ { \infty }$ and  threat models. S<sub>p</sub>ecificall<sub>y</sub>, we consider PGD [41], BPDA [42], and AutoAttack (AA) [43], with expectation over transformations (EOT) a lied to PGD and BPDA to handle stochastic or non-diferentiable com<sub>p</sub>onents. PGD+EOT and BPDA+EOT are run for 20 iterations with 10 EOT sam<sub>p</sub>les <sub>p</sub>er <sub>g</sub>radient estimate to balance attack stren<sub>g</sub>th and efficienc<sub>y</sub>. AA is executed in its standard confi<sub>g</sub>uration<sub>,</sub> includin<sub>g</sub> APGD-CE<sub>,</sub> APGD-DLR<sub>,</sub> FAB<sub>,</sub> and S<sub>q</sub>uare Attack. The <sub>p</sub>erturbation bud<sub>g</sub>ets are set to $\epsilon = 8 / 2 5 5$ for $\scriptstyle { \mathcal { L } } _ { \infty }$ attacks on CIFAR-10, �=4/255 for $\scriptstyle { \mathcal { L } } _ { \infty }$ attacks on <sup>I</sup>mage<sup>N</sup>et-<sup>1K</sup>, an<sup>d</sup> $\epsilon = 0 . 5$ for $ { \mathcal { L } } _ { 2 }$ attacks on both datasets. The attack ste<sub>p</sub> size is fixed to 0.007. 

## 4.1.3. Evaluation metrics

We evaluate defense erformance usin both clean and robust accuracy, jointly characterizing the trade-of between preserving performance on beni<sub>g</sub>n in<sub>p</sub>uts and enhancin<sub>g</sub> robustness of tar<sub>g</sub>et DNNs under adversarial attacks. Be<sub>y</sub>ond classification accurac<sub>y,</sub> we assess eficienc<sub>y</sub> in terms of <sub>p</sub>arameter count<sub>,</sub> inference latenc<sub>y,</sub> and com<sub>p</sub>utational com-<sub>p</sub>lexit<sub>y,</sub> thereb<sub>y p</sub>rovidin<sub>g</sub> a more com<sub>p</sub>rehensive evaluation of <sub>p</sub>ractical a<sub>pp</sub>licabilit<sub>y</sub>. To further examine the fidelit<sub>y</sub> of <sub>p</sub>urified ima<sub>g</sub>es<sub>,</sub> we ad-<sup>diti</sup>ona<sup>ll</sup>y repor<sup>t</sup> s<sup>t</sup>an<sup>d</sup>ar<sup>d</sup> <sup>i</sup>mage qua<sup>lit</sup>y me<sup>t</sup>r<sup>i</sup>cs, <sup>i</sup>nc<sup>l</sup>u<sup>di</sup>ng <sup>LPIPS</sup> <sup>[44]</sup>, <sup>SSIM [45]</sup>, an<sup>d PSNR</sup>, w<sup>hi</sup>c<sup>h</sup> quan<sup>tif</sup>y percep<sup>t</sup>ua<sup>l</sup> s<sup>i</sup>m<sup>il</sup>ar<sup>it</sup>y, s<sup>t</sup>ruc<sup>t</sup>ura<sup>l</sup> consistenc<sub>y,</sub> and the distortion between the <sub>p</sub>urified ima<sub>g</sub>e and the clean reference<sub>,</sub> res<sub>p</sub>ectivel<sub>y</sub>. To<sub>g</sub>ether<sub>,</sub> these metrics <sub>p</sub>rovide a more com<sub>p</sub>lete view of the <sub>p</sub>ractical efectiveness of adversarial <sub>p</sub>urification from the <sub>p</sub>ers<sub>p</sub>ectives of robustness<sub>,</sub> eficienc<sub>y,</sub> and visual fidelit<sub>y</sub>. 

## 4.2. Main results

This section <sub>p</sub>resents a com<sub>p</sub>rehensive evaluation of FEAP-DiT across multi<sub>p</sub>le attack settin<sub>g</sub>s and diferent classifiers. We s<sub>y</sub>stematicall<sub>y</sub> com-<sub>p</sub>are FEAP-DiT with state-of-the-art DAP baselines in terms of adversarial robustness<sub>,</sub> inference eficienc<sub>y,</sub> and <sub>p</sub>erce<sub>p</sub>tual <sub>q</sub>ualit<sub>y</sub> of <sub>p</sub>urified ima<sub>g</sub>es<sub>,</sub> hi<sub>g</sub>hli<sub>g</sub>htin<sub>g</sub> the efectiveness of fre<sub>q</sub>uenc<sub>y</sub>-decou<sub>p</sub>led <sub>p</sub>urification <sub>p</sub>aradi m and eficient control-aware refinement. 

## 4.2.1. Baselines

We com<sub>p</sub>are FEAP-DiT with several re<sub>p</sub>resentative DAP methods<sub>,</sub> <sup>i</sup>nc<sup>l</sup>u<sup>di</sup>ng <sup>GDMP [9]</sup> w<sup>ith</sup> spa<sup>ti</sup>a<sup>l</sup> gu<sup>id</sup>ance <sup>d</sup>ur<sup>i</sup>ng <sup>th</sup>e reverse process, ADBM [11] <sup>b</sup>ase<sup>d</sup> on a <sup>di</sup>rect reverse <sup>b</sup>r<sup>id</sup>ge, OSCP [24] emp<sup>l</sup>oy<sup>i</sup>ng <sup>l</sup>atent consistenc<sub>y</sub> models with a U-Net denoisin<sub>g</sub> backbone<sub>,</sub> and Fre<sub>q</sub>Pure <sup>[21]</sup>, w<sup>hi</sup>c<sup>h</sup> a<sup>d</sup>op<sup>t</sup>s a s<sup>i</sup>mp<sup>l</sup>er <sup>f</sup>requency-<sup>d</sup>ecompos<sup>iti</sup>on s<sup>t</sup>ra<sup>t</sup>egy. 

In addition<sub>,</sub> for inference eficienc<sub>y</sub> anal<sub>y</sub>sis<sub>,</sub> we include architectures re<sup>l</sup>ate<sup>d</sup> to t<sup>h</sup>e <sup>FEAP</sup>-<sup>DiT f</sup>ramewor<sup>k</sup>, name<sup>l</sup>y t<sup>h</sup>e van<sup>ill</sup>a <sup>Pi</sup>x<sup>A</sup>rt-� <sup>b</sup>ac<sup>kb</sup>one, <sup>Pi</sup>x<sup>A</sup>rt-� equ<sup>i</sup>ppe<sup>d</sup> w<sup>i</sup>t<sup>h C</sup>ontro<sup>lN</sup>et at a<sup>ll l</sup>ayers, an<sup>d R</sup>e<sup>l</sup>a<sup>C</sup>tr<sup>l</sup> for controllable ima<sub>g</sub>e <sub>g</sub>eneration task. 

## 4.2.2. Robustness under white-box attacks

White-box attacks assume full access to the tar et classifier<sub>,</sub> includin its architecture and arameters<sub>,</sub> enablin adversaries to levera e exact or a<sub>pp</sub>roximate <sub>g</sub>radients to o<sub>p</sub>timize adversarial <sub>p</sub>erturbations. In our ex<sub>p</sub>erimental evaluation<sub>,</sub> we ado<sub>p</sub>t a diverse set of widel<sub>y</sub> used architectures as tar et models includin WideResNet-28-10 (WRN-28- 10) [46] WRN 70 16 R N t 50 [47] ViT B/16 [48] d S i B [49] Table 1 re<sub>p</sub>orts the robustness <sub>p</sub>erformance of FEAP-DiT in com<sub>p</sub>arison with re<sub>p</sub>resentative DAP baselines under white-box attack settin<sub>g</sub>s on CIFAR-10 and Ima<sub>g</sub>eNet-1K. Some results of the com<sub>p</sub>arison methods in 


Table 1



Classification accurac<sub>y</sub> (%) of DAP methods on CIFAR-10 and Ima<sub>g</sub>eNet-1K with clean data and under white-box attacks. The best result for each settin<sub>g</sub> is highlighted in bold and the underlined results indicate the second-best performances.


<table><tr><td rowspan="2">Target DNNs</td><td rowspan="2">Purification</td><td colspan="6">Attack on CIFAR-10 dataset</td><td colspan="6">Attack on ImageNet-1K dataset</td></tr><tr><td>Clean</td><td><eq>PGD\_L_{\infty}</eq></td><td><eq>PGD\_L_{2}</eq></td><td><eq>AA\_L_{\infty}</eq></td><td><eq>AA\_L_{2}</eq></td><td>BPDA</td><td>Clean</td><td><eq>PGD\_L_{\infty}</eq></td><td><eq>PGD\_L_{2}</eq></td><td><eq>AA\_L_{\infty}</eq></td><td><eq>AA\_L_{2}</eq></td><td>BPDA</td></tr><tr><td rowspan="6">WRN-28-10</td><td>No Defense</td><td>92.10</td><td>0.89</td><td>3.25</td><td>0.36</td><td>2.28</td><td>5.11</td><td>73.72</td><td>0.34</td><td>2.64</td><td>0.03</td><td>0.25</td><td>1.68</td></tr><tr><td>GDMP [9]</td><td>77.02</td><td>67.64</td><td>69.48</td><td>65.54</td><td>66.50</td><td>71.83</td><td>65.74</td><td>44.63</td><td>46.92</td><td>46.27</td><td>46.94</td><td>50.08</td></tr><tr><td>ADBM [11]</td><td>81.29</td><td>68.16</td><td>73.97</td><td>65.36</td><td>68.89</td><td>78.21</td><td>67.92</td><td>47.13</td><td>49.82</td><td>48.45</td><td>50.37</td><td>51.18</td></tr><tr><td>OSCP [24]</td><td>81.51</td><td>69.70</td><td>75.12</td><td>62.19</td><td>72.61</td><td>75.93</td><td>67.25</td><td>48.57</td><td>44.28</td><td>47.46</td><td>47.19</td><td>51.74</td></tr><tr><td>FreqPure [21]</td><td>84.72</td><td>73.25</td><td>76.79</td><td>70.12</td><td>74.96</td><td>77.82</td><td>68.36</td><td>52.15</td><td>55.24</td><td>50.27</td><td>54.02</td><td>56.26</td></tr><tr><td>FEAP-DiT</td><td>84.47</td><td>74.82</td><td>79.28</td><td>69.87</td><td>76.39</td><td>79.82</td><td>69.28</td><td>54.29</td><td>58.14</td><td>52.17</td><td>57.56</td><td>58.25</td></tr><tr><td rowspan="6">WRN-70-16</td><td>No Defense</td><td>93.53</td><td>0.68</td><td>8.68</td><td>2.25</td><td>4.56</td><td>6.85</td><td>74.29</td><td>0.72</td><td>3.47</td><td>0.11</td><td>0.38</td><td>2.37</td></tr><tr><td>GDMP [9]</td><td>80.28</td><td>72.53</td><td>73.31</td><td>67.39</td><td>68.18</td><td>76.37</td><td>69.21</td><td>48.71</td><td>50.63</td><td>48.24</td><td>49.13</td><td>51.14</td></tr><tr><td>ADBM [11]</td><td>85.06</td><td>69.83</td><td>76.23</td><td>68.81</td><td>70.24</td><td>79.84</td><td>71.33</td><td>56.72</td><td>60.05</td><td>54.73</td><td>54.96</td><td>56.81</td></tr><tr><td>OSCP [24]</td><td>82.17</td><td>67.48</td><td>76.03</td><td>66.89</td><td>71.43</td><td>74.21</td><td>69.35</td><td>48.89</td><td>56.70</td><td>50.29</td><td>53.34</td><td>57.03</td></tr><tr><td>FreqPure [21]</td><td>87.11</td><td>73.43</td><td>79.60</td><td>73.12</td><td>74.55</td><td>79.57</td><td>72.41</td><td>60.25</td><td>63.11</td><td>54.39</td><td>59.52</td><td>61.67</td></tr><tr><td>FEAP-DiT</td><td>87.75</td><td>75.68</td><td>80.29</td><td>74.92</td><td>76.41</td><td>80.86</td><td>72.93</td><td>62.19</td><td>63.90</td><td>56.96</td><td>62.01</td><td>63.73</td></tr><tr><td rowspan="6">ResNet-50</td><td>No Defense</td><td>94.24</td><td>0.00</td><td>19.73</td><td>0.59</td><td>0.12</td><td>3.32</td><td>76.96</td><td>0.21</td><td>9.27</td><td>0.67</td><td>0.08</td><td>3.67</td></tr><tr><td>GDMP [9]</td><td>79.12</td><td>72.77</td><td>73.13</td><td>68.42</td><td>69.71</td><td>76.96</td><td>68.80</td><td>48.24</td><td>49.41</td><td>47.97</td><td>48.28</td><td>50.78</td></tr><tr><td>ADBM [11]</td><td>81.83</td><td>75.05</td><td>77.73</td><td>69.89</td><td>71.25</td><td>79.48</td><td>72.21</td><td>55.54</td><td>58.13</td><td>49.25</td><td>53.06</td><td>57.32</td></tr><tr><td>OSCP [24]</td><td>82.98</td><td>73.19</td><td>71.28</td><td>64.24</td><td>76.24</td><td>80.13</td><td>69.29</td><td>50.21</td><td>50.18</td><td>49.49</td><td>53.96</td><td>56.74</td></tr><tr><td>FreqPure [21]</td><td>80.86</td><td>74.69</td><td>77.34</td><td>72.00</td><td>74.21</td><td>80.07</td><td>72.03</td><td>59.77</td><td>61.54</td><td>55.90</td><td>58.32</td><td>61.82</td></tr><tr><td>FEAP-DiT</td><td>86.73</td><td>76.14</td><td>80.28</td><td>74.29</td><td>76.03</td><td>81.89</td><td>72.75</td><td>62.33</td><td>63.13</td><td>56.68</td><td>61.58</td><td>65.02</td></tr><tr><td rowspan="6">ViT-B/16</td><td>No Defense</td><td>94.73</td><td>2.15</td><td>36.86</td><td>0.00</td><td>0.39</td><td>0.92</td><td>85.52</td><td>1.56</td><td>13.83</td><td>0.24</td><td>2.87</td><td>16.10</td></tr><tr><td>GDMP [9]</td><td>82.73</td><td>74.26</td><td>75.38</td><td>72.13</td><td>73.57</td><td>80.67</td><td>70.36</td><td>50.14</td><td>50.19</td><td>45.58</td><td>47.21</td><td>52.80</td></tr><tr><td>ADBM [11]</td><td>86.68</td><td>77.63</td><td>81.01</td><td>71.49</td><td>75.25</td><td>83.41</td><td>71.95</td><td>54.34</td><td>55.03</td><td>49.19</td><td>52.14</td><td>56.48</td></tr><tr><td>OSCP [24]</td><td>84.94</td><td>70.43</td><td>75.08</td><td>75.13</td><td>70.25</td><td>80.86</td><td>69.76</td><td>55.25</td><td>54.68</td><td>53.19</td><td>58.42</td><td>60.04</td></tr><tr><td>FreqPure [21]</td><td>86.57</td><td>79.24</td><td>80.24</td><td>74.84</td><td>78.38</td><td>85.01</td><td>72.43</td><td>58.92</td><td>60.16</td><td>56.77</td><td>58.28</td><td>62.20</td></tr><tr><td>FEAP-DiT</td><td>88.46</td><td>81.21</td><td>83.37</td><td>76.36</td><td>82.64</td><td>84.70</td><td>73.25</td><td>62.76</td><td>64.50</td><td>60.18</td><td>63.34</td><td>65.85</td></tr><tr><td rowspan="6">Swin-B</td><td>No Defense</td><td>94.37</td><td>3.17</td><td>24.63</td><td>0.15</td><td>0.81</td><td>2.72</td><td>88.68</td><td>7.52</td><td>16.95</td><td>2.38</td><td>4.79</td><td>15.93</td></tr><tr><td>GDMP [9]</td><td>82.65</td><td>75.81</td><td>77.14</td><td>73.93</td><td>76.84</td><td>81.06</td><td>72.79</td><td>53.07</td><td>54.18</td><td>50.58</td><td>53.83</td><td>53.56</td></tr><tr><td>ADBM [11]</td><td>86.37</td><td>77.17</td><td>81.29</td><td>72.27</td><td>80.45</td><td>83.89</td><td>73.65</td><td>56.72</td><td>59.15</td><td>51.25</td><td>58.01</td><td>55.38</td></tr><tr><td>OSCP [24]</td><td>85.19</td><td>70.57</td><td>72.39</td><td>73.25</td><td>78.53</td><td>81.86</td><td>71.46</td><td>58.73</td><td>56.21</td><td>55.02</td><td>60.17</td><td>61.59</td></tr><tr><td>FreqPure [21]</td><td>87.58</td><td>79.45</td><td>80.40</td><td>75.49</td><td>79.37</td><td>83.14</td><td>73.28</td><td>60.22</td><td>63.67</td><td>59.03</td><td>62.21</td><td>63.69</td></tr><tr><td>FEAP-DiT</td><td>88.35</td><td>82.35</td><td>84.52</td><td>78.65</td><td>80.28</td><td>84.89</td><td>77.23</td><td>65.02</td><td>67.35</td><td>63.17</td><td>65.99</td><td>67.36</td></tr><tr><td colspan="2">Average Gain of FEAP-DiT</td><td>-</td><td>+1.96</td><td>+2.43</td><td>+1.65</td><td>+1.47</td><td>+0.91</td><td>-</td><td>+2.88</td><td>+2.66</td><td>+2.49</td><td>+3.40</td><td>+2.84</td></tr></table>

Table 1 are re orted from their ori inal ublished a ers. The remainin<sub>g</sub> ex<sub>p</sub>erimental results<sub>,</sub> includin<sub>g</sub> those of our <sub>p</sub>ro<sub>p</sub>osed FEAP-DiT<sub>,</sub> are avera<sub>g</sub>ed over 10 runs. Across a total of 50 white-box evaluation scenarios, FEAP-DiT achieves the best or near-best performance in the majority of cases consistentl demonstratin a favorable trade-of between clean accurac<sub>y</sub> and adversarial robustness across diferent datasets and model backbones. 

On CIFAR-10 FEAP-DiT attains the best results in 21 out of 25 attack scenarios and ranks second in the remainin<sub>g</sub> 4<sub>,</sub> with the lar<sub>g</sub>est avera<sub>g</sub>e <sub>g</sub>ain under $\mathrm { P G D } _ { - } \mathcal { L } _ { 2 }$ (+2.43%). On ImageNet-1K, FEAP-DiT achieves the to<sub>p p</sub>erformance in all 25 scenarios<sub>,</sub> and the lar<sub>g</sub>est avera<sub>g</sub>e imrovement occurs under $\mathsf { \mathbf { A } A } \_ { \mathcal { L } _ { 2 } }$ (+3.40%). In contrast GDMP ields relativel close but consistentl inferior results across attacks<sub>,</sub> which ali<sub>g</sub>ns with its indiscriminate <sub>p</sub>ixel-s<sub>p</sub>ace ali<sub>g</sub>nment to the adversarial in<sub>p</sub>ut durin<sub>g p</sub>urification<sub>;</sub> conse<sub>q</sub>uentl<sub>y,</sub> it does not achieve an<sub>y</sub> best or second-best case. ADBM ma<sub>p</sub>s difused adversarial sam<sub>p</sub>les back toward the clean distribution<sub>, y</sub>et its lack of ex<sub>p</sub>licit fine-<sub>g</sub>rained structure restoration limits robustness <sub>g</sub>ains. OSCP benefits from control <sub>p</sub>riors<sub>,</sub> but its one-ste sam lin can induce noticeable fluctuations across settin s reflectin reduced stabilit . Fre Pure is the closest com etitor to FEAP-DiT. However<sub>,</sub> it overlooks the distinct tem<sub>p</sub>oral d<sub>y</sub>namics of lowand hi h-fre<sub>q</sub>uenc features across the reverse ste<sub>p</sub>s<sub>,</sub> relies on a sim<sub>p</sub>le low-fre<sub>q</sub>uenc<sub>y</sub> swa<sub>p</sub> and overl<sub>y</sub> trusts reverse-ste<sub>p g</sub>eneration for hi<sub>g</sub>hfre uenc details without control-aware refinement. Collectivel <sub>,</sub> these factors ex<sub>p</sub>lain wh<sub>y</sub> FEAP-DiT exhibits the most <sub>p</sub>ronounced and consistent su<sub>p</sub>eriorit under white-box attacks across datasets and classifier backbones. 

We visualize three re<sub>p</sub>resentative ima<sub>g</sub>es from Ima<sub>g</sub>eNet-1K validation set and a<sub>pp</sub>l<sub>y</sub> PGD $\scriptstyle { \mathcal { L } } _ { \infty }$ attacks a<sub>g</sub>ainst ResNet-50. Fi<sub>g</sub>. 5 <sub>p</sub>resents the attention ma<sub>p</sub>s extracted before the final full<sub>y</sub> connected la<sub>y</sub>er of 

ResNet-50 for the ori inal adversarial and urified ima es with FEAP-DiT. As observed<sub>,</sub> adversarial <sub>p</sub>erturbations severel<sub>y</sub> disru<sub>p</sub>t the discriminative feature re<sub>p</sub>resentations used for classification<sub>,</sub> efectivel<sub>y</sub> underminin the model’s inference lo ic and divertin attention to irrelevant re ions. FEAP-DiT restores attention to the correct semantic re ions b su<sub>pp</sub>ressin<sub>g</sub> adversarial <sub>p</sub>erturbations concentrated in hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents. Meanwhile<sub>,</sub> it <sub>p</sub>reserves <sub>g</sub>lobal semantic structure and recovers fine-<sub>g</sub>rained feature details<sub>,</sub> thereb<sub>y</sub> enablin<sub>g</sub> correct classification. 

## 4.2.3. Robustness under black-box attacks

Black-box attacks assume no access to the tar et classifier’s archi tecture or <sub>p</sub>arameters<sub>,</sub> and adversarial sam<sub>p</sub>les are crafted on a known surro ate model b ex loitin their transferabilit . In our black-box transfer ex<sub>p</sub>eriments<sub>,</sub> adversarial <sub>p</sub>erturbations for CIFAR-10 are <sub>g</sub>enerated on ResNet-50 as the surro ate model and then transferred to the same set of tar<sub>g</sub>et classifiers used in the white-box evaluation<sub>,</sub> excludin<sub>g</sub> ResNet-50 itself to avoid redundant evaluation. For Ima eNet-1K<sub>,</sub> adversarial <sub>p</sub>erturbations are instead <sub>g</sub>enerated on ViT-B/16 as the surro<sub>g</sub>ate model and transferred to the corres<sub>p</sub>ondin<sub>g</sub> tar<sub>g</sub>et classifiers<sub>,</sub> excludin<sub>g</sub> ViT-B/16 for the same reason<sub>,</sub> so as to better evaluate cross-architecture transfer robustness under a transformer-based surro<sub>g</sub>ate model. S<sub>p</sub>ecificall <sub>,</sub> we ado t $\mathrm { P G D } \_ { c _ { \infty } }$ for CIFAR-10 and AutoAttack $\scriptstyle { \mathcal { L } } _ { \infty }$ for Ima eNet-1K. To ensure consistenc<sub>y</sub> with the white-box settin<sub>g,</sub> Tables 2 and 3 re<sub>p</sub>ort the <sub>q</sub>uantitative <sub>p</sub>erformance of FEAP-DiT a<sub>g</sub>ainst re<sub>p</sub>resentative DAP baselines on CIFAR-10 and Ima eNet-1K under black-box transfer attacks<sub>,</sub> res ectivel . 

Black-box transfer attacks <sub>g</sub>enerall<sub>y y</sub>ield sli<sub>g</sub>htl<sub>y</sub> hi<sub>g</sub>her robust accurac than white-box attacks under the same settin s<sub>,</sub> reflectin the reduced attack threat due to limited attacker knowled e with the 

Table 3 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/d70f8bfeb50387bfd985e10fc8ad4cf4ba3f9318fd49dff57fe1583e86816546.jpg)



Fig. 5. ResNet-50 attention maps for three selected images from the ImageNet-1K test set under $\mathrm { P G D } _ { - } \mathcal { L } _ { \infty }$ attack. The first column shows the clean ima<sub>g</sub>es<sub>,</sub> the second column <sub>p</sub>resents the corres<sub>p</sub>ondin<sub>g</sub> adversarial sam<sub>p</sub>les and the third column dis la s the ima es urified b FEAP-DiT. The blue bars at the bottom of each ima<sub>g</sub>e indicate the to<sub>p</sub>-3 <sub>p</sub>redicted classes and their corres<sub>p</sub>ondin<sub>g</sub> confidence scores.


exce<sub>p</sub>tion of the ViT-to-Swin-B transfer case. FEAP-DiT achieves the best <sub>p</sub>erformance in all ei<sub>g</sub>ht black-box evaluation settin<sub>g</sub>s. On CIFAR-10<sub>,</sub> FEAP-DiT delivers the hi<sub>g</sub>hest <sub>p</sub>erformance on WRN-70-16 with an avera e improvement of +2.20%, whereas on Ima eNet-1K the maximum average improvement of +2.48% is achieved on WRN-28-10. Notabl<sub>y,</sub> across both white-box and black-box settin<sub>g</sub>s<sub>,</sub> FEAP-DiT consistentl<sub>y</sub> exhibits sli<sub>g</sub>htl<sub>y</sub> lar<sub>g</sub>er avera<sub>g</sub>e im<sub>p</sub>rovements on Ima<sub>g</sub>eNet-1K than on CIFAR-10. This trend can be attributed to the hi<sub>g</sub>her ima<sub>g</sub>e resolution and the increased im<sub>p</sub>ortance of fine-<sub>g</sub>rained feature details in Ima<sub>g</sub>eNet-1K<sub>,</sub> where fre<sub>q</sub>uenc<sub>y</sub>-aware modelin<sub>g</sub> and control-<sub>g</sub>uided refinement are articularl beneficial. 

## 4.2.4. Eficiency analysis

We <sub>p</sub>erform an eficienc<sub>y</sub> com<sub>p</sub>arison of FEAP-DiT a<sub>g</sub>ainst DAP baselines under the adversarial urification task. All methods are evaluated on two NVIDIA RTX 5090 GPUs usin bfloat16 recision and a batch size of 1<sub>,</sub> and each runtime is measured over 10 re<sub>p</sub>eated runs. The testin<sub>g</sub> resolution is set to 256 for Ima eNet-1K<sub>,</sub> whereas the native resolution 32 is used for CIFAR-10. Because these methods are based on diferent sam<sub>p</sub>lin<sub>g p</sub>aradi<sub>g</sub>ms<sub>,</sub> the number of timeste<sub>p</sub>s is not strictl<sub>y</sub> unified across methods. Instead each method is evaluated under its standard d d tti Th f T bl 4 i i t d d t fl t th <sub>p</sub>ractical <sub>p</sub>urification eficienc<sub>y</sub> of diferent methods rather than a <sub>p</sub>ure l t b h k d id ti l t Th ti l i T bl 4 are com<sub>p</sub>ared onl<sub>y</sub> within the same dataset settin<sub>g</sub>. 


Table 2



Robust accurac (%) of diferent DAP methods on CIFAR-10 under black-box $\mathrm { P G D } \_ { \infty }$ attack. Adversarial sam<sub>p</sub>les are <sub>g</sub>enerated on a ResNet-50 surro ate model and transferred to diferent tar et mod els. The best result for each settin is hi hli hted in bold and al values are avera<sub>g</sub>ed over 10 runs. The underlined result indicate the second-best <sub>p</sub>erformance.


<table><tr><td rowspan="2">DAP Method</td><td colspan="4">Target Classifier</td></tr><tr><td>WRN-28-10</td><td>WRN-70-16</td><td>ViT-B/16</td><td>Swin-B</td></tr><tr><td>No Defense</td><td>19.37</td><td>25.63</td><td>32.15</td><td>27.67</td></tr><tr><td>GDMP</td><td>68.21</td><td>71.92</td><td>76.06</td><td>76.92</td></tr><tr><td>ADBM</td><td>70.46</td><td><eq>\underline{73.81}</eq></td><td><eq>\underline{79.29}</eq></td><td>78.34</td></tr><tr><td>OSCP</td><td>70.13</td><td>69.24</td><td>72.28</td><td>74.39</td></tr><tr><td>FreqPure</td><td><eq>\underline{74.09}</eq></td><td>73.47</td><td>79.06</td><td><eq>\underline{80.20}</eq></td></tr><tr><td>FEAP-DiT</td><td><eq>\underline{75.84}</eq>(+1.75)</td><td><eq>\underline{76.01}</eq>(+2.20)</td><td><eq>\underline{81.11}</eq>(+1.82)</td><td><eq>\underline{82.01}</eq>(+1.81)</td></tr></table>


Robust accurac<sub>y</sub> (%) of diferent DAP methods on Ima<sub>g</sub>eNet-1K under black-box $\mathsf { A A } \_ { \mathsf { C } _ { \infty } }$ attack. Adversarial sam les are enerated on a ViT-B/16 surro<sub>g</sub>ate model and transferred to diferent tar<sub>g</sub>et models. The best result for each settin is hi hli hted in bold and al values are avera<sub>g</sub>ed over 10 runs. The underlined result indicates the second-best erformance.


<table><tr><td rowspan="2">DAP Method</td><td colspan="4">Target Classifier</td></tr><tr><td>WRN-28-10</td><td>WRN-70-16</td><td>ResNet-50</td><td>Swin-B</td></tr><tr><td>No Defense</td><td>10.26</td><td>17.41</td><td>16.80</td><td>8.03</td></tr><tr><td>GDMP</td><td>47.02</td><td>52.31</td><td>51.72</td><td>48.35</td></tr><tr><td>ADBM</td><td>49.35</td><td>55.87</td><td>54.29</td><td>52.98</td></tr><tr><td>OSCP</td><td>46.23</td><td>50.44</td><td>51.60</td><td>51.53</td></tr><tr><td>FreqPure</td><td>51.77</td><td>55.18</td><td>57.46</td><td>54.37</td></tr><tr><td>FEAP-DiT</td><td>54.25(+2.48)</td><td>58.10(+2.23)</td><td>59.06(+1.60)</td><td>56.34(+1.97)</td></tr></table>

## Table 4


Eficienc<sub>y</sub> com<sub>p</sub>arison with DAP baselines in terms of inference runtime <sub>p</sub>er ima<sub>g</sub>e on CIFAR-10 and Ima<sub>g</sub>eNet-1K. The best result for each dataset is hi hli hted in bold and the underlined result indicates the second-best <sub>p</sub>erformance.


<table><tr><td>Method</td><td>Dataset</td><td>Timestep T</td><td>Runtime (s)</td></tr><tr><td>GDMP</td><td>ImageNet-1K</td><td>250</td><td>12.75± 0.05</td></tr><tr><td>GDMP</td><td>CIFAR-10</td><td>250</td><td>1.38 ± 0.02</td></tr><tr><td>ADBM</td><td>ImageNet-1K</td><td>150</td><td>9.91± 0.04</td></tr><tr><td>ADBM</td><td>CIFAR-10</td><td>150</td><td>0.86 ± 0.02</td></tr><tr><td>OSCP</td><td>ImageNet-1K</td><td>20</td><td>0.74 ± 0.02</td></tr><tr><td>OSCP</td><td>CIFAR-10</td><td>20</td><td>0.09 ± 0.01</td></tr><tr><td>FreqPure</td><td>ImageNet-1K</td><td>200</td><td>5.25 ± 0.03</td></tr><tr><td>FreqPure</td><td>CIFAR-10</td><td>200</td><td>0.57 ± 0.02</td></tr><tr><td>FEAP-DiT</td><td>ImageNet-1K</td><td>60</td><td>3.37 ± 0.03</td></tr><tr><td>FEAP-DiT</td><td>CIFAR-10</td><td>60</td><td>0.40 ± 0.01</td></tr></table>

As re<sub>p</sub>orted in Table 4<sub>,</sub> DAP methods exhibit diferent eficiencies due to their architectural desi<sub>g</sub>ns and sam<sub>p</sub>lin<sub>g</sub> strate<sub>g</sub>ies. GDMP and ADBM rel on dense multi-ste denoisin and therefore incur substantial com<sub>p</sub>utational overhead. In <sub>p</sub>articular<sub>,</sub> GDMP is further slowed down b<sub>y</sub> com<sub>p</sub>utin<sub>g</sub> the distance between the <sub>p</sub>urified ima<sub>g</sub>e and the in<sub>p</sub>ut adversarial ima e at each timeste and incor oratin it into the radient u date<sub>,</sub> resultin in lon er inference time. Conse uentl <sub>,</sub> GDMP and ADBM require approximate<sup>l</sup>y 12.75s an<sup>d</sup> 9.91s per image on ImageNet-1K<sub>,</sub> and 1.38s and 0.86s er ima e on CIFAR-10<sub>,</sub> res ectivel . Fre Pure alleviates the sam<sub>p</sub>lin<sub>g</sub> cost b<sub>y</sub> o<sub>p</sub>eratin<sub>g</sub> in the fre<sub>q</sub>uenc<sub>y</sub> domain<sub>,</sub> but still de<sub>p</sub>ends on multi<sub>p</sub>le difusion ste<sub>p</sub>s<sub>,</sub> leadin<sub>g</sub> to a runtime of around 5.25s <sub>p</sub>er ima<sub>g</sub>e on Ima<sub>g</sub>eNet-1K and 0.57s <sub>p</sub>er ima<sub>g</sub>e on CIFAR-10. 


Table 5



Architectural eficienc<sub>y</sub> anal<sub>y</sub>sis of FEAP-DiT and related DiTbased models with the followin<sub>g</sub> units for three metrics: Parameters (M) Com lexit (GFLOPs) and Inference Time er Image (s). The results of FEAP-DiT are highlighted in bold.


<table><tr><td>Method</td><td>Parameters</td><td>Complexity</td><td>Inference Time</td></tr><tr><td>PixArt-α [13]</td><td>611.15</td><td>542.56</td><td><eq>6.43 \pm 0.02</eq></td></tr><tr><td>w/ ControlNet</td><td>+294.34(+48.16%)</td><td>+270.57(+49.87%)</td><td><eq>+2.42 \pm 0.03</eq>(+26.78%)</td></tr><tr><td>RelaCtrl [14]</td><td>+45.15(+7.38%)</td><td>+46.71(+8.61%)</td><td><eq>+1.04 \pm 0.01</eq>(+6.30%)</td></tr><tr><td>FEAP-DiT</td><td>+28.66(+5.91%)</td><td>-79.25(-15.61%)</td><td><eq>-0.36 \pm 0.01</eq>(-5.60%)</td></tr></table>

In contrast<sub>,</sub> FEAP-DiT ado<sub>p</sub>ts a DiT backbone with stacked transformer blocks and control blocks<sub>,</sub> which would be <sub>p</sub>rohibitivel<sub>y</sub> ex<sub>p</sub>ensive if full<sub>y</sub> com<sub>p</sub>uted at ever<sub>y</sub> reverse ste<sub>p</sub>. B<sub>y</sub> ex<sub>p</sub>licitl<sub>y</sub> decou<sub>p</sub>lin<sub>g</sub> lowand hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents and ski<sub>pp</sub>in<sub>g</sub> most full DiT com<sub>p</sub>utations durin<sub>g</sub> inference<sub>,</sub> to<sub>g</sub>ether with selectivel<sub>y</sub> insertin<sub>g</sub> control blocks and u<sub>p</sub>datin<sub>g</sub> onl<sub>y</sub> tokens associated with hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> features in the control branch<sub>,</sub> FEAP-DiT substantiall<sub>y</sub> reduces inference cost while maintainin<sub>g p</sub>urification fidelit<sub>y,</sub> achievin<sub>g</sub> a runtime of a<sub>pp</sub>roximatel<sub>y</sub> 3.37s <sub>p</sub>er ima<sub>g</sub>e on Ima<sub>g</sub>eNet-1K and 0.40s <sub>p</sub>er ima<sub>g</sub>e on CIFAR-10. B<sub>y</sub> com arison OSCP attains the lowest latenc b distillin the difusion <sub>p</sub>rocess into a sin<sub>g</sub>le-ste<sub>p</sub> U-Net inference via latent consistenc<sub>y</sub> models<sub>,</sub> tradin<sub>g</sub> iterative <sub>p</sub>rocess for extreme eficienc<sub>y</sub>. Althou<sub>g</sub>h FEAP-DiT does not match the s<sub>p</sub>eed of OSCP<sub>,</sub> it remains faster than most multi-ste<sub>p</sub> DAP methods and more eficient than a DiT architecture e<sub>q</sub>ui<sub>pp</sub>ed with control branch<sub>,</sub> demonstratin<sub>g</sub> a favorable eficienc<sub>y</sub>-robustness tradeof. 

We further consider several architectures structurall<sub>y</sub> related to <sup>FEAP</sup>-<sup>DiT</sup>, <sup>i</sup>nc<sup>l</sup>u<sup>di</sup>ng t<sup>h</sup>e van<sup>ill</sup>a <sup>Pi</sup>x<sup>A</sup>rt-�, <sup>Pi</sup>x<sup>A</sup>rt-� w<sup>i</sup>t<sup>h f</sup>u<sup>ll</sup>-<sup>l</sup>ayer <sup>C</sup>ontrolNet and RelaCtrl for controllable ima e eneration. All methods are evaluated on two NVIDIA RTX 5090 GPUs usin bfloat16 <sub>p</sub>recision<sub>,</sub> a resolution of 512<sub>,</sub> a batch size of 1<sub>,</sub> and 60 timeste<sub>p</sub>s. All re<sub>p</sub>orted latenc<sub>y</sub> values are measured over 10 re<sub>p</sub>eated runs. Table 5 focuses on the architectural eficienc anal sis of related DiT-based eneration task rather than difusion-based adversarial <sub>p</sub>urification. Accordin<sub>g</sub>l<sub>y,</sub> it serves a diferent <sub>p</sub>ur<sub>p</sub>ose from Table 4 and the latenc<sub>y</sub> results in the two tables are not intended for direct numerical com<sub>p</sub>arison. 

As shown in Table $^ { 5 , }$ e ui in PixArt-� with full-la er ControlNet incurs substantial overhead<sub>,</sub> renderin<sub>g</sub> dense control inte<sub>g</sub>ration ineficient. Com<sub>p</sub>ared with RelaCtrl<sub>,</sub> FEAP-DiT im<sub>p</sub>roves eficienc<sub>y</sub> b<sub>y</sub> insertin<sub>g</sub> control blocks onl<sub>y</sub> at a more limited set of selected la<sub>y</sub>ers<sub>,</sub> resultin<sub>g</sub> in merel<sub>y</sub> a 5.91% increase in <sub>p</sub>arameters. Moreover<sub>,</sub> fre<sub>q</sub>uenc<sub>y</sub> decou-<sub>p</sub>lin<sub>g</sub> enables FEAP-DiT to ski<sub>p</sub> most full DiT com<sub>p</sub>utations<sub>,</sub> while the s<sub>p</sub>arse <sub>p</sub>rocessin<sub>g</sub> strate<sub>gy</sub> in the control branch activates onl<sub>y</sub> informative tokens. To<sub>g</sub>ether<sub>,</sub> these desi<sub>g</sub>ns reduce the com<sub>p</sub>utational com<sub>p</sub>lexit<sub>y</sub> b<sub>y</sub> 15.61% and achieve 5.6% lower inference latenc<sub>y</sub> than the vanilla <sup>Pi</sup>x<sup>A</sup>r<sup>t</sup>-�, <sup>d</sup>emons<sup>t</sup>ra<sup>ti</sup>ng <sup>th</sup>e <sup>f</sup>avora<sup>bl</sup>e e<sup>fi</sup>c<sup>i</sup>ency-per<sup>f</sup>ormance <sup>t</sup>ra<sup>d</sup>e-o<sup>f</sup> of FEAP-DiT. 

## 4.2.5. Perceptual quality evaluation

Qualitative visualizations demonstrate that FEAP-DiT efectively su<sub>pp</sub>resses adversarial <sub>p</sub>erturbations while <sub>p</sub>reservin<sub>g</sub> semantic consistenc<sub>y</sub> and fine-<sub>g</sub>rained structural details. As illustrated in Fig. $^ { 6 , }$ GDMP overl<sub>y</sub> relies on minimizin<sub>g</sub> the distance to adversarial in<sub>p</sub>uts durin<sub>g p</sub>urification<sub>,</sub> which leads to residual <sub>p</sub>erturbations and noticeable blurrin<sub>g</sub> artifacts. ADBM constructs a direct reverse brid<sub>g</sub>e toward the natural data manifold and removes <sub>p</sub>erturbations more a<sub>gg</sub>ressivel<sub>y</sub>. However<sub>,</sub> due to the absence of ex<sub>p</sub>licit <sub>p</sub>riors<sub>,</sub> it often fails to <sub>p</sub>reserve local details faithfull<sub>y,</sub> resultin<sub>g</sub> in semantic deviations such as distorted object arts or s urious structures, as observed in the head of the sea<sub>g</sub>ull in the first exam<sub>p</sub>le from Fi<sub>g</sub>. 6. Fre<sub>q</sub>Pure retains low-fre<sub>q</sub>uenc<sub>y</sub> structural content while reconstructin<sub>g</sub> hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com onents urel throu h the reverse rocess. Without additional 


(a)



(b)



(c)



(d)



(e)



(f)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/15b38662fc51f0d1fe477af882f21325f8742fb04b27320b778218fd27703ae4.jpg)



Fig. 6. Qualitative comparison of adversarial purification results on selected Ima<sub>g</sub>eNet sam<sub>p</sub>les. Adversarial sam<sub>p</sub>les are <sub>g</sub>enerated usin<sub>g</sub> $\mathrm { P G D } \_ { c _ { \infty } }$ threat model. (a) Ground-truth ima<sub>g</sub>es, (b) adversarial samples, and purified results obtained b<sub>y</sub> (c) GDMP, (d) ADBM, (e) FreqPure, and (f) the proposed FEAP-DiT.


## Table 6


Perce<sub>p</sub>tual <sub>q</sub>ualit<sub>y</sub> evaluation of adversarial <sub>p</sub>urification methods on Ima eNet-1K with PGD $\scriptstyle { \mathcal { L } } _ { \infty }$ white-box attack. SSIM (↑) LPIPS (↓) and PSNR (↑) are reported under diferent classifier backbones, where hi<sub>g</sub>her SSIM<sub>,</sub> lower LPIPS and hi<sub>g</sub>her PSNR indicate better <sub>p</sub>erce<sub>p</sub>- tual quality. The best result for each setting is highlighted in bold and all values are avera ed over 10 runs.


<table><tr><td rowspan="2">Target Classifier</td><td rowspan="2">Metric</td><td colspan="5">Adversarial Purification Method</td></tr><tr><td>GDMP</td><td>ADBM</td><td>OSCP</td><td>FreqPure</td><td>Ours</td></tr><tr><td rowspan="3">RN50</td><td>SSIM ↑</td><td>0.8235</td><td>0.8074</td><td>0.8405</td><td>0.8714</td><td>0.8994</td></tr><tr><td>LPIPS ↓</td><td>0.2448</td><td>0.2253</td><td>0.2507</td><td>0.1718</td><td>0.1576</td></tr><tr><td>PSNR ↑</td><td>22.52</td><td>23.27</td><td>22.89</td><td>24.06</td><td>24.45</td></tr><tr><td rowspan="3">ViT-B/16</td><td>SSIM ↑</td><td>0.8078</td><td>0.8141</td><td>0.8439</td><td>0.8821</td><td>0.9042</td></tr><tr><td>LPIPS ↓</td><td>0.2391</td><td>0.2302</td><td>0.2548</td><td>0.1715</td><td>0.1602</td></tr><tr><td>PSNR ↑</td><td>22.14</td><td>22.93</td><td>22.68</td><td>24.01</td><td>24.33</td></tr></table>

control si<sub>g</sub>nals<sub>,</sub> its hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y p</sub>redictions ma<sub>y</sub> drift from the ori inal ima e ieldin visuall lausible et detail-inaccurate results. 

In contrast<sub>,</sub> FEAP-DiT achieves the most reliable <sub>p</sub>urification b<sub>y</sub> jointly preserving and lightly correcting low-frequency structures, predictin<sub>g</sub> hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> features via an eficient Hermite-based model so as to b ass the adversarial erturbations embedded in the ori inal hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents<sub>,</sub> and ex<sub>p</sub>licitl<sub>y</sub> introducin<sub>g</sub> ed<sub>g</sub>e-<sub>g</sub>uided <sub>p</sub>riors to constrain hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> reconstruction. This s<sub>y</sub>ner<sub>gy</sub> enables FEAP-DiT to recover clean ima<sub>g</sub>es with su<sub>p</sub>erior structural fidelit<sub>y</sub> and percep<sup>t</sup>ua<sup>l</sup> qua<sup>lit</sup>y. 

FEAP-DiT urifies adversarial ima es that are not onl visuall more natural to the ori<sub>g</sub>inal clean ima<sub>g</sub>es<sub>,</sub> but also exhibit clear <sub>q</sub>uantitative advanta<sub>g</sub>es in <sub>p</sub>erce<sub>p</sub>tual <sub>q</sub>ualit<sub>y</sub> metrics. We conduct a <sub>p</sub>erce<sub>p</sub>tual <sub>q</sub>ualit<sub>y</sub> evaluation on Ima<sub>g</sub>eNet-1K with $\mathrm { P G D } \_ { \mathrm { \ell { \infty } } }$ white-box attack. As re<sub>p</sub>orted in Table $^ { 6 , }$ ima<sub>g</sub>e fidelit<sub>y</sub> is assessed usin<sub>g</sub> SSIM and LPIPS<sub>,</sub> where hi<sub>g</sub>her SSIM and lower LPIPS indicate better <sub>p</sub>erce<sub>p</sub>tual similarit<sub>y</sub>. PSNR is used as a com<sub>p</sub>lementar<sub>y</sub> metric to <sub>q</sub>uantif<sub>y</sub> the residual distortion between the <sub>p</sub>urified ima<sub>g</sub>e and the clean reference<sub>,</sub> with hi<sub>g</sub>her PSNR indicatin<sub>g</sub> weaker residual <sub>p</sub>erturbation traces. Under the ResNet-50 backbone FEAP-DiT achieves an SSIM of 0.8994 an LPIPS of 0.1576 

Adversarial (PGD-L∞) 

Original 

FEAP-DiT w/o Control 

Difference 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/5329f6f01cea78a052f7dca1432116541a037a88a10ff37ab40003a92a943bb6.jpg)



Fig. 7. Qualitative comparison of adversarial purification on ImageNet-1K with and without the control branch in FEAP-DiT. The figure presents clean images, adversarial in<sub>p</sub>uts<sub>,</sub> results <sub>p</sub>urified without control<sub>,</sub> and the corres<sub>p</sub>ondin<sub>g</sub> diference ma<sub>p</sub>s. The fifth column visualizes the control information<sub>,</sub> and the last column shows the final out<sub>p</sub>uts of the full FEAP-DiT model. Without control <sub>g</sub>uidance<sub>,</sub> the backbone introduces uncontrolled deviations and im<sub>p</sub>lausible hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> artifacts (red circles), whereas the control branch efectively constrains reconstruction and preserves structural consistency.


and a PSNR of 24.45<sub>,</sub> out<sub>p</sub>erformin<sub>g</sub> all com<sub>p</sub>etin<sub>g</sub> DAP baselines b<sub>y</sub> a clear mar<sub>g</sub>in. Similar im<sub>p</sub>rovements are observed on the ViT-B/16 backbone<sub>,</sub> where FEAP-DiT attains an SSIM of 0.9042<sub>,</sub> an LPIPS of 0.1602<sub>,</sub> and a PSNR of 24.33<sub>,</sub> further demonstratin<sub>g</sub> its advanta<sub>g</sub>e in <sub>p</sub>reservin<sub>g</sub> <sub>p</sub>erce<sub>p</sub>tual consistenc<sub>y</sub> and removin<sub>g</sub> adversarial <sub>p</sub>erturbations across diferent tar<sub>g</sub>et classifiers. 

## 4.3. Ablation studies

We conduct ablation studies on Ima eNet-1K to anal ze the contribu tions of ke desi n com onents in FEAP-DiT<sub>,</sub> with a articular focus on module-level ablation. As illustrated in Fi<sub>g</sub>. 7<sub>,</sub> we <sub>q</sub>ualitativel<sub>y</sub> com<sub>p</sub>are the <sub>p</sub>urification results <sub>p</sub>roduced b<sub>y</sub> FEAP-DiT with and without the control branch when a<sub>pp</sub>lied to the same adversarial in<sub>p</sub>uts. For reference<sub>,</sub> we also visualize the control information em lo ed b the full FEAP-DiT model. The fourth column re<sub>p</sub>orts the diference between the ima<sub>g</sub>es <sub>p</sub>urified without the control branch and the corres<sub>p</sub>ondin<sub>g</sub> clean ima<sub>g</sub>es. It can be observed that<sub>,</sub> in the absence of control <sub>g</sub>uidance<sub>,</sub> the model tends to introduce im<sub>p</sub>lausible or semanticall<sub>y</sub> inconsistent details<sub>,</sub> su<sub>g</sub>- <sub>g</sub>estin<sub>g</sub> uncontrolled deviation durin<sub>g</sub> hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y p</sub>rediction in the backbone of FEAP-DiT. 

These artifacts are hi<sub>g</sub>hli<sub>g</sub>hted b<sub>y</sub> red circles in Fi<sub>g</sub>. 7. For instance<sub>,</sub> the ea le’s head is artiall missin in the first row<sub>,</sub> abnormal s ot atterns a ear on the leo ard in the second row and the back round of the snake scene shifts to water in the fourth row. These failures indicate that without ex licit control si nals the FEAP-DiT backbone ma "hallucinate" fine-<sub>g</sub>rained structures that deviate from the ori<sub>g</sub>inal content. The control branch in FEAP-DiT <sub>p</sub>la<sub>y</sub>s an im<sub>p</sub>ortant role in constrainin<sub>g</sub> hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> reconstruction and <sub>p</sub>reservin<sub>g</sub> structural consistenc<sub>y</sub>. 

In addition<sub>,</sub> Fi<sub>g</sub>. 8 visualizes the efect of re<sub>p</sub>lacin<sub>g</sub> the <sub>p</sub>ro<sub>p</sub>osed selective low-fre<sub>q</sub>uenc<sub>y</sub> feature retention strate<sub>gy</sub> with full DiT com<sub>p</sub>utation for low-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents. Since low-fre<sub>q</sub>uenc<sub>y</sub> com<sub>p</sub>onents mainly encode global semantics and object layout, repeatedly updating them can lead to noticeabl distorted object contours and deviations in lar e-scale back round textures. Althou h the eficient control-aware branch is retained to <sub>p</sub>reserve fine-<sub>g</sub>rained details as much as <sub>p</sub>ossible<sub>,</sub> the variant still exhibits <sub>g</sub>lobal structural drift or over-smoothed a<sub>pp</sub>earances<sub>,</sub> which ma<sub>y</sub> result in incorrect <sub>p</sub>redictions des<sub>p</sub>ite the removal of most adversarial <sub>p</sub>erturbations. In contrast<sub>,</sub> the com<sub>p</sub>lete FEAP-DiT se-<sup>l</sup>ec<sup>ti</sup>ve<sup>l</sup>y re<sup>t</sup>a<sup>i</sup>ns s<sup>t</sup>a<sup>bl</sup>e <sup>l</sup>ow-<sup>f</sup>requency <sup>f</sup>ea<sup>t</sup>ures over <sup>th</sup>e <sup>2</sup>�-s<sup>t</sup>ep <sup>i</sup>n<sup>t</sup>erva<sup>l</sup>s, producing more stable object contours, more natural background structures<sub>,</sub> and <sub>g</sub>lobal semantics closer to the ori<sub>g</sub>inal clean ima<sub>g</sub>es. 

To make the source of the <sub>p</sub>erformance <sub>g</sub>ains more ex<sub>p</sub>licit<sub>,</sub> we <sub>p</sub>rovide the com<sub>p</sub>onent-wise ablation stud<sub>y</sub> on Ima<sub>g</sub>eNet-1K<sub>,</sub> where the results are avera<sub>g</sub>ed over five white-box attacks usin<sub>g</sub> ResNet-50 as the tar et classifier. As shown in Fi . 9<sub>,</sub> removin the eficient control-aware refinement causes the lar<sub>g</sub>est robust accurac<sub>y</sub> dro<sub>p,</sub> reachin<sub>g</sub> 2.87%<sub>,</sub> indicatin<sub>g</sub> that this com<sub>p</sub>onent contributes most to the <sub>p</sub>erformance <sub>g</sub>ains of FEAP-DiT. Removin<sub>g</sub> weak text <sub>g</sub>uidance results in a smaller but still consistent robust accurac<sub>y</sub> dro<sub>p</sub> of 0.64%. The text <sub>g</sub>uidance mainl<sub>y p</sub>rovides a conditional semantic constraint in latent s<sub>p</sub>ace and thereb<sub>y</sub> hel<sub>p</sub>s reduce the <sub>p</sub>urification risk. The observed <sub>p</sub>erformance dro<sub>p</sub> after its removal confirms that it <sub>p</sub>la<sub>y</sub>s a necessar<sub>y</sub> auxiliar<sub>y</sub> role in the overall framework. 

For the two fre<sub>q</sub>uenc<sub>y</sub>-s<sub>p</sub>ecific desi<sub>g</sub>ns<sub>,</sub> "w/o Low-fre<sub>q</sub> Reuse & Correction" and "w/o Hi<sub>g</sub>h-fre<sub>q</sub> Tem<sub>p</sub>oral Prediction" mean revertin<sub>g</sub> the corres<sub>p</sub>ondin<sub>g p</sub>arts to the ori<sub>g</sub>inal full DiT u<sub>p</sub>dates. Re<sub>p</sub>lacin<sub>g</sub> the lowfre<sub>q</sub>uenc<sub>y p</sub>art with full u<sub>p</sub>dates reduces robust accurac<sub>y</sub> b<sub>y</sub> 2.01% and increases runtime b<sub>y</sub> 0.69s<sub>,</sub> showin<sub>g</sub> that s<sub>p</sub>arse low-fre<sub>q</sub>uenc<sub>y</sub> reuse with mild correction benefits both eficienc<sub>y</sub> and semantic <sub>p</sub>reservation. B contrast re lacin hi h-fre uenc tem oral rediction with full u - dates <sub>y</sub>ields a modest robust accurac<sub>y g</sub>ain of 0.45%<sub>,</sub> but causes the lar<sub>g</sub>est runtime increase of 1.18s. This is ex<sub>p</sub>ected because the Hermitebased <sub>p</sub>redictor a<sub>pp</sub>roximates intermediate states and introduces some <sub>p</sub>rediction errors<sub>,</sub> which also ex<sub>p</sub>lains the need for the control-aware refinement branch. Nevertheless<sub>,</sub> the hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> tem<sub>p</sub>oral <sub>p</sub>rediction in FEAP-DiT is an eficienc<sub>y</sub>-oriented desi<sub>g</sub>n that <sub>p</sub>reserves most of the robustness <sub>g</sub>ains b<sub>y</sub> ex<sub>p</sub>loitin<sub>g</sub> and modelin<sub>g</sub> short-term tem<sub>p</sub>oral continuity. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/20b56750f6fbc7d13942dcce11969ad608f037673e332ff42c077f6870d7cd8b.jpg)



Fig. 8. Qualitative comparison of adversarial purification on ImageNet-1K with and without the <sub>p</sub>ro<sub>p</sub>osed selective low-fre<sub>q</sub>uenc feature retention strate . Adversarial ima<sub>g</sub>es are <sub>g</sub>enerated under the $\mathrm { P G D } \_ { \infty }$ attack. Without the low-<sup>f</sup>requency strategy, t<sup>h</sup>e <sup>l</sup>ow-<sup>f</sup>requency components revert to <sup>f</sup>u<sup>ll DiT</sup> computation<sub>,</sub> which introduces undesirable deviations in <sub>g</sub>lobal la<sub>y</sub>out. In contrast<sub>,</sub> the com<sub>p</sub>lete FEAP-DiT better <sub>p</sub>reserves the semantic content and overall visual fidelit of the ori inal ima es.


## 4.4. Hyper-parameter analysis

For h<sub>yp</sub>er-<sub>p</sub>arameter anal<sub>y</sub>sis<sub>,</sub> the two u<sub>pp</sub>er sub-fi<sub>g</sub>ures in Fi<sub>g</sub>. 10 examine the impact of the full-update interval � and the control token u date ratio $Q \%$ on FEAP-DiT. Increasin � allows more full DiT backbone com utations to be ski ed<sub>,</sub> thereb reducin com utational cost. However<sub>,</sub> when $k = 4$ <sub>,</sub> the avera<sub>g</sub>e robust accurac<sub>y</sub> dro<sub>p</sub>s shar<sub>p</sub>l<sub>y,</sub> indica<sup>ti</sup>ng <sup>d</sup>egra<sup>d</sup>e<sup>d</sup> pur<sup>ifi</sup>ca<sup>ti</sup>on qua<sup>lit</sup>y, w<sup>h</sup>ereas �=<sup>3</sup> prov<sup>id</sup>es a <sup>b</sup>a<sup>l</sup>ance<sup>d</sup> trade-of between robustness and eficiency. The efect of �% is complemen<sup>t</sup>ary: a <sup>l</sup>arger � ac<sup>ti</sup>va<sup>t</sup>es more <sup>t</sup>o<sup>k</sup>ens <sup>i</sup>n <sup>th</sup>e con<sup>t</sup>ro<sup>l b</sup>ranc<sup>h</sup>, <sup>i</sup>mprovin<sub>g</sub> robustness at the ex<sub>p</sub>ense of increased inference time. We observe a clear elbow at $Q = 2 0$ <sub>,</sub> where both robust accurac<sub>y</sub> and inference time achieve a favorable balance. 

The two lower sub-fi ures in Fi . 10 anal ze the efects of the correc<sup>ti</sup>on s<sup>t</sup>reng<sup>th</sup> � an<sup>d th</sup>e <sup>t</sup>empora<sup>l</sup> s<sup>i</sup>m<sup>il</sup>ar<sup>it</sup>y <sup>th</sup>res<sup>h</sup>o<sup>ld</sup> $\tau _ { l o w }$ used for se<sup>l</sup>ec<sup>ti</sup>ve a<sup>li</sup>gnmen<sup>t</sup> w<sup>h</sup>en reus<sup>i</sup>ng <sup>l</sup>ow-<sup>f</sup>requency <sup>f</sup>ea<sup>t</sup>ures. <sup>A l</sup>arger � assi<sub>g</sub>ns <sub>g</sub>reater wei<sub>g</sub>ht to low-fre<sub>q</sub>uenc<sub>y</sub> correction. However<sub>,</sub> since <sub>g</sub>lobal semantic structures are lar<sub>g</sub>el<sub>y p</sub>reserved durin<sub>g</sub> the reverse <sub>p</sub>rocess<sub>,</sub> stron<sub>g</sub>er correction does not necessaril<sub>y</sub> lead to better <sub>p</sub>erformance. Em <sub>p</sub>iricall<sub>y,</sub> $\alpha { = } 0 . 0 5$ achieves the best balance maximizin both standard and robust accurac . The em irical o timal threshold is $\tau _ { l o w } = 0 . 9 .$ . A smaller threshold tri<sub>gg</sub>ers excessive correction of low-fre<sub>q</sub>uenc<sub>y</sub> tokens<sub>,</sub> <sub>p</sub>otentiall<sub>y</sub> dama<sub>g</sub>in<sub>g</sub> the main structure<sub>,</sub> whereas a lar<sub>g</sub>er threshold leaves most tokens uncorrected<sub>,</sub> allowin<sub>g</sub> residual deviations to accumulate des ite overall semantic reservation. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/6b307afad649de9f2710955ad1957a6f74825447d19df6ec88bffbd5938bb18d.jpg)



Fig. 9. Component-wise ablation of FEAP-DiT on ImageNet-1K with clean sam-<sub>p</sub>les and under five white-box attacks used in Table 1. ResNet-50 is the tar<sub>g</sub>et classifier. The fi<sub>g</sub>ure re<sub>p</sub>orts the relative chan<sub>g</sub>e in robust accurac<sub>y,</sub> clean accurac<sub>y,</sub> and runtime to the full FEAP-DiT. For "w/o Low-fre<sub>q</sub> Reuse & Correction" and "w/o Hi<sub>g</sub>h-fre<sub>q</sub> Tem<sub>p</sub>oral Prediction"<sub>,</sub> the corres<sub>p</sub>ondin<sub>g p</sub>art is reverted to the ori<sub>g</sub>inal full DiT com<sub>p</sub>utation rather than sim<sub>p</sub>l<sub>y</sub> removed.


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/db6be9357edc5d80f83c3cabfb54e85b5ca1e92461927d7e5fb3a07fd11c0c9a.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/be9e3c306377e2a910f28245f041be1b63662442ef291cf9ed16dcb619d4fd0c.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/6244f12fd591d66f6df8eccb3c7d7a097e802ff647dd079ac66d8182bbfc05eb.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-12-18/4b56c5da-16ba-403e-b429-eb1bdeea02f0/1e1f1a704128a170b0a9cdca3443fe5e4f77067084f5ffb8bf43ce018b3b561b.jpg)



Fig. 10. H er- arameter anal sis of FEAP-DiT. Top: Efects of the full-u date i t l d th ti f d t d t k i th t l b h ( ) b t ness and eficienc . Bottom: Efects of the correction stren th � and the tem oral similarit threshold $\tau _ { l o w }$ used in low-fre<sub>q</sub>uenc selective correction. Robust accurac is measured as the classification accurac of ResNet-50 on Ima eNet-1K test set under PGD $\scriptstyle { \mathcal { L } } _ { \infty }$ attack. In each ablation<sub>,</sub> onl<sub>y</sub> one h<sub>yp</sub>er-<sub>p</sub>arameter is varied while all others are fixed to their default settin s.


Table 7 further com<sub>p</sub>ares diferent u<sub>p</sub>date strate<sub>g</sub>ies at ski<sub>pp</sub>ed timeste<sub>p</sub>s for the hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y p</sub>art. Direct reuse achieves the lowest inference runtime of 2.88s <sub>p</sub>er ima<sub>g</sub>e<sub>,</sub> but also <sub>y</sub>ields the worst robust accurac<sub>y</sub> of 54.60% and clean accurac<sub>y</sub> of 64.83%<sub>,</sub> indicatin<sub>g</sub> that directl<sub>y</sub> reusin<sub>g</sub> hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> states leads to severe tem<sub>p</sub>oral mismatch and de<sub>g</sub>raded <sub>p</sub>urification fidelit<sub>y</sub>. Linear inter<sub>p</sub>olation im<sub>p</sub>roves the results to 59.53% robust accurac with a runtime of 3.21s<sub>,</sub> but still remains inferior to the <sub>p</sub>redictor in FEAP-DiT. The ado<sub>p</sub>ted Hermitebased <sub>p</sub>rediction attains 61.77% in robust accurac<sub>y</sub> with a runtime of 3.37s out erformin the sim ler alternatives while remainin much more eficient than full u<sub>p</sub>date. Althou<sub>g</sub>h full u<sub>p</sub>date <sub>y</sub>ields the best accurac<sub>y,</sub> it incurs the lar<sub>g</sub>est runtime. Overall<sub>,</sub> these results show that the Hermite-based <sub>p</sub>redictor achieves a favorable accurac<sub>y</sub>-eficienc<sub>y</sub> tradeof for hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> tem<sub>p</sub>oral modelin<sub>g</sub> at ski<sub>pp</sub>ed timeste<sub>p</sub>s. 


Table 7



Com<sub>p</sub>arison of diferent hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> u<sub>p</sub>date strate<sub>g</sub>ies at the ski<sub>pp</sub>ed timeste<sub>p</sub>s on Ima<sub>g</sub>eNet-1K under the white-box settin<sub>g,</sub> usin<sub>g</sub> ResNet-50 as the tar<sub>g</sub>et classifier. Robust accurac<sub>y</sub> is avera<sub>g</sub>ed over the same five adversarial attacks used in Table 1.


<table><tr><td>High-Frequency Part Strategy</td><td>Robust Accuracy (%)</td><td>Clean Accuracy (%)</td><td>Inference Runtime (s)</td></tr><tr><td>Direct Reuse</td><td>54.60</td><td>64.83</td><td>2.88</td></tr><tr><td>Linear Interpolation</td><td>59.53</td><td>69.46</td><td>3.21</td></tr><tr><td>Hermite-based Prediction</td><td>61.77</td><td>72.75</td><td>3.37</td></tr><tr><td>Full DiT Update</td><td>62.22</td><td>73.34</td><td>4.55</td></tr></table>

## 4.5. Limitations and future work

Des<sub>p</sub>ite its efectiveness<sub>,</sub> FEAP-DiT still has several limitations. First<sub>,</sub> the low-fre<sub>q</sub>uenc<sub>y</sub> mild correction is currentl<sub>y</sub> based on a fixed h<sub>yp</sub>er-<sub>p</sub>arameter desi<sub>g</sub>n<sub>,</sub> and under stron<sub>g</sub>er attacks<sub>,</sub> a more ada<sub>p</sub>tive selection of $\hat { \boldsymbol { z } } _ { t } ^ { \mathrm { l o w } }$ could better im<sub>p</sub>rove the balance between semantic <sub>p</sub>reservation and flexibilit<sub>y</sub>. Second<sub>,</sub> the hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> Hermite-based <sub>p</sub>redictor is still an a<sub>pp</sub>roximate tem<sub>p</sub>oral model. Althou<sub>g</sub>h it <sub>g</sub>reatl<sub>y</sub> im<sub>p</sub>roves ef ficienc<sub>y</sub> while <sub>p</sub>reservin<sub>g</sub> most robustness <sub>g</sub>ains<sub>,</sub> better <sub>p</sub>redictors ma<sub>y</sub> still exist. Its formal anal<sub>y</sub>sis in terms of <sub>p</sub>redictor stabilit<sub>y</sub> and a<sub>pp</sub>roximation error also deserves further investi<sub>g</sub>ation in future work. Third<sub>,</sub> as indicated b<sub>y</sub> the visual results in Fi<sub>g</sub>. 7<sub>,</sub> when the control si<sub>g</sub>nals extracted from adversarial sam<sub>p</sub>les fail to faithfull<sub>y</sub> describe ima<sub>g</sub>e details<sub>,</sub> such as in cases with hi<sub>g</sub>hl<sub>y</sub> com<sub>p</sub>lex hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> textures or ver<sub>y</sub> stron<sub>g</sub> adversarial <sub>p</sub>erturbations<sub>,</sub> local reconstruction ma<sub>y</sub> remain inaccurate. Fourth<sub>,</sub> althou h the ablation results demonstrate that weak textual <sub>g</sub>uidance <sub>p</sub>rovides a modest robustness <sub>g</sub>ain<sub>,</sub> the reliabilit<sub>y</sub> of automaticall<sub>y g</sub>enerated textual descri<sub>p</sub>tions under adversarial <sub>p</sub>erturbations has not been directl evaluated in this work. Therefore our future work will focus on the fusion of more robust conditional control si<sub>g</sub>nals<sub>,</sub> stron<sub>g</sub>er low-/hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> tem<sub>p</sub>oral d<sub>y</sub>namics modelin<sub>g</sub> in DiTs<sub>,</sub> and a more com<sub>p</sub>rehensive robustness evaluation of DAP methods <sub>g</sub>uided b<sub>y</sub> automaticall<sub>y g</sub>enerated textual descri<sub>p</sub>tions from adversarial inputs. 

## 5. Conclusion

This work <sub>p</sub>ro<sub>p</sub>oses FEAP-DiT<sub>,</sub> an eficient DiT-based adversarial <sub>p</sub>urification framework that levera<sub>g</sub>es fre<sub>q</sub>uenc<sub>y</sub> decou<sub>p</sub>lin<sub>g</sub> to achieve the fusion of adversarial <sub>p</sub>urification and eficienc<sub>y</sub> im<sub>p</sub>rovement. We ex-<sub>p</sub>loit two ke<sub>y p</sub>ro<sub>p</sub>erties: adversarial <sub>p</sub>erturbations concentrate in hi<sub>g</sub>hfrequency components while low-frequency structures largely preserve lobal semantics and low- and hi h-fre uenc features exhibit distinct tem<sub>p</sub>oral behaviors alon<sub>g</sub> the DiT reverse <sub>p</sub>rocess<sub>,</sub> with stron<sub>g</sub> lon<sub>g</sub>- ran<sub>g</sub>e similarit<sub>y</sub> in low fre<sub>q</sub>uencies and locall<sub>y</sub> continuous d<sub>y</sub>namics in hi h fre uencies. 

Based on these <sub>p</sub>ro<sub>p</sub>erties<sub>,</sub> FEAP-DiT fuses hetero<sub>g</sub>eneous <sub>p</sub>rocessin<sub>g</sub> strategies within a unified reverse trajectory. Low-frequency features are s<sub>p</sub>arsel<sub>y</sub> u<sub>p</sub>dated and mostl<sub>y</sub> reused with mild<sub>,</sub> selective correction<sub>,</sub> enablin<sub>g</sub> lon<sub>g</sub>-interval ski<sub>pp</sub>in<sub>g</sub> of full DiT com<sub>p</sub>utation to <sub>p</sub>rotect <sub>g</sub>lobal content and reduce overhead. Hi<sub>g</sub>h-fre<sub>q</sub>uenc<sub>y</sub> features<sub>,</sub> which carr<sub>y</sub> most adversarial <sub>p</sub>erturbations<sub>,</sub> are u<sub>p</sub>dated more fre<sub>q</sub>uentl<sub>y</sub> and eficientl<sub>y</sub> a<sub>pp</sub>roximated at intermediate ste<sub>p</sub>s via a Hermite-based se<sub>q</sub>uential <sub>p</sub>redictor. To <sub>p</sub>reserve fine-<sub>g</sub>rained structural consistenc<sub>y</sub> and correct <sub>p</sub>otential deviations<sub>,</sub> FEAP-DiT further fuses control-<sub>g</sub>uided structural <sub>p</sub>riors throu<sub>g</sub>h an eficient<sub>,</sub> relevance-aware control branch<sub>,</sub> to-<sub>g</sub>ether with text-based semantic fusion in latent s<sub>p</sub>ace. 

Extensive evaluations under both white-box and black-box attack settin<sub>g</sub>s on CIFAR-10 and Ima<sub>g</sub>eNet-1K demonstrate that FEAP-DiT consistentl achieves state-of-the-art robustness ains across attack t<sub>yp</sub>es and classifier architectures<sub>,</sub> while maintainin<sub>g</sub> a favorable cleanrobust trade-of. In addition<sub>,</sub> FEAP-DiT substantiall<sub>y</sub> reduces inference cost com<sub>p</sub>ared with existin<sub>g</sub> multi-ste<sub>p</sub> DAP methods<sub>,</sub> hi<sub>g</sub>hli<sub>g</sub>htin<sub>g</sub> its <sub>p</sub>ractical eficienc<sub>y</sub> for de<sub>p</sub>lo<sub>y</sub>ment-oriented adversarial <sub>p</sub>urification. These results su<sub>gg</sub>est that combinin<sub>g</sub> fre<sub>q</sub>uenc<sub>y</sub>-aware decou<sub>p</sub>lin<sub>g</sub> with control-eficient fusion enables <sub>p</sub>ractical and hi<sub>g</sub>h-fidelit<sub>y</sub> adversarial <sub>p</sub>urification in DiTs. 

## CRediT authorship contribution statement

Zihao Lu: Writing – review & editing, Writing – original draft, Visualization, Software, Methodology, Formal analysis, Data curation; Hao Sun: Supervision, Software, Investigation, Conceptualization; Lin Lei: Supervision, Project administration, Formal analysis; Yuli Sun: Writing – review & editing, Validation; Gangyao Kuang: Validation, Supervision<sub>,</sub> Resources. 

## Data availability

The data used in this stud<sub>y</sub> is <sub>p</sub>ublicl<sub>y</sub> avalilable. 

## Declaration of competing interest

The authors declare that the<sub>y</sub> have no known com<sub>p</sub>etin<sub>g</sub> financial interests or <sub>p</sub>ersonal relationshi<sub>p</sub>s that could have a<sub>pp</sub>eared to influence the work re<sub>p</sub>orted in this <sub>p</sub>a<sub>p</sub>er. 

## References



[1] H. Baniecki P. Biecek Adversarial attacks and defenses in ex lainable artificial intelli ence: a surve Inf. Fusion 107 (2024) 102303. 





<sup>[2] M</sup>. <sup>X</sup>ue, <sup>Z</sup>. <sup>W</sup>u, <sup>Y</sup>. <sup>Zh</sup>ang, <sup>J</sup>. <sup>W</sup>ang, <sup>W</sup>. <sup>Li</sup>u, <sup>Ad</sup>vparams: an ac<sup>ti</sup>ve <sup>DNN i</sup>n<sup>t</sup>e<sup>ll</sup>ec<sup>t</sup>ua<sup>l</sup> <sub>p</sub>ro<sub>p</sub>ert<sub>y p</sub>rotection techni<sub>q</sub>ue via adversarial <sub>p</sub>erturbation based <sub>p</sub>arameter encr<sub>yp</sub>- tion IEEE Trans. Emer . To . Com ut. 11 (3) (2022) 664–678. 





[3] J. Liu W. Zhan K. Fukuchi Y. Akimoto J. Sakuma Unauthorized AI cannot reco nize me: reversible adversarial exam le Pattern Reco nit. 134 (2023) 109048. 





[4] B. Badjie J. Cecilio A. Casimiro Adversarial attacks and countermeasures on ima e classification-based dee learnin models in autonomous drivin s stems: a s stematic review ACM Com ut. Surv. 57 (1) (2024) 1–52. 





[5] S. Shamshiri, H. Liu, I. Sohn, Adversarial robust ima e rocessin in medical di ita i I f F i 115 2025 102728 





[6] Z. Wan , X. Li, H. Zhu, C. Xie, Revisitin adversarial trainin at scale, in: Proceedin s of the IEEE/CVF Conference on Com<sub>p</sub>uter Vision and Pattern Reco<sub>g</sub>nition<sub>,</sub> 2024<sub>, pp</sub>. 24675 24685 





[7] G. Braun, S. Cohen, L. Rokach, Adversarial evasion attacks detection for tree-based ensembles: a re resentation learnin a roach, Inf. Fusion 118 (2025) 102964. 





[8] W. Nie, B. Guo, Y. Huan , C. Xiao, A. Vahdat, A. Anandkumar, Difusion models for d i l ifi ti Xi 2205 07460 (2022) 





[9] J W Z L D Li B D i H F G id d dif i d l f d i l ifi ti Xi 2205 14969 2022 





[10] M L D Ki R b t l ti f dif i b d d i l ifi ti i Proceedin<sub>g</sub>s of the IEEE/CVF International Conference on Com<sub>p</sub>uter Vision<sub>,</sub> 2023<sub>,</sub> 134 144 





[11] X. Li, W. Sun, H. Chen, Q. Li, Y. Liu, Y. He, J. Shi, X. Hu, ADBM: adversarial difusion brid<sub>g</sub>e model for reliable adversarial purification, arXiv:2408.00315 (2024). 





[12] J. Liu, P. Cai, Q. Zhou, Y. Lin, D. Kon<sub>g</sub>, B. Huan<sub>g</sub>, Y. Pan, H. Xu, C. Zou, J. Tan<sub>g,</sub> et al.<sub>,</sub> Fre<sub>q</sub>Ca: acceleratin<sub>g</sub> difusion models via fre<sub>q</sub>uenc<sub>y</sub>-aware cachin<sub>g,</sub> arXiv:2510.08669 (2025). 





[13] J. Chen J. Yu C. Ge L. Yao E. Xie Y. Wu Z. Wan J. Kwok P. Luo H. Lu et al. <sup>Pi</sup>xar<sup>t</sup>-�: <sup>f</sup>as<sup>t t</sup>ra<sup>i</sup>n<sup>i</sup>ng o<sup>f dif</sup>us<sup>i</sup>on <sup>t</sup>rans<sup>f</sup>ormer <sup>f</sup>or p<sup>h</sup>o<sup>t</sup>orea<sup>li</sup>s<sup>ti</sup>c <sup>t</sup>ex<sup>t</sup>-<sup>t</sup>o-<sup>i</sup>mage synthesis arXiv:2310.00426 (2023) 





[14] K. Cao J. Wan A. Ma J. Fen Z. Zhan X. He S. Liu B. Chen D. Len Y. l l l l d d fi l f d f f arXiv:2502.14377 (2025). 





<sup>[15] A</sup>. <sup>K</sup>r<sup>i</sup>z<sup>h</sup>evs<sup>k</sup>y an<sup>d G</sup>. <sup>Hi</sup>n<sup>t</sup>on, <sup>L</sup>earn<sup>i</sup>ng mu<sup>lti</sup>p<sup>l</sup>e <sup>l</sup>ayers o<sup>f f</sup>ea<sup>t</sup>ures <sup>f</sup>rom <sup>ti</sup>ny <sup>i</sup>mages, (Master’s thesis), Department of Computer Science, Universit<sub>y</sub> of Toronto, (2009). 





[16] J. Den , W. Don , R. Socher, L.-J. Li, K. Li, L. Fei-Fei, Ima eNet: a lar e-scale hierarchical ima<sub>g</sub>e database<sub>,</sub> in: 2009 IEEE Conference on Com<sub>p</sub>uter Vision and Pattern Reco nition<sub>,</sub> IEEE<sub>,</sub> 2009<sub>,</sub> . 248–255. 





[17] G. Lin, Z. Tao, J. Zhan<sub>g</sub>, T. Tanaka, Q. Zhao, Adversarial <sub>g</sub>uided difusion models for adversarial urification Neural Netw. 191 (2025) 107705. 





<sup>[18] X</sup>. <sup>Li</sup>u, <sup>T</sup>. <sup>Y</sup>ang, <sup>J</sup>. <sup>Li</sup>, <sup>X</sup>. <sup>Li</sup>, <sup>H</sup>. <sup>F</sup>ang, <sup>G</sup>u<sup>id</sup>e<sup>d dif</sup>us<sup>i</sup>on-<sup>b</sup>ase<sup>d</sup> a<sup>d</sup>versar<sup>i</sup>a<sup>l</sup> pur<sup>ifi</sup>ca<sup>ti</sup>on model with denoised rior constraint in: 2024 International Joint Conference on Neural Networks (IJCNN), IEEE, 2024, pp. 1–8. 





[19] R. Yan<sub>g</sub>, Q. Sun, H. Cao, C. Shen, J. Cai, D. Ron<sub>g</sub>, 1+1>2: a dual-function defense framework for adversarial exam le miti ation IEEE Trans. Inf. Forensics Secur. 20 (2025) 4121–4136. 





[<sup>2</sup>0] L. Xu, P. Gao, W.-J. Tang, F. Wang, R.-Y. Yuan, Towar<sup>d</sup>s e<sup>f</sup>ect<sup>i</sup>ve an<sup>d</sup> e<sup>fi</sup>c<sup>i</sup>ent adversarial defense with difusion models for robust visual trackin<sub>g,</sub> Inf. Fusion 124 (2025) 103384. 





[21] G. Pei K. Ma Y. Sun Q. Xu Q. Huan Difusion-based adversarial urification from the ers ective of the fre uenc domain arXiv:2505.01267 (2025). 





[<sup>22</sup>] B. Yang, Z. J<sup>i</sup>ang, D. Pan, H. Yu, G. Gu<sup>i</sup>, W. Gu<sup>i</sup>, LFDT-<sup>f</sup>us<sup>i</sup>on: a <sup>l</sup>atent <sup>f</sup>eature-<sub>g</sub>uided difusion transformer model for <sub>g</sub>eneral ima<sub>g</sub>e fusion, Inf. Fusion 113 (2025) 102639. 





[23] C. Huan<sub>g</sub>, B. Alsin<sub>g</sub>lawi, I. Al-Qudah, DBLP: noise brid<sub>g</sub>e consistenc<sub>y</sub> distillation for eficient and reliable adversarial urification arXiv:2508.00552 (2025). 





[24] C.T. Lei, H.M. Yam, Z. Guo, Y. Qian, C.P. Lau, Instant adversarial <sub>p</sub>urification with adversarial consistenc distillation in: Proceedin s of the Com uter Vision and Pat tern Reco nition Conference 2025 . 24331–24340. 





[25] J. Chen Y. Wu S. Luo E. Xie S. Paul P. Luo H. Zhao Z. Li Pixart-�: fast and controllable ima e eneration with latent consistenc models arXiv:2401.05252 (2024). 





[26] Z. Tan, S. Liu, X. Yan , Q. Xue, X. Wan , OminiControl: minimal and universal conl f dif i f i P di f h IEEE CVF I i l C ference on Com uter Vision<sub>,</sub> 2025<sub>,</sub> . 14940–14950. 





[27] J. Son , C. Men , S. Ermon, Denoisin difusion im licit models, arXiv:2010.02502 (2020). 





[28] K. Z<sup>h</sup>eng, C. Lu, J. C<sup>h</sup>en, J. Z<sup>h</sup>u, DPM-So<sup>l</sup>ver-v3: <sup>i</sup>mprove<sup>d dif</sup>us<sup>i</sup>on o<sup>d</sup>e so<sup>l</sup>ver w<sup>i</sup>t<sup>h</sup> em irical model statistics, Adv. Neural Inf. Process. S st. 36 (2023) 55502–55542. 





[<sup>2</sup>9] Y. Song, P. D<sup>h</sup>ar<sup>i</sup>wa<sup>l</sup>, M. C<sup>h</sup>en, I. Suts<sup>k</sup>ever, Cons<sup>i</sup>stency mo<sup>d</sup>e<sup>l</sup>s, <sup>i</sup>n: Internat<sup>i</sup>ona<sup>l</sup> Conference on Machine Learnin <sub>,</sub> PMLR<sub>,</sub> 2023<sub>,</sub> . 32211–32252. 





[30] Y. Yan , J. Li, G. Xie, X. Zhan , J. Xu, T. Gao, H. Tewari, Shiftin decision boundar a ainst adversarial semantic attacks in latent difusion models<sub>,</sub> Inf. Fusion 125 (2025) 103463. 





[31] P. Selvaraju, T. Ding, T. Chen, I. Zharkov, L. Liang, FORA: fast-forward caching in dif i f l i Xi 2407 01425 2024 





<sup>[32] J</sup>. <sup>Li</sup>u, <sup>C</sup>. <sup>Z</sup>ou, <sup>Y</sup>. <sup>L</sup>yu, <sup>J</sup>. <sup>Ch</sup>en, <sup>L</sup>. <sup>Zh</sup>ang, <sup>F</sup>rom reus<sup>i</sup>ng <sup>t</sup>o <sup>f</sup>orecas<sup>ti</sup>ng: acce<sup>l</sup>era<sup>ti</sup>ng dif i d l ith t l Xi 2503 06923 2025 





[33] Q. Li, Y. Wan<sub>g</sub>, W. Hu, R. Hon<sub>g</sub>, Joint adversarial <sub>p</sub>urification: miti<sub>g</sub>atin<sub>g</sub> the threat of multimodal adversarial exam<sub>p</sub>les<sub>,</sub> in: Proceedin<sub>g</sub>s of the 2025 International Conference on Multimedia Retrieval<sub>,</sub> 2025<sub>,</sub> . 779–787. 





[34] M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, S. Hochreiter, Gans trained b a two time-scale u date rule conver e to a local nash e uilibrium<sub>,</sub> Adv. Neural Inf. Process. S st. 30 (2017) 6629–6640. 





<sup>[35] D</sup>.<sup>P</sup>. <sup>H</sup>u<sup>tt</sup>en<sup>l</sup>oc<sup>h</sup>er, <sup>G</sup>.<sup>A</sup>. <sup>Kl</sup>an<sup>d</sup>erman, <sup>W</sup>.<sup>J</sup>. <sup>R</sup>uc<sup>klid</sup>ge, <sup>C</sup>ompar<sup>i</sup>ng <sup>i</sup>mages us<sup>i</sup>ng <sup>th</sup>e Hausdorf distance, IEEE Trans. Pattern Anal. Mach. Intell. 15 (9) (2002) 850–863. 





<sup>[36] Z</sup>. <sup>Y</sup>ang, <sup>Y</sup>. <sup>M</sup>a, <sup>Y</sup>. <sup>Zh</sup>ang, <sup>S</sup>. <sup>M</sup>o, <sup>D</sup>. <sup>Li</sup>u, <sup>L</sup>. <sup>Zh</sup>ang, <sup>EVCt</sup>r<sup>l</sup>: e<sup>fi</sup>c<sup>i</sup>en<sup>t</sup> con<sup>t</sup>ro<sup>l</sup> a<sup>d</sup>ap<sup>t</sup>er for visual eneration arXiv:2508.10963 (2025). 





<sup>[37] M</sup>. <sup>Zh</sup>ang, <sup>K</sup>. <sup>Bi</sup>, <sup>W</sup>. <sup>Ch</sup>en, <sup>J</sup>. <sup>G</sup>uo, <sup>X</sup>. <sup>Ch</sup>eng, <sup>CLIP</sup>ure: pur<sup>ifi</sup>ca<sup>ti</sup>on <sup>i</sup>n <sup>l</sup>a<sup>t</sup>en<sup>t</sup> space v<sup>i</sup>a cli for adversariall robust zero-shot classification arXiv:2502.18176 (2025). 





[38] J. Tomcza<sup>k</sup>, M. We<sup>lli</sup>ng, VAE w<sup>i</sup>t<sup>h</sup> a VampPr<sup>i</sup>or, <sup>i</sup>n: Internat<sup>i</sup>ona<sup>l</sup> Con<sup>f</sup>erence on Artificial Intelli<sub>g</sub>ence and Statistics<sub>,</sub> PMLR<sub>,</sub> 2018<sub>, pp</sub>. 1214–1223. 





[39] H. Zhuan<sub>g</sub>, Z. Qin, R. Ja<sub>g</sub>erman, K. Hui, J. Ma, J. Lu, J. Ni, X. Wan<sub>g</sub>, M. Bendersk RankT5: fine-tunin T5 for text rankin with rankin losses in: Proceedin s of the 46th International ACM SIGIR Conference on Research and Develo ment in Information Retrieval 2023 . 2308–2313. 





[40] A. Liu B. Fen B. Xue B. Wan B. Wu C. Lu C. Zhao C. Den C. Zhan C. Ruan et al. Dee Seek-V3 technical re ort arXiv:2412.19437 (2024) 





<sup>[41] A</sup>. <sup>M</sup>a<sup>d</sup>ry, <sup>A</sup>. <sup>M</sup>a<sup>k</sup>e<sup>l</sup>ov, <sup>L</sup>. <sup>S</sup>c<sup>h</sup>m<sup>idt</sup>, <sup>D</sup>. <sup>T</sup>s<sup>i</sup>pras, <sup>A</sup>. <sup>Vl</sup>a<sup>d</sup>u, <sup>T</sup>owar<sup>d</sup>s <sup>d</sup>eep <sup>l</sup>earn<sup>i</sup>ng models resistant to adversarial attacks arXiv:1706.06083 (2017). 





<sup>[42] M</sup>. <sup>Hill</sup>, <sup>J</sup>. <sup>Mit</sup>c<sup>h</sup>e<sup>ll</sup>, <sup>S</sup>.-<sup>C</sup>. <sup>Zh</sup>u, <sup>St</sup>oc<sup>h</sup>as<sup>ti</sup>c secur<sup>it</sup>y: a<sup>d</sup>versar<sup>i</sup>a<sup>l d</sup>e<sup>f</sup>ense us<sup>i</sup>ng <sup>l</sup>ong-run d namics of ener -based models arXiv:2005.13525 (2020). 





[43] F. Croce M. Hein Reliable evaluation of adversarial robustness with an ensemble of diverse arameter-free attacks in: International Conference on Machine Learnin PMLR 2020 . 2206–2216. 





<sup>[44] M</sup>. <sup>K</sup>e<sup>tt</sup>unen, <sup>E</sup>. <sup>Hä</sup>r<sup>kö</sup>nen, <sup>J</sup>. <sup>L</sup>e<sup>hti</sup>nen, <sup>E</sup>-<sup>LPIPS</sup>: ro<sup>b</sup>us<sup>t</sup> percep<sup>t</sup>ua<sup>l i</sup>mage s<sup>i</sup>m<sup>il</sup>ar<sup>it</sup>y via random transformation ensembles, arXiv:1906.03973 (2019). 





[45] D.M. Rouse, S.S. Hemami, Understandin and sim lif in the structural similarit metric<sub>,</sub> in: 2008 15th IEEE International Conference on Ima e Processin <sub>,</sub> IEEE<sub>,</sub> 2008<sub>,</sub> . 1188–1191. 





[46] K. Zhan , M. Sun, T.X. Han, X. Yuan, L. Guo, T. Liu, Residual networks of residual networks: multilevel residual networks<sub>,</sub> IEEE Trans. Circuits S st. Video Technol. 28 (6) (2017) 1303–1314. 





<sup>[47] K</sup>. <sup>H</sup>e, <sup>X</sup>. <sup>Zh</sup>ang, <sup>S</sup>. <sup>R</sup>en, <sup>J</sup>. <sup>S</sup>un, <sup>D</sup>eep res<sup>id</sup>ua<sup>l l</sup>earn<sup>i</sup>ng <sup>f</sup>or <sup>i</sup>mage recogn<sup>iti</sup>on, <sup>i</sup>n: Proceedin<sub>g</sub>s of the IEEE Conference on Com<sub>p</sub>uter Vision and Pattern Reco<sub>g</sub>nition<sub>,</sub> 2016 770 778 





[48] A. Dosovitski , An ima e is worth 16x16 words: transformers for ima e reco nition at scale, arXiv:2010.11929 (2020) 





[49] Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhan<sub>g</sub>, S. Lin, B. Guo, Swin transformer: hier archical vision transformer usin shifted windows in: Proceedin s of the IEEE/CV International Conference on Com uter Vision 2021 . 10012–10022. 

