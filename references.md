# References and reading list

Papers used or mentioned in the practical part, grouped by topic. **★ = to read (marked by the user)**; "used" = the
work relies on it (method, data or comparison). The links marked *(checked 2026-12-12)* were opened while collecting
the benchmark numbers (results.md, "Benchmark results"); the other arXiv IDs are from memory: check them before
citing.

## To read

* ★ **S. I. Mirzadeh, M. Farajtabar, A. Li, N. Levine, A. Matsukawa, H. Ghasemzadeh, "Improved Knowledge
  Distillation via Teacher Assistant", AAAI 2020.** arXiv:1902.03393. A large capacity gap between teacher and
  student hurts distillation; an intermediate-size "teacher assistant" (teacher → assistant → student) closes it.
  Basis for the planned *asistent* experiment (MobileNetV2 @160 → assistant @96 → EdgeDCNet @96). To cite in the
  theory part if the experiment works.

## Knowledge distillation

* G. Hinton, O. Vinyals, J. Dean, "Distilling the Knowledge in a Neural Network", NIPS 2014 Deep Learning Workshop.
  arXiv:1503.02531. Used: Hinton KD (T, α, T² scaling), notebooks 12–14.
* L. Beyer, X. Zhai, A. Royer, L. Markeeva, R. Anil, A. Kolesnikov, "Knowledge distillation: A good teacher is
  patient and consistent", CVPR 2022. arXiv:2106.05237. Used: same augmented view for teacher and student; fixed
  precomputed views are weaker than on-the-fly ones; long ("patient") training.
* J. H. Cho, B. Hariharan, "On the Efficacy of Knowledge Distillation", ICCV 2019. arXiv:1910.01348. A stronger
  teacher is not always a better teacher (capacity gap).
* S. Stanton, P. Izmailov, P. Kirichenko, A. A. Alemi, A. G. Wilson, "Does Knowledge Distillation Really Work?",
  NeurIPS 2021. arXiv:2106.05945. Students often do not match the teacher even with enough capacity.
* Z. Shen, E. Xing, "A Fast Knowledge Distillation Framework for Visual Recognition" (FKD), ECCV 2022.
  arXiv:2112.01528. Precomputed teacher outputs for stored augmented views (our notebook 11).
* S. Yun et al., "Re-labeling ImageNet: from Single to Multi-Labels, from Global to Localized Labels" (ReLabel),
  CVPR 2021. arXiv:2101.05022. Precomputed teacher label maps.
* B. Zhao, Q. Cui, R. Song, Y. Qiu, J. Liang, "Decoupled Knowledge Distillation" (DKD), CVPR 2022.
  arXiv:2203.08679. Planned (other KD types).
* A. Romero et al., "FitNets: Hints for Thin Deep Nets", ICLR 2015. arXiv:1412.6550. Used: FitNets (two stages),
  notebooks 36–42.
* S. Zagoruyko, N. Komodakis, "Paying More Attention to Attention: Improving the Performance of Convolutional Neural
  Networks via Attention Transfer", ICLR 2017. arXiv:1612.03928. https://arxiv.org/abs/1612.03928 *(checked
  2026-12-23)*. Used: attention transfer, notebooks 22, 33, 34.
* K. He, R. Girshick, P. Dollár, "Rethinking ImageNet Pre-training", ICCV 2019. arXiv:1811.08883. Training from
  scratch on COCO reaches the accuracy of ImageNet pre-training with a longer schedule; pre-training mainly speeds up
  convergence and matters for small datasets (≤ ~10 K images). Context for the FitNets-as-pre-training finding
  (results.md, trainability highlight).
* B. Heo, J. Kim, S. Yun, H. Park, N. Kwak, J. Y. Choi, "A Comprehensive Overhaul of Feature Distillation", ICCV
  2019, pp. 1921–1930. arXiv:1904.01866. https://arxiv.org/abs/1904.01866 *(checked 2026-12-23)*. 1×1 convolution
  (+ BN) as the connector between student and teacher features; motivation for the 1×1 regressor of notebooks 39/41/45.
  (Until 2026-12-23 this entry carried by mistake the arXiv ID of Zagoruyko & Komodakis, 1612.03928 – pointed out in the
  mentor's review.)

## Architectures, initialization, normalization

* M. Grujev, D. Stojanović, A. Milosavljević, M. Ilić, V. Prodanović, "An efficient real-time apple disease
  classification approach using a novel lightweight neural network on an Arduino edge device", SSRN preprint (not
  peer reviewed), https://ssrn.com/abstract=5430189; code https://github.com/milangrujev-ivi/EdgeDCNetModels. Used:
  EdgeDCNet9 (student). Note: the paper states 23.3 k parameters, the repository code has 11,366.
* A. G. Howard et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications", 2017.
  arXiv:1704.04861. MobileNetV1 (block style of EdgeDCNet; MLPerf Tiny VWW reference).
* M. Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018. arXiv:1801.04381. Used:
  teacher.
* S. Ioffe, C. Szegedy, "Batch Normalization", ICML 2015. arXiv:1502.03167. Used: BN in the student (05+).
* K. He, X. Zhang, S. Ren, J. Sun, "Delving Deep into Rectifiers" (He/Kaiming initialization), ICCV 2015.
  arXiv:1502.01852. Used: notebook 15.
* X. Glorot, Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks", AISTATS 2010.
  Keras default initialization of the original EdgeDCNet9.
* T. van Laarhoven, "L2 Regularization versus Batch and Weight Normalization", 2017. arXiv:1706.05350, and
  E. Hoffer, R. Banner, I. Golan, D. Soudry, "Norm matters: efficient and accurate normalization schemes in deep
  networks", NeurIPS 2018. arXiv:1803.01814. Effective learning rate ∝ 1 / ‖w‖ with BN (explanation of notebook 15).

## Datasets and benchmarks (VWW)

* A. Chowdhery, P. Warden, J. Shlens, A. Howard, R. Rhodes, "Visual Wake Words Dataset", 2019. arXiv:1906.05721.
  https://ar5iv.labs.arxiv.org/html/1906.05721 *(checked 2026-12-12)*. Used: dataset definition, minival test split.
* C. Banbury et al., "MLPerf Tiny Benchmark", NeurIPS 2021 Datasets and Benchmarks. arXiv:2106.07597.
  https://arxiv.org/html/2106.07597v4 *(checked 2026-12-12)*.
* C. Banbury et al., "MicroNets: Neural Network Architectures for Deploying TinyML Applications on Commodity
  Microcontrollers", MLSys 2021. arXiv:2010.11267. https://ar5iv.labs.arxiv.org/html/2010.11267 *(checked
  2026-12-12)*.
* J. Lin, W.-M. Chen, Y. Lin, J. Cohn, C. Gan, S. Han, "MCUNet: Tiny Deep Learning on IoT Devices", NeurIPS 2020.
  arXiv:2007.10319. https://ar5iv.labs.arxiv.org/html/2007.10319 *(checked 2026-12-12)*.
* J. Lin, W.-M. Chen, H. Cai, C. Gan, S. Han, "MCUNetV2: Memory-Efficient Patch-based Inference for Tiny Deep
  Learning", NeurIPS 2021. arXiv:2110.15352. https://arxiv.org/html/2110.15352v2 *(checked 2026-12-12)*.
* O. Saha, A. Kusupati, H. V. Simhadri, M. Varma, P. Jain, "RNNPool: Efficient Non-linear Pooling for RAM
  Constrained Inference", NeurIPS 2020. arXiv:2002.11921. https://ar5iv.labs.arxiv.org/html/2002.11921 *(checked
  2026-12-12)*.
* C. Banbury et al., "Wake Vision: A Tailored Dataset and Benchmark Suite for TinyML Computer Vision Applications".
  arXiv:2405.00892. https://arxiv.org/html/2405.00892 *(checked 2026-12-12)*. Planned: extra evaluation (fine-grained
  subsets); VWW label error estimate 7.8 %.
* Vendor reference models (MobileNetV1 0.25 @96): Silicon Labs MLTK
  https://siliconlabs.github.io/mltk/docs/python_api/models/tinyml/visual_wake_words.html *(checked 2026-12-12)*;
  TI Tiny ML ModelZoo https://software-dl.ti.com/C2000/esd/mcu_ai/user_guide/examples/visual_wake_words.html
  *(checked 2026-12-12)*; STMicroelectronics case study
  https://www.st.com/content/st_com/en/st-edge-ai-suite/case-studies/people-presence-detection-visual-wake-word.html
  (did not load; numbers from a search snippet only).

## Pruning

* S. Han, J. Pool, J. Tran, W. J. Dally, "Learning both Weights and Connections for Efficient Neural Networks", NeurIPS
  2015. arXiv:1506.02626. Unstructured magnitude pruning with fine-tuning. *(Details from memory, to be checked.)*
* M. Zhu, S. Gupta, "To prune, or not to prune: exploring the efficacy of pruning for model compression", 2017.
  arXiv:1710.01878. Gradual sparsity schedule used in notebooks 63 and 64. *(Details from memory, to be checked.)*

*(Added 2026-12-22 for the structured-pruning plan; bibliographic details not re-checked online yet.)*

* H. Li, A. Kadav, I. Durdanovic, H. Samet, H. P. Graf, "Pruning Filters for Efficient ConvNets", ICLR 2017.
  arXiv:1608.08710. L1-norm filter pruning (not used as the main criterion, see results.md).
* Z. Liu, J. Li, Z. Shen, G. Huang, S. Yan, C. Zhang, "Learning Efficient Convolutional Networks through Network
  Slimming", ICCV 2017. arXiv:1708.06519. BN γ criterion with L1 sparsity training (not used, see results.md).
* P. Molchanov, S. Tyree, T. Karras, T. Aila, J. Kautz, "Pruning Convolutional Neural Networks for Resource Efficient
  Inference", ICLR 2017. arXiv:1611.06440. First-order Taylor criterion.
* P. Molchanov, A. Mallya, S. Tyree, I. Frosio, J. Kautz, "Importance Estimation for Neural Network Pruning", CVPR
  2019. arXiv:1906.10771. Taylor importance on BN parameters, (γ·∂L/∂γ + β·∂L/∂β)² – our criterion.
* Z. Liu, M. Sun, T. Zhou, G. Huang, T. Darrell, "Rethinking the Value of Network Pruning", ICLR 2019.
  arXiv:1810.05270. Pruned architecture trained from scratch vs fine-tuned pruned network (planned control).
* Y. Li, K. Adamczewski, W. Li, S. Gu, R. Timofte, L. Van Gool, "Revisiting Random Channel Pruning for Neural Network
  Compression", CVPR 2022, pp. 191–201. arXiv:2205.05676. https://arxiv.org/abs/2205.05676 *(checked 2026-12-23)*.
  Random channel pruning competitive; no clear winner among importance criteria under equal conditions
  (random-selection control).
* T.-J. Yang et al., "NetAdapt: Platform-Aware Neural Network Adaptation for Mobile Applications", ECCV 2018.
  arXiv:1804.03230. Pruning guided by measured latency on the target device (our latency table).

## Weight clustering

* S. Han, H. Mao, W. J. Dally, "Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization
  and Huffman Coding", ICLR 2016. arXiv:1510.00149. Weight sharing: k-means groups, each weight stored as an index into a
  table (notebooks 88 and 89; ours has one table per output channel). *(Details from memory, to be checked.)*

## Deployment and quantization

* R. David et al., "TensorFlow Lite Micro: Embedded Machine Learning on TinyML Systems", MLSys 2021.
  arXiv:2010.08678. Used: inference engine on the ESP32-S3.
* B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference",
  CVPR 2018. arXiv:1712.05877. Used: INT8 scheme (scale / zero point), PTQ and QAT.

## Evaluation

* T. G. Dietterich, "Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms",
  Neural Computation 10(7), 1998. McNemar's test for paired model comparison (used throughout results.md).
* C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, "On Calibration of Modern Neural Networks", ICML 2017.
  arXiv:1706.04599. ECE (calibration of the KD students).
