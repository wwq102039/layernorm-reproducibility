# 论文引文与实现版本核对

下列编号对应中文稿 v23。核对日期为 2026 年 12 月 24 日。链接指向原始来源，页码按指定版本的 PDF 计数。仓库只提供核验说明与文件摘要，第三方论文和源码由各自的作者及项目分发。

## [4] Xinyi Shi 的原文怎样读

[Beyond atol and rtol: Sound Test Oracles for Low-Precision GPU Kernels](https://arxiv.org/abs/2610.38983v2) · arXiv 2610.38983v2 · 2026-11-09 · [PDF](https://arxiv.org/pdf/2610.38983v2)

先看[第 19 页 §7.5](https://arxiv.org/pdf/2610.38983v2#page=19)，再看[第 20 页表 7](https://arxiv.org/pdf/2610.38983v2#page=20)的第三行 Liger #1498。实验使用 RTX PRO 6000。同一输入在旧版上不通过、在修复版上通过，才计为一次配对检出。括号中列的是修复版误报数。表中的 40 组输入对应同一缺陷。numoracle、采用 FP64 参考的 Fair 都检出 40 组，修复版均无误报。采用 PyTorch 参考的 Fair 检出 35 组，修复版误报 5 组。

[§7.4](https://arxiv.org/html/2610.38983v2#S7.SS4) 与 [§7.5](https://arxiv.org/html/2610.38983v2#S7.SS5) 说明了容差如何选择。Fair 使用与评估分开的样本进行校准。Hindsight 选择容差时已经看到了旧版的结果。v23 正文引用的是 Fair 的两列和 numoracle。表中结果不能推出现有容差检验均无效，也不能与本文 C 组在 1,920 个旧版输入上的固定容差结果直接比较。

## [3] Liger-Kernel 的三个提交号分别指什么

[Preserve FP32 LayerNorm statistics for backward](https://github.com/linkedin/Liger-Kernel/pull/1498) · linkedin/Liger-Kernel · PR #1498 · 2026-09-27 23:38:39 UTC 合入 main。

| 角色 | GitHub 提交 | 与本文的关系 |
|---|---|---|
| 合入前的父提交 | [e064108ef633550bdd76e67dbc6f9db043b9255c](https://github.com/linkedin/Liger-Kernel/commit/e064108ef633550bdd76e67dbc6f9db043b9255c) | 本文旧版 |
| PR 分支最后一次提交 | [a2b551c67ff403cc20b56aa58c8c5964052fc05e](https://github.com/linkedin/Liger-Kernel/pull/1498/commits) | GitHub PR 的 head，未作为本文的版本编号 |
| 合入主线的提交 | [0c9e8ad05627b9edb2d4d221c0d5c9387f7ea684](https://github.com/linkedin/Liger-Kernel/commit/0c9e8ad05627b9edb2d4d221c0d5c9387f7ea684) | 本文修复版 |

在 [PR 接口](https://api.github.com/repos/linkedin/Liger-Kernel/pulls/1498)中查 base.sha、head.sha 和 merge_commit_sha，再到[合入提交接口](https://api.github.com/repos/linkedin/Liger-Kernel/commits/0c9e8ad05627b9edb2d4d221c0d5c9387f7ea684)查 parents。此次合入提交只有一个父提交，正好对应旧版。只看 PR 分支的提交列表会漏掉这组对照。

对照 Triton 文件 src/liger_kernel/ops/layer_norm.py 的[旧版第 77–79 行](https://github.com/linkedin/Liger-Kernel/blob/e064108ef633550bdd76e67dbc6f9db043b9255c/src/liger_kernel/ops/layer_norm.py#L77-L79)和[修复版第 77–79 行](https://github.com/linkedin/Liger-Kernel/blob/0c9e8ad05627b9edb2d4d221c0d5c9387f7ea684/src/liger_kernel/ops/layer_norm.py#L77-L79)，旧版先把 mean、rstd 转回输入类型，修复版直接保存。第 190–191 行的目标缓冲区从 [X.dtype](https://github.com/linkedin/Liger-Kernel/blob/e064108ef633550bdd76e67dbc6f9db043b9255c/src/liger_kernel/ops/layer_norm.py#L190-L191) 换成了 [torch.float32](https://github.com/linkedin/Liger-Kernel/blob/0c9e8ad05627b9edb2d4d221c0d5c9387f7ea684/src/liger_kernel/ops/layer_norm.py#L190-L191)。从 GitHub 取得的两个版本源码与实验所用的对应文件分别逐字节一致。PR 同时改了旧版 cuTile 实现，本文实验只覆盖 Triton 路径。源码一致性核验并未重新运行实验。

## [5]、[8] 和 [9] 各自支持什么说法

**[5]** [Backward-State Policy Is Part of the Learning Algorithm](https://arxiv.org/abs/2609.39813v2) · arXiv 2609.39813v2 · 2026-12-17 · [PDF](https://arxiv.org/pdf/2609.39813v2)

作者依次为 Shuxiao Xie、Shuyang Xie、Dezhi Ran、Wei Yang、Tao Xie。前两人的姓与名字首字母相同，这里按全名列出。[第 28 页附录 E.4](https://arxiv.org/html/2609.39813v2#A5.SS4)讨论用保存的归一化输出重构标准化输入时，舍入误差怎样进入缩放参数梯度。本文讨论均值和逆标准差的保存精度，两项研究涉及不同的中间量。

**[8]** [Taming Bitwise Behavior in GPU Kernels with Tensor Core: Black-Box Reconstruction, Compiler Enforcement, and Static Verification](https://arxiv.org/abs/2609.11356v1) · arXiv 2609.11356v1 · 2026-09-10 · [PDF](https://arxiv.org/pdf/2609.11356v1)

作者依次为 Ziteng Yang、Nicholas J. Riasanovsky、Warren Deng、Vivek Sarkar。[第 9 页 §7.1](https://arxiv.org/html/2609.11356v1#S7.SS1)的 Kernels 段明确提到一个 LayerNorm 权重梯度归约内核。本文据此说明该操作已纳入运算顺序测试。

**[9]** [Hawkeye: Reproducing GPU-Level Non-Determinism](https://arxiv.org/abs/2603.20421v2) · arXiv 2603.20421v2 · 2026-05-15 · [PDF](https://arxiv.org/pdf/2603.20421v2)

作者依次为 Erez Badash、Dan Boneh、Ilan Komargodski、Megha Srivastava。[第 5 页 §5.2](https://arxiv.org/html/2603.20421v2#S5.SS2)讨论累加顺序，[第 6 页 §5.4](https://arxiv.org/html/2603.20421v2#S5.SS4)讨论对齐移位时的舍入，[第 8 页 §5.7](https://arxiv.org/html/2603.20421v2#S5.SS7)讨论最终结果的舍入。正文只借用其针对 Tensor Core 矩阵乘加设计测试输入的思路。

## 其余 13 条的核对范围

以下按论文、作者主页、官方文档、会议页面或出版元数据核对。书籍只核对到版次和目录，其余背景文献按表中说明核对，未逐篇重做实验。

| 编号和来源 | 查到的内容 |
|---|---|
| [1] [Layer Normalization](https://arxiv.org/abs/1607.06450v1) | Ba、Kiros、Hinton，1607.06450v1。首段摘要说明单个训练样本内的归一化统计量。 |
| [2] [PyTorch 2.9 LayerNorm](https://docs.pytorch.org/docs/2.9/generated/torch.nn.LayerNorm.html) | 末尾维度、方差的有偏估计和逐元素仿射参数。具体保存类型由 [3] 的实现支持。 |
| [6] [The Accuracy of Floating Point Summation](https://doi.org/10.1137/0914050) | Higham，1993，14(4)，783–799。[作者提供的 PDF](https://nhigham.com/wp-content/uploads/2023/10/high93s.pdf#page=5)第 787 页给出求和顺序影响结果的数值例子。 |
| [7] [Accuracy and Stability of Numerical Algorithms](https://doi.org/10.1137/1.9780898718027) | SIAM 出版页访问受限。[作者书目](https://nhigham.com/accuracy-and-stability-of-numerical-algorithms/)、[出版登记](https://api.crossref.org/works/10.1137/1.9780898718027)与[第二版目录](https://www.maths.manchester.ac.uk/~higham/asna/toc.pdf#page=2)确认 2002 年第 2 版，第 4 章 Summation 从第 79 页开始。 |
| [10] [On the Foundations of Noise-free Selective Classification](https://www.jmlr.org/papers/v11/el-yaniv10a.html) | El-Yaniv、Wiener，JMLR 11(53)，1605–1641，2010。摘要讨论覆盖率和风险。 |
| [11] [Optimal Strategies for Reject Option Classifiers](https://www.jmlr.org/papers/v24/21-0048.html) | Franc、Prusa、Voracek，JMLR 24(11)，1–49，2023。摘要讨论弃权与选择性风险。 |
| [12] [Near-Optimal Bayesian Active Learning with Noisy Observations](https://proceedings.neurips.cc/paper_files/paper/2010/hash/1e6e0a04d20f50967c64dac2d639a577-Abstract.html) | Golovin、Krause、Ray，NeurIPS 23，2010。摘要讨论有成本的自适应测试选择。 |
| [13] [Approximation Algorithms for Cascading Prediction Models](https://proceedings.mlr.press/v80/streeter18a.html) | Streeter，ICML，PMLR 80，4752–4760，2018。摘要讨论级联模型的平均计算成本。 |
| [14] [Imagenette](https://github.com/fastai/imagenette) | fastai 仓库给出 imagenette2-320.tgz 的下载入口。具体取样和排重属于本文实验记录。 |
| [15] [An Image is Worth 16x16 Words](https://iclr.cc/virtual/2021/poster/3013) | ICLR 2021 官方页面列出 Dosovitskiy、Beyer、Kolesnikov 等作者和完整题名。 |
| [16] [A ConvNet for the 2020s](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html) | Liu 等，CVPR 2022。CVF 为 11976–11986，[IEEE 的 DOI 登记](https://api.crossref.org/works/10.1109/CVPR52688.2022.01167)为 11966–11976。按稿中 CVF 链接保留前者。 |
| [17] [MaxViT: Multi-axis Vision Transformer](https://doi.org/10.1007/978-3-031-20053-3_27) | Tu 等，ECCV 2022，Springer 章节与 [Crossref](https://api.crossref.org/works/10.1007/978-3-031-20053-3_27) 均列 459–479。 |
| [18] [Swin Transformer V2](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Swin_Transformer_V2_Scaling_Up_Capacity_and_Resolution_CVPR_2022_paper.html) | Liu 等，CVPR 2022。CVF 为 12009–12019，[IEEE 的 DOI 登记](https://api.crossref.org/works/10.1109/CVPR52688.2022.01170)为 11999–12009。按稿中 CVF 链接保留前者。 |

## 外部文件摘要

下列 SHA-256 取自核对时的文件字节，可供下载原件后比对。重新生成 PDF 或更改换行符都可能改变摘要。版本和来源以原站记录为准。

| 外部文件 | SHA-256 |
|---|---|
| Triton layer_norm.py @ 0c9e8ad | `b4b8ee6f672344b90f79e0cc462ca141be07fa54604fd8126b60e3a0dbc22bb6` |
| Triton layer_norm.py @ e064108 | `c8922cc2bccd8eb80decdc09a2d91676667388edbbf0feb34d51cd3317d48ad0` |
| arXiv 2610.38983v2 | `804767c6855d0c372bb9fb71f33bf55cdc862f78cdb0ed1f2ffc8be255e140ab` |
| arXiv 2609.39813v2 | `16396f0a0ae2c50bdac17b3c7c6ab0e8f809b7975881211317c8353aa24454cc` |
| arXiv 2609.11356v1 | `e4c5e276cde39c96d2f2a77cccbfbe713f282168a22e633c85cd22647e9ce95c` |
| arXiv 2603.20421v2 | `4e9ea2ca68f9be74e8f93e0eb530db501f9e226ba5b185750685f20ed4f9b4a5` |
