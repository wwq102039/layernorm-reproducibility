# 单层回退对模型微调的影响

本包对应中文稿 v27 第 7 节、图 14、表 12。打开[训练验证](结果/训练验证.md)查看简报。以下命令的工作目录为仓库内的 training。

## 直接复算

只需要 Python 3.10 或以上版本和 NumPy，不需要显卡、网络、模型、原始图像或 PyTorch。先解压，在 training 目录打开终端，执行以下命令。结果写入新目录，避免覆盖已有数据。

~~~powershell
python -B -X utf8 框架/v27_analyze.py 实验/v27_DeiT收敛_01 复算
python -B -X utf8 框架/v27_independent.py 实验/v27_DeiT收敛_01
~~~

两份程序独立实现。前者核对文件清单后，重新计算每轮损失、测试准确率、置信区间和预测转移，后者在终端输出交叉核对结果。若有原始 CIFAR-10 二进制归档，可给第二条命令增加参数 `--archive 框架/public_data/cifar-10-binary.tar.gz`，重新核对各划分的索引、标签与像素散列。若安装 Matplotlib 和中文字体，可运行 `python -B -X utf8 框架/v27_plot.py 复算`。字体默认使用 Microsoft YaHei，可用 --font 指定。不同 NumPy 版本重新计算交叉熵可能存在浮点末位差异。

## 如何读数据

- 实验/v27_训练方案.md 是本机开跑前固定的方案，其 SHA-256 记在 manifest.json。方案没有在外部平台注册。训练用过的 CIFAR-10 图像与以往先导研究重叠，不构成全新的外部盲测。
- 实验/v27_DeiT收敛_01/ 下的 split.npz 保存分组内原始行号、类别和逐图像素 SHA-256。训练与验证分别使用官方 data_batch_1 和 data_batch_5，测试使用 test_batch。索引均从 0 开始。筛查完全相同的图像，不保证没有近重复或与 ImageNet 预训练资料重叠。
- 2701 至 2708 各有一对 JSON 和 NPZ。JSON 记录首步参数梯度和输出指纹、相对差、逐轮权重指纹与汇总。NPZ 中 order 是每轮的训练集重排索引。loss 和 correct 是 10×40 个批次的平均损失与命中数。val 为 11×640×10 个分类分数，第 0 轮是未微调的起点。test 为末轮 10000×10 个分类分数。类别采用 CIFAR-10 的 0 至 9 编号。所有 NumPy 文件使用 allow_pickle=False 读取。
- 分支 F 为全修复，M 为第 12 号位置回退，O 为全旧版，R 为首个种子的全修复副本。此处的 M 和 R 仅为训练脚本分支名，与正文第 3 节的保存方式标签无关。R 不纳入统计。首批完整梯度和逐轮权重只保留指纹及差值摘要，离线复算不重建这些张量。
- 结果/steps.csv 汇集 24 次正式微调共 9,600 个更新步骤，epochs.csv 包括初始验证与每轮记录，endpoints.csv 为末轮结果。train_pct 是该轮在线训练准确率，模型随批次更新。初始验证没有训练损失，保留空值。pairs.csv 列示逐对差值，flips.csv 仅列分类预测不同的测试图。before 是回退配置，after 是全修复，二者训练预算相同。diff 中正值指全修复数值更高，损失越低越好。val_avg_ce 按验证交叉熵的梯形积分除以轮数，train_change 和 val_change 为第 10 轮减第 8 轮。grad_rel 与 weight_rel 均为二范数之比，未乘 100。
- 统计单位为样本顺序种子。主比较为 F−M 末轮准确率，F−O 和其他指标均辅助描述。自由度 7，双侧 95% 配对 t 区间。敏感性分析在零假设下假定配对差可独立翻转符号，枚举 256 种正负组合，以绝对均差大于或等于观测值的比例给出双侧 p 值。各个样本顺序共用图像和模型初值，不把测试图像与种子的笛卡尔积计为独立样本。批次顺序改变不等同于重新初始化模型。
- 原始运行附 SHA256SUMS.txt，仓库根目录的 SHA256SUMS.txt 覆盖全部发布文件（校验单自身除外）。散列用于检测拷贝差异。只包含训练数值、指纹和科研代码，不分发 CIFAR 图像、模型权重、第三方内核源码或可执行运行时。

## 重新训练

重跑训练另需支持 BF16 的 CUDA 显卡。原环境为 Windows、RTX 4050 Laptop GPU、Python 3.10.19、PyTorch 2.9.1+cu128、NumPy 2.2.6、兼容的 Triton 3.5.1。关闭 TF32 与 cuDNN 基准搜索，请求确定性算法。跨设备与软件版本不保证逐位一致。把下列公开资料放到框架目录中指定的相对位置，下载许可按各原始来源执行。

1. [CIFAR-10 官方 binary version](https://www.cs.toronto.edu/~kriz/cifar.html) 放到 public_data/cifar-10-binary.tar.gz。
2. [DeiT-Tiny/16 ImageNet 权重](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k) 放到 public_vit/model.safetensors。图像经带抗锯齿的双三次插值放大到 224×224，截断至 [0,1]，按 ImageNet 均值与标准差归一化。用 320 张训练图的 FP32 特征，以 FP64 解正则系数为 1 的岭回归，再将分类头写入 FP32。此后所有分支单独更新全部参数。
3. [Liger-Kernel 历史补丁](https://github.com/linkedin/Liger-Kernel/pull/1498) 的[旧版归档](https://codeload.github.com/linkedin/Liger-Kernel/tar.gz/e064108ef633550bdd76e67dbc6f9db043b9255c)和[修复版归档](https://codeload.github.com/linkedin/Liger-Kernel/tar.gz/0c9e8ad05627b9edb2d4d221c0d5c9387f7ea684)分别保存为 public_liger/sources/完整提交号.tgz。归档和内核文件按 liger_versions.py 中的固定散列校验。载入器使用 public_liger/runtime 或已安装的兼容 Triton。原始资料 SHA-256 在 manifest.json 和 liger_versions.py 中。若上游重新打包导致散列变化，应先独立核查来源。
4. 在框架目录运行 `python -B -X utf8 -u v27_train.py --name v27_DeiT收敛_复跑01`。使用新名称避免覆盖。完成后对新目录运行两份复核脚本。训练使用真实反向传播，补测从未写入优化器。复算准确率只需执行前两条 CPU 命令。


### 许可和数据来源

本项目的原创记录和说明适用 CC BY 4.0，代码适用 MIT。CIFAR-10 来自 Alex Krizhevsky、Vinod Nair 和 Geoffrey Hinton。文件中的类别编号、样本索引与指纹用于对齐官方划分，第三方数据及模型的权利仍归原权利人。未包含图片、预训练参数或第三方包。运行训练脚本前应核实来源和相应条款。

首组另有一份全修复副本用于一致性检查。另见 [pilot](pilot/README.md) 的早期训练，未混入上面的 8 组统计。
