# LayerNorm 反向计算的保存精度诊断与实验复核

[English](README.md) · [引文与补丁版本核对](SOURCES.zh-CN.md) · [下载 v1.1.0 数据和代码](https://github.com/wwq102039/layernorm-reproducibility/archive/refs/tags/v1.1.0.zip)

只看一次反向计算的结果，能判断均值和逆标准差有没有被舍入吗？取输入 (−6, −5, 3)，上游梯度为 (2, −3, 1)，四种保存方式给出的九个 FP16 梯度分量逐位相同。把上游最后一个数改成 2，四种方式的输入梯度就能分开。

仓库提供这个反例的有理数计算、可以接入本地反向回调的 PyTorch 工具，以及从脱敏实验记录复算论文主要数值的脚本。

## 本次新增

- [D 组整网实验](network/README.md)记录了 100 张图像、1,000 次整网运行和 24,000 条逐层观测。另附同图复跑、单项舍入干预和两种确定性设置的重复记录。四候选下，单次联合与按需补测分别定位 709 和 775 次回退。已知只有新旧两版时，二选一定位 800 次。[查看 85 条变化记录](case/results/transitions.csv)，其中 66 条是回退，19 条是全修复对照。
- [实际训练](training/结果/训练验证.md)中，预训练 DeiT-Tiny 在 CIFAR-10 上完成 24 次微调和 1 次同版对照。修复中间一处 LayerNorm 后，每组有 10 至 41 张测试图改变预测。8 组的测试准确率均差为 +0.01875 个百分点，95% 配对区间为 [−0.02280, +0.06030]。没有观察到稳定的准确率增益，也不能证明两版等效。补测梯度从未参与参数更新。
- [逐步损失](training/结果/steps.csv) · [逐轮曲线](training/结果/epochs.csv) · [末轮结果](training/结果/endpoints.csv) · [配对差](training/结果/pairs.csv) · [逐图改判](training/结果/flips.csv) · [验证与测试分数、划分和顺序](training/实验/v27_DeiT收敛_01) · [早期先导数据](training/pilot/README.md)

## 在本机复核

解压后进入含有 `verify.py` 的目录，使用 Python 3.10 或更新版本。已安装 NumPy 的环境可以直接执行第二行，全程离线运行，无需显卡或模型权重。

```sh
python -m pip install -r requirements.txt
python -B verify.py
```

脚本先核对 [SHA-256 清单](SHA256SUMS.txt)，再运行 7 项数值测试，复算各表主要计数、置信区间、绘图数据和训练结果。末行出现 `PASS: all requested checks completed.` 表示所选检查全部通过。清单覆盖除自身之外的发布文件，修改换行符也会改变文件摘要。

| 想复核的内容 | 论文位置 | 入口 |
|---|---|---|
| 四种保存方式、三元素反例、分组、行序与软件环境 | 表 1–3、9，图 12 | [定义和计算说明](early/README.md) · `python early/verify.py` |
| 开发组 A、确认组 B，按图像重抽样，等预算对照 | 表 4、5，图 3–5 | [记录字段](holdout/README.md) · `python holdout/verify.py` |
| C 组公开补丁与受控样本、回退定位、耗时和显存 | 表 6、7、11，图 2、6–8、13 | [补丁实验](patch/README.md) · `python patch/verify.py` |
| RTX 4050 与 RTX 5060 笔记本显卡的固定输入回放 | 表 10 | [逐条比对](cross_gpu/README.md) · `python cross_gpu/verify.py` |
| A 至 C 组图表的 13 份 CSV | 图 2–8、12–13 | [绘图数据](graphdata/README.md) · `python graphdata/verify.py` |
| D 组逐层打分、重复性与同图干预 | 表 8，图 9–11 | [数据说明](network/README.md) · `python network/verify.py` |
| 25 个层位的单个案例与定位结果变化 | 图 1，第 5.5 节 | [逐例复核](case/README.md) · `python case/verify.py` |
| 训练阶段与测试准确率 | 表 12，图 14 | [训练复核](training/README.md) · `python training/verify.py` |
| 历史文献与实现核对 | v23 参考文献 1–18 | [题名、版本、章节、提交号与文件摘要](SOURCES.zh-CN.md) |

上表按中文稿 v27 编号，子目录中的历史图表与引文按当时版本编号。[v1.0.0](https://github.com/wwq102039/layernorm-reproducibility/releases/tag/v1.0.0) 对应 v23。表 1 给出四种候选的定义。两项均保留 FP32 记为 `wide`，只舍入均值记为 `R`，只舍入逆标准差记为 `M`，两项都舍入记为 `low`。舍入的目标格式为 FP16 或 BF16。

## 如何理解结果

输入梯度单独评分与加入缩放梯度后的联合评分如果选出同一个唯一最优候选，就直接返回。否则保持原保存状态，换用行列交错的正负上游再算一次，以这次联合评分为准。并列时弃权，弃权计入未命中。通用补测用的交错上游与开头反例的定向改动不同。

- B 组共 15,360 条，按需规则触发 212 次。相对单次联合评分，挽回 59 条、损失 3 条，未命中从 88 条减至 32 条，其中误判 28 条、弃权 4 条。
- 双显卡使用相同的固定输入，两份结果表逐字节相同。这批样本只计一次。与早期 B 组相比，重新采集后有 112 条输入指纹改变，判决相同。两台设备的结果不能推广到所有硬件。
- 1,920 个拼接回退案例复用了局部记录。C 组实际整网回退共 12 次，覆盖两张图。D 组另有 800 次回退。复跑和人工干预不能计作额外独立图像。候选匹配无法单独证明实际存储类型，也不能据此估计部署检出率或训练收益。

## 可选的实跑检查

安装 [PyTorch](https://pytorch.org/get-started/locally/) 后，可用 `python -B verify.py --guard` 增加诊断工具的 CPU 自检与 15 项测试。接入自己的回调或检查已有记录请看[使用说明](guard/README.md)。真实导出可能包含输入、参数和梯度，请保存在本地私有目录中。

使用支持 CUDA 的 PyTorch 运行 `python -B early/replay_cuda.py`，能从头计算三元素反例并逐位核对 400 次反向结果。若本机已有 [Imagenette](https://github.com/fastai/imagenette) 官方压缩包，可运行 `python early/locate_images.py imagenette2-320.tgz` 校验 A 至 D 组的 300 张选样。

其余复核从归档分数、统计量、指纹、核查标记、计时样本、训练损失和分类分数开始。仓库不含论文原稿、第三方论文和内核源码、原图、模型权重或原始网络激活张量。D 组采集代码供审阅，依赖历史工作区。复算通过只说明发布记录与计算结果相符，完整重跑模型及重新计时还需要相应输入和环境。

## 授权与引用

原创代码和测试使用 [MIT](LICENSE)，原创数据和文档使用 [CC BY 4.0](LICENSES/CC-BY-4.0.txt)。复用数据或说明时请署名 wwq102039，附上[版本链接](https://github.com/wwq102039/layernorm-reproducibility/releases/tag/v1.1.0)和[许可链接](https://creativecommons.org/licenses/by/4.0/)，并说明所做修改。外部资源遵循各自的授权条款。[引用元数据](CITATION.cff)可供文献管理工具使用。
