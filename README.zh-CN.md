# LayerNorm 反向计算的保存精度诊断与实验复核

[English](README.md) · [引文与补丁版本核对](SOURCES.zh-CN.md) · [下载 v1.0.0](https://github.com/wwq102039/layernorm-reproducibility/archive/refs/tags/v1.0.0.zip)

只看一次反向计算的结果，能判断均值和逆标准差有没有被舍入吗？取输入 (−6, −5, 3)，上游梯度为 (2, −3, 1)，四种保存方式给出的九个 FP16 梯度分量逐位相同。把上游最后一个数改成 2，四种方式的输入梯度就能分开。

仓库提供这个反例的有理数计算、可以接入本地反向回调的 PyTorch 工具，以及从脱敏实验记录复算论文主要数值的脚本。

## 在本机复核

解压后进入含有 `verify.py` 的目录，使用 Python 3.10 或更新版本。已安装 NumPy 的环境可以直接执行第二行，全程离线运行，无需显卡或模型权重。

```sh
python -m pip install -r requirements.txt
python -B verify.py
```

脚本先核对 [SHA-256 清单](SHA256SUMS.txt)，再运行 7 项数值测试，复算各表主要计数、置信区间和三幅图的绘图数据。末行出现 `PASS: all requested checks completed.` 表示所选检查全部通过。清单覆盖除自身之外的发布文件，修改换行符也会改变文件摘要。

| 想复核的内容 | 论文位置 | 入口 |
|---|---|---|
| 四种保存方式、三元素反例、分组、行序与软件环境 | 表 1–4、图 1 | [定义和计算说明](early/README.md) · `python early/verify.py` |
| 开发组 A、确认组 B，按图像重抽样，等预算对照 | 表 5、图 2 | [记录字段](holdout/README.md) · `python holdout/verify.py` |
| C 组公开补丁与受控样本、回退定位、耗时和显存 | 表 6–9、图 3 | [补丁实验](patch/README.md) · `python patch/verify.py` |
| RTX 4050 与 RTX 5060 笔记本显卡的固定输入回放 | 表 10 | [逐条比对](cross_gpu/README.md) · `python cross_gpu/verify.py` |
| 文献 [3]、[4]、[5]、[8]、[9] 等的原文定位 | 参考文献 1–18 | [题名、版本、章节、提交号与文件摘要](SOURCES.zh-CN.md) |

编号对应中文稿 v23。表 1 给出四种候选的定义。两项均保留 FP32 记为 `wide`，只舍入均值记为 `R`，只舍入逆标准差记为 `M`，两项都舍入记为 `low`。舍入的目标格式为 FP16 或 BF16。

## 如何理解结果

输入梯度单独评分与加入缩放梯度后的联合评分如果选出同一个唯一最优候选，就直接返回。否则保持原保存状态，换用行列交错的正负上游再算一次，以这次联合评分为准。并列时弃权，弃权计入未命中。通用补测用的交错上游与开头反例的定向改动不同。

- B 组共 15,360 条，按需规则触发 212 次。相对单次联合评分，挽回 59 条、损失 3 条，未命中从 88 条减至 32 条，其中误判 28 条、弃权 4 条。
- 双显卡使用相同的固定输入，两份结果表逐字节相同。这批样本只计一次。与早期 B 组相比，重新采集后有 112 条输入指纹改变，判决相同。两台设备的结果不能推广到所有硬件。
- 1,920 个拼接回退案例复用了局部记录。实际整网回退共 12 次，仅覆盖两张图。候选匹配无法单独证明实际存储类型，也不能据此估计部署检出率或训练收益。

## 可选的实跑检查

安装 [PyTorch](https://pytorch.org/get-started/locally/) 后，可用 `python -B verify.py --guard` 增加诊断工具的 CPU 自检与 15 项测试。接入自己的回调或检查已有记录请看[使用说明](guard/README.md)。真实导出可能包含输入、参数和梯度，请保存在本地私有目录中。

使用支持 CUDA 的 PyTorch 运行 `python -B early/replay_cuda.py`，能从头计算三元素反例并逐位核对 400 次反向结果。若本机已有 [Imagenette](https://github.com/fastai/imagenette) 官方压缩包，可运行 `python early/locate_images.py imagenette2-320.tgz` 校验 200 张选样。

其余复核从归档分数、统计量、指纹、核查标记和计时样本开始。仓库不含论文原稿、第三方论文和内核源码、原图、模型权重或原始张量。复算通过只说明发布记录与计算结果相符，完整重跑模型及重新计时还需要相应输入和环境。

## 授权与引用

原创代码和测试使用 [MIT](LICENSE)，原创数据和文档使用 [CC BY 4.0](LICENSES/CC-BY-4.0.txt)。复用数据或说明时请署名 wwq102039，附上[版本链接](https://github.com/wwq102039/layernorm-reproducibility/releases/tag/v1.0.0)和[许可链接](https://creativecommons.org/licenses/by/4.0/)，并说明所做修改。外部资源遵循各自的授权条款。[引用元数据](CITATION.cff)可供文献管理工具使用。
