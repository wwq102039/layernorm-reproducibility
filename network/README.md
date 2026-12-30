# LayerNorm 整网复核材料 · D 组

本包对应中文稿 v25 第 4.3 节、第 5.5 至 5.7 节及表 8、图 8 至图 10。包含从逐层分数开始复算结果所需的记录，不含原图、原始图像张量、模型权重或第三方内核源码。图号沿用 v25，图 8 至 10 在 v27 中为图 9 至 11。复算不需要显卡和网络。

## 快速复核

在解压后的目录用 Python 3.10 及以上版本和 NumPy 执行。参考环境为 Python 3.10.19 和 NumPy 2.2.6。路径带空格时请加引号。

~~~text
python -B -X utf8 recheck.py
~~~

脚本校验包内 SHA-256，独立重建七条规则的判断和触发，在临时目录内重做统计，与包内全部结果表逐项比较。浮点数允许 1e-12 相对或 1e-15 绝对偏差。最后显示 PASS 表示记录相符，不能验证设备来源或证明每次重新采集都会产生相同浮点位串。

只用标准库复核主实验可执行第一条。下方命令输出到未占用的新目录。最后一条仅重绘三张新图，需要 Matplotlib 3.10、NumPy 和中文字体，可加 --font 指定字体文件。

~~~text
python -B scripts/v25_verify.py --data data/main
python -B scripts/v25_metrics.py --data data/main --out stats_new
python -B scripts/v25_impact.py --data data/main --out impact_new
python -B scripts/v25_secondary.py --data data/main --replay data/rerun --mix data/mix --normal data/normal --det data/det --out secondary_new
python -B scripts/v25_figures.py --stats results/stats --secondary results/secondary --impact results/impact --out charts_new
~~~

## 阅读顺序

- protocol 保留本地事前方案与两份事后方案，读取 D 组结果后追加的项目与原主比较分开。data/sample 为图像指纹和标签清单。原相对路径及跳过项已改用带组别前缀的 SHA-256。列名与 early/panels.csv 一致，image 为模型内编号，panel_id 为跨模型序号，使用本地 Imagenette 包可用根目录的 early/locate_images.py 校验。local_chain.json 与原始方案中的散列指向原始采集，公布版使用单独的文件清单。未核对与预训练数据间的重叠。
- data/main 为 1,000 次整网运行及 24,000 条逐层记录。每张图有 2 次全修复和 8 次回退，两个模型各 50 张且互不复用。以 model、image、dtype、arm、target 关联整网和逐层记录，image 及 layer 从零计，target 为 -1 表示全修复。轮换层按图像编号选取，各层频率不同。data/bridge 补充了在 C 组两张旧图上的 16 次接入检查及 384 条逐层记录。图像按模型内编号计，不能与 D 组合并。
- results/stats/report.md 为主结果。表 8 来自 methods.csv，图 8 来自 paired.csv、images.csv。cases.csv 保存每次判定。by_group.csv 中 all 与子组合计不可相加。补测 353 次，扩展规则触发集合包括这 353 次和另 41 次，实际额外调用共 394 次。调用次数不能解释为耗时百分比。
- 图 9 来自 results/stats/methods.csv 和 results/secondary/mixed_methods.csv。data/mix 是相同 100 张图像上的 200 次全修复对照及 1,600 次人工干预。R 只对均值舍入，M 只对逆标准差舍入。转回 FP32 后再反向，故该表 saved 始终为 float32。changed_stats 统计指定项经舍入后发生位变化的行数。位置正确与类型正确分开统计。两候选不能输出 R、M。
- 图 10 来自 results/impact/impact.csv。按图像比较对应全修复和回退的输入梯度相对二范数差异，未给出训练效果推断。groups.csv 包含按模型、精度和位置的分组统计。failures.csv 列出按需规则的 25 次失败。data/mix/exception.csv 为唯一一次图像梯度不变的末层案例，两版保存值统一转 FP32 比较。原始梯度与补测梯度分别保存差异计数。
- data/rerun 原样重复主试验。results/secondary/differences.csv 记录逐行差异，2 次梯度指纹不同，其中全修复梯度的变化连带影响了 4 次差值统计。七种规则的逐层标签均未变。data/normal 与 data/det 各 80 次，只针对两个 ViT FP16 样本。results/secondary/repeats.csv 中 image_grad、score_hash、decisions 等列是 20 次内不同值的数量。所有重复试验均不增加独立样本数。
- figures 下提供 PNG，重绘脚本还可生成 PDF 和 SVG。scripts 为独立复算代码。local_source 仅供审阅本机采集与封存逻辑，依赖原研究工作区的历史目录和已校验文件，不能独立重新采集。local_chain.json 是原机的 JSON 片段、导出表、方案和校验清单的核查摘要，不属于离线复算必备输入。

## 评分字段与记录勘误

wide 表示两项均保留 FP32，low 表示两项都舍入到输入精度。d_、s_、p_ 前缀分别为只用输入梯度、首次联合及补测联合时四个候选的分数。未追加反向时 p_ 为空。最低分并列则弃权。标签反映候选拟合，不能证明真实存储类型。ratio 是三项梯度相对指定容差的最大倍数，超过 1 告警。固定容差只判超限，表中无精确类型结果。grad_changed_words 记录逐个 16 位梯度元素的位串变化。

data/mix/manifest.json 中 env.seed 为复用历史环境函数返回的固定字段 122212。采集脚本 v25_mixed.py 实际调用 torch.manual_seed(d.SEED)，v25_collect.py 的 d.SEED 为 122929。保留原清单不改，此处以代码为准。全部额外干预均使用已冻结的输入、层位和既有权重，不做随机重抽。主实验元数据和图像配对重抽的种子均为 122929。
