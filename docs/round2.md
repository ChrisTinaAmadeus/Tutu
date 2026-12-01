# 第二轮准确率验收

2026 年 12 月 1 日，本轮使用上一轮本地工作台的排序作为对照。中文标签图库和预训练 CLIP 分别验收。两类结果所用的查询、图库大小和相关性定义不同。

## 中文工作台

在查看本轮候选排名之前，按 32 张照片的可见内容写定 42 条新需求及可接受的图片 ID。包含 16 条纯文字、20 条图库参考图加文字，以及 6 条上传图加文字。另附同一批需求的英文译文，便于检验跨语言表现。两种语言的结果应分别报告，不能作为 84 个独立样本。[冻结的需求和判断](../tests/fixtures/gallery_judgments_v2.json)

| 默认标签图库的表现 | 上一版 | 第二轮候选 |
| --- | ---: | ---: |
| 新 42 条需求的首位命中数 | **35/42** | 34/42 |
| 新 42 条需求的 nDCG@5 | **0.9080** | 0.8842 |
| 上一轮 38 条语义需求的首位命中数 | 35/38 | **37/38** |

**默认保留上一版。** 候选改写了中文否定与替换条件的处理。已知问题上的改善没有在新题中重现。例如，用小教堂做参考，要求「也要山峰和日照，去掉教堂，前景换成碎石坡上的徒步者」，上一版的第一张是「日照三峰」，候选将它移出了前五名。六条上传图加文字的查询均保持首位命中。新需求和判断由开发助手编写，尚未经过独立真人复核。[新题逐条结果](round2-gallery.json) · [旧题回归结果](round2-gallery-regression.json) · [保留供复查的候选补丁](experiments/chinese-syntax-v2.patch)

### 复查默认排序

以下命令在当前工作台上重新运行新题。报告保存着上一版的前五名。当前默认已回退，所以重新运行时将看到两列相同的结果。要复查实验中的候选，请在独立的源码副本中应用补丁，然后把该副本传给 `--engine-root`。

```bash
python tools/evaluate_gallery.py --judgments tests/fixtures/gallery_judgments_v2.json \
  --baseline-report docs/round2-gallery.json
```

### 团队盲评

运行下列命令可以得到一份可单独打开的 HTML。工具把两种算法的前五名取并集、去重并随机排列。页面显示原始要求、参考图和候选照片，隐藏算法及已有判断。评审者可以将每张图标为「相关」「不相关」或留作「未评」，再导出自己的 JSON。`query_id` 和 `image_id` 用于对应原始排名；未展示的图片不具有人工评分。本次报告的数字来自预先固定的内部判断。[盲评工具](../tools/blind_gallery_review.py)

```bash
python tools/blind_gallery_review.py --judgments tests/fixtures/gallery_judgments_v2.json --report docs/round2-gallery.json
```

## CLIP 应用侧检查

图像索引保持不变。候选 `contrastive-v2` 同时编码原要求与照片描述模板，再从查询向量中减去一部分通用「照片」特征和图库平均特征，继续使用上一轮的两阶段图文排序。原版 `feedback-v1` 可以用 `--clip-ranker` 显式选择。该开关适用于 Web 服务和 CIRCO 的评测与预测生成命令。

| 同一批 42 个素材任务 | 上一版首位命中数 | 候选首位命中数 | 上一版 → 候选 nDCG@5 |
| --- | ---: | ---: | ---: |
| 中文，使用可选中文编码器 | 30/42 | 28/42 | 0.8849 → 0.8642 |
| 英文译文 | 36/42 | 36/42 | 0.9437 → 0.9469 |

新模板在这组中文素材需求上有退步，英文首位命中数持平。纯文字模式仍使用同一个文本向量排序。这张表包含纯文字及图文任务；每一种查询模式的分项成绩与完整前五名保存在对应的记录里。[中文结果](round2-gallery-clip-zh.json) · [英文结果](round2-gallery-clip-en.json)

```bash
python tools/evaluate_gallery.py --judgments tests/fixtures/gallery_judgments_v2.json \
  --clip-index indexes/gallery.npz --clip-ranker contrastive-v2 --require-chinese-encoder \
  --baseline-report docs/round2-gallery-clip-zh.json
python tools/evaluate_gallery.py --judgments tests/fixtures/gallery_judgments_v2.json --language en \
  --clip-index indexes/gallery.npz --clip-ranker contrastive-v2 \
  --baseline-report docs/round2-gallery-clip-en.json
```

## CIRCO 对照方法

沿用 110 条公开开发查询选择方法与系数，冻结后使用上一轮相同的 110 条公开留出查询验收。主指标为 mAP@10。主比较的查询文本由公开的共同概念和相对描述拼接得到。另做一项诊断，只提供相对描述，从而模拟用户省略参考图主体的情况。每项新旧对照共用同一份索引、相同的图库顺序和同一组查询。这批公开留出查询在上一轮已经用于验收，本轮没有据此重新选择参数。95% 置信区间按查询配对重复抽样 10,000 次。[开发选择记录](clip-v2-development.json)

在同一批留出查询上，缩减图库的主指标在 1,377 张候选上从 67.71% 升到 69.46%，在 3,169 张上从 57.17% 升到 59.55%。两个区间都包含零。最终以完整图库的结果判断是否更换默认排序。[1,377 张](clip-v2-small.json) · [3,169 张](clip-v2-expanded.json)

本轮先固定候选，再比较完整图库。首次全库对照前，先定下了启用英文候选的两项条件。主口径配对区间下限须高于零，且只用相对描述时平均分须持平或上升。中文 CLIP 默认继续使用上一版。可用 `--clip-ranker feedback-v1` 或 `--clip-ranker contrastive-v2` 固定用于图文组合的版本。默认路由检查文字中的字母。至少有一个 ASCII 英文字母，且所有字母都是 ASCII 时使用英文路径。含汉字的中英混合输入走上一版，标点和数字不影响判断。只使用 ASCII 字母的其他语言也会进入英文路径。

## 完整图库结果

全库由 123,403 张 COCO 2017 unlabeled 图片组成。逐张核对 JPEG 的 CRC 后，对全部 512 维图像向量核查 ID 与范数，并抽取 256 张按原批次重新编码，结果逐维相同。上一轮缩减图库按不同批次编码，重叠 3,169 张的向量余弦中位数为 0.9849；本轮两种方法均使用同一份完整索引。[全库审计与文件指纹](full-gallery.json)

主指标来自原先冻结的 110 条留出查询，两个版本的配对比较均以查询为抽样单位。

| 给定的查询文字 | 上一版 mAP@10 | 候选 mAP@10 | 差值，百分点 | 配对 95% 区间，百分点 |
| --- | ---: | ---: | ---: | --- |
| 共同概念与相对描述 | 16.20% | 20.67% | +4.47 | ［+2.14，+6.95］ |
| 仅相对描述 | 6.895% | 8.244% | +1.35 | ［-0.13，+3.03］ |

主口径中，42 条查询改善，44 条持平，24 条下降。完整图库达到预定条件，英文图文组合默认使用 `contrastive-v2`，中文继续使用 `feedback-v1`。[逐查询配对结果](experiments/round2/clip-full.json) · [省略共同概念的结果](experiments/round2/clip-full-relative-only.json)

在同一批 110 条查询、同一份全库索引上，最早的固定图文加权为 8.04%，第一轮反馈排序为 16.20%，本轮英文排序为 20.67%。同批仅图片为 2.01%，仅文字为 16.41%。例如，第 10 条要求远处有邮轮、前景有灯塔，单条 AP@10 从 0 升到 0.50。第 31 条要求煎锅里的食物更小，且有切片胡萝卜，AP@10 从 0.43 降到 0.11。[同一图库上的第一轮和单模态基线](experiments/round2/clip-original-full.json) · [本轮逐题分数](experiments/round2/clip-full.json)

### 正式格式的公开验证和测试预测

全量验证使用全部 220 条公开查询，含前述开发与留出两半。默认路由在 220 条验证及 800 条测试查询上均选择 `contrastive-v2`。显式指定该方法得到的全部预测与默认入口导出的 JSON 逐字节相同。三种模式各导出前 50 名，在官方代码上复核 12 个 mAP 数值，均与本地计算一致到六位小数。

| 模式 | mAP@5 | mAP@10 | mAP@25 | mAP@50 | 查询时延 P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 仅图 | 1.51% | 1.71% | 2.22% | 2.54% | 2.5 ms |
| 仅文字 | 16.26% | 16.86% | 18.65% | 19.42% | 5.7 ms |
| 图文组合 | 21.80% | 22.12% | 23.99% | 24.83% | 12.9 ms |

另已为 800 条隐藏答案的测试查询各生成 50 个不同的图库图片 ID，逐条检查格式并打包。正式测试分数须由官方平台返回。测试预测可直接交给负责提交的队友，本次在本地生成、校验并打包。[测试预测 ZIP](experiments/round2/circo-test-predictions.zip) · [三模式验证原始记录](experiments/round2/full-validation.json) · [官方计分复核与预测文件 SHA-256](experiments/round2/official-validation-check.json)

### 完整图库的实际检索速度

将全量稳定排序改为先选出前 K 的分数，再只对入选结果排序；同分时仍保留原图库顺序。交替运行两种实现在相同 110 条留出查询上的 `feedback-v1` 图文搜索，逐一核对前 50 个 ID 和分数，全部相同。本机单条查询的中位耗时从 24.9 ms 降至 9.6 ms，P95 从 25.6 ms 变为 10.4 ms。耗时含文本编码和完整图库排序，不含建库、模型加载及 HTTP 传输。[计时原始记录](experiments/round2/topk-timing.json)

复现新旧算法和速度对照时，使用同一份完整图库索引。

```bash
python -m tutu.compare_clip_rankers --data data/CIRCO --index-dir indexes/circo-full --output data/clip-full.json
python -m tutu.compare_clip_rankers --data data/CIRCO --index-dir indexes/circo-full --split holdout --relative-only --output data/clip-full-relative-only.json
python -m tutu.clip_accuracy --data data/CIRCO --index-dir indexes/circo-full --split holdout --output data/clip-original-full.json
python -m tools.benchmark_topk --data data/CIRCO --index-dir indexes/circo-full --output data/topk-timing.json
```
