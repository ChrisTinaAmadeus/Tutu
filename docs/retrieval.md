# 检索基线与 CIRCO 实验复现

## 演示图库

图片外观由 HSV 颜色直方图和 4×4 分区平均 RGB 表示。文本侧使用中英同义词、从图库提取的标签，以及字词 TF-IDF。「不要人和车」会将这些概念单独计入排除分，「把草地换成水面」会把旧场景和目标场景分开计分。图库内选图还利用其主体标签，便于处理「希望有人骑着它」这样的省略表达。上传图片使用像素特征。搜索分数用于排序，不能解释为命中概率。缺少标注的物体、否定范围和复杂空间关系仍会造成误排。[离线检索实现](../tutu/demo_search.py)

## 预训练模型

实验使用 OpenAI CLIP ViT-B/32 的量化 ONNX 转换版，每个候选图像都有一个 512 维单位向量。输入图片按短边缩放至 224、中心裁剪、按 CLIP 均值与标准差归一化。文字要求通过相同模型的文本编码器得到单位向量。仅图、仅文模式按余弦相似度排序。图文模式先根据当前查询在整个图库中的分数标准差，校准图像和文字两路分数，再分别按 35% 和 65% 加权。首轮排名的前三张候选形成一个新的视觉向量，用来与文字共同重排。参考图本身不参与三张反馈图的选择，在基准评测的最终排名中仍有资格返回。小图库中可用候选不足时只使用首轮分数。第二轮起，英文图文组合会先用照片描述模板增强文字向量，再扣除通用照片和图库均值成分。中文组合继续使用第一轮校准与反馈排序。CIRCO 实验采用官方英文查询。[完整图库实验](round2.md#完整图库结果) [OpenAI CLIP](https://github.com/openai/CLIP) · [固定版本的 ONNX 权重及配置](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523)

在仓库根目录激活虚拟环境，安装可选依赖，下载并校验约 156 MB 的模型文件。默认路径为 `~/.cache/tutu/clip-b32-6b7c523`。可用环境变量 `TUTU_MODEL_DIR` 配置存储路径，模型准备好后可离线运行。

```bash
python -m pip install -r requirements-clip.txt
python -m tutu.circo model
```

要让内置摄影图库也使用 CLIP，可运行下列命令。检索服务器在启动时会校验索引中的模型版本和 ID 顺序。

```bash
python -m tutu.circo index-gallery --catalog gallery/catalog.json --image-dir gallery --output indexes/gallery.npz
python -m tutu --catalog gallery/catalog.json --image-dir gallery --clip-index indexes/gallery.npz
```

## 可选中文编码器

对于以中文检索外部 CLIP 图库的场景，可下载 Sentence Transformers 的多语言文本编码器。该编码器与当前 ViT-B/32 的图像向量对齐，现有图库索引可以直接复用。激活环境后运行下列命令，然后重启 CLIP 服务。模型约 139 MB，权重按平台选择并校验，存放在 `TUTU_MODEL_DIR` 对应的模型缓存中。准备完成后检索全程在本机运行。[发布者的模型说明](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1)

```bash
python -m pip install -r requirements-clip.txt
python -m tutu.circo model
python -m tutu.multilingual
```

带汉字的输入使用多语言编码器，纯英文仍使用已有 CLIP 编码器。没有下载可选权重时，CLIP 继续使用原文本编码器。默认的标签图库使用它自己的中文检索逻辑。

## 复现第一轮缩减图库验证

1. 准备官方 220 个验证查询。下载全部参考图片、全部公开正例，再从其他 COCO 图像中按 `SHA-256("tutu-v1:" + 十进制图像ID)` 升序取前 256 张。合计 1,377 张，所有查询共享同一候选池。这样的候选集合利用了验证标签，适合检查相对排序及运行流程，会比完整图库容易。
2. 只将图片像素送入 CLIP 建立索引。两种用到文字的查询均输入 `shared_concept + 空格 + relative_caption`；仅图查询使用参考图向量。验证标签仅参与候选集构造和计分。
3. 计算每条查询对前 K 个结果的截断平均精度。每出现一个正例，累加该位次的 precision；再除以 `min(K, 该查询的全部正例数)`，最后对查询取算术平均。为与官方示例检索设置一致，实验排序包含参考图。时延包含单条查询的编码、全库相似度计算和取前 50 个结果，图库图片使用预计算向量，计时不含模型加载、索引构建或 HTTP 传输。[CIRCO 官方指标实现](https://github.com/miccunifi/CIRCO/blob/ba9a9346a8840513bc5d0beccdaf6dd0f5c3c6fa/src/evaluation.py) · [SEARLE 的 CIRCO 检索实现](https://github.com/miccunifi/SEARLE/blob/main/src/validate.py)

```bash
python -m tutu.circo_subset --data data/circo-dev
python -m tutu.circo index --data data/circo-dev --pool data/circo-dev/validation-pool.json --index-dir indexes/circo-dev
python -m tutu.circo evaluate --data data/circo-dev --index-dir indexes/circo-dev --clip-ranker feedback-v1 --output data/validation-results.json
```

本次使用 Apple M5 Max 的 CPU、Python 3.12.2、ONNX Runtime 1.32.0、tokenizers 0.23.3、NumPy 2.5.5、Pillow 12.3.0，编码批大小 16。模型推理使用 4 个 CPU 工作线程。可在第一轮记录中核对三种方法的分数、平均及 P95 单查询时延、查询 0 和 13 的前五结果。JSON 中 mAP 单位为 0–1，延迟单位为毫秒。相同输入在不同硬件、数值库和量化算子下可能有细小排序差异。[当前排序的完整结果](circo-optimized-validation.json) · [优化前的基线记录](circo-validation.json)

## 准确率验收

**中文工作台。** 验收集在看排名之前，根据 32 张演示图及其描述固定。38 条语义查询包含 16 条仅文字、18 条图库图文、4 条上传图文。另有 4 条有损裁剪、缩放和压缩后的原图找回查询，单独统计。命中表示首张结果在该查询的可接受图片集合中。判断由项目开发助手编写，尚待真实用户独立复核。[冻结查询与可接受图片](../tests/fixtures/gallery_judgments.json)

| 语义查询，n = 38 | 旧版首位命中 | 新版首位命中 | 旧版 → 新版 nDCG@5 |
| --- | ---: | ---: | ---: |
| 默认双语标签图库 | 31/38 | 35/38 | 0.9292 → 0.9640 |
| 可选 CLIP 图库，升级排序并启用中文编码器 | 9/38 | 31/38 | 0.3704 → 0.9085 |

两种后端的 4 条原图找回查询均为 4/4。默认图库有 5 条从未命中变为首位命中，1 条退步，2 条仍未命中。可选 CLIP 的对照同时更换了组合排序和中文编码器，不能将此行的全部增益归因于单一改动。[默认图库逐条排名](accuracy-gallery.json) · [CLIP 中文查询逐条排名](accuracy-gallery-clip.json)

```bash
python tools/evaluate_gallery.py
# 使用前文生成的图库 CLIP 索引和可选中文权重
python tools/evaluate_gallery.py --clip-index indexes/gallery.npz --clip-ranker feedback-v1 --require-chinese-encoder --baseline-report docs/accuracy-gallery-clip.json
```

工具默认从报告读取旧版前五名并重新运行当前代码。也可用 `--baseline-root` 指向旧版代码目录重新计算旧版结果。不同候选图片、标注或 CLIP 索引会触发指纹校验，比较时须为两种算法提供同一份输入。

**CIRCO 留出查询。** 按查询 ID 的固定哈希将 220 条查询分为 110 条开发与 110 条验收。候选池、查询文字、视觉模型、参考图是否进入排名及指标口径在新旧对照中一致。仅在开发查询选择融合方式和反馈图数量，定型后再计算留出指标。下表的两行使用同一批留出查询；第二行比第一行多 1,792 张干扰图。所有分数均为 mAP@10，置信区间通过按查询配对抽样 10,000 次计算。

| 候选图数 | 旧图文 | 新图文 | 新减旧，百分点（95% 区间） | 仅文字 | 仅图片 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,377 | 43.42% | 67.71% | +24.29（20.34–28.11） | 63.34% | 25.41% |
| 3,169 | 34.68% | 57.17% | +22.48（18.52–26.33） | 53.95% | 17.56% |

在 1,377 张候选的留出实验中，只让文字选择反馈图时为 64.06%，使用图文共同选反馈图后为 67.71%。相比旧图文排序，97 条查询改善、2 条持平、11 条下降。图像反馈可能放大排在前列的错误主体。两组候选池都使用了公开验证正例，完整候选库的对照单独报告。[第二轮验证](round2.md) [开发集选择及留出结果](accuracy-clip.json) · [扩大候选池的逐条结果](accuracy-clip-expanded.json)

```bash
python -m tutu.clip_accuracy --data data/circo-dev --index-dir indexes/circo-dev --sweep --output data/paired-validation.json
python -m tutu.circo_subset --data data/circo-expanded --distractors 2048
python -m tutu.circo index --data data/circo-expanded --pool data/circo-expanded/validation-pool.json --index-dir indexes/circo-expanded
python -m tutu.clip_accuracy --data data/circo-expanded --index-dir indexes/circo-expanded --output data/paired-expanded.json
```

## 完整候选库、验证及测试

完整 COCO 图库可以按 8 MiB 分段下载，并从上一次完成的分段恢复。脚本核对 S3 的 ETag 与逐张图片的 ZIP CRC。全库索引也可按块恢复，为每张有效图片生成一个 512 维向量。若需复现本轮索引，请采用同样的编码批次和归档顺序。压缩包约 20.13 GB，保留压缩包、解压图片与索引时，建议准备 45 GB 可用空间。

```bash
python -m pip install -r requirements-clip.txt
python -m tutu.circo model
python tools/prepare_circo_full.py --data data/CIRCO
python tools/index_circo_full.py --data data/CIRCO --index-dir indexes/circo-full --workers 4
python tools/audit_circo_full.py --data data/CIRCO --index-dir indexes/circo-full --output data/full-gallery-audit.json
```

[下载官方数据的脚本](../tools/prepare_circo_full.py) · [可恢复的全库索引构建](../tools/index_circo_full.py) · [本轮对照方法和结果](round2.md)

也可以按官方说明手动获取验证、测试查询与 COCO 2017 unlabeled 图片（ZIP 约 20.13 GB）和对应的 image info。目录中应存在以下文件。[CIRCO 数据和测试格式](https://github.com/miccunifi/CIRCO) · [COCO 下载](https://cocodataset.org/#download)

```text
data/CIRCO/
  annotations/val.json
  annotations/test.json
  COCO2017_unlabeled/annotations/image_info_unlabeled2017.json
  COCO2017_unlabeled/unlabeled2017/000000xxxxxx.jpg
```

若采用通用索引命令，省去 `--pool` 时会索引元数据列出的全部候选图片。数据、权重、索引可以位于不同磁盘。生成的 `catalog.json` 和 `clip.npz` 同时适用于评测 CLI 和 Web 工作台。

```bash
python -m tutu.circo index --data data/CIRCO --index-dir indexes/circo-full
python -m tutu.circo evaluate --data data/CIRCO --index-dir indexes/circo-full --output data/full-validation.json --predictions-dir data/val-rankings
python -m tutu --catalog indexes/circo-full/catalog.json --image-dir data/CIRCO/COCO2017_unlabeled/unlabeled2017 --clip-index indexes/circo-full/clip.npz
```

正式测试命令会核对 800 个查询编号和完整的 123,403 个图库 ID，再为每个查询导出 50 个互异的整数图片 ID。私有测试标签由官方平台保管。主站接收 JSON，Codabench 接收包含该 JSON 的 ZIP。[CIRCO 官方测试说明](https://github.com/miccunifi/CIRCO#test-evaluation-server)

```bash
python -m tutu.circo submit --data data/CIRCO --index-dir indexes/circo-full --mode combined --output data/submission.json
```

要用官方代码重新核对验证指标，先检出本轮使用的 CIRCO 版本。在带有官方评测依赖的 Python 环境中运行以下命令。核对工具读取三种模式的验证预测、检查测试预测的图片 ID，并生成 Codabench 使用的 ZIP 和包含文件指纹的报告。

```bash
git clone https://github.com/miccunifi/CIRCO.git data/circo-scorer
git -C data/circo-scorer checkout ba9a9346a8840513bc5d0beccdaf6dd0f5c3c6fa
python tools/check_circo_predictions.py --circo-source data/circo-scorer --data data/CIRCO \
  --validation data/full-validation.json --predictions-dir data --val-dir data/val-rankings \
  --test-json data/submission.json --zip-output data/submission.zip --output data/official-check.json
```
