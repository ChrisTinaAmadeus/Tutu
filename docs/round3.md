# 外部数据监督训练

## 本轮结果

**通用英文检索继续默认使用 `contrastive-v2`。监督模型可通过 `--composition-model` 单独启用。** 本轮固定了 CLIP 图像和文本编码器，仅训练图文融合层。共使用 9,800 条训练三元组。下表的外部验证查询仅用于评测。

| 外部验证集 | 查询 / 候选图 | 原版 R@1 → 训练后 | 原版 R@10 → 训练后 | R@10 差值及配对 95% 区间，百分点 |
| --- | ---: | ---: | ---: | --- |
| LaSCo 自然场景 | 400 / 794 | 15.00% → 22.75% | 56.00% → 65.00% | +9.00［+5.50，+12.50］ |
| FashionIQ 三类混合 | 360 / 700 | 18.61% → 27.22% | 46.67% → 59.44% | +12.78［+8.61，+17.22］ |

两行使用本轮抽样得到的参考图和目标图作为各自的候选集合。每条查询在排序时排除自己的参考图。R@10 区间按同一批查询配对抽样 5,000 次。完整 R@5、MRR、各服装品类、内部选参及训练误差保存在同一记录中。[外部训练与验证记录](experiments/round3/training.json) · [模型权重](../models/composition-round3.npz)

### 在数千件同类服装中检索

保持 360 条查询及目标不变，按官方清单扩展候选库。连衣裙有 3,494 张，衬衫 5,715 张，上衣 4,844 张，分别覆盖各自官方验证清单的 91.54%、90.06%、90.15%。缺图、跨集重叠、相同像素及占位商品图均按固定规则处理。

| 360 条查询，每类 120 条 | 原版 | 训练后 |
| --- | ---: | ---: |
| 首位命中 R@1 | 6.94% | 10.83% |
| 前十命中 R@10 | 22.50%（81 条） | 25.56%（92 条） |
| 前五十命中 R@50 | 39.72% | 46.67% |

有 24 条查询新进入前十，也有 13 条跌出。R@10 提高 3.06 个百分点，配对 95% 区间为［−0.28，+6.39］，这批查询仍不足以确认增益稳定。官方验证清单中未取得或被过滤的候选和实际分项排名均可复核。[完整品类覆盖及 360 条查询逐项排名](experiments/round3/fashioniq-catalog.json)

### 试用训练后的衬衫检索

本机的衬衫工作台使用与扩展评测相同的 5,715 张候选。打开「添加参考图」，搜索并选择商品编号 `B006AJXW0A`，输入 `is black with red and yellow pattern and has a red logo`。目标商品 `B008F061QO` 在原版排第 9，训练后排第 1。这个例子的首位结果、来源照片和方法标签均已用浏览器实际核对。[打开本机衬衫工作台](http://127.0.0.1:8768)

队友准备好上述 FashionIQ 抽样特征后，可用以下命令下载扩展候选、复现评测和启动相同的品类工作台。

```bash
FASHION_DATA="$HOME/.cache/tutu/training-round3/fashioniq"
python tools/evaluate_fashioniq_catalog.py prepare --data "$FASHION_DATA"
python tools/evaluate_fashioniq_catalog.py evaluate --data "$FASHION_DATA" --report data/fashioniq-catalog.json
python tools/evaluate_fashioniq_catalog.py export --data "$FASHION_DATA" --category shirt
python -m tutu --port 8768 --catalog "$FASHION_DATA/web-shirt/catalog.json" --image-dir "$FASHION_DATA/images" \
  --clip-index "$FASHION_DATA/web-shirt/clip.npz" --composition-model models/composition-round3.npz
```

### 在完整 CIRCO 图库上的迁移

| 110 条留出查询 / 123,403 张图 | 原版 mAP@10 | 训练后 mAP@10 | 差值及配对 95% 区间，百分点 |
| --- | ---: | ---: | --- |
| 共同概念和相对描述 | 20.67% | 16.01% | -4.67［-7.08，-2.22］ |
| 仅相对描述 | 8.24% | 9.23% | +0.99［-1.06，+3.17］ |

主口径中，15 条查询改善，48 条持平，47 条下降。[主比较逐题记录](experiments/round3/circo-full.json) · [仅相对描述对照](experiments/round3/circo-relative-only.json)

在 32 张工作台图库上用 42 条既有素材任务做回归，英文 CLIP 首位命中由 36/42 变为 33/42。相同任务用中文表达时，系统沿用原中文方法，42 条查询的前五名逐项相同。本轮两种训练来源中的修改描述都是英文。[英文应用结果](experiments/round3/gallery-en.json) · [中文回归](experiments/round3/gallery-zh.json)

全部 220 条公开验证查询上，监督模型的图文 mAP@10 为 16.09%。用 CIRCO 原版评测器复算三种检索方式的 12 项 mAP，与本地计算一致到六位小数。[全验证集实测](experiments/round3/circo-validation.json) · [官方代码的本地复核](experiments/round3/circo-validation-official.json)

### 两个训练来源各自带来了什么

固定最终模型在训练集内部选定的系数，比较以下四个训练条件。表内为外部抽样验证集 R@10。

| 用于拟合的三元组 | LaSCo | FashionIQ |
| --- | ---: | ---: |
| 仅 8,000 条 LaSCo | 64.75% | 57.78% |
| 仅 1,800 条 FashionIQ | 62.75% | 58.89% |
| 3,200 条 LaSCo + 1,800 条 FashionIQ | 65.00% | 59.44% |
| 8,000 条 LaSCo + 1,800 条 FashionIQ | 65.00% | 59.44% |

固定参数后，在这两组查询上，把 LaSCo 从 3,200 增至 8,000 时 R@10 均持平。两个来源合练与只用单一来源时的点估计差距也较小。[四组原始记录](experiments/round3/training-source-comparison.json)

## 验收方案

本轮使用外部训练集的参考图、修改描述、目标图来学习融合参数。冻结 Tutu 现有的 CLIP ViT-B/32 图像与文本编码器，并复用线上图像索引。数据按各自的来源与划分记录，外部验证查询及 CIRCO 的公开相关性标签仅用于计分。

在首次查看本轮外部验证或 CIRCO 对照前，固定以下口径。每个外部来源在选定的独立验证查询和固定候选池上计算 R@1、R@5、R@10 和 MRR，以现有的英文图文算法 `contrastive-v2` 作对照。R@10 是已标注目标出现在前十名的查询比例，MRR 是目标排名倒数的平均值。候选池规模随结果报告。

跨数据集迁移沿用原先的 110 条 CIRCO 留出查询和完整的 123,403 张 COCO 图库，比较 mAP@10，并按查询配对重采样 10,000 次。该组查询在以前的版本评测中已经使用。另行测试仅使用相对描述的同批查询。若主指标差值的 95% 区间下限高于零、仅相对描述的均值持平或提高，且各外部来源的 R@10 不下降，再更新英文默认版本。其余情形下保留当前默认，提供可显式加载的训练权重供团队复核。中文与纯图片、纯文字检索沿用各自已有方法。

## 数据来源与选择

| 数据集 | 与 Tutu 的关系 | 本轮使用方式 |
| --- | --- | --- |
| LaSCo | 自然照片上的组合检索三元组，修改描述由 VQA 2.0 标注改写而来。作者发布了 389,305 条查询。 | 从官方训练与验证划分分别按固定哈希取样。每张候选训练图和验证图均与完整 CIRCO 的 ID 及 JPEG 文件 SHA-256 核对。 |
| FashionIQ | 用户针对参考服装与目标服装提供两句相对描述，覆盖连衣裙、衬衫和上衣。 | 平衡抽取三个品类，使用作者标注对应的商品图片。外部验证同时考察混合图库和同品类候选。 |
| CIRR | 真实场景及人工修改描述。作者要求按 NLVR2 的流程申请原图。 | 本轮查阅了标注与申请流程，实际训练数据来自上面两项。 |

[LaSCo 数据、标注格式和论文](https://github.com/levymsn/LaSCo) · [FashionIQ 作者仓库与数据说明](https://github.com/XiaoxiaoGuo/fashion-iq) · [CIRR 原图申请说明](https://github.com/Cuberick-Orion/CIRR/blob/main/index.md)

LaSCo 和 FashionIQ 均按官方划分抽取子集。这两项验证使用各自的已知目标图。FashionIQ 的扩展诊断再从同类的官方验证清单加入可取得的图片。该诊断使用同一批 360 条查询，因图片缺失与跨集去重而缩小的图库单独报告。

训练样本按来源可追溯。核对文件后，LaSCo 剔除了 5 张与 CIRCO 文件相同、编号不同的训练图，并替换了纯标点等缺少文字修改要求的记录。最终 LaSCo 训练使用 13,423 个图片 ID，验证使用 794 个。FashionIQ 训练使用 3,434 件商品，验证使用 700 件商品。FashionIQ 的 811 个跨原始划分商品 ID 已在抽样前剔除。[LaSCo 数据审计](experiments/round3/lasco-data.json) · [FashionIQ 数据审计](experiments/round3/fashioniq-data.json)

## 训练方法

学习任务是从参考图和修改文字预测目标图的 CLIP 向量。文字沿用现有英文排序的照片提示和归一化方法，参考图与目标图的向量都减去图库平均向量。用带岭正则的线性模型学习原有图文加权未能解释的目标向量差异，共有 524,288 个可学习参数。两种数据源在损失函数中占相同总权重。最终相似度可与原英文方法的分数融合。

选参仅使用外部训练划分。先按图像 ID 的固定哈希将每个来源分成内部拟合和校准图库，跨两侧的三元组留到最终拟合时使用。在 3 个正则强度和 4 个融合系数中，选取两来源平均校准 MRR 最高的一组，随后用全部训练三元组重新拟合。内部校准选出的岭正则系数为 8，监督模型占融合分数的 75%。两次独立运行生成的模型与训练报告逐字节相同。官方验证图片不参与选参。[训练程序](../tools/train_composition.py) · [在线推理](../tutu/trained_fusion.py)

为判断新增数据的作用，额外固定上述混合模型的正则强度及融合系数，分别以单一来源、3,200 条 LaSCo 加全部 FashionIQ、两个来源全量样本重新拟合。在相同外部验证查询及图库上对照，结果只用于解释数据来源与规模的影响。[数据量与来源对照程序](../tools/ablate_training_sources.py)

## 从源码复现

在仓库根目录运行以下命令。为识别不同编号对应同一 JPEG 的情况，仓库附带完整 CIRCO 图库的 SHA-256 指纹，每个 ID 对应 32 字节，按图像 ID 升序排列。它检验文件字节相同的副本，经过重新编码、裁剪或缩放的近重复图片仍可能存在。[CIRCO 文件指纹](experiments/round3/circo2017-jpeg-sha256.bin)

图片、特征及训练缓存默认写入用户目录。训练本身使用 NumPy，同时需要本项目的 ONNX 编码器来生成固定的中性文本向量。复现同一组参数时使用相同的输入图片、权重、推理版本和图像批次。

```bash
source .venv/bin/activate
python -m pip install -r requirements-clip.txt
python -m tutu.circo model
TRAIN_DATA="$HOME/.cache/tutu/training-round3"
CIRCO_DATA="$HOME/.cache/tutu/circo-full"
python tools/prepare_circo_full.py --data "$CIRCO_DATA" --metadata-only
python tools/prepare_lasco_training.py --data "$TRAIN_DATA/lasco" --report data/lasco-data.json
python tools/prepare_fashioniq_training.py --data "$TRAIN_DATA/fashioniq" --report data/fashioniq-data.json
python -m tools.train_composition --source "lasco=$TRAIN_DATA/lasco" --source "fashioniq=$TRAIN_DATA/fashioniq" \
  --output data/retrained-composition.npz --report data/training.json
python -m tools.ablate_training_sources --data "$TRAIN_DATA" --model data/retrained-composition.npz \
  --output data/training-source-comparison.json
```

具备完整 CIRCO 索引时，还可按下列命令复核跨库成绩。运行 FashionIQ 准备工具时追加 `--circo-archive "$CIRCO_DATA/downloads/unlabeled2017.zip"`，可同时复查与 CIRCO 图库的原始文件重叠。

```bash
python -m tutu.compare_clip_rankers --data "$CIRCO_DATA" --index-dir "$CIRCO_DATA/index" \
  --composition-model models/composition-round3.npz --split holdout --output data/round3-circo.json
python -m tutu.compare_clip_rankers --data "$CIRCO_DATA" --index-dir "$CIRCO_DATA/index" \
  --composition-model models/composition-round3.npz --split holdout --relative-only --output data/round3-relative.json
```

要在自己的 CLIP 图库中启用本轮权重，启动服务时追加以下参数。模型只会接管既有的英文图文组合路径。

```bash
python -m tutu --catalog path/to/catalog.json --image-dir path/to/images --clip-index path/to/clip.npz \
  --composition-model models/composition-round3.npz
```
