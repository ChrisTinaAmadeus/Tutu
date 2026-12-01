# 大耳朵图图 · Tutu

**用一张图表达起点，用一句话找到更合适的图片。**

Tutu 是一款面向素材查找的图文组合检索应用，也是「智能信息检索导论」课程项目。选一张草地上的狗作为参考图，输入「找一只在水里游泳的狗」，应用会在现有图库中排序。你可以收藏候选、并排比较，也可以选中一张结果，接着提下一个要求。

## 协作进度

下表按课程项目的交付项记录当前状态。修改功能或补做实验时，请同时更新对应行和验证记录。

| 交付项 | 当前实现与验证 | 后续工作与验收依据 |
| --- | --- | --- |
| 素材检索工作台 | 已实现暗色桌面及移动布局、图片详情、选图与上传、中文查询和三种检索模式。入口在 [web/](web/) 和 [tutu/server.py](tutu/server.py)。 | 使用[演示路线](docs/demo.md)回归关键操作。 |
| 多轮素材选择 | 已实现用结果继续搜索、回到历史查询创建分支、浏览器本地收藏和候选比较。 | 浏览器端到端检查已通过。真实用户的任务用时和成功率仍待测。 |
| 数据与检索索引 | 内置 32 张照片可离线检索；本轮完成 123,403 张 COCO 原图的 512 维 CLIP 索引，可在工作台搜索。 | 大图库及索引保存在本机；队友可按[全库构建步骤](docs/retrieval.md#完整候选库验证及测试)复现。 |
| 检索准确率 | 默认图库在 42 条新中文需求中首位命中 35 条。CIRCO 完整图库中，110 条英文留出查询的 mAP@10 为 16.20%（上一版）及 20.67%（现已用于英文图文检索）。[第二轮比较与默认选择](docs/round2.md) | 仍需独立真人判断中文结果，记录多人素材查找的成功率与用时。[生成盲评表](docs/round2.md#团队盲评) |
| 外部数据监督训练 | 使用 8,000 条 LaSCo 与 1,800 条 FashionIQ 训练图文融合层。外部独立抽样验证的 R@10 分别为 65.00% 与 59.44%。全库英文留出 mAP@10 为 20.67% → 16.01%。[训练、复现和权重](docs/round3.md) | 通用英文检索继续默认使用 `contrastive-v2`。监督模型可通过 `--composition-model` 单独启用。 中文独立盲评、官方隐藏测试打分仍待团队完成。 |
| 正式测试 | 全库已为 800 条官方测试查询各生成 50 个互异的候选 ID，已验证 JSON 与 ZIP；三种检索模式在公开验证集的 12 项 mAP 已与官方代码逐项核对。 | 由团队向官方测试平台提交[已生成的预测 ZIP](docs/experiments/round2/circo-test-predictions.zip)，收到结果后记录分数及回执。[验证与预测文件指纹](docs/experiments/round2/official-validation-check.json) |
| 报告与演示材料 | [项目报告](docs/report.md)、[演示讲稿](docs/demo.md)及[第二轮逐项验收](docs/round2.md)已更新。 | 获得官方测试成绩及真人盲评后补入报告。 |

## 本地运行

在仓库根目录执行以下命令。推荐使用 Python 3.11 或 3.12。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m tutu
```

Windows PowerShell 的激活命令为 `.venv\Scripts\Activate.ps1`。浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。可用 `python -m tutu --port 9000` 更换端口，按 Ctrl+C 停止服务。

内置摄影图库随源码提供，安装基础依赖后即可离线搜索。首次启动会读取图片并建立演示索引。默认仅监听本机，上传的参考图在内存中处理。收藏和搜索历史保存在当前浏览器，清除站点数据会移除这些记录。

## 使用工作台

1. **浏览素材。** 在「探索素材」中按分类浏览，打开图片查看详情、作者及来源。
2. **发起检索。** 选择图库图片或上传本地图片，输入中文或英文要求。浏览器会缩小上传图片，具体支持格式与大小可在选图窗口查看。也可以切换为仅图片或仅文字检索。
3. **继续探索。** 在结果中选择新的参考图并修改要求。「搜索历史」保留各次查询和结果，回到较早步骤也能沿另一个方向搜索。
4. **比较与收藏。** 将候选放在一起比较，或存入「我的收藏」，稍后再看。

## 图库与检索

| 运行方式 | 候选图片 | 排序依据 | 用途 |
| --- | --- | --- | --- |
| 内置演示 | 随仓库提供的摄影素材 | 双语标签覆盖、文字与外观相似度、需保留或排除的内容 | 课堂演示、离线交互、中文素材查找 |
| 预训练 CLIP | 通过清单和图片目录指定 | 分数校准与候选图反馈重排，可选中文文本编码器 | 外部图库检索、CIRCO 基线评测 |

默认图库直接支持中文。如果使用 CLIP 检索外部图库，可按[检索手册](docs/retrieval.md#可选中文编码器)启用中文编码，已有图像索引可以继续使用。

同一套 HTTP 接口支持两种后端。自定义清单为 JSON 数组，至少包含唯一的 `id` 和相对图片根目录的 `file`。可补充 `title`、`category`、`description`、`tags`、作者及许可。内置图库的结构可直接参考 [gallery/catalog.json](gallery/catalog.json)。

```bash
python -m tutu --catalog path/to/catalog.json --image-dir path/to/images
python -m tutu --catalog path/to/catalog.json --image-dir path/to/images --clip-index path/to/index.npz
```

本机已在 `~/.cache/tutu/circo-full` 建好全库。重新启动大图库工作台可用下列命令，浏览器打开 [http://127.0.0.1:8766](http://127.0.0.1:8766)。其他成员可先按[检索手册](docs/retrieval.md#完整候选库验证及测试)准备自己的数据目录。

```bash
CIRCO_DATA="$HOME/.cache/tutu/circo-full"
python -m tutu --port 8766 --catalog "$CIRCO_DATA/index/catalog.json" \
  --image-dir "$CIRCO_DATA/COCO2017_unlabeled/unlabeled2017" --clip-index "$CIRCO_DATA/index/clip.npz"
```

也可使用 `TUTU_CATALOG`、`TUTU_IMAGE_DIR`、`TUTU_CLIP_INDEX` 配置路径。索引需与图库清单匹配。外部数据、预训练权重及生成索引放在仓库之外，或放在 Git 忽略的 `data/` 和 `indexes/` 目录。

本机还可试用训练后的 FashionIQ 衬衫检索。图库含 5,715 张同类候选，团队成员可用冻结查询复核真实商品从第 9 位升至首位的案例。[服饰工作台](http://127.0.0.1:8768) · [参考图编号、英文要求和复现步骤](docs/round3.md#试用训练后的衬衫检索)

## 评测与复现

CIRCO 提供 220 条公开验证查询与 800 条隐藏答案的测试查询，完整候选图库来自 COCO 2017 unlabeled。评测分别运行「仅文字」「仅参考图」「图文组合」，统计 mAP@5、10、25、50 与检索响应时间。验证实验的候选池、结果和复现命令见[项目报告](docs/report.md)。测试集采用官方平台评分。[CIRCO 数据与评测协议](https://github.com/miccunifi/CIRCO) · [COCO 数据下载](https://cocodataset.org/#download)

基础回归检查使用 Python 标准库的测试运行器。

```bash
python -m unittest discover -s tests -v
```

## 课程交付

- [项目报告与实验记录](docs/report.md)
- [课堂演示讲稿与操作路线](docs/demo.md)
- [内置图库来源与逐图署名](gallery/README.md)

项目参考了 SEARLE 的组合图像检索任务设置，预训练基线采用 CLIP。各图片、数据标注和模型权重适用各自的许可。[SEARLE](https://github.com/miccunifi/SEARLE) · [CLIP](https://github.com/openai/CLIP)
