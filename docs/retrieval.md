# 检索配置和测试

## 内置检索

默认模式结合图片的颜色分布、局部颜色、标题、描述和标签排序。比如「把草地换成水面」，系统会区分要去掉的场景和想找的场景。上传图片提供视觉特征，从图库选图还可以利用已有的标签。

## 使用 CLIP

如果图库里只有图片和文件名，可以让 CLIP 直接根据画面和文字计算相似度。在项目根目录激活虚拟环境，再准备模型和索引。

```bash
python -m pip install -r requirements-clip.txt
python -m tutu.circo model
python -m tutu.multilingual
python -m tutu.circo index-gallery --catalog gallery/catalog.json --image-dir gallery --output indexes/gallery.npz
python -m tutu --catalog gallery/catalog.json --image-dir gallery --clip-index indexes/gallery.npz
```

首次准备模型需要联网。只用英文搜索时可以跳过 `python -m tutu.multilingual`。可用 `TUTU_MODEL_DIR` 指定模型目录。切换中文编码器后重启服务即可，无需重新计算图片向量。

使用自己的图库时，将建索引和启动命令中的 `--catalog` 和 `--image-dir` 同时替换为自己的路径。增加、删除、替换照片或改变清单顺序后，请重新建立索引。

图文搜索先校准两路相似度，再给参考图和文字分别分配 35% 和 65% 的权重。候选充足时，系统还会参考排名靠前的三张照片重新排序。搜索分数表示相对顺序，不能当作命中概率。

英文图文检索也可以使用随项目提供的融合模型。在带有 `--clip-index` 的启动命令后追加 `--composition-model models/composition.npz` 即可。

## 功能测试

```bash
python -m unittest discover -s tests -v
```

浏览器测试需要先用 `python -m tutu` 启动内置图库服务，再在另一个终端中激活相同的虚拟环境并运行以下命令。

```bash
python -m pip install playwright
python -m playwright install chromium
python tests/browser_smoke.py
```

## 检查排序结果

```bash
python tools/evaluate_gallery.py --judgments tests/fixtures/gallery_bilingual.json --output data/gallery.json
python tools/blind_gallery_review.py --judgments tests/fixtures/gallery_bilingual.json --report data/gallery.json --output data/review.html
```

第一条命令统计首位命中率和前五名的排序质量。第二条生成可离线打开的盲评表。要比较两次运行，在第一条命令中增加 `--baseline-report data/gallery.json`，并将输出路径改成另一个文件名。

模型来源包括 [CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32) 和[多语言文本编码器](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1)。
