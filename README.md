# 大耳朵图图 · Tutu

**给一张参考图，说说你想改哪里。**

手里有张草地上小狗的照片，想找一张它在水里游泳的？把照片拖进 Tutu，输入「找一只在水里游泳的狗」。Tutu 会从图库里找出符合要求的照片，按相关程度排列。

![Tutu 首页，悬浮照片环绕图文搜索框](docs/images/home.jpg)

## 快速启动

推荐 Python 3.11 或 3.12。在项目根目录打开终端，运行以下命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m tutu
```

Windows 用户可以在 PowerShell 中运行以下命令。

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m tutu
```

打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。项目自带 32 张照片，装好基础依赖就能离线搜索，无需下载模型或配置 API 密钥。端口被占用时，可以用 `python -m tutu --port 9000` 换一个端口。

## 试着找一张照片

1. 在首页「试试看」里选「游泳的狗」，按回车。你也可以上传自己的参考图，或者只用文字、只用图片搜索。
2. 找到一张接近预期的照片，点「以图继续」，输入「希望有两只狗一起游泳」。
3. 打开图片详情，收藏喜欢的照片，把候选放在一起比较。想换个方向时，从「搜索历史」回到任意一步继续找。

![内置图库中搜索游泳的狗，第一张结果是一只叼着木棍游水的狗](docs/images/results.jpg)

## 换成自己的图库

准备一个 JSON 清单，为每张图片填写唯一的 `id` 和相对路径 `file`。补充标题、描述和标签，可以让文字检索更准确。

```json
[
  {
    "id": "lake",
    "file": "lake.jpg",
    "title": "山间的湖泊",
    "tags": ["湖泊", "雪山", "倒影"]
  }
]
```

将清单保存为 `data/catalog.json`，照片放在 `data/images/`，然后启动服务。

```bash
python -m tutu --catalog data/catalog.json --image-dir data/images
```

如果照片没有标签，可以用 [CLIP 建立图像索引](docs/retrieval.md)，直接用文字搜索画面内容。

## 数据与来源

服务默认只监听本机。上传的参考图在内存中处理，收藏和搜索历史保存在当前浏览器。内置照片来自 Wikimedia Commons，摄影师、原图链接和许可见[图库署名](gallery/README.md)。

[图库清单示例](gallery/catalog.json) · [检索配置和测试](docs/retrieval.md)
