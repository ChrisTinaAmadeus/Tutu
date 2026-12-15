"""制作可离线分发的图库盲评表。每题仅评估检索前五张，提供对照时合并两组候选。

在仓库根目录运行
    python tools/evaluate_gallery.py --judgments tests/fixtures/gallery_bilingual.json --output data/gallery.json
    python tools/blind_gallery_review.py --judgments tests/fixtures/gallery_bilingual.json --report data/gallery.json

将打印的 HTML 文件单独交给评审者。每位评审可用新生成的文件或不同浏览器配置独立作答。
评审在浏览器逐张判断后导出 JSON。团队按 query_id 和 image_id 连接原始检索记录。
导出的 null 表示尚未判断，候选集之外的图库图片也没有被评审。
"""
import argparse
import base64
import hashlib
import json
import random
import secrets
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate_gallery import ROOT, digest, make_upload


def thumbnail(source):
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    image.thumbnail((800, 800), Image.Resampling.LANCZOS)
    out = BytesIO()
    image.save(out, "JPEG", quality=86, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def external_url(value):
    return value if value and urlsplit(value).scheme in {"http", "https"} else ""


def make_packet(judgments, report_path, seed):
    fixture = json.loads(judgments.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    catalog_path = ROOT / "gallery/catalog.json"
    catalog = {str(row["id"]): row for row in json.loads(catalog_path.read_text(encoding="utf-8"))}
    files = {key: catalog_path.parent / row["file"] for key, row in catalog.items()}
    digests = {key: digest(path) for key, path in files.items()}
    fingerprints = {
        "judgments": digest(judgments),
        "catalog": digest(catalog_path),
        "photos": hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest(),
    }
    source = report["inputs_sha256"]
    if any(source.get(key) != value for key, value in fingerprints.items()):
        raise ValueError("评测报告与查询、图库清单或照片内容不一致。")
    language = source.get("language", "zh")
    if language not in {"zh", "en"}:
        raise ValueError(f"无法识别报告语言：{language}")
    fingerprints["comparison"] = digest(report_path)
    after = report["current"]["top5"]
    before = report["baseline"]["top5"] if "baseline" in report else after
    query_ids = [row["id"] for row in fixture["queries"]]
    if (not query_ids or len(set(query_ids)) != len(query_ids)
            or set(before) != set(query_ids) or set(after) != set(query_ids)):
        raise ValueError("报告和查询清单必须包含同一组互异且非空的查询编号。")

    questions = []
    pictures = {}
    rng = random.Random(seed)
    for query in fixture["queries"]:
        key = query["id"]
        for ranking in (before[key], after[key]):
            if len(ranking) > 5 or len(set(ranking)) != len(ranking) or not set(ranking) <= files.keys():
                raise ValueError(f"查询 {key} 的候选记录无效。")
        candidates = sorted(set(before[key]) | set(after[key]))
        rng.shuffle(candidates)
        mode = query["mode"]
        if mode not in {"text", "combined", "image", "upload_combined", "upload_image"}:
            raise ValueError(f"无法识别查询 {key} 的模式：{mode}")
        reference = query.get("reference")
        if mode != "text" and reference not in files:
            raise ValueError(f"查询 {key} 缺少参考图片。")
        if mode == "text":
            reference = None
        for ident in [*candidates, *([reference] if reference else [])]:
            if ident in pictures:
                continue
            row = catalog[ident]
            pictures[ident] = {
                "image": thumbnail(files[ident]),
                "author": row.get("attribution") or row.get("author", ""),
                "license": row.get("license", ""),
                "license_url": external_url(row.get("license_url")),
                "source": external_url(row.get("source_url") or row.get("source")),
            }
        if mode.startswith("upload_") and "upload" not in pictures[reference]:
            # Reproduce the actual transformed reference used by the gallery evaluator.
            pictures[reference]["upload"] = thumbnail(BytesIO(make_upload(files[reference])))
        questions.append({
            "id": key, "mode": mode, "text": query["text_en" if language == "en" else "text"],
            "reference": reference, "candidates": candidates,
        })
    packet_hash = hashlib.sha256(json.dumps(
        [fingerprints, seed, questions], ensure_ascii=False, sort_keys=True
    ).encode()).hexdigest()
    return {"packet_id": packet_hash, "inputs_sha256": fingerprints, "language": language,
            "seed": seed, "questions": questions, "pictures": pictures}


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tutu 图片相关性盲评</title>
<style>
:root{font:16px/1.55 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;color:#19221b;background:#f6f7f3}
*{box-sizing:border-box}body{margin:0}main{max-width:1000px;margin:auto;padding:24px 20px 64px}
h1{font-size:1.6rem;margin:0}h2{font-size:1.15rem}p{margin:8px 0}small,.muted{color:#536256}
button,input,select{font:inherit}button,select,input[type="text"]{border:1px solid #9aa79a;border-radius:6px;background:white;padding:5px 10px;color:inherit}
button{cursor:pointer}button:disabled{opacity:.5;cursor:default}button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #397055;outline-offset:2px}
header,nav,.fields,.counter{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header{justify-content:space-between}
#export{background:#27533c;color:white;border-color:#27533c;font-weight:600}input[type="text"]{max-width:12em}
nav{padding:14px 0;border-block:1px solid #ccd4ca;margin:18px 0}.query{margin:8px 0 22px}
#reference{max-height:205px;max-width:100%;border-radius:6px;display:block}#query{font-size:1.18rem;overflow-wrap:anywhere}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr));gap:15px}
fieldset{margin:0;min-width:0;background:white;border:1px solid #c3cec3;border-radius:8px;padding:8px 12px 12px}
legend{padding:0 5px;font-weight:600}.photo{display:block;width:100%;border:0;background:#edf0eb;padding:0;margin-bottom:8px}
.photo img{display:block;width:100%;height:170px;object-fit:contain}.choices{display:flex;gap:10px;flex-wrap:wrap}
label{cursor:pointer}input[type="radio"]{accent-color:#27533c}.choices label{white-space:nowrap}
progress{accent-color:#397055}details{margin-top:20px}summary{cursor:pointer}a{color:#24563e}
dialog{border:none;border-radius:8px;padding:12px;max-width:95vw}dialog img{display:block;max-width:85vw;max-height:76vh;margin-bottom:8px}
[hidden]{display:none!important}
</style></head><body><main>
<header><h1>Tutu 图片相关性盲评</h1><button id="export" type="button">导出判断 JSON</button></header>
<p>按需求和参考图判断每张候选是否相关。候选按随机顺序呈现；如果无法确定，请保留「未评」。</p>
<div class="fields"><label>评审代号（选填） <input id="reviewer" type="text" maxlength="80" autocomplete="off"></label>
<small id="storage"></small></div>
<nav aria-label="切换查询"><button type="button" id="prev">上一题</button><label>题目 <select id="jump"></select></label>
<button type="button" id="next">下一题</button><button type="button" id="todo">下一条未评题</button></nav>
<section class="query"><h2 id="mode"></h2><p id="query"></p>
<div id="refbox" hidden><small>参考图片</small><img id="reference" alt="本题参考图"></div></section>
<div class="counter"><strong id="count"></strong><progress id="bar"></progress><small id="overall"></small></div>
<div id="cards" class="grid" style="margin-top:10px"></div>
<p class="muted" id="status" role="status"></p>
<details><summary>图片署名与许可</summary><p>本页展示缩放并压缩的预览图。上传参考图还使用了裁剪。原作与许可链接需要联网打开。</p><ul id="credits"></ul></details>
<dialog id="viewer" aria-label="候选大图"><img id="large" alt="候选大图"><button type="button" id="close">关闭</button></dialog>
</main><script id="packet" type="application/json">__PACKET__</script>
<script>
"use strict";
const packet = JSON.parse(document.getElementById("packet").textContent);
const {questions,pictures} = packet;
const $ = id => document.getElementById(id);
const storeKey = "tutu.blind-review.1." + packet.packet_id;
const modes = {text:"文字检索",combined:"图库参考图与文字",image:"图片检索",upload_combined:"上传参考图与文字",upload_image:"上传图片找回"};
let state = {reviewer:"", index:0, judgments:{}, started_at:new Date().toISOString()};
let canStore = true;
try {
    const raw = localStorage.getItem(storeKey);
    if (raw) {
        const saved = JSON.parse(raw);
        if (saved && typeof saved.judgments === "object" && saved.judgments !== null) Object.assign(state,saved);
    }
} catch { canStore = false; }
function save() {
    try {localStorage.setItem(storeKey,JSON.stringify(state));}
    catch {canStore = false;}
    $("storage").textContent = canStore ? "进度保存在当前浏览器；可随时导出。" : "当前浏览器无法保存进度，请在关闭前导出。";
}
function decision(q,id) {
    const answer = state.judgments[q.id]?.[id];
    return answer === true || answer === false ? answer : null;
}
function judged(q) {return q.candidates.filter(id => decision(q,id) !== null).length;}
function updateCounts() {
    const q = questions[state.index];
    const done = questions.reduce((n,row) => n + judged(row),0);
    const total = questions.reduce((n,row) => n + row.candidates.length,0);
    $("count").textContent = "本题已评 " + judged(q) + " / " + q.candidates.length;
    $("overall").textContent = "总进度 " + done + " / " + total;
    $("bar").max = Math.max(1,total); $("bar").value = done; $("bar").setAttribute("aria-label","全部候选评审进度");
}
function candidateCard(q,id,idx) {
    const box = document.createElement("fieldset"), title = document.createElement("legend");
    title.textContent = "候选 " + (idx + 1); box.append(title);
    const btn = document.createElement("button"); btn.type = "button"; btn.className = "photo";
    btn.setAttribute("aria-label","放大" + title.textContent);
    const img = document.createElement("img"); img.src = pictures[id].image; img.alt = title.textContent;
    btn.append(img); btn.onclick = () => {$("large").src = img.src; $("viewer").showModal();}; box.append(btn);
    const choices = document.createElement("div"); choices.className = "choices";
    for (const [value,labelText] of [[true,"相关"],[false,"不相关"],[null,"未评"]]) {
        const label = document.createElement("label"), input = document.createElement("input");
        input.type = "radio"; input.name = "choice-" + idx; input.checked = decision(q,id) === value;
        input.onchange = () => {
            if (!state.judgments[q.id]) state.judgments[q.id] = {};
            state.judgments[q.id][id] = value; save(); updateCounts(); $("status").textContent = "";
        };
        label.append(input,document.createTextNode(labelText)); choices.append(label);
    }
    box.append(choices); return box;
}
function addLink(line,url,label) {
    if (!url) {line.append(document.createTextNode(label)); return;}
    const a = document.createElement("a"); a.href=url; a.target="_blank"; a.rel="noopener noreferrer"; a.textContent=label; line.append(a);
}
function render() {
    const q = questions[state.index];
    $("jump").value = String(state.index); $("mode").textContent = modes[q.mode];
    $("query").textContent = q.text || "请找到与上传参考图相同的图库图片。";
    $("refbox").hidden = !q.reference;
    if (q.reference) {
        const image = pictures[q.reference];
        $("reference").src = q.mode.startsWith("upload_") ? image.upload : image.image;
    }
    $("prev").disabled = state.index === 0; $("next").disabled = state.index >= questions.length-1;
    $("cards").replaceChildren(...q.candidates.map((id,i)=>candidateCard(q,id,i)));
    $("status").textContent = q.candidates.length ? "" : "本题没有候选图片。";
    const credits = [];
    if (q.reference) credits.push(["参考图",q.reference]);
    q.candidates.forEach((id,i)=>credits.push(["候选 "+(i+1),id]));
    $("credits").replaceChildren(...credits.map(([label,id])=>{
        const line=document.createElement("li"), image=pictures[id];
        line.append(document.createTextNode(label+" · "+(image.author||"作者未注明")+" · "));
        addLink(line,image.license_url,image.license||"许可未注明");
        if(image.source){line.append(document.createTextNode(" · "));addLink(line,image.source,"原作");}
        return line;
    }));
    updateCounts(); save();
}
function jump(i) {state.index=i; render();}
questions.forEach((q,i)=>{const opt=document.createElement("option");opt.value=i;opt.textContent=(i+1)+" / "+questions.length;$("jump").append(opt);});
$("prev").onclick=()=>jump(state.index-1); $("next").onclick=()=>jump(state.index+1);
$("jump").onchange=e=>jump(Number(e.target.value));
$("todo").onclick=()=>{
    for(let n=1;n<=questions.length;n++){const i=(state.index+n)%questions.length;if (judged(questions[i])<questions[i].candidates.length){jump(i);return;}}
    $("status").textContent="所有候选均已评审。";
};
$("close").onclick=()=>$("viewer").close();
$("reviewer").value=state.reviewer;
$("reviewer").oninput=e=>{state.reviewer=e.target.value;save();};
$("export").onclick=()=>{
    const results=questions.map(q=>({query_id:q.id,mode:q.mode,reference_id:q.reference,
        candidates:q.candidates.map(id=>({image_id:id,relevant:decision(q,id)}))}));
    const data={schema:"tutu.blind-gallery-review.v1",packet_id:packet.packet_id,inputs_sha256:packet.inputs_sha256,
        language:packet.language,seed:packet.seed,reviewer:state.reviewer.trim(),started_at:state.started_at,
        exported_at:new Date().toISOString(),results};
    const a=document.createElement("a"), url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+"\n"],{type:"application/json"}));
    a.href=url;a.download="tutu-review-"+packet.packet_id.slice(0,12)+".json";a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1500);$("status").textContent="已生成本次评审的 JSON 文件。";
};
if (!Number.isInteger(state.index) || !questions[state.index]) state.index=0;
render();
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judgments", type=Path, required=True, help="冻结的查询清单")
    parser.add_argument("--report", type=Path, required=True, help="同一查询集的逐查询 top5 对照 JSON")
    parser.add_argument("--seed", type=int, help="固定候选展示顺序；默认使用独立随机种子")
    parser.add_argument("--output", type=Path, help="生成的 .html 路径；默认使用系统临时目录")
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    try:
        packet = make_packet(args.judgments, args.report, seed)
        raw = json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
        raw = raw.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
        html = PAGE.replace("__PACKET__", raw)
        if args.output is None:
            with tempfile.NamedTemporaryFile("w", suffix=".html", prefix="tutu-blind-", encoding="utf-8", delete=False) as file:
                file.write(html)
                output = Path(file.name)
        else:
            output = args.output
            if output.suffix.lower() != ".html":
                raise ValueError("输出文件请使用 .html 扩展名。")
            output.write_text(html, encoding="utf-8")
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"生成评审表失败：{exc}\n")
    print(f"已生成 {len(packet['questions'])} 题，展示顺序种子 {seed}。\n{output.resolve()}")


if __name__ == "__main__":
    main()
