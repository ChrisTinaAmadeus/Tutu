"use strict";

const paths = {
  compass:
    '<circle cx="12" cy="12" r="9"/><path d="m15.7 8.3-2.1 5.3-5.3 2.1 2.1-5.3z"/>',
  bookmark: '<path d="M6 5a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v16l-6-4-6 4z"/>',
  history: '<path d="M3 5v5h5M3.4 10a8.5 8.5 0 1 1 .8 6M12 7v5l3 2"/>',

  expand: '<path d="M8 4H4v4m12-4h4v4M4 16v4h4m8 0h4v-4"/>',
  shrink: '<path d="M4 8h4V4m8 0v4h4M4 16h4v4m8 0v-4h4"/>',
  back: '<path d="M20 12H4m6-6-6 6 6 6"/>',
  shuffle: '<path d="M3 6h3c5 0 7 12 12 12h3m-3-3 3 3-3 3M3 18h3q2 0 4-3m4-6q2-3 4-3h3m-3-3 3 3-3 3"/>',
  spark: '<path d="M10 4q1 8 8 9-7 1-8 9-1-8-8-9 7-1 8-9ZM19 2v6m-3-3h6"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9 9a3 3 0 0 1 6 0c0 2-3 2.5-3 5m0 2h.01"/>',
  "arrow-up-right": '<path d="M6 18 18 6M8 6h10v10"/>',
  arrow: '<path d="M4 12h15m-6-6 6 6-6 6"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
  layers: '<path d="m3 8 9-5 9 5-9 5zM3 12l9 5 9-5M3 16l9 5 9-5"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  image:
    '<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m3 17 5-5 4 4 4-6 5 6"/>',
  addImage:
    '<path d="M20 13v5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h8M3 16l5-5 4 4 3-4 5 6M18 2v6m-3-3h6"/><circle cx="8" cy="8" r="1"/>',
  search: '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/>',
  grid: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  dense: '<path d="M3 3h18v18H3zM9 3v18m6-18v18M3 9h18M3 15h18"/>',
  compare:
    '<rect x="2" y="5" width="8" height="14" rx="1.4"/><rect x="14" y="5" width="8" height="14" rx="1.4"/>',
  upload:
    '<path d="M12 16V3m-5 5 5-5 5 5M3 16v3a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-3"/>',
};
const icon = (name, cls = "") =>
  '<svg class="icon ' +
  cls +
  '" aria-hidden="true" viewBox="0 0 24 24">' +
  (paths[name] || "") +
  "</svg>";
document.querySelectorAll("[data-icon]").forEach((el) => {
  el.outerHTML = icon(el.dataset.icon);
});
const $ = (s) => document.querySelector(s);
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (ch) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        ch
      ],
  );
const idOf = (item) => String(item.id);
const modes = { combined: "图文组合", text: "仅用文字", image: "仅用图片" };

const pageTitles = { explore: "多模态图像检索", history: "搜索历史", favorites: "我的收藏" };
// Only references and prompts are curated. Ranking always comes from /api/search.
const scenarios = {
  "16b8875c0717e1a99ce53524": [
    ["dog-meadow", "游泳的狗", "找一只在水里游泳的狗"],
    ["pink-lake", "湖畔木屋", "找一张湖边有木船屋的照片"],
    ["shinjuku", "夜行电车", "霓虹灯下的夜行电车"],
    ["powder-skier", "雪中白狐", "雪地里有一只白色北极狐"],
    ["parked-bicycle", "街头骑行", "希望有人在街上骑自行车"],
    ["desert-dunes", "落日花海", "夕阳下的薰衣草田"],
  ],
  "ee605fb5796a79cb88097b62": [
    ["000000443756", "飞盘猎手", "a dog jumping up to catch a frisbee"],
    ["000000529967", "红色冲浪板", "a surfer with a red surfboard"],
    ["000000498094", "霓虹车流", "cars in a neon city street at night"],
    ["000000475354", "红衣滑雪者", "a snowboarder wearing red"],
    ["000000578927", "窗边的猫", "a cat looking out of a window"],
    ["000000331983", "蓝海帆船", "sailboats in bright blue water"],
  ],
};
let examples = [], exampleOffset = 0;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const pageFromHash = () =>
  Object.hasOwn(pageTitles, location.hash.slice(1))
    ? location.hash.slice(1)
    : "explore";
const dialog = $("#dialog");
const state = {
  page: pageFromHash(),
  gallery: [],
  clip: false,
  total: 0,
  loading: true,
  catalogError: "",
  compact: false,
  limit: 24,
  mode: "combined",
  ref: null,
  text: "",
  error: "",
  busy: false,
  active: null,
  history: [],
  favorites: [],
  compare: [],
};
let requestVersion = 0,
  catalogVersion = 0,
  toastTimer,
  currentDetail = null,
  pickerSearch = "",
  dbPromise;
let libraryKey = "";

let pickerResults = [],
  pickerTimer,
  pickerVersion = 0;
const fullBrowse = () => state.total > state.gallery.length;
function getSaved(key) {
  try {
    const items = JSON.parse(
      localStorage.getItem("tutu." + libraryKey + "." + key) || "[]",
    );
    return Array.isArray(items) ? items : [];
  } catch {
    return [];
  }
}
function persist(key) {
  try {
    localStorage.setItem(
      "tutu." + libraryKey + "." + key,
      JSON.stringify(state[key]),
    );
  } catch {
    toast("浏览器存储空间不足，本次修改仅在此页保留");
  }
}
function openDB() {
  if (!dbPromise)
    dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open("tutu-library-" + libraryKey, 1);
      req.onupgradeneeded = () =>
        req.result.createObjectStore("runs", { keyPath: "id" });
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  return dbPromise;
}
async function readRuns() {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const req = db.transaction("runs").objectStore("runs").getAll();
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}
async function saveRun(run, stale) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("runs", "readwrite"),
      store = tx.objectStore("runs");
    store.put(run);
    stale.forEach((item) => store.delete(item.id));
    tx.oncomplete = resolve;
    tx.onerror = () => reject(tx.error);
  });
}
function toast(msg) {
  clearTimeout(toastTimer);
  const el = $("#toast");
  el.textContent = msg;
  el.classList.add("visible");
  toastTimer = setTimeout(() => el.classList.remove("visible"), 2600);
}
function changePage(page) {
  state.page = page;
  state.limit = 24;
  if (dialog.open) dialog.close();
  render();
  window.scrollTo({ top: 0 });
}
function go(page) {
  if (location.hash === "#" + page || (!location.hash && page === "explore"))
    changePage(page);
  else location.hash = page;
}
window.addEventListener("hashchange", () => changePage(pageFromHash()));

function refreshChrome() {
  const view = state.page === "explore"
    ? state.busy ? "busy" : state.active ? "results" : "home"
    : state.page;
  if (document.body.dataset.view !== view) document.body.dataset.view = view;
  const title = pageTitles[state.page];
  $("#page-title").textContent = title;
  document.title = "Tutu · " + title;
  document.querySelectorAll(".nav-link").forEach((link) => {
    if (link.dataset.page === state.page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
}
function exampleButtons() {
  return examples.slice(exampleOffset, exampleOffset + 3).map(([id,label]) =>
    `<button data-action="example" data-id="${esc(id)}"><img alt="" src="${esc(itemById(id).image_url)}">${esc(label)}${icon("arrow-up-right")}</button>`
  ).join("") + (examples.length > 3
    ? `<button data-action="shuffle" aria-label="换一组示例" title="换一组示例">${icon("shuffle")}</button>` : "");
}
function mountPhotos() {
  const chosen = examples.length ? examples.map(([id]) => itemById(id)) : state.gallery.slice(0,6);
  $("#orbit").innerHTML = chosen.map((item,i) =>
    `<button class="floating shot-${i}" data-action="select-ref" data-id="${esc(item.id)}"
       aria-label="用作参考图 · ${esc(item.title)}" title="用作参考图">
       <img alt="" src="${esc(item.image_url)}"><span>${icon("addImage")}</span></button>`
  ).join("");
}
function composer() {
  const { ref, mode, error, active, clip } = state;
  const options = Object.entries(modes).map(([value, label]) =>
    `<option value="${value}" ${value === mode ? "selected" : ""}>${label}</option>`
  ).join("");
  const reference = mode === "text" ? "" : `<div class="ref-slot">
    <button type="button" class="reference ${ref ? "has-image" : ""}" id="reference"
      data-action="picker" aria-label="${ref ? "更换参考图" : "添加参考图"}">
      ${ref ? `<img alt="${esc(refTitle(ref))}" src="${esc(refUrl(ref))}">` : icon("addImage") + "<span>参考图</span>"}
    </button>
    ${ref ? `<button class="clear" type="button" data-action="clear-ref" aria-label="移除参考图">${icon("close")}</button>` : ""}
  </div>`;
  const hint = clip ? "描述想找的画面，建议使用英文…" : "描述你想找的画面，或说说想改变什么…";
  const prompt = mode === "image"
    ? '<span class="hint">根据参考图查找相似画面</span>'
    : `<textarea id="query" aria-label="画面描述" maxlength="1200" rows="2" placeholder="${hint}">${esc(state.text)}</textarea>`;
  return `<form id="search-form" class="composer">
    ${reference}${prompt}
    <div class="actions">
      <label class="select-wrap">${icon(mode === "combined" ? "layers" : mode === "image" ? "image" : "search")}
        <select id="mode" aria-label="检索模式">${options}</select>${icon("down", "down")}
      </label>
      <button type="submit" class="primary" ${state.loading || state.catalogError ? "disabled" : ""}>${icon("search")}开始检索</button>
    </div>
    <div class="form-error" id="form-error" role="alert" ${error ? "" : "hidden"}>${esc(error)}</div>
  </form>
  ${state.catalogError ? `<p class="retry">检索服务未连接 <button class="text-button" data-action="retry">重试</button></p>` : ""}
  ${!active && examples.length ? `<div class="examples"><span>${icon("spark")}试试看</span>${exampleButtons()}</div>` : ""}`;
}
function refUrl(ref) {
  return ref?.item?.image_url || ref?.image || "";
}
function refTitle(ref) {
  return ref?.item?.title || ref?.name || "上传的参考图";
}
function runTitle(run) {
  return run.text || refTitle(run.ref);
}
function emptyBox(iconName, title, message, button = "") {
  return (
    '<div class="empty">' +
    icon(iconName) +
    "<h3>" +
    esc(title) +
    "</h3>" +
    (message ? "<p>" + esc(message) + "</p>" : "") +
    button +
    "</div>"
  );
}

function card(item, index) {
  const id = esc(idOf(item)), title = esc(item.title);
  const saved = state.favorites.some((x) => idOf(x) === idOf(item));
  const ranked = state.page === "explore";
  return `<article class="card" style="--i:${Math.min(index,9)}">
    <button class="photo-button" data-action="detail" data-id="${id}" aria-label="查看 ${title}">
      <img src="${esc(item.image_url)}" alt="${title}" loading="${index < 5 ? "eager" : "lazy"}">
      ${ranked ? `<span class="rank">${index ? String(index+1).padStart(2,"0") : icon("spark")+" 最佳匹配"}</span>` : ""}
    </button>
    <button class="save-button" data-action="save" data-id="${id}" aria-pressed="${saved}"
      aria-label="${saved ? "取消收藏" : "收藏"} ${title}">${icon("bookmark")}</button>
    <button class="again" data-action="follow" data-id="${id}">${icon("addImage")}以图继续</button>
  </article>`;
}
function gallerySection() {
  const favorites = state.page === "favorites";
  const run = !favorites && state.active;
  const items = favorites ? state.favorites : run.items;
  const more = items.length > state.limit
    ? '<button class="plain-button load-more" data-action="more">查看更多</button>' : "";
  const comparison = state.compare.length
    ? `<button class="plain-button" data-action="compare">${icon("compare")}对比 (${state.compare.length})</button>` : "";
  const query = run
    ? `<div class="active-query"><span>${esc(modes[run.mode])} · ${esc(runTitle(run))}</span>
        <small>检索 ${esc(run.elapsed_ms)} ms</small></div>` : "";
  const grid = items.length
    ? `<div class="gallery-grid ${state.compact ? "compact" : ""} ${run && items.length>=5 ? "ranked" : ""}">
        ${items.slice(0,state.limit).map(card).join("")}</div>${more}`
    : emptyBox(favorites ? "bookmark" : "search", favorites ? "还没有收藏" : "没有找到匹配图片",
        favorites ? "点击图片上的书签即可收藏。" : "尝试其他描述或更换参考图。");
  return `<section class="library" id="library">
    <div class="section-head">
      <div class="section-label"><h2>${favorites ? "收藏素材" : "检索结果"}</h2>${query}</div>
      <div class="section-actions">${comparison}
        <div class="layout-switch" aria-label="网格密度">
          <button data-action="layout" data-value="normal" aria-label="标准网格" aria-pressed="${!state.compact}">${icon("grid")}</button>
          <button data-action="layout" data-value="compact" aria-label="紧凑网格" aria-pressed="${state.compact}">${icon("dense")}</button>
        </div>
      </div>
    </div>${grid}
  </section>`;
}
function historyView() {
  const rows = state.history
    .map((run) => {
      const parent = state.history.find((x) => x.id === run.parent);
      const img = refUrl(run.ref) || run.items[0]?.image_url;
      return (
        '<button class="history-row" data-action="restore" data-id="' +
        esc(run.id) +
        '"><span class="history-thumbs">' +
        (img
          ? '<img alt="" src="' + esc(img) + '" loading="lazy">'
          : icon("search")) +
        '</span><span class="history-text"><strong>' +
        esc(runTitle(run)) +
        "</strong><small>" +
        esc(
          new Date(run.date).toLocaleString("zh-CN", {
            month: "short",
            day: "numeric",
            hour: "2-digit",
            minute: "2-digit",
          }),
        ) +
        " · " +
        esc(modes[run.mode]) +
        " · " +
        run.items.length +
        " 张结果" +
        (parent ? " · 接续「" + esc(runTitle(parent)) + "」" : "") +
        "</small></span>" +
        icon("arrow") +
        "</button>"
      );
    })
    .join("");
  return (
    '<section class="history-section"><div class="section-head"><div class="section-label"><h2>检索记录</h2><span class="count">' +
    state.history.length +
    "</span></div></div>" +
    (rows
      ? '<div class="history-list">' + rows + "</div>"
      : emptyBox(
          "history",
          "还没有搜索历史",
          "每次完成检索后，搜索条件和结果都会记录在这里。",
          '<button class="plain-button" data-action="explore">开始探索</button>',
        )) +
    "</section>"
  );
}
function render() {
  refreshChrome();
  const content = $("#content");
  if (state.page === "history") content.innerHTML = historyView();
  else if (state.page === "favorites") content.innerHTML = gallerySection();
  else if (state.busy)
    content.innerHTML = '<button class="cancel text-button" data-action="cancel">取消检索</button>';
  else if (state.active)
    content.innerHTML = `<div class="result-head">
      <button class="icon-button" aria-label="新检索" title="新检索" data-action="reset">${icon("back")}</button>
      ${composer()}</div>${gallerySection()}`;
  else content.innerHTML = composer();
  bindReferenceDrop();
}
function updateGallery() {
  const section = $("#library");
  if (section) section.outerHTML = gallerySection();
  refreshChrome();
}
function currentItems() {
  return [
    ...(state.active?.items || []),
    ...state.favorites,
    ...state.compare.map((x) => x.item),
    ...state.gallery,
    ...pickerResults,
  ];
}
function itemById(id) {
  return currentItems().find((x) => idOf(x) === id);
}
function showDialog(title, body) {
  dialog.innerHTML =
    '<div class="dialog-heading"><h2 id="dialog-title">' +
    esc(title) +
    '</h2><button type="button" class="icon-button" aria-label="关闭窗口" data-action="close">' +
    icon("close") +
    '</button></div><div class="dialog-body">' +
    body +
    "</div>";
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
}
dialog.addEventListener("click", (e) => {
  if (e.target === dialog) {
    const r = dialog.getBoundingClientRect();
    if (
      e.clientX < r.left ||
      e.clientX > r.right ||
      e.clientY < r.top ||
      e.clientY > r.bottom
    )
      dialog.close();
  }
});
function externalLink(url, label) {
  if (typeof url !== "string" || !/^https?:\/\//i.test(url)) return "";
  return (
    '<a href="' +
    esc(url) +
    '" target="_blank" rel="noopener noreferrer">' +
    esc(label) +
    "</a>"
  );
}
function showDetail(item) {
  if (!item) return;
  currentDetail = item;
  const fav = state.favorites.some((x) => idOf(x) === idOf(item));
  const comp = state.compare.some((x) => idOf(x.item) === idOf(item));
  const run = state.page === "explore" && state.active;
  const tags = [
    ...new Set(
      [item.category, ...(Array.isArray(item.tags) ? item.tags : [])].filter(
        Boolean,
      ),
    ),
  ].slice(0, 16);
  const credit = [
    esc(item.attribution || item.author),
    externalLink(item.license_url, item.license || "许可条款") ||
      esc(item.license),
    item.width && item.height ? esc(item.width) + " × " + esc(item.height) : "",
    externalLink(item.source_url || item.source, "图片来源 ↗"),
  ]
    .filter(Boolean)
    .join(" · ");
  showDialog(
    item.title,
    '<img class="detail-image" src="' +
      esc(item.image_url) +
      '" alt="' +
      esc(item.title) +
      '"><div class="metadata">' +
      tags.map((x) => '<span class="meta-tag">' + esc(x) + "</span>").join("") +
      "</div>" +
      (item.description
        ? '<p class="detail-copy">' + esc(item.description) + "</p>"
        : "") +
      (run
        ? '<p class="condition">搜索条件 · ' +
          esc(modes[run.mode]) +
          (run.ref ? " · 参考图「" + esc(refTitle(run.ref)) + "」" : "") +
          (run.text ? " · " + esc(run.text) : "") +
          (run.backend ? "<br>检索方法 · " + esc(run.backend) : "") +
          "</p>"
        : "") +
      (credit ? '<p class="detail-credit">' + credit + "</p>" : "") +
      '<div class="dialog-actions"><button class="primary" data-action="use-ref">' +
      icon("addImage") +
      '以此图继续搜索</button><button class="plain-button" data-action="detail-save">' +
      icon("bookmark") +
      (fav ? "取消收藏" : "收藏") +
      '</button><button class="plain-button" data-action="detail-compare">' +
      icon("compare") +
      (comp ? "移出对比" : "加入对比") +
      "</button>" +
      (state.compare.length
        ? '<button class="text-button" data-action="compare">查看对比 (' +
          state.compare.length +
          ")</button>"
        : "") +
      "</div>",
  );
}
function toggleFavorite(item) {
  const index = state.favorites.findIndex((x) => idOf(x) === idOf(item));
  if (index >= 0) state.favorites.splice(index, 1);
  else state.favorites.unshift(item);
  persist("favorites");
  updateGallery();
  return index < 0;
}
function comparison() {
  const body = state.compare
    .map(
      ({ item, condition }) =>
        '<div class="compare-card"><img src="' +
        esc(item.image_url) +
        '" alt="' +
        esc(item.title) +
        '"><h3>' +
        esc(item.title) +
        "</h3><p>" +
        esc(item.category || "") +
        "</p><p>" +
        esc(condition) +
        '</p><button class="plain-button" data-action="remove-compare" data-id="' +
        esc(idOf(item)) +
        '">移除</button></div>',
    )
    .join("");
  showDialog(
    "素材对比",
    body
      ? '<div class="compare-grid">' + body + "</div>"
      : emptyBox("compare", "尚未选择对比素材", "在图片详情中点击“加入对比”。"),
  );
}
function addToComparison(item) {
  const idx = state.compare.findIndex((x) => idOf(x.item) === idOf(item));
  if (idx >= 0) state.compare.splice(idx, 1);
  else {
    if (state.compare.length >= 4) {
      toast("最多可同时对比 4 张素材");
      return;
    }
    const run = state.page === "explore" && state.active;
    const condition = run
      ? modes[run.mode] +
        (run.ref ? " · 参考图「" + refTitle(run.ref) + "」" : "") +
        (run.text ? " · " + run.text : "")
      : "从" + (state.page === "favorites" ? "我的收藏" : "素材图库") + "选取";
    state.compare.push({ item, condition });
  }
  persist("compare");
  updateGallery();
}
function pickerItems() {
  const term = pickerSearch.trim().toLocaleLowerCase();
  const unique = new Map();
  for (const item of [
    ...pickerResults,
    ...(term || !examples.length ? state.gallery.slice(0,term ? undefined : 6) : examples.map(([id]) => itemById(id))),
    ...state.favorites,
    ...(state.active?.items.slice(0,6) || []),
  ])
    if (!unique.has(idOf(item))) unique.set(idOf(item), item);
  return (
    [...unique.values()]
      .filter(
        (x) =>
          !term ||
          [x.id, x.title, x.description, x.category, ...(x.tags || [])]
            .join(" ")
            .toLocaleLowerCase()
            .includes(term),
      )
      .map(
        (x) =>
          '<button class="picker-item" data-action="select-ref" data-id="' +
          esc(idOf(x)) +
          '"><img src="' +
          esc(x.image_url) +
          '" alt="" loading="lazy">' +
          esc(x.title) +
          "</button>",
      )
      .join("") || '<p class="detail-copy">没有匹配的素材。</p>'
  );
}
function updatePicker(text) {
  pickerSearch = text;
  pickerResults = [];
  pickerVersion++;
  clearTimeout(pickerTimer);
  $("#picker-grid").innerHTML = pickerItems();
  if (!text.trim() || !fullBrowse()) return;
  const version = pickerVersion;
  pickerTimer = setTimeout(async () => {
    try {
      const response = await fetch(
        "/api/catalog?" + new URLSearchParams({ q: text.trim(), limit: "60" }),
      );
      const data = await response.json();
      if (!response.ok || !Array.isArray(data.items)) throw Error();
      if (version !== pickerVersion || !$("#picker-grid")) return;
      pickerResults = data.items;
      $("#picker-grid").innerHTML = pickerItems();
    } catch {
      if (version === pickerVersion) toast("无法查询参考图，请重试");
    }
  }, 220);
}
function picker() {
  pickerSearch = "";
  pickerResults = [];
  pickerVersion++;
  showDialog(
    "选择参考图",
    '<div class="picker-actions"><button class="plain-button" data-action="upload">' +
      icon("upload") +
      '上传图片</button><input id="picker-search" type="search" aria-label="筛选参考图" placeholder="输入名称、标签或图片 ID">' +
      (state.ref
        ? '<button class="text-button" data-action="clear-ref">移除参考图</button>'
        : "") +
      '</div><p class="upload-hint">支持 JPG、PNG、WebP、GIF、AVIF、BMP，最大 12 MB。上传时会缩放至最长边 1000 像素并转为 JPEG。</p><div class="picker-grid" id="picker-grid">' +
      pickerItems() +
      "</div>",
  );
}
function useRef(ref, focus = true) {
  requestVersion++;
  state.busy = false;
  state.ref = ref;
  state.error = "";
  if (state.mode === "text") state.mode = "combined";
  if (dialog.open) dialog.close();
  go("explore");
  if (focus)
    setTimeout(() => {
      const node = $("#query") || $("#reference");
      node?.focus();
    }, 60);
}
function failForm(msg) {
  state.error = msg;
  const el = $("#form-error");
  if (el) {
    el.hidden = false;
    el.textContent = msg;
  } else toast(msg);
}
async function upload(file) {
  if (!file) return;
  try {
    if (file.size > 12 * 1024 * 1024) throw Error("请选择小于 12 MB 的图片。");
    if (!/^image\/(png|jpeg|webp|gif|avif|bmp)$/i.test(file.type))
      throw Error("请选择 JPG、PNG、WebP、GIF、AVIF 或 BMP 图片。");
    const url = URL.createObjectURL(file);
    const img = new Image();
    try {
      img.src = url;
      await img.decode();
      const ratio = Math.min(
        1,
        1000 / Math.max(img.naturalWidth, img.naturalHeight),
      );
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(img.naturalWidth * ratio));
      canvas.height = Math.max(1, Math.round(img.naturalHeight * ratio));
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#fff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      useRef({ name: file.name, image: canvas.toDataURL("image/jpeg", 0.84) });
    } finally {
      URL.revokeObjectURL(url);
    }
  } catch (e) {
    const msg =
      e.name === "EncodingError"
        ? "浏览器无法读取此图片，请换一张再试。"
        : e.message;
    if (dialog.open) {
      let el = $("#upload-error");
      if (!el) {
        el = document.createElement("p");
        el.id = "upload-error";
        el.className = "form-error";
        el.setAttribute("role", "alert");
        dialog.querySelector(".picker-actions").after(el);
      }
      el.textContent = msg;
    } else failForm(msg);
  }
}
function chooseFile() {
  const input = document.createElement("input");
  input.type = "file";
  input.accept =
    "image/png,image/jpeg,image/webp,image/gif,image/avif,image/bmp";
  input.onchange = () => upload(input.files[0]);
  input.click();
}
function bindReferenceDrop() {
  const ref = $("#search-form");
  if (!ref) return;
  ref.ondragover = (e) => {
    e.preventDefault();
    ref.classList.add("drag");
  };
  ref.ondragleave = () => ref.classList.remove("drag");
  ref.ondrop = (e) => {
    e.preventDefault();
    ref.classList.remove("drag");
    upload(e.dataTransfer.files[0]);
  };
}
async function search() {
  if (state.busy || state.loading || state.catalogError) return;
  const text = state.mode === "image" ? "" : state.text.trim();
  const ref = state.mode === "text" ? null : state.ref;
  const mode = ref && text ? "combined" : ref ? "image" : "text";

  if (!ref && !text) {
    failForm(state.mode === "image" ? "请添加参考图。" : "请添加参考图或输入画面描述。");
    ($("#query") || $("#reference"))?.focus();
    return;
  }
  const parent = state.active?.id || null,
    version = ++requestVersion;
  if (document.body.dataset.view === "home")
    document.querySelectorAll(".floating img").forEach(img => flyPhoto(img));
  state.busy = true;
  window.scrollTo(0,0);
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const transition = wait(reducedMotion.matches ? 0 : 1050);
  state.error = "";
  render();
  try {
    const payload = { mode, text, limit: 48 };
    if (ref?.item) payload.reference_id = ref.item.id;
    if (ref?.image) payload.image = ref.image;
    const response = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw Error(data.error || "检索服务暂时不可用，请重试。");
    if (!Array.isArray(data.items)) throw Error("检索结果格式异常，请重试。");
    if (version !== requestVersion) return;
    const previews = data.items.slice(0,5).map(item => {
      const img = new Image();
      img.src = item.image_url;
      return img.decode().catch(() => {});
    });
    await Promise.all([transition, Promise.race([Promise.all(previews), wait(1800)])]);
    if (version !== requestVersion) return;
    const run = {
      id:
        globalThis.crypto?.randomUUID?.() ||
        Date.now() + "-" + Math.random().toString(36).slice(2),
      date: Date.now(),
      parent,
      ref,
      mode,
      text,
      items: data.items,
      elapsed_ms: Math.round(data.elapsed_ms || 0),
      backend: data.backend,
    };
    state.active = run;
    state.limit = 24;
    state.history.unshift(run);
    const stale = state.history.splice(100);
    saveRun(run, stale).catch(() =>
      toast("浏览器未能保存历史记录，本次搜索仍可查看"),
    );
    state.busy = false;
    render();
    if (state.page === "explore") {
      window.scrollTo(0,0);
      revealResults();
    }
  } catch (e) {
    if (version === requestVersion) {
      state.busy = false;
      state.error =
        e instanceof TypeError
          ? "无法连接检索服务，请检查连接后重试。"
          : e.message;
      render();
    }
  }
}
function reset() {
  requestVersion++;
  state.busy = false;
  state.active = null;
  state.ref = null;
  state.text = "";
  state.error = "";
  state.mode = "combined";
  state.limit = 24;
  render();
  window.scrollTo({ top: 0 });
}
function restore(id) {
  const run = state.history.find((x) => x.id === id);
  if (!run) return;
  requestVersion++;
  state.busy = false;
  state.active = run;
  state.ref = run.ref;
  state.text = run.text;
  state.mode = run.mode;
  state.error = "";
  go("explore");
}
async function selectLibrary(key) {
  if (libraryKey === key) return;
  libraryKey = key;
  dbPromise = undefined;
  state.favorites = getSaved("favorites").filter(
    (x) => x && x.id != null && x.image_url,
  );
  state.compare = getSaved("compare").filter(
    (x) => x?.item?.id != null && x.item.image_url,
  );
  state.active = null;
  state.history = [];
  state.ref = null;
  state.text = "";
  try {
    const runs = await readRuns();
    if (libraryKey === key)
      state.history = runs.sort((a, b) => b.date - a.date);
  } catch {}
}
async function loadCatalog() {
  const version = ++catalogVersion;
  state.loading = true;
  state.catalogError = "";
  render();
  try {
    const response = await fetch("/api/catalog?limit=32");
    const data = await response.json();
    if (!response.ok || !Array.isArray(data.items)) throw Error();
    if (version !== catalogVersion) return;
    await selectLibrary(data.catalog_id || "local");
    if (version !== catalogVersion) return;
    state.gallery = data.items;

    state.total = data.total ?? data.items.length;
    state.clip = data.backend?.includes("CLIP");
    examples = scenarios[libraryKey] || [];
    if (examples.length && fullBrowse()) {
      const entries = await Promise.all(examples.map(async ([id]) => {
        const response = await fetch("/api/catalog?q=" + encodeURIComponent(id) + "&limit=1");
        return (await response.json()).items.find(item => idOf(item) === id);
      })).catch(() => []);
      if (version !== catalogVersion) return;
      state.gallery.push(...entries.filter(Boolean));
    }
    examples = examples.filter(([id]) => itemById(id));
    exampleOffset = 0;
    mountPhotos();
  } catch {
    if (version !== catalogVersion) return;
    state.catalogError = "请检查本地服务是否运行，然后重新加载。";
  }
  state.loading = false;
  render();
}
function help() {
  showDialog(
    "使用指南",
    `<ol class="help-list">
       <li>点击悬浮照片选取参考图，或把自己的照片拖入搜索框。</li>
       <li>写下想保留的主体和想改变的细节，按 Enter 检索。Shift + Enter 换行。${state.clip ? "当前索引建议使用英文描述。" : ""}</li>
       <li>图文组合模式也支持单独输入文字或图片。点击「试试看」中的示例可同时填入参考图和要求。</li>
       <li>点击结果查看原图与来源，用它继续找图。搜索历史支持回到任意一轮重新出发。</li>
       <li>点击书签收藏。图片详情中可以选择最多四张图并排对比。</li>
     </ol>`,
  );
}
document.addEventListener("submit", (e) => {
  if (e.target.id === "search-form") {
    e.preventDefault();
    search();
  }
});
document.addEventListener("change", (e) => {
  if (e.target.id === "mode") {
    requestVersion++;
    state.busy = false;
    state.mode = e.target.value;
    state.error = "";
    render();
    $("#mode")?.focus();
  }
});
document.addEventListener("input", (e) => {
  if (e.target.id === "query") {
    state.text = e.target.value;
    if (state.error) {
      state.error = "";
      $("#form-error").hidden = true;
    }
  }
  if (e.target.id === "picker-search") updatePicker(e.target.value);
});
document.addEventListener("keydown", (e) => {
  if (
    !e.isComposing && !e.shiftKey &&
    e.key === "Enter" &&
    e.target.id === "query"
  ) {
    e.preventDefault();
    search();
  }
});
document.addEventListener("click", (e) => {
  if (e.target.closest(".skip")) {
    e.preventDefault();
    $("#workspace").focus();
    return;
  }
  if (e.target.closest(".brand")) {
    e.preventDefault();
    reset();
    if (state.page !== "explore") go("explore");
    return;
  }
  const btn = e.target.closest("[data-action]");
  if (!btn) return;
  const { action, id, value } = btn.dataset;
  switch (action) {
    case "picker":
      picker();
      break;
    case "upload":
      chooseFile();
      break;
    case "clear-ref":
      useRef(null);
      break;
    case "select-ref": {
      const item = itemById(id);
      if (item) {
        useRef({ item });
        if (btn.classList.contains("floating"))
          flyPhoto(btn.querySelector("img"), $("#reference img"));
      }
      break;
    }
    case "example": {
      const scenario = examples.find(x => x[0] === id);
      state.text = scenario[2];
      state.mode = "combined";
      useRef({item:itemById(id)});
      const shot = [...document.querySelectorAll(".floating")].find(x => x.dataset.id === id);
      flyPhoto(shot?.querySelector("img"), $("#reference img"));
      break;
    }
    case "shuffle":
      exampleOffset = exampleOffset + 3 >= examples.length ? 0 : exampleOffset + 3;
      $(".examples").innerHTML = "<span>" + icon("spark") + "试试看</span>" + exampleButtons();
      break;
    case "cancel":
      requestVersion++;
      state.busy = false;
      render();
      break;
    case "home":
      reset();
      go("explore");
      break;
    case "fullscreen":
      (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen())
        .catch(() => toast("请用浏览器的全屏功能"));
      break;
    case "follow":
      state.text = "";
      state.mode = "combined";
      useRef({item:itemById(id)});
      break;
    case "retry":
      loadCatalog();
      break;
    case "explore":
      go("explore");
      break;
    case "layout":
      state.compact = value === "compact";
      updateGallery();
      document
        .querySelector('[data-action="layout"][data-value="' + value + '"]')
        ?.focus({ preventScroll: true });
      break;
    case "more":
      state.limit += 24;
      updateGallery();
      break;
    case "detail":
      showDetail(itemById(id));
      break;
    case "close":
      dialog.close();
      break;
    case "use-ref":
      state.mode = "combined";
      state.text = "";
      useRef({ item: currentDetail });
      break;
    case "save": {
      const item = itemById(id);
      if (item) {
        const saved = toggleFavorite(item);
        toast(saved ? "已加入我的收藏" : "已取消收藏");
        [...document.querySelectorAll(".save-button")]
          .find((b) => b.dataset.id === id)
          ?.focus({ preventScroll: true });
      }
      break;
    }
    case "detail-save":
      toggleFavorite(currentDetail);
      showDetail(currentDetail);
      dialog.querySelector('[data-action="detail-save"]')?.focus();
      break;
    case "detail-compare":
      addToComparison(currentDetail);
      showDetail(currentDetail);
      dialog.querySelector('[data-action="detail-compare"]')?.focus();
      break;
    case "compare":
      comparison();
      break;
    case "remove-compare":
      state.compare = state.compare.filter((x) => idOf(x.item) !== id);
      persist("compare");
      updateGallery();
      comparison();
      break;
    case "restore":
      restore(id);
      break;
    case "reset":
      reset();
      break;
    case "help":
      help();
      break;
  }
});

const fullscreen = document.querySelector('[data-action="fullscreen"]');
fullscreen.hidden = !document.fullscreenEnabled;
document.addEventListener("fullscreenchange", () => {
  const full = Boolean(document.fullscreenElement);
  fullscreen.title = full ? "退出全屏" : "进入全屏";
  fullscreen.setAttribute("aria-label", fullscreen.title);
  fullscreen.innerHTML = icon(full ? "shrink" : "expand");
});
loadCatalog();
