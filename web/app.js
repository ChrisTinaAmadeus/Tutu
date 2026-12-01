"use strict";

const paths = {
  compass:
    '<circle cx="12" cy="12" r="9"/><path d="m15.7 8.3-2.1 5.3-5.3 2.1 2.1-5.3z"/>',
  bookmark: '<path d="M6 5a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v16l-6-4-6 4z"/>',
  history: '<path d="M3 5v5h5M3.4 10a8.5 8.5 0 1 1 .8 6M12 7v5l3 2"/>',
  database:
    '<ellipse cx="12" cy="5.5" rx="8" ry="3"/><path d="M4 5.5V18c0 4 16 4 16 0V5.5M4 12c0 4 16 4 16 0"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9 9a3 3 0 0 1 6 0c0 2-3 2.5-3 5m0 2h.01"/>',
  "arrow-up-right": '<path d="M6 18 18 6M8 6h10v10"/>',
  arrow: '<path d="M4 12h15m-6-6 6 6-6 6"/>',
  panels:
    '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/>',
  menu: '<path d="M3 6h18M3 12h18M3 18h18"/>',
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
  check: '<path d="m4 12 5 5L20 6"/>',
  leaf: '<path d="M20 3c1 12-3 17-10 17a6 6 0 0 1-6-6c0-6 7-7 16-11ZM4 21l11-12"/>',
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
const pageTitles = {
  explore: [
    "探索素材",
    "VISUAL SEARCH",
    "从一张参考图出发，用文字找到更合适的图片。",
  ],
  favorites: [
    "我的收藏",
    "SAVED IMAGES",
    "查看收藏的素材，选择参考图或并排比较候选图片。",
  ],
  history: [
    "搜索历史",
    "SEARCH HISTORY",
    "回看搜索条件和结果，从任意一次搜索继续探索。",
  ],
};
const pageFromHash = () =>
  Object.hasOwn(pageTitles, location.hash.slice(1))
    ? location.hash.slice(1)
    : "explore";
const dialog = $("#dialog");
const state = {
  page: pageFromHash(),
  gallery: [],
  categories: [],
  total: 0,
  loading: true,
  catalogError: "",
  filter: "全部",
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
const pages = new Map(),
  fetching = new Set();
let pickerResults = [],
  pickerTimer,
  pickerVersion = 0;
const fullBrowse = () => state.total > state.gallery.length;
function isBrowsing() {
  return state.page === "explore" && !state.active;
}
async function loadCatalogPage(category) {
  if (fetching.has(category)) return;
  const previous = pages.get(category),
    offset = previous?.items.length || 0;
  if (previous && offset >= previous.total) return;
  const params = new URLSearchParams({ offset: String(offset), limit: "120" });
  if (category !== "全部") params.set("category", category);
  fetching.add(category);
  if (isBrowsing()) updateGallery();
  try {
    const response = await fetch("/api/catalog?" + params),
      data = await response.json();
    if (!response.ok || !Array.isArray(data.items)) throw Error();
    const items = [...(previous?.items || []), ...data.items];
    pages.set(category, {
      items,
      total: data.items.length
        ? (data.match_count ?? data.total)
        : items.length,
    });
  } catch {
    toast("本批素材未能加载，可点击“显示更多素材”重试");
  } finally {
    fetching.delete(category);
    if (isBrowsing() && state.filter === category) updateGallery();
  }
}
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
function terrain() {
  // Closed contour lines, traced from an analytic height field with marching squares.
  const field = (x, y) =>
    Math.sin(x / 62 + y / 48) +
    0.7 * Math.cos(y / 29 - x / 97) +
    0.33 * Math.cos(x / 35 + y / 75) +
    0.21 * Math.sin(x / 27 - y / 65);
  const step = 7,
    out = [];
  for (let z = -2.05; z <= 2.1; z += 0.115) {
    const d = [];
    for (let y = -step; y < 157; y += step)
      for (let x = -step; x < 427; x += step) {
        const p = [
            [x, y],
            [x + step, y],
            [x + step, y + step],
            [x, y + step],
          ],
          v = p.map(([a, b]) => field(a, b)),
          edges = [];
        for (let j = 0; j < 4; j++) {
          const k = (j + 1) % 4;
          if (v[j] > z === v[k] > z) continue;
          const f = (z - v[j]) / (v[k] - v[j]);
          edges.push(
            [
              p[j][0] + f * (p[k][0] - p[j][0]),
              p[j][1] + f * (p[k][1] - p[j][1]),
            ]
              .map((n) => n.toFixed(1))
              .join(","),
          );
        }
        for (let j = 0; j + 1 < edges.length; j += 2)
          d.push("M" + edges[j] + "L" + edges[j + 1]);
      }
    out.push('<path d="' + d.join("") + '"/>');
  }
  $("#terrain").innerHTML = out.join("");
}
const mobile = matchMedia("(max-width:690px)");
function syncMenu() {
  $("#sidebar").inert =
    mobile.matches && !$("#sidebar").classList.contains("open");
}
mobile.addEventListener("change", () => {
  closeMenu();
  syncMenu();
});
syncMenu();
function closeMenu() {
  $("#sidebar").classList.remove("open");
  syncMenu();
  $("#scrim").hidden = true;
  $("#menu").setAttribute("aria-expanded", "false");
}
function changePage(page) {
  state.page = page;
  state.limit = 24;
  state.filter = "全部";
  closeMenu();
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
$("#menu").onclick = () => {
  const open = $("#sidebar").classList.toggle("open");
  $("#scrim").hidden = !open;
  syncMenu();
  $("#menu").setAttribute("aria-expanded", String(open));
};
$("#scrim").onclick = closeMenu;
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeMenu();
});
function refreshChrome() {
  const [title, eyebrow, copy] = pageTitles[state.page];
  $("#page-title").textContent = title;
  $("#eyebrow-text").textContent = eyebrow;
  $("#intro-copy").textContent = copy;
  $("#crumb").textContent = title;
  document.title = title + " · Tutu 大耳朵图图";
  document.querySelectorAll(".nav-link").forEach((link) => {
    const active = link.dataset.page === state.page;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  $("#favorite-count").textContent = state.favorites.length;
  $("#side-total").textContent = state.loading
    ? "正在连接…"
    : state.catalogError
      ? "连接失败"
      : state.total.toLocaleString() + " 张图片已索引";
  $("#connection").classList.toggle(
    "online",
    !state.loading && !state.catalogError,
  );
  $("#connection span:last-child").textContent = state.loading
    ? "正在连接"
    : state.catalogError
      ? "图库离线"
      : "图库已连接";
}
function composer() {
  const { ref, mode, busy, error } = state;
  const options = Object.entries(modes)
    .map(
      ([value, label]) =>
        `<option value="${value}" ${value === mode ? "selected" : ""}>${label}</option>`,
    )
    .join("");
  const referenceContents = ref
    ? `<img class="ref-thumb" alt="" src="${esc(refUrl(ref))}"><span class="ref-main">更换参考图</span>`
    : `<span class="ref-symbol">${icon("addImage")}</span>
       <span class="ref-main">添加参考图</span><span class="ref-sub">点击或拖入图片</span>`;
  const reference =
    mode === "text"
      ? ""
      : `
    <button type="button" class="reference ${ref ? "has-image" : ""}" id="reference"
      data-action="picker" aria-label="${ref ? "更换参考图" : "添加参考图"}">${referenceContents}</button>`;
  const prompt =
    mode === "image"
      ? '<span class="detail-copy">根据参考图的视觉特征查找相似素材。</span>'
      : `<label for="query">自然语言要求</label>
       <textarea id="query" maxlength="1200" rows="2" placeholder="描述你想找的画面，例如：一只在水里游泳的狗">${esc(state.text)}</textarea>`;
  const examples = ["在水里游泳的狗", "有人骑着自行车"]
    .map(
      (text) =>
        `<button type="button" class="chip" data-action="example" data-value="${esc(text)}">${esc(text)}</button>`,
    )
    .join("");
  return `<form class="composer" id="search-form">
    <div class="composer-head">
      <div class="composer-title">${icon("layers")}素材检索</div>
      <label class="select-wrap"><select id="mode" aria-label="检索模式">${options}</select>${icon("down", "down")}</label>
    </div>
    <div class="form-body">${reference}<div class="form-input">${prompt}</div></div>
    <div class="form-foot">
      <div class="examples">${mode === "image" ? "" : '<span class="example-label">试试看</span>' + examples}</div>
      <button type="submit" class="primary" ${busy ? "disabled" : ""}>${icon("search")}${busy ? "正在检索…" : "开始检索"}</button>
    </div>
    <div class="form-error" id="form-error" role="alert" ${error ? "" : "hidden"}>${esc(error)}</div>
  </form>`;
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
function card(item) {
  const id = esc(idOf(item)),
    title = esc(item.title);
  const saved = state.favorites.some((x) => idOf(x) === idOf(item));
  const category = item.category
    ? `<span class="card-category">${esc(item.category)}</span>`
    : "";
  return `<article class="card">
    <div class="photo-wrap">
      <button class="photo-button" data-action="detail" data-id="${id}" aria-label="查看 ${title}">
        <img src="${esc(item.image_url)}" alt="${title}" loading="lazy" decoding="async">
      </button>
      <button class="save-button" data-action="save" data-id="${id}" aria-pressed="${saved}"
        aria-label="${saved ? "取消收藏" : "收藏"} ${title}">${icon("bookmark")}</button>
    </div>
    <div class="caption"><button data-action="detail" data-id="${id}">${title}</button>${category}</div>
  </article>`;
}
function gallerySection() {
  const favorites = state.page === "favorites",
    run = !favorites && state.active;
  const remote = isBrowsing() && fullBrowse();
  const page = remote ? pages.get(state.filter) : null;
  const source = favorites
    ? state.favorites
    : run
      ? run.items
      : page
        ? page.items
        : state.gallery;
  const categories = remote
    ? state.categories
    : [...new Set(source.map((x) => x.category).filter(Boolean))];
  if (!categories.includes(state.filter)) state.filter = "全部";
  const filtered =
    state.filter === "全部"
      ? source
      : source.filter((x) => x.category === state.filter);
  const title = favorites ? "收藏素材" : run ? "检索结果" : "素材图库";
  const count =
    remote && page
      ? page.total
      : !favorites && !run && state.filter === "全部"
        ? state.total
        : filtered.length;
  const hasMore =
    filtered.length > state.limit ||
    (remote && (!page || page.total > filtered.length));
  const pending = fetching.has(state.filter);
  const more = hasMore
    ? `<button class="plain-button load-more" data-action="more" ${pending ? "disabled" : ""}>${pending ? "加载中…" : "显示更多素材"}</button>`
    : "";
  const comparison = state.compare.length
    ? `<button class="plain-button" data-action="compare">${icon("compare")}对比 (${state.compare.length})</button>`
    : "";
  const query = run
    ? `<div class="active-query">${icon("history")}
    <span>${esc(modes[run.mode])} · ${esc(runTitle(run))} · ${esc(run.elapsed_ms)} ms</span>
    <button class="text-button" data-action="reset">返回图库</button></div>`
    : "";
  const filters = ["全部", ...categories]
    .map(
      (category) => `
    <button class="filter" data-action="filter" data-value="${esc(category)}"
      aria-pressed="${category === state.filter}">${esc(category)}</button>`,
    )
    .join("");
  let body;
  if (filtered.length) {
    const cards = filtered.slice(0, state.limit).map(card).join("");
    body = `<div class="gallery-grid ${state.compact ? "compact" : ""}">${cards}</div>${more}`;
  } else if (state.loading || pending) {
    body = emptyBox("database", "正在加载素材…", "");
  } else if (favorites) {
    body = emptyBox(
      "bookmark",
      "还没有收藏",
      "点击图片右上角的书签，将素材保存到这里。",
      '<button class="plain-button" data-action="explore">去探索素材</button>',
    );
  } else if (state.catalogError) {
    body = emptyBox(
      "database",
      "图库暂时无法连接",
      state.catalogError,
      '<button class="plain-button" data-action="retry">重新加载</button>',
    );
  } else {
    body = emptyBox(
      "search",
      "没有找到符合条件的素材",
      "尝试其他描述或更换参考图。",
      more,
    );
  }
  return `<section class="library ${favorites ? "favorites-section" : ""}" id="library">
    <div class="section-head">
      <div class="section-label"><h2>${title}</h2><span class="count">${count.toLocaleString()}</span></div>
      <div class="section-actions">${comparison}
        <div class="layout-switch" aria-label="网格密度">
          <button data-action="layout" data-value="normal" aria-label="标准网格" aria-pressed="${!state.compact}">${icon("grid")}</button>
          <button data-action="layout" data-value="compact" aria-label="紧凑网格" aria-pressed="${state.compact}">${icon("dense")}</button>
        </div>
      </div>
    </div>
    ${query}<div class="tools"><div class="filters" role="group" aria-label="素材分类">${filters}</div></div>${body}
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
  $("#content").innerHTML =
    state.page === "explore"
      ? composer() + gallerySection()
      : state.page === "favorites"
        ? gallerySection()
        : historyView();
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
    ...(pages.get(state.filter)?.items || []),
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
    ...state.gallery,
    ...state.favorites,
    ...(state.active?.items || []),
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
      if (version === pickerVersion) toast("无法查询完整图库，请重试");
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
      '上传图片</button><input id="picker-search" type="search" aria-label="筛选图库" placeholder="输入名称、标签或图片 ID">' +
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
  const ref = $("#reference");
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
  if (state.busy) return;
  const mode = state.mode,
    text = mode !== "image" ? state.text.trim() : "",
    ref = mode !== "text" ? state.ref : null;
  if (mode !== "text" && !ref) {
    failForm("请添加参考图，或将检索模式切换为“仅用文字”。");
    $("#reference")?.focus();
    return;
  }
  if (mode !== "image" && !text) {
    failForm("请填写自然语言要求，或切换为“仅用图片”。");
    $("#query")?.focus();
    return;
  }
  const parent = state.active?.id || null,
    version = ++requestVersion;
  state.busy = true;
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
    state.filter = "全部";
    state.limit = 24;
    state.history.unshift(run);
    const stale = state.history.splice(100);
    saveRun(run, stale).catch(() =>
      toast("浏览器未能保存历史记录，本次搜索仍可查看"),
    );
    state.busy = false;
    render();
    if (state.page === "explore")
      $("#library")?.scrollIntoView({
        behavior: matchMedia("(prefers-reduced-motion: reduce)").matches
          ? "instant"
          : "smooth",
        block: "start",
      });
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
  state.filter = "全部";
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
    const response = await fetch("/api/catalog");
    const data = await response.json();
    if (!response.ok || !Array.isArray(data.items)) throw Error();
    if (version !== catalogVersion) return;
    await selectLibrary(data.catalog_id || "local");
    if (version !== catalogVersion) return;
    state.gallery = data.items;
    state.categories = data.categories || [];
    state.total = data.total ?? data.items.length;
    pages.clear();
    pages.set("全部", { items: state.gallery, total: state.total });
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
    '<ol class="help-list"><li>在“探索素材”点击“添加参考图”，从图库选择，或上传自己的图片。</li><li>输入希望改变的场景、动作或内容，然后点击“开始检索”。右上角可切换到仅用文字或仅用图片。</li><li>点击图片查看详情，使用“以此图继续搜索”开启下一轮。在“搜索历史”返回旧结果后，可以探索另一条分支。</li><li>点击图片上的书签即可收藏。详情页支持将最多 4 张候选素材加入对比。</li></ol>',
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
    (e.ctrlKey || e.metaKey) &&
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
  const nav = e.target.closest(".nav-link,.brand,.mobile-brand");
  if (nav) {
    closeMenu();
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
      if (item) useRef({ item });
      break;
    }
    case "example":
      state.text = value;
      if (!state.ref) state.mode = "text";
      state.error = "";
      render();
      $("#query")?.focus();
      break;
    case "retry":
      loadCatalog();
      break;
    case "explore":
      go("explore");
      break;
    case "filter":
      state.filter = value;
      state.limit = 24;
      updateGallery();
      if (isBrowsing() && fullBrowse() && !pages.has(value))
        loadCatalogPage(value);
      [...document.querySelectorAll(".filter")]
        .find((x) => x.dataset.value === value)
        ?.focus({ preventScroll: true });
      break;
    case "layout":
      state.compact = value === "compact";
      updateGallery();
      document
        .querySelector('[data-action="layout"][data-value="' + value + '"]')
        ?.focus({ preventScroll: true });
      break;
    case "more": {
      const page = pages.get(state.filter);
      state.limit += 24;
      if (
        isBrowsing() &&
        fullBrowse() &&
        (!page ||
          (state.limit > page.items.length && page.total > page.items.length))
      )
        loadCatalogPage(state.filter);
      else updateGallery();
      break;
    }
    case "detail":
      showDetail(itemById(id));
      break;
    case "close":
      dialog.close();
      break;
    case "use-ref":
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
      closeMenu();
      help();
      break;
  }
});
async function init() {
  terrain();
  render();
  await loadCatalog();
}
init();
