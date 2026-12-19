// Ứng dụng quét tài liệu: thư viện tài liệu, camera, chỉnh khung, bộ lọc, xuất PDF.
//
// Mỗi trang đi qua 3 bước, mỗi bước một API của backend:
//   dò khung giấy (/api/detect) → nắn phẳng + xoay chiều đọc (/api/warp) → làm sạch (/api/enhance).
// Kết quả từng bước được giữ lại, nên đổi bộ lọc chỉ chạy lại bước cuối, chỉnh khung hoặc
// xoay thì chạy lại từ bước nắn.

import * as api from "./api.js";
import { Camera, cameraSupported } from "./camera.js";
import { CropEditor } from "./crop.js";
import { buildPdf, buildZip } from "./export.js";
import { fullQuad, isImageFile, makeThumb, normalizeImage } from "./image.js";
import * as store from "./store.js";
import {
  $, closeOverlays, confirmDialog, esc, icon, isDialogOpen, isMenuOpen, promptDialog, showMenu, toast,
} from "./ui.js";

const FILTERS = [
  { id: "auto", name: "Tự động" },
  { id: "none", name: "Gốc" },
  { id: "normalize", name: "Màu" },
  { id: "normalize_gray", name: "Xám" },
  { id: "normalize_sauvola", name: "Đen trắng" },
];
const FILTER_IDS = new Set(FILTERS.map((f) => f.id));
const MAX_JOBS = 2;
const STATE_TEXT = {
  queued: "Đang chờ…", detecting: "Đang tìm khung giấy…", warping: "Đang nắn phẳng…", enhancing: "Đang làm sạch…",
};

const S = {
  docs: [],           // tài liệu, sửa gần nhất đứng trước
  pages: new Map(),   // id → trang
  doc: null,          // tài liệu đang mở
  view: 0,            // chỉ số trang đang xem
};

function readPref(key, fallback) {
  try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; }
}
function writePref(key, value) {
  try { localStorage.setItem(key, value); } catch { /* không lưu được thì thôi */ }
}
const pref = {
  get filter() { const f = readPref("ds.filter", "auto"); return FILTER_IDS.has(f) ? f : "auto"; },
  set filter(v) { writePref("ds.filter", v); },
  get autoShoot() { return readPref("ds.auto", "0") === "1"; },
  set autoShoot(v) { writePref("ds.auto", v ? "1" : "0"); },
};

// ---------- Tiện ích ----------
const uid = () => (crypto.randomUUID ? crypto.randomUUID()
  : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`);
const pad2 = (n) => String(n).padStart(2, "0");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function defaultName(d = new Date()) {
  return `Tài liệu ${pad2(d.getDate())}-${pad2(d.getMonth() + 1)}-${d.getFullYear()} ${pad2(d.getHours())}.${pad2(d.getMinutes())}`;
}
function fmtDate(ts) {
  const d = new Date(ts);
  return `${pad2(d.getDate())}/${pad2(d.getMonth() + 1)}/${d.getFullYear()} ${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}
const safeName = (s) => (s.replace(/[\\/:*?"<>|\u0000-\u001f]+/g, "-").replace(/\s+/g, " ").trim() || "tai-lieu").slice(0, 100);

// URL tạm của các Blob. Khi Blob bị xoá (đang xử lý lại), vẫn trả URL cũ để giao diện giữ ảnh
// cũ cho tới khi có kết quả mới.
const urls = new Map();
function urlOf(p, kind) {
  const key = `${p.id}:${kind}`;
  const e = urls.get(key);
  const blob = p[kind];
  if (!blob) return e ? e.url : null;
  if (e && e.blob === blob) return e.url;
  if (e) URL.revokeObjectURL(e.url);
  const url = URL.createObjectURL(blob);
  urls.set(key, { blob, url });
  return url;
}
function dropUrls(id) {
  for (const kind of ["original", "warped", "result", "thumb"]) {
    const e = urls.get(`${id}:${kind}`);
    if (e) URL.revokeObjectURL(e.url);
    urls.delete(`${id}:${kind}`);
  }
}

const pageList = (doc) => doc.pages.map((id) => S.pages.get(id)).filter(Boolean);
const docOf = (p) => S.docs.find((d) => d.id === p.docId);
const busy = (p) => p.state !== "done" && p.state !== "error";

function reasonText(r) {
  if (r.startsWith("ảnh mờ")) return "Ảnh bị mờ, nên chụp lại";
  if (r.startsWith("góc nằm ngoài")) return "Một phần tờ giấy nằm ngoài ảnh";
  if (r.startsWith("không chắc")) return "Chưa chắc đã nhận đúng tờ giấy";
  if (r.startsWith("có vẻ không")) return "Có vẻ ảnh không có tờ giấy";
  return r.charAt(0).toUpperCase() + r.slice(1);
}

/** Các lưu ý của một trang: [{text, crop}] (crop: bấm vào để mở chỉnh khung). */
function notes(p) {
  const out = [];
  if (p.detect && !p.manual) {
    if (!p.autoCorners) out.push({ text: "Không nhận ra tờ giấy, hãy chỉnh khung", crop: true });
    for (const r of p.detect.reasons || []) out.push({ text: reasonText(r), crop: true });
  }
  for (const r of p.warpReasons || []) out.push({ text: reasonText(r), crop: false });
  return out;
}

// ---------- Lưu trữ ----------
let storageWarned = false;
function storageError(e) {
  console.error(e);
  if (storageWarned) return;
  storageWarned = true;
  toast(e?.name === "QuotaExceededError" ? "Bộ nhớ trình duyệt đã đầy, không lưu thêm được."
    : "Không lưu được dữ liệu trên trình duyệt.", { error: true, duration: 6000 });
}
async function savePage(p) {
  if (p._deleted) return;
  try { await store.putPage(p); } catch (e) { storageError(e); }
}
async function saveDoc(doc) {
  doc.updated = Date.now();
  S.docs.sort((a, b) => b.updated - a.updated);
  try { await store.putDoc(doc); } catch (e) { storageError(e); }
}

async function createDoc() {
  const now = Date.now();
  const doc = { id: uid(), name: defaultName(), created: now, updated: now, pages: [] };
  S.docs.unshift(doc);
  await saveDoc(doc);
  return doc;
}

async function removeDoc(doc) {
  S.docs = S.docs.filter((d) => d !== doc);
  for (const id of doc.pages) {
    const p = S.pages.get(id);
    if (p) p._deleted = true;
    S.pages.delete(id);
    dropUrls(id);
  }
  try { await store.deleteDoc(doc.id); } catch (e) { storageError(e); }
}

async function addPage(doc, { blob, width, height }) {
  const p = {
    id: uid(), docId: doc.id, created: Date.now(),
    original: blob, ow: width, oh: height,
    corners: null, autoCorners: null, detect: null, manual: false,
    rotation: null, rotationManual: false, filter: pref.filter,
    warped: null, warpReasons: [], result: null, thumb: null,
    state: "queued", error: null,
  };
  S.pages.set(p.id, p);
  doc.pages.push(p.id);
  await savePage(p);
  await saveDoc(doc);
  enqueue(p);
  if (S.doc === doc) renderDoc();
  return p;
}

/** Thêm nhiều file ảnh vào tài liệu theo thứ tự tên file; trả về số trang thêm được. */
async function importFiles(doc, files) {
  const list = files.filter(isImageFile)
    .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  let bad = files.length - list.length;
  let added = 0;
  for (const f of list) {
    try {
      await addPage(doc, await normalizeImage(f));
      added++;
    } catch {
      bad++;
    }
  }
  if (bad) toast(`${bad} file không đọc được (không phải ảnh hoặc định dạng chưa hỗ trợ).`, { error: true });
  return added;
}

async function importToNewDoc(files) {
  const doc = await createDoc();
  open("doc", doc);
  await importFiles(doc, files);
  if (!doc.pages.length && S.doc === doc) await back();
}

// ---------- Hàng đợi xử lý ----------
const queue = [];
const running = new Set();

function enqueue(p) {
  if (!queue.includes(p.id)) queue.push(p.id);
  pump();
}

function pump() {
  while (running.size < MAX_JOBS) {
    const i = queue.findIndex((id) => !running.has(id));
    if (i < 0) break;
    const [id] = queue.splice(i, 1);
    running.add(id);
    run(id).catch(console.error).finally(() => { running.delete(id); pump(); });
  }
}

function setState(p, state) {
  p.state = state;
  changed(p);
}

async function run(id) {
  const p = S.pages.get(id);
  if (!p) return;
  try {
    // Mỗi vòng làm một bước còn thiếu. Trong lúc chờ máy chủ mà người dùng sửa trang
    // (đổi khung, xoay, đổi bộ lọc) thì kết quả cũ bị bỏ và vòng sau làm lại với dữ liệu mới.
    for (;;) {
      if (p._deleted) return;
      if (!p.corners) {
        setState(p, "detecting");
        const d = await api.detect(p.original);
        if (p._deleted) return;
        if (!p.corners) {
          const found = d.corners && d.status !== "reject";
          p.ow = d.width;
          p.oh = d.height;
          p.autoCorners = found ? d.corners : null;
          p.corners = found ? d.corners : fullQuad(d.width, d.height);
          p.detect = { status: found ? d.status : "reject", reasons: found ? d.reasons : [] };
          await savePage(p);
        }
        continue;
      }
      if (!p.warped) {
        setState(p, "warping");
        const corners = p.corners, rotation = p.rotation;
        const r = await api.warp(p.original, corners, rotation ?? "auto");
        if (p._deleted) return;
        if (!p.warped && p.corners === corners && p.rotation === rotation) {
          p.warped = r.blob;
          p.rotation = r.info.rotation;
          p.warpReasons = r.info.reasons || [];
          await savePage(p);
        }
        continue;
      }
      if (!p.result) {
        setState(p, "enhancing");
        const warped = p.warped, filter = p.filter;
        const blob = await api.enhance(warped, filter);
        const thumb = await makeThumb(blob);
        if (p._deleted) return;
        if (!p.result && p.warped === warped && p.filter === filter) {
          p.result = blob;
          p.thumb = thumb;
        }
        continue;
      }
      break;
    }
    p.state = "done";
    p.error = null;
    p._spin = 0;
  } catch (e) {
    if (p._deleted) return;
    p.state = "error";
    p.error = e.message || String(e);
  }
  await savePage(p);
  changed(p);
}

/** Người dùng sửa trang: from là bước đầu tiên phải làm lại ("warp" hoặc "enhance"). */
function invalidate(p, from) {
  if (from === "warp") p.warped = null;
  p.result = null;
  p.state = "queued";
  p.error = null;
  savePage(p);
  enqueue(p);
  changed(p);
}

function retry(p) {
  if (p.state !== "error") return;
  p.state = "queued";
  p.error = null;
  enqueue(p);
  changed(p);
}

/** Một trang đổi trạng thái: cập nhật những chỗ đang hiển thị nó. */
function changed(p) {
  if (S.doc && p.docId === S.doc.id) {
    updateCard(p);
    updateDocSub();
  }
  const t = top();
  if (t === "viewer" && currentPage() === p) renderViewer();
  if (t === "export") renderExport();
  if (t === "home") scheduleHome();
}

// ---------- Điều hướng ----------
// Mỗi màn hình mở thêm một mục lịch sử, nên nút Back của điện thoại/trình duyệt đóng màn trên cùng.
const screens = {};
const stack = ["home"];
let popWaiters = [];
const top = () => stack[stack.length - 1];

function open(name, arg) {
  closeOverlays();
  screens[top()].pause?.();
  stack.push(name);
  history.pushState({ depth: stack.length }, "");
  const s = screens[name];
  s.el.hidden = false;
  s.el.style.zIndex = String(stack.length * 10);
  s.enter?.(arg);
}

function back() {
  if (stack.length <= 1) return Promise.resolve();
  return new Promise((resolve) => {
    popWaiters.push(resolve);
    history.back();
  });
}

window.addEventListener("popstate", (e) => {
  closeOverlays();
  const depth = e.state?.depth ?? 1;
  if (depth > stack.length) {
    history.go(stack.length - depth); // bấm Forward: quay lại chỗ cũ
    return;
  }
  while (stack.length > Math.max(1, depth)) {
    const s = screens[stack.pop()];
    s.el.hidden = true;
    s.leave?.();
    screens[top()].resume?.();
  }
  const waiters = popWaiters;
  popWaiters = [];
  waiters.forEach((r) => r());
});

/** Gắn xử lý cho các nút data-act trong một màn hình. */
function actions(el, handlers) {
  el.addEventListener("click", (e) => {
    const b = e.target.closest("[data-act]");
    if (!b || !el.contains(b) || b.disabled) return;
    const fn = handlers[b.dataset.act];
    if (fn) { e.preventDefault(); fn(b, e); }
  });
}

function pickFiles(onFiles, { camera = false } = {}) {
  const input = camera ? $("#pickCamera") : $("#pickFiles");
  input.value = "";
  input.onchange = () => {
    const files = [...input.files];
    input.value = "";
    if (files.length) onFiles(files);
  };
  input.click();
}

// ---------- Màn thư viện ----------
let homeTimer = 0;
function scheduleHome() {
  if (homeTimer) return;
  homeTimer = requestAnimationFrame(() => { homeTimer = 0; renderHome(); });
}

function renderHome() {
  const docs = S.docs;
  $("#homeEmpty").hidden = docs.length > 0;
  $("#homeSub").textContent = docs.length ? `${docs.length} tài liệu` : "Quét tài liệu bằng camera hoặc ảnh có sẵn";
  $("#docList").innerHTML = docs.map((d) => {
    const first = S.pages.get(d.pages[0]);
    const url = first && urlOf(first, "thumb");
    return `<article class="doc-card" data-id="${d.id}" tabindex="0" role="button" aria-label="${esc(d.name)}">
      <div class="thumb">${url ? `<img src="${url}" alt="" draggable="false">` : `<div class="ph"></div>`}
        <span class="count-badge">${icon("pages")}${d.pages.length}</span></div>
      <div class="doc-meta"><h3>${esc(d.name)}</h3><p>${fmtDate(d.updated)}</p></div>
      <button type="button" class="icon-btn" data-act="doc-menu" aria-label="Tuỳ chọn">${icon("more")}</button>
    </article>`;
  }).join("");
}

async function renameDoc(doc) {
  const name = await promptDialog({ title: "Đổi tên tài liệu", value: doc.name });
  if (!name || name === doc.name) return;
  doc.name = name;
  await saveDoc(doc);
  if (S.doc === doc) renderDoc();
  renderHome();
}

async function deleteDocAsk(doc) {
  const ok = await confirmDialog({
    title: "Xoá tài liệu?", message: `“${doc.name}” và ${doc.pages.length} trang sẽ bị xoá khỏi trình duyệt.`,
    ok: "Xoá", danger: true,
  });
  if (!ok) return;
  if (S.doc === doc) await back();
  await removeDoc(doc);
  renderHome();
  toast("Đã xoá tài liệu");
}

function docMenu(anchor, doc) {
  showMenu(anchor, [
    { label: "Mở", icon: "pages", run: () => open("doc", doc) },
    { label: "Đổi tên", icon: "pencil", run: () => renameDoc(doc) },
    { label: "Xuất PDF / ảnh", icon: "download", run: () => open("export", doc) },
    { label: "Xoá", icon: "trash", danger: true, run: () => deleteDocAsk(doc) },
  ]);
}

function setupHome() {
  const el = $("#home");
  screens.home = { el, resume: renderHome };
  actions(el, {
    camera: () => startCamera(null),
    import: () => pickFiles(importToNewDoc),
    "doc-menu": (b) => docMenu(b, S.docs.find((d) => d.id === b.closest(".doc-card").dataset.id)),
  });
  const list = $("#docList");
  const openCard = (card) => {
    const doc = S.docs.find((d) => d.id === card.dataset.id);
    if (doc) open("doc", doc);
  };
  list.addEventListener("click", (e) => {
    const card = e.target.closest(".doc-card");
    if (card && !e.target.closest("[data-act]")) openCard(card);
  });
  list.addEventListener("keydown", (e) => {
    const card = e.target.closest(".doc-card");
    if (card && e.target === card && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); openCard(card); }
  });
}

// ---------- Màn tài liệu ----------
function cardInner(p, i) {
  const url = urlOf(p, "thumb");
  const n = notes(p);
  let state, cls = "";
  if (p.state === "error") { state = "Lỗi, mở để thử lại"; cls = "err"; }
  else if (busy(p)) state = STATE_TEXT[p.state] || "";
  else if (n.length) { state = n[0].text; cls = "warn"; }
  else state = FILTERS.find((f) => f.id === p.filter)?.name || "";
  let flag = "";
  if (p.state === "error") flag = `<span class="warn-flag err">${icon("alert")}</span>`;
  else if (n.length && !busy(p)) flag = `<span class="warn-flag">${icon("alert")}</span>`;
  return `<div class="thumb">${url ? `<img src="${url}" alt="" draggable="false">` : `<div class="ph"></div>`}
      ${busy(p) ? `<div class="overlay"><span class="spinner"></span></div>` : ""}${flag}</div>
    <div class="page-foot"><span class="page-no">${i + 1}</span><span class="state ${cls}">${esc(state)}</span></div>`;
}

function renderDoc() {
  const d = S.doc;
  if (!d) return;
  $("#docTitle").textContent = d.name;
  updateDocSub();
  $("#pageGrid").innerHTML = pageList(d).map((p, i) => (
    `<div class="page-card" data-id="${p.id}" tabindex="0" role="button" aria-label="Trang ${i + 1}">${cardInner(p, i)}</div>`
  )).join("") + `<button type="button" class="add-card" data-act="add">${icon("plus")}<span>Thêm trang</span></button>`;
  $("#doc [data-act=export]").disabled = !d.pages.length;
}

function updateCard(p) {
  const card = $(`#pageGrid .page-card[data-id="${p.id}"]`);
  if (card) card.innerHTML = cardInner(p, S.doc.pages.indexOf(p.id));
}

function updateDocSub() {
  const pages = pageList(S.doc);
  const working = pages.filter(busy).length;
  $("#docSub").textContent = `${pages.length} trang${working ? ` · đang xử lý ${working}` : ""}`;
}

function setupDoc() {
  const el = $("#doc");
  screens.doc = {
    el,
    enter(doc) { S.doc = doc; renderDoc(); $("#doc .content").scrollTop = 0; },
    resume() { renderDoc(); },
    leave() {
      const d = S.doc;
      S.doc = null;
      if (d && !d.pages.length) removeDoc(d);
      renderHome();
    },
  };
  actions(el, {
    back: () => back(),
    rename: () => renameDoc(S.doc),
    menu: (b) => showMenu(b, [
      { label: "Đổi tên", icon: "pencil", run: () => renameDoc(S.doc) },
      { label: "Xuất PDF / ảnh", icon: "download", run: () => open("export", S.doc) },
      { label: "Xoá tài liệu", icon: "trash", danger: true, run: () => deleteDocAsk(S.doc) },
    ]),
    camera: () => startCamera(S.doc),
    import: () => pickFiles((files) => importFiles(S.doc, files)),
    export: () => open("export", S.doc),
    add: (b) => showMenu(b, [
      { label: "Chụp bằng camera", icon: "camera", run: () => startCamera(S.doc) },
      { label: "Chọn ảnh có sẵn", icon: "images", run: () => pickFiles((files) => importFiles(S.doc, files)) },
    ]),
  });
  const grid = $("#pageGrid");
  const openCard = (card) => {
    const i = S.doc.pages.indexOf(card.dataset.id);
    if (i >= 0) open("viewer", i);
  };
  grid.addEventListener("click", (e) => {
    const card = e.target.closest(".page-card");
    if (card) openCard(card);
  });
  grid.addEventListener("keydown", (e) => {
    const card = e.target.closest(".page-card");
    if (card && e.target === card && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); openCard(card); }
  });
  setupReorder(grid);
}

/** Giữ (cảm ứng) hoặc nhấn rồi kéo (chuột) một trang để đổi thứ tự. */
function setupReorder(grid) {
  let st = null;
  let suppressUntil = 0;

  grid.addEventListener("pointerdown", (e) => {
    const card = e.target.closest(".page-card");
    if (!card || e.button !== 0 || st) return;
    st = { pid: e.pointerId, card, x0: e.clientX, y0: e.clientY, active: false, mouse: e.pointerType === "mouse", timer: 0 };
    if (!st.mouse) st.timer = setTimeout(() => begin(st.x0, st.y0), 380);
  });
  window.addEventListener("pointermove", (e) => {
    if (!st || e.pointerId !== st.pid) return;
    const dist = Math.hypot(e.clientX - st.x0, e.clientY - st.y0);
    if (!st.active) {
      if (st.mouse && dist > 6) begin(e.clientX, e.clientY);
      else if (!st.mouse && dist > 10) { clearTimeout(st.timer); st = null; }
      return;
    }
    drag(e.clientX, e.clientY);
  });
  const end = (e) => {
    if (!st || e.pointerId !== st.pid) return;
    clearTimeout(st.timer);
    if (st.active) {
      suppressUntil = Date.now() + 400;
      st.ghost.remove();
      st.card.classList.remove("placeholder");
      const ids = [...grid.querySelectorAll(".page-card")].map((c) => c.dataset.id);
      if (S.doc && ids.join() !== S.doc.pages.join()) {
        S.doc.pages = ids;
        saveDoc(S.doc);
      }
      renderDoc();
    }
    st = null;
  };
  window.addEventListener("pointerup", end);
  window.addEventListener("pointercancel", end);
  grid.addEventListener("touchmove", (e) => { if (st?.active) e.preventDefault(); }, { passive: false });
  grid.addEventListener("contextmenu", (e) => { if (e.target.closest(".page-card")) e.preventDefault(); });
  grid.addEventListener("click", (e) => {
    if (Date.now() < suppressUntil) { e.stopPropagation(); e.preventDefault(); }
  }, true);

  function begin(x, y) {
    if (!st) return;
    st.active = true;
    const r = st.card.getBoundingClientRect();
    st.offX = st.x0 - r.left;
    st.offY = st.y0 - r.top;
    const ghost = st.card.cloneNode(true);
    ghost.classList.add("ghost");
    ghost.style.width = `${r.width}px`;
    ghost.style.height = `${r.height}px`;
    document.body.append(ghost);
    st.ghost = ghost;
    st.card.classList.add("placeholder");
    navigator.vibrate?.(15);
    drag(x, y);
  }

  function drag(x, y) {
    st.ghost.style.left = `${x - st.offX}px`;
    st.ghost.style.top = `${y - st.offY}px`;
    const over = document.elementFromPoint(x, y)?.closest?.(".page-card");
    if (over && over !== st.card && over.parentElement === grid) {
      const cards = [...grid.querySelectorAll(".page-card")];
      const from = cards.indexOf(st.card), to = cards.indexOf(over);
      grid.insertBefore(st.card, to > from ? over.nextSibling : over);
    }
    const sc = grid.closest(".content");
    const r = sc.getBoundingClientRect();
    if (y < r.top + 60) sc.scrollTop -= 14;
    else if (y > r.bottom - 120) sc.scrollTop += 14;
  }
}

// ---------- Màn xem trang ----------
const V = { original: false, filters: false, z: { s: 1, x: 0, y: 0 }, swipe: 0 };
const currentPage = () => (S.doc ? S.pages.get(S.doc.pages[S.view]) : null);

function renderViewer() {
  const d = S.doc;
  const p = currentPage();
  if (!d || !p) return;
  const n = d.pages.length;
  $("#vTitle").textContent = `Trang ${S.view + 1} / ${n}`;
  $("#viewer [data-act=prev]").disabled = S.view <= 0;
  $("#viewer [data-act=next]").disabled = S.view >= n - 1;

  const img = $("#vImg");
  let url, kind;
  if (V.original) { url = urlOf(p, "original"); kind = "original"; }
  else {
    for (kind of ["result", "warped", "original"]) {
      url = urlOf(p, kind);
      if (url) break;
    }
  }
  if (url && img.getAttribute("src") !== url) {
    img.style.transition = "none";
    img.src = url;
  }
  img.alt = `Trang ${S.view + 1}`;
  img.classList.toggle("dim", !V.original && busy(p) && kind !== "result");

  const working = busy(p) && !V.original;
  $("#vBusy").hidden = !working;
  $("#vBusyText").textContent = STATE_TEXT[p.state] || "Đang xử lý…";
  $("#vError").hidden = p.state !== "error" || V.original;
  $("#vErrorText").textContent = p.error || "";

  const list = V.original ? [] : notes(p);
  $("#vNotes").innerHTML = list.map((x) => (x.crop
    ? `<button type="button" class="note" data-act="crop">${icon("alert")}${esc(x.text)}</button>`
    : `<span class="note">${icon("alert")}${esc(x.text)}</span>`)).join("");

  $("#viewer .toolbar [data-act=crop]").disabled = !p.corners;
  $("#viewer .toolbar [data-act=rotate]").disabled = !p.corners;
  const fbtn = $("#viewer .toolbar [data-act=filter]");
  fbtn.disabled = !p.warped && !V.filters;
  fbtn.setAttribute("aria-pressed", String(V.filters));
  $("#viewer [data-act=original]").setAttribute("aria-pressed", String(V.original));
  $("#filterPanel").hidden = !V.filters;
  if (V.filters) renderFilters(p);
  applyTransform();
}

function applyTransform() {
  const img = $("#vImg");
  const p = currentPage();
  const spin = (!V.original && p?._spin) || 0;
  let fit = 1;
  if (spin % 180) {
    const st = $("#vStage").getBoundingClientRect();
    const w = img.clientWidth || 1, h = img.clientHeight || 1;
    fit = Math.min(1, (st.width - 32) / h, (st.height - 32) / w);
  }
  const { s, x, y } = V.z;
  img.style.transform = `translate(-50%, -50%) translate(${x + V.swipe}px, ${y}px) scale(${s}) rotate(${spin}deg) scale(${fit})`;
}

function resetZoom() {
  V.z = { s: 1, x: 0, y: 0 };
  V.swipe = 0;
}

function clampPan() {
  const st = $("#vStage").getBoundingClientRect();
  const img = $("#vImg");
  const mx = Math.max(0, (img.clientWidth * V.z.s - st.width) / 2 + 16);
  const my = Math.max(0, (img.clientHeight * V.z.s - st.height) / 2 + 16);
  V.z.x = Math.min(mx, Math.max(-mx, V.z.x));
  V.z.y = Math.min(my, Math.max(-my, V.z.y));
}

/** Phóng to/thu nhỏ quanh điểm (cx, cy) tính từ tâm khung xem. */
function zoomAt(cx, cy, s) {
  s = Math.min(5, Math.max(1, s));
  const k = s / V.z.s;
  V.z.x = cx - (cx - V.z.x) * k;
  V.z.y = cy - (cy - V.z.y) * k;
  V.z.s = s;
  if (s === 1) { V.z.x = 0; V.z.y = 0; }
  clampPan();
  applyTransform();
}

let sliding = false;
function slide(dir) {
  const next = S.view + dir;
  const img = $("#vImg");
  if (sliding) return;
  if (!S.doc || next < 0 || next >= S.doc.pages.length) {
    img.style.transition = "transform .2s ease-out";
    V.swipe = 0;
    applyTransform();
    return;
  }
  sliding = true;
  const w = $("#vStage").clientWidth;
  img.style.transition = "transform .16s ease-in, opacity .16s";
  img.style.opacity = "0";
  V.swipe = -dir * w * 0.6;
  applyTransform();
  setTimeout(() => {
    img.style.transition = "none";
    S.view = next;
    resetZoom();
    V.swipe = dir * w * 0.3;
    renderViewer();
    void img.offsetWidth;
    img.style.transition = "transform .2s ease-out, opacity .2s";
    img.style.opacity = "1";
    V.swipe = 0;
    applyTransform();
    sliding = false;
  }, 160);
}

function setupViewerGestures() {
  const stage = $("#vStage");
  const img = $("#vImg");
  const ptrs = new Map();
  let g = null;
  let lastTap = { t: 0, x: 0, y: 0 };
  const rel = (x, y) => {
    const r = stage.getBoundingClientRect();
    return [x - r.left - r.width / 2, y - r.top - r.height / 2];
  };

  stage.addEventListener("pointerdown", (e) => {
    if (e.target.closest("button")) return;
    stage.setPointerCapture(e.pointerId);
    ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
    img.style.transition = "none";
    if (ptrs.size === 1) {
      g = { type: "pan", x0: e.clientX, y0: e.clientY, zx: V.z.x, zy: V.z.y, moved: false, t: Date.now() };
    } else if (ptrs.size === 2) {
      const [a, b] = [...ptrs.values()];
      const [cx, cy] = rel((a.x + b.x) / 2, (a.y + b.y) / 2);
      g = { type: "pinch", d0: Math.hypot(a.x - b.x, a.y - b.y) || 1, s0: V.z.s, cx, cy, zx: V.z.x, zy: V.z.y };
      V.swipe = 0;
    }
  });
  stage.addEventListener("pointermove", (e) => {
    if (!ptrs.has(e.pointerId) || !g) return;
    ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (g.type === "pinch" && ptrs.size >= 2) {
      const [a, b] = [...ptrs.values()];
      const s = Math.min(5, Math.max(1, g.s0 * Math.hypot(a.x - b.x, a.y - b.y) / g.d0));
      const k = s / g.s0;
      V.z = { s, x: g.cx - (g.cx - g.zx) * k, y: g.cy - (g.cy - g.zy) * k };
      clampPan();
      applyTransform();
    } else if (g.type === "pan") {
      const dx = e.clientX - g.x0, dy = e.clientY - g.y0;
      if (Math.hypot(dx, dy) > 6) g.moved = true;
      if (V.z.s > 1) {
        V.z.x = g.zx + dx;
        V.z.y = g.zy + dy;
        clampPan();
      } else {
        V.swipe = dx;
      }
      applyTransform();
    }
  });
  const up = (e) => {
    if (!ptrs.has(e.pointerId)) return;
    ptrs.delete(e.pointerId);
    if (!g) return;
    if (g.type === "pinch") {
      if (ptrs.size === 0) g = null;
      else {
        const [a] = [...ptrs.values()];
        g = { type: "pan", x0: a.x, y0: a.y, zx: V.z.x, zy: V.z.y, moved: true, t: Date.now() };
      }
      return;
    }
    const dx = e.clientX - g.x0;
    if (V.z.s <= 1 && g.moved) {
      if (Math.abs(dx) > 70) slide(dx < 0 ? 1 : -1);
      else slide(0);
    } else if (!g.moved && e.type === "pointerup") {
      // chạm hai lần: phóng to 2.5 lần tại điểm chạm, hoặc trở về vừa khung
      const now = Date.now();
      if (now - lastTap.t < 320 && Math.hypot(e.clientX - lastTap.x, e.clientY - lastTap.y) < 30) {
        img.style.transition = "transform .2s ease-out";
        const [cx, cy] = rel(e.clientX, e.clientY);
        zoomAt(cx, cy, V.z.s > 1 ? 1 : 2.5);
        lastTap.t = 0;
      } else {
        lastTap = { t: now, x: e.clientX, y: e.clientY };
      }
    }
    g = null;
  };
  stage.addEventListener("pointerup", up);
  stage.addEventListener("pointercancel", up);
  stage.addEventListener("wheel", (e) => {
    e.preventDefault();
    img.style.transition = "none";
    const [cx, cy] = rel(e.clientX, e.clientY);
    zoomAt(cx, cy, V.z.s * Math.exp(-e.deltaY * 0.0015));
  }, { passive: false });
  img.addEventListener("load", applyTransform);
  window.addEventListener("resize", () => { if (top() === "viewer") { clampPan(); applyTransform(); } });
}

// Ảnh xem trước của các bộ lọc: chạy trên bản nhỏ của ảnh đã nắn.
const previews = new Map();       // `${pageId}|${filter}` → {src, url}
const smallWarped = new WeakMap(); // ảnh đã nắn → bản nhỏ

function renderFilters(p) {
  $("#filterStrip").innerHTML = FILTERS.map((f) => {
    const e = previews.get(`${p.id}|${f.id}`);
    const inner = e?.url && e.src === p.warped ? `<img src="${e.url}" alt="">` : `<span class="spinner"></span>`;
    return `<button type="button" class="filter-item" data-filter="${f.id}" aria-pressed="${p.filter === f.id}">
      <span class="fthumb">${inner}</span><span>${f.name}</span></button>`;
  }).join("");
  ensurePreviews(p);
}

async function ensurePreviews(p) {
  const src = p.warped;
  if (!src) return;
  let small = smallWarped.get(src);
  if (!small) {
    try { small = await makeThumb(src, 360, 0.85); } catch { return; }
    smallWarped.set(src, small);
  }
  for (const f of FILTERS) {
    const key = `${p.id}|${f.id}`;
    const old = previews.get(key);
    if (old && old.src === src) continue;
    if (old?.url) URL.revokeObjectURL(old.url);
    const entry = { src, url: null };
    previews.set(key, entry);
    api.enhance(small, f.id).then((blob) => {
      if (previews.get(key) !== entry) return;
      entry.url = URL.createObjectURL(blob);
      if (top() === "viewer" && V.filters && currentPage() === p) {
        const box = $(`#filterStrip [data-filter="${f.id}"] .fthumb`);
        if (box) box.innerHTML = `<img src="${entry.url}" alt="">`;
      }
    }).catch(() => previews.delete(key));
  }
}

function applyFilter(p, filter) {
  pref.filter = filter;
  if (p.filter === filter) return;
  p.filter = filter;
  invalidate(p, "enhance");
}

function rotatePage(p) {
  p.rotation = ((p.rotation ?? 0) + 90) % 360;
  p.rotationManual = true;
  p._spin = (p._spin || 0) + 90;
  const img = $("#vImg");
  img.style.transition = "transform .25s ease-out";
  invalidate(p, "warp");
}

function deletePage(p) {
  const doc = docOf(p);
  if (!doc) return;
  const index = doc.pages.indexOf(p.id);
  p._deleted = true;
  S.pages.delete(p.id);
  doc.pages.splice(index, 1);
  store.deletePage(p.id).catch(storageError);
  saveDoc(doc);
  const undo = async () => {
    p._deleted = false;
    S.pages.set(p.id, p);
    doc.pages.splice(Math.min(index, doc.pages.length), 0, p.id);
    if (!S.docs.includes(doc)) S.docs.unshift(doc);
    await savePage(p);
    await saveDoc(doc);
    if (busy(p)) enqueue(p);
    if (S.doc === doc) renderDoc();
    if (top() === "viewer" && S.doc === doc) { S.view = doc.pages.indexOf(p.id); renderViewer(); }
    renderHome();
  };
  toast(`Đã xoá trang ${index + 1}`, { action: { label: "Hoàn tác", run: undo } });
  if (!doc.pages.length) { back(); return; }
  S.view = Math.min(S.view, doc.pages.length - 1);
  resetZoom();
  renderViewer();
}

function setupViewer() {
  const el = $("#viewer");
  screens.viewer = {
    el,
    enter(i) { S.view = i; V.original = false; V.filters = false; resetZoom(); renderViewer(); },
    resume() { renderViewer(); },
    leave() { V.filters = false; },
  };
  actions(el, {
    back: () => back(),
    prev: () => slide(-1),
    next: () => slide(1),
    original: () => { V.original = !V.original; renderViewer(); },
    retry: () => retry(currentPage()),
    crop: () => { const p = currentPage(); if (p?.corners) open("crop", p); },
    rotate: () => { const p = currentPage(); if (p?.corners) rotatePage(p); },
    filter: () => { V.filters = !V.filters; renderViewer(); },
    "filter-all": () => {
      const p = currentPage();
      let n = 0;
      for (const q of pageList(S.doc)) {
        if (q.filter !== p.filter) { q.filter = p.filter; invalidate(q, "enhance"); n++; }
      }
      const name = FILTERS.find((f) => f.id === p.filter)?.name;
      toast(n ? `Đã áp dụng bộ lọc “${name}” cho ${n} trang khác` : "Mọi trang đã dùng bộ lọc này");
    },
    delete: () => { const p = currentPage(); if (p) deletePage(p); },
  });
  $("#filterStrip").addEventListener("click", (e) => {
    const b = e.target.closest("[data-filter]");
    const p = currentPage();
    if (!b || !p) return;
    applyFilter(p, b.dataset.filter);
    renderViewer();
  });
  setupViewerGestures();
}

// ---------- Màn chỉnh khung ----------
let editor = null;
let cropPage = null;

function updateCropTools() {
  const ok = editor.valid();
  document.querySelectorAll("#crop [data-act=apply]").forEach((b) => { b.disabled = !ok; });
  $("#crop [data-act=auto]").disabled = !cropPage?.autoCorners;
  $("#cropSub").textContent = ok ? "Kéo 4 góc hoặc 4 cạnh tới mép tờ giấy" : "Khung phải là tứ giác lồi";
}

function setupCrop() {
  const el = $("#crop");
  editor = new CropEditor($("#cropStage"));
  editor.onchange = updateCropTools;
  screens.crop = {
    el,
    enter(p) {
      cropPage = p;
      editor.open(urlOf(p, "original"), p.ow, p.oh, p.corners).then(updateCropTools);
    },
    leave() { cropPage = null; },
  };
  actions(el, {
    back: () => back(),
    auto: () => { if (cropPage?.autoCorners) editor.set(cropPage.autoCorners); },
    full: () => editor.set(fullQuad(cropPage.ow, cropPage.oh)),
    apply: async () => {
      const p = cropPage;
      if (!p || !editor.valid()) return;
      const q = editor.corners;
      const same = p.corners && q.every((pt, i) => Math.hypot(pt[0] - p.corners[i][0], pt[1] - p.corners[i][1]) < 0.5);
      await back();
      if (same) return;
      p.corners = q;
      p.manual = true;
      if (!p.rotationManual) p.rotation = null; // khung mới thì nhận lại chiều đọc
      p._spin = 0;
      invalidate(p, "warp");
    },
  });
}

// ---------- Camera ----------
const cam = new Camera($("#camVideo"));
const K = {
  doc: null, fromDoc: false, added: [], loop: 0, busy: false,
  quad: null, shown: null, shotQuad: null, stable: 0, armed: true, lastShot: 0, thumbUrl: null, anim: 0,
};

function startCamera(doc) {
  if (!cameraSupported()) {
    // Không có camera trong trình duyệt (ví dụ trang mở qua http trên điện thoại):
    // mở ứng dụng camera của máy qua ô chọn file.
    pickFiles(async (files) => {
      const target = doc || await createDoc();
      if (!doc) open("doc", target);
      await importFiles(target, files);
      if (!target.pages.length && !doc && S.doc === target) await back();
    }, { camera: true });
    return;
  }
  open("camera", doc);
}

function setHint(text) { $("#camHint").textContent = text; }

function camIdleHint() {
  if (pref.autoShoot && !K.armed) return "Đã chụp. Lật sang trang tiếp theo";
  return K.added.length ? `Đã chụp ${K.added.length} trang` : "Đưa tài liệu vào khung hình";
}

function updateCamUi() {
  const n = K.added.length;
  const done = $("#camera [data-act=done]");
  done.disabled = n === 0;
  $("#camCount").hidden = n === 0;
  $("#camCount").textContent = String(n);
  $("#camThumb").hidden = !K.thumbUrl;
  if (K.thumbUrl) $("#camThumb").src = K.thumbUrl;
  const auto = pref.autoShoot;
  $("#camera [data-act=auto]").setAttribute("aria-pressed", String(auto));
  $("#camera .shutter").classList.toggle("auto", auto);
  const torch = $("#camera [data-act=torch]");
  torch.setAttribute("aria-pressed", String(cam.torchOn));
  torch.querySelector("use").setAttribute("href", cam.torchOn ? "#i-zap" : "#i-zap-off");
}

function showCamError(e) {
  const text = {
    NotAllowedError: "Trình duyệt chưa được cấp quyền dùng camera. Hãy cho phép trong phần cài đặt trang web rồi mở lại.",
    SecurityError: "Trình duyệt chặn camera trên trang này.",
    NotFoundError: "Không tìm thấy camera nào trên thiết bị.",
    NotReadableError: "Camera đang được ứng dụng khác sử dụng.",
    OverconstrainedError: "Camera không hỗ trợ cấu hình được yêu cầu.",
  }[e?.name] || e?.message || "Không mở được camera.";
  $("#camMsgText").textContent = text;
  $("#camMsg").hidden = false;
  $("#camera .shutter").disabled = true;
  setHint("");
}

async function openCameraStream(deviceId) {
  $("#camMsg").hidden = true;
  setHint("Đang mở camera…");
  try {
    await cam.start(deviceId);
  } catch (e) {
    if (top() === "camera") showCamError(e);
    return false;
  }
  if (top() !== "camera") { cam.stop(); return false; }
  const v = cam.video;
  $("#camOverlay").setAttribute("viewBox", `0 0 ${v.videoWidth} ${v.videoHeight}`);
  $("#camera .shutter").disabled = false;
  $("#camera [data-act=torch]").hidden = !cam.canTorch();
  Camera.list().then((list) => { $("#camera [data-act=switch]").hidden = list.length < 2; });
  setQuad(null);
  setHint(camIdleHint());
  updateCamUi();
  return true;
}

function setQuad(q, stable = false) {
  const poly = $("#camQuad");
  poly.classList.toggle("hide", !q);
  poly.classList.toggle("stable", !!q && stable);
  cancelAnimationFrame(K.anim);
  if (!q) { K.shown = null; return; }
  const from = K.shown || q;
  const t0 = performance.now();
  const step = (t) => {
    const a = Math.min(1, (t - t0) / 260);
    const e = 1 - (1 - a) ** 3;
    K.shown = from.map((p, i) => [p[0] + (q[i][0] - p[0]) * e, p[1] + (q[i][1] - p[1]) * e]);
    poly.setAttribute("points", K.shown.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" "));
    if (a < 1) K.anim = requestAnimationFrame(step);
  };
  K.anim = requestAnimationFrame(step);
}

const quadDist = (a, b) => Math.max(...a.map((p, i) => Math.hypot(p[0] - b[i][0], p[1] - b[i][1])));

function onLiveQuad(q) {
  const v = cam.video;
  const diag = Math.hypot(v.videoWidth, v.videoHeight) || 1;
  if (!q) {
    K.quad = null;
    K.stable = 0;
    K.armed = true;
    setQuad(null);
    setHint(camIdleHint());
    return;
  }
  K.stable = K.quad && quadDist(q, K.quad) / diag < 0.025 ? K.stable + 1 : 0;
  if (!K.armed && (!K.shotQuad || quadDist(q, K.shotQuad) / diag > 0.08)) K.armed = true;
  K.quad = q;
  setQuad(q, K.stable >= 1);
  if (!pref.autoShoot) { setHint("Đã thấy tài liệu, bấm để chụp"); return; }
  if (!K.armed) { setHint(camIdleHint()); return; }
  if (K.stable >= 2 && Date.now() - K.lastShot > 1500) shoot(true);
  else setHint("Giữ yên máy…");
}

async function liveLoop(token) {
  while (token === K.loop) {
    if (!cam.active || document.hidden || K.busy) { await sleep(300); continue; }
    const t0 = performance.now();
    try {
      const { blob } = await cam.preview(640);
      const v = cam.video;
      const r = await api.detect(blob, { fast: true });
      if (token !== K.loop) return;
      const k = v.videoWidth / r.width;
      const ok = r.corners && r.status !== "reject";
      onLiveQuad(ok ? r.corners.map(([x, y]) => [x * k, y * k]) : null);
    } catch {
      if (token !== K.loop) return;
      onLiveQuad(null);
      await sleep(1000);
    }
    await sleep(Math.max(0, 250 - (performance.now() - t0)));
  }
}

async function shoot(auto = false) {
  if (K.busy || !cam.active) return;
  K.busy = true;
  const shutter = $("#camera .shutter");
  shutter.disabled = true;
  const flash = $("#camFlash");
  flash.classList.remove("go");
  void flash.offsetWidth;
  flash.classList.add("go");
  try {
    const shot = await cam.capture();
    K.lastShot = Date.now();
    K.stable = 0;
    if (auto) { K.armed = false; K.shotQuad = K.quad; }
    if (!K.doc) K.doc = await createDoc();
    const p = await addPage(K.doc, shot);
    K.added.push(p.id);
    const thumb = await makeThumb(shot.blob, 160, 0.8);
    if (K.thumbUrl) URL.revokeObjectURL(K.thumbUrl);
    K.thumbUrl = URL.createObjectURL(thumb);
    const done = $("#camera [data-act=done]");
    done.classList.remove("pop");
    void done.offsetWidth;
    done.classList.add("pop");
    navigator.vibrate?.(25);
    setHint(camIdleHint());
    updateCamUi();
  } catch (e) {
    toast(`Không chụp được ảnh: ${e.message}`, { error: true });
  } finally {
    K.busy = false;
    shutter.disabled = !cam.active;
  }
}

async function camFinish() {
  const doc = K.doc;
  const fromDoc = K.fromDoc;
  await back();
  if (doc && !fromDoc && doc.pages.length) open("doc", doc);
}

async function camClose() {
  const n = K.added.length;
  if (!n) { back(); return; }
  const discard = await confirmDialog({
    title: `Bỏ ${n} trang vừa chụp?`, message: "Bấm “Xong” nếu muốn giữ lại các trang đã chụp.",
    ok: "Bỏ đi", cancel: "Không", danger: true,
  });
  if (!discard || top() !== "camera") return;
  const doc = K.doc;
  for (const id of K.added) {
    const p = S.pages.get(id);
    if (p) { p._deleted = true; S.pages.delete(id); dropUrls(id); store.deletePage(id).catch(() => {}); }
  }
  if (doc) {
    doc.pages = doc.pages.filter((id) => !K.added.includes(id));
    if (doc.pages.length) await saveDoc(doc);
    else if (!K.fromDoc) await removeDoc(doc);
  }
  K.added = [];
  K.doc = K.fromDoc ? doc : null;
  await back();
}

function setupCamera() {
  const el = $("#camera");
  screens.camera = {
    el,
    async enter(doc) {
      Object.assign(K, {
        doc, fromDoc: !!doc, added: [], busy: false, quad: null, shown: null, shotQuad: null,
        stable: 0, armed: true, lastShot: 0,
      });
      if (K.thumbUrl) URL.revokeObjectURL(K.thumbUrl);
      K.thumbUrl = null;
      updateCamUi();
      const token = ++K.loop;
      if (await openCameraStream(K.deviceId) && token === K.loop) liveLoop(token);
    },
    leave() {
      K.loop++;
      cancelAnimationFrame(K.anim);
      cam.stop();
      setQuad(null);
      $("#camMsg").hidden = true;
      if (K.fromDoc && S.doc) renderDoc();
    },
  };
  actions(el, {
    back: () => camClose(),
    done: () => camFinish(),
    shoot: () => shoot(false),
    auto: () => {
      pref.autoShoot = !pref.autoShoot;
      K.stable = 0;
      K.armed = true;
      updateCamUi();
      setHint(pref.autoShoot ? "Tự chụp khi khung giấy đứng yên" : camIdleHint());
    },
    torch: async () => {
      try { await cam.setTorch(!cam.torchOn); } catch { toast("Không bật được đèn", { error: true }); }
      updateCamUi();
    },
    switch: async () => {
      const list = await Camera.list();
      if (list.length < 2) return;
      const i = list.findIndex((d) => d.deviceId === cam.deviceId);
      K.deviceId = list[(i + 1) % list.length].deviceId;
      const token = ++K.loop;
      if (await openCameraStream(K.deviceId) && token === K.loop) liveLoop(token);
    },
    gallery: () => pickFiles(async (files) => {
      if (!K.doc) K.doc = await createDoc();
      const before = K.doc.pages.length;
      await importFiles(K.doc, files);
      K.added.push(...K.doc.pages.slice(before));
      if (top() === "camera") camFinish();
    }),
    native: () => pickFiles(async (files) => {
      if (!K.doc) K.doc = await createDoc();
      const before = K.doc.pages.length;
      await importFiles(K.doc, files);
      K.added.push(...K.doc.pages.slice(before));
      if (top() === "camera") camFinish();
    }, { camera: true }),
  });
  cam.video.addEventListener("resize", () => {
    const v = cam.video;
    if (v.videoWidth) $("#camOverlay").setAttribute("viewBox", `0 0 ${v.videoWidth} ${v.videoHeight}`);
  });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && top() === "camera" && cam.stream) cam.video.play().catch(() => {});
  });
}

// ---------- Xuất tài liệu ----------
const X = { doc: null, cache: null, building: null };

function exportOptions() {
  return {
    fmt: document.querySelector("input[name=exFmt]:checked").value,
    size: document.querySelector("input[name=exSize]:checked").value,
  };
}

function shareSupported() {
  try {
    return !!navigator.canShare?.({ files: [new File(["x"], "x.pdf", { type: "application/pdf" })] });
  } catch {
    return false;
  }
}

function renderExport() {
  const doc = X.doc;
  if (!doc) return;
  const pages = pageList(doc);
  const ready = pages.filter((p) => p.state === "done" && p.result);
  const pending = pages.filter(busy).length;
  const failed = pages.filter((p) => p.state === "error").length;
  const { fmt } = exportOptions();
  $("#exSub").textContent = `${doc.name} · ${pages.length} trang`;
  $("#exSizeField").hidden = fmt !== "pdf";
  const note = $("#exNote");
  note.hidden = !pending && !failed;
  note.textContent = pending ? `Còn ${pending} trang đang xử lý, đợi một chút…`
    : failed ? `${failed} trang bị lỗi sẽ không có trong file xuất.` : "";
  const dl = $("#export [data-act=download]");
  dl.disabled = !!pending || !ready.length;
  dl.querySelector("span").textContent = fmt === "pdf" ? "Tải PDF" : ready.length > 1 ? "Tải ZIP" : "Tải JPG";
  const share = $("#export [data-act=share]");
  share.hidden = !shareSupported();
  share.disabled = dl.disabled;
  if (!dl.disabled) prepareExport();
}

/** Dựng sẵn file để nút Chia sẻ gọi navigator.share ngay trong lượt bấm (Safari yêu cầu vậy). */
function prepareExport() {
  const doc = X.doc;
  const pages = pageList(doc).filter((p) => p.state === "done" && p.result);
  const { fmt, size } = exportOptions();
  const key = [fmt, size, doc.name, ...pages.map((p) => `${p.id}:${p.result.size}:${p.result.type}`)].join("|");
  if (X.cache?.key === key) return X.cache.file;
  if (X.building?.key === key) return X.building.promise;
  const name = safeName(doc.name);
  const promise = (async () => {
    if (fmt === "pdf") {
      const blob = await buildPdf(pages.map((p) => p.result), { size, title: doc.name });
      return new File([blob], `${name}.pdf`, { type: "application/pdf" });
    }
    if (pages.length === 1) return new File([pages[0].result], `${name}.jpg`, { type: "image/jpeg" });
    const blob = await buildZip(pages.map((p, i) => ({ name: `${name} - ${pad2(i + 1)}.jpg`, blob: p.result })));
    return new File([blob], `${name}.zip`, { type: "application/zip" });
  })();
  X.building = { key, promise };
  promise.then((file) => {
    if (X.building?.key === key) { X.cache = { key, file }; X.building = null; }
  }).catch(() => { if (X.building?.key === key) X.building = null; });
  return promise;
}

function download(file) {
  const url = URL.createObjectURL(file);
  const a = document.createElement("a");
  a.href = url;
  a.download = file.name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

async function doExport(share) {
  const ready = prepareExport();
  try {
    const file = ready instanceof File ? ready : await ready;
    if (share) {
      if (navigator.canShare?.({ files: [file] })) {
        await navigator.share({ files: [file], title: X.doc.name });
      } else {
        download(file);
        toast("Thiết bị không chia sẻ được loại file này, đã tải về thay thế.");
      }
    } else {
      download(file);
      toast(`Đã tải ${file.name}`);
    }
    await back();
  } catch (e) {
    if (e.name === "AbortError") return;
    if (e.name === "NotAllowedError") toast("Bấm “Chia sẻ” thêm lần nữa.");
    else toast(`Không xuất được: ${e.message}`, { error: true });
  }
}

function setupExport() {
  const el = $("#export");
  screens.export = {
    el,
    enter(doc) {
      X.doc = doc;
      X.cache = null;
      renderExport();
      requestAnimationFrame(() => $("#export [data-act=download]").focus());
    },
    leave() { X.doc = null; X.cache = null; X.building = null; },
  };
  actions(el, {
    download: () => doExport(false),
    share: () => doExport(true),
  });
  el.addEventListener("change", renderExport);
  el.addEventListener("pointerdown", (e) => { if (e.target === el) back(); });
}

// ---------- Kéo thả, dán ảnh, phím tắt ----------
function setupGlobal() {
  const zone = $("#dropzone");
  let depth = 0;
  const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
  const target = () => (top() === "home" ? "home" : top() === "doc" ? "doc" : null);
  const take = (files) => {
    const t = target();
    if (!files.length || !t) return;
    if (t === "home") importToNewDoc(files);
    else importFiles(S.doc, files);
  };
  document.addEventListener("dragenter", (e) => {
    if (!hasFiles(e) || !target()) return;
    e.preventDefault();
    depth++;
    zone.hidden = false;
  });
  document.addEventListener("dragover", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = target() ? "copy" : "none";
  });
  document.addEventListener("dragleave", (e) => {
    if (!hasFiles(e)) return;
    depth = Math.max(0, depth - 1);
    if (!depth) zone.hidden = true;
  });
  document.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    zone.hidden = true;
    take([...e.dataTransfer.files]);
  });
  document.addEventListener("paste", (e) => {
    if (e.target.closest?.("input, textarea")) return;
    const files = [...(e.clipboardData?.files || [])].filter(isImageFile);
    if (files.length) { e.preventDefault(); take(files); }
  });
  document.addEventListener("keydown", (e) => {
    if (isDialogOpen() || isMenuOpen() || e.target.closest?.("input, textarea")) return;
    const t = top();
    if (e.key === "Escape" && t !== "home") { e.preventDefault(); if (t === "camera") camClose(); else back(); }
    else if (t === "viewer" && e.key === "ArrowLeft") slide(-1);
    else if (t === "viewer" && e.key === "ArrowRight") slide(1);
    else if (t === "camera" && (e.key === " " || e.key === "Enter") && !e.target.closest("button")) {
      e.preventDefault();
      shoot(false);
    }
  });
}

// ---------- Khởi động ----------
async function init() {
  setupHome();
  setupDoc();
  setupViewer();
  setupCrop();
  setupCamera();
  setupExport();
  setupGlobal();
  history.replaceState({ depth: 1 }, "");

  const persistent = await store.init();
  if (!persistent) toast("Trình duyệt không cho lưu dữ liệu: tài liệu sẽ mất khi đóng trang.", { duration: 6000 });
  let docs = [], pages = [];
  try {
    [docs, pages] = await Promise.all([store.allDocs(), store.allPages()]);
  } catch (e) {
    storageError(e);
  }
  for (const p of pages) S.pages.set(p.id, p);
  const known = new Set();
  for (const d of docs) {
    d.pages = d.pages.filter((id) => S.pages.get(id)?.docId === d.id);
    d.pages.forEach((id) => known.add(id));
    if (!d.pages.length) store.deleteDoc(d.id).catch(() => {});
  }
  for (const p of pages) {
    if (!known.has(p.id)) { S.pages.delete(p.id); store.deletePage(p.id).catch(() => {}); }
  }
  S.docs = docs.filter((d) => d.pages.length).sort((a, b) => b.updated - a.updated);
  renderHome();
  // Trang đang xử lý dở lần trước thì xử lý tiếp.
  for (const p of S.pages.values()) {
    if (busy(p) || (p.state === "done" && !p.result)) { p.state = "queued"; enqueue(p); }
  }
  navigator.storage?.persist?.().catch(() => {});
}

init();
