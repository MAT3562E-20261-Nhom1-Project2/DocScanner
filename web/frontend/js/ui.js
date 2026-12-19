// Các thành phần giao diện dùng chung: icon, thông báo, hộp thoại, menu.

export const $ = (sel, root = document) => root.querySelector(sel);

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export const icon = (name, cls = "") => `<svg class="i ${cls}"><use href="#i-${name}"/></svg>`;

export function html(str) {
  const t = document.createElement("template");
  t.innerHTML = str.trim();
  return t.content.firstElementChild;
}

// ---------- Thông báo ngắn ----------
export function toast(message, { error = false, action = null, duration = 3200 } = {}) {
  const box = $("#toasts");
  const el = html(`<div class="toast${error ? " err" : ""}" role="status"><span>${esc(message)}</span></div>`);
  let timer;
  const close = () => { clearTimeout(timer); el.remove(); };
  if (action) {
    const b = html(`<button type="button">${esc(action.label)}</button>`);
    b.addEventListener("click", () => { close(); action.run(); });
    el.append(b);
  }
  box.append(el);
  while (box.children.length > 3) box.firstElementChild.remove();
  timer = setTimeout(close, action ? Math.max(duration, 5000) : duration);
  return close;
}

// ---------- Hộp thoại ----------
let closeOpenDialog = null;

export function closeOverlays() {
  closeOpenDialog?.(null);
  closeMenu();
}

function dialog(build) {
  closeOverlays();
  return new Promise((resolve) => {
    const back = html(`<div class="dialog-backdrop"><div class="dialog" role="alertdialog" aria-modal="true"></div></div>`);
    const box = back.firstElementChild;
    const prevFocus = document.activeElement;
    const done = (value) => {
      if (!back.isConnected) return;
      back.remove();
      document.removeEventListener("keydown", onKey, true);
      closeOpenDialog = null;
      prevFocus?.focus?.();
      resolve(value);
    };
    const onKey = (e) => {
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); done(null); }
    };
    build(box, done);
    back.addEventListener("pointerdown", (e) => { if (e.target === back) done(null); });
    document.addEventListener("keydown", onKey, true);
    document.body.append(back);
    closeOpenDialog = done;
    (box.querySelector("input") || box.querySelector(".btn-primary, .btn-danger"))?.focus();
  });
}

export function confirmDialog({ title, message = "", ok = "Đồng ý", cancel = "Huỷ", danger = false }) {
  return dialog((box, done) => {
    box.innerHTML = `<h3>${esc(title)}</h3>${message ? `<p>${esc(message)}</p>` : ""}
      <div class="dialog-actions">
        <button type="button" class="btn btn-ghost" data-v="0">${esc(cancel)}</button>
        <button type="button" class="btn ${danger ? "btn-danger" : "btn-primary"}" data-v="1">${esc(ok)}</button>
      </div>`;
    box.addEventListener("click", (e) => {
      const b = e.target.closest("[data-v]");
      if (b) done(b.dataset.v === "1");
    });
  }).then((v) => v === true);
}

export function promptDialog({ title, value = "", ok = "Lưu", placeholder = "" }) {
  return dialog((box, done) => {
    box.innerHTML = `<h3>${esc(title)}</h3>
      <form><input type="text" maxlength="120" value="${esc(value)}" placeholder="${esc(placeholder)}" autocomplete="off">
      <div class="dialog-actions">
        <button type="button" class="btn btn-ghost" data-v="0">Huỷ</button>
        <button type="submit" class="btn btn-primary">${esc(ok)}</button>
      </div></form>`;
    const input = box.querySelector("input");
    box.querySelector("form").addEventListener("submit", (e) => {
      e.preventDefault();
      done(input.value.trim() || null);
    });
    box.querySelector("[data-v]").addEventListener("click", () => done(null));
    requestAnimationFrame(() => input.select());
  });
}

// ---------- Menu thả xuống ----------
let openMenu = null;

export function closeMenu() {
  if (!openMenu) return;
  openMenu.el.remove();
  document.removeEventListener("pointerdown", openMenu.outside, true);
  document.removeEventListener("keydown", openMenu.key, true);
  openMenu = null;
}

/** items: [{label, icon, danger, run}] */
export function showMenu(anchor, items) {
  closeMenu();
  const el = html(`<div class="menu" role="menu"></div>`);
  for (const it of items) {
    const b = html(`<button type="button" role="menuitem" class="${it.danger ? "danger" : ""}">${icon(it.icon)}<span>${esc(it.label)}</span></button>`);
    b.addEventListener("click", () => { closeMenu(); it.run(); });
    el.append(b);
  }
  document.body.append(el);
  const r = anchor.getBoundingClientRect();
  const w = el.offsetWidth, h = el.offsetHeight;
  let left = Math.min(r.right - w, window.innerWidth - w - 8);
  left = Math.max(8, left);
  let top = r.bottom + 6;
  if (top + h > window.innerHeight - 8) top = Math.max(8, r.top - h - 6);
  el.style.left = `${left}px`;
  el.style.top = `${top}px`;
  const outside = (e) => { if (!el.contains(e.target) && !anchor.contains(e.target)) closeMenu(); };
  const key = (e) => { if (e.key === "Escape") { e.stopPropagation(); closeMenu(); anchor.focus(); } };
  document.addEventListener("pointerdown", outside, true);
  document.addEventListener("keydown", key, true);
  openMenu = { el, outside, key };
  el.querySelector("button")?.focus();
}

export function isMenuOpen() { return !!openMenu; }
export function isDialogOpen() { return !!closeOpenDialog; }
