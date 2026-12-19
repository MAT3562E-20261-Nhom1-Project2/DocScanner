// Trình chỉnh khung cắt: kéo 4 góc, hoặc kéo một cạnh theo phương vuông góc với nó.
// Khi đang kéo, kính lúp phóng to vùng quanh điểm đang chỉnh để đặt góc cho chính xác.

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const LOUPE = 132;

export class CropEditor {
  constructor(stage) {
    this.stage = stage;
    this.img = stage.querySelector("img");
    this.svg = stage.querySelector("svg");
    this.loupe = stage.querySelector(".loupe");
    this.q = null;
    this.w = 1;
    this.h = 1;
    this.s = 1;
    this.ox = 0;
    this.oy = 0;
    this.drag = null;
    this.onchange = null;
    new ResizeObserver(() => this.layout()).observe(stage);
    this.svg.addEventListener("pointerdown", (e) => this.down(e));
    this.svg.addEventListener("pointermove", (e) => this.move(e));
    this.svg.addEventListener("pointerup", (e) => this.up(e));
    this.svg.addEventListener("pointercancel", (e) => this.up(e));
  }

  async open(url, w, h, corners) {
    this.w = w;
    this.h = h;
    this.q = null;
    this.svg.innerHTML = "";
    this.img.src = url;
    try { await this.img.decode(); } catch { /* vẫn hiện được khi ảnh tải xong */ }
    this.set(corners);
    this.layout();
  }

  set(corners) {
    this.q = corners.map(([x, y]) => [clamp(x, 0, this.w - 1), clamp(y, 0, this.h - 1)]);
    this.draw();
    this.onchange?.();
  }

  get corners() {
    return this.q.map(([x, y]) => [Math.round(x * 10) / 10, Math.round(y * 10) / 10]);
  }

  /** Tứ giác lồi, đủ lớn thì mới nắn được. */
  valid() {
    const q = this.q;
    if (!q) return false;
    let sign = 0;
    let area = 0;
    for (let i = 0; i < 4; i++) {
      const a = q[i], b = q[(i + 1) % 4], c = q[(i + 2) % 4];
      const cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
      if (Math.abs(cross) < 1e-6) return false;
      if (sign && Math.sign(cross) !== sign) return false;
      sign = Math.sign(cross);
      area += a[0] * b[1] - b[0] * a[1];
    }
    return Math.abs(area) / 2 > 0.002 * this.w * this.h;
  }

  layout() {
    const r = this.stage.getBoundingClientRect();
    if (!r.width || !r.height || !this.q) return;
    const pad = 28;
    this.s = Math.max(0.01, Math.min((r.width - 2 * pad) / this.w, (r.height - 2 * pad) / this.h));
    const dw = this.w * this.s, dh = this.h * this.s;
    this.ox = (r.width - dw) / 2;
    this.oy = (r.height - dh) / 2;
    this.sw = r.width;
    Object.assign(this.img.style, {
      left: `${this.ox}px`, top: `${this.oy}px`, width: `${dw}px`, height: `${dh}px`,
    });
    this.svg.setAttribute("viewBox", `0 0 ${r.width} ${r.height}`);
    this.draw();
  }

  scr([x, y]) { return [this.ox + x * this.s, this.oy + y * this.s]; }

  draw() {
    if (!this.q) return;
    const P = this.q.map((p) => this.scr(p));
    const dw = this.w * this.s, dh = this.h * this.s;
    const quad = `M${P.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join("L")}Z`;
    const act = (k) => (this.drag && this.drag.key === k ? " active" : "");
    let out = `<path class="shade" d="M${this.ox},${this.oy}h${dw}v${dh}h${-dw}Z ${quad}"/>`;
    out += `<path class="quad" d="${quad}"/>`;
    for (let i = 0; i < 4; i++) {
      const a = P[i], b = P[(i + 1) % 4];
      if (Math.hypot(b[0] - a[0], b[1] - a[1]) < 90) continue; // cạnh quá ngắn: chỉ kéo góc
      const ang = (Math.atan2(b[1] - a[1], b[0] - a[0]) * 180) / Math.PI;
      out += `<g class="handle edge${act(`e${i}`)}" data-h="e${i}" transform="translate(${((a[0] + b[0]) / 2).toFixed(1)} ${((a[1] + b[1]) / 2).toFixed(1)}) rotate(${ang.toFixed(1)})">`
        + `<rect class="hit" x="-28" y="-22" width="56" height="44"/><rect class="dot" x="-14" y="-4.5" width="28" height="9" rx="4.5"/></g>`;
    }
    P.forEach((p, i) => {
      out += `<g class="handle corner${act(`c${i}`)}" data-h="c${i}" transform="translate(${p[0].toFixed(1)} ${p[1].toFixed(1)})">`
        + `<circle class="hit" r="26"/><circle class="dot" r="${this.drag?.key === `c${i}` ? 7 : 10}"/></g>`;
    });
    this.svg.innerHTML = out;
    this.svg.classList.toggle("invalid", !this.valid());
  }

  down(e) {
    const h = e.target.closest?.("[data-h]");
    if (!h || this.drag) return;
    e.preventDefault();
    this.svg.setPointerCapture(e.pointerId);
    const key = h.dataset.h;
    const i = Number(key[1]);
    const q0 = this.q.map((p) => [...p]);
    let normal = null;
    if (key[0] === "e") {
      const a = q0[i], b = q0[(i + 1) % 4];
      const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      normal = [-(b[1] - a[1]) / len, (b[0] - a[0]) / len];
    }
    this.drag = { id: e.pointerId, key, kind: key[0], i, x0: e.clientX, y0: e.clientY, q0, normal };
    this.draw();
    this.drawLoupe();
  }

  move(e) {
    const d = this.drag;
    if (!d || e.pointerId !== d.id) return;
    let dx = (e.clientX - d.x0) / this.s;
    let dy = (e.clientY - d.y0) / this.s;
    const idx = d.kind === "c" ? [d.i] : [d.i, (d.i + 1) % 4];
    if (d.normal) {
      const t = dx * d.normal[0] + dy * d.normal[1];
      dx = t * d.normal[0];
      dy = t * d.normal[1];
    }
    const q = d.q0.map((p) => [...p]);
    for (const k of idx) {
      q[k] = [clamp(d.q0[k][0] + dx, 0, this.w - 1), clamp(d.q0[k][1] + dy, 0, this.h - 1)];
    }
    this.q = q;
    this.draw();
    this.drawLoupe();
    this.onchange?.();
  }

  up(e) {
    if (!this.drag || e.pointerId !== this.drag.id) return;
    this.drag = null;
    this.loupe.hidden = true;
    this.draw();
  }

  drawLoupe() {
    const d = this.drag;
    if (!d || !this.img.naturalWidth) return;
    const q = this.q;
    const pt = d.kind === "c" ? q[d.i]
      : [(q[d.i][0] + q[(d.i + 1) % 4][0]) / 2, (q[d.i][1] + q[(d.i + 1) % 4][1]) / 2];
    const c = this.loupe;
    const dpr = window.devicePixelRatio || 1;
    if (c.width !== Math.round(LOUPE * dpr)) {
      c.width = c.height = Math.round(LOUPE * dpr);
      c.style.width = c.style.height = `${LOUPE}px`;
    }
    // Kính lúp nằm ở góc trên phía đối diện với điểm đang kéo để ngón tay không che.
    c.className = `loupe ${this.scr(pt)[0] > this.sw / 2 ? "left" : "right"}`;
    c.hidden = false;
    const ctx = c.getContext("2d");
    const Z = Math.min(4, 3 * this.s); // điểm ảnh màn hình trên một điểm ảnh gốc
    const half = LOUPE / 2 / Z;
    const kx = this.img.naturalWidth / this.w, ky = this.img.naturalHeight / this.h;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, LOUPE, LOUPE);
    ctx.imageSmoothingEnabled = true;
    const sx = pt[0] - half, sy = pt[1] - half;
    // Phần cửa sổ nằm ngoài ảnh cắt bỏ trước khi vẽ để mọi trình duyệt vẽ giống nhau.
    const x0 = Math.max(0, sx), y0 = Math.max(0, sy);
    const x1 = Math.min(this.w, sx + 2 * half), y1 = Math.min(this.h, sy + 2 * half);
    if (x1 > x0 && y1 > y0) {
      ctx.drawImage(this.img, x0 * kx, y0 * ky, (x1 - x0) * kx, (y1 - y0) * ky,
        (x0 - sx) * Z, (y0 - sy) * Z, (x1 - x0) * Z, (y1 - y0) * Z);
    }
    const L = (p) => [(p[0] - sx) * Z, (p[1] - sy) * Z];
    ctx.beginPath();
    q.map(L).forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
    ctx.closePath();
    ctx.lineWidth = 4;
    ctx.strokeStyle = "rgba(0,0,0,.6)";
    ctx.stroke();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#fff";
    ctx.stroke();
    const m = LOUPE / 2;
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(0,0,0,.6)";
    ctx.beginPath();
    ctx.moveTo(m - 10, m); ctx.lineTo(m + 10, m); ctx.moveTo(m, m - 10); ctx.lineTo(m, m + 10);
    ctx.stroke();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "#fff";
    ctx.stroke();
  }
}
