// Gọi các API của backend (web/backend/app.py).

async function post(url, fields, signal) {
  const body = new FormData();
  for (const [k, v] of Object.entries(fields)) {
    if (v === undefined || v === null) continue;
    if (v instanceof Blob) body.append(k, v, "image.jpg");
    else body.append(k, typeof v === "object" ? JSON.stringify(v) : String(v));
  }
  let res;
  try {
    res = await fetch(url, { method: "POST", body, signal });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new Error("Không kết nối được máy chủ xử lý ảnh.");
  }
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    const err = new Error(data.error || `Lỗi máy chủ (${res.status}).`);
    err.status = res.status;
    throw err;
  }
  return res;
}

/** Dò tờ giấy: {width, height, corners | null, status, reasons, p_doc}. */
export async function detect(blob, { fast = false, signal } = {}) {
  const res = await post("/api/detect", { file: blob, fast: fast ? 1 : undefined }, signal);
  return res.json();
}

/** Nắn phẳng theo 4 góc; rotate là "auto" hoặc 0/90/180/270. Trả {blob, info}. */
export async function warp(blob, corners, rotate = "auto") {
  const res = await post("/api/warp", { file: blob, corners, rotate });
  const raw = res.headers.get("X-Scan-Info");
  const info = raw ? JSON.parse(decodeURIComponent(raw)) : {};
  return { blob: await res.blob(), info };
}

/** Làm sạch ảnh đã nắn theo bộ lọc. */
export async function enhance(blob, method) {
  const res = await post("/api/enhance", { file: blob, method });
  return res.blob();
}
