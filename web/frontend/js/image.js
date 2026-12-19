// Xử lý ảnh phía trình duyệt: đọc, thu nhỏ, tạo ảnh thu nhỏ.

// Cạnh dài tối đa của ảnh gửi lên máy chủ: đủ cho trang A4 khoảng 270 dpi mà file vẫn nhỏ.
export const MAX_SIDE = 3200;

export function toBlob(canvas, type = "image/jpeg", quality = 0.92) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("Không mã hoá được ảnh."))), type, quality);
  });
}

/** Giải mã một Blob ảnh thành <img> (trình duyệt tự xoay theo EXIF). */
export function loadImage(blob) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.decoding = "async";
    img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("Không đọc được ảnh.")); };
    img.src = url;
  });
}

function drawScaled(src, srcW, srcH, maxSide) {
  const s = Math.min(1, maxSide / Math.max(srcW, srcH));
  const w = Math.max(1, Math.round(srcW * s));
  const h = Math.max(1, Math.round(srcH * s));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, 0, 0, w, h);
  return canvas;
}

/**
 * Chuẩn hoá ảnh đầu vào: áp chiều xoay EXIF, thu về cạnh dài MAX_SIDE, mã hoá JPEG.
 * Nhờ vậy toạ độ góc ở trình duyệt và ở máy chủ luôn khớp nhau.
 */
export async function normalizeImage(blob, maxSide = MAX_SIDE) {
  const img = await loadImage(blob);
  const canvas = drawScaled(img, img.naturalWidth, img.naturalHeight, maxSide);
  return { blob: await toBlob(canvas, "image/jpeg", 0.92), width: canvas.width, height: canvas.height };
}

export async function makeThumb(blob, maxSide = 480, quality = 0.82) {
  const img = await loadImage(blob);
  return toBlob(drawScaled(img, img.naturalWidth, img.naturalHeight, maxSide), "image/jpeg", quality);
}

/** Chụp khung hình hiện tại của <video> thành canvas, cạnh dài tối đa maxSide. */
export function grabFrame(video, maxSide) {
  return drawScaled(video, video.videoWidth, video.videoHeight, maxSide);
}

export const fullQuad = (w, h) => [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]];

export function isImageFile(f) {
  return f.type.startsWith("image/") || /\.(jpe?g|png|webp|gif|bmp|heic|heif|avif)$/i.test(f.name);
}
