// Ghi file PDF nhiều trang và file ZIP ngay trên trình duyệt, không cần thư viện ngoài.
// PDF nhúng thẳng dữ liệu JPEG (bộ lọc DCTDecode), nên ảnh không bị nén lại lần nữa.

const enc = new TextEncoder();

/** Kích thước và số kênh màu của ảnh JPEG, đọc từ marker SOF. */
export function jpegInfo(bytes) {
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) throw new Error("Không phải ảnh JPEG.");
  let i = 2;
  while (i + 9 < bytes.length) {
    if (bytes[i] !== 0xff) { i++; continue; }
    const m = bytes[i + 1];
    if (m === 0xff) { i++; continue; }
    if (m === 0x01 || (m >= 0xd0 && m <= 0xd8)) { i += 2; continue; }
    const len = (bytes[i + 2] << 8) | bytes[i + 3];
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) {
      return {
        height: (bytes[i + 5] << 8) | bytes[i + 6],
        width: (bytes[i + 7] << 8) | bytes[i + 8],
        components: bytes[i + 9],
      };
    }
    i += 2 + len;
  }
  throw new Error("Không đọc được kích thước ảnh JPEG.");
}

// Khổ trang theo point (1/72 inch).
const PAGE_SIZES = { a4: [595.28, 841.89], letter: [612, 792] };
const AUTO_LONG = 841.89; // "Theo ảnh": cạnh dài bằng cạnh dài A4, giữ tỉ lệ ảnh

function pageSize(w, h, size) {
  if (size in PAGE_SIZES) {
    const [a, b] = PAGE_SIZES[size];
    return w > h ? [b, a] : [a, b];
  }
  const s = AUTO_LONG / Math.max(w, h);
  return [w * s, h * s];
}

const num = (x) => (Math.round(x * 100) / 100).toString();

function pdfString(text) {
  let hex = "FEFF";
  for (let i = 0; i < text.length; i++) hex += text.charCodeAt(i).toString(16).padStart(4, "0");
  return `<${hex}>`;
}

function pdfDate(d) {
  const p = (n) => String(n).padStart(2, "0");
  return `D:${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

/** blobs: các ảnh JPEG theo thứ tự trang; size: "auto" | "a4" | "letter". */
export async function buildPdf(blobs, { size = "auto", title = "" } = {}) {
  const images = [];
  for (const b of blobs) {
    const bytes = new Uint8Array(await b.arrayBuffer());
    images.push({ bytes, ...jpegInfo(bytes) });
  }
  const chunks = [];
  const offsets = [];
  let offset = 0;
  const push = (data) => {
    const b = typeof data === "string" ? enc.encode(data) : data;
    chunks.push(b);
    offset += b.length;
  };
  const obj = (n, body) => { offsets[n] = offset; push(`${n} 0 obj\n${body}\nendobj\n`); };

  // 1: Catalog, 2: Pages, 3: Info; trang i dùng 3 đối tượng: Page, nội dung, ảnh.
  const pageObj = (i) => 4 + 3 * i;
  push("%PDF-1.4\n%\u00e2\u00e3\u00cf\u00d3\n");
  obj(1, "<< /Type /Catalog /Pages 2 0 R >>");
  obj(2, `<< /Type /Pages /Kids [${images.map((_, i) => `${pageObj(i)} 0 R`).join(" ")}] /Count ${images.length} >>`);
  obj(3, `<< /Producer (DocScanner) /Title ${pdfString(title)} /CreationDate (${pdfDate(new Date())}) >>`);
  images.forEach((im, i) => {
    const [pw, ph] = pageSize(im.width, im.height, size);
    const s = Math.min(pw / im.width, ph / im.height);
    const dw = im.width * s, dh = im.height * s;
    const x = (pw - dw) / 2, y = (ph - dh) / 2;
    const p = pageObj(i);
    obj(p, `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${num(pw)} ${num(ph)}] `
      + `/Resources << /XObject << /Im0 ${p + 2} 0 R >> /ProcSet [/PDF /ImageB /ImageC] >> /Contents ${p + 1} 0 R >>`);
    const content = `q ${num(dw)} 0 0 ${num(dh)} ${num(x)} ${num(y)} cm /Im0 Do Q`;
    obj(p + 1, `<< /Length ${content.length} >>\nstream\n${content}\nendstream`);
    const cs = im.components === 1 ? "/DeviceGray" : im.components === 4 ? "/DeviceCMYK" : "/DeviceRGB";
    offsets[p + 2] = offset;
    push(`${p + 2} 0 obj\n<< /Type /XObject /Subtype /Image /Width ${im.width} /Height ${im.height} `
      + `/ColorSpace ${cs} /BitsPerComponent 8 /Filter /DCTDecode /Length ${im.bytes.length} >>\nstream\n`);
    push(im.bytes);
    push("\nendstream\nendobj\n");
  });
  const count = pageObj(images.length);
  const xref = offset;
  let table = `xref\n0 ${count}\n0000000000 65535 f \n`;
  for (let n = 1; n < count; n++) table += `${String(offsets[n]).padStart(10, "0")} 00000 n \n`;
  push(table);
  push(`trailer\n<< /Size ${count} /Root 1 0 R /Info 3 0 R >>\nstartxref\n${xref}\n%%EOF\n`);
  return new Blob(chunks, { type: "application/pdf" });
}

// ---------- ZIP (lưu nguyên, không nén: ảnh JPEG vốn đã nén) ----------
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** files: [{name, blob}] */
export async function buildZip(files) {
  const now = new Date();
  const time = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1);
  const date = ((now.getFullYear() - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
  const parts = [];
  const central = [];
  let offset = 0;
  for (const f of files) {
    const data = new Uint8Array(await f.blob.arrayBuffer());
    const name = enc.encode(f.name);
    const crc = crc32(data);
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true);
    local.setUint16(4, 20, true);
    local.setUint16(6, 0x0800, true); // tên file UTF-8
    local.setUint16(10, time, true);
    local.setUint16(12, date, true);
    local.setUint32(14, crc, true);
    local.setUint32(18, data.length, true);
    local.setUint32(22, data.length, true);
    local.setUint16(26, name.length, true);
    parts.push(local.buffer, name, data);

    const cd = new DataView(new ArrayBuffer(46));
    cd.setUint32(0, 0x02014b50, true);
    cd.setUint16(4, 20, true);
    cd.setUint16(6, 20, true);
    cd.setUint16(8, 0x0800, true);
    cd.setUint16(12, time, true);
    cd.setUint16(14, date, true);
    cd.setUint32(16, crc, true);
    cd.setUint32(20, data.length, true);
    cd.setUint32(24, data.length, true);
    cd.setUint16(28, name.length, true);
    cd.setUint32(42, offset, true);
    central.push(cd.buffer, name);
    offset += 30 + name.length + data.length;
  }
  const size = central.reduce((s, p) => s + p.byteLength, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, files.length, true);
  end.setUint16(10, files.length, true);
  end.setUint32(12, size, true);
  end.setUint32(16, offset, true);
  return new Blob([...parts, ...central, end.buffer], { type: "application/zip" });
}
