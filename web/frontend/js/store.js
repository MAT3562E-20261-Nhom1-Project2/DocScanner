// Lưu tài liệu và các trang trong IndexedDB của trình duyệt, để mở lại trang web vẫn còn.
// Trình duyệt không cho dùng IndexedDB (một số chế độ ẩn danh) thì giữ trong bộ nhớ.
//
// doc:  {id, name, created, updated, pages: [pageId, ...]}
// page: {id, docId, original (Blob), ow, oh, corners, autoCorners, detect, rotation, filter,
//        warped (Blob), warpReasons, result (Blob), thumb (Blob), state, error}

const DB_NAME = "docscanner";
const VERSION = 1;
let dbPromise = null;
let memory = null;

function openDb() {
  if (!dbPromise) {
    dbPromise = new Promise((resolve, reject) => {
      if (!("indexedDB" in window)) { reject(new Error("no indexedDB")); return; }
      const req = indexedDB.open(DB_NAME, VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        db.createObjectStore("docs", { keyPath: "id" });
        db.createObjectStore("pages", { keyPath: "id" }).createIndex("docId", "docId");
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }
  return dbPromise;
}

const wait = (req) => new Promise((resolve, reject) => {
  req.onsuccess = () => resolve(req.result);
  req.onerror = () => reject(req.error);
});

const committed = (tx) => new Promise((resolve, reject) => {
  tx.oncomplete = () => resolve();
  tx.onerror = () => reject(tx.error);
  tx.onabort = () => reject(tx.error || new Error("Giao dịch bị huỷ"));
});

/** Mở cơ sở dữ liệu; trả về false nếu phải dùng bộ nhớ tạm. */
export async function init() {
  try {
    await openDb();
    return true;
  } catch {
    memory = { docs: new Map(), pages: new Map() };
    return false;
  }
}

// Bỏ các trường chỉ dùng khi đang chạy (bắt đầu bằng "_") trước khi lưu.
const plain = (o) => Object.fromEntries(Object.entries(o).filter(([k]) => !k.startsWith("_")));

export async function allDocs() {
  if (memory) return [...memory.docs.values()];
  const db = await openDb();
  return wait(db.transaction("docs").objectStore("docs").getAll());
}

export async function putDoc(doc) {
  if (memory) { memory.docs.set(doc.id, plain(doc)); return; }
  const db = await openDb();
  const tx = db.transaction("docs", "readwrite");
  tx.objectStore("docs").put(plain(doc));
  return committed(tx);
}

export async function deleteDoc(id) {
  if (memory) {
    memory.docs.delete(id);
    for (const [k, p] of memory.pages) if (p.docId === id) memory.pages.delete(k);
    return;
  }
  const db = await openDb();
  const tx = db.transaction(["docs", "pages"], "readwrite");
  tx.objectStore("docs").delete(id);
  const idx = tx.objectStore("pages").index("docId");
  const keys = await wait(idx.getAllKeys(id));
  for (const k of keys) tx.objectStore("pages").delete(k);
  return committed(tx);
}

export async function pagesOf(docId) {
  if (memory) return [...memory.pages.values()].filter((p) => p.docId === docId);
  const db = await openDb();
  return wait(db.transaction("pages").objectStore("pages").index("docId").getAll(docId));
}

export async function allPages() {
  if (memory) return [...memory.pages.values()];
  const db = await openDb();
  return wait(db.transaction("pages").objectStore("pages").getAll());
}

export async function putPage(page) {
  if (memory) { memory.pages.set(page.id, plain(page)); return; }
  const db = await openDb();
  const tx = db.transaction("pages", "readwrite");
  tx.objectStore("pages").put(plain(page));
  return committed(tx);
}

export async function deletePage(id) {
  if (memory) { memory.pages.delete(id); return; }
  const db = await openDb();
  const tx = db.transaction("pages", "readwrite");
  tx.objectStore("pages").delete(id);
  return committed(tx);
}
