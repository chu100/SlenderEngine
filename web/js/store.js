// web/js/store.js - IndexedDB persistence ("slender" v2) with separate "blobs" store for images.
// Chats store lightweight image references { hash, name, type } instead of multi-MB base64 strings,
// so periodic persistence during streaming never serializes image payloads.
import { hashText } from "./utils.js";

export function createStore({ onProblem = () => {} } = {}) {
  let db = null;
  let told = false;
  const mem = { chats: new Map(), projects: new Map(), blobs: new Map() };
  const BLOB_CACHE_MAX = 50;
  const blobCache = new Map(); // hash -> dataUrl in-memory LRU cache (capped at 50 entries)

  function setBlobCache(hash, dataUrl) {
    if (!hash || !dataUrl) return;
    if (blobCache.has(hash)) blobCache.delete(hash);
    blobCache.set(hash, dataUrl);
    while (blobCache.size > BLOB_CACHE_MAX) {
      const oldest = blobCache.keys().next().value;
      blobCache.delete(oldest);
    }
  }

  const problem = (k) => {
    if (!told) {
      told = true;
      onProblem(k);
    }
  };

  function open() {
    return new Promise((resolve) => {
      let r;
      try {
        r = indexedDB.open("slender", 2);
      } catch (_) {
        resolve(null);
        return;
      }
      r.onupgradeneeded = () => {
        const d = r.result;
        if (!d.objectStoreNames.contains("chats")) d.createObjectStore("chats", { keyPath: "id" });
        if (!d.objectStoreNames.contains("projects")) d.createObjectStore("projects", { keyPath: "id" });
        if (!d.objectStoreNames.contains("blobs")) d.createObjectStore("blobs", { keyPath: "hash" });
      };
      r.onsuccess = () => resolve(r.result);
      r.onerror = () => resolve(null);
      r.onblocked = () => resolve(null);
    });
  }

  async function start() {
    db = await open();
    if (!db) problem("memory");
    return !!db;
  }

  function all(storeName) {
    if (!db) return Promise.resolve([...mem[storeName].values()]);
    return new Promise((resolve) => {
      try {
        const req = db.transaction(storeName, "readonly").objectStore(storeName).getAll();
        req.onsuccess = () => resolve(req.result || []);
        req.onerror = () => resolve([]);
      } catch (_) {
        resolve([]);
      }
    });
  }

  function getOne(storeName, key) {
    if (!db) return Promise.resolve(mem[storeName].get(key) || null);
    return new Promise((resolve) => {
      try {
        const req = db.transaction(storeName, "readonly").objectStore(storeName).get(key);
        req.onsuccess = () => resolve(req.result || null);
        req.onerror = () => resolve(null);
      } catch (_) {
        resolve(null);
      }
    });
  }

  function write(storeName, fn) {
    if (!db) return Promise.resolve(true);
    return new Promise((resolve) => {
      let tx;
      try {
        tx = db.transaction(storeName, "readwrite");
        fn(tx.objectStore(storeName));
      } catch (_) {
        problem("failed");
        resolve(false);
        return;
      }
      tx.oncomplete = () => resolve(true);
      tx.onerror = tx.onabort = () => {
        problem("failed");
        resolve(false);
      };
    });
  }

  // Store an image dataUrl in the separate "blobs" object store keyed by content hash.
  async function putBlob(dataUrl, type = "") {
    const hash = await hashText(dataUrl);
    setBlobCache(hash, dataUrl);
    const rec = { hash, dataUrl, type: type || "", size: dataUrl.length, created: Date.now() };
    mem.blobs.set(hash, rec);
    await write("blobs", (s) => s.put(rec));
    return hash;
  }

  async function getBlob(hash) {
    if (!hash) return null;
    if (blobCache.has(hash)) {
      const val = blobCache.get(hash);
      blobCache.delete(hash);
      blobCache.set(hash, val);
      return val;
    }
    const rec = await getOne("blobs", hash);
    if (rec && rec.dataUrl) {
      setBlobCache(hash, rec.dataUrl);
      return rec.dataUrl;
    }
    return null;
  }

  function getCachedBlob(hash) {
    if (!hash || !blobCache.has(hash)) return null;
    const val = blobCache.get(hash);
    blobCache.delete(hash);
    blobCache.set(hash, val);
    return val;
  }

  // Strip transient data URLs from image references so chat serialization stays lightweight.
  function sanitizeChatForStorage(c) {
    const out = {
      id: c.id,
      title: c.title,
      projectId: c.projectId || null,
      pinned: !!c.pinned,
      created: c.created,
      updated: c.updated,
      messages: (c.messages || []).map((m) => {
        if (m.role === "user") {
          const copy = { role: "user", text: m.text || "", time: m.time || Date.now() };
          if (m.images && m.images.length) {
            copy.images = m.images.map((img) => ({
              hash: img.hash || null,
              name: img.name || "image",
              type: img.type || "",
              // Only keep inline url if legacy record wasn't hashed yet
              ...(img.hash ? {} : img.url ? { url: img.url } : {}),
            }));
          }
          if (m.files && m.files.length) {
            copy.files = m.files.map((f) => ({ name: f.name, text: f.text }));
          }
          return copy;
        }
        const copy = {
          role: "assistant",
          text: m.text || "",
          reasoning: m.reasoning || "",
          time: m.time || Date.now(),
        };
        if (m.thinkSecs != null) copy.thinkSecs = m.thinkSecs;
        if (m.thinkOpen != null) copy.thinkOpen = m.thinkOpen;
        if (m.meta) copy.meta = m.meta;
        if (m.error) copy.error = m.error;
        if (m.stopped) copy.stopped = true;
        if (m.tools && m.tools.length) copy.tools = JSON.parse(JSON.stringify(m.tools));
        return copy;
      }),
    };
    if (c.summary) out.summary = { ...c.summary };
    if (c.ctx) out.ctx = { ...c.ctx };
    if (c.lastTokS != null) out.lastTokS = c.lastTokS;
    return out;
  }

  // Migrate any legacy inline base64 images inside an imported or v1 chat into the blobs store.
  async function migrateChatImages(c) {
    let changed = false;
    for (const m of c.messages || []) {
      if (m.role !== "user" || !Array.isArray(m.images)) continue;
      for (const img of m.images) {
        if (img.url && !img.hash) {
          img.hash = await putBlob(img.url, img.type || "");
          delete img.url;
          changed = true;
        }
      }
    }
    if (changed) await putChat(c);
    return changed;
  }

  async function resolveImageUrl(img) {
    if (!img) return null;
    if (img.url) return img.url;
    if (img.hash) return await getBlob(img.hash);
    return null;
  }

  function putChat(c) {
    const clean = sanitizeChatForStorage(c);
    mem.chats.set(clean.id, clean);
    return write("chats", (s) => s.put(clean));
  }

  function putProject(p) {
    const clean = { id: p.id, name: p.name, instructions: p.instructions || "", created: p.created || Date.now() };
    mem.projects.set(clean.id, clean);
    return write("projects", (s) => s.put(clean));
  }

  return {
    start,
    chats: () => all("chats"),
    projects: () => all("projects"),
    putChat,
    deleteChat: (id) => {
      mem.chats.delete(id);
      return write("chats", (s) => s.delete(id));
    },
    clearChats: () => {
      mem.chats.clear();
      mem.blobs.clear();
      blobCache.clear();
      return Promise.all([
        write("chats", (s) => s.clear()),
        write("blobs", (s) => s.clear()),
      ]);
    },
    putProject,
    deleteProject: (id) => {
      mem.projects.delete(id);
      return write("projects", (s) => s.delete(id));
    },
    putBlob,
    getBlob,
    getCachedBlob,
    resolveImageUrl,
    migrateChatImages,
  };
}
