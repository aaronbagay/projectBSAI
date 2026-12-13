(() => {
    "use strict";
  
    const DB_NAME = "bible-study-pwa";
    const DB_VERSION = 1;
    const STORE_NOTES = "study_notes";
  
    // -------------------------------------------------------------------------
    // Service Worker & Network Status
    // -------------------------------------------------------------------------
    if ("serviceWorker" in navigator) {
      window.addEventListener("load", () => {
        navigator.serviceWorker.register("/static/sw.js").catch((err) => {
          console.warn("Service worker registration failed:", err);
        });
      });
    }
  
    function updateNetworkBadge() {
      const badge = document.getElementById("network-status");
      if (!badge) return;
      if (navigator.onLine) {
        badge.textContent = "Online";
        badge.classList.remove("status-offline");
        badge.classList.add("status-online");
      } else {
        badge.textContent = "Offline (Notes Available)";
        badge.classList.remove("status-online");
        badge.classList.add("status-offline");
      }
    }
  
    window.addEventListener("online", updateNetworkBadge);
    window.addEventListener("offline", updateNetworkBadge);
  
    document.body.addEventListener("htmx:sendError", (evt) => {
      const target = evt.detail && evt.detail.target;
      if (target) {
        target.innerHTML =
          '<div class="alert alert-error" role="alert">' +
          "<strong>Offline or unreachable:</strong> Thematic search requires a connection to the server, " +
          "but your saved study notes below remain available offline." +
          "</div>";
      }
    });
  
    // -------------------------------------------------------------------------
    // IndexedDB Study Notes
    // -------------------------------------------------------------------------
    function openNotesDb() {
      return new Promise((resolve, reject) => {
        const req = indexedDB.open(DB_NAME, DB_VERSION);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(STORE_NOTES)) {
            db.createObjectStore(STORE_NOTES, { keyPath: "verseId" });
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      });
    }
  
    async function getAllNotes() {
      const db = await openNotesDb();
      return new Promise((resolve, reject) => {
        const tx = db.transaction(STORE_NOTES, "readonly");
        const req = tx.objectStore(STORE_NOTES).getAll();
        req.onsuccess = () => resolve(req.result || []);
        req.onerror = () => reject(req.error);
      });
    }
  
    async function saveNote(entry) {
      const db = await openNotesDb();
      return new Promise((resolve, reject) => {
        const tx = db.transaction(STORE_NOTES, "readwrite");
        tx.objectStore(STORE_NOTES).put(entry);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    }
  
    async function deleteNote(verseId) {
      const db = await openNotesDb();
      return new Promise((resolve, reject) => {
        const tx = db.transaction(STORE_NOTES, "readwrite");
        tx.objectStore(STORE_NOTES).delete(verseId);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    }
  
    function escapeHtml(str) {
      const div = document.createElement("div");
      div.textContent = str;
      return div.innerHTML;
    }
  
    async function renderSavedNotes() {
      const container = document.getElementById("saved-notes-list");
      if (!container) return;
  
      try {
        const notes = await getAllNotes();
        notes.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  
        if (!notes.length) {
          container.innerHTML =
            '<p class="empty-note">Your bookmarked passages and study notes will appear here.</p>';
          return;
        }
  
        container.innerHTML = notes
          .map(
            (n) => `
            <article class="note-item">
              <div class="xref-item-top">
                <span class="xref-ref">${escapeHtml(n.reference)}</span>
                <button
                  type="button"
                  class="btn btn-ghost btn-sm"
                  data-delete-note="${escapeHtml(n.verseId)}"
                >
                  Remove
                </button>
              </div>
              <p class="xref-quote">“${escapeHtml(n.text)}”</p>
              ${n.note ? `<p class="note-comment">Note: ${escapeHtml(n.note)}</p>` : ""}
            </article>
          `
          )
          .join("");
      } catch (err) {
        console.error("Failed to read IndexedDB notes:", err);
      }
    }
  
    // Event delegation works across HTMX partial swaps automatically
    document.addEventListener("click", async (evt) => {
      const saveBtn = evt.target.closest("[data-save-verse]");
      if (saveBtn) {
        const verseId = saveBtn.dataset.verseId;
        const reference = saveBtn.dataset.reference || verseId;
        const text = saveBtn.dataset.text || "";
        const note = window.prompt(`Optional study note for ${reference}:`, "") ?? "";
  
        await saveNote({
          verseId,
          reference,
          text,
          note: note.trim(),
          updatedAt: Date.now(),
        });
        await renderSavedNotes();
        return;
      }
  
      const delBtn = evt.target.closest("[data-delete-note]");
      if (delBtn) {
        const verseId = delBtn.dataset.deleteNote;
        if (verseId) {
          await deleteNote(verseId);
          await renderSavedNotes();
        }
      }
    });
  
    document.addEventListener("DOMContentLoaded", () => {
      updateNetworkBadge();
      renderSavedNotes();
    });
  })();