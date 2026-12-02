import React, { useState, useEffect, useRef } from "react";

import EventViewer from "../components/EventViewer";
import { formatBytes } from "../utils/format";
import { useWebSocketEvent } from "../hooks/useWebSocket";
import { useEventSelection } from "../hooks/useEventSelection";
import { getSnapshotUrl } from "../config";

function PaginationBar({ page, totalPages, totalItems, setPage, limit, setLimit }) {
  const [jumpInput, setJumpInput] = useState("");

  const handleJump = (e) => {
    e.preventDefault();
    const p = parseInt(jumpInput, 10);
    if (!isNaN(p) && p >= 1 && p <= totalPages) {
      setPage(p);
      setJumpInput("");
    }
  };

  return (
    <div style={{
      display: "flex",
      alignItems: "center",
      justifyContent: "space-between",
      flexWrap: "wrap",
      gap: "var(--space-md)",
      padding: "var(--space-sm) 0",
    }}>
      <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)" }}>
        <span style={{ fontSize: "var(--font-sm)", color: "var(--text-muted)" }}>Per page:</span>
        <select
          className="form-select"
          style={{ width: 140, padding: "4px 8px" }}
          value={limit}
          onChange={(e) => {
            setLimit(Number(e.target.value));
            setPage(1);
          }}
        >
          <option value={24}>24 images (Fast)</option>
          <option value={40}>40 images</option>
          <option value={48}>48 images</option>
          <option value={100}>100 images</option>
          <option value={12}>12 images</option>
        </select>
        <span style={{ fontSize: "var(--font-sm)", color: "var(--text-muted)" }}>
          ({totalItems?.toLocaleString() || 0} total on Pi)
        </span>
      </div>

      {totalPages > 1 && (
        <div style={{ display: "flex", alignItems: "center", gap: "var(--space-xs)" }}>
          <button className="btn btn-ghost btn-sm" disabled={page <= 1} onClick={() => setPage(1)} title="First Page">
            « First
          </button>
          <button className="btn btn-ghost btn-sm" disabled={page <= 1} onClick={() => setPage((p) => p - 1)} title="Previous Page">
            ‹ Prev
          </button>

          <span style={{ fontSize: "var(--font-sm)", padding: "0 var(--space-sm)", fontWeight: 600, color: "var(--text-primary)" }}>
            Page {page} of {totalPages}
          </span>

          <button className="btn btn-ghost btn-sm" disabled={page >= totalPages} onClick={() => setPage((p) => p + 1)} title="Next Page">
            Next ›
          </button>
          <button className="btn btn-ghost btn-sm" disabled={page >= totalPages} onClick={() => setPage(totalPages)} title="Last Page">
            Last »
          </button>

          <form onSubmit={handleJump} style={{ display: "inline-flex", alignItems: "center", gap: 4, marginLeft: "var(--space-sm)" }}>
            <input
              type="number"
              min={1}
              max={totalPages}
              placeholder="Page #"
              value={jumpInput}
              onChange={(e) => setJumpInput(e.target.value)}
              className="form-input"
              style={{ width: 70, padding: "3px 6px", fontSize: "var(--font-xs)", textAlign: "center" }}
            />
            <button type="submit" className="btn btn-sm" style={{ padding: "3px 8px", fontSize: "var(--font-xs)" }}>
              Go
            </button>
          </form>
        </div>
      )}
    </div>
  );
}

// Module-level cache for instant tab navigation (stale-while-revalidate)
let snapshotsCache = {
  data: null,
  cameras: null,
  models: null,
};

async function fetchStorage(force = false) {
  try {
    const res = await fetch(`/api/v1/system/storage${force ? "?refresh=true" : ""}`);
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export default function Snapshots() {
  const selection = useEventSelection();
  const [snapshots, setSnapshots] = useState(() => snapshotsCache.data || { total: 0, items: [] });
  const [storage, setStorage] = useState(null);
  const [loading, setLoading] = useState(() => !snapshotsCache.data);
  const [cameras, setCameras] = useState(() => snapshotsCache.cameras || []);
  const [models, setModels] = useState(() => snapshotsCache.models || []);
  const [page, setPage] = useState(1);
  const [limit, setLimit] = useState(40);
  const [camera, setCamera] = useState("");
  const [modelId, setModelId] = useState("");
  const [className, setClassName] = useState("");
  const [groupFragments, setGroupFragments] = useState(true);
  const [lightbox, setLightbox] = useState(null);
  const loadRef = useRef(null);
  const pendingLightboxRef = useRef(null);
  const liveFilterRef = useRef({ page: 1, camera: "", modelId: "", className: "" });

  useEffect(() => {
    liveFilterRef.current = { page, camera, modelId, className };
  }, [page, camera, modelId, className]);

  useEffect(() => {
    let cancelled = false;
    const load = () => fetchStorage().then(data => {
      if (!cancelled && data) setStorage(data);
    });
    load();
    const timer = setInterval(load, 60000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (!snapshotsCache.cameras) {
      fetch("/api/v1/cameras").then(r => r.json()).then(d => {
        if (Array.isArray(d)) { setCameras(d); snapshotsCache.cameras = d; }
      }).catch(() => {});
    }
    if (!snapshotsCache.models) {
      fetch("/api/v1/models").then(r => r.json()).then(d => {
        if (Array.isArray(d)) { setModels(d); snapshotsCache.models = d; }
      }).catch(() => {});
    }
  }, []);

  useEffect(() => {
    let url = `/api/v1/snapshots?limit=${limit}&offset=${(page - 1) * limit}`;
    if (camera) url += `&camera_id=${camera}`;
    if (modelId) url += `&model_id=${modelId}`;
    if (className) url += `&class_name=${className}`;
    if (groupFragments) url += "&group_fragments=true&group_incidents=false";

    const controller = new AbortController();
    // Only show full loading spinner if we don't have cached data
    if (!snapshotsCache.data || snapshotsCache.data.items?.length === 0) {
      setLoading(true);
    }
    const load = () => fetch(url, {signal:controller.signal})
      .then(r => r.json())
      .then(data => {
        if (data && Array.isArray(data.items)) {
          setSnapshots(data);
          snapshotsCache.data = data;
          const pending = pendingLightboxRef.current;
          if (pending && data.items.length) {
            pendingLightboxRef.current = null;
            const itemToSelect = pending === 'last' ? data.items[data.items.length - 1] : data.items[0];
            setLightbox(itemToSelect.event_id);
          }
        }
        setLoading(false);
      })
      .catch((err) => {
        if (err.name !== 'AbortError') setLoading(false);
      });
    loadRef.current = load;
    load();
    const timer = setInterval(load, 20000);

    return () => {
      controller.abort();
      loadRef.current = null;
      clearInterval(timer);
    };
  }, [page, limit, camera, modelId, className, groupFragments]);

  useWebSocketEvent((data) => {
    if (!data) return;
    if (data.action === 'purge_completed' || data.type === 'purge_completed') {
      const empty = { total: 0, items: [] };
      setSnapshots(empty);
      snapshotsCache.data = empty;
    } else if (data.action === 'delete_event' && data.event_id) {
      setSnapshots(prev => {
        const next = {
          ...prev,
          total: Math.max(0, (prev?.total || 1) - 1),
          items: (prev?.items || []).filter(s => s.event_id !== data.event_id)
        };
        snapshotsCache.data = next;
        return next;
      });
    } else if (data.state === 'CONFIRMED' && data.snapshot_path) {
      const f = liveFilterRef.current;
      if (f.page === 1 && !f.camera && !f.modelId && !f.className) {
        loadRef.current?.();
      }
    }
  });

  const totalPages = Math.ceil(snapshots.total / limit);
  const visibleIds = snapshots.items.map(event => event.event_id);
  const selectedCount = visibleIds.filter(id => selection.selected.includes(id)).length;

  const handleDeleteSnapshot = async (eventOrId) => {
    const eventId = typeof eventOrId === 'string' ? eventOrId : eventOrId?.event_id;
    if (!eventId) return;
    if (!window.confirm("Delete this snapshot, its video clip, and the event from Pi? This frees both files.")) return;
    try {
      const res = await fetch(`/api/v1/events/${eventId}`, { method: 'DELETE' });
      if (res.ok) {
        fetchStorage(true).then(data => { if (data) setStorage(data); });
        setSnapshots(prev => {
          const next = {
            ...prev,
            total: Math.max(0, prev.total - 1),
            items: prev.items.filter(s => s.event_id !== eventId)
          };
          snapshotsCache.data = next;
          return next;
        });
        if (lightbox === eventId) {
          const curIdx = snapshots.items.findIndex(s => s.event_id === eventId);
          if (curIdx >= 0 && snapshots.items.length > 1) {
            const nextItem = snapshots.items[curIdx + 1] || snapshots.items[curIdx - 1];
            setLightbox(nextItem ? nextItem.event_id : null);
          } else {
            setLightbox(null);
          }
        }
      } else {
        alert("Failed to delete snapshot");
      }
    } catch (err) {
      console.error(err);
      alert("Error deleting snapshot");
    }
  };

  // Dynamic set of unique classes present in the current snapshot results
  const uniqueClasses = Array.from(new Set(snapshots.items.map(s => s.class_name).filter(Boolean)));

  return (
    <div>
      {/* Filters and Header Stats */}
      <div style={{ display: "flex", alignItems: "center", gap: "6px", marginBottom: "8px", flexWrap: "wrap" }}>
        <select className="form-select" style={{ width: 140, fontSize: "11px", padding: "2px 6px" }} value={camera} onChange={e => { setCamera(e.target.value); setPage(1); }}>
          <option value="">All Cameras</option>
          {cameras.map(c => <option key={c.id} value={c.id}>{c.name} ({c.id})</option>)}
        </select>
        <select className="form-select" style={{ width: 150, fontSize: "11px", padding: "2px 6px" }} value={modelId} onChange={e => { setModelId(e.target.value); setPage(1); }}>
          <option value="">All Models</option>
          {models.map(m => <option key={m.id} value={m.id}>{m.icon} {m.name}</option>)}
        </select>
        <select className="form-select" style={{ width: 130, fontSize: "11px", padding: "2px 6px" }} value={className} onChange={e => { setClassName(e.target.value); setPage(1); }}>
          <option value="">All Classes</option>
          {uniqueClasses.map(c => <option key={c} value={c}>{c}</option>)}
          {!uniqueClasses.includes("person") && <option value="person">Person</option>}
          {!uniqueClasses.includes("gun") && <option value="gun">Gun</option>}
          {!uniqueClasses.includes("customer_female") && <option value="customer_female">Customer Female</option>}
          {!uniqueClasses.includes("staff_male") && <option value="staff_male">Staff Male</option>}
        </select>
        <label title="Hide closely spaced related snapshots from a single-person track on the same camera">
          <input type="checkbox" checked={groupFragments} onChange={e => {
            setGroupFragments(e.target.checked);
            setPage(1);
          }} /> Group related snapshots
        </label>
        <div style={{ flex: 1 }} />
        <span className="chip chip--blue" style={{ fontSize: "10px", padding: "2px 6px" }} title="Actual disk space used by JPEG snapshots">
          📸 {formatBytes(storage?.snapshots?.bytes)} · {(storage?.snapshots?.count ?? snapshots.total ?? 0).toLocaleString()}
        </span>
        <span className="chip chip--green" style={{ fontSize: "10px", padding: "2px 6px" }} title="Actual disk space used by MP4 event clips">
          🎬 {formatBytes(storage?.clips?.bytes)} · {(storage?.clips?.count ?? 0).toLocaleString()}
        </span>
        <span className="chip chip--purple" style={{ fontSize: "10px", padding: "2px 6px" }} title="Snapshots + videos on disk">
          📦 {formatBytes(storage?.media?.bytes)}
        </span>
        <span className="chip" style={{ fontSize: "10px", padding: "2px 6px", background: "rgba(100,116,139,0.15)", color: "var(--text-secondary)" }} title="Actual SD card usage reported by the Pi filesystem">
          💽 {storage ? `${storage.disk.used_gb}/${storage.disk.total_gb}GB (${storage.disk.free_gb}GB free)` : "reading..."}
        </span>
      </div>

      {/* Top Pagination Bar */}
      <PaginationBar
        page={page}
        totalPages={totalPages}
        totalItems={snapshots.total}
        setPage={setPage}
        limit={limit}
        setLimit={setLimit}
      />

      <div className="workspace-toolbar">
        <label><span><input type="checkbox" checked={visibleIds.length > 0 && selectedCount === visibleIds.length}
          disabled={!visibleIds.length || selection.deleting} onChange={e => selection.toggle(visibleIds, e.target.checked)} /> Select this page</span></label>
        <button type="button" className="btn btn-danger btn-sm" disabled={!selectedCount || selection.deleting}
          onClick={() => selection.deleteVisible(visibleIds, deleted => {
            if (deleted.includes(lightbox)) setLightbox(null);
            loadRef.current?.();
            fetchStorage(true).then(data => { if (data) setStorage(data); });
          })}>Delete selected ({selectedCount})</button>
      </div>
      {/* Grid */}
      <div className="snapshot-gallery-grid" style={{
        display: "grid",
        gap: "8px",
      }}>
        {snapshots.items.map((event) => {
          const imgUrl = getSnapshotUrl(event.snapshot_path);
          return (
            <div
              key={event.event_id}
              className="glass-card"
              style={{ overflow: "hidden", cursor: "pointer", animation: "fade-in 0.4s ease both" }}
              onClick={() => setLightbox(event.event_id)}
              title="Click to view details and expand image"
            >
              <label className="snapshot-selection" onClick={e => e.stopPropagation()}>
                <input type="checkbox" aria-label={`Select snapshot ${event.event_id}`} checked={selection.selected.includes(event.event_id)}
                  disabled={selection.deleting} onChange={e => selection.toggle([event.event_id], e.target.checked)} />
              </label>
              <div style={{ position: "relative", paddingTop: "75%", background: "#000", overflow: "hidden" }}>
                <img
                  src={imgUrl}
                  alt={event.class_name}
                  loading="lazy"
                  style={{
                    position: "absolute",
                    inset: 0,
                    width: "100%",
                    height: "100%",
                    objectFit: "cover",
                    transition: "transform var(--transition-base)",
                  }}
                  onMouseEnter={e => e.target.style.transform = "scale(1.05)"}
                  onMouseLeave={e => e.target.style.transform = "scale(1)"}
                />
                <button
                  type="button"
                  className="btn-card-delete"
                  onClick={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    handleDeleteSnapshot(event);
                  }}
                  title="Delete snapshot and event from Pi"
                  style={{
                    position: 'absolute',
                    top: 6,
                    left: 6,
                    zIndex: 30,
                    pointerEvents: 'auto',
                    background: 'rgba(239, 68, 68, 0.9)',
                    color: '#fff',
                    border: '1px solid rgba(255, 255, 255, 0.3)',
                    borderRadius: '3px',
                    padding: '2px 5px',
                    fontSize: '11px',
                    cursor: 'pointer',
                    backdropFilter: 'blur(4px)',
                    boxShadow: '0 2px 6px rgba(0,0,0,0.5)',
                    transition: 'all 0.2s',
                  }}
                  onMouseEnter={e => e.currentTarget.style.background = 'rgba(220, 38, 38, 1)'}
                  onMouseLeave={e => e.currentTarget.style.background = 'rgba(239, 68, 68, 0.9)'}
                >
                  🗑️
                </button>
                <div
                  className="snapshot-hover-overlay"
                  style={{
                    position: "absolute",
                    inset: 0,
                    background: "rgba(7, 11, 21, 0.45)",
                    opacity: 0,
                    pointerEvents: "none",
                    transition: "opacity 0.2s",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    color: "#fff",
                    fontSize: "var(--font-sm)",
                    fontWeight: 600,
                    gap: 6,
                    backdropFilter: "blur(2px)",
                  }}
                >
                  🔍 View Details & Expand
                </div>
                <div style={{
                  position: "absolute", top: 6, right: 6, display: "flex", gap: "3px", zIndex: 2,
                }}>
                  <span className={`chip chip--${event.object_type === "person" ? "blue" : "yellow"}`} style={{ fontSize: "9px", padding: "1px 4px" }}>
                    {(event.class_name || "—").toUpperCase()}
                  </span>
                  {event.model_id && (
                    <span className="chip chip--purple" style={{ fontSize: "9px", padding: "1px 4px" }}>
                      {event.model_id}
                    </span>
                  )}
                </div>
              </div>

              <div style={{ padding: "6px 8px" }}>
                <div style={{ fontSize: "11px", fontWeight: 600, color: "var(--text-primary)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                  {new Date(event.start_time * 1000).toLocaleString([], { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit' })}
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 2 }}>
                  <span style={{ fontSize: "10px", color: "var(--accent-cyan)", fontWeight: 600 }}>
                    {event.camera_id}
                  </span>
                  {event.duration > 0 && (
                    <span style={{ fontSize: "9.5px", color: "var(--text-muted)" }}>
                      {event.duration.toFixed(1)}s
                    </span>
                  )}
                </div>
                <div style={{ display: "flex", gap: 3, marginTop: 4, flexWrap: "wrap" }}>
                  <span className="chip chip--blue" style={{ fontSize: "8.5px", padding: "1px 4px" }} title="Size of this JPEG snapshot">
                    📸 {formatBytes(event.snapshot_bytes)}
                  </span>
                  <span className={`chip ${event.has_clip ? "chip--green" : ""}`} style={{ fontSize: "8.5px", padding: "1px 4px", ...(event.has_clip ? {} : { background: "rgba(100,116,139,0.15)", color: "var(--text-muted)" }) }} title={event.has_clip ? "Size of this MP4 event clip" : "No video clip recorded for this event"}>
                    🎬 {event.has_clip ? formatBytes(event.clip_bytes) : "none"}
                  </span>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {loading ? (
        <div style={{ textAlign: "center", padding: "var(--space-3xl)", color: "var(--text-muted)" }}>
          <span className="spinner" style={{ width: 28, height: 28, marginBottom: "var(--space-md)" }} />
          <div style={{ fontSize: "var(--font-md)" }}>Loading snapshots from Pi...</div>
        </div>
      ) : snapshots.items.length === 0 ? (
        <div style={{ textAlign: "center", padding: "var(--space-3xl)", color: "var(--text-muted)" }}>
          <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" style={{ opacity: 0.3, marginBottom: "var(--space-lg)" }}>
            <rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/>
          </svg>
          <div style={{ fontSize: "var(--font-md)" }}>No snapshots found</div>
        </div>
      ) : null}

      {/* Bottom Pagination Bar */}
      <PaginationBar
        page={page}
        totalPages={totalPages}
        totalItems={snapshots.total}
        setPage={setPage}
        limit={limit}
        setLimit={setLimit}
      />

      {lightbox && (
        <EventViewer
          events={snapshots.items}
          selectedId={lightbox}
          onSelect={setLightbox}
          onClose={() => setLightbox(null)}
          page={page}
          totalPages={totalPages}
          totalItems={snapshots.total}
          onPageChange={(newPage, targetItem = 'first') => {
            if (newPage < 1 || newPage > totalPages) return;
            pendingLightboxRef.current = targetItem;
            setPage(newPage);
          }}
          limit={limit}
          onDelete={handleDeleteSnapshot}
        />
      )}
    </div>
  );
}
