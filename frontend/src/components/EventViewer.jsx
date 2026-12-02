import { useEffect, useState } from "react";
import { getSnapshotUrl, getMediaUrl } from "../config";

import { eventModelIds, modelObservations, eventPpeState } from "../utils/eventModels";

export function ModelValues({ event, modelId }) {
  let rawValues = modelObservations(event, modelId);
  if (modelId === 'weapon') {
    rawValues = rawValues.filter(d => ['gun', 'stick', 'knife', 'weapon', 'scissors'].includes(d.class_name?.toLowerCase()));
  }
  const status = event.model_status?.[modelId];

  // Deduplicate by class_name, retaining the highest-confidence detection per class
  const deduped = [];
  const seenClasses = new Set();
  const sortedValues = [...rawValues].sort((a, b) => (b.confidence || 0) - (a.confidence || 0));
  for (const d of sortedValues) {
    const key = (d.class_name || "").toLowerCase().trim();
    if (key && !seenClasses.has(key)) {
      seenClasses.add(key);
      deduped.push(d);
    }
  }

  // Conflict resolution for complementary PPE & safety gear (Helmet vs No Helmet, etc.)
  const conflictPairs = [
    ["helmet", "no helmet"],
    ["safety vest", "no safety vest"],
    ["gloves", "no gloves"],
    ["shoes", "no shoes"],
    ["mask", "no-mask"],
    ["mask", "no mask"],
  ];
  const keysToRemove = new Set();
  const mapByClass = {};
  for (const d of deduped) {
    mapByClass[(d.class_name || "").toLowerCase().trim()] = d;
  }
  for (const [pos, neg] of conflictPairs) {
    if (mapByClass[pos] && mapByClass[neg]) {
      const posConf = mapByClass[pos].confidence || 0;
      const negConf = mapByClass[neg].confidence || 0;
      if (posConf >= negConf) {
        keysToRemove.add(neg);
      } else {
        keysToRemove.add(pos);
      }
    }
  }
  const cleanValues = deduped.filter(d => !keysToRemove.has((d.class_name || "").toLowerCase().trim()));

  if (cleanValues.length) {
    return (
      <div style={{ display: "inline-flex", flexDirection: "column", alignItems: "flex-start", gap: 3 }}>
        {cleanValues.map((d, i) => {
          let chipClass = "chip chip--blue";
          let prefix = "";
          let labelText = d.class_name;
          if (modelId === "weapon") {
            chipClass = "chip chip--red";
            prefix = "⚠️ ";
          } else if (modelId === "pet" || modelId === "animal" || modelId === "animal_detection") {
            chipClass = "chip chip--green";
            prefix = "🐾 ";
          } else if (["ppe", "mask", "helmet"].includes(modelId)) {
            const isNeg = d.class_name.toLowerCase().startsWith("no-") || 
                          d.class_name.toLowerCase().startsWith("no_") || 
                          d.class_name.toLowerCase().startsWith("no ");
            chipClass = !isNeg ? "chip chip--green" : "chip chip--yellow";
            prefix = !isNeg ? "✓ " : "⚠️ ";
          } else if (modelId === "gender" || modelId === "age_gender_retail") {
            const cnLower = String(d.class_name || "").toLowerCase();
            const isFem = cnLower.includes("female") || cnLower.startsWith("f_");
            const isSide = cnLower.includes("side");
            const isFace = cnLower.includes("face");
            chipClass = isFem ? "chip chip--purple" : "chip chip--blue";
            prefix = isFem ? "👩 " : "👨 ";
            labelText = isFem ? "Estimated female" : "Estimated male";
            if (isSide) {
              labelText += " (side)";
            } else if (isFace && !cnLower.includes("male")) {
              labelText += " (face)";
            }
            if (d.estimated_age) {
              labelText += ` ${d.estimated_age}y`;
            }
          } else if (modelId === "emotion_detection") {
            chipClass = "chip chip--purple";
            prefix = "🎭 ";
          } else if (modelId === "color_classifier") {
            chipClass = "chip chip--cyan";
            prefix = "🎨 ";
            if (event.attributes?.clothing_color) {
              labelText = event.attributes.clothing_color;
            }
          } else if (modelId === "face_detection") {
            chipClass = "chip chip--blue";
            prefix = "👤 ";
          }

          return (
            <div key={i} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
              <span className={chipClass} style={{ fontSize: "11px", padding: "1px 6px" }}>
                {prefix}{labelText?.replaceAll("_", " ")}
              </span>
              {Number.isFinite(d.confidence) && (
                <strong style={{ fontSize: "var(--font-xs)", color: "var(--text-primary)" }}>{Math.round(d.confidence * 100)}%</strong>
              )}
              {d.threshold != null && <small style={{ color: 'var(--text-muted)', fontSize: "10px" }}>/ min {Math.round(d.threshold * 100)}%</small>}
            </div>
          );
        })}
      </div>
    );
  }

  const selected = event.active_model_ids?.includes(modelId);
  let label = event.active_model_ids?.length && !selected ? "Not selected for event" : "Run not recorded";
  if (modelId === "door_state" && event.object_type !== "door") label = "Transition events only";
  else if (status?.state === "error") label = "Inference failed";
  else if (status?.state === "unavailable") label = "Model unavailable";
  else if (status?.cascade === "skipped_no_person") label = "No person crop to analyze";
  else if (status?.cascade === "skipped_static_scene") label = "No motion to analyze";
  else if (status?.cascade?.startsWith("skipped") || status?.state === "skipped") label = "Skipped";
  else if (status?.state === "pending") label = "Analysis pending";
  else if (status?.state === "sampled") label = "Frame not analyzed";
  else if (status?.state === "stale") label = "Result expired";
  else if (status?.state === "not_analyzed") label = "Not analyzed";
  else if (status?.state === "event_only") label = "Event analysis only";
  else if (status?.state === "ok") label = modelId === "age_estimation"
    ? status.note || "No age estimate from this image" : "No detection";
  return <span className="model-result-empty" title={status?.error || status?.cascade}>{label}</span>;

}

export default function EventViewer({
  events,
  selectedId,
  onSelect,
  onClose,
  page = 1,
  totalPages = 1,
  totalItems = 0,
  onPageChange = null,
  limit = 100,
  onDelete = null,
  modelCatalog = null,
}) {
  const index = events.findIndex(e => e.event_id === selectedId);
  const baseEvent = events[index];
  const [incident, setIncident] = useState(null);
  const [sightingId, setSightingId] = useState(null);
  const sightings = incident?.baseId === baseEvent?.event_id ? incident?.sightings || [] : [];
  const event = sightings.find(item => item.event_id === sightingId) || baseEvent;

  useEffect(() => {
    if (!baseEvent?.event_id) return undefined;
    const id = baseEvent.event_id;
    const controller = new AbortController();
    fetch(`/api/v1/events/${encodeURIComponent(id)}/incident`, { signal: controller.signal })
      .then(response => response.ok ? response.json() : null)
      .then(data => {
        if (data && !controller.signal.aborted) {
          setIncident({ baseId: id, sightings: data.sightings });
          setSightingId(null);
        }
      }).catch(() => {});
    return () => controller.abort();
  }, [baseEvent?.event_id]);
  const [catalog, setCatalog] = useState([]);
  useEffect(() => {
    if (modelCatalog?.length) return;
    const controller = new AbortController();
    fetch("/api/v1/models", { signal: controller.signal }).then(response => response.ok ? response.json() : [])
      .then(data => { if (Array.isArray(data)) setCatalog(data); }).catch(() => {});
    return () => controller.abort();
  }, [modelCatalog]);
  const [people, setPeople] = useState([]);
  const [personId, setPersonId] = useState('');
  const [name, setName] = useState('');
  const [message, setMessage] = useState('');
  const [saving, setSaving] = useState(false);
  const [fullScreenImage, setFullScreenImage] = useState(false);
  const [viewMode, setViewMode] = useState('image'); // 'image' or 'video'
  const [videoError, setVideoError] = useState(false);
  const [videoAttempt, setVideoAttempt] = useState(0);
  const [detectedFaces, setDetectedFaces] = useState([]);
  const [detectedPersons, setDetectedPersons] = useState([]);
  const [personIndex, setPersonIndex] = useState(null);
  const [faceIndex, setFaceIndex] = useState(null);
  const [eventFaceIndex, setEventFaceIndex] = useState(null);
  const [detectBusy, setDetectBusy] = useState(false);
  const [detectError, setDetectError] = useState('');
  const [linkEvent, setLinkEvent] = useState(true);
  const [enrolledNames, setEnrolledNames] = useState([]);
  const [resolutionStatus, setResolutionStatus] = useState(event?.resolution_status || 'unreviewed');
  const [resolutionNotes, setResolutionNotes] = useState(event?.resolution_notes || '');
  const [showNotesInput, setShowNotesInput] = useState(false);
  const [resolving, setResolving] = useState(false);
  const [multiCamContext, setMultiCamContext] = useState(null);
  const [_loadingContext, setLoadingContext] = useState(false);
  const [zoomLevel, setZoomLevel] = useState(1);
  const [panOffset, setPanOffset] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });

  const loadPeople = () => {
    fetch('/api/v1/persons')
      .then(r => r.json())
      .then(d => setPeople(Array.isArray(d) ? d : []))
      .catch(() => {});
  };

  useEffect(() => {
    setViewMode('image');
    setVideoError(false);
    setDetectedFaces([]);
    setDetectedPersons([]);
    setPersonIndex(null);
    setFaceIndex(null);
    setEventFaceIndex(null);
    setDetectError('');
    setMessage('');
    setLinkEvent(true);
    setEnrolledNames([]);
    setResolutionStatus(event?.resolution_status || 'unreviewed');
    setResolutionNotes(event?.resolution_notes || '');
    setShowNotesInput(false);
    setResolving(false);
    setMultiCamContext(null);
    setZoomLevel(1);
    setPanOffset({ x: 0, y: 0 });
    setIsDragging(false);

    if (event?.event_id) {
      setLoadingContext(true);
      fetch(`/api/v1/events/${event.event_id}/multi-camera-context?window_seconds=20`)
        .then(r => r.ok ? r.json() : null)
        .then(d => { setMultiCamContext(d); setLoadingContext(false); })
        .catch(() => setLoadingContext(false));
    }
  }, [selectedId, event?.event_id, event?.resolution_status, event?.resolution_notes]);

  const handleResolve = async (newStatus) => {
    if (!event?.event_id || resolving) return;
    setResolving(true);
    try {
      const res = await fetch(`/api/v1/events/${event.event_id}/resolve`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          resolution_status: newStatus,
          notes: resolutionNotes || undefined,
        })
      });
      if (res.ok) {
        setResolutionStatus(newStatus);
        if (event) {
          event.resolution_status = newStatus;
          event.resolution_notes = resolutionNotes;
        }
      }
    } catch (err) {
      console.error('Resolve error:', err);
    } finally {
      setResolving(false);
    }
  };

  useEffect(() => {
    loadPeople();
  }, []);

  const eventId = event?.event_id;
  const canDetectFaces = event?.object_type === 'person' && !!event?.snapshot_path;

  // Debounced so arrowing quickly through snapshots does not queue a face
  // detection on the Pi for every event.
  useEffect(() => {
    if (!canDetectFaces || !eventId) return undefined;
    let cancelled = false;
    const timer = setTimeout(async () => {
      setDetectBusy(true);
      setDetectError('');
      try {
        const data = new FormData();
        data.append('event_id', eventId);
        const response = await fetch('/api/v1/persons/faces/detect', { method: 'POST', body: data });
        const result = await response.json();
        if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Face detection failed');
        if (cancelled) return;
        const faces = Array.isArray(result.faces) ? result.faces : [];
        const persons = Array.isArray(result.persons) ? result.persons : [];
        const suggested = result.event_face_index ?? (faces.length === 1 ? faces[0].index : null);
        setDetectedFaces(faces);
        setDetectedPersons(persons);
        setEventFaceIndex(suggested);
        setFaceIndex(suggested);
        if (persons.length) {
          const defP = persons.find(p => p.is_event_person) || (persons.length === 1 ? persons[0] : null);
          setPersonIndex(defP ? defP.index : null);
        }
      } catch (error) {
        if (!cancelled) setDetectError(error.message);
      } finally {
        if (!cancelled) setDetectBusy(false);
      }
    }, 500);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [eventId, canDetectFaces]);

  const canPrev = index > 0 || (page && page > 1 && onPageChange);
  const canNext = (index >= 0 && index + 1 < events.length) || (page && page < totalPages && onPageChange);

  const handlePrev = () => {
    if (index > 0) {
      onSelect(events[index - 1].event_id);
    } else if (page && page > 1 && onPageChange) {
      onPageChange(page - 1, 'last');
    }
  };

  const handleNext = () => {
    if (index >= 0 && index + 1 < events.length) {
      onSelect(events[index + 1].event_id);
    } else if (page && page < totalPages && onPageChange) {
      onPageChange(page + 1, 'first');
    }
  };

  const handleFirst = () => {
    if (page && page > 1 && onPageChange) {
      onPageChange(1, 'first');
    } else if (events.length > 0) {
      onSelect(events[0].event_id);
    }
  };

  const handleLast = () => {
    if (page && page < totalPages && onPageChange) {
      onPageChange(totalPages, 'last');
    } else if (events.length > 0) {
      onSelect(events[events.length - 1].event_id);
    }
  };

  useEffect(() => {
    const key = e => {
      if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      if (e.key === 'Escape') {
        if (fullScreenImage) {
          setFullScreenImage(false);
        } else {
          onClose();
        }
      }
      if (e.key === 'ArrowLeft') handlePrev();
      if (e.key === 'ArrowRight') handleNext();
      if (e.key === 'Home') handleFirst();
      if (e.key === 'End') handleLast();
    };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [events, index, page, totalPages, onClose, fullScreenImage]);

  if (!event) return null;

  const enroll = async () => {
    setSaving(true);
    setMessage('');
    const chosenPerson = detectedPersons.find(p => p.index === personIndex);
    const payload = {
      person_id: personId || null,
      name,
      face_index: faceIndex,
      person_box: chosenPerson ? chosenPerson.box : null,
      link_event: linkEvent,
    };
    try {
      let response = await fetch(`/api/v1/events/${event.event_id}/enroll`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      let result = await response.json();
      if (response.status === 409 && result.detail?.duplicate_person_id) {
        if (!window.confirm(`"${result.detail.duplicate_name}" is already registered. Add this face to that person instead?`)) {
          throw new Error('Choose a different name or pick the existing person above.');
        }
        response = await fetch(`/api/v1/events/${event.event_id}/enroll`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...payload, merge_existing: true }),
        });
        result = await response.json();
      }
      if (!response.ok) {
        throw new Error(result.detail?.message || (typeof result.detail === 'string' ? result.detail : 'Registration failed'));
      }
      setMessage(result.method === 'body'
        ? `Saved body appearance profile for ${result.name}. Side/back views will match as “appearance”.`
        : `Registered as ${result.name}. Future matching faces will be known.`);
      setEnrolledNames(prev => [...prev, result.name]);
      setName('');
      setPersonId('');
      loadPeople();
    } catch (error) {
      setMessage(error.message);
    } finally {
      setSaving(false);
    }
  };

  const modelNames = new Map((modelCatalog?.length ? modelCatalog : catalog).map(model => [model.id, model.name]));
  const models = [...new Set([...modelNames.keys(), ...eventModelIds(event)])];
  const currentNum = (page ? (page - 1) * limit : 0) + (index >= 0 ? index + 1 : 1);
  const totalCount = totalItems || events.length;

  return (
    <>
      <div
        className="lcs-modal"
        role="dialog"
        aria-modal="true"
        aria-label="Detection details"
        onClick={(e) => {
          if (e.target === e.currentTarget) onClose();
        }}
      >
        <div className="lcs-viewer" onClick={(e) => e.stopPropagation()}>
          {/* Full Navigation Toolbar */}
          <div className="lcs-toolbar" style={{ justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-xs)', flexWrap: 'wrap' }}>
              <button className="btn btn-ghost btn-sm" disabled={!canPrev} onClick={handleFirst} title="First snapshot on Pi (Home key)">
                « First
              </button>
              <button className="btn btn-ghost btn-sm" disabled={!canPrev} onClick={handlePrev} title="Previous snapshot (Left Arrow key)">
                ‹ Prev
              </button>
              <span style={{ padding: '0 var(--space-md)', fontWeight: 600, color: 'var(--text-primary)', fontSize: 'var(--font-sm)' }}>
                Snapshot {currentNum.toLocaleString()} of {totalCount.toLocaleString()} {totalPages > 1 ? `• Page ${page} of ${totalPages}` : ''}
              </span>
              <button className="btn btn-ghost btn-sm" disabled={!canNext} onClick={handleNext} title="Next snapshot (Right Arrow key)">
                Next ›
              </button>
              <button className="btn btn-ghost btn-sm" disabled={!canNext} onClick={handleLast} title="Last snapshot on Pi (End key)">
                Last »
              </button>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-xs)' }}>
              <button
                className="btn btn-ghost btn-sm"
                onClick={async () => {
                  if (onDelete) {
                    onDelete(event.event_id || event);
                  } else {
                    if (!window.confirm("Delete this event, its snapshot image, and its video clip from Pi?")) return;
                    try {
                      const res = await fetch(`/api/v1/events/${event.event_id}`, { method: 'DELETE' });
                      if (res.ok) {
                        if (events.length > 1) {
                          handleNext();
                        } else {
                          onClose();
                        }
                      } else {
                        alert("Failed to delete event");
                      }
                    } catch (err) {
                      console.error(err);
                      alert("Error deleting event");
                    }
                  }
                }}
                title="Delete this event and its snapshot image from Pi"
                style={{ color: 'var(--accent-red)', borderColor: 'rgba(239,68,68,0.4)', background: 'rgba(239,68,68,0.1)', fontWeight: 600 }}
              >
                🗑️ Delete
              </button>
              <button
                className="btn btn-ghost btn-sm"
                onClick={() => setFullScreenImage(true)}
                title="Expand image to 100% full screen"
                style={{ color: 'var(--accent-cyan)' }}
              >
                ⛶ Fullscreen
              </button>
              <button
                className="btn btn-ghost btn-sm"
                onClick={onClose}
                style={{ color: 'var(--accent-red)', borderColor: 'rgba(239,68,68,0.4)', fontWeight: 600 }}
              >
                ✕ Close
              </button>
            </div>
          </div>

          {/* Modal Body */}
          <div className="lcs-viewer-body">
            <div>
              <div
                className="lcs-viewer-img-container"
                style={{ cursor: "zoom-in", position: "relative" }}
                onClick={() => setFullScreenImage(true)}
                title="Click image to expand full screen"
              >
                {/* Left Side Arrow Button */}
                <button
                  className="lcs-viewer-side-arrow lcs-viewer-side-arrow--left"
                  disabled={!canPrev}
                  onClick={(e) => { e.stopPropagation(); handlePrev(); }}
                  title="Previous snapshot (Left Arrow key)"
                  aria-label="Previous image"
                >
                  ‹
                </button>

                {/* Media Switcher: Snapshot vs Clean vs Video Clip + Zoom & Download Controls */}
                <div style={{
                  position: 'absolute', top: 12, left: 12, right: 12, zIndex: 5,
                  display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 6,
                  pointerEvents: 'none',
                }}>
                  <div style={{
                    display: 'flex', gap: '6px', background: 'rgba(10, 16, 28, 0.85)',
                    padding: '4px', borderRadius: '6px', border: '1px solid var(--border-subtle)',
                    backdropFilter: 'blur(6px)', pointerEvents: 'auto',
                  }}>
                    <button
                      type="button"
                      className={`btn btn-xs ${viewMode === 'image' ? 'btn-primary' : 'btn-ghost'}`}
                      onClick={(e) => { e.stopPropagation(); setViewMode('image'); }}
                      style={{ fontSize: '11px', padding: '2px 8px' }}
                      title="View snapshot with AI detection bounding boxes"
                    >
                      📸 Annotated
                    </button>
                    <button
                      type="button"
                      className={`btn btn-xs ${viewMode === 'clean' ? 'btn-primary' : 'btn-ghost'}`}
                      onClick={(e) => { e.stopPropagation(); setViewMode('clean'); }}
                      style={{ fontSize: '11px', padding: '2px 8px' }}
                      title="View original clean camera photo without bounding boxes covering face"
                    >
                      ✨ Clean Photo
                    </button>
                    <button
                      type="button"
                      className={`btn btn-xs ${viewMode === 'video' ? 'btn-primary' : 'btn-ghost'}`}
                      onClick={(e) => { e.stopPropagation(); setViewMode('video'); }}
                      style={{ fontSize: '11px', padding: '2px 8px' }}
                    >
                      🎬 Video Clip
                    </button>
                  </div>

                  {/* Zoom, Pan & Download Toolbar */}
                  {viewMode !== 'video' && event.snapshot_path && (
                    <div style={{
                      display: 'flex', alignItems: 'center', gap: 4,
                      background: 'rgba(10, 16, 28, 0.85)', padding: '3px 6px',
                      borderRadius: '6px', border: '1px solid var(--border-subtle)',
                      backdropFilter: 'blur(6px)', pointerEvents: 'auto',
                    }}>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        onClick={(e) => {
                          e.stopPropagation();
                          setZoomLevel(z => {
                            const next = Math.max(1, Math.round((z - 0.5) * 10) / 10);
                            if (next <= 1) setPanOffset({ x: 0, y: 0 });
                            return next;
                          });
                        }}
                        disabled={zoomLevel <= 1}
                        title="Zoom out"
                        style={{ padding: '2px 6px', fontSize: '12px', minWidth: 22 }}
                      >
                        −
                      </button>
                      <span style={{ fontSize: '10px', color: 'var(--text-secondary)', minWidth: 32, textAlign: 'center', fontWeight: 600 }}>
                        {Math.round(zoomLevel * 100)}%
                      </span>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        onClick={(e) => {
                          e.stopPropagation();
                          setZoomLevel(z => Math.min(4, Math.round((z + 0.5) * 10) / 10));
                        }}
                        disabled={zoomLevel >= 4}
                        title="Zoom in"
                        style={{ padding: '2px 6px', fontSize: '12px', minWidth: 22 }}
                      >
                        +
                      </button>
                      {zoomLevel > 1 && (
                        <button
                          type="button"
                          className="btn btn-ghost btn-xs"
                          onClick={(e) => {
                            e.stopPropagation();
                            setZoomLevel(1);
                            setPanOffset({ x: 0, y: 0 });
                          }}
                          title="Reset zoom to 100%"
                          style={{ fontSize: '10px', padding: '2px 5px', color: 'var(--accent-cyan)', fontWeight: 600 }}
                        >
                          Fit
                        </button>
                      )}
                      <a
                        href={viewMode === 'clean'
                          ? getSnapshotUrl(event.snapshot_path.replace('.jpg', '_raw.jpg'))
                          : getSnapshotUrl(event.snapshot_path)}
                        download={`event-${event.event_id || 'snap'}.jpg`}
                        className="btn btn-ghost btn-xs"
                        onClick={(e) => e.stopPropagation()}
                        style={{
                          fontSize: '10.5px', padding: '2px 6px', textDecoration: 'none',
                          color: 'var(--text-primary)', borderLeft: '1px solid var(--border-subtle)',
                          marginLeft: 4, display: 'inline-flex', alignItems: 'center', gap: 3
                        }}
                        title="Download snapshot JPEG image"
                      >
                        📥 Save
                      </a>
                    </div>
                  )}
                </div>

                {viewMode === 'video' ? (
                  videoError ? (
                    <div
                      style={{
                        display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
                        height: '100%', minHeight: 320, background: '#070b14', color: 'var(--text-muted)',
                        padding: 'var(--space-2xl)', borderRadius: 'var(--radius-md)'
                      }}
                      onClick={(e) => e.stopPropagation()}
                    >
                      <button type="button" className="btn btn-secondary btn-sm" onClick={() => { setVideoAttempt(attempt => attempt + 1); setVideoError(false); }}>Retry clip</button>
                      <span style={{ fontSize: '36px', marginBottom: '12px' }}>🎬</span>
                      <div style={{ fontSize: 'var(--font-sm)', fontWeight: 600, color: 'var(--text-primary)', marginBottom: '4px' }}>
                        Video clip unavailable or still generating
                      </div>
                      <div style={{ fontSize: 'var(--font-xs)', color: 'var(--text-muted)', marginBottom: '16px', maxWidth: '300px', textAlign: 'center' }}>
                        Try again if the clip was still encoding when you opened this event.
                      </div>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => { setVideoError(false); setViewMode('image'); }}
                      >
                        📸 View Snapshot Photo
                      </button>
                    </div>
                  ) : (
                    <video
                      className="lcs-event-image"
                      src={getMediaUrl(`/api/v1/events/${event.event_id}/clip?attempt=${videoAttempt}`)}
                      controls
                      autoPlay
                      loop
                      playsInline
                      onClick={(e) => e.stopPropagation()}
                      onError={() => setVideoError(true)}
                      style={{ width: '100%', height: '100%', objectFit: 'contain', background: '#000' }}
                    />
                  )
                ) : event.snapshot_path ? (
                  <div
                    style={{
                      width: '100%',
                      height: '100%',
                      position: 'relative',
                      overflow: 'hidden',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      cursor: zoomLevel > 1 ? (isDragging ? 'grabbing' : 'grab') : 'default',
                    }}
                    onMouseDown={(e) => {
                      if (zoomLevel > 1) {
                        setIsDragging(true);
                        setDragStart({ x: e.clientX - panOffset.x, y: e.clientY - panOffset.y });
                      }
                    }}
                    onMouseMove={(e) => {
                      if (isDragging && zoomLevel > 1) {
                        setPanOffset({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
                      }
                    }}
                    onMouseUp={() => setIsDragging(false)}
                    onMouseLeave={() => setIsDragging(false)}
                  >
                    <img
                      className="lcs-event-image"
                      src={viewMode === 'clean'
                        ? getSnapshotUrl(event.snapshot_path.replace('.jpg', '_raw.jpg'))
                        : getSnapshotUrl(event.snapshot_path)}
                      alt="Detected event"
                      style={{
                        transform: `scale(${zoomLevel}) translate(${panOffset.x / zoomLevel}px, ${panOffset.y / zoomLevel}px)`,
                        transformOrigin: 'center center',
                        transition: isDragging ? 'none' : 'transform 0.15s ease-out',
                        userSelect: 'none',
                        pointerEvents: zoomLevel > 1 ? 'none' : 'auto',
                      }}
                      onError={(e) => {
                        if (viewMode === 'clean') {
                          e.currentTarget.src = getSnapshotUrl(event.snapshot_path);
                        }
                      }}
                    />
                    {zoomLevel === 1 && (
                      <div style={{
                        position: "absolute",
                        bottom: 12,
                        right: 12,
                        background: "rgba(10, 16, 28, 0.8)",
                        borderRadius: "var(--radius-sm)",
                        padding: "4px 10px",
                        fontSize: "11px",
                        color: "var(--accent-cyan)",
                        pointerEvents: "none",
                        border: "1px solid var(--border-subtle)",
                        backdropFilter: "blur(6px)",
                      }}>
                        🔍 Click to expand full screen
                      </div>
                    )}
                  </div>
                ) : (
                  <p style={{ padding: 'var(--space-xl)', color: 'var(--text-muted)' }}>Image unavailable</p>
                )}

                {/* Right Side Arrow Button */}
                <button
                  className="lcs-viewer-side-arrow lcs-viewer-side-arrow--right"
                  disabled={!canNext}
                  onClick={(e) => { e.stopPropagation(); handleNext(); }}
                  title="Next snapshot (Right Arrow key)"
                  aria-label="Next image"
                >
                  ›
                </button>
              </div>
            </div>

            {/* Event Details Section */}
            <section className="lcs-event-details">
              <section className="event-model-results overview-light" aria-label="Model results">
                <h3>Model results</h3>
                <table>
                  <thead><tr><th>Model</th><th>Engine</th><th>Result &amp; confidence</th></tr></thead>
                  <tbody>
                    {models.map(id => {
                      const status = event.model_status?.[id];
                      const engine = status?.backend?.toUpperCase();
                      const latency = Number.isFinite(status?.latency_ms) ? `${status.latency_ms.toFixed(1)} ms` : null;
                      return (
                        <tr key={id}>
                          <th scope="row">{modelNames.get(id) || id.replaceAll("_", " ")}</th>
                          <td>{[engine, latency].filter(Boolean).join(" · ") || "—"}</td>
                          <td><ModelValues event={event} modelId={id} /></td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </section>

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 8 }}>
                <div>
                  {(() => {
                    const isBiometricVerified = (event.identity_status === 'known' && event.identity_method !== 'body');
                    const isTrackContinuityVerified = (event.identity_status === 'known' && event.identity_method === 'track_continuity');
                    const displayTitle = isBiometricVerified ? (event.person_name || event.class_name) : (event.class_name || 'Person');

                    return (
                      <>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                          <h2 style={{ margin: "0", fontSize: "var(--font-xl)", color: "var(--text-primary)" }}>
                            {displayTitle}
                          </h2>
                          {isBiometricVerified && (
                            <span className="chip chip--green" style={{ fontSize: '11px', padding: '2px 8px', fontWeight: 700 }}>
                              ✓ BIOMETRIC FACE VERIFIED
                            </span>
                          )}
                          {isTrackContinuityVerified && (
                            <span className="chip chip--green" style={{ fontSize: '11px', padding: '2px 8px', fontWeight: 700 }}>
                              ✓ TRACK CONTINUITY
                            </span>
                          )}
                        </div>
                        <div style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)", marginTop: 4 }}>
                          {isBiometricVerified ? (
                            <span>Verified identity: <strong style={{ color: 'var(--accent-green)' }}>{event.person_name}</strong> • {event.camera_id}</span>
                          ) : (
                            `${event.identity_status || 'Identity not recorded'} • ${event.camera_id}`
                          )}
                        </div>
                      </>
                    );
                  })()}
                </div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  {event.severity && (() => {
                    const sev = String(event.severity).toLowerCase();
                    const badgeMap = {
                      critical: { cls: 'chip--red', icon: '🚨', label: 'CRITICAL ALERT' },
                      high: { cls: 'chip--yellow', icon: '⚠️', label: 'HIGH PRIORITY' },
                      medium: { cls: 'chip--blue', icon: '🔔', label: 'MEDIUM' },
                      low: { cls: 'chip--cyan', icon: 'ℹ️', label: 'LOW' },
                      info: { cls: 'chip--gray', icon: 'ℹ️', label: 'INFO' },
                    };
                    const item = badgeMap[sev] || badgeMap.medium;
                    return (
                      <span className={`chip ${item.cls}`} style={{ fontSize: '11px', padding: '3px 8px', fontWeight: 700 }}>
                        {item.icon} {item.label}
                      </span>
                    );
                  })()}
                  {event.is_loitering && (
                    <span className="chip chip--yellow" style={{ fontSize: '11px', padding: '3px 8px', fontWeight: 700 }}>
                      ⏳ LOITERING VIOLATION
                    </span>
                  )}
                  {event.attributes?.has_bag && (() => {
                    const bType = String(event.attributes.bag_type || 'bag').toLowerCase();
                    const icon = bType.includes('suitcase') ? '🧳' : bType.includes('backpack') ? '🎒' : bType.includes('handbag') ? '👜' : '💼';
                    return (
                      <span className="chip chip--cyan" style={{ fontSize: '11px', padding: '3px 8px', fontWeight: 700 }}>
                        {icon} CARRYING {bType.toUpperCase()}
                      </span>
                    );
                  })()}
                  {(event.attributes?.baggage_transition === 'entered_with_bag_exited_empty' || event.is_bag_dropped) && (
                    <span className="chip chip--red" style={{ fontSize: '11px', padding: '3px 8px', fontWeight: 700 }}>
                      🚨 BAGGAGE DROPPED (Left Behind)
                    </span>
                  )}
                  {(event.attributes?.baggage_transition === 'entered_empty_exited_with_bag' || event.is_asset_removal) && (
                    <span className="chip chip--yellow" style={{ fontSize: '11px', padding: '3px 8px', fontWeight: 700 }}>
                      ⚠️ ASSET REMOVAL (Bag Picked)
                    </span>
                  )}
                  {eventPpeState(event, 'helmet') === true && (
                    <span className="chip chip--green" style={{ fontSize: '11px', padding: '3px 8px', fontWeight: 600 }}>
                      👷 Safety Helmet: ON
                    </span>
                  )}
                  {eventPpeState(event, 'helmet') === false && (
                    <span className="chip chip--yellow" style={{ fontSize: '11px', padding: '3px 8px', fontWeight: 700 }}>
                      ⚠️ NO HELMET
                    </span>
                  )}
                  {eventPpeState(event, 'mask') === true && (
                    <span className="chip chip--green" style={{ fontSize: '11px', padding: '3px 8px', fontWeight: 600 }}>
                      😷 Mask: ON
                    </span>
                  )}
                  {eventPpeState(event, 'mask') === false && (
                    <span className="chip chip--yellow" style={{ fontSize: '11px', padding: '3px 8px', fontWeight: 700 }}>
                      ⚠️ NO MASK
                    </span>
                  )}
                  {(event.attributes?.parcel_delivered || String(event.class_name || '').toLowerCase() === 'parcel_delivered') && (
                    <span className="chip chip--cyan" style={{ fontSize: '11px', padding: '3px 8px', fontWeight: 700 }}>
                      📦 PARCEL AT DOORSTEP
                    </span>
                  )}
                  {event.attributes?.plate_text && (
                    <span
                      className={`chip ${event.attributes?.plate_policy === 'blocklist' ? 'chip--red' : event.attributes?.plate_policy === 'allowlist' ? 'chip--green' : 'chip--cyan'}`}
                      style={{ fontSize: '11px', padding: '3px 8px', fontWeight: 700 }}
                    >
                      🚘 PLATE: {event.attributes.plate_text}
                    </span>
                  )}
                  {Array.isArray(event.attributes?.pose_actions) && event.attributes.pose_actions.map((act) => (
                    <span key={act} className="chip chip--purple" style={{ fontSize: '11px', padding: '3px 8px', fontWeight: 700 }}>
                      🧍 {act.replaceAll('_', ' ').toUpperCase()}
                    </span>
                  ))}
                  {event.attributes?.inactivity_alert && (
                    <span className="chip chip--red" style={{ fontSize: '11px', padding: '3px 8px', fontWeight: 700 }}>
                      🛌 INACTIVITY ({Math.round(event.attributes?.stationary_seconds || 0)}s)
                    </span>
                  )}
                </div>
              </div>

              {/* SOC Incident Resolution Action Bar */}
              <div style={{
                background: 'var(--bg-surface-raised)',
                border: '1px solid var(--border-color)',
                borderRadius: 'var(--radius-md)',
                padding: 'var(--space-sm) var(--space-md)',
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
              }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span style={{ fontSize: 'var(--font-xs)', fontWeight: 600, color: 'var(--text-secondary)' }}>
                      SOC Triage:
                    </span>
                    {resolutionStatus === 'resolved_true_positive' && (
                      <span className="chip chip--green" style={{ fontSize: '11px', padding: '2px 8px', fontWeight: 700 }}>
                        ✓ True Incident Confirmed
                      </span>
                    )}
                    {resolutionStatus === 'resolved_false_positive' && (
                      <span className="chip chip--gray" style={{ fontSize: '11px', padding: '2px 8px', fontWeight: 700 }}>
                        ✗ Dismissed False Alarm
                      </span>
                    )}
                    {resolutionStatus === 'under_review' && (
                      <span className="chip chip--yellow" style={{ fontSize: '11px', padding: '2px 8px', fontWeight: 700 }}>
                        🔍 Under Investigation
                      </span>
                    )}
                    {resolutionStatus === 'unreviewed' && (
                      <span className="chip chip--blue" style={{ fontSize: '11px', padding: '2px 8px', fontWeight: 600 }}>
                        ⏳ Pending Review
                      </span>
                    )}
                  </div>

                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className={`btn btn-sm ${resolutionStatus === 'resolved_true_positive' ? 'btn-primary' : 'btn-secondary'}`}
                      style={{ fontSize: '11px', padding: '3px 8px' }}
                      disabled={resolving}
                      onClick={() => handleResolve('resolved_true_positive')}
                    >
                      ✓ True Incident
                    </button>
                    <button
                      type="button"
                      className={`btn btn-sm ${resolutionStatus === 'resolved_false_positive' ? 'btn-primary' : 'btn-secondary'}`}
                      style={{ fontSize: '11px', padding: '3px 8px' }}
                      disabled={resolving}
                      onClick={() => handleResolve('resolved_false_positive')}
                    >
                      ✗ False Alarm
                    </button>
                    <button
                      type="button"
                      className={`btn btn-sm ${resolutionStatus === 'under_review' ? 'btn-primary' : 'btn-secondary'}`}
                      style={{ fontSize: '11px', padding: '3px 8px' }}
                      disabled={resolving}
                      onClick={() => handleResolve('under_review')}
                    >
                      🔍 Investigate
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm btn-secondary"
                      style={{ fontSize: '11px', padding: '3px 8px' }}
                      onClick={() => setShowNotesInput(!showNotesInput)}
                    >
                      📝 Notes
                    </button>
                    {resolutionStatus === 'resolved_false_positive' && event.camera_id && (
                      <button
                        type="button"
                        className="btn btn-sm btn-ghost"
                        style={{ fontSize: '11px', padding: '3px 8px', color: 'var(--accent-cyan)' }}
                        title="Raise confidence threshold +5% for this event's model"
                        disabled={resolving}
                        onClick={async () => {
                          try {
                            await fetch(`/api/v1/cameras/${encodeURIComponent(event.camera_id)}/tuning/apply`, {
                              method: 'POST',
                              headers: { 'Content-Type': 'application/json' },
                              body: JSON.stringify({ action: 'raise_confidence', model_id: event.model_id || 'person_vehicle', delta: 0.05 }),
                            });
                            setMessage('Model threshold raised +5%.');
                          } catch {}
                        }}
                      >
                        ⚡ Raise +5%
                      </button>
                    )}
                  </div>
                </div>

                {showNotesInput && (
                  <div style={{ display: 'flex', gap: 6, marginTop: 4 }}>
                    <input
                      type="text"
                      className="form-input"
                      placeholder="Add resolution explanation or SOC shift notes..."
                      value={resolutionNotes}
                      onChange={e => setResolutionNotes(e.target.value)}
                      style={{ fontSize: '12px', flex: 1 }}
                    />
                    <button
                      type="button"
                      className="btn btn-sm btn-primary"
                      disabled={resolving}
                      onClick={() => handleResolve(resolutionStatus)}
                    >
                      Save Note
                    </button>
                  </div>
                )}
                {event.resolution_notes && !showNotesInput && (
                  <div style={{ fontSize: '11px', color: 'var(--text-secondary)', fontStyle: 'italic' }}>
                    "{event.resolution_notes}" {event.resolved_by ? `— ${event.resolved_by}` : ''}
                  </div>
                )}
              </div>

              {/* Multi-Camera Synchronized Playback Context */}
              {sightings.length > 1 && (
                <section className="card">
                  <h3>Incident sightings</h3>
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                    {sightings.map(item => (
                      <button type="button" className="btn btn-secondary btn-sm" key={item.event_id}
                        aria-pressed={item.event_id === event.event_id}
                        onClick={() => setSightingId(item.event_id)}>
                        {item.snapshot_path && <img src={getMediaUrl(`/api/v1/events/${item.event_id}/person-crop`)}
                          alt="" loading="lazy" style={{ width: 42, height: 52, objectFit: "contain" }}
                          onError={error => { error.currentTarget.hidden = true; }} />}
                        <span>{item.identity_status === "known" ? item.person_name || "Known" : "Unknown"} · {item.camera_id}</span>
                        <small>{new Date(item.start_time * 1000).toLocaleTimeString()} · {item.match_evidence}</small>
                      </button>
                    ))}
                  </div>
                </section>
              )}
              {multiCamContext && multiCamContext.concurrent_events?.length > 0 && (
                <div style={{
                  background: 'rgba(255, 255, 255, 0.03)',
                  border: '1px solid var(--border-color)',
                  borderRadius: 'var(--radius-md)',
                  padding: 'var(--space-sm)',
                }}>
                  <div style={{ fontSize: 'var(--font-xs)', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6 }}>
                    🎥 Multi-Camera Synchronized Angles ({multiCamContext.concurrent_events.length} concurrent feeds):
                  </div>
                  <div style={{ display: 'flex', gap: 8, overflowX: 'auto', paddingBottom: 4 }}>
                    {multiCamContext.concurrent_events.map((ce) => (
                      <div
                        key={ce.event_id}
                        onClick={() => onSelect && onSelect(ce.event_id)}
                        style={{
                          flex: '0 0 110px',
                          cursor: 'pointer',
                          background: 'var(--bg-surface-raised)',
                          borderRadius: 'var(--radius-sm)',
                          overflow: 'hidden',
                          border: '1px solid var(--border-color)',
                        }}
                        title={`Click to view ${ce.camera_id} (${ce.offset_label})`}
                      >
                        {ce.snapshot_path ? (
                          <img
                            src={getSnapshotUrl(ce.snapshot_path)}
                            alt={ce.camera_id}
                            style={{ width: '100%', height: 60, objectFit: 'cover', display: 'block' }}
                          />
                        ) : (
                          <div style={{ width: '100%', height: 60, display: 'flex', alignItems: 'center', justifyContent: 'center', background: '#111', fontSize: '10px' }}>
                            No Snap
                          </div>
                        )}
                        <div style={{ padding: '3px 5px', fontSize: '10px', lineHeight: 1.2 }}>
                          <div style={{ fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {ce.camera_id}
                          </div>
                          <div style={{ color: 'var(--accent-cyan)', fontSize: '9px' }}>
                            {ce.offset_label} · {ce.class_name}
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* 1. Verified Biometric Face Card (Shown ONLY when biometric face was verified) */}
              {event.identity_status === 'known' && event.identity_method !== 'body' && event.person_name && (
                <div style={{
                  background: 'linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, rgba(6, 78, 59, 0.25) 100%)',
                  border: '1px solid rgba(16, 185, 129, 0.4)',
                  borderRadius: 'var(--radius-md)',
                  padding: 'var(--space-md)',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 'var(--space-md)',
                  boxShadow: '0 4px 16px rgba(16, 185, 129, 0.15)',
                }}>
                  <div style={{ position: 'relative', flexShrink: 0 }}>
                    <img
                      src={getMediaUrl(event.photo_url || (event.subject_id ? `/api/v1/persons/${event.subject_id}/photo` : (event.snapshot_path ? `/api/v1/snapshots/${event.snapshot_path}` : '')))}
                      alt={event.person_name || 'Known Person'}
                      style={{
                        width: 60,
                        height: 60,
                        borderRadius: '50%',
                        objectFit: 'cover',
                        border: '3px solid var(--accent-green)',
                        boxShadow: '0 0 12px rgba(16, 185, 129, 0.45)',
                        background: 'var(--bg-surface-raised)',
                      }}
                      onError={(e) => { e.currentTarget.style.display = 'none'; }}
                    />
                    <span style={{
                      position: 'absolute',
                      bottom: -2,
                      right: -2,
                      background: 'var(--accent-green)',
                      color: '#fff',
                      borderRadius: '50%',
                      width: 20,
                      height: 20,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      fontSize: '11px',
                      fontWeight: 800,
                      boxShadow: '0 2px 4px rgba(0,0,0,0.5)',
                    }}>
                      ✓
                    </span>
                  </div>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                      <span className="chip chip--green" style={{ fontSize: '11px', padding: '2px 8px', fontWeight: 700 }}>
                        ✓ BIOMETRIC FACE VERIFIED
                      </span>
                      {event.identity_method && (
                        <span style={{ fontSize: '10px', color: 'var(--accent-cyan)', fontWeight: 600 }}>
                          method: {event.identity_method}
                        </span>
                      )}
                      {event.identity_confidence != null && (
                        <span style={{ fontSize: '11px', color: 'var(--accent-green)', fontWeight: 700 }}>
                          {Math.round(event.identity_confidence * 100)}% Biometric Match
                        </span>
                      )}
                    </div>
                    <div style={{ fontSize: 'var(--font-lg)', fontWeight: 800, color: 'var(--text-primary)', marginTop: 4 }}>
                      {event.person_name}
                    </div>
                    <div style={{ fontSize: 'var(--font-xs)', color: 'var(--text-secondary)', marginTop: 2, display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                      <span>Subject ID: <code style={{ color: 'var(--accent-cyan)' }}>{event.subject_id || 'enrolled'}</code></span>
                      {event.identity_cooldown_active && (
                        <span style={{ color: 'var(--accent-yellow)', fontWeight: 600 }}>• Cooldown 15m active</span>
                      )}
                      <a
                        href="/people"
                        style={{ color: 'var(--accent-cyan)', textDecoration: 'none', fontWeight: 600 }}
                        onClick={(e) => { e.stopPropagation(); }}
                      >
                        Manage Faces ›
                      </a>
                    </div>
                  </div>
                </div>
              )}

              {/* 2. Unverified Clothing / Appearance Match Advisory Card */}

              {event.identity_status === 'unknown' && (
                <div style={{
                  background: 'rgba(234, 179, 8, 0.1)',
                  border: '1px solid rgba(234, 179, 8, 0.3)',
                  borderRadius: 'var(--radius-md)',
                  padding: 'var(--space-sm) var(--space-md)',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 'var(--space-sm)',
                }}>
                  <span style={{ fontSize: '18px' }}>👤</span>
                  <div>
                    <div style={{ fontSize: 'var(--font-xs)', fontWeight: 700, color: 'var(--accent-yellow)' }}>
                      UNRECOGNIZED FACE DETECTED
                    </div>
                    <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                      No matching enrolled profile. Register this person below to make future detections recognized.
                    </div>
                  </div>
                </div>
              )}

              <div style={{
                background: "var(--bg-surface-raised)",
                padding: "var(--space-md)",
                borderRadius: "var(--radius-md)",
                border: "1px solid var(--border-subtle)",
                fontSize: "var(--font-xs)",
                display: "grid",
                gap: 4,
              }}>
                <div><strong>Timestamp:</strong> {new Date(event.start_time * 1000).toLocaleString()}</div>
                <div><strong>Detection Confidence:</strong> {Math.round((event.confidence || 0) * 100)}%</div>
                {((event.person_count != null && event.person_count > 0) || event.attributes?.person_count != null || event.class_name === 'crowd') && (() => {
                  const cnt = event.person_count ?? event.attributes?.person_count ?? 1;
                  const isCrowd = cnt > 6 || event.class_name === 'crowd' || event.attributes?.crowd_alert;
                  return (
                    <div>
                      <strong>People Count:</strong>{" "}
                      <span className={`chip ${isCrowd ? 'chip--red' : 'chip--blue'}`} style={{ fontSize: '11px', padding: '1px 7px', fontWeight: isCrowd ? 700 : 600 }}>
                        {isCrowd ? `🚨 Crowd Alert (${cnt} persons)` : `👥 Total Persons: ${cnt}`}
                      </span>
                    </div>
                  );
                })()}
                <div><strong>Detection Zone:</strong> <span style={{ color: 'var(--accent-cyan)' }}>{event.zone_name || "Full Frame"}</span> {event.direction ? `(Tripwire: ${event.direction})` : ""}</div>
                {event.attributes?.tripwire_alert_muted && (
                  <div style={{ color: "var(--accent-yellow)" }}>
                    <strong>Alert:</strong> Counted only — this crossing is opposite the tripwire alert arrow. It is kept for IN/OUT analytics, no notification was sent.
                  </div>
                )}
                <div><strong>Clothing Color:</strong> {event.attributes?.clothing_color || "Not recorded"} (approximate)</div>
                {event.attributes?.face_view_estimate && (
                  <div><strong>Estimated face view:</strong> {event.attributes.face_view_estimate}</div>
                )}
                {event.attributes?.age_band && (
                  <div><strong>Estimated age range:</strong> {event.attributes.age_band}</div>
                )}
                {event.attributes?.gender && (
                  <div>
                    <strong>Estimated gender:</strong>{' '}
                    <span
                      className={event.attributes.gender.toLowerCase() === 'female' ? "chip chip--purple" : "chip chip--blue"}
                      style={{ fontSize: "11px", padding: "1px 6px", fontWeight: 600 }}
                    >
                      {event.attributes.gender.toLowerCase() === 'female' ? "👩 Female" : "👨 Male"}
                    </span>
                  </div>
                )}
              </div>



              {event.object_type === 'person' && (
                <div id="enroll-section" className="lcs-enroll" style={{ marginTop: "var(--space-md)" }}>
                  <h3 style={{ fontSize: "var(--font-md)", margin: 0 }}>Register this person</h3>
                  <p style={{ margin: 0, fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>
                    Pick the correct face when more than one appears in this frame. If this is a side/back view
                    with no readable face, a body appearance profile is saved automatically.
                  </p>

                  {detectBusy && (
                    <p style={{ margin: 0, fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>
                      <span className="spinner" style={{ width: 12, height: 12 }} /> Detecting faces...
                    </p>
                  )}
                  {detectError && !detectBusy && (
                    <p style={{ margin: 0, fontSize: "var(--font-xs)", color: "var(--accent-yellow, #f59e0b)" }}>
                      {detectError}
                    </p>
                  )}

                  {detectedFaces.length > 0 && (
                    <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                      <div style={{ fontSize: "var(--font-xs)", color: "var(--text-secondary)", fontWeight: 600, display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                        <span>{detectedFaces.length > 1 ? "Faces detected in scene — click to select" : "Face used for registration"}</span>
                        {detectedFaces.length > 1 && (
                          <span style={{ color: "var(--accent-cyan)", fontWeight: 500 }}>★ = face matching trigger</span>
                        )}
                      </div>
                      <div style={{ display: "flex", gap: 6, overflowX: "auto", paddingBottom: 2 }}>
                        {detectedFaces.map(face => {
                          const selected = faceIndex === face.index;
                          return (
                            <button
                              type="button"
                              key={face.index}
                              onClick={() => setFaceIndex(face.index)}
                              title={face.index === eventFaceIndex ? "Matches this event's person" : "Select this face"}
                              style={{
                                position: "relative",
                                flex: "0 0 auto",
                                width: 92,
                                padding: 0,
                                border: `2px solid ${selected ? "var(--accent-cyan)" : "var(--border-subtle)"}`,
                                borderRadius: "var(--radius-sm)",
                                overflow: "hidden",
                                background: "rgba(0,0,0,0.3)",
                                cursor: "pointer",
                              }}
                            >
                              <img
                                src={face.preview}
                                alt={`Face ${face.index + 1}`}
                                style={{ width: "100%", height: 84, objectFit: "cover", display: "block" }}
                              />
                              {selected && (
                                <span style={{ position: "absolute", top: 3, right: 3, background: "var(--accent-cyan)", color: "#04222b", borderRadius: "50%", width: 16, height: 16, fontSize: 11, fontWeight: 800, lineHeight: "16px", textAlign: "center" }}>
                                  ✓
                                </span>
                              )}
                              <span style={{ position: "absolute", left: 0, right: 0, bottom: 0, background: "rgba(0,0,0,0.72)", color: "#fff", fontSize: 9, padding: "2px 4px", textAlign: "center", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                                {face.index === eventFaceIndex ? "★ this person" : `${Math.round(face.score * 100)}% face`}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {detectedPersons.length > 1 && (
                    <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 4 }}>
                      <div style={{ fontSize: "var(--font-xs)", color: "var(--text-secondary)", fontWeight: 600 }}>
                        People in this scene ({detectedPersons.length}) — click to select which person to register
                      </div>
                      <div style={{ display: "flex", gap: 6, overflowX: "auto", paddingBottom: 2 }}>
                        {detectedPersons.map(p => {
                          const selected = personIndex === p.index;
                          return (
                            <button
                              type="button"
                              key={p.index}
                              onClick={() => {
                                setPersonIndex(p.index);
                                if (p.box && detectedFaces.length) {
                                  const [px, py, pw, ph] = p.box;
                                  const matchedFace = detectedFaces.find(f => {
                                    const fx = f.box[0] + f.box[2] / 2;
                                    const fy = f.box[1] + f.box[3] / 2;
                                    return fx >= px && fx <= px + pw && fy >= py && fy <= py + ph;
                                  });
                                  if (matchedFace) setFaceIndex(matchedFace.index);
                                }
                              }}
                              style={{
                                position: "relative",
                                flex: "0 0 auto",
                                width: 88,
                                padding: 0,
                                border: `2px solid ${selected ? "var(--accent-cyan)" : "var(--border-subtle)"}`,
                                borderRadius: "var(--radius-sm)",
                                overflow: "hidden",
                                background: "rgba(0,0,0,0.3)",
                                cursor: "pointer",
                              }}
                              title={p.label}
                            >
                              {p.preview && (
                                <img
                                  src={p.preview}
                                  alt={p.label}
                                  style={{ width: "100%", height: 84, objectFit: "cover", display: "block" }}
                                />
                              )}
                              {selected && (
                                <span style={{ position: "absolute", top: 3, right: 3, background: "var(--accent-cyan)", color: "#04222b", borderRadius: "50%", width: 16, height: 16, fontSize: 11, fontWeight: 800, lineHeight: "16px", textAlign: "center" }}>
                                  ✓
                                </span>
                              )}
                              <span style={{ position: "absolute", left: 0, right: 0, bottom: 0, background: "rgba(0,0,0,0.78)", color: "#fff", fontSize: 9, padding: "2px 4px", textAlign: "center", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                                {p.label}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  <label className="form-label" style={{ fontWeight: 600, marginTop: 4, marginBottom: 2 }}>
                    Assign to Profile
                  </label>
                  <select className="form-select" value={personId} onChange={e => { setPersonId(e.target.value); setName(''); }}>
                    <option value="">➕ Create a new person</option>
                    {people.map(p => <option key={p.id} value={p.id}>👤 {p.name}</option>)}
                  </select>
                  {!personId && (
                    <input
                      className="form-input"
                      value={name}
                      onChange={e => setName(e.target.value)}
                      placeholder="Person's name"
                      maxLength={100}
                    />
                  )}
                  <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: "var(--font-xs)", color: "var(--text-secondary)" }}>
                    <input
                      type="checkbox"
                      checked={linkEvent}
                      onChange={e => setLinkEvent(e.target.checked)}
                    />
                    Link this event to the registered person
                  </label>
                  <button
                    className="btn btn-primary"
                    disabled={saving || (!personId && !name.trim())}
                    onClick={enroll}
                  >
                    {saving ? 'Registering...' : 'Save face / body profile'}
                  </button>
                  {enrolledNames.length > 0 && detectedFaces.length > 1 && (
                    <p style={{ margin: 0, fontSize: "var(--font-xs)", color: "var(--accent-cyan)" }}>
                      Registered {enrolledNames.join(", ")}. To register the other person from this frame, select
                      their face above, enter a new name, and untick “Link this event”.
                    </p>
                  )}
                  {message && <p role="status" style={{ fontSize: "var(--font-xs)", margin: "4px 0 0 0" }}>{message}</p>}
                </div>
              )}
            </section>
          </div>
        </div>
      </div>

      {/* Full-Screen Image Zoom Modal Overlay */}
      {fullScreenImage && event.snapshot_path && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(0, 0, 0, 0.95)",
            zIndex: 20000,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            cursor: "zoom-out",
            padding: 16,
          }}
          onClick={() => setFullScreenImage(false)}
        >
          <button
            className="btn btn-ghost"
            style={{
              position: "absolute",
              top: 20,
              right: 20,
              color: "#fff",
              background: "rgba(255, 255, 255, 0.15)",
              borderRadius: "50%",
              width: 44,
              height: 44,
              fontSize: "20px",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              zIndex: 20001,
            }}
            onClick={(e) => { e.stopPropagation(); setFullScreenImage(false); }}
            title="Close zoom view (Esc)"
          >
            ✕
          </button>
          <img
            src={viewMode === 'clean'
              ? getSnapshotUrl(event.snapshot_path.replace('.jpg', '_raw.jpg'))
              : getSnapshotUrl(event.snapshot_path)}
            alt="Full scale snapshot"
            onError={(e) => {
              if (viewMode === 'clean') {
                e.currentTarget.src = getSnapshotUrl(event.snapshot_path);
              }
            }}
            style={{
              maxWidth: "96vw",
              maxHeight: "94vh",
              objectFit: "contain",
              borderRadius: "var(--radius-md)",
              boxShadow: "0 0 40px rgba(0, 0, 0, 0.9)",
            }}
          />
          <div style={{
            position: "absolute",
            bottom: 24,
            background: "rgba(10, 16, 28, 0.85)",
            padding: "8px 20px",
            borderRadius: "var(--radius-full)",
            color: "#fff",
            fontSize: "var(--font-sm)",
            border: "1px solid var(--border-accent)",
            backdropFilter: "blur(8px)",
            pointerEvents: "none",
          }}>
            {event.camera_id} • {new Date(event.start_time * 1000).toLocaleString()} • {event.person_name || event.class_name} ({Math.round((event.confidence || 0) * 100)}%)
          </div>
        </div>
      )}
    </>
  );
}
