import React, { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { getMediaUrl } from "../config";

function RegionEditor({ camera, kind, roi, polygon, onSave, onClose }) {
  const dialog = useRef(null);
  const stroke = useRef(null);
  const [points, setPoints] = useState(() => polygon || (roi ? [
    [roi[0], roi[1]], [roi[2], roi[1]], [roi[2], roi[3]], [roi[0], roi[3]],
  ] : []));
  const [mode, setMode] = useState("points");
  const [closed, setClosed] = useState(Boolean(roi));
  const [changed, setChanged] = useState(false);
  const [loading, setLoading] = useState("loading");
  const [version, setVersion] = useState(Date.now);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const outline = points.map(point => point.join(",")).join(" ");
  const area = Math.abs(points.reduce((sum, [x, y], index) => {
    const [nextX, nextY] = points[(index + 1) % points.length];
    return sum + x * nextY - nextX * y;
  }, 0)) / 2;

  useEffect(() => {
    dialog.current.showModal();
  }, []);

  function pointAt(event) {
    const bounds = event.currentTarget.getBoundingClientRect();
    const normalize = (pixel, size) => Number(Math.max(0, Math.min(1, pixel / size)).toFixed(4));
    return [normalize(event.clientX - bounds.left, bounds.width),
      normalize(event.clientY - bounds.top, bounds.height)];
  }

  function extendStroke(event) {
    if (stroke.current?.id !== event.pointerId) return;
    const path = stroke.current.path;
    const point = pointAt(event);
    const last = path.at(-1);
    if (Math.hypot(point[0] - last[0], point[1] - last[1]) < 0.005) return;
    if (path.length >= 256) path.splice(1, 1);
    path.push(point);
    setPoints([...path]);
  }

  function closeOutline() {
    if (area >= 0.0001) setClosed(true);
  }

  async function save() {
    const xs = points.map(([x]) => x);
    const ys = points.map(([, y]) => y);
    const bounds = points.length ? [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] : null;
    setSaving(true);
    setError("");
    try {
      await onSave(bounds, bounds ? points : null);
      onClose();
    } catch (err) {
      setError(err.message);
      setSaving(false);
    }
  }

  return createPortal(
    <dialog ref={dialog} className="region-editor" aria-labelledby="region-editor-title"
      onKeyDown={event => { if (event.key === "Escape") event.stopPropagation(); }}
      onCancel={event => { event.preventDefault(); if (!saving) onClose(); }}>
      <h2 id="region-editor-title">Draw {kind} region · {camera.name || camera.id}</h2>
      <label>Drawing mode{" "}
        <select value={mode} disabled={saving} onChange={event => setMode(event.target.value)}>
          <option value="points">Points</option>
          <option value="freehand">Freehand</option>
        </select>
      </label>
      <p>{mode === "points" ? "Click each corner, then right-click or select Close outline to connect the last point to the first."
        : "Press and drag around the opening, then release to close the outline."}</p>
      <div className="region-frame">
        <img key={version} draggable={false}
          src={getMediaUrl(`/api/v1/cameras/${encodeURIComponent(camera.id)}/frame?live_only=true&t=${version}`)}
          alt={`Current frame from ${camera.name || camera.id}`} hidden={loading !== "ready"}
          onLoad={() => setLoading("ready")} onError={() => setLoading("error")} />
        {loading !== "ready" && <p role="status">{loading === "error"
          ? "Camera frame unavailable. Refresh the frame to try again." : "Loading camera frame…"}</p>}
        {loading === "ready" && <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true"
          onClick={event => {
            if (mode !== "points" || saving) return;
            const point = pointAt(event);
            setPoints(previous => closed ? [point] : previous.length < 256 ? [...previous, point] : previous);
            setClosed(false);
            setChanged(true);
            setError("");
          }}
          onContextMenu={event => {
            event.preventDefault();
            if (mode === "points" && !saving) closeOutline();
          }}
          onPointerDown={event => {
            if (mode !== "freehand" || saving || event.button !== 0 || stroke.current) return;
            event.currentTarget.setPointerCapture(event.pointerId);
            const path = [pointAt(event)];
            stroke.current = { id: event.pointerId, path, previous: points, wasChanged: changed, wasClosed: closed };
            setPoints(path);
            setClosed(true);
            setChanged(true);
            setError("");
          }}
          onPointerMove={extendStroke}
          onPointerUp={event => {
            extendStroke(event);
            if (stroke.current?.id === event.pointerId) stroke.current = null;
          }}
          onLostPointerCapture={event => {
            if (stroke.current?.id !== event.pointerId) return;
            setPoints(stroke.current.previous);
            setChanged(stroke.current.wasChanged);
            setClosed(stroke.current.wasClosed);
            stroke.current = null;
          }}>
          {closed ? <polygon points={outline} vectorEffect="non-scaling-stroke" />
            : <polyline points={outline} vectorEffect="non-scaling-stroke" />}
          {mode === "points" && points.map(([x, y], i) => (
            <circle key={i} cx={x} cy={y} r="0.006" />
          ))}
        </svg>}
      </div>
      {error && <p role="alert">{error}</p>}
      <div className="region-actions">
        <button autoFocus type="button" className="btn btn-secondary" disabled={saving} onClick={() => {
          setLoading("loading");
          setVersion(previous => previous + 1);
        }}>Refresh frame</button>
        {mode === "points" && <button type="button" className="btn btn-secondary" disabled={saving || closed || area < 0.0001}
          onClick={closeOutline}>Close outline</button>}
        <button type="button" className="btn btn-secondary" disabled={saving || !points.length}
          onClick={() => { setPoints([]); setClosed(false); setChanged(true); setError(""); }}>Clear drawing</button>
        <button type="button" className="btn btn-secondary" disabled={saving} onClick={onClose}>Cancel</button>
        <button type="button" className="btn btn-primary"
          disabled={saving || !changed || (points.length ? !closed || area < 0.0001 : !roi)} onClick={save}>
          {saving ? "Saving…" : points.length ? "Save region" : "Remove saved region"}
        </button>
      </div>
    </dialog>, document.body,
  );
}

export default function DoorCameraSettings({ camera, onChange, showToast, kind = "door" }) {
  const [capturing, setCapturing] = useState("");
  const [editing, setEditing] = useState(false);
  const [localCaptured, setLocalCaptured] = useState(null);
  const regionField = `${kind}_state_roi`;
  const polygonField = `${kind}_state_polygon`;
  const notifyField = `${kind}_state_notify`;
  const title = { door: "Door 1", door2: "Door 2", shutter: "Shutter 1", shutter2: "Shutter 2" }[kind];
  const roi = camera[regionField];
  const polygon = camera[polygonField];
  const doorInfo = camera.door_state?.[kind] || (kind === "door" ? camera.door_state : null);
  const serverCaptured = doorInfo?.state === "uncalibrated"
    ? (doorInfo?.captured_states || [])
    : (doorInfo && doorInfo.state !== "not_configured" && doorInfo.state !== "off" ? ["open", "closed"] : []);
  const capturedStates = localCaptured ?? serverCaptured;

  async function post(endpoint, body) {
    const token = localStorage.getItem("token");
    const response = await fetch(`/api/v1/cameras/${encodeURIComponent(camera.id)}/${endpoint}`, {
      method: "POST", credentials: "include",
      headers: { "Content-Type": "application/json", ...(token ? { Authorization: `Bearer ${token}` } : {}) },
      body: JSON.stringify(body),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Request failed");
    return result;
  }

  async function saveRegion(bounds, shape) {
    const fields = { [regionField]: bounds, [polygonField]: shape };
    if (!roi && bounds) fields[notifyField] = true;
    await post("ai-config", fields);
    setLocalCaptured(bounds ? [] : null);
    onChange(fields);
    showToast(bounds ? `${title} region saved. Capture the open and closed references.`
      : `${title} region removed. Monitoring for this opening is off.`, "success");
  }

  async function changeNotifications(enabled) {
    setCapturing("notify");
    try {
      const fields = { [notifyField]: enabled };
      await post("ai-config", fields);
      onChange(fields);
    } catch (error) {
      showToast(error.message, "error");
    } finally {
      setCapturing("");
    }
  }

  async function capture(state) {
    setCapturing(state);
    try {
      const result = await post("door-reference", { state, kind, roi, polygon });
      setLocalCaptured(prev => Array.from(new Set([...(prev ?? serverCaptured), state])));
      showToast(result.complete ? `${title} calibration saved.`
        : `Saved ${state} reference. Capture the other position to finish.`, "success");
    } catch (error) {
      showToast(error.message, "error");
    } finally {
      setCapturing("");
    }
  }

  return (
    <fieldset className="card" style={{ margin: 0 }}>
      <legend>{title} open / close</legend>
      <button type="button" className="btn btn-secondary btn-sm" disabled={Boolean(capturing)}
        onClick={() => setEditing(true)}>{roi ? `Edit or clear ${title} region` : `Draw ${title} region`}</button>
      {editing && <RegionEditor camera={camera} kind={title} roi={roi} polygon={polygon}
        onSave={saveRegion} onClose={() => setEditing(false)} />}
      {roi && <>
        <p className="form-label">
          {capturedStates.includes("open") && capturedStates.includes("closed")
            ? "Both open and closed references are calibrated."
            : capturedStates.length === 1
              ? `${capturedStates[0] === "closed" ? "Closed" : "Open"} reference saved — position the ${kind.startsWith("shutter") ? "shutter" : "door"} ${capturedStates[0] === "closed" ? "open" : "closed"} and capture the remaining position.`
              : "Capture both the open and closed positions after drawing a new region."}
        </p>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          {["open", "closed"].map(state => {
            const done = capturedStates.includes(state);
            return (
              <button key={state} className={`btn btn-sm ${done ? "btn-primary" : "btn-secondary"}`} type="button"
                onClick={() => capture(state)} disabled={Boolean(capturing)}>
                {capturing === state ? "Capturing…" : `${done ? "✓ " : ""}Capture ${state}`}
              </button>
            );
          })}
        </div>
        <p>
          <label><input type="checkbox" checked={Boolean(camera[notifyField])}
            disabled={Boolean(capturing)} onChange={e => changeNotifications(e.target.checked)} />{" "}Notify on open and close</label>
        </p>
        <small>Transitions are recorded in Events while Door &amp; shutter is on in Settings → AI Models.</small>
      </>}
    </fieldset>
  );
}
