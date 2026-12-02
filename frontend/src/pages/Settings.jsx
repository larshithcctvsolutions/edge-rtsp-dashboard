import MonitoringHours from "../components/MonitoringHours";
import React, { useState, useEffect, useCallback } from "react";
import { Link, useSearchParams } from "react-router-dom";
import ErrorBoundary from "../components/ErrorBoundary";
import CameraAIConfigModal from "../components/CameraAIConfigModal";
import DoorCameraSettings from "../components/DoorCameraSettings";

// Module-level cache for instant tab transitions
const settingsCache = {
  cameras: null,
  models: null,
  cameraModels: null,
  detection: null,
  notifications: null,
  systemConfig: null,
  systemHealth: null,
};

function Toast({ message, type, onClose }) {
  useEffect(() => {
    const t = setTimeout(onClose, 4000);
    return () => clearTimeout(t);
  }, [onClose]);
  return (
    <div className={`toast toast--${type}`}>
      {type === "success" ? "✓" : "✕"} {message}
    </div>
  );
}

/* -- Model Feature Card -------------------------------------------- */
function ModelCard({ model, onToggle, onBackendChange, onThresholdChange, onVariantChange, saving }) {
  const categoryColors = {
    security: "var(--accent-red)",
    analytics: "var(--accent-purple)",
    monitoring: "var(--accent-cyan)",
    retail: "var(--accent-yellow)",
    traffic: "var(--accent-blue)",
    transport: "var(--accent-green)",
    general: "var(--accent-blue)",
  };
  const catColor = categoryColors[model.category] || "var(--accent-blue)";
  const serverPct = Math.round((model.confidence_threshold ?? 0.45) * 100);
  const [thresholdPct, setThresholdPct] = useState(serverPct);

  useEffect(() => { setThresholdPct(serverPct); }, [serverPct]);

  // Commit on release/blur only: dragging must not trigger one engine reload per step.
  const commitThreshold = (pct) => {
    const clamped = Math.max(10, Math.min(95, Math.round(pct / 5) * 5));
    setThresholdPct(clamped);
    if (clamped !== serverPct) onThresholdChange?.(model.id, clamped / 100);
  };

  return (
    <div style={{
      padding: "8px 12px",
      background: model.enabled ? "var(--bg-surface-raised)" : "var(--bg-surface)",
      borderRadius: "var(--radius-md)",
      border: `1px solid ${model.enabled ? catColor + "44" : "var(--border-subtle)"}`,
      transition: "all 0.2s ease",
      opacity: model.available ? 1 : 0.5,
      position: "relative",
      overflow: "hidden",
    }}>
      {model.enabled && (
        <div style={{
          position: "absolute", top: 0, left: 0, right: 0, height: 2,
          background: `linear-gradient(90deg, ${catColor}, transparent)`,
        }} />
      )}
      {/* Top Header Row: Icon + Name on Left, Toggle Switch with ON/OFF label on Right */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px", gap: "8px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
          <span style={{ fontSize: 18, flexShrink: 0 }}>{model.icon}</span>
          <span style={{ fontSize: "12.5px", fontWeight: 700, color: "var(--text-primary)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
            {model.name}
          </span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "6px", flexShrink: 0 }}>
          <span
            onClick={() => !saving && (model.available || model.enabled) && onToggle(model.id)}
            style={{
              fontSize: "10px",
              fontWeight: 700,
              color: model.enabled ? "var(--accent-green)" : "var(--text-muted)",
              textTransform: "uppercase",
              cursor: (!saving && model.available) ? "pointer" : "default",
              userSelect: "none",
            }}
          >
            {saving ? "..." : (model.enabled ? "ON" : "OFF")}
          </span>
          <label
            className="toggle"
            style={{
              flexShrink: 0,
              margin: 0,
              width: 36,
              height: 20,
              cursor: (saving || !model.available) ? "not-allowed" : "pointer",
              opacity: (saving || !model.available) ? 0.6 : 1,
            }}
            title={model.enabled ? "Disable model" : "Enable model"}
          >
            <input
              type="checkbox"
              checked={model.enabled}
              disabled={saving || (!model.available && !model.enabled)}
              aria-label={`Enable ${model.name}`}
              onChange={() => onToggle(model.id)}
            />
            <span className="toggle-slider" />
          </label>
        </div>
      </div>

      <p style={{ fontSize: "11px", color: "var(--text-muted)", margin: "0 0 6px 0", lineHeight: 1.35 }}>
        {model.description}
      </p>
      <div style={{ display: "flex", gap: "var(--space-sm)", flexWrap: "wrap", alignItems: "center" }}>
        <span style={{
          padding: "2px 10px", borderRadius: 999, fontSize: "var(--font-xs)", fontWeight: 600,
          background: catColor + "22", color: catColor,
        }}>
          {model.category}
        </span>
        {!model.available && (
          <span style={{
            padding: "2px 10px", borderRadius: 999, fontSize: "var(--font-xs)", fontWeight: 600,
            background: "rgba(239,68,68,0.15)", color: "var(--accent-red)",
          }}>
            {model.camera_calibration ? "Camera calibration required" : "Weight not found"}
          </span>
        )}
        {model.enabled && (
          <span style={{
            padding: "2px 10px", borderRadius: 999, fontSize: "var(--font-xs)", fontWeight: 600,
            background: model.runtime?.backend === 'hailo' ? "rgba(52,211,153,0.15)" : "rgba(96,165,250,0.15)",
            color: model.runtime?.backend === 'hailo' ? "var(--accent-green)" : "var(--accent-blue)",
          }}>
            {model.runtime?.error ? 'Load failed' : model.camera_calibration ? 'CPU' : model.runtime?.backend ? '⚡ ' + model.runtime.backend.toUpperCase() : 'Enabled'}
          </span>
        )}
      </div>

      {/* Variant selector: one runner per slot, backup stays installed */}
      {model.variants?.length > 1 && (
        <div style={{
          marginTop: "var(--space-md)",
          paddingTop: "var(--space-sm)",
          borderTop: "1px solid var(--border-subtle)",
          display: "flex",
          flexDirection: "column",
          gap: 6,
        }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <span style={{ fontSize: "11px", color: "var(--text-muted)", fontWeight: 600, textTransform: "uppercase" }}>
              🧩 Model variant:
            </span>
            <span style={{ fontSize: "10px", color: "var(--text-muted)" }}>one active at a time</span>
          </div>
          <select
            className="form-select"
            value={model.selected_variant || model.default_variant || ""}
            disabled={saving}
            onChange={(e) => onVariantChange?.(model.id, e.target.value)}
            style={{ fontSize: "12px", padding: "6px 8px" }}
          >
            {model.variants.map(variant => (
              <option key={variant.key} value={variant.key} disabled={!variant.available}>
                {variant.label}{variant.recommended ? " ★" : ""}{variant.available ? "" : variant.unavailable_reason ? " (unsupported)" : " (not installed)"}
              </option>
            ))}
          </select>
          {(() => {
            const selected = model.variants.find(v => v.key === model.selected_variant);
            return selected?.description ? (
              <span style={{ fontSize: "11px", color: "var(--text-muted)", lineHeight: 1.35 }}>
                {selected.description}
              </span>
            ) : null;
          })()}
        </div>
      )}

      {model.camera_calibration ? (
        <>
          <div style={{ marginTop: "var(--space-md)", paddingTop: "var(--space-sm)", borderTop: "1px solid var(--border-subtle)" }}>
            <div className="form-label">Variant</div>
            <div>Calibrated region classifier</div>
          </div>
          <div style={{ marginTop: "var(--space-md)", paddingTop: "var(--space-sm)", borderTop: "1px solid var(--border-subtle)" }}>
            <div className="form-label">Device</div>
            <div>CPU</div>
          </div>
          <div style={{ marginTop: "var(--space-md)", paddingTop: "var(--space-sm)", borderTop: "1px solid var(--border-subtle)" }}>
            <div className="form-label">Event confirmation</div>
            <div>Three matching samples after a state change</div>
            <p className="form-label">{model.calibrated_cameras?.length
              ? `Calibrated cameras: ${model.calibrated_cameras.join(", ")}`
              : "No cameras calibrated"}</p>
            <Link to="/ai-analytics" className="btn btn-secondary btn-sm">Configure camera regions</Link>
          </div>
        </>
      ) : <>
      {/* Target Accelerator Selection (Hailo NPU vs CPU) */}
      <div style={{
        marginTop: "var(--space-md)",
        paddingTop: "var(--space-sm)",
        borderTop: "1px solid var(--border-subtle)",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        flexWrap: "wrap",
        gap: "var(--space-xs)"
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ fontSize: "11px", color: "var(--text-muted)", fontWeight: 600, textTransform: "uppercase" }}>
            Device:
          </span>
          <span style={{
            fontSize: "11px",
            fontWeight: 700,
            color: model.active_backend === 'hailo' ? 'var(--accent-green)' : 'var(--text-secondary)'
          }}>
            {model.active_backend === 'hailo' ? '⚡ Hailo NPU' : model.active_backend === 'cpu' ? '💻 CPU' : 'Not loaded'}
          </span>
          {model.validation_backend === 'hailo' && (
            <span className="chip chip--green">Hailo pose validation</span>
          )}
          {!model.supports_hailo && model.validation_backend !== 'hailo' && (
            <span style={{ fontSize: "10px", color: "var(--text-muted)", padding: "1px 6px", background: "rgba(255,255,255,0.05)", borderRadius: "4px" }}>
              CPU Optimized
            </span>
          )}
        </div>

        <div style={{
          display: "inline-flex",
          borderRadius: "6px",
          background: "var(--bg-base)",
          padding: "2px",
          border: "1px solid var(--border-subtle)"
        }}>
          <button
            type="button"
            className="btn btn-sm"
            disabled={saving || !model.supports_hailo}
            onClick={() => {
              if (!model.supports_hailo) {
                alert(`Hailo NPU acceleration is unavailable for "${model.name}".\n\nThis model is designed to run on CPU.`);
                return;
              }
              onBackendChange(model.id, 'hailo');
            }}
            style={{
              padding: "3px 10px",
              fontSize: "11px",
              borderRadius: "4px",
              background: (model.supports_hailo && (model.selected_backend === 'hailo' || (model.selected_backend === 'auto' && model.active_backend === 'hailo'))) ? 'var(--accent-green)' : 'transparent',
              color: (model.supports_hailo && (model.selected_backend === 'hailo' || (model.selected_backend === 'auto' && model.active_backend === 'hailo'))) ? '#000' : 'var(--text-muted)',
              fontWeight: 700,
              border: "none",
              cursor: model.supports_hailo ? "pointer" : "not-allowed",
              opacity: model.supports_hailo ? 1 : 0.35,
            }}
            title={model.supports_hailo ? "Run hardware inference on Hailo-8 NPU (<10ms latency)" : "Model does not have a compiled .hef binary; runs on CPU"}
          >
            ⚡ Hailo
          </button>
          <button
            type="button"
            className="btn btn-sm"
            disabled={saving}
            onClick={() => onBackendChange(model.id, 'cpu')}
            style={{
              padding: "3px 10px",
              fontSize: "11px",
              borderRadius: "4px",
              background: (!model.supports_hailo || model.selected_backend === 'cpu') ? 'var(--accent-blue)' : 'transparent',
              color: (!model.supports_hailo || model.selected_backend === 'cpu') ? '#fff' : 'var(--text-muted)',
              fontWeight: 700,
              border: "none",
              cursor: "pointer",
            }}
            title="Execute on Raspberry Pi 5 CPU cores"
          >
            💻 CPU
          </button>
        </div>
        <div style={{ width: "100%", fontSize: "9.5px", color: "var(--text-muted)", marginTop: 2 }}>
          ⚡ Hailo: Hardware NPU (&lt;10ms latency) • 💻 CPU: Pi 5 host processor
        </div>
      </div>

      {/* Model-Wise Confidence Threshold Configuration */}
      <div style={{
        marginTop: "var(--space-md)",
        paddingTop: "var(--space-sm)",
        borderTop: "1px solid var(--border-subtle)",
        display: "flex",
        flexDirection: "column",
        gap: "6px"
      }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span style={{ fontSize: "11px", color: "var(--text-muted)", fontWeight: 600, textTransform: "uppercase" }}>
            🎯 Confidence Threshold:
          </span>
          <span style={{
            fontSize: "12px",
            fontWeight: 700,
            color: "var(--accent-cyan)",
            background: "rgba(6, 182, 212, 0.12)",
            padding: "1px 8px",
            borderRadius: "4px",
            border: "1px solid rgba(6, 182, 212, 0.25)"
          }}>
            {thresholdPct}%
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)" }}>
          <input
            type="range"
            className="form-range"
            min="10"
            max="95"
            step="5"
            disabled={saving}
            value={thresholdPct}
            onChange={(e) => setThresholdPct(Number(e.target.value))}
            onPointerUp={(e) => commitThreshold(Number(e.currentTarget.value))}
            onKeyUp={(e) => commitThreshold(Number(e.currentTarget.value))}
            onBlur={(e) => commitThreshold(Number(e.currentTarget.value))}
            style={{ flex: 1 }}
            title="Drag slider to adjust minimum detection confidence required to trigger an alert"
          />
          <div style={{ display: "flex", gap: "3px" }}>
            {[30, 45, 60, 75].map(preset => (
              <button
                key={preset}
                type="button"
                className="btn btn-ghost btn-xs"
                disabled={saving}
                onClick={() => commitThreshold(preset)}
                title={`Set threshold to ${preset}%`}
                style={{
                  padding: "1px 5px",
                  fontSize: "10px",
                  borderRadius: "3px",
                  background: thresholdPct === preset ? "var(--accent-blue)" : "rgba(255,255,255,0.05)",
                  color: thresholdPct === preset ? "#fff" : "var(--text-muted)",
                  fontWeight: 600,
                }}
              >
                {preset}%
              </button>
            ))}
          </div>
        </div>
        <div style={{ fontSize: "9.5px", color: "var(--text-muted)", marginTop: 1 }}>
          Minimum confidence to trigger events. Lower = higher sensitivity; Higher = fewer false positives.
        </div>
      </div>
      </>}
    </div>
  );
}

/* -- AI Models Tab ------------------------------------------------- */
function ModelsTab({ showToast }) {
  const [models, setModels] = useState(() => settingsCache.models || []);
  const [modelSearch, setModelSearch] = useState("");
  const [modelView, setModelView] = useState("table");
  const [editingModel, setEditingModel] = useState("");
  const filteredModels = models.filter(model =>
    `${model.name} ${model.id}`.toLowerCase().includes(modelSearch.trim().toLowerCase()));
  const [saving, setSaving] = useState(null);
  const [loading, setLoading] = useState(() => !settingsCache.models);

  const getAuthHeaders = () => {
    const headers = {};
    const t = localStorage.getItem("token");
    if (t) headers["Authorization"] = `Bearer ${t}`;
    return headers;
  };

  const fetchModels = useCallback(() => {
    fetch("/api/v1/models", { headers: getAuthHeaders(), credentials: "include" })
      .then(r => r.json())
      .then(data => {
        if (Array.isArray(data)) {
          setModels(data);
          settingsCache.models = data;
        }
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  useEffect(() => { fetchModels(); }, [fetchModels]);

  const handleToggle = async (modelId) => {
    setSaving(modelId);
    try {
      const res = await fetch(`/api/v1/models/${modelId}/toggle`, {
        method: "POST",
        headers: getAuthHeaders(),
        credentials: "include",
      });
      if (res.status === 401) {
        showToast("Session expired or unauthorized. Please re-login.", "error");
        setTimeout(() => { localStorage.removeItem("token"); window.location.reload(); }, 1200);
        return;
      }
      const data = await res.json();
      if (res.ok) {
        showToast(`${modelId} ${data.enabled ? "enabled" : "disabled"}!`, "success");
        fetchModels();
      } else {
        showToast(data.detail || "Toggle failed", "error");
      }
    } catch {
      showToast("Network error", "error");
    }
    setSaving(null);
  };

  const handleBackendChange = async (modelId, backend) => {
    setSaving(modelId);
    try {
      const res = await fetch(`/api/v1/models/${modelId}/backend`, {
        method: "PUT",
        headers: { ...getAuthHeaders(), "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify({ backend }),
      });
      if (res.status === 401) {
        showToast("Session expired or unauthorized. Please re-login.", "error");
        setTimeout(() => { localStorage.removeItem("token"); window.location.reload(); }, 1200);
        return;
      }
      const data = await res.json();
      if (res.ok) {
        showToast(`${modelId} accelerator set to ${backend.toUpperCase()}!`, "success");
        fetchModels();
      } else {
        showToast(data.detail || "Backend update failed", "error");
      }
    } catch {
      showToast("Network error", "error");
    }
    setSaving(null);
  };

  const handleVariantChange = async (modelId, variant) => {
    setSaving(modelId);
    try {
      const res = await fetch(`/api/v1/models/${modelId}/variant`, {
        method: "PUT",
        headers: { ...getAuthHeaders(), "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify({ variant }),
      });
      if (res.status === 401) {
        showToast("Session expired or unauthorized. Please re-login.", "error");
        setTimeout(() => { localStorage.removeItem("token"); window.location.reload(); }, 1200);
        return;
      }
      const data = await res.json();
      if (res.ok) {
        showToast(data.message || "Model variant updated", "success");
        fetchModels();
      } else {
        showToast(data.detail || "Variant update failed", "error");
      }
    } catch {
      showToast("Network error", "error");
    }
    setSaving(null);
  };

  const handleThresholdChange = async (modelId, threshold) => {
    setModels(prev => prev.map(m => m.id === modelId ? { ...m, confidence_threshold: threshold } : m));
    try {
      const res = await fetch(`/api/v1/models/${modelId}/threshold`, {
        method: "PUT",
        headers: { ...getAuthHeaders(), "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify({ confidence_threshold: threshold }),
      });
      if (res.ok) {
        showToast(`${modelId} threshold set to ${Math.round(threshold * 100)}%!`, "success");
      } else {
        const err = await res.json();
        showToast(err.detail || "Threshold update failed", "error");
        fetchModels();
      }
    } catch {
      showToast("Network error updating threshold", "error");
      fetchModels();
    }
  };


  if (loading) return <div className="spinner" style={{ margin: "var(--space-xl) auto" }} />;

  return (
    <div>
      <div style={{ marginBottom: "10px" }}>
        <h3 style={{ fontSize: "14px", fontWeight: 700, color: "var(--text-primary)", margin: "0 0 2px 0" }}>
          AI Detection Models
        </h3>
        <p style={{ fontSize: "11px", color: "var(--text-muted)", margin: 0 }}>
          Enable or disable detection models, configure thresholds, choose hardware accelerator (⚡ Hailo NPU or 💻 CPU), and switch variants.
        </p>
      </div>

      {/* Summary bar */}
      <div style={{
        padding: "6px 12px",
        background: "var(--bg-surface-raised)",
        borderRadius: "var(--radius-md)",
        border: "1px solid var(--border-subtle)",
        marginBottom: "10px",
        display: "flex", gap: "20px", flexWrap: "wrap", alignItems: "center"
      }}>
        <div style={{ display: "flex", alignItems: "baseline", gap: 6 }}>
          <div style={{ fontSize: "16px", fontWeight: 800, color: "var(--accent-green)" }}>
            {models.filter(m => m.enabled).length}
          </div>
          <div style={{ fontSize: "10.5px", color: "var(--text-muted)", textTransform: "uppercase" }}>Active</div>
        </div>
        <div style={{ display: "flex", alignItems: "baseline", gap: 6 }}>
          <div style={{ fontSize: "16px", fontWeight: 800, color: "var(--text-primary)" }}>
            {models.filter(m => m.available).length}
          </div>
          <div style={{ fontSize: "10.5px", color: "var(--text-muted)", textTransform: "uppercase" }}>Available</div>
        </div>
        <div style={{ display: "flex", alignItems: "baseline", gap: 6 }}>
          <div style={{ fontSize: "16px", fontWeight: 800, color: "var(--text-secondary)" }}>
            {models.length}
          </div>
          <div style={{ fontSize: "10.5px", color: "var(--text-muted)", textTransform: "uppercase" }}>Total Models</div>
        </div>
      </div>

      <div className="workspace-list">
        <div className="workspace-toolbar">
          <label>Search models <input className="form-input" type="search" value={modelSearch}
            onChange={event => setModelSearch(event.target.value)} placeholder="Name or model ID" /></label>
          <div className="workspace-segments" role="group" aria-label="Model catalog view">
            {["table", "cards"].map(view => <button type="button" key={view} aria-pressed={modelView === view}
              onClick={() => setModelView(view)}>{view === "table" ? "Table" : "Cards"}</button>)}
          </div>
          <Link to="/ai-analytics" className="btn btn-secondary btn-sm">Per-camera AI rules</Link>
        </div>
        {modelView === "table" ? <div className="lcs-table-wrap"><table className="lcs-table model-catalog-table">
          <thead><tr><th>Model</th><th>Status</th><th>Runtime</th><th>Confidence threshold</th><th>Variant</th><th>Actions</th></tr></thead>
          <tbody>{filteredModels.map(model => <React.Fragment key={model.id}>
            <tr>
              <th scope="row">{model.name}</th>
              <td>{model.runtime?.error ? "Unavailable" : model.enabled ? "Enabled" : "Disabled"}</td>
              <td>{model.active_backend?.toUpperCase() || "Not loaded"}
                {model.validation_backend === "hailo" && " · Hailo pose validation"}</td>
              <td>{!model.camera_calibration && Number.isFinite(model.confidence_threshold)
                ? `${Math.round(model.confidence_threshold * 100)}%` : "—"}</td>
              <td>{model.variants?.find?.(variant => variant.key === model.active_variant)?.label
                || model.active_variant?.replaceAll("_", " ") || "—"}</td>
              <td><button type="button" className="btn btn-secondary btn-sm" aria-expanded={editingModel === model.id}
                onClick={() => setEditingModel(editingModel === model.id ? "" : model.id)}>
                {editingModel === model.id ? "Hide settings" : "Configure"}
              </button></td>
            </tr>
            {editingModel === model.id && <tr><td colSpan={6}><ModelCard model={model}
              onToggle={handleToggle} onBackendChange={handleBackendChange} onThresholdChange={handleThresholdChange}
              onVariantChange={handleVariantChange} saving={saving === model.id} /></td></tr>}
          </React.Fragment>)}</tbody>
        </table></div> : <div className="workspace-model-cards">
          {filteredModels.map(model => <ModelCard key={model.id} model={model} onToggle={handleToggle}
            onBackendChange={handleBackendChange} onThresholdChange={handleThresholdChange}
            onVariantChange={handleVariantChange} saving={saving === model.id} />)}
        </div>}
        {!filteredModels.length && <p>No models match this search.</p>}
      </div>

      <div style={{
        padding: "var(--space-lg)",
        background: "rgba(96,165,250,0.05)",
        border: "1px solid rgba(96,165,250,0.2)",
        borderRadius: "var(--radius-md)",
        fontSize: "var(--font-sm)",
        color: "var(--text-muted)",
      }}>
        💡 <strong>Note:</strong> Model changes apply immediately. A service restart is recommended
        for changes to take full effect on resource-constrained edge devices.
      </div>
    </div>
  );
}

/* -- Cameras Tab --------------------------------------------------- */
function CamerasTab({ cameras, setCameras, showToast, loading }) {
  const [saving, setSaving] = useState(false);
  const [cameraModels, setCameraModels] = useState(() => settingsCache.cameraModels || []);
  const [aiConfigModalCamId, setAiConfigModalCamId] = useState(null);
  const [expandedCams, setExpandedCams] = useState({});
  const [cameraSearch, setCameraSearch] = useState("");
  const [cameraStatus, setCameraStatus] = useState("all");
  const [draftCameraIds, setDraftCameraIds] = useState([]);
  const query = cameraSearch.trim().toLowerCase();
  const visibleCameras = cameras.map((cam, idx) => ({ cam, idx })).filter(({ cam }) =>
    (cameraStatus === "all" || Boolean(cam.enabled) === (cameraStatus === "enabled")) &&
    [cam.id, cam.name].some(value => (value || "").toLowerCase().includes(query)));

  const toggleExpanded = (id) => {
    setExpandedCams(prev => ({ ...prev, [id]: !prev[id] }));
  };

  useEffect(() => {
    if (!settingsCache.cameraModels) {
      fetch('/api/v1/models').then(r => r.json()).then(d => {
        if (Array.isArray(d)) {
          setCameraModels(d);
          settingsCache.cameraModels = d;
        }
      }).catch(() => {});
    }
  }, []);

  const updateCamera = (idx, field, value) => {
    const updated = [...cameras];
    updated[idx] = { ...updated[idx], [field]: value };
    setCameras(updated);
  };

  const addCamera = (e) => {
    e?.preventDefault?.();
    const maxNum = cameras.reduce((max, c) => {
      const match = String(c?.id || "").match(/^CAM(\d+)$/i);
      return match ? Math.max(max, parseInt(match[1], 10)) : max;
    }, 0);
    const id = `CAM${String(maxNum + 1).padStart(2, "0")}`;
    const newCam = {
      id,
      name: "",
      rtsp_url: "",
      enabled: true,
      processing_fps: 5,
      zones: [],
      tripwires: [],
      monitoring: { enabled: false, timezone: "Asia/Kolkata", windows: [] },
      model_ids: null,
      allowed_classes: null,
      night_mode: "auto",
      day_person_confidence: null,
      night_person_confidence: null,
      min_person_height_ratio: 0,
      max_person_aspect_ratio: 0,
    };
    setCameraSearch("");
    setCameraStatus("all");
    setDraftCameraIds(previous => [...previous, id]);
    setCameras([...cameras, newCam]);
  };

  const removeCamera = async (idx, e) => {
    e?.preventDefault?.();
    const cam = cameras[idx];
    if (!cam) return;
    if (draftCameraIds.includes(cam.id)) {
      setCameras(cameras.filter((_, index) => index !== idx));
      setDraftCameraIds(previous => previous.filter(id => id !== cam.id));
      return;
    }
    if (confirm(`Delete camera "${cam.name || cam.id}"? This will immediately remove it from all monitoring feeds.`)) {
      setSaving(true);
      try {
        const authH = {};
        const t = localStorage.getItem("token");
        if (t) authH["Authorization"] = `Bearer ${t}`;

        const res = await fetch(`/api/v1/config/cameras/${encodeURIComponent(cam.id)}`, {
          method: "DELETE",
          headers: authH,
          credentials: "include",
        });
        if (res.ok) {
          const updated = cameras.filter((_, i) => i !== idx);
          setCameras(updated);
          showToast(`Camera ${cam.name || cam.id} deleted successfully!`, "success");
        } else {
          // Fallback to updating full list via PUT
          const updated = cameras.filter((_, i) => i !== idx);
          const putRes = await fetch("/api/v1/config/cameras", {
            method: "PUT",
            headers: { ...authH, "Content-Type": "application/json" },
            credentials: "include",
            body: JSON.stringify(updated),
          });
          if (putRes.ok) {
            setCameras(updated);
            showToast(`Camera ${cam.name || cam.id} deleted!`, "success");
          } else {
            showToast("Failed to delete camera", "error");
          }
        }
      } catch {
        showToast("Network error while deleting camera", "error");
      } finally {
        setSaving(false);
      }
    }
  };

  const save = async (e) => {
    e?.preventDefault?.();
    for (let i = 0; i < cameras.length; i++) {
      const c = cameras[i];
      if (!c.id?.trim()) {
        showToast(`Camera #${i + 1} must have a valid Camera ID`, "error");
        return;
      }
      if (!c.name?.trim()) {
        showToast(`Camera "${c.id}" must have a name`, "error");
        return;
      }
      if (!c.rtsp_url?.trim()) {
        showToast(`Camera "${c.name || c.id}" must have an RTSP URL`, "error");
        return;
      }
    }
    const ids = cameras.map(c => c.id.trim());
    const duplicates = ids.filter((id, idx) => ids.indexOf(id) !== idx);
    if (duplicates.length > 0) {
      showToast(`Duplicate camera ID found: ${duplicates[0]}`, "error");
      return;
    }

    setSaving(true);
    try {
      const authH = {};
      const t = localStorage.getItem("token");
      if (t) authH["Authorization"] = `Bearer ${t}`;

      const res = await fetch("/api/v1/config/cameras", {
        method: "PUT",
        headers: { ...authH, "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify(cameras),
      });
      const data = await res.json();
      if (res.ok) {
        setDraftCameraIds([]);
        showToast("Cameras saved and live pipelines updated!", "success");
        try {
          const fetchRes = await fetch("/api/v1/config/cameras", {
            headers: authH,
            credentials: "include",
          });
          if (fetchRes.ok) {
            const fresh = await fetchRes.json();
            if (Array.isArray(fresh)) setCameras(fresh);
          }
        } catch {}
      } else {
        const msg = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
        showToast(msg || "Save failed", "error");
      }
    } catch {
      showToast("Network error", "error");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "var(--space-xl)", flexWrap: "wrap", gap: "var(--space-md)" }}>
        <div>
          <h3 style={{ fontSize: "var(--font-lg)", fontWeight: 600, color: "var(--text-primary)", margin: 0 }}>Camera Management</h3>
          <p style={{ fontSize: "var(--font-sm)", color: "var(--text-muted)", margin: 0, marginTop: 4 }}>Add, edit, or remove RTSP camera sources</p>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)", flexWrap: "wrap" }}>
          <Link to="/ai-analytics" className="btn btn-secondary btn-sm">AI detection rules</Link>
          <button type="button" className="btn btn-secondary btn-sm" onClick={addCamera}>+ Add Camera</button>
          <button type="button" className="btn btn-primary btn-sm" onClick={save} disabled={saving}>
            {saving ? <span className="spinner" style={{ width: 14, height: 14, marginRight: 6 }} /> : null}
            Save Cameras
          </button>
        </div>
      </div>

      <dl className="camera-management-metrics">
        <div><dt>Configured</dt><dd>{cameras.length}</dd></div>
        <div><dt>Enabled</dt><dd>{cameras.filter(camera => camera.enabled).length}</dd></div>
        <div><dt>Disabled</dt><dd>{cameras.filter(camera => !camera.enabled).length}</dd></div>
      </dl>
      <div className="workspace-list">
        <div className="workspace-toolbar">
          <label>Search cameras <input className="form-input" type="search" value={cameraSearch}
            onChange={event => setCameraSearch(event.target.value)} placeholder="Name or camera ID" /></label>
          <label>Status <select className="form-select" value={cameraStatus} onChange={event => setCameraStatus(event.target.value)}>
            <option value="all">All statuses</option><option value="enabled">Enabled</option><option value="disabled">Disabled</option>
          </select></label>
          <span>{visibleCameras.length} of {cameras.length} cameras</span>
        </div>
        <div className="lcs-table-wrap"><table className="lcs-table camera-management-table">
          <thead><tr><th scope="col">Camera ID</th><th scope="col">Name</th><th scope="col">RTSP source</th>
            <th scope="col">Processing FPS</th><th scope="col">Status</th><th scope="col">Actions</th></tr></thead>
          <tbody>
          {visibleCameras.map(({ cam, idx }) => {
            const isExpanded = !!expandedCams[cam.id];
            return <React.Fragment key={cam.id || idx}>
              <tr>
                <th scope="row">{cam.id}</th>
                <td><input className="form-input" aria-label={`Name for ${cam.id}`} value={cam.name}
                  onChange={event => updateCamera(idx, "name", event.target.value)} /></td>
                <td><input className="form-input" aria-label={`RTSP source for ${cam.id}`} value={cam.rtsp_url}
                  autoComplete="off" spellCheck={false} placeholder="rtsp://host/stream"
                  onChange={event => updateCamera(idx, "rtsp_url", event.target.value)} /></td>
                <td><input className="form-input camera-fps" type="number" min="1" max="30" value={cam.processing_fps || 5}
                  aria-label={`Processing FPS for ${cam.id}`}
                  onChange={event => updateCamera(idx, "processing_fps", parseInt(event.target.value, 10) || 5)} /></td>
                <td><label className="camera-enabled"><input type="checkbox" checked={Boolean(cam.enabled)}
                  aria-label={`Enable ${cam.id}`} onChange={event => updateCamera(idx, "enabled", event.target.checked)} />
                  {cam.enabled ? "Enabled" : "Disabled"}</label></td>
                <td><div className="workspace-row-actions">
                  <button type="button" className="btn btn-secondary btn-sm" disabled={draftCameraIds.includes(cam.id)}
                    onClick={() => setAiConfigModalCamId(cam.id)}>AI Rules</button>
                  <button type="button" className="btn btn-ghost btn-sm" aria-expanded={isExpanded}
                    onClick={() => toggleExpanded(cam.id)}>{isExpanded ? "Hide settings" : "Tune"}</button>
                  <button type="button" className="btn btn-ghost btn-sm" onClick={event => removeCamera(idx, event)}>Remove</button>
                </div></td>
              </tr>
              {isExpanded && <tr className="camera-tuning-row"><td colSpan={6}>

                <div
                  style={{
                    padding: "12px 16px",
                    background: "rgba(0, 0, 0, 0.25)",
                    borderTop: "1px solid var(--border-subtle)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 12,
                    animation: "fade-in 0.2s ease",
                  }}
                >
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))", gap: 12 }}>
                    <div className="form-group" style={{ margin: 0 }}>
                      <label className="form-label" style={{ fontSize: "11px" }}>Day / Night Mode</label>
                      <select
                        className="form-select"
                        style={{ fontSize: "12px", padding: "4px 8px", height: 30 }}
                        value={cam.night_mode || "auto"}
                        onChange={e => updateCamera(idx, "night_mode", e.target.value)}
                      >
                        <option value="auto">Auto (frame brightness / IR)</option>
                        <option value="day">Always day</option>
                        <option value="night">Always night / IR</option>
                      </select>
                    </div>

                    {["day", "night"].map(mode => {
                      const field = `${mode}_person_confidence`;
                      return (
                        <label key={mode} className="form-label">
                          {mode === "day" ? "Day" : "Night"} person confidence (%)
                          <input className="form-input" type="number" min="0" max="100" step="0.1"
                            placeholder="Use AI Models default"
                            value={cam[field] == null ? "" : Number((cam[field] * 100).toFixed(2))}
                            onChange={e => updateCamera(idx, field, e.target.value === "" ? null : Number(e.target.value) / 100)} />
                        </label>
                      );
                    })}

                    <div className="form-group" style={{ margin: 0 }}>
                      <label className="form-label" style={{ fontSize: "11px" }}>
                        Min Person Height: {Math.round((cam.min_person_height_ratio || 0) * 100)}%
                      </label>
                      <input
                        type="range" className="form-range" min="0" max="80" step="5"
                        value={Math.round((cam.min_person_height_ratio || 0) * 100)}
                        onChange={e => updateCamera(idx, "min_person_height_ratio", parseInt(e.target.value) / 100)}
                      />
                    </div>
                  </div>

                  {["door", "door2", "shutter", "shutter2"].map(kind => <DoorCameraSettings key={kind} kind={kind}
                    camera={cam} onChange={fields => setCameras(previous => previous.map(entry =>
                      entry.id === cam.id ? { ...entry, ...fields } : entry))} showToast={showToast} />)}

                  {/* Model Selection Override */}
                  <div style={{ background: "rgba(0,0,0,0.15)", padding: "8px 12px", borderRadius: "var(--radius-sm)", border: "1px solid var(--border-subtle)" }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                      <span style={{ fontSize: "11px", fontWeight: 600, color: "var(--text-secondary)" }}>
                        Per-Camera Detection Models
                      </span>
                      <label style={{ fontSize: "11px", display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                        <input
                          type="checkbox"
                          checked={cam.model_ids == null}
                          onChange={e => updateCamera(idx, 'model_ids', e.target.checked ? null : cameraModels.filter(m => m.enabled && !m.camera_calibration).map(m => m.id))}
                        />
                        <span>Use Global Model Selection</span>
                      </label>
                    </div>
                    {cam.model_ids != null && (
                      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                        {cameraModels.filter(m => !m.camera_calibration).map(m => (
                          <label key={m.id} style={{
                            display: "inline-flex",
                            alignItems: "center",
                            gap: 4,
                            padding: "2px 8px",
                            background: cam.model_ids.includes(m.id) ? "rgba(59, 130, 246, 0.2)" : "rgba(255,255,255,0.03)",
                            border: `1px solid ${cam.model_ids.includes(m.id) ? "rgba(59, 130, 246, 0.4)" : "rgba(255,255,255,0.08)"}`,
                            borderRadius: 4,
                            fontSize: "11px",
                            cursor: "pointer",
                          }}>
                            <input
                              type="checkbox"
                              checked={cam.model_ids.includes(m.id)}
                              disabled={!m.available && !cam.model_ids.includes(m.id)}
                              onChange={e => updateCamera(idx, 'model_ids', e.target.checked ? [...cam.model_ids, m.id] : cam.model_ids.filter(id => id !== m.id))}
                            />
                            <span>{m.name}</span>
                          </label>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Monitoring Hours Override */}
                  <div style={{ background: "rgba(0,0,0,0.15)", padding: "8px 12px", borderRadius: "var(--radius-sm)", border: "1px solid var(--border-subtle)" }}>
                    <div style={{ fontSize: "11px", fontWeight: 600, color: "var(--text-secondary)", marginBottom: 6 }}>
                      Monitoring Schedule
                    </div>
                    <MonitoringHours value={cam.monitoring} onChange={value => updateCamera(idx, "monitoring", value)} />
                  </div>
                </div>
              </td></tr>}
            </React.Fragment>;
          })}
          </tbody>
        </table></div>
        {!loading && cameras.length > 0 && !visibleCameras.length && <p>No cameras match these filters.</p>}
      </div>

      {loading ? (
        <div style={{ textAlign: "center", padding: "var(--space-3xl)", color: "var(--text-muted)" }}>
          <span className="spinner" style={{ width: 28, height: 28, marginBottom: "var(--space-md)" }} />
          <div>Loading cameras from Pi...</div>
        </div>
      ) : cameras.length === 0 ? (
        <div style={{ textAlign: "center", padding: "var(--space-3xl)", color: "var(--text-muted)" }}>
          No cameras configured. Click "Add Camera" to get started.
        </div>
      ) : null}

      <div style={{ display: "flex", justifyContent: "flex-end", marginTop: "var(--space-xl)" }}>
        <button type="button" className="btn btn-primary" onClick={save} disabled={saving}>
          {saving ? <span className="spinner" /> : null}
          Save Cameras
        </button>
      </div>

      {aiConfigModalCamId !== null && (
        <CameraAIConfigModal
          initialCameraId={aiConfigModalCamId}
          initialView="camera_rules"
          onClose={() => setAiConfigModalCamId(null)}
          onSaved={() => {
            fetch("/api/v1/config/cameras")
              .then(r => r.json())
              .then(data => { if (Array.isArray(data)) setCameras(data); })
              .catch(() => {});
          }}
        />
      )}
    </div>
  );
}

/* -- AI Detection Tab ---------------------------------------------- */
function DetectionTab({ showToast, onNavigateToModels }) {
  const [config, setConfig] = useState(() => settingsCache.detection || null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(false);

  const fetchConfig = () => {
    setError(false);
    fetch("/api/v1/config/detection")
      .then(r => {
        if (!r.ok) throw new Error("Failed to load");
        return r.json();
      })
      .then(data => {
        setConfig(data);
        settingsCache.detection = data;
      })
      .catch(() => setError(true));
  };

  useEffect(() => {
    fetchConfig();
  }, []);

  const save = async () => {
    setSaving(true);
    try {
      const res = await fetch("/api/v1/config/detection", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(config),
      });
      if (res.ok) showToast("Event rules saved. Hardware changes may require a restart.", "success");
      else showToast("Save failed", "error");
    } catch {
      showToast("Network error", "error");
    }
    setSaving(false);
  };

  if (error) {
    return (
      <div style={{ textAlign: "center", padding: "var(--space-2xl)", color: "var(--accent-red)" }}>
        <p>Failed to load AI & Detection settings from Pi.</p>
        <button className="btn btn-secondary btn-sm" onClick={fetchConfig} style={{ marginTop: "var(--space-md)" }}>
          ⟳ Retry
        </button>
      </div>
    );
  }

  if (!config) return <div className="spinner" style={{ margin: "var(--space-xl) auto" }} />;

  return (
    <div>
      <div style={{ marginBottom: "8px" }}>
        <h3 style={{ fontSize: "14px", fontWeight: 700, color: "var(--text-primary)", margin: "0 0 2px 0" }}>Event rules</h3>
        <p style={{ fontSize: "11px", color: "var(--text-muted)", margin: 0 }}>Tracking, recognition, confirmation, and repeat-event rules.</p>
      </div>

      {/* Centralized Thresholds Notice Banner */}
      <div style={{
        padding: "10px 14px",
        background: "rgba(6, 182, 212, 0.08)",
        borderRadius: "var(--radius-md)",
        border: "1px solid rgba(6, 182, 212, 0.25)",
        marginBottom: "10px",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: "12px",
        flexWrap: "wrap",
      }}>
        <div style={{ minWidth: 260, flex: 1 }}>
          <div style={{ fontSize: "12.5px", fontWeight: 700, color: "var(--accent-cyan)", display: "flex", alignItems: "center", gap: 6 }}>
            <span>🎯</span> Detection Thresholds Centralized in AI Models
          </div>
          <p style={{ margin: "3px 0 0", fontSize: "11px", color: "var(--text-secondary)", lineHeight: 1.4 }}>
            Use <strong>AI Models</strong> for device-wide detection confidence. Use <strong>Cameras → Tune</strong> for one camera’s day and night person overrides.
          </p>
        </div>
        {onNavigateToModels && (
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={onNavigateToModels}
            style={{ fontSize: "11.5px", padding: "5px 12px", whiteSpace: "nowrap", border: "1px solid var(--accent-cyan)", color: "var(--accent-cyan)" }}
            title="Switch to AI Models tab to tune confidence thresholds"
          >
            🧠 Open AI Models Tab ➔
          </button>
        )}
      </div>

      {/* Inference Backend */}
      <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", marginBottom: "8px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px" }}>
          <div>
            <span style={{ fontSize: "12px", fontWeight: 600, color: "var(--text-primary)" }}>Inference Backend</span>
            <div style={{ fontSize: "10.5px", color: "var(--text-muted)" }}>Select global hardware accelerator runtime for camera streams</div>
          </div>
          <select className="form-select" style={{ width: "auto", minWidth: 200, padding: "2px 8px", fontSize: "11px" }} value={config.inference.backend} onChange={e => setConfig({ ...config, inference: { ...config.inference, backend: e.target.value } })}>
            <option value="auto">Auto (Hailo NPU → CPU fallback)</option>
            <option value="hailo">Hailo NPU Only</option>
            <option value="cpu">CPU Only (YOLOv8/YOLOv5)</option>
          </select>
        </div>
      </div>

      <div className="lcs-panel" style={{ padding: "8px 12px", margin: "0 0 8px 0" }}>
        <label style={{ fontSize: "11px", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span>Background analysis CPU budget:</span>
          <span style={{ fontWeight: 700, color: "var(--accent-cyan)" }}>{config.inference.cpu_feature_budget_percent ?? 50}%</span>
        </label>
        <input type="range" className="form-range" min="10" max="100" step="10" value={config.inference.cpu_feature_budget_percent ?? 50} onChange={e => setConfig({...config,inference:{...config.inference,cpu_feature_budget_percent:Number(e.target.value)}})} />
        <div style={{ fontSize: "10px", color: "var(--text-muted)", marginTop: 2 }}>Cap CPU core usage for background secondary neural feature extraction.</div>
      </div>

      {/* Person & Vehicle Activation & Class Filtering */}
      <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", marginBottom: "8px" }}>
        <div style={{ fontSize: "12px", fontWeight: 600, color: "var(--text-primary)", marginBottom: "8px" }}>
          Base Object Classification & Classes <span style={{ fontSize: "10.5px", fontWeight: 400, color: "var(--text-muted)" }}>(Person & Vehicle)</span>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "12px" }}>
          {/* Person */}
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px" }}>
              <div>
                <span style={{ fontWeight: 600, color: "var(--text-primary)", fontSize: "11px" }}>👤 Person Detection</span>
                <div style={{ fontSize: "10px", color: "var(--text-muted)" }}>Enable/disable human tracking</div>
              </div>
              <label className="toggle" style={{ width: 34, height: 18 }}>
                <input type="checkbox" checked={config.detection.person.enabled} onChange={e => setConfig({ ...config, detection: { ...config.detection, person: { ...config.detection.person, enabled: e.target.checked } } })} />
                <span className="toggle-slider" />
              </label>
            </div>
          </div>

          {/* Vehicle */}
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px" }}>
              <div>
                <span style={{ fontWeight: 600, color: "var(--text-primary)", fontSize: "11px" }}>🚗 Vehicle Detection</span>
                <div style={{ fontSize: "10px", color: "var(--text-muted)" }}>Enable/disable vehicle tracking</div>
              </div>
              <label className="toggle" style={{ width: 34, height: 18 }}>
                <input type="checkbox" checked={config.detection.vehicle.enabled} onChange={e => setConfig({ ...config, detection: { ...config.detection, vehicle: { ...config.detection.vehicle, enabled: e.target.checked } } })} />
                <span className="toggle-slider" />
              </label>
            </div>
            {config.detection.vehicle.classes && (
              <div style={{ marginTop: "4px" }}>
                <div style={{ fontSize: "10px", color: "var(--text-muted)", marginBottom: 4 }}>Active Vehicle Classes:</div>
                <div style={{ display: "flex", gap: "4px", flexWrap: "wrap" }}>
                  {["car", "motorcycle", "truck", "bus", "bicycle"].map(cls => {
                    const active = config.detection.vehicle.classes?.includes(cls);
                    return (
                      <button
                        key={cls}
                        className={`chip ${active ? "chip--blue" : "chip--gray"}`}
                        style={{ cursor: "pointer", padding: "1px 6px", fontSize: "10px" }}
                        title={`Click to ${active ? "disable" : "enable"} ${cls} detection`}
                        onClick={() => {
                          const classes = active
                            ? config.detection.vehicle.classes.filter(c => c !== cls)
                            : [...(config.detection.vehicle.classes || []), cls];
                          setConfig({ ...config, detection: { ...config.detection, vehicle: { ...config.detection.vehicle, classes } } });
                        }}
                      >
                        {cls}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Biometric Identity Guard */}
      <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", marginBottom: "8px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px" }}>
          <div>
            <span style={{ fontWeight: 600, color: "var(--text-primary)", fontSize: "11px" }}>
              👤 Strict Biometric Verification Precedence
            </span>
            <div style={{ fontSize: "10px", color: "var(--text-muted)", marginTop: 2, maxWidth: "500px", lineHeight: 1.4 }}>
              Requires biometric facial confirmation before naming a tracked person. Body silhouette and clothing profiles are treated strictly as advisory candidates and cannot label strangers as enrolled names without facial verification.
            </div>
          </div>
          <span className="chip chip--green" style={{ fontSize: "10px", padding: "2px 7px", fontWeight: 700 }}>
            ENFORCED
          </span>
        </div>
      </div>

      {/* Tracking & Events */}
      <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", marginBottom: "8px" }}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "12px" }}>
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px" }}>
              <span style={{ fontWeight: 600, color: "var(--text-primary)", fontSize: "11px" }}>Object Tracking</span>
              <label className="toggle" style={{ width: 34, height: 18 }}>
                <input type="checkbox" checked={config.tracking.enabled} onChange={e => setConfig({ ...config, tracking: { ...config.tracking, enabled: e.target.checked } })} />
                <span className="toggle-slider" />
              </label>
            </div>
            <label className="form-label" style={{ fontSize: "10.5px" }}>Lost Timeout: {config.tracking.lost_timeout_seconds}s</label>
            <input
              type="range" className="form-range" min="1" max="30" step="1"
              value={config.tracking.lost_timeout_seconds}
              onChange={e => setConfig({ ...config, tracking: { ...config.tracking, lost_timeout_seconds: parseInt(e.target.value) } })}
            />
          </div>
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px" }}>
              <span style={{ fontWeight: 600, color: "var(--text-primary)", fontSize: "11px" }}>Event Confirmation</span>
              <span style={{ fontSize: "10.5px", color: "var(--accent-cyan)", fontWeight: 700 }}>{config.events.confirmation_frames} frames</span>
            </div>
            <label className="form-label" style={{ fontSize: "10.5px" }}>Confirmation Frames</label>
            <input
              type="range" className="form-range" min="1" max="15" step="1"
              value={config.events.confirmation_frames}
              onChange={e => setConfig({ ...config, events: { ...config.events, confirmation_frames: parseInt(e.target.value) } })}
            />
          </div>
        </div>
      </div>

      {/* Cross-Camera Person Deduplication (ReID) */}
      <div style={{
        padding: "8px 12px",
        background: "var(--bg-surface-raised)",
        borderRadius: "var(--radius-md)",
        border: "1px solid var(--border-subtle)",
        marginBottom: "8px",
        position: "relative",
        overflow: "hidden"
      }}>
        <div style={{
          position: "absolute", top: 0, left: 0, right: 0, height: 2,
          background: "linear-gradient(90deg, var(--accent-cyan), var(--accent-blue))"
        }} />

        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px", flexWrap: "wrap", gap: "6px" }}>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-primary)" }}>
                👥 One Person One Alert (ReID)
              </span>
              <span style={{
                padding: "1px 6px",
                borderRadius: "999px",
                fontSize: "10px",
                fontWeight: 700,
                background: (config.events?.cross_camera_deduplication ?? true) ? "rgba(52,211,153,0.15)" : "rgba(255,255,255,0.06)",
                color: (config.events?.cross_camera_deduplication ?? true) ? "var(--accent-green)" : "var(--text-muted)"
              }}>
                {(config.events?.cross_camera_deduplication ?? true) ? "ACTIVE" : "DISABLED"}
              </span>
            </div>
          </div>

          <label className="toggle" style={{ margin: 0, width: 34, height: 18 }}>
            <input
              type="checkbox"
              checked={config.events?.cross_camera_deduplication ?? true}
              onChange={e => setConfig({
                ...config,
                events: {
                  ...config.events,
                  cross_camera_deduplication: e.target.checked
                }
              })}
            />
            <span className="toggle-slider" />
          </label>
        </div>

        {/* Settings grid */}
        <div style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
          gap: "8px 12px",
          marginTop: "6px",
          paddingTop: "6px",
          borderTop: "1px solid var(--border-subtle)",
          opacity: (config.events?.cross_camera_deduplication ?? true) ? 1 : 0.45,
          pointerEvents: (config.events?.cross_camera_deduplication ?? true) ? "auto" : "none"
        }}>
          {/* Cross-camera cooldown */}
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "2px" }}>
              <label className="form-label" style={{ margin: 0 }}>Transit Cooldown</label>
              <span style={{ fontSize: "11px", fontWeight: 700, color: "var(--accent-cyan)" }}>
                {config.events?.cross_camera_cooldown_seconds ?? 60}s
              </span>
            </div>
            <input
              type="range"
              className="form-range"
              min="5"
              max="300"
              step="5"
              value={config.events?.cross_camera_cooldown_seconds ?? 60}
              onChange={e => setConfig({
                ...config,
                events: {
                  ...config.events,
                  cross_camera_cooldown_seconds: parseInt(e.target.value)
                }
              })}
            />
          </div>

          {/* Same-camera person alert cooldown */}
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "2px" }}>
              <label className="form-label" style={{ margin: 0 }}>Same-Cam Cooldown</label>
              <span style={{ fontSize: "11px", fontWeight: 700, color: "var(--accent-blue)" }}>
                {config.events?.same_camera_cooldown_seconds ?? 900}s ({Math.round((config.events?.same_camera_cooldown_seconds ?? 900)/60)}m)
              </span>
            </div>
            <input
              type="range"
              className="form-range"
              min="0"
              max="3600"
              step="30"
              value={config.events?.same_camera_cooldown_seconds ?? 900}
              onChange={e => setConfig({
                ...config,
                events: {
                  ...config.events,
                  same_camera_cooldown_seconds: parseInt(e.target.value)
                }
              })}
            />
          </div>

          {/* ReID Similarity threshold */}
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "2px" }}>
              <label className="form-label" style={{ margin: 0 }}>Sensitivity</label>
              <span style={{ fontSize: "11px", fontWeight: 700, color: "var(--accent-purple)" }}>
                {Math.round((config.events?.reid_similarity_threshold ?? 0.65) * 100)}%
              </span>
            </div>
            <input
              type="range"
              className="form-range"
              min="0.40"
              max="0.95"
              step="0.05"
              value={config.events?.reid_similarity_threshold ?? 0.65}
              onChange={e => setConfig({
                ...config,
                events: {
                  ...config.events,
                  reid_similarity_threshold: parseFloat(e.target.value)
                }
              })}
            />
          </div>

          {/* Strict Site-Wide Person Cooldown Mode */}
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "2px" }}>
              <label className="form-label" style={{ margin: 0 }}>Site-Wide 1-Person Limit</label>
              <label className="toggle" style={{ margin: 0, width: 34, height: 18 }}>
                <input
                  type="checkbox"
                  checked={config.events?.site_wide_person_cooldown ?? false}
                  onChange={e => setConfig({
                    ...config,
                    events: {
                      ...config.events,
                      site_wide_person_cooldown: e.target.checked
                    }
                  })}
                />
                <span className="toggle-slider" />
              </label>
            </div>
          </div>
        </div>
      </div>

      <ConfigGroups
        groups={ADVANCED_GROUPS.filter(group => EVENT_RULE_GROUPS.has(group.key))}
        config={config}
        onChange={(path, value) => setConfig(prev => writeSetting(prev, path, value))}
      />

      <div style={{ display: "flex", justifyContent: "flex-end" }}>
        <button className="btn btn-primary" onClick={save} disabled={saving}>
          {saving ? <span className="spinner" /> : null}
          Save Event Rules
        </button>
      </div>
    </div>
  );
}

/* -- Notifications Tab --------------------------------------------- */
function NotificationsTab({ showToast }) {
  const [config, setConfig] = useState(() => settingsCache.notifications || null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(false);

  const fetchConfig = () => {
    setError(false);
    fetch("/api/v1/config/notifications")
      .then(r => {
        if (!r.ok) throw new Error("Failed to load");
        return r.json();
      })
      .then(data => {
        setConfig(data);
        settingsCache.notifications = data;
      })
      .catch(() => setError(true));
  };

  useEffect(() => {
    fetchConfig();
  }, []);

  const save = async () => {
    setSaving(true);
    try {
      const res = await fetch("/api/v1/config/notifications", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(config),
      });
      if (res.ok) showToast("Notification settings saved!", "success");
      else showToast("Save failed", "error");
    } catch {
      showToast("Network error", "error");
    }
    setSaving(false);
  };

  const testEmail = () => {
    fetch("/api/v1/notify/test-email", { method: "POST" })
      .then(r => r.json())
      .then(d => showToast(d.status, "success"))
      .catch(() => showToast("Failed to send test email", "error"));
  };

  const testTelegram = () => {
    fetch("/api/v1/notify/test-telegram", { method: "POST" })
      .then(r => r.json())
      .then(d => showToast(d.status, "success"))
      .catch(() => showToast("Failed to send test telegram", "error"));
  };

  const testMqtt = () => {
    fetch("/api/v1/notify/test-mqtt", { method: "POST" })
      .then(r => r.json())
      .then(d => showToast(d.status, "success"))
      .catch(() => showToast("Failed to send test MQTT alert", "error"));
  };

  const testWebhook = () => {
    fetch("/api/v1/notify/test-webhook", { method: "POST" })
      .then(r => r.json())
      .then(d => showToast(d.status, "success"))
      .catch(() => showToast("Failed to send test webhook", "error"));
  };

  const publishHaDiscovery = () => {
    fetch("/api/v1/notify/ha-discovery", { method: "POST" })
      .then(r => r.json())
      .then(d => showToast(d.message || "Home Assistant discovery entities published!", d.status === "ok" ? "success" : "info"))
      .catch(() => showToast("Failed to publish Home Assistant discovery", "error"));
  };

  const testSiren = () => {
    fetch("/api/v1/system/siren/test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ duration_seconds: 5 })
    })
      .then(r => r.json())
      .then(d => showToast(`Deterrence siren activated for ${d.duration}s (GPIO 17 & MQTT)`, "success"))
      .catch(() => showToast("Failed to trigger deterrence siren", "error"));
  };

  if (error) {
    return (
      <div style={{ textAlign: "center", padding: "var(--space-2xl)", color: "var(--accent-red)" }}>
        <p>Failed to load notification settings from Pi.</p>
        <button className="btn btn-secondary btn-sm" onClick={fetchConfig} style={{ marginTop: "var(--space-md)" }}>
          ⟳ Retry
        </button>
      </div>
    );
  }

  if (!config) return <div className="spinner" style={{ margin: "var(--space-xl) auto" }} />;

  const mqtt = config.mqtt || { enabled: false, broker: "", port: 1883, topic_prefix: "edge_rtsp", username: "", password: "" };
  const webhook = config.webhook || { enabled: false, url: "", auth_header: "" };
  const unknownPerson = config.unknown_person || {
    enabled: true,
    identity_grace_seconds: 5,
    min_duration_seconds: 2,
    cooldown_seconds: 120,
  };

  return (
    <div>
      <div style={{ marginBottom: "8px" }}>
        <h3 style={{ fontSize: "14px", fontWeight: 700, color: "var(--text-primary)", margin: "0 0 2px 0" }}>Notifications</h3>
        <p style={{ fontSize: "11px", color: "var(--text-muted)", margin: 0 }}>
          Configure email (HTML with snapshot), Telegram, MQTT, Webhooks and unknown person alerts
        </p>
      </div>

      {/* Email */}
      <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", marginBottom: "8px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px" }}>
          <span style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-primary)" }}>📧 Email (SMTP)</span>
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <label className="toggle" style={{ width: 34, height: 18 }}>
              <input type="checkbox" checked={config.email.enabled} onChange={e => setConfig({ ...config, email: { ...config.email, enabled: e.target.checked } })} />
              <span className="toggle-slider" />
            </label>
            <button className="btn btn-ghost btn-xs" onClick={testEmail}>Test Email</button>
          </div>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr 1fr", gap: "6px 10px" }}>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">SMTP Host</label>
            <input className="form-input" value={config.email.smtp_host} onChange={e => setConfig({ ...config, email: { ...config.email, smtp_host: e.target.value } })} placeholder="smtp.gmail.com" />
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Port</label>
            <input className="form-input" type="number" value={config.email.smtp_port} onChange={e => setConfig({ ...config, email: { ...config.email, smtp_port: parseInt(e.target.value) || 587 } })} />
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">TLS</label>
            <label className="toggle" style={{ width: 34, height: 18, marginTop: 4 }}>
              <input type="checkbox" checked={config.email.use_tls} onChange={e => setConfig({ ...config, email: { ...config.email, use_tls: e.target.checked } })} />
              <span className="toggle-slider" />
            </label>
          </div>
        </div>
        <div className="form-group" style={{ marginTop: 6 }}>
          <label className="form-label">Portal link in email</label>
          <input className="form-input" type="url" value={config.email.portal_url || ""} onChange={e => setConfig({ ...config, email: { ...config.email, portal_url: e.target.value } })} placeholder="http://your-pi:8000/" />
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px 10px", marginTop: "6px" }}>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Username</label>
            <input className="form-input" value={config.email.username} onChange={e => setConfig({ ...config, email: { ...config.email, username: e.target.value } })} />
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Password</label>
            <input className="form-input" type="password" value={config.email.password} onChange={e => setConfig({ ...config, email: { ...config.email, password: e.target.value } })} />
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Sender Address</label>
            <input className="form-input" value={config.email.sender} onChange={e => setConfig({ ...config, email: { ...config.email, sender: e.target.value } })} placeholder="alerts@example.com" />
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Recipients (comma-separated)</label>
            <input className="form-input" value={(config.email.recipients || []).join(", ")} onChange={e => setConfig({ ...config, email: { ...config.email, recipients: e.target.value.split(",").map(s => s.trim()).filter(Boolean) } })} placeholder="admin@example.com, ops@example.com" />
          </div>
        </div>
      </div>

      {/* Telegram */}
      <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", marginBottom: "8px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px" }}>
          <span style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-primary)" }}>📱 Telegram Bot</span>
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <label className="toggle" style={{ width: 34, height: 18 }}>
              <input type="checkbox" checked={config.telegram.enabled} onChange={e => setConfig({ ...config, telegram: { ...config.telegram, enabled: e.target.checked } })} />
              <span className="toggle-slider" />
            </label>
            <button className="btn btn-ghost btn-xs" onClick={testTelegram}>Test Telegram</button>
          </div>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px 10px" }}>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Bot Token</label>
            <input className="form-input" value={config.telegram.bot_token} onChange={e => setConfig({ ...config, telegram: { ...config.telegram, bot_token: e.target.value } })} placeholder="123456:ABC-DEF..." />
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Chat ID</label>
            <input className="form-input" value={config.telegram.chat_id} onChange={e => setConfig({ ...config, telegram: { ...config.telegram, chat_id: e.target.value } })} placeholder="-1001234567890" />
          </div>
        </div>
        <label style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 8, fontSize: "11px", color: "var(--text-secondary)", cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={Boolean(config.telegram.commands_enabled)}
            onChange={e => setConfig({ ...config, telegram: { ...config.telegram, commands_enabled: e.target.checked } })}
          />
          Enable Two-Way Bot Commands (<code>/status</code>, <code>/snap</code>, <code>/door</code>, <code>/mode</code>, <code>/mute</code>, <code>/ack</code> — authenticated strictly to Chat ID above)
        </label>
      </div>

      {/* MQTT Broker */}
      <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", marginBottom: "8px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px" }}>
          <span style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-primary)" }}>📡 MQTT Broker (IoT)</span>
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <label className="toggle" style={{ width: 34, height: 18 }}>
              <input
                type="checkbox"
                checked={mqtt.enabled}
                onChange={e => setConfig({ ...config, mqtt: { ...mqtt, enabled: e.target.checked } })}
              />
              <span className="toggle-slider" />
            </label>
            <button className="btn btn-ghost btn-xs" onClick={testMqtt}>Test MQTT</button>
          </div>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr 1fr", gap: "6px 10px" }}>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Broker Host</label>
            <input
              className="form-input"
              value={mqtt.broker}
              onChange={e => setConfig({ ...config, mqtt: { ...mqtt, broker: e.target.value } })}
              placeholder="192.168.1.100 or localhost"
            />
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Port</label>
            <input
              className="form-input"
              type="number"
              value={mqtt.port}
              onChange={e => setConfig({ ...config, mqtt: { ...mqtt, port: parseInt(e.target.value) || 1883 } })}
            />
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Topic Prefix</label>
            <input
              className="form-input"
              value={mqtt.topic_prefix}
              onChange={e => setConfig({ ...config, mqtt: { ...mqtt, topic_prefix: e.target.value } })}
              placeholder="edge_rtsp"
            />
          </div>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px 10px", marginTop: "6px" }}>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Username (optional)</label>
            <input
              className="form-input"
              value={mqtt.username || ""}
              onChange={e => setConfig({ ...config, mqtt: { ...mqtt, username: e.target.value } })}
              placeholder="mqtt_user"
            />
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Password (optional)</label>
            <input
              className="form-input"
              type="password"
              value={mqtt.password || ""}
              onChange={e => setConfig({ ...config, mqtt: { ...mqtt, password: e.target.value } })}
            />
          </div>
        </div>

        {/* Home Assistant & Deterrence Siren Quick Actions */}
        <div style={{
          marginTop: "6px",
          paddingTop: "6px",
          borderTop: "1px solid var(--border-subtle)",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "6px"
        }}>
          <div>
            <span style={{ fontSize: "11px", fontWeight: 700, color: "var(--text-primary)" }}>
              🏠 Home Assistant Discovery & 🚨 Siren Relay
            </span>
          </div>
          <div style={{ display: "flex", gap: "6px", flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn btn-secondary btn-xs"
              onClick={publishHaDiscovery}
              title="Publish Home Assistant MQTT discovery configs"
            >
              📡 Publish HA Discovery
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-xs"
              onClick={testSiren}
              title="Pulse Raspberry Pi GPIO 17 relay for 5 seconds"
              style={{ color: "var(--accent-red)" }}
            >
              🚨 Test Siren (5s)
            </button>
          </div>
        </div>
      </div>

      {/* HTTP Webhook */}
      <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", marginBottom: "8px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px" }}>
          <span style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-primary)" }}>🪝 HTTP Webhooks</span>
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <label className="toggle" style={{ width: 34, height: 18 }}>
              <input
                type="checkbox"
                checked={webhook.enabled}
                onChange={e => setConfig({ ...config, webhook: { ...webhook, enabled: e.target.checked } })}
              />
              <span className="toggle-slider" />
            </label>
            <button className="btn btn-ghost btn-xs" onClick={testWebhook}>Test Webhook</button>
          </div>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr", gap: "6px 10px" }}>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Webhook URL (POST)</label>
            <input
              className="form-input"
              value={webhook.url}
              onChange={e => setConfig({ ...config, webhook: { ...webhook, url: e.target.value } })}
              placeholder="https://hooks.slack.com/... or https://your-server.com/alerts"
            />
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Authorization Header (optional)</label>
            <input
              className="form-input"
              value={webhook.auth_header || ""}
              onChange={e => setConfig({ ...config, webhook: { ...webhook, auth_header: e.target.value } })}
              placeholder="Bearer secret"
            />
          </div>
        </div>
      </div>

      {/* Unknown Person Alert Policy */}
      <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", marginBottom: "8px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px" }}>
          <div>
            <span style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-primary)" }}>🕵️ Unknown Person Alert Policy</span>
            <span style={{ fontSize: "10.5px", color: "var(--text-muted)", marginLeft: 8 }}>
              Applies only to unrecognized visitors. Known staff never notify.
            </span>
          </div>
          <label className="toggle" style={{ width: 34, height: 18 }}>
            <input
              type="checkbox"
              checked={unknownPerson.enabled}
              onChange={e => setConfig({ ...config, unknown_person: { ...unknownPerson, enabled: e.target.checked } })}
            />
            <span className="toggle-slider" />
          </label>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "8px 12px" }}>
          <div>
            <label className="form-label" style={{ fontSize: "10.5px" }}>Grace: {unknownPerson.identity_grace_seconds}s</label>
            <input
              type="range" className="form-range" min="0" max="30" step="1"
              value={unknownPerson.identity_grace_seconds}
              onChange={e => setConfig({ ...config, unknown_person: { ...unknownPerson, identity_grace_seconds: parseInt(e.target.value) } })}
            />
          </div>
          <div>
            <label className="form-label" style={{ fontSize: "10.5px" }}>Dwell: {unknownPerson.min_duration_seconds}s</label>
            <input
              type="range" className="form-range" min="0" max="60" step="1"
              value={unknownPerson.min_duration_seconds}
              onChange={e => setConfig({ ...config, unknown_person: { ...unknownPerson, min_duration_seconds: parseInt(e.target.value) } })}
            />
          </div>
          <div>
            <label className="form-label" style={{ fontSize: "10.5px" }}>Cooldown: {unknownPerson.cooldown_seconds}s</label>
            <input
              type="range" className="form-range" min="0" max="600" step="30"
              value={unknownPerson.cooldown_seconds}
              onChange={e => setConfig({ ...config, unknown_person: { ...unknownPerson, cooldown_seconds: parseInt(e.target.value) } })}
            />
          </div>
        </div>
      </div>

      {/* Dedup & Grouping */}
      <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", marginBottom: "8px" }}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "12px" }}>
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px" }}>
              <span style={{ fontWeight: 600, color: "var(--text-primary)", fontSize: "11px" }}>Deduplication</span>
              <label className="toggle" style={{ width: 34, height: 18 }}>
                <input type="checkbox" checked={config.deduplication.enabled} onChange={e => setConfig({ ...config, deduplication: { ...config.deduplication, enabled: e.target.checked } })} />
                <span className="toggle-slider" />
              </label>
            </div>
            <label className="form-label" style={{ fontSize: "10.5px" }}>Cooldown: {config.deduplication.cooldown_seconds}s</label>
            <input
              type="range" className="form-range" min="10" max="300" step="10"
              value={config.deduplication.cooldown_seconds}
              onChange={e => setConfig({ ...config, deduplication: { ...config.deduplication, cooldown_seconds: parseInt(e.target.value) } })}
            />
          </div>
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px" }}>
              <span style={{ fontWeight: 600, color: "var(--text-primary)", fontSize: "11px" }}>Event Grouping</span>
              <label className="toggle" style={{ width: 34, height: 18 }}>
                <input type="checkbox" checked={config.grouping.enabled} onChange={e => setConfig({ ...config, grouping: { ...config.grouping, enabled: e.target.checked } })} />
                <span className="toggle-slider" />
              </label>
            </div>
            <label className="form-label" style={{ fontSize: "10.5px" }}>Window: {config.grouping.window_seconds}s</label>
            <input
              type="range" className="form-range" min="5" max="60" step="5"
              value={config.grouping.window_seconds}
              onChange={e => setConfig({ ...config, grouping: { ...config.grouping, window_seconds: parseInt(e.target.value) } })}
            />
          </div>
        </div>
      </div>

      <fieldset className="card" style={{ marginTop: 12, marginBottom: 12 }}>
        <legend>Email delivery schedule</legend>
        {(() => {
          const schedule = config.email_schedule || { enabled: true, start: "06:00", end: "21:00", batch_size: 5 };
          const change = fields => setConfig({ ...config, email_schedule: { ...schedule, ...fields } });
          return <>
            <label><input type="checkbox" checked={schedule.enabled} onChange={e => change({ enabled: e.target.checked })} /> Group daytime event emails</label>
            <div className="workspace-toolbar">
              <label>From<input className="form-input" type="time" value={schedule.start} onChange={e => change({ start: e.target.value })} /></label>
              <label>Until<input className="form-input" type="time" value={schedule.end} onChange={e => change({ end: e.target.value })} /></label>
              <label>Events per daytime email<input className="form-input" type="number" min="2" max="20"
                value={schedule.batch_size} onChange={e => change({ batch_size: Number(e.target.value) })} /></label>
            </div>
            <label>Maximum daytime wait (seconds)<input className="form-input" type="number" min="10" max="600"
              value={schedule.max_wait_seconds ?? 300} onChange={e => change({ max_wait_seconds: Number(e.target.value) })} /></label>
            <p>Daytime batches send when full or when the wait expires. Outside these hours, events are sent individually. Times follow the Pi clock.</p>
          </>;
        })()}
      </fieldset>
      <div style={{ display: "flex", justifyContent: "flex-end" }}>
        <button className="btn btn-primary" onClick={save} disabled={saving}>
          {saving ? <span className="spinner" /> : null}
          Save Notification Settings
        </button>
      </div>
    </div>
  );
}

/* -- System Tab ---------------------------------------------------- */
function RemoteAccessSettings({ showToast }) {
  const [status, setStatus] = useState(null);
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);

  async function update(action) {
    setBusy(true);
    try {
      const response = await fetch("/api/v1/system/remote-access", action ? {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, password }),
      } : undefined);
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "Could not read Tailscale status.");
      setStatus(result);
      if (action) setPassword("");
    } catch (error) {
      showToast(error.message, "error");
    } finally {
      setBusy(false);
    }
  }

  return <section className="card system-settings-panel"><h3>Tailscale remote access</h3>
    <p>Connect this Pi to your tailnet, then publish this dashboard over public HTTPS with Funnel.</p>
    {status && <p role="status">Status {status.state || "Unknown"}</p>}
    {status?.approval_url && <p><a href={status.approval_url} target="_blank" rel="noreferrer">Approve in Tailscale</a></p>}
    {status?.public_url && <p><a href={status.public_url} target="_blank" rel="noreferrer">{status.public_url}</a></p>}
    <div className="workspace-toolbar">
      <label>Current dashboard password<input className="form-input" type="password" autoComplete="current-password"
        value={password} onChange={event => setPassword(event.target.value)} /></label>
      <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => update()}>Refresh status</button>
      <button type="button" className="btn btn-secondary" disabled={busy || !password} onClick={() => update("connect")}>Connect Tailscale</button>
      <button type="button" className="btn btn-primary" disabled={busy || !password} onClick={() => update("publish")}>Publish public HTTPS</button>
    </div>
  </section>;
}

function EmailSecuritySettings({ session, onSaved, showToast }) {
  const [enabled, setEnabled] = useState(Boolean(session?.email_mfa_enabled));
  const [alerts, setAlerts] = useState(Boolean(session?.failed_login_email_enabled));
  useEffect(() => {
    setEnabled(Boolean(session?.email_mfa_enabled));
    setAlerts(Boolean(session?.failed_login_email_enabled));
  }, [session?.email_mfa_enabled, session?.failed_login_email_enabled]);
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);

  async function save(testOnly) {
    setBusy(true);
    try {
      const response = await fetch("/api/v1/system/email-security", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email_mfa_enabled: enabled, failed_login_email_enabled: alerts, password, test_only: testOnly }),
      });
      if (!response.ok) throw new Error((await response.json()).detail || "Email security request failed");
      if (!testOnly) onSaved(await response.json());
      showToast(testOnly ? "Test email sent to the SMTP mailbox." : "Email security settings saved.", "success");
      setPassword("");
    } catch (error) {
      showToast(error.message, "error");
    } finally {
      setBusy(false);
    }
  }

  return <section className="card system-settings-panel"><h3>Email sign-in security</h3>
    <p>Codes go to the SMTP sign-in mailbox configured in Notifications and expire in five minutes.</p>
    <label><input type="checkbox" checked={enabled} disabled={busy} onChange={e => setEnabled(e.target.checked)} /> Require an email code at sign-in</label>
    <br />
    <label><input type="checkbox" checked={alerts} disabled={busy} onChange={e => setAlerts(e.target.checked)} /> Email alerts for rejected sign-ins</label>
    <div className="workspace-toolbar">
      <label>Current dashboard password<input type="password" className="form-input" value={password}
        autoComplete="current-password" onChange={e => setPassword(e.target.value)} /></label>
      <button type="button" className="btn btn-secondary" disabled={busy || !password} onClick={() => save(true)}>Test email</button>
      <button type="button" className="btn btn-primary" disabled={busy || !password} onClick={() => save(false)}>Save email security</button>
    </div>
  </section>;
}

function SystemTab({ showToast }) {
  const [health, setHealth] = useState(() => settingsCache.systemHealth || null);
  const [config, setConfig] = useState(() => settingsCache.systemConfig || null);
  const [saving, setSaving] = useState(false);
  const [restarting, setRestarting] = useState(false);
  const [showPurgeModal, setShowPurgeModal] = useState(false);
  const [purgePassword, setPurgePassword] = useState("");
  const [purging, setPurging] = useState(false);
  const [purgeError, setPurgeError] = useState("");
  const [autoPurging, setAutoPurging] = useState(false);
  const [downloadingBackup, setDownloadingBackup] = useState(false);
  const [downloadingDiagnostics, setDownloadingDiagnostics] = useState(false);
  const [restoringBackup, setRestoringBackup] = useState(false);

  useEffect(() => {
    fetch("/api/v1/system/health").then(r => r.json()).then(d => {
      setHealth(d);
      settingsCache.systemHealth = d;
    }).catch(() => {});
    fetch("/api/v1/config").then(r => r.json()).then(d => {
      setConfig(d);
      settingsCache.systemConfig = d;
    }).catch(() => {});
  }, []);

  const saveStorage = async () => {
    if (!config) return;
    setSaving(true);
    try {
      const res = await fetch("/api/v1/config", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(config),
      });
      if (res.ok) showToast("System settings saved!", "success");
      else showToast("Save failed", "error");
    } catch {
      showToast("Network error", "error");
    }
    setSaving(false);
  };

  const restart = async () => {
    if (!confirm("Restart the service? This briefly disconnects cameras and signs out all dashboard sessions.")) return;
    setRestarting(true);
    try {
      const res = await fetch("/api/v1/system/restart", { method: "POST" });
      if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try { detail = (await res.json())?.detail || detail; } catch { /* non-JSON body */ }
        showToast(`Restart failed: ${detail}`, "error");
        setRestarting(false);
        return;
      }
      showToast("Service is restarting. Sign in again when it is online.", "success");
      setTimeout(() => window.location.reload(), 10000);
    } catch {
      showToast("Restart failed: connection error", "error");
      setRestarting(false);
    }
  };

  const handlePurge = async (e) => {
    if (e) e.preventDefault();
    if (!purgePassword) {
      setPurgeError("Please enter your admin password.");
      return;
    }
    setPurging(true);
    setPurgeError("");
    try {
      const res = await fetch("/api/v1/system/purge-data", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password: purgePassword }),
      });
      const data = await res.json();
      if (!res.ok) {
        setPurgeError(data.detail || "Purge failed. Verify password.");
        setPurging(false);
        return;
      }
      showToast(`Purged ${data.deleted_events ?? 0} events and snapshots smoothly!`, "success");
      setShowPurgeModal(false);
      setPurgePassword("");
      setPurging(false);
      window.dispatchEvent(new Event("unread_count_updated"));
      fetch("/api/v1/system/health").then(r => r.json()).then(setHealth).catch(() => {});
    } catch {
      setPurgeError("Network error while connecting to server.");
      setPurging(false);
    }
  };

  const runAutoPurgeNow = async () => {
    setAutoPurging(true);
    try {
      const res = await fetch("/api/v1/system/storage/auto-purge", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });
      const data = await res.json();
      if (res.ok) {
        showToast(`Auto-purge finished: ${data.deleted_events ?? 0} events pruned. Disk usage: ${data.disk_usage_after ?? data.disk_usage_before ?? ""}%`, "success");
        fetch("/api/v1/system/health").then(r => r.json()).then(setHealth).catch(() => {});
      } else {
        showToast(data.detail || "Auto-purge failed", "error");
      }
    } catch {
      showToast("Network error running auto-purge", "error");
    }
    setAutoPurging(false);
  };

  const downloadBackup = async () => {
    setDownloadingBackup(true);
    try {
      const res = await fetch("/api/v1/system/backup");
      if (!res.ok) {
        throw new Error("Backup download failed");
      }
      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `edge_backup_${Date.now()}.tar.gz`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
      showToast("Disaster recovery backup downloaded!", "success");
    } catch {
      showToast("Failed to download backup archive", "error");
    }
    setDownloadingBackup(false);
  };

  const downloadDiagnostics = async () => {
    setDownloadingDiagnostics(true);
    try {
      const res = await fetch("/api/v1/system/diagnostics");
      if (!res.ok) {
        throw new Error("Diagnostics download failed");
      }
      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `edge_diagnostics_${Date.now()}.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
      showToast("Diagnostics bundle downloaded (secrets scrubbed)!", "success");
    } catch {
      showToast("Failed to download diagnostics bundle", "error");
    }
    setDownloadingDiagnostics(false);
  };

  const handleRestoreFileSelected = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (!confirm(`Are you sure you want to restore system state from "${file.name}"? This will update local config, enrolled people, and database.`)) {
      e.target.value = "";
      return;
    }
    setRestoringBackup(true);
    try {
      const formData = new FormData();
      formData.append("archive", file);
      const res = await fetch("/api/v1/system/restore", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (res.ok) {
        showToast(data.message || "Disaster recovery archive restored successfully!", "success");
        fetch("/api/v1/system/health").then(r => r.json()).then(setHealth).catch(() => {});
        fetch("/api/v1/config").then(r => r.json()).then(setConfig).catch(() => {});
        window.dispatchEvent(new Event("config_updated"));
      } else {
        showToast(data.detail || "Restore failed", "error");
      }
    } catch {
      showToast("Network error during restore", "error");
    }
    setRestoringBackup(false);
    e.target.value = "";
  };

  return (
    <div>
      <div style={{ marginBottom: "8px" }}>
        <h3 style={{ fontSize: "14px", fontWeight: 700, color: "var(--text-primary)", margin: "0 0 2px 0" }}>System</h3>
        <p style={{ fontSize: "11px", color: "var(--text-muted)", margin: 0 }}>System health metrics, session security, storage retention, backup and service control</p>
      </div>

      <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", marginBottom: "8px" }}>
        <div style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-primary)", marginBottom: "6px" }}>System Information</div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(130px, 1fr))", gap: "6px 12px" }}>
          {[
            { label: "Device ID", value: health?.device_id || "—" },
            { label: "Site Name", value: health?.site_name || "—" },
            { label: "Inference Backend", value: health?.inference_backend?.toUpperCase() || "—" },
            { label: "CPU Temp", value: health?.metrics?.cpu_temp || "—" },
            {
              label: "Thermal Guard",
              value: health?.metrics?.thermal_throttling ? "🔥 THROTTLED" : "✅ NORMAL (<78°C)",
              color: health?.metrics?.thermal_throttling ? "var(--accent-red)" : "var(--accent-green)",
            },
            { label: "Cameras", value: `${health?.cameras_enabled || 0} / ${health?.cameras_configured || 0}` },
            { label: "Status", value: health?.status?.toUpperCase() || "—" },
          ].map(item => (
            <div key={item.label}>
              <div style={{ fontSize: "10px", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", marginBottom: 1 }}>{item.label}</div>
              <div style={{ fontSize: "12px", fontWeight: 600, color: item.color || "var(--text-primary)" }}>{item.value}</div>
            </div>
          ))}
        </div>
      </div>

      <RemoteAccessSettings showToast={showToast} />
      {config && <EmailSecuritySettings session={config.session} showToast={showToast}
        onSaved={changes => setConfig(current => {
          const updated = { ...current, session: { ...current.session, ...changes } };
          settingsCache.systemConfig = updated;
          return updated;
        })} />}
      {config && (
        <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", marginBottom: "8px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px", flexWrap: "wrap", gap: "6px" }}>
            <div>
              <span style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-primary)" }}>
                🔐 Inactivity Auto-Logout: <span style={{ color: "var(--accent-cyan)" }}>{config.session?.auto_logout_minutes || 30}m</span>
              </span>
            </div>
            <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
              {[5, 15, 30, 60, 120, 240].map(mins => (
                <button
                  key={mins}
                  type="button"
                  className="btn btn-xs"
                  style={{
                    padding: "1px 6px",
                    fontSize: "10px",
                    background: (config.session?.auto_logout_minutes || 30) === mins ? "var(--accent-blue)" : "rgba(255,255,255,0.05)",
                    color: (config.session?.auto_logout_minutes || 30) === mins ? "#fff" : "var(--text-secondary)",
                    border: "1px solid var(--border-subtle)",
                    borderRadius: "3px",
                  }}
                  onClick={() => setConfig({
                    ...config,
                    session: {
                      ...(config.session || {}),
                      auto_logout_minutes: mins
                    }
                  })}
                >
                  {mins >= 60 ? `${mins / 60}h` : `${mins}m`}
                </button>
              ))}
              <button
                className="btn btn-primary btn-xs"
                style={{ marginLeft: 6 }}
                onClick={async () => {
                  if (!config) return;
                  setSaving(true);
                  try {
                    const res = await fetch("/api/v1/config", {
                      method: "PUT",
                      headers: { "Content-Type": "application/json" },
                      body: JSON.stringify(config),
                    });
                    if (res.ok) {
                      showToast("Session security settings saved!", "success");
                      window.dispatchEvent(new Event("config_updated"));
                    } else {
                      showToast("Save failed", "error");
                    }
                  } catch {
                    showToast("Network error", "error");
                  }
                  setSaving(false);
                }}
                disabled={saving}
              >
                Save
              </button>
            </div>
          </div>
        </div>
      )}

      {config && (
        <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", marginBottom: "8px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px" }}>
            <span style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-primary)" }}>Storage Retention & Purge</span>
            <div style={{ display: "flex", gap: "6px" }}>
              <button
                className="btn btn-secondary btn-xs"
                onClick={runAutoPurgeNow}
                disabled={autoPurging}
                title="Trigger immediate storage check and prune oldest snapshot events if above threshold"
              >
                {autoPurging ? "Purging..." : "⚡ Auto-Purge Now"}
              </button>
              <button className="btn btn-primary btn-xs" onClick={saveStorage} disabled={saving}>
                Save Storage
              </button>
            </div>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px" }}>
            <div>
              <label className="form-label">Retention Days: {config.storage?.retention_days || 30}</label>
              <input
                type="range" className="form-range" min="1" max="365" step="1"
                value={config.storage?.retention_days || 30}
                onChange={e => setConfig({ ...config, storage: { ...config.storage, retention_days: parseInt(e.target.value) } })}
              />
            </div>
            <div>
              <label className="form-label">Max Disk Usage: {config.storage?.max_disk_usage_percent || 80}%</label>
              <input
                type="range" className="form-range" min="50" max="95" step="5"
                value={config.storage?.max_disk_usage_percent || 80}
                onChange={e => setConfig({ ...config, storage: { ...config.storage, max_disk_usage_percent: parseInt(e.target.value) } })}
              />
            </div>
          </div>
        </div>
      )}

      {/* Disaster Recovery: One-Click Backup & Restore */}
      <div style={{
        padding: "8px 12px",
        background: "var(--bg-surface-raised)",
        borderRadius: "var(--radius-md)",
        border: "1px solid var(--border-subtle)",
        marginBottom: "8px"
      }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "6px", marginBottom: "6px" }}>
          <span style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-primary)", display: "flex", alignItems: "center", gap: 6 }}>
            <span>📦</span> Disaster Recovery Backup & Restore
          </span>
          <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
            <button
              className="btn btn-primary btn-xs"
              onClick={downloadBackup}
              disabled={downloadingBackup}
            >
              {downloadingBackup ? "Downloading..." : "📥 Download (.tar.gz)"}
            </button>
            <button
              className="btn btn-secondary btn-xs"
              onClick={downloadDiagnostics}
              disabled={downloadingDiagnostics}
              title="Download sanitized health, storage, DB stats and logs without credentials"
            >
              {downloadingDiagnostics ? "Collecting..." : "🩺 Diagnostics (.zip)"}
            </button>
            <input
              type="file"
              accept=".tar.gz,.tgz"
              id="restore-file-input"
              style={{ display: "none" }}
              onChange={handleRestoreFileSelected}
            />
            <button
              className="btn btn-secondary btn-xs"
              onClick={() => document.getElementById("restore-file-input")?.click()}
              disabled={restoringBackup}
            >
              {restoringBackup ? "Restoring..." : "📂 Restore Archive"}
            </button>
          </div>
        </div>
      </div>

      {/* Data Management & Purge */}
      <div style={{
        padding: "8px 12px",
        background: "var(--bg-surface-raised)",
        borderRadius: "var(--radius-md)",
        border: "1px solid rgba(239, 68, 68, 0.25)",
        marginBottom: "8px"
      }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "6px" }}>
          <div>
            <span style={{ fontSize: "12px", fontWeight: 700, color: "var(--accent-red)", display: "flex", alignItems: "center", gap: 6 }}>
              <span>🗑️</span> Purge Events & Snapshots
            </span>
            <span style={{ fontSize: "10.5px", color: "var(--text-muted)", marginLeft: 6 }}>
              Permanently delete stored events & snapshots. Configurations and camera feeds are preserved.
            </span>
          </div>
          <button
            className="btn btn-danger btn-xs"
            style={{ display: "flex", alignItems: "center", gap: 6, whiteSpace: "nowrap" }}
            onClick={() => {
              setPurgePassword("");
              setPurgeError("");
              setShowPurgeModal(true);
            }}
          >
            <span>🗑️</span> Purge Data
          </button>
        </div>
      </div>

      <div style={{ padding: "8px 12px", background: "var(--bg-surface-raised)", borderRadius: "var(--radius-md)", border: "1px solid rgba(239, 68, 68, 0.2)" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "6px" }}>
          <div>
            <span style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-primary)" }}>Service Control</span>
            <span style={{ fontSize: "10.5px", color: "var(--text-muted)", marginLeft: 8 }}>
              Restart the Scanalitix Edge AI service on the Pi.
            </span>
          </div>
          <button className="btn btn-danger btn-xs" onClick={restart} disabled={restarting}>
            {restarting ? "Restarting..." : "⟳ Restart Service"}
          </button>
        </div>
      </div>

      {/* Purge Confirmation Password Modal */}
      {showPurgeModal && (
        <div
          style={{
            position: "fixed",
            top: 0,
            left: 0,
            right: 0,
            bottom: 0,
            background: "rgba(0, 0, 0, 0.75)",
            backdropFilter: "blur(4px)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 9999,
            padding: "20px"
          }}
          onClick={() => !purging && setShowPurgeModal(false)}
        >
          <div
            style={{
              background: "var(--bg-surface-raised, #131b2e)",
              border: "1px solid rgba(239, 68, 68, 0.4)",
              borderRadius: "12px",
              width: "100%",
              maxWidth: "480px",
              padding: "24px",
              boxShadow: "0 20px 25px -5px rgba(0, 0, 0, 0.5), 0 8px 10px -6px rgba(0, 0, 0, 0.5)",
              animation: "fade-in 0.2s ease-out"
            }}
            onClick={e => e.stopPropagation()}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: "var(--space-md)" }}>
              <span style={{ fontSize: 26 }}>⚠️</span>
              <div>
                <h3 style={{ fontSize: "var(--font-lg)", fontWeight: 700, color: "var(--text-primary)", margin: 0 }}>
                  Confirm Data Purge
                </h3>
                <span style={{ fontSize: "var(--font-xs)", color: "var(--accent-red)", fontWeight: 600, textTransform: "uppercase" }}>
                  Irreversible Action
                </span>
              </div>
            </div>

            <p style={{ fontSize: "var(--font-sm)", color: "var(--text-secondary)", lineHeight: 1.5, marginBottom: "var(--space-lg)" }}>
              This will permanently delete <strong>all events, snapshots, video clips, and analytics charts</strong>.
              Deletion executes in a throttled background thread to ensure the Raspberry Pi runs smoothly without freezing.
            </p>

            <form onSubmit={handlePurge}>
              <div style={{ marginBottom: "var(--space-lg)" }}>
                <label className="form-label" style={{ fontWeight: 600, color: "var(--text-primary)", marginBottom: 8, display: "block" }}>
                  Admin Password
                </label>
                <input
                  type="password"
                  className="form-input"
                  placeholder="Enter admin password to confirm..."
                  value={purgePassword}
                  autoFocus
                  disabled={purging}
                  onChange={e => {
                    setPurgePassword(e.target.value);
                    if (purgeError) setPurgeError("");
                  }}
                  style={{
                    borderColor: purgeError ? "var(--accent-red)" : undefined,
                    width: "100%",
                    padding: "10px 14px",
                    fontSize: "var(--font-base)"
                  }}
                />
                {purgeError && (
                  <div style={{ color: "var(--accent-red)", fontSize: "var(--font-xs)", marginTop: 6, fontWeight: 500 }}>
                    ✕ {purgeError}
                  </div>
                )}
              </div>

              <div style={{ display: "flex", justifyContent: "flex-end", gap: "var(--space-md)" }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setShowPurgeModal(false)}
                  disabled={purging}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="btn btn-danger"
                  disabled={purging || !purgePassword}
                  style={{ display: "flex", alignItems: "center", gap: 8 }}
                >
                  {purging ? (
                    <>
                      <span className="spinner" /> Purging smoothly...
                    </>
                  ) : (
                    "Confirm & Purge Data"
                  )}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}

/* -- Hailo-8 NPU & Official Examples Tab --------------------------- */
function HailoTab({ showToast }) {
  const [status, setStatus] = useState(null);
  const [models, setModels] = useState([]);
  const [examples, setExamples] = useState([]);
  const [loading, setLoading] = useState(true);
  const [inspectModal, setInspectModal] = useState(null);
  const [inspecting, setInspecting] = useState(false);

  const getAuthHeaders = () => {
    const headers = {};
    const t = localStorage.getItem("token");
    if (t) headers["Authorization"] = `Bearer ${t}`;
    return headers;
  };

  const loadData = useCallback(() => {
    setLoading(true);
    Promise.all([
      fetch("/api/v1/hailo/status", { headers: getAuthHeaders(), credentials: "include" }).then(r => r.ok ? r.json() : null),
      fetch("/api/v1/hailo/models", { headers: getAuthHeaders(), credentials: "include" }).then(r => r.ok ? r.json() : []),
      fetch("/api/v1/hailo/examples", { headers: getAuthHeaders(), credentials: "include" }).then(r => r.ok ? r.json() : []),
    ])
      .then(([sData, mData, eData]) => {
        if (sData) setStatus(sData);
        if (Array.isArray(mData)) setModels(mData);
        if (Array.isArray(eData)) setExamples(eData);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleInspect = async (hefIdentifier) => {
    setInspecting(true);
    try {
      const res = await fetch(`/api/v1/hailo/inspect?model=${encodeURIComponent(hefIdentifier)}`, {
        headers: getAuthHeaders(),
        credentials: "include",
      });
      const data = await res.json();
      if (res.ok) {
        setInspectModal(data);
      } else {
        showToast(data.detail || "Inspection failed", "error");
      }
    } catch {
      showToast("Network error inspecting HEF model", "error");
    } finally {
      setInspecting(false);
    }
  };

  if (loading && !status) {
    return (
      <div style={{ textAlign: "center", padding: "60px 0" }}>
        <div className="spinner" style={{ width: 32, height: 32, margin: "0 auto 16px" }} />
        <div style={{ color: "var(--text-secondary)", fontSize: "var(--font-sm)" }}>
          Connecting to Hailo NPU subsystem...
        </div>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
      {/* -- 1. NPU Hardware Command Banner -- */}
      <div style={{
        background: "linear-gradient(135deg, rgba(20, 30, 48, 0.95), rgba(36, 59, 85, 0.9))",
        border: "1px solid rgba(0, 200, 245, 0.35)",
        borderRadius: "var(--radius-md)",
        padding: "8px 12px",
        position: "relative",
        overflow: "hidden",
      }}>
        <div style={{
          position: "absolute",
          top: 0,
          left: 0,
          right: 0,
          height: 2,
          background: "linear-gradient(90deg, #00f2fe, #4facfe, #00f2fe)",
        }} />

        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 2 }}>
              <span style={{ fontSize: 20 }}>⚡</span>
              <h2 style={{ fontSize: "14px", fontWeight: 800, color: "#fff", margin: 0 }}>
                {status?.device_name || (status?.architecture ? `${status.architecture}™ AI Processor` : "Hailo™ AI Processor")}
              </h2>
              <span className="chip chip--blue" style={{ fontSize: "10px", fontWeight: 700, padding: "1px 6px" }}>
                PCIE GEN2 X1
              </span>
            </div>
            <p style={{ margin: 0, fontSize: "11px", color: "rgba(255, 255, 255, 0.75)", maxWidth: 640 }}>
              Dedicated NPU providing <strong>{status?.compute_tops ? `${status.compute_tops} TOPS` : "13-26 TOPS"}</strong> compute on Raspberry Pi 5.
            </p>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 4,
              background: "rgba(34, 197, 94, 0.15)",
              border: "1px solid rgba(34, 197, 94, 0.4)",
              color: "#4ade80",
              fontSize: "11px",
              fontWeight: 700,
              padding: "2px 8px",
              borderRadius: "12px",
            }}>
              <span style={{ width: 6, height: 6, borderRadius: "50%", background: "#4ade80", display: "inline-block" }} />
              {status?.driver_status === "Operational (PCIe Link Ready)" || status?.device_present
                ? `OPERATIONAL (${status?.compute_tops || 13} TOPS)`
                : (status?.driver_status || "UNKNOWN")}
            </span>
            <button
              className="btn btn-secondary btn-xs"
              onClick={loadData}
              disabled={loading}
              style={{ display: "flex", alignItems: "center", gap: 4 }}
            >
              🔄 Refresh
            </button>
          </div>
        </div>

        {/* Specs Grid */}
        <div style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(130px, 1fr))",
          gap: "4px 8px",
          marginTop: "6px",
          paddingTop: "6px",
          borderTop: "1px solid rgba(255, 255, 255, 0.1)",
        }}>
          <div>
            <div style={{ fontSize: "10px", color: "rgba(255, 255, 255, 0.5)", textTransform: "uppercase", fontWeight: 600 }}>Architecture</div>
            <div style={{ fontSize: "12px", color: "#fff", fontWeight: 700 }}>{status?.architecture || "Hailo-8"}</div>
          </div>
          <div>
            <div style={{ fontSize: "10px", color: "rgba(255, 255, 255, 0.5)", textTransform: "uppercase", fontWeight: 600 }}>Firmware</div>
            <div style={{ fontSize: "12px", color: "#fff", fontWeight: 700 }}>{status?.firmware_version || "Unknown"}</div>
          </div>
          <div>
            <div style={{ fontSize: "10px", color: "rgba(255, 255, 255, 0.5)", textTransform: "uppercase", fontWeight: 600 }}>Device BDF</div>
            <div style={{ fontSize: "12px", color: "#fff", fontWeight: 700 }}>{status?.device_bdf || "0001:01:00.0"}</div>
          </div>
          <div>
            <div style={{ fontSize: "10px", color: "rgba(255, 255, 255, 0.5)", textTransform: "uppercase", fontWeight: 600 }}>VDevice Pipeline</div>
            <div style={{ fontSize: "12px", color: "#38bdf8", fontWeight: 700 }}>{status?.active_pipeline || (status?.compute_tops ? `Hailo PCIe (${status.compute_tops} TOPS)` : "Hailo PCIe VDevice")}</div>
          </div>
        </div>
      </div>

      {/* -- 2. Official Hailo Examples Catalog -- */}
      <div>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px" }}>
          <h3 style={{ fontSize: "13px", fontWeight: 700, color: "var(--text-primary)", margin: 0 }}>
            Official Hailo Example Pipelines
          </h3>
        </div>

        <div style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fill, minmax(280px, 1fr))",
          gap: "8px",
        }}>
          {examples.map((ex) => (
            <div
              key={ex.id}
              style={{
                background: "var(--bg-surface)",
                border: "1px solid var(--border-subtle)",
                borderRadius: "var(--radius-md)",
                padding: "8px 10px",
                display: "flex",
                flexDirection: "column",
                justifyContent: "space-between",
                gap: "6px",
                transition: "transform 0.2s ease, border-color 0.2s ease",
              }}
            >
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, marginBottom: 4 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <span style={{ fontSize: 18 }}>{ex.icon}</span>
                    <span style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-primary)" }}>
                      {ex.name}
                    </span>
                  </div>
                  <span className={`chip ${ex.ready ? "chip--green" : "chip--blue"}`} style={{ fontSize: "9px", padding: "1px 4px" }}>
                    {ex.ready ? "✓ READY" : "INSTALLED"}
                  </span>
                </div>

                <div style={{ fontSize: "10px", color: "var(--accent-cyan)", fontWeight: 600, marginBottom: 4 }}>
                  🎯 {ex.task}
                </div>

                <p style={{ fontSize: "10.5px", color: "var(--text-secondary)", lineHeight: 1.35, margin: "0 0 6px 0" }}>
                  {ex.description}
                </p>

                <div style={{
                  background: "var(--bg-surface-raised)",
                  borderRadius: "var(--radius-md)",
                  padding: "8px 10px",
                  fontSize: "11px",
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                  border: "1px solid var(--border-subtle)",
                }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span style={{ color: "var(--text-muted)" }}>Target HEF:</span>
                    <strong style={{ color: "var(--text-primary)", fontFamily: "monospace" }}>{ex.hef_model}</strong>
                  </div>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span style={{ color: "var(--text-muted)" }}>Resolution:</span>
                    <span style={{ color: "var(--text-primary)" }}>{ex.input_resolution}</span>
                  </div>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span style={{ color: "var(--text-muted)" }}>Inference Rate:</span>
                    <span style={{ color: "var(--accent-green)", fontWeight: 600 }}>{ex.fps_target}</span>
                  </div>
                </div>
              </div>

              <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 4 }}>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={inspecting}
                  onClick={() => handleInspect(ex.hef_model)}
                  style={{ display: "flex", alignItems: "center", gap: 6, fontSize: "11px" }}
                >
                  🔍 Inspect Tensors
                </button>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* -- 3. Installed HEF Models Table -- */}
      <div>
        <div style={{ marginBottom: "var(--space-md)" }}>
          <h3 style={{ fontSize: "var(--font-lg)", fontWeight: 700, color: "var(--text-primary)", margin: 0 }}>
            Compiled Hailo Model Inventory
          </h3>
          <p style={{ margin: "4px 0 0", fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>
            HEF neural network binaries on the Raspberry Pi. The Hailo NPU accelerates <strong>Person & Vehicle</strong> (YOLO11s by default, YOLOv8s as backup), <strong>Animals</strong>, and <strong>PPE Safety Gear</strong>, while your remaining models run concurrently on the CPU via OpenVINO/YuNet.
          </p>
        </div>

        <div style={{
          background: "var(--bg-surface)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-lg)",
          overflow: "hidden",
        }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "var(--font-sm)", textAlign: "left" }}>
            <thead>
              <tr style={{ background: "var(--bg-surface-raised)", borderBottom: "1px solid var(--border-subtle)" }}>
                <th style={{ padding: "12px 16px", color: "var(--text-muted)", fontWeight: 600 }}>Model Filename</th>
                <th style={{ padding: "12px 16px", color: "var(--text-muted)", fontWeight: 600 }}>Task Category</th>
                <th style={{ padding: "12px 16px", color: "var(--text-muted)", fontWeight: 600 }}>Architecture</th>
                <th style={{ padding: "12px 16px", color: "var(--text-muted)", fontWeight: 600 }}>Size</th>
                <th style={{ padding: "12px 16px", color: "var(--text-muted)", fontWeight: 600 }}>Pipeline Status</th>
                <th style={{ padding: "12px 16px", color: "var(--text-muted)", fontWeight: 600, textAlign: "right" }}>Action</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m, idx) => (
                <tr
                  key={idx}
                  style={{
                    borderBottom: idx < models.length - 1 ? "1px solid var(--border-subtle)" : "none",
                    background: m.in_use ? "rgba(0, 200, 245, 0.04)" : "transparent",
                  }}
                >
                  <td style={{ padding: "12px 16px", fontWeight: 600, color: "var(--text-primary)", fontFamily: "monospace" }}>
                    {m.filename}
                  </td>
                  <td style={{ padding: "12px 16px", color: "var(--text-secondary)" }}>
                    {m.task}
                  </td>
                  <td style={{ padding: "12px 16px" }}>
                    <span className="chip chip--blue" style={{ fontSize: "10px", padding: "1px 6px" }}>
                      {m.architecture}
                    </span>
                  </td>
                  <td style={{ padding: "12px 16px", color: "var(--text-muted)" }}>
                    {m.size_mb} MB
                  </td>
                  <td style={{ padding: "12px 16px" }}>
                    {m.in_use ? (
                      <span className="chip chip--green" style={{ fontSize: "10px", padding: "1px 6px" }}>
                        ● {m.active_purpose || "Active RTSP Pipeline"}
                      </span>
                    ) : (
                      <span className="chip chip--gray" style={{ fontSize: "10px", padding: "1px 6px" }}>
                        Available (Standby)
                      </span>
                    )}
                  </td>
                  <td style={{ padding: "12px 16px", textAlign: "right" }}>
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs"
                      onClick={() => handleInspect(m.filename)}
                      style={{ fontSize: "11px" }}
                    >
                      Inspect
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* -- 4. Inspect Model Topology Modal -- */}
      {inspectModal && (
        <div className="modal-backdrop" onClick={() => setInspectModal(null)}>
          <div
            className="modal"
            style={{ maxWidth: 620, width: "95%" }}
            onClick={(e) => e.stopPropagation()}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "var(--space-md)" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <span style={{ fontSize: 24 }}>⚡</span>
                <div>
                  <h3 style={{ fontSize: "var(--font-lg)", fontWeight: 700, color: "var(--text-primary)", margin: 0 }}>
                    HEF Architecture Inspection
                  </h3>
                  <span style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)", fontFamily: "monospace" }}>
                    {inspectModal.filename} ({inspectModal.size_mb} MB)
                  </span>
                </div>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setInspectModal(null)}
                style={{ fontSize: 18, lineHeight: 1 }}
              >
                ✕
              </button>
            </div>

            <div style={{
              background: "rgba(34, 197, 94, 0.1)",
              border: "1px solid rgba(34, 197, 94, 0.3)",
              borderRadius: "var(--radius-md)",
              padding: "10px 14px",
              marginBottom: "var(--space-md)",
              display: "flex",
              alignItems: "center",
              gap: 10,
            }}>
              <span style={{ color: "#4ade80", fontSize: 18 }}>✓</span>
              <div style={{ fontSize: "var(--font-xs)", color: "var(--text-primary)" }}>
                <strong>Hardware Verification:</strong> Compiled and validated for Hailo PCIe acceleration.
              </div>
            </div>

            {/* Input Streams */}
            <div style={{ marginBottom: "var(--space-md)" }}>
              <h4 style={{ fontSize: "var(--font-sm)", fontWeight: 700, color: "var(--text-primary)", marginBottom: 8 }}>
                Input Virtual Streams
              </h4>
              {inspectModal.input_streams?.length ? (
                inspectModal.input_streams.map((inp, idx) => (
                  <div
                    key={idx}
                    style={{
                      background: "var(--bg-surface)",
                      border: "1px solid var(--border-subtle)",
                      borderRadius: "var(--radius-md)",
                      padding: "8px 12px",
                      fontSize: "12px",
                      marginBottom: 6,
                      fontFamily: "monospace",
                      display: "flex",
                      justifyContent: "space-between",
                    }}
                  >
                    <span style={{ color: "var(--accent-cyan)" }}>{inp.name}</span>
                    <span style={{ color: "var(--text-primary)" }}>Shape: {JSON.stringify(inp.shape)} ({inp.format})</span>
                  </div>
                ))
              ) : (
                <div style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>
                  Standard HWC [640, 640, 3] UINT8 input stream.
                </div>
              )}
            </div>

            {/* Output Streams */}
            <div style={{ marginBottom: "var(--space-lg)" }}>
              <h4 style={{ fontSize: "var(--font-sm)", fontWeight: 700, color: "var(--text-primary)", marginBottom: 8 }}>
                Output Virtual Streams & Post-Processing
              </h4>
              {inspectModal.output_streams?.length ? (
                inspectModal.output_streams.map((out, idx) => (
                  <div
                    key={idx}
                    style={{
                      background: "var(--bg-surface)",
                      border: "1px solid var(--border-subtle)",
                      borderRadius: "var(--radius-md)",
                      padding: "8px 12px",
                      fontSize: "12px",
                      marginBottom: 6,
                      fontFamily: "monospace",
                      display: "flex",
                      justifyContent: "space-between",
                    }}
                  >
                    <span style={{ color: "var(--accent-purple)" }}>{out.name}</span>
                    <span style={{ color: "var(--text-primary)" }}>Shape: {JSON.stringify(out.shape)} ({out.order || out.format})</span>
                  </div>
                ))
              ) : (
                <div style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>
                  Native HAILO_NMS hardware post-processed output streams.
                </div>
              )}
            </div>

            <div style={{ display: "flex", justifyContent: "flex-end" }}>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => setInspectModal(null)}
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

/* -- Audit Trail Tab ----------------------------------------------- */
const AUDIT_ACTION_OPTIONS = [
  "", "auth.login", "auth.login_failed", "auth.login_locked", "auth.logout",
  "config.update", "config.detection_update", "config.notifications_update",
  "camera.save", "camera.bulk_update", "camera.delete", "camera.zones_update",
  "model.update", "model.toggle", "person.enroll_face", "person.enroll_body",
  "person.enroll_event", "person.delete", "person.reference_delete",
  "person.update", "person.cluster_name", "person.ignore", "person.restore",
  "system.purge_data", "system.auto_purge", "system.restore", "system.backup_download",
  "system.restart", "system.siren", "event.delete", "notification.test",
  "report.export_csv", "report.export_xlsx",
];

function auditChipClass(action) {
  if (!action) return "chip--gray";
  if (action.includes("failed") || action.includes("locked")) return "chip--red";
  if (action.startsWith("auth.login") || action === "auth.logout") return "chip--green";
  if (action.includes("delete") || action.includes("purge") || action.includes("restore")) return "chip--yellow";
  if (action.startsWith("person.")) return "chip--blue";
  return "chip--gray";
}

function AuditTab({ showToast }) {
  const PAGE_SIZE = 50;
  const [entries, setEntries] = useState([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [page, setPage] = useState(0);
  const [draft, setDraft] = useState({ action: "", username: "", search: "" });
  const [filters, setFilters] = useState({ action: "", username: "", search: "" });
  const [expanded, setExpanded] = useState(null);

  const fetchAudit = useCallback(async (targetPage, activeFilters) => {
    setLoading(true);
    try {
      const params = new URLSearchParams({
        limit: String(PAGE_SIZE),
        offset: String(targetPage * PAGE_SIZE),
      });
      if (activeFilters.action) params.set("action", activeFilters.action);
      if (activeFilters.username) params.set("username", activeFilters.username.trim());
      if (activeFilters.search) params.set("search", activeFilters.search.trim());
      const res = await fetch(`/api/v1/audit?${params.toString()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setEntries(Array.isArray(data.entries) ? data.entries : []);
      setTotal(data.total || 0);
    } catch {
      showToast("Failed to load audit trail", "error");
      setEntries([]);
      setTotal(0);
    }
    setLoading(false);
  }, [showToast]);

  useEffect(() => { fetchAudit(page, filters); }, [page, filters, fetchAudit]);

  const applyFilters = (e) => {
    if (e) e.preventDefault();
    setPage(0);
    setFilters({ ...draft });
  };

  const fmtTime = (ts) => ts ? new Date(ts * 1000).toLocaleString() : "—";
  const pageCount = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div>
      <section className="lcs-panel" style={{ marginTop: 0 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "var(--space-sm)" }}>
          <div>
            <h2 style={{ margin: 0, fontSize: "var(--font-lg)" }}>Administrative Audit Trail</h2>
            <p style={{ margin: "4px 0 0", color: "var(--text-muted)", fontSize: "var(--font-xs)" }}>
              Append-only record of logins, configuration changes, enrollments, backups, restores and deletions.
              Credentials and camera URLs are never stored.
            </p>
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => fetchAudit(page, filters)} disabled={loading}>
            {loading ? "Loading…" : "Refresh"}
          </button>
        </div>

        <form onSubmit={applyFilters} className="lcs-toolbar" style={{ flexWrap: "wrap", gap: "var(--space-sm)" }}>
          <select
            className="form-input form-select"
            value={draft.action}
            onChange={(e) => setDraft({ ...draft, action: e.target.value })}
            aria-label="Filter by action"
          >
            {AUDIT_ACTION_OPTIONS.map((a) => (
              <option key={a || "all"} value={a}>{a || "All actions"}</option>
            ))}
          </select>
          <input
            className="form-input"
            placeholder="Username"
            value={draft.username}
            onChange={(e) => setDraft({ ...draft, username: e.target.value })}
            aria-label="Filter by username"
          />
          <input
            className="form-input"
            placeholder="Search target or details"
            value={draft.search}
            onChange={(e) => setDraft({ ...draft, search: e.target.value })}
            aria-label="Search audit entries"
          />
          <button type="submit" className="btn btn-primary btn-sm">Apply</button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => { setDraft({ action: "", username: "", search: "" }); setFilters({ action: "", username: "", search: "" }); setPage(0); }}
          >
            Clear
          </button>
        </form>

        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "11px" }}>
            <thead>
              <tr style={{ textAlign: "left", color: "var(--text-muted)", textTransform: "uppercase" }}>
                <th style={{ padding: "4px 8px", borderBottom: "1px solid var(--border-subtle)" }}>Time</th>
                <th style={{ padding: "4px 8px", borderBottom: "1px solid var(--border-subtle)" }}>User</th>
                <th style={{ padding: "4px 8px", borderBottom: "1px solid var(--border-subtle)" }}>Action</th>
                <th style={{ padding: "4px 8px", borderBottom: "1px solid var(--border-subtle)" }}>Target</th>
                <th style={{ padding: "4px 8px", borderBottom: "1px solid var(--border-subtle)" }}>IP</th>
                <th style={{ padding: "4px 8px", borderBottom: "1px solid var(--border-subtle)" }} />
              </tr>
            </thead>
            <tbody>
              {entries.length === 0 && !loading && (
                <tr>
                  <td colSpan={6} style={{ padding: "16px", textAlign: "center", color: "var(--text-muted)" }}>
                    No audit entries match these filters.
                  </td>
                </tr>
              )}
              {entries.map((entry) => (
                <React.Fragment key={entry.id}>
                  <tr style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                    <td style={{ padding: "4px 8px", whiteSpace: "nowrap" }}>{fmtTime(entry.timestamp)}</td>
                    <td style={{ padding: "4px 8px" }}>{entry.username || "—"}</td>
                    <td style={{ padding: "4px 8px" }}>
                      <span className={`chip ${auditChipClass(entry.action)}`} style={{ fontSize: "10px", padding: "1px 5px" }}>{entry.action}</span>
                    </td>
                    <td style={{ padding: "4px 8px", wordBreak: "break-all" }}>{entry.target || "—"}</td>
                    <td style={{ padding: "4px 8px", color: "var(--text-muted)" }}>{entry.ip_address || "—"}</td>
                    <td style={{ padding: "4px 8px", textAlign: "right" }}>
                      {entry.details && (
                        <button
                          type="button"
                          className="btn btn-ghost btn-xs"
                          onClick={() => setExpanded(expanded === entry.id ? null : entry.id)}
                        >
                          {expanded === entry.id ? "Hide" : "Details"}
                        </button>
                      )}
                    </td>
                  </tr>
                  {expanded === entry.id && entry.details && (
                    <tr>
                      <td colSpan={6} style={{ padding: "4px 8px", background: "var(--bg-surface-raised)" }}>
                        <pre style={{ margin: 0, whiteSpace: "pre-wrap", wordBreak: "break-all", fontSize: "10px" }}>
                          {JSON.stringify(entry.details, null, 2)}
                        </pre>
                      </td>
                    </tr>
                  )}
                </React.Fragment>
              ))}
            </tbody>
          </table>
        </div>

        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "var(--space-sm)", flexWrap: "wrap" }}>
          <span style={{ color: "var(--text-muted)", fontSize: "var(--font-xs)" }}>
            {total === 0 ? "0 entries" : `Showing ${page * PAGE_SIZE + 1}–${Math.min((page + 1) * PAGE_SIZE, total)} of ${total}`}
          </span>
          <div style={{ display: "flex", gap: "var(--space-sm)" }}>
            <button type="button" className="btn btn-secondary btn-sm" disabled={page === 0 || loading} onClick={() => setPage((p) => Math.max(0, p - 1))}>Previous</button>
            <span style={{ alignSelf: "center", fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>Page {page + 1} / {pageCount}</span>
            <button type="button" className="btn btn-secondary btn-sm" disabled={page + 1 >= pageCount || loading} onClick={() => setPage((p) => p + 1)}>Next</button>
          </div>
        </div>
      </section>
    </div>
  );
}

/* -- Advanced Configuration Tab ------------------------------------ */
const ADVANCED_GROUPS = [
  {
    key: "identity",
    title: "Site & Dashboard Identity",
    subtitle: "Names shown on the dashboard, login screen and in reports.",
    fields: [
      { path: ["site", "name"], label: "Site Name", type: "text", placeholder: "Main Office", help: "Shown in system information and health reports." },
      { path: ["device", "id"], label: "Device ID", type: "text", placeholder: "EDGE-7F4A92", help: "Identifier reported to monitoring and MQTT." },
      { path: ["session", "dashboard_brand"], label: "Dashboard Brand", type: "text", placeholder: "SCANALITIX EDGE AI" },
      { path: ["session", "dashboard_tagline"], label: "Dashboard Tagline", type: "text", placeholder: "Keeping an Eye on Every Move that Matters" },
    ],
  },
  {
    key: "session",
    title: "Login Page Session Display",
    subtitle: "Control what the login screen reveals about the session policy.",
    fields: [
      { path: ["session", "logout_countdown_visible"], label: "Show Session Countdown", type: "switch", help: "Display the remaining minutes before automatic logout on the login page." },
    ],
  },
  {
    key: "inference",
    title: "Inference Engine",
    subtitle: "CPU and frame limits. Applied after a service restart.",
    fields: [
      { path: ["inference", "cpu_threads"], label: "CPU Threads", type: "range", min: 1, max: 32, step: 1, fallback: 2, help: "Threads reserved for the CPU fallback path." },
      { path: ["inference", "image_size"], label: "Model Input Size", type: "range", min: 160, max: 1280, step: 32, fallback: 640, unit: "px", help: "Square input size fed to the detector." },
      { path: ["inference", "stale_frame_seconds"], label: "Stale Frame Timeout", type: "range", min: 1, max: 60, step: 1, fallback: 5, unit: "s", help: "Frames older than this are skipped instead of analysed." },
    ],
  },
  {
    key: "events",
    title: "Event Cooldowns & Suppression",
    subtitle: "How often the same subject can raise another alert.",
    fields: [
      { path: ["events", "same_presence_is_one_event"], label: "One Presence Equals One Event", type: "switch" },
      { path: ["events", "person_cooldown_seconds"], label: "Known person event cooldown", type: "range", min: 0, max: 86400, step: 1, fallback: 45, unit: "s", help: "Suppresses repeat known-person event records. Zero disables this cooldown." },
      { path: ["events", "anonymous_cooldown_seconds"], label: "Unknown person event cooldown", type: "range", min: 0, max: 86400, step: 1, fallback: 45, unit: "s", help: "Suppresses repeat unknown-person event records. Notification cooldown is separate." },
      { path: ["events", "object_cooldown_seconds"], label: "Object Cooldown", type: "range", min: 0, max: 86400, step: 30, fallback: 300, unit: "s", help: "Vehicles, animals, fire and weapon alerts." },
      { path: ["events", "crowd_alert_cooldown_seconds"], label: "Crowd Cooldown", type: "range", min: 10, max: 3600, step: 10, fallback: 60, unit: "s" },
      { path: ["events", "hazard_confirmation_frames"], label: "Hazard Confirmation Frames", type: "range", min: 1, max: 5, step: 1, fallback: 2, help: "Consistent sightings before Fire, Weapon, or Fall alerts fire." },
      { path: ["events", "fire_smoke_static_interval_seconds"], label: "Static Scene Fire Poll", type: "range", min: 1.5, max: 30, step: 0.5, fallback: 12, unit: "s", help: "CPU polling interval for fire/smoke when no motion is present." },
      { path: ["events", "delivery_detection_enabled"], label: "Doorstep Parcel Detection", type: "switch", help: "Classify stationary parcels near door ROIs as parcel_delivered." },
      { path: ["events", "alpr_enabled"], label: "License Plate ROI & OCR", type: "switch", help: "Locate license plates on confirmed vehicles and run optional local OCR." },
      { path: ["events", "pose_action_alerts_enabled"], label: "Pose Action Tags", type: "switch", help: "Tag hands_raised, crouching, and climbing postures via Hailo pose." },
    ],
  },
  {
    key: "identity-matching",
    title: "Identity & Verification Policies",
    subtitle: "Verification hits and retention policies. Model confidence thresholds are managed in AI Models.",
    fields: [
      { path: ["events", "body_identity_enabled"], label: "Body Appearance Matching", type: "switch", help: "Match enrolled clothing and body appearance across cameras." },
      { path: ["events", "face_match_threshold"], label: "Face match similarity", type: "range", min: 0.30, max: 0.95, step: 0.01, fallback: 0.48, help: "Minimum similarity to an enrolled face on a 0–1 scale." },
      { path: ["events", "face_match_margin"], label: "Face match margin", type: "range", min: 0, max: 0.30, step: 0.01, fallback: 0.05, help: "Minimum lead over the next enrolled match." },
      { path: ["events", "body_similarity_threshold"], label: "Body match similarity", type: "range", min: 0.50, max: 0.99, step: 0.01, fallback: 0.90, help: "Minimum similarity for a clothing or appearance candidate." },
      { path: ["events", "body_confirmation_hits"], label: "Body Confirmation Hits", type: "range", min: 1, max: 30, step: 1, fallback: 4, help: "Consecutive frames required before body match is confirmed." },
      { path: ["events", "identity_confirmation_hits"], label: "Face Confirmation Hits", type: "range", min: 1, max: 10, step: 1, fallback: 2, help: "Consecutive face detections required before identity is locked." },
      { path: ["events", "anonymous_identity_retention_hours"], label: "Unknown Face Retention", type: "range", min: 1, max: 720, step: 1, fallback: 720, unit: "h" },
      { path: ["events", "anonymous_identity_max_records"], label: "Unknown Face Record Cap", type: "range", min: 100, max: 50000, step: 100, fallback: 4000, help: "Keeps SD card usage bounded." },
      { path: ["events", "ignored_identity_retention_days"], label: "Ignored Identity Retention", type: "range", min: 1, max: 3650, step: 1, fallback: 30, unit: "d" },
    ],
  },
  {
    key: "face-backfill",
    title: "Snapshot Face Backfill",
    subtitle: "Recover faces from saved event snapshots for review.",
    fields: [
      { path: ["events", "event_face_scan_enabled"], label: "Snapshot Face Scan", type: "switch" },
      { path: ["events", "event_face_scan_interval_seconds"], label: "Scan Interval", type: "range", min: 10, max: 3600, step: 10, fallback: 30, unit: "s" },
      { path: ["events", "event_face_scan_batch_size"], label: "Batch Size", type: "range", min: 1, max: 50, step: 1, fallback: 16 },
      { path: ["events", "event_face_scan_lookback_days"], label: "Lookback Window", type: "range", min: 1, max: 90, step: 1, fallback: 7, unit: "d" },
      { path: ["events", "event_face_scan_min_age_seconds"], label: "Minimum Event Age", type: "range", min: 0, max: 3600, step: 10, fallback: 10, unit: "s" },
      { path: ["events", "event_face_scan_min_person_height"], label: "Minimum Person Height", type: "range", min: 32, max: 2000, step: 8, fallback: 160, unit: "px", help: "Smaller people are marked scanned to save CPU." },
    ],
  },
  {
    key: "health",
    title: "Watchdog & Health Alerts",
    subtitle: "Unattended-site supervision for cameras, disk, thermals and the NPU.",
    fields: [
      { path: ["health", "watchdog_enabled"], label: "Health Watchdog", type: "switch" },
      { path: ["health", "check_interval_seconds"], label: "Check Interval", type: "range", min: 5, max: 300, step: 5, fallback: 15, unit: "s" },
      { path: ["health", "camera_offline_seconds"], label: "Camera Offline After", type: "range", min: 10, max: 3600, step: 5, fallback: 10, unit: "s" },
      { path: ["health", "camera_re_alert_seconds"], label: "Camera Re-alert", type: "range", min: 60, max: 86400, step: 60, fallback: 1800, unit: "s" },
      { path: ["health", "disk_alert_percent"], label: "Disk Alert Threshold", type: "range", min: 10, max: 100, step: 1, fallback: 85, unit: "%" },
      { path: ["health", "disk_re_alert_seconds"], label: "Disk Re-alert", type: "range", min: 60, max: 86400, step: 60, fallback: 3600, unit: "s" },
      { path: ["health", "low_disk_clip_pause_percent"], label: "Pause Clips At", type: "range", min: 10, max: 100, step: 1, fallback: 92, unit: "%" },
      { path: ["health", "thermal_alert_celsius"], label: "Thermal Alert", type: "range", min: 40, max: 110, step: 1, fallback: 79, unit: "°C" },
      { path: ["health", "thermal_re_alert_seconds"], label: "Thermal Re-alert", type: "range", min: 60, max: 86400, step: 60, fallback: 900, unit: "s" },
      { path: ["health", "hailo_alert_enabled"], label: "Hailo NPU Alerts", type: "switch" },
    ],
  },
  {
    key: "storage",
    title: "Snapshot Storage Path",
    subtitle: "Where event snapshots are written. Retention and disk limits live under System.",
    fields: [
      { path: ["storage", "snapshot_directory"], label: "Snapshot Directory", type: "text", placeholder: "/home/pi/edge-rtsp-ai/data/snapshots", help: "Relative paths resolve against the project root." },
    ],
  },
];

const readSetting = (source, path) => path.reduce((acc, key) => (acc === null || acc === undefined ? acc : acc[key]), source);

const writeSetting = (source, path, value) => {
  const [head, ...rest] = path;
  if (rest.length === 0) return { ...(source || {}), [head]: value };
  return { ...(source || {}), [head]: writeSetting(source ? source[head] : undefined, rest, value) };
};

function AdvancedField({ field, value, onChange }) {
  const current = value === null || value === undefined ? field.fallback ?? "" : value;

  if (field.type === "switch") {
    return (
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "var(--space-md)", padding: "var(--space-sm) 0" }}>
        <div>
          <div style={{ fontSize: "var(--font-sm)", fontWeight: 600, color: "var(--text-primary)" }}>{field.label}</div>
          {field.help && <div style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)", lineHeight: 1.4 }}>{field.help}</div>}
        </div>
        <label className="toggle">
          <input type="checkbox" checked={Boolean(current)} onChange={e => onChange(e.target.checked)} />
          <span className="toggle-slider" />
        </label>
      </div>
    );
  }

  if (field.type === "text") {
    return (
      <div className="form-group" style={{ margin: 0 }}>
        <label className="form-label">{field.label}</label>
        <input
          className="form-input"
          type="text"
          value={current}
          placeholder={field.placeholder || ""}
          onChange={e => onChange(e.target.value)}
        />
        {field.help && <div style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)", marginTop: 4, lineHeight: 1.4 }}>{field.help}</div>}
      </div>
    );
  }

  const numeric = typeof current === "number" && Number.isFinite(current) ? current : field.fallback ?? field.min;
  const shown = field.step < 1 ? numeric.toFixed(2) : numeric;

  return (
    <div className="form-group" style={{ margin: 0 }}>
      <label className="form-label" style={{ display: "flex", justifyContent: "space-between", gap: "var(--space-sm)" }}>
        <span>{field.label}</span>
        <span style={{ color: "var(--accent-cyan)", fontWeight: 700, fontVariantNumeric: "tabular-nums" }}>{shown}{field.unit || ""}</span>
      </label>
      <input
        type="range"
        className="form-range"
        min={field.min}
        max={field.max}
        step={field.step}
        value={numeric}
        onChange={e => onChange(Number(e.target.value))}
      />
      {field.help && <div style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)", marginTop: 4, lineHeight: 1.4 }}>{field.help}</div>}
    </div>
  );
}

const EVENT_RULE_GROUPS = new Set(["inference", "events", "identity-matching", "face-backfill"]);

function ConfigGroups({ groups, config, onChange }) {
  return groups.map(group => (
    <details className="card" key={group.key} style={{ marginBottom: 8 }}>
      <summary>{group.title}</summary>
      {group.subtitle && <p className="form-label">{group.subtitle}</p>}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 230px), 1fr))", gap: "8px 12px" }}>
        {group.fields.map(field => (
          <AdvancedField key={field.path.join(".")} field={field}
            value={readSetting(config, field.path)}
            onChange={value => onChange(field.path, value)} />
        ))}
      </div>
    </details>
  ));
}

function SystemSettings({ showToast }) {
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false);
  return (
    <>
      <SystemTab showToast={showToast} />
      <details className="card" onToggle={e => setDiagnosticsOpen(e.currentTarget.open)}>
        <summary>Hailo accelerator diagnostics</summary>
        {diagnosticsOpen && <HailoTab showToast={showToast} />}
      </details>
    </>
  );
}

function AdvancedTab({ showToast }) {
  const [config, setConfig] = useState(null);
  const [error, setError] = useState(false);
  const [saving, setSaving] = useState(false);

  const fetchConfig = useCallback(() => {
    setError(false);
    fetch("/api/v1/config")
      .then(r => {
        if (!r.ok) throw new Error("Failed to load");
        return r.json();
      })
      .then(setConfig)
      .catch(() => setError(true));
  }, []);

  useEffect(() => {
    fetchConfig();
  }, [fetchConfig]);

  const update = (path, value) => {
    setConfig(prev => writeSetting(prev || {}, path, value));
  };

  const save = async () => {
    if (!config) return;
    setSaving(true);
    try {
      const res = await fetch("/api/v1/config", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(config),
      });
      if (res.ok) {
        showToast("Advanced configuration saved. Restart the service to apply backend changes.", "success");
        window.dispatchEvent(new Event("config_updated"));
      } else {
        const data = await res.json().catch(() => ({}));
        showToast(data.detail || "Save failed — check the values and try again", "error");
      }
    } catch {
      showToast("Network error", "error");
    }
    setSaving(false);
  };

  if (error) {
    return (
      <div style={{ textAlign: "center", padding: "var(--space-2xl)", color: "var(--accent-red)" }}>
        <p>Failed to load the backend configuration from the site device.</p>
        <button className="btn btn-secondary btn-sm" onClick={fetchConfig} style={{ marginTop: "var(--space-md)" }}>
          ⟳ Retry
        </button>
      </div>
    );
  }

  if (!config) return <div className="spinner" style={{ margin: "var(--space-xl) auto" }} />;

  return (
    <div>
      <div style={{ marginBottom: "8px" }}>
        <h3 style={{ fontSize: "14px", fontWeight: 700, color: "var(--text-primary)", margin: "0 0 2px 0" }}>Device Options</h3>
        <p style={{ fontSize: "11px", color: "var(--text-muted)", margin: 0 }}>
          Backend configuration settings validated on save and written to <code>config/local.yaml</code>.
        </p>
      </div>

      <ConfigGroups groups={ADVANCED_GROUPS.filter(group => !EVENT_RULE_GROUPS.has(group.key))} config={config} onChange={update} />

      <div className="card" style={{ position: "sticky", bottom: 0, display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px", flexWrap: "wrap", padding: "6px 12px" }}>
        <div style={{ fontSize: "11px", color: "var(--text-muted)" }}>
          Backend changes apply after service restart (<strong>System → Restart Service</strong>).
        </div>
        <button className="btn btn-primary btn-sm" onClick={save} disabled={saving}>
          {saving ? <span className="spinner" /> : null}
          Save Device Options
        </button>
      </div>
    </div>
  );
}

/* -- Main Settings Component --------------------------------------- */
export default function Settings() {
  const [tabParams, setTabParams] = useSearchParams();
  const activeTab = tabParams.get("tab") || "cameras";
  const setActiveTab = id => setTabParams({ tab: id });
  const [cameras, setCameras] = useState(() => settingsCache.cameras || []);
  const [loadingCameras, setLoadingCameras] = useState(() => !settingsCache.cameras);
  const [toast, setToast] = useState(null);

  const showToast = useCallback((message, type) => {
    setToast({ message, type });
  }, []);

  const fetchCameras = useCallback(() => {
    if (!settingsCache.cameras) setLoadingCameras(true);
    const authH = {};
    const t = localStorage.getItem("token");
    if (t) authH["Authorization"] = `Bearer ${t}`;

    fetch("/api/v1/config/cameras", {
      headers: authH,
      credentials: "include",
    })
      .then(r => r.json())
      .then(data => {
        if (Array.isArray(data)) {
          setCameras(data);
          settingsCache.cameras = data;
        }
        setLoadingCameras(false);
      })
      .catch(() => setLoadingCameras(false));
  }, []);

  useEffect(() => {
    if (activeTab === "cameras") {
      fetchCameras();
    }
  }, [activeTab, fetchCameras]);

  const tabs = [
    { id: "cameras", label: "Cameras" },
    { id: "models", label: "AI Models" },
    { id: "event-rules", label: "Event Rules" },
    { id: "notifications", label: "Notifications" },
    { id: "system", label: "System" },
    { id: "device", label: "Device Options" },
    { id: "audit", label: "Audit Log" },
  ];

  return (
    <div className={["cameras", "models"].includes(activeTab) ? "management-workspace overview-light" : undefined}>
      <div className="tabs">
        {tabs.map(tab => (
          <button
            key={tab.id}
            className={`tab-btn ${activeTab === tab.id ? "tab-btn--active" : ""}`}
            onClick={() => setActiveTab(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </div>

      <div style={{ animation: "fade-in 0.3s ease both" }}>
        <ErrorBoundary key={activeTab}>
          {activeTab === "cameras" && <CamerasTab cameras={cameras} setCameras={setCameras} showToast={showToast} loading={loadingCameras} />}
          {activeTab === "models" && <ModelsTab showToast={showToast} />}
          {activeTab === "event-rules" && <DetectionTab showToast={showToast} onNavigateToModels={() => setActiveTab("models")} />}
          {activeTab === "notifications" && <NotificationsTab showToast={showToast} />}
          {activeTab === "system" && <SystemSettings showToast={showToast} />}
          {activeTab === "device" && <AdvancedTab showToast={showToast} />}
          {activeTab === "audit" && <AuditTab showToast={showToast} />}
        </ErrorBoundary>
      </div>

      {toast && <Toast message={toast.message} type={toast.type} onClose={() => setToast(null)} />}
    </div>
  );
}
