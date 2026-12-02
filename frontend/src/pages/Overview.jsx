import React, { useEffect, useState, useCallback, useRef } from "react";
import { Link } from "react-router-dom";
import AnalyticsSection from "../components/AnalyticsSection";
import EventViewer from "../components/EventViewer";
import { DashboardDialog, DashboardTable, EventBreakdown, EventList } from "../components/DashboardDetails";
import { formatBytes } from "../utils/format";
import { useWebSocketEvent } from "../hooks/useWebSocket";
import { getSnapshotUrl, getMediaUrl } from "../config";

function CircularGauge({ value, label, color, size = 90 }) {
  const radius = 36;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (Math.min(value ?? 0, 100) / 100) * circumference;

  let displayColor = color;
  if (value > 85) displayColor = "var(--accent-red)";
  else if (value > 70) displayColor = "var(--accent-yellow)";

  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: size < 70 ? "2px" : "var(--space-sm)" }}>
      <div style={{ position: "relative", width: size, height: size }}>
        <svg width={size} height={size} viewBox="0 0 80 80" className="gauge-ring">
          <circle cx="40" cy="40" r={radius} className="gauge-track" />
          <circle
            cx="40" cy="40" r={radius}
            className="gauge-fill"
            stroke={displayColor}
            strokeDasharray={circumference}
            strokeDashoffset={offset}
          />
        </svg>
        <div style={{
          position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center",
          flexDirection: "column",
        }}>
          <span style={{ fontSize: size < 70 ? "13px" : "var(--font-xl)", fontWeight: 700, color: "var(--text-primary)" }}>
            {value == null ? "—" : `${Math.round(value)}%`}
          </span>
        </div>
      </div>
      <span style={{ fontSize: size < 70 ? "11px" : "var(--font-sm)", color: "var(--text-muted)", fontWeight: 500, textAlign: "center" }}>{label}</span>
    </div>
  );
}

function StatCard({ title, value, subtitle, accent, onClick }) {
  return (
    <button type="button" onClick={onClick} className={`stat-card stat-card--${accent} overview-stat`}>
      <span className="overview-stat-content">
        <strong>{value}</strong>
        {subtitle && <small>{subtitle}</small>}
      </span>
      <span className="overview-stat-caption">{title}<span aria-hidden="true">↗</span></span>
    </button>
  );
}

function formatUptime(seconds) {
  const d = Math.floor(seconds / 86400);
  const h = Math.floor((seconds % 86400) / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  if (d > 0) return `${d}d ${h}h ${m}m`;
  if (h > 0) return `${h}h ${m}m`;
  return `${m}m`;
}

const doorStatusLabels = {
  open: "Open", closed: "Closed", uncalibrated: "Needs calibration",
  not_configured: "Not configured", uncertain: "Uncertain", off: "Off", waiting: "Waiting",
};

const doorOpeningLabels = { door: "Door", door2: "Door 2", shutter: "Shutter", shutter2: "Shutter 2" };

function DoorStatusCard({ cameras }) {
  return (
    <section className="glass-card" style={{ padding: "var(--space-lg)", marginBottom: "var(--space-md)" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
        <h3 style={{ margin: 0 }}>Door &amp; shutter status</h3>
        <Link to="/ai-analytics" className="btn btn-ghost btn-sm">Camera rules</Link>
      </div>
      <div style={{ display: "flex", gap: 12, flexWrap: "wrap", marginTop: 12 }}>
        {cameras.map(camera => {
          const openings = [
            "door",
            ...(camera.door2_state_roi ? ["door2"] : []),
            "shutter",
            ...(camera.shutter2_state_roi ? ["shutter2"] : []),
          ];
          return (
            <div key={camera.id} style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <strong>{camera.name || camera.id}</strong>
              {openings.map(kind => {
                const status = kind === "door" ? camera.door_state : camera.door_state?.[kind];
                const state = status?.state || (camera[`${kind}_state_roi`] ? "waiting" : "not_configured");
                const color = state === "closed" ? "green" : state === "open" ? "blue" :
                  ["uncalibrated", "uncertain"].includes(state) ? "yellow" : "gray";
                return <span key={kind} className={`chip chip--${color}`}>
                  {doorOpeningLabels[kind]} · {doorStatusLabels[state] || doorStatusLabels.waiting}
                </span>;
              })}
            </div>
          );
        })}
        {cameras.length === 0 && <span>No cameras available</span>}
      </div>
    </section>
  );
}

function CameraStatusRow({ cameras, statusMap = {} }) {
  return (
    <div className="glass-card" style={{ padding: "var(--space-xl)", display: "flex", flexDirection: "column", height: "100%" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "var(--space-lg)" }}>
        <h3 style={{ fontSize: "var(--font-md)", fontWeight: 600, color: "var(--text-primary)", margin: 0 }}>
          📹 Camera Status
        </h3>
        <Link to="/cameras" className="btn btn-ghost btn-sm" style={{ fontSize: "var(--font-xs)" }}>
          View Live Streams ›
        </Link>
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-md)", flex: 1 }}>
        {cameras.map(cam => {
          const status = statusMap[cam.id] || {};
          const online = cam.enabled && (status.connected === true);
          const connecting = cam.enabled && status.state === "connecting";
          const frameAge = status.frame_age_seconds;
          return (
            <div key={cam.id} style={{
              display: "flex", alignItems: "center", justifyContent: "space-between",
              padding: "var(--space-md) var(--space-lg)",
              background: "var(--bg-surface-raised)",
              borderRadius: "var(--radius-md)",
              border: `1px solid ${cam.enabled && !online && !connecting ? "rgba(239,68,68,0.45)" : "var(--border-subtle)"}`,
            }}>
              <div style={{ display: "flex", alignItems: "center", gap: "var(--space-md)" }}>
                <span className={online ? "live-dot" : "live-dot live-dot--offline"} />
                <div>
                  <div style={{ fontSize: "var(--font-base)", fontWeight: 600, color: "var(--text-primary)" }}>{cam.name}</div>
                  <div style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>
                    {cam.id}

                    {frameAge != null ? ` • last frame ${Math.round(frameAge)}s ago` : ""}
                    {status.reconnects > 0 ? ` • reconnects ${status.reconnects}` : ""}
                  </div>
                  {status.last_error && !online && (
                    <div style={{ fontSize: "10px", color: "var(--accent-red)", marginTop: 2, maxWidth: 280, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={status.last_error}>
                      {status.last_error}
                    </div>
                  )}
                </div>
              </div>
              <span className={!cam.enabled ? "chip chip--gray" : online ? "chip chip--green" : connecting ? "chip chip--blue" : "chip chip--red"}>
                {!cam.enabled ? "Disabled" : online ? "Online & Processing" : connecting ? "Connecting…" : "Offline / No frames"}
              </span>
            </div>
          );
        })}
        {cameras.length === 0 && (
          <div style={{ textAlign: "center", padding: "var(--space-xl)", color: "var(--text-muted)" }}>
            No cameras configured
          </div>
        )}
      </div>
    </div>
  );
}

function RecentEvents({ events, onSelectEvent }) {
  return (
    <div className="glass-card" style={{ padding: "var(--space-xl)", display: "flex", flexDirection: "column", height: "100%" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "var(--space-lg)" }}>
        <h3 style={{ fontSize: "var(--font-md)", fontWeight: 600, color: "var(--text-primary)", margin: 0 }}>
          ⚡ Recent Live Events
        </h3>
        <Link to="/events" className="btn btn-ghost btn-sm" style={{ fontSize: "var(--font-xs)" }}>
          All Events ›
        </Link>
      </div>
      {events.length === 0 ? (
        <div style={{ textAlign: "center", padding: "var(--space-2xl)", color: "var(--text-muted)", fontSize: "var(--font-base)" }}>
          No events recorded yet
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-sm)", flex: 1, overflowY: "auto", maxHeight: 420 }}>
          {events.slice(0, 8).map((evt, i) => (
            <div
              key={evt.event_id || i}
              onClick={() => onSelectEvent && onSelectEvent(evt.event_id)}
              style={{
                display: "flex", alignItems: "center", justifyContent: "space-between",
                padding: "var(--space-sm) var(--space-md)",
                borderRadius: "var(--radius-sm)",
                background: i % 2 === 0 ? "var(--bg-surface)" : "var(--bg-surface-raised)",
                cursor: "pointer",
                transition: "background var(--transition-fast)",
              }}
              onMouseEnter={e => e.currentTarget.style.background = "var(--bg-surface-hover)"}
              onMouseLeave={e => e.currentTarget.style.background = i % 2 === 0 ? "rgba(255,255,255,0.02)" : "var(--bg-surface-raised)"}
              title="Click to view snapshot details in popup"
            >
              <div style={{ display: "flex", alignItems: "center", gap: "var(--space-md)" }}>
                {evt.snapshot_path ? (
                  <img
                    src={getSnapshotUrl(evt.snapshot_path)}
                    alt="snap"
                    style={{ width: 44, height: 32, objectFit: "cover", borderRadius: "var(--radius-sm)", border: "1px solid var(--border-subtle)" }}
                  />
                ) : (
                  <div style={{ width: 44, height: 32, background: "var(--bg-card)", borderRadius: "var(--radius-sm)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: "10px", color: "var(--text-muted)" }}>
                    No img
                  </div>
                )}
                <div>
                  <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)" }}>
                    <span className={`chip chip--${evt.object_type === "person" ? "blue" : "yellow"}`} style={{ fontSize: "11px", padding: "1px 6px" }}>
                      {(evt.class_name || "person").toUpperCase()}
                    </span>
                    {evt.identity_status === 'known' && evt.identity_method !== 'body' && evt.person_name ? (
                      <strong style={{ fontSize: "var(--font-sm)", color: "var(--accent-green)", display: "flex", alignItems: "center", gap: 3 }}>
                        <span>✓</span> {evt.person_name}
                      </strong>
                    ) : (evt.identity_status === 'appearance' || evt.identity_method === 'body' || evt.attributes?.appearance_candidate) ? (
                      <span style={{ fontSize: "11px", color: "var(--accent-yellow)", fontWeight: 600 }}>
                        {evt.confidence ? `${Math.round(evt.confidence * 100)}%` : ""} (similarity)
                      </span>
                    ) : (
                      <strong style={{ fontSize: "var(--font-sm)", color: "var(--text-primary)" }}>
                        {evt.confidence ? `${Math.round(evt.confidence * 100)}%` : ""}
                      </strong>
                    )}
                  </div>
                  <div style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>
                    {evt.camera_id}
                  </div>
                </div>
              </div>
              <span style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>
                {new Date(evt.start_time * 1000).toLocaleTimeString()}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function KnownFacesDashboardWidget({ people, activity, onSelectEvent }) {
  return (
    <div className="glass-card" style={{ padding: "var(--space-xl)", display: "flex", flexDirection: "column", gap: "var(--space-md)" }}>
      {/* Widget Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "var(--space-sm)" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)", flexWrap: "wrap" }}>
          <h3 style={{ fontSize: "var(--font-md)", fontWeight: 700, color: "var(--text-primary)", margin: 0, display: "flex", alignItems: "center", gap: 6 }}>
            <span>👤</span> Recognized Faces & Known People
          </h3>
          <span className="chip chip--green" style={{ fontSize: "11px", padding: "1px 7px" }}>
            {people.length} Enrolled
          </span>
          <span className="chip chip--blue" style={{ fontSize: "11px", padding: "1px 7px" }}>
            ⚡ Hailo + SFace
          </span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "var(--space-xs)" }}>
          <Link to="/people" className="btn btn-secondary btn-sm" style={{ fontSize: "var(--font-xs)", fontWeight: 600 }}>
            + Manage Faces ›
          </Link>
          <Link to="/events?identity=known" className="btn btn-ghost btn-sm" style={{ fontSize: "var(--font-xs)" }}>
            View All Detections ›
          </Link>
        </div>
      </div>

      {/* Main Grid: Enrolled People Roster (Left) + Recent Verified Activity Feed (Right) */}
      <div className="overview-split-grid">
        
        {/* Left Column: Enrolled People Roster */}
        <div style={{
          background: "var(--bg-surface-raised)",
          borderRadius: "var(--radius-md)",
          padding: "var(--space-md)",
          border: "1px solid var(--border-subtle)",
          display: "flex",
          flexDirection: "column",
          gap: "var(--space-sm)",
        }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", borderBottom: "1px solid var(--border-subtle)", paddingBottom: "var(--space-xs)" }}>
            <span style={{ fontSize: "var(--font-xs)", fontWeight: 700, color: "var(--text-secondary)", textTransform: "uppercase", letterSpacing: "0.05em" }}>
              Enrolled Personnel ({people.length})
            </span>
            <Link to="/people" style={{ fontSize: "11px", color: "var(--accent-cyan)", textDecoration: "none", fontWeight: 600 }}>
              + Add Face
            </Link>
          </div>

          {people.length === 0 ? (
            <div style={{ textAlign: "center", padding: "var(--space-xl)", color: "var(--text-muted)", fontSize: "var(--font-xs)" }}>
              No registered people yet.
              <div style={{ marginTop: "var(--space-sm)" }}>
                <Link to="/people" className="btn btn-primary btn-xs">
                  Enroll First Person
                </Link>
              </div>
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "6px", maxHeight: 270, overflowY: "auto" }}>
              {people.map(p => (
                <div
                  key={p.id}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: "var(--space-sm)",
                    padding: "6px 8px",
                    borderRadius: "var(--radius-sm)",
                    background: "rgba(255, 255, 255, 0.02)",
                    border: "1px solid transparent",
                    transition: "all var(--transition-fast)",
                  }}
                  onMouseEnter={e => { e.currentTarget.style.borderColor = "var(--border-subtle)"; e.currentTarget.style.background = "var(--bg-surface-hover)"; }}
                  onMouseLeave={e => { e.currentTarget.style.borderColor = "transparent"; e.currentTarget.style.background = "rgba(255, 255, 255, 0.02)"; }}
                >
                  <img
                    src={p.photo_url}
                    alt={p.name}
                    style={{
                      width: 36,
                      height: 36,
                      borderRadius: "50%",
                      objectFit: "cover",
                      border: "2px solid var(--accent-green)",
                      flexShrink: 0,
                    }}
                    onError={e => { e.currentTarget.src = "/scanalitix-icon.webp"; }}
                  />
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ fontSize: "var(--font-sm)", fontWeight: 700, color: "var(--text-primary)", display: "flex", alignItems: "center", gap: 4 }}>
                      <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{p.name}</span>
                      <span style={{ color: "var(--accent-green)", fontSize: "11px" }}>✓</span>
                    </div>
                    <div style={{ fontSize: "11px", color: "var(--text-muted)" }}>
                      {p.reference_count || p.references?.length || 1} face {p.reference_count === 1 ? "angle" : "angles"}
                      {p.last_seen ? ` • Seen ${new Date(p.last_seen * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}` : " • Not seen yet"}
                    </div>
                  </div>
                  {p.latest_camera && (
                    <span className="chip chip--gray" style={{ fontSize: "10px", padding: "1px 5px", flexShrink: 0 }}>
                      {p.latest_camera}
                    </span>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Right Column: Recent Verified Activity Feed */}
        <div style={{
          background: "var(--bg-surface-raised)",
          borderRadius: "var(--radius-md)",
          padding: "var(--space-md)",
          border: "1px solid var(--border-subtle)",
          display: "flex",
          flexDirection: "column",
          gap: "var(--space-sm)",
        }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", borderBottom: "1px solid var(--border-subtle)", paddingBottom: "var(--space-xs)" }}>
            <span style={{ fontSize: "var(--font-xs)", fontWeight: 700, color: "var(--text-secondary)", textTransform: "uppercase", letterSpacing: "0.05em" }}>
              ⚡ Live Verified Detections ({activity.length})
            </span>
            <span style={{ fontSize: "11px", color: "var(--accent-green)", fontWeight: 600 }}>
              ● 15m person cooldown
            </span>
          </div>

          {activity.length === 0 ? (
            <div style={{ textAlign: "center", padding: "var(--space-2xl)", color: "var(--text-muted)", fontSize: "var(--font-xs)" }}>
              No verified face detections yet today. When enrolled persons pass any camera, their matches will appear here in real-time.
            </div>
          ) : (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))", gap: "var(--space-sm)", maxHeight: 270, overflowY: "auto" }}>
              {activity.map((act) => (
                <div
                  key={act.event_id}
                  onClick={() => onSelectEvent && onSelectEvent(act.event_id)}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: "var(--space-sm)",
                    padding: "8px 10px",
                    borderRadius: "var(--radius-sm)",
                    background: "rgba(16, 185, 129, 0.05)",
                    border: "1px solid rgba(16, 185, 129, 0.2)",
                    cursor: "pointer",
                    transition: "all var(--transition-fast)",
                  }}
                  onMouseEnter={e => {
                    e.currentTarget.style.background = "rgba(16, 185, 129, 0.12)";
                    e.currentTarget.style.borderColor = "var(--accent-green)";
                  }}
                  onMouseLeave={e => {
                    e.currentTarget.style.background = "rgba(16, 185, 129, 0.05)";
                    e.currentTarget.style.borderColor = "rgba(16, 185, 129, 0.2)";
                  }}
                  title="Click to view full snapshot and AI breakdown"
                >
                  <div style={{ position: "relative", flexShrink: 0 }}>
                    <img
                      src={getMediaUrl(act.photo_url || (act.snapshot_path ? `/api/v1/snapshots/${act.snapshot_path}` : ""))}
                      alt={act.person_name}
                      style={{
                        width: 44,
                        height: 44,
                        borderRadius: "var(--radius-sm)",
                        objectFit: "cover",
                        border: "2px solid var(--accent-green)",
                      }}
                      onError={e => { e.currentTarget.src = "/scanalitix-icon.webp"; }}
                    />
                    <span style={{
                      position: "absolute",
                      bottom: -3,
                      right: -3,
                      background: "var(--accent-green)",
                      color: "#fff",
                      borderRadius: "50%",
                      width: 14,
                      height: 14,
                      fontSize: "9px",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      fontWeight: 800,
                    }}>
                      ✓
                    </span>
                  </div>

                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                      <strong style={{ fontSize: "var(--font-sm)", color: "var(--text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        {act.person_name}
                      </strong>
                      {act.identity_confidence != null && (
                        <span style={{ fontSize: "10px", color: "var(--accent-green)", fontWeight: 700, flexShrink: 0 }}>
                          {Math.round(act.identity_confidence * 100)}%
                        </span>
                      )}
                    </div>
                    <div style={{ fontSize: "11px", color: "var(--accent-cyan)", marginTop: 1 }}>
                      {act.camera_id}
                    </div>
                    <div style={{ fontSize: "10px", color: "var(--text-muted)", marginTop: 1 }}>
                      {new Date(act.start_time * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function FacilityOccupancyWidget({ occupancy, onHour }) {
  const [cameraFilter, setCameraFilter] = useState("all");
  const occ = occupancy || {
    today_in: 0,
    today_out: 0,
    current_occupancy: 0,
    peak_hour: "12:00",
    peak_count: 0,
    tripwire_cameras: 0,
    unclassified_events: 0,
    by_camera: [],
    hourly_flow: Array.from({ length: 24 }, (_, i) => ({ hour: `${String(i).padStart(2, "0")}:00`, in: 0, out: 0, net: 0 })),
  };

  const cameras = occ.by_camera || [];
  const activeFilter = cameraFilter === "all" || cameras.some(c => c.camera_id === cameraFilter)
    ? cameraFilter : "all";
  const selectedCamera = activeFilter === "all"
    ? null : cameras.find(c => c.camera_id === activeFilter);
  const view = selectedCamera ? {
    today_in: selectedCamera.in || 0,
    today_out: selectedCamera.out || 0,
    current_occupancy: selectedCamera.current_occupancy ?? Math.max(0, (selectedCamera.in || 0) - (selectedCamera.out || 0)),
    peak_hour: selectedCamera.peak_hour || "N/A",
    peak_count: selectedCamera.peak_count || 0,
    unclassified_events: selectedCamera.unclassified || 0,
    hourly_flow: selectedCamera.hourly_flow || occ.hourly_flow || [],
  } : occ;
  const viewLabel = selectedCamera
    ? (selectedCamera.camera_name || selectedCamera.camera_id) : "All tripwire cameras";

  const maxTraffic = Math.max(1, ...(view.hourly_flow || []).map(h => Math.max(h.in || 0, h.out || 0)));
  const peakCount = view.peak_count ?? Math.max(0, ...(view.hourly_flow || []).map(h => Math.max(h.in || 0, h.out || 0)));

  return (
    <div className="glass-card" style={{ padding: "var(--space-xl)", display: "flex", flexDirection: "column", gap: "var(--space-md)" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "var(--space-sm)" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)", flexWrap: "wrap" }}>
          <h3 style={{ fontSize: "var(--font-md)", fontWeight: 700, color: "var(--text-primary)", margin: 0, display: "flex", alignItems: "center", gap: 6 }}>
            <span>🚶</span> Facility Footfall & Live Occupancy
          </h3>
          <span className="chip chip--cyan" style={{ fontSize: "11px", padding: "1px 7px" }}>
            {occ.tripwire_cameras > 0
              ? `${occ.tripwire_cameras} Tripwire Camera${occ.tripwire_cameras === 1 ? "" : "s"}`
              : "No Tripwires Configured"}
          </span>
          <span className="chip chip--green" style={{ fontSize: "11px", padding: "1px 7px" }}>
            Real-time Bilateral Counting
          </span>
          {cameras.length > 0 && (
            <select
              className="form-select"
              value={activeFilter}
              onChange={e => setCameraFilter(e.target.value)}
              title="Filter footfall and occupancy by camera"
              style={{ width: 210, padding: "4px 8px", fontSize: "11px" }}
            >
              <option value="all">All tripwire cameras</option>
              {cameras.map(cam => (
                <option key={cam.camera_id} value={cam.camera_id}>
                  {cam.camera_name || cam.camera_id} ({cam.camera_id})
                </option>
              ))}
            </select>
          )}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "var(--space-xs)" }}>
          <a
            href="/api/v1/reports/export.csv"
            download="security_incident_report.csv"
            className="btn btn-secondary btn-sm"
            style={{ fontSize: "var(--font-xs)", fontWeight: 600, display: "flex", alignItems: "center", gap: 4, textDecoration: "none" }}
            title="Download CSV Incident & Attendance Log"
          >
            📥 Export CSV
          </a>
          <a
            href="/api/v1/reports/export.pdf?days=1"
            download
            className="btn btn-ghost btn-sm"
            style={{ fontSize: "var(--font-xs)", fontWeight: 600, display: "flex", alignItems: "center", gap: 4, textDecoration: "none" }}
            title="Download the incident audit PDF for the last 24 hours"
          >
            🖨️ Audit PDF
          </a>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))", gap: "var(--space-md)" }}>
        <div style={{
          background: "var(--bg-surface-raised)",
          border: "1px solid rgba(0, 200, 245, 0.3)",
          borderRadius: "var(--radius-md)",
          padding: "var(--space-md)",
          display: "flex",
          flexDirection: "column",
          gap: 4
        }}>
          <div style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)", textTransform: "uppercase" }}>
            {selectedCamera ? "Net Crossings" : "Inside Now"}
          </div>
          <div style={{ fontSize: "var(--font-2xl)", fontWeight: 800, color: "var(--accent-cyan)", display: "flex", alignItems: "center", gap: 6 }}>
            <span className="live-dot" style={{ width: 8, height: 8 }} />
            {view.current_occupancy}
          </div>
          <div style={{ fontSize: "11px", color: "var(--text-secondary)" }}>
            {selectedCamera ? `${viewLabel} · In − Out` : viewLabel}
          </div>
        </div>

        <div style={{
          background: "var(--bg-surface-raised)",
          border: "1px solid rgba(34, 197, 94, 0.3)",
          borderRadius: "var(--radius-md)",
          padding: "var(--space-md)",
          display: "flex",
          flexDirection: "column",
          gap: 4
        }}>
          <div style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)", textTransform: "uppercase" }}>Total In Today</div>
          <div style={{ fontSize: "var(--font-2xl)", fontWeight: 800, color: "var(--accent-green)" }}>
            +{view.today_in}
          </div>
          <div style={{ fontSize: "11px", color: "var(--text-secondary)" }}>Entries Recorded</div>
        </div>

        <div style={{
          background: "var(--bg-surface-raised)",
          border: "1px solid rgba(239, 68, 68, 0.3)",
          borderRadius: "var(--radius-md)",
          padding: "var(--space-md)",
          display: "flex",
          flexDirection: "column",
          gap: 4
        }}>
          <div style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)", textTransform: "uppercase" }}>Total Out Today</div>
          <div style={{ fontSize: "var(--font-2xl)", fontWeight: 800, color: "var(--accent-red)" }}>
            -{view.today_out}
          </div>
          <div style={{ fontSize: "11px", color: "var(--text-secondary)" }}>Exits Recorded</div>
        </div>

        <div style={{
          background: "var(--bg-surface-raised)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-md)",
          padding: "var(--space-md)",
          display: "flex",
          flexDirection: "column",
          gap: 4
        }}>
          <div style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)", textTransform: "uppercase" }}>Peak Hour</div>
          <div style={{ fontSize: "var(--font-2xl)", fontWeight: 800, color: "var(--accent-yellow)" }}>
            {view.peak_hour}
          </div>
          <div style={{ fontSize: "11px", color: "var(--text-secondary)" }}>{viewLabel} · max {peakCount} persons</div>
        </div>
      </div>

      <div style={{
        background: "var(--bg-surface-raised)",
        borderRadius: "var(--radius-md)",
        padding: "var(--space-md)",
        border: "1px solid var(--border-subtle)"
      }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
          <span style={{ fontSize: "var(--font-xs)", fontWeight: 600, color: "var(--text-secondary)" }}>
            24-Hour Traffic Flow — {viewLabel} (Green = In, Red = Out)
          </span>
          <span style={{ fontSize: "10px", color: "var(--text-muted)" }}>00:00 → 23:00</span>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(24, 1fr)", gap: 2, height: 48, alignItems: "flex-end" }}>
          {(view.hourly_flow || []).map((hf, i) => {
            const inH = Math.max(2, Math.round(((hf.in || 0) / maxTraffic) * 44));
            const outH = Math.max(2, Math.round(((hf.out || 0) / maxTraffic) * 44));
            const hasActivity = (hf.in || 0) > 0 || (hf.out || 0) > 0;
            return (
              <div
                key={i}
                title={`${hf.hour} · Entries: ${hf.in || 0} · Exits: ${hf.out || 0}`}
                style={{
                  display: "flex",
                  gap: 1,
                  alignItems: "flex-end",
                  height: "100%",
                  cursor: "pointer",
                  position: "relative",
                  background: hasActivity ? "rgba(255,255,255,0.03)" : "transparent",
                  borderRadius: 2
                }}
              >
                <button type="button" aria-label={`${hf.hour} IN (${hf.in || 0})`}
                  onClick={() => onHour({ ...hf, camera: viewLabel, cameraId: selectedCamera?.camera_id, direction: "in" })} style={{
                  flex: 1,
                  border: 0, padding: 0, minWidth: 0,
                  height: `${inH}px`,
                  background: (hf.in || 0) > 0 ? "var(--accent-green)" : "var(--border-subtle)",
                  borderRadius: "2px 2px 0 0"
                }} />
                <button type="button" aria-label={`${hf.hour} OUT (${hf.out || 0})`}
                  onClick={() => onHour({ ...hf, camera: viewLabel, cameraId: selectedCamera?.camera_id, direction: "out" })} style={{
                  flex: 1,
                  border: 0, padding: 0, minWidth: 0,
                  height: `${outH}px`,
                  background: (hf.out || 0) > 0 ? "var(--accent-red)" : "var(--border-subtle)",
                  borderRadius: "2px 2px 0 0"
                }} />
              </div>
            );
          })}
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: "9px", color: "var(--text-muted)", marginTop: 4 }}>
          <span>00:00</span>
          <span>06:00</span>
          <span>12:00</span>
          <span>18:00</span>
          <span>23:00</span>
        </div>
        {cameras.length > 0 && (
          <div style={{ marginTop: 10, borderTop: "1px solid var(--border-subtle)", paddingTop: 8 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
              <span style={{ fontSize: "var(--font-xs)", fontWeight: 600, color: "var(--text-secondary)" }}>
                Camera-wise IN / OUT
              </span>
              <button
                type="button"
                className="btn btn-ghost btn-xs"
                onClick={() => setCameraFilter("all")}
                style={{ fontSize: "10px", padding: "1px 6px" }}
              >
                Show all
              </button>
            </div>
            <div style={{
              display: "grid",
              gridTemplateColumns: "minmax(110px, 1.6fr) repeat(4, minmax(46px, auto))",
              gap: "4px 12px",
              alignItems: "center",
              fontSize: "11px",
            }}>
              <span style={{ color: "var(--text-muted)", textTransform: "uppercase", fontSize: "9px" }}>Camera</span>
              <span style={{ color: "var(--text-muted)", textTransform: "uppercase", fontSize: "9px" }}>In</span>
              <span style={{ color: "var(--text-muted)", textTransform: "uppercase", fontSize: "9px" }}>Out</span>
              <span style={{ color: "var(--text-muted)", textTransform: "uppercase", fontSize: "9px" }}>Net</span>
              <span style={{ color: "var(--text-muted)", textTransform: "uppercase", fontSize: "9px" }}>Unclassified</span>
              {cameras.map(cam => {
                const active = cam.camera_id === activeFilter;
                return (
                  <React.Fragment key={cam.camera_id}>
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs"
                      onClick={() => setCameraFilter(cam.camera_id)}
                      style={{
                        justifyContent: "flex-start",
                        padding: "2px 0",
                        fontSize: "11px",
                        fontWeight: active ? 700 : 500,
                        color: active ? "var(--accent-cyan)" : "var(--text-primary)",
                        textAlign: "left",
                      }}
                    >
                      {cam.camera_name || cam.camera_id} ({cam.camera_id})
                    </button>
                    <span style={{ color: "var(--accent-green)", fontWeight: 700 }}>+{cam.in || 0}</span>
                    <span style={{ color: "var(--accent-red)", fontWeight: 700 }}>-{cam.out || 0}</span>
                    <span style={{ color: "var(--text-primary)", fontWeight: 600 }}>
                      {cam.current_occupancy ?? Math.max(0, (cam.in || 0) - (cam.out || 0))}
                    </span>
                    <span style={{ color: "var(--text-muted)" }}>{cam.unclassified || 0}</span>
                  </React.Fragment>
                );
              })}
            </div>
          </div>
        )}
        {view.unclassified_events > 0 && (
          <div style={{ fontSize: "10px", color: "var(--text-muted)", marginTop: 8, lineHeight: 1.5 }}>
            {view.unclassified_events} earlier person event{view.unclassified_events === 1 ? "" : "s"} had no crossing
            direction and are excluded from In/Out. New events on tripwire cameras are counted both ways.
          </div>
        )}
      </div>
    </div>
  );
}

function DashboardValues({ rows }) {
  return <dl className="dashboard-values">{rows.map(([label, value], index) =>
    <div key={index}><dt>{label}</dt><dd>{value ?? "—"}</dd></div>
  )}</dl>;
}

function DashboardCard({ title, onOpen, children }) {
  return <div className="dashboard-open-card" onClick={event => {
    if (!event.target.closest("button, a, input, select, label, [role='dialog'], [role='button']")) onOpen();
  }}>
    {children}
    <button type="button" className="btn btn-ghost btn-sm dashboard-open" aria-label={`View ${title} details`}
      onClick={onOpen}>View details</button>
  </div>;
}

export default function Overview({ health, setHealth }) {
  const [cameras, setCameras] = useState([]);
  const [events, setEvents] = useState([]);
  const [knownPeople, setKnownPeople] = useState([]);
  const [knownActivity, setKnownActivity] = useState([]);
  const [occupancy, setOccupancy] = useState(null);
  const [openAlerts, setOpenAlerts] = useState(null);
  const [storage, setStorage] = useState(null);
  const [selectedEventId, setSelectedEventId] = useState(null);
  const [detail, setDetail] = useState("");
  const [selectedHour, setSelectedHour] = useState(null);
  const [drillDown, setDrillDown] = useState(null);
  const [popupEvent, setPopupEvent] = useState(null);
  const [securityMode, setSecurityMode] = useState("away");
  const [visitTimeline, setVisitTimeline] = useState([]);
  const [dailyDigest, setDailyDigest] = useState(null);
  const [modeBusy, setModeBusy] = useState(false);
  const openEvent = id => { setDetail(""); setSelectedEventId(id); };

  const requestWithAuth = (url, options = {}) => {
    const headers = { ...(options.headers || {}) };
    const token = localStorage.getItem("token");
    if (token) headers["Authorization"] = `Bearer ${token}`;
    return fetch(url, { ...options, credentials: "include", headers });
  };

  const changeSecurityMode = async (mode) => {
    if (modeBusy || mode === securityMode) return;
    setModeBusy(true);
    try {
      const res = await requestWithAuth("/api/v1/system/security-mode", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ security_mode: mode }),
      });
      if (res.ok) {
        const d = await res.json();
        setSecurityMode(d.security_mode || mode);
      }
    } catch {} finally {
      setModeBusy(false);
    }
  };

  const fetchWithTimeout = (url, timeoutMs = 3500) => {
    const controller = new AbortController();
    const tid = setTimeout(() => controller.abort(), timeoutMs);
    const headers = {};
    const token = localStorage.getItem("token");
    if (token) headers["Authorization"] = `Bearer ${token}`;
    return fetch(url, { signal: controller.signal, credentials: "include", headers })
      .then(r => r.ok ? r.json() : null)
      .catch(() => null)
      .finally(() => clearTimeout(tid));
  };

  const fetchAll = useCallback(() => {
    Promise.all([
      fetchWithTimeout("/api/v1/system/health"),
      fetchWithTimeout("/api/v1/cameras"),
      fetchWithTimeout("/api/v1/events?limit=15&group_incidents=false"),
      fetchWithTimeout("/api/v1/persons"),
      fetchWithTimeout("/api/v1/persons/activity?limit=12"),
      fetchWithTimeout("/api/v1/analytics/occupancy"),
      fetchWithTimeout("/api/v1/system/storage"),
      fetchWithTimeout("/api/v1/events/unacknowledged/count"),
      fetchWithTimeout("/api/v1/system/security-mode"),
      fetchWithTimeout("/api/v1/analytics/visit-timeline?hours=24&limit=12"),
      fetchWithTimeout("/api/v1/reports/daily-digest?hours=24"),
    ]).then(([h, c, e, p, a, occ, st, alerts, secMode, timelineData, digestData]) => {
      if (h) setHealth(h);
      if (Array.isArray(c)) setCameras(c);
      if (Array.isArray(e)) setEvents(e);
      if (Array.isArray(p)) setKnownPeople(p);
      if (Array.isArray(a)) setKnownActivity(a);
      if (occ) setOccupancy(occ);
      if (st) setStorage(st);
      if (Number.isFinite(alerts?.count)) setOpenAlerts(alerts.count);
      if (secMode?.security_mode) setSecurityMode(secMode.security_mode);
      if (Array.isArray(timelineData?.items)) setVisitTimeline(timelineData.items);
      if (digestData && !digestData.error) setDailyDigest(digestData);
    }).catch(() => {});
  }, [setHealth]);

  useEffect(() => {
    fetchAll();
    const id = setInterval(fetchAll, 5000);
    const onFocus = () => fetchAll();
    const onVisibility = () => { if (!document.hidden) fetchAll(); };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      clearInterval(id);
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [fetchAll]);

  const throttleTimerRef = useRef(null);
  useWebSocketEvent((data) => {
    if (!data) return;
    if (data.type === "security_mode_changed" && data.security_mode) {
      setSecurityMode(data.security_mode);
      return;
    }
    if (data.type === "model_backend_changed" || data.type === "model_toggled" || data.type === "cameras_updated" || data.type === "camera_deleted" || data.type === "event_deleted" || data.action === "purge_completed" || data.type === "purge_completed") {
      fetchAll();
    } else if (data.action === "add_event" || data.state === "CONFIRMED") {
      if (!throttleTimerRef.current) {
        throttleTimerRef.current = setTimeout(() => {
          throttleTimerRef.current = null;
          fetchAll();
        }, 2500);
      }
    }
  });

  const m = health?.metrics || {};

  const allViewerEvents = React.useMemo(() => {
    const map = new Map();
    if (popupEvent) map.set(popupEvent.event_id, popupEvent);
    for (const e of events) if (e && e.event_id) map.set(e.event_id, e);
    for (const a of knownActivity) if (a && a.event_id && !map.has(a.event_id)) map.set(a.event_id, a);
    return Array.from(map.values());
  }, [events, knownActivity, popupEvent]);

  function openListedEvent(event) {
    setPopupEvent(event);
    setDrillDown(null);
    setDetail("");
    openEvent(event.event_id);
  }

  function openFootfallHour(hour) {
    setSelectedHour(hour);
    setDetail("hour");
  }

  const camerasView = <CameraStatusRow cameras={cameras} statusMap={health?.camera_status} />;
  const doorsView = <DoorStatusCard cameras={cameras} />;
  const eventsView = <RecentEvents events={events} onSelectEvent={openEvent} />;
  const occupancyView = <FacilityOccupancyWidget occupancy={occupancy} onHour={openFootfallHour} />;
  const attendanceView = <KnownFacesDashboardWidget people={knownPeople} activity={knownActivity} onSelectEvent={openEvent} />;
  const telemetryView = (
    <div className="glass-card dashboard-telemetry">
      <div className="dashboard-card-heading"><h3>Host telemetry</h3><span>{m.cpu_temp ?? "—"}</span></div>
      <div className="dashboard-gauges">
        <CircularGauge value={m.cpu_percent} label="CPU" color="var(--accent-blue)" size={48} />
        <CircularGauge value={m.memory_percent} label="RAM" color="var(--accent-cyan)" size={48} />
        <CircularGauge value={m.disk_percent} label="Disk" color="var(--accent-purple)" size={48} />
      </div>
    </div>
  );
  const mediaDetails = [
    ["Snapshots", storage?.snapshots ? `${formatBytes(storage.snapshots.bytes)} · ${storage.snapshots.count} files` : "—"],
    ["Video clips", storage?.clips ? `${formatBytes(storage.clips.bytes)} · ${storage.clips.count} files` : "—"],
    ["Free disk space", storage?.disk ? formatBytes(storage.disk.free_bytes) : "—"],
  ];
  const details = {
    system: { title: "System status", content: <DashboardValues rows={[
      ["Status", health?.status], ["Uptime", health ? formatUptime(health.uptime_seconds) : null],
      ["Events today", health?.events_today], ["Inference backend", health?.inference_backend],
      ...((health?.watchdog?.active_alerts || []).map(item => ["Health alert", item.alert])),
    ]} /> },
    telemetry: { title: "Host telemetry", content: <DashboardValues rows={[
      ["CPU utilization", m.cpu_percent != null ? `${m.cpu_percent}%` : null],
      ["CPU temperature", m.cpu_temp],
      ["Memory utilization", m.memory_percent != null ? `${m.memory_percent}%` : null],
      ["Memory used", m.memory_used_mb != null ? formatBytes(m.memory_used_mb * 1024 * 1024) : null],
      ["Disk utilization", m.disk_percent != null ? `${m.disk_percent}%` : null],
      ...mediaDetails,
    ]} /> },
    media: { title: "Snapshot and video storage", content: <DashboardValues rows={mediaDetails} /> },
    cameras: { title: "Camera status", content: <DashboardTable columns={["Camera", "ID", "Connection", "Frame age", "Reconnects"]}
      rows={cameras.map(camera => {
        const state = health?.camera_status?.[camera.id];
        return { id: camera.id, cells: [camera.name, camera.id, !camera.enabled ? "Disabled" : state?.state,
          state?.frame_age_seconds != null ? `${state.frame_age_seconds}s` : null, state?.reconnects] };
      })} /> },
    doors: {
      title: "Door & shutter status",
      content: (() => {
        const hasDoor2 = cameras.some(c => c.door2_state_roi);
        const hasShutter2 = cameras.some(c => c.shutter2_state_roi);
        const cols = ["Camera", "Door", ...(hasDoor2 ? ["Door 2"] : []), "Shutter", ...(hasShutter2 ? ["Shutter 2"] : [])];
        return <DashboardTable columns={cols}
          rows={cameras.map(camera => ({ id: camera.id, cells: [
            camera.name || camera.id,
            doorStatusLabels[camera.door_state?.state] || "Waiting",
            ...(hasDoor2 ? [camera.door2_state_roi ? (doorStatusLabels[camera.door_state?.door2?.state] || "Waiting") : "Not configured"] : []),
            doorStatusLabels[camera.door_state?.shutter?.state] || "Waiting",
            ...(hasShutter2 ? [camera.shutter2_state_roi ? (doorStatusLabels[camera.door_state?.shutter2?.state] || "Waiting") : "Not configured"] : []),
          ] }))} />;
      })(),
    },
    events: { title: "Recent live events", content: <EventList cameras={cameras} initialRows={events} onOpenEvent={openListedEvent} /> },
    alerts: { title: "Open alerts", content: <EventList cameras={cameras}
      filters={{ open_alerts: true }} onOpenEvent={openListedEvent} /> },
    today: { title: "Events today", content: <EventList cameras={cameras}
      filters={{ from_ts: new Date().setHours(0, 0, 0, 0) / 1000 }}
      onOpenEvent={openListedEvent} /> },
    trends: { title: "AI detection events", content: <EventList filters={{}} cameras={cameras} onOpenEvent={openListedEvent} /> },
    occupancy: { title: "Footfall & occupancy", content: <DashboardTable columns={["Hour", "Entries", "Exits", "Total"]}
      rows={(occupancy?.hourly_flow || []).map(row => ({ id: row.hour, cells: [row.hour,
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => openFootfallHour({ ...row, direction: "in" })}>{row.in} IN</button>,
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => openFootfallHour({ ...row, direction: "out" })}>{row.out} OUT</button>,
        row.total] }))} /> },
    hour: { title: `Footfall · ${selectedHour?.hour || ""} · ${selectedHour?.direction?.toUpperCase() || ""}`,
      content: selectedHour?.from_ts ? <EventList key={`${selectedHour.from_ts}-${selectedHour.cameraId}-${selectedHour.direction}`}
        cameras={cameras} onOpenEvent={openListedEvent} showImages filters={{
          from_ts: selectedHour.from_ts, to_ts: selectedHour.to_ts, footfall_direction: selectedHour.direction,
          ...(selectedHour.cameraId ? { camera_id: selectedHour.cameraId } : {}),
        }} /> : <p>No crossings recorded for this hour.</p> },
    attendance: { title: "Face attendance", content: <DashboardTable columns={["Person", "Camera", "Time", ""]}
      rows={knownActivity.map(event => ({ id: event.event_id, cells: [event.person_name, event.camera_id,
        new Date(event.start_time * 1000).toLocaleString(),
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => openListedEvent(event)}>View event</button>,
      ] }))} /> },
    digest: { title: "24h Shift Digest", content: dailyDigest ? (
      <pre style={{ margin: 0, whiteSpace: "pre-wrap", fontSize: "12px", lineHeight: 1.5, color: "var(--text-primary)" }}>
        {dailyDigest.markdown_summary}
      </pre>
    ) : <p>Loading 24h shift digest...</p> },
  };

  return (
    <div className="overview-stack overview-light">
      <div className="glass-card" style={{ padding: "8px 14px", display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-secondary)" }}>🛡️ Security Mode:</span>
          {[
            { id: "away", label: "🚨 Away (Full)" },
            { id: "home", label: "🏠 Home (Safety/Door/Parcel)" },
            { id: "night", label: "🌙 Night Guard" },
          ].map(m => (
            <button
              key={m.id}
              type="button"
              disabled={modeBusy}
              className={`btn btn-xs ${securityMode === m.id ? "btn-primary" : "btn-ghost"}`}
              onClick={() => changeSecurityMode(m.id)}
            >
              {m.label}
            </button>
          ))}
        </div>
        <button type="button" className="btn btn-secondary btn-xs" onClick={() => setDetail("digest")}>
          📋 24h Shift Digest{dailyDigest ? ` (${dailyDigest.total_events})` : ""}
        </button>
      </div>
      <div className="overview-grid overview-system">
        <StatCard title="System Status" value={health?.status?.toUpperCase() ?? "—"}
          subtitle={health ? `Uptime ${formatUptime(health.uptime_seconds)} · ${Object.values(health.camera_status || {}).filter(camera => camera.connected).length}/${cameras.length} cameras online` : "—"} accent="green"
          onClick={() => setDetail("system")} />
        <StatCard title="Cameras online"
          value={health ? Object.values(health.camera_status || {}).filter(camera => camera.connected).length : "—"}
          subtitle={`${cameras.length} configured`} accent="cyan" onClick={() => setDetail("cameras")} />
        <StatCard title="Open alerts" value={openAlerts ?? "—"}
          accent="coral" onClick={() => setDetail("alerts")} />
        <StatCard title="People IN / OUT"
          value={occupancy ? `${occupancy.today_in} / ${occupancy.today_out}` : "—"}
          accent="green" onClick={() => setDetail("occupancy")} />
      </div>
      <DashboardCard title="door and shutter" onOpen={() => setDetail("doors")}>{doorsView}</DashboardCard>

      <div className="overview-grid overview-system">
        <DashboardCard title="host telemetry" onOpen={() => setDetail("telemetry")}>{telemetryView}</DashboardCard>
        <StatCard title="Events Today" value={health?.events_today ?? "—"} accent="coral"
          onClick={() => setDetail("today")} />
        <StatCard title="Snapshot + Video" value={storage?.media ? formatBytes(storage.media.bytes) : "—"}
          subtitle={storage ? `${storage.snapshots?.count ?? 0} snapshots · ${storage.clips?.count ?? 0} clips` : undefined}
          accent="cyan" onClick={() => setDetail("media")} />
      </div>

      {(health?.watchdog?.active_alerts?.length > 0 || health?.storage_mode?.clips_paused) && (
        <div className="glass-card dashboard-health-alerts" role="status">
          {(health.watchdog?.active_alerts || []).map(item => <span key={item.alert}>{item.alert}</span>)}
          {health.storage_mode?.clips_paused && <span>Clip recording paused due to disk usage.</span>}
        </div>
      )}

      <section className="overview-section">
        <h2>AI detection trends</h2>
        <DashboardCard title="detection trends" onOpen={() => setDetail("trends")}><AnalyticsSection cameras={cameras} onDrillDown={setDrillDown} /></DashboardCard>
      </section>
      <section className="overview-section">
        <h2>Footfall &amp; occupancy</h2>
        <DashboardCard title="footfall" onOpen={() => setDetail("occupancy")}>{occupancyView}</DashboardCard>
      </section>
      <section className="overview-section">
        <h2>Face attendance</h2>
        <DashboardCard title="face attendance" onOpen={() => setDetail("attendance")}>{attendanceView}</DashboardCard>
      </section>
      <EventBreakdown cameras={cameras} onDrillDown={setDrillDown} />
      <section className="overview-section">
        <h2>Live operations &amp; events</h2>
        <div className="overview-grid">
          <DashboardCard title="camera status" onOpen={() => setDetail("cameras")}>{camerasView}</DashboardCard>
          <DashboardCard title="live events" onOpen={() => setDetail("events")}>{eventsView}</DashboardCard>
        </div>
      </section>

      {visitTimeline.length > 0 && (
        <section className="overview-section">
          <h2>Visit timeline &amp; deliveries</h2>
          <div className="glass-card" style={{ padding: "10px 14px", display: "flex", flexDirection: "column", gap: 6 }}>
            {visitTimeline.slice(0, 8).map(item => (
              <button
                key={item.event_id}
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => openEvent(item.event_id)}
                style={{ justifyContent: "space-between", textAlign: "left", padding: "6px 8px" }}
              >
                <span style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <span className={`chip ${item.severity === "critical" ? "chip--red" : item.category === "delivery" ? "chip--cyan" : "chip--blue"}`} style={{ fontSize: "10px", padding: "1px 6px" }}>
                    {item.category}
                  </span>
                  <strong>{item.summary}</strong>
                  <span style={{ color: "var(--text-muted)", fontSize: "11px" }}>{item.camera_name}</span>
                </span>
                <span style={{ color: "var(--text-muted)", fontSize: "11px" }}>
                  {new Date(item.timestamp * 1000).toLocaleTimeString()}
                </span>
              </button>
            ))}
          </div>
        </section>
      )}

      {detail && <DashboardDialog title={details[detail].title} onClose={() => setDetail("")}>
        {details[detail].content}
      </DashboardDialog>}
      {drillDown && <DashboardDialog title={`${drillDown.label} · Events`} onClose={() => setDrillDown(null)}>
        <EventList filters={drillDown.filters} cameras={cameras} onOpenEvent={openListedEvent} />
      </DashboardDialog>}
      {selectedEventId && (
        <EventViewer events={allViewerEvents} selectedId={selectedEventId} onSelect={setSelectedEventId}
          onClose={() => setSelectedEventId(null)} totalItems={allViewerEvents.length} />
      )}
    </div>
  );
}
