import React, { useState, useEffect, useMemo } from "react";
import { EventRing } from "./DashboardDetails";
import { eventTimeFilters } from "../utils/eventModels";

const CAMERA_PALETTE = [
  "#087f9c", // Teal blue
  "#3979c4", // Blue
  "#0ca777", // Emerald
  "#754896", // Purple
  "#eb925e", // Peach
  "#ff6079", // Coral
  "#14b8a6", // Teal
  "#6366f1", // Indigo
  "#e11d48", // Rose
  "#84cc16", // Lime
];

function getCameraColor(camId, cameras = []) {
  if (!camId) return "#64748b";
  const idx = cameras.findIndex(c => c.id === camId);
  if (idx >= 0) return CAMERA_PALETTE[idx % CAMERA_PALETTE.length];
  let hash = 0;
  for (let i = 0; i < camId.length; i++) hash = (hash << 5) - hash + camId.charCodeAt(i);
  return CAMERA_PALETTE[Math.abs(hash) % CAMERA_PALETTE.length];
}

/* ── Timeline Events Popup Modal with Side Bars & Side Buttons ──── */
const severityColors = {
  critical: "var(--accent-red)",
  high: "var(--accent-yellow)",
  medium: "var(--accent-purple)",
  low: "var(--accent-blue)",
  info: "var(--accent-green)",
  unrated: "var(--text-muted)",
};

function EventBreakdown({ analytics, onSelect }) {
  const total = analytics?.total_detections ?? 0;
  const severities = analytics?.severity_breakdown ?? [];
  const eventTypes = analytics?.event_type_breakdown ?? [];
  const largest = Math.max(1, ...eventTypes.map(({ count }) => count));
  const severityRows = severities.map(({ severity, count }) => ({
    label: severity, count, color: severityColors[severity] || severityColors.unrated, filters: { severity },
  }));

  return (
    <div className="event-analytics-grid">
      <section className="event-analytics-panel" aria-label="Event severity">
        <h4>Event severity</h4>
        <div className="event-severity-layout">
          <EventRing rows={severityRows} total={total} onSelect={onSelect} />
          {severities.length ? (
            <ul className="event-chart-values">
              {severityRows.map(row => (
                <li key={row.label}><button type="button" className="dashboard-chart-row"
                  title={`${row.label}: ${row.count} events`} onClick={() => onSelect(row)}>
                  <span><i style={{ background: row.color }} />{row.label}</span>
                  <strong>{row.count.toLocaleString()}</strong>
                </button></li>
              ))}
            </ul>
          ) : <p>{analytics ? "No events in this period" : "No analytics loaded"}</p>}
        </div>
      </section>
      <section className="event-analytics-panel" aria-label="Event types">
        <h4>Event types</h4>
        {eventTypes.length ? (
          <ul className="event-type-bars">
            {eventTypes.map(({ class_name: name, count }) => {
              const label = name.replaceAll("_", " ");
              const filters = name === "Other event types"
                ? { exclude_class_name: eventTypes.slice(0, -1).map(item => item.class_name) }
                : { class_name: name };
              return <li key={name}><button type="button" className="dashboard-chart-row"
                title={`${label}: ${count} events`} onClick={() => onSelect({ label, filters })}>
                <span>{label}</span><strong>{count.toLocaleString()}</strong>
                <span className="event-type-track" aria-hidden="true">
                  <span style={{ width: `${(count / largest) * 100}%` }} />
                </span>
              </button></li>;
            })}
          </ul>
        ) : <p>{analytics ? "No events in this period" : "No analytics loaded"}</p>}
      </section>
    </div>
  );
}

export default function AnalyticsSection({ cameras = [], onDrillDown }) {
  const [period, setPeriod] = useState("daily");
  const [selectedDate, setSelectedDate] = useState("");
  const [selectedCamera, setSelectedCamera] = useState("");
  const [analytics, setAnalytics] = useState(null);
  const [loadError, setLoadError] = useState("");
  const [fpDiag, setFpDiag] = useState(null);
  const [tuningMsg, setTuningMsg] = useState("");

  useEffect(() => {
    fetch("/api/v1/analytics/false-positives?days=30", { credentials: "include" })
      .then(r => r.ok ? r.json() : null)
      .then(d => { if (d && !d.error) setFpDiag(d); })
      .catch(() => {});
  }, [selectedCamera]);

  const applyTuning = async (cluster, action, payload = {}) => {
    try {
      const headers = { "Content-Type": "application/json" };
      const token = localStorage.getItem("token");
      if (token) headers["Authorization"] = `Bearer ${token}`;
      const res = await fetch(`/api/v1/cameras/${encodeURIComponent(cluster.camera_id)}/tuning/apply`, {
        method: "POST",
        credentials: "include",
        headers,
        body: JSON.stringify({ action, model_id: cluster.model_id, ...payload }),
      });
      const data = await res.json();
      if (res.ok) {
        setTuningMsg(`Applied ${action} for ${cluster.camera_id} (${cluster.class_name}).`);
      } else {
        setTuningMsg(data.detail || "Tuning update failed.");
      }
    } catch {
      setTuningMsg("Tuning request failed.");
    }
  };

  useEffect(() => {
    const params = new URLSearchParams({ period });
    if (selectedDate) params.append("date", selectedDate);
    if (selectedCamera) params.append("camera_id", selectedCamera);

    let active = true;
    fetch(`/api/v1/analytics/summary?${params.toString()}`)
      .then((res) => {
        if (!res.ok) throw new Error("Failed to load analytics");
        return res.json();
      })
      .then((data) => {
        if (!active) return;
        setAnalytics(data);
        setLoadError("");
        if (!selectedDate && data.selected_date) {
          setSelectedDate(data.selected_date);
        }
      })
      .catch((err) => {
        if (active) setLoadError(err.message || "Failed to load analytics");
      });

    return () => {
      active = false;
    };
  }, [period, selectedDate, selectedCamera]);

  const maxTimelineCount = useMemo(() => {
    if (!analytics?.timeline?.length) return 1;
    return Math.max(...analytics.timeline.map((t) => t.count), 1);
  }, [analytics]);

  const handleDateChange = (e) => {
    const val = e.target.value;
    if (!val) return;
    const max = analytics?.max_date;
    if (max && val > max) {
      alert(`Future dates cannot be selected. Maximum available date is ${max}.`);
      return;
    }
    setSelectedDate(val);
  };

  const timeline = analytics?.timeline || [];
  const timeFilters = eventTimeFilters(timeline[0]?.start_ts, timeline.at(-1)?.end_ts);
  const drill = ({ label, filters }) => onDrillDown({ label, filters: {
    ...timeFilters, ...(selectedCamera ? { camera_id: selectedCamera } : {}), ...filters,
  } });

  const getCameraName = (camId) => {
    const found = cameras.find((c) => c.id === camId);
    return found ? `${found.name} (${camId})` : camId;
  };

  return (
    <div className="glass-card" style={{ padding: "var(--space-xl)", marginTop: "var(--space-md)" }}>
      {loadError && (
        <div role="alert" style={{
          marginBottom: "var(--space-md)",
          padding: "var(--space-sm) var(--space-md)",
          borderRadius: "var(--radius-sm)",
          background: "rgba(239, 68, 68, 0.12)",
          border: "1px solid rgba(239, 68, 68, 0.35)",
          color: "var(--accent-red)",
          fontSize: "var(--font-sm)",
        }}>
          Unable to load analytics: {loadError}
        </div>
      )}
      {/* Header and Controls */}
      <div style={{
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        flexWrap: "wrap",
        gap: "var(--space-md)",
        borderBottom: "1px solid var(--border-subtle)",
        paddingBottom: "var(--space-lg)",
        marginBottom: "var(--space-lg)",
      }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)" }}>
            <span style={{ fontSize: "var(--font-xl)" }}>📊</span>
            <h3 style={{ fontSize: "var(--font-lg)", fontWeight: 700, color: "var(--text-primary)", margin: 0 }}>
              AI Detection Analytics
            </h3>
            <span className="chip chip--blue" style={{ fontSize: "var(--font-xs)", padding: "2px 8px" }}>
              {period.toUpperCase()} VIEW
            </span>
          </div>
          <p style={{ margin: "4px 0 0 0", fontSize: "var(--font-sm)", color: "var(--text-muted)" }}>
            Breakdown by camera, AI model, and temporal detection frequency
          </p>
        </div>

        {/* Action Controls Toolbar */}
        <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)", flexWrap: "wrap" }}>
          {/* Daily / Weekly Selector */}
          <div style={{
            display: "inline-flex",
            background: "var(--bg-surface-raised)",
            borderRadius: "var(--radius-md)",
            padding: 3,
            border: "1px solid var(--border-primary)",
          }}>
            <button
              className="btn btn-sm"
              style={{
                background: period === "daily" ? "var(--accent-blue)" : "transparent",
                color: period === "daily" ? "#fff" : "var(--text-secondary)",
                boxShadow: period === "daily" ? "var(--shadow-glow-blue)" : "none",
                fontWeight: period === "daily" ? 600 : 400,
                padding: "4px 12px",
              }}
              onClick={() => setPeriod("daily")}
            >
              📅 Daily
            </button>
            <button
              className="btn btn-sm"
              style={{
                background: period === "weekly" ? "var(--accent-blue)" : "transparent",
                color: period === "weekly" ? "#fff" : "var(--text-secondary)",
                boxShadow: period === "weekly" ? "var(--shadow-glow-blue)" : "none",
                fontWeight: period === "weekly" ? 600 : 400,
                padding: "4px 12px",
              }}
              onClick={() => {
                setPeriod("weekly");
                setSelectedDate("");
              }}
            >
              📈 Weekly (Past 7 Days)
            </button>
          </div>

          {/* Camera Filter */}
          <select
            className="form-select"
            style={{ width: 160, padding: "5px 10px", fontSize: "var(--font-sm)" }}
            value={selectedCamera}
            onChange={(e) => setSelectedCamera(e.target.value)}
          >
            <option value="">All Cameras</option>
            {cameras.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>

          {/* Calendar Date Picker - strictly constrained */}
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <span style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)", fontWeight: 500 }}>
              Date:
            </span>
            <input
              type="date"
              className="form-input"
              style={{
                width: 145,
                padding: "4px 8px",
                fontSize: "var(--font-sm)",
                colorScheme: "dark",
                cursor: "pointer",
              }}
              value={selectedDate || analytics?.selected_date || ""}
              min={analytics?.min_date || ""}
              max={analytics?.max_date || ""}
              onChange={handleDateChange}
              title={`Select date between ${analytics?.min_date} and ${analytics?.max_date} (future dates disabled)`}
            />
          </div>
        </div>
      </div>

      {/* Available Event Dates Quick-Pills Row */}
      {analytics?.available_dates?.length > 0 && (
        <div style={{
          display: "flex",
          alignItems: "center",
          gap: "var(--space-sm)",
          flexWrap: "wrap",
          marginBottom: "var(--space-lg)",
          padding: "var(--space-sm) var(--space-md)",
          background: "var(--bg-surface-raised)",
          borderRadius: "var(--radius-md)",
          border: "1px solid var(--border-subtle)",
        }}>
          <span style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)", fontWeight: 600, textTransform: "uppercase" }}>
            Recorded Event Days:
          </span>
          {analytics.available_dates.map((d) => {
            const isSelected = selectedDate === d.date || (!selectedDate && analytics.selected_date === d.date);
            return (
              <button
                key={d.date}
                className="btn btn-sm"
                style={{
                  padding: "3px 10px",
                  fontSize: "var(--font-xs)",
                  borderRadius: "var(--radius-full)",
                  background: isSelected ? "var(--accent-blue)" : "var(--bg-surface-raised)",
                  color: isSelected ? "#fff" : "var(--text-secondary)",
                  border: isSelected ? "1px solid var(--accent-cyan)" : "1px solid var(--border-primary)",
                  boxShadow: isSelected ? "var(--shadow-glow-blue)" : "none",
                  fontWeight: isSelected ? 700 : 500,
                  transition: "all var(--transition-fast)",
                }}
                onClick={() => setSelectedDate(d.date)}
              >
                {d.date} <span style={{ opacity: 0.8, fontSize: "0.68rem" }}>({d.count.toLocaleString()})</span>
              </button>
            );
          })}
        </div>
      )}

      <EventBreakdown analytics={analytics} onSelect={drill} />

      {/* Main Charts: 2-Column Grid for Camera-Wise & Model-Wise Breakdown */}
      <div style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
        gap: "var(--space-xl)",
        marginBottom: "var(--space-xl)",
      }}>
        {/* Camera-Wise Breakdown Graph */}
        <div style={{
          padding: "var(--space-lg)",
          background: "var(--bg-surface)",
          borderRadius: "var(--radius-md)",
          border: "1px solid var(--border-primary)",
        }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "var(--space-md)" }}>
            <h4 style={{ fontSize: "var(--font-md)", fontWeight: 600, color: "var(--text-primary)", margin: 0 }}>
              📹 Camera-Wise Activity
            </h4>
            <span style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>
              {analytics?.camera_breakdown?.length || 0} active cameras
            </span>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-md)" }}>
            {analytics?.camera_breakdown?.map((cam, idx) => {
              const colors = ["var(--accent-cyan)", "var(--accent-blue)", "var(--accent-green)", "var(--accent-yellow)"];
              const color = colors[idx % colors.length];
              return (
                <div key={cam.camera_id} className="dashboard-chart-clickable" role="button" tabIndex={0}
                  title={`${getCameraName(cam.camera_id)}: ${cam.count} events`}
                  onClick={() => drill({ label: getCameraName(cam.camera_id), filters: { camera_id: cam.camera_id } })}
                  onKeyDown={event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); event.currentTarget.click(); } }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: "var(--font-sm)", marginBottom: 4 }}>
                    <span style={{ fontWeight: 600, color: "var(--text-primary)" }}>
                      {getCameraName(cam.camera_id)}
                    </span>
                    <span style={{ color: "var(--text-secondary)", fontWeight: 500 }}>
                      <strong>{cam.count.toLocaleString()}</strong> ({cam.percent}%)
                    </span>
                  </div>
                  <div style={{
                    height: 8,
                    background: "var(--bg-surface-raised)",
                    borderRadius: "var(--radius-full)",
                    overflow: "hidden",
                  }}>
                    <div
                      style={{
                        height: "100%",
                        width: `${Math.min(cam.percent, 100)}%`,
                        background: color,
                        borderRadius: "var(--radius-full)",
                        transition: "width 0.8s ease-out",
                        boxShadow: `0 0 8px ${color}80`,
                      }}
                    />
                  </div>
                </div>
              );
            })}
            {(!analytics?.camera_breakdown || analytics.camera_breakdown.length === 0) && (
              <div style={{ textAlign: "center", color: "var(--text-muted)", padding: "var(--space-lg) 0" }}>
                No camera detections for this period
              </div>
            )}
          </div>
        </div>

        {/* Model-Wise Breakdown Graph */}
        <div style={{
          padding: "var(--space-lg)",
          background: "var(--bg-surface)",
          borderRadius: "var(--radius-md)",
          border: "1px solid var(--border-primary)",
        }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "var(--space-md)" }}>
            <h4 style={{ fontSize: "var(--font-md)", fontWeight: 600, color: "var(--text-primary)", margin: 0 }}>
              🧠 Model-Wise Detections
            </h4>
            <span style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>
              {analytics?.model_breakdown?.length || 0} models detected
            </span>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-md)" }}>
            {analytics?.model_breakdown?.map((mod, idx) => {
              const colors = ["var(--accent-purple)", "var(--accent-cyan)", "var(--accent-yellow)", "var(--accent-green)"];
              const color = colors[idx % colors.length];
              return (
                <div key={mod.model_id} className="dashboard-chart-clickable" role="button" tabIndex={0}
                  title={`${mod.name}: ${mod.count} events`}
                  onClick={() => drill({ label: mod.name, filters: { model_id: mod.model_id } })}
                  onKeyDown={event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); event.currentTarget.click(); } }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: "var(--font-sm)", marginBottom: 4 }}>
                    <span style={{ fontWeight: 600, color: "var(--text-primary)" }}>
                      {mod.name}
                    </span>
                    <span style={{ color: "var(--text-secondary)", fontWeight: 500 }}>
                      <strong>{mod.count.toLocaleString()}</strong> ({mod.percent}%)
                    </span>
                  </div>
                  <div style={{
                    height: 8,
                    background: "var(--bg-surface-raised)",
                    borderRadius: "var(--radius-full)",
                    overflow: "hidden",
                  }}>
                    <div
                      style={{
                        height: "100%",
                        width: `${Math.min(mod.percent, 100)}%`,
                        background: color,
                        borderRadius: "var(--radius-full)",
                        transition: "width 0.8s ease-out",
                        boxShadow: `0 0 8px ${color}80`,
                      }}
                    />
                  </div>
                </div>
              );
            })}
            {(!analytics?.model_breakdown || analytics.model_breakdown.length === 0) && (
              <div style={{ textAlign: "center", color: "var(--text-muted)", padding: "var(--space-lg) 0" }}>
                No model detections for this period
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Temporal Timeline Bar Chart (24h or 7d) */}
      <div style={{
        padding: "var(--space-lg)",
        background: "var(--bg-surface)",
        borderRadius: "var(--radius-md)",
        border: "1px solid var(--border-primary)",
      }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "var(--space-md)", flexWrap: "wrap", gap: "var(--space-sm)" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)" }}>
            <h4 style={{ fontSize: "var(--font-md)", fontWeight: 600, color: "var(--text-primary)", margin: 0 }}>
              ⏱️ {period === "daily" ? `Hourly Activity Distribution (${selectedDate || analytics?.selected_date || 'Selected Day'})` : "Daily Activity Trend (Past 7 Days from Today)"}
            </h4>
            {period === "weekly" && (
              <span className="chip chip--green" style={{ fontSize: "0.68rem", padding: "1px 6px" }}>
                Active Window: Today + Past 6 Days
              </span>
            )}
          </div>
          <span style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>
            Peak: {maxTimelineCount.toLocaleString()} detections
          </span>
        </div>

        {/* Camera Color Legend Row */}
        <div style={{
          display: "flex",
          alignItems: "center",
          gap: "var(--space-md)",
          flexWrap: "wrap",
          marginBottom: "var(--space-md)",
          padding: "8px 12px",
          background: "var(--bg-surface-raised)",
          borderRadius: "var(--radius-sm)",
          border: "1px solid var(--border-subtle)",
        }}>
          <span style={{ fontSize: "11px", fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.05em" }}>
            Camera Colors:
          </span>
          {cameras.map((c) => {
            const col = getCameraColor(c.id, cameras);
            return (
              <div key={c.id} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: "var(--font-xs)" }}>
                <span style={{ width: 10, height: 10, borderRadius: "50%", background: col, boxShadow: `0 0 6px ${col}88` }} />
                <span style={{ fontWeight: 600, color: "var(--text-primary)" }}>{c.name}</span>
                <span style={{ color: "var(--text-muted)", fontSize: "10px" }}>({c.id})</span>
              </div>
            );
          })}
          <span style={{ marginLeft: "auto", fontSize: "11px", color: "var(--accent-cyan)", fontWeight: 600 }}>
            💡 Click on any hour or daily bar to open detailed event popup with side view
          </span>
        </div>

        {/* Visual Timeline Bars */}
        <div style={{
          display: "flex",
          alignItems: "flex-end",
          gap: period === "daily" ? 4 : 14,
          height: 140,
          padding: "var(--space-md) 0 var(--space-xs) 0",
          borderBottom: "1px solid var(--border-primary)",
        }}>
          {analytics?.timeline?.map((item) => {
            const heightPercent = maxTimelineCount > 0 ? (item.count / maxTimelineCount) * 100 : 0;
            const barHeight = item.count > 0 ? Math.max(heightPercent, 8) : 2;
            const isNonZero = item.count > 0;
            const isToday = item.is_today || item.label?.includes("(Today)");

            const camBreakdownEntries = Object.entries(item.camera_counts || {}).filter(([_, count]) => count > 0);
            const camTooltip = camBreakdownEntries
              .map(([cid, cnt]) => `${getCameraName(cid)}: ${cnt}`)
              .join(", ");
            const fullTitle = `${item.label}: ${item.count} detections${camTooltip ? ` [${camTooltip}]` : ""}${isNonZero ? " • Click to open events" : ""}`;

            return (
              <div
                key={item.bucket}
                style={{
                  flex: 1,
                  height: "100%",
                  display: "flex",
                  flexDirection: "column",
                  alignItems: "center",
                  justifyContent: "flex-end",
                  position: "relative",
                  cursor: isNonZero ? "pointer" : "default",
                }}
                title={fullTitle}
                role={isNonZero ? "button" : undefined}
                tabIndex={isNonZero ? 0 : undefined}
                onClick={() => {
                  if (isNonZero) drill({ label: item.label, filters: eventTimeFilters(item.start_ts, item.end_ts) });
                }}
                onKeyDown={event => {
                  if (isNonZero && (event.key === "Enter" || event.key === " ")) {
                    event.preventDefault();
                    event.currentTarget.click();
                  }
                }}
              >
                {/* Count badge on top for bars with counts */}
                {isNonZero && (
                  <span style={{
                    fontSize: "0.625rem",
                    color: isToday ? "var(--accent-green)" : "var(--accent-cyan)",
                    marginBottom: 2,
                    fontWeight: 700,
                  }}>
                    {item.count > 999 ? `${(item.count / 1000).toFixed(1)}k` : item.count}
                  </span>
                )}

                {/* Stacked Camera-Wise Bar */}
                <div
                  style={{
                    width: "100%",
                    height: `${barHeight}%`,
                    display: "flex",
                    flexDirection: "column-reverse",
                    borderRadius: "3px 3px 0 0",
                    overflow: "hidden",
                    border: isToday ? "1px solid var(--accent-green)" : "1px solid rgba(255,255,255,0.06)",
                    boxShadow: isNonZero ? "0 0 8px rgba(0,0,0,0.4)" : "none",
                    transition: "transform 0.15s ease, box-shadow 0.15s ease",
                    background: isNonZero ? "transparent" : "var(--border-subtle)",
                  }}
                  onMouseEnter={(e) => {
                    if (isNonZero) {
                      e.currentTarget.style.transform = "scaleY(1.08)";
                      e.currentTarget.style.boxShadow = "0 0 12px var(--accent-cyan)";
                    }
                  }}
                  onMouseLeave={(e) => {
                    if (isNonZero) {
                      e.currentTarget.style.transform = "scaleY(1)";
                      e.currentTarget.style.boxShadow = "0 0 8px rgba(0,0,0,0.4)";
                    }
                  }}
                >
                  {isNonZero && camBreakdownEntries.length > 0 ? (
                    camBreakdownEntries.map(([camId, cCount]) => {
                      const segPercent = (cCount / item.count) * 100;
                      const segColor = getCameraColor(camId, cameras);
                      return (
                        <div
                          key={camId}
                          style={{
                            width: "100%",
                            height: `${segPercent}%`,
                            background: segColor,
                            transition: "height 0.4s ease",
                          }}
                          title={`${getCameraName(camId)}: ${cCount} detections`}
                        />
                      );
                    })
                  ) : isNonZero ? (
                    <div
                      style={{
                        width: "100%",
                        height: "100%",
                        background: "linear-gradient(180deg, var(--accent-cyan), var(--accent-blue))",
                      }}
                    />
                  ) : null}
                </div>
              </div>
            );
          })}
        </div>

        {/* X-Axis Labels */}
        <div style={{
          display: "flex",
          justifyContent: "space-between",
          paddingTop: 6,
          fontSize: "var(--font-xs)",
          color: "var(--text-muted)",
        }}>
          {analytics?.timeline?.map((item, idx) => {
            const isToday = item.is_today || item.label?.includes("(Today)");
            const showLabel = period === "weekly" || idx % 3 === 0 || idx === 23;
            let displayLabel = "";
            if (period === "daily") {
              displayLabel = item.label.slice(0, 2);
            } else {
              displayLabel = isToday ? "Today" : item.label.split(" ")[0];
            }
            return (
              <div
                key={item.bucket}
                style={{
                  flex: 1,
                  textAlign: "center",
                  visibility: showLabel ? "visible" : "hidden",
                  fontSize: period === "daily" ? "0.68rem" : "0.75rem",
                  fontWeight: isToday ? 700 : 400,
                  color: isToday ? "var(--accent-green)" : "var(--text-muted)",
                }}
              >
                {displayLabel}
              </div>
            );
          })}
        </div>
      </div>

      {fpDiag?.clusters?.length > 0 && (
        <div style={{
          marginTop: "var(--space-lg)",
          padding: "var(--space-md)",
          background: "var(--bg-surface)",
          borderRadius: "var(--radius-md)",
          border: "1px solid var(--border-primary)",
        }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "var(--space-sm)", flexWrap: "wrap", gap: 8 }}>
            <h4 style={{ margin: 0, fontSize: "var(--font-sm)", fontWeight: 700, color: "var(--text-primary)" }}>
              🛠️ False-Positive Diagnostics &amp; One-Click Tuning (Last {fpDiag.days}d: {fpDiag.total_false_positives} dismissed)
            </h4>
            {tuningMsg && <span style={{ fontSize: "11px", color: "var(--accent-green)", fontWeight: 600 }}>{tuningMsg}</span>}
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {fpDiag.clusters.slice(0, 6).map((c) => (
              <div key={`${c.camera_id}-${c.class_name}-${c.model_id}`} style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 8,
                flexWrap: "wrap",
                padding: "6px 10px",
                background: "var(--bg-surface-raised)",
                borderRadius: "var(--radius-sm)",
                fontSize: "12px",
              }}>
                <div>
                  <strong>{c.camera_name}</strong> · <span className="chip chip--gray" style={{ fontSize: "10px", padding: "1px 6px" }}>{c.class_name}</span>
                  <span style={{ color: "var(--text-muted)", marginLeft: 8 }}>{c.count} false alarm{c.count === 1 ? "" : "s"} ({c.model_id})</span>
                </div>
                <div style={{ display: "flex", gap: 6 }}>
                  <button
                    type="button"
                    className="btn btn-secondary btn-xs"
                    onClick={() => applyTuning(c, "raise_confidence", { delta: 0.05 })}
                  >
                    +5% Threshold
                  </button>
                  {c.suggested_exclusion_box && (
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs"
                      onClick={() => applyTuning(c, "add_exclusion_box", { box: c.suggested_exclusion_box })}
                    >
                      Suppress Box
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

    </div>
  );
}
