import { useEffect, useRef, useState } from "react";
import { eventTimeFilters } from "../utils/eventModels";
import { getSnapshotUrl } from "../config";

export function DashboardDialog({ title, onClose, children, light = false }) {
  const dialog = useRef(null);
  useEffect(() => { dialog.current.showModal(); }, []);
  return (
    <dialog ref={dialog} className={`dashboard-dialog${light ? " overview-light" : ""}`} aria-label={title}
      onCancel={event => { event.preventDefault(); onClose(); }}
      onClick={event => { if (event.target === event.currentTarget) onClose(); }}>
      <div className="dashboard-dialog-content">
        <header><h2>{title}</h2><button autoFocus type="button" className="btn btn-secondary" onClick={onClose}>Close</button></header>
        {children}
      </div>
    </dialog>
  );
}

const pageSize = 25;

export function DashboardTable({ columns, rows, empty = "No records to display." }) {
  if (!rows.length) return <p>{empty}</p>;
  return <div className="dashboard-table-wrap"><table className="lcs-table dashboard-table">
    <thead><tr>{columns.map(column => <th key={column} scope="col">{column}</th>)}</tr></thead>
    <tbody>{rows.map(({ id, cells }) => <tr key={id}>
      {cells.map((cell, i) => <td key={i}>{cell ?? "—"}</td>)}
    </tr>)}</tbody>
  </table></div>;
}

export function EventList({ filters, cameras, onOpenEvent, initialRows = null, showImages = false }) {
  const [page, setPage] = useState(0);
  const [result, setResult] = useState(null);
  const params = new URLSearchParams({ limit: pageSize, offset: page * pageSize });
  Object.entries(filters || {}).forEach(([key, value]) => {
    (Array.isArray(value) ? value : [value]).forEach(entry => params.append(key, entry));
  });
  const query = filters ? params.toString() : "";
  useEffect(() => {
    if (!query) return;
    const controller = new AbortController();
    fetch(`/api/v1/events?${query}`, { signal: controller.signal })
      .then(async response => {
        if (!response.ok) throw new Error("Unable to load events.");
        const rows = await response.json();
        setResult({ query, rows, count: Number(response.headers.get("X-Total-Count") ?? rows.length) });
      })
      .catch(error => { if (error.name !== "AbortError") setResult({ query, error: error.message }); });
    return () => controller.abort();
  }, [query]);
  const active = query ? (result?.query === query ? result : null) : { rows: initialRows || [], count: initialRows?.length || 0 };
  if (!active) return <p role="status">Loading events…</p>;
  if (active.error) return <p role="alert">{active.error}</p>;
  const { rows, count } = active;
  return <>
    {count > 0 && <p>{count.toLocaleString()} matching {count === 1 ? "event" : "events"}</p>}
    <DashboardTable columns={[...(showImages ? ["Snapshot"] : []), "Time", "Camera", "Detection", "Model", "Confidence", "Severity", ""]}
      empty="No events match this selection."
      rows={rows.map(event => ({ id: event.event_id, cells: [
        ...(showImages ? [event.snapshot_path
          ? <button type="button" className="lcs-thumbnail-minimized" aria-label="Open event snapshot" onClick={() => onOpenEvent(event)}>
              <img src={getSnapshotUrl(event.snapshot_path)} alt="Event snapshot" loading="lazy" />
            </button> : "No image"] : []),
        new Date(event.start_time * 1000).toLocaleString(),
        cameras.find(camera => camera.id === event.camera_id)?.name || event.camera_id,
        (event.class_name || "Unknown").replaceAll("_", " "),
        event.model_id?.replaceAll("_", " "),
        Number.isFinite(event.confidence) ? `${Math.round(event.confidence * 100)}%` : null,
        event.severity,
        onOpenEvent && <button type="button" className="btn btn-ghost btn-sm" onClick={() => onOpenEvent(event)}>View event</button>,
      ] }))} />
    {query && count > pageSize && <div className="dashboard-event-pages">
      <button type="button" className="btn btn-secondary btn-sm" disabled={!page}
        onClick={() => setPage(page - 1)}>Previous</button>
      <span>Page {page + 1} of {Math.ceil(count / pageSize)}</span>
      <button type="button" className="btn btn-secondary btn-sm" disabled={(page + 1) * pageSize >= count}
        onClick={() => setPage(page + 1)}>Next</button>
    </div>}
  </>;
}

export function EventRing({ rows, onSelect, total }) {
  const [hover, setHover] = useState(null);
  const slices = rows.filter(row => row.count > 0);
  return <div className="dashboard-ring">
    <svg viewBox="0 0 100 100" aria-label="Event share">
      <circle cx="50" cy="50" r="41" fill="none" stroke="var(--border-subtle)" strokeWidth="18" />
      {slices.map((row, index) => {
        const previous = slices.slice(0, index).reduce((sum, item) => sum + item.count, 0);
        const label = `${row.label}: ${row.count.toLocaleString()} events`;
        const point = (value, radius) => {
          const angle = value / total * 2 * Math.PI;
          return `${50 + Math.sin(angle) * radius} ${50 - Math.cos(angle) * radius}`;
        };
        const end = previous + row.count;
        const big = row.count > total / 2 ? 1 : 0;
        const arc = row.count === total
          ? "M 50 0 A 50 50 0 1 1 50 100 A 50 50 0 1 1 50 0 Z M 50 18 A 32 32 0 1 0 50 82 A 32 32 0 1 0 50 18 Z"
          : `M ${point(previous, 50)} A 50 50 0 ${big} 1 ${point(end, 50)} L ${point(end, 32)} A 32 32 0 ${big} 0 ${point(previous, 32)} Z`;
        return <path key={index} role="button" tabIndex={0} aria-label={label}
          d={arc} fill={row.color} fillRule="evenodd" onClick={() => onSelect(row)}
          onPointerEnter={() => setHover(row)} onPointerLeave={() => setHover(null)}
          onFocus={() => setHover(row)} onBlur={() => setHover(null)}
          onKeyDown={event => {
            if (event.key === " " || event.key === "Enter") { event.preventDefault(); onSelect(row); }
          }}><title>{label}</title></path>;
      })}
    </svg>
    <div className="dashboard-ring-label" aria-hidden="true">
      <strong>{(hover?.count ?? total).toLocaleString()}</strong><small>{hover?.label ?? "Events"}</small>
    </div>
  </div>;
}

const colors = ["#087f9c", "#0ca777", "#ff6079", "#eb925e", "#754896", "#36aeb8", "#5272b2"];

export function EventBreakdown({ cameras, onDrillDown }) {
  const [group, setGroup] = useState("date");
  const [style, setStyle] = useState("bar");
  const [summary, setSummary] = useState(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/v1/analytics/summary?period=weekly", { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error("Unable to load event breakdown");
        return response.json();
      }).then(setSummary).catch(error => { if (error.name !== "AbortError") setFailed(true); });
    return () => controller.abort();
  }, []);
  const timeline = summary?.timeline || [];
  const windowFilters = eventTimeFilters(timeline[0]?.start_ts, timeline.at(-1)?.end_ts);
  const data = group === "date" ? timeline.map(row => ({
    label: row.label, count: row.count, filters: eventTimeFilters(row.start_ts, row.end_ts),
  })) : group === "camera" ? (summary?.camera_breakdown || []).map(row => ({
    label: cameras.find(camera => camera.id === row.camera_id)?.name || row.camera_id, count: row.count,
    filters: { ...windowFilters, camera_id: row.camera_id },
  })) : group === "type" ? (summary?.event_type_breakdown || []).map(row => ({
    label: row.class_name.replaceAll("_", " "), count: row.count,
    filters: { ...windowFilters, ...(row.class_name === "Other event types"
      ? { exclude_class_name: summary.event_type_breakdown.slice(0, -1).map(item => item.class_name) }
      : { class_name: row.class_name }) },
  })) : (summary?.model_breakdown || []).map(row => ({
    label: row.name, count: row.count, filters: { ...windowFilters, model_id: row.model_id },
  }));
  const rows = data.map((row, index) => ({ ...row, color: colors[index % colors.length] }));
  const total = rows.reduce((sum, row) => sum + row.count, 0);
  const peak = Math.max(1, ...rows.map(row => row.count));

  return (
    <section className="glass-card breakdown-card">
      <div className="dashboard-card-heading">
        <div><h2>Event breakdown</h2><p>Last 7 days · {group === "model" ? "events by triggering model" : "recorded events"}</p></div>
        <div className="breakdown-controls">
          <button type="button" className="btn btn-secondary btn-sm" disabled={!summary}
            onClick={() => onDrillDown({ label: "Vehicles", filters: { ...windowFilters, category: "vehicle" } })}>
            Vehicle events
          </button>
          <label>Group by <select value={group} onChange={event => setGroup(event.target.value)}>
            <option value="date">Date</option><option value="model">Model</option>
            <option value="camera">Camera</option><option value="type">Event type</option>
          </select></label>
          <div className="workspace-segments" role="group" aria-label="Event breakdown view">
            {[["bar", "Bar"], ["pie", "Pie"], ["table", "Table"]].map(([mode, label]) =>
              <button type="button" key={mode} aria-pressed={style === mode} onClick={() => setStyle(mode)}>{label}</button>)}
          </div>
        </div>
      </div>
      {!summary && <p role="status">{failed ? "Unable to load event breakdown." : "Loading event breakdown…"}</p>}
      {summary && !total && <p>No events in this period.</p>}
      {total > 0 && style === "table" && <DashboardTable columns={["Group", "Events", "Share", ""]}
        rows={rows.map((row, index) => ({ id: index, cells: [row.label, row.count.toLocaleString(),
          `${(row.count / total * 100).toFixed(1)}%`,
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => onDrillDown(row)}>View events</button>,
        ] }))} />}
      {total > 0 && style !== "table" && <div className={style === "pie" ? "breakdown-pie-layout" : ""}>
        {style === "pie" && <EventRing rows={rows} total={total} onSelect={onDrillDown} />}
        <ul className="breakdown-rows">
          {rows.map((row, index) => <li key={index}>
            <button type="button" title={`${row.label}: ${row.count.toLocaleString()} events`} onClick={() => onDrillDown(row)}>
              <span><i style={{ background: colors[index % colors.length] }} />{row.label}</span>
              <strong>{row.count.toLocaleString()}</strong>
              {style === "bar" && <span className="breakdown-bar" aria-hidden="true">
                <i style={{ width: `${row.count / peak * 100}%`, background: colors[index % colors.length] }} />
              </span>}
            </button>
          </li>)}
        </ul>
      </div>}
    </section>
  );
}
