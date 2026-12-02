import { useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import EventViewer, { ModelValues } from '../components/EventViewer';
import { modelObservations, eventPpeState } from '../utils/eventModels';
import { useWebSocketEvent } from '../hooks/useWebSocket';
import { useEventSelection } from '../hooks/useEventSelection';
import { getSnapshotUrl, getMediaUrl } from '../config';

// Module-level cache for instant tab transitions
let eventsCache = {
  events: null,
  models: null,
  cameras: null,
  totalUnack: 0,
};

const getAuthHeaders = () => {
  const h = {};
  const t = localStorage.getItem('token');
  if (t) h['Authorization'] = `Bearer ${t}`;
  return h;
};

export default function Events() {
  const selection = useEventSelection();
  const [urlParams] = useSearchParams();
  const [events, setEvents] = useState(() => urlParams.get('category') ? [] : eventsCache.events || []);
  const [models, setModels] = useState(() => eventsCache.models || []);
  const [cameras, setCameras] = useState(() => eventsCache.cameras || []);
  const [search, setSearch] = useState(() => urlParams.get('search') || '');
  const [category, setCategory] = useState(() => urlParams.get('category') || '');
  const [camera, setCamera] = useState(() => urlParams.get('camera_id') || '');
  const [identity, setIdentity] = useState(() => urlParams.get('identity') || '');
  const [severity, setSeverity] = useState(() => urlParams.get('severity') || '');
  const [resolutionStatus, setResolutionStatus] = useState(() => urlParams.get('resolution_status') || '');
  const [snoozes, setSnoozes] = useState([]);
  const [snoozeModalOpen, setSnoozeModalOpen] = useState(false);
  const [snoozeDuration, setSnoozeDuration] = useState(30);
  const [snoozeReason, setSnoozeReason] = useState('Routine maintenance');
  const [snoozeCam, setSnoozeCam] = useState('');
  const [page, setPage] = useState(0);
  const [limit, setLimit] = useState(50);
  const [totalEvents, setTotalEvents] = useState(0);
  const [selected, setSelected] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(() => !eventsCache.events);
  const [totalUnack, setTotalUnack] = useState(() => eventsCache.totalUnack || 0);
  const [sortBy, setSortBy] = useState('start_time');
  const [sortOrder, setSortOrder] = useState('desc');
  const [hourlyTimeline, setHourlyTimeline] = useState([]);
  const [selectedHour, setSelectedHour] = useState(null);
  const [hourRange, setHourRange] = useState(null);
  const [timelineDate, setTimelineDate] = useState('');
  const [exportDays, setExportDays] = useState('0');
  const [exporting, setExporting] = useState('');
  const [groupIncidents, setGroupIncidents] = useState(false);
  const pendingSelectRef = useRef(null);
  const loadRef = useRef(null);
  const eventThrottleTimerRef = useRef(null);
  const liveFilterRef = useRef(false);

  useEffect(() => {
    liveFilterRef.current = !page && !search && !category && !camera && !identity && !severity &&
      !resolutionStatus && !hourRange && sortBy === 'start_time' && sortOrder === 'desc';
  }, [page, search, category, camera, identity, severity, resolutionStatus, hourRange, sortBy, sortOrder]);

  const totalPages = Math.max(1, Math.ceil((totalEvents || events.length) / limit));

  useEffect(() => {
    eventsCache.events = events;
  }, [events]);

  useEffect(() => {
    eventsCache.totalUnack = totalUnack;
  }, [totalUnack]);

  useEffect(() => {
    if (!eventsCache.models) {
      fetch('/api/v1/models', { credentials: 'include', headers: getAuthHeaders() }).then(r => r.json()).then(d => {
        if (Array.isArray(d)) { setModels(d); eventsCache.models = d; }
      }).catch(() => {});
    }
    if (!eventsCache.cameras) {
      fetch('/api/v1/cameras', { credentials: 'include', headers: getAuthHeaders() }).then(r => r.json()).then(d => {
        if (Array.isArray(d)) { setCameras(d); eventsCache.cameras = d; }
      }).catch(() => {});
    }
    const fetchTimeline = () => {
      fetch('/api/v1/analytics/summary?period=daily', { credentials: 'include', headers: getAuthHeaders() })
        .then(r => r.ok ? r.json() : null)
        .then(d => {
          if (d && Array.isArray(d.timeline)) setHourlyTimeline(d.timeline);
          if (d && d.selected_date) setTimelineDate(d.selected_date);
        })
        .catch(() => {});
    };
    const fetchSnoozes = () => {
      fetch('/api/v1/alerts/snooze', { credentials: 'include', headers: getAuthHeaders() })
        .then(r => r.ok ? r.json() : null)
        .then(d => { if (d && Array.isArray(d.snoozes)) setSnoozes(d.snoozes); })
        .catch(() => {});
    };
    fetchTimeline();
    fetchSnoozes();
    // Hour buckets only change when new events are confirmed; 5 min avoids
    // hammering the Pi without leaving the scrubber stale all shift.
    const tid = setInterval(fetchTimeline, 300000);
    return () => clearInterval(tid);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    if (!eventsCache.events || eventsCache.events.length === 0) {
      setLoading(true);
    }
    const load = async () => {
      try {
        const params = new URLSearchParams({
          limit,
          group_incidents: groupIncidents ? "true" : "false",
          offset: page * limit,
          search,
          camera_id: camera,
          identity_status: identity,
          severity,
          sort_by: sortBy,
          sort_order: sortOrder,
        });
        if (severity) params.set('severity', severity);
        if (category) params.set('category', category);
        if (resolutionStatus) params.set('resolution_status', resolutionStatus);
        if (hourRange) {
          params.set('from_ts', String(hourRange.start));
          params.set('to_ts', String(hourRange.end));
        }
        const r = await fetch(`/api/v1/events?${params}`, {
          signal: controller.signal,
          credentials: 'include',
          headers: getAuthHeaders(),
        });
        if (!r.ok) throw new Error('Unable to load events');
        const th = r.headers.get('X-Total-Count');
        if (th) {
          const parsed = parseInt(th, 10);
          if (!isNaN(parsed)) setTotalEvents(parsed);
        }
        const d = await r.json();
        setEvents(Array.isArray(d) ? d : []);
        const pending = pendingSelectRef.current;
        if (pending && Array.isArray(d) && d.length) {
          pendingSelectRef.current = null;
          const nextItem = pending === 'last' ? d[d.length - 1] : d[0];
          setSelected(nextItem.event_id);
        }
        setError('');
      } catch(e) {
        if(e.name !== 'AbortError') setError(e.message);
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    };
    loadRef.current = load;
    const delay = search ? setTimeout(load, 250) : (load(), null);
    const timer = setInterval(load, 20000);

    return () => {
      controller.abort();
      loadRef.current = null;
      if (delay) clearTimeout(delay);
      clearInterval(timer);
    };
  }, [page, limit, search, category, camera, identity, severity, resolutionStatus, sortBy, sortOrder, hourRange, groupIncidents]);

  useWebSocketEvent((data) => {
    if (!data) return;
    if (data.action === 'event_resolved' && data.event_id) {
      setEvents(rows => rows.map(e => e.event_id === data.event_id ? {
        ...e,
        resolution_status: data.resolution_status,
        resolution_notes: data.resolution_notes,
        resolved_by: data.resolved_by,
        resolved_at: data.resolved_at,
        acknowledged: (data.resolution_status === 'resolved_true_positive' || data.resolution_status === 'resolved_false_positive') ? true : e.acknowledged
      } : e));
    } else if (data.action === 'update_event' && data.event_id) {
      setEvents(rows => rows.map(e => {
        if (e.event_id !== data.event_id) return e;
        const mergedResults = { ...(e.model_results || {}) };
        for (const [mid, vals] of Object.entries(data.model_results || {})) {
          if (Array.isArray(vals) && vals.length === 0 && mergedResults[mid]?.length && (mid === (e.model_id || 'person_vehicle') || mid === 'person_vehicle' || mid === 'age_estimation')) {
            continue;
          }
          mergedResults[mid] = vals;
        }
        return {
          ...e,
          ...(data.snapshot_path ? { snapshot_path: data.snapshot_path } : {}),
          ...(data.bbox ? { bbox: data.bbox } : {}),
          model_results: mergedResults,
          model_status: { ...(e.model_status || {}), ...(data.model_status || {}) }
        };
      }));
    } else if (data.action === 'purge_completed' || data.type === 'purge_completed') {
      setEvents([]);
      setTotalUnack(0);
    } else if (data.action === 'delete_event' && data.event_id) {
      setEvents(rows => rows.filter(e => e.event_id !== data.event_id));
      setTotalUnack(prev => Math.max(0, prev - 1));
    } else if (data.action === 'snooze_updated' && Array.isArray(data.snoozes)) {
      setSnoozes(data.snoozes);
    } else if (data.action === 'acknowledge_all') {
      setEvents(rows => rows.map(e => ({ ...e, acknowledged: true })));
      setTotalUnack(0);
    } else if (data.action === 'acknowledge_event' && data.event_id) {
      setEvents(rows => rows.map(e => e.event_id === data.event_id ? { ...e, acknowledged: true } : e));
      setTotalUnack(prev => Math.max(0, prev - 1));
    } else if (data.action === 'acknowledge_batch' && Array.isArray(data.event_ids)) {
      setEvents(rows => rows.map(e => data.event_ids.includes(e.event_id) ? { ...e, acknowledged: true } : e));
      setTotalUnack(prev => Math.max(0, prev - data.event_ids.length));
    } else if (data.action === 'add_event' || data.state === 'CONFIRMED' || (data.event_id && !data.action)) {
      if (liveFilterRef.current) {
        setTotalUnack(prev => prev + 1);
      }
      if (!eventThrottleTimerRef.current) {
        eventThrottleTimerRef.current = setTimeout(() => {
          eventThrottleTimerRef.current = null;
          loadRef.current?.();
        }, 2000);
      }
    }
  });

  const handleSort = (colKey) => {
    if (sortBy === colKey) {
      setSortOrder(prev => prev === 'asc' ? 'desc' : 'asc');
    } else {
      setSortBy(colKey);
      if (['start_time', 'confidence', 'image'].includes(colKey)) {
        setSortOrder('desc');
      } else {
        setSortOrder('asc');
      }
    }
  };

  const fetchTotalUnack = () => {
    fetch('/api/v1/events/unacknowledged/count', { credentials: 'include', headers: getAuthHeaders() })
      .then(r => r.json())
      .then(d => { if (d.count !== undefined) setTotalUnack(d.count); })
      .catch(() => {});
  };

  useEffect(() => {
    fetchTotalUnack();
  }, [events]);

  const ids = ["person_vehicle", "face_detection", "helmet", "mask", "weapon", "fire_smoke", "fall_detection", "gender", "animal", "age_estimation", "door_state"];
  const modelName = id => models.find(model => model.id === id)?.name ?? id.replaceAll('_', ' ');

  // Client-side instant sort for currently displayed page/records across all columns
  const sortedEvents = [...events].sort((a, b) => {
    if (sortBy === 'start_time' || sortBy === 'time') {
      return sortOrder === 'asc' ? a.start_time - b.start_time : b.start_time - a.start_time;
    }
    if (sortBy === 'camera_id' || sortBy === 'camera') {
      return sortOrder === 'asc' ? (a.camera_id || '').localeCompare(b.camera_id || '') : (b.camera_id || '').localeCompare(a.camera_id || '');
    }
    if (sortBy === 'class_name' || sortBy === 'person_name' || sortBy === 'object') {
      const aVal = a.person_name || a.class_name || '';
      const bVal = b.person_name || b.class_name || '';
      return sortOrder === 'asc' ? aVal.localeCompare(bVal) : bVal.localeCompare(aVal);
    }
    if (sortBy === 'identity_status' || sortBy === 'identity') {
      const aVal = a.person_name || a.identity_status || '';
      const bVal = b.person_name || b.identity_status || '';
      return sortOrder === 'asc' ? aVal.localeCompare(bVal) : bVal.localeCompare(aVal);
    }
    if (sortBy === 'confidence') {
      return sortOrder === 'asc' ? (a.confidence || 0) - (b.confidence || 0) : (b.confidence || 0) - (a.confidence || 0);
    }
    if (sortBy === 'acknowledged') {
      const aVal = a.acknowledged ? 1 : 0;
      const bVal = b.acknowledged ? 1 : 0;
      return sortOrder === 'asc' ? aVal - bVal : bVal - aVal;
    }
    if (sortBy.startsWith('model_')) {
      const mid = sortBy.replace('model_', '');
      const aRes = modelObservations(a, mid);
      const bRes = modelObservations(b, mid);
      const aConf = aRes.length ? Math.max(...aRes.map(x => x.confidence || 0)) : -1;
      const bConf = bRes.length ? Math.max(...bRes.map(x => x.confidence || 0)) : -1;
      return sortOrder === 'asc' ? aConf - bConf : bConf - aConf;
    }
    return 0;
  });

  // Hour filtering is applied by the server (from_ts/to_ts) so every event in
  // that hour is reachable, not just the rows already loaded on this page.
  const displayEvents = sortedEvents;
  const visibleIds = displayEvents.map(event => event.event_id);
  const selectedCount = visibleIds.filter(id => selection.selected.includes(id)).length;
  const timelineMax = Math.max(1, ...hourlyTimeline.map(b => b.count || 0));
  const nowSeconds = Date.now() / 1000;
  const timelineLabel = hourRange?.date || timelineDate;

  const selectHour = (h) => {
    if (selectedHour === h) {
      setSelectedHour(null);
      setHourRange(null);
      setPage(0);
      return;
    }
    const bucket = hourlyTimeline[h];
    if (!bucket || !Number.isFinite(bucket.start_ts) || !Number.isFinite(bucket.end_ts)) return;
    setSelectedHour(h);
    setHourRange({ start: bucket.start_ts, end: bucket.end_ts, date: timelineDate });
    setPage(0);
  };

  const renderSortableTh = (colKey, label, style = {}) => {
    const isActive = sortBy === colKey;
    return (
      <th
        key={colKey}
        onClick={() => handleSort(colKey)}
        style={{
          cursor: 'pointer',
          userSelect: 'none',
          whiteSpace: 'nowrap',
          transition: 'background var(--transition-fast)',
          padding: '5px 8px',
          ...style,
        }}
        title={`Click to sort by ${typeof label === 'string' ? label : colKey} (${isActive && sortOrder === 'asc' ? 'Descending' : 'Ascending'})`}
      >
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
          <span>{label}</span>
          <span style={{
            fontSize: '11px',
            color: isActive ? 'var(--accent-cyan)' : 'var(--text-muted)',
            opacity: isActive ? 1 : 0.45,
            fontWeight: 800,
          }}>
            {isActive ? (sortOrder === 'asc' ? '▲' : '▼') : '⇅'}
          </span>
        </div>
      </th>
    );
  };

  const acknowledge = async event => {
    try {
      const response = await fetch(`/api/v1/events/${event.event_id}/acknowledge`, {
        method: 'POST',
        credentials: 'include',
        headers: getAuthHeaders(),
      });
      if (response.ok) {
        setEvents(rows => rows.map(e => e.event_id === event.event_id ? { ...e, acknowledged: true } : e));
        setTotalUnack(c => Math.max(0, c - 1));
        window.dispatchEvent(new Event('unread_count_updated'));
      } else {
        setError('Failed to acknowledge event. Please retry.');
      }
    } catch {
      setError('Failed to acknowledge event. Check the connection and retry.');
    }
  };

  const acknowledgePage = async () => {
    const unackInPage = events.filter(e => !e.acknowledged);
    if (!unackInPage.length) return;
    const idsToAck = unackInPage.map(e => e.event_id);
    let ackedIds = [];

    const ackIndividually = async () => {
      const results = await Promise.allSettled(idsToAck.map(async id => {
        const res = await fetch(`/api/v1/events/${id}/acknowledge`, {
          method: 'POST',
          credentials: 'include',
          headers: getAuthHeaders(),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return id;
      }));
      return results.filter(r => r.status === 'fulfilled').map(r => r.value);
    };

    try {
      const response = await fetch('/api/v1/events/acknowledge-batch', {
        method: 'POST',
        credentials: 'include',
        headers: { ...getAuthHeaders(), 'Content-Type': 'application/json' },
        body: JSON.stringify({ event_ids: idsToAck })
      });
      ackedIds = response.ok ? idsToAck : await ackIndividually();
    } catch {
      ackedIds = await ackIndividually();
    }

    if (ackedIds.length) {
      const ackedSet = new Set(ackedIds);
      setEvents(rows => rows.map(e => ackedSet.has(e.event_id) ? { ...e, acknowledged: true } : e));
      setTotalUnack(c => Math.max(0, c - ackedIds.length));
      window.dispatchEvent(new Event('unread_count_updated'));
    }
    if (ackedIds.length < idsToAck.length) {
      setError(`Acknowledged ${ackedIds.length} of ${idsToAck.length} events. Please retry the remainder.`);
    } else {
      setError('');
    }
  };

  const acknowledgeAllOnPi = async () => {
    try {
      const response = await fetch('/api/v1/events/acknowledge-all', {
        method: 'POST',
        credentials: 'include',
        headers: getAuthHeaders(),
      });
      if (response.ok) {
        setEvents(rows => rows.map(e => ({ ...e, acknowledged: true })));
        setTotalUnack(0);
        window.dispatchEvent(new Event('unread_count_updated'));
      } else {
        alert("Server failed to acknowledge all events");
      }
    } catch (err) {
      alert("Error acknowledging all events: " + err.message);
    }
  };

  const handleDeleteEvent = async (eventOrId) => {
    const eventId = typeof eventOrId === 'string' ? eventOrId : (eventOrId?.event_id || eventOrId);
    if (!eventId) return;
    if (!window.confirm("Delete this event and its snapshot image from Pi?")) return;
    try {
      const res = await fetch(`/api/v1/events/${eventId}`, {
        method: 'DELETE',
        credentials: 'include',
        headers: getAuthHeaders(),
      });
      if (res.ok) {
        setEvents(prev => prev.filter(e => e.event_id !== eventId));
        setTotalUnack(prev => Math.max(0, prev - 1));
        window.dispatchEvent(new Event('unread_count_updated'));
        if (selected === eventId) {
          const curIdx = events.findIndex(e => e.event_id === eventId);
          if (curIdx >= 0 && events.length > 1) {
            const nextEvt = events[curIdx + 1] || events[curIdx - 1];
            setSelected(nextEvt ? nextEvt.event_id : null);
          } else {
            setSelected(null);
          }
        }
      } else {
        alert("Failed to delete event");
      }
    } catch (err) {
      console.error(err);
      alert("Error deleting event");
    }
  };

  const pageUnackCount = events.filter(e => !e.acknowledged).length;

  const exportQuery = () => {
    const params = new URLSearchParams({ days: exportDays });
    if (camera) params.set('camera_id', camera);
    if (identity) params.set('identity_status', identity);
    if (category) params.set('category', category);
    if (severity) params.set('severity', severity);
    if (search.trim()) params.set('search', search.trim());
    if (resolutionStatus) params.set('resolution_status', resolutionStatus);
    if (hourRange) {
      params.set('from_ts', String(hourRange.start));
      params.set('to_ts', String(hourRange.end));
    }
    return params.toString();
  };

  const downloadReport = async (format) => {
    if (exporting) return;
    setExporting(format);
    setError('');
    try {
      const res = await fetch(`/api/v1/reports/export.${format}?${exportQuery()}`, {
        credentials: 'include',
        headers: getAuthHeaders(),
      });
      if (!res.ok) {
        let detail = 'Export failed';
        try { const payload = await res.json(); detail = payload.detail || detail; } catch { /* non-JSON error */ }
        throw new Error(detail);
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      const filename = res.headers.get('Content-Disposition')?.match(/filename="([^"]+)"/i)?.[1];
      link.download = filename || `scanalitix_incidents_${new Date().toISOString().slice(0, 10)}.${format}`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 60000);
    } catch (err) {
      setError(err.message || 'Export failed');
    } finally {
      setExporting('');
    }
  };

  const createSnooze = async () => {
    try {
      await fetch('/api/v1/alerts/snooze', {
        method: 'POST',
        credentials: 'include',
        headers: { ...getAuthHeaders(), 'Content-Type': 'application/json' },
        body: JSON.stringify({
          camera_id: snoozeCam || null,
          duration_minutes: parseInt(snoozeDuration, 10) || 30,
          reason: snoozeReason,
        }),
      });
      setSnoozeModalOpen(false);
      const res = await fetch('/api/v1/alerts/snooze', { credentials: 'include', headers: getAuthHeaders() });
      if (res.ok) {
        const d = await res.json();
        if (d && Array.isArray(d.snoozes)) setSnoozes(d.snoozes);
      }
    } catch(e) {
      alert('Failed to set snooze: ' + e.message);
    }
  };

  const cancelSnooze = async (camId) => {
    try {
      const url = camId ? `/api/v1/alerts/snooze/${camId}` : '/api/v1/alerts/snooze';
      await fetch(url, { method: 'DELETE', credentials: 'include', headers: getAuthHeaders() });
      const res = await fetch('/api/v1/alerts/snooze', { credentials: 'include', headers: getAuthHeaders() });
      if (res.ok) {
        const d = await res.json();
        if (d && Array.isArray(d.snoozes)) setSnoozes(d.snoozes);
      }
    } catch(e) {
      alert('Failed to cancel snooze: ' + e.message);
    }
  };

  return <div>
    {/* Quick Filter Chips */}
    <div style={{
      display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap',
      marginBottom: 8, padding: '4px 2px'
    }}>
      <span style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600, marginRight: 2 }}>
        Quick Filters:
      </span>
      {[
        { label: 'All events' },
        { label: 'People', category: 'person' },
        { label: 'Vehicles', category: 'vehicle' },
        { label: 'Doors & shutters', category: 'door' },
        { label: 'Baggage & assets', category: 'bag' },
        { label: 'Known faces', identity: 'known' },
        { label: 'Clothing candidates', identity: 'appearance' },
        { label: 'High or critical', severity: 'urgent' },
      ].map((chip) => {
        const isActive = !search && (chip.category || '') === category &&
          (chip.identity || '') === identity && (chip.severity || '') === severity;
        return (
          <button
            key={chip.label}
            type="button"
            className={`btn btn-xs ${isActive ? 'btn-primary' : 'btn-ghost'}`}
            style={{
              fontSize: '11px',
              padding: '2px 9px',
              borderRadius: 'var(--radius-sm)',
              fontWeight: isActive ? 700 : 500,
              border: isActive ? 'none' : '1px solid var(--border-subtle)',
            }}
            onClick={() => {
              if (isActive) return;
              setEvents([]);
              setTotalEvents(0);
              setLoading(true);
              setSearch('');
              setCategory(chip.category || '');
              setIdentity(chip.identity || '');
              setSeverity(chip.severity || '');
              setPage(0);
            }}
          >
            {chip.label}
          </button>
        );
      })}
    </div>

    <div className="lcs-toolbar">
      <input
        className="form-input"
        placeholder="Search name, blue, mask:on, helmet:off, age:20-29"
        value={search}
        onChange={e => { setSearch(e.target.value); setPage(0); }}
      />
      <select className="form-select" value={camera} onChange={e => { setCamera(e.target.value); setPage(0); }}>
        <option value="">All cameras</option>
        {cameras.map(c => <option key={c.id} value={c.id}>{c.name || c.id}</option>)}
      </select>
      <select className="form-select" value={identity} onChange={e => { setIdentity(e.target.value); setPage(0); }}>
        <option value="">All identities</option>
        <option value="known">✓ Biometric Face Verified</option>
        <option value="appearance">ℹ️ Clothing Similarity (Unverified)</option>
        <option value="unknown">❓ Unknown Strangers</option>
      </select>
      <select className="form-select" value={severity} onChange={e => { setSeverity(e.target.value); setPage(0); }}>
        <option value="">All severities</option>
        <option value="urgent">High or critical</option>
        <option value="critical">🚨 Critical Alert</option>
        <option value="high">⚠️ High Priority</option>
        <option value="medium">🔔 Medium Alert</option>
        <option value="low">ℹ️ Low</option>
        <option value="info">ℹ️ Info</option>
      </select>
      <select className="form-select" value={resolutionStatus} onChange={e => { setResolutionStatus(e.target.value); setPage(0); }}>
        <option value="">All SOC Reviews</option>
        <option value="unreviewed">⏳ Unreviewed</option>
        <option value="under_review">🔍 Under Investigation</option>
        <option value="resolved_true_positive">✓ Resolved True Incident</option>
        <option value="resolved_false_positive">✗ Resolved False Alarm</option>
      </select>

      {/* Reports Export, Snooze & Acknowledge Buttons */}
      <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 'var(--space-sm)', flexWrap: 'wrap' }}>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={() => setSnoozeModalOpen(true)}
          style={{ fontSize: "11px", fontWeight: 600, display: "inline-flex", alignItems: "center", gap: 4 }}
          title="Temporarily silence notifications during maintenance or deliveries"
        >
          🔕 Snooze Alerts {snoozes.length > 0 ? `(${snoozes.length})` : ''}
        </button>
        <select
          className="form-select"
          value={exportDays}
          onChange={e => setExportDays(e.target.value)}
          aria-label="Export date range"
          title="Date range used by CSV and Excel exports"
          style={{ fontSize: "11px", maxWidth: "130px" }}
        >
          <option value="0">All history</option>
          <option value="1">Last 24 hours</option>
          <option value="7">Last 7 days</option>
          <option value="30">Last 30 days</option>
          <option value="90">Last 90 days</option>
        </select>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={() => downloadReport('csv')}
          disabled={!!exporting}
          style={{ fontSize: "11px", fontWeight: 600 }}
          title="Download every matching event as CSV (no row cap)"
        >
          {exporting === 'csv' ? 'Preparing…' : '📥 CSV'}
        </button>
        <button
          type="button"
          className="btn btn-primary btn-sm"
          onClick={() => downloadReport('xlsx')}
          disabled={!!exporting}
          style={{ fontSize: "11px", fontWeight: 700 }}
          title="Excel workbook with a snapshot photo beside each event row"
        >
          {exporting === 'xlsx' ? 'Building Excel…' : '📊 Excel + Photos'}
        </button>
        <button type="button" className="btn btn-ghost btn-sm"
          onClick={() => downloadReport('pdf')} disabled={!!exporting}
          title="Download the incident audit PDF (most recent 500 matching events)">
          {exporting === 'pdf' ? 'Building PDF…' : 'Audit PDF'}
        </button>
        <button
          className="btn btn-ghost btn-sm"
          disabled={!pageUnackCount}
          onClick={acknowledgePage}
          title="Acknowledge all unread events on this page"
          style={{ fontWeight: 600 }}
        >
          ✓ Page ({pageUnackCount})
        </button>
        <button
          className="btn btn-primary btn-sm"
          disabled={!totalUnack}
          onClick={acknowledgeAllOnPi}
          title="Acknowledge ALL unread events across all pages in the Pi database"
          style={{ fontWeight: 700 }}
        >
          ✓✓ Acknowledge All Pages ({totalUnack > 999 ? `${(totalUnack / 1000).toFixed(1)}k` : totalUnack})
        </button>
      </div>
    </div>

    {/* ── 24-Hour Visual Event Timeline Scrubber ── */}
    <div style={{
      background: "var(--bg-surface-raised)",
      border: "1px solid var(--border-subtle)",
      borderRadius: "var(--radius-sm)",
      padding: "4px 8px",
      marginTop: "4px",
      marginBottom: "4px",
      display: "flex",
      flexDirection: "column",
      gap: 3
    }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ fontSize: "11px", fontWeight: 700, color: "var(--text-primary)" }}>
            ⏱️ 24-Hour Timeline{timelineLabel ? ` · ${timelineLabel}` : ''}
          </span>
          <span style={{ fontSize: "10px", color: "var(--text-muted)" }}>
            {selectedHour !== null
              ? `Filtering ${String(selectedHour).padStart(2, '0')}:00 - ${String(selectedHour).padStart(2, '0')}:59 (${loading ? 'loading…' : `${totalEvents} events`})`
              : "Click any hour bar to filter that hour"}
          </span>
        </div>
        {selectedHour !== null && (
          <button
            onClick={() => { setSelectedHour(null); setHourRange(null); setPage(0); }}
            className="btn btn-ghost btn-xs"
            style={{ fontSize: "10px", color: "var(--accent-cyan)", fontWeight: 700, padding: "1px 6px" }}
          >
            ✕ Clear Filter (Show All)
          </button>
        )}
      </div>

      <div style={{
        display: "grid",
        gridTemplateColumns: "repeat(24, 1fr)",
        gap: 2,
        height: 22,
        alignItems: "flex-end",
        background: "var(--bg-surface-raised)",
        borderRadius: "var(--radius-sm)",
        padding: "2px 4px"
      }}>
        {Array.from({ length: 24 }, (_, h) => {
          const bucket = hourlyTimeline[h] || {};
          const count = bucket.count || 0;
          const heightPx = Math.max(2, Math.round((count / timelineMax) * 16));
          const isSelected = hourRange !== null && bucket.start_ts === hourRange.start;
          const isNow = Number.isFinite(bucket.start_ts) && nowSeconds >= bucket.start_ts && nowSeconds < bucket.end_ts;

          let barColor = "rgba(255, 255, 255, 0.1)";
          if (isSelected) barColor = "var(--accent-cyan)";
          else if (count > 0) barColor = isNow ? "var(--accent-green)" : "var(--accent-purple)";

          return (
            <div
              key={h}
              onClick={() => selectHour(h)}
              title={`${String(h).padStart(2, '0')}:00 - ${count} events${isNow ? ' (Current Hour)' : ''}`}
              style={{
                height: "100%",
                display: "flex",
                flexDirection: "column",
                justifyContent: "flex-end",
                alignItems: "center",
                cursor: "pointer",
                position: "relative",
                borderRadius: 2,
                background: isSelected ? "rgba(0, 200, 245, 0.2)" : (isNow ? "rgba(34, 197, 94, 0.1)" : "transparent"),
                border: isSelected ? "1px solid var(--accent-cyan)" : (isNow ? "1px dashed rgba(34, 197, 94, 0.5)" : "none"),
                transition: "all 0.15s ease",
              }}
            >
              <div style={{
                width: "100%",
                height: `${heightPx}px`,
                background: barColor,
                borderRadius: "2px 2px 0 0",
                transition: "height 0.2s ease"
              }} />
            </div>
          );
        })}
      </div>

      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "8.5px", color: "var(--text-muted)", padding: "0 2px" }}>
        <span>00:00</span>
        <span>04:00</span>
        <span>08:00</span>
        <span>12:00</span>
        <span>16:00</span>
        <span>20:00</span>
        <span>23:00</span>
      </div>
    </div>

    {snoozes.length > 0 && (
      <div style={{
        margin: "12px 0",
        padding: "10px 16px",
        background: "rgba(245, 158, 11, 0.12)",
        border: "1px solid rgba(245, 158, 11, 0.35)",
        borderRadius: "var(--radius-md)",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        color: "var(--accent-amber)",
        fontSize: "12px",
        fontWeight: 600,
        flexWrap: "wrap",
        gap: 8,
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span>🔕 <strong>Alert Notifications Silenced:</strong></span>
          {snoozes.map(s => (
            <span key={s.id} style={{ background: "var(--bg-surface)", padding: "3px 10px", borderRadius: 4, display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span>{s.camera_id ? `Camera: ${s.camera_id}` : "Global Facility"}</span>
              <span style={{ color: "var(--text-primary)", fontWeight: 700 }}>({Math.max(1, Math.ceil(s.remaining_seconds / 60))}m left)</span>
              {s.reason && <span style={{ color: "var(--text-muted)", fontWeight: 400 }}>· {s.reason}</span>}
              <button
                type="button"
                onClick={() => cancelSnooze(s.camera_id)}
                style={{ background: "transparent", border: "none", color: "var(--accent-red)", cursor: "pointer", padding: "0 2px", fontWeight: 800 }}
                title="Cancel this snooze"
              >
                ✕
              </button>
            </span>
          ))}
        </div>
        <button
          className="btn btn-ghost btn-sm"
          style={{ fontSize: "11px", color: "var(--accent-red)", borderColor: "rgba(239, 68, 68, 0.4)" }}
          onClick={() => cancelSnooze()}
        >
          Cancel All Snoozes
        </button>
      </div>
    )}

    <p className="lcs-notice">
      {groupIncidents
        ? "Showing one representative event per matched person every 15 minutes across cameras. Uncheck Group visits to see every camera sighting. Scroll horizontally to see all 11 models."
        : "Showing all individual camera events and AI model results. Enable Group visits (15m) to collapse repeat cross-camera sightings. Scroll horizontally to see all 11 models."}
    </p>
    <p role="alert">{error}</p>

    <div className="workspace-toolbar">
      <label><span><input type="checkbox" checked={visibleIds.length > 0 && selectedCount === visibleIds.length}
        disabled={selection.deleting || !visibleIds.length} onChange={e => selection.toggle(visibleIds, e.target.checked)} /> Select visible events</span></label>
      <label style={{ marginLeft: 8 }}><span><input type="checkbox" checked={groupIncidents}
        onChange={e => { setGroupIncidents(e.target.checked); setPage(0); }} /> Group visits (15m)</span></label>
      <button type="button" className="btn btn-danger btn-sm" disabled={!selectedCount || selection.deleting}
        onClick={() => selection.deleteVisible(visibleIds, deleted => {
          setEvents(previous => previous.filter(event => !deleted.includes(event.event_id)));
          if (deleted.includes(selected)) setSelected(null);
          loadRef.current?.();
          window.dispatchEvent(new Event('unread_count_updated'));
        })}>Delete selected ({selectedCount})</button>
    </div>
    <div className="lcs-table-wrap events-results-scroll" tabIndex={0} role="region" aria-label="Events and model results">
      <table className="lcs-table events-results-table">
        <thead>
          <tr>
            {renderSortableTh('start_time', 'Image / time')}
            {renderSortableTh('camera_id', 'Camera')}
            {renderSortableTh('class_name', 'Person / object')}
            {renderSortableTh('identity_status', 'Identity / Known Face')}
            <th className="events-mobile-models" scope="col">Results</th>
            {ids.map(id => renderSortableTh("model_" + id, modelName(id), { whiteSpace: "normal" }))}
            {renderSortableTh('acknowledged', 'Review & Action', { textAlign: 'right' })}
          </tr>
        </thead>
        <tbody>
          {displayEvents.map(e => (
            <tr key={e.event_id}>
              <td>
                <input type="checkbox" aria-label={`Select event ${e.event_id}`} checked={selection.selected.includes(e.event_id)}
                  disabled={selection.deleting} onChange={event => selection.toggle([e.event_id], event.target.checked)} />
                <button
                  className="lcs-thumbnail-minimized"
                  onClick={() => setSelected(e.event_id)}
                  title="Click thumbnail to expand full screen"
                >
                  {e.snapshot_path ? (
                    <>
                      <img
                        src={getSnapshotUrl(e.snapshot_path)}
                        alt="Event thumbnail"
                        loading="lazy"
                        onError={(err) => {
                          if (!err.currentTarget.dataset.retried) {
                            err.currentTarget.dataset.retried = "true";
                            err.currentTarget.src = `/api/v1/snapshots/${e.snapshot_path}`;
                          }
                        }}
                      />
                      <div className="lcs-zoom-hint">🔍</div>
                    </>
                  ) : (
                    <span style={{ fontSize: '10px', color: 'var(--text-muted)' }}>No img</span>
                  )}
                </button>
                <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: 4, whiteSpace: 'nowrap' }} title={new Date(e.start_time * 1000).toLocaleString()}>
                  {new Date(e.start_time * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
                </div>
              </td>
              <td style={{ fontWeight: 600, color: 'var(--accent-cyan)' }}>{e.camera_id}</td>
              <td>
                {(() => {
                  const isBiometric = e.identity_status === 'known' && e.identity_method !== 'body' && e.person_name;

                  if (isBiometric) {
                    return (
                      <div>
                        <div style={{ fontWeight: 700, color: 'var(--accent-green)', display: 'flex', alignItems: 'center', gap: 4 }}>
                          <span>✓ {e.person_name}</span>
                        </div>
                        <div style={{ fontSize: '10px', color: 'var(--text-muted)' }}>Biometric Face Verified</div>
                      </div>
                    );
                  }
                  return (
                    <div>
                      <div style={{ fontWeight: 600, color: 'var(--text-primary)' }}>{e.object_type === 'door'
                        ? (e.class_name || '').replaceAll('_', ' ').replace(/^./, value => value.toUpperCase())
                        : e.class_name}</div>
                      {e.identity_status === 'unknown' && (
                        <div style={{ fontSize: '10px', color: 'var(--text-muted)' }}>Unknown Face</div>
                      )}
                    </div>
                  );
                })()}
                <div style={{ fontSize: '11px', color: 'var(--accent-cyan)', fontWeight: 700, marginTop: 2 }}>
                  {Math.round((e.confidence || 0) * 100)}%
                </div>
                <div className="event-row-badges">
                  {((e.person_count != null && e.person_count > 0) || e.attributes?.person_count != null || e.class_name === 'crowd') && (() => {
                    const cnt = e.person_count ?? e.attributes?.person_count ?? 1;
                    const isCrowd = cnt > 6 || e.class_name === 'crowd' || e.attributes?.crowd_alert;
                    return (
                      <span
                        className={`chip ${isCrowd ? 'chip--red' : 'chip--blue'}`}
                        style={{ fontSize: '10px', padding: '1px 6px', fontWeight: isCrowd ? 700 : 500 }}
                        title={isCrowd ? `Crowd Alert: ${cnt} persons detected` : `Total persons: ${cnt}`}
                      >
                        {isCrowd ? `🚨 Crowd: ${cnt}` : `👥 Total: ${cnt}`}
                      </span>
                    );
                  })()}
                  {e.severity && (() => {
                    const sev = String(e.severity).toLowerCase();
                    const badgeMap = {
                      critical: { cls: 'chip--red', icon: '🚨', label: 'CRITICAL' },
                      high: { cls: 'chip--yellow', icon: '⚠️', label: 'HIGH' },
                      medium: { cls: 'chip--blue', icon: '🔔', label: 'MEDIUM' },
                      low: { cls: 'chip--cyan', icon: 'ℹ️', label: 'LOW' },
                      info: { cls: 'chip--gray', icon: 'ℹ️', label: 'INFO' },
                    };
                    const item = badgeMap[sev] || badgeMap.medium;
                    return (
                      <span className={`chip ${item.cls}`} style={{ fontSize: '10px', padding: '1px 6px', fontWeight: 700 }} title={`Severity: ${sev.toUpperCase()}`}>
                        {item.icon} {item.label}
                      </span>
                    );
                  })()}
                  {e.is_loitering && (
                    <span className="chip chip--yellow" style={{ fontSize: '10px', padding: '1px 6px', fontWeight: 700 }} title="Loitering dwell time violation">
                      ⏳ LOITERING
                    </span>
                  )}
                  {e.resolution_status && e.resolution_status !== 'unreviewed' && (() => {
                    const resMap = {
                      resolved_true_positive: { cls: 'chip--green', icon: '✓', label: 'True Incident' },
                      resolved_false_positive: { cls: 'chip--gray', icon: '✗', label: 'False Alarm' },
                      under_review: { cls: 'chip--yellow', icon: '🔍', label: 'Under Review' },
                    };
                    const item = resMap[e.resolution_status] || { cls: 'chip--gray', icon: '•', label: e.resolution_status };
                    return (
                      <span className={`chip ${item.cls}`} style={{ fontSize: '10px', padding: '1px 6px', fontWeight: 600 }} title={`SOC Resolution: ${item.label}`}>
                        {item.icon} {item.label}
                      </span>
                    );
                  })()}
                  {(e.motion_type === 'running' || (e.speed_pixels_per_sec && e.speed_pixels_per_sec >= 200)) && (
                    <span className="chip chip--red" style={{ fontSize: '10px', padding: '1px 6px', fontWeight: 700 }} title={`Speed: ${Math.round(e.speed_pixels_per_sec || 0)} px/s`}>
                      🏃 RUNNING ({Math.round(e.speed_pixels_per_sec || 0)} px/s)
                    </span>
                  )}
                  {e.attributes?.gender && (
                    <span
                      className={e.attributes.gender.toLowerCase() === 'female' ? "chip chip--purple" : "chip chip--blue"}
                      style={{ fontSize: '10px', padding: '1px 6px', fontWeight: 600 }}
                      title={`Gender: ${e.attributes.gender}`}
                    >
                      {e.attributes.gender.toLowerCase() === 'female' ? '👩 Female' : '👨 Male'}
                    </span>
                  )}
                  {e.attributes?.has_bag && (() => {
                    const bType = String(e.attributes.bag_type || 'bag').toLowerCase();
                    const icon = bType.includes('suitcase') ? '🧳' : bType.includes('backpack') ? '🎒' : bType.includes('handbag') ? '👜' : '💼';
                    return (
                      <span className="chip chip--cyan" style={{ fontSize: '10px', padding: '1px 6px', fontWeight: 600 }} title={`Carrying: ${bType}`}>
                        {icon} {bType.toUpperCase()}
                      </span>
                    );
                  })()}
                  {(e.attributes?.baggage_transition === 'entered_with_bag_exited_empty' || e.is_bag_dropped) && (
                    <span className="chip chip--red" style={{ fontSize: '10px', padding: '1px 6px', fontWeight: 700 }} title="Entered with bag, exited empty-handed (bag dropped / left behind)">
                      🚨 BAGGAGE DROPPED
                    </span>
                  )}
                  {(e.attributes?.baggage_transition === 'entered_empty_exited_with_bag' || e.is_asset_removal) && (
                    <span className="chip chip--yellow" style={{ fontSize: '10px', padding: '1px 6px', fontWeight: 700 }} title="Entered empty, exited with bag (asset removal / bag picked)">
                      ⚠️ ASSET REMOVAL
                    </span>
                  )}
                  {eventPpeState(e, 'helmet') === true && (
                    <span className="chip chip--green" style={{ fontSize: '10px', padding: '1px 6px' }} title="Safety Helmet: Detected">
                      👷 Helmet
                    </span>
                  )}
                  {eventPpeState(e, 'helmet') === false && (
                    <span className="chip chip--yellow" style={{ fontSize: '10px', padding: '1px 6px', fontWeight: 700 }} title="Safety Helmet: Missing">
                      ⚠️ NO HELMET
                    </span>
                  )}
                  {eventPpeState(e, 'mask') === true && (
                    <span className="chip chip--green" style={{ fontSize: '10px', padding: '1px 6px' }} title="Face Mask: Detected">
                      😷 Mask
                    </span>
                  )}
                  {eventPpeState(e, 'mask') === false && (
                    <span className="chip chip--yellow" style={{ fontSize: '10px', padding: '1px 6px', fontWeight: 700 }} title="Face Mask: Missing">
                      ⚠️ NO MASK
                    </span>
                  )}
                  {e.direction && (
                    <span className="chip chip--gray" style={{ fontSize: '10px', padding: '1px 6px' }} title="Tripwire crossing direction">
                      {String(e.direction).toUpperCase()}
                    </span>
                  )}
                  {e.attributes?.tripwire_alert_muted && (
                    <span
                      className="chip chip--yellow"
                      style={{ fontSize: '10px', padding: '1px 6px' }}
                      title="Crossed against the tripwire alert arrow. Recorded for IN/OUT counting only; no notification was sent."
                    >
                      Counted only
                    </span>
                  )}
                </div>
              </td>
              <td>
                {e.incident?.people?.length ? (
                  <button type="button" className="btn btn-ghost btn-sm" onClick={() => setSelected(e.event_id)}>
                    {e.incident.people.map(person => person.name || "Unknown").join(" · ")}
                  </button>
                ) : e.identity_status === 'known' || e.identity_status === 'appearance' || e.person_name ? (
                  <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <img
                      src={getMediaUrl(e.photo_url || (e.subject_id ? `/api/v1/persons/${e.subject_id}/photo` : (e.snapshot_path ? `/api/v1/snapshots/${e.snapshot_path}` : '')))}
                      alt={e.person_name || 'face'}
                      style={{
                        width: 24,
                        height: 24,
                        borderRadius: '50%',
                        objectFit: 'cover',
                        border: '2px solid var(--accent-green)',
                        boxShadow: '0 0 6px rgba(16, 185, 129, 0.35)',
                        cursor: 'pointer',
                        flexShrink: 0
                      }}
                      onClick={(evt) => {
                        evt.stopPropagation();
                        setSelected(e.event_id);
                      }}
                      title={`${e.identity_status === 'appearance' ? 'Body appearance match' : 'Verified known person'}: ${e.person_name || 'Enrolled'}`}
                      onError={(err) => { err.currentTarget.style.display = 'none'; }}
                    />
                    <div>
                      <span className={`chip chip--${e.identity_status === 'appearance' ? 'blue' : 'green'}`} style={{ fontSize: '11px', padding: '2px 7px', fontWeight: 700 }}>
                        ✓ {e.person_name || 'Known'}
                      </span>
                      {e.identity_confidence != null && (
                        <div style={{ fontSize: '10px', color: e.identity_status === 'appearance' ? 'var(--accent-cyan)' : 'var(--accent-green)', fontWeight: 600, marginTop: 2 }}>
                          {Math.round(e.identity_confidence * 100)}% {e.identity_status === 'appearance' ? 'body match' : 'match'}
                        </div>
                      )}
                    </div>
                  </div>
                ) : (
                  <span className={`chip chip--${e.identity_status === 'unknown' ? 'yellow' : 'gray'}`} style={{ fontSize: '11px', padding: '2px 6px' }}>
                    {e.identity_status === 'unknown' ? '⚠️ Unknown Face' : (e.identity_status || 'Not recorded')}
                  </span>
                )}
              </td>
              <td className="events-mobile-models"><button type="button" className="btn btn-secondary btn-sm" onClick={() => setSelected(e.event_id)}>Models</button></td>
              {ids.map(id => <td className="events-model-cell" key={id}><ModelValues event={e} modelId={id} /></td>)}
              <td>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <button
                    className={`btn btn-sm ${e.acknowledged ? 'btn-ghost' : 'btn-primary'}`}
                    disabled={e.acknowledged}
                    onClick={() => acknowledge(e)}
                    style={{ fontSize: '11px', padding: '3px 8px' }}
                  >
                    {e.acknowledged ? '✓ Reviewed' : 'Acknowledge'}
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={(evtClick) => {
                      evtClick.stopPropagation();
                      handleDeleteEvent(e.event_id);
                    }}
                    title="Delete event and its snapshot image from Pi"
                    style={{
                      fontSize: '12px',
                      padding: '3px 7px',
                      color: 'var(--accent-red)',
                      borderColor: 'rgba(239, 68, 68, 0.4)',
                      background: 'rgba(239, 68, 68, 0.12)',
                      cursor: 'pointer'
                    }}
                  >
                    🗑️
                  </button>
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {loading ? (
        <div style={{ padding: 'var(--space-2xl)', textAlign: 'center', color: 'var(--text-muted)' }}>
          <span className="spinner" style={{ width: 20, height: 20, marginRight: 8, display: 'inline-block', verticalAlign: 'middle' }} />
          Loading events from Pi...
        </div>
      ) : !events.length ? (
        <p style={{ padding: 'var(--space-xl)', textAlign: 'center', color: 'var(--text-muted)' }}>No matching events.</p>
      ) : null}
    </div>

    <div className="lcs-toolbar" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 'var(--space-md)' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-sm)' }}>
        <button
          className="btn btn-sm"
          disabled={page === 0}
          onClick={() => setPage(0)}
          title="Jump to first page"
        >
          « First
        </button>
        <button
          className="btn btn-sm"
          disabled={page === 0}
          onClick={() => setPage(Math.max(0, page - 1))}
          title="Previous page"
        >
          ‹ Prev
        </button>
        <span style={{ fontWeight: 600, fontSize: 'var(--font-sm)', color: 'var(--text-primary)', padding: '0 var(--space-xs)' }}>
          Page {page + 1} of {totalPages} <span style={{ color: 'var(--text-muted)', fontWeight: 400 }}>({(totalEvents || events.length).toLocaleString()} events)</span>
        </span>
        <button
          className="btn btn-sm"
          disabled={page >= totalPages - 1}
          onClick={() => setPage(page + 1)}
          title="Next page"
        >
          Next ›
        </button>
        <button
          className="btn btn-sm"
          disabled={page >= totalPages - 1}
          onClick={() => setPage(totalPages - 1)}
          title="Jump to last page (end of all events)"
        >
          Last »
        </button>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-xs)' }}>
        <span style={{ fontSize: 'var(--font-xs)', color: 'var(--text-muted)' }}>Page size:</span>
        {[50, 100, 250, 500].map(sz => (
          <button
            key={sz}
            className={`btn btn-sm ${limit === sz ? 'btn-primary' : 'btn-ghost'}`}
            style={{ padding: '2px 8px', fontSize: '11px', fontWeight: limit === sz ? 700 : 400 }}
            onClick={() => { setLimit(sz); setPage(0); }}
          >
            {sz}
          </button>
        ))}
      </div>
    </div>

    {selected && (
      <EventViewer
        events={events}
        modelCatalog={models}
        selectedId={selected}
        onSelect={setSelected}
        onClose={() => setSelected(null)}
        onDelete={handleDeleteEvent}
        page={page + 1}
        limit={limit}
        totalPages={totalPages}
        totalItems={totalEvents || events.length}
        onPageChange={(newPage, targetItem = 'first') => {
          if (newPage < 1 || newPage > totalPages) return;
          pendingSelectRef.current = targetItem;
          setPage(newPage - 1);
        }}
      />
    )}
    {snoozeModalOpen && (
      <div
        className="lcs-modal"
        role="dialog"
        aria-modal="true"
        aria-label="Snooze Alert Notifications"
        onClick={(e) => { if (e.target === e.currentTarget) setSnoozeModalOpen(false); }}
      >
        <div className="lcs-viewer" style={{ maxWidth: 480, padding: "var(--space-xl)" }} onClick={e => e.stopPropagation()}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "var(--space-md)" }}>
            <h3 style={{ margin: 0, fontSize: "var(--font-lg)", color: "var(--text-primary)" }}>
              🔕 Silence / Snooze Alert Notifications
            </h3>
            <button
              className="btn btn-ghost btn-sm"
              onClick={() => setSnoozeModalOpen(false)}
              style={{ padding: "2px 8px" }}
            >
              ✕
            </button>
          </div>
          <p style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)", marginBottom: "var(--space-md)", lineHeight: 1.5 }}>
            Temporarily silence outgoing Email, Telegram, Webhook, and Audio alerts during maintenance, deliveries, or gardening. Events are still recorded for forensic review.
          </p>

          <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-md)" }}>
            <div>
              <label style={{ fontSize: "var(--font-xs)", fontWeight: 600, color: "var(--text-secondary)", display: "block", marginBottom: 4 }}>
                Target Camera:
              </label>
              <select
                className="form-select"
                style={{ width: "100%" }}
                value={snoozeCam}
                onChange={e => setSnoozeCam(e.target.value)}
              >
                <option value="">🌐 Entire Facility (All Cameras)</option>
                {cameras.map(c => (
                  <option key={c.id} value={c.id}>{c.name || c.id}</option>
                ))}
              </select>
            </div>

            <div>
              <label style={{ fontSize: "var(--font-xs)", fontWeight: 600, color: "var(--text-secondary)", display: "block", marginBottom: 4 }}>
                Snooze Duration:
              </label>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 6 }}>
                {[15, 30, 60, 120, 240, 480].map(mins => (
                  <button
                    key={mins}
                    type="button"
                    className={`btn btn-sm ${snoozeDuration === mins ? 'btn-primary' : 'btn-ghost'}`}
                    style={{ fontSize: "11px", padding: "6px" }}
                    onClick={() => setSnoozeDuration(mins)}
                  >
                    {mins >= 60 ? `${mins / 60}h` : `${mins}m`}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label style={{ fontSize: "var(--font-xs)", fontWeight: 600, color: "var(--text-secondary)", display: "block", marginBottom: 4 }}>
                Reason for Audit Trail:
              </label>
              <input
                className="form-input"
                style={{ width: "100%" }}
                placeholder="e.g. Scheduled lawn mowing, Delivery loading, Camera cleaning"
                value={snoozeReason}
                onChange={e => setSnoozeReason(e.target.value)}
              />
            </div>

            <div style={{ display: "flex", justifyContent: "flex-end", gap: "var(--space-sm)", marginTop: "var(--space-sm)" }}>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setSnoozeModalOpen(false)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={createSnooze}
                style={{ fontWeight: 700 }}
              >
                Confirm Snooze ({snoozeDuration >= 60 ? `${snoozeDuration / 60}h` : `${snoozeDuration}m`})
              </button>
            </div>
          </div>
        </div>
      </div>
    )}
  </div>;

}
