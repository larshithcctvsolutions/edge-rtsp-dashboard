export function eventTimeFilters(start, end) {
  return Number.isFinite(start) && Number.isFinite(end) ? { from_ts: start, to_ts: end - 0.001 } : {};
}

export function eventModelIds(event) {
  return [event.model_id, ...(event.active_model_ids || []),
    ...Object.keys(event.model_status || {}), ...Object.keys(event.model_results || {})].filter(Boolean);
}

export function eventPpeState(event, id) {
  const status = event.model_status?.[id];
  if (status?.state !== 'ok' || status.source !== 'event_image') return event.attributes?.[id];
  const best = [...modelObservations(event, id)].sort((a, b) => (b.confidence ?? 0) - (a.confidence ?? 0))[0];
  const label = best?.class_name?.toLowerCase().replaceAll(/[-_]/g, ' ');
  if (label === id) return true;
  if (label === `no ${id}`) return false;
  return undefined;
}

export function modelObservations(event, id) {
  const values = event.model_results?.[id];
  if (Array.isArray(values) && values.length) return values;
  const best = event.model_status?.[id]?.best_detection;
  if (best?.class_name) return [best];
  if (event.model_id === id && event.class_name) {
    return [{ class_name: event.class_name, confidence: event.confidence }];
  }
  if (Array.isArray(values)) return values;
  return [];
}