import { useState } from "react";

export function useEventSelection() {
  const [selected, setSelected] = useState([]);
  const [deleting, setDeleting] = useState(false);

  function toggle(ids, checked) {
    setSelected(previous => checked
      ? [...new Set([...previous, ...ids])]
      : previous.filter(id => !ids.includes(id)));
  }

  async function deleteVisible(ids, onDeleted) {
    const targets = ids.filter(id => selected.includes(id));
    if (!targets.length || !window.confirm(`Delete ${targets.length} selected events and their snapshots and videos?`)) return;
    setDeleting(true);
    try {
      const deleted = [];
      for (const id of targets) {
        try {
          const response = await fetch(`/api/v1/events/${encodeURIComponent(id)}`, { method: "DELETE" });
          if (response.ok || response.status === 404) deleted.push(id);
        } catch {
          // Leave failed items selected for retry.
        }
      }
      toggle(deleted, false);
      onDeleted(deleted);
      if (deleted.length !== targets.length) window.alert(`${targets.length - deleted.length} selected events could not be deleted.`);
    } finally {
      setDeleting(false);
    }
  }

  return { selected, deleting, toggle, deleteVisible };
}
