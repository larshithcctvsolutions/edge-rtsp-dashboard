"""Durable incident membership for person sightings."""

import json

from sqlalchemy import func, or_

from app.storage.database import EventDB, FaceVectorDB, IncidentSightingDB

WINDOW_SECONDS = 15 * 60
CO_PRESENT_SECONDS = 2.0
STRONG_ANONYMOUS_SCORE = 0.60


def _identity_key(db, event):
    if not event.subject_id:
        return None
    if event.identity_status == "known" and event.identity_method != "body":
        return f"known:{event.subject_id}"
    if event.identity_status == "unknown" and event.identity_method == "face":
        attributes = json.loads(event.attributes or "{}") or {}
        if (event.identity_confidence or 0) >= STRONG_ANONYMOUS_SCORE or (
            attributes.get("anonymous_seed_subject") == event.subject_id
        ):
            return f"anonymous:{event.subject_id}"
        if event.identity_confidence is None and db.query(FaceVectorDB.id).filter_by(
            person_id=event.subject_id, event_id=event.event_id
        ).first():
            return f"anonymous:{event.subject_id}"
    return None


def link_person_incident(db, event):
    """Associate a sighting inside the event writer's existing transaction."""
    if event is None or event.object_type != "person" or event.start_time is None:
        return
    if event.status not in {"CONFIRMED", "ACTIVE", "COMPLETED"}:
        return
    sighting = db.get(IncidentSightingDB, event.event_id)
    key = _identity_key(db, event)
    start = event.start_time
    attributes = json.loads(event.attributes or "{}") or {}
    root_id = attributes.get("same_camera_continuation") or attributes.get("related_event_id")
    root = db.get(EventDB, root_id) if root_id and root_id != event.event_id else None
    continuation = None
    if (root and root.object_type == "person" and root.camera_id == event.camera_id
            and root.start_time is not None and 0 <= start - root.start_time < WINDOW_SECONDS):
        root_member = db.get(IncidentSightingDB, root_id)
        if (root_member and root_member.person_window_start is not None
                and start - root_member.person_window_start >= WINDOW_SECONDS):
            root_member = None
        root_key = root_member.person_key if root_member else None
        if root_member and not (key and root_key and key.startswith("known:")
                                and root_key.startswith("known:") and key != root_key):
            continuation = root_member
            if not key and (not root_key or root_key.startswith("camera:")):
                key = root_key or f"camera:{root_id}"
                root_member.person_key = key
                root_member.person_window_start = root.start_time
    if not key and sighting and (sighting.person_key or "").startswith("camera:"):
        key = sighting.person_key
    prior_start = sighting.person_window_start if sighting and sighting.person_key == key else None
    peers = db.query(IncidentSightingDB).join(EventDB).filter(EventDB.event_id != event.event_id)
    same_person = []
    if key:
        identity_peers = peers.filter(IncidentSightingDB.person_key == key)
        same_person = identity_peers.filter(
            IncidentSightingDB.person_window_start > start - WINDOW_SECONDS,
            IncidentSightingDB.person_window_start <= start,
        ).all()
        anchor = min(
            [member.person_window_start for member in same_person]
            + [prior_start if prior_start is not None else start]
        )
        # Snapshot analysis can resolve an earlier sighting after a later one.
        # Re-anchor a later window only if all its sightings still fit.
        later_windows = identity_peers.filter(
            IncidentSightingDB.person_window_start > anchor,
        ).group_by(IncidentSightingDB.person_window_start).having(
            func.max(EventDB.start_time) < anchor + WINDOW_SECONDS,
        ).with_entities(IncidentSightingDB.person_window_start)
        later_members = identity_peers.filter(
            IncidentSightingDB.person_window_start.in_(later_windows),
        ).all()
        for member in later_members:
            member.person_window_start = anchor
        same_person.extend(later_members)
    end = max(start, event.end_time or start)
    peer_end = func.coalesce(EventDB.end_time, EventDB.start_time)
    scene = peers.filter(
        EventDB.camera_id == event.camera_id,
        IncidentSightingDB.incident_start > start - WINDOW_SECONDS,
        IncidentSightingDB.incident_start < start + WINDOW_SECONDS,
        EventDB.start_time < start + WINDOW_SECONDS,
    )
    overlap = (EventDB.start_time <= end) & (peer_end >= start)
    if (event.person_count or 0) > 1:
        scene = scene.filter(or_(
            overlap,
            (EventDB.person_count > 1)
            & (EventDB.start_time <= end + CO_PRESENT_SECONDS)
            & (peer_end >= start - CO_PRESENT_SECONDS),
        ))
    else:
        scene = scene.filter(EventDB.person_count > 1, overlap)
    if key:
        expired_incidents = db.query(IncidentSightingDB.incident_id).filter(
            IncidentSightingDB.person_key == key,
            IncidentSightingDB.person_window_start <= start - WINDOW_SECONDS,
        )
        scene = scene.filter(IncidentSightingDB.incident_id.not_in(expired_incidents))
    in_scene = scene.all()

    candidates = same_person + in_scene
    if continuation is not None:
        candidates.append(continuation)
    if sighting:
        candidates.append(sighting)
    incident_start, incident_id = min(
        [(m.incident_start, m.incident_id) for m in candidates] + [(start, event.event_id)]
    )
    others = {m.incident_id for m in candidates} - {incident_id}
    if others:
        db.query(IncidentSightingDB).filter(IncidentSightingDB.incident_id.in_(others)).update(
            {"incident_id": incident_id, "incident_start": incident_start}, synchronize_session="fetch")

    if sighting is None:
        sighting = IncidentSightingDB(event_id=event.event_id)
        db.add(sighting)
    sighting.incident_id = incident_id
    sighting.incident_start = incident_start
    sighting.person_key = key
    sighting.person_window_start = min(
        [m.person_window_start for m in same_person] + [prior_start if prior_start is not None else start]
    )
