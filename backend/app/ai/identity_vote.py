"""Temporal voting for face identity.

A single frame in a crowd can score just above the match threshold against the
wrong enrolled person. Requiring repeated consistent hits before promoting a
track keeps one ambiguous frame from mislabelling a visitor, while a strong
match is still accepted immediately so known staff are recognised promptly.
"""

import threading
import time
from typing import Any, Dict, Optional

from app.core.config import settings

_VOTE_WINDOW_SECONDS = 4.0


class IdentityVoteResolver:
    def __init__(self):
        self._lock = threading.Lock()
        self._states: Dict[tuple, Dict[str, Any]] = {}
        self._last_prune = 0.0

    def resolve(self, camera_id: str, object_id: int, match: Optional[Dict[str, Any]],
                now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        if not match:
            return None
        status = match.get('identity_status')
        if status != 'known':
            # Anonymous ids still flow through so events keep a stable subject
            # for photo search; they never promote a verified identity.
            if status == 'unknown':
                self.forget(camera_id, object_id)
                return match
            return None

        current = time.monotonic() if now is None else now
        key = (camera_id, object_id)
        person_id = match.get('subject_id')
        if not person_id:
            return None
        confidence = float(match.get('identity_confidence') or 0.0)
        required = max(1, int(settings.events.identity_confirmation_hits))
        strong = float(settings.events.identity_strong_confidence)

        with self._lock:
            state = self._states.get(key) or {'person_id': None, 'hits': 0, 'last': current}
            if person_id == state['person_id'] and current - state['last'] <= _VOTE_WINDOW_SECONDS:
                state['hits'] += 1
            else:
                state['person_id'] = person_id
                state['hits'] = 1
            state['last'] = current
            self._states[key] = state
            self._prune(current)
            if confidence >= strong or state['hits'] >= required:
                return match
            return None

    def forget(self, camera_id: Optional[str] = None, object_id: Optional[int] = None):
        with self._lock:
            if camera_id is None:
                self._states.clear()
            elif object_id is None:
                self._states = {k: v for k, v in self._states.items() if k[0] != camera_id}
            else:
                self._states.pop((camera_id, object_id), None)

    def _prune(self, current: float):
        if current - self._last_prune < 120:
            return
        self._states = {k: v for k, v in self._states.items()
                        if current - v['last'] < 120}
        self._last_prune = current


identity_vote_resolver = IdentityVoteResolver()
