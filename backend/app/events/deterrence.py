"""
Edge Deterrence Engine.

Triggers real-time deterrence interventions for high-severity security incidents:
1. Local Audio Talk-Down / Deterrence Siren chime (via sound playback command).
2. Edge Relay / GPIO / Webhook trigger to activate external strobes or sirens.
3. Thread-safe, per-camera cooldown protection to avoid audio stutter and siren spam.
"""

import os
import time
import shutil
import logging
import threading
import subprocess
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class EdgeDeterrenceEngine:
    def __init__(self, cooldown_seconds: float = 30.0):
        self.cooldown_seconds = cooldown_seconds
        self._last_triggered: Dict[str, float] = {}
        self._lock = threading.Lock()

    def evaluate_and_trigger(self, event: Dict[str, Any], camera_name: Optional[str] = None) -> bool:
        """
        Check if an event warrants an automated deterrence intervention and trigger it if not in cooldown.
        Triggers on:
        - Severity CRITICAL (Weapon, CameraTamper, Fire, FallDown)
        - High priority loitering violations
        - Fast motion / running in restricted zones
        - Explicit trigger_deterrence flag
        """
        severity = str(event.get("severity") or "").lower()
        is_loitering = bool(event.get("is_loitering"))
        cls_name = str(event.get("class_name") or "").lower()
        cam_id = str(event.get("camera_id") or "global")
        motion_type = str(event.get("motion_type") or "").lower()

        from app.core.config import settings
        is_life_safety = (
            severity == "critical"
            or cls_name in {"weapon", "knife", "gun", "fire", "falldown", "cameratemper"}
        )
        sec_mode = str(getattr(settings, "security_mode", "away") or "away").lower()
        if sec_mode == "home" and not is_life_safety:
            return False

        should_trigger = (
            severity == "critical" or
            (severity == "high" and (is_loitering or motion_type == "running" or cls_name in ("smoke", "crowd", "asset_removal", "bag_dropped"))) or
            event.get("trigger_deterrence") is True
        )
        if not should_trigger:
            return False

        now = time.time()
        with self._lock:
            last_t = self._last_triggered.get(cam_id, 0.0)
            if now - last_t < self.cooldown_seconds:
                return False
            self._last_triggered[cam_id] = now

        threading.Thread(
            target=self._execute_deterrence,
            args=(event, cam_id, camera_name),
            daemon=True,
            name=f"Deterrence-{cam_id}"
        ).start()
        return True

    def _execute_deterrence(self, event: Dict[str, Any], cam_id: str, camera_name: Optional[str]):
        """Execute physical audio or IoT deterrence action in a safe background thread."""
        try:
            event_id = event.get("event_id", "unknown")
            sev = event.get("severity", "critical")
            logger.info("[Deterrence] Activated %s deterrence for event %s on camera %s (%s)",
                        sev, event_id, cam_id, camera_name)

            # 1. Edge Audio Playback: if a sound player (aplay, paplay, ffplay) is installed on the host
            # we can play the warning siren / chime. On headless Pi or test environments, fail softly.
            for player in ("paplay", "aplay", "pw-play"):
                player_path = shutil.which(player)
                if player_path:
                    # Look for bundled alert tone if exists
                    tone_path = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "deterrence_siren.wav")
                    if os.path.isfile(tone_path):
                        subprocess.run([player_path, tone_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4)
                    break

            # 2. HTTP/Webhook Relay trigger if configured in environment
            relay_url = os.getenv("DETERRENCE_RELAY_URL")
            if relay_url:
                import requests
                requests.post(relay_url, json={
                    "action": "trigger_siren",
                    "camera_id": cam_id,
                    "event_id": event_id,
                    "severity": sev,
                    "timestamp": time.time()
                }, timeout=3.0)

        except Exception as exc:
            logger.debug("[Deterrence] Execution caught exception (handled gracefully): %s", exc)

    def reset(self, camera_id: Optional[str] = None):
        with self._lock:
            if camera_id:
                self._last_triggered.pop(camera_id, None)
            else:
                self._last_triggered.clear()


edge_deterrence = EdgeDeterrenceEngine()
