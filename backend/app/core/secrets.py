"""Transparent encryption helpers for third-party credentials stored in config YAML."""

import base64
import copy
import hashlib
import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

ENCRYPTED_PREFIX = "enc:v1:"

_NOTIF_SECRET_FIELDS = (
    ("email", "password"),
    ("telegram", "bot_token"),
    ("mqtt", "password"),
    ("webhook", "auth_header"),
)


def _derive_fernet():
    """Return a Fernet cipher derived from CONFIG_ENCRYPTION_KEY or JWT_SECRET, or None."""
    secret = (os.getenv("CONFIG_ENCRYPTION_KEY") or os.getenv("JWT_SECRET") or "").strip()
    if len(secret) < 16:
        return None
    try:
        from cryptography.fernet import Fernet
    except ImportError:
        return None
    digest = hashlib.sha256(b"scanalitix-config-secret-v1:" + secret.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_secret(value: Optional[str]) -> Optional[str]:
    """Encrypt a plaintext secret into an `enc:v1:...` token when a key is available."""
    if not value or not isinstance(value, str):
        return value
    if value.startswith(ENCRYPTED_PREFIX):
        return value
    fernet = _derive_fernet()
    if fernet is None:
        return value
    token = fernet.encrypt(value.encode("utf-8")).decode("ascii")
    return f"{ENCRYPTED_PREFIX}{token}"


def decrypt_secret(value: Optional[str]) -> Optional[str]:
    """Decrypt an `enc:v1:...` token back to plaintext; legacy plaintext passes through."""
    if not value or not isinstance(value, str):
        return value
    if not value.startswith(ENCRYPTED_PREFIX):
        return value
    fernet = _derive_fernet()
    if fernet is None:
        logger.warning("Encrypted config secret encountered without CONFIG_ENCRYPTION_KEY or JWT_SECRET set.")
        return ""
    try:
        raw = fernet.decrypt(value[len(ENCRYPTED_PREFIX):].encode("ascii"))
        return raw.decode("utf-8")
    except Exception as exc:
        logger.warning("Could not decrypt config secret (key mismatch or corrupt value): %s", exc)
        return ""


def _transform_config_secrets(cfg: dict, transform) -> dict:
    out = copy.deepcopy(cfg) if isinstance(cfg, dict) else {}
    cams = out.get("cameras")
    if isinstance(cams, list):
        for cam in cams:
            if not isinstance(cam, dict):
                continue
            if cam.get("rtsp_url"):
                cam["rtsp_url"] = transform(cam["rtsp_url"])
            if cam.get("substream_url"):
                cam["substream_url"] = transform(cam["substream_url"])
    notif = out.get("notifications")
    if isinstance(notif, dict):
        for section, key in _NOTIF_SECRET_FIELDS:
            sec = notif.get(section)
            if isinstance(sec, dict) and sec.get(key):
                sec[key] = transform(sec[key])
    return out


def protect_config_secrets(cfg: dict) -> dict:
    """Return a deep copy of `cfg` with camera URLs and notification credentials encrypted."""
    return _transform_config_secrets(cfg, encrypt_secret)


def reveal_config_secrets(cfg: dict) -> dict:
    """Return a deep copy of `cfg` with any `enc:v1:` secrets decrypted for runtime use."""
    return _transform_config_secrets(cfg, decrypt_secret)
