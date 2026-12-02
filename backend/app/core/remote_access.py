"""Tailscale dashboard onboarding with fixed CLI commands and a loopback target."""

import json
import os
import re
import shutil
import subprocess
from urllib.parse import urlsplit


def _run(*args):
    executable = shutil.which("tailscale")
    if executable is None:
        raise FileNotFoundError("Install Tailscale on this Pi first.")
    try:
        return subprocess.run([executable, *args], capture_output=True, text=True, timeout=12, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Tailscale timed out. Refresh its status and try again.") from exc


def _dashboard_port():
    port = int(os.getenv("PORT", "8000"))
    if not 1 <= port <= 65535:
        raise ValueError("The dashboard service port is invalid.")
    return port


def _approval_url(text):
    for url in re.findall(r"https://[^\s<>\"']+", text or ""):
        parsed = urlsplit(url)
        if parsed.hostname in {"login.tailscale.com", "controlplane.tailscale.com"} and parsed.netloc == parsed.hostname:
            return url
    return None


def status():
    result = _run("status", "--json")
    if not result.stdout.strip():
        raise RuntimeError("Tailscale is installed but tailscaled is unavailable.")
    state = json.loads(result.stdout)
    node = (state.get("Self") or {}).get("DNSName", "").rstrip(".")
    public_url = None
    if state.get("BackendState") == "Running" and node.endswith(".ts.net"):
        result = _run("funnel", "status", "--json")
        if result.returncode == 0:
            funnel = json.loads(result.stdout or "{}") or {}
            address = f"{node}:443"
            proxy = funnel.get("Web", {}).get(address, {}).get("Handlers", {}).get("/", {}).get("Proxy")
            if funnel.get("AllowFunnel", {}).get(address) and proxy == f"http://127.0.0.1:{_dashboard_port()}":
                public_url = f"https://{node}/"
    return {"state": state.get("BackendState"), "public_url": public_url,
            "approval_url": _approval_url(state.get("AuthURL"))}


def configure(action):
    if action == "connect":
        current = status()
        if current["state"] == "Running" or current["approval_url"]:
            return current
        result = _run("up", "--timeout=7s")
    elif action == "publish":
        current = status()
        if current["state"] != "Running":
            raise ValueError("Connect this Pi to Tailscale first.")
        if current["public_url"]:
            return current
        result = _run("funnel", "--bg", "--yes", f"http://127.0.0.1:{_dashboard_port()}")
    else:
        raise ValueError("Unknown remote access action.")
    approval = _approval_url(result.stdout + "\n" + result.stderr)
    if result.returncode and not approval:
        raise RuntimeError("Tailscale rejected the action. Check the service account's operator access and tailnet policy.")
    result = status()
    if approval:
        result["approval_url"] = approval
    return result
