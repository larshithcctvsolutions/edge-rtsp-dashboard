#!/usr/bin/env python3
"""
Deploy the current origin/main to a Raspberry Pi edge device safely.

Usage:
    PI_PASSWORD=... python scripts/deploy_to_pi.py 192.168.1.11 pi

Auth:
    Uses SSH keys/agent when available. Otherwise set PI_PASSWORD or enter the
    password at the prompt. The password is never written to disk or logs.

What it does:
    1. Aborts if the Pi checkout has uncommitted tracked changes.
    2. Fast-forwards the checkout to origin/main (config/local.yaml is untouched).
    3. Backs up config, .env, the SQLite database (online backup), and unit file.
    4. Installs changed Python dependencies and refreshes the hardened unit.
    5. Restarts the service and waits for /readyz before reporting success.
"""

import argparse
import getpass
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from dataclasses import dataclass

try:
    import paramiko
except ImportError:
    paramiko = None

DEFAULT_IPS = ["192.168.1.11", "192.168.1.8", "100.123.199.3", "192.168.1.241"]
DEFAULT_USER = "pi"
DEFAULT_DIR = "/home/pi/edge-rtsp-ai"
SERVICE_NAME = "edge-rtsp-ai.service"
DEPLOY_TIMEOUT = 180


def is_ssh_open(ip: str, port: int = 22, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def find_target_ip(preferred_ip: str | None, port: int) -> str | None:
    if preferred_ip:
        if is_ssh_open(preferred_ip, port):
            return preferred_ip
        print(f"[x] {preferred_ip}:{port} is not reachable; refusing to deploy to a different device.")
        return None
    for ip in DEFAULT_IPS:
        print(f"[*] Checking {ip}:{port} ...")
        if is_ssh_open(ip, port):
            return ip
    return None


@dataclass
class Result:
    rc: int
    out: str
    err: str

    @property
    def ok(self) -> bool:
        return self.rc == 0

    @property
    def text(self) -> str:
        return (self.out + ("\n" + self.err if self.err.strip() else "")).strip()


class Remote:
    def __init__(self, host: str, user: str, port: int):
        if paramiko is None:
            raise SystemExit("paramiko is required: pip install paramiko")
        self.host = host
        self.user = user
        self.password = os.getenv("PI_PASSWORD") or None
        self.client = paramiko.SSHClient()
        self.client.load_system_host_keys()
        self.client.set_missing_host_key_policy(paramiko.WarningPolicy())
        self._connect(port)

    def _connect(self, port: int):
        common = dict(hostname=self.host, port=port, username=self.user,
                      timeout=12, banner_timeout=15, auth_timeout=15)
        if self.password:
            self.client.connect(password=self.password, look_for_keys=False,
                                allow_agent=False, **common)
            return
        try:
            self.client.connect(look_for_keys=True, allow_agent=True, **common)
        except paramiko.AuthenticationException:
            self.password = getpass.getpass(f"SSH password for {self.user}@{self.host}: ")
            self.client.connect(password=self.password, look_for_keys=False,
                                allow_agent=False, **common)

    def _exec(self, command: str, timeout: int = 300, stdin_data: str | None = None) -> Result:
        try:
            stdin, stdout, stderr = self.client.exec_command(command, timeout=timeout)
            if stdin_data is not None:
                stdin.write(stdin_data)
                stdin.flush()
            stdin.close()
            out = stdout.read().decode("utf-8", "replace")
            err = stderr.read().decode("utf-8", "replace")
            return Result(stdout.channel.recv_exit_status(), out, err)
        except Exception as exc:
            return Result(-1, "", f"{type(exc).__name__}: {exc}")

    def run(self, command: str, timeout: int = 300) -> Result:
        return self._exec(f"bash -lc {shlex.quote(command)}", timeout=timeout)

    def run_sudo(self, command: str, timeout: int = 300) -> Result:
        if self.password:
            return self._exec(
                f"sudo -S -p '' bash -lc {shlex.quote(command)}",
                timeout=timeout,
                stdin_data=self.password + "\n",
            )
        return self._exec(f"sudo -n bash -lc {shlex.quote(command)}", timeout=timeout)

    def close(self):
        self.client.close()


def fail(message: str, result: Result | None = None) -> int:
    print(f"[x] {message}")
    if result and result.text:
        print(result.text[-4000:])
    return 1


def local_git_warning() -> None:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        head = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        ahead = subprocess.run(["git", "-C", repo, "log", "origin/main..HEAD", "--oneline"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return
    if dirty or ahead:
        print("[!] Local repo has uncommitted or unpushed changes; the Pi deploys origin/main only.")
        print(f"    Local HEAD: {head or 'unknown'}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Safely deploy origin/main to an edge Pi.")
    parser.add_argument("ip", nargs="?", help="Pi address (defaults to scanning known IPs)")
    parser.add_argument("user", nargs="?", default=os.getenv("PI_USER", DEFAULT_USER))
    parser.add_argument("--dir", default=os.getenv("PI_DIR", DEFAULT_DIR), help="Remote checkout path")
    parser.add_argument("--port", type=int, default=int(os.getenv("PI_SSH_PORT", "22")))
    parser.add_argument("--rollback-on-failure", action="store_true",
                        help="Reset tracked files to the previous commit if readiness fails")
    parser.add_argument("--skip-service-install", action="store_true",
                        help="Only pull and restart; do not refresh the systemd unit")
    parser.add_argument("--full-lfs", action="store_true",
                        help="Fetch every Git LFS artifact instead of skipping desktop/training assets")
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_.:@-]{1,253}", args.user):
        print("[x] Invalid SSH user.")
        return 1
    remote_dir = args.dir.rstrip("/")
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", remote_dir):
        print("[x] Invalid remote directory.")
        return 1

    local_git_warning()
    ip = find_target_ip(args.ip, args.port)
    if not ip:
        print("[x] No reachable Pi found. Pass its address: python scripts/deploy_to_pi.py <IP> <USER>")
        return 1

    remote = Remote(ip, args.user, args.port)
    q_dir = shlex.quote(remote_dir)
    q_service = shlex.quote(SERVICE_NAME)
    venv_py = f"{remote_dir}/backend/.venv/bin/python"

    try:
        print(f"\n[0/6] Preflight {args.user}@{ip}:{remote_dir}")

        branch = remote.run(f"git -C {q_dir} symbolic-ref --short HEAD")
        if not branch.ok or branch.out.strip() not in ("main", "master"):
            return fail("Remote checkout is not on the main branch.", branch)
        if branch.out.strip() != "main":
            return fail(f"Remote checkout is on '{branch.out.strip()}'; expected main.")

        dirty = remote.run(f"git -C {q_dir} status --porcelain --untracked-files=no")
        if not dirty.ok:
            return fail("Cannot inspect the remote checkout (is the path a git clone?).", dirty)
        if dirty.out.strip():
            return fail("Remote checkout has uncommitted tracked changes; resolve them on the Pi first.", dirty)

        old_commit = remote.run(f"git -C {q_dir} rev-parse HEAD").out.strip()
        if not re.fullmatch(r"[0-9a-f]{40}", old_commit):
            return fail("Could not read the current Pi commit.")
        print(f"[+] Current Pi commit: {old_commit[:10]}")

        if not remote.run(f"test -x {shlex.quote(venv_py)}").ok:
            return fail("Remote virtualenv is missing. Run scripts/setup_linux.sh on the Pi first.")

        print(f"\n[1/6] Fetching and fast-forwarding origin/main")
        fetch = remote.run(f"git -C {q_dir} fetch --prune origin main", timeout=180)
        if not fetch.ok:
            return fail("git fetch failed.", fetch)
        merge = remote.run(f"GIT_LFS_SKIP_SMUDGE=1 git -C {q_dir} merge --ff-only origin/main", timeout=180)
        if not merge.ok:
            return fail("Fast-forward merge failed (the Pi may be offline or have diverged).", merge)
        new_commit = remote.run(f"git -C {q_dir} rev-parse HEAD").out.strip()
        print(f"[+] Pi now at {new_commit[:10]}")
        if old_commit == new_commit:
            print("[*] Already up to date; the service will still be refreshed and verified.")

        if remote.run(f"command -v git-lfs >/dev/null 2>&1").ok:
            if not args.full_lfs:
                excludes = "deploy/driver-bundles/**,**/*.engine,models/Fire-Smoke/exp155/**"
                remote.run(f"git -C {q_dir} config lfs.fetchexclude {shlex.quote(excludes)}")
            else:
                remote.run(f"git -C {q_dir} config --unset-all lfs.fetchexclude || true")
            lfs = remote.run(f"git -C {q_dir} lfs pull", timeout=600)
            if not lfs.ok:
                print(f"[!] git lfs pull failed; model weights may be placeholders.")
                print(lfs.text[-1000:])
            elif not args.full_lfs:
                remote.run(f"git -C {q_dir} lfs prune", timeout=120)

        print("\n[2/6] Backing up config, secrets, database, and unit file")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup_dir = f"{remote_dir}/data/deploy-backups/{stamp}"
        backup_cmd = (
            f"set -e; mkdir -p {shlex.quote(backup_dir)}; chmod 700 {shlex.quote(backup_dir)}; "
            f"cp -a {q_dir}/config/local.yaml {shlex.quote(backup_dir)}/ 2>/dev/null || true; "
            f"cp -a {q_dir}/.env {shlex.quote(backup_dir)}/ 2>/dev/null && chmod 600 {shlex.quote(backup_dir)}/.env || true; "
            f"cp -a /etc/systemd/system/{SERVICE_NAME} {shlex.quote(backup_dir)}/ 2>/dev/null || true"
        )
        backup = remote.run(backup_cmd)
        if not backup.ok:
            return fail("Backup step failed; refusing to continue.", backup)

        db_path = f"{remote_dir}/data/database/edge_rtsp.db"
        if remote.run(f"test -f {shlex.quote(db_path)}").ok:
            db_backup = remote.run(
                f"{shlex.quote(venv_py)} -c "
                + shlex.quote("import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); "
                              "d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()")
                + f" {shlex.quote(db_path)} {shlex.quote(backup_dir + '/edge_rtsp.db')}",
                timeout=180,
            )
            if db_backup.ok:
                print(f"[+] Database backup: {backup_dir}/edge_rtsp.db")
            else:
                print(f"[!] Database backup skipped: {db_backup.text[:300]}")
        prune = remote.run(
            f"ls -1dt {q_dir}/data/deploy-backups/* 2>/dev/null | tail -n +6 | xargs -r rm -rf"
        )
        if not prune.ok:
            print("[!] Could not prune old backups (non-fatal).")
        print(f"[+] Backup directory: {backup_dir}")

        print("\n[3/6] Installing changed Python dependencies")
        req_changed = remote.run(
            f"git -C {q_dir} diff --name-only {old_commit} {new_commit} -- requirements.txt requirements-pi.txt"
        )
        if req_changed.ok and req_changed.out.strip():
            req_file = f"{q_dir}/requirements-pi.txt"
            if not remote.run(f"test -f {shlex.quote(req_file)}").ok:
                req_file = f"{q_dir}/requirements.txt"
            install = remote.run(
                f"{shlex.quote(venv_py)} -m pip install --disable-pip-version-check -r {shlex.quote(req_file)}",
                timeout=900,
            )
            if not install.ok:
                return fail("Dependency installation failed.", install)
            print("[+] Requirements updated.")
        else:
            print("[*] Requirements unchanged; skipping pip.")

        print("\n[4/6] Reading service configuration")
        env_port = remote.run(
            f"grep -E '^PORT=' {q_dir}/.env | tail -1 | cut -d= -f2-"
        ).out.strip()
        app_port = env_port if re.fullmatch(r"[0-9]{1,5}", env_port or "") else "8000"
        service_user = remote.run(
            f"systemctl show -p User --value {q_service} 2>/dev/null"
        ).out.strip()
        if not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", service_user or ""):
            service_user = args.user
        print(f"[+] Port {app_port}, service user {service_user}")

        sudo_ok = remote.run("sudo -n true").ok or bool(remote.password)
        if not sudo_ok:
            return fail("Passwordless sudo is unavailable and no sudo password was provided; cannot restart the service.")

        print(f"\n[5/6] Refreshing systemd unit and restarting {SERVICE_NAME}")
        if not args.skip_service_install:
            install_cmd = (
                f"SERVICE_USER={shlex.quote(service_user)} PORT={app_port} "
                f"bash {q_dir}/scripts/install_service.sh"
            )
            installed = remote.run_sudo(install_cmd, timeout=300)
            if not installed.ok:
                print(installed.text[-3000:])
                return fail("Service installation failed.", None)
            print(installed.text.strip()[-2000:])
        else:
            restarted = remote.run_sudo(f"systemctl restart {q_service}", timeout=120)
            if not restarted.ok:
                return fail("Service restart failed.", restarted)

        print(f"\n[6/6] Waiting for readiness on http://127.0.0.1:{app_port}/readyz")
        ready_cmd = (
            f"{shlex.quote(venv_py)} -c "
            + shlex.quote("import sys,urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)")
            + f" {shlex.quote(f'http://127.0.0.1:{app_port}/readyz')}"
        )
        deadline = time.time() + DEPLOY_TIMEOUT
        ready = False
        while time.time() < deadline:
            active = remote.run(f"systemctl is-active --quiet {q_service}").ok
            health = remote.run(ready_cmd, timeout=20).ok
            if active and health:
                ready = True
                break
            time.sleep(3)

        if ready:
            print(f"[+] Deployment verified: {old_commit[:10]} -> {new_commit[:10]}, service active, /readyz OK.")
            return 0

        print("[x] Service did not become ready within the timeout.")
        logs = remote.run_sudo(f"journalctl -u {q_service} -n 80 --no-pager", timeout=30)
        print(logs.text[-6000:])

        if args.rollback_on_failure and old_commit != new_commit:
            print(f"[!] Rolling back tracked files to {old_commit[:10]} ...")
            rolled = remote.run(f"git -C {q_dir} reset --hard {old_commit}")
            if rolled.ok:
                remote.run(
                    f"{shlex.quote(venv_py)} -m pip install --disable-pip-version-check "
                    f"-r {q_dir}/backend/requirements.txt",
                    timeout=900,
                )
                remote.run_sudo(f"systemctl restart {q_service}", timeout=120)
                print("[!] Rollback applied; config, data, and backups were not modified.")
        else:
            print(f"[i] Manual rollback: git -C {remote_dir} reset --hard {old_commit} && sudo systemctl restart {SERVICE_NAME}")
            print(f"[i] Backups: {backup_dir}")
        return 1
    finally:
        remote.close()


if __name__ == "__main__":
    sys.exit(main())
