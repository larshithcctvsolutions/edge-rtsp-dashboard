# TLS and remote access

The dashboard, snapshots, clips, face photos and login token all travel over
the network. On a flat LAN the service runs over plain HTTP, which is only
acceptable on an isolated switch/VLAN. For any routed, shared or remote
network, terminate TLS in front of the service.

The application already emits HSTS when it sees `X-Forwarded-Proto: https`,
validates `Origin` on mutations, and can mark its session cookie `Secure`.

## Option A — Caddy on the same Raspberry Pi (recommended)

Caddy obtains and renews certificates automatically, proxies WebSockets, and
adds compression and access logs.

1. Install Caddy:

   ```bash
   sudo apt install -y caddy
   ```

2. Copy and edit the sample:

   ```bash
   sudo cp deploy/Caddyfile.sample /etc/caddy/Caddyfile
   sudo nano /etc/caddy/Caddyfile
   ```

   Replace `edge.example.com` with a DNS name that resolves to the Pi and
   `ops@example.com` with the operator address. Ports 80 and 443 must be
   reachable from the clients (and from the internet for Let's Encrypt).

   For a site with no public DNS, use the commented `https://192.168.1.11`
   block with `tls internal` instead.

3. Bind the backend to loopback only and mark the cookie secure. In `.env`:

   ```dotenv
   HOST=127.0.0.1
   COOKIE_SECURE=true
   CORS_ORIGINS=https://edge.example.com
   ```

4. Reinstall the systemd unit so it picks up the bind address, then start
   Caddy:

   ```bash
   SERVICE_USER=pi HOST=127.0.0.1 sudo -E bash scripts/install_service.sh
   sudo systemctl enable --now caddy
   sudo systemctl reload caddy
   ```

5. Open `https://edge.example.com`. If you used `tls internal`, import
   `/var/lib/caddy/.local/share/caddy/pki/authorities/local/root.crt` into the
   operator browser or OS trust store.

6. Block direct access to the plain-HTTP port from other hosts:

   ```bash
   sudo ufw allow 443/tcp
   sudo ufw allow 80/tcp
   sudo ufw deny 8000/tcp
   sudo ufw enable
   ```

   Keep SSH (22) restricted to the management VLAN/VPN.

## Option B — Caddy on another host or an existing reverse proxy

Point the proxy at `http://<pi-address>:8000` and forward:

- `Host`
- `X-Forwarded-Proto: https`
- `X-Forwarded-For`
- WebSocket upgrade headers for `/ws/v1/stream`

Keep `CORS_ORIGINS=https://<dashboard-host>` and `COOKIE_SECURE=true`. If the
proxy is not on the Pi, `HOST=0.0.0.0` is required; restrict port 8000 at the
firewall to the proxy address only.

## Option C — VPN instead of public exposure

For single-operator sites, Tailscale/WireGuard is simpler and safer than
publishing the dashboard. Keep the service bound to the LAN/VPN interface,
set `COOKIE_SECURE=true` only if the VPN serves HTTPS, and never port-forward
8000 or 22 on the router.

## Verification

```bash
# Certificate and redirect
curl -I https://edge.example.com/healthz

# Security headers (HSTS should be present)
curl -sI https://edge.example.com/healthz | grep -i strict-transport
```

Then sign in through the dashboard over HTTPS and confirm snapshots, live
view and the WebSocket event feed still update. Do not paste the password into
shell commands; use the login form.

Also confirm that `http://<pi>:8000` is **not** reachable from client VLANs
after enabling the firewall.

## Notes

- The service is single-process by design (one camera capture and inference
  loop). Do not add multiple uvicorn workers behind the proxy.
- MediaMTX WebRTC (port 8889) is a separate gateway and needs its own TLS
  configuration if enabled.
- `Strict-Transport-Security` is emitted by the app when it sees the forwarded
  HTTPS scheme; Caddy also sets it in the sample. Remove one of the two if you
  need a shorter max-age during rollout.
