"""
Notification Workers.

Handles email (SMTP) and Telegram notifications for detection events.
Supports:
- Per-event alerts with snapshot images
- Grouped alerts (configurable window)
- Daily summary reports
- HTML email with embedded snapshot
- Telegram with photo
- Retry with exponential backoff
"""

import html as html_lib
from urllib.parse import urlsplit
import logging
import re
import threading
import time
import requests
import smtplib
from email.message import EmailMessage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
import os
from datetime import datetime
from app.core.config import settings
from app.notify import outbox


class OutboxChannel:
    """Producer-facing handle backed by the durable notification outbox."""

    def __init__(self, name: str):
        self.name = name
        self.dropped = 0
        self._wake = threading.Event()

    def put(self, item, block=True, timeout=None):
        try:
            outbox.enqueue(self.name, item)
            self._wake.set()
            return True
        except Exception as exc:
            self.dropped += 1
            logging.getLogger(__name__).error(
                "Could not persist %s notification (dropped=%s): %s",
                self.name, self.dropped, exc)
            return False

    def qsize(self) -> int:
        return outbox.pending_count(self.name)

    def wait(self, timeout: float) -> bool:
        signalled = self._wake.wait(timeout)
        self._wake.clear()
        return signalled


email_queue = OutboxChannel("email")
urgent_email_queue = OutboxChannel("email_urgent")
telegram_queue = OutboxChannel("telegram")
mqtt_queue = OutboxChannel("mqtt")
webhook_queue = OutboxChannel("webhook")


def _md_escape(text) -> str:
    return re.sub(r'([_*\[\]`])', r'\\\1', str(text))


# ── Email ──────────────────────────────────────────────────────────────────────

EMAIL_FOOTER = "This is an automated email from SCANALITIX EDGE AI. Please do not reply."


def _email_snapshots(events):
    """Resolve one current snapshot per event from the private media root."""
    from pathlib import Path
    from app.storage.database import EventDB, SessionLocal

    ids = [event.get("event_id") for event in events if event.get("event_id")]
    with SessionLocal() as db:
        current = dict(db.query(EventDB.event_id, EventDB.snapshot_path).filter(
            EventDB.event_id.in_(ids)).all())
    root = Path(settings.storage.snapshot_directory).resolve()
    attachments = {}
    for index, event in enumerate(events, 1):
        paths = dict.fromkeys((current.get(event.get("event_id")), event.get("snapshot_path")))
        for source in paths:
            if not source:
                continue
            try:
                path = (root / source).resolve(strict=True)
                if not path.is_relative_to(root) or not path.is_file():
                    continue
                data = path.read_bytes()
                attachment = MIMEImage(data)
            except (OSError, TypeError, ValueError, RuntimeError):
                continue
            identifier = re.sub(r"[^a-zA-Z0-9_-]", "_", str(event.get("event_id") or "event"))[:80]
            filename = f"{index:02d}-{identifier}{path.suffix.lower()}"
            attachment.add_header("Content-Disposition", "attachment", filename=filename)
            attachments[index] = (filename, attachment)
            break
    return attachments


def _email_detection_label(event):
    label = str(event.get("class_name") or "—")
    region = (event.get("attributes") or {}).get("region_id")
    regions = {"door": "Door 1", "door2": "Door 2", "shutter": "Shutter 1", "shutter2": "Shutter 2"}
    if region in regions and label.endswith(("_opened", "_closed")):
        return f"{regions[region]} {label.rsplit('_', 1)[1]}"
    return label.replace("_", " ")


def _build_html_body(events: list, is_daily_report=False, report_body: str = "", photos=None) -> str:
    """Build the compact event table and an email-client-friendly layout."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    site = html_lib.escape(str(settings.site.name or ""))
    title = "Daily activity report" if is_daily_report else "Security event notification"
    if is_daily_report:
        content = (
            "<pre style='margin:0;white-space:pre-wrap;font:13px/1.5 monospace;'>"
            f"{html_lib.escape(str(report_body or ''))}</pre>"
        )
    else:
        cell_style = "padding:4px 6px;border-bottom:1px solid #e2e8f0;vertical-align:top;"
        rows = []
        notices = []
        for index, event in enumerate(events, 1):
            active_ids = event.get("active_model_ids")
            models = ", ".join(map(str, active_ids)) if isinstance(active_ids, list) and active_ids else event.get("model_id")
            confidence = event.get("confidence")
            detection = _email_detection_label(event)
            if confidence is not None:
                detection += f" ({int(confidence * 100)}%)"
            if event.get("is_loitering"):
                detection += " · Loitering"
            severity = str(event.get("severity") or "medium").capitalize()
            identity = event.get("person_name") or ("Unknown" if event.get("object_type") == "person" else "—")
            when = datetime.fromtimestamp(float(event.get("start_time") or time.time())).strftime("%H:%M:%S")
            photo = (photos or {}).get(index)
            values = (index, event.get("camera_id"), detection, severity, identity, models, when,
                      photo[0] if photo else "Unavailable")
            cells = "".join(
                f"<td style='{cell_style}'>{html_lib.escape(str(value or '—'))}</td>"
                for value in values
            )
            rows.append(f"<tr>{cells}</tr>")
            if event.get("message"):
                notice_title = html_lib.escape(str(event.get("title") or "Event details"))
                message = html_lib.escape(str(event["message"]))
                notices.append(f"<p style='margin:0 0 8px;'><strong>{notice_title}</strong><br>{message}</p>")
        headings = "".join(
            f"<th scope='col' style='{cell_style}background:#edf2f7;text-align:left;color:#243b53;'>{label}</th>"
            for label in ("#", "Camera", "Detection", "Severity", "Identity", "Model", "Time", "Snapshot attachment")
        )
        content = (
            f"{''.join(notices)}"
            "<table width='100%' cellpadding='0' cellspacing='0' "
            "style='width:100%;border-collapse:collapse;font:12px/16px Arial,sans-serif;'>"
            f"<thead><tr>{headings}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        )

    portal_url = settings.notifications.email.portal_url.strip()
    portal_link = ""
    if portal_url:
        try:
            url = urlsplit(portal_url)
            if url.scheme in {"http", "https"} and url.hostname and not url.username and not url.password:
                href = html_lib.escape(portal_url, quote=True)
                portal_link = (
                    f"<div><a href='{href}'>Log in to SCANALITIX for more details</a></div>"
                )
        except ValueError:
            pass

    return f"""<!DOCTYPE html>
    <html lang="en">
    <head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"></head>
    <body style='margin:0;background:#edf2f7;color:#14273d;font:13px/1.5 Arial,sans-serif;'>
      <table role='presentation' width='100%' cellpadding='0' cellspacing='0'>
        <tr><td align='center' style='padding:12px;'>
          <table role='presentation' width='100%' cellpadding='0' cellspacing='0'
            style='max-width:600px;background:#fff;border:1px solid #cbd5e2;'>
            <tr><td style='padding:12px 16px;background:#10283e;color:#fff;'>
              <div style='font-size:11px;letter-spacing:1px;'>SCANALITIX EDGE AI</div>
              <div style='font-size:18px;font-weight:bold;'>{title}</div>
              <div style='color:#d4e0ed;'>{site} · {timestamp}</div>
            </td></tr>
            <tr><td style='padding:10px 12px;'>{content}</td></tr>
            <tr><td style='padding:8px 12px;background:#f2f5f9;color:#52677d;font-size:11px;'>
              {portal_link}{EMAIL_FOOTER}
            </td></tr>
          </table>
        </td></tr>
      </table>
    </body>
    </html>"""


def send_email_batch(events):
    config = settings.notifications.email
    if not config.enabled or not config.smtp_host:
        return True, None

    reports = [e for e in events if e.get("type") == "daily_report"]
    detections = [e for e in events if e.get("type") != "daily_report"]

    if reports and detections:
        ok1, err1 = send_email_batch(reports)
        ok2, err2 = send_email_batch(detections)
        return (ok1 and ok2), (err1 or err2)

    is_report = bool(reports)
    photos = {} if is_report else _email_snapshots(events)
    first = reports[0] if reports else events[0]

    highest_sev = "medium"
    sev_rank = {"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}
    for ev in events:
        s = str(ev.get("severity") or "medium").lower()
        if sev_rank.get(s, 2) > sev_rank.get(highest_sev, 2):
            highest_sev = s

    prefix_map = {
        "critical": "🚨 [CRITICAL ALERT]",
        "high": "⚠️ [HIGH PRIORITY]",
        "medium": "🔔 [SECURITY ALERT]",
        "low": "ℹ️ [NOTICE]",
        "info": "ℹ️ [INFO]",
    }
    sev_prefix = prefix_map.get(highest_sev, "🔔 [SECURITY ALERT]")

    if is_report:
        subject = first["subject"]
        html_body = _build_html_body(events, is_daily_report=True, report_body=first["body"])
        text_body = first["body"]
    elif len(events) > 1:
        subject = f"{sev_prefix} SCANALITIX EDGE AI - {len(events)} Events at {settings.site.name}"
        html_body = _build_html_body(events, photos=photos)
        text_body = "\n".join([f"[{e.get('camera_id')}] {_email_detection_label(e)} ({e.get('severity', 'medium')})" for e in events])
    else:
        e = first
        if e.get("title"):
            subject = f"{sev_prefix} SCANALITIX EDGE AI - {e['title']} · {settings.site.name}"
            text_body = f"{e['title']}\n{e.get('message', '')}\nCamera: {e.get('camera_id', '—')}\nEvent ID: {e.get('event_id')}"
            html_body = _build_html_body([e], photos=photos)
        elif e.get("class_name") == "crowd" or e.get("object_type") == "crowd":
            p_cnt = e.get("person_count") or (e.get("attributes") or {}).get("person_count", 0)
            subject = f"{sev_prefix} SCANALITIX EDGE AI - CROWD DETECTED ({p_cnt} Persons) on {e.get('camera_id', 'Camera')}"
            text_body = f"CROWD ALERT: {p_cnt} persons detected simultaneously on {e.get('camera_id')}\nEvent ID: {e.get('event_id')}"
            html_body = _build_html_body([e], photos=photos)
        else:
            model_tag = f" [{e.get('model_id', '')}]" if e.get("model_id") else ""
            p_cnt_str = f" ({e.get('person_count')} persons)" if (e.get("person_count") or 1) > 1 else ""
            loit_str = " (LOITERING)" if e.get("is_loitering") else ""
            detection_label = _email_detection_label(e)
            subject = f"{sev_prefix} SCANALITIX EDGE AI - {detection_label}{loit_str}{model_tag}{p_cnt_str} on {e.get('camera_id', 'Camera')}"
            text_body = f"Detection: {detection_label}{loit_str} on {e.get('camera_id')}\nSeverity: {highest_sev.upper()}\nEvent ID: {e.get('event_id')}"
            html_body = _build_html_body([e], photos=photos)

    text_body = f"{text_body.rstrip()}\n\n{EMAIL_FOOTER}"

    body_part = MIMEMultipart("alternative")
    body_part.attach(MIMEText(text_body, "plain", "utf-8"))
    body_part.attach(MIMEText(html_body, "html", "utf-8"))
    if photos:
        msg = MIMEMultipart("mixed")
        msg.attach(body_part)
        for _, attachment in photos.values():
            msg.attach(attachment)
    else:
        msg = body_part

    msg["Auto-Submitted"] = "auto-generated"
    msg["Subject"] = subject
    msg["From"] = config.sender
    msg["To"] = ", ".join(config.recipients)

    smtp_host = config.smtp_host.strip()
    if smtp_host.lower() in ("smtp.google.com", "google.com", "gmail.com"):
        smtp_host = "smtp.gmail.com"

    for attempt in range(3):
        try:
            if config.use_tls:
                with smtplib.SMTP(smtp_host, config.smtp_port, timeout=15) as server:
                    server.ehlo()
                    server.starttls()
                    server.ehlo()
                    if config.username:
                        server.login(config.username, config.password)
                    server.send_message(msg)
            else:
                with smtplib.SMTP_SSL(smtp_host, config.smtp_port, timeout=15) as server:
                    if config.username:
                        server.login(config.username, config.password)
                    server.send_message(msg)
            print(f"[Email] Sent: {subject}")
            return True, None
        except Exception as e:
            print(f"[Email] Attempt {attempt+1} failed: {e}")
            if attempt == 2:
                return False, str(e)
            time.sleep(2 ** attempt)

    return False, "Max retries exceeded"


def email_batch_policy(schedule, now, limit, window):
    if not schedule.enabled:
        return limit, window
    start, end = schedule.start, schedule.end
    daytime = (start <= now < end if start < end else now >= start or now < end)
    return (schedule.batch_size, schedule.max_wait_seconds) if daytime else (1, 0.0)


def _outbox_worker(channel: OutboxChannel, send_batch, history_channel: str,
                   recipient, group: bool = True, limit: int = 20):
    """Deliver durable outbox rows with keepalive polling and history logging."""
    while True:
        try:
            window = 0.0
            if group and settings.notifications.grouping.enabled:
                window = float(settings.notifications.grouping.window_seconds)
            batch_limit = limit
            if channel.name == "email":
                batch_limit, window = email_batch_policy(
                    settings.notifications.email_schedule, datetime.now().strftime("%H:%M"),
                    limit, window,
                )
            deferred = channel.name == "email" and settings.notifications.email_schedule.enabled and window > 0
            claimed = outbox.claim(channel.name, limit=batch_limit, grouping_window=window,
                                   defer_partial=deferred)
            if not claimed:
                channel.wait(2.0)
                continue
            events = [item["event"] for item in claimed]
            try:
                success, error = send_batch(events)
            except Exception as send_err:
                success = False
                error = f"Worker exception: {send_err}"
            outbox.finish(claimed, success, error)
            outbox.record_history(history_channel, events, success, error, recipient)
        except Exception as exc:
            print(f"[{history_channel} Worker Error] {exc}")
            time.sleep(2)


def is_immediate_hazard(event):
    hazards = {"fire", "smoke", "weapon", "gun", "knife", "scissors", "fall", "falldown", "slip_and_fall"}
    return event.get("severity") == "critical" and (
        str(event.get("class_name", "")).lower() in hazards
        or event.get("model_id") in {"fire_smoke", "weapon", "fall_detection"}
    )


def urgent_email_worker():
    _outbox_worker(
        urgent_email_queue, send_email_batch, "email",
        lambda: ",".join(settings.notifications.email.recipients),
        group=False, limit=1,
    )


def email_worker():
    _outbox_worker(
        email_queue, send_email_batch, "email",
        lambda: ",".join(settings.notifications.email.recipients),
    )


# ── Telegram ───────────────────────────────────────────────────────────────────

def send_telegram_batch(events):
    config = settings.notifications.telegram
    if not config.enabled or not config.bot_token or not config.chat_id:
        return True, None

    reports = [e for e in events if e.get("type") == "daily_report"]
    detections = [e for e in events if e.get("type") != "daily_report"]

    if reports and detections:
        ok1, err1 = send_telegram_batch(reports)
        ok2, err2 = send_telegram_batch(detections)
        return (ok1 and ok2), (err1 or err2)

    is_report = bool(reports)

    if is_report:
        e = reports[0]
        text = f"📊 *{_md_escape(e['subject'])}*\n\n{_md_escape(e['body'])}"
        snapshot = None
    elif len(events) > 1:
        is_catchup = len(events) >= 5
        def _line(e):
            name = e.get('person_name')
            suffix = f" — {_md_escape(name)}" if name else ""
            sev = str(e.get("severity") or "medium").upper()
            return f"• \\[{sev}\\] {_md_escape(e.get('class_name') or '?').upper()} on *{_md_escape(e.get('camera_id') or '?')}*{suffix}"
        lines = "\n".join(_line(e) for e in events)
        header = f"📑 *NETWORK OUTAGE CATCH-UP DIGEST*\n*{len(events)} Incidents* occurred during outage" if is_catchup else f"🚨 *{len(events)} Detections*"
        text = f"{header} at _{_md_escape(settings.site.name)}_\n\n{lines}"
        snapshot = events[0].get("snapshot_path")
    else:
        e = events[0]
        if e.get("title"):
            text = (f"🚨 *{_md_escape(e['title'])}*\n{_md_escape(e.get('message', ''))}\n"
                    f"Camera: *{_md_escape(e.get('camera_id', '?'))}*")
        else:
            active_ids = e.get("active_model_ids")
            models_str = ", ".join(active_ids) if (active_ids and isinstance(active_ids, list)) else e.get("model_id", "")
            model_tag = f"\nModels: `{models_str}`" if models_str else ""
            conf_tag = f" ({int(e['confidence']*100)}%)" if e.get("confidence") else ""
            if e.get("person_name"):
                identity_tag = f"\nIdentity: *{_md_escape(e['person_name'])}*"
            elif e.get("object_type") == "person":
                identity_tag = "\nIdentity: *unknown*"
            else:
                identity_tag = ""
            sev = str(e.get("severity") or "medium").lower()
            sev_icons = {
                "critical": "🚨 *CRITICAL ALERT*",
                "high": "⚠️ *HIGH PRIORITY ALERT*",
                "medium": "🔔 *SECURITY ALERT*",
                "low": "ℹ️ *NOTICE*",
                "info": "ℹ️ *INFO*",
            }
            sev_header = sev_icons.get(sev, "🔔 *SECURITY ALERT*")
            loit_dur = (e.get('attributes') or {}).get('loitering_duration')
            dur_str = f" ({loit_dur}s dwell)" if loit_dur else ""
            loiter_line = f"\n⚠️ *LOITERING VIOLATION*{dur_str}" if e.get("is_loitering") else ""
            text = (f"{sev_header}\n"
                    f"Target: *{(e.get('class_name') or 'Object').upper()}{conf_tag}*\n"
                    f"Severity: *{sev.upper()}*{loiter_line}\n"
                    f"Camera: *{_md_escape(e.get('camera_id') or '?')}*{identity_tag}{model_tag}\n"
                    f"Event: `{e.get('event_id') or '?'}`")
        snapshot = e.get("snapshot_path")

    url_msg = f"https://api.telegram.org/bot{config.bot_token}/sendMessage"
    url_photo = f"https://api.telegram.org/bot{config.bot_token}/sendPhoto"

    snap_path = snapshot
    if snap_path and not os.path.isabs(snap_path):
        snap_path = os.path.join(settings.storage.snapshot_directory, snap_path)

    for attempt in range(3):
        try:
            # Fall back to plain text (omit parse_mode) on retry to prevent unescaped Markdown syntax errors from dropping alerts
            parse_mode = "Markdown" if attempt == 0 else None
            data_payload = {"chat_id": config.chat_id}
            if parse_mode:
                data_payload["parse_mode"] = parse_mode
            if snap_path and os.path.exists(snap_path):
                data_payload["caption"] = text if len(text) <= 1024 else text[:1020] + "..."
                with open(snap_path, "rb") as img:
                    resp = requests.post(
                        url_photo,
                        data=data_payload,
                        files={"photo": img},
                        timeout=15,
                    )
            else:
                data_payload["text"] = text
                resp = requests.post(
                    url_msg,
                    json=data_payload,
                    timeout=15,
                )
            resp.raise_for_status()
            print(f"[Telegram] Sent alert for {len(events)} event(s)")
            return True, None
        except Exception as e:
            print(f"[Telegram] Attempt {attempt+1} failed: {e}")
            if attempt == 2:
                return False, str(e)
            time.sleep(2 ** attempt)

    return False, "Max retries exceeded"


def telegram_worker():
    _outbox_worker(
        telegram_queue, send_telegram_batch, "telegram",
        lambda: settings.notifications.telegram.chat_id,
    )


def send_webhook(event: dict) -> tuple:
    webhook_cfg = getattr(settings.notifications, 'webhook', None)
    if not webhook_cfg or not webhook_cfg.enabled or not webhook_cfg.url:
        return True, None
    headers = {"Content-Type": "application/json"}
    if webhook_cfg.auth_header:
        headers["Authorization"] = webhook_cfg.auth_header
    try:
        resp = requests.post(webhook_cfg.url, json={"event": event}, headers=headers, timeout=5)
        resp.raise_for_status()
        return True, ""
    except Exception as exc:
        return False, str(exc)


def send_webhook_batch(events):
    for event in events:
        success, error = send_webhook(event)
        if not success:
            return False, error
    return True, ""


def webhook_worker():
    _outbox_worker(
        webhook_queue, send_webhook_batch, "webhook",
        lambda: getattr(settings.notifications.webhook, 'url', 'webhook'),
        group=False,
    )


def send_mqtt(event: dict) -> tuple:
    mqtt_cfg = getattr(settings.notifications, 'mqtt', None)
    if not mqtt_cfg or not mqtt_cfg.enabled or not mqtt_cfg.broker:
        return True, None
    import json
    topic = f"{mqtt_cfg.topic_prefix}/{event.get('camera_id', 'cam')}/{event.get('class_name', 'event')}"
    sev_topic = f"{mqtt_cfg.topic_prefix}/alerts/{event.get('severity', 'medium')}"
    payload = json.dumps(event)
    try:
        import paho.mqtt.publish as publish
        auth = {"username": mqtt_cfg.username, "password": mqtt_cfg.password} if mqtt_cfg.username else None
        publish.single(topic, payload, hostname=mqtt_cfg.broker, port=mqtt_cfg.port, auth=auth)
        try:
            publish.single(sev_topic, payload, hostname=mqtt_cfg.broker, port=mqtt_cfg.port, auth=auth)
        except Exception:
            pass
        return True, ""
    except Exception as exc:
        return False, str(exc)


def send_mqtt_batch(events):
    for event in events:
        success, error = send_mqtt(event)
        if not success:
            return False, error
    return True, ""


def mqtt_worker():
    _outbox_worker(
        mqtt_queue, send_mqtt_batch, "mqtt",
        lambda: f"{getattr(settings.notifications.mqtt, 'broker', '')}:{getattr(settings.notifications.mqtt, 'port', 1883)}",
        group=False,
    )


_workers_lock = threading.Lock()
_workers_started = False


def _outbox_maintenance():
    while True:
        time.sleep(3600)
        try:
            outbox.recover_stale_claims()
            outbox.prune_outbox()
        except Exception as exc:
            print(f"[Notify] Outbox maintenance failed: {exc}")


def start_workers():
    global _workers_started
    with _workers_lock:
        if _workers_started:
            return
        _workers_started = True

    try:
        outbox.recover_stale_claims()
        outbox.prune_outbox()
    except Exception as exc:
        print(f"[Notify] Outbox startup recovery failed: {exc}")

    from app.notify.telegram_bot import telegram_command_loop

    threads = [
        threading.Thread(target=email_worker, daemon=True, name="EmailWorker"),
        threading.Thread(target=urgent_email_worker, daemon=True, name="UrgentEmailWorker"),
        threading.Thread(target=telegram_worker, daemon=True, name="TelegramWorker"),
        threading.Thread(target=telegram_command_loop, daemon=True, name="TelegramCommandWorker"),
        threading.Thread(target=webhook_worker, daemon=True, name="WebhookWorker"),
        threading.Thread(target=mqtt_worker, daemon=True, name="MQTTWorker"),
        threading.Thread(target=_outbox_maintenance, daemon=True, name="NotifyMaintenance"),
    ]
    for thread in threads:
        thread.start()

    print("[Notify] Durable email, Telegram, webhook, and MQTT workers started.")
