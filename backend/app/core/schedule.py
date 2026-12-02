"""Camera monitoring windows; Monday=0, end exclusive, overnight owned by start day."""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo


def monitoring_active(camera, now=None):
    if not camera.enabled:
        return False
    schedule = camera.monitoring
    if not schedule.enabled:
        return True
    local = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo(schedule.timezone))
    minute = local.hour * 60 + local.minute
    for window in schedule.windows:
        start, end = [int(t[:2]) * 60 + int(t[3:]) for t in (window.start, window.end)]
        if start == end and local.weekday() in window.days:
            return True
        if start < end and local.weekday() in window.days and start <= minute < end:
            return True
        if start > end:
            if local.weekday() in window.days and minute >= start:
                return True
            if (local - timedelta(days=1)).weekday() in window.days and minute < end:
                return True
    return False
