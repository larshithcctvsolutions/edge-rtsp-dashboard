import time
import threading
from datetime import datetime, timedelta
from app.core.config import settings
from app.storage.database import SessionLocal, EventDB
from sqlalchemy import func

class DailyReportGenerator:
    def __init__(self):
        self.running = False
        self.report_hour = 23
        self.report_minute = 55
        self.last_run_date = None
        
    def generate_report(self):
        with SessionLocal() as db:
            # Get today's start and end timestamps
            now = datetime.now()
            start_of_day = datetime(now.year, now.month, now.day).timestamp()
            end_of_day = (datetime(now.year, now.month, now.day) + timedelta(days=1)).timestamp()
            
            # Aggregate stats
            total_events = db.query(EventDB).filter(EventDB.start_time >= start_of_day, EventDB.start_time <= end_of_day).count()
            
            stats_by_camera = db.query(EventDB.camera_id, func.count(EventDB.event_id)).filter(
                EventDB.start_time >= start_of_day, EventDB.start_time <= end_of_day
            ).group_by(EventDB.camera_id).all()
            
            stats_by_class = db.query(EventDB.class_name, func.count(EventDB.event_id)).filter(
                EventDB.start_time >= start_of_day, EventDB.start_time <= end_of_day
            ).group_by(EventDB.class_name).all()

            stats_by_model = db.query(EventDB.model_id, func.count(EventDB.event_id)).filter(
                EventDB.start_time >= start_of_day, EventDB.start_time <= end_of_day
            ).group_by(EventDB.model_id).all()

            stats_by_severity = db.query(EventDB.severity, func.count(EventDB.event_id)).filter(
                EventDB.start_time >= start_of_day, EventDB.start_time <= end_of_day
            ).group_by(EventDB.severity).all()
            
            report_body = f"Daily Report for {now.strftime('%Y-%m-%d')}\n"
            report_body += f"Total Events: {total_events}\n\n"
            report_body += "By Severity:\n"
            for sev, count in stats_by_severity:
                report_body += f"- {(sev or 'medium').upper()}: {count}\n"
            report_body += "\nBy Camera:\n"
            for cam, count in stats_by_camera:
                report_body += f"- {cam}: {count}\n"
            
            report_body += "\nBy Class:\n"
            for cls, count in stats_by_class:
                report_body += f"- {cls}: {count}\n"

            report_body += "\nBy Model:\n"
            for mid, count in stats_by_model:
                report_body += f"- {mid or 'unknown'}: {count}\n"
                
            # Queue as a special notification event
            if settings.notifications.email.enabled or settings.notifications.telegram.enabled:
                report_event = {
                    "event_id": f"REPORT-{now.strftime('%Y%m%d')}",
                    "type": "daily_report",
                    "subject": f"Scanalitix Edge AI - Daily Report [{settings.site.name}]",
                    "body": report_body
                }
                
                from app.notify.workers import email_queue, telegram_queue
                
                if settings.notifications.email.enabled:
                    email_queue.put(report_event)
                if settings.notifications.telegram.enabled:
                    telegram_queue.put(report_event)
                    
                print(f"[Daily Report] Generated: \n{report_body}")

    def loop(self):
        self.running = True
        while self.running:
            now = datetime.now()
            is_due = (now.hour > self.report_hour or (now.hour == self.report_hour and now.minute >= self.report_minute))
            if is_due and self.last_run_date != now.date():
                print("[Daily Report] Triggering daily report generation.")
                self.last_run_date = now.date()
                try:
                    self.generate_report()
                except Exception as e:
                    print(f"[Daily Report] Error: {e}")
                time.sleep(60)
            else:
                time.sleep(30)

    def start(self):
        t = threading.Thread(target=self.loop, daemon=True)
        t.start()
        
    def stop(self):
        self.running = False
