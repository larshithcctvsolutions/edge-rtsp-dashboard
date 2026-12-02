import os
import yaml
from pydantic import BaseModel, Field, model_validator
from typing import List, Optional, Dict, Literal
from pathlib import Path
from dotenv import load_dotenv
from app.core.secrets import reveal_config_secrets

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / '.env')
_local_config = PROJECT_ROOT / 'config/local.yaml'
CONFIG_PATH = os.getenv('CONFIG_PATH', str(_local_config))

DATA_DIR = os.getenv("DATA_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../data")))

class SiteConfig(BaseModel):
    id: str = "SITE-001"
    name: str = "Main Office"

class DeviceConfig(BaseModel):
    id: str = "EDGE-7F4A92"

class ZoneConfig(BaseModel):
    id: Optional[str] = None
    name: str = "Zone"
    points: List[List[float]] = Field(default_factory=list)  # List of [x, y] coordinates (normalized 0.0-1.0 or pixel ints)
    type: Literal['inclusion', 'exclusion'] = 'inclusion'
    alert_classes: Optional[List[str]] = None
    enabled: bool = True
    loitering_seconds: int = Field(default=0, ge=0, le=3600)
    max_persons: int = Field(default=0, ge=0, le=500)

class TripwireConfig(BaseModel):
    id: Optional[str] = None
    name: str = "Tripwire"
    line: List[List[float]] = Field(default_factory=list)  # [[x1, y1], [x2, y2]]
    direction: Literal['both', 'left_to_right', 'right_to_left'] = 'both'
    # Which physical crossing counts as an entry in footfall analytics. The
    # opposite crossing is counted as an exit. This is independent of the
    # alert filter above.
    in_direction: Literal['left_to_right', 'right_to_left'] = 'left_to_right'
    alert_classes: Optional[List[str]] = None
    enabled: bool = True

class MonitoringWindow(BaseModel):
    days: List[int] = Field(default_factory=lambda: list(range(7)))
    start: str = '00:00'
    end: str = '00:00'

    @model_validator(mode='after')
    def validate_window(self):
        import re
        if not self.days or any(day < 0 or day > 6 for day in self.days):
            raise ValueError('Choose weekdays 0 (Monday) through 6 (Sunday)')
        if any(not re.fullmatch(r'(?:[01][0-9]|2[0-3]):[0-5][0-9]', t) for t in (self.start, self.end)):
            raise ValueError('Monitoring times must use HH:MM')
        return self

class MonitoringSchedule(BaseModel):
    enabled: bool = False
    timezone: str = 'Asia/Kolkata'
    windows: List[MonitoringWindow] = Field(default_factory=list)

    @model_validator(mode='after')
    def validate_timezone(self):
        from zoneinfo import ZoneInfo
        try:
            ZoneInfo(self.timezone)
        except Exception:
            try:
                import tzdata  # noqa: F401
                ZoneInfo(self.timezone)
            except Exception as exc:
                raise ValueError('Enter a valid timezone, such as Asia/Kolkata') from exc
        return self

class CameraConfig(BaseModel):
    id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    name: str
    rtsp_url: str
    substream_url: Optional[str] = None
    enabled: bool = True
    processing_fps: int = Field(default=5, ge=1, le=30)
    zones: List[ZoneConfig] = Field(default_factory=list)
    tripwires: List[TripwireConfig] = Field(default_factory=list)
    monitoring: MonitoringSchedule = Field(default_factory=MonitoringSchedule)
    # Per-camera model override: if set, overrides global active_models
    model_ids: Optional[List[str]] = None
    # Per-camera class whitelist: if set, only detections matching these classes are allowed
    allowed_classes: Optional[List[str]] = None
    # Per-camera false-positive tuning. None/0 keeps the global behaviour.
    night_mode: Literal['auto', 'day', 'night'] = 'auto'
    day_person_confidence: Optional[float] = Field(default=None, ge=0, le=1)
    night_person_confidence: Optional[float] = Field(default=None, ge=0, le=1)
    min_person_height_ratio: float = Field(default=0.0, ge=0, le=0.9)
    max_person_aspect_ratio: float = Field(default=0.0, ge=0, le=5)
    # Normalized xyxy rectangles for routine luggage storage.
    unattended_bag_exclusions: List[tuple[float, float, float, float]] = Field(default_factory=list)
    # Scene profile & stationary false-positive suppression
    scene_profile: Literal['custom', 'indoor', 'outdoor_gate', 'warehouse'] = 'custom'
    exclusion_boxes: List[tuple[float, float, float, float]] = Field(default_factory=list)
    max_person_capacity: int = Field(default=0, ge=0, le=500)
    no_motion_alert_seconds: int = Field(default=0, ge=0, le=86400)
    door_state_roi: Optional[tuple[float, float, float, float]] = None
    door_state_polygon: Optional[List[tuple[float, float]]] = Field(default=None, min_length=3, max_length=256)
    door_state_notify: bool = False
    door_person_focus: bool = False
    shutter_state_roi: Optional[tuple[float, float, float, float]] = None
    shutter_state_polygon: Optional[List[tuple[float, float]]] = Field(default=None, min_length=3, max_length=256)
    shutter_state_notify: bool = False
    door2_state_roi: Optional[tuple[float, float, float, float]] = None
    door2_state_polygon: Optional[List[tuple[float, float]]] = Field(default=None, min_length=3, max_length=256)
    door2_state_notify: bool = False
    shutter2_state_roi: Optional[tuple[float, float, float, float]] = None
    shutter2_state_polygon: Optional[List[tuple[float, float]]] = Field(default=None, min_length=3, max_length=256)
    shutter2_state_notify: bool = False

    @model_validator(mode='after')
    def validate_bag_exclusions(self):
        for left, top, right, bottom in self.unattended_bag_exclusions:
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError('Bag exclusion rectangles must use ordered coordinates between 0 and 1')
        for left, top, right, bottom in self.exclusion_boxes:
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError('Exclusion boxes must use ordered coordinates between 0 and 1')
        for kind in ("door", "door2", "shutter", "shutter2"):
            region = getattr(self, f"{kind}_state_roi")
            polygon = getattr(self, f"{kind}_state_polygon")
            if region is not None:
                left, top, right, bottom = region
                if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                    raise ValueError("Door and shutter regions must use ordered coordinates between 0 and 1")
            if polygon is not None:
                if region is None or len(set(polygon)) < 3:
                    raise ValueError("A polygon requires a bounding region and three distinct points")
                left, top, right, bottom = region
                if any(not (left <= x <= right and top <= y <= bottom) for x, y in polygon):
                    raise ValueError("Polygon points must be inside the bounding region")
                area = sum(x * next_y - next_x * y for (x, y), (next_x, next_y)
                           in zip(polygon, polygon[1:] + polygon[:1]))
                if abs(area) < 0.0002:
                    raise ValueError("Draw a larger enclosed region")
            if region is not None:
                left, top, right, bottom = region
                if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                    raise ValueError('Door and shutter regions must use ordered coordinates between 0 and 1')
        return self

    # Privacy mode: Gaussian-blur bystander (non-event) persons in stored snapshots.
    privacy_blur: bool = False

class InferenceConfig(BaseModel):
    backend: Literal['auto', 'hailo', 'cpu'] = 'auto'
    cpu_threads: int = Field(default=2, ge=1, le=32)
    cpu_feature_budget_percent: int = Field(default=35, ge=10, le=100)
    image_size: int = Field(default=640, ge=160, le=1280, multiple_of=32)
    stale_frame_seconds: float = Field(default=5.0, ge=1, le=60)

class ModelFeatureConfig(BaseModel):
    """Per-model configuration for a detection feature."""
    enabled: bool = True
    backend: Optional[Literal['auto', 'hailo', 'cpu']] = 'auto'
    confidence_threshold: float = Field(default=0.45, ge=0, le=1)
    interval_seconds: float = Field(default=10, ge=0, le=3600)
    # Alternative weights for the same model slot. Only the selected variant
    # is loaded; the others remain on disk as rollback options.
    variant: Optional[str] = None
    # Which classes to alert on (None = all)
    alert_classes: Optional[List[str]] = None

class DetectionClassConfig(BaseModel):
    enabled: bool = True
    confidence: float = Field(default=0.50, ge=0, le=1)
    classes: Optional[List[str]] = None

class DetectionConfig(BaseModel):
    # Legacy person/vehicle (used when person_vehicle model active)
    person: DetectionClassConfig = Field(default_factory=DetectionClassConfig)
    vehicle: DetectionClassConfig = Field(default_factory=lambda: DetectionClassConfig(
        classes=["car", "motorcycle", "truck", "bus", "bicycle"]
    ))

class TrackingConfig(BaseModel):
    enabled: bool = True
    lost_timeout_seconds: int = Field(default=3, ge=1, le=300)

class EventsConfig(BaseModel):
    confirmation_frames: int = Field(default=2, ge=1, le=300)
    same_presence_is_one_event: bool = True
    person_cooldown_seconds: int = Field(default=45, ge=0, le=86400)
    # Re-entry suppression for unidentified people: one alert per camera region
    # inside this window, even if the tracker loses and re-acquires the person.
    anonymous_cooldown_seconds: int = Field(default=45, ge=0, le=86400)
    # Same, for vehicles/animals/fire/weapons; the grid cell is intentionally small.
    object_cooldown_seconds: int = Field(default=60, ge=0, le=86400)
    # ── Cross-Camera ReID & Deduplication Settings ──
    cross_camera_deduplication: bool = True
    cross_camera_cooldown_seconds: int = Field(default=60, ge=5, le=3600)
    same_camera_cooldown_seconds: int = Field(default=45, ge=0, le=86400)
    reid_similarity_threshold: float = Field(default=0.85, ge=0.30, le=0.98)
    site_wide_person_cooldown: bool = False
    # ── Crowd Detection ──
    crowd_alert_threshold: int = Field(default=6, ge=2, le=50)
    crowd_alert_cooldown_seconds: int = Field(default=60, ge=10, le=3600)
    # ── Temporal Hazard Confirmation & Scene Analytics ──
    hazard_confirmation_frames: int = Field(default=2, ge=1, le=10)
    hazard_window_seconds: float = Field(default=3.0, ge=0.5, le=30.0)
    fire_smoke_static_interval_seconds: float = Field(default=12.0, ge=1.0, le=120.0)
    delivery_detection_enabled: bool = True
    alpr_enabled: bool = True
    pose_action_alerts_enabled: bool = False
    plate_allowlist: List[str] = Field(default_factory=list)
    plate_blocklist: List[str] = Field(default_factory=list)
    # ── Body/side-profile identity (enrolled appearance) ──
    body_identity_enabled: bool = True
    # Body appearance is not biometric. A high bar is required because common
    # clothing colours (gray/black) otherwise label strangers as known staff.
    body_similarity_threshold: float = Field(default=0.90, ge=0.50, le=0.99)
    # A profile enrolled on one camera is weaker evidence on another camera.
    body_cross_camera_similarity_threshold: float = Field(default=0.94, ge=0.50, le=0.99)
    body_confirmation_hits: int = Field(default=4, ge=1, le=30)
    # Face labels need consistent evidence. A very strong match can be accepted
    # immediately; borderline matches are confirmed over consecutive attempts.
    identity_confirmation_hits: int = Field(default=3, ge=1, le=10)
    identity_strong_confidence: float = Field(default=0.72, ge=0.50, le=0.99)
    # Site-validated SFace cosine threshold with multi-reference consensus
    # and outlier rejection so weak/side hits do not mislabel visitors.
    face_match_threshold: float = Field(default=0.55, ge=0.30, le=0.95)
    face_match_margin: float = Field(default=0.06, ge=0.0, le=0.30)
    # Anonymous faces stay available in Unknown Visitor Review until an operator
    # names or ignores them. The record cap keeps SD-card usage bounded.
    anonymous_identity_retention_hours: int = Field(default=720, ge=1, le=720)
    anonymous_identity_max_records: int = Field(default=4000, ge=100, le=50000)
    ignored_identity_retention_days: int = Field(default=30, ge=1, le=3650)
    # Backfill faces from saved event snapshots, including people whose head was
    # at the frame edge when the live track started. Bounded for Pi CPU safety.
    event_face_scan_enabled: bool = True
    event_face_scan_interval_seconds: int = Field(default=30, ge=10, le=3600)
    event_face_scan_batch_size: int = Field(default=16, ge=1, le=50)
    event_face_scan_lookback_days: int = Field(default=7, ge=1, le=90)
    event_face_scan_min_age_seconds: int = Field(default=10, ge=0, le=3600)
    # A person shorter than this (in snapshot pixels) yields a face too small
    # to identify; the event is marked scanned without loading the image.
    event_face_scan_min_person_height: int = Field(default=160, ge=32, le=2000)

class HealthConfig(BaseModel):
    """Unattended-site watchdog and proactive alerting."""
    watchdog_enabled: bool = True
    check_interval_seconds: int = Field(default=15, ge=5, le=300)
    camera_offline_seconds: int = Field(default=10, ge=10, le=3600)
    camera_re_alert_seconds: int = Field(default=1800, ge=60, le=86400)
    disk_alert_percent: int = Field(default=85, ge=10, le=100)
    disk_re_alert_seconds: int = Field(default=3600, ge=60, le=86400)
    low_disk_clip_pause_percent: int = Field(default=92, ge=10, le=100)
    thermal_alert_celsius: float = Field(default=79.0, ge=40, le=110)
    thermal_re_alert_seconds: int = Field(default=900, ge=60, le=86400)
    hailo_alert_enabled: bool = True


class StorageConfig(BaseModel):
    snapshot_directory: str = os.path.join(DATA_DIR, "snapshots")
    retention_days: int = Field(default=30, ge=1, le=3650)
    max_disk_usage_percent: int = Field(default=80, ge=10, le=95)

    @model_validator(mode='after')
    def resolve_snapshot_directory(self):
        if not os.path.isabs(self.snapshot_directory):
            self.snapshot_directory = str((PROJECT_ROOT / self.snapshot_directory).resolve())
        return self

class EmailConfig(BaseModel):
    enabled: bool = False
    smtp_host: str = ""
    smtp_port: int = 587
    use_tls: bool = True
    username: str = ""
    password: str = ""
    sender: str = ""
    recipients: List[str] = Field(default_factory=list)
    portal_url: str = ""

class TelegramConfig(BaseModel):
    enabled: bool = False
    bot_token: str = ""
    chat_id: str = ""
    commands_enabled: bool = False

class NotificationDeduplicationConfig(BaseModel):
    enabled: bool = True
    cooldown_seconds: int = 60

class EmailScheduleConfig(BaseModel):
    enabled: bool = True
    start: str = Field(default="06:00", pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")
    end: str = Field(default="21:00", pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")
    batch_size: int = Field(default=5, ge=2, le=20)
    max_wait_seconds: int = Field(default=300, ge=10, le=600)


class NotificationGroupingConfig(BaseModel):
    enabled: bool = True
    window_seconds: int = 10

class UnknownPersonAlertConfig(BaseModel):
    """Spam control for people who are not a recognized known person."""
    enabled: bool = True
    # Wait briefly for face/body identification before sending, so known staff
    # are not announced as unknown during the first frames of a track.
    identity_grace_seconds: float = Field(default=4.0, ge=0, le=60)
    # In cameras without zones/tripwires, ignore very short pass-through detections.
    min_duration_seconds: float = Field(default=2.0, ge=0, le=300)
    # At most one non-zone unknown-person notification per camera in this window (default 15m).
    cooldown_seconds: int = Field(default=900, ge=0, le=86400)

class MqttConfig(BaseModel):
    enabled: bool = False
    broker: str = ""
    port: int = 1883
    topic_prefix: str = "edge_rtsp"
    username: str = ""
    password: str = ""

class WebhookConfig(BaseModel):
    enabled: bool = False
    url: str = ""
    auth_header: str = ""

class NotificationsConfig(BaseModel):
    deduplication: NotificationDeduplicationConfig = Field(default_factory=NotificationDeduplicationConfig)
    grouping: NotificationGroupingConfig = Field(default_factory=NotificationGroupingConfig)
    email_schedule: EmailScheduleConfig = Field(default_factory=EmailScheduleConfig)
    unknown_person: UnknownPersonAlertConfig = Field(default_factory=UnknownPersonAlertConfig)
    email: EmailConfig = Field(default_factory=EmailConfig)
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)
    mqtt: MqttConfig = Field(default_factory=MqttConfig)
    webhook: WebhookConfig = Field(default_factory=WebhookConfig)

class SessionConfig(BaseModel):
    email_mfa_enabled: bool = False
    failed_login_email_enabled: bool = False
    auto_logout_minutes: int = Field(default=30, ge=1, le=1440)
    logout_countdown_visible: bool = Field(default=True)
    dashboard_brand: str = Field(default="SCANALITIX EDGE AI")
    dashboard_tagline: str = Field(default="Keeping an Eye on Every Move that Matters")

class AppConfig(BaseModel):
    site: SiteConfig = Field(default_factory=SiteConfig)
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    cameras: List[CameraConfig] = Field(default_factory=list)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    
    # ── Active Models (features) ──────────────────────────────────────────────
    # List of model IDs from the registry that are currently active.
    # When a model is active, it runs detection and triggers alerts.
    active_models: List[str] = Field(default_factory=lambda: ["person_vehicle"])
    
    # Per-model configuration overrides
    model_configs: Dict[str, ModelFeatureConfig] = Field(default_factory=dict)
    
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    health: HealthConfig = Field(default_factory=HealthConfig)
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    security_mode: Literal['away', 'home', 'night'] = 'away'

    @model_validator(mode='after')
    def validate_cameras(self):
        from app.ai.model_registry import MODEL_REGISTRY
        valid_models = set(MODEL_REGISTRY.keys())
        unknown = (set(self.active_models) | set(self.model_configs)) - valid_models
        for camera in self.cameras:
            unknown |= set(camera.model_ids or []) - valid_models
        if unknown:
            import logging
            logging.getLogger("app.core.config").warning(f"Ignoring unknown/deprecated model IDs: {unknown}")
            self.active_models = [m for m in self.active_models if m in valid_models]
            self.model_configs = {k: v for k, v in self.model_configs.items() if k in valid_models}
            for camera in self.cameras:
                if camera.model_ids:
                    camera.model_ids = [m for m in camera.model_ids if m in valid_models]

        ids = [c.id for c in self.cameras]
        if len(ids) != len(set(ids)):
            raise ValueError('Camera IDs must be unique')
        for camera in self.cameras:
            for zone in camera.zones:
                if len(zone.points) < 3 or any(len(p) != 2 for p in zone.points):
                    raise ValueError('Zones require at least three [x, y] points')
            for tw in camera.tripwires:
                if len(tw.line) != 2 or any(len(p) != 2 for p in tw.line):
                    raise ValueError('Tripwires require exactly two [x, y] endpoints')
        return self

def load_config(path: str = None) -> AppConfig:
    if path is None:
        path = CONFIG_PATH
        
    if not os.path.exists(path):
        default_path = str(PROJECT_ROOT / 'config/default_config.yaml')
        if os.path.exists(default_path) and os.path.abspath(path) != os.path.abspath(default_path):
            with open(default_path, 'r', encoding='utf-8') as f:
                yaml_data = reveal_config_secrets(yaml.safe_load(f) or {})
            return AppConfig(**yaml_data)
        return AppConfig()
    
    with open(path, 'r', encoding='utf-8') as f:
        yaml_data = reveal_config_secrets(yaml.safe_load(f) or {})
        
    return AppConfig(**yaml_data)

# Singleton configuration instance
settings = load_config()
