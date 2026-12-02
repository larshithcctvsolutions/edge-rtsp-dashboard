export const SITE_NAME = "SCANALITIX EDGE AI";
export const LOGIN_TAGLINE = "Keeping an Eye on Every Move that Matters";
export const DEFAULT_SESSION_TIMEOUT_MIN = 30;
export const STORAGE_KEY_TOKEN = "token";
export const STORAGE_KEY_SIDEBAR_COLLAPSED = "lcs_sidebar_collapsed";
export const STORAGE_KEY_ALERT_SOUND_MUTED = "alert_sound_muted";
export const STORAGE_KEY_LAST_ACTIVITY_TS = "lcs_last_activity_ts";
export const STORAGE_KEY_SESSION_EXPIRY_TS = "lcs_session_expiry_ts";
export const WS_EVENT_PREFIX = "lcs:";
export const CHIME_EVENT_IDS_LIMIT = 200;
export const UNSET_AUTO_LOGOUT_MIN = 0;
export const SESSION_VERIFY_TIMEOUT_MS = 3500;
export const INACTIVITY_CHECK_INTERVAL_MS = 10000;
export const UNAUTH_EVENT_NAME = "auth:unauthorized";
export const PLAY_ALERT_EVENT_NAME = "play_alert_chime";
export const CONFIG_UPDATED_EVENT_NAME = "config_updated";
export const MIN_SESSION_TIMEOUT_MIN = 1;
export const MAX_SESSION_TIMEOUT_MIN = 1440;
export const DEFAULT_SIDEBAR_WIDTH_PX = 240;

/** Same-origin media requests authenticate with the HttpOnly session cookie. */
export function getMediaUrl(url) {
  return url || "";
}

/**
 * Builds a valid snapshot endpoint URL with session authentication.
 */
export function getSnapshotUrl(path) {
  if (!path) return "";
  const cleaned = String(path).replace(/^\/+/, "");
  const base = cleaned.startsWith("api/v1/snapshots/")
    ? `/${cleaned}`
    : `/api/v1/snapshots/${cleaned}`;
  return getMediaUrl(base);
}
