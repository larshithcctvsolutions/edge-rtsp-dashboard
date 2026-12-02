from fastapi import APIRouter, Depends, HTTPException, status, Response, Request
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
from datetime import datetime, timedelta, timezone
import jwt
import os
import threading
import time
import secrets
import asyncio
import smtplib
import ssl
from hashlib import sha256
from email.message import EmailMessage
from app.core.config import settings
from app.core.audit import audit, trusted_client_ip, rate_limit_key

try:
    from slowapi import Limiter
    auth_limiter = Limiter(key_func=rate_limit_key)
except ImportError:
    auth_limiter = None

def _is_testing() -> bool:
    import sys
    return (
        "unittest" in sys.modules
        or "pytest" in sys.modules
        or os.getenv("TESTING", "").lower() in ("true", "1")
        or os.getenv("CI", "").lower() in ("true", "1")
    )

def _rate_limit_login(rule):
    def decorator(fn):
        if auth_limiter is not None and not _is_testing():
            return auth_limiter.limit(rule)(fn)
        return fn
    return decorator

SECRET_KEY = os.getenv("JWT_SECRET", "")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = max(5, int(os.getenv("SESSION_TTL_MINUTES", "720")))

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="api/v1/auth/login", auto_error=False)
router = APIRouter()

# Credentials are supplied by the operator.
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")

# ── Session registry ────────────────────────────────────────────────────────
# Tokens are only valid while their jti is present here, so logout and a
# service restart revoke outstanding tokens instead of leaving them usable
# for the full token lifetime.
_sessions = {}
_sessions_lock = threading.Lock()
MAX_ACTIVE_SESSIONS = max(1, int(os.getenv("MAX_ACTIVE_SESSIONS", "10")))

# ── Login brute-force protection ────────────────────────────────────────────
LOGIN_MAX_FAILURES = max(1, int(os.getenv("LOGIN_MAX_FAILURES", "5")))
LOGIN_WINDOW_SECONDS = max(30, int(os.getenv("LOGIN_WINDOW_SECONDS", "300")))
LOGIN_LOCKOUT_SECONDS = max(30, int(os.getenv("LOGIN_LOCKOUT_SECONDS", "300")))

_login_failures = {}
_login_locked_until = {}
_login_guard = threading.Lock()
_email_codes = {}
_trusted_devices = {}
_email_guard = threading.Lock()
_last_failed_login_email = float("-inf")
OTP_TTL_SECONDS = 300


class EmailCode(BaseModel):
    challenge: str
    code: str
    trust_device: bool = False


TRUST_COOKIE = "__Host-edge_trusted"


def _trust_digest(value):
    return sha256(value.encode()).digest()


def _is_trusted_device(request):
    value = request.cookies.get(TRUST_COOKIE)
    if not value:
        return False
    with _email_guard:
        return _trusted_devices.get(_trust_digest(value), 0) > time.time()


def _trust_device(response):
    now = datetime.now()
    expires = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    token = secrets.token_urlsafe(32)
    with _email_guard:
        for key in [key for key, expiry in _trusted_devices.items() if expiry <= now.timestamp()]:
            _trusted_devices.pop(key)
        if len(_trusted_devices) >= 32:
            _trusted_devices.pop(next(iter(_trusted_devices)))
        _trusted_devices[_trust_digest(token)] = expires
    response.set_cookie(TRUST_COOKIE, token, max_age=max(1, int(expires - now.timestamp())),
                        httponly=True, secure=True, samesite="strict", path="/")


def clear_email_trust():
    with _email_guard:
        _trusted_devices.clear()
        _email_codes.clear()


def send_security_email(subject, message):
    config = settings.notifications.email
    recipient = config.username.strip() or config.sender.strip()
    if not config.smtp_host or not recipient:
        raise ValueError("Configure SMTP and the security mailbox in Notifications")
    host = config.smtp_host.strip()
    if host.lower() in ("smtp.google.com", "google.com", "gmail.com"):
        host = "smtp.gmail.com"
    msg = EmailMessage()
    msg["From"] = config.sender or recipient
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.set_content(f"{message}\n\nThis is an automated email. Please do not reply.")
    context = ssl.create_default_context()
    connection = (smtplib.SMTP(host, config.smtp_port, timeout=8) if config.use_tls
                  else smtplib.SMTP_SSL(host, config.smtp_port, timeout=8, context=context))
    with connection as server:
        if config.use_tls:
            server.starttls(context=context)
        if config.username:
            server.login(config.username, config.password)
        server.send_message(msg)


def _email_failed_login():
    global _last_failed_login_email
    if not settings.session.failed_login_email_enabled:
        return
    with _email_guard:
        now = time.monotonic()
        if now - _last_failed_login_email < 300:
            return
        _last_failed_login_email = now

    def send():
        try:
            send_security_email("SCANALITIX failed sign-in", "A sign-in attempt was rejected. Review the Audit Log for details.")
        except (OSError, ValueError):
            pass

    threading.Thread(target=send, name="FailedLoginEmail", daemon=True).start()


class Token(BaseModel):
    access_token: str
    token_type: str


def verify_password(plain_password, actual_password):
    return bool(actual_password) and secrets.compare_digest(plain_password.encode(), actual_password.encode())


def _prune_sessions(now: float):
    for jti, (expires_at, _username) in list(_sessions.items()):
        if expires_at <= now:
            _sessions.pop(jti, None)


def create_access_token(data: dict, expires_delta: timedelta = None):
    if expires_delta is None:
        expires_delta = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    expire = datetime.now(timezone.utc) + expires_delta
    jti = secrets.token_urlsafe(24)
    to_encode = data.copy()
    to_encode.update({"exp": expire, "iat": datetime.now(timezone.utc), "jti": jti})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    now = time.time()
    with _sessions_lock:
        _prune_sessions(now)
        while len(_sessions) >= MAX_ACTIVE_SESSIONS:
            oldest = min(_sessions, key=lambda key: _sessions[key][0])
            _sessions.pop(oldest, None)
        _sessions[jti] = (expire.timestamp(), str(data.get("sub", "")))
    return encoded_jwt


def revoke_token(token: str) -> bool:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM], options={"verify_exp": False})
    except jwt.PyJWTError:
        return False
    jti = payload.get("jti")
    if not jti:
        return False
    with _sessions_lock:
        return _sessions.pop(jti, None) is not None


def revoke_all_sessions():
    with _sessions_lock:
        _sessions.clear()
    clear_email_trust()


def active_session_count() -> int:
    now = time.time()
    with _sessions_lock:
        _prune_sessions(now)
        return len(_sessions)


def validate_auth_config():
    if len(SECRET_KEY) < 32 or len(ADMIN_PASSWORD) < 12:
        raise RuntimeError("Set JWT_SECRET (at least 32 characters) and ADMIN_PASSWORD (at least 12 characters) in .env")


def _login_key(request: Request, username: str) -> str:
    host = trusted_client_ip(request) or "unknown"
    return f"{host}|{username.lower()[:64]}"


def _login_allowed(key: str):
    now = time.time()
    with _login_guard:
        locked_until = _login_locked_until.get(key, 0)
        if locked_until > now:
            return False, int(locked_until - now) + 1
        if locked_until:
            _login_locked_until.pop(key, None)
        attempts = [stamp for stamp in _login_failures.get(key, ()) if now - stamp < LOGIN_WINDOW_SECONDS]
        _login_failures[key] = attempts
        return True, 0


def _record_login_failure(key: str):
    now = time.time()
    with _login_guard:
        attempts = [stamp for stamp in _login_failures.get(key, ()) if now - stamp < LOGIN_WINDOW_SECONDS]
        attempts.append(now)
        if len(attempts) >= LOGIN_MAX_FAILURES:
            _login_locked_until[key] = now + LOGIN_LOCKOUT_SECONDS
            _login_failures[key] = []
        else:
            _login_failures[key] = attempts
        if len(_login_failures) > 2048:
            _login_failures.pop(next(iter(_login_failures)), None)


def _clear_login_failures(key: str):
    with _login_guard:
        _login_failures.pop(key, None)
        _login_locked_until.pop(key, None)


def _token_from_request(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    cookie = request.cookies.get("edge_session", "")
    if cookie:
        return cookie
    return ""


async def get_current_user(request: Request, token: str = Depends(oauth2_scheme)):
    if hasattr(request, "state") and getattr(request.state, "user", None):
        return request.state.user
    token = token or _token_from_request(request)
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token or "", SECRET_KEY, algorithms=[ALGORITHM], options={"require": ["sub", "jti"], "verify_exp": False})
        username: str = payload.get("sub")
        jti: str = payload.get("jti")
        if not username or not jti:
            raise credentials_exception
    except jwt.PyJWTError:
        raise credentials_exception

    now = time.time()
    session_ttl = ACCESS_TOKEN_EXPIRE_MINUTES * 60
    with _sessions_lock:
        session = _sessions.get(jti)
        if session and session[0] <= now:
            _sessions.pop(jti, None)
            session = None
        elif session:
            # Sliding session: extend session expiry if remaining TTL is under 75%
            if session[0] - now < 0.75 * session_ttl:
                _sessions[jti] = (now + session_ttl, session[1])
    if not session or session[1] != username or username != ADMIN_USERNAME:
        raise credentials_exception

    return username


@router.post("/login")
@_rate_limit_login("10/minute")
async def login_for_access_token(request: Request, response: Response, form_data: OAuth2PasswordRequestForm = Depends()):
    validate_auth_config()
    key = _login_key(request, form_data.username)
    allowed, retry_after = _login_allowed(key)
    if not allowed:
        audit(request, "auth.login_locked", target=form_data.username[:64],
              details={"retry_after_seconds": retry_after}, username=form_data.username[:64])
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    username_ok = secrets.compare_digest(form_data.username.encode(), ADMIN_USERNAME.encode())
    password_ok = verify_password(form_data.password, ADMIN_PASSWORD)
    if not (username_ok and password_ok):
        _record_login_failure(key)
        _email_failed_login()
        print(f"[Auth] Failed login from {trusted_client_ip(request) or 'unknown'}")
        audit(request, "auth.login_failed", target=form_data.username[:64],
              details={"reason": "invalid_credentials"}, username=form_data.username[:64])
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    _clear_login_failures(key)
    if settings.session.email_mfa_enabled and not _is_trusted_device(request):
        challenge = secrets.token_urlsafe(32)
        code = f"{secrets.randbelow(1_000_000):06d}"
        try:
            await asyncio.to_thread(send_security_email, "SCANALITIX sign-in code",
                                    f"Your sign-in code is {code}. It expires in 5 minutes. If you did not request this, review your Audit Log.")
        except (OSError, ValueError):
            audit(request, "auth.otp_delivery_failed", target=ADMIN_USERNAME)
            raise HTTPException(503, "Could not send a sign-in code. Check SMTP credentials through the Pi console.")
        with _email_guard:
            now = time.monotonic()
            for expired in [key for key, value in _email_codes.items() if value[0] <= now]:
                _email_codes.pop(expired)
            while len(_email_codes) >= 32:
                _email_codes.pop(next(iter(_email_codes)))
            _email_codes[challenge] = (now + OTP_TTL_SECONDS, code, 5)
        response.headers["Cache-Control"] = "no-store"
        return {"challenge": challenge, "expires_in": OTP_TTL_SECONDS}

    return _issue_session(request, response, form_data.username)


@router.post("/otp", response_model=Token)
@_rate_limit_login("10/minute")
async def verify_email_code(request: Request, response: Response, body: EmailCode):
    with _email_guard:
        entry = _email_codes.get(body.challenge)
        if not settings.session.email_mfa_enabled or not entry or entry[0] <= time.monotonic():
            _email_codes.pop(body.challenge, None)
            raise HTTPException(401, "Code expired. Sign in again to request a new code.")
        expires, code, remaining = entry
        valid = secrets.compare_digest(code.encode(), body.code.encode())
        if valid or remaining <= 1:
            _email_codes.pop(body.challenge, None)
        else:
            _email_codes[body.challenge] = (expires, code, remaining - 1)
    if not valid:
        audit(request, "auth.otp_failed", target=ADMIN_USERNAME)
        _email_failed_login()
        raise HTTPException(401, "Incorrect sign-in code." if remaining > 1 else "Too many incorrect codes. Sign in again.")
    if body.trust_device:
        _trust_device(response)
        audit(request, "auth.device_trusted", username=ADMIN_USERNAME)
    return _issue_session(request, response, ADMIN_USERNAME)


def _issue_session(request, response, username):
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": username}, expires_delta=access_token_expires
    )
    audit(request, "auth.login", target=username[:64], username=username[:64])
    response.set_cookie("edge_session", access_token, httponly=True, samesite="lax",
                        secure=(request.url.scheme == "https"
                                or request.headers.get("x-forwarded-proto") == "https"
                                or os.getenv("COOKIE_SECURE", "false").lower() == "true"),
                        max_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60, path="/")
    response.headers["Cache-Control"] = "no-store"
    return {"access_token": access_token, "token_type": "bearer"}


@router.get("/verify")
async def verify_token(current_user: str = Depends(get_current_user)):
    auto_logout = getattr(getattr(settings, "session", None), "auto_logout_minutes", 30)
    return {"status": "ok", "user": current_user, "auto_logout_minutes": auto_logout}


@router.post("/logout")
async def logout(request: Request, response: Response):
    token = _token_from_request(request)
    if token:
        # Resolve the user before revoking so the trail names the session owner.
        try:
            payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM], options={"verify_exp": False})
            username = payload.get("sub")
        except jwt.PyJWTError:
            username = None
        audit(request, "auth.logout", username=username)
    revoke_token(token)
    response.delete_cookie("edge_session", path="/")
    response.headers["Cache-Control"] = "no-store"
    return {"status": "ok", "message": "Logged out successfully"}


@router.get("/session")
async def get_session_info():
    """Public session policy so the login page can show the logout countdown.

    Returns only the timeout policy, never the signed-in user.
    """
    session_cfg = getattr(settings, "session", None)
    return {
        "auto_logout_minutes": getattr(session_cfg, "auto_logout_minutes", 30),
        "logout_countdown_visible": getattr(session_cfg, "logout_countdown_visible", True),
    }
