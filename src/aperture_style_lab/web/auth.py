"""Optional PIN authentication & HttpOnly signed session cookies for LAN / mobile access."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import Request, Response

SESSION_COOKIE_NAME = "aw_lab_session"
_PIN_RE = re.compile(r"^\d{4,6}$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def load_dotenv_into_dict(dotenv_path: Path) -> dict[str, str]:
    """Parse a minimal KEY=VALUE .env file without external dependencies."""
    parsed: dict[str, str] = {}
    if not dotenv_path.is_file():
        return parsed
    try:
        text = dotenv_path.read_text(encoding="utf-8")
    except Exception:
        return parsed
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


def resolve_pin_config(
    project_root: Path,
    *,
    explicit_pin: Optional[str] = None,
    explicit_bypass_local: Optional[bool] = None,
) -> tuple[Optional[str], bool]:
    """Resolve effective (pin, bypass_local) from args > OS env > project .env."""
    env_file = load_dotenv_into_dict(project_root / ".env")

    def _get(name: str) -> Optional[str]:
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            return val.strip()
        fval = env_file.get(name)
        if fval is not None and fval.strip() != "":
            return fval.strip()
        return None

    pin = explicit_pin.strip() if isinstance(explicit_pin, str) and explicit_pin.strip() else None
    if pin is None and explicit_pin is None:
        pin = _get("APERTURE_MOBILE_PIN") or _get("APERTURE_PIN")

    if explicit_bypass_local is not None:
        bypass_local = bool(explicit_bypass_local)
    else:
        req_local = (_get("APERTURE_PIN_REQUIRE_LOCAL") or "").lower() in ("1", "true", "yes", "on")
        bypass_env = _get("APERTURE_PIN_BYPASS_LOCAL")
        if req_local:
            bypass_local = False
        elif bypass_env is not None:
            bypass_local = bypass_env.lower() not in ("0", "false", "no", "off")
        else:
            bypass_local = True

    return pin, bypass_local


def validate_pin_format(pin: str) -> str:
    cleaned = (pin or "").strip()
    if not _PIN_RE.match(cleaned):
        raise ValueError("PIN must be 4 to 6 numeric digits (e.g. '1234' or '246810').")
    return cleaned


def is_direct_loopback(request: Request) -> bool:
    """Return True only when the request comes directly from localhost (not tunneled/proxied)."""
    # Proxied external traffic (Cloudflare Tunnel, nginx, Tailscale Funnel) carries forwarding headers.
    cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
    if cf_ip and cf_ip not in _LOOPBACK_HOSTS:
        return False
    xff = (request.headers.get("x-forwarded-for") or "").strip()
    if xff:
        first_hop = xff.split(",")[0].strip()
        if first_hop not in _LOOPBACK_HOSTS:
            return False
    x_real = (request.headers.get("x-real-ip") or "").strip()
    if x_real and x_real not in _LOOPBACK_HOSTS:
        return False

    host = (request.client.host if request.client else "") or ""
    return host in _LOOPBACK_HOSTS


def client_ip_key(request: Request) -> str:
    for hdr in ("cf-connecting-ip", "x-forwarded-for", "x-real-ip"):
        val = (request.headers.get(hdr) or "").strip()
        if val:
            return val.split(",")[0].strip()
    return (request.client.host if request.client else "unknown") or "unknown"


class PinAuthManager:
    """Handles optional 4-6 digit PIN lock, brute-force throttle, and HttpOnly HMAC cookies."""

    def __init__(
        self,
        pin: Optional[str] = None,
        *,
        bypass_local: bool = True,
        secret_key: Optional[bytes] = None,
        session_ttl_sec: int = 30 * 24 * 3600,
        max_failures_per_min: int = 10,
    ) -> None:
        self._pin: Optional[str] = validate_pin_format(pin) if pin else None
        self.bypass_local = bool(bypass_local)
        self.session_ttl_sec = int(session_ttl_sec)
        self.max_failures_per_min = int(max_failures_per_min)
        raw_secret = secret_key if secret_key is not None else secrets.token_bytes(32)
        # Bind signing key to current PIN so changing PIN immediately invalidates old cookies
        self._key = hmac.new(raw_secret, (self._pin or "").encode("utf-8"), hashlib.sha256).digest()
        self._lock = threading.Lock()
        self._failures: dict[str, list[float]] = {}

    @property
    def enabled(self) -> bool:
        return self._pin is not None

    @property
    def pin_length(self) -> int:
        return len(self._pin) if self._pin else 0

    def is_request_bypassed(self, request: Request) -> bool:
        if not self.enabled:
            return True
        if self.bypass_local and is_direct_loopback(request):
            return True
        return False

    def is_authenticated(self, request: Request) -> bool:
        if self.is_request_bypassed(request):
            return True
        token = request.cookies.get(SESSION_COOKIE_NAME)
        return self.verify_token(token)

    def auth_status(self, request: Request) -> dict[str, object]:
        bypassed = self.is_request_bypassed(request)
        authed = bypassed or self.verify_token(request.cookies.get(SESSION_COOKIE_NAME))
        return {
            "pin_enabled": self.enabled,
            "pin_length": self.pin_length,
            "local_bypass": self.enabled and bypassed,
            "required": self.enabled and not bypassed,
            "authenticated": authed,
        }

    def check_rate_limit(self, ip_key: str) -> bool:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            arr = [ts for ts in self._failures.get(ip_key, []) if ts >= cutoff]
            self._failures[ip_key] = arr
            return len(arr) < self.max_failures_per_min

    def record_failure(self, ip_key: str) -> None:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            arr = [ts for ts in self._failures.get(ip_key, []) if ts >= cutoff]
            arr.append(now)
            self._failures[ip_key] = arr

    def clear_failures(self, ip_key: str) -> None:
        with self._lock:
            self._failures.pop(ip_key, None)

    def verify_pin(self, candidate_pin: str) -> bool:
        if not self._pin:
            return True
        return hmac.compare_digest((candidate_pin or "").strip(), self._pin)

    def issue_token(self) -> str:
        exp = int(time.time()) + self.session_ttl_sec
        nonce = secrets.token_hex(12)
        payload = f"{exp}.{nonce}"
        sig = hmac.new(self._key, payload.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{payload}.{sig}"

    def verify_token(self, token: Optional[str]) -> bool:
        if not self._pin:
            return True
        if not token or token.count(".") != 2:
            return False
        exp_str, nonce, sig = token.split(".", 2)
        if not exp_str.isdigit() or not nonce or not sig:
            return False
        if int(exp_str) < int(time.time()):
            return False
        payload = f"{exp_str}.{nonce}"
        expected = hmac.new(self._key, payload.encode("ascii"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)

    def set_session_cookie(self, request: Request, response: Response) -> None:
        is_https = (
            request.url.scheme == "https"
            or (request.headers.get("x-forwarded-proto") or "").lower() == "https"
        )
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=self.issue_token(),
            max_age=self.session_ttl_sec,
            httponly=True,
            samesite="lax",
            secure=is_https,
            path="/",
        )

    def clear_session_cookie(self, response: Response) -> None:
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
