"""Error tracking with Sentry. Off unless the `SENTRY_DSN` environment variable is set.

What is sent: the error, its stack trace (without local variables), the route and the
release. What is never sent: request headers such as `Authorization`, cookies, request
bodies, query strings (they carry the person's position), IP addresses, email addresses
and the database URL. `scrub` enforces this on every event, breadcrumb and trace.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any

# A low share of requests is traced for latency; every error is still reported.
DEFAULT_TRACES_SAMPLE_RATE = 0.05

FILTERED = "[Filtered]"
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
# postgres://user:password@host/db and similar: hide everything before the "@".
_URL_CREDENTIALS = re.compile(r"(\w+://)[^/\s@]+@")
# Query strings: "?lat=40.1&lon=-74.2" -> "?[Filtered]".
_QUERY = re.compile(r"\?[^\s\"'?]*=[^\s\"']*")
# Keys whose values are dropped whole. "query" covers query strings in trace data.
_SECRET_KEYS = (
    "authorization",
    "cookie",
    "token",
    "password",
    "secret",
    "database_url",
    "query",
    "email",
)


def _secret_values() -> list[str]:
    """Values that must never leave the server, read from the environment."""
    return [v for k in ("DATABASE_URL",) if (v := os.environ.get(k))]


def _clean_text(text: str, secrets: list[str]) -> str:
    for value in secrets:
        text = text.replace(value, FILTERED)
    text = _URL_CREDENTIALS.sub(r"\1" + FILTERED + "@", text)
    text = _QUERY.sub("?" + FILTERED, text)
    return _EMAIL.sub(FILTERED, text)


def _clean(value: Any, secrets: list[str]) -> Any:
    if isinstance(value, str):
        return _clean_text(value, secrets)
    if isinstance(value, Mapping):
        return {
            k: FILTERED
            if isinstance(k, str) and any(s in k.lower() for s in _SECRET_KEYS)
            else _clean(v, secrets)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [_clean(v, secrets) for v in value]
    return value


def scrub(event: dict[str, Any], _hint: Any = None) -> dict[str, Any]:
    """Remove personal data and secrets from an event, transaction or breadcrumb."""
    event.pop("user", None)
    request = event.get("request")
    if isinstance(request, dict):
        for key in ("headers", "cookies", "data", "query_string", "env"):
            request.pop(key, None)
    for frame_list in _frames(event):
        for frame in frame_list:
            frame.pop("vars", None)
    return _clean(event, _secret_values())


def _frames(event: dict[str, Any]) -> list[list[dict[str, Any]]]:
    found = []
    for exc in (event.get("exception") or {}).get("values") or []:
        found.append((exc.get("stacktrace") or {}).get("frames") or [])
    for thread in (event.get("threads") or {}).get("values") or []:
        found.append((thread.get("stacktrace") or {}).get("frames") or [])
    return found


def sentry_options(env: Mapping[str, str]) -> dict[str, Any] | None:
    """Options for `sentry_sdk.init`, or None when `SENTRY_DSN` is not set."""
    dsn = env.get("SENTRY_DSN", "").strip()
    if not dsn:
        return None
    environment = env.get("SENTRY_ENVIRONMENT") or (
        "production" if env.get("FLY_APP_NAME") else "development"
    )
    return {
        "dsn": dsn,
        "environment": environment,
        "release": env.get("SENTRY_RELEASE") or None,
        "traces_sample_rate": float(
            env.get("SENTRY_TRACES_SAMPLE_RATE") or DEFAULT_TRACES_SAMPLE_RATE
        ),
        "send_default_pii": False,
        "include_local_variables": False,
        "max_request_body_size": "never",
        "before_send": scrub,
        "before_send_transaction": scrub,
        "before_breadcrumb": scrub,
    }


def init_sentry(env: Mapping[str, str] | None = None) -> bool:
    """Start Sentry if a DSN is configured. Returns whether it was started."""
    options = sentry_options(os.environ if env is None else env)
    if options is None:
        return False
    import sentry_sdk

    sentry_sdk.init(**options)
    return True
