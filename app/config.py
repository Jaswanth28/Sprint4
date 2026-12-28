"""Environment-backed runtime configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from fastapi import Request

AuthProviderType = Literal["local", "firebase"]
BYOSecretBackendType = Literal["local", "gcp"]
StorageBackendType = Literal["sqlite", "firestore"]


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int, minimum: int = 0) -> int:
    if value is None or not value.strip():
        return default
    parsed = int(value.strip())
    return max(minimum, parsed)


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    session_secret: str = "dev-insecure-session-secret-change-me"
    auth_provider: AuthProviderType = "local"
    firebase_web_api_key: str = ""
    gcp_project_id: str = ""
    byo_secret_backend: BYOSecretBackendType = "local"
    byo_secret_ttl_seconds: int = 86400
    max_byo_secrets: int = 25
    per_user_total_limit: int = 10
    per_ip_total_limit: int = 20
    global_total_limit: int = 150
    rate_limit_per_minute: int = 3
    max_registered_users: int = 50
    session_idle_timeout_minutes: int = 30
    admin_contact: str = "admin@example.com"
    demo_access_code: str = ""
    database_path: str = "data/post_discharge.db"
    storage_backend: StorageBackendType = "sqlite"
    firestore_database: str = "(default)"
    seed_demo_data: bool = True

    @property
    def demo_gate_required(self) -> bool:
        return bool(self.demo_access_code)

    @property
    def demo_accounts_enabled(self) -> bool:
        return self.auth_provider == "local" and self.seed_demo_data


def load_settings() -> Settings:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    auth_provider_raw = os.getenv("AUTH_PROVIDER", "local").strip().lower()
    if auth_provider_raw not in {"local", "firebase"}:
        raise ValueError(f"Unsupported AUTH_PROVIDER: {auth_provider_raw}")

    byo_backend_raw = os.getenv("BYO_SECRET_BACKEND", "local").strip().lower()
    if byo_backend_raw not in {"local", "gcp"}:
        raise ValueError(f"Unsupported BYO_SECRET_BACKEND: {byo_backend_raw}")

    storage_backend_raw = os.getenv("STORAGE_BACKEND", "sqlite").strip().lower()
    if storage_backend_raw not in {"sqlite", "firestore"}:
        raise ValueError(f"Unsupported STORAGE_BACKEND: {storage_backend_raw}")

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        or "gemini-3.5-flash-lite",
        session_secret=os.getenv(
            "SESSION_SECRET", "dev-insecure-session-secret-change-me"
        ).strip()
        or "dev-insecure-session-secret-change-me",
        auth_provider=auth_provider_raw,  # type: ignore[arg-type]
        firebase_web_api_key=os.getenv("FIREBASE_WEB_API_KEY", "").strip(),
        gcp_project_id=os.getenv("GCP_PROJECT_ID", "").strip(),
        byo_secret_backend=byo_backend_raw,  # type: ignore[arg-type]
        byo_secret_ttl_seconds=_parse_int(
            os.getenv("BYO_SECRET_TTL_SECONDS"), 86400, minimum=300
        ),
        max_byo_secrets=_parse_int(os.getenv("MAX_BYO_SECRETS"), 25, minimum=1),
        per_user_total_limit=_parse_int(
            os.getenv("PER_USER_TOTAL_LIMIT"), 10, minimum=1
        ),
        per_ip_total_limit=_parse_int(
            os.getenv("PER_IP_TOTAL_LIMIT"), 20, minimum=1
        ),
        global_total_limit=_parse_int(
            os.getenv("GLOBAL_TOTAL_LIMIT"), 150, minimum=1
        ),
        rate_limit_per_minute=_parse_int(
            os.getenv("RATE_LIMIT_PER_MINUTE"), 3, minimum=1
        ),
        max_registered_users=_parse_int(
            os.getenv("MAX_REGISTERED_USERS"), 50, minimum=1
        ),
        session_idle_timeout_minutes=_parse_int(
            os.getenv("SESSION_IDLE_TIMEOUT_MINUTES"), 30, minimum=1
        ),
        admin_contact=os.getenv("ADMIN_CONTACT", "admin@example.com").strip()
        or "admin@example.com",
        demo_access_code=os.getenv("DEMO_ACCESS_CODE", "").strip(),
        database_path=os.getenv("DATABASE_PATH", "data/post_discharge.db").strip()
        or "data/post_discharge.db",
        storage_backend=storage_backend_raw,  # type: ignore[arg-type]
        firestore_database=os.getenv("FIRESTORE_DATABASE", "(default)").strip()
        or "(default)",
        seed_demo_data=_parse_bool(os.getenv("SEED_DEMO_DATA"), True),
    )


def is_https_request(request: Request) -> bool:
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    if forwarded_proto:
        return forwarded_proto.split(",")[0].strip().lower() == "https"
    return request.url.scheme.lower() == "https"


def get_client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for", "")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"
