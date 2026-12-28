"""Per-user BYO Gemini API key storage backed by GCP Secret Manager (or local RAM)."""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from abc import ABC, abstractmethod

BYO_SECRET_PREFIX = "pdc-byo-"


def derive_byo_secret_id(session_secret: str, user_id: str) -> str:
    digest = hmac.new(
        session_secret.encode("utf-8"),
        user_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:24]
    secret_id = f"{BYO_SECRET_PREFIX}{digest}"
    assert_byo_secret_id(secret_id)
    return secret_id


def assert_byo_secret_id(secret_id: str) -> None:
    """Hard guardrail ensuring BYO routes can never touch admin secrets."""
    if not secret_id.startswith(BYO_SECRET_PREFIX):
        raise ValueError(
            f"Refusing to access non-BYO secret ID '{secret_id}'. "
            f"Must start with '{BYO_SECRET_PREFIX}'."
        )


def validate_api_key_format(api_key: str) -> str:
    cleaned = api_key.strip()
    if len(cleaned) < 20 or len(cleaned) > 200 or any(ch.isspace() for ch in cleaned):
        raise ValueError(
            "Invalid API key format. Expected 20–200 characters with no whitespace."
        )
    return cleaned


def mask_api_key(api_key: str) -> str:
    cleaned = api_key.strip()
    if len(cleaned) <= 8:
        return "••••"
    return f"{cleaned[:4]}•••••{cleaned[-3:]}"


class BYOSecretLimitError(RuntimeError):
    """Raised when the maximum number of concurrent BYO secrets is reached."""


class BYOKeyStore(ABC):
    backend_name: str

    def __init__(self, session_secret: str, ttl_seconds: int, max_secrets: int) -> None:
        self.session_secret = session_secret
        self.ttl_seconds = ttl_seconds
        self.max_secrets = max_secrets

    def _secret_id_for_user(self, user_id: str) -> str:
        secret_id = derive_byo_secret_id(self.session_secret, user_id)
        assert_byo_secret_id(secret_id)
        return secret_id

    @abstractmethod
    def save_key(self, user_id: str, api_key: str) -> str:
        """Store or replace the user's BYO API key; returns masked hint."""

    @abstractmethod
    def get_key(self, user_id: str) -> str | None:
        """Retrieve plaintext key in RAM for a single Gemini call, or None."""

    @abstractmethod
    def delete_key(self, user_id: str) -> None:
        """Immediately delete the user's BYO secret."""


class LocalMemoryBYOStore(BYOKeyStore):
    """Server-side RAM-only BYO key store for offline local development."""

    backend_name = "local_memory"

    def __init__(self, session_secret: str, ttl_seconds: int, max_secrets: int) -> None:
        super().__init__(session_secret, ttl_seconds, max_secrets)
        self._lock = threading.Lock()
        self._items: dict[str, tuple[str, float]] = {}

    def _purge_expired_locked(self) -> None:
        now = time.time()
        expired = [k for k, (_, exp) in self._items.items() if exp <= now]
        for k in expired:
            del self._items[k]

    def save_key(self, user_id: str, api_key: str) -> str:
        cleaned = validate_api_key_format(api_key)
        secret_id = self._secret_id_for_user(user_id)
        with self._lock:
            self._purge_expired_locked()
            if secret_id not in self._items and len(self._items) >= self.max_secrets:
                raise BYOSecretLimitError(
                    f"Maximum active BYO key limit ({self.max_secrets}) reached. "
                    "Please try again later or ask the admin to free slots."
                )
            self._items[secret_id] = (cleaned, time.time() + self.ttl_seconds)
        return mask_api_key(cleaned)

    def get_key(self, user_id: str) -> str | None:
        secret_id = self._secret_id_for_user(user_id)
        with self._lock:
            self._purge_expired_locked()
            entry = self._items.get(secret_id)
            return entry[0] if entry else None

    def delete_key(self, user_id: str) -> None:
        secret_id = self._secret_id_for_user(user_id)
        with self._lock:
            self._items.pop(secret_id, None)


class GCPSecretManagerBYOStore(BYOKeyStore):
    """GCP Secret Manager-backed BYO key store with native TTL auto-expiry."""

    backend_name = "gcp_secret_manager"

    def __init__(
        self,
        *,
        project_id: str,
        session_secret: str,
        ttl_seconds: int,
        max_secrets: int,
        client: object | None = None,
    ) -> None:
        super().__init__(session_secret, ttl_seconds, max_secrets)
        if not project_id:
            raise ValueError("GCP_PROJECT_ID is required when BYO_SECRET_BACKEND=gcp.")
        self.project_id = project_id
        self._parent = f"projects/{project_id}"
        if client is not None:
            self._client = client
        else:
            from google.cloud import secretmanager

            self._client = secretmanager.SecretManagerServiceClient()

    def _secret_name(self, user_id: str) -> tuple[str, str]:
        secret_id = self._secret_id_for_user(user_id)
        assert_byo_secret_id(secret_id)
        return secret_id, f"{self._parent}/secrets/{secret_id}"

    @staticmethod
    def _is_not_found(exc: Exception) -> bool:
        try:
            from google.api_core.exceptions import NotFound

            if isinstance(exc, NotFound):
                return True
        except Exception:
            pass
        return exc.__class__.__name__ == "NotFound"

    def _count_active_byo_secrets(self) -> int:
        results = self._client.list_secrets(  # type: ignore[attr-defined]
            request={"parent": self._parent, "filter": f"name:{BYO_SECRET_PREFIX}"}
        )
        return sum(1 for _ in results)

    def save_key(self, user_id: str, api_key: str) -> str:
        cleaned = validate_api_key_format(api_key)
        secret_id, secret_name = self._secret_name(user_id)

        exists = True
        try:
            self._client.get_secret(request={"name": secret_name})  # type: ignore[attr-defined]
        except Exception as exc:
            if self._is_not_found(exc):
                exists = False
            else:
                raise

        if not exists:
            if self._count_active_byo_secrets() >= self.max_secrets:
                raise BYOSecretLimitError(
                    f"Maximum active BYO key limit ({self.max_secrets}) reached. "
                    "Unused keys expire automatically after 24 hours."
                )
            self._client.create_secret(  # type: ignore[attr-defined]
                request={
                    "parent": self._parent,
                    "secret_id": secret_id,
                    "secret": {
                        "replication": {"automatic": {}},
                        "ttl": f"{self.ttl_seconds}s",
                    },
                }
            )

        self._client.add_secret_version(  # type: ignore[attr-defined]
            request={
                "parent": secret_name,
                "payload": {"data": cleaned.encode("utf-8")},
            }
        )
        return mask_api_key(cleaned)

    def get_key(self, user_id: str) -> str | None:
        _, secret_name = self._secret_name(user_id)
        try:
            response = self._client.access_secret_version(  # type: ignore[attr-defined]
                request={"name": f"{secret_name}/versions/latest"}
            )
            return response.payload.data.decode("utf-8").strip()
        except Exception as exc:
            if self._is_not_found(exc):
                return None
            raise

    def delete_key(self, user_id: str) -> None:
        _, secret_name = self._secret_name(user_id)
        try:
            self._client.delete_secret(request={"name": secret_name})  # type: ignore[attr-defined]
        except Exception as exc:
            if self._is_not_found(exc):
                return None
            raise


def build_byo_key_store(settings) -> BYOKeyStore:
    if settings.byo_secret_backend == "gcp":
        return GCPSecretManagerBYOStore(
            project_id=settings.gcp_project_id,
            session_secret=settings.session_secret,
            ttl_seconds=settings.byo_secret_ttl_seconds,
            max_secrets=settings.max_byo_secrets,
        )
    return LocalMemoryBYOStore(
        session_secret=settings.session_secret,
        ttl_seconds=settings.byo_secret_ttl_seconds,
        max_secrets=settings.max_byo_secrets,
    )
