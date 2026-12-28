"""Lifetime quota enforcement, burst rate limiting, and finish-in-flight semantics."""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections import deque
from dataclasses import dataclass

from app.config import Settings
from app.store import Store


class RateLimitExceededError(RuntimeError):
    """Raised when a user exceeds the per-minute burst limit."""


class CreditsExhaustedError(RuntimeError):
    """Raised before starting a new run when prototype credits are exhausted."""

    def __init__(self, reason: str, admin_contact: str) -> None:
        self.reason = reason
        self.admin_contact = admin_contact
        message = (
            f"Sorry, you have run out of demo credits ({reason}). "
            f"Please reach out to the admin ({admin_contact}) or add your own "
            "Gemini API key in BYO Settings to continue."
        )
        super().__init__(message)


@dataclass(frozen=True)
class QuotaAdmission:
    using_byo: bool
    user_used_before: int
    global_used_before: int
    ip_hash: str


def hash_ip(session_secret: str, ip_address: str) -> str:
    return hmac.new(
        session_secret.encode("utf-8"),
        ip_address.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:16]


class QuotaGuard:
    """Enforces burst rate limits and lifetime per-user/IP/global credit caps."""

    def __init__(self, settings: Settings, store: Store) -> None:
        self.settings = settings
        self.store = store
        self._lock = threading.Lock()
        self._burst_windows: dict[str, deque[float]] = {}

    def _check_burst_limit(self, user_id: str) -> None:
        now = time.monotonic()
        window_start = now - 60.0
        with self._lock:
            dq = self._burst_windows.setdefault(user_id, deque())
            while dq and dq[0] <= window_start:
                dq.popleft()
            if len(dq) >= self.settings.rate_limit_per_minute:
                raise RateLimitExceededError(
                    f"Rate limit exceeded ({self.settings.rate_limit_per_minute} AI calls/minute). "
                    "Please wait a moment and try again."
                )
            dq.append(now)

    def admit_run(
        self,
        *,
        user_id: str,
        db_user_used: int,
        cookie_user_used: int,
        client_ip: str,
        using_byo: bool,
    ) -> QuotaAdmission:
        """Check limits strictly BEFORE calling Gemini (allows in-flight runs to finish)."""
        self._check_burst_limit(user_id)
        ip_hash_val = hash_ip(self.settings.session_secret, client_ip)
        effective_user_used = max(db_user_used, cookie_user_used)
        global_used = self.store.get_usage("global")

        if using_byo:
            return QuotaAdmission(
                using_byo=True,
                user_used_before=effective_user_used,
                global_used_before=global_used,
                ip_hash=ip_hash_val,
            )

        ip_used = self.store.get_usage(f"ip:{ip_hash_val}")

        if effective_user_used >= self.settings.per_user_total_limit:
            raise CreditsExhaustedError(
                "personal quota reached", self.settings.admin_contact
            )
        if ip_used >= self.settings.per_ip_total_limit:
            raise CreditsExhaustedError(
                "network demo quota reached", self.settings.admin_contact
            )
        if global_used >= self.settings.global_total_limit:
            raise CreditsExhaustedError(
                "prototype global credit cap reached", self.settings.admin_contact
            )

        return QuotaAdmission(
            using_byo=False,
            user_used_before=effective_user_used,
            global_used_before=global_used,
            ip_hash=ip_hash_val,
        )

    def finalize_run(
        self,
        *,
        user_id: str,
        admission: QuotaAdmission,
        cookie_user_used: int,
    ) -> dict[str, object]:
        """Record consumption after run completes; signals if credits hit 0 for next run."""
        if admission.using_byo:
            user_used = admission.user_used_before
            global_used = admission.global_used_before
            exhausted_after = False
        else:
            user_used, global_used = self.store.record_credit_usage(
                user_id, admission.ip_hash, cookie_used=cookie_user_used
            )
            exhausted_after = (
                user_used >= self.settings.per_user_total_limit
                or global_used >= self.settings.global_total_limit
            )

        return {
            "using_byo": admission.using_byo,
            "user_used": user_used,
            "user_limit": self.settings.per_user_total_limit,
            "user_remaining": max(0, self.settings.per_user_total_limit - user_used),
            "global_used": global_used,
            "global_limit": self.settings.global_total_limit,
            "global_remaining": max(0, self.settings.global_total_limit - global_used),
            "credits_exhausted_after_run": exhausted_after,
            "admin_contact": self.settings.admin_contact,
        }

    def get_status(
        self,
        *,
        db_user_used: int,
        cookie_user_used: int,
        using_byo: bool,
    ) -> dict[str, object]:
        user_used = max(db_user_used, cookie_user_used)
        global_used = self.store.get_usage("global")
        return {
            "per_user_limit": self.settings.per_user_total_limit,
            "user_used": user_used,
            "user_remaining": max(0, self.settings.per_user_total_limit - user_used),
            "global_limit": self.settings.global_total_limit,
            "global_used": global_used,
            "global_remaining": max(0, self.settings.global_total_limit - global_used),
            "rate_limit_per_minute": self.settings.rate_limit_per_minute,
            "using_byo": using_byo,
            "admin_contact": self.settings.admin_contact,
        }
