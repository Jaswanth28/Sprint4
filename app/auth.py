"""Authentication provider abstraction: Google Cloud Identity Platform (Firebase) & local dev mode."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import httpx
from fastapi import HTTPException, Request, Response, status

from app.config import Settings, is_https_request
from app.store import Store, hash_local_password, new_id, verify_local_password

SESSION_COOKIE_NAME = "pdc_session"
USAGE_COOKIE_NAME = "pdc_usage"
GATE_COOKIE_NAME = "pdc_gate"
LAST_ACTIVE_COOKIE_NAME = "pdc_last_active"
SESSION_TTL_DAYS = 5
SESSION_TTL_SECONDS = SESSION_TTL_DAYS * 86400


@dataclass(frozen=True)
class VerifiedIdentity:
    uid: str
    email: str
    role: str
    hospital_id: str | None = None


@dataclass(frozen=True)
class AuthSessionResult:
    identity: VerifiedIdentity
    session_cookie: str


def _sign_payload(secret: str, payload: dict[str, Any]) -> str:
    body = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).decode("ascii").rstrip("=")
    sig = hmac.new(
        secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256
    ).hexdigest()
    return f"{body}.{sig}"


def _verify_signed_payload(secret: str, token: str | None) -> dict[str, Any] | None:
    if not token or "." not in token:
        return None
    body, sig = token.rsplit(".", 1)
    expected = hmac.new(
        secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        padded = body + "=" * (-len(body) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if not isinstance(data, dict):
            return None
        exp = data.get("exp")
        if isinstance(exp, (int, float)) and time.time() > exp:
            return None
        return data
    except Exception:
        return None


def set_session_cookie(response: Response, request: Request, value: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=value,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )


def clear_session_cookie(response: Response, request: Request) -> None:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )


def set_last_active_cookie(
    response: Response,
    request: Request,
    secret: str,
    uid: str,
    now_ts: int | None = None,
) -> None:
    ts = int(time.time()) if now_ts is None else int(now_ts)
    token = _sign_payload(secret, {"uid": uid, "ts": ts})
    response.set_cookie(
        key=LAST_ACTIVE_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )


def clear_last_active_cookie(response: Response, request: Request) -> None:
    response.delete_cookie(
        key=LAST_ACTIVE_COOKIE_NAME,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )


def is_session_idle_expired(
    request: Request,
    secret: str,
    uid: str,
    timeout_minutes: int,
    now_ts: float | None = None,
) -> bool:
    """Return True only when a signed pdc_last_active cookie exists for uid and exceeded timeout."""
    raw = request.cookies.get(LAST_ACTIVE_COOKIE_NAME)
    if not raw:
        return False
    data = _verify_signed_payload(secret, raw)
    if not data or data.get("uid") != uid:
        return False
    ts = data.get("ts")
    if not isinstance(ts, (int, float)):
        return False
    now = time.time() if now_ts is None else now_ts
    return (now - float(ts)) > (timeout_minutes * 60)


def set_usage_cookie(
    response: Response, request: Request, secret: str, uid: str, used: int
) -> None:
    token = _sign_payload(secret, {"uid": uid, "used": int(used)})
    response.set_cookie(
        key=USAGE_COOKIE_NAME,
        value=token,
        max_age=365 * 86400,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )


def read_usage_cookie(request: Request, secret: str, uid: str) -> int:
    data = _verify_signed_payload(secret, request.cookies.get(USAGE_COOKIE_NAME))
    if not data or data.get("uid") != uid:
        return 0
    return max(0, int(data.get("used", 0)))


def set_gate_cookie(response: Response, request: Request, secret: str) -> None:
    token = _sign_payload(secret, {"ok": True, "exp": int(time.time()) + 7 * 86400})
    response.set_cookie(
        key=GATE_COOKIE_NAME,
        value=token,
        max_age=7 * 86400,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )


def is_gate_unlocked(request: Request, settings: Settings) -> bool:
    if not settings.demo_gate_required:
        return True
    data = _verify_signed_payload(
        settings.session_secret, request.cookies.get(GATE_COOKIE_NAME)
    )
    return bool(data and data.get("ok") is True)


class AuthProvider(ABC):
    """Unified auth interface for Identity Platform (Firebase) and local dev auth."""

    @abstractmethod
    def register_user(
        self,
        *,
        email: str,
        password: str,
        full_name: str,
        role: str,
        hospital_id: str | None = None,
        uid: str | None = None,
    ) -> AuthSessionResult:
        """Create a self-registered or invited user with claims and return an active session."""

    @abstractmethod
    def create_managed_user(
        self,
        *,
        email: str,
        password: str,
        full_name: str,
        role: str,
        hospital_id: str | None = None,
    ) -> VerifiedIdentity:
        """Create a managed user (e.g. hospital clinician) without creating a login session."""

    @abstractmethod
    def login_user(self, *, email: str, password: str) -> AuthSessionResult:
        """Authenticate email + password and return a session cookie."""

    @abstractmethod
    def verify_session(self, cookie_value: str) -> VerifiedIdentity:
        """Verify an HttpOnly session cookie and return the authenticated identity."""

    @abstractmethod
    def set_user_active(self, uid: str, is_active: bool) -> None:
        """Enable or disable a user account and revoke tokens when disabling."""

    @abstractmethod
    def logout_user(self, uid: str) -> None:
        """Revoke refresh/session tokens where supported."""

    def local_password_hash_for_db(self, password: str) -> str | None:
        """Returns hashed password only in local dev mode; always None for Identity Platform."""
        return None


class LocalAuthProvider(AuthProvider):
    """Offline dev auth provider using scrypt + HMAC-signed HttpOnly cookies."""

    def __init__(self, settings: Settings, store: Store) -> None:
        self.settings = settings
        self.store = store

    def local_password_hash_for_db(self, password: str) -> str | None:
        return hash_local_password(password)

    def _mint_cookie(self, identity: VerifiedIdentity) -> str:
        return _sign_payload(
            self.settings.session_secret,
            {
                "uid": identity.uid,
                "email": identity.email,
                "role": identity.role,
                "hospital_id": identity.hospital_id,
                "exp": int(time.time()) + SESSION_TTL_SECONDS,
            },
        )

    def register_user(
        self,
        *,
        email: str,
        password: str,
        full_name: str,
        role: str,
        hospital_id: str | None = None,
        uid: str | None = None,
    ) -> AuthSessionResult:
        existing = self.store.get_user_by_email(email)
        if existing and existing["id"] != uid:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )
        identity = VerifiedIdentity(
            uid=uid or new_id("usr"),
            email=email.strip().lower(),
            role=role,
            hospital_id=hospital_id,
        )
        return AuthSessionResult(
            identity=identity,
            session_cookie=self._mint_cookie(identity),
        )

    def create_managed_user(
        self,
        *,
        email: str,
        password: str,
        full_name: str,
        role: str,
        hospital_id: str | None = None,
    ) -> VerifiedIdentity:
        if self.store.get_user_by_email(email):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A user with this email already exists.",
            )
        return VerifiedIdentity(
            uid=new_id("usr"),
            email=email.strip().lower(),
            role=role,
            hospital_id=hospital_id,
        )

    def login_user(self, *, email: str, password: str) -> AuthSessionResult:
        user = self.store.get_user_by_email(email)
        if user and user.get("account_status") == "PENDING":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Account not activated yet. Please use the Patient Activation tab with your initial code to set your password.",
            )
        if not user or not verify_local_password(password, user.get("local_password_hash")):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password.",
            )
        if not user.get("is_active", 1):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This account has been disabled by your administrator.",
            )
        identity = VerifiedIdentity(
            uid=user["id"],
            email=user["email"],
            role=user["role"],
            hospital_id=user.get("hospital_id"),
        )
        return AuthSessionResult(
            identity=identity,
            session_cookie=self._mint_cookie(identity),
        )

    def verify_session(self, cookie_value: str) -> VerifiedIdentity:
        data = _verify_signed_payload(self.settings.session_secret, cookie_value)
        if not data or not data.get("uid"):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired session. Please sign in again.",
            )
        return VerifiedIdentity(
            uid=str(data["uid"]),
            email=str(data.get("email", "")),
            role=str(data.get("role", "")),
            hospital_id=data.get("hospital_id"),
        )

    def set_user_active(self, uid: str, is_active: bool) -> None:
        # Enforced against SQLite is_active flag on every request.
        return None

    def logout_user(self, uid: str) -> None:
        return None


IDENTITY_TOOLKIT_SIGNIN_URL = (
    "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword"
)


def _map_firebase_rest_error(code: str) -> HTTPException:
    upper = (code or "").upper()
    if any(k in upper for k in ("EMAIL_NOT_FOUND", "INVALID_PASSWORD", "INVALID_LOGIN_CREDENTIALS")):
        return HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if "USER_DISABLED" in upper:
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account has been disabled by your administrator.",
        )
    if "TOO_MANY_ATTEMPTS" in upper:
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many sign-in attempts. Please try again later.",
        )
    if "EMAIL_EXISTS" in upper:
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )
    if "WEAK_PASSWORD" in upper:
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password is too weak. Use at least 6 characters.",
        )
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication failed.",
    )


class FirebaseAuthProvider(AuthProvider):
    """Google Cloud Identity Platform / Firebase Auth provider (zero password storage in app DB)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        if not settings.firebase_web_api_key:
            raise ValueError(
                "FIREBASE_WEB_API_KEY is required when AUTH_PROVIDER=firebase."
            )
        import firebase_admin
        from firebase_admin import auth as fb_auth

        self._fb_auth = fb_auth
        if not firebase_admin._apps:
            options = (
                {"projectId": settings.gcp_project_id}
                if settings.gcp_project_id
                else None
            )
            firebase_admin.initialize_app(options=options)

    def _sign_in_with_password_rest(self, email: str, password: str) -> dict[str, Any]:
        url = f"{IDENTITY_TOOLKIT_SIGNIN_URL}?key={self.settings.firebase_web_api_key}"
        payload = {
            "email": email.strip().lower(),
            "password": password,
            "returnSecureToken": True,
        }
        try:
            resp = httpx.post(url, json=payload, timeout=10.0)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication service is temporarily unavailable.",
            ) from exc

        if resp.status_code != 200:
            err_msg = ""
            try:
                err_msg = resp.json().get("error", {}).get("message", "")
            except Exception:
                err_msg = ""
            raise _map_firebase_rest_error(err_msg)
        return resp.json()

    def _create_user_with_claims(
        self,
        *,
        email: str,
        password: str,
        full_name: str,
        role: str,
        hospital_id: str | None,
        uid: str | None = None,
    ) -> Any:
        from firebase_admin import exceptions as fb_exc

        create_kwargs: dict[str, Any] = {
            "email": email.strip().lower(),
            "password": password,
            "display_name": full_name.strip(),
        }
        if uid:
            create_kwargs["uid"] = uid

        try:
            user_record = self._fb_auth.create_user(**create_kwargs)
        except self._fb_auth.EmailAlreadyExistsError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except fb_exc.FirebaseError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to create identity account.",
            ) from exc

        claims = {"role": role, "hospital_id": hospital_id}
        self._fb_auth.set_custom_user_claims(user_record.uid, claims)
        return user_record

    def register_user(
        self,
        *,
        email: str,
        password: str,
        full_name: str,
        role: str,
        hospital_id: str | None = None,
        uid: str | None = None,
    ) -> AuthSessionResult:
        # Must set custom claims BEFORE signInWithPassword so initial ID token & session cookie contain role/hospital_id.
        user_record = self._create_user_with_claims(
            email=email,
            password=password,
            full_name=full_name,
            role=role,
            hospital_id=hospital_id,
            uid=uid,
        )
        rest_data = self._sign_in_with_password_rest(email, password)
        id_token = rest_data["idToken"]
        session_cookie = self._fb_auth.create_session_cookie(
            id_token,
            expires_in=timedelta(days=SESSION_TTL_DAYS),
        )
        identity = VerifiedIdentity(
            uid=user_record.uid,
            email=email.strip().lower(),
            role=role,
            hospital_id=hospital_id,
        )
        return AuthSessionResult(identity=identity, session_cookie=session_cookie)

    def create_managed_user(
        self,
        *,
        email: str,
        password: str,
        full_name: str,
        role: str,
        hospital_id: str | None = None,
    ) -> VerifiedIdentity:
        user_record = self._create_user_with_claims(
            email=email,
            password=password,
            full_name=full_name,
            role=role,
            hospital_id=hospital_id,
        )
        return VerifiedIdentity(
            uid=user_record.uid,
            email=email.strip().lower(),
            role=role,
            hospital_id=hospital_id,
        )

    def login_user(self, *, email: str, password: str) -> AuthSessionResult:
        from firebase_admin import exceptions as fb_exc

        rest_data = self._sign_in_with_password_rest(email, password)
        id_token = rest_data["idToken"]
        try:
            decoded = self._fb_auth.verify_id_token(id_token, check_revoked=True)
            session_cookie = self._fb_auth.create_session_cookie(
                id_token,
                expires_in=timedelta(days=SESSION_TTL_DAYS),
            )
        except fb_exc.FirebaseError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Failed to establish authenticated session.",
            ) from exc

        identity = VerifiedIdentity(
            uid=decoded["uid"],
            email=str(decoded.get("email", email)).lower(),
            role=str(decoded.get("role", "")),
            hospital_id=decoded.get("hospital_id"),
        )
        return AuthSessionResult(identity=identity, session_cookie=session_cookie)

    def verify_session(self, cookie_value: str) -> VerifiedIdentity:
        from firebase_admin import exceptions as fb_exc

        try:
            decoded = self._fb_auth.verify_session_cookie(
                cookie_value, check_revoked=True
            )
        except (
            self._fb_auth.InvalidSessionCookieError,
            self._fb_auth.RevokedSessionCookieError,
            fb_exc.FirebaseError,
        ) as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired session. Please sign in again.",
            ) from exc

        return VerifiedIdentity(
            uid=decoded["uid"],
            email=str(decoded.get("email", "")).lower(),
            role=str(decoded.get("role", "")),
            hospital_id=decoded.get("hospital_id"),
        )

    def set_user_active(self, uid: str, is_active: bool) -> None:
        self._fb_auth.update_user(uid, disabled=not is_active)
        if not is_active:
            self._fb_auth.revoke_refresh_tokens(uid)

    def logout_user(self, uid: str) -> None:
        try:
            self._fb_auth.revoke_refresh_tokens(uid)
        except Exception:
            return None


def build_auth_provider(settings: Settings, store: Store) -> AuthProvider:
    if settings.auth_provider == "firebase":
        return FirebaseAuthProvider(settings)
    return LocalAuthProvider(settings, store)
