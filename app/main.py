"""FastAPI application for Continuous Post-Discharge Care prototype."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse

from app.agents import GeminiAgentRunner, GeminiUpstreamError, SUPPORTED_LANGUAGES
from app.auth import (
    AuthProvider,
    SESSION_COOKIE_NAME,
    build_auth_provider,
    clear_last_active_cookie,
    clear_session_cookie,
    is_gate_unlocked,
    is_session_idle_expired,
    read_usage_cookie,
    set_gate_cookie,
    set_last_active_cookie,
    set_session_cookie,
    set_usage_cookie,
)
from app.config import Settings, get_client_ip, is_https_request, load_settings
from app.models import (
    AcknowledgeAlertRequest,
    ActivatePatientRequest,
    ApproveCarePlanRequest,
    BYOKeySaveRequest,
    BYOKeyStatus,
    BYOKeyToggleRequest,
    CreateHospitalClinicianRequest,
    CreatePatientInviteRequest,
    DischargeCompleteRequest,
    GateUnlockRequest,
    HospitalBYOShareRequest,
    HourlyUpdateRequest,
    LoginRequest,
    MedPickupUpdateRequest,
    PatientChatRequest,
    PatientPingBackRequest,
    QuickOkCheckinRequest,
    ReassignPatientRequest,
    RegisterRequest,
    SafetyProfileUpdate,
    TeachBackSubmitRequest,
    UpdateClinicianStatusRequest,
    UpdatePendingLabRequest,
)
from app.firestore_store import build_store
from app.qr import render_qr_svg
from app.quota import CreditsExhaustedError, QuotaGuard, RateLimitExceededError
from app.secrets_store import BYOKeyStore, BYOSecretLimitError, build_byo_key_store
from app.store import SAMPLE_DISCHARGE_NOTES
from app.workflow import CareWorkflowEngine

STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    settings: Settings | None = None,
    *,
    store: Any | None = None,
    auth_provider: AuthProvider | None = None,
    byo_store: BYOKeyStore | None = None,
    agent_runner: GeminiAgentRunner | None = None,
) -> FastAPI:
    cfg = settings or load_settings()
    db = store or build_store(cfg)
    if cfg.seed_demo_data and cfg.auth_provider == "local":
        db.seed_demo_sandbox()

    auth = auth_provider or build_auth_provider(cfg, db)
    secrets_mgr = byo_store or build_byo_key_store(cfg)
    quota = QuotaGuard(cfg, db)
    runner = agent_runner or GeminiAgentRunner(cfg.gemini_model)
    workflow = CareWorkflowEngine(db, runner)

    app = FastAPI(
        title="Continuous Post-Discharge Care",
        description="AI post-discharge recovery companion prototype powered by Gemini 3.5 Flash-Lite.",
        version="1.0.0",
    )

    app.state.settings = cfg
    app.state.store = db
    app.state.auth_provider = auth
    app.state.byo_store = secrets_mgr
    app.state.quota = quota
    app.state.workflow = workflow

    # ------------------------------------------------------------------
    # HIPAA Technical Safeguards Middleware (Headers & No-Cache PHI)
    # ------------------------------------------------------------------

    @app.middleware("http")
    async def hipaa_security_headers_middleware(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(self), microphone=(self), geolocation=()"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
            response.headers["Pragma"] = "no-cache"
        if is_https_request(request):
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response

    # ------------------------------------------------------------------
    # Dependencies & Helpers
    # ------------------------------------------------------------------

    def _hash_ip(request: Request) -> str:
        raw = f"{cfg.session_secret}:{get_client_ip(request)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _audit(
        request: Request,
        user: dict[str, Any] | None,
        action: str,
        resource_type: str,
        *,
        resource_id: str | None = None,
        patient_id: str | None = None,
        outcome: str = "SUCCESS",
    ) -> None:
        try:
            db.log_phi_event(
                actor_id=(user or {}).get("id"),
                actor_role=(user or {}).get("role") or "anonymous",
                hospital_id=(user or {}).get("hospital_id"),
                action=action,
                resource_type=resource_type,
                resource_id=resource_id,
                patient_id=patient_id,
                ip_hash=_hash_ip(request),
                outcome=outcome,
            )
        except Exception:
            pass

    def require_gate(request: Request) -> None:
        if not is_gate_unlocked(request, cfg):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Please enter the event access code to continue.",
            )

    def get_current_user(request: Request, response: Response) -> dict[str, Any]:
        cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
        if not cookie_val:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required. Please sign in.",
            )
        identity = auth.verify_session(cookie_val)
        if is_session_idle_expired(
            request,
            cfg.session_secret,
            identity.uid,
            cfg.session_idle_timeout_minutes,
        ):
            clear_session_cookie(response, request)
            clear_last_active_cookie(response, request)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session timed out due to inactivity (HIPAA safeguard). Please sign in again.",
            )
        user = db.get_user_by_id(identity.uid)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Account profile not found. Please sign in again.",
            )
        if not user.get("is_active", 1):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This account has been disabled by your administrator.",
            )
        set_last_active_cookie(response, request, cfg.session_secret, identity.uid)
        return user

    def require_roles(*allowed_roles: str):
        def _dep(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
            if user["role"] not in allowed_roles:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="You do not have permission for this action.",
                )
            return user

        return _dep

    def _resolve_byo_status(user: dict[str, Any]) -> BYOKeyStatus:
        has_key = bool(secrets_mgr.get_key(user["id"]))
        masked = user.get("byo_masked_hint") if has_key else None
        enabled = bool(user.get("byo_enabled", 0)) and has_key
        if not has_key and (user.get("byo_enabled") or user.get("byo_masked_hint")):
            db.update_byo_metadata(user["id"], enabled=False, masked_hint=None)
            if user["role"] == "hospital_admin" and user.get("hospital_id"):
                db.set_hospital_byo_sharing(user["hospital_id"], None)

        shared_with_hospital = False
        using_hospital_shared_key = False
        hospital_shared_hint: str | None = None

        if user["role"] == "hospital_admin" and user.get("hospital_id"):
            hosp = db.get_hospital(user["hospital_id"])
            shared_with_hospital = bool(
                enabled and hosp and hosp.get("byo_shared_admin_id") == user["id"]
            )
        elif (
            user["role"] == "hospital_clinician"
            and user.get("hospital_id")
            and not enabled
        ):
            shared_admin = db.get_hospital_shared_byo_admin(user["hospital_id"])
            if shared_admin and secrets_mgr.get_key(shared_admin["id"]):
                using_hospital_shared_key = True
                hospital_shared_hint = shared_admin.get("byo_masked_hint")

        return BYOKeyStatus(
            has_key=has_key,
            enabled=enabled,
            masked_hint=masked,
            expires_in_hours=max(1, round(cfg.byo_secret_ttl_seconds / 3600)),
            backend=secrets_mgr.backend_name,
            shared_with_hospital=shared_with_hospital,
            using_hospital_shared_key=using_hospital_shared_key,
            hospital_shared_hint=hospital_shared_hint,
        )

    def _resolve_effective_api_key(user: dict[str, Any]) -> tuple[str, bool]:
        if user.get("byo_enabled", 0):
            user_key = secrets_mgr.get_key(user["id"])
            if user_key:
                return user_key, True
            db.update_byo_metadata(user["id"], enabled=False, masked_hint=None)
            if user["role"] == "hospital_admin" and user.get("hospital_id"):
                db.set_hospital_byo_sharing(user["hospital_id"], None)

        # Optional Hospital BYO sharing applies ONLY to hospital_clinician, never patients
        if user["role"] == "hospital_clinician" and user.get("hospital_id"):
            shared_admin = db.get_hospital_shared_byo_admin(user["hospital_id"])
            if shared_admin:
                admin_key = secrets_mgr.get_key(shared_admin["id"])
                if admin_key:
                    return admin_key, True

        return cfg.gemini_api_key, False

    def _patient_can_be_managed_by(actor: dict[str, Any], patient: dict[str, Any]) -> bool:
        role = actor["role"]
        if role == "hospital_admin":
            return bool(actor.get("hospital_id")) and patient.get("hospital_id") == actor.get("hospital_id")
        if role == "hospital_clinician":
            return (
                bool(actor.get("hospital_id"))
                and patient.get("hospital_id") == actor.get("hospital_id")
                and patient.get("assigned_clinician_id") == actor["id"]
            )
        if role == "direct_clinician":
            return patient.get("assigned_clinician_id") == actor["id"]
        return False

    def _run_metered_ai_call(
        *,
        request: Request,
        response: Response,
        user: dict[str, Any],
        action_fn,
    ) -> dict[str, Any]:
        require_gate(request)
        effective_key, using_byo = _resolve_effective_api_key(user)
        cookie_used = read_usage_cookie(request, cfg.session_secret, user["id"])
        client_ip = get_client_ip(request)

        try:
            admission = quota.admit_run(
                user_id=user["id"],
                db_user_used=int(user.get("credits_used", 0)),
                cookie_user_used=cookie_used,
                client_ip=client_ip,
                using_byo=using_byo,
            )
        except RateLimitExceededError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={"message": str(exc), "show_byo_prompt": False},
            ) from exc
        except CreditsExhaustedError as exc:
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail={
                    "message": str(exc),
                    "reason": exc.reason,
                    "admin_contact": exc.admin_contact,
                    "show_byo_prompt": True,
                },
            ) from exc

        try:
            result = action_fn(effective_key, using_byo)
        except GeminiUpstreamError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={
                    "message": str(exc),
                    "show_byo_prompt": exc.suggest_byo,
                },
            ) from exc

        usage_summary = quota.finalize_run(
            user_id=user["id"],
            admission=admission,
            cookie_user_used=cookie_used,
        )
        if not using_byo:
            set_usage_cookie(
                response,
                request,
                cfg.session_secret,
                user["id"],
                int(usage_summary["user_used"]),  # type: ignore[arg-type]
            )
        return {**result, "usage": usage_summary}

    # ------------------------------------------------------------------
    # Exception Normalization
    # ------------------------------------------------------------------

    @app.exception_handler(HTTPException)
    async def custom_http_exception_handler(request: Request, exc: HTTPException):
        if isinstance(exc.detail, dict):
            return JSONResponse(status_code=exc.status_code, content=exc.detail)
        return JSONResponse(status_code=exc.status_code, content={"message": str(exc.detail)})

    # ------------------------------------------------------------------
    # Core & Static UI
    # ------------------------------------------------------------------

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/")
    @app.get("/overview")
    @app.get("/care-plan")
    @app.get("/checkin")
    @app.get("/ai-tools")
    @app.get("/reminders")
    @app.get("/alerts")
    @app.get("/patients")
    @app.get("/hospital")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/config/public")
    def public_config(request: Request) -> dict[str, Any]:
        return {
            "auth_provider": cfg.auth_provider,
            "demo_gate_required": cfg.demo_gate_required,
            "gate_unlocked": is_gate_unlocked(request, cfg),
            "demo_accounts_enabled": cfg.demo_accounts_enabled,
            "model_name": cfg.gemini_model,
            "admin_contact": cfg.admin_contact,
            "byo_backend": secrets_mgr.backend_name,
        }

    @app.post("/api/gate/unlock")
    def unlock_gate(
        payload: GateUnlockRequest, request: Request, response: Response
    ) -> dict[str, bool]:
        if not cfg.demo_gate_required:
            return {"unlocked": True}
        if payload.access_code.strip() != cfg.demo_access_code:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid event access code.",
            )
        set_gate_cookie(response, request, cfg.session_secret)
        return {"unlocked": True}

    @app.get("/api/samples")
    def get_samples() -> dict[str, Any]:
        return {"samples": SAMPLE_DISCHARGE_NOTES}

    # ------------------------------------------------------------------
    # Authentication Endpoints
    # ------------------------------------------------------------------

    @app.post("/api/auth/register", status_code=status.HTTP_201_CREATED)
    def register(
        payload: RegisterRequest, request: Request, response: Response
    ) -> dict[str, Any]:
        require_gate(request)
        if db.count_users() >= cfg.max_registered_users:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Prototype registration cap ({cfg.max_registered_users} users) reached. Contact {cfg.admin_contact}.",
            )

        hospital_id: str | None = None

        if payload.role == "hospital_admin":
            if not payload.hospital_name or len(payload.hospital_name.strip()) < 2:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Please provide a Hospital Name when registering as a Hospital Admin.",
                )
            hosp = db.create_hospital(payload.hospital_name.strip())
            hospital_id = hosp["id"]

        auth_res = auth.register_user(
            email=payload.email,
            password=payload.password,
            full_name=payload.full_name,
            role=payload.role,
            hospital_id=hospital_id,
        )
        user = db.create_user(
            user_id=auth_res.identity.uid,
            email=auth_res.identity.email,
            full_name=payload.full_name,
            role=payload.role,
            local_password_hash=auth.local_password_hash_for_db(payload.password),
            hospital_id=hospital_id,
            assigned_clinician_id=None,
        )
        set_session_cookie(response, request, auth_res.session_cookie)
        set_last_active_cookie(response, request, cfg.session_secret, user["id"])
        _audit(request, user, "AUTH_REGISTER", "user", resource_id=user["id"])
        return {"user": db.get_public_profile(user)}

    @app.get("/api/auth/invite/{invite_code}")
    def lookup_patient_invite(invite_code: str) -> dict[str, Any]:
        pending = db.get_pending_patient_by_invite_code(invite_code)
        if not pending:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Initial code not found or already used.",
            )
        return {
            "valid": True,
            "full_name": pending["full_name"],
            "prefilled_email": pending.get("prefilled_email"),
            "clinician_name": pending.get("assigned_clinician_name"),
            "hospital_name": pending.get("hospital_name"),
        }

    @app.post("/api/auth/activate-patient")
    def activate_patient(
        payload: ActivatePatientRequest, request: Request, response: Response
    ) -> dict[str, Any]:
        require_gate(request)
        pending = db.get_pending_patient_by_invite_code(payload.invite_code)
        if not pending:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Initial code not found or already used.",
            )

        cleaned_email = payload.email.strip().lower()
        existing = db.get_user_by_email(cleaned_email)
        if existing and existing["id"] != pending["id"]:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )

        final_name = (payload.full_name or "").strip() or pending["full_name"]
        auth_res = auth.register_user(
            uid=pending["id"],
            email=cleaned_email,
            password=payload.password,
            full_name=final_name,
            role="patient",
            hospital_id=pending.get("hospital_id"),
        )
        try:
            activated = db.activate_pending_patient(
                patient_id=pending["id"],
                email=cleaned_email,
                full_name=final_name,
                local_password_hash=auth.local_password_hash_for_db(payload.password),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc

        set_session_cookie(response, request, auth_res.session_cookie)
        set_last_active_cookie(response, request, cfg.session_secret, activated["id"])
        _audit(request, activated, "PATIENT_ACTIVATE", "user", resource_id=activated["id"], patient_id=activated["id"])
        return {"user": db.get_public_profile(activated)}

    @app.post("/api/auth/login")
    def login(
        payload: LoginRequest, request: Request, response: Response
    ) -> dict[str, Any]:
        auth_res = auth.login_user(email=payload.email, password=payload.password)
        user = db.get_user_by_id(auth_res.identity.uid)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="No local profile found for this account.",
            )
        if not user.get("is_active", 1):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This account has been disabled by your administrator.",
            )
        set_session_cookie(response, request, auth_res.session_cookie)
        set_last_active_cookie(response, request, cfg.session_secret, user["id"])
        _audit(request, user, "AUTH_LOGIN", "user", resource_id=user["id"])
        return {"user": db.get_public_profile(user)}

    @app.post("/api/auth/logout")
    def logout(request: Request, response: Response) -> dict[str, bool]:
        cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
        if cookie_val:
            try:
                identity = auth.verify_session(cookie_val)
                actor = db.get_user_by_id(identity.uid)
                _audit(request, actor, "AUTH_LOGOUT", "user", resource_id=identity.uid)
                auth.logout_user(identity.uid)
            except HTTPException:
                pass
        clear_session_cookie(response, request)
        clear_last_active_cookie(response, request)
        return {"logged_out": True}

    @app.get("/api/auth/me")
    def auth_me(
        request: Request, user: dict[str, Any] = Depends(get_current_user)
    ) -> dict[str, Any]:
        byo_status = _resolve_byo_status(user)
        cookie_used = read_usage_cookie(request, cfg.session_secret, user["id"])
        quota_status = quota.get_status(
            db_user_used=int(user.get("credits_used", 0)),
            cookie_user_used=cookie_used,
            using_byo=byo_status.enabled or byo_status.using_hospital_shared_key,
        )
        return {
            "user": db.get_public_profile(user),
            "byo": byo_status.model_dump(),
            "quota": quota_status,
        }

    # ------------------------------------------------------------------
    # BYO Gemini API Key Endpoints (strictly per-user own secret)
    # ------------------------------------------------------------------

    @app.get("/api/byo-key")
    def get_byo_key_status(user: dict[str, Any] = Depends(get_current_user)) -> BYOKeyStatus:
        return _resolve_byo_status(user)

    @app.post("/api/byo-key")
    def save_byo_key(
        payload: BYOKeySaveRequest, user: dict[str, Any] = Depends(get_current_user)
    ) -> BYOKeyStatus:
        try:
            masked_hint = secrets_mgr.save_key(user["id"], payload.api_key)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
        except BYOSecretLimitError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc

        db.update_byo_metadata(user["id"], enabled=True, masked_hint=masked_hint)
        refreshed = db.get_user_by_id(user["id"]) or user
        return _resolve_byo_status(refreshed)

    @app.patch("/api/byo-key/toggle")
    def toggle_byo_key(
        payload: BYOKeyToggleRequest, user: dict[str, Any] = Depends(get_current_user)
    ) -> BYOKeyStatus:
        has_key = bool(secrets_mgr.get_key(user["id"]))
        if payload.enabled and not has_key:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No BYO API key saved yet. Please save a key first.",
            )
        db.set_byo_enabled(user["id"], payload.enabled)
        if not payload.enabled and user["role"] == "hospital_admin" and user.get("hospital_id"):
            db.set_hospital_byo_sharing(user["hospital_id"], None)
        refreshed = db.get_user_by_id(user["id"]) or user
        return _resolve_byo_status(refreshed)

    @app.delete("/api/byo-key")
    def delete_byo_key(user: dict[str, Any] = Depends(get_current_user)) -> BYOKeyStatus:
        secrets_mgr.delete_key(user["id"])
        db.update_byo_metadata(user["id"], enabled=False, masked_hint=None)
        if user["role"] == "hospital_admin" and user.get("hospital_id"):
            db.set_hospital_byo_sharing(user["hospital_id"], None)
        refreshed = db.get_user_by_id(user["id"]) or user
        return _resolve_byo_status(refreshed)

    @app.patch("/api/hospital/byo-sharing")
    def update_hospital_byo_sharing(
        payload: HospitalBYOShareRequest,
        user: dict[str, Any] = Depends(require_roles("hospital_admin")),
    ) -> BYOKeyStatus:
        hospital_id = user.get("hospital_id")
        if not hospital_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Hospital Admin is not linked to a hospital.",
            )
        if payload.shared_with_clinicians:
            if not user.get("byo_enabled", 0) or not secrets_mgr.get_key(user["id"]):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Save and enable your BYO Gemini API key before sharing it with hospital clinicians.",
                )
            db.set_hospital_byo_sharing(hospital_id, user["id"])
        else:
            db.set_hospital_byo_sharing(hospital_id, None)
        refreshed = db.get_user_by_id(user["id"]) or user
        return _resolve_byo_status(refreshed)

    # ------------------------------------------------------------------
    # Hospital Admin Endpoints (hospital_admin only)
    # ------------------------------------------------------------------

    @app.get("/api/hospital/overview")
    def hospital_overview(
        user: dict[str, Any] = Depends(require_roles("hospital_admin"))
    ) -> dict[str, Any]:
        hospital_id = user.get("hospital_id")
        hospital = db.get_hospital(hospital_id) if hospital_id else None
        if not hospital:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Hospital organization not found.",
            )
        clinicians = [
            {
                "id": c["id"],
                "email": c["email"],
                "full_name": c["full_name"],
                "is_active": bool(c["is_active"]),
                "patient_count": int(c.get("patient_count", 0)),
                "open_alert_count": int(c.get("open_alert_count", 0)),
                "created_at": c["created_at"],
            }
            for c in db.list_hospital_clinicians(hospital["id"])
        ]
        patients = [
            {
                "id": p["id"],
                "email": "" if str(p["email"]).endswith("@invite.local") else p["email"],
                "full_name": p["full_name"],
                "account_status": p.get("account_status") or "ACTIVE",
                "invite_code": p.get("invite_code"),
                "assigned_clinician_id": p.get("assigned_clinician_id"),
                "assigned_clinician_name": p.get("assigned_clinician_name"),
                "open_alert_count": int(p.get("open_alert_count", 0)),
                "latest_plan_at": p.get("latest_plan_at"),
            }
            for p in db.list_patients_for_clinician(user)
        ]
        alerts = db.list_alerts_for_clinician(user)
        open_alerts = sum(1 for a in alerts if a["status"] == "OPEN")
        high_alerts = sum(
            1 for a in alerts if a["status"] == "OPEN" and a["risk_level"] == "HIGH"
        )
        return {
            "hospital": hospital,
            "stats": {
                "active_clinicians": sum(1 for c in clinicians if c["is_active"]),
                "total_clinicians": len(clinicians),
                "total_patients": len(patients),
                "open_alerts": open_alerts,
                "high_risk_open_alerts": high_alerts,
            },
            "clinicians": clinicians,
            "patients": patients,
        }

    @app.post("/api/hospital/clinicians", status_code=status.HTTP_201_CREATED)
    def create_hospital_clinician(
        payload: CreateHospitalClinicianRequest,
        user: dict[str, Any] = Depends(require_roles("hospital_admin")),
    ) -> dict[str, Any]:
        hospital_id = user.get("hospital_id")
        if not hospital_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Hospital Admin is not linked to a hospital.",
            )
        if db.count_users() >= cfg.max_registered_users:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Prototype user cap ({cfg.max_registered_users}) reached.",
            )
        identity = auth.create_managed_user(
            email=payload.email,
            password=payload.password,
            full_name=payload.full_name,
            role="hospital_clinician",
            hospital_id=hospital_id,
        )
        created = db.create_user(
            user_id=identity.uid,
            email=identity.email,
            full_name=payload.full_name,
            role="hospital_clinician",
            local_password_hash=auth.local_password_hash_for_db(payload.password),
            hospital_id=hospital_id,
        )
        return {"clinician": db.get_public_profile(created)}

    @app.patch("/api/hospital/clinicians/{clinician_id}")
    def update_hospital_clinician_status(
        clinician_id: str,
        payload: UpdateClinicianStatusRequest,
        user: dict[str, Any] = Depends(require_roles("hospital_admin")),
    ) -> dict[str, Any]:
        target = db.get_user_by_id(clinician_id)
        if (
            not target
            or target["role"] != "hospital_clinician"
            or target.get("hospital_id") != user.get("hospital_id")
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Clinician not found in your hospital.",
            )
        auth.set_user_active(clinician_id, payload.is_active)
        updated = db.set_user_active(clinician_id, payload.is_active)
        return {"clinician": db.get_public_profile(updated)}  # type: ignore[arg-type]

    @app.patch("/api/hospital/patients/{patient_id}/assign")
    def assign_patient_to_clinician(
        patient_id: str,
        payload: ReassignPatientRequest,
        user: dict[str, Any] = Depends(require_roles("hospital_admin")),
    ) -> dict[str, Any]:
        hospital_id = user.get("hospital_id")
        patient = db.get_user_by_id(patient_id)
        if (
            not patient
            or patient["role"] != "patient"
            or patient.get("hospital_id") != hospital_id
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Patient not found in your hospital.",
            )
        clinician = db.get_user_by_id(payload.clinician_id)
        if (
            not clinician
            or clinician["role"] != "hospital_clinician"
            or clinician.get("hospital_id") != hospital_id
            or not clinician.get("is_active", 1)
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Target clinician must be an active clinician inside your hospital.",
            )
        updated = db.assign_hospital_patient(
            patient_id,
            hospital_id,  # type: ignore[arg-type]
            clinician["id"],
            reroute_open_alerts=payload.reroute_open_alerts,
        )
        return {"patient": db.get_public_profile(updated)}  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Clinician & Hospital Shared Endpoints
    # ------------------------------------------------------------------

    @app.get("/api/clinician/patients")
    def list_clinician_patients(
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        )
    ) -> dict[str, Any]:
        from datetime import datetime, timezone

        rows = db.list_patients_for_clinician(user)
        now_dt = datetime.now(timezone.utc)
        patients = []
        for p in rows:
            pub_plan = db.get_latest_published_care_plan(p["id"])
            draft_plan = db.get_latest_draft_care_plan(p["id"])
            p_alerts = db.list_alerts_for_patient(p["id"])
            p_checkins = db.list_checkins_for_patient(p["id"])
            p_labs = db.list_pending_labs_for_patient(p["id"])
            last_checkin_at = p_checkins[0]["created_at"] if p_checkins else None
            is_silent_overdue = False
            if (p.get("episode_status") or "MONITORING") == "MONITORING" and pub_plan:
                ref_iso = last_checkin_at or pub_plan.get("approved_at") or pub_plan.get("created_at")
                if ref_iso:
                    try:
                        ref_dt = datetime.fromisoformat(str(ref_iso).replace("Z", "+00:00"))
                        if ref_dt.tzinfo is None:
                            ref_dt = ref_dt.replace(tzinfo=timezone.utc)
                        is_silent_overdue = (now_dt - ref_dt).total_seconds() >= 48 * 3600
                    except Exception:
                        is_silent_overdue = False
            raw_email = str(p.get("email") or "")
            patients.append(
                {
                    "id": p["id"],
                    "email": "" if raw_email.endswith("@invite.local") else raw_email,
                    "full_name": p["full_name"],
                    "account_status": p.get("account_status") or "ACTIVE",
                    "invite_code": p.get("invite_code"),
                    "preferred_language": p.get("preferred_language") or "English",
                    "episode_status": p.get("episode_status") or "MONITORING",
                    "discharged_at": p.get("discharged_at"),
                    "reopen_until": p.get("reopen_until"),
                    "med_pickup_status": p.get("med_pickup_status") or "UNKNOWN",
                    "teach_back_completed_at": p.get("teach_back_completed_at"),
                    "teach_back_score": p.get("teach_back_score"),
                    "has_active_watch": any(a["status"] == "OPEN" for a in p_alerts),
                    "has_stabilized_followup": any(a["status"] == "STABILIZED_FOLLOWUP" for a in p_alerts),
                    "highest_severity_score": max(
                        (
                            int(a.get("severity_score", 0))
                            for a in p_alerts
                            if a["status"] in {"OPEN", "STABILIZED_FOLLOWUP"}
                        ),
                        default=0,
                    ),
                    "last_checkin_at": last_checkin_at,
                    "is_silent_overdue": is_silent_overdue,
                    "pending_lab_count": sum(1 for l in p_labs if l.get("status") == "PENDING"),
                    "safety_profile": db.get_safety_profile(p),
                    "assigned_clinician_id": p.get("assigned_clinician_id"),
                    "assigned_clinician_name": p.get("assigned_clinician_name"),
                    "open_alert_count": int(p.get("open_alert_count", 0)),
                    "latest_plan_at": p.get("latest_plan_at"),
                    "diagnosis_plain": (
                        pub_plan["structured"].get("diagnosis_plain") if pub_plan else None
                    ),
                    "published_version": pub_plan.get("version_number") if pub_plan else None,
                    "has_draft_plan": draft_plan is not None,
                    "draft_plan_id": draft_plan["id"] if draft_plan else None,
                }
            )
        return {"patients": patients}

    @app.post("/api/clinician/patients", status_code=status.HTTP_201_CREATED)
    def create_patient_invite(
        payload: CreatePatientInviteRequest,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        if db.count_users() >= cfg.max_registered_users:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Prototype user cap ({cfg.max_registered_users}) reached.",
            )

        hospital_id: str | None = None
        assigned_clinician_id: str | None = None
        role = user["role"]
        if role == "direct_clinician":
            assigned_clinician_id = user["id"]
        elif role == "hospital_clinician":
            hospital_id = user.get("hospital_id")
            assigned_clinician_id = user["id"]
        elif role == "hospital_admin":
            hospital_id = user.get("hospital_id")
            if payload.clinician_id:
                doc = db.get_user_by_id(payload.clinician_id)
                if (
                    not doc
                    or doc["role"] != "hospital_clinician"
                    or doc.get("hospital_id") != hospital_id
                    or not doc.get("is_active", 1)
                ):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Assigned clinician must be an active clinician in your hospital.",
                    )
                assigned_clinician_id = doc["id"]

        try:
            created = db.create_pending_patient(
                full_name=payload.full_name,
                email=payload.email,
                hospital_id=hospital_id,
                assigned_clinician_id=assigned_clinician_id,
                preferred_language=payload.preferred_language,
                safety_profile={
                    "allergies": payload.allergies,
                    "home_medications": payload.home_medications,
                    "chronic_conditions": payload.chronic_conditions,
                    "guardian_name": payload.guardian_name,
                    "guardian_relationship": payload.guardian_relationship,
                    "guardian_contact": payload.guardian_contact,
                    "updated_by": user["full_name"],
                },
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc

        return {
            "patient": db.get_public_profile(created, include_invite_code=True),
            "invite_code": created["invite_code"],
        }

    @app.post("/api/clinician/patients/{patient_id}/regenerate-code")
    def regenerate_invite_code(
        patient_id: str,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        patient = db.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        if not _patient_can_be_managed_by(user, patient):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to manage this patient.",
            )
        if patient.get("account_status") != "PENDING":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot regenerate code for an already activated patient.",
            )
        updated = db.regenerate_patient_invite_code(patient_id)
        return {
            "patient": db.get_public_profile(updated, include_invite_code=True),  # type: ignore[arg-type]
            "invite_code": updated["invite_code"],  # type: ignore[index]
        }

    @app.get("/api/clinician/patients/{patient_id}")
    def get_clinician_patient_detail(
        patient_id: str,
        request: Request,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        patient = db.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        if not _patient_can_be_managed_by(user, patient):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to view this patient.",
            )
        _audit(request, user, "VIEW_PATIENT_RECORD", "patient", resource_id=patient_id, patient_id=patient_id)
        published_plan = db.get_latest_published_care_plan(patient_id)
        draft_plan = db.get_latest_draft_care_plan(patient_id)
        all_plans = db.list_care_plans_for_patient(patient_id, include_drafts=True)
        milestones = db.list_milestones(published_plan["id"]) if published_plan else []
        checkins = db.list_checkins_for_patient(patient_id)
        alerts = db.list_alerts_for_patient(patient_id)
        reminders = (
            db.list_reminders_for_patient(patient_id, care_plan_id=published_plan["id"])
            if published_plan
            else []
        )
        pending_labs = db.list_pending_labs_for_patient(patient_id)
        med_safety_checks = db.list_med_safety_checks_for_patient(patient_id)
        return {
            "patient": db.get_public_profile(patient, include_invite_code=True),
            "care_plan": published_plan,
            "draft_care_plan": draft_plan,
            "care_plans": all_plans,
            "milestones": milestones,
            "checkins": checkins,
            "alerts": alerts,
            "reminders": reminders,
            "pending_labs": pending_labs,
            "med_safety_checks": med_safety_checks,
        }

    @app.get("/api/clinician/patients/{patient_id}/invite-qr.svg")
    def get_patient_invite_qr(
        patient_id: str,
        request: Request,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> Response:
        patient = db.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        if not _patient_can_be_managed_by(user, patient):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to this patient's invite QR.",
            )
        invite_code = patient.get("invite_code")
        if patient.get("account_status") != "PENDING" or not invite_code:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="QR code is only available for pending patients with an active invite code.",
            )
        invite_url = f"{str(request.base_url).rstrip('/')}/?invite={invite_code}"
        try:
            svg = render_qr_svg(invite_url, box_size=6, border=3)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
        return Response(content=svg, media_type="image/svg+xml")

    @app.patch("/api/clinician/patients/{patient_id}/labs/{lab_id}")
    def clinician_update_lab(
        patient_id: str,
        lab_id: str,
        payload: UpdatePendingLabRequest,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        patient = db.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        if not _patient_can_be_managed_by(user, patient):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to manage labs for this patient.",
            )
        updated = db.update_pending_lab_status(
            lab_id,
            patient_id,
            status=payload.status,
            result_note=payload.result_note,
            updated_by_name=user["full_name"],
        )
        if not updated:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Pending lab not found."
            )
        return {"lab": updated}

    @app.post("/api/clinician/patients/{patient_id}/clinical-brief")
    def clinician_clinical_brief(
        patient_id: str,
        request: Request,
        response: Response,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        patient = db.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        if not _patient_can_be_managed_by(user, patient):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to view this patient.",
            )
        return _run_metered_ai_call(
            request=request,
            response=response,
            user=user,
            action_fn=lambda api_key, using_byo: workflow.generate_previsit_clinical_brief(
                patient_id=patient_id,
                api_key=api_key,
                using_byo=using_byo,
            ),
        )

    @app.patch("/api/clinician/patients/{patient_id}/safety-profile")
    def clinician_update_safety_profile(
        patient_id: str,
        payload: SafetyProfileUpdate,
        request: Request,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        patient = db.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        if not _patient_can_be_managed_by(user, patient):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to update this patient.",
            )
        updated = db.update_safety_profile(
            patient_id,
            allergies=payload.allergies,
            home_medications=payload.home_medications,
            chronic_conditions=payload.chronic_conditions,
            guardian_name=payload.guardian_name,
            guardian_relationship=payload.guardian_relationship,
            guardian_contact=payload.guardian_contact,
            updated_by_name=user["full_name"],
            confirmed_by_patient=False,
        )
        _audit(request, user, "UPDATE_SAFETY_PROFILE", "patient", resource_id=patient_id, patient_id=patient_id)
        return {"patient": db.get_public_profile(updated, include_invite_code=True)}  # type: ignore[arg-type]

    @app.post("/api/clinician/patients/{patient_id}/complete-discharge")
    def clinician_complete_discharge(
        patient_id: str,
        payload: DischargeCompleteRequest,
        request: Request,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        patient = db.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        if not _patient_can_be_managed_by(user, patient):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to discharge this patient.",
            )
        _audit(request, user, "COMPLETE_DISCHARGE", "patient", resource_id=patient_id, patient_id=patient_id)
        return workflow.complete_and_discharge_patient(
            patient_id=patient_id, summary_note=payload.summary_note
        )

    @app.post("/api/clinician/patients/{patient_id}/reminders/{reminder_id}/send")
    def clinician_send_reminder(
        patient_id: str,
        reminder_id: str,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        patient = db.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        if not _patient_can_be_managed_by(user, patient):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to manage reminders for this patient.",
            )
        updated = db.mark_reminder_sent(reminder_id, patient_id)
        if not updated:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Reminder not found."
            )
        return {"reminder": updated}

    @app.get("/api/clinician/patients/{patient_id}/handoff")
    def clinician_handoff_card(
        patient_id: str,
        request: Request,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        patient = db.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        if not _patient_can_be_managed_by(user, patient):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to view this patient's handoff card.",
            )
        _audit(request, user, "VIEW_HANDOFF_CARD", "patient", resource_id=patient_id, patient_id=patient_id)
        return workflow.build_live_recovery_card(patient_id)

    @app.post("/api/clinician/patients/{patient_id}/discharge")
    async def clinician_draft_patient_discharge(
        patient_id: str,
        request: Request,
        response: Response,
        discharge_note: str = Form(""),
        preferred_language: str = Form("English"),
        file: UploadFile | None = File(None),
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        patient = db.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        if not _patient_can_be_managed_by(user, patient):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to manage this patient.",
            )
        if preferred_language not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported language. Choose one of: {', '.join(sorted(SUPPORTED_LANGUAGES))}.",
            )
        if len(discharge_note) > 4000:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Discharge note must be 4,000 characters or fewer.",
            )

        attachment_bytes: bytes | None = None
        attachment_content_type: str | None = None
        if file is not None and file.filename:
            attachment_bytes = await file.read()
            attachment_content_type = file.content_type

        return _run_metered_ai_call(
            request=request,
            response=response,
            user=user,
            action_fn=lambda api_key, using_byo: workflow.draft_recovery_care_plan(
                patient_id=patient_id,
                discharge_note=discharge_note,
                preferred_language=preferred_language,
                attachment_bytes=attachment_bytes,
                attachment_content_type=attachment_content_type,
                api_key=api_key,
                using_byo=using_byo,
            ),
        )

    @app.post("/api/clinician/patients/{patient_id}/care-plans/{plan_id}/approve")
    def approve_and_publish_care_plan(
        patient_id: str,
        plan_id: str,
        payload: ApproveCarePlanRequest,
        request: Request,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        patient = db.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        if not _patient_can_be_managed_by(user, patient):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to publish this patient's care plan.",
            )
        res = workflow.publish_recovery_care_plan(
            patient_id=patient_id,
            plan_id=plan_id,
            actor=user,
            structured=payload.structured.model_dump(),
            preferred_language=payload.preferred_language,
            safety_acknowledged=payload.safety_acknowledged,
            safety_ack_note=payload.safety_ack_note,
        )
        _audit(request, user, "APPROVE_CARE_PLAN", "care_plan", resource_id=plan_id, patient_id=patient_id)
        return res

    @app.get("/api/clinician/alerts")
    def list_clinician_alerts(
        request: Request,
        risk_level: str | None = None,
        clinician_id: str | None = None,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        normalized_risk = risk_level.upper() if risk_level else None
        if normalized_risk and normalized_risk not in {"LOW", "MODERATE", "HIGH"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="risk_level must be LOW, MODERATE, or HIGH.",
            )
        alerts = db.list_alerts_for_clinician(
            user,
            risk_level=normalized_risk,
            clinician_id_filter=clinician_id if user["role"] == "hospital_admin" else None,
        )
        _audit(request, user, "VIEW_ALERT_QUEUE", "clinician_alert")
        return {"alerts": alerts}

    @app.post("/api/clinician/alerts/{alert_id}/acknowledge")
    def acknowledge_alert(
        alert_id: str,
        payload: AcknowledgeAlertRequest,
        request: Request,
        response: Response,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        alert = db.get_alert_by_id(alert_id)
        if not alert:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found."
            )
        if not workflow.can_actor_manage_alert(user, alert):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to acknowledge this alert.",
            )
        _audit(request, user, "ACKNOWLEDGE_ALERT", "clinician_alert", resource_id=alert_id, patient_id=alert["patient_id"])
        has_active_plan = bool(db.get_latest_published_care_plan(alert["patient_id"]))
        if payload.draft_updated_plan and has_active_plan:
            return _run_metered_ai_call(
                request=request,
                response=response,
                user=user,
                action_fn=lambda api_key, using_byo: workflow.acknowledge_alert(
                    alert_id=alert_id,
                    actor=user,
                    note=payload.note,
                    draft_updated_plan=True,
                    api_key=api_key,
                    using_byo=using_byo,
                ),
            )
        return workflow.acknowledge_alert(
            alert_id=alert_id,
            actor=user,
            note=payload.note,
            draft_updated_plan=False,
        )

    # ------------------------------------------------------------------
    # HIPAA Compliance Status & Audit Log Endpoints
    # ------------------------------------------------------------------

    @app.get("/api/compliance/status")
    def compliance_status(
        request: Request,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        return {
            "scope_label": "HIPAA Technical Safeguards (Prototype)",
            "active_safeguards": [
                {
                    "id": "no_cache_headers",
                    "title": "No-Cache PHI & Security Headers",
                    "enabled": True,
                    "detail": "Cache-Control: no-store, X-Frame-Options: DENY, Referrer-Policy: no-referrer, X-Content-Type-Options: nosniff.",
                },
                {
                    "id": "idle_timeout",
                    "title": f"Sliding Session Idle Timeout ({cfg.session_idle_timeout_minutes} min)",
                    "enabled": True,
                    "detail": "Automatic logoff after inactivity via signed HttpOnly pdc_last_active cookie.",
                },
                {
                    "id": "rbac_isolation",
                    "title": "Role-Based Tenant & Patient Isolation",
                    "enabled": True,
                    "detail": "Strict per-patient, per-clinician, and per-hospital authorization checks on every route.",
                },
                {
                    "id": "zero_retention_ai",
                    "title": "Zero-Retention Gemini Interactions (store=False)",
                    "enabled": True,
                    "detail": "No prompt/response conversation state retained by the Interactions API.",
                },
                {
                    "id": "phi_audit_trail",
                    "title": "Immutable PHI Access & Action Audit Trail",
                    "enabled": True,
                    "detail": "Records actor, role, action, resource ID, and hashed IP without storing raw PHI payloads.",
                },
                {
                    "id": "secret_manager_byo",
                    "title": "Server-Side Secret Handling",
                    "enabled": True,
                    "detail": f"BYO keys stay server-side ({secrets_mgr.backend_name}); never exposed to browser storage.",
                },
            ],
            "production_prerequisites": [
                "Execute a Google Cloud Business Associate Agreement (BAA) covering Cloud Run, Firestore, Secret Manager, and Identity Platform.",
                "Route LLM inference through a BAA-covered Vertex AI / Gemini Enterprise endpoint rather than free consumer API keys.",
                "Enable Cloud KMS Customer-Managed Encryption Keys (CMEK), VPC Service Controls, and centralized SIEM log archival.",
                "Enforce MFA (Identity Platform TOTP/SMS) and formal HIPAA Risk Analysis / workforce policies.",
            ],
            "https_active": is_https_request(request),
            "idle_timeout_minutes": cfg.session_idle_timeout_minutes,
        }

    @app.get("/api/compliance/audit-logs")
    def compliance_audit_logs(
        limit: int = 100,
        user: dict[str, Any] = Depends(
            require_roles("direct_clinician", "hospital_admin")
        ),
    ) -> dict[str, Any]:
        capped = max(1, min(limit, 250))
        return {"logs": db.list_phi_audit_logs(user, limit=capped)}

    # ------------------------------------------------------------------
    # Patient Endpoints
    # ------------------------------------------------------------------

    @app.get("/api/patient/dashboard")
    def patient_dashboard(
        request: Request, user: dict[str, Any] = Depends(require_roles("patient"))
    ) -> dict[str, Any]:
        plan = db.get_latest_published_care_plan(user["id"])
        history = [
            p
            for p in db.list_care_plans_for_patient(user["id"], include_drafts=False)
            if p.get("status") == "ARCHIVED"
        ]
        milestones = db.list_milestones(plan["id"]) if plan else []
        checkins = db.list_checkins_for_patient(user["id"])
        alerts = db.list_alerts_for_patient(user["id"])
        active_watch_alert = next((a for a in alerts if a["status"] == "OPEN"), None)
        stabilized_followup_alert = next(
            (a for a in alerts if a["status"] == "STABILIZED_FOLLOWUP"), None
        )
        reminders = (
            db.list_reminders_for_patient(user["id"], care_plan_id=plan["id"])
            if plan
            else []
        )
        pending_labs = db.list_pending_labs_for_patient(user["id"])
        chat_messages = db.list_chat_messages_for_patient(user["id"])
        med_safety_checks = db.list_med_safety_checks_for_patient(user["id"])
        byo_status = _resolve_byo_status(user)
        cookie_used = read_usage_cookie(request, cfg.session_secret, user["id"])
        quota_status = quota.get_status(
            db_user_used=int(user.get("credits_used", 0)),
            cookie_user_used=cookie_used,
            using_byo=byo_status.enabled,
        )
        return {
            "user": db.get_public_profile(user),
            "care_plan": plan,
            "care_plan_history": history,
            "milestones": milestones,
            "checkins": checkins,
            "alerts": alerts,
            "active_watch_alert": active_watch_alert,
            "stabilized_followup_alert": stabilized_followup_alert,
            "reminders": reminders,
            "pending_labs": pending_labs,
            "chat_messages": chat_messages,
            "med_safety_checks": med_safety_checks,
            "byo": byo_status.model_dump(),
            "quota": quota_status,
        }

    @app.patch("/api/patient/safety-profile")
    def patient_update_safety_profile(
        payload: SafetyProfileUpdate,
        user: dict[str, Any] = Depends(require_roles("patient")),
    ) -> dict[str, Any]:
        updated = db.update_safety_profile(
            user["id"],
            allergies=payload.allergies,
            home_medications=payload.home_medications,
            chronic_conditions=payload.chronic_conditions,
            guardian_name=payload.guardian_name,
            guardian_relationship=payload.guardian_relationship,
            guardian_contact=payload.guardian_contact,
            updated_by_name=user["full_name"],
            confirmed_by_patient=True,
        )
        has_active_plan = bool(db.get_latest_published_care_plan(user["id"]))
        return {
            "user": db.get_public_profile(updated),  # type: ignore[arg-type]
            "notify_care_team": has_active_plan,
        }

    @app.post("/api/patient/ping-back")
    def patient_ping_back(
        payload: PatientPingBackRequest,
        user: dict[str, Any] = Depends(require_roles("patient")),
    ) -> dict[str, Any]:
        return workflow.submit_patient_ping_back(
            patient_id=user["id"], message=payload.message
        )

    @app.post("/api/patient/hourly-update")
    def patient_hourly_update(
        payload: HourlyUpdateRequest,
        request: Request,
        response: Response,
        user: dict[str, Any] = Depends(require_roles("patient")),
    ) -> dict[str, Any]:
        _audit(request, user, "SUBMIT_HOURLY_UPDATE", "clinician_alert", resource_id=payload.alert_id, patient_id=user["id"])
        return _run_metered_ai_call(
            request=request,
            response=response,
            user=user,
            action_fn=lambda api_key, using_byo: workflow.submit_hourly_status_update(
                patient_id=user["id"],
                alert_id=payload.alert_id,
                trend=payload.trend,
                status_note=payload.status_note,
                temperature=payload.temperature,
                pain_level=payload.pain_level,
                api_key=api_key,
                using_byo=using_byo,
            ),
        )

    @app.post("/api/patient/quick-ok")
    def patient_quick_ok(
        payload: QuickOkCheckinRequest,
        user: dict[str, Any] = Depends(require_roles("patient")),
    ) -> dict[str, Any]:
        return workflow.submit_quick_ok_checkin(
            patient_id=user["id"], day_number=payload.day_number
        )

    @app.post("/api/patient/med-pickup")
    def patient_med_pickup(
        payload: MedPickupUpdateRequest,
        user: dict[str, Any] = Depends(require_roles("patient")),
    ) -> dict[str, Any]:
        return workflow.record_med_pickup_status(
            patient_id=user["id"],
            status_val=payload.status,
            issue_type=payload.issue_type,
            missing_meds=payload.missing_meds,
            note=payload.note,
        )

    @app.post("/api/patient/teach-back")
    def patient_teach_back(
        payload: TeachBackSubmitRequest,
        user: dict[str, Any] = Depends(require_roles("patient")),
    ) -> dict[str, Any]:
        plan = db.get_care_plan_by_id(payload.care_plan_id)
        if not plan or plan.get("patient_id") != user["id"]:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Care plan not found."
            )
        score_label = f"{payload.score}/{payload.total}"
        updated = db.record_teach_back(user["id"], score_label=score_label)
        return {"user": db.get_public_profile(updated or user)}

    @app.patch("/api/patient/labs/{lab_id}")
    def patient_complete_lab(
        lab_id: str,
        payload: UpdatePendingLabRequest,
        user: dict[str, Any] = Depends(require_roles("patient")),
    ) -> dict[str, Any]:
        if payload.status != "COMPLETED":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Patients can only mark pending labs as COMPLETED.",
            )
        updated = db.update_pending_lab_status(
            lab_id,
            user["id"],
            status="COMPLETED",
            result_note=payload.result_note,
            updated_by_name=user["full_name"],
        )
        if not updated:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Pending lab not found."
            )
        return {"lab": updated}

    @app.get("/api/patient/reminders.ics")
    def patient_reminders_ics(
        user: dict[str, Any] = Depends(require_roles("patient"))
    ) -> Response:
        ics = workflow.build_reminders_ics(user["id"])
        return Response(
            content=ics,
            media_type="text/calendar",
            headers={
                "Content-Disposition": 'attachment; filename="recovery-reminders.ics"'
            },
        )

    @app.post("/api/patient/med-check")
    async def patient_med_check(
        request: Request,
        response: Response,
        medication_query: str = Form(""),
        already_took: bool = Form(False),
        photo: UploadFile | None = File(None),
        user: dict[str, Any] = Depends(require_roles("patient")),
    ) -> dict[str, Any]:
        image_bytes: bytes | None = None
        image_content_type: str | None = None
        if photo is not None and photo.filename:
            image_bytes = await photo.read()
            image_content_type = photo.content_type
        return _run_metered_ai_call(
            request=request,
            response=response,
            user=user,
            action_fn=lambda api_key, using_byo: workflow.submit_medication_safety_check(
                patient_id=user["id"],
                medication_query=medication_query,
                image_bytes=image_bytes,
                image_content_type=image_content_type,
                already_took=already_took,
                api_key=api_key,
                using_byo=using_byo,
            ),
        )

    @app.post("/api/patient/chat")
    def patient_recovery_chat(
        payload: PatientChatRequest,
        request: Request,
        response: Response,
        user: dict[str, Any] = Depends(require_roles("patient")),
    ) -> dict[str, Any]:
        return _run_metered_ai_call(
            request=request,
            response=response,
            user=user,
            action_fn=lambda api_key, using_byo: workflow.submit_recovery_chat(
                patient_id=user["id"],
                message=payload.message,
                api_key=api_key,
                using_byo=using_byo,
            ),
        )

    @app.get("/api/patient/handoff")
    def patient_handoff_card(
        user: dict[str, Any] = Depends(require_roles("patient"))
    ) -> dict[str, Any]:
        return workflow.build_live_recovery_card(user["id"])

    @app.post("/api/patient/checkin")
    async def patient_checkin(
        request: Request,
        response: Response,
        day_number: int = Form(..., ge=1, le=30),
        meds_taken_json: str = Form("[]"),
        symptoms_text: str = Form(""),
        photo: UploadFile | None = File(None),
        user: dict[str, Any] = Depends(require_roles("patient")),
    ) -> dict[str, Any]:
        if len(symptoms_text) > 1000:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Symptom description must be 1,000 characters or fewer.",
            )
        try:
            meds_taken = json.loads(meds_taken_json)
            if not isinstance(meds_taken, list):
                raise ValueError("Expected list")
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid medication checklist payload.",
            ) from exc

        image_bytes: bytes | None = None
        image_content_type: str | None = None
        if photo is not None and photo.filename:
            image_bytes = await photo.read()
            image_content_type = photo.content_type

        return _run_metered_ai_call(
            request=request,
            response=response,
            user=user,
            action_fn=lambda api_key, using_byo: workflow.submit_daily_pulse(
                patient_id=user["id"],
                day_number=day_number,
                meds_taken=meds_taken,
                symptoms_text=symptoms_text,
                image_bytes=image_bytes,
                image_content_type=image_content_type,
                api_key=api_key,
                using_byo=using_byo,
            ),
        )

    return app


app = create_app()
