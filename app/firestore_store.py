"""Google Cloud Firestore Native Mode repository (Always-Free tier, zero composite indexes)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from app.config import Settings
from app.store import (
    Store,
    build_reminders_for_milestones,
    compute_alert_sla_status,
    compute_next_hourly_checkin_at,
    default_safety_profile,
    generate_care_code,
    new_id,
    normalize_safety_profile,
    utc_now_iso,
)

RISK_ORDER = {"HIGH": 0, "MODERATE": 1, "LOW": 2}
STATUS_ORDER = {"OPEN": 0, "STABILIZED_FOLLOWUP": 1, "ACKNOWLEDGED": 2}


def _snap_to_dict(snap: Any) -> dict[str, Any] | None:
    if not snap or not getattr(snap, "exists", False):
        return None
    data = dict(snap.to_dict() or {})
    data.setdefault("id", snap.id)
    return data


class FirestoreStore:
    """Drop-in Firestore implementation matching Store's repository interface.

    Uses single-field equality filters + in-Python sorting so no custom composite
    indexes are required on Cloud Run.
    """

    def __init__(
        self,
        *,
        project_id: str = "",
        database: str = "(default)",
        client: Any | None = None,
    ) -> None:
        if client is not None:
            self._db = client
        else:
            from google.cloud import firestore

            self._db = firestore.Client(
                project=project_id or None,
                database=database or "(default)",
            )

    def _col(self, name: str):
        return self._db.collection(name)

    def close(self) -> None:
        return None

    def count_users(self) -> int:
        return sum(1 for _ in self._col("users").stream())

    def seed_demo_sandbox(self) -> None:
        # Demo seeding is intentionally disabled on Cloud Run / Identity Platform.
        return None

    # ------------------------------------------------------------------
    # Hospitals
    # ------------------------------------------------------------------

    def create_hospital(self, name: str, care_code: str | None = None) -> dict[str, Any]:
        hosp_id = new_id("hosp")
        code = (care_code or generate_care_code("HOSP")).upper()
        while self.get_hospital_by_care_code(code) is not None:
            code = generate_care_code("HOSP")
        doc = {
            "id": hosp_id,
            "name": name.strip(),
            "care_code": code,
            "byo_shared_admin_id": None,
            "created_at": utc_now_iso(),
        }
        self._col("hospitals").document(hosp_id).set(doc)
        return dict(doc)

    def get_hospital(self, hospital_id: str) -> dict[str, Any] | None:
        return _snap_to_dict(self._col("hospitals").document(hospital_id).get())

    def get_hospital_by_care_code(self, care_code: str) -> dict[str, Any] | None:
        target = care_code.strip().upper()
        for snap in self._col("hospitals").where("care_code", "==", target).stream():
            return _snap_to_dict(snap)
        return None

    def set_hospital_byo_sharing(
        self, hospital_id: str, admin_user_id: str | None
    ) -> dict[str, Any] | None:
        ref = self._col("hospitals").document(hospital_id)
        if not ref.get().exists:
            return None
        ref.update({"byo_shared_admin_id": admin_user_id})
        return self.get_hospital(hospital_id)

    def get_hospital_shared_byo_admin(self, hospital_id: str) -> dict[str, Any] | None:
        hosp = self.get_hospital(hospital_id)
        if not hosp or not hosp.get("byo_shared_admin_id"):
            return None
        admin = self.get_user_by_id(hosp["byo_shared_admin_id"])
        if (
            not admin
            or not admin.get("is_active", 1)
            or not admin.get("byo_enabled", 0)
        ):
            return None
        return admin

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------

    def create_user(
        self,
        *,
        user_id: str,
        email: str,
        full_name: str,
        role: str,
        local_password_hash: str | None = None,
        hospital_id: str | None = None,
        care_code: str | None = None,
        assigned_clinician_id: str | None = None,
        preferred_language: str = "English",
    ) -> dict[str, Any]:
        code = care_code.upper() if care_code else None
        if role == "direct_clinician" and not code:
            code = generate_care_code("DR")
            while self.get_clinician_by_care_code(code) is not None:
                code = generate_care_code("DR")
        doc = {
            "id": user_id,
            "email": email.strip().lower(),
            "local_password_hash": local_password_hash,
            "full_name": full_name.strip(),
            "role": role,
            "hospital_id": hospital_id,
            "care_code": code,
            "assigned_clinician_id": assigned_clinician_id,
            "account_status": "ACTIVE",
            "invite_code": None,
            "preferred_language": preferred_language,
            "is_active": 1,
            "credits_used": 0,
            "byo_enabled": 0,
            "byo_masked_hint": None,
            "created_at": utc_now_iso(),
        }
        self._col("users").document(user_id).set(doc)
        return dict(doc)

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        return _snap_to_dict(self._col("users").document(user_id).get())

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        target = email.strip().lower()
        for snap in self._col("users").where("email", "==", target).stream():
            return _snap_to_dict(snap)
        return None

    def get_clinician_by_care_code(self, care_code: str) -> dict[str, Any] | None:
        target = care_code.strip().upper()
        for snap in self._col("users").where("care_code", "==", target).stream():
            data = _snap_to_dict(snap)
            if data and data.get("role") == "direct_clinician" and data.get("is_active", 1):
                return data
        return None

    def _generate_unique_invite_code(self) -> str:
        code = generate_care_code("PAT")
        while self.get_pending_patient_by_invite_code(code) is not None:
            code = generate_care_code("PAT")
        return code

    def get_safety_profile(self, user: dict[str, Any]) -> dict[str, Any]:
        return normalize_safety_profile(user.get("safety_profile"))

    def update_safety_profile(
        self,
        patient_id: str,
        *,
        allergies: list[str],
        home_medications: list[str],
        chronic_conditions: list[str],
        guardian_name: str | None,
        guardian_relationship: str | None,
        guardian_contact: str | None,
        updated_by_name: str,
        confirmed_by_patient: bool = False,
    ) -> dict[str, Any] | None:
        user = self.get_user_by_id(patient_id)
        if not user:
            return None
        existing = self.get_safety_profile(user)
        now = utc_now_iso()
        updated = normalize_safety_profile(
            {
                "allergies": allergies,
                "home_medications": home_medications,
                "chronic_conditions": chronic_conditions,
                "guardian_name": guardian_name,
                "guardian_relationship": guardian_relationship,
                "guardian_contact": guardian_contact,
                "patient_confirmed_at": now
                if confirmed_by_patient
                else existing.get("patient_confirmed_at"),
                "updated_by": updated_by_name,
                "updated_at": now,
            }
        )
        self._col("users").document(patient_id).update({"safety_profile": updated})
        self.sync_guardian_reminders_for_active_plan(patient_id)
        return self.get_user_by_id(patient_id)

    def sync_guardian_reminders_for_active_plan(self, patient_id: str) -> None:
        patient = self.get_user_by_id(patient_id)
        if not patient:
            return
        sp = self.get_safety_profile(patient)
        guardian_name = sp.get("guardian_name")
        guardian_rel = sp.get("guardian_relationship") or "Guardian"
        guardian_contact = sp.get("guardian_contact")
        if not (guardian_name or guardian_contact):
            return
        plan = self.get_latest_published_care_plan(patient_id)
        if not plan:
            return
        g_label = f"{guardian_name or 'Guardian'} ({guardian_rel})"
        if guardian_contact:
            g_label += f" · {guardian_contact}"
        existing_rems = [
            d
            for d in (
                _snap_to_dict(s)
                for s in self._col("reminders").where("patient_id", "==", patient_id).stream()
            )
            if d and d.get("care_plan_id") == plan["id"] and d.get("recipient_type") == "GUARDIAN"
        ]
        existing_days: set[int] = set()
        for r in existing_rems:
            existing_days.add(int(r.get("day_number", 0)))
            if r.get("status") == "SCHEDULED":
                self._col("reminders").document(r["id"]).update({"recipient_label": g_label})
        milestones = self.list_milestones(plan["id"])
        diagnosis_plain = (plan.get("structured") or {}).get(
            "diagnosis_plain", "Recovery Care"
        )
        now = utc_now_iso()
        for m in milestones:
            day = int(m["day_number"])
            if day in existing_days:
                continue
            rem_id = new_id("rem")
            self._col("reminders").document(rem_id).set(
                {
                    "id": rem_id,
                    "patient_id": patient_id,
                    "care_plan_id": plan["id"],
                    "day_number": day,
                    "recipient_type": "GUARDIAN",
                    "recipient_label": g_label,
                    "title": f"Guardian Reminder · Day {day}: {m['title']}",
                    "message": f"Please help check in on Day {day} ({diagnosis_plain}) and confirm medications and warning signs.",
                    "status": "SCHEDULED",
                    "sent_at": None,
                    "created_at": now,
                }
            )

    def complete_and_discharge_patient(
        self,
        patient_id: str,
        *,
        summary_note: str = "",
        reopen_hours: int = 48,
    ) -> dict[str, Any] | None:
        ref = self._col("users").document(patient_id)
        if not ref.get().exists:
            return None
        now_dt = datetime.now(timezone.utc)
        ref.update(
            {
                "episode_status": "DISCHARGED",
                "discharged_at": now_dt.isoformat(),
                "reopen_until": (now_dt + timedelta(hours=reopen_hours)).isoformat(),
                "discharge_summary_note": summary_note.strip(),
            }
        )
        for snap in self._col("reminders").where("patient_id", "==", patient_id).stream():
            d = _snap_to_dict(snap)
            if d and d.get("status") == "SCHEDULED":
                self._col("reminders").document(d["id"]).update({"status": "CANCELLED"})
        return self.get_user_by_id(patient_id)

    def create_pending_patient(
        self,
        *,
        full_name: str,
        email: str | None = None,
        hospital_id: str | None = None,
        assigned_clinician_id: str | None = None,
        preferred_language: str = "English",
        safety_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cleaned_email = (email or "").strip().lower()
        if cleaned_email and self.get_user_by_email(cleaned_email) is not None:
            raise ValueError("A user with this email already exists.")
        user_id = new_id("usr")
        stored_email = cleaned_email or f"pending_{user_id}@invite.local"
        code = self._generate_unique_invite_code()
        now = utc_now_iso()
        normalized_sp = normalize_safety_profile(safety_profile or {})
        normalized_sp["updated_at"] = now
        doc = {
            "id": user_id,
            "email": stored_email,
            "local_password_hash": None,
            "full_name": full_name.strip(),
            "role": "patient",
            "hospital_id": hospital_id,
            "care_code": None,
            "assigned_clinician_id": assigned_clinician_id,
            "account_status": "PENDING",
            "invite_code": code,
            "preferred_language": preferred_language,
            "safety_profile": normalized_sp,
            "episode_status": "MONITORING",
            "discharged_at": None,
            "reopen_until": None,
            "discharge_summary_note": None,
            "is_active": 1,
            "credits_used": 0,
            "byo_enabled": 0,
            "byo_masked_hint": None,
            "created_at": now,
        }
        self._col("users").document(user_id).set(doc)
        return dict(doc)

    def regenerate_patient_invite_code(self, patient_id: str) -> dict[str, Any] | None:
        user = self.get_user_by_id(patient_id)
        if not user or user.get("role") != "patient" or user.get("account_status") != "PENDING":
            return None
        code = self._generate_unique_invite_code()
        self._col("users").document(patient_id).update({"invite_code": code})
        return self.get_user_by_id(patient_id)

    def get_pending_patient_by_invite_code(self, invite_code: str) -> dict[str, Any] | None:
        target = invite_code.strip().upper()
        for snap in self._col("users").where("invite_code", "==", target).stream():
            d = _snap_to_dict(snap)
            if not d or d.get("role") != "patient" or d.get("account_status") != "PENDING":
                continue
            raw_email = str(d.get("email") or "")
            d["prefilled_email"] = (
                None if raw_email.endswith("@invite.local") else raw_email
            )
            hosp = self.get_hospital(d["hospital_id"]) if d.get("hospital_id") else None
            doc = self.get_user_by_id(d["assigned_clinician_id"]) if d.get("assigned_clinician_id") else None
            d["hospital_name"] = hosp["name"] if hosp else None
            d["assigned_clinician_name"] = doc["full_name"] if doc else None
            return d
        return None

    def activate_pending_patient(
        self,
        *,
        patient_id: str,
        email: str,
        full_name: str,
        local_password_hash: str | None = None,
    ) -> dict[str, Any]:
        cleaned_email = email.strip().lower()
        existing = self.get_user_by_email(cleaned_email)
        if existing and existing["id"] != patient_id:
            raise ValueError("An account with this email already exists.")
        self._col("users").document(patient_id).update(
            {
                "email": cleaned_email,
                "full_name": full_name.strip(),
                "local_password_hash": local_password_hash,
                "account_status": "ACTIVE",
                "invite_code": None,
                "is_active": 1,
            }
        )
        return self.get_user_by_id(patient_id)  # type: ignore[return-value]

    def set_user_active(self, user_id: str, is_active: bool) -> dict[str, Any] | None:
        ref = self._col("users").document(user_id)
        if not ref.get().exists:
            return None
        ref.update({"is_active": 1 if is_active else 0})
        return self.get_user_by_id(user_id)

    def assign_hospital_patient(
        self,
        patient_id: str,
        hospital_id: str,
        clinician_id: str,
        *,
        reroute_open_alerts: bool = True,
    ) -> dict[str, Any] | None:
        patient = self.get_user_by_id(patient_id)
        if not patient or patient.get("hospital_id") != hospital_id:
            return None
        self._col("users").document(patient_id).update(
            {"assigned_clinician_id": clinician_id}
        )
        for snap in self._col("care_plans").where("patient_id", "==", patient_id).stream():
            d = _snap_to_dict(snap)
            if d and d.get("hospital_id") == hospital_id:
                self._col("care_plans").document(d["id"]).update(
                    {"clinician_id": clinician_id}
                )
        if reroute_open_alerts:
            now = utc_now_iso()
            for snap in self._col("clinician_alerts").where("patient_id", "==", patient_id).stream():
                d = _snap_to_dict(snap)
                if (
                    d
                    and d.get("hospital_id") == hospital_id
                    and d.get("status") in {"OPEN", "STABILIZED_FOLLOWUP"}
                ):
                    self._col("clinician_alerts").document(d["id"]).update(
                        {"clinician_id": clinician_id, "updated_at": now}
                    )
        return self.get_user_by_id(patient_id)

    def list_hospital_clinicians(self, hospital_id: str) -> list[dict[str, Any]]:
        users_in_hosp = [
            _snap_to_dict(s)
            for s in self._col("users").where("hospital_id", "==", hospital_id).stream()
        ]
        users_in_hosp = [u for u in users_in_hosp if u]
        patients = [u for u in users_in_hosp if u.get("role") == "patient"]
        open_alerts = [
            d
            for d in (
                _snap_to_dict(s)
                for s in self._col("clinician_alerts").where("hospital_id", "==", hospital_id).stream()
            )
            if d and d.get("status") in {"OPEN", "STABILIZED_FOLLOWUP"}
        ]
        clinicians = [u for u in users_in_hosp if u.get("role") == "hospital_clinician"]
        for c in clinicians:
            c["patient_count"] = sum(
                1 for p in patients if p.get("assigned_clinician_id") == c["id"]
            )
            c["open_alert_count"] = sum(
                1 for a in open_alerts if a.get("clinician_id") == c["id"]
            )
        clinicians.sort(key=lambda x: x.get("created_at", ""))
        return clinicians

    def list_patients_for_clinician(self, user: dict[str, Any]) -> list[dict[str, Any]]:
        role = user["role"]
        if role == "hospital_admin":
            raw = [
                _snap_to_dict(s)
                for s in self._col("users").where("hospital_id", "==", user["hospital_id"]).stream()
            ]
            patients = [u for u in raw if u and u.get("role") == "patient"]
        elif role == "hospital_clinician":
            raw = [
                _snap_to_dict(s)
                for s in self._col("users").where("assigned_clinician_id", "==", user["id"]).stream()
            ]
            patients = [
                u for u in raw
                if u and u.get("role") == "patient" and u.get("hospital_id") == user["hospital_id"]
            ]
        elif role == "direct_clinician":
            raw = [
                _snap_to_dict(s)
                for s in self._col("users").where("assigned_clinician_id", "==", user["id"]).stream()
            ]
            patients = [u for u in raw if u and u.get("role") == "patient"]
        else:
            return []

        for p in patients:
            doc = self.get_user_by_id(p["assigned_clinician_id"]) if p.get("assigned_clinician_id") else None
            p["assigned_clinician_name"] = doc["full_name"] if doc else None
            p_alerts = [
                d
                for d in (
                    _snap_to_dict(s)
                    for s in self._col("clinician_alerts").where("patient_id", "==", p["id"]).stream()
                )
                if d and d.get("status") in {"OPEN", "STABILIZED_FOLLOWUP"}
            ]
            p["open_alert_count"] = len(p_alerts)
            plans = self.list_care_plans_for_patient(p["id"], include_drafts=True)
            p["latest_plan_at"] = plans[0]["created_at"] if plans else None

        patients.sort(key=lambda x: x.get("full_name", "").lower())
        return patients

    def get_public_profile(
        self, user: dict[str, Any], *, include_invite_code: bool = False
    ) -> dict[str, Any]:
        hosp = self.get_hospital(user["hospital_id"]) if user.get("hospital_id") else None
        doc = self.get_user_by_id(user["assigned_clinician_id"]) if user.get("assigned_clinician_id") else None
        raw_email = str(user.get("email") or "")
        display_email = "" if raw_email.endswith("@invite.local") else raw_email
        return {
            "id": user["id"],
            "email": display_email,
            "full_name": user["full_name"],
            "role": user["role"],
            "hospital_id": user.get("hospital_id"),
            "hospital_name": hosp["name"] if hosp else None,
            "care_code": user.get("care_code"),
            "assigned_clinician_id": user.get("assigned_clinician_id"),
            "assigned_clinician_name": doc["full_name"] if doc else None,
            "account_status": user.get("account_status") or "ACTIVE",
            "invite_code": user.get("invite_code") if include_invite_code else None,
            "preferred_language": user.get("preferred_language") or "English",
            "episode_status": user.get("episode_status") or "MONITORING",
            "discharged_at": user.get("discharged_at"),
            "reopen_until": user.get("reopen_until"),
            "discharge_summary_note": user.get("discharge_summary_note"),
            "med_pickup_status": user.get("med_pickup_status") or "UNKNOWN",
            "med_pickup_note": user.get("med_pickup_note"),
            "teach_back_completed_at": user.get("teach_back_completed_at"),
            "teach_back_score": user.get("teach_back_score"),
            "safety_profile": self.get_safety_profile(user),
            "is_active": bool(user.get("is_active", 1)),
            "credits_used": int(user.get("credits_used", 0)),
            "byo_enabled": bool(user.get("byo_enabled", 0)),
            "byo_masked_hint": user.get("byo_masked_hint"),
        }

    # ------------------------------------------------------------------
    # BYO Key Metadata
    # ------------------------------------------------------------------

    def update_byo_metadata(
        self, user_id: str, *, enabled: bool, masked_hint: str | None
    ) -> None:
        self._col("users").document(user_id).update(
            {"byo_enabled": 1 if enabled else 0, "byo_masked_hint": masked_hint}
        )

    def set_byo_enabled(self, user_id: str, enabled: bool) -> None:
        self._col("users").document(user_id).update(
            {"byo_enabled": 1 if enabled else 0}
        )

    # ------------------------------------------------------------------
    # Quota Ledger
    # ------------------------------------------------------------------

    def get_usage(self, scope_key: str) -> int:
        doc = _snap_to_dict(self._col("usage_ledger").document(scope_key).get())
        return int(doc.get("calls_used", 0)) if doc else 0

    def record_credit_usage(
        self, user_id: str, ip_hash: str, cookie_used: int = 0
    ) -> tuple[int, int]:
        user_ref = self._col("users").document(user_id)
        user_doc = _snap_to_dict(user_ref.get()) or {}
        new_user_used = max(int(user_doc.get("credits_used", 0)), cookie_used) + 1
        user_ref.update({"credits_used": new_user_used})

        ip_key = f"ip:{ip_hash}"
        ip_ref = self._col("usage_ledger").document(ip_key)
        ip_doc = _snap_to_dict(ip_ref.get()) or {}
        ip_ref.set({"calls_used": int(ip_doc.get("calls_used", 0)) + 1})

        global_ref = self._col("usage_ledger").document("global")
        global_doc = _snap_to_dict(global_ref.get()) or {}
        new_global_used = int(global_doc.get("calls_used", 0)) + 1
        global_ref.set({"calls_used": new_global_used})
        return new_user_used, new_global_used

    # ------------------------------------------------------------------
    # Care Plans, Milestones, Check-ins & Clinician Alerts
    # ------------------------------------------------------------------

    def save_draft_care_plan(
        self,
        *,
        patient_id: str,
        hospital_id: str | None,
        clinician_id: str | None,
        raw_note: str,
        structured: dict[str, Any],
        preferred_language: str = "English",
    ) -> dict[str, Any]:
        existing = self.list_care_plans_for_patient(patient_id, include_drafts=True)
        next_version = max((int(p.get("version_number", 0)) for p in existing), default=0) + 1
        plan_id = new_id("plan")
        doc = {
            "id": plan_id,
            "patient_id": patient_id,
            "hospital_id": hospital_id,
            "clinician_id": clinician_id,
            "raw_note": raw_note,
            "structured": structured,
            "status": "DRAFT",
            "version_number": next_version,
            "preferred_language": preferred_language,
            "approved_by": None,
            "approved_by_name": None,
            "approved_at": None,
            "created_at": utc_now_iso(),
        }
        self._col("care_plans").document(plan_id).set(doc)
        return dict(doc)

    def get_care_plan_by_id(self, plan_id: str) -> dict[str, Any] | None:
        return _snap_to_dict(self._col("care_plans").document(plan_id).get())

    def approve_and_publish_care_plan(
        self,
        *,
        plan_id: str,
        patient_id: str,
        actor: dict[str, Any],
        structured: dict[str, Any],
        preferred_language: str,
        milestones: list[dict[str, Any]],
        safety_acknowledged: bool = False,
        safety_ack_note: str = "",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        for snap in self._col("care_plans").where("patient_id", "==", patient_id).stream():
            d = _snap_to_dict(snap)
            if d and d.get("status") == "PUBLISHED" and d["id"] != plan_id:
                self._col("care_plans").document(d["id"]).update({"status": "ARCHIVED"})

        self._col("care_plans").document(plan_id).update(
            {
                "structured": structured,
                "status": "PUBLISHED",
                "preferred_language": preferred_language,
                "approved_by": actor["id"],
                "approved_by_name": actor["full_name"],
                "approved_at": now,
                "safety_acknowledged": bool(safety_acknowledged),
                "safety_acknowledged_by": actor["full_name"] if safety_acknowledged else None,
                "safety_acknowledged_at": now if safety_acknowledged else None,
                "safety_ack_note": safety_ack_note.strip() if safety_acknowledged else None,
            }
        )
        self._col("users").document(patient_id).update(
            {
                "preferred_language": preferred_language,
                "episode_status": "MONITORING",
                "discharged_at": None,
                "reopen_until": None,
                "teach_back_completed_at": None,
                "teach_back_score": None,
            }
        )

        for snap in self._col("milestones").where("care_plan_id", "==", plan_id).stream():
            self._col("milestones").document(snap.id).delete()
        for m in milestones:
            ms_id = new_id("ms")
            self._col("milestones").document(ms_id).set(
                {
                    "id": ms_id,
                    "care_plan_id": plan_id,
                    "patient_id": patient_id,
                    "day_number": m["day_number"],
                    "title": m["title"],
                    "focus": m["focus"],
                    "status": "UPCOMING",
                    "updated_at": now,
                }
            )
        for snap in self._col("reminders").where("patient_id", "==", patient_id).stream():
            d = _snap_to_dict(snap)
            if d and d.get("status") == "SCHEDULED":
                self._col("reminders").document(d["id"]).update({"status": "CANCELLED"})
        patient = self.get_user_by_id(patient_id)
        sp = self.get_safety_profile(patient) if patient else default_safety_profile()
        for rem in build_reminders_for_milestones(
            patient_id=patient_id,
            care_plan_id=plan_id,
            milestones=milestones,
            safety_profile=sp,
            diagnosis_plain=structured.get("diagnosis_plain", "Recovery Care"),
            now=now,
        ):
            self._col("reminders").document(rem["id"]).set(rem)
        for snap in self._col("pending_labs").where("patient_id", "==", patient_id).stream():
            d = _snap_to_dict(snap)
            if d and d.get("status") == "PENDING":
                self._col("pending_labs").document(d["id"]).delete()
        for lab in structured.get("pending_labs") or []:
            if not isinstance(lab, dict) or not (lab.get("name") or "").strip():
                continue
            lab_id = new_id("lab")
            self._col("pending_labs").document(lab_id).set(
                {
                    "id": lab_id,
                    "patient_id": patient_id,
                    "care_plan_id": plan_id,
                    "name": str(lab.get("name", "")).strip(),
                    "due_window": str(lab.get("due_window", "As scheduled")).strip(),
                    "purpose": str(lab.get("purpose", "Follow-up monitoring")).strip(),
                    "status": "PENDING",
                    "result_note": None,
                    "updated_by": None,
                    "created_at": now,
                    "updated_at": now,
                }
            )
        return self.get_care_plan_by_id(plan_id)  # type: ignore[return-value]

    def list_reminders_for_patient(self, patient_id: str) -> list[dict[str, Any]]:
        status_ord = {"SENT": 0, "SCHEDULED": 1, "CANCELLED": 2}
        rems = [
            d
            for d in (
                _snap_to_dict(s)
                for s in self._col("reminders").where("patient_id", "==", patient_id).stream()
            )
            if d
        ]
        rems.sort(
            key=lambda r: (
                status_ord.get(r.get("status", "SCHEDULED"), 9),
                -(
                    datetime.fromisoformat(str(r["sent_at"]).replace("Z", "+00:00")).timestamp()
                    if r.get("status") == "SENT" and r.get("sent_at")
                    else 0.0
                ),
                int(r.get("day_number", 0)),
                r.get("recipient_type", ""),
            )
        )
        return rems

    def mark_reminder_sent(self, reminder_id: str, patient_id: str) -> dict[str, Any] | None:
        ref = self._col("reminders").document(reminder_id)
        d = _snap_to_dict(ref.get())
        if not d or d.get("patient_id") != patient_id:
            return None
        ref.update({"status": "SENT", "sent_at": utc_now_iso()})
        return _snap_to_dict(ref.get())

    def get_latest_published_care_plan(self, patient_id: str) -> dict[str, Any] | None:
        plans = [
            p
            for p in self.list_care_plans_for_patient(patient_id, include_drafts=False)
            if p.get("status") == "PUBLISHED"
        ]
        return plans[0] if plans else None

    def get_latest_draft_care_plan(self, patient_id: str) -> dict[str, Any] | None:
        plans = [
            p
            for p in self.list_care_plans_for_patient(patient_id, include_drafts=True)
            if p.get("status") == "DRAFT"
        ]
        return plans[0] if plans else None

    def list_care_plans_for_patient(
        self, patient_id: str, *, include_drafts: bool = True
    ) -> list[dict[str, Any]]:
        plans = [
            d
            for d in (
                _snap_to_dict(s)
                for s in self._col("care_plans").where("patient_id", "==", patient_id).stream()
            )
            if d and (include_drafts or d.get("status") != "DRAFT")
        ]
        plans.sort(
            key=lambda p: (int(p.get("version_number", 0)), p.get("created_at", "")),
            reverse=True,
        )
        return plans

    def get_latest_care_plan(self, patient_id: str) -> dict[str, Any] | None:
        return self.get_latest_published_care_plan(patient_id)

    def list_milestones(self, care_plan_id: str) -> list[dict[str, Any]]:
        ms = [
            d
            for d in (
                _snap_to_dict(s)
                for s in self._col("milestones").where("care_plan_id", "==", care_plan_id).stream()
            )
            if d
        ]
        ms.sort(key=lambda x: int(x.get("day_number", 0)))
        return ms

    def update_milestone_status(
        self, care_plan_id: str, day_number: int, status: str
    ) -> None:
        now = utc_now_iso()
        for snap in self._col("milestones").where("care_plan_id", "==", care_plan_id).stream():
            d = _snap_to_dict(snap)
            if d and int(d.get("day_number", -1)) == int(day_number):
                self._col("milestones").document(d["id"]).update(
                    {"status": status, "updated_at": now}
                )

    def save_checkin(
        self,
        *,
        care_plan_id: str,
        patient_id: str,
        day_number: int,
        meds_taken: list[dict[str, Any]],
        symptoms_text: str,
        had_image: bool,
        triage: dict[str, Any],
    ) -> dict[str, Any]:
        checkin_id = new_id("chk")
        doc = {
            "id": checkin_id,
            "care_plan_id": care_plan_id,
            "patient_id": patient_id,
            "day_number": day_number,
            "meds_taken": meds_taken,
            "symptoms_text": symptoms_text,
            "had_image": bool(had_image),
            "triage": triage,
            "risk_level": triage["risk_level"],
            "created_at": utc_now_iso(),
        }
        self._col("checkins").document(checkin_id).set(doc)
        return dict(doc)

    def list_checkins_for_patient(self, patient_id: str) -> list[dict[str, Any]]:
        checkins = [
            d
            for d in (
                _snap_to_dict(s)
                for s in self._col("checkins").where("patient_id", "==", patient_id).stream()
            )
            if d
        ]
        checkins.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return checkins[:25]

    def list_hourly_updates_for_alert(self, alert_id: str) -> list[dict[str, Any]]:
        updates = [
            d
            for d in (
                _snap_to_dict(s)
                for s in self._col("hourly_updates").where("alert_id", "==", alert_id).stream()
            )
            if d
        ]
        updates.sort(key=lambda u: (int(u.get("hour_index", 0)), u.get("created_at", "")))
        for item in updates:
            item["guidance"] = dict(item.get("guidance") or {})
            item["emergency_warning"] = bool(item.get("emergency_warning", False))
        return updates

    def save_hourly_update(
        self,
        *,
        alert_id: str,
        patient_id: str,
        trend: str,
        status_note: str,
        temperature: str | None,
        pain_level: int | None,
        guidance: dict[str, Any],
        escalate_to_high: bool = False,
        clinician_trend_note: str = "",
        new_alert_status: str | None = None,
        severity_score: int | None = None,
        priority_tier: str | None = None,
        severity_factors: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        existing = self.list_hourly_updates_for_alert(alert_id)
        hour_index = len(existing) + 1
        upd_id = new_id("hru")
        now = utc_now_iso()
        emergency_flag = bool(guidance.get("emergency_warning", False))
        doc = {
            "id": upd_id,
            "alert_id": alert_id,
            "patient_id": patient_id,
            "hour_index": hour_index,
            "trend": trend,
            "status_note": status_note.strip(),
            "temperature": (temperature or "").strip() or None,
            "pain_level": pain_level,
            "guidance": guidance,
            "emergency_warning": emergency_flag,
            "created_at": now,
        }
        self._col("hourly_updates").document(upd_id).set(doc)
        alert_ref = self._col("clinician_alerts").document(alert_id)
        parent = _snap_to_dict(alert_ref.get())
        if parent:
            new_risk = "HIGH" if escalate_to_high else parent.get("risk_level", "MODERATE")
            trend_summary = (clinician_trend_note or status_note).strip()
            new_sbar = (
                f"{parent.get('sbar_summary', '')} [Hr {hour_index} {trend}: {trend_summary}]"
            )
            upd_fields: dict[str, Any] = {
                "risk_level": new_risk,
                "sbar_summary": new_sbar,
                "updated_at": now,
            }
            if new_alert_status:
                upd_fields["status"] = new_alert_status
            if severity_score is not None:
                upd_fields["severity_score"] = int(severity_score)
            if priority_tier:
                upd_fields["priority_tier"] = priority_tier
            if severity_factors is not None:
                upd_fields["severity_factors"] = severity_factors
            alert_ref.update(upd_fields)
        return dict(doc)

    def _hydrate_alert(self, d: dict[str, Any]) -> dict[str, Any]:
        patient = self.get_user_by_id(d["patient_id"]) if d.get("patient_id") else None
        clinician = self.get_user_by_id(d["clinician_id"]) if d.get("clinician_id") else None
        chk = _snap_to_dict(self._col("checkins").document(d["checkin_id"]).get()) if d.get("checkin_id") else None
        out = dict(d)
        out["patient_name"] = patient["full_name"] if patient else "Unknown"
        out["patient_email"] = patient["email"] if patient else ""
        out["clinician_name"] = clinician["full_name"] if clinician else None
        out["day_number"] = chk["day_number"] if chk else 1
        out["symptoms_text"] = chk["symptoms_text"] if chk else ""
        out["had_image"] = bool(chk["had_image"]) if chk else False
        out["severity_score"] = int(d.get("severity_score") if d.get("severity_score") is not None else 50)
        out["priority_tier"] = d.get("priority_tier") or (
            "P1_CRITICAL" if out["severity_score"] >= 70 else "P2_URGENT" if out["severity_score"] >= 40 else "P3_FOLLOWUP"
        )
        out["severity_factors"] = list(d.get("severity_factors") or [])
        hourly_updates = self.list_hourly_updates_for_alert(d["id"])
        out["hourly_updates"] = hourly_updates
        out["watch_active"] = bool(d.get("status") == "OPEN")
        out["needs_doctor_followup"] = d.get("status") in {"OPEN", "STABILIZED_FOLLOWUP"}
        last_ts = (
            hourly_updates[-1]["created_at"]
            if hourly_updates
            else d.get("created_at")
        )
        out["next_hourly_checkin_at"] = compute_next_hourly_checkin_at(
            d.get("status"), last_ts
        )
        sla_overdue, age_minutes = compute_alert_sla_status(
            d.get("status"),
            d.get("risk_level"),
            d.get("created_at"),
            hourly_updates,
        )
        out["sla_overdue"] = sla_overdue
        out["age_minutes"] = age_minutes
        return out

    def create_alert(
        self,
        *,
        checkin_id: str,
        patient_id: str,
        clinician_id: str | None,
        hospital_id: str | None,
        risk_level: str,
        sbar_summary: str,
        detected_signals: list[str],
        fhir_bundle: dict[str, Any],
        severity_score: int = 50,
        priority_tier: str = "P2_URGENT",
        severity_factors: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        alert_id = new_id("alrt")
        now = utc_now_iso()
        doc = {
            "id": alert_id,
            "checkin_id": checkin_id,
            "patient_id": patient_id,
            "clinician_id": clinician_id,
            "hospital_id": hospital_id,
            "risk_level": risk_level,
            "sbar_summary": sbar_summary,
            "detected_signals": detected_signals,
            "fhir_bundle": fhir_bundle,
            "status": "OPEN",
            "acknowledged_by": None,
            "acknowledged_by_name": None,
            "ack_note": None,
            "severity_score": int(severity_score),
            "priority_tier": priority_tier,
            "severity_factors": list(severity_factors or []),
            "created_at": now,
            "updated_at": now,
        }
        self._col("clinician_alerts").document(alert_id).set(doc)
        return self._hydrate_alert(doc)

    def get_alert_by_id(self, alert_id: str) -> dict[str, Any] | None:
        d = _snap_to_dict(self._col("clinician_alerts").document(alert_id).get())
        return self._hydrate_alert(d) if d else None

    def list_alerts_for_patient(self, patient_id: str) -> list[dict[str, Any]]:
        alerts = [
            d
            for d in (
                _snap_to_dict(s)
                for s in self._col("clinician_alerts").where("patient_id", "==", patient_id).stream()
            )
            if d
        ]
        alerts.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return [self._hydrate_alert(a) for a in alerts]

    def list_alerts_for_clinician(
        self,
        user: dict[str, Any],
        *,
        risk_level: str | None = None,
        clinician_id_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        role = user["role"]
        if role == "hospital_admin":
            raw = [
                _snap_to_dict(s)
                for s in self._col("clinician_alerts").where("hospital_id", "==", user["hospital_id"]).stream()
            ]
            alerts = [
                a for a in raw
                if a and (not clinician_id_filter or a.get("clinician_id") == clinician_id_filter)
            ]
        elif role == "hospital_clinician":
            raw = [
                _snap_to_dict(s)
                for s in self._col("clinician_alerts").where("clinician_id", "==", user["id"]).stream()
            ]
            alerts = [a for a in raw if a and a.get("hospital_id") == user["hospital_id"]]
        elif role == "direct_clinician":
            raw = [
                _snap_to_dict(s)
                for s in self._col("clinician_alerts").where("clinician_id", "==", user["id"]).stream()
            ]
            alerts = [a for a in raw if a]
        else:
            return []

        if risk_level:
            alerts = [a for a in alerts if a.get("risk_level") == risk_level.upper()]

        alerts.sort(
            key=lambda a: (
                STATUS_ORDER.get(a.get("status", "OPEN"), 9),
                -int(a.get("severity_score") if a.get("severity_score") is not None else 50),
                RISK_ORDER.get(a.get("risk_level", "LOW"), 9),
                a.get("created_at", ""),
            )
        )
        return [self._hydrate_alert(a) for a in alerts]

    def acknowledge_alert(
        self, alert_id: str, actor: dict[str, Any], note: str
    ) -> dict[str, Any] | None:
        ref = self._col("clinician_alerts").document(alert_id)
        if not ref.get().exists:
            return None
        ref.update(
            {
                "status": "ACKNOWLEDGED",
                "acknowledged_by": actor["id"],
                "acknowledged_by_name": actor["full_name"],
                "ack_note": note.strip(),
                "updated_at": utc_now_iso(),
            }
        )
        return self.get_alert_by_id(alert_id)

    # ------------------------------------------------------------------
    # Med Pickup, Teach-Back, Pending Labs, Chat & Pill-Bottle Checks
    # ------------------------------------------------------------------

    def update_med_pickup(
        self, patient_id: str, *, status: str, note: str
    ) -> dict[str, Any] | None:
        ref = self._col("users").document(patient_id)
        if not ref.get().exists:
            return None
        ref.update(
            {
                "med_pickup_status": status,
                "med_pickup_note": note.strip(),
                "med_pickup_updated_at": utc_now_iso(),
            }
        )
        return self.get_user_by_id(patient_id)

    def record_teach_back(
        self, patient_id: str, *, score_label: str
    ) -> dict[str, Any] | None:
        ref = self._col("users").document(patient_id)
        if not ref.get().exists:
            return None
        ref.update(
            {
                "teach_back_completed_at": utc_now_iso(),
                "teach_back_score": score_label,
            }
        )
        return self.get_user_by_id(patient_id)

    def list_pending_labs_for_patient(self, patient_id: str) -> list[dict[str, Any]]:
        ord_map = {"PENDING": 0, "COMPLETED": 1, "REVIEWED": 2}
        labs = [
            d
            for d in (
                _snap_to_dict(s)
                for s in self._col("pending_labs").where("patient_id", "==", patient_id).stream()
            )
            if d
        ]
        labs.sort(
            key=lambda x: (ord_map.get(x.get("status", "PENDING"), 9), x.get("created_at", ""))
        )
        return labs

    def update_pending_lab_status(
        self,
        lab_id: str,
        patient_id: str,
        *,
        status: str,
        result_note: str,
        updated_by_name: str,
    ) -> dict[str, Any] | None:
        ref = self._col("pending_labs").document(lab_id)
        doc = _snap_to_dict(ref.get())
        if not doc or doc.get("patient_id") != patient_id:
            return None
        ref.update(
            {
                "status": status,
                "result_note": result_note.strip() or None,
                "updated_by": updated_by_name,
                "updated_at": utc_now_iso(),
            }
        )
        return _snap_to_dict(ref.get())

    def save_chat_message(
        self,
        *,
        patient_id: str,
        care_plan_id: str | None,
        sender: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        msg_id = new_id("msg")
        doc = {
            "id": msg_id,
            "patient_id": patient_id,
            "care_plan_id": care_plan_id,
            "sender": sender,
            "content": content.strip(),
            "metadata": dict(metadata or {}),
            "created_at": utc_now_iso(),
        }
        self._col("chat_messages").document(msg_id).set(doc)
        return dict(doc)

    def list_chat_messages_for_patient(
        self, patient_id: str, *, limit: int = 30
    ) -> list[dict[str, Any]]:
        msgs = [
            d
            for d in (
                _snap_to_dict(s)
                for s in self._col("chat_messages").where("patient_id", "==", patient_id).stream()
            )
            if d
        ]
        msgs.sort(key=lambda m: m.get("created_at", ""))
        for m in msgs:
            m["metadata"] = dict(m.get("metadata") or {})
        return msgs[-limit:]

    def save_med_safety_check(
        self,
        *,
        patient_id: str,
        query_text: str,
        had_photo: bool,
        verdict: str,
        identified_item: str,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        chk_id = new_id("msc")
        doc = {
            "id": chk_id,
            "patient_id": patient_id,
            "query_text": query_text.strip(),
            "had_photo": bool(had_photo),
            "verdict": verdict,
            "identified_item": identified_item.strip(),
            "result": dict(result),
            "created_at": utc_now_iso(),
        }
        self._col("med_safety_checks").document(chk_id).set(doc)
        return dict(doc)

    def list_med_safety_checks_for_patient(
        self, patient_id: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        checks = [
            d
            for d in (
                _snap_to_dict(s)
                for s in self._col("med_safety_checks").where("patient_id", "==", patient_id).stream()
            )
            if d
        ]
        checks.sort(key=lambda c: c.get("created_at", ""), reverse=True)
        for c in checks:
            c["had_photo"] = bool(c.get("had_photo", False))
            c["result"] = dict(c.get("result") or {})
        return checks[:limit]

    # ------------------------------------------------------------------
    # HIPAA Technical Safeguard Audit Trail (zero raw PHI payloads)
    # ------------------------------------------------------------------

    def log_phi_event(
        self,
        *,
        actor_id: str | None,
        actor_role: str,
        hospital_id: str | None,
        action: str,
        resource_type: str,
        resource_id: str | None = None,
        patient_id: str | None = None,
        ip_hash: str = "",
        outcome: str = "SUCCESS",
    ) -> dict[str, Any]:
        log_id = new_id("aud")
        doc = {
            "id": log_id,
            "actor_id": actor_id,
            "actor_role": actor_role,
            "hospital_id": hospital_id,
            "action": action,
            "resource_type": resource_type,
            "resource_id": resource_id,
            "patient_id": patient_id,
            "ip_hash": ip_hash,
            "outcome": outcome,
            "created_at": utc_now_iso(),
        }
        self._col("phi_audit_logs").document(log_id).set(doc)
        return dict(doc)

    def list_phi_audit_logs(
        self, actor: dict[str, Any], *, limit: int = 100
    ) -> list[dict[str, Any]]:
        role = actor.get("role")
        if role == "hospital_admin" and actor.get("hospital_id"):
            logs = [
                d
                for d in (
                    _snap_to_dict(s)
                    for s in self._col("phi_audit_logs")
                    .where("hospital_id", "==", actor["hospital_id"])
                    .stream()
                )
                if d
            ]
        elif role == "direct_clinician":
            logs = [
                d
                for d in (
                    _snap_to_dict(s)
                    for s in self._col("phi_audit_logs")
                    .where("actor_id", "==", actor["id"])
                    .stream()
                )
                if d
            ]
        else:
            return []
        logs.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return logs[:limit]


def build_store(settings: Settings) -> Store | FirestoreStore:
    if settings.storage_backend == "firestore":
        return FirestoreStore(
            project_id=settings.gcp_project_id,
            database=settings.firestore_database,
        )
    return Store(settings.database_path)
