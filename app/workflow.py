"""CareWorkflowEngine: Temporal-ready 30-day stateful post-discharge recovery engine."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import HTTPException, status

from app.agents import (
    GeminiAgentRunner,
    MAX_DISCHARGE_IMAGE_DIM,
    build_fhir_alert_bundle,
    preprocess_discharge_attachment,
    preprocess_image_for_gemini,
)
from app.models import RiskTriageStructured
from app.severity import assess_clinical_severity

THIRTY_DAY_MILESTONES: list[dict[str, Any]] = [
    {
        "day_number": 1,
        "title": "Meds & Home Setup",
        "focus": "Verify prescriptions, review discharge instructions, confirm safe home setup.",
    },
    {
        "day_number": 3,
        "title": "Early Infection & Side-Effect Check",
        "focus": "Watch for early redness/swelling, fever, nausea, or adverse drug reactions.",
    },
    {
        "day_number": 7,
        "title": "First-Week Recovery Milestone",
        "focus": "Confirm symptom improvement, steady adherence, and follow-up booking.",
    },
    {
        "day_number": 14,
        "title": "Mid-Window Follow-Up",
        "focus": "Review wound/weight stability and readiness to expand daily activity.",
    },
    {
        "day_number": 30,
        "title": "30-Day Graduation",
        "focus": "Complete closed-loop recovery window and transition to routine care.",
    },
]


def _parse_iso_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


class CareWorkflowEngine:
    """Models the 30-day recovery lifecycle as a clean drop-in seam for Temporal Cloud."""

    def __init__(self, store: Any, agent_runner: GeminiAgentRunner) -> None:
        self.store = store
        self.agent_runner = agent_runner

    def draft_recovery_care_plan(
        self,
        *,
        patient_id: str,
        discharge_note: str,
        preferred_language: str = "English",
        attachment_bytes: bytes | None = None,
        attachment_content_type: str | None = None,
        api_key: str,
        using_byo: bool = False,
    ) -> dict[str, Any]:
        patient = self.store.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Patient not found.",
            )

        cleaned_note = discharge_note.strip()
        if not attachment_bytes and len(cleaned_note) < 20:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide a discharge note (at least 20 characters) or upload a discharge packet PDF/photo.",
            )

        attachment: tuple[str, str, str] | None = None
        if attachment_bytes:
            try:
                attachment = preprocess_discharge_attachment(
                    attachment_bytes, attachment_content_type
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc

        safety_profile = self.store.get_safety_profile(patient)
        structured = self.agent_runner.run_discharge_ingestion(
            api_key=api_key,
            discharge_note=cleaned_note,
            preferred_language=preferred_language,
            attachment=attachment,
            safety_profile=safety_profile,
            using_byo=using_byo,
        )
        raw_record = cleaned_note or "[Uploaded discharge packet file]"
        draft_plan = self.store.save_draft_care_plan(
            patient_id=patient["id"],
            hospital_id=patient.get("hospital_id"),
            clinician_id=patient.get("assigned_clinician_id"),
            raw_note=raw_record,
            structured=structured.model_dump(),
            preferred_language=preferred_language,
        )
        return {"care_plan": draft_plan}

    def publish_recovery_care_plan(
        self,
        *,
        patient_id: str,
        plan_id: str,
        actor: dict[str, Any],
        structured: dict[str, Any],
        preferred_language: str | None = None,
        safety_acknowledged: bool = False,
        safety_ack_note: str = "",
    ) -> dict[str, Any]:
        plan = self.store.get_care_plan_by_id(plan_id)
        if not plan or plan.get("patient_id") != patient_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Care plan draft not found for this patient.",
            )

        warnings = structured.get("safety_warnings") or []
        has_critical = any(
            str(w.get("severity", "")).upper() == "CRITICAL"
            for w in warnings
            if isinstance(w, dict)
        )
        if has_critical and not safety_acknowledged:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "This draft contains CRITICAL allergy or medication safety warnings. "
                    "Please review/edit the medications and check the Safety Acknowledgment "
                    "box before publishing."
                ),
            )

        final_lang = preferred_language or plan.get("preferred_language") or "English"
        published = self.store.approve_and_publish_care_plan(
            plan_id=plan_id,
            patient_id=patient_id,
            actor=actor,
            structured=structured,
            preferred_language=final_lang,
            milestones=THIRTY_DAY_MILESTONES,
            safety_acknowledged=safety_acknowledged or has_critical,
            safety_ack_note=safety_ack_note,
        )
        milestones = self.store.list_milestones(plan_id)
        reminders = self.store.list_reminders_for_patient(patient_id)
        return {
            "care_plan": published,
            "milestones": milestones,
            "reminders": reminders,
        }

    def submit_daily_pulse(
        self,
        *,
        patient_id: str,
        day_number: int,
        meds_taken: list[dict[str, Any]],
        symptoms_text: str,
        image_bytes: bytes | None,
        image_content_type: str | None,
        api_key: str,
        using_byo: bool = False,
    ) -> dict[str, Any]:
        patient = self.store.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Patient not found.",
            )
        if patient.get("episode_status") == "DISCHARGED":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Your monitoring episode is completed. Use the 2-day Ping Care Team option if you need to reach your doctor.",
            )
        plan = self.store.get_latest_published_care_plan(patient_id)
        if not plan:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Your care team has not published your 30-day care plan yet.",
            )

        image_b64: str | None = None
        if image_bytes:
            try:
                image_b64 = preprocess_image_for_gemini(image_bytes, image_content_type)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc

        safety_profile = self.store.get_safety_profile(patient)
        preferred_language = (
            plan.get("preferred_language")
            or patient.get("preferred_language")
            or "English"
        )
        triage = self.agent_runner.run_multimodal_triage(
            api_key=api_key,
            care_plan=plan["structured"],
            day_number=day_number,
            meds_taken=meds_taken,
            symptoms_text=symptoms_text,
            image_b64=image_b64,
            preferred_language=preferred_language,
            safety_profile=safety_profile,
            using_byo=using_byo,
        )

        severity = assess_clinical_severity(
            symptoms_text=symptoms_text,
            detected_signals=triage.detected_signals,
            ai_risk_level=triage.risk_level,
            safety_profile=safety_profile,
            meds_taken=meds_taken,
            med_pickup_status=patient.get("med_pickup_status") or "UNKNOWN",
            active_care_plan=plan["structured"],
        )
        triage_payload = triage.model_dump()
        triage_payload["severity"] = severity

        checkin = self.store.save_checkin(
            care_plan_id=plan["id"],
            patient_id=patient_id,
            day_number=day_number,
            meds_taken=meds_taken,
            symptoms_text=symptoms_text.strip(),
            had_image=bool(image_b64),
            triage=triage_payload,
        )

        escalate = (
            triage.risk_level in {"MODERATE", "HIGH"}
            or triage.escalation_recommended
            or severity["severity_score"] >= 40
        )
        new_status = "ESCALATED" if escalate else "COMPLETED"
        self.store.update_milestone_status(plan["id"], day_number, new_status)

        created_alert = None
        if escalate:
            fhir_bundle = build_fhir_alert_bundle(
                patient=patient,
                day_number=day_number,
                meds_taken=meds_taken,
                symptoms_text=symptoms_text,
                had_image=bool(image_b64),
                triage=triage,
            )
            created_alert = self.store.create_alert(
                checkin_id=checkin["id"],
                patient_id=patient["id"],
                clinician_id=patient.get("assigned_clinician_id"),
                hospital_id=patient.get("hospital_id"),
                risk_level=triage.risk_level,
                sbar_summary=triage.clinical_sbar_summary,
                detected_signals=triage.detected_signals,
                fhir_bundle=fhir_bundle,
                severity_score=severity["severity_score"],
                priority_tier=severity["priority_tier"],
                severity_factors=severity["severity_factors"],
            )

        milestones = self.store.list_milestones(plan["id"])
        return {
            "checkin": checkin,
            "triage": triage_payload,
            "severity": severity,
            "alert_created": created_alert,
            "milestones": milestones,
        }

    def submit_hourly_status_update(
        self,
        *,
        patient_id: str,
        alert_id: str,
        trend: str,
        status_note: str,
        temperature: str | None = None,
        pain_level: int | None = None,
        api_key: str,
        using_byo: bool = False,
    ) -> dict[str, Any]:
        alert = self.store.get_alert_by_id(alert_id)
        if not alert:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Alert not found.",
            )
        if alert.get("patient_id") != patient_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to update this alert.",
            )
        if alert.get("status") == "STABILIZED_FOLLOWUP":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Hourly checks stopped because your symptoms improved. Your doctor will still follow up — if symptoms worsen again, submit a new Daily Pulse Check.",
            )
        if alert.get("status") != "OPEN":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Your doctor has already reviewed and responded to this alert — the hourly watch has ended.",
            )

        patient = self.store.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Patient not found.",
            )
        plan = self.store.get_latest_published_care_plan(patient_id)
        safety_profile = self.store.get_safety_profile(patient)
        preferred_language = (
            (plan.get("preferred_language") if plan else None)
            or patient.get("preferred_language")
            or "English"
        )
        prior_updates = alert.get("hourly_updates") or []
        guidance = self.agent_runner.run_hourly_status_check(
            api_key=api_key,
            care_plan=(plan["structured"] if plan else {}),
            safety_profile=safety_profile,
            alert=alert,
            prior_hourly_updates=prior_updates,
            trend=trend,
            status_note=status_note,
            temperature=temperature,
            pain_level=pain_level,
            preferred_language=preferred_language,
            using_byo=using_byo,
        )
        watch_stopped = trend == "BETTER" and not bool(guidance.emergency_warning)
        escalate_to_high = trend == "WORSE" or bool(guidance.emergency_warning)
        simulated_updates = [
            *prior_updates,
            {
                "trend": trend,
                "status_note": status_note,
                "temperature": temperature,
                "pain_level": pain_level,
                "emergency_warning": bool(guidance.emergency_warning),
            },
        ]
        severity = assess_clinical_severity(
            symptoms_text=alert.get("symptoms_text", ""),
            detected_signals=alert.get("detected_signals") or [],
            ai_risk_level="HIGH" if escalate_to_high else alert.get("risk_level", "MODERATE"),
            safety_profile=safety_profile,
            med_pickup_status=patient.get("med_pickup_status") or "UNKNOWN",
            active_care_plan=(plan["structured"] if plan else None),
            temperature=temperature,
            pain_level=pain_level,
            hourly_updates=simulated_updates,
            stabilized_better=watch_stopped,
        )
        new_alert_status = "STABILIZED_FOLLOWUP" if watch_stopped else None
        trend_note = (
            f"{guidance.clinician_trend_note} (Hourly Watch paused after improvement; doctor follow-up still required)"
            if watch_stopped
            else guidance.clinician_trend_note
        )
        saved = self.store.save_hourly_update(
            alert_id=alert_id,
            patient_id=patient_id,
            trend=trend,
            status_note=status_note,
            temperature=temperature,
            pain_level=pain_level,
            guidance=guidance.model_dump(),
            escalate_to_high=escalate_to_high,
            clinician_trend_note=trend_note,
            new_alert_status=new_alert_status,
            severity_score=severity["severity_score"],
            priority_tier=severity["priority_tier"],
            severity_factors=severity["severity_factors"],
        )
        updated_alert = self.store.get_alert_by_id(alert_id)
        return {
            "hourly_update": saved,
            "guidance": guidance.model_dump(),
            "alert": updated_alert,
            "watch_stopped": watch_stopped,
            "severity": severity,
        }

    def can_actor_manage_alert(self, actor: dict[str, Any], alert: dict[str, Any]) -> bool:
        role = actor["role"]
        if role == "hospital_admin":
            return (
                bool(actor.get("hospital_id"))
                and alert.get("hospital_id") == actor.get("hospital_id")
            )
        if role == "hospital_clinician":
            return (
                bool(actor.get("hospital_id"))
                and alert.get("hospital_id") == actor.get("hospital_id")
                and alert.get("clinician_id") == actor["id"]
            )
        if role == "direct_clinician":
            return alert.get("clinician_id") == actor["id"]
        return False

    def acknowledge_alert(
        self,
        *,
        alert_id: str,
        actor: dict[str, Any],
        note: str,
        draft_updated_plan: bool = False,
        api_key: str = "",
        using_byo: bool = False,
    ) -> dict[str, Any]:
        alert = self.store.get_alert_by_id(alert_id)
        if not alert:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Alert not found.",
            )
        if not self.can_actor_manage_alert(actor, alert):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have access to acknowledge this alert.",
            )

        draft_plan = None
        if draft_updated_plan:
            patient = self.store.get_user_by_id(alert["patient_id"])
            current_plan = self.store.get_latest_published_care_plan(alert["patient_id"])
            if patient and current_plan:
                safety_profile = self.store.get_safety_profile(patient)
                preferred_language = (
                    current_plan.get("preferred_language")
                    or patient.get("preferred_language")
                    or "English"
                )
                revised = self.agent_runner.run_followup_plan_revision(
                    api_key=api_key,
                    current_care_plan=current_plan["structured"],
                    safety_profile=safety_profile,
                    alert=alert,
                    clinician_note=note,
                    preferred_language=preferred_language,
                    using_byo=using_byo,
                )
                draft_plan = self.store.save_draft_care_plan(
                    patient_id=patient["id"],
                    hospital_id=patient.get("hospital_id"),
                    clinician_id=patient.get("assigned_clinician_id"),
                    raw_note=(
                        f"[Revised from Alert {alert['id']} (Day {alert.get('day_number', '?')})] "
                        f"{note.strip()}"
                    ),
                    structured=revised.model_dump(),
                    preferred_language=preferred_language,
                )

        updated = self.store.acknowledge_alert(alert_id, actor, note)
        return {"alert": updated, "draft_care_plan": draft_plan}

    def complete_and_discharge_patient(
        self,
        *,
        patient_id: str,
        summary_note: str,
    ) -> dict[str, Any]:
        updated = self.store.complete_and_discharge_patient(
            patient_id, summary_note=summary_note, reopen_hours=48
        )
        if not updated:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        return {
            "patient": self.store.get_public_profile(updated, include_invite_code=True),
            "reminders": self.store.list_reminders_for_patient(patient_id),
        }

    def submit_patient_ping_back(
        self,
        *,
        patient_id: str,
        message: str,
    ) -> dict[str, Any]:
        patient = self.store.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        if patient.get("episode_status") != "DISCHARGED":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Monitoring is still active — please use your Daily Pulse Check instead.",
            )
        reopen_dt = _parse_iso_dt(patient.get("reopen_until"))
        if not reopen_dt or datetime.now(timezone.utc) > reopen_dt:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "Your 2-day post-discharge ping-back window has closed. "
                    "Please contact your clinic directly or call emergency services if urgent."
                ),
            )
        plan = self.store.get_latest_published_care_plan(patient_id)
        if not plan:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No care plan record found for ping-back.",
            )

        triage = RiskTriageStructured(
            risk_level="HIGH",
            confidence_note="Direct patient ping-back within 48h post-discharge window.",
            patient_message=(
                "Your care team has received your message within your 2-day follow-up window "
                "and has been notified promptly. If symptoms feel severe or urgent, call emergency services."
            ),
            recommended_patient_actions=[
                "Keep your phone nearby for a call or update from your care team."
            ],
            detected_signals=["post-discharge 48h patient ping-back"],
            clinical_sbar_summary=(
                f"48h Post-Discharge Ping-Back from {patient['full_name']}: {message.strip()}"
            ),
            escalation_recommended=True,
        )
        checkin = self.store.save_checkin(
            care_plan_id=plan["id"],
            patient_id=patient_id,
            day_number=0,
            meds_taken=[],
            symptoms_text=f"[48h Post-Discharge Ping-Back] {message.strip()}",
            had_image=False,
            triage=triage.model_dump(),
        )
        fhir_bundle = build_fhir_alert_bundle(
            patient=patient,
            day_number=0,
            meds_taken=[],
            symptoms_text=f"[48h Ping-Back] {message.strip()}",
            had_image=False,
            triage=triage,
        )
        sev = assess_clinical_severity(
            symptoms_text=message,
            detected_signals=triage.detected_signals,
            ai_risk_level="HIGH",
            safety_profile=self.store.get_safety_profile(patient),
            med_pickup_status=patient.get("med_pickup_status") or "UNKNOWN",
            active_care_plan=plan["structured"],
        )
        alert = self.store.create_alert(
            checkin_id=checkin["id"],
            patient_id=patient["id"],
            clinician_id=patient.get("assigned_clinician_id"),
            hospital_id=patient.get("hospital_id"),
            risk_level="HIGH",
            sbar_summary=triage.clinical_sbar_summary,
            detected_signals=triage.detected_signals,
            fhir_bundle=fhir_bundle,
            severity_score=sev["severity_score"],
            priority_tier=sev["priority_tier"],
            severity_factors=sev["severity_factors"],
        )
        return {"alert": alert, "patient_message": triage.patient_message}

    def build_live_recovery_card(self, patient_id: str) -> dict[str, Any]:
        patient = self.store.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        profile = self.store.get_public_profile(patient, include_invite_code=False)
        plan = self.store.get_latest_published_care_plan(patient_id)
        milestones = self.store.list_milestones(plan["id"]) if plan else []
        checkins = self.store.list_checkins_for_patient(patient_id)
        alerts = self.store.list_alerts_for_patient(patient_id)
        reminders = self.store.list_reminders_for_patient(patient_id)
        pending_labs = self.store.list_pending_labs_for_patient(patient_id)
        med_safety_checks = self.store.list_med_safety_checks_for_patient(patient_id)
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "patient": profile,
            "safety_profile": profile["safety_profile"],
            "active_care_plan": plan,
            "milestones": milestones,
            "recent_checkins": checkins,
            "alerts": alerts,
            "reminders": reminders,
            "pending_labs": pending_labs,
            "med_safety_checks": med_safety_checks,
        }

    # ------------------------------------------------------------------
    # Quick OK, Med Pickup, Pill-Bottle Check, Recovery Chat, Brief & ICS
    # ------------------------------------------------------------------

    def submit_quick_ok_checkin(
        self, *, patient_id: str, day_number: int
    ) -> dict[str, Any]:
        patient = self.store.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        if patient.get("episode_status") == "DISCHARGED":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Your monitoring episode is completed.",
            )
        plan = self.store.get_latest_published_care_plan(patient_id)
        if not plan:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No published care plan yet.",
            )

        meds_taken = [
            {"name": m.get("name", "Medication"), "taken": True}
            for m in (plan["structured"].get("medications") or [])
            if m.get("reconciliation_action") != "STOP_HOLD"
        ]
        triage = RiskTriageStructured(
            risk_level="LOW",
            confidence_note="1-tap patient self-report (0 AI credits).",
            patient_message="Great job staying on track today! Keep following your care plan and reach out anytime symptoms change.",
            recommended_patient_actions=["Continue prescribed medications and scheduled follow-ups."],
            detected_signals=[],
            clinical_sbar_summary=f"Day {day_number}: Quick OK check-in — all active meds taken, feeling well.",
            escalation_recommended=False,
        )
        checkin = self.store.save_checkin(
            care_plan_id=plan["id"],
            patient_id=patient_id,
            day_number=day_number,
            meds_taken=meds_taken,
            symptoms_text="[Quick Check-In] All medications taken; feeling well today.",
            had_image=False,
            triage=triage.model_dump(),
        )
        self.store.update_milestone_status(plan["id"], day_number, "COMPLETED")
        return {
            "checkin": checkin,
            "triage": triage.model_dump(),
            "milestones": self.store.list_milestones(plan["id"]),
        }

    def record_med_pickup_status(
        self,
        *,
        patient_id: str,
        status_val: str,
        issue_type: str = "",
        missing_meds: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        patient = self.store.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        summary_parts = [p.strip() for p in (issue_type, missing_meds, note) if p and p.strip()]
        combined_note = " — ".join(summary_parts) if summary_parts else (
            "All prescribed medicines picked up." if status_val == "GOT_ALL" else "Pharmacy pickup issue reported."
        )
        updated_user = self.store.update_med_pickup(
            patient_id, status=status_val, note=combined_note
        )
        created_alert = None
        if status_val == "ISSUE":
            plan = self.store.get_latest_published_care_plan(patient_id)
            if plan:
                triage = RiskTriageStructured(
                    risk_level="MODERATE",
                    confidence_note="Day-1 prescription pickup barrier reported by patient.",
                    patient_message="We notified your care team about the missing or unavailable medication so they can arrange an alternative.",
                    recommended_patient_actions=["Keep your phone nearby for a call from your clinic or pharmacy."],
                    detected_signals=["primary non-adherence risk", "prescription pickup barrier"],
                    clinical_sbar_summary=f"[Day-1 Prescription Pickup Barrier] {combined_note}",
                    escalation_recommended=True,
                    immediate_stabilization_steps=[
                        "Do not skip existing critical home medicines while waiting.",
                        "Ask the pharmacist to hold your prescription in case your doctor switches to a generic.",
                    ],
                    hourly_check_question="Has the pharmacy or care team confirmed your missing medication yet?",
                )
                checkin = self.store.save_checkin(
                    care_plan_id=plan["id"],
                    patient_id=patient_id,
                    day_number=1,
                    meds_taken=[],
                    symptoms_text=f"[Day-1 Prescription Pickup Barrier] {combined_note}",
                    had_image=False,
                    triage=triage.model_dump(),
                )
                fhir_bundle = build_fhir_alert_bundle(
                    patient=patient,
                    day_number=1,
                    meds_taken=[],
                    symptoms_text=f"[Prescription Pickup Barrier] {combined_note}",
                    had_image=False,
                    triage=triage,
                )
                sev = assess_clinical_severity(
                    symptoms_text=combined_note,
                    detected_signals=triage.detected_signals,
                    ai_risk_level="MODERATE",
                    safety_profile=self.store.get_safety_profile(patient),
                    med_pickup_status="ISSUE",
                    active_care_plan=plan["structured"],
                )
                created_alert = self.store.create_alert(
                    checkin_id=checkin["id"],
                    patient_id=patient["id"],
                    clinician_id=patient.get("assigned_clinician_id"),
                    hospital_id=patient.get("hospital_id"),
                    risk_level="MODERATE",
                    sbar_summary=triage.clinical_sbar_summary,
                    detected_signals=triage.detected_signals,
                    fhir_bundle=fhir_bundle,
                    severity_score=sev["severity_score"],
                    priority_tier=sev["priority_tier"],
                    severity_factors=sev["severity_factors"],
                )
        return {
            "user": self.store.get_public_profile(updated_user or patient),
            "alert_created": created_alert,
        }

    def submit_medication_safety_check(
        self,
        *,
        patient_id: str,
        medication_query: str,
        image_bytes: bytes | None,
        image_content_type: str | None,
        already_took: bool,
        api_key: str,
        using_byo: bool = False,
    ) -> dict[str, Any]:
        patient = self.store.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        plan = self.store.get_latest_published_care_plan(patient_id)
        if not plan:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Your care team has not published your care plan yet.",
            )
        cleaned_query = medication_query.strip()
        if not image_bytes and len(cleaned_query) < 2:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Upload a pill-bottle photo or type the medication name to check.",
            )
        image_b64: str | None = None
        if image_bytes:
            try:
                image_b64 = preprocess_image_for_gemini(
                    image_bytes,
                    image_content_type,
                    max_dim=MAX_DISCHARGE_IMAGE_DIM,
                    quality=85,
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
                ) from exc

        safety_profile = self.store.get_safety_profile(patient)
        preferred_language = (
            plan.get("preferred_language")
            or patient.get("preferred_language")
            or "English"
        )
        result = self.agent_runner.run_medication_safety_check(
            api_key=api_key,
            care_plan=plan["structured"],
            safety_profile=safety_profile,
            medication_query=cleaned_query,
            image_b64=image_b64,
            already_took=already_took,
            preferred_language=preferred_language,
            using_byo=using_byo,
        )
        saved_check = self.store.save_med_safety_check(
            patient_id=patient_id,
            query_text=cleaned_query or "[Pill-bottle photo]",
            had_photo=bool(image_b64),
            verdict=result.verdict,
            identified_item=result.identified_item,
            result=result.model_dump(),
        )
        created_alert = None
        if result.verdict == "DO_NOT_TAKE" and (already_took or result.escalate_to_clinician):
            reason_str = "; ".join(result.conflict_reasons) or result.matched_generic_or_class
            triage = RiskTriageStructured(
                risk_level="HIGH",
                confidence_note="Multimodal medication safety check flagged DO_NOT_TAKE conflict.",
                patient_message=result.patient_explanation,
                recommended_patient_actions=[result.recommended_action],
                detected_signals=["medication safety conflict", result.identified_item],
                clinical_sbar_summary=(
                    f"[Pill-Bottle Check: DO NOT TAKE] {result.identified_item} "
                    f"({'ALREADY TAKEN' if already_took else 'asked before taking'}) — {reason_str}"
                ),
                escalation_recommended=True,
                immediate_stabilization_steps=[
                    "Do not take any additional doses of this product.",
                    "Keep the bottle ready to show your doctor or emergency services.",
                ],
                hourly_check_question="Are you experiencing any rash, swelling, stomach bleeding, or breathing trouble?",
            )
            checkin = self.store.save_checkin(
                care_plan_id=plan["id"],
                patient_id=patient_id,
                day_number=1,
                meds_taken=[],
                symptoms_text=f"[Pill-Bottle Safety Alert] {result.identified_item} ({'took' if already_took else 'checked'})",
                had_image=bool(image_b64),
                triage=triage.model_dump(),
            )
            fhir_bundle = build_fhir_alert_bundle(
                patient=patient,
                day_number=1,
                meds_taken=[],
                symptoms_text=triage.clinical_sbar_summary,
                had_image=bool(image_b64),
                triage=triage,
            )
            sev = assess_clinical_severity(
                symptoms_text=f"{result.identified_item} {reason_str}",
                detected_signals=triage.detected_signals,
                ai_risk_level="HIGH",
                safety_profile=safety_profile,
                med_pickup_status=patient.get("med_pickup_status") or "UNKNOWN",
                active_care_plan=plan["structured"],
            )
            created_alert = self.store.create_alert(
                checkin_id=checkin["id"],
                patient_id=patient["id"],
                clinician_id=patient.get("assigned_clinician_id"),
                hospital_id=patient.get("hospital_id"),
                risk_level="HIGH",
                sbar_summary=triage.clinical_sbar_summary,
                detected_signals=triage.detected_signals,
                fhir_bundle=fhir_bundle,
                severity_score=sev["severity_score"],
                priority_tier=sev["priority_tier"],
                severity_factors=sev["severity_factors"],
            )
        return {
            "check": saved_check,
            "result": result.model_dump(),
            "alert_created": created_alert,
        }

    def submit_recovery_chat(
        self,
        *,
        patient_id: str,
        message: str,
        api_key: str,
        using_byo: bool = False,
    ) -> dict[str, Any]:
        patient = self.store.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        plan = self.store.get_latest_published_care_plan(patient_id)
        if not plan:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Your care team has not published your care plan yet.",
            )
        cleaned_msg = message.strip()
        history = self.store.list_chat_messages_for_patient(patient_id, limit=10)
        recent_checkins = self.store.list_checkins_for_patient(patient_id)[:5]
        safety_profile = self.store.get_safety_profile(patient)
        preferred_language = (
            plan.get("preferred_language")
            or patient.get("preferred_language")
            or "English"
        )
        user_msg_record = self.store.save_chat_message(
            patient_id=patient_id,
            care_plan_id=plan["id"],
            sender="patient",
            content=cleaned_msg,
        )
        reply = self.agent_runner.run_recovery_chat(
            api_key=api_key,
            care_plan=plan["structured"],
            safety_profile=safety_profile,
            recent_checkins=recent_checkins,
            chat_history=history,
            user_message=cleaned_msg,
            preferred_language=preferred_language,
            using_byo=using_byo,
        )
        created_alert = None
        if reply.escalation_recommended:
            esc_level = (
                reply.escalation_risk_level
                if reply.escalation_risk_level in {"MODERATE", "HIGH"}
                else "MODERATE"
            )
            triage = RiskTriageStructured(
                risk_level=esc_level,
                confidence_note="Red-flag tripwire triggered inside recovery chat agent.",
                patient_message=reply.reply,
                recommended_patient_actions=reply.immediate_stabilization_steps or ["Contact your care team promptly."],
                detected_signals=reply.detected_red_flags or ["chat red-flag symptom"],
                clinical_sbar_summary=reply.clinician_sbar_note or f"[Recovery Chat Escalation] {cleaned_msg}",
                escalation_recommended=True,
                immediate_stabilization_steps=reply.immediate_stabilization_steps,
                hourly_check_question=reply.hourly_check_question or "How have these symptoms changed in the last hour?",
            )
            checkin = self.store.save_checkin(
                care_plan_id=plan["id"],
                patient_id=patient_id,
                day_number=1,
                meds_taken=[],
                symptoms_text=f"[Recovery Chat Alert] {cleaned_msg}",
                had_image=False,
                triage=triage.model_dump(),
            )
            fhir_bundle = build_fhir_alert_bundle(
                patient=patient,
                day_number=1,
                meds_taken=[],
                symptoms_text=f"[Recovery Chat] {cleaned_msg}",
                had_image=False,
                triage=triage,
            )
            sev = assess_clinical_severity(
                symptoms_text=cleaned_msg,
                detected_signals=triage.detected_signals,
                ai_risk_level=esc_level,
                safety_profile=safety_profile,
                med_pickup_status=patient.get("med_pickup_status") or "UNKNOWN",
                active_care_plan=plan["structured"],
            )
            created_alert = self.store.create_alert(
                checkin_id=checkin["id"],
                patient_id=patient["id"],
                clinician_id=patient.get("assigned_clinician_id"),
                hospital_id=patient.get("hospital_id"),
                risk_level=esc_level,
                sbar_summary=triage.clinical_sbar_summary,
                detected_signals=triage.detected_signals,
                fhir_bundle=fhir_bundle,
                severity_score=sev["severity_score"],
                priority_tier=sev["priority_tier"],
                severity_factors=sev["severity_factors"],
            )
        assistant_msg_record = self.store.save_chat_message(
            patient_id=patient_id,
            care_plan_id=plan["id"],
            sender="assistant",
            content=reply.reply,
            metadata={
                "grounded_citations": reply.grounded_citations,
                "escalation_recommended": reply.escalation_recommended,
                "escalation_risk_level": reply.escalation_risk_level,
                "alert_id": created_alert["id"] if created_alert else None,
            },
        )
        return {
            "user_message": user_msg_record,
            "assistant_message": assistant_msg_record,
            "reply": reply.model_dump(),
            "alert_created": created_alert,
        }

    def generate_previsit_clinical_brief(
        self,
        *,
        patient_id: str,
        api_key: str,
        using_byo: bool = False,
    ) -> dict[str, Any]:
        patient = self.store.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        profile = self.store.get_public_profile(patient, include_invite_code=False)
        plan = self.store.get_latest_published_care_plan(patient_id)
        checkins = self.store.list_checkins_for_patient(patient_id)
        alerts = self.store.list_alerts_for_patient(patient_id)
        pending_labs = self.store.list_pending_labs_for_patient(patient_id)
        brief = self.agent_runner.run_previsit_clinical_brief(
            api_key=api_key,
            patient_profile=profile,
            care_plan=(plan["structured"] if plan else None),
            checkins=checkins,
            alerts=alerts,
            pending_labs=pending_labs,
            using_byo=using_byo,
        )
        return {
            "brief": brief.model_dump(),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    def build_reminders_ics(self, patient_id: str) -> str:
        patient = self.store.get_user_by_id(patient_id)
        if not patient or patient["role"] != "patient":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found."
            )
        plan = self.store.get_latest_published_care_plan(patient_id)
        reminders = [
            r
            for r in self.store.list_reminders_for_patient(patient_id)
            if r.get("status") == "SCHEDULED"
        ]
        anchor = _parse_iso_dt((plan or {}).get("approved_at")) or datetime.now(timezone.utc)
        now_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

        def _ics_esc(s: str) -> str:
            return (
                str(s or "")
                .replace("\\", "\\\\")
                .replace(";", "\\;")
                .replace(",", "\\,")
                .replace("\r\n", "\\n")
                .replace("\n", "\\n")
            )

        lines = [
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "PRODID:-//Continuous Post-Discharge Care//EN",
            "CALSCALE:GREGORIAN",
            "METHOD:PUBLISH",
        ]
        for r in reminders:
            day_offset = max(0, int(r.get("day_number", 1)) - 1)
            event_dt = (anchor + timedelta(days=day_offset)).replace(
                hour=9, minute=0, second=0, microsecond=0
            )
            end_dt = event_dt + timedelta(minutes=30)
            lines.extend(
                [
                    "BEGIN:VEVENT",
                    f"UID:{r['id']}@post-discharge-care.local",
                    f"DTSTAMP:{now_stamp}",
                    f"DTSTART:{event_dt.strftime('%Y%m%dT%H%M%SZ')}",
                    f"DTEND:{end_dt.strftime('%Y%m%dT%H%M%SZ')}",
                    f"SUMMARY:{_ics_esc(r.get('title', 'Post-Discharge Check-In'))}",
                    f"DESCRIPTION:{_ics_esc(r.get('message', ''))}",
                    "END:VEVENT",
                ]
            )
        lines.append("END:VCALENDAR")
        return "\r\n".join(lines) + "\r\n"
