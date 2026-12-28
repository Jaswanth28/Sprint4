"""End-to-end test suite for Continuous Post-Discharge Care prototype."""

from __future__ import annotations

import io
import json
import sys
import types
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.agents import (
    GeminiAgentRunner,
    _inline_json_schema,
    _normalize_gemini_exception,
    preprocess_discharge_attachment,
    preprocess_image_for_gemini,
)
from app.auth import FirebaseAuthProvider
from app.config import Settings
from app.firestore_store import FirestoreStore
from app.main import create_app
from app.models import (
    CarePlanStructured,
    HourlyStabilizationStructured,
    MedicationItem,
    MedicationSafetyCheckStructured,
    PendingLabItem,
    PreVisitClinicalBriefStructured,
    RecoveryChatReplyStructured,
    RiskTriageStructured,
    SafetyWarning,
    TeachBackQuestion,
)
from app.qr import render_qr_svg
from app.severity import assess_clinical_severity
from app.secrets_store import (
    GCPSecretManagerBYOStore,
    assert_byo_secret_id,
)
from app.store import DEMO_PASSWORD, SAMPLE_DISCHARGE_NOTES, Store


class FakeAgentRunner(GeminiAgentRunner):
    """Deterministic fake Gemini runner that records calls and simulates allergy warnings."""

    def __init__(self) -> None:
        super().__init__(model_name="gemini-3.5-flash-lite")
        self.calls: list[dict[str, object]] = []
        self.next_risk_level: str = "HIGH"

    def run_discharge_ingestion(
        self,
        *,
        api_key,
        discharge_note,
        preferred_language="English",
        attachment=None,
        safety_profile=None,
        using_byo=False,
    ):
        self.calls.append(
            {
                "kind": "ingest",
                "api_key": api_key,
                "using_byo": using_byo,
                "preferred_language": preferred_language,
                "attachment_type": attachment[0] if attachment else None,
                "safety_profile": safety_profile,
            }
        )
        warnings = []
        allergies = [a.lower() for a in (safety_profile or {}).get("allergies", [])]
        if "penicillin" in allergies and "amoxicillin" in discharge_note.lower():
            warnings.append(
                SafetyWarning(
                    severity="CRITICAL",
                    category="ALLERGY_CONFLICT",
                    title="Penicillin allergy vs Amoxicillin-Clavulanate",
                    detail="Patient has documented Penicillin allergy; Augmentin is a penicillin derivative.",
                    recommended_action="Replace with non-penicillin antibiotic.",
                )
            )
        is_cardio = "HFpEF" in discharge_note or "Furosemide" in discharge_note
        return CarePlanStructured(
            patient_summary="Recovery plan ready for clinician review.",
            diagnosis_plain="Heart failure recovery" if is_cardio else "Appendix removal recovery",
            medications=[
                MedicationItem(
                    name="Furosemide" if is_cardio else "Amoxicillin-Clavulanate",
                    dosage="40 mg" if is_cardio else "875 mg",
                    schedule="Once daily" if is_cardio else "Twice daily",
                    plain_instructions="Take as directed.",
                    reconciliation_action="NEW",
                    reconciliation_note="Started at discharge.",
                ),
                MedicationItem(
                    name="Ibuprofen",
                    dosage="400 mg",
                    schedule="Hold",
                    plain_instructions="Pause while on blood thinner.",
                    reconciliation_action="STOP_HOLD",
                    reconciliation_note="Avoid GI bleeding risk with Warfarin.",
                ),
            ],
            daily_care_steps=["Monitor daily."],
            diet_and_activity=["Rest as advised."],
            red_flag_symptoms=["Fever above 100.4 F"],
            follow_up_notes="Follow up with clinic.",
            safety_warnings=warnings,
            avoid_otc_and_food=["Ibuprofen / Diclofenac", "Excess alcohol"],
            pending_labs=[
                PendingLabItem(
                    name="BMP / Potassium Panel" if is_cardio else "Wound Culture Follow-Up",
                    due_window="Within 7 days",
                    purpose="Confirm safe recovery lab values.",
                )
            ],
            teach_back_questions=[
                TeachBackQuestion(
                    question="Which medicine should you pause/avoid?",
                    options=["Ibuprofen", "Furosemide"],
                    correct_index=0,
                    explanation="Ibuprofen can cause bleeding or fluid retention.",
                )
            ],
        )

    def run_followup_plan_revision(
        self,
        *,
        api_key,
        current_care_plan,
        safety_profile,
        alert,
        clinician_note,
        preferred_language="English",
        using_byo=False,
    ):
        self.calls.append(
            {
                "kind": "revision",
                "api_key": api_key,
                "clinician_note": clinician_note,
                "preferred_language": preferred_language,
                "safety_profile": safety_profile,
                "hourly_updates": alert.get("hourly_updates", []),
            }
        )
        return CarePlanStructured(
            patient_summary=f"Revised plan: {clinician_note}",
            diagnosis_plain=current_care_plan.get("diagnosis_plain", "Recovery") + " (Revised)",
            medications=current_care_plan.get("medications", []),
            daily_care_steps=["Follow revised clinician instructions."],
            diet_and_activity=["Hydrate and rest."],
            red_flag_symptoms=["Seek urgent care if symptoms worsen."],
            follow_up_notes=clinician_note or "Clinic review tomorrow.",
            safety_warnings=[],
        )

    def run_multimodal_triage(
        self,
        *,
        api_key,
        care_plan,
        day_number,
        meds_taken,
        symptoms_text,
        image_b64=None,
        preferred_language="English",
        safety_profile=None,
        using_byo=False,
    ):
        self.calls.append(
            {
                "kind": "triage",
                "api_key": api_key,
                "using_byo": using_byo,
                "had_image": bool(image_b64),
                "day_number": day_number,
                "preferred_language": preferred_language,
                "safety_profile": safety_profile,
            }
        )
        escalate = self.next_risk_level in {"MODERATE", "HIGH"}
        return RiskTriageStructured(
            risk_level=self.next_risk_level,  # type: ignore[arg-type]
            confidence_note="Demo triage result.",
            patient_message="Please contact your care team promptly.",
            recommended_patient_actions=["Monitor temperature."],
            detected_signals=["possible surgical site infection"] if escalate else [],
            clinical_sbar_summary=f"Day {day_number}: {symptoms_text or 'Routine'}",
            escalation_recommended=escalate,
            immediate_stabilization_steps=(
                [
                    "Rest comfortably and drink fluids unless restricted.",
                    "Keep the area clean and dry; do not change prescribed meds yet.",
                ]
                if escalate
                else []
            ),
            hourly_check_question=(
                "Has the redness, swelling, or fever changed over the past hour?"
                if escalate
                else ""
            ),
        )

    def run_hourly_status_check(
        self,
        *,
        api_key,
        care_plan,
        safety_profile,
        alert,
        prior_hourly_updates,
        trend,
        status_note,
        temperature=None,
        pain_level=None,
        preferred_language="English",
        using_byo=False,
    ):
        self.calls.append(
            {
                "kind": "hourly",
                "api_key": api_key,
                "using_byo": using_byo,
                "trend": trend,
                "prior_count": len(prior_hourly_updates),
                "preferred_language": preferred_language,
            }
        )
        is_emergency = trend == "WORSE" or any(
            kw in status_note.lower() for kw in ("chest pain", "breathing", "faint")
        )
        return HourlyStabilizationStructured(
            patient_reassurance=(
                "Symptoms are worsening — seek urgent emergency care if severe."
                if is_emergency
                else "Thank you for checking in. Stay comfortable while your doctor reviews."
            ),
            immediate_stabilization_steps=[
                "Rest upright and monitor your breathing.",
                "Keep your phone nearby for your care team.",
            ],
            next_hourly_question="In one hour, is your pain or fever better, same, or worse?",
            emergency_warning=is_emergency,
            clinician_trend_note=f"{trend}: {status_note[:60]}",
        )

    def run_medication_safety_check(
        self,
        *,
        api_key,
        care_plan,
        safety_profile,
        medication_query="",
        image_b64=None,
        already_took=False,
        preferred_language="English",
        using_byo=False,
    ):
        self.calls.append({"kind": "med_check", "had_image": bool(image_b64), "query": medication_query})
        q = medication_query.lower()
        is_danger = any(k in q for k in ("augmentin", "penicillin", "amoxicillin", "ibuprofen", "combiflam"))
        return MedicationSafetyCheckStructured(
            verdict="DO_NOT_TAKE" if is_danger else "SAFE",
            identified_item=medication_query or "Uploaded Bottle",
            matched_generic_or_class="Penicillin / NSAID" if is_danger else "Acetaminophen",
            patient_explanation="Do not take due to allergy/interaction risk." if is_danger else "Safe with your current plan.",
            conflict_reasons=["Conflicts with documented allergy or home medication."] if is_danger else [],
            recommended_action="Stop and contact your doctor." if is_danger else "May use as directed.",
            escalate_to_clinician=is_danger,
        )

    def run_recovery_chat(
        self,
        *,
        api_key,
        care_plan,
        safety_profile,
        recent_checkins,
        chat_history,
        user_message,
        preferred_language="English",
        using_byo=False,
    ):
        self.calls.append({"kind": "chat", "history_len": len(chat_history), "message": user_message})
        esc = any(k in user_message.lower() for k in ("chest pain", "dizzy", "breathing", "fever"))
        return RecoveryChatReplyStructured(
            reply="Please rest and seek prompt medical evaluation — alerting your doctor now." if esc else "Follow your approved care plan: keep incisions clean and dry.",
            grounded_citations=["Red Flags"] if esc else ["Daily Care Steps"],
            escalation_recommended=esc,
            escalation_risk_level="HIGH" if esc else "LOW",
            detected_red_flags=["cardiopulmonary red flag"] if esc else [],
            clinician_sbar_note=f"Chat escalation: {user_message}" if esc else "",
            immediate_stabilization_steps=["Sit upright and stay calm."] if esc else [],
            hourly_check_question="Are you feeling better or worse after resting?" if esc else "",
        )

    def run_previsit_clinical_brief(
        self,
        *,
        api_key,
        patient_profile,
        care_plan,
        checkins,
        alerts,
        pending_labs,
        using_byo=False,
    ):
        self.calls.append({"kind": "brief", "checkins": len(checkins), "alerts": len(alerts), "labs": len(pending_labs)})
        return PreVisitClinicalBriefStructured(
            executive_summary=f"Recovery brief for {patient_profile.get('full_name')}.",
            adherence_assessment=f"Pickup: {patient_profile.get('med_pickup_status')}.",
            symptom_and_vitals_trajectory=f"{len(checkins)} check-ins reviewed.",
            unresolved_risks_and_labs=[l["name"] for l in pending_labs if l["status"] != "REVIEWED"],
            priority_clinician_actions=["Review open alerts", "Follow up on pending labs", "Confirm medication tolerance"],
        )


def make_test_env(tmp_path, **overrides):
    defaults = dict(
        gemini_api_key="server-test-gemini-key-1234567890",
        gemini_model="gemini-3.5-flash-lite",
        session_secret="test-session-secret-key-abcdef",
        auth_provider="local",
        byo_secret_backend="local",
        storage_backend="sqlite",
        per_user_total_limit=10,
        per_ip_total_limit=20,
        global_total_limit=150,
        rate_limit_per_minute=20,
        max_registered_users=50,
        admin_contact="sprint-admin@example.com",
        database_path=str(tmp_path / "test.db"),
        seed_demo_data=True,
    )
    defaults.update(overrides)
    cfg = Settings(**defaults)
    store = Store(cfg.database_path)
    store.seed_demo_sandbox()
    runner = FakeAgentRunner()
    app = create_app(cfg, store=store, agent_runner=runner)
    return app, cfg, store, runner


def login(client: TestClient, email: str, password: str = DEMO_PASSWORD):
    resp = client.post("/api/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()["user"]


def draft_and_publish(
    doc_client: TestClient,
    patient_id: str,
    note: str,
    *,
    preferred_language: str = "English",
    file_tuple=None,
    safety_acknowledged: bool = True,
):
    files = {"file": file_tuple} if file_tuple else None
    draft_resp = doc_client.post(
        f"/api/clinician/patients/{patient_id}/discharge",
        data={"discharge_note": note, "preferred_language": preferred_language},
        files=files,
    )
    assert draft_resp.status_code == 200, draft_resp.text
    draft_plan = draft_resp.json()["care_plan"]
    approve_resp = doc_client.post(
        f"/api/clinician/patients/{patient_id}/care-plans/{draft_plan['id']}/approve",
        json={
            "structured": draft_plan["structured"],
            "preferred_language": preferred_language,
            "safety_acknowledged": safety_acknowledged,
            "safety_ack_note": "Reviewed by clinician" if safety_acknowledged else "",
        },
    )
    return draft_resp, approve_resp


def make_png_bytes(width: int = 800, height: int = 600) -> bytes:
    img = Image.new("RGB", (width, height), color=(220, 80, 80))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_allergy_safety_gate_reminders_ack_revision_discharge_and_ping_back(tmp_path):
    app, _, store, runner = make_test_env(tmp_path)
    doc = TestClient(app)
    patient = TestClient(app)
    other_doc = TestClient(app)

    login(doc, "dr.patel@metrohospital.demo")
    login(patient, "alex.patient@demo.local")
    login(other_doc, "dr.chen@metrohospital.demo")

    # Alex is pre-seeded with Penicillin allergy, Warfarin home med & Guardian Elena Rivera
    draft_resp = doc.post(
        "/api/clinician/patients/usr_patient_alex/discharge",
        data={"discharge_note": SAMPLE_DISCHARGE_NOTES[0]["note"], "preferred_language": "English"},
    )
    assert draft_resp.status_code == 200
    draft = draft_resp.json()["care_plan"]
    assert any(w["severity"] == "CRITICAL" for w in draft["structured"]["safety_warnings"])

    # Cannot publish CRITICAL draft without safety acknowledgment checkbox
    blocked = doc.post(
        f"/api/clinician/patients/usr_patient_alex/care-plans/{draft['id']}/approve",
        json={"structured": draft["structured"], "safety_acknowledged": False},
    )
    assert blocked.status_code == 400
    assert "CRITICAL" in blocked.json()["message"]

    # Approving WITH safety_acknowledged=True publishes, audits, and schedules PATIENT + GUARDIAN reminders
    approved = doc.post(
        f"/api/clinician/patients/usr_patient_alex/care-plans/{draft['id']}/approve",
        json={
            "structured": draft["structured"],
            "safety_acknowledged": True,
            "safety_ack_note": "Swapped antibiotic verbally; monitoring closely.",
        },
    )
    assert approved.status_code == 200, approved.text
    assert approved.json()["care_plan"]["safety_acknowledged"] is True
    rems = approved.json()["reminders"]
    assert any(r["recipient_type"] == "PATIENT" for r in rems)
    assert any(r["recipient_type"] == "GUARDIAN" for r in rems)

    # Clinician marks one Guardian reminder as SENT (demo dispatch)
    guardian_rem = next(r for r in rems if r["recipient_type"] == "GUARDIAN")
    sent_resp = doc.post(
        f"/api/clinician/patients/usr_patient_alex/reminders/{guardian_rem['id']}/send"
    )
    assert sent_resp.status_code == 200
    assert sent_resp.json()["reminder"]["status"] == "SENT"

    # Patient confirms/updates safety profile (adds Sulfa allergy) -> forwarded to triage
    sp_resp = patient.patch(
        "/api/patient/safety-profile",
        json={
            "allergies": ["Penicillin", "Sulfa"],
            "home_medications": ["Warfarin 5 mg daily"],
            "chronic_conditions": ["Atrial Fibrillation"],
            "guardian_name": "Elena Rivera",
            "guardian_relationship": "Spouse",
            "guardian_contact": "elena.rivera@demo.local",
        },
    )
    assert sp_resp.status_code == 200
    assert sp_resp.json()["user"]["safety_profile"]["patient_confirmed_at"] is not None

    # Patient submits Day 3 pulse check -> HIGH alert
    chk = patient.post(
        "/api/patient/checkin",
        data={"day_number": "3", "meds_taken_json": "[]", "symptoms_text": "Itchy rash after dose"},
    )
    assert chk.status_code == 200
    assert "Sulfa" in runner.calls[-1]["safety_profile"]["allergies"]
    alert_id = chk.json()["alert_created"]["id"]

    # Doctor acknowledges WITH draft_updated_plan=True -> auto-drafts v2 revised Care Plan!
    ack = doc.post(
        f"/api/clinician/alerts/{alert_id}/acknowledge",
        json={"note": "Stop antibiotic and switch to Azithromycin.", "draft_updated_plan": True},
    )
    assert ack.status_code == 200, ack.text
    assert ack.json()["alert"]["status"] == "ACKNOWLEDGED"
    rev_draft = ack.json()["draft_care_plan"]
    assert rev_draft is not None
    assert rev_draft["status"] == "DRAFT"
    assert rev_draft["version_number"] == 2
    assert runner.calls[-1]["kind"] == "revision"

    # Approve revised v2 -> v1 archived
    pub_v2 = doc.post(
        f"/api/clinician/patients/usr_patient_alex/care-plans/{rev_draft['id']}/approve",
        json={"structured": rev_draft["structured"], "safety_acknowledged": False},
    )
    assert pub_v2.status_code == 200
    assert pub_v2.json()["care_plan"]["version_number"] == 2

    # One-click Live Recovery Card accessible to doctor & patient (0 credits), blocked for unrelated doc
    assert other_doc.get("/api/clinician/patients/usr_patient_alex/handoff").status_code == 403
    card_doc = doc.get("/api/clinician/patients/usr_patient_alex/handoff")
    card_pat = patient.get("/api/patient/handoff")
    assert card_doc.status_code == 200 and card_pat.status_code == 200
    assert "Sulfa" in card_pat.json()["safety_profile"]["allergies"]
    assert card_pat.json()["active_care_plan"]["version_number"] == 2

    # Doctor completes & discharges patient -> cancels SCHEDULED reminders, opens 48h window
    dis = doc.post(
        "/api/clinician/patients/usr_patient_alex/complete-discharge",
        json={"summary_note": "Wound healed well; routine care resumed."},
    )
    assert dis.status_code == 200
    assert dis.json()["patient"]["episode_status"] == "DISCHARGED"
    assert not any(r["status"] == "SCHEDULED" for r in dis.json()["reminders"])

    # Patient pings back within 48h window -> succeeds (0 AI credits) & creates HIGH alert
    ping = patient.post(
        "/api/patient/ping-back",
        json={"message": "Mild swelling came back tonight on my left side."},
    )
    assert ping.status_code == 200, ping.text
    assert ping.json()["alert"]["risk_level"] == "HIGH"
    assert "48h Post-Discharge Ping-Back" in ping.json()["alert"]["sbar_summary"]

    # Simulate window expired (>48h ago) -> ping-back blocked with 403
    past = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    with store._lock:
        store._conn.execute(
            "UPDATE users SET reopen_until = ? WHERE id = 'usr_patient_alex'",
            (past,),
        )
        store._conn.commit()
    expired = patient.post("/api/patient/ping-back", json={"message": "Too late ping?"})
    assert expired.status_code == 403


def test_hitl_draft_edit_publish_versioning_pdf_and_regenerate_code(tmp_path):
    app, _, _, runner = make_test_env(tmp_path)
    doc = TestClient(app)
    anon = TestClient(app)
    patient = TestClient(app)

    assert (
        anon.post(
            "/api/auth/register",
            json={"email": "self@example.com", "password": "Password123!", "full_name": "Self", "role": "patient"},
        ).status_code
        == 422
    )

    login(doc, "dr.sharma@clinic.demo")
    created = doc.post(
        "/api/clinician/patients",
        json={
            "full_name": "Patrick Jane",
            "preferred_language": "Hindi",
            "allergies": ["Aspirin"],
            "guardian_name": "Teresa Lisbon",
            "guardian_contact": "teresa@demo.org",
        },
    )
    assert created.status_code == 201
    patient_id = created.json()["patient"]["id"]
    old_code = created.json()["invite_code"]
    assert "Aspirin" in created.json()["patient"]["safety_profile"]["allergies"]

    regen = doc.post(f"/api/clinician/patients/{patient_id}/regenerate-code")
    assert regen.status_code == 200
    new_code = regen.json()["invite_code"]
    assert anon.get(f"/api/auth/invite/{old_code}").status_code == 404

    fake_pdf = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF"
    draft_resp = doc.post(
        f"/api/clinician/patients/{patient_id}/discharge",
        data={"discharge_note": "", "preferred_language": "Hindi"},
        files={"file": ("discharge.pdf", fake_pdf, "application/pdf")},
    )
    assert draft_resp.status_code == 200
    assert runner.calls[-1]["attachment_type"] == "document"
    assert runner.calls[-1]["preferred_language"] == "Hindi"

    activated = patient.post(
        "/api/auth/activate-patient",
        json={"invite_code": new_code, "email": "patrick@example.com", "password": "StrongPassword123!"},
    )
    assert activated.status_code == 200
    assert patient.get("/api/patient/dashboard").json()["care_plan"] is None


def test_hospital_byo_key_sharing_scope_and_auto_revoke(tmp_path):
    app, _, _, runner = make_test_env(tmp_path, per_user_total_limit=1)
    admin = TestClient(app)
    doc_patel = TestClient(app)
    patient_alex = TestClient(app)

    login(admin, "admin@metrohospital.demo")
    login(doc_patel, "dr.patel@metrohospital.demo")
    login(patient_alex, "alex.patient@demo.local")

    _, pub = draft_and_publish(doc_patel, "usr_patient_alex", SAMPLE_DISCHARGE_NOTES[0]["note"])
    assert pub.status_code == 200
    assert (
        doc_patel.post(
            "/api/clinician/patients/usr_patient_alex/discharge",
            data={"discharge_note": SAMPLE_DISCHARGE_NOTES[0]["note"]},
        ).status_code
        == 402
    )

    hosp_key = "AIzaSyHOSPITALSHAREDKEY1234567890"
    assert admin.post("/api/byo-key", json={"api_key": hosp_key}).status_code == 200
    assert admin.patch("/api/hospital/byo-sharing", json={"shared_with_clinicians": True}).status_code == 200

    assert doc_patel.get("/api/byo-key").json()["using_hospital_shared_key"] is True
    assert (
        doc_patel.post(
            "/api/clinician/patients/usr_patient_alex/discharge",
            data={"discharge_note": SAMPLE_DISCHARGE_NOTES[1]["note"]},
        ).status_code
        == 200
    )
    assert runner.calls[-1]["api_key"] == hosp_key

    assert patient_alex.get("/api/byo-key").json()["using_hospital_shared_key"] is False
    assert admin.delete("/api/byo-key").status_code == 200
    assert doc_patel.get("/api/byo-key").json()["using_hospital_shared_key"] is False


def test_graceful_lifetime_quota_finish_in_flight_and_global_cap(tmp_path):
    app, _, _, _ = make_test_env(tmp_path, per_user_total_limit=2, global_total_limit=3)
    patel = TestClient(app)
    chen = TestClient(app)
    login(patel, "dr.patel@metrohospital.demo")
    login(chen, "dr.chen@metrohospital.demo")

    data = {"discharge_note": SAMPLE_DISCHARGE_NOTES[0]["note"]}
    assert patel.post("/api/clinician/patients/usr_patient_alex/discharge", data=data).json()["usage"]["user_remaining"] == 1
    r2 = patel.post("/api/clinician/patients/usr_patient_alex/discharge", data=data)
    assert r2.status_code == 200 and r2.json()["usage"]["credits_exhausted_after_run"] is True
    assert patel.post("/api/clinician/patients/usr_patient_alex/discharge", data=data).status_code == 402
    assert chen.post("/api/clinician/patients/usr_patient_maya/discharge", data=data).json()["usage"]["global_remaining"] == 0
    assert chen.post("/api/clinician/patients/usr_patient_maya/discharge", data=data).status_code == 402


def test_discharge_attachment_and_image_preprocessing():
    import base64

    big_png = make_png_bytes(1600, 1200)
    with Image.open(io.BytesIO(base64.b64decode(preprocess_image_for_gemini(big_png, "image/png")))) as out:
        assert out.format == "JPEG" and max(out.size) <= 512

    block_type, img_b64, mime = preprocess_discharge_attachment(big_png, "image/png")
    assert block_type == "image" and mime == "image/jpeg"
    with Image.open(io.BytesIO(base64.b64decode(img_b64))) as out:
        assert max(out.size) <= 1024

    pdf_type, _, pdf_mime = preprocess_discharge_attachment(b"%PDF-1.4\n%%EOF", "application/pdf")
    assert pdf_type == "document" and pdf_mime == "application/pdf"
    with pytest.raises(ValueError):
        preprocess_discharge_attachment(b"not a pdf", "application/pdf")


def test_firestore_store_end_to_end_with_fake_client():
    class FakeSnap:
        def __init__(self, doc_id: str, data: dict | None):
            self.id = doc_id
            self._data = data
            self.exists = data is not None

        def to_dict(self):
            return dict(self._data) if self._data is not None else None

    class FakeDocRef:
        def __init__(self, store_map: dict, doc_id: str):
            self._map = store_map
            self.id = doc_id

        def set(self, data: dict):
            self._map[self.id] = dict(data)

        def get(self):
            return FakeSnap(self.id, self._map.get(self.id))

        def update(self, data: dict):
            self._map[self.id].update(data)

        def delete(self):
            self._map.pop(self.id, None)

    class FakeQuery:
        def __init__(self, store_map: dict, field: str, value):
            self._map = store_map
            self._field = field
            self._value = value

        def stream(self):
            return [FakeSnap(k, v) for k, v in list(self._map.items()) if v.get(self._field) == self._value]

    class FakeCollection:
        def __init__(self, store_map: dict):
            self._map = store_map

        def document(self, doc_id: str):
            return FakeDocRef(self._map, doc_id)

        def where(self, field: str, op: str, value):
            return FakeQuery(self._map, field, value)

        def stream(self):
            return [FakeSnap(k, v) for k, v in list(self._map.items())]

    class FakeFirestoreClient:
        def __init__(self):
            self.cols: dict[str, dict] = {}

        def collection(self, name: str):
            return FakeCollection(self.cols.setdefault(name, {}))

    fs = FirestoreStore(client=FakeFirestoreClient())
    hosp = fs.create_hospital("Apollo Demo")
    admin = fs.create_user(user_id="usr_adm", email="adm@apollo.demo", full_name="Admin", role="hospital_admin", hospital_id=hosp["id"])
    pat = fs.create_pending_patient(
        full_name="Kiran",
        hospital_id=hosp["id"],
        assigned_clinician_id=None,
        preferred_language="Telugu",
        safety_profile={"allergies": ["Penicillin"], "guardian_name": "Meera", "guardian_contact": "meera@demo.in"},
    )
    d1 = fs.save_draft_care_plan(
        patient_id=pat["id"], hospital_id=hosp["id"], clinician_id=None,
        raw_note="note 1", structured={"diagnosis_plain": "Plan 1"}, preferred_language="Telugu",
    )
    fs.approve_and_publish_care_plan(
        plan_id=d1["id"], patient_id=pat["id"], actor=admin,
        structured={"diagnosis_plain": "Plan 1 Approved"}, preferred_language="Telugu",
        milestones=[{"day_number": 1, "title": "Start", "focus": "Meds"}],
        safety_acknowledged=True, safety_ack_note="Checked allergy.",
    )
    rems = fs.list_reminders_for_patient(pat["id"])
    assert len(rems) == 2  # PATIENT + GUARDIAN
    assert fs.mark_reminder_sent(rems[0]["id"], pat["id"])["status"] == "SENT"

    discharged = fs.complete_and_discharge_patient(pat["id"], summary_note="Recovered well")
    assert discharged["episode_status"] == "DISCHARGED"
    assert discharged["reopen_until"] is not None
    assert all(r["status"] != "SCHEDULED" for r in fs.list_reminders_for_patient(pat["id"]))

    chk = fs.save_checkin(
        care_plan_id=d1["id"], patient_id=pat["id"], day_number=1,
        meds_taken=[], symptoms_text="Mild fever", had_image=False,
        triage={"risk_level": "MODERATE"},
    )
    alert = fs.create_alert(
        checkin_id=chk["id"], patient_id=pat["id"], clinician_id=None,
        hospital_id=hosp["id"], risk_level="MODERATE",
        sbar_summary="Day 1: Mild fever", detected_signals=["fever"], fhir_bundle={},
    )
    assert alert["watch_active"] is True and alert["next_hourly_checkin_at"] is not None
    h1 = fs.save_hourly_update(
        alert_id=alert["id"], patient_id=pat["id"], trend="SAME",
        status_note="Still warm", temperature="99.5 F", pain_level=4,
        guidance={"patient_reassurance": "Keep resting.", "emergency_warning": False},
        escalate_to_high=False, clinician_trend_note="Unchanged fever",
    )
    assert h1["hour_index"] == 1
    h2 = fs.save_hourly_update(
        alert_id=alert["id"], patient_id=pat["id"], trend="WORSE",
        status_note="Fever spiked", temperature="101.8 F", pain_level=7,
        guidance={"patient_reassurance": "Seek urgent care.", "emergency_warning": True},
        escalate_to_high=True, clinician_trend_note="Fever rising",
    )
    assert h2["hour_index"] == 2
    listed = fs.list_hourly_updates_for_alert(alert["id"])
    assert [u["hour_index"] for u in listed] == [1, 2]
    assert listed[1]["emergency_warning"] is True
    refreshed = fs.get_alert_by_id(alert["id"])
    assert refreshed["risk_level"] == "HIGH"
    assert "[Hr 2 WORSE: Fever rising]" in refreshed["sbar_summary"]
    assert refreshed["sla_overdue"] is True

    fs.update_med_pickup(pat["id"], status="ISSUE", note="Out of stock")
    assert fs.get_user_by_id(pat["id"])["med_pickup_status"] == "ISSUE"
    fs.record_teach_back(pat["id"], score_label="1/1")
    assert fs.get_user_by_id(pat["id"])["teach_back_score"] == "1/1"
    fs.save_chat_message(patient_id=pat["id"], care_plan_id=d1["id"], sender="patient", content="Can I shower?")
    assert len(fs.list_chat_messages_for_patient(pat["id"])) == 1
    fs.save_med_safety_check(
        patient_id=pat["id"], query_text="Ibuprofen", had_photo=False,
        verdict="DO_NOT_TAKE", identified_item="Ibuprofen", result={"verdict": "DO_NOT_TAKE"},
    )
    assert len(fs.list_med_safety_checks_for_patient(pat["id"])) == 1

    # Verify STABILIZED_FOLLOWUP transition, severity sorting & HIPAA audit trail
    fs.save_hourly_update(
        alert_id=alert["id"], patient_id=pat["id"], trend="BETTER",
        status_note="Feeling much better now", temperature="98.6 F", pain_level=1,
        guidance={"patient_reassurance": "Good news!", "emergency_warning": False},
        escalate_to_high=False, clinician_trend_note="Improved",
        new_alert_status="STABILIZED_FOLLOWUP",
        severity_score=30, priority_tier="P3_FOLLOWUP",
        severity_factors=[{"factor": "Patient reported BETTER", "points": -15, "category": "trajectory"}],
    )
    stab = fs.get_alert_by_id(alert["id"])
    assert stab["status"] == "STABILIZED_FOLLOWUP"
    assert stab["watch_active"] is False and stab["needs_doctor_followup"] is True
    fs.log_phi_event(
        actor_id=admin["id"], actor_role="hospital_admin", hospital_id=hosp["id"],
        action="VIEW_ALERT_QUEUE", resource_type="clinician_alert", ip_hash="abc123",
    )
    assert len(fs.list_phi_audit_logs(admin)) == 1


def test_clinical_severity_assessment_scoring_and_queue_ordering(tmp_path):
    # Deterministic scoring checks
    low_sev = assess_clinical_severity(
        symptoms_text="Mild soreness",
        ai_risk_level="LOW",
        meds_taken=[{"name": "Acetaminophen", "taken": True}],
    )
    assert low_sev["severity_score"] < 40 and low_sev["priority_tier"] == "P3_FOLLOWUP"

    crit_sev = assess_clinical_severity(
        symptoms_text="Developed hives, itchy rash and trouble breathing",
        ai_risk_level="MODERATE",
        safety_profile={"allergies": ["Penicillin"], "chronic_conditions": ["Atrial Fibrillation"]},
        meds_taken=[
            {"name": "Warfarin 5mg", "taken": False},
            {"name": "Amoxicillin", "taken": True},
        ],
        temperature="101.8 F",
        pain_level=8,
    )
    assert crit_sev["severity_score"] >= 70
    assert crit_sev["priority_tier"] == "P1_CRITICAL"
    factors_text = " ".join(f["factor"] for f in crit_sev["severity_factors"])
    assert "Allergy" in factors_text and "Missed medication" in factors_text

    # Queue ordering: higher-severity alert submitted LATER appears FIRST
    app, _, _, runner = make_test_env(tmp_path)
    doc = TestClient(app)
    alex = TestClient(app)
    maya = TestClient(app)
    login(doc, "dr.patel@metrohospital.demo")
    login(alex, "alex.patient@demo.local")
    login(maya, "maya.patient@demo.local")

    # Reassign Maya to Dr. Patel so both alerts share Dr. Patel's queue
    admin = TestClient(app)
    login(admin, "admin@metrohospital.demo")
    admin.patch(
        "/api/hospital/patients/usr_patient_maya/assign",
        json={"clinician_id": "usr_hosp_doc_1", "reroute_open_alerts": True},
    )
    draft_and_publish(doc, "usr_patient_maya", SAMPLE_DISCHARGE_NOTES[1]["note"])
    draft_and_publish(doc, "usr_patient_alex", SAMPLE_DISCHARGE_NOTES[0]["note"])

    # Maya submits mild MODERATE alert FIRST
    runner.next_risk_level = "MODERATE"
    r_maya = maya.post(
        "/api/patient/checkin",
        data={"day_number": "1", "meds_taken_json": "[]", "symptoms_text": "Mild tiredness"},
    )
    assert r_maya.status_code == 200
    maya_score = r_maya.json()["alert_created"]["severity_score"]

    # Alex submits severe allergy + chest pain + missed Warfarin alert SECOND
    r_alex = alex.post(
        "/api/patient/checkin",
        data={
            "day_number": "1",
            "meds_taken_json": json.dumps([{"name": "Warfarin 5mg", "taken": False}]),
            "symptoms_text": "Severe rash, hives and chest pain",
        },
    )
    assert r_alex.status_code == 200
    alex_score = r_alex.json()["alert_created"]["severity_score"]
    assert alex_score > maya_score

    queue = doc.get("/api/clinician/alerts").json()["alerts"]
    assert queue[0]["patient_id"] == "usr_patient_alex"
    assert queue[0]["priority_tier"] == "P1_CRITICAL"


def test_hourly_watch_stops_on_better_but_requires_doctor_followup(tmp_path):
    app, _, _, runner = make_test_env(tmp_path)
    doc = TestClient(app)
    alex = TestClient(app)
    login(doc, "dr.patel@metrohospital.demo")
    login(alex, "alex.patient@demo.local")

    draft_and_publish(doc, "usr_patient_alex", SAMPLE_DISCHARGE_NOTES[0]["note"])
    runner.next_risk_level = "MODERATE"
    chk = alex.post(
        "/api/patient/checkin",
        data={"day_number": "3", "meds_taken_json": "[]", "symptoms_text": "Warmth near incision"},
    )
    alert_id = chk.json()["alert_created"]["id"]

    # Patient improves (BETTER) -> hourly checks STOP, but doctor follow-up STILL required
    hb = alex.post(
        "/api/patient/hourly-update",
        json={
            "alert_id": alert_id,
            "trend": "BETTER",
            "status_note": "Redness faded and feeling much better.",
            "temperature": "98.6 F",
            "pain_level": 1,
        },
    )
    assert hb.status_code == 200, hb.text
    assert hb.json()["watch_stopped"] is True
    assert hb.json()["alert"]["status"] == "STABILIZED_FOLLOWUP"
    assert hb.json()["alert"]["watch_active"] is False
    assert hb.json()["alert"]["next_hourly_checkin_at"] is None
    assert hb.json()["alert"]["needs_doctor_followup"] is True

    # Dashboard clears active watch & surfaces stabilized_followup_alert
    dash = alex.get("/api/patient/dashboard").json()
    assert dash["active_watch_alert"] is None
    assert dash["stabilized_followup_alert"]["id"] == alert_id

    # Further hourly updates are blocked with 400
    extra = alex.post(
        "/api/patient/hourly-update",
        json={"alert_id": alert_id, "trend": "SAME", "status_note": "Extra ping"},
    )
    assert extra.status_code == 400
    assert "improved" in extra.json()["message"].lower()

    # Doctor STILL sees alert in queue for follow-up, then acknowledges to close loop
    q_before = doc.get("/api/clinician/alerts").json()["alerts"]
    assert any(a["id"] == alert_id and a["status"] == "STABILIZED_FOLLOWUP" for a in q_before)
    ack = doc.post(
        f"/api/clinician/alerts/{alert_id}/acknowledge",
        json={"note": "Glad it settled; keep monitoring.", "draft_updated_plan": False},
    )
    assert ack.status_code == 200 and ack.json()["alert"]["status"] == "ACKNOWLEDGED"
    assert alex.get("/api/patient/dashboard").json()["stabilized_followup_alert"] is None


def test_hipaa_headers_audit_trail_rbac_and_idle_session_timeout(tmp_path):
    from app.auth import LAST_ACTIVE_COOKIE_NAME, _sign_payload
    import time

    app, cfg, _, _ = make_test_env(tmp_path, session_idle_timeout_minutes=5)
    admin = TestClient(app)
    doc = TestClient(app)
    direct = TestClient(app)
    patient = TestClient(app)

    login(admin, "admin@metrohospital.demo")
    login(doc, "dr.patel@metrohospital.demo")
    login(direct, "dr.sharma@clinic.demo")
    login(patient, "alex.patient@demo.local")

    # Verify HIPAA security & no-cache headers on API responses
    me_resp = doc.get("/api/auth/me")
    assert me_resp.status_code == 200
    assert "no-store" in me_resp.headers.get("cache-control", "")
    assert me_resp.headers.get("x-frame-options") == "DENY"
    assert me_resp.headers.get("referrer-policy") == "no-referrer"
    assert me_resp.headers.get("x-content-type-options") == "nosniff"

    # Trigger auditable events
    assert doc.get("/api/clinician/patients/usr_patient_alex").status_code == 200
    assert doc.get("/api/clinician/alerts").status_code == 200

    # Patient forbidden from compliance audit endpoints
    assert patient.get("/api/compliance/audit-logs").status_code == 403
    assert patient.get("/api/compliance/status").status_code == 403

    # Hospital admin sees hospital-scoped audit logs with hashed IP (no raw PHI)
    admin_logs = admin.get("/api/compliance/audit-logs").json()["logs"]
    assert any(l["action"] == "VIEW_PATIENT_RECORD" and l["patient_id"] == "usr_patient_alex" for l in admin_logs)
    assert all(len(l["ip_hash"]) == 16 for l in admin_logs)

    # Direct clinician only sees their own logs (never Metro hospital logs)
    direct_logs = direct.get("/api/compliance/audit-logs").json()["logs"]
    assert all(l["actor_id"] == "usr_direct_doc_1" for l in direct_logs)

    # Simulate expired pdc_last_active cookie -> 401 inactivity timeout
    stale_token = _sign_payload(
        cfg.session_secret,
        {"uid": "usr_hosp_doc_1", "ts": int(time.time()) - (10 * 60)},
    )
    doc.cookies.delete(LAST_ACTIVE_COOKIE_NAME)
    doc.cookies.set(LAST_ACTIVE_COOKIE_NAME, stale_token)
    expired = doc.get("/api/auth/me")
    assert expired.status_code == 401
    assert "inactivity" in expired.json()["message"].lower()


def test_reminders_scoping_guardian_backfill_and_spa_routes(tmp_path):
    app, _, _, _ = make_test_env(tmp_path)
    doc = TestClient(app)
    patient = TestClient(app)

    # SPA routes return 200 HTML
    for route in ("/", "/overview", "/care-plan", "/checkin", "/ai-tools", "/reminders", "/alerts", "/patients", "/hospital"):
        resp = patient.get(route)
        assert resp.status_code == 200, route
        assert "text/html" in resp.headers.get("content-type", "")

    login(doc, "dr.sharma@clinic.demo")
    login(patient, "sam.patient@demo.local")

    # Publish v1 without a guardian -> only PATIENT reminders exist
    _, pub1 = draft_and_publish(doc, "usr_patient_sam", SAMPLE_DISCHARGE_NOTES[0]["note"])
    assert pub1.status_code == 200
    rems_v1 = patient.get("/api/patient/dashboard").json()["reminders"]
    assert len(rems_v1) > 0 and all(r["recipient_type"] == "PATIENT" for r in rems_v1)

    # Publish v2 -> v1 reminders cancelled and excluded from active dashboard reminders
    _, pub2 = draft_and_publish(doc, "usr_patient_sam", SAMPLE_DISCHARGE_NOTES[1]["note"])
    assert pub2.status_code == 200
    v2_id = pub2.json()["care_plan"]["id"]
    rems_v2 = patient.get("/api/patient/dashboard").json()["reminders"]
    assert all(r["care_plan_id"] == v2_id for r in rems_v2)

    # Patient adds a guardian AFTER v2 is published -> GUARDIAN reminders auto-created on v2
    sp = patient.patch(
        "/api/patient/safety-profile",
        json={
            "allergies": [],
            "home_medications": [],
            "chronic_conditions": [],
            "guardian_name": "Aarav Khan",
            "guardian_relationship": "Brother",
            "guardian_contact": "aarav@demo.local",
        },
    )
    assert sp.status_code == 200
    after_guard = patient.get("/api/patient/dashboard").json()["reminders"]
    guardian_rems = [r for r in after_guard if r["recipient_type"] == "GUARDIAN"]
    assert len(guardian_rems) == 5
    assert all(r["care_plan_id"] == v2_id for r in guardian_rems)

    # Doctor sends one guardian reminder -> appears FIRST at top of patient's reminders list
    g_rem = guardian_rems[0]
    sent = doc.post(f"/api/clinician/patients/usr_patient_sam/reminders/{g_rem['id']}/send")
    assert sent.status_code == 200 and sent.json()["reminder"]["status"] == "SENT"

    pat_after_send = patient.get("/api/patient/dashboard").json()["reminders"]
    assert pat_after_send[0]["id"] == g_rem["id"]
    assert pat_after_send[0]["status"] == "SENT"
    assert pat_after_send[0]["sent_at"] is not None


def test_qr_svg_generation():
    svg = render_qr_svg("https://post-discharge-care.run.app/?invite=PAT-DEMO01")
    assert svg.startswith("<svg") and svg.endswith("</svg>") and "<path " in svg
    with pytest.raises(ValueError):
        render_qr_svg("https://example.com/" + ("a" * 150))


def test_med_reconciliation_labs_teachback_quick_ok_pickup_ics_and_qr_endpoint(tmp_path):
    app, _, _, _ = make_test_env(tmp_path)
    doc = TestClient(app)
    other_doc = TestClient(app)
    alex = TestClient(app)

    login(doc, "dr.patel@metrohospital.demo")
    login(other_doc, "dr.chen@metrohospital.demo")
    login(alex, "alex.patient@demo.local")

    # QR endpoint for pending patient (allowed for owning clinician, 403 for unrelated)
    created = doc.post("/api/clinician/patients", json={"full_name": "QR Demo Patient"})
    assert created.status_code == 201
    qr_pid = created.json()["patient"]["id"]
    qr_resp = doc.get(f"/api/clinician/patients/{qr_pid}/invite-qr.svg")
    assert qr_resp.status_code == 200 and "image/svg+xml" in qr_resp.headers["content-type"]
    assert other_doc.get(f"/api/clinician/patients/{qr_pid}/invite-qr.svg").status_code == 403

    # Publish plan -> extracts STOP_HOLD, OTC warnings, Pending Labs & Teach-Back
    _, pub = draft_and_publish(doc, "usr_patient_alex", SAMPLE_DISCHARGE_NOTES[0]["note"])
    assert pub.status_code == 200
    meds = pub.json()["care_plan"]["structured"]["medications"]
    assert any(m["reconciliation_action"] == "STOP_HOLD" for m in meds)

    dash = alex.get("/api/patient/dashboard").json()
    assert len(dash["pending_labs"]) == 1
    lab_id = dash["pending_labs"][0]["id"]

    # Patient marks lab COMPLETED; cannot mark REVIEWED (403)
    assert alex.patch(f"/api/patient/labs/{lab_id}", json={"status": "REVIEWED"}).status_code == 403
    assert alex.patch(f"/api/patient/labs/{lab_id}", json={"status": "COMPLETED"}).status_code == 200
    # Clinician marks lab REVIEWED
    rev = doc.patch(f"/api/clinician/patients/usr_patient_alex/labs/{lab_id}", json={"status": "REVIEWED", "result_note": "Normal"})
    assert rev.status_code == 200 and rev.json()["lab"]["status"] == "REVIEWED"

    # Teach-Back quiz submission
    tb = alex.post("/api/patient/teach-back", json={"care_plan_id": dash["care_plan"]["id"], "score": 1, "total": 1})
    assert tb.status_code == 200 and tb.json()["user"]["teach_back_score"] == "1/1"

    # 0-credit Quick OK check-in
    qok = alex.post("/api/patient/quick-ok", json={"day_number": 1})
    assert qok.status_code == 200 and qok.json()["checkin"]["risk_level"] == "LOW"
    assert alex.get("/api/auth/me").json()["quota"]["user_used"] == 0

    # Day-1 prescription pickup barrier -> creates MODERATE clinician alert (0 credits)
    pick = alex.post(
        "/api/patient/med-pickup",
        json={"status": "ISSUE", "issue_type": "Out of stock", "missing_meds": "Amoxicillin"},
    )
    assert pick.status_code == 200 and pick.json()["alert_created"]["risk_level"] == "MODERATE"
    assert "Prescription Pickup Barrier" in pick.json()["alert_created"]["sbar_summary"]

    # .ics Calendar reminder download
    ics = alex.get("/api/patient/reminders.ics")
    assert ics.status_code == 200 and "BEGIN:VCALENDAR" in ics.text and "BEGIN:VEVENT" in ics.text


def test_multimodal_pill_bottle_check_chat_agent_tripwire_and_clinical_brief(tmp_path):
    app, _, _, runner = make_test_env(tmp_path)
    doc = TestClient(app)
    alex = TestClient(app)
    login(doc, "dr.patel@metrohospital.demo")
    login(alex, "alex.patient@demo.local")

    _, pub = draft_and_publish(doc, "usr_patient_alex", SAMPLE_DISCHARGE_NOTES[0]["note"])
    assert pub.status_code == 200

    # Safe pill check
    safe = alex.post("/api/patient/med-check", data={"medication_query": "Acetaminophen 500mg"})
    assert safe.status_code == 200 and safe.json()["result"]["verdict"] == "SAFE"
    assert safe.json()["alert_created"] is None

    # Dangerous pill bottle photo + text check -> DO_NOT_TAKE + HIGH clinician alert
    danger = alex.post(
        "/api/patient/med-check",
        data={"medication_query": "Combiflam (Ibuprofen)", "already_took": "true"},
        files={"photo": ("bottle.png", make_png_bytes(600, 600), "image/png")},
    )
    assert danger.status_code == 200 and danger.json()["result"]["verdict"] == "DO_NOT_TAKE"
    assert danger.json()["alert_created"]["risk_level"] == "HIGH"
    assert runner.calls[-1]["had_image"] is True

    # Normal grounded chat Q&A
    c1 = alex.post("/api/patient/chat", json={"message": "Can I take a gentle shower today?"})
    assert c1.status_code == 200 and c1.json()["alert_created"] is None
    assert "Daily Care Steps" in c1.json()["reply"]["grounded_citations"]

    # Hidden red flag inside chat triggers automatic escalation + Hourly Watch!
    c2 = alex.post("/api/patient/chat", json={"message": "I suddenly feel dizzy with chest pain"})
    assert c2.status_code == 200 and c2.json()["alert_created"]["risk_level"] == "HIGH"
    assert alex.get("/api/patient/dashboard").json()["active_watch_alert"] is not None

    # Clinician AI Pre-Visit Clinical Brief synthesis
    brief = doc.post("/api/clinician/patients/usr_patient_alex/clinical-brief")
    assert brief.status_code == 200
    assert "Alex Rivera" in brief.json()["brief"]["executive_summary"]
    assert len(brief.json()["brief"]["priority_clinician_actions"]) == 3


def test_hourly_stabilization_watch_escalation_and_auto_close(tmp_path):
    app, _, _, runner = make_test_env(tmp_path)
    doc = TestClient(app)
    alex = TestClient(app)
    maya = TestClient(app)

    login(doc, "dr.patel@metrohospital.demo")
    login(alex, "alex.patient@demo.local")
    login(maya, "maya.patient@demo.local")

    _, pub = draft_and_publish(doc, "usr_patient_alex", SAMPLE_DISCHARGE_NOTES[0]["note"])
    assert pub.status_code == 200

    # Day 3 MODERATE triage triggers immediate stabilization steps & hourly live watch
    runner.next_risk_level = "MODERATE"
    chk = alex.post(
        "/api/patient/checkin",
        data={"day_number": "3", "meds_taken_json": "[]", "symptoms_text": "Warmth near incision"},
    )
    assert chk.status_code == 200, chk.text
    triage = chk.json()["triage"]
    assert len(triage["immediate_stabilization_steps"]) >= 1
    assert triage["hourly_check_question"]
    alert_id = chk.json()["alert_created"]["id"]

    dash = alex.get("/api/patient/dashboard")
    assert dash.status_code == 200
    watch = dash.json()["active_watch_alert"]
    assert watch is not None and watch["id"] == alert_id
    assert watch["watch_active"] is True
    assert watch["next_hourly_checkin_at"] is not None

    # Cross-patient access blocked with 403
    forbidden = maya.post(
        "/api/patient/hourly-update",
        json={"alert_id": alert_id, "trend": "SAME", "status_note": "Trying another patient alert"},
    )
    assert forbidden.status_code == 403

    # Hour 1 (SAME) stays MODERATE
    h1 = alex.post(
        "/api/patient/hourly-update",
        json={
            "alert_id": alert_id,
            "trend": "SAME",
            "status_note": "Redness has not spread yet.",
            "temperature": "99.1 F",
            "pain_level": 3,
        },
    )
    assert h1.status_code == 200, h1.text
    assert h1.json()["hourly_update"]["hour_index"] == 1
    assert h1.json()["alert"]["risk_level"] == "MODERATE"
    assert h1.json()["guidance"]["emergency_warning"] is False

    # Hour 2 (WORSE) escalates MODERATE -> HIGH, flags emergency, appends trend to doctor alert
    h2 = alex.post(
        "/api/patient/hourly-update",
        json={
            "alert_id": alert_id,
            "trend": "WORSE",
            "status_note": "Pain jumped and feeling shortness of breath.",
            "temperature": "101.4 F",
            "pain_level": 8,
        },
    )
    assert h2.status_code == 200, h2.text
    assert h2.json()["hourly_update"]["hour_index"] == 2
    assert h2.json()["guidance"]["emergency_warning"] is True
    assert h2.json()["alert"]["risk_level"] == "HIGH"
    assert "[Hr 2 WORSE:" in h2.json()["alert"]["sbar_summary"]

    # Clinician alert queue surfaces hourly trend
    q = doc.get("/api/clinician/alerts")
    assert q.status_code == 200
    a_item = next(a for a in q.json()["alerts"] if a["id"] == alert_id)
    assert len(a_item["hourly_updates"]) == 2
    assert a_item["risk_level"] == "HIGH"

    # Doctor acknowledges with auto-draft -> revision receives hourly_updates & watch ends!
    ack = doc.post(
        f"/api/clinician/alerts/{alert_id}/acknowledge",
        json={"note": "Come to ER immediately for evaluation.", "draft_updated_plan": True},
    )
    assert ack.status_code == 200, ack.text
    assert ack.json()["alert"]["status"] == "ACKNOWLEDGED"
    assert ack.json()["alert"]["watch_active"] is False
    assert ack.json()["alert"]["next_hourly_checkin_at"] is None
    assert len(runner.calls[-1]["hourly_updates"]) == 2

    # Patient dashboard watch clears automatically
    dash_after = alex.get("/api/patient/dashboard")
    assert dash_after.json()["active_watch_alert"] is None

    # Subsequent hourly update is rejected with 400
    late = alex.post(
        "/api/patient/hourly-update",
        json={"alert_id": alert_id, "trend": "BETTER", "status_note": "Update after ack"},
    )
    assert late.status_code == 400
    assert "ended" in late.json()["message"].lower()


def test_gcp_secret_manager_and_firebase_auth_and_schema_helpers():
    class FakeNotFound(Exception):
        pass

    FakeNotFound.__name__ = "NotFound"
    mock_sm = MagicMock()
    mock_sm.get_secret.side_effect = FakeNotFound("missing")
    mock_sm.list_secrets.return_value = []
    sm = GCPSecretManagerBYOStore(
        project_id="demo-project", session_secret="salt", ttl_seconds=86400, max_secrets=25, client=mock_sm
    )
    assert sm.save_key("usr_1", "AIzaSyFAKEKEY1234567890XYZ").startswith("AIza")
    with pytest.raises(ValueError):
        assert_byo_secret_id("gemini-api-key")

    def _assert_required_defined(node: object, path: str = "") -> None:
        if isinstance(node, dict):
            if "required" in node and "properties" in node:
                missing = [r for r in node["required"] if r not in node["properties"]]
                assert not missing, f"Missing required keys at {path}: {missing}"
            for k, v in node.items():
                _assert_required_defined(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _assert_required_defined(item, f"{path}[{i}]")

    for schema_cls in (
        CarePlanStructured,
        RiskTriageStructured,
        HourlyStabilizationStructured,
        MedicationSafetyCheckStructured,
        RecoveryChatReplyStructured,
        PreVisitClinicalBriefStructured,
    ):
        inlined = _inline_json_schema(schema_cls.model_json_schema())
        dumped = json.dumps(inlined)
        assert "$defs" not in dumped and "$ref" not in dumped
        _assert_required_defined(inlined, schema_cls.__name__)

    cp_inlined = _inline_json_schema(CarePlanStructured.model_json_schema())
    assert "title" in cp_inlined["properties"]["safety_warnings"]["items"]["properties"]
    assert _normalize_gemini_exception(RuntimeError("404 NOT_FOUND"), using_byo=False, model="gemini-3.5-flash-lite").status_code == 502

    fake_fb_auth = MagicMock()
    fake_user_record = MagicMock()
    fake_user_record.uid = "usr_invited_42"
    fake_fb_auth.create_user.return_value = fake_user_record
    fake_fb_auth.create_session_cookie.return_value = "fb-cookie"
    fake_fb_auth.verify_session_cookie.return_value = {"uid": "usr_invited_42", "email": "p@e.com", "role": "patient", "hospital_id": "h1"}
    fake_fb_admin = types.ModuleType("firebase_admin")
    fake_fb_admin._apps = {"[DEFAULT]": object()}  # type: ignore[attr-defined]
    fake_fb_admin.auth = fake_fb_auth  # type: ignore[attr-defined]
    fake_fb_exc = types.ModuleType("firebase_admin.exceptions")
    fake_fb_exc.FirebaseError = RuntimeError  # type: ignore[attr-defined]
    fake_fb_admin.exceptions = fake_fb_exc  # type: ignore[attr-defined]
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"idToken": "tok"}
    with (
        patch.dict(sys.modules, {"firebase_admin": fake_fb_admin, "firebase_admin.exceptions": fake_fb_exc}),
        patch("app.auth.httpx.post", return_value=mock_resp),
    ):
        provider = FirebaseAuthProvider(Settings(auth_provider="firebase", firebase_web_api_key="k", gcp_project_id="p"))
        res = provider.register_user(uid="usr_invited_42", email="p@e.com", password="Password123!", full_name="P", role="patient", hospital_id="h1")
        assert res.session_cookie == "fb-cookie"
        assert provider.verify_session("fb-cookie").uid == "usr_invited_42"
