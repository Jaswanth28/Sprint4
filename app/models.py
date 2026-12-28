"""Pydantic schemas for auth, clinical workflows, Gemini outputs, and BYO keys."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

UserRole = Literal[
    "patient",
    "direct_clinician",
    "hospital_admin",
    "hospital_clinician",
]
SelfRegisterRole = Literal["direct_clinician", "hospital_admin"]
AccountStatus = Literal["PENDING", "ACTIVE"]
SupportedLanguage = Literal["English", "Hindi", "Telugu", "Tamil", "Spanish"]
CarePlanStatus = Literal["DRAFT", "PUBLISHED", "ARCHIVED"]
RiskLevel = Literal["LOW", "MODERATE", "HIGH"]
SafetySeverity = Literal["CRITICAL", "MODERATE", "INFO"]
SafetyCategory = Literal[
    "ALLERGY_CONFLICT",
    "DRUG_INTERACTION",
    "DUPLICATE_THERAPY",
    "CONDITION_CONTRAINDICATION",
]
EpisodeStatus = Literal["MONITORING", "DISCHARGED"]
MilestoneStatus = Literal["UPCOMING", "COMPLETED", "ESCALATED"]
AlertStatus = Literal["OPEN", "STABILIZED_FOLLOWUP", "ACKNOWLEDGED"]
PriorityTier = Literal["P1_CRITICAL", "P2_URGENT", "P3_FOLLOWUP"]
StatusTrend = Literal["BETTER", "SAME", "WORSE"]
MedReconciliationAction = Literal["NEW", "CONTINUE", "DOSE_CHANGED", "STOP_HOLD"]
PendingLabStatus = Literal["PENDING", "COMPLETED", "REVIEWED"]
MedSafetyVerdict = Literal["SAFE", "CAUTION", "DO_NOT_TAKE"]
MedPickupStatus = Literal["UNKNOWN", "GOT_ALL", "ISSUE"]


# ---------------------------------------------------------------------------
# Auth & Organization Models
# ---------------------------------------------------------------------------


class GateUnlockRequest(BaseModel):
    access_code: str = Field(min_length=1, max_length=128)


class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=6, max_length=128)
    full_name: str = Field(min_length=2, max_length=120)
    role: SelfRegisterRole
    hospital_name: str | None = Field(default=None, max_length=120)


class SafetyProfileUpdate(BaseModel):
    allergies: list[str] = Field(default_factory=list, max_length=30)
    home_medications: list[str] = Field(default_factory=list, max_length=40)
    chronic_conditions: list[str] = Field(default_factory=list, max_length=30)
    guardian_name: str | None = Field(default=None, max_length=120)
    guardian_relationship: str | None = Field(default=None, max_length=60)
    guardian_contact: str | None = Field(default=None, max_length=160)


class CreatePatientInviteRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: str | None = Field(default=None, max_length=254)
    clinician_id: str | None = Field(default=None, max_length=128)
    preferred_language: SupportedLanguage = "English"
    allergies: list[str] = Field(default_factory=list, max_length=30)
    home_medications: list[str] = Field(default_factory=list, max_length=40)
    chronic_conditions: list[str] = Field(default_factory=list, max_length=30)
    guardian_name: str | None = Field(default=None, max_length=120)
    guardian_relationship: str | None = Field(default=None, max_length=60)
    guardian_contact: str | None = Field(default=None, max_length=160)


class ActivatePatientRequest(BaseModel):
    invite_code: str = Field(min_length=4, max_length=32)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=6, max_length=128)
    full_name: str | None = Field(default=None, max_length=120)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class CreateHospitalClinicianRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=6, max_length=128)
    full_name: str = Field(min_length=2, max_length=120)


class UpdateClinicianStatusRequest(BaseModel):
    is_active: bool


class ReassignPatientRequest(BaseModel):
    clinician_id: str = Field(min_length=1, max_length=128)
    reroute_open_alerts: bool = True


class LinkCareCodeRequest(BaseModel):
    care_code: str = Field(min_length=3, max_length=32)


class UserProfile(BaseModel):
    id: str
    email: str
    full_name: str
    role: UserRole
    hospital_id: str | None = None
    hospital_name: str | None = None
    care_code: str | None = None
    assigned_clinician_id: str | None = None
    assigned_clinician_name: str | None = None
    account_status: AccountStatus = "ACTIVE"
    invite_code: str | None = None
    preferred_language: str = "English"
    episode_status: EpisodeStatus = "MONITORING"
    discharged_at: str | None = None
    reopen_until: str | None = None
    discharge_summary_note: str | None = None
    med_pickup_status: MedPickupStatus = "UNKNOWN"
    med_pickup_note: str | None = None
    teach_back_completed_at: str | None = None
    teach_back_score: str | None = None
    safety_profile: dict = Field(default_factory=dict)
    is_active: bool = True
    credits_used: int = 0
    byo_enabled: bool = False
    byo_masked_hint: str | None = None


# ---------------------------------------------------------------------------
# Gemini Structured Output Schemas
# ---------------------------------------------------------------------------


class MedicationItem(BaseModel):
    name: str = Field(description="Medication name in plain language.")
    dosage: str = Field(description="Dose strength and unit, e.g. 875 mg.")
    schedule: str = Field(description="Simple timing schedule, e.g. Twice daily with food.")
    plain_instructions: str = Field(
        description="Clear, patient-friendly guidance and key side-effect tips."
    )
    reconciliation_action: MedReconciliationAction = Field(
        default="CONTINUE",
        description="Reconciliation vs prior home meds: NEW, CONTINUE, DOSE_CHANGED, or STOP_HOLD.",
    )
    reconciliation_note: str = Field(
        default="",
        description="Short plain-language reason explaining what changed or why to stop/hold.",
    )


class PendingLabItem(BaseModel):
    name: str = Field(description="Lab or follow-up test name, e.g. BMP / Potassium Panel.")
    due_window: str = Field(description="When due, e.g. Within 7 days or Pending from hospital.")
    purpose: str = Field(description="Short plain-language reason why this test matters.")


class TeachBackQuestion(BaseModel):
    question: str = Field(description="Simple patient comprehension question.")
    options: list[str] = Field(
        min_length=2, max_length=4, description="2 to 4 concise answer options."
    )
    correct_index: int = Field(ge=0, le=3, description="0-based index of the correct option.")
    explanation: str = Field(description="1-sentence reassuring explanation of the right answer.")


class SafetyWarning(BaseModel):
    severity: SafetySeverity = Field(
        description="CRITICAL for life-threatening allergy or major interaction, MODERATE for notable caution, INFO for minor note."
    )
    category: SafetyCategory = Field(
        description="Type of medication/allergy safety conflict."
    )
    title: str = Field(description="Concise clinical warning title in English.")
    detail: str = Field(
        description="Specific conflict explaining which medication conflicts with which allergy, home med, or condition."
    )
    recommended_action: str = Field(
        description="Actionable review suggestion for the prescribing clinician in English."
    )


class CarePlanStructured(BaseModel):
    patient_summary: str = Field(
        description="Warm, plain-language summary of what happened and recovery goals."
    )
    diagnosis_plain: str = Field(
        description="Plain-language name of the condition or procedure."
    )
    medications: list[MedicationItem] = Field(
        default_factory=list,
        description="Actionable medication list translated from clinical jargon.",
    )
    daily_care_steps: list[str] = Field(
        default_factory=list,
        description="Concrete daily recovery actions (wound care, weight checks, rest).",
    )
    diet_and_activity: list[str] = Field(
        default_factory=list,
        description="Clear eating, drinking, lifting, and activity restrictions.",
    )
    red_flag_symptoms: list[str] = Field(
        default_factory=list,
        description="Warning signs requiring urgent clinician contact or emergency care.",
    )
    follow_up_notes: str = Field(
        description="Expected follow-up appointments and 30-day monitoring focus."
    )
    safety_warnings: list[SafetyWarning] = Field(
        default_factory=list,
        description="Allergy conflicts, drug-drug interactions, duplicate therapy, or contraindications found against the patient safety profile (ALWAYS in English).",
    )
    avoid_otc_and_food: list[str] = Field(
        default_factory=list,
        description="2 to 5 OTC painkillers, supplements, or foods/drinks to avoid with these medications (in patient's language).",
    )
    pending_labs: list[PendingLabItem] = Field(
        default_factory=list,
        description="Pending hospital tests or required outpatient follow-up labs/checks extracted from the note.",
    )
    teach_back_questions: list[TeachBackQuestion] = Field(
        default_factory=list,
        description="3 simple multiple-choice Teach-Back questions confirming the patient understands key meds/red flags (in patient's language).",
    )


class RiskTriageStructured(BaseModel):
    risk_level: RiskLevel = Field(
        description="Overall post-discharge risk triage severity."
    )
    confidence_note: str = Field(
        description="Brief note explaining certainty and any visual/info limitations."
    )
    patient_message: str = Field(
        description="Empathetic, plain-language response telling the patient what to do next."
    )
    recommended_patient_actions: list[str] = Field(
        default_factory=list,
        description="1 to 4 concise, actionable self-care or escalation steps.",
    )
    detected_signals: list[str] = Field(
        default_factory=list,
        description="Specific infection, adverse drug reaction, or deterioration signals."
    )
    clinical_sbar_summary: str = Field(
        description="Concise SBAR-style note for the reviewing clinician."
    )
    escalation_recommended: bool = Field(
        description="True when a clinician should review this check-in promptly."
    )
    immediate_stabilization_steps: list[str] = Field(
        default_factory=list,
        description="2 to 4 safe, non-prescribing immediate help/stabilization steps while waiting for the doctor (in patient's preferred language).",
    )
    hourly_check_question: str = Field(
        default="",
        description="Tailored short check-in question to ask at the next 1-hour live status update (in patient's preferred language).",
    )


class HourlyStabilizationStructured(BaseModel):
    patient_reassurance: str = Field(
        description="Calm, plain-language response to the patient's hourly status update."
    )
    immediate_stabilization_steps: list[str] = Field(
        default_factory=list,
        description="2 to 4 safe, non-prescribing comfort/stabilization steps until the doctor responds.",
    )
    next_hourly_question: str = Field(
        description="Targeted short question for the patient's next 1-hour live update."
    )
    emergency_warning: bool = Field(
        default=False,
        description="True if worsening/severe symptoms mean the patient should seek immediate emergency care.",
    )
    clinician_trend_note: str = Field(
        description="Concise 1-line clinical English trend note for the doctor's alert queue."
    )


class MedicationSafetyCheckStructured(BaseModel):
    verdict: MedSafetyVerdict = Field(
        description="SAFE, CAUTION, or DO_NOT_TAKE compared against approved plan, allergies, home meds, and chronic conditions."
    )
    identified_item: str = Field(
        description="Detected brand/generic medication, OTC product, or supplement name."
    )
    matched_generic_or_class: str = Field(
        description="Active ingredient(s) or drug class (e.g., NSAID / Ibuprofen, Penicillin-class)."
    )
    patient_explanation: str = Field(
        description="Plain-language explanation in the patient's preferred language."
    )
    conflict_reasons: list[str] = Field(
        default_factory=list,
        description="Specific allergy, drug interaction, duplicate therapy, or condition clashes (concise).",
    )
    recommended_action: str = Field(
        description="Clear next step for the patient (e.g., do not take, call care team, safe as directed)."
    )
    escalate_to_clinician: bool = Field(
        default=False,
        description="True when a DO_NOT_TAKE conflict or dangerous exposure warrants alerting the clinician.",
    )


class RecoveryChatReplyStructured(BaseModel):
    reply: str = Field(
        description="Warm, concise answer strictly grounded in the approved care plan, safety profile, and recent check-ins (in patient's preferred language)."
    )
    grounded_citations: list[str] = Field(
        default_factory=list,
        description="1 to 3 short labels pointing to the care plan section used (e.g., Medications, Diet & Activity, Red Flags).",
    )
    escalation_recommended: bool = Field(
        default=False,
        description="True if the patient's message reveals a concerning or red-flag symptom that needs doctor review.",
    )
    escalation_risk_level: RiskLevel = Field(
        default="LOW",
        description="Risk level if escalation_recommended is true (MODERATE or HIGH).",
    )
    detected_red_flags: list[str] = Field(
        default_factory=list,
        description="Any concerning clinical signals in English for the reviewing clinician."
    )
    clinician_sbar_note: str = Field(
        default="",
        description="Concise clinical English SBAR note when escalation_recommended is true.",
    )
    immediate_stabilization_steps: list[str] = Field(
        default_factory=list,
        description="2 to 4 safe, non-prescribing stabilization steps when escalation_recommended is true.",
    )
    hourly_check_question: str = Field(
        default="",
        description="Follow-up 1-hour question when escalation_recommended is true.",
    )


class PreVisitClinicalBriefStructured(BaseModel):
    executive_summary: str = Field(
        description="Concise 2-3 sentence English clinical overview of recovery status."
    )
    adherence_assessment: str = Field(
        description="Summary of medication pickup, missed doses, and teach-back understanding."
    )
    symptom_and_vitals_trajectory: str = Field(
        description="Trajectory across daily check-ins and any hourly live status watch updates."
    )
    unresolved_risks_and_labs: list[str] = Field(
        default_factory=list,
        description="Open alerts, active safety warnings, pill-bottle conflicts, and pending labs."
    )
    priority_clinician_actions: list[str] = Field(
        default_factory=list,
        description="Top 3 concise recommended next clinical actions."
    )


# ---------------------------------------------------------------------------
# Workflow, BYO Key & Quota Models
# ---------------------------------------------------------------------------


class DischargeIngestRequest(BaseModel):
    discharge_note: str = Field(min_length=20, max_length=4000)


class ApproveCarePlanRequest(BaseModel):
    structured: CarePlanStructured
    preferred_language: SupportedLanguage | None = None
    safety_acknowledged: bool = False
    safety_ack_note: str = Field(default="", max_length=400)


class HospitalBYOShareRequest(BaseModel):
    shared_with_clinicians: bool


class AcknowledgeAlertRequest(BaseModel):
    note: str = Field(default="", max_length=600)
    draft_updated_plan: bool = True


class DischargeCompleteRequest(BaseModel):
    summary_note: str = Field(default="", max_length=600)


class PatientPingBackRequest(BaseModel):
    message: str = Field(min_length=5, max_length=800)


class HourlyUpdateRequest(BaseModel):
    alert_id: str = Field(min_length=1, max_length=128)
    trend: StatusTrend
    status_note: str = Field(min_length=2, max_length=600)
    temperature: str | None = Field(default=None, max_length=32)
    pain_level: int | None = Field(default=None, ge=0, le=10)


class PatientChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=800)


class QuickOkCheckinRequest(BaseModel):
    day_number: int = Field(ge=1, le=30)


class MedPickupUpdateRequest(BaseModel):
    status: Literal["GOT_ALL", "ISSUE"]
    issue_type: str = Field(default="", max_length=80)
    missing_meds: str = Field(default="", max_length=300)
    note: str = Field(default="", max_length=500)


class TeachBackSubmitRequest(BaseModel):
    care_plan_id: str = Field(min_length=1, max_length=128)
    score: int = Field(ge=0, le=10)
    total: int = Field(ge=1, le=10)


class UpdatePendingLabRequest(BaseModel):
    status: PendingLabStatus
    result_note: str = Field(default="", max_length=400)


class BYOKeySaveRequest(BaseModel):
    api_key: str = Field(min_length=20, max_length=200)


class BYOKeyToggleRequest(BaseModel):
    enabled: bool


class BYOKeyStatus(BaseModel):
    has_key: bool
    enabled: bool
    masked_hint: str | None = None
    expires_in_hours: int
    backend: str
    shared_with_hospital: bool = False
    using_hospital_shared_key: bool = False
    hospital_shared_hint: str | None = None


class QuotaStatus(BaseModel):
    per_user_limit: int
    user_used: int
    user_remaining: int
    global_limit: int
    global_used: int
    global_remaining: int
    rate_limit_per_minute: int
    using_byo: bool
    admin_contact: str
