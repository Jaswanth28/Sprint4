"""Gemini Interactions API agents, multimodal image preprocessing, and FHIR R4 alert builder."""

from __future__ import annotations

import base64
import io
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from app.models import (
    CarePlanStructured,
    HourlyStabilizationStructured,
    MedicationSafetyCheckStructured,
    PreVisitClinicalBriefStructured,
    RecoveryChatReplyStructured,
    RiskTriageStructured,
)

logger = logging.getLogger(__name__)

_API_KEY_REDACT_RE = re.compile(r"AIza[0-9A-Za-z_\-]{10,}")

MAX_IMAGE_BYTES = 2 * 1024 * 1024  # 2 MB upload limit
MAX_DISCHARGE_PDF_BYTES = 3 * 1024 * 1024  # 3 MB PDF upload limit
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_DISCHARGE_MIME_TYPES = ALLOWED_IMAGE_TYPES | {"application/pdf"}
MAX_IMAGE_DIM = 512
MAX_DISCHARGE_IMAGE_DIM = 1024
SUPPORTED_LANGUAGES = {"English", "Hindi", "Telugu", "Tamil", "Spanish"}

DISCHARGE_SYSTEM_INSTRUCTION = (
    "You are a clinical discharge translation & medication safety assistant inside a "
    "post-discharge recovery companion prototype. Translate jargon-heavy hospital discharge "
    "notes into warm, accurate, plain-language guidance at a 6th-grade reading level. "
    "CRITICAL SAFETY TASK: Cross-check every prescribed medication in the discharge note "
    "against the patient's documented Allergies (including drug-class cross-reactivity such as "
    "Penicillin vs Amoxicillin/Amoxicillin-Clavulanate/Ampicillin, Sulfa, NSAIDs), Existing "
    "Home Medications (drug-drug interactions such as NSAIDs/Ibuprofen with Warfarin/anticoagulants, "
    "duplicate therapies), and Chronic Conditions (e.g., NSAIDs in Heart Failure/CKD). "
    "Populate safety_warnings in concise English (CRITICAL for allergy conflicts or major "
    "interactions, MODERATE for notable cautions, INFO for minor notes). "
    "RECONCILIATION TASK: Compare every prescribed medication against Existing Home Medications "
    "and tag reconciliation_action as NEW, CONTINUE, DOSE_CHANGED, or STOP_HOLD with a concise "
    "reconciliation_note. If a documented home medication should be paused/stopped (e.g., due to "
    "conflict or replacement), include an explicit item with reconciliation_action='STOP_HOLD'. "
    "Also populate avoid_otc_and_food (2-5 OTC drugs/supplements/foods to avoid), pending_labs "
    "(pending hospital tests or required outpatient follow-up labs extracted from the note), and "
    "teach_back_questions (3 simple multiple-choice comprehension questions with 2-4 options each "
    "to verify patient understanding). "
    "Never invent medications, dosages, or follow-up dates not supported by the note. "
    "Always preserve red-flag warning precautions clearly. Remind readers this is an "
    "AI demo assistant and not a substitute for emergency medical care."
)

MED_SAFETY_CHECK_SYSTEM_INSTRUCTION = (
    "You are a cautious medication reconciliation & pill-bottle safety checker inside a "
    "post-discharge care prototype. Inspect the patient's medication photo and/or text query "
    "against their Doctor-Approved Care Plan, Allergies, Existing Home Medications, and Chronic "
    "Conditions. Recognize common brand names and map them to active generic ingredients/classes "
    "(e.g., Augmentin -> Amoxicillin-Clavulanate/Penicillin; Combiflam/Advil/Motrin -> Ibuprofen/NSAID; "
    "Ecosprin -> Aspirin/NSAID). Classify verdict as SAFE, CAUTION, or DO_NOT_TAKE. "
    "Never prescribe or advise stopping a doctor-prescribed drug without clinician confirmation; "
    "be conservative when uncertain (prefer CAUTION). Set escalate_to_clinician=true if verdict is "
    "DO_NOT_TAKE and a dangerous exposure/allergy/bleeding risk exists."
)

RECOVERY_CHAT_SYSTEM_INSTRUCTION = (
    "You are a grounded post-discharge recovery Q&A assistant. Answer ONLY using the patient's "
    "Doctor-Approved Care Plan, Safety Profile, and recent check-ins. Do not invent new "
    "prescriptions, change dosages, or contradict the plan. Cite the plan section(s) you used in "
    "grounded_citations (e.g., Medications, Diet & Activity, Red Flags, Follow-Up). "
    "RED-FLAG TRIPWIRE: If the patient mentions ANY warning sign (fever, spreading redness, pus, "
    "chest pain, trouble breathing, dizziness/fainting, severe bleeding, swelling, hives/rash, "
    "rapid weight gain, severe pain, or confusion), set escalation_recommended=true, choose "
    "escalation_risk_level ('MODERATE' or 'HIGH'), provide clinical English detected_red_flags "
    "and clinician_sbar_note, plus immediate_stabilization_steps and hourly_check_question in "
    "the patient's language."
)

PREVISIT_BRIEF_SYSTEM_INSTRUCTION = (
    "You are a clinical synthesis assistant preparing a 10-second Pre-Visit Clinical Brief for "
    "a physician before calling or seeing a post-discharge patient. Write strictly in concise, "
    "objective clinical English based only on the provided care plan, check-ins, hourly watch "
    "updates, alerts, pickup/teach-back status, and pending labs. Highlight trajectory, adherence "
    "gaps, unresolved risks, and top 3 recommended clinician actions."
)

TRIAGE_SYSTEM_INSTRUCTION = (
    "You are a cautious post-discharge risk triage assistant inside a clinical "
    "monitoring prototype. Evaluate the patient's medication adherence, reported "
    "symptoms, and optional symptom/incision photo against their discharge care plan. "
    "Look for subtle infection signs (spreading redness, warmth, pus, fever), "
    "adverse drug reactions (rash, severe GI symptoms, dizziness), fluid overload "
    "(rapid weight gain, ankle swelling, shortness of breath), or missed critical doses. "
    "Classify risk_level as LOW, MODERATE, or HIGH. Be conservative: when uncertain "
    "or when serious symptoms appear, prefer MODERATE or HIGH with escalation_recommended=true. "
    "Provide a concise SBAR summary for the reviewing clinician and plain-language next "
    "steps for the patient. Whenever risk_level is MODERATE or HIGH (or escalation_recommended "
    "is true), always populate immediate_stabilization_steps with 2 to 4 safe, non-prescribing "
    "immediate comfort/stability steps (e.g., rest, hydration, keep wound clean/dry, monitor "
    "temp/breathing, avoid new unapproved meds) and hourly_check_question with a focused "
    "1-hour follow-up question to track stability until the doctor acknowledges the alert. "
    "State clearly that severe/emergency symptoms require immediate emergency care."
)

HOURLY_STABILIZATION_SYSTEM_INSTRUCTION = (
    "You are a calm, cautious post-discharge hourly stabilization assistant inside a "
    "clinical monitoring prototype. The patient has an OPEN risk alert and is waiting for "
    "their doctor to acknowledge it and respond. Review their latest hour-by-hour trend "
    "(BETTER, SAME, or WORSE), symptoms, optional temperature/pain score, prior hourly updates, "
    "and active care plan. Provide safe, NON-PRESCRIBING immediate help/comfort steps to keep "
    "them stable while waiting — never prescribe, stop, or adjust prescription dosages. "
    "Set emergency_warning=true if symptoms are worsening sharply or indicate severe danger "
    "(trouble breathing, chest pain, spreading infection with high fever, severe bleeding, "
    "confusion, facial/throat swelling, fainting) so they seek emergency care immediately. "
    "Ask one clear, targeted next_hourly_question for their next 1-hour status check. "
    "Always write clinician_trend_note in concise clinical English (1 line)."
)


class GeminiUpstreamError(RuntimeError):
    """Normalized error from Gemini API calls."""

    def __init__(self, message: str, *, status_code: int = 502, suggest_byo: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.suggest_byo = suggest_byo


def preprocess_image_for_gemini(
    image_bytes: bytes, content_type: str | None, *, max_dim: int = MAX_IMAGE_DIM, quality: int = 80
) -> str:
    """Validate and resize uploaded image to max_dim JPEG, returning base64 string."""
    mime = (content_type or "").split(";")[0].strip().lower()
    if mime not in ALLOWED_IMAGE_TYPES:
        raise ValueError(
            "Unsupported image format. Please upload a JPEG, PNG, or WebP photo."
        )
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds the 2 MB upload limit.")
    if not image_bytes:
        raise ValueError("Uploaded image file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.load()
            rgb = img.convert("RGB")
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Could not read the uploaded image file.") from exc


def preprocess_discharge_attachment(
    file_bytes: bytes, content_type: str | None
) -> tuple[str, str, str]:
    """Validate discharge packet PDF/image and return (block_type, base64_data, mime_type)."""
    mime = (content_type or "").split(";")[0].strip().lower()
    if mime not in ALLOWED_DISCHARGE_MIME_TYPES:
        raise ValueError(
            "Unsupported discharge packet format. Please upload a PDF, JPEG, PNG, or WebP file."
        )
    if not file_bytes:
        raise ValueError("Uploaded discharge packet file is empty.")
    if mime == "application/pdf":
        if len(file_bytes) > MAX_DISCHARGE_PDF_BYTES:
            raise ValueError("Discharge PDF exceeds the 3 MB upload limit.")
        if not file_bytes.startswith(b"%PDF"):
            raise ValueError("Uploaded file is not a valid PDF document.")
        return ("document", base64.b64encode(file_bytes).decode("ascii"), "application/pdf")

    img_b64 = preprocess_image_for_gemini(
        file_bytes, mime, max_dim=MAX_DISCHARGE_IMAGE_DIM, quality=85
    )
    return ("image", img_b64, "image/jpeg")


def _sanitize_error_text(text: str, max_len: int = 180) -> str:
    redacted = _API_KEY_REDACT_RE.sub("[REDACTED_KEY]", text or "")
    collapsed = " ".join(redacted.split())
    if len(collapsed) > max_len:
        return collapsed[:max_len].rstrip() + "..."
    return collapsed


def _inline_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively inline Pydantic $defs/$ref entries and strip schema title metadata."""
    defs = schema.get("$defs") or {}

    def _resolve(node: Any, *, is_properties_map: bool = False) -> Any:
        if isinstance(node, dict):
            if is_properties_map:
                # Preserve model property names verbatim (e.g., SafetyWarning.title).
                return {
                    prop_name: _resolve(prop_schema)
                    for prop_name, prop_schema in node.items()
                }
            if "$ref" in node and isinstance(node["$ref"], str):
                ref = node["$ref"]
                if ref.startswith("#/$defs/"):
                    def_name = ref.split("#/$defs/", 1)[1]
                    if def_name in defs:
                        resolved = _resolve(defs[def_name])
                        if isinstance(resolved, dict):
                            merged = {**resolved}
                            for k, v in node.items():
                                if k not in {"$ref", "title"}:
                                    merged[k] = _resolve(
                                        v, is_properties_map=(k == "properties")
                                    )
                            return merged
                        return resolved
            return {
                k: _resolve(v, is_properties_map=(k == "properties"))
                for k, v in node.items()
                if k not in {"$defs", "title"}
            }
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        return node

    result = _resolve(schema)
    return result if isinstance(result, dict) else schema


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, count=1, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text, count=1)
    return text.strip()


def _normalize_gemini_exception(
    exc: Exception,
    *,
    using_byo: bool,
    model: str = "",
) -> GeminiUpstreamError:
    text = str(exc)
    sanitized = _sanitize_error_text(text)
    upper = text.upper()
    logger.warning(
        "Gemini Interactions API call failed (%s): %s",
        type(exc).__name__,
        sanitized,
    )

    if isinstance(exc, ValidationError):
        return GeminiUpstreamError(
            "AI output could not be parsed cleanly (possibly truncated). Please try again.",
            status_code=502,
            suggest_byo=False,
        )

    if "429" in upper or "RESOURCE_EXHAUSTED" in upper or "QUOTA" in upper:
        if using_byo:
            return GeminiUpstreamError(
                "Your BYO Gemini API key hit a quota or rate limit. Check your Google AI Studio quota or switch keys.",
                status_code=429,
                suggest_byo=True,
            )
        return GeminiUpstreamError(
            "The shared Gemini API quota is temporarily exhausted. Please try again later or add your own Gemini API key in BYO Settings.",
            status_code=402,
            suggest_byo=True,
        )

    if (
        "API_KEY_INVALID" in upper
        or "API KEY NOT VALID" in upper
        or "PERMISSION_DENIED" in upper
        or "UNAUTHENTICATED" in upper
        or "401" in upper
        or "403" in upper
        or ("INVALID_ARGUMENT" in upper and "KEY" in upper)
    ):
        if using_byo:
            return GeminiUpstreamError(
                "Your BYO Gemini API key was rejected by Google AI Studio. Please replace or delete it in BYO Settings.",
                status_code=401,
                suggest_byo=True,
            )
        return GeminiUpstreamError(
            "The server Gemini API key is not configured or rejected. You can continue immediately with your own key in BYO Settings.",
            status_code=503,
            suggest_byo=True,
        )

    if "404" in upper or "NOT_FOUND" in upper:
        model_label = f" '{model}'" if model else ""
        return GeminiUpstreamError(
            f"Gemini model{model_label} was not found or is unavailable for this API key.",
            status_code=502,
            suggest_byo=False,
        )

    detail = f"{type(exc).__name__}: {sanitized}" if sanitized else type(exc).__name__
    return GeminiUpstreamError(
        f"The AI service encountered an error while processing your request ({detail}). Please try again.",
        status_code=502,
        suggest_byo=False,
    )


def _call_structured_interaction(
    *,
    api_key: str,
    model: str,
    system_instruction: str,
    contents: str | list[dict[str, Any]],
    schema_cls: type,
    thinking_level: str,
    max_output_tokens: int,
    using_byo: bool,
) -> Any:
    if not api_key:
        raise GeminiUpstreamError(
            "No Gemini API key is configured on the server. Add your own key in BYO Settings or contact the admin.",
            status_code=503,
            suggest_byo=True,
        )
    from google import genai

    try:
        client = genai.Client(api_key=api_key)
        inlined_schema = _inline_json_schema(schema_cls.model_json_schema())
        interaction = client.interactions.create(
            model=model,
            system_instruction=system_instruction,
            input=contents,
            store=False,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": inlined_schema,
            },
            generation_config={
                "thinking_level": thinking_level,
                "max_output_tokens": max_output_tokens,
            },
        )
        raw_text = interaction.output_text
        status_val = getattr(interaction, "status", "unknown")
        if status_val == "incomplete":
            logger.warning(
                "Gemini interaction ended incomplete (model=%s, max_output_tokens=%s)",
                model,
                max_output_tokens,
            )
            raise GeminiUpstreamError(
                f"AI output was incomplete (status={status_val}, possibly hit token limit). Please try again.",
                status_code=502,
                suggest_byo=False,
            )
        if not raw_text:
            raise GeminiUpstreamError(
                f"AI returned an empty response (status={status_val}). Please try again.",
                status_code=502,
            )
        cleaned_text = _strip_json_fences(raw_text)
        try:
            return schema_cls.model_validate_json(cleaned_text)
        except ValidationError as exc:
            logger.warning(
                "Structured output validation failed (interaction.status=%s): %s",
                status_val,
                _sanitize_error_text(str(exc)),
            )
            raise GeminiUpstreamError(
                f"AI output could not be parsed cleanly (status={status_val}). Please try again.",
                status_code=502,
                suggest_byo=False,
            ) from exc
    except GeminiUpstreamError:
        raise
    except Exception as exc:
        raise _normalize_gemini_exception(exc, using_byo=using_byo, model=model) from exc


def _format_safety_profile_block(safety_profile: dict[str, Any] | None) -> str:
    if not safety_profile:
        return "Patient Safety Profile: No allergies, home medications, or chronic conditions documented yet."
    allergies = ", ".join(safety_profile.get("allergies") or []) or "None documented"
    home_meds = ", ".join(safety_profile.get("home_medications") or []) or "None documented"
    conditions = ", ".join(safety_profile.get("chronic_conditions") or []) or "None documented"
    return (
        "PATIENT SAFETY PROFILE (MUST CROSS-CHECK):\n"
        f"- Known Allergies: {allergies}\n"
        f"- Existing Home Medications: {home_meds}\n"
        f"- Chronic Conditions: {conditions}\n"
    )


class GeminiAgentRunner:
    """Wraps Interactions API calls for discharge ingestion, plan revisions, and multimodal risk triage."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def run_discharge_ingestion(
        self,
        *,
        api_key: str,
        discharge_note: str,
        preferred_language: str = "English",
        attachment: tuple[str, str, str] | None = None,
        safety_profile: dict[str, Any] | None = None,
        using_byo: bool = False,
    ) -> CarePlanStructured:
        lang = preferred_language if preferred_language in SUPPORTED_LANGUAGES else "English"
        lang_instruction = (
            f"Write ALL patient-facing text fields in simple, natural {lang} "
            f"(6th-grade reading level). Keep medication names recognizable (you may "
            f"include the standard English drug name in parentheses if helpful), while "
            f"writing schedules, plain instructions, daily care steps, diet/activity, "
            f"red-flag symptoms, summary, and follow-up notes in {lang}. "
            "ALWAYS write safety_warnings in concise clinical English for the reviewing clinician.\n"
        )
        safety_block = _format_safety_profile_block(safety_profile)
        note_body = discharge_note.strip()
        if attachment:
            prompt = (
                "Translate the attached hospital discharge document/image (and any "
                "accompanying notes below) into a structured, plain-language 30-day "
                f"recovery care plan.\n{lang_instruction}\n{safety_block}"
            )
            if note_body:
                prompt += f"\nAdditional clinician notes:\n{note_body}"
            block_type, b64_data, mime_type = attachment
            contents: str | list[dict[str, Any]] = [
                {"type": "text", "text": prompt},
                {"type": block_type, "data": b64_data, "mime_type": mime_type},
            ]
        else:
            prompt = (
                "Translate the following hospital discharge note into a structured, "
                f"plain-language 30-day recovery care plan.\n{lang_instruction}\n"
                f"{safety_block}\n{note_body}"
            )
            contents = prompt

        return _call_structured_interaction(
            api_key=api_key,
            model=self.model_name,
            system_instruction=DISCHARGE_SYSTEM_INSTRUCTION,
            contents=contents,
            schema_cls=CarePlanStructured,
            thinking_level="low",
            max_output_tokens=4096,
            using_byo=using_byo,
        )

    def run_followup_plan_revision(
        self,
        *,
        api_key: str,
        current_care_plan: dict[str, Any],
        safety_profile: dict[str, Any] | None,
        alert: dict[str, Any],
        clinician_note: str,
        preferred_language: str = "English",
        using_byo: bool = False,
    ) -> CarePlanStructured:
        """Draft an updated Care Plan when a clinician acknowledges a patient risk alert."""
        import json as _json

        lang = preferred_language if preferred_language in SUPPORTED_LANGUAGES else "English"
        safety_block = _format_safety_profile_block(safety_profile)
        signals = ", ".join(alert.get("detected_signals") or []) or "None"
        hourly_updates = alert.get("hourly_updates") or []
        hourly_lines = [
            (
                f"  - Hour {u.get('hour_index', '?')} ({u.get('trend', 'SAME')})"
                f"{', Temp ' + str(u['temperature']) if u.get('temperature') else ''}"
                f"{', Pain ' + str(u['pain_level']) + '/10' if u.get('pain_level') is not None else ''}"
                f"{' [EMERGENCY WARNING]' if u.get('emergency_warning') else ''}: "
                f"{u.get('status_note', '')}"
            )
            for u in hourly_updates
        ]
        hourly_block = (
            "HOURLY LIVE STATUS WATCH HISTORY:\n" + "\n".join(hourly_lines) + "\n"
            if hourly_lines
            else ""
        )
        prompt = (
            "The patient triggered a post-discharge risk alert and the reviewing clinician "
            "has acknowledged it with updated guidance. Draft a revised, plain-language "
            "30-day care plan that incorporates the clinician's note, adjusts precautions/"
            "follow-up guidance appropriately, and re-checks ALL medications against the "
            "patient's safety profile.\n"
            f"Write ALL patient-facing text fields in simple {lang}. "
            "ALWAYS write safety_warnings in concise clinical English.\n\n"
            f"{safety_block}\n"
            f"CURRENT PUBLISHED CARE PLAN (JSON):\n{_json.dumps(current_care_plan)}\n\n"
            f"TRIGGERING ALERT (Day {alert.get('day_number', '?')}, {alert.get('risk_level', 'MODERATE')} RISK):\n"
            f"- Patient Symptoms: {alert.get('symptoms_text', '')}\n"
            f"- Detected Signals: {signals}\n"
            f"- SBAR Summary: {alert.get('sbar_summary', '')}\n"
            f"{hourly_block}"
            f"- Clinician Acknowledgment Note / Instructions: {clinician_note.strip() or 'Review symptoms and reinforce warning signs.'}\n"
        )
        return _call_structured_interaction(
            api_key=api_key,
            model=self.model_name,
            system_instruction=DISCHARGE_SYSTEM_INSTRUCTION,
            contents=prompt,
            schema_cls=CarePlanStructured,
            thinking_level="low",
            max_output_tokens=4096,
            using_byo=using_byo,
        )

    def run_multimodal_triage(
        self,
        *,
        api_key: str,
        care_plan: dict[str, Any],
        day_number: int,
        meds_taken: list[dict[str, Any]],
        symptoms_text: str,
        image_b64: str | None = None,
        preferred_language: str = "English",
        safety_profile: dict[str, Any] | None = None,
        using_byo: bool = False,
    ) -> RiskTriageStructured:
        lang = preferred_language if preferred_language in SUPPORTED_LANGUAGES else "English"
        meds_summary = "; ".join(
            f"{m.get('name', 'Medication')}: {'TAKEN' if m.get('taken') else 'MISSED'}"
            for m in meds_taken
        ) or "No medication checklist items reported"

        red_flags = ", ".join(care_plan.get("red_flag_symptoms", [])) or "None listed"
        safety_block = _format_safety_profile_block(safety_profile)
        prompt_text = (
            f"Discharge diagnosis (plain): {care_plan.get('diagnosis_plain', 'Post-discharge recovery')}\n"
            f"Known red-flag precautions: {red_flags}\n"
            f"{safety_block}"
            f"Recovery Day: Day {day_number} of 30\n"
            f"Medication adherence today: {meds_summary}\n"
            f"Patient-reported symptoms: {symptoms_text.strip() or 'No symptoms reported.'}\n"
            "Pay special attention to possible allergic reactions (rash, hives, swelling, breathing trouble) "
            "or bleeding/side-effects related to existing home medications.\n"
            f"Language rules: Write patient_message, recommended_patient_actions, immediate_stabilization_steps, "
            f"and hourly_check_question in simple {lang}. "
            "ALWAYS write clinical_sbar_summary, detected_signals, and confidence_note in concise clinical English "
            "for the reviewing clinician and FHIR R4 alert.\n"
            "If risk_level is MODERATE or HIGH (or escalation_recommended=true), provide 2-4 safe, non-prescribing "
            "immediate_stabilization_steps for while the patient waits for their doctor, plus a specific hourly_check_question.\n"
        )
        if image_b64:
            prompt_text += (
                "An optional patient-uploaded photo is attached. Inspect it carefully for "
                "visible redness, swelling, drainage, rash, or wound changes, while noting "
                "that photo review has visual limitations."
            )
            contents: str | list[dict[str, Any]] = [
                {"type": "text", "text": prompt_text},
                {"type": "image", "data": image_b64, "mime_type": "image/jpeg"},
            ]
        else:
            contents = prompt_text

        return _call_structured_interaction(
            api_key=api_key,
            model=self.model_name,
            system_instruction=TRIAGE_SYSTEM_INSTRUCTION,
            contents=contents,
            schema_cls=RiskTriageStructured,
            thinking_level="low",
            max_output_tokens=2048,
            using_byo=using_byo,
        )

    def run_hourly_status_check(
        self,
        *,
        api_key: str,
        care_plan: dict[str, Any],
        safety_profile: dict[str, Any] | None,
        alert: dict[str, Any],
        prior_hourly_updates: list[dict[str, Any]],
        trend: str,
        status_note: str,
        temperature: str | None = None,
        pain_level: int | None = None,
        preferred_language: str = "English",
        using_byo: bool = False,
    ) -> HourlyStabilizationStructured:
        lang = preferred_language if preferred_language in SUPPORTED_LANGUAGES else "English"
        safety_block = _format_safety_profile_block(safety_profile)
        prior_text = "\n".join(
            (
                f"- Hour {u.get('hour_index', '?')} ({u.get('trend', 'SAME')})"
                f"{', Temp ' + str(u['temperature']) if u.get('temperature') else ''}"
                f"{', Pain ' + str(u['pain_level']) + '/10' if u.get('pain_level') is not None else ''}: "
                f"{u.get('status_note', '')}"
            )
            for u in prior_hourly_updates
        ) or "None yet (this is Hour 1 update)."
        red_flags = ", ".join(care_plan.get("red_flag_symptoms", [])) or "None listed"
        prompt = (
            f"Discharge diagnosis: {care_plan.get('diagnosis_plain', 'Post-discharge recovery')}\n"
            f"Known red-flag symptoms: {red_flags}\n"
            f"{safety_block}"
            f"OPEN ALERT ({alert.get('risk_level', 'MODERATE')} RISK, Day {alert.get('day_number', '?')}): "
            f"{alert.get('sbar_summary', '')}\n"
            f"Initial alert symptoms: {alert.get('symptoms_text', '')}\n\n"
            f"PRIOR HOURLY UPDATES:\n{prior_text}\n\n"
            f"NEW HOURLY UPDATE (Hour {len(prior_hourly_updates) + 1}):\n"
            f"- Trend compared to last hour: {trend}\n"
            f"- Temperature: {(temperature or '').strip() or 'Not provided'}\n"
            f"- Pain score (0-10): {pain_level if pain_level is not None else 'Not provided'}\n"
            f"- Patient status note: {status_note.strip()}\n\n"
            f"Language rules: Write patient_reassurance, immediate_stabilization_steps, and "
            f"next_hourly_question in simple {lang}. ALWAYS write clinician_trend_note in concise English.\n"
        )
        return _call_structured_interaction(
            api_key=api_key,
            model=self.model_name,
            system_instruction=HOURLY_STABILIZATION_SYSTEM_INSTRUCTION,
            contents=prompt,
            schema_cls=HourlyStabilizationStructured,
            thinking_level="minimal",
            max_output_tokens=1024,
            using_byo=using_byo,
        )

    def run_medication_safety_check(
        self,
        *,
        api_key: str,
        care_plan: dict[str, Any],
        safety_profile: dict[str, Any] | None,
        medication_query: str = "",
        image_b64: str | None = None,
        already_took: bool = False,
        preferred_language: str = "English",
        using_byo: bool = False,
    ) -> MedicationSafetyCheckStructured:
        import json as _json

        lang = preferred_language if preferred_language in SUPPORTED_LANGUAGES else "English"
        safety_block = _format_safety_profile_block(safety_profile)
        meds_json = _json.dumps(care_plan.get("medications") or [])
        avoid_list = ", ".join(care_plan.get("avoid_otc_and_food") or []) or "None listed"
        prompt_text = (
            f"Check whether this medication / OTC bottle is safe for this patient.\n"
            f"Write patient_explanation and recommended_action in simple {lang}. "
            f"Keep identified_item, matched_generic_or_class, and conflict_reasons concise.\n\n"
            f"{safety_block}\n"
            f"APPROVED DISCHARGE PLAN ({care_plan.get('diagnosis_plain', 'Recovery')}):\n"
            f"- Active Plan Medications (JSON): {meds_json}\n"
            f"- Listed Avoid OTC/Food: {avoid_list}\n"
            f"- Patient already took this item?: {'YES' if already_took else 'NO (asking before taking)'}\n"
            f"- Patient text query: {medication_query.strip() or 'See attached pill-bottle photo.'}\n"
        )
        if image_b64:
            contents: str | list[dict[str, Any]] = [
                {"type": "text", "text": prompt_text},
                {"type": "image", "data": image_b64, "mime_type": "image/jpeg"},
            ]
        else:
            contents = prompt_text

        return _call_structured_interaction(
            api_key=api_key,
            model=self.model_name,
            system_instruction=MED_SAFETY_CHECK_SYSTEM_INSTRUCTION,
            contents=contents,
            schema_cls=MedicationSafetyCheckStructured,
            thinking_level="low",
            max_output_tokens=1536,
            using_byo=using_byo,
        )

    def run_recovery_chat(
        self,
        *,
        api_key: str,
        care_plan: dict[str, Any],
        safety_profile: dict[str, Any] | None,
        recent_checkins: list[dict[str, Any]],
        chat_history: list[dict[str, Any]],
        user_message: str,
        preferred_language: str = "English",
        using_byo: bool = False,
    ) -> RecoveryChatReplyStructured:
        import json as _json

        lang = preferred_language if preferred_language in SUPPORTED_LANGUAGES else "English"
        safety_block = _format_safety_profile_block(safety_profile)
        checkins_summary = "\n".join(
            f"- Day {c.get('day_number', '?')} ({c.get('risk_level', 'LOW')}): {c.get('symptoms_text', '')}"
            for c in recent_checkins[:5]
        ) or "None yet."
        history_text = "\n".join(
            f"{m.get('sender', 'patient').upper()}: {m.get('content', '')}"
            for m in chat_history[-8:]
        ) or "None yet."
        prompt = (
            f"Write reply, immediate_stabilization_steps, and hourly_check_question in simple {lang}. "
            "ALWAYS write detected_red_flags and clinician_sbar_note in concise clinical English.\n\n"
            f"{safety_block}\n"
            f"DOCTOR-APPROVED CARE PLAN (JSON):\n{_json.dumps(care_plan)}\n\n"
            f"RECENT CHECK-INS:\n{checkins_summary}\n\n"
            f"RECENT CONVERSATION:\n{history_text}\n\n"
            f"NEW PATIENT QUESTION:\n{user_message.strip()}\n"
        )
        return _call_structured_interaction(
            api_key=api_key,
            model=self.model_name,
            system_instruction=RECOVERY_CHAT_SYSTEM_INSTRUCTION,
            contents=prompt,
            schema_cls=RecoveryChatReplyStructured,
            thinking_level="low",
            max_output_tokens=1536,
            using_byo=using_byo,
        )

    def run_previsit_clinical_brief(
        self,
        *,
        api_key: str,
        patient_profile: dict[str, Any],
        care_plan: dict[str, Any] | None,
        checkins: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
        pending_labs: list[dict[str, Any]],
        using_byo: bool = False,
    ) -> PreVisitClinicalBriefStructured:
        import json as _json

        compact_checkins = [
            {
                "day": c.get("day_number"),
                "risk": c.get("risk_level"),
                "symptoms": c.get("symptoms_text"),
                "meds": c.get("meds_taken"),
                "at": c.get("created_at"),
            }
            for c in checkins[:12]
        ]
        compact_alerts = [
            {
                "risk": a.get("risk_level"),
                "status": a.get("status"),
                "sbar": a.get("sbar_summary"),
                "sla_overdue": a.get("sla_overdue"),
                "hourly_updates": [
                    {
                        "hr": u.get("hour_index"),
                        "trend": u.get("trend"),
                        "temp": u.get("temperature"),
                        "pain": u.get("pain_level"),
                        "emergency": u.get("emergency_warning"),
                        "note": u.get("status_note"),
                    }
                    for u in (a.get("hourly_updates") or [])
                ],
            }
            for a in alerts[:10]
        ]
        prompt = (
            f"PATIENT: {patient_profile.get('full_name')} | Episode: {patient_profile.get('episode_status')} | "
            f"Lang: {patient_profile.get('preferred_language')} | "
            f"Med Pickup: {patient_profile.get('med_pickup_status')} ({patient_profile.get('med_pickup_note') or 'no note'}) | "
            f"Teach-Back: {patient_profile.get('teach_back_score') or 'Not completed'}\n"
            f"SAFETY PROFILE: {_json.dumps(patient_profile.get('safety_profile') or {})}\n"
            f"ACTIVE CARE PLAN: {_json.dumps(care_plan or {})}\n"
            f"RECENT CHECK-INS: {_json.dumps(compact_checkins)}\n"
            f"ALERTS & HOURLY WATCH: {_json.dumps(compact_alerts)}\n"
            f"PENDING LABS: {_json.dumps(pending_labs)}\n"
        )
        return _call_structured_interaction(
            api_key=api_key,
            model=self.model_name,
            system_instruction=PREVISIT_BRIEF_SYSTEM_INSTRUCTION,
            contents=prompt,
            schema_cls=PreVisitClinicalBriefStructured,
            thinking_level="low",
            max_output_tokens=1536,
            using_byo=using_byo,
        )


def build_fhir_alert_bundle(
    *,
    patient: dict[str, Any],
    day_number: int,
    meds_taken: list[dict[str, Any]],
    symptoms_text: str,
    had_image: bool,
    triage: RiskTriageStructured,
) -> dict[str, Any]:
    """Build a lightweight HL7 FHIR R4-shaped Bundle (Flag + Observation) for EHR preview."""
    now = datetime.now(timezone.utc).isoformat()
    bundle_id = f"bundle-{uuid.uuid4().hex[:10]}"
    flag_id = f"flag-{uuid.uuid4().hex[:10]}"
    obs_id = f"obs-{uuid.uuid4().hex[:10]}"

    priority_code = "urgent" if triage.risk_level == "HIGH" else "asap"
    meds_taken_count = sum(1 for m in meds_taken if m.get("taken"))
    meds_total = len(meds_taken)

    return {
        "resourceType": "Bundle",
        "id": bundle_id,
        "type": "collection",
        "timestamp": now,
        "entry": [
            {
                "resource": {
                    "resourceType": "Flag",
                    "id": flag_id,
                    "status": "active",
                    "category": [
                        {
                            "coding": [
                                {
                                    "system": "http://terminology.hl7.org/CodeSystem/flag-category",
                                    "code": "clinical",
                                    "display": "Clinical",
                                }
                            ]
                        }
                    ],
                    "code": {
                        "text": f"Post-Discharge {triage.risk_level} Risk Alert (Day {day_number})",
                        "coding": [
                            {
                                "system": "urn:pdc:risk-triage",
                                "code": priority_code,
                                "display": triage.risk_level,
                            }
                        ],
                    },
                    "subject": {
                        "reference": f"Patient/{patient['id']}",
                        "display": patient["full_name"],
                    },
                    "period": {"start": now},
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": obs_id,
                    "status": "final",
                    "category": [
                        {
                            "coding": [
                                {
                                    "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                    "code": "survey",
                                    "display": "Survey",
                                }
                            ]
                        }
                    ],
                    "code": {"text": "Daily Post-Discharge Pulse Check"},
                    "subject": {
                        "reference": f"Patient/{patient['id']}",
                        "display": patient["full_name"],
                    },
                    "effectiveDateTime": now,
                    "note": [{"text": triage.clinical_sbar_summary}],
                    "component": [
                        {
                            "code": {"text": "Recovery Day"},
                            "valueInteger": day_number,
                        },
                        {
                            "code": {"text": "Medication Adherence"},
                            "valueString": f"{meds_taken_count}/{meds_total} doses taken",
                        },
                        {
                            "code": {"text": "Reported Symptoms"},
                            "valueString": symptoms_text.strip() or "None reported",
                        },
                        {
                            "code": {"text": "Photo Attached"},
                            "valueBoolean": had_image,
                        },
                        {
                            "code": {"text": "Detected Signals"},
                            "valueString": ", ".join(triage.detected_signals) or "None",
                        },
                    ],
                }
            },
        ],
    }
