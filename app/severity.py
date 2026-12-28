"""Deterministic clinical severity scoring engine to optimize clinician triage order."""

from __future__ import annotations

import re
from typing import Any, Literal

PriorityTier = Literal["P1_CRITICAL", "P2_URGENT", "P3_FOLLOWUP"]

_CRITICAL_KEYWORDS: tuple[str, ...] = (
    "chest pain",
    "shortness of breath",
    "trouble breathing",
    "difficulty breathing",
    "throat swelling",
    "facial swelling",
    "tongue swelling",
    "faint",
    "syncope",
    "confusion",
    "heavy bleeding",
    "severe bleeding",
    "unresponsive",
)

_INFECTION_KEYWORDS: tuple[str, ...] = (
    "fever",
    "pus",
    "purulent",
    "spreading redness",
    "chills",
    "warmth",
    "drainage",
)

_FLUID_ADR_GI_KEYWORDS: tuple[str, ...] = (
    "weight gain",
    "swelling",
    "edema",
    "rash",
    "hives",
    "itch",
    "dizzy",
    "dizziness",
    "vomiting",
    "diarrhea",
)

_ALLERGY_SYMPTOM_KEYWORDS: tuple[str, ...] = (
    "rash",
    "hives",
    "itch",
    "swelling",
    "wheez",
    "throat",
    "breath",
)

_HIGH_RISK_MED_KEYWORDS: tuple[str, ...] = (
    "warfarin",
    "apixaban",
    "rivaroxaban",
    "amoxicillin",
    "antibiotic",
    "furosemide",
    "lasix",
    "metoprolol",
    "lisinopril",
    "insulin",
    "potassium",
)

_HIGH_RISK_CONDITION_KEYWORDS: tuple[str, ...] = (
    "heart failure",
    "hfpef",
    "hfref",
    "atrial fibrillation",
    "afib",
    "ckd",
    "kidney",
    "copd",
    "diabetes",
)

_TEMP_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(°?\s*[fFcC])?")


def parse_temperature_f(temp_str: str | None) -> float | None:
    """Parse a temperature string in F or C and return Fahrenheit."""
    if not temp_str or not str(temp_str).strip():
        return None
    m = _TEMP_RE.search(str(temp_str))
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    unit = (m.group(2) or "").strip().lower()
    if "c" in unit:
        return round((val * 9.0 / 5.0) + 32.0, 1)
    if "f" in unit:
        return round(val, 1)
    # No explicit unit: infer Celsius for typical human body temp range 34-43
    if 34.0 <= val <= 43.0:
        return round((val * 9.0 / 5.0) + 32.0, 1)
    if 90.0 <= val <= 112.0:
        return round(val, 1)
    return None


def _matched_keywords(text: str, keywords: tuple[str, ...]) -> list[str]:
    return [kw for kw in keywords if kw in text]


def assess_clinical_severity(
    *,
    symptoms_text: str = "",
    detected_signals: list[str] | None = None,
    ai_risk_level: str = "LOW",
    safety_profile: dict[str, Any] | None = None,
    meds_taken: list[dict[str, Any]] | None = None,
    med_pickup_status: str = "UNKNOWN",
    active_care_plan: dict[str, Any] | None = None,
    temperature: str | None = None,
    pain_level: int | None = None,
    hourly_updates: list[dict[str, Any]] | None = None,
    stabilized_better: bool = False,
) -> dict[str, Any]:
    """Compute a transparent 0-100 clinical severity score, priority tier, and factor list."""
    factors: list[dict[str, Any]] = []
    score = 0

    def _add(factor: str, points: int, category: str) -> None:
        nonlocal score
        score += points
        factors.append({"factor": factor, "points": points, "category": category})

    signals = [str(s) for s in (detected_signals or []) if str(s).strip()]
    combined_parts = [symptoms_text or "", " ".join(signals)]
    for u in hourly_updates or []:
        combined_parts.append(str(u.get("status_note") or ""))
    combined = " ".join(combined_parts).lower()

    # 1. Symptom acuity
    crit_hits = _matched_keywords(combined, _CRITICAL_KEYWORDS)
    if crit_hits:
        _add(f"Critical symptom ({crit_hits[0]})", 45, "symptoms")

    inf_hits = _matched_keywords(combined, _INFECTION_KEYWORDS)
    if inf_hits:
        _add(f"Infection/systemic sign ({inf_hits[0]})", 25, "symptoms")

    gi_hits = _matched_keywords(combined, _FLUID_ADR_GI_KEYWORDS)
    if gi_hits:
        _add(f"ADR/fluid/GI sign ({gi_hits[0]})", 20, "symptoms")

    # 2. Allergy & safety conflict risk
    sp = safety_profile or {}
    allergies = [str(a).strip() for a in (sp.get("allergies") or []) if str(a).strip()]
    allergy_sym_hits = _matched_keywords(combined, _ALLERGY_SYMPTOM_KEYWORDS)
    if allergies and allergy_sym_hits:
        _add(
            f"Allergy ({allergies[0]}) + {allergy_sym_hits[0]}",
            25,
            "allergy",
        )

    warnings = (active_care_plan or {}).get("safety_warnings") or []
    if any(
        isinstance(w, dict) and str(w.get("severity", "")).upper() == "CRITICAL"
        for w in warnings
    ):
        _add("Unresolved CRITICAL safety warning", 15, "allergy")

    # 3. Medication adherence & pickup barriers
    meds = list(meds_taken or [])
    if meds:
        missed = [m for m in meds if not m.get("taken", True)]
        if missed:
            ratio = len(missed) / len(meds)
            pts = 15 if ratio >= 0.5 else 8
            _add(f"Missed medication ({len(missed)}/{len(meds)})", pts, "medication")
            missed_names_lc = " ".join(str(m.get("name", "")).lower() for m in missed)
            if any(k in missed_names_lc for k in _HIGH_RISK_MED_KEYWORDS):
                _add("High-risk medication missed", 10, "medication")

    if str(med_pickup_status or "").upper() == "ISSUE":
        _add("Prescription pickup barrier", 10, "medication")

    # 4. Vitals (latest explicit or latest from hourly updates)
    effective_temp = temperature
    effective_pain = pain_level
    if hourly_updates:
        if not effective_temp:
            for u in reversed(hourly_updates):
                if u.get("temperature"):
                    effective_temp = str(u["temperature"])
                    break
        if effective_pain is None:
            for u in reversed(hourly_updates):
                if u.get("pain_level") is not None:
                    effective_pain = int(u["pain_level"])
                    break

    temp_f = parse_temperature_f(effective_temp)
    if temp_f is not None:
        if temp_f >= 101.5:
            _add(f"High fever ({temp_f:.1f}°F)", 20, "vitals")
        elif temp_f >= 100.4:
            _add(f"Fever ({temp_f:.1f}°F)", 12, "vitals")

    if effective_pain is not None:
        if effective_pain >= 8:
            _add(f"Severe pain ({effective_pain}/10)", 18, "vitals")
        elif effective_pain >= 5:
            _add(f"Moderate pain ({effective_pain}/10)", 8, "vitals")

    # 5. High-risk chronic comorbidities alongside active symptoms
    conditions_lc = " ".join(
        str(c).lower() for c in (sp.get("chronic_conditions") or [])
    )
    has_active_symptoms = bool(crit_hits or inf_hits or gi_hits or (temp_f and temp_f >= 100.4) or (effective_pain and effective_pain >= 5))
    if conditions_lc and has_active_symptoms:
        cond_hits = _matched_keywords(conditions_lc, _HIGH_RISK_CONDITION_KEYWORDS)
        if cond_hits:
            _add(f"High-risk comorbidity ({cond_hits[0]})", 8, "comorbidity")

    # 6. Hourly watch trajectory
    updates = list(hourly_updates or [])
    has_emergency = any(bool(u.get("emergency_warning")) for u in updates)
    if updates:
        latest = updates[-1]
        if latest.get("emergency_warning") or latest.get("trend") == "WORSE":
            _add("Worsening hourly trajectory", 25, "trajectory")
        elif len(updates) >= 2 and all(u.get("trend") == "SAME" for u in updates[-2:]):
            _add("Stagnant across 2+ hourly checks", 8, "trajectory")

    if stabilized_better:
        _add("Patient reported BETTER (stabilized)", -15, "trajectory")
    else:
        ai_upper = str(ai_risk_level or "LOW").upper()
        if ai_upper == "HIGH" and score < 70:
            _add("AI triage HIGH risk floor", 70 - score, "ai_floor")
        elif ai_upper == "MODERATE" and score < 40:
            _add("AI triage MODERATE risk floor", 40 - score, "ai_floor")

    score = max(0, min(100, int(score)))

    if score >= 70 or (has_emergency and not stabilized_better):
        tier: PriorityTier = "P1_CRITICAL"
        window = "Act now (< 30 min)"
    elif score >= 40:
        tier = "P2_URGENT"
        window = "Review today (2-4 hrs)"
    else:
        tier = "P3_FOLLOWUP"
        window = "Routine clinician follow-up"

    return {
        "severity_score": score,
        "priority_tier": tier,
        "recommended_response_window": window,
        "severity_factors": factors,
    }
